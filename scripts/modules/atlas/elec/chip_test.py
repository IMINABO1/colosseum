"""Runs a chip designed in Atlas on its own, clock by clock, and checks what comes out.

A test is a few lines of text:
    clock clk 1 MHz
    rst_n=0 en=1
    wait 2
    check q=0
A register holds an unknown value until something sets it, as in a chip that has just been switched on.
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field

from ..doc import CommandError
from .library import fmt, in_words, parse_value
from .logic import Logic, chip

MOST_CLOCKS = 20000
MOST_WORK = 10_000_000      # gates times clocks, some seconds
SETTLES = 60
JOIN = {"and": " & ", "nand": " & ", "or": " | ", "nor": " | "}


@dataclass
class Test:
    hz: float
    clock: str
    steps: list[tuple] = field(default_factory=list)        # (line, "set" or "check", {port: value}) or (line, "wait", clocks)


def example(ports, clocks, resets) -> str:
    """A first test, to be made into a real one."""
    ins = [n for n, way, _ in ports if way == "input"]
    clock = next((n for n in ins if n in clocks), None)
    resets = {k: v for k, v in resets.items() if k in ins}
    others = [n for n in ins if n != clock and n not in resets]
    out = [f"clock {clock} 1 MHz"] if clock else []
    if clock:
        if first := [*(f"{k}={v}" for k, v in resets.items()), *(f"{n}=0" for n in others)]:
            out.append(" ".join(first))
        out.append("wait 2")
        if resets:
            out.append(" ".join(f"{k}={1 - v}" for k, v in resets.items()))
        out += [x for n in others[:4] for x in (f"{n}=1", "wait 8")] or ["wait 20"]
    else:
        wide = {n: 2 ** len(names) for n, _, names in ports}
        rows = 16 if len(others) > 1 else min(wide.get(others[0], 2), 16) if others else 1
        for k in range(rows):
            left, row = k, []
            for n in others:
                row.append(f"{n}={left % wide[n]}")
                left //= wide[n]
            out += [" ".join(row), "wait 1"]
    return "\n".join(["# wait 5 lets 5 clocks pass", "# check q=5 compares an output", *out]) + "\n"


def _number(text: str, bits: int, where: str) -> int:
    try:
        v = int(text.replace("_", ""), 0)
    except ValueError:
        raise CommandError(f"{where}: {text!r} isn't a whole number. Write 10, 0x0A or 0b1010.") from None
    if not -(1 << bits - 1) <= v < 1 << bits:
        raise CommandError(f"{where}: {text} doesn't fit in {bits} bit{'s' * (bits != 1)}")
    return v & (1 << bits) - 1


def parse(text: str, ports, clocks) -> Test:
    width = {n: (way, len(names)) for n, way, names in ports}
    t = Test(1e6, next((n for n, way, _ in ports if way == "input" and n in clocks), ""))
    total = 0
    for k, line in enumerate(text.splitlines(), 1):
        words, where = re.sub(r"\s*=\s*", "=", line.partition("#")[0]).split(), f"test line {k}"
        if not words:
            continue
        if words[0] == "clock":
            if len(words) < 2 or width.get(words[1], ("",))[0] != "input" or width[words[1]][1] != 1:
                raise CommandError(f"{where}: write clock, the name of an input, and how fast, such as clock clk 1 MHz")
            t.clock = words[1]
            if len(words) > 2:
                try:
                    t.hz = parse_value(re.sub(r"(?i)hz$", "", "".join(words[2:])))
                except ValueError:
                    t.hz = 0
                if not 1e-3 <= t.hz <= 1e12:
                    raise CommandError(f"{where}: {' '.join(words[2:])!r} isn't a speed; write 1 MHz, for example")
        elif words[0] == "wait":
            if len(words) != 2 or not words[1].isdigit():
                raise CommandError(f"{where}: write wait and a number of clocks, such as wait 5")
            total += int(words[1])
            if total > MOST_CLOCKS:
                raise CommandError(f"{where}: a test can run for {MOST_CLOCKS:,} clocks at most")
            t.steps.append((k, "wait", int(words[1])))
        else:
            kind = "check" if words[0] == "check" else "set"
            got = {}
            for w in words[kind == "check":]:
                name, eq, v = w.partition("=")
                if not eq or name not in width:
                    raise CommandError(f"{where}: {w!r} isn't {'a pin of this chip and a value' if eq else 'something a test can do'}. The pins are {', '.join(width)}; lines are name=value, wait 5 or check name=value.")
                if kind == "set" and width[name][0] != "input":
                    raise CommandError(f"{where}: {name} is an output, so it can only be checked: check {w}")
                if kind == "set" and name == t.clock:
                    raise CommandError(f"{where}: {name} is the clock, and wait moves it")
                got[name] = _number(v, width[name][1], where)
            if not got:
                raise CommandError(f"{where}: say what to check, such as check {next((n for n, w in width.items() if w[0] == 'output'), 'q')}=1")
            t.steps.append((k, kind, got))
    return t


# ---- the chip itself. Each signal is two numbers: can it be 1, and can it be 0. Both means unknown.

class Chip:
    def __init__(self, n: Logic):
        self.n = n
        names = dict.fromkeys(["0", "1", *n.ins, *(f[5] for f in n.flops), *(g[2] for g in n.gates)])
        self.at = {x: i for i, x in enumerate(names)}
        one, no = lambda x: f"h[{self.at[x]}]", lambda x: f"l[{self.at[x]}]"
        rows = ["def settle(h, l):"]
        for op, ins, out in n.gates:
            if op in JOIN:
                other = " | " if op in ("and", "nand") else " & "
                yes, nope = JOIN[op].join(map(one, ins)), other.join(map(no, ins))
            else:
                yes, nope = one(ins[0]), no(ins[0])
                for x in ins[1:]:
                    yes, nope = f"({yes}) & {no(x)} | ({nope}) & {one(x)}", f"({yes}) & {one(x)} | ({nope}) & {no(x)}"
            if op in ("nand", "nor", "xnor", "not"):
                yes, nope = nope, yes
            i = self.at[out]
            rows.append(f"    a, b = {yes}, {nope}; h[{i}] = a; l[{i}] = b")
        rows.append("    return h, l")
        space: dict = {}
        exec("\n".join(rows), space)
        self.settle = space["settle"]
        self.h, self.l = [1] * len(names), [1] * len(names)
        self.h[0], self.l[1] = 0, 0
        self.settle(self.h, self.l)

    def put(self, pins: dict[str, int]):
        """Change inputs and let everything that follows happen."""
        for x, v in pins.items():
            self.h[self.at[x]], self.l[self.at[x]] = int(v), int(not v)
        old = self.before
        for _ in range(SETTLES):
            self.settle(self.h, self.l)
            if not self._flops(old):
                self.before = self.h[:], self.l[:]
                return
            old = self.before = self.h[:], self.l[:]
        raise CommandError("this chip keeps switching by itself and never settles")

    before: tuple = ()

    def start(self, pins: dict[str, int]):
        self.before = self.h[:], self.l[:]
        for x, v in pins.items():
            self.h[self.at[x]], self.l[self.at[x]] = int(v), int(not v)
        self.settle(self.h, self.l)
        self.before = self.h[:], self.l[:]
        self.put({})

    def _flops(self, old) -> bool:
        """What each register does now, given how things were a moment ago. True if one of them changed."""
        h, l, (h0, l0), at, new = self.h, self.l, old, self.at, []
        for kind, ins, clk, s, r, q in self.n.flops:
            i = at[q]
            now = h[i], l[i]
            if kind == "sr":
                want = _held(now, (h[at[ins[0]]], l[at[ins[0]]]), (h[at[ins[1]]], l[at[ins[1]]]))
            else:
                d, c = at[ins[0]], at[clk]
                if kind == "latch":
                    opened, shut, take = h[c], l[c], (h[d], l[d])
                else:
                    # It takes what its input was before the clock rose.
                    opened, shut, take = h[c] & l0[c], h0[c] | l[c], (h0[d], l0[d])
                    if opened and (h[c], l[c]) == (h0[c], l0[c]):
                        opened, shut = 0, 1
                want = (take[0] if opened else 0) | (now[0] if shut else 0), (take[1] if opened else 0) | (now[1] if shut else 0)
                want = _held(want, (h[at[s]], l[at[s]]) if s else (0, 1), (h[at[r]], l[at[r]]) if r else (0, 1))
            if want != now:
                new.append((i, want))
        for i, (a, b) in new:
            h[i], l[i] = a, b
        return bool(new)

    def read(self, x: str) -> int | None:
        i = self.at[x]
        return None if self.h[i] and self.l[i] else self.h[i]


def _held(now, set_, reset):
    """After a set and a reset, each of which may be unknown; reset wins."""
    if set_[0]:
        now = (1, now[1] & set_[1])
    if reset[0]:
        now = (now[0] & reset[1], 1)
    return now


# ---- a whole test

def _value(it: Chip, names) -> int | None:
    bits = [it.read(x) for x in names]
    return None if None in bits else sum(b << i for i, b in enumerate(bits))


def _shown(v: int | None, bits: int) -> str:
    return "unknown" if v is None else str(v) if bits < 5 or v < 10 else f"{v} (0x{v:0{(bits + 3) // 4}X})"


@functools.lru_cache(maxsize=16)
def _run(gates: str, ports: str, clocks: tuple, test: str) -> str:
    n, ports = chip(gates), json.loads(ports)
    t = parse(test, ports, clocks)
    ticks = sum(x for _, kind, x in t.steps if kind == "wait")
    if ticks * len(n.gates) > MOST_WORK:
        raise CommandError(f"{ticks:,} clocks is too long a test for a chip of this size; it can run for {MOST_WORK // len(n.gates):,}")
    pins, wide = {name: names for name, _, names in ports}, {name: len(names) for name, _, names in ports}
    ins = [name for name, way, _ in ports if way == "input" and name != t.clock]
    it, half, now = Chip(n), .5 / t.hz, 0.0
    seen: dict[str, list] = {name: [] for name, *_ in ports}

    def look():
        for name, rows in seen.items():
            v = _value(it, pins[name])
            if not rows or rows[-1][1] != v:
                rows.append((now, v))

    bits_of = lambda name, v: {x: v >> i & 1 for i, x in enumerate(pins[name])}
    given = {name for _, kind, got in t.steps if kind == "set" for name in got}
    clock = pins[t.clock][0] if t.clock else None
    it.start({clock: 0} if clock else {})
    checks, wrong, marks = 0, [], []
    for line, kind, got in t.steps:
        if kind == "set":
            it.put({x: b for name, v in got.items() for x, b in bits_of(name, v).items()})
            look()
        elif kind == "wait":
            for _ in range(got):
                look()
                if clock:
                    now += half
                    it.put({clock: 1})
                    look()
                    now += half
                    it.put({clock: 0})
                else:
                    now += 2 * half
                look()
        else:
            for name, v in got.items():
                checks += 1
                if (is_ := _value(it, pins[name])) != v:
                    wrong.append(f"Line {line}: {name} is {_shown(is_, wide[name])} at {fmt(now, 's')}, not {_shown(v, wide[name])}.")
                    marks.append(now)
    end = now or half
    never = [name for name in ins if name not in given]
    out = {"kind": "chip", "seconds": end, "x": {"log": False, "low": 0.0, "high": end, "unit": "s"}, "marks": sorted(set(marks)), "traces": []}
    order = [t.clock] * bool(t.clock) + ins + [name for name, way, _ in ports if way == "output"]
    for name in order:
        rows = seen[name] or [(0.0, None)]
        last = rows[-1][1]
        known = next((at for at, v in rows if v is not None), None)
        about = [f"ends at {_shown(last, wide[name])}"] + ([f"unknown until {fmt(known, 's')}"] if known else ["never known"] if known is None else [])
        out["traces"].append({"name": name if wide[name] == 1 else f"{name} ({wide[name]} bits)", "unit": "", "bits": wide[name], "x": [r[0] for r in rows] + [end], "y": [r[1] for r in rows] + [last], "about": about})
    out["checks"], out["wrong"] = checks, len(wrong)
    out["over"] = wrong[:12] + ([f"{len(wrong) - 12} more checks failed."] if len(wrong) > 12 else [])
    out["notes"] = [f"All {checks} checks passed." if checks > 1 else "The check passed."] if checks and not wrong else [f"{checks - len(wrong)} of {checks} checks passed."] if checks else ["This test checks nothing yet. Add lines such as check q=5."]
    if never:
        out["notes"].append(f"The test never sets {in_words(never[:6])}, so {'it stays' if len(never) == 1 else 'they stay'} unknown.")
    if lost := [name for name, way, _ in ports if way == "output" and seen[name] and seen[name][-1][1] is None]:
        out["notes"].append(f"{in_words(lost[:6])} {'is' if len(lost) == 1 else 'are'} still unknown at the end. Reset every register before relying on it.")
    return json.dumps(out)


def run(spec: dict, title: str = "") -> dict:
    """spec: what a design keeps of a chip: gates, ports, clocks and test. The answer has the form every graph takes."""
    got = json.loads(_run(spec["gates"], json.dumps(spec["ports"]), tuple(spec["clocks"]), spec["test"]))
    return {**got, "title": f"test of {title}" if title else "test"}
