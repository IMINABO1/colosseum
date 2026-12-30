"""Tests of what a device does: its program, circuit and movement are run together while a switch is flipped or a message is sent, and what comes of it is checked.

    # the lamp follows the button
    SW1 = open
    wait 200 ms
    check A1.D9 = low
    SW1 = closed
    wait 50 ms
    check A1.D9 = high
    check A1 printed "on"
"""
from __future__ import annotations

import copy
import difflib
import functools
import hashlib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import runs
from .consent import NotAllowed
from .doc import CommandError, Design, check_id, command, get
from .elec import cells, programs, spice
from .elec.circuit import Circuit
from .elec.firmware import pins_file
from .elec.library import fmt
from .elec.live import SERIAL, is_pot, upsets
from .rules import ERROR, WARNING, Accepted, Finding, digest

HOME = "tests"          # under .atlas, a folder for each test, so that they don't push the person's own simulations out
UNMADE = "Can't be checked on the board: "
KEEP = 3                # runs of each test
SPAN = {"us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0, "min": 60.0}
WORDS = {"closed": "closed", "open": "open", "on": "closed", "off": "open", "pressed": "closed", "released": "open"}
PULSES = {"hz": "Hz", "duty": "%", "pulse": "s", "rises": ""}      # what can be asked of a pin that goes up and down
OVER = ("lowest", "highest", "average")
PREFIX = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6, "G": 1e9}
SAME = {"mm": {"mm": 1, "cm": 10, "m": 1000}, "°": {"°": 1, "deg": 1}, "m/s": {"m/s": 1, "mm/s": 1e-3, "cm/s": 1e-2}, "rad/s": {"rad/s": 1, "rpm": math.pi / 30}}


def of(data: dict) -> dict[str, dict]:
    return data["rules"].get("tests", {})


# ---- reading a test

@dataclass
class Check:
    line: int
    text: str
    at: float           # when it is made
    since: float        # when the last wait began
    acted: float        # when something was last done
    kind: str           # printed, level or value
    what: str = ""
    way: str = ""
    want: object = None
    unit: str | None = None
    off: float = 0.0
    over: str = ""


@dataclass
class Plan:
    seconds: float = 0.0
    movement: str = ""
    restarts: bool = False
    drive: dict = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)


def _bare(line: str) -> str:
    """Without a comment, which can't start inside quotes."""
    return re.match(r'(?:[^#"]|"(?:[^"\\]|\\.)*"|"(?=[^"]*$))*', line)[0].strip()


def _words(quoted: str, where: str) -> str:
    try:
        return json.loads(quoted)
    except ValueError:
        raise CommandError(f"{where}: {quoted} can't be read; inside the quotes write \\n for a new line and \\\\ for a backslash") from None


def _amount(text: str, unit: str | None, where: str) -> float:
    m = re.fullmatch(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(\S*)", text.strip())
    if not m:
        raise CommandError(f"{where}: {text.strip()!r} isn't a number")
    v, said = float(m[1]), m[2]
    if not said or said == unit:
        return v
    if unit is None:
        raise CommandError(f"{where}: {said!r} isn't a unit of movement; lengths are in mm, angles in degrees, speeds in m/s and turning in rad/s or rpm")
    if said in SAME.get(unit, {}):
        return v * SAME[unit][said]
    if unit and unit not in SAME and unit != "%" and said[1:] == unit and said[0] in PREFIX:
        return v * PREFIX[said[0]]
    raise CommandError(f"{where}: this is in {unit}, not {said}" if unit else f"{where}: this is a plain number, without {said!r}")


def _near(name: str, among) -> str:
    near = difflib.get_close_matches(name, list(among), 3, .5)
    return f"; did you mean {' or '.join(near)}?" if near else ""


class _Names:
    def __init__(self, data: dict, ckt: Circuit | None = None):
        self.data, self.ckt = data, ckt or Circuit(data)
        self.coded = programs.of(data)
        self.live = programs.runnable(self.ckt)

    def program(self, ref: str, where: str) -> str:
        if ref in self.live:
            return ref
        if ref not in self.ckt.symbols:
            raise CommandError(f"{where}: there is no {ref}{_near(ref, self.live)}")
        if ref not in self.coded:
            raise CommandError(f"{where}: {ref} has no program")
        raise CommandError(f"{where}: the program of {ref} can't be run in a simulation yet, only that of {programs.ABLE}")

    def pin(self, name: str, where: str) -> str:
        """The pin of a running board that sets this point."""
        ref, dot, p = name.partition(".")
        if not dot and name in self.ckt.nets:
            mine = [m for m in self.ckt.pins_on(name) if self._runs(m)]
            if not mine:
                raise CommandError(f"{where}: no board that runs a program is wired to {name}. Say what its voltage must be, such as check V({name}) > 2.5 V")
            return mine[0]
        if not dot:
            raise CommandError(f"{where}: there is no pin or net {name!r}{_near(name, [*self.ckt.nets, *self.ckt.net_of])}")
        if ref in self.ckt.symbols and name in self.ckt.net_of and not self._runs(name):
            if near := next((m for m in self.ckt.pins_on(self.ckt.net_of[name]) if self._runs(m)), None):
                return near
            if ref not in self.coded:
                raise CommandError(f"{where}: {name} isn't a pin of a board that runs a program. Say what its voltage must be, such as check V({name}) > 2.5 V")
        self.program(ref, where)
        if not self._runs(name):
            raise CommandError(f"{where}: {ref} has no pin {p!r} that its program can use")
        return name

    def _runs(self, name: str) -> bool:
        ref, _, p = name.partition(".")
        return ref in self.live and any(m[0] == "MCU" and p in m[3] for m in self.ckt.devices[ref].model)

    def quantity(self, text: str, where: str, moves: bool) -> tuple[str, str | None]:
        """The quantity as a run reads it, and its unit if that is known before it has run."""
        text = re.sub(r"\s+", " ", text)
        m = re.fullmatch(r"(\w+)\s*\((.*)\)", text)
        what, inside = (m[1], [s.strip().strip("'\"") for s in m[2].split(",")]) if m else ("", [])
        if what in PULSES:
            if len(inside) != 1 or not inside[0]:
                raise CommandError(f"{where}: {what} takes one pin, such as {what}(A1.D9)")
            return f"{what}({self.pin(inside[0], where)})", PULSES[what]
        if what == "told":
            if len(inside) != 2 or not inside[1]:
                raise CommandError(f"{where}: write told(A1, speed) for the number that A1 prints after the word speed")
            return f"told({self.program(inside[0], where)}, {inside[1]})", ""
        if what == "charge":
            packs = cells.packs(self.ckt)
            if len(inside) != 1 or inside[0] not in packs:
                raise CommandError(f"{where}: " + (f"write charge({next(iter(packs))}) for what is left in that battery, in %" if packs else "there is no battery that runs down in the circuit"))
            return f"charge({inside[0]})", "%"
        if what in ("V", "I", "P") or not m:
            points = inside if m else [text]
            if len(points) > (2 if what == "V" else 1):
                raise CommandError(f"{where}: {what} takes {'one point, or two' if what == 'V' else 'one part or pin'}")
            known = {*self.ckt.nets, *self.ckt.net_of, *(r for r, d in self.ckt.devices.items() if d)}
            lost = next((p for p in points if p not in known), None)
            if lost is None:
                return text, {"I": "A", "P": "W"}.get(what, "V")
            if not moves or m:
                raise CommandError(f"{where}: there is no {lost!r} in the circuit{_near(lost, known)}")
        if not moves:
            raise CommandError(f"{where}: {text!r} is about how the parts move. Begin the test with the movement it is about, such as: movement \"Drive forward\"")
        return text, None


def parse(text: str, data: dict, ckt: Circuit | None = None) -> Plan:
    names, plan = _Names(data, ckt), Plan()
    t = since = acted = 0.0
    follow = {ref for j in data["assembly"]["joints"].values() for ref in j.get("wired", {})}

    def put(key, value):
        steps = plan.drive.setdefault(key, [])
        if key.endswith("." + SERIAL):
            steps.append([t, value])
            return
        if steps and steps[-1][0] == t:
            steps.pop()
        steps.append([t, value])

    for k, raw in enumerate(text.splitlines(), 1):
        line, where = _bare(raw), f"line {k}"
        if not line:
            continue
        word = line.split()[0]
        if m := re.fullmatch(r'movement\s+("(?:[^"\\]|\\.)*"|.+)', line):
            if t or plan.drive or plan.checks:
                raise CommandError(f"{where}: the movement comes first")
            plan.movement = _words(m[1], where) if m[1].startswith('"') else m[1]
        elif re.fullmatch(r"may\s+restart", line):
            plan.restarts = True
        elif word == "wait":
            m = re.fullmatch(r"wait\s+(\d+\.?\d*|\.\d+)\s*(\S*)", line)
            if not m or m[2] not in SPAN or not float(m[1]):
                raise CommandError(f"{where}: write how long with its unit, such as wait 50 ms or wait 2 s")
            since, t = t, round(t + float(m[1]) * SPAN[m[2]], 9)
        elif word == "send":
            m = re.fullmatch(r'send\s+(\w+)\s+("(?:[^"\\]|\\.)*")', line)
            if not m or not (said := _words(m[2], where)):
                raise CommandError(f'{where}: write which board and what it gets on its serial port, such as send A1 "go\\n"')
            put(f"{names.program(m[1], where)}.{SERIAL}", said)
            acted = t
        elif word == "check":
            plan.checks.append(_check(line[5:].strip(), names, k, where, t, since, acted, bool(plan.movement)))
        else:
            got = re.findall(r"(\w+)\s*=\s*([^=]+?)(?=\s+\w+\s*=|$)", line)
            if not got or re.sub(r"\s", "", line) != re.sub(r"\s", "", "".join(f"{a}={b}" for a, b in got)):
                raise CommandError(f"{where}: {line!r} isn't something a test can do. Lines are SW1 = closed, wait 50 ms, send A1 \"go\\n\" and check A1.D9 = high")
            for ref, value in got:
                put(ref, _setting(names.ckt, ref, value, where, follow if plan.movement else ()))
            acted = t
    if not plan.checks:
        raise CommandError("the test checks nothing yet; add a line such as check A1.D9 = high")
    if not t:
        raise CommandError("the test never waits, so nothing would run; add a line such as wait 100 ms before the check")
    plan.seconds = t
    plan.drive = {k: s for k, s in ((k, [x for x in steps if x[0] < t]) for k, steps in plan.drive.items()) if s}
    return plan


def _setting(ckt: Circuit, ref: str, value: str, where: str, follow) -> object:
    dev = ckt.devices.get(ref)
    if dev is None:
        raise CommandError(f"{where}: there is no part {ref!r} to set{_near(ref, ckt.symbols)}")
    if ref in follow:
        raise CommandError(f"{where}: {ref} follows a joint, so the movement sets it")
    kinds = {m[0] for m in dev.model}
    if is_pot(ckt, ref):
        v = _amount(value.rstrip("% "), "", where) / (100 if value.endswith("%") else 1)
        if not 0 <= v <= 1:
            raise CommandError(f"{where}: {ref} can be turned from 0% to 100%")
        return v
    if "V" in kinds:
        return _amount(value, "V", where)
    if "SW" in kinds:
        if value.lower() not in WORDS:
            raise CommandError(f"{where}: {ref} can be open or closed")
        return WORDS[value.lower()]
    raise CommandError(f"{where}: {ref} can't be set; a test can set switches, buttons, potentiometers, batteries and supplies")


def _check(body: str, names: _Names, k: int, where: str, t: float, since: float, acted: float, moves: bool) -> Check:
    if not t:
        raise CommandError(f"{where}: nothing has run yet; wait before you check, such as wait 100 ms")
    if m := re.fullmatch(r'(\w+)\s+(not\s+)?printed\s+("(?:[^"\\]|\\.)*")', body):
        return Check(k, body, t, since, acted, "printed", names.program(m[1], where), "not" if m[2] else "", _words(m[3], where))
    m = re.fullmatch(r"(?:(lowest|highest|average)\s+)?([^<>=]+?)\s*(<=|>=|==?|<|>)\s*([^<>=]+)", body)
    if not m:
        raise CommandError(f'{where}: write what to check, such as check A1.D9 = high, check V(OUT) > 2.5 V, check hz(A1.D9) = 50 +- 1 or check A1 printed "ready"')
    over, what, way, right = m[1] or "", m[2], m[3].replace("==", "="), m[4].strip()
    if right.lower() in ("high", "low"):
        if way != "=" or over:
            raise CommandError(f"{where}: high and low go with =, such as check {what} = {right}")
        return Check(k, body, t, since, acted, "level", names.pin(what, where), way, right.lower())
    q, unit = names.quantity(what, where, moves)
    if over and q.partition("(")[0] in PULSES:
        raise CommandError(f"{where}: {q} is already worked out over the wait before it, so leave out {over}")
    want, _, off = re.sub(r"\+/-|±", "+-", right).partition("+-")
    if unit is None:        # only the run knows what it is measured in, so go by what is written and compare then
        unit = next((u for u, same in SAME.items() if (s := re.search(r"[^\d\s.]\S*$", want.strip())) and s[0] in same), None)
    c = Check(k, body, t, since, acted, "value", q, way, _amount(want, unit, where), unit, over=over)
    if off:
        if way != "=":
            raise CommandError(f"{where}: +- goes with =")
        share = off.strip().endswith("%") and unit != "%"
        c.off = abs(c.want) * _amount(off.strip()[:-1], "", where) / 100 if share else abs(_amount(off, unit, where))
    elif way == "=" and unit != "":
        raise CommandError(f"{where}: say how close is close enough, such as = {want.strip()} +- {'5%' if c.want else '0.1'}")
    return c


# ---- changing them

@command
def set_code_test(d: Design, name: str, test: str, why: str = ""):
    """Keep a test of what the device does, one step on a line, such as "SW1 = open\\nwait 200 ms\\ncheck A1.D9 = low\\nSW1 = closed\\nwait 50 ms\\ncheck A1.D9 = high\\ncheck A1 printed \\"on\\"".
    The program, the circuit and, with a movement, the parts run together on one clock. atlas_tests runs it, and atlas_check says when it fails or when the design has changed since.
    SW1 = closed, BT1 = 3.3 V or POT1 = 30% sets a switch, supply or potentiometer from then on; what stands before the first wait holds from the start. send A1 "go\\n" puts text on a board's serial port. wait 50 ms lets time pass. # starts a comment.
    check A1.D9 = high or low (a pin of a board that runs its program); check V(OUT) > 2.5 V, or = 3.3 +- 0.1, of any V(net), V(a, b), I(R1), P(R1), charge(BT1) in % or told(A1, speed), the number last printed after that word;
    check lowest V(5V) > 4.5 V, also highest and average, over the last wait; check hz(A1.D9) = 50 +- 1, duty(A1.D9) in %, pulse(A1.D9) = 1.5 ms +- 20us for how long it is high each time, or rises(A1.D9) = 3, all over the last wait;
    check A1 printed "ready", or not printed, since something was last set or sent.
    The first line can be movement "Drive forward", one saved with atlas_motion under that name. Then x(part), tilt(part), gap(a, b), speed(part) and joints can be checked too.
    A test fails when a program crashes or restarts. If it should restart, because the test cuts its power, add the line may restart."""
    check_id(name)
    if same := next((k for k in of(d.data) if k.lower() == name.lower() and k != name), None):
        raise CommandError(f"there is already a test {same}, which differs only in capitals")
    test = test.replace("\r\n", "\n").strip("\n") + "\n"
    plan = parse(test, d.data)
    d.data["rules"].setdefault("tests", {})[name] = {"test": test, **({"why": why} if why else {})}
    return f"{name} runs for {fmt(plan.seconds, 's')} and checks {len(plan.checks)} thing{'s' * (len(plan.checks) != 1)}. It hasn't run like this yet"


@command
def delete_code_test(d: Design, name: str):
    """Delete a test of what the device does."""
    table = of(d.data)
    get(table, name, "test")
    del table[name]
    if not table:
        del d.data["rules"]["tests"]


def renamed(data: dict, ref: str, to: str):
    """A part has another name, so the tests that name it follow. What is in quotes and comments stays as it was written."""
    for t in of(data).values():
        t["test"] = re.sub(rf'("(?:[^"\\\n]|\\.)*"|#[^\n]*)|\b{re.escape(ref)}\b', lambda m: m[1] or to, t["test"])


# ---- running one

def home(root, name: str) -> Path:
    return Path(root) / ".atlas" / HOME / name


def _ask(root, plan: Plan) -> tuple[str, dict]:
    if not plan.movement:
        return "time", {"seconds": plan.seconds, "drive": plan.drive}
    from .mech import moves
    have = moves.load(root)
    if plan.movement not in have:
        raise CommandError(f"there is no saved movement {plan.movement!r}" + (f"; there is {', '.join(have)}" if have else ". Run it on the Simulation tab under that name first"))
    ask = have[plan.movement]["ask"]
    return "motion", {**ask, "seconds": plan.seconds, "inputs": {**(ask.get("inputs") or {}), **plan.drive}}


def mark(root, data: dict, name: str, plan: Plan, prints: dict | None = None) -> str:
    """Changes whenever the outcome of the test could. prints: the design's fingerprints that are already worked out."""
    kind, ask = _ask(root, plan)
    prints = {} if prints is None else prints
    for k in {kind, "time"} - set(prints):
        prints[k] = spice._fingerprint(data, k)
    said = json.dumps([of(data)[name]["test"], ask, prints[kind], prints["time"]], sort_keys=True)
    return hashlib.sha1(said.encode()).hexdigest()[:16]


def _probed(data: dict, plan: Plan) -> dict:
    """The design with something light on each pin that is checked but not wired, or its voltage wouldn't be worked out."""
    ckt, data = Circuit(data), copy.deepcopy(data)
    for ref in data.get("code", {}):
        if ckt.devices.get(ref):
            data["code"][ref]["pins"] = pins_file(ckt, ref)     # the program is compiled as it is without the test
    said = " ".join(c.what for c in plan.checks)
    for name in {m[0] for m in re.finditer(r"\w+\.\w+", said)} & set(ckt.net_of):
        ref = name.partition(".")[0]
        mcu = next((m for m in ckt.devices[ref].model if m[0] == "MCU" ), None)
        if mcu is None or len(ckt.pins_on(ckt.net_of[name])) > 1:
            continue
        r = f"PROBE_{name.replace('.', '_')}"
        data["circuit"]["symbols"][r] = {"type": "R", "at": [0, 0], "rot": 0, "mirror": False, "props": {"ohms": 1e7}}
        data["circuit"]["wires"] |= {f"{r}_a": {"from": name, "to": f"{r}.1"}, f"{r}_b": {"from": f"{r}.2", "to": f"{ref}.{mcu[2]}"}}
    return data


def _shown(plan: Plan) -> list[str]:
    """The lines to draw: what is checked, as far as it is a line."""
    out = [f"V({c.what})" if c.kind == "level" else c.what for c in plan.checks if c.kind != "printed"]
    out = [f"V({q.partition('(')[2]}" if q.partition("(")[0] in PULSES else q for q in out if not q.startswith("told(")]
    return list(dict.fromkeys(out))[:8]


def trial(root, data: dict, name: str) -> dict:
    """Run a test now, and keep what came out."""
    began, d = time.time(), Design.from_data(data)
    where = home(root, name)
    got = {"mark": "", "ok": False, "rows": [], "notes": [], "wrong": "", "run": 0}
    try:
        plan = parse(get(of(d.data), name, "test")["test"], d.data)
        got["mark"] = mark(root, d.data, name, plan)
        kind, ask = _ask(root, plan)
        full = Design.from_data(_probed(d.data, plan))
        if kind == "motion":
            from .mech import motion
            ask = {**ask, "show": _shown(plan)}
            result = motion.simulate(full.data, full.params, **ask)
            got["run"] = motion.save(where, full.data, result, ask)
        else:
            result = spice.over_time(Circuit(full.data), ask["seconds"], _shown(plan), "off", ask["drive"])
            got["run"] = spice.save(where, full.data, result)
        got["rows"] = [[c.line, *judge(c, runs.reader(where, got["run"]))] for c in plan.checks]
        fell = upsets(result["notes"])
        if plan.restarts:
            fell = [n for n in fell if " restarted at " not in n]
        got["notes"] = [*fell, *(f"Over its limit: {s}" if kind == "time" else s for s in result["over"]), *(n for n in result["notes"] if n not in fell and not n.startswith("The lines are flat"))]
        got["ok"], got["fell"] = not fell and all(ok for _, ok, _ in got["rows"]), len(fell)
        got["told"] = programs.told(result, 6)
    except CommandError as e:
        got["wrong"] = str(e)
    got["took"], got["when"] = time.time() - began, time.time()
    where.mkdir(parents=True, exist_ok=True)
    runs._write(where / "result.json", json.dumps(got, default=float).encode())
    for n in runs._numbers(where)[:-KEEP]:
        for end in ("json", "more.gz"):
            (runs._folder(where) / f"{n:05d}.{end}").unlink(missing_ok=True)
    return got


def judge(c: Check, read: runs.Reader) -> tuple[bool, str]:
    """Whether a check holds, and what was found instead."""
    try:
        return {"printed": _printed, "level": _level, "value": _value}[c.kind](c, read)
    except CommandError as e:
        return False, str(e)


def _printed(c: Check, read) -> tuple[bool, str]:
    lines = [(t, s) for t, s in (read.more.get("told") or {}).get(c.what, []) if c.acted - 1e-9 <= t <= c.at + 1e-9]
    hit = next(((t, s) for t, s in lines if c.want in s), None)
    since = f"from {fmt(c.acted, 's')} to {fmt(c.at, 's')}"
    if hit:
        return c.way != "not", f"{c.what} printed {hit[1]!r} at {fmt(hit[0], 's', 4)}"
    said = f"{c.what} printed nothing {since}" if not lines else f"{c.what} printed {len(lines)} line{'s' * (len(lines) != 1)} {since}, the last {'was' if len(lines) == 1 else 'were'} {', '.join(repr(s[:60]) for _, s in lines[-3:])}"
    return c.way == "not", said


def _edges(c: Check, read, pin: str) -> list:
    sig = read.more.get("signals") or {}
    if pin not in sig.get("edges", {}):
        raise CommandError(f"{pin} changed too often, or was never high or low, so it can't be told")
    return sig["edges"][pin]


def _state(edges, t: float) -> bool:
    return bool(edges[0]) ^ bool(sum(x <= t for x in edges[1]) % 2)


def _level(c: Check, read) -> tuple[bool, str]:
    up = _state(_edges(c, read, c.what), c.at)
    return up == (c.want == "high"), f"{c.what} is {'high' if up else 'low'}, at {runs.say(read.line(f'V({c.what})').at(c.at), 'V')}"


def _pulses(c: Check, read, what: str, pin: str) -> float:
    edges = _edges(c, read, pin)
    now, ups, spans = _state(edges, c.since), [], []
    for t in (x for x in edges[1] if c.since < x <= c.at):
        now = not now
        if now:
            ups.append(t)
        elif ups:
            spans.append(t - ups[-1])
    if what == "rises":
        return float(len(ups))
    if what == "pulse" and spans:
        return sum(spans) / len(spans)
    if len(ups) >= 2:
        cycles = len(ups) - 1
        return cycles / (ups[-1] - ups[0]) if what == "hz" else 100 * sum(spans[:cycles]) / (ups[-1] - ups[0])
    if not any(c.since < x <= c.at for x in edges[1]):
        if what == "duty":
            return 100. if now else 0.
        if what == "hz":
            return 0.
        raise CommandError(f"{pin} stayed {'high' if now else 'low'}, so it made no pulse")
    raise CommandError(f"{pin} went up {len(ups)} time{'s' * (len(ups) != 1)} in the last wait, which is too short to tell {what}. Wait longer before this check")


def _value(c: Check, read) -> tuple[bool, str]:
    what, _, rest = c.what.partition("(")
    along = f"from {fmt(c.since, 's')} to {fmt(c.at, 's')}"
    if what in PULSES:
        got, unit = _pulses(c, read, what, rest[:-1]), PULSES[what]
        said = f"{c.what} is {_say(got, unit)} {along}"
    else:
        line = read.line(c.what)
        unit = line.unit
        if c.unit and unit != c.unit:
            raise CommandError(f"{c.what} is in {unit or 'plain numbers'}, not {c.unit}")
        if what == "told" and c.at < line.x[0]:
            raise CommandError(f"no number had been printed for {c.what} by {fmt(c.at, 's')}")
        if c.over:
            got = line.average(c.since, c.at) if c.over == "average" else getattr(line, c.over)(c.since, c.at)
            got, when = got if isinstance(got, tuple) else (got, None)
            said = f"the {c.over} {c.what} is {_say(got, unit)}" + (f", at {fmt(when, 's', 4)}" if when is not None else f" {along}")
        else:
            got = line.at(min(c.at, line.x[-1]))
            said = f"{c.what} is {_say(got, unit)} at {fmt(c.at, 's', 4)}"
    if not math.isfinite(got):
        return False, f"{c.what} is gone by then; it broke"
    room = c.off + 1e-9 * max(abs(c.want), 1e-9)
    return {"=": abs(got - c.want) <= room, "<": got < c.want, ">": got > c.want, "<=": got <= c.want, ">=": got >= c.want}[c.way], said


def _say(v: float, unit: str) -> str:
    return f"{v:.4g} %" if unit == "%" else runs.say(v, unit)


# ---- how they stand

def _kept(root, name: str, file: str = "result.json") -> dict | None:
    f = home(root, name) / file
    try:
        return _read(str(f), f.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


@functools.lru_cache(128)
def _read(path: str, stamp: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def standing(root, data: dict, ckt: Circuit | None = None) -> list[dict]:
    """Each test and how it stands: passed, failed, old when what it tests has changed since, unrun, or wrong when it can't be read any more."""
    out, prints = [], {}
    ckt = ckt or (Circuit(data) if of(data) else None)
    for name, t in of(data).items():
        row = {"name": name, "why": t.get("why", ""), "rows": [], "notes": [], "said": "", "run": 0}
        try:
            now = mark(root, data, name, plan := parse(t["test"], data, ckt), prints)
        except CommandError as e:
            out.append({**row, "state": "wrong", "said": str(e)})
            continue
        row |= {"seconds": plan.seconds, "checks": len(plan.checks), "asks": [(c.line, f"check {c.text}") for c in plan.checks], "board": _on_board(_kept(root, name, "board.json"), now)}
        got = _kept(root, name)
        if got is None:
            out.append({**row, "state": "unrun"})
            continue
        lines = t["test"].splitlines()
        row |= {"rows": [[k, ok, said, _bare(lines[k - 1]) if k <= len(lines) else ""] for k, ok, said in got["rows"]], "notes": got["notes"], "fell": got.get("fell", 0), "run": got["run"], "said": got["wrong"], "told": got.get("told", []), "took": got["took"], "was": got["ok"]}
        out.append({**row, "state": "old" if got["mark"] != now else "passed" if got["ok"] else "failed"})
    return out


def outcome(got: dict) -> str:
    """What came of a test on the real board: passed only if every check of it was made and holds, failed, partial when nothing there measures some of them, or unsure."""
    if got["wrong"] or got.get("fell") or any(ok is False for _, ok, _ in got["rows"]):
        return "failed"
    left = [said for _, ok, said in got["rows"] if ok is None]
    return "passed" if got["rows"] and not left else "partial" if left and all(s.startswith(UNMADE) for s in left) else "unsure"


def _on_board(got: dict | None, mark: str) -> dict | None:
    """What came of a test on the real board, and whether that still counts. Its state is an outcome, or old."""
    return None if got is None else {**got, "state": "old" if got["mark"] and got["mark"] != mark else outcome(got)}


def on_board(row: dict) -> str:
    """How a test stands on the real board, in words, or nothing if it hasn't run there."""
    if (b := row.get("board")) is None:
        return ""
    where = "On the real board" if b["real"] else "On the stand-in, which isn't a real board"
    if b["state"] == "old":
        return f"{where}: the design has changed since it ran there"
    if b["wrong"]:
        return f"{where}: it couldn't be run, because {b['wrong']}"
    made, left = [r for r in b["rows"] if r[1] is not None], [r for r in b["rows"] if r[1] is None]
    bad = [f"line {k}: {said}" for k, ok, said in made if not ok]
    if b["state"] == "failed":
        return f"{where}: FAILED. {'; '.join([*b['notes'][:b.get('fell', 0)], *bad])}"
    if b["state"] == "unsure":
        return f"{where}: can't be told. {'; '.join(f'line {k}: {said}' for k, _, said in left if 'too close' in said.lower())}"
    if b["state"] == "partial":
        return f"{where}: INCOMPLETE. {len(made)} check{'s' * (len(made) != 1)} passed, but {len(left)} can't be made there: {'; '.join(f'line {k}: {said.removeprefix(UNMADE)}' for k, _, said in left)}"
    return f"{where}: passed, {len(made)} check{'s' * (len(made) != 1)}"


def beside(row: dict) -> list[tuple[int, str, tuple, tuple]]:
    """Each check, by its line, with what the simulation and the real board said of it, as (whether it holds, words)."""
    none = (None, "Not run yet")
    here = {k: (ok, said) for k, ok, said, _ in row["rows"]}
    there = {k: (ok, said) for k, ok, said in (row.get("board") or {"rows": []})["rows"]}
    return [(k, text, here.get(k, none), there.get(k, none)) for k, text in row["asks"]]


def why(row: dict) -> str:
    bad = [f"line {k}, {text}: {said}" for k, ok, said, text in row["rows"] if not ok]
    return "; ".join([*([row["said"]] if row["said"] else []), *row["notes"][:row.get("fell", 0)], *bad])


def in_words(row: dict) -> str:
    there = on_board(row)
    return simulated(row) + (f". {there}" if there else "")


def simulated(row: dict) -> str:
    about = f" ({row['why']})" if row["why"] else ""
    if row["state"] == "unrun":
        return f"{row['name']}: not run yet{about}"
    if row["state"] == "wrong":
        return f"{row['name']}: can't be run{about}. {row['said']}"
    if row["state"] == "old":
        return f"{row['name']}: the design has changed since it last {'passed' if row['was'] else 'failed'}{about}"
    if row["state"] == "passed":
        return f"{row['name']}: passed, {row['checks']} check{'s' * (row['checks'] != 1)}{about}"
    return f"{row['name']}: FAILED{about}. {why(row)}"


def findings(root, data: dict, ckt: Circuit | None = None) -> list[Finding]:
    out, accepted = [], Accepted(data["rules"]["waive"])
    for row in standing(root, data, ckt):
        about = f" It is there because: {row['why']}." if row["why"] else ""
        if (row.get("board") or {}).get("state") == "failed":
            key = f"code_test_board:{row['name']}"
            out.append(accepted.settle(Finding("code_test", f"Code test {row['name']} failed on the real board", f"{on_board(row)}. In simulation it {'passed' if row['state'] == 'passed' else 'has not passed either'}.{about}",
                               "Compare what the two said, and change the program, the circuit or the wiring.", ERROR, "sim", bound=digest([of(data)[row["name"]]["test"], on_board(row)])), key))
        if row["state"] == "passed":
            continue
        key, bound = f"code_test:{row['name']}", digest([of(data)[row["name"]]["test"], row["state"], why(row)])
        if row["state"] == "failed":
            title, message, fix, level = f"Code test {row['name']} failed", f"{why(row)}.{about}", "Change the program or the circuit, and run the test again.", ERROR
        elif row["state"] == "wrong":
            title, message, fix, level = f"Code test {row['name']} can't be run", f"{row['said']}.{about}", "Change the test, or what it is about.", ERROR
        else:
            title, message, fix, level = f"Code test {row['name']} not checked", (f"The design has changed since it last {'passed' if row['was'] else 'failed'}." if row["state"] == "old" else "It hasn't run yet.") + about, "Run the code tests.", WARNING
            key, bound = f"code_test-unchecked:{row['name']}", ""
        out.append(accepted.settle(Finding("code_test", title, message[:1].upper() + message[1:], fix, level, "sim", bound=bound), key, f"code_test:{row['name']}"))
    return out


def show(root, data: dict, name: str) -> bool:
    """Put what a test saw on the graphs, and its movement in the 3D view. False if it hasn't run on the design as it is."""
    row = next((r for r in standing(root, data) if r["name"] == name), None)
    if row is None or row["state"] not in ("passed", "failed") or not row["run"]:
        return False
    runs.show(root, home(root, name), data)
    return True


def example(data: dict, ref: str = "") -> str:
    """A first test for this design, to be made into a real one."""
    ckt = Circuit(data)
    live = programs.runnable(ckt)
    ref = ref if ref in live else next(iter(live), "")
    switch = next((r for r, d in ckt.devices.items() if d and any(m[0] == "SW" for m in d.model)), "")
    pins = [f"{ref}.{p}" for m in ckt.devices[ref].model if m[0] == "MCU" for p in m[3]] if ref else []
    pin = next((p for p in pins if _drives(ckt, p)), f"{ref}.D13") if ref else ""
    net = next((n for n in ("OUT", "5V", "3V3", *ckt.nets) if n in ckt.nets and n != "GND" and len(ckt.pins_on(n)) > 1), f"{ref}.5V" if f"{ref}.5V" in ckt.net_of else "OUT")
    out = ["# What is set before the first wait holds from the start."]
    if switch:
        out.append(f"{switch} = open")
    out += ["wait 200 ms", f"check {pin} = low" if pin else f"check V({net}) > 1 V"]
    if switch:
        out += ["", f"{switch} = closed", "wait 50 ms", f"check {pin} = high" if pin else f"check V({net}) > 1 V"]
    if ref:
        out += ["", "# Take the # off to use one of these:", f'# check {ref} printed "ready"', f'# send {ref} "go\\n"', f"# check told({ref}, speed) > 10", f"# check hz({pin}) = 1 +- 0.1"]
    out.append(f"# check lowest V({net}) > 4.5 V")
    return "\n".join(out) + "\n"


def _drives(ckt: Circuit, pin: str) -> bool:
    """Whether a pin of a board looks like one that its program sets: something is wired to it that isn't a switch, a knob or a supply."""
    others = [p.partition(".")[0] for p in ckt.pins_on(ckt.net_of.get(pin, "")) if p != pin] if pin in ckt.net_of else []
    return bool(others) and not any(is_pot(ckt, r) or any(m[0] in ("SW", "V") for m in (ckt.devices[r].model if ckt.devices.get(r) else ())) for r in others)


def run(root, data: dict, names=(), which: str = "changed", processes: int | None = None, python: str | None = None) -> list[dict]:
    """Run tests, several at a time, each in a program of its own. Returns how all of them stand."""
    from .faults import aside
    for n in names:
        get(of(data), n, "test")
    if which not in ("changed", "all", "none"):
        raise CommandError("run is changed, all or none")
    rows = standing(root, data)
    todo = list(names) if names else [r["name"] for r in rows if r["state"] != "wrong" and (which == "all" or which == "changed" and r["state"] != "passed")]
    if todo:
        try:        # once, so that the tests don't all compile the same program, or all ask whether it may run
            programs.loaded(Circuit(data))
        except NotAllowed:
            raise
        except CommandError:
            pass
        with ThreadPoolExecutor(processes or max(1, min(4, (os.cpu_count() or 4) // 3))) as pool:
            got = list(pool.map(lambda n: aside("atlas.code_tests", {"root": str(root), "data": data, "name": n}, python or sys.executable), todo))
        if lost := next((g["refused"] for g in got if "refused" in g), None):
            raise CommandError(lost)
    return standing(root, data)


def main():
    job = json.load(sys.stdin)
    print(json.dumps({"ok": trial(job["root"], job["data"], job["name"])["ok"]}), flush=True)


if __name__ == "__main__":
    main()
