"""Digital chips as small networks of gates and flip-flops, used by both the steady solver and ngspice."""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

OPS = {"and": all, "or": any, "nand": lambda b: not all(b), "nor": lambda b: not any(b), "xor": lambda b: sum(b) % 2 == 1, "xnor": lambda b: sum(b) % 2 == 0,
       "not": lambda b: not b[0], "buf": lambda b: b[0]}


@dataclass
class Logic:
    ins: list[str]
    outs: list[str]
    gates: list[tuple] = field(default_factory=list)        # (op, inputs, output)
    flops: list[tuple] = field(default_factory=list)        # (kind, inputs, clock or enable, set, reset, q)
    schmitt: bool = False
    pulls_down: bool = False                                # its outputs only pull low
    k: int = 0

    def g(self, op, *ins, out=None) -> str:
        self.k += 1
        out = out or f"_{self.k}"
        self.gates.append((op, ins, out))
        return out

    def flop(self, kind, ins, clk, set_=None, reset=None, q=None) -> str:
        """d and jk change on a rising clock; latch follows its input while enabled; sr is set and reset by its two inputs."""
        self.k += 1
        q = q or f"_{self.k}"
        self.flops.append((kind, tuple(ins), clk, set_, reset, q))
        return q

    def steady(self, bits: dict[str, bool], held: dict[str, bool]) -> dict[str, bool]:
        """Where it settles with nothing clocking it. held: what each flip-flop remembers; they start at 0."""
        v = {"0": False, "1": True, **bits, **{f[5]: held.get(f[5], False) for f in self.flops}}
        for _ in range(4 * len(self.gates) + 8):
            before = dict(v)
            for op, ins, out in self.gates:
                v[out] = bool(OPS[op]([v.get(i, False) for i in ins]))
            for kind, ins, clk, s, r, q in self.flops:
                if s and v.get(s):
                    v[q] = True
                elif r and v.get(r):
                    v[q] = False
                elif kind == "latch" and v.get(clk):
                    v[q] = v.get(ins[0], False)
                elif kind == "sr" and v.get(ins[0]) != v.get(ins[1]):
                    v[q] = bool(v.get(ins[0]))
            if v == before:
                break
        for f in self.flops:
            held[f[5]] = v[f[5]]
        return {o: v.get(o, False) for o in self.outs}


def _quad(op):
    n = Logic([f"{i}{x}" for i in range(1, 5) for x in "AB"], [f"{i}Y" for i in range(1, 5)])
    for i in range(1, 5):
        n.g(op, f"{i}A", f"{i}B", out=f"{i}Y")
    return n


def _hex(schmitt=False):
    n = Logic([f"{i}A" for i in range(1, 7)], [f"{i}Y" for i in range(1, 7)], schmitt=schmitt)
    for i in range(1, 7):
        n.g("not", f"{i}A", out=f"{i}Y")
    return n


def _gate(op, inputs=2, schmitt=False):
    n = Logic(["A"] if op in ("not", "buf") else [chr(65 + i) for i in range(inputs)], ["Y"], schmitt=schmitt)
    n.g(op, *n.ins, out="Y")
    return n


def _dff2(active_low=True):
    n = Logic([f"{i}{x}" for i in "12" for x in ("CLR", "D", "CLK", "PRE")], [f"{i}{x}" for i in "12" for x in ("Q", "NQ")])
    when = (lambda pin: n.g("not", pin)) if active_low else lambda pin: pin
    for i in "12":
        q = n.flop("d", [f"{i}D"], f"{i}CLK", when(f"{i}PRE"), when(f"{i}CLR"))
        n.g("buf", q, out=f"{i}Q")
        n.g("not", q, out=f"{i}NQ")
    return n


def _jk2():
    n = Logic([f"{i}{x}" for i in "12" for x in ("CLK", "CLR", "J", "K")], [f"{i}{x}" for i in "12" for x in ("Q", "NQ")])
    for i in "12":
        q = n.flop("jk", [f"{i}J", f"{i}K"], n.g("not", f"{i}CLK"), None, n.g("not", f"{i}CLR"))
        n.g("buf", q, out=f"{i}Q")
        n.g("not", q, out=f"{i}NQ")
    return n


def _one(kind):
    n = Logic({"d": ["D", "CLK"], "jk": ["J", "K", "CLK"], "sr": ["S", "R"]}[kind], ["Q", "NQ"])
    q = n.flop(kind, n.ins[:1] if kind == "d" else n.ins[:2], None if kind == "sr" else "CLK")
    n.g("buf", q, out="Q")
    n.g("not", q, out="NQ")
    return n


def _counter():
    """74HC161: 4 bits, counts on the rising clock, loads when LOAD is low, clears at once when CLR is low."""
    n = Logic(["CLR", "CLK", "A", "B", "C", "D", "ENP", "LOAD", "ENT"], ["QA", "QB", "QC", "QD", "RCO"])
    clear, load = n.g("not", "CLR"), n.g("not", "LOAD")
    carry, qs = n.g("and", "ENP", "ENT"), []
    for x in "ABCD":
        q = f"_q{x}"
        step = n.g("xor", q, carry)
        n.flop("d", [n.g("or", n.g("and", load, x), n.g("and", "LOAD", step))], "CLK", None, clear, q)
        n.g("buf", q, out=f"Q{x}")
        carry = n.g("and", carry, q)
        qs.append(q)
    n.g("and", "ENT", *qs, out="RCO")
    return n


def _decade():
    """CD4017: five flip-flops in a twisted ring, decoded to ten outputs."""
    n = Logic(["CLK", "EN", "RST"], [f"Q{i}" for i in range(10)] + ["CO"])
    clk = n.g("and", "CLK", n.g("not", "EN"))
    q, no = [f"_r{i}" for i in range(5)], [f"_n{i}" for i in range(5)]
    for i in range(5):
        n.g("not", q[i], out=no[i])
        n.flop("d", [no[4] if i == 0 else q[i - 1]], clk, None, "RST", q[i])
    for i in range(5):
        n.g("and", *((no[0], no[4]) if i == 0 else (q[i - 1], no[i])), out=f"Q{i}")
        n.g("and", *((q[0], q[4]) if i == 0 else (no[i - 1], q[i])), out=f"Q{i + 5}")
    n.g("buf", no[4], out="CO")
    return n


def _shift():
    """74HC595: bits shift in on SRCLK and appear on the outputs at RCLK. With OE high the outputs are taken as low."""
    n = Logic(["SER", "SRCLK", "RCLK", "SRCLR", "OE"], [f"Q{x}" for x in "ABCDEFGH"] + ["QH2"])
    clear, on, last = n.g("not", "SRCLR"), n.g("not", "OE"), "SER"
    for x in "ABCDEFGH":
        last = n.flop("d", [last], "SRCLK", None, clear)
        n.g("and", n.flop("d", [last], "RCLK"), on, out=f"Q{x}")
    n.g("buf", last, out="QH2")
    return n


def _shift_out():
    """74HC164: bits shift in on CLK and show at once."""
    n = Logic(["A", "B", "CLK", "CLR"], [f"Q{x}" for x in "ABCDEFGH"])
    clear, last = n.g("not", "CLR"), n.g("and", "A", "B")
    for x in "ABCDEFGH":
        last = n.flop("d", [last], "CLK", None, clear)
        n.g("buf", last, out=f"Q{x}")
    return n


def _shift_in():
    """74HC165: A to H load while LOAD is low, then shift out at QH, H first."""
    n = Logic(["LOAD", "CLK", "INH", "SER", *"ABCDEFGH"], ["QH", "NQH"])
    clk, load, last = n.g("or", "CLK", "INH"), n.g("not", "LOAD"), "SER"
    for x in "ABCDEFGH":
        last = n.flop("d", [last], clk, n.g("and", load, x), n.g("and", load, n.g("not", x)))
    n.g("buf", last, out="QH")
    n.g("not", last, out="NQH")
    return n


def _register():
    """74HC273: eight flip-flops with one clock and one clear."""
    n = Logic(["CLR", "CLK"] + [f"D{i}" for i in range(1, 9)], [f"Q{i}" for i in range(1, 9)])
    clear = n.g("not", "CLR")
    for i in range(1, 9):
        n.g("buf", n.flop("d", [f"D{i}"], "CLK", None, clear), out=f"Q{i}")
    return n


def _ripple(clk, clear, outs, n=None):
    """Counts falling edges; each stage clocks the next."""
    n = n or Logic([clk, clear], outs)
    for out in outs:
        q = f"_{out}"
        low = n.g("not", q)
        n.flop("d", [low], n.g("not", clk), None, clear, q)
        n.g("buf", q, out=out)
        clk = q
    return n


def _ripple2():
    n = Logic(["1CLK", "1CLR", "2CLK", "2CLR"], [f"{i}Q{x}" for i in "12" for x in "ABCD"])
    for i in "12":
        _ripple(f"{i}CLK", f"{i}CLR", [f"{i}Q{x}" for x in "ABCD"], n)
    return n


def _decoder(op="nand"):
    n = Logic(["A", "B", "C", "G1", "G2A", "G2B"], [f"Y{i}" for i in range(8)])
    low = {x: n.g("not", x) for x in "ABC"}
    on = n.g("and", "G1", n.g("not", "G2A"), n.g("not", "G2B"))
    for i in range(8):
        n.g(op, on, *(x if i >> k & 1 else low[x] for k, x in enumerate("ABC")), out=f"Y{i}")
    return n


SEGMENTS = ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "fgcde", "abc", "abcdefg", "abcfg")


def _seven():
    """CD4511: a binary digit to a seven-segment display. LT low lights everything, BI low darkens it, LE high holds the digit."""
    n = Logic(["A", "B", "C", "D", "LT", "BI", "LE"], list("abcdefg"))
    follow, test = n.g("not", "LE"), n.g("not", "LT")
    high = {x: n.flop("latch", [x], follow) for x in "ABCD"}
    low = {x: n.g("not", q) for x, q in high.items()}
    digit = [n.g("and", *(high[x] if i >> k & 1 else low[x] for k, x in enumerate("ABCD"))) for i in range(10)]
    for s in "abcdefg":
        n.g("or", n.g("and", "BI", n.g("or", *(digit[i] for i in range(10) if s in SEGMENTS[i]))), test, out=s)
    return n


def _mux():
    n = Logic(["SEL", "G"] + [f"{i}{x}" for i in range(1, 5) for x in "AB"], [f"{i}Y" for i in range(1, 5)])
    on, a = n.g("not", "G"), n.g("not", "SEL")
    for i in range(1, 5):
        n.g("or", n.g("and", on, a, f"{i}A"), n.g("and", on, "SEL", f"{i}B"), out=f"{i}Y")
    return n


def _adder():
    n = Logic([f"{x}{i}" for i in range(1, 5) for x in "AB"] + ["C0"], [f"S{i}" for i in range(1, 5)] + ["C4"])
    c = "C0"
    for i in range(1, 5):
        a, b = f"A{i}", f"B{i}"
        half = n.g("xor", a, b)
        n.g("xor", half, c, out=f"S{i}")
        c = n.g("or", n.g("and", a, b), n.g("and", half, c), out="C4" if i == 4 else None)
    return n


CHIPS = {"74HC00": lambda: _quad("nand"), "74HC02": lambda: _quad("nor"), "74HC08": lambda: _quad("and"), "74HC32": lambda: _quad("or"), "74HC86": lambda: _quad("xor"), "74HC04": _hex,
         "74HC14": lambda: _hex(True), "74HC74": _dff2, "74HC73": _jk2, "74HC161": _counter, "74HC595": _shift, "74HC138": _decoder, "74HC157": _mux, "74HC283": _adder,
         "74HC164": _shift_out, "74HC165": _shift_in, "74HC238": lambda: _decoder("and"), "74HC273": _register, "74HC393": _ripple2, "CD4013": lambda: _dff2(False),
         "CD4040": lambda: _ripple("CLK", "RST", [f"Q{i}" for i in range(1, 13)]), "CD4017": _decade, "CD4511": _seven, **{op: functools.partial(_gate, op) for op in OPS},
         **{f"{op}{k}": functools.partial(_gate, op, k) for op in ("and", "or", "nand", "nor", "xor") for k in (3, 4, 8, 13)},
         **{f"{op}{k}_schmitt": functools.partial(_gate, op, k or 2, True) for op, k in (("nand", ""), ("nand", 4), ("not", ""), ("buf", ""))}, "dff": lambda: _one("d"), "jkff": lambda: _one("jk"), "srlatch": lambda: _one("sr")}


@functools.lru_cache(maxsize=256)
def chip(what: str) -> Logic:
    """what: the name of a stock chip, or the gates of one designed in Atlas, as pack writes them."""
    return unpack(what) if "\n" in what else CHIPS[what]()


def pack(n: Logic) -> str:
    """As it is kept in the design file. A gate is "out op in in", a flip-flop "reg q kind clock set reset in in" with - for what it lacks."""
    return "\n".join([" ".join(("in", *n.ins)), " ".join(("out", *n.outs)), *(" ".join((out, op, *ins)) for op, ins, out in n.gates),
                      *(" ".join(("reg", q, kind, *(x or "-" for x in (clk, s, r)), *ins)) for kind, ins, clk, s, r, q in n.flops)])


def unpack(text: str) -> Logic:
    (_, *ins), (_, *outs), *rows = (row.split() for row in text.split("\n"))
    n = Logic(ins, outs)
    for row in rows:
        if row[0] == "reg" and len(row) > 6 and row[2] in ("d", "jk", "latch", "sr"):
            _, q, kind, clk, s, r, *into = row
            n.flops.append((kind, tuple(into), *(None if x == "-" else x for x in (clk, s, r)), q))
        elif len(row) > 2 and row[1] in OPS:
            n.gates.append((row[1], tuple(row[2:]), row[0]))
        else:
            raise ValueError(f"unknown gate {' '.join(row)!r}")
    return n


# ---- truth tables

def simplify(names: list[str], ones: list[int]) -> str:
    """The shortest and/or form of a truth table, by Quine and McCluskey. Row 0 has every input low; the first name is the highest bit."""
    n = len(names)
    if not ones:
        return "0"
    if len(ones) == 2 ** n:
        return "1"
    groups, primes = {(m, 0) for m in ones}, set()
    while groups:
        used, bigger = set(), set()
        for a, da in groups:
            for bit in range(n):
                b = (a ^ 1 << bit, da)
                if not da >> bit & 1 and b in groups:
                    used |= {(a, da), b}
                    bigger.add((a & ~(1 << bit), da | 1 << bit))
        primes |= groups - used
        groups = bigger
    covers = {p: {m for m in ones if m & ~p[1] == p[0]} for p in primes}
    left, chosen = set(ones), []
    for m in ones:
        only = [p for p in primes if m in covers[p]]
        if len(only) == 1 and only[0] not in chosen:
            chosen.append(only[0])
            left -= covers[only[0]]
    while left:
        best = max(sorted(primes), key=lambda p: (len(covers[p] & left), bin(p[1]).count("1")))
        chosen.append(best)
        left -= covers[best]
    term = lambda p: " and ".join(names[n - 1 - k] if p[0] >> k & 1 else f"not {names[n - 1 - k]}" for k in reversed(range(n)) if not p[1] >> k & 1)
    terms = sorted(term(p) for p in chosen)
    return " or ".join(f"({t})" if " and " in t and len(terms) > 1 else t for t in terms)
