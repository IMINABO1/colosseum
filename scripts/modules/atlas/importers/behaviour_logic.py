"""Logic families: what each type number does, by the numbers of its pins, with outputs that can let go or that only pull down."""
from __future__ import annotations

import re

from ..elec.logic import SEGMENTS, Logic, chip, pack
from .behaviour import Known, Leg, Part, _tie
from .behaviour_blocks import bare, contact, load, supply


class Net(Logic):
    """Gates by name. An output is given with drive, and may be one that lets go (when is the signal that turns it on) or one that only pulls down."""

    def __init__(self):
        super().__init__([], [])
        self.driven: dict[str, tuple] = {}

    def no(self, a): return self.g("not", a)
    def all(self, *a): return self.g("and", *a) if len(a) > 1 else a[0]
    def any(self, *a): return self.g("or", *a) if len(a) > 1 else a[0]
    def odd(self, *a): return self.g("xor", *a)
    def pick(self, sel, low, high): return self.any(self.all(self.no(sel), low), self.all(sel, high))
    def eq(self, a, b): return self.g("xnor", a, b)

    def code(self, bits, count) -> list[str]:
        """One signal for each number that bits, lowest first, can stand for."""
        low = [self.no(b) for b in bits]
        return [self.all(*(b if i >> k & 1 else n for k, (b, n) in enumerate(zip(bits, low)))) for i in range(count)]

    def drive(self, out, sig, when=None, open_=False):
        self.driven[out] = (sig, when, open_)

    def reg(self, d, clk, clear=None, preset=None, hold=None) -> str:
        """A D flip-flop on the rising clock. clear and preset work when high; hold keeps what it has."""
        q = f"_q{self.k + 1}"
        return self.flop("d", [self.pick(hold, d, q) if hold else d], clk, preset, clear, q)

    def count(self, clk, *, load=None, now=None, data=None, clear=None, wipe=None, go="1", down="0", ten="0") -> tuple[list[str], str, str]:
        """Four bits that step on the rising clock while go is high. load and wipe wait for the clock, now and clear don't.
        Returns the bits, and whether they are at the end when going up and when going down."""
        q = [f"_c{self.k}{x}" for x in "abcd"]
        n, up, two = [self.no(x) for x in q], self.no(down), self.no(ten)
        nine, some = self.all(q[3], q[0]), self.any(*q)
        rise = [up, self.all(up, q[0], self.any(two, n[3])), self.all(up, q[0], q[1]), self.all(up, self.any(self.all(q[0], q[1], q[2]), self.all(ten, nine)))]
        fall = [down, self.all(down, n[0], self.any(two, some)), self.all(down, n[0], n[1], self.any(two, some)), self.all(down, n[0], n[1], n[2])]
        for i in range(4):
            d = self.odd(q[i], self.all(go, self.any(rise[i], fall[i])))
            if load:
                d = self.pick(load, d, data[i])
            if wipe:
                d = self.all(self.no(wipe), d)
            set_, reset = None, clear
            if now:
                free = self.no(clear) if clear else "1"
                set_, reset = self.all(now, data[i], free), self.any(self.all(now, self.no(data[i])), *([clear] if clear else []))
            self.flop("d", [d], clk, set_, reset, q[i])
        return q, self.any(self.all(ten, nine), self.all(two, *q)), self.no(some)

    def ripple(self, clk, stages, clear=None, now=None, data=None, start=()) -> list[str]:
        """Each stage flips when the one before falls."""
        out = []
        for i in range(stages):
            q = f"_r{self.k + 1}"
            set_ = self.all(now, data[i]) if now else None
            reset = self.any(*([clear] if clear else []), *([self.all(now, self.no(data[i]))] if now else [])) if clear or now else None
            self.flop("d", [self.no(q)], self.no(clk), set_, reset, q)
            out.append(q)
            clk = q
        return out


# ---- chips: type numbers | pins in order | what they do. Pins starting with - are not used.
CHIPS: dict[str, list] = {}


def pins(types: str, order: str):
    def keep(make):
        for t in types.split():
            CHIPS.setdefault(t, []).append((order.split(), make))
        return make
    return keep


def _buffers(groups: str, flip=False):
    """groups: "enable:in>out,in>out ..." with ~ before an enable that works when low."""
    def make(n):
        for group in groups.split():
            when, pairs = group.split(":")
            on = n.no(when[1:]) if when[0] == "~" else when
            for a, y in (p.split(">") for p in pairs.split(",")):
                n.drive(y, n.no(a) if flip else a, on)
    return make


_244_ways = ",".join(f"A{i}>Z{i}" for i in range(1, 5)), ",".join(f"A{i}>Z{i}" for i in range(5, 9))
_244 = "1G A1 Z8 A2 Z7 A3 Z6 A4 Z5 GND A5 Z4 A6 Z3 A7 Z2 A8 Z1 2G VCC"
pins("244 40244", _244)(_buffers(f"~1G:{_244_ways[0]} ~2G:{_244_ways[1]}"))
pins("240 40240", _244)(_buffers(f"~1G:{_244_ways[0]} ~2G:{_244_ways[1]}", True))
pins("241", _244)(_buffers(f"~1G:{_244_ways[0]} 2G:{_244_ways[1]}"))


def _both_low(flip):
    def make(n):
        on = n.g("nor", "G1", "G2")
        for i in range(1, 9):
            n.drive(f"Y{i}", n.no(f"A{i}") if flip else f"A{i}", on)
    return make


_541 = "G1 A1 A2 A3 A4 A5 A6 A7 A8 GND Y8 Y7 Y6 Y5 Y4 Y3 Y2 Y1 G2 VCC"
pins("541", _541)(_both_low(False))
pins("540", _541)(_both_low(True))
_465 = "G1 A1 Y1 A2 Y2 A3 Y3 A4 Y4 GND Y5 A5 Y6 A6 Y7 A7 Y8 A8 G2 VCC"
pins("465", _465)(_both_low(False))
pins("466", _465)(_both_low(True))
pins("467", _465)(_buffers("~G1:A1>Y1,A2>Y2,A3>Y3,A4>Y4 ~G2:A5>Y5,A6>Y6,A7>Y7,A8>Y8"))
_125 = "1G 1A 1Y 2G 2A 2Y GND 3Y 3A 3G 4Y 4A 4G VCC"
pins("125 425", _125)(_buffers(" ".join(f"~{i}G:{i}A>{i}Y" for i in "1234")))
pins("126 426", _125)(_buffers(" ".join(f"{i}G:{i}A>{i}Y" for i in "1234")))
_365 = "G1 A1 Y1 A2 Y2 A3 Y3 GND Y4 A4 Y5 A5 Y6 A6 G2 VCC"
for _t, _flip in (("365", False), ("366", True)):
    pins(_t, _365)(lambda n, flip=_flip: [n.drive(f"Y{i}", n.no(f"A{i}") if flip else f"A{i}", on) for on in [n.g("nor", "G1", "G2")] for i in range(1, 7)])
for _t, _flip in (("367", False), ("368", True)):
    pins(_t, _365)(_buffers("~G1:A1>Y1,A2>Y2,A3>Y3,A4>Y4 ~G2:A5>Y5,A6>Y6", _flip))
pins("1G125", "G A GND Y VCC")(_buffers("~G:A>Y"))
pins("1G126", "G A GND Y VCC")(_buffers("G:A>Y"))
pins("1G240", "G A GND Y VCC")(_buffers("~G:A>Y", True))
_2G = "1G 1A 2Y GND 2A 1Y 2G VCC"
pins("2G125", _2G)(_buffers("~1G:1A>1Y ~2G:2A>2Y"))
pins("2G126", _2G)(_buffers("1G:1A>1Y 2G:2A>2Y"))
pins("2G240", _2G)(_buffers("~1G:1A>1Y ~2G:2A>2Y", True))
pins("2G241", _2G)(_buffers("~1G:1A>1Y 2G:2A>2Y"))
pins("1G18", "S GND A Y0 VCC Y1")(lambda n: (n.drive("Y0", "A", n.no("S")), n.drive("Y1", "A", "S")))


def _trans(flip=False, open_=False, both=False):
    """Transceivers. With one direction pin, A goes to B when it is high; with two enables, each way has its own."""
    def make(n):
        ab, ba = ("DIR", n.no("G")) if both else (n.all("DIR", n.no("G")), n.g("nor", "DIR", "G"))
        for i in range(1, 9):
            for a, y, on in ((f"A{i}", f"B{i}", ab), (f"B{i}", f"A{i}", ba)):
                n.drive(y, n.no(a) if flip else a, on, open_)
    return make


_245 = "DIR A1 A2 A3 A4 A5 A6 A7 A8 GND B8 B7 B6 B5 B4 B3 B2 B1 G VCC"
pins("245 645 40245", _245)(_trans())
pins("640", _245)(_trans(True))
pins("641", _245)(_trans(False, True))
pins("642", _245)(_trans(True, True))
pins("620", _245)(_trans(True, False, True))
pins("623", _245)(_trans(False, False, True))
pins("621", _245)(_trans(False, True, True))
pins("622", _245)(_trans(True, True, True))


def _quad_bus(flip):
    def make(n):
        ab, ba = n.no("GAB"), "GBA"
        for i in "1234":
            n.drive(f"B{i}", n.no(f"A{i}") if flip else f"A{i}", ab)
            n.drive(f"A{i}", n.no(f"B{i}") if flip else f"B{i}", ba)
    return make


_243 = "GAB - A1 A2 A3 A4 GND B4 B3 B2 B1 - GBA VCC"
pins("242", _243)(_quad_bus(True))
pins("243", _243)(_quad_bus(False))


def _stored(kind, tri=True):
    def make(n):
        on = n.no("G") if tri else None
        for i in range(1, 9):
            n.drive(f"Q{i}", n.flop(kind, [f"D{i}"], "CK"), on)
    return make


_373 = "G Q1 D1 D2 Q2 Q3 D3 D4 Q4 GND CK Q5 D5 D6 Q6 Q7 D7 D8 Q8 VCC"
_573 = "G D1 D2 D3 D4 D5 D6 D7 D8 GND CK Q8 Q7 Q6 Q5 Q4 Q3 Q2 Q1 VCC"
for _t, _order, _kind in (("373 40373", _373, "latch"), ("374 40374", _373, "d"), ("573", _573, "latch"), ("574", _573, "d")):
    pins(_t, _order)(_stored(_kind))
pins("1G373", "CK GND D Q VCC G")(lambda n: n.drive("Q", n.flop("latch", ["D"], "CK"), n.no("G")))
pins("1G374", "CK GND D Q VCC G")(lambda n: n.drive("Q", n.flop("d", ["D"], "CK"), n.no("G")))


def _registers(count, keep=False, clear=False, both=False):
    def make(n):
        r = n.no("G") if clear else None
        for i in range(1, count + 1):
            q = n.reg(f"D{i}", "CK", r, hold="G" if keep else None)
            n.drive(f"Q{i}", q)
            if both:
                n.drive(f"N{i}", n.no(q))
    return make


pins("377", "G Q1 D1 D2 Q2 Q3 D3 D4 Q4 GND CK Q5 D5 D6 Q6 Q7 D7 D8 Q8 VCC")(_registers(8, keep=True))
_174 = "G Q1 D1 D2 Q2 D3 Q3 GND CK Q4 D4 Q5 D5 D6 Q6 VCC"
_175 = "G Q1 N1 D1 D2 N2 Q2 GND CK Q3 N3 D3 D4 N4 Q4 VCC"
pins("378", _174)(_registers(6, keep=True))
pins("174 40174 4174", _174)(_registers(6, clear=True))
pins("379", _175)(_registers(4, keep=True, both=True))
pins("175 40175 4175", _175)(_registers(4, clear=True, both=True))


@pins("173", "M N Q1 Q2 Q3 Q4 CK GND G1 G2 D4 D3 D2 D1 CLR VCC")
def _173(n):
    hold, on = n.any("G1", "G2"), n.g("nor", "M", "N")
    for i in "1234":
        n.drive(f"Q{i}", n.reg(f"D{i}", "CK", "CLR", hold=hold), on)


def _latches(order):
    def make(n):
        for i in "1234":
            q = n.flop("latch", [f"D{i}"], "E12" if i in "12" else "E34")
            n.drive(f"Q{i}", q)
            if f"N{i}" in order:
                n.drive(f"N{i}", n.no(q))
    return make


for _t, _order in (("75", "N1 D1 D2 E34 VCC D3 D4 N4 Q4 Q3 N3 GND E12 N2 Q2 Q1"), ("375", "D1 N1 Q1 E12 Q2 N2 D2 GND D3 N3 Q3 E34 Q4 N4 D4 VCC"), ("77", "D1 D2 E34 VCC D3 D4 - Q4 Q3 - GND E12 Q2 Q1")):
    pins(_t, _order)(_latches(_order))


# ---- flip-flops

def _jk(rising=False, low=True, k_low=False, shared=(), without=()):
    """low: set and clear work when low. shared: signals that both halves have."""
    def make(n):
        pin = lambda i, x: x if x in shared else f"{i}{x}"
        act = lambda i, x: None if x in without else n.no(pin(i, x)) if low else pin(i, x)
        for i in "12":
            c, s, r = pin(i, "C"), act(i, "S"), act(i, "R")
            both = n.all(s, r) if s and r else None
            q = n.flop("jk", [f"{i}J", n.no(f"{i}K") if k_low else f"{i}K"], c if rising else n.no(c), n.all(s, n.no(r)) if both else s, r)
            n.drive(f"{i}Q", n.any(q, both) if both else q)
            n.drive(f"{i}N", n.any(n.no(q), both) if both else n.no(q))
    return make


pins("107", "1J 1N 1Q 1K 2Q 2N GND 2J 2C 2R 2K 1C 1R VCC")(_jk(without="S"))
pins("109", "1R 1J 1K 1C 1S 1Q 1N GND 2N 2Q 2S 2C 2K 2J 2R VCC")(_jk(rising=True, k_low=True))
pins("112", "1C 1K 1J 1S 1Q 1N 2N GND 2Q 2S 2J 2K 2C 2R 1R VCC")(_jk())
pins("113", "1C 1K 1J 1S 1Q 1N GND 2N 2Q 2S 2J 2K 2C VCC")(_jk(without="R"))
pins("114", "R 1K 1J 1S 1Q 1N GND 2N 2Q 2S 2J 2K C VCC")(_jk(shared="CR"))
pins("76", "1C 1S 1R 1J VCC 2C 2S 2R 2J 2N 2Q 2K GND 1N 1Q 1K")(_jk())
pins("78", "C 1S 1J VCC R 2S 2K 2Q 2N 2J GND 1N 1Q 1K")(_jk(shared="CR"))
pins("4027", "1Q 1N 1C 1R 1K 1J 1S GND 2S 2J 2K 2R 2C 2N 2Q VCC")(_jk(rising=True, low=False))


def _gated_jk(flip):
    def make(n):
        j = n.all("J1", "J2", n.no("J3") if flip else "J3")
        k = n.all("K1", "K2", n.no("K3") if flip else "K3")
        q = n.flop("jk", [j, k], "CK", "S", n.all("R", n.no("S")))
        n.drive("Q", q)
        n.drive("N", n.no(q))
    return make


pins("4095", "- R J1 J2 J3 N GND Q K3 K2 K1 CK S VCC")(_gated_jk(False))
pins("4096", "- R J1 J2 J3 N GND Q K3 K2 K1 CK S VCC")(_gated_jk(True))


def _ds(*halves):
    """halves: (D, clock, preset, clear, Q, Q inverted), with - for none. Preset and clear work when low."""
    def make(n):
        for d, c, s, r, q, nq in halves:
            s, r = (None if x == "-" else n.no(x) for x in (s, r))
            both = n.all(s, r) if s and r else None
            bit = n.flop("d", [d], c, n.all(s, n.no(r)) if both else s, r)
            if q != "-":
                n.drive(q, n.any(bit, both) if both else bit)
            if nq != "-":
                n.drive(nq, n.any(n.no(bit), both) if both else n.no(bit))
    return make


pins("1G74 2G74", "C D N GND Q R S VCC")(_ds(("D", "C", "S", "R", "Q", "N")))
pins("1G79", "D C GND Q VCC")(_ds(("D", "C", "-", "-", "Q", "-")))
pins("1G80", "D C GND N VCC")(_ds(("D", "C", "-", "-", "-", "N")))
pins("2G79", "1C 1D 2Q GND 2C 2D 1Q VCC")(_ds(("1D", "1C", "-", "-", "1Q", "-"), ("2D", "2C", "-", "-", "2Q", "-")))
pins("2G80", "1C 1D 2N GND 2C 2D 1N VCC")(_ds(("1D", "1C", "-", "-", "-", "1N"), ("2D", "2C", "-", "-", "-", "2N")))
pins("1G175", "C GND D Q VCC R")(_ds(("D", "C", "-", "R", "Q", "-")))


@pins("279", "1R 1S 1T 1Q 2R 2S 2Q GND 3Q 3R 3S 3T 4Q 4R 4S VCC")
def _279(n):
    for i in "1234":
        s = n.g("nand", f"{i}S", f"{i}T") if i in "13" else n.no(f"{i}S")
        n.drive(f"{i}Q", n.flop("sr", [s, n.all(n.no(f"{i}R"), n.no(s))], None))


@pins("4043", "Q4 Q1 R1 S1 EN S2 R2 GND Q2 Q3 S3 R3 - R4 S4 VCC")
def _4043(n):
    for i in "1234":
        n.drive(f"Q{i}", n.flop("sr", [f"S{i}", n.all(f"R{i}", n.no(f"S{i}"))], None), "EN")


@pins("4044", "Q4 - S1 R1 EN R2 S2 GND Q2 Q3 R3 S3 Q1 R4 S4 VCC")
def _4044(n):
    for i in "1234":
        r = n.no(f"R{i}")
        n.drive(f"Q{i}", n.flop("sr", [n.all(n.no(f"S{i}"), n.no(r)), r], None), "EN")


@pins("4042", "Q4 Q1 N1 D1 CK PO D2 GND N2 Q2 Q3 N3 D3 D4 N4 VCC")
def _4042(n):
    follow = n.eq("CK", "PO")
    for i in "1234":
        q = n.flop("latch", [f"D{i}"], follow)
        n.drive(f"Q{i}", q)
        n.drive(f"N{i}", n.no(q))


@pins("4508", "1R 1E 1G 1D0 1Q0 1D1 1Q1 1D2 1Q2 1D3 1Q3 GND 2R 2E 2G 2D0 2Q0 2D1 2Q1 2D2 2Q2 2D3 2Q3 VCC")
def _4508(n):
    for h in "12":
        on, free = n.no(f"{h}G"), n.no(f"{h}R")
        for i in "0123":
            n.drive(f"{h}Q{i}", n.flop("latch", [n.all(f"{h}D{i}", free)], n.any(f"{h}E", f"{h}R")), on)


# ---- decoders, selectors, encoders

def _to_lines(bits, outs, flip, on=(), off=(), open_=False, hold=None, first=0):
    """The output with the number at bits goes high, or low if flip. on and off: pins that must be high and low."""
    def make(n):
        src = [n.flop("latch", [b], n.no(hold) if hold != "ELI" else "EL") for b in bits.split()] if hold else bits.split()
        go = [*on, *(n.no(x) for x in off)]
        for y, sig in zip(outs.split(), n.code(src, 2 ** len(src))):
            sig = n.all(sig, *go) if go else sig
            n.drive(y, n.no(sig) if flip else sig, None, open_)
    return make


_138 = "A B C GA GB G1 Y7 GND Y6 Y5 Y4 Y3 Y2 Y1 Y0 VCC"
_Y8, _Y16 = " ".join(f"Y{i}" for i in range(8)), " ".join(f"Y{i}" for i in range(16))
pins("138", _138)(_to_lines("A B C", _Y8, True, ["G1"], ["GA", "GB"]))
pins("238", _138)(_to_lines("A B C", _Y8, False, ["G1"], ["GA", "GB"]))
pins("137", _138)(_to_lines("A B C", _Y8, True, ["G1"], ["GB"], hold="GA"))
pins("237", _138)(_to_lines("A B C", _Y8, False, ["G1"], ["GB"], hold="GA"))
_154 = "Y0 Y1 Y2 Y3 Y4 Y5 Y6 Y7 Y8 Y9 Y10 GND Y11 Y12 Y13 Y14 Y15 G1 G2 D C B A VCC"
pins("154", _154)(_to_lines("A B C D", _Y16, True, off=["G1", "G2"]))
pins("159", _154)(_to_lines("A B C D", _Y16, True, off=["G1", "G2"], open_=True))
_42 = "Y0 Y1 Y2 Y3 Y4 Y5 Y6 GND Y7 Y8 Y9 D C B A VCC"
_Y10 = " ".join(_Y16.split()[:10])
pins("42", _42)(_to_lines("A B C D", _Y10, True))
pins("45 145 445", _42)(_to_lines("A B C D", _Y10, True, open_=True))
pins("141", "Y8 Y9 A D VCC B C Y2 Y3 Y7 Y6 GND Y4 Y5 Y1 Y0")(_to_lines("A B C D", _Y10, True, open_=True))
pins("4028", "Y4 Y2 Y0 Y7 Y9 Y5 Y6 GND Y8 A D C B Y1 Y3 VCC")(_to_lines("A B C D", _Y10, False))
_4514 = "EL A B Y7 Y6 Y5 Y4 Y3 Y1 Y2 Y0 GND Y13 Y12 Y15 Y14 Y9 Y8 Y11 Y10 C D G VCC"
pins("4514", _4514)(_to_lines("A B C D", _Y16, False, off=["G"], hold="ELI"))
pins("4515", _4514)(_to_lines("A B C D", _Y16, True, off=["G"], hold="ELI"))


def _two_to_four(flip):
    def make(n):
        for h in "12":
            _to_lines(f"{h}A {h}B", " ".join(f"{h}Y{i}" for i in range(4)), flip, off=[f"{h}G"])(n)
    return make


_139 = "1G 1A 1B 1Y0 1Y1 1Y2 1Y3 GND 2Y3 2Y2 2Y1 2Y0 2B 2A 2G VCC"
pins("139 4556", _139)(_two_to_four(True))
pins("239 4555", _139)(_two_to_four(False))
pins("1G139", "A B Y3 GND Y2 Y1 Y0 VCC")(_to_lines("A B", "Y0 Y1 Y2 Y3", True))
pins("1G19", "A GND G Y1 VCC Y0")(_to_lines("A", "Y0 Y1", True, off=["G"]))


def _155(open_):
    def make(n):
        a, b = n.all("C1", n.no("G1")), n.g("nor", "C2", "G2")
        for i, sig in enumerate(n.code(["A", "B"], 4)):
            n.drive(f"1Y{i}", n.g("nand", a, sig), None, open_)
            n.drive(f"2Y{i}", n.g("nand", b, sig), None, open_)
    return make


_155p = "C1 G1 B 1Y3 1Y2 1Y1 1Y0 GND 2Y0 2Y1 2Y2 2Y3 A G2 C2 VCC"
pins("155", _155p)(_155(False))
pins("156", _155p)(_155(True))


def _select8(tri=False, only_low=False):
    def make(n):
        y = n.any(*(n.all(sig, f"D{i}") for i, sig in enumerate(n.code(["A", "B", "C"], 8))))
        on = None if only_low else n.no("G")
        if not tri and on:
            y = n.all(y, on)
        if not only_low:
            n.drive("Y", y, on if tri else None)
        n.drive("W", n.no(y), on if tri else None)
    return make


_151 = "D3 D2 D1 D0 Y W G GND C B A D7 D6 D5 D4 VCC"
pins("151", _151)(_select8())
pins("251", _151)(_select8(True))
pins("152", "D4 D3 D2 D1 D0 W GND C B A D7 D6 D5 VCC")(_select8(only_low=True))


@pins("4512", "D0 D1 D2 D3 D4 D5 D6 GND D7 INH A B C Y G VCC")
def _4512(n):
    y = n.any(*(n.all(sig, f"D{i}") for i, sig in enumerate(n.code(["A", "B", "C"], 8))))
    n.drive("Y", n.all(y, n.no("INH")), n.no("G"))


def _select4(tri=False, flip=False):
    def make(n):
        code = n.code(["A", "B"], 4)
        for h in "12":
            y, on = n.any(*(n.all(sig, f"{h}C{i}") for i, sig in enumerate(code))), n.no(f"{h}G")
            y = y if tri else n.all(y, on)
            n.drive(f"{h}Y", n.no(y) if flip else y, on if tri else None)
    return make


_153 = "1G B 1C3 1C2 1C1 1C0 1Y GND 2Y 2C0 2C1 2C2 2C3 A 2G VCC"
pins("153 4539", _153)(_select4())
pins("253", _153)(_select4(True))
pins("352", _153)(_select4(False, True))
pins("353", _153)(_select4(True, True))


@pins("4529", "1G 1C0 1C1 1C2 1C3 A B GND 2Y 1Y 2C3 2C2 2C1 2C0 2G VCC")
def _4529(n):
    code = n.code(["A", "B"], 4)
    for h in "12":
        n.drive(f"{h}Y", n.any(*(n.all(sig, f"{h}C{i}") for i, sig in enumerate(code))), f"{h}G")


def _select2(tri=False, flip=False):
    def make(n):
        on = n.no("G")
        for i in "1234":
            y = n.pick("S", f"{i}A", f"{i}B")
            y = y if tri else n.all(y, on)
            n.drive(f"{i}Y", n.no(y) if flip else y, on if tri else None)
    return make


_157 = "S 1A 1B 1Y 2A 2B 2Y GND 3Y 3B 3A 4Y 4B 4A G VCC"
for _t, _tri, _flip in (("157", False, False), ("158", False, True), ("257", True, False), ("258", True, True)):
    pins(_t, _157)(_select2(_tri, _flip))


@pins("2G157", "A B N GND Y S G VCC")
def _2g157(n):
    y = n.all(n.pick("S", "A", "B"), n.no("G"))
    n.drive("Y", y)
    n.drive("N", n.no(y))


def _picked(both):
    def make(n):
        for x in "ABCD":
            q = n.reg(n.pick("S", f"{x}0", f"{x}1"), "CK")
            n.drive(f"Q{x}", q)
            if both:
                n.drive(f"N{x}", n.no(q))
    return make


pins("398", "S QA NA A0 A1 B1 B0 NB QB GND CK QC NC C0 C1 D1 D0 ND QD VCC")(_picked(True))
pins("399", "S QA A0 A1 B1 B0 QB GND CK QC C0 C1 D1 D0 QD VCC")(_picked(False))


@pins("298", "B1 A1 A0 B0 C1 D1 D0 GND C0 S CK QD QC QB QA VCC")
def _298(n):
    clk = n.no("CK")
    for x in "ABCD":
        n.drive(f"Q{x}", n.reg(n.pick("S", f"{x}0", f"{x}1"), clk))


@pins("4019", "B3 A2 B2 A1 B1 A0 B0 GND SA Q0 Q1 Q2 Q3 SB A3 VCC")
def _4019(n):
    for i in "0123":
        n.drive(f"Q{i}", n.any(n.all("SA", f"A{i}"), n.all("SB", f"B{i}")))


@pins("147", "I4 I5 I6 I7 I8 C B GND A I9 I1 I2 I3 D - VCC")
def _147(n):
    top, above = {}, "0"
    for i in range(9, 0, -1):
        on = n.no(f"I{i}")
        top[i] = n.all(on, n.no(above))
        above = n.any(on, above)
    for k, y in enumerate("ABCD"):
        n.drive(y, n.g("nor", *(s for i, s in top.items() if i >> k & 1)))


def _encoder(tri):
    def make(n):
        go, top, above = n.no("EI"), {}, "0"
        for i in range(7, -1, -1):
            on = n.all(n.no(f"I{i}"), go)
            top[i] = n.all(on, n.no(above))
            above = n.any(on, above)
        for k, y in enumerate("ABC"):
            n.drive(y, n.g("nor", *(s for i, s in top.items() if i >> k & 1)), above if tri else None)
        n.drive("GS", n.no(above))
        n.drive("EO", n.g("nand", go, n.no(above)))
    return make


_148 = "I4 I5 I6 I7 EI C B GND A I0 I1 I2 I3 GS EO VCC"
pins("148", _148)(_encoder(False))
pins("348", _148)(_encoder(True))

SHOWN = {"tail": ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgcde", "abc", "abcdefg", "abcdfg"), "plain": SEGMENTS}
# What the 7447 kind shows for 10 to 14; 15 is dark.
ODD = ("deg", "cdg", "bfg", "adfg", "defg")


def _segments(shapes, flip, open_, odd=ODD, lamp="LT", ripple=True):
    def make(n):
        code = n.code(list("ABCD"), 15)
        dark = n.no("BI") if "BI" in n.given else "0"
        test = n.no(lamp) if lamp else "0"
        if ripple:
            zero = n.all(n.no("RBI"), code[0], n.no(test))
            if "RBO" in n.given:
                n.drive("RBO", n.no(zero))
            dark = n.any(dark, zero)
        for s in "abcdefg":
            lit = n.any(n.all(test, n.no(dark)), n.all(n.no(dark), n.any(*(code[i] for i, x in enumerate((*SHOWN[shapes], *odd)) if s in x))))
            n.drive(s, n.no(lit) if flip else lit, None, open_)
    return make


_47 = "B C LT {} RBI D A GND e d c b a g f VCC"
for _t, _shapes, _flip, _open in (("46 47", "plain", True, True), ("246 247 447", "tail", True, True), ("48", "plain", False, "pulled"), ("248", "tail", False, "pulled"), ("249", "tail", False, True)):
    for _pin in ("BI", "RBO"):
        pins(_t, _47.format(_pin))(_segments(_shapes, _flip, _open))
pins("347", _47.format("BI"))(_segments("plain", True, True))
pins("49", "B C BI D A e GND d c b a g f VCC")(_segments("plain", False, True, lamp=None, ripple=False))


@pins("4543", "LD C B D A PH BL GND a b c d e g f VCC")
def _4543(n):
    code = n.code([n.flop("latch", [x], "LD") for x in "ABCD"], 10)
    for s in "abcdefg":
        lit = n.all(n.no("BL"), n.any(*(code[i] for i, x in enumerate(SHOWN["tail"]) if s in x)))
        n.drive(s, n.odd(lit, "PH"))


# ---- sums and comparisons

def _add(n, a, b, c, sums, carry):
    for x, y, s in zip(a, b, sums):
        half = n.odd(x, y)
        n.drive(s, n.odd(half, c))
        c = n.any(n.all(x, y), n.all(half, c))
    n.drive(carry, c)


for _t, _order in (("83", "A4 S3 A3 B3 VCC S2 B2 A2 S1 A1 B1 GND C0 C4 S4 B4"), ("283", "S2 B2 A2 S1 A1 B1 C0 GND C4 S4 B4 A4 S3 A3 B3 VCC"), ("4008", "A4 B3 A3 B2 A2 B1 A1 GND C0 S1 S2 S3 S4 C4 B4 VCC")):
    pins(_t, _order)(lambda n: _add(n, ["A1", "A2", "A3", "A4"], ["B1", "B2", "B3", "B4"], "C0", ["S1", "S2", "S3", "S4"], "C4"))


def _compare(n, bits) -> tuple[str, str]:
    """Whether P is above Q, and whether they are the same."""
    above, same = "0", "1"
    for i in sorted(bits, reverse=True):
        above = n.any(above, n.all(same, f"P{i}", n.no(f"Q{i}")))
        same = n.all(same, n.eq(f"P{i}", f"Q{i}"))
    return above, same


@pins("85", "Q3 IL IE IG OG OE OL GND Q0 P0 Q1 P1 P2 Q2 P3 VCC")
def _85(n):
    above, same = _compare(n, range(4))
    n.drive("OG", n.any(above, n.all(same, n.g("nor", "IL", "IE"))))
    n.drive("OL", n.any(n.g("nor", above, same), n.all(same, n.g("nor", "IG", "IE"))))
    n.drive("OE", n.all(same, "IE"))


@pins("4585", "Q2 P2 OE IG IL IE P1 GND Q1 P0 Q0 OL OG Q3 P3 VCC")
def _4585(n):
    above, same = _compare(n, range(4))
    n.drive("OG", n.any(above, n.all(same, "IG", n.g("nor", "IL", "IE"))))
    n.drive("OL", n.any(n.g("nor", above, same), n.all(same, "IL")))
    n.drive("OE", n.all(same, "IE"))


_688 = "G P0 Q0 P1 Q1 P2 Q2 P3 Q3 GND P4 Q4 P5 Q5 P6 Q6 P7 Q7 E VCC"
pins("688", _688)(lambda n: n.drive("E", n.g("nand", _compare(n, range(8))[1], n.no("G"))))


def _682(open_, gated=False):
    def make(n):
        above, same = _compare(n, range(8))
        if gated:
            same, above = n.all(same, n.no("G1")), n.all(above, n.no("G2"))
        n.drive("AB", n.no(above), None, open_)
        n.drive("E", n.no(same), None, open_)
    return make


pins("682 684", _688.replace("G ", "AB ", 1))(_682(False))


@pins("280", "D7 D8 - D9 EV OD GND D1 D2 D3 D4 D5 D6 VCC")
def _280(n):
    odd = n.odd(*(f"D{i}" for i in range(1, 10)))
    n.drive("OD", odd)
    n.drive("EV", n.no(odd))


# ---- counters

def _sync(ten, at_once):
    def make(n):
        clear = n.no("CLR")
        q, top, _ = n.count("CK", load=n.no("LD"), data=["A", "B", "C", "D"], go=n.all("P", "T"), ten="1" if ten else "0", **{"clear" if at_once else "wipe": clear})
        for x, s in zip("ABCD", q):
            n.drive(f"Q{x}", s)
        n.drive("CO", n.all("T", top))
    return make


_161 = "CLR CK A B C D P GND LD T QD QC QB QA CO VCC"
for _t, _ten, _now in (("160 40160 4160", True, True), ("161 40161 4161", False, True), ("162 40162 4162", True, False), ("163 40163 4163", False, False)):
    pins(_t, _161)(_sync(_ten, _now))


def _updown(ten):
    def make(n):
        down = n.no("UD")
        q, top, bottom = n.count("CK", load=n.no("LD"), data=["A", "B", "C", "D"], go=n.g("nor", "P", "T"), down=down, ten="1" if ten else "0")
        for x, s in zip("ABCD", q):
            n.drive(f"Q{x}", s)
        n.drive("CO", n.g("nand", n.no("T"), n.any(n.all("UD", top), n.all(down, bottom))))
    return make


_169 = "UD CK A B C D P GND LD T QD QC QB QA CO VCC"
pins("168 668", _169)(_updown(True))
pins("169 669", _169)(_updown(False))


def _191(ten):
    def make(n):
        go = n.no("G")
        q, top, bottom = n.count("CK", now=n.no("LD"), data=["A", "B", "C", "D"], go=go, down="DU", ten="1" if ten else "0")
        for x, s in zip("ABCD", q):
            n.drive(f"Q{x}", s)
        end = n.any(n.all(n.no("DU"), top), n.all("DU", bottom))
        n.drive("MX", end)
        n.drive("RC", n.g("nand", end, go, n.no("CK")))
    return make


pins("190", "B QB QA G DU QC QD GND D C LD MX RC CK A VCC")(_191(True))
pins("191", "B QB QA G DU QC QD GND D C LD MX RC CK A VCC")(_191(False))


def _193(ten):
    def make(n):
        up, down = n.no("UP"), n.no("DN")
        way = n.flop("sr", [n.all(down, "UP"), n.all(up, "DN")], None)
        q, top, bottom = n.count(n.all("UP", "DN"), now=n.no("LD"), data=["A", "B", "C", "D"], clear="CLR", down=way, ten="1" if ten else "0")
        for x, s in zip("ABCD", q):
            n.drive(f"Q{x}", s)
        n.drive("CO", n.g("nand", up, top))
        n.drive("BO", n.g("nand", down, bottom))
    return make


_192 = "B QB QA DN UP QC QD GND D C LD CO BO CLR A VCC"
pins("192 40192", _192)(_193(True))
pins("193 40193", _192)(_193(False))


@pins("4029", "PE QD D A CI QA CO GND BD UD QB B C QC CK VCC")
def _4029(n):
    down, ten = n.no("UD"), n.no("BD")
    q, top, bottom = n.count("CK", now="PE", data=["A", "B", "C", "D"], go=n.no("CI"), down=down, ten=ten)
    for x, s in zip("ABCD", q):
        n.drive(f"Q{x}", s)
    n.drive("CO", n.g("nand", n.no("CI"), n.any(n.all("UD", top), n.all(down, bottom))))


@pins("4510", "PE QD D A CI QA CO GND R UD QB B C QC CK VCC")
def _4510(n):
    down = n.no("UD")
    q, top, bottom = n.count("CK", now="PE", data=["A", "B", "C", "D"], clear="R", go=n.no("CI"), down=down, ten="1")
    for x, s in zip("ABCD", q):
        n.drive(f"Q{x}", s)
    n.drive("CO", n.g("nand", n.no("CI"), n.any(n.all("UD", top), n.all(down, bottom))))


def _4518(ten):
    def make(n):
        for h in "12":
            q, _, _ = n.count(n.any(f"{h}CK", n.no(f"{h}EN")), clear=f"{h}R", ten="1" if ten else "0")
            for x, s in zip("ABCD", q):
                n.drive(f"{h}Q{x}", s)
    return make


_4520 = "1CK 1EN 1QA 1QB 1QC 1QD 1R GND 2CK 2EN 2QA 2QB 2QC 2QD 2R VCC"
pins("4518", _4520)(_4518(True))
pins("4520", _4520)(_4518(False))


@pins("4022", "Y1 Y0 Y2 Y5 Y6 - Y3 GND - Y7 Y4 CO EN CK R VCC")
def _4022(n):
    clk, q = n.all("CK", n.no("EN")), [f"_j{i}" for i in range(4)]
    no = [n.no(x) for x in q]
    for i in range(4):
        n.flop("d", [no[3] if i == 0 else q[i - 1]], clk, None, "R", q[i])
    for i in range(4):
        n.drive(f"Y{i}", n.all(*((no[0], no[3]) if i == 0 else (q[i - 1], no[i]))))
        n.drive(f"Y{i + 4}", n.all(*((q[0], q[3]) if i == 0 else (no[i - 1], q[i]))))
    n.drive("CO", no[3])


@pins("4018", "D J1 J2 N2 N1 N3 J3 GND J4 PE N4 J5 N5 CK R VCC")
def _4018(n):
    last = "D"
    for i in range(1, 6):
        last = n.flop("d", [last], "CK", n.all("PE", f"J{i}", n.no("R")), n.any("R", n.all("PE", n.no(f"J{i}"))))
        n.drive(f"N{i}", n.no(last))


def _divider(clk, clear, outs):
    """outs: the output for each stage from the first, - where the stage has no pin."""
    outs = outs.split()

    def make(n):
        for y, q in zip(outs, n.ripple(clk, len(outs), clear)):
            if y != "-":
                n.drive(y, q)
    return make


pins("4020", "Q12 Q13 Q14 Q6 Q5 Q7 Q4 GND Q1 CK R Q9 Q8 Q10 Q11 VCC")(_divider("CK", "R", "Q1 - - " + " ".join(f"Q{i}" for i in range(4, 15))))
pins("4024", "CK R Q7 Q6 Q5 Q4 GND - Q3 - Q2 Q1 - VCC")(_divider("CK", "R", " ".join(f"Q{i}" for i in range(1, 8))))
pins("4024", "CK R Q7 Q6 Q5 Q4 GND Q3 Q2 Q1 VCC")(_divider("CK", "R", " ".join(f"Q{i}" for i in range(1, 8))))


@pins("4060", "Q12 Q13 Q14 Q6 Q5 Q7 Q4 GND P0 N0 P1 R Q9 Q8 Q10 VCC")
def _4060(n):
    """Pin 11 is the clock input; pins 10 and 9 are the two inverters after it, for an oscillator made of outside parts."""
    n.drive("N0", n.g("nand", "P1", n.no("R")))
    n.drive("P0", n.all("P1", n.no("R")))
    _divider("P1", "R", "- - - " + " ".join(f"Q{i}" if i != 11 else "-" for i in range(4, 15)))(n)


def _five(n, clk, clear=None, nine=None, now=None, data=None):
    """Counts 0 to 4 on the falling clock."""
    q, c = [f"_v{n.k}{x}" for x in "bcd"], n.no(clk)
    ds = [n.g("nor", q[0], q[2]), n.odd(q[1], q[0]), n.all(q[0], q[1])]
    for i, (x, d) in enumerate(zip(q, ds)):
        set_ = n.all(now, data[i]) if now else nine if i == 2 else None
        kill = [*([clear] if clear else []), *([n.all(now, n.no(data[i]))] if now else []), *([nine] if nine and i < 2 else [])]
        n.flop("d", [d], c, set_, n.any(*kill) if kill else None, x)
    return q


def _90(bits):
    """Two counters in one: by 2 with its own clock, and by 5, 6 or 8 with another."""
    def make(n):
        nine = n.all("S1", "S2") if "S1" in n.given else None
        clear = n.all("R1", "R2") if not nine else n.all("R1", "R2", n.no(nine))
        a = f"_a{n.k}"
        n.flop("d", [n.no(a)], n.no("CA"), nine, clear, a)
        if bits == 5:
            rest = _five(n, "CB", clear, nine)
        elif bits == 8:
            rest = n.ripple("CB", 3, clear)
        else:
            b, c, d = (f"_t{x}" for x in "bcd")
            clk = n.no("CB")
            n.flop("d", [n.g("nor", b, c)], clk, None, clear, b)
            n.flop("d", [b], clk, None, clear, c)
            n.flop("d", [n.odd(d, c)], clk, None, clear, d)
            rest = [b, c, d]
        for x, q in zip("ABCD", [a, *rest]):
            n.drive(f"Q{x}", q)
    return make


pins("90", "CB R1 R2 - VCC S1 S2 QC QB GND QD QA - CA")(_90(5))
pins("92", "CB - - - VCC R1 R2 QD QC GND QB QA - CA")(_90(6))
pins("93", "CB R1 R2 - VCC - - QC QB GND QD QA - CA")(_90(8))
pins("290", "S1 - S2 QC QB - GND QD QA CA CB R1 R2 VCC")(_90(5))
pins("293", "- - - QC QB - GND QD QA CA CB R1 R2 VCC")(_90(8))


def _196(five):
    def make(n):
        clear = n.no("CLR")
        now, a = n.all(n.no("LD"), "CLR"), f"_a{n.k}"
        n.flop("d", [n.no(a)], n.no("CA"), n.all(now, "A"), n.any(clear, n.all(now, n.no("A"))), a)
        data = ["B", "C", "D"]
        rest = _five(n, "CB", clear, None, now, data) if five else n.ripple("CB", 3, clear, now, data)
        for x, q in zip("ABCD", [a, *rest]):
            n.drive(f"Q{x}", q)
    return make


_197 = "LD QC C A QA CB GND CA QB B D QD CLR VCC"
pins("176 196", _197)(_196(True))
pins("177 197", _197)(_196(False))


@pins("390", "1CA 1R 1QA 1CB 1QB 1QC 1QD GND 2QD 2QC 2QB 2CB 2QA 2R 2CA VCC")
def _390(n):
    for h in "12":
        n.drive(f"{h}QA", n.ripple(f"{h}CA", 1, f"{h}R")[0])
        for x, q in zip("BCD", _five(n, f"{h}CB", f"{h}R")):
            n.drive(f"{h}Q{x}", q)


@pins("590", "QB QC QD QE QF QG QH GND RCO CLR CC CE RC G QA VCC")
def _590(n):
    clear, go, bits = n.no("CLR"), n.no("CE"), []
    for x in "ABCDEFGH":
        q = f"_n{x}"
        n.flop("d", [n.odd(q, go)], "CC", None, clear, q)
        go = n.all(go, q)
        bits.append(q)
        n.drive(f"Q{x}", n.flop("d", [q], "RC"), n.no("G"))
    n.drive("RCO", n.g("nand", *bits))


# ---- shift registers

def _595(out, clear_out=False):
    def make(n):
        clear, last = n.no("CLR"), "SER"
        on = None if clear_out else n.no("G")
        for x in "ABCDEFGH":
            last = n.flop("d", [last], "SC", None, clear)
            q = n.flop("d", [last], "RC", None, n.no("G") if clear_out else None)
            n.drive(f"Q{x}", q if out != "open" else n.any(q, "G"), on if out == "tri" else None, out == "open")
        n.drive("QS", last)
    return make


_595p = "QB QC QD QE QF QG QH GND QS CLR SC RC G SER QA VCC"
pins("595", _595p)(_595("tri"))
pins("596 599", _595p)(_595("open"))
pins("594", _595p)(_595("push", True))


@pins("4094", "RC D CK Q1 Q2 Q3 Q4 GND QS QT Q8 Q7 Q6 Q5 G VCC")
def _4094(n):
    last = "D"
    for i in range(1, 9):
        last = n.flop("d", [last], "CK")
        n.drive(f"Q{i}", n.flop("latch", [last], "RC"), "G")
    n.drive("QS", last)
    n.drive("QT", n.flop("d", [last], n.no("CK")))


def _parallel_in(load_low, at_once, outs, clear=False, order="ABCDEFGH", inh=False):
    """Eight bits loaded together and shifted out, the last letter first."""
    def make(n):
        clk = n.any("CK", "INH") if inh else "CK"
        load, r, last, taps = n.no("LD") if load_low else "LD", n.no("CLR") if clear else None, "SER", {}
        for x in order:
            if at_once:
                last = n.flop("d", [last], clk, n.all(load, x), n.all(load, n.no(x)))
            else:
                last = n.flop("d", [n.pick(load, last, x)], clk, None, r)
            taps[f"Q{x}"] = last
            taps[f"N{x}"] = None
        for y in outs.split():
            n.drive(y, taps[y] if y[0] == "Q" else n.no(taps["Q" + y[1]]))
    return make


pins("166", "SER A B C D INH CK GND CLR E F G QH H LD VCC")(_parallel_in(True, False, "QH", True, inh=True))
pins("165", "LD CK E F G H NH GND QH SER A B C D INH VCC")(_parallel_in(True, True, "QH NH", inh=True))
pins("4014", "H QF QH D C B A GND LD CK SER QG E F G VCC")(_parallel_in(False, False, "QF QG QH"))
pins("4021", "H QF QH D C B A GND LD CK SER QG E F G VCC")(_parallel_in(False, True, "QF QG QH"))


@pins("597", "B C D E F G H GND QH CLR SC RC LD SER A VCC")
def _597(n):
    load, r, last = n.no("LD"), n.no("CLR"), "SER"
    for x in "ABCDEFGH":
        kept = n.flop("d", [x], "RC")
        last = n.flop("d", [last], "SC", n.all(load, kept, "CLR"), n.any(r, n.all(load, n.no(kept))))
    n.drive("QH", last)


@pins("4015", "2CK 2Q4 1Q3 1Q2 1Q1 1R 1D GND 1CK 1Q4 2Q3 2Q2 2Q1 2R 2D VCC")
def _4015(n):
    for h in "12":
        last = f"{h}D"
        for i in "1234":
            last = n.flop("d", [last], f"{h}CK", None, f"{h}R")
            n.drive(f"{h}Q{i}", last)


@pins("91", "- - - - VCC - - - CK GND B A QH NH")
def _91(n):
    last = n.all("A", "B")
    for _ in range(8):
        last = n.flop("d", [last], "CK")
    n.drive("QH", last)
    n.drive("NH", n.no(last))


def _both_ways(tri=False):
    def make(n):
        data, q = ["A", "B", "C", "D"], [f"_u{x}" for x in "abcd"]
        clear = None if tri else n.no("CLR")
        s0, s1 = n.no("S0"), n.no("S1")
        for i in range(4):
            keep, right, left, put = n.all(s0, s1, q[i]), n.all("S0", s1, "SR" if i == 0 else q[i - 1]), n.all(s0, "S1", "SL" if i == 3 else q[i + 1]), n.all("S0", "S1", data[i])
            put = n.any(put, right, left) if tri else n.any(keep, put, right, left)
            n.flop("d", [put], "CK", None, clear, q[i])
            n.drive(f"Q{data[i]}", q[i], "EN" if tri else None)
    return make


pins("194 40194", "CLR SR A B C D SL GND S0 S1 CK QD QC QB QA VCC")(_both_ways())
pins("40104", "EN SR A B C D SL GND S0 S1 CK QD QC QB QA VCC")(_both_ways(True))


@pins("195", "CLR J K A B C D GND LD CK ND QD QC QB QA VCC")
def _195(n):
    clear, q = n.no("CLR"), [f"_u{x}" for x in "abcd"]
    first = n.any(n.all("J", n.no(q[0])), n.all("K", q[0]))
    for i, x in enumerate("ABCD"):
        n.flop("d", [n.pick("LD", x, first if i == 0 else q[i - 1])], "CK", None, clear, q[i])
        n.drive(f"Q{x}", q[i])
    n.drive("ND", n.no(q[3]))


@pins("95", "SER A B C D M GND C2 C1 QD QC QB QA VCC")
def _95(n):
    clk = n.g("nor", n.all(n.no("M"), "C1"), n.all("M", "C2"))
    last = "SER"
    for x in "ABCD":
        last = n.flop("d", [n.pick("M", last, x)], clk)
        n.drive(f"Q{x}", last)


@pins("96", "CK A B C VCC D E PE SER QE QD GND QC QB QA CLR")
def _96(n):
    clear, last = n.no("CLR"), "SER"
    for x in "ABCDE":
        last = n.flop("d", [last], "CK", n.all("PE", x), clear)
        n.drive(f"Q{x}", last)


@pins("295", "SER A B C D LD GND G CK QD QC QB QA VCC")
def _295(n):
    clk, last = n.no("CK"), "SER"
    for x in "ABCD":
        last = n.flop("d", [n.pick("LD", last, x)], clk)
        n.drive(f"Q{x}", last, "G")


@pins("395", "CLR SER A B C D LD GND G CK QS QD QC QB QA VCC")
def _395(n):
    clk, clear, last = n.no("CK"), n.no("CLR"), "SER"
    for x in "ABCD":
        last = n.flop("d", [n.pick("LD", last, x)], clk, None, clear)
        n.drive(f"Q{x}", last, n.no("G"))
    n.drive("QS", last)


# ---- memories

def _addressed(count, ways):
    def make(n):
        clear, write = n.no("CLR"), n.no("G")
        code = n.code([x for x in "ABC" if x in n.given], count)
        for d, q in ways:
            for i, at in enumerate(code):
                here = n.all(write, at)
                n.drive(f"{q}{i}", n.flop("latch", [n.all(d, here)], n.any(here, clear)))
    return make


pins("259", "A B C Q0 Q1 Q2 Q3 GND Q4 Q5 Q6 Q7 D G CLR VCC")(_addressed(8, [("D", "Q")]))
pins("256", "A B DA P0 P1 P2 P3 GND Q0 Q1 Q2 Q3 DB G CLR VCC")(_addressed(4, [("DA", "P"), ("DB", "Q")]))


@pins("4099", "Q7 R D WR A B C GND Q0 Q1 Q2 Q3 Q4 Q5 Q6 VCC")
def _4099(n):
    write = n.no("WR")
    for i, at in enumerate(n.code(["A", "B", "C"], 8)):
        here = n.all(write, at)
        n.drive(f"Q{i}", n.flop("latch", [n.all("D", here)], n.any(here, "R")))


def _file(open_):
    def make(n):
        write, read = n.code(["WA", "WB"], 4), n.code(["RA", "RB"], 4)
        put, on = n.no("GW"), n.no("GR")
        for i in "1234":
            y = n.any(*(n.all(r, n.flop("latch", [f"D{i}"], n.all(put, w))) for w, r in zip(write, read)))
            n.drive(f"Q{i}", n.any(y, "GR") if open_ else y, None if open_ else on, open_)
    return make


_670 = "D2 D3 D4 RB RA Q4 Q3 GND Q2 Q1 GR GW WB WA D1 VCC"
pins("670", _670)(_file(False))
pins("170", _670)(_file(True))


# ---- gates that are not all alike

def _and_nor(*sums):
    """sums: "Y=A.B+C.D" with the letters of its pins."""
    def make(n):
        for s in sums:
            y, terms = s.split("=")
            n.drive(y, n.g("nor", *(n.all(*t.split(".")) for t in terms.split("+"))))
    return make


pins("51", "A C D E F Y2 GND Y1 G H I J K VCC")(_and_nor("Y1=A.J.K+G.H.I", "Y2=C.D+E.F"))
pins("54", "A B C D E Y GND - F G H I J VCC")(_and_nor("Y=A.B+C.D.E+F.G.H+I.J"))
pins("54", "A C D E F - GND Y G H - - B VCC")(_and_nor("Y=A.B+C.D+E.F+G.H"))
pins("55", "A B C D - - GND Y - E F G H VCC")(_and_nor("Y=A.B.C.D+E.F.G.H"))
pins("1G0832", "A GND B Y VCC C")(lambda n: n.drive("Y", n.any(n.all("A", "B"), "C")))
pins("1G3208", "A GND B Y VCC C")(lambda n: n.drive("Y", n.all(n.any("A", "B"), "C")))
_57 = "B GND A Y VCC C"
pins("1G97", _57)(lambda n: n.drive("Y", n.pick("C", "B", "A")))
pins("1G98", _57)(lambda n: n.drive("Y", n.no(n.pick("C", "B", "A"))))
pins("1G57", _57)(lambda n: n.drive("Y", n.any(n.g("nor", "A", "C"), n.all("B", "C"))))
pins("1G58", _57)(lambda n: n.drive("Y", n.g("nor", n.g("nor", "A", "C"), n.all("B", "C"))))
pins("1G99", "G A B GND C D Y VCC")(lambda n: n.drive("Y", n.odd(n.pick("C", "A", "B"), "D"), n.no("G")))


@pins("4068", "K A B C D - GND - E F G H J VCC")
def _4068(n):
    n.drive("K", n.all(*"ABCDEFGH"))
    n.drive("J", n.g("nand", *"ABCDEFGH"))


@pins("4078", "K A B C D - GND - E F G H J VCC")
def _4078(n):
    n.drive("K", n.any(*"ABCDEFGH"))
    n.drive("J", n.g("nor", *"ABCDEFGH"))


@pins("4502", "D3 Y3 D1 G Y1 D2 Y2 GND Y4 D4 Y5 INH D5 Y6 D6 VCC")
def _4502(n):
    for i in "123456":
        n.drive(f"Y{i}", n.g("nor", f"D{i}", "INH"), n.no("G"))


QUAD, NOR4, HEX = "1A 1B 1Y 2A 2B 2Y GND 3Y 3A 3B 4Y 4A 4B VCC", "1Y 1A 1B 2Y 2A 2B GND 3A 3B 3Y 4A 4B 4Y VCC", "1A 1Y 2A 2Y 3A 3Y GND 4Y 4A 5Y 5A 6Y 6A VCC"
TRI, TWO4 = "1A 1B 2A 2B 2C 2Y GND 3Y 3A 3B 3C 1Y 1C VCC", "1A 1B - 1C 1D 1Y GND 2Y 2A 2B - 2C 2D VCC"
CQUAD, CTRI, CTWO4 = "1A 1B 1Y 2Y 2A 2B GND 3A 3B 3Y 4Y 4A 4B VCC", "1A 1B 2A 2B 2C 2Y GND 1C 1Y 3Y 3A 3B 3C VCC", "1Y 1A 1B 1C 1D - GND - 2A 2B 2C 2D 2Y VCC"
SIX = "1A 1B 1Y 2A 2B 2Y 3A 3B 3Y GND 4Y 4A 4B 5Y 5A 5B 6Y 6A 6B VCC"
PLAIN = ((QUAD, "nand", "00 37 132 24"), (QUAD, "nand open", "03 26 38 39"), (NOR4, "nor", "02 28 128 36x"), (NOR4, "nor open", "33"), (NOR4, "nand open", "01"), (HEX, "not", "04 14 19 40106 4069 4584"), (HEX, "not open", "05 06 16"),
         (HEX, "buf", "34 7014 17A"), (HEX, "buf open", "07 17"), (QUAD, "and", "08"), (QUAD, "and open", "09"), (TRI, "nand", "10"), (TRI, "and", "11"), (TRI, "and open", "15"), (TRI, "nand open", "12"), (TRI, "nor", "27"), (TWO4, "nand", "13 18 20 40 140"),
         (TWO4, "and", "21"), (TWO4, "nand open", "22"), (QUAD, "or", "32"), (QUAD, "xor", "86"), (QUAD, "xor open", "136"), (CQUAD, "xor", "386 4030 4070 4507"), (CQUAD, "nor", "4001"), (CQUAD, "nand", "4011 4093"),
         (CQUAD, "or", "4071"), (CQUAD, "xnor", "4077"), (CQUAD, "and", "4081"), (CTWO4, "nor", "4002"), (CTWO4, "nand", "4012"), (CTWO4, "or", "4072"), (CTWO4, "and", "4082"), (CTRI, "nand", "4023"), (CTRI, "nor", "4025"),
         (CTRI, "and", "4073"), (CTRI, "or", "4075"), (SIX, "nand", "804"), (SIX, "nor", "805"), (SIX, "and", "808"), (SIX, "or", "832"), ("A B C D E F GND Y - - G H - VCC", "nand", "30"), ("A B C D E F G GND Y H I J K L M VCC", "nand", "133"),
         ("VCC 1Y 1A 2Y 2A 3Y 3A GND 4A 4Y 5A 5Y - 6A 6Y -", "not", "4049"), ("VCC 1Y 1A 2Y 2A 3Y 3A GND 4A 4Y 5A 5Y - 6A 6Y -", "buf", "4050"),
         ("A B GND Y VCC", "nand", "1G00"), ("A B GND Y VCC", "nor", "1G02"), ("A B GND Y VCC", "and", "1G08"), ("B A GND Y VCC", "and", "1T08"), ("A B GND Y VCC", "or", "1G32"), ("A B GND Y VCC", "xor", "1G86"), ("A B GND Y VCC", "nand open", "1G38"),
         ("- A GND Y VCC", "not", "1G04 1GU04 1G14 SVU04"), ("- A GND Y VCC", "buf", "1G17 1G34 1T34"), ("- A GND Y VCC", "not open", "1G06"), ("- A GND Y VCC", "buf open", "1G07"),
         ("1A 1B 2Y GND 2A 2B 1Y VCC", "nand", "2G00"), ("1A 1B 2Y GND 2A 2B 1Y VCC", "nor", "2G02"), ("1A 1B 2Y GND 2A 2B 1Y VCC", "and", "2G08"), ("1A 1B 2Y GND 2A 2B 1Y VCC", "or", "2G32"), ("1A 1B 2Y GND 2A 2B 1Y VCC", "xor", "2G86"),
         ("1A 1B 2Y GND 2A 2B 1Y VCC", "nand open", "2G38"), ("1A GND 2A 2Y VCC 1Y", "not", "2G04 2GU04 2G14"), ("1A GND 2A 2Y VCC 1Y", "buf", "2G17 2G34"), ("1A GND 2A 2Y VCC 1Y", "not open", "2G06"), ("1A GND 2A 2Y VCC 1Y", "buf open", "2G07"),
         ("1A 3Y 2A GND 2Y 3A 1Y VCC", "not open", "3G06"), ("1A 3Y 2A GND 2Y 3A 1Y VCC", "buf open", "3G07"))
SCHMITT = set("13 14 18 19 24 132 1G14 1G17 2G14 2G17 4093 4584 7014 40106 17A".split())


def _gates(order, op, open_):
    def make(n):
        each = {}
        for x in order.split():
            if m := re.fullmatch(r"(\d?)([A-X])", x):
                each.setdefault(m[1], []).append(x)
        for h, ins in each.items():
            n.drive(f"{h}Y", n.g(op, *ins), None, open_)
    return make


for _order, _op, _types in PLAIN:
    pins(_types, _order)(_gates(_order, _op.split()[0], " open" in _op))

# ---- supplies: least, most, most it survives, amps when idle, ohms of an output

SUPPLY = {"HC": (2, 6, 7, 2e-5, 50), "HCT": (4.5, 5.5, 7, 2e-5, 50), "AHC": (2, 5.5, 7, 2e-5, 40), "AHCT": (4.5, 5.5, 7, 2e-5, 40), "AHCV": (1.8, 5.5, 7, 2e-5, 40), "AC": (2, 6, 7, 4e-5, 15), "ACT": (4.5, 5.5, 7, 4e-5, 15), "VHC": (2, 5.5, 7, 2e-5, 40),
          "LV": (2, 5.5, 7, 2e-5, 40), "LVC": (1.65, 3.6, 6.5, 1e-5, 20), "LCX": (2, 3.6, 7, 1e-5, 20), "ALVC": (1.65, 3.6, 4.6, 4e-5, 20), "AVC": (1.6, 3.6, 4.6, 4e-5, 15), "AUC": (1.6, 2.7, 3.6, 1e-5, 20), "AUP": (1.6, 3.6, 4.6, 1e-6, 40), "SZ": (1.65, 5.5, 6.5, 1e-5, 20),
          "SVU": (1.6, 3.6, 4.6, 1e-6, 40), "LS": (4.75, 5.25, 7, .008, 50), "S": (4.75, 5.25, 7, .03, 30), "": (4.75, 5.25, 7, .02, 50), "4": (3, 18, 20, 2e-5, 200)}
# Chips whose outputs may be pulled above their supply when they let go.
TOLERANT = {"LVC", "LCX", "AUC", "AUP", "AVC", "SZ"}


def outputs(net: Net, vcc: str, gnd: str, name, ohms: float, tolerant=False, k="") -> tuple[list[tuple], list[str]]:
    """The elements for the outputs of a net whose own outputs become points inside the part. name turns a label into a pin.
    Also the points or pins for net.outs, in order."""
    model, ends = [], []

    def out(label, sig, op="buf", *more):
        net.g(op, sig, *more, out=f"o_{label}")
        net.outs.append(f"o_{label}")

    for y, (sig, when, open_) in net.driven.items():
        pin = name(y)
        if open_:
            out(y, sig, "nor" if when else "not", *([net.no(when)] if when else []))
            ends.append(f"*{k}{y}")
            model.append(("NMOS", f"*{k}{y}", pin, gnd, .5, 1.2, ohms / 2))
            if open_ == "pulled":
                model.append(("R", vcc, pin, 2000.0))
        elif when is None:
            out(y, sig)
            ends.append(pin)
        elif tolerant:
            out(y, sig)
            out(f"on_{y}", when)
            ends += [f"*{k}{y}", f"*{k}on_{y}"]
            model += contact(f"*{k}on_{y}", gnd, f"*{k}{y}", pin, ohms, f"{k}{y}_")
        else:
            out(f"on_{y}", sig, "nand", when)
            out(f"dn_{y}", net.no(sig), "and", when)
            ends += [f"*{k}on_{y}", f"*{k}dn_{y}"]
            model += [("PMOS", f"*{k}on_{y}", pin, vcc, .5, 1.2, ohms), ("NMOS", f"*{k}dn_{y}", pin, gnd, .5, 1.2, ohms)]
    return model, ends


OUT_TYPES = {"output", "bidirectional", "open_collector"}


def _type_number(part: Part) -> tuple[str, str] | None:
    name = re.sub(r"_Split$", "", part.name)
    if m := re.match(r"(?:SN|CD|MC|MM)?74([A-Z]*?)([123]G|1T|4T)?(U?\d+)[A-Z]*$", name):
        family, few, number = m[1], m[2] or "", m[3]
        if few in ("1T", "4T") and family == "LV":
            return "LV", ("1T" if few == "1T" else "") + number
        return family, few + number
    if m := re.match(r"NC7(SVU|SZ)(\d+)", name):
        return m[1], ("1G" if m[1] == "SZ" else "SVU") + m[2]
    if m := re.match(r"(?:SN)?74LV1T(\d+)", name):
        return "LV", "1T" + m[1]
    if m := re.match(r"(?:HEF|CD|MC)?1?(4\d{3,4})[A-Z]*$", name):
        return "4", m[1]
    if re.match(r"Inverter_Schmitt_Dual|TC7PZ14", name):
        return "LVC", "2G14"
    return None


def _stock(type_: str):
    """One of Atlas's own chips."""
    def make(n):
        inside, was = chip(type_), lambda x: x if x is None or x in "01" or x in ins else f"i_{x}"
        ins = set(inside.ins)
        n.gates += [(op, tuple(map(was, a)), was(y)) for op, a, y in inside.gates]
        n.flops += [(kind, tuple(map(was, a)), *map(was, (c, s, r, q))) for kind, a, c, s, r, q in inside.flops]
        for y in inside.outs:
            n.drive(y, was(y))
    return make


def _add_stock():
    from ..elec.parts import _CHIPS
    for type_, (_, order) in _CHIPS.items():
        if type_ not in ("74HC595",):
            pins(type_.removeprefix("74HC").removeprefix("CD"), order)(_stock(type_))


def logic(part: Part) -> Known | None:
    """A chip known by its type number, if KiCad's pins are where that type has them."""
    typed = _type_number(part)
    if not typed or part.says("switch|translating transceiver") or typed[0] not in SUPPLY:
        return None
    family, number = typed
    if "74" not in CHIPS:
        _add_stock()
    if family == "AHCV":
        number += "A"
    if part.name == "74HC36":
        number = "36"
    legs = {p.num: p for p in part.legs}
    for order, make in CHIPS.get(number, []):
        if known := _placed(part, legs, order, make, family, number):
            return known
    return None


def _placed(part: Part, legs: dict[str, Leg], order: list[str], make, family: str, number: str) -> Known | None:
    at = {x: legs.get(str(i + 1)) for i, x in enumerate(order) if x != "-"}
    extra = [p for n, p in legs.items() if not n.isdigit() or int(n) > len(order) or order[int(n) - 1] == "-"]
    if any(p is None for p in at.values()) or any(p.type not in ("passive", "no_connect") for p in extra) or at["VCC"].type != "power_in" or at["GND"].type != "ground":
        return None
    net = Net()
    net.given = set(at)
    make(net)
    types = {}
    for x, p in at.items():
        if x in ("VCC", "GND"):
            continue
        if re.fullmatch("[A-D]", bare(p.raw)) and (m := re.fullmatch(r"\d?([A-D])", x)) and m[1] != bare(p.raw) or bare(p.raw) == "GAB" and x == "DIR" and number[:2] == "64":
            return None
        if x in net.driven:
            open_ = bool(net.driven[x][2])
            fits = p.type in OUT_TYPES and not (p.type == "open_collector" and not open_)
            if not fits and p.type == "input" and x[0] == "A" and number in ("242", "243"):
                types[p.name] = "bidirectional"
            elif not fits and p.type == "input" and re.fullmatch("~?Q?[a-f]?|(?:~?.0|.1)", p.raw):     # KiCad's IEEE symbols have some outputs down as inputs
                types[p.name] = "open_collector" if open_ else "bidirectional" if net.driven[x][1] else "output"
            elif not fits:
                return None
            elif open_ and p.type != "open_collector":
                if not part.says("open") and p.type != "bidirectional":
                    return None
                types[p.name] = "open_collector"
        elif p.type not in ("input", "bidirectional", "passive"):
            if p.raw and p.type == "output" and number not in ("4021", "4013", "4022", "688", "4041"):
                return None
            types[p.name] = "input"
    used = {i for _, ins, _ in net.gates for i in ins} | {i for f in net.flops for i in (*f[1], *f[2:5]) if i} | {s for d in net.driven.values() for s in d[:2] if s}
    net.ins = [x for x in at if x in used]
    lo, hi, top, amps, ohms = SUPPLY[family]
    if part.about and (m := re.search(r"(?:VCC from |, )(\d(?:\.\d+)?)V? ?(?:to|-|\.\.) ?(\d+(?:\.\d+)?) ?V\b", part.about)):
        lo, hi = float(m[1]), float(m[2])
    if family == "LVC" and re.match(r"\dG", number):
        hi = 5.5
    vcc, gnd = at["VCC"].name, at["GND"].name
    net.schmitt = number in SCHMITT or bool(part.says("schmitt"))
    model, ends = outputs(net, vcc, gnd, lambda y: at[y].name, ohms, family in TOLERANT)
    assumed = {"amps": f"the current it uses ({amps * 1000:g} mA)"}
    if family in ("LS", "S", "", "HCT", "AHCT", "ACT"):
        assumed["level"] = "that an input counts as high above half the supply, though in this family it does from about 1.4 V"
    if family in ("AUC", "AUP", "SVU", "AVC"):
        assumed["v_min"] = f"that it needs {lo:g} V, though this family works from about 1 V"
    if family in TOLERANT or family in ("AHCV", "LV", "VHC", "S", "ALVC", "4", "AC"):
        assumed["v_max"] = f"its supply ({lo:g} to {hi:g} V, usual for the family)"
    if number in ("46", "47", "48", "246", "247", "248", "249", "347", "447") and "RBO" not in net.driven:
        assumed["ripple"] = "that its BI/RBO pin only takes a signal in"
    if types:
        assumed["pins"] = f"that {', '.join(types)} work as on every chip of this type, though KiCad has them down as something else"
    return Known(supply(lo, hi, top, amps), {"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}, [load(vcc, gnd), ("LOGIC", vcc, gnd, [at[x].name for x in net.ins], ends, pack(net)), *model], assumed, types)


# ---- switches for any signal

def switched(part: Part, vcc: str, gnd: str, ins: dict[str, Leg], make, pairs, ohms, volts, amps, extra: dict, model=(), low=None) -> Known:
    """pairs: (control label, pin, pin). make adds the gates that work the controls out from ins."""
    net = Net()
    net.given = set(ins)
    make(net)
    used = {i for _, a, _ in net.gates for i in a} | {s for d in net.driven.values() for s in d[:1]}
    net.ins = [x for x in ins if x in used]
    _, ends = outputs(net, vcc, gnd, lambda y: f"*s{y}", 50)
    out = [load(vcc, gnd), ("LOGIC", vcc, gnd, [ins[x].name for x in net.ins], ends, pack(net)), *model]
    for i, (on, a, b) in enumerate(pairs):
        out += contact(f"*s{on}", low or gnd, a, b, "$r_on", f"w{i}")
    lo, hi, top = volts
    return Known({**supply(lo, hi, top, amps), "r_on": ohms}, {"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A", "r_on": "Ω"}, out, {"r_on": f"the resistance of a closed switch ({ohms:g} Ω)", "amps": f"the current it uses ({amps * 1000:g} mA)", **extra})


def analog(part: Part) -> Known | None:
    """The 4016, 4066, 4051 to 4053 and 4067, and the FET bus switches."""
    name, legs = part.name, {p.num: p for p in part.legs}
    vcc, gnd = [p for p in part.legs if p.type == "power_in" and re.fullmatch("V?(CC|DD)", bare(p.raw))], [p for p in part.legs if p.type == "ground"]
    if not vcc or not gnd:
        return None
    v, g = vcc[0].name, gnd[0].name
    more = _tie(vcc) + _tie(gnd)
    cmos, hc = ((3, 18, 20), 2e-5), ((2, 6, 7), 2e-5)
    clamp = {"range": "that it passes any voltage, though it really only passes ones between its supplies"}
    by = {bare(p.raw): p for p in part.legs}
    if re.match(r"(?:CD|HEF)?40(16|66)B?$", name):
        ins = {"A": legs["13"], "B": legs["5"], "C": legs["6"], "D": legs["12"]}
        return switched(part, v, g, ins, lambda n: [n.drive(x, x) for x in "ABCD"], [("A", legs["1"].name, legs["2"].name), ("B", legs["3"].name, legs["4"].name), ("C", legs["8"].name, legs["9"].name), ("D", legs["10"].name, legs["11"].name)],
                        280.0 if "16" in name else 125.0, cmos[0], cmos[1], clamp)
    if m := re.match(r"(?:CD|HEF)?(?:74HCT?)?405([123])B?$", name):
        num = lambda s: [legs[x] for x in s.split()]
        rows = {"1": [("3", "13 14 15 12 1 5 2 4")], "2": [("13", "12 14 15 11"), ("3", "1 5 2 4")], "3": [("14", "12 13"), ("15", "2 1"), ("4", "5 3")]}[m[1]]
        a, b, c = legs["11"], legs["10"], legs["9"]
        ins = {"A": legs["10"], "B": legs["9"], "G": legs["6"]} if m[1] == "2" else {"A": a, "B": b, "C": c, "G": legs["6"]}

        def make(n):
            on = n.no("G")
            if m[1] == "3":
                for x in "ABC":
                    n.drive(f"{x}0", n.g("nor", x, "G"))
                    n.drive(f"{x}1", n.all(x, on))
            else:
                for i, s in enumerate(n.code([x for x in "ABC" if x in ins], 8 if m[1] == "1" else 4)):
                    n.drive(f"P{i}", n.all(s, on))
        pairs = [(f"{'ABC'[r]}{i}" if m[1] == "3" else f"P{i}", legs[com].name, p.name) for r, (com, ways) in enumerate(rows) for i, p in enumerate(num(ways))]
        vee = legs["7"]
        volts, amps = hc if "74" in name else cmos
        ohms = 70.0 if "74" in name else 125.0
        return switched(part, v, g, ins, make, pairs, ohms, volts, amps, clamp, [("LIMIT", v, vee.name, volts[2] if "74" not in name else 11.0)])
    if re.match("CD74HC4067", name):
        ins = {**{x: by[f"S{i}"] for i, x in enumerate("ABCD")}, "G": by["E"]}
        return switched(part, v, g, ins, lambda n: [n.drive(f"P{i}", n.all(s, n.no("G"))) for i, s in enumerate(n.code(list("ABCD"), 16))], [(f"P{i}", by["COM"].name, by[f"I{i}"].name) for i in range(16)], 70.0, hc[0], hc[1], clamp)
    if name == "74CBTLV3257":
        rows = (("4", "2 3"), ("7", "5 6"), ("9", "11 10"), ("12", "14 13"))
        ins = {"S": legs["1"], "G": legs["15"]}
        return switched(part, v, g, ins, lambda n: (n.drive("P0", n.g("nor", "S", "G")), n.drive("P1", n.all("S", n.no("G")))), [(f"P{i}", legs[com].name, legs[x].name) for com, ways in rows for i, x in enumerate(ways.split())], 5.0, (2.3, 3.6, 4.6), 1e-5, clamp)
    if m := re.match(r"(?:SN)?74(CB3[QT]|CBTD?|CBTLV)(1G125|1G384|16210|3861|3384)", name):
        volts = (2.3, 3.6, 4.6) if m[1] in ("CB3Q", "CB3T", "CBTLV") else (4.5, 5.5, 7.0) if m[1] == "CBTD" else (4.0, 5.5, 7.0)
        ins, pairs = {}, []
        for x, p in by.items():
            if q := re.fullmatch(r"(\d?)A(\d*)", x):
                other = by.get(f"{q[1]}B{q[2]}")
                enable = by.get(f"{q[1]}OE") or by.get(f"OE{q[1]}")
                if not other or not enable:
                    return None
                ins[f"E{q[1]}"] = enable
                pairs.append((f"P{q[1]}", p.name, other.name))
        if "D" in m[1]:
            clamp = {**clamp, "drop": "that it passes signals whole, though it really stops them at about 3.8 V"}
        return switched(part, v, g, ins, lambda n: [n.drive("P" + e[1:], n.no(e)) for e in ins], pairs, 5.0, volts, 1e-5, {**clamp, "v_max": f"its supply ({volts[0]:g} to {volts[1]:g} V)"}, more) if pairs else None
    if m := re.match(r"74(AUC|LVC)(1G66|1G3157|2G53|2G66)$", name):
        volts, tail = (1.65, 5.5, 6.5) if m[1] == "LVC" else (1.6, 2.7, 3.6), {**clamp, "v_max": "its supply, usual for the family"}
        if m[2] == "1G66":
            ins, make, pairs = {"A": legs["4"]}, lambda n: n.drive("P", "A"), [("P", legs["1"].name, legs["2"].name)]
        elif m[2] == "1G3157":
            ins, make, pairs = {"A": legs["6"]}, lambda n: (n.drive("P0", n.no("A")), n.drive("P1", "A")), [("P0", legs["4"].name, legs["3"].name), ("P1", legs["4"].name, legs["1"].name)]
        elif m[2] == "2G53":
            ins, make, pairs = {"A": legs["5"], "G": legs["2"]}, lambda n: (n.drive("P0", n.g("nor", "A", "G")), n.drive("P1", n.all("A", n.no("G")))), [("P0", legs["1"].name, legs["7"].name), ("P1", legs["1"].name, legs["6"].name)]
        else:
            ins, make, pairs = {"A": legs["7"], "B": legs["3"]}, lambda n: (n.drive("P0", "A"), n.drive("P1", "B")), [("P0", legs["1"].name, legs["2"].name), ("P1", legs["5"].name, legs["6"].name)]
        return switched(part, v, g, ins, make, pairs, 6.0, volts, 1e-5, tail, more)
    return None


# ---- between two supplies

def _reach(sig: str, a_gnd: str, to: str, b_gnd: str) -> tuple:
    return "CTRL", sig, a_gnd, to, b_gnd, 4.0, {"how": "VCVS"}


def translator(part: Part) -> Known | None:
    """Chips with a supply for each side: with a direction pin, with fixed directions, or that follow whichever side is driven."""
    by, gnd = {}, [p for p in part.legs if p.type == "ground" and "GND" in bare(p.raw)]
    for p in part.legs:
        by.setdefault(bare(p.raw), p)
    va, vb = ([p for p in part.legs if re.fullmatch(rf"VCC\(?{x}\)?", bare(p.raw))] for x in "AB")
    if not va or not vb or not gnd or part.says("I2C|SDIO|SIM"):
        return None
    a, b, g = va[0].name, vb[0].name, gnd[0].name
    ties, types = _tie(va) + _tie(vb) + _tie(gnd), {p.name: "passive" for p in part.legs if bare(p.raw) in ("PAD", "EP", "EPAD") and p.type == "input"}
    given = re.search(r"(\d\.\d+)\s*(?:V)?\s*(?:to|-)\s*(\d\.\d+)\s*V", part.about)
    lo, hi = (float(given[1]), float(given[2])) if given else (1.65, 5.5)
    units = {"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}
    props = supply(max(lo, 1.6), hi, 4.6 if hi <= 3.6 else 6.5, 5e-6)
    assumed = {"amps": "the current it uses (5 µA from each side)", "v_max": f"its supplies ({props['v_min']:g} to {hi:g} V)"}
    feeds = [load(a, g), load(b, g)]
    channels = [(x[1:] if x[0] == "A" else x.replace("A", ""), p, by[x.replace("A", "B")]) for x, p in by.items() if re.fullmatch(r"\d?A\d*", x) and x.replace("A", "B") in by]
    if re.match("TXS0", part.name):
        if any(p.type != "bidirectional" or q.type != "bidirectional" for _, p, q in channels) or not channels:
            return None
        model = [("CTRL", a, g, "*bias", g, 1.0, {"how": "VCVS"})]
        for _, p, q in channels:
            model += [("NMOS", "*bias", q.name, p.name, .7, 1.4, 30.0), ("R", a, p.name, "$r_pull"), ("R", b, q.name, "$r_pull")]
        more = {p.name: "passive" for x, p in by.items() if x == "OE"}
        return Known({**props, "r_pull": 1e4}, {**units, "r_pull": "Ω"}, [*feeds, *model, *ties],
                     {**assumed, "r_pull": "the resistor that pulls each pin up inside (10 kΩ)", "switched_on": "that it is always on, whatever OE gets", "way": "that the A side has the lower supply"}, {**types, **more})
    if re.match("TXBN?0", part.name):
        enable = by.get("OE")
        flip = "TXBN" in part.name
        if not channels or not enable:
            return None
        model = [load(a, g), load(b, g)]
        n1, n2 = Net(), Net()
        ups, downs = [], []
        for k, p, q in channels:
            n1.g("buf", f"A{k}", out=f"o{k}")
            n2.g("buf", f"B{k}", out=f"o{k}")
            ups.append((k, p, q))
        n1.ins, n1.outs = [f"A{k}" for k, *_ in ups], [f"o{k}" for k, *_ in ups]
        n2.ins, n2.outs = [f"B{k}" for k, *_ in ups], [f"o{k}" for k, *_ in ups]
        model += [("LOGIC", a, g, [p.name for _, p, _ in ups], [f"*a{k}" for k, *_ in ups], pack(n1)), ("LOGIC", b, g, [q.name for _, _, q in ups], [f"*b{k}" for k, *_ in ups], pack(n2))]
        n3, n4 = Net(), Net()
        for n in (n3, n4):
            for k, *_ in ups:
                n.g("buf", f"i{k}", out=f"o{k}")
            n.ins, n.outs = [f"i{k}" for k, *_ in ups], [f"o{k}" for k, *_ in ups]
        for k, p, q in ups:
            model += [_reach(f"*a{k}", g, f"*c{k}", g), _reach(f"*b{k}", g, f"*d{k}", g), ("R", f"*e{k}", q.name, "$r_out"), ("R", f"*f{k}", p.name, "$r_out")]
        model += [("LOGIC", b, g, [f"*c{k}" for k, *_ in ups], [f"*e{k}" for k, *_ in ups], pack(n3)), ("LOGIC", a, g, [f"*d{k}" for k, *_ in ups], [f"*f{k}" for k, *_ in ups], pack(n4))]
        return Known({**props, "r_out": 4000.0}, {**units, "r_out": "Ω"}, [*model, *ties], {**assumed, "r_out": "the resistance of its outputs (4 kΩ), weak enough for whatever drives the other side to win", "switched_on": f"that it is always on, whatever {enable.name} gets"},
                     {**types, enable.name: "passive"})
    dirs = {x: p for x, p in by.items() if re.fullmatch(r"\d?DIR", x)}
    offs = {x: p for x, p in by.items() if re.fullmatch(r"\d?OE", x)}
    ways = []           # (from, to, name of the signal that turns it on)
    first, second, more = Net(), Net(), []
    if channels and dirs:
        for k, p, q in channels:
            h = re.match(r"\d?", next(x for x, r in by.items() if r is p))[0]
            d, e = f"{h}DIR" if f"{h}DIR" in dirs else "DIR", f"{h}OE" if f"{h}OE" in offs else "OE"
            if d not in dirs or offs and e not in offs:
                return None
            ways += [(k, p, q, d, e, True), (k, q, p, d, e, False)]
    elif channels or part.name.startswith("TXU"):
        for x, p in by.items():
            m = re.fullmatch(r"([AB])(\d?)", x)
            q = m and (by.get(f"{'BA'[m[1] == 'B']}{m[2]}Y") or by.get(f"{'BA'[m[1] == 'B']}{m[2]}"))
            if m and p.type == "input" and q and q.type == "output":
                ways.append((m[2], p, q, None, "OE" if offs else None, m[1] == "A"))
        if not ways or 2 * len(ways) != sum(bool(re.fullmatch(r"[AB]\d?Y?", x)) for x in by):
            return None
    else:
        return None
    high_on = "OE" in offs and "~" not in offs["OE"].raw
    model = list(feeds)
    enables = {}
    for x, p in {**dirs, **offs}.items():
        enables[x] = p.name
    # each way is worked out at the side it comes from, and driven at the side it goes to; the pins that steer belong to the A side
    steer = Net()
    steer.ins = list(enables)
    for i, (k, p, q, d, e, up) in enumerate(ways):
        terms = [*([d if up else steer.no(d)] if d else []), *([e if high_on else steer.no(e)] if e and offs else [])]
        steer.g("and" if len(terms) > 1 else "buf", *(terms or ["1"]), out=f"on{i}")
        steer.outs.append(f"on{i}")
    if enables:
        model.append(("LOGIC", a, g, list(enables.values()), [f"*n{i}" for i in range(len(ways))], pack(steer)))
    for up, (src, dst) in ((True, (a, b)), (False, (b, a))):
        some = [(i, w) for i, w in enumerate(ways) if w[5] is up]
        if not some:
            continue
        take, give = Net(), Net()
        for i, (k, p, q, *_) in some:
            take.g("buf", f"i{i}", out=f"o{i}")
            take.ins.append(f"i{i}")
            take.outs.append(f"o{i}")
            give.drive(f"y{i}", f"i{i}", f"e{i}" if enables else None)
            give.ins += [f"i{i}", *([f"e{i}"] if enables else [])]
        take.schmitt = bool(part.says("schmitt"))
        pin = {f"y{i}": q.name for i, (_, _, q, *_) in some}
        stage, ends = outputs(give, dst, g, pin.get, 25, True, "u" if up else "v")
        model += [("LOGIC", src, g, [w[1].name for _, w in some], [f"*t{i}" for i, _ in some], pack(take)), *(_reach(f"*t{i}", g, f"*r{i}", g) for i, _ in some), *([_reach(f"*n{i}", g, f"*m{i}", g) for i, _ in some] if enables else []),
                  ("LOGIC", dst, g, [x for i, _ in some for x in (f"*r{i}", *([f"*m{i}"] if enables else []))], ends, pack(give)), *stage]
    return Known(props, units, [*model, *ties], assumed, types)


def shifted(part: Part) -> Known | None:
    """The 4009, 4010 and 4504: six gates that take one supply's levels in and give another's out."""
    m = re.match(r"(?:CD|HEF)?(4009|4010|4504)", part.name)
    legs = {p.num: p for p in part.legs}
    if not m or len(legs) < 15 or any(legs.get(k) is None or legs[k].type != t for k, t in (("1", "power_in"), ("16", "power_in"), ("8", "ground"))):
        return None
    src, dst = (legs["1"], legs["16"]) if m[1] == "4504" else (legs["16"], legs["1"])
    pairs, g = [(legs[a], legs[y]) for a, y in (("3", "2"), ("5", "4"), ("7", "6"), ("9", "10"), ("11", "12"), ("14", "15"))], legs["8"].name
    if any(a.type != "input" or y.type != "output" for a, y in pairs):
        return None
    take, give = Net(), Net()
    for n, op in ((take, "buf"), (give, "not" if m[1] == "4009" else "buf")):
        n.ins, n.outs = [f"i{i}" for i in range(6)], [n.g(op, f"i{i}", out=f"o{i}") for i in range(6)]
    model = [load(src.name, g), load(dst.name, g), ("LOGIC", src.name, g, [a.name for a, _ in pairs], [f"*t{i}" for i in range(6)], pack(take)), *(_reach(f"*t{i}", g, f"*r{i}", g) for i in range(6)),
             ("LOGIC", dst.name, g, [f"*r{i}" for i in range(6)], [y.name for _, y in pairs], pack(give))]
    return Known(supply(3, 18, 20, 1e-5), {"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}, model, {"amps": "the current it uses (0.01 mA from each supply)", **({"level": "that its inputs work at half their supply, whatever SELECT gets"} if m[1] == "4504" else {})})


def pairs_4007(part: Part) -> Known | None:
    """The 4007: three N-channel and three P-channel MOSFETs, with some legs joined inside."""
    legs = {p.num: p.name for p in part.legs}
    if not part.name.startswith("4007") or len(legs) != 14:
        return None
    options = {"i_max": "$amps_max", "v_ds": "$v_ds_max", "v_gs": "$v_ds_max"}
    rows = (("PMOS", "6 13 14"), ("NMOS", "6 8 7"), ("PMOS", "3 1 2"), ("NMOS", "3 5 4"), ("PMOS", "10 12 11"), ("NMOS", "10 12 9"))
    return Known({"v_gs_th": 1.5, "v_gs_on": 10.0, "r_on": 400.0, "amps_max": .01, "v_ds_max": 20.0}, {"v_gs_th": "V", "v_gs_on": "V", "r_on": "Ω", "amps_max": "A", "v_ds_max": "V"},
                 [(kind, *(legs[x] for x in at.split()), "$v_gs_th", "$v_gs_on", "$r_on", options) for kind, at in rows] + [("LIMIT", legs["14"], legs["7"], "$v_ds_max")],
                 {"v_gs_on": "that its gates start to turn on at 1.5 V and do so fully at 10 V", "r_on": "the resistance of each transistor when on (400 Ω)", "amps_max": "the most current for each (10 mA)"})


def _universal(at_once):
    def make(n):
        clear, s0, s1 = n.no("CLR"), n.no("S0"), n.no("S1")
        q, on = [f"_u{x}" for x in "abcdefgh"], n.all(n.g("nor", "G1", "G2"), n.g("nand", "S0", "S1"))
        for i, x in enumerate("ABCDEFGH"):
            d = n.any(n.all(s0, s1, q[i]), n.all("S0", s1, "SR" if i == 0 else q[i - 1]), n.all(s0, "S1", "SL" if i == 7 else q[i + 1]), n.all("S0", "S1", f"I{x}"))
            n.flop("d", [d if at_once else n.all(d, "CLR")], "CK", None, clear if at_once else None, q[i])
            n.drive(f"I{x}", q[i], on)
        n.drive("QA", q[0])
        n.drive("QH", q[7])
    return make


_299 = "S0 G1 G2 IG IE IC IA QA CLR GND SR CK IB ID IF IH QH SL S1 VCC"
pins("299", _299)(_universal(True))
pins("323", _299)(_universal(False))


KINDS = {lib: [logic, analog, shifted, pairs_4007, translator] for lib in ("74xx", "74xGxx", "4xxx", "74xx_IEEE", "4xxx_IEEE")} | {"Logic_LevelTranslator": [logic, translator]}
