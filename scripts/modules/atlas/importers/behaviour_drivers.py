"""What gate drivers, motor bridges, power and analogue switches, and protection arrays in KiCad's library do."""
from __future__ import annotations

import re
from collections import defaultdict

from ..elec.logic import pack
from .behaviour import SUPPLY, Known, Leg, Part, _tie
from .behaviour_blocks import bare, contact, current, like, load, names, span, spoken, supply, switch
from .behaviour_chips import PAD, taken
from .behaviour_logic import Net
from .behaviour_semis import clamp, lamp

def tie(legs: list[Leg]) -> list[tuple]:
    """Pins that are one inside, each with the 3 m\u03a9 of its lead: ngspice can't start a bridge with much less."""
    return _tie(legs, .003)


UP = {"r_up": "\u03a9", "r_down": "\u03a9"}


class Drive:
    """Logic whose inputs switch near 1.6 V whatever the supply, and whose outputs join pins to a supply or let them go."""

    def __init__(self, vdd: str, gnd: str, ttl=True):
        self.vdd, self.gnd, self.ttl = vdd, gnd, ttl
        self.model, self.net, self.ins, self.ends = [], Net(), [], []
        self.net.given = set()

    def see(self, pin: Leg, ttl=None, idle=None) -> str:
        """The signal at a pin, true when what its name says is asked for: ~EN is true while the pin is low. idle: what it rests at if left alone."""
        label = f"I{len(self.ins)}"
        self.net.given.add(label)
        low = "~" in pin.raw
        if idle is not None:
            self.model.append(("R", pin.name, self.vdd if idle else self.gnd, 2e5))
        if self.ttl if ttl is None else ttl:
            self.ins.append((label, f"*{label}"))
            self.model += [("NMOS", pin.name, f"*{label}", self.gnd, 1.2, 2.0, 100.0), ("R", self.vdd, f"*{label}", 1e5)]
            return label if low else self.net.no(label)
        self.ins.append((label, pin.name))
        return self.net.no(label) if low else label

    def point(self, sig: str) -> str:
        """A point inside the part that is at the supply while the signal is true."""
        label = f"o{len(self.ends)}"
        self.net.g("buf", sig, out=label)
        self.net.outs.append(label)
        self.ends.append(f"*{label}")
        return f"*{label}"

    def join(self, sig: str, a: str, b: str, ohms):
        self.model += contact(self.point(sig), self.gnd, a, b, ohms, f"j{len(self.ends)}")

    def pull(self, sig: str, top: str, low: str, ohms):
        self.model += switch(self.point(sig), self.gnd, top, low, ohms, f"j{len(self.ends)}")

    def push(self, up: str, down: str, top: str, bottom: str, pin: str, other: str | None = None, ohms=("$r_up", "$r_down")):
        self.pull(up, top, pin, ohms[0])
        self.pull(down, other or pin, bottom, ohms[1])

    def parts(self) -> list[tuple]:
        self.net.ins = [x for x, _ in self.ins]
        return [("LOGIC", self.vdd, self.gnd, [p for _, p in self.ins], self.ends, pack(self.net)), *self.model]


def one(part: Part, pattern: str) -> Leg | None:
    """The first leg of this name, if every leg that matches has the same name."""
    legs = like(part, pattern)
    return legs[0] if legs and len({bare(p.raw) for p in legs}) == 1 else None


def _ground(part: Part, pattern=r"(?:[AP]|S|LS)?GND\w*(?:\(PPAD\))?|COM|VSS|V-|VEE") -> tuple[str, list[tuple], list[Leg]] | None:
    legs = [p for p in like(part, pattern)]
    return (legs[0].name, tie(legs), legs) if legs else None


# ---- gate drivers

def _peak(part: Part, volts=12.0) -> tuple[float, float]:
    """The resistance of an output that gives the peak current in the description from 12 V."""
    text = spoken(part)
    ma = lambda x, unit: float(x) * (1e-3 if unit == "m" else 1)
    if m := re.search(r"\+?([\d.]+)\s*(m?)A?\s*/\s*-?([\d.]+)\s*(m?)A\b", text):
        up, down = ma(m[1], m[2] or m[4]), ma(m[3], m[4])
    elif m := re.search(r"([\d.]+) ?A peak source and ([\d.]+) ?A peak sink|([\d.]+)-A, ([\d.]+)-A", text, re.I):
        up, down = float(m[1] or m[3]), float(m[2] or m[4])
    elif m := re.search(r"([\d.]+) ?A sink, ([\d.]+) ?A source", text):
        up, down = float(m[2]), float(m[1])
    else:
        up = down = current(text) or 1.0
    return float(f"{volts / up:.2g}"), float(f"{volts / down:.2g}")


GATE = {"lockout": "that it works at any supply voltage, without a lockout at low ones", "speed": "that it switches at once, with no dead time"}
# Half-bridge drivers that never turn both outputs on.
INTERLOCK = r"IRS?2(?:103|1084?|1834?|304|308)|IR25606|IRS25606|IR7304|FAN7388|LM2105|2ED21824|L6491"
HIGH, OUT_H, REF, LOW = r"V?B|VB|HB|BOOT|BST|BOOST", r"HO|UGATE|GH|DH|HVG|TG", r"VS|HS|PHASE|SH|TS|OUT", r"LO|LGATE|GL|DL|LVG"


def half_bridge(part: Part) -> Known | None:
    """High and low side drivers. The high one floats on its own VB and VS."""
    if part.says("self.oscillating|isolat|galvanic|GaN|full bridge|dimmer|protection, |overcurrent") and not part.name.startswith("IRS2001"):
        return None
    rows = []
    for n in ("", "1", "2", "3"):
        legs = [one(part, f"(?:{x}){n}") for x in (HIGH, OUT_H, REF, LOW, r"HIN|HI|INH|IN_?H", r"LIN|LI|INL|IN_?L")]
        if legs[0] and legs[1] and legs[2]:
            rows.append(legs)
    vcc, vdd = one(part, r"VCC|GVDD") or one(part, "VDD"), one(part, "VDD")
    com, vss = one(part, "COM|PGND|P?GND") or one(part, "VSS|SGND"), one(part, "VSS|SGND")
    if not rows or not vcc or not com:
        return None
    ref = vss or com
    known = {id(p) for r in rows for p in r if p} | {id(p) for p in (vcc, vdd, com, vss) if p}
    single = one(part, "IN|PWM|INP") if len(rows) == 1 else None
    stop = [p for p in part.legs if bare(p.raw) in ("SD", "EN", "SD/OD", "DIS")]
    rest = [p for p in part.legs if id(p) not in known and p is not single and p not in stop]
    if any(p for p in rest if not re.fullmatch(PAD + r"|DT|RDT|CP[+-]|EN/NC|NC|GND|VSS|COM|DEL", bare(p.raw))):
        return None
    d = Drive(vdd.name if vdd else vcc.name, ref.name)
    go = []
    for p in stop:
        off = bare(p.raw) in ("SD", "DIS", "SD/OD") and "~" not in p.raw
        # ~SD and EN let it run while high.
        sig = d.see(Leg(p.name, p.raw.replace("~", ""), p.num, p.type, p.unit), idle=not off)
        go.append(d.net.no(sig) if off else sig)
    model, r = [load(vcc.name, com.name)], _peak(part)
    if vss and vss is not com:
        model.append(("LIMIT", com.name, vss.name, 25.0))
    if vdd and vdd is not vcc:
        model.append(("LIMIT", vdd.name, ref.name, 25.0))
    for b, ho, s, lo, hin, lin in rows:
        if hin and lin:
            h, l = d.see(hin, idle="~" in hin.raw), d.see(lin, idle="~" in lin.raw)
            if re.match(INTERLOCK, part.name):
                h, l = d.net.all(h, d.net.no(l)), d.net.all(l, d.net.no(h))
        elif single and not hin and not lin:
            h = d.see(single, idle=False)
            l = d.net.no(h)
        else:
            return None
        h, l = (d.net.all(x, *go) for x in (h, l))
        d.push(h, d.net.no(h), b.name, s.name, ho.name)
        model.append(("LIMIT", b.name, s.name, 25.0))
        if lo:
            d.push(l, d.net.no(l), vcc.name, com.name, lo.name)
        elif not single:
            return None
        if part.says("bootstrap diode"):
            model.append(("D", vcc.name, b.name, .9, .05))
    ic = part.name.startswith(("IR", "2ED", "FAN", "L6491", "LF"))
    text = re.sub(r"\d+ ?V", "", part.about)
    props, assumed = taken(Part(part.name, text, part.legs), *((10.0, 20.0, 25.0, 2e-4) if ic else (4.5, 5.5, 7.0, 2e-4) if part.name.startswith("BDR") else (8.0, 14.0, 18.0, 2e-4)))
    props |= {"r_up": r[0], "r_down": r[1]}
    assumed |= {"r_up": f"the resistance of its outputs ({r[0]:g} \u03a9 up and {r[1]:g} \u03a9 down, from its peak current)", "level": "that its inputs switch at about 1.6 V", **GATE}
    ties = [t for name in {bare(p.raw) for p in part.legs if p.type in ("ground", "power_in")} for t in tie(like(part, re.escape(name)))]
    types = {**{x.name: "passive" for row in rows for x in (row[0], row[2])}, com.name: "ground", **{p.name: "passive" for p in like(part, PAD)}}
    return Known(props, {**SUPPLY, **UP}, [*model, *d.parts(), *ties], assumed, types)


def bridge_driver(part: Part) -> Known | None:
    """The HIP4082: two half-bridges, where a low side that is on holds its high side off."""
    if not part.name.startswith("HIP4082"):
        return None
    by = {bare(p.raw): p for p in part.legs}
    v, g = by["VDD"].name, by["VSS"].name
    d = Drive(v, g)
    on = d.net.no(d.see(by["DIS"], idle=False))
    model, r = [load(v, g)], _peak(part)
    for x in "AB":
        l = d.net.all(d.see(by[x + "LI"], idle=True), on)
        h = d.net.all(d.see(by[x + "HI"], idle=True), on, d.net.no(l))
        d.push(h, d.net.no(h), by[x + "HB"].name, by[x + "HS"].name, by[x + "HO"].name)
        d.push(l, d.net.no(l), v, g, by[x + "LO"].name)
        model.append(("LIMIT", by[x + "HB"].name, by[x + "HS"].name, 20.0))
    return Known({**supply(8.5, 15.0, 20.0, .002), "r_up": r[0], "r_down": r[1]}, {**SUPPLY, **UP}, [*model, *d.parts()],
                 {"r_up": f"the resistance of its outputs ({r[0]:g} \u03a9)", "v_max": "its supply (8.5 to 15 V)", "amps": "the current it uses (2 mA)", **GATE}, {by[x].name: "passive" for x in ("AHB", "BHB", "AHS", "BHS")})


def low_side(part: Part) -> Known | None:
    """Gate drivers from one supply: each output follows its input, or is its opposite."""
    if part.says("half.?bridge|high.side|isolat|galvanic|opto|IGBT gate|protection|true differential"):
        return None
    vcc, gnd = one(part, r"VDD|VCC|VS|V\+"), one(part, "GND|V-")
    if not vcc or not gnd:
        return None
    outs, ins, enables, plus, minus, split = {}, {}, {}, [], [], {}
    driven = {p.raw for p in part.legs if p.type == "output"}
    for p in part.legs:
        x = bare(p.raw)
        if p.raw in driven and (m := re.fullmatch(r"OUT(?:PUT)?_?([AB12]?)", x)):
            outs.setdefault(m[1], []).append(p)
        elif p.type == "output" and (m := re.fullmatch(r"OUT_?([HL])", x)):
            split[m[1]] = p
        elif m := re.fullmatch(r"(?:IN|INPUT|PWM)_?([AB12]?)", x):
            ins[m[1]] = p
        elif m := re.fullmatch(r"EN_?([AB12]?)", x):
            enables[m[1]] = p
        elif x == "IN+":
            plus.append(p)
        elif x == "IN-":
            minus.append(p)
        elif not re.fullmatch(r"VDD|VCC|VS|V\+|GND|V-|" + PAD, x):
            return None
    d = Drive(vcc.name, gnd.name)
    r = _peak(part)
    if plus and minus and not ins and (outs or len(split) == 2):
        sig = d.net.all(d.see(plus[0], idle=False), d.net.no(d.see(Leg(minus[0].name, "IN-", minus[0].num, "input", 0), idle=True)))
        if split:
            d.push(sig, d.net.no(sig), vcc.name, gnd.name, split["H"].name, split["L"].name)
        else:
            d.push(sig, d.net.no(sig), vcc.name, gnd.name, outs[""][0].name)
    elif ins and set(ins) == set(outs) and set(enables) <= set(ins) and not split:
        for x, p in ins.items():
            low = "~" in outs[x][0].raw
            sig = d.see(p, idle=False)
            if low:
                sig = d.net.no(sig)
            if x in enables:
                sig = d.net.all(sig, d.see(enables[x], idle=True))
            d.push(sig, d.net.no(sig), vcc.name, gnd.name, outs[x][0].name)
    else:
        return None
    props, assumed = taken(part, *((4.75, 5.25, 5.7, 2e-4) if part.name.startswith("LMG") else (4.5, 18.0, 20.0, 1e-3)))
    if m := re.search(r"([\d.]+) ?- ?([\d.]+) ?V", spoken(part)):
        props |= {"v_min": float(m[1]), "v_max": float(m[2]), "v_abs_max": max(float(m[2]) * 1.1, 20.0)}
    props |= {"r_up": r[0], "r_down": r[1]}
    assumed |= {"r_up": f"the resistance of its outputs ({r[0]:g} \u03a9 up and {r[1]:g} \u03a9 down, from its peak current)", "level": "that its inputs switch at about 1.6 V", **GATE}
    ties = [t for legs in (like(part, r"VDD|VCC|VS|V\+"), like(part, "GND|V-"), *outs.values()) for t in tie(legs)]
    return Known(props, {**SUPPLY, **UP}, [load(vcc.name, gnd.name), *d.parts(), *ties], assumed, {gnd.name: "ground", **{p.name: "passive" for p in like(part, PAD)}})


def follower_pair(part: Part) -> Known | None:
    """The ZXGD300x: an NPN that pulls up and a PNP that pulls down."""
    by = {bare(p.raw): p.name for p in part.legs}
    gnd, src, inp = by.get("GND") or by.get("VEE"), by.get("SOURCE") or by.get("SRC"), by.get("IN") or by.get("IN1")
    if not part.name.startswith("ZXGD") or not (gnd and src and inp and "SINK" in by and "VCC" in by):
        return None
    top = 40.0 if part.says(r"40 ?V") else {"ZXGD3001": 12.0, "ZXGD3002": 20.0, "ZXGD3003": 40.0, "ZXGD3004": 40.0}.get(part.name[:8], 12.0)
    model = [("LIMIT", by["VCC"], gnd, "$v_abs_max"), ("NPN", inp, by["VCC"], src, "$beta"), ("PNP", by.get("IN2") or inp, gnd, by["SINK"], "$beta")]
    return Known({"v_abs_max": top, "beta": 400.0}, {"v_abs_max": "V", "beta": ""}, model, {"beta": "the gain of its transistors (400)", "v_abs_max": f"the most supply it takes ({top:g} V)"}, {inp: "passive", **({by["IN2"]: "passive"} if "IN2" in by else {})})


def isolated_driver(part: Part) -> Known | None:
    """Gate drivers whose output side has a supply of its own: optocouplers, and the UCC21520 and STGAP2S."""
    r, by = _peak(part), {bare(p.raw): p for p in part.legs}
    props = {**supply(10.0, 30.0, 35.0, .002), "r_up": r[0], "r_down": r[1]}
    assumed = {"r_up": f"the resistance of its outputs ({r[0]:g} \u03a9 up and {r[1]:g} \u03a9 down, from its peak current)", "v_max": "the supply of its output side (10 to 30 V)", "amps": "the current it uses (2 mA)", **GATE}
    model, types = [], {}
    if part.says("gate drive optocoupler"):
        for i, legs in enumerate(part.units().values()):
            at = {x: [p.name for p in legs if bare(p.raw) == x] for x in ("A", "C", "VO", "VCC", "VEE")}
            if not all(at.values()):
                return None
            a, k, out, v, g = (x[0] for x in at.values())
            d = Drive(v, g)
            d.net.given.add("lit")
            d.ins.append(("lit", f"*g{i}"))
            d.push("lit", d.net.no("lit"), v, g, out)
            # Lit at 2.5 mA with a 20 V supply.
            own = [load(v, g), *lamp(a, k, f"l{i}"), ("CTRL", f"*l{i}s", k, f"*g{i}", g, 4000.0, {"how": "VCVS"}), *(("R", out, x, 1e-4) for x in at["VO"][1:]), *d.parts()]
            model += _renamed(own, i)
        assumed |= {"led_on": "the LED current that switches it (about 2.5 mA)", "vf": "the drop of its LED (1.5 V at 10 mA)", "led_max": "the most its LED takes (25 mA)"}
        return Known({**props, "vf": 1.5, "i_ref": .01, "led_max": .025}, {**SUPPLY, **UP, "vf": "V", "i_ref": "A", "led_max": "A"}, model, assumed)
    if re.match("UCC21520", part.name) and {"VCCI", "GND", "INA", "INB", "DIS"} <= set(by):
        v, g = by["VCCI"].name, by["GND"].name
        d = Drive(v, g)
        on = d.net.no(d.see(by["DIS"], idle=False))
        for x in "AB":
            sig = d.net.all(d.see(by["IN" + x], idle=False), on)
            d.push(sig, d.net.no(sig), by["VDD" + x].name, by["VSS" + x].name, by["OUT" + x].name)
            model.append(load(by["VDD" + x].name, by["VSS" + x].name))
        model += tie(like(part, "VCCI"))
        top, types = 18.0, {by["VSS" + x].name: "ground" for x in "AB"}
    elif part.name.startswith("STGAP2S") and {"VDD", "GND", "IN+", "IN-", "VH", "GNDISO"} <= set(by):
        v, g, vh, low = by["VDD"].name, by["GND"].name, by["VH"].name, by["GNDISO"].name
        d = Drive(v, g)
        sig = d.net.all(d.see(by["IN+"], idle=False), d.net.no(d.see(by["IN-"], idle=False)))
        up, down = by.get("GON") or by["GOUT"], by.get("GOFF") or by["GOUT"]
        d.push(sig, d.net.no(sig), vh, low, up.name, down.name)
        if "CLAMP" in by:
            d.pull(d.net.no(sig), by["CLAMP"].name, low, "$r_down")
        model.append(load(vh, low))
        top, types = 5.5, {low: "ground"}
    else:
        return None
    props |= {"v_logic_max": top}
    assumed |= {"v_logic_max": f"the most supply its input side takes ({top:g} V)", "level": "that its inputs switch at about 1.6 V"}
    return Known(props, {**SUPPLY, **UP, "v_logic_max": "V"}, [("LIMIT", v, g, "$v_logic_max"), *model, *d.parts()], assumed, {**types, g: "ground"})


def _renamed(model: list, i: int) -> list:
    """The same with the inner points of the logic told apart by channel."""
    new = lambda x: re.sub(r"^\*(o\d+|j\d+\w)$", rf"*c{i}\1", x) if isinstance(x, str) else [new(y) for y in x] if isinstance(x, list) else x
    return [tuple(new(x) for x in m) for m in model]


# ---- motor bridges

# Name: least and most motor supply, the most it survives, mA, ohms of a high and of a low switch.
BRIDGES = (("A495[0-4]", 8, 40, 45, 6, .35, .35), ("DRV8212P", 1.65, 11, 12, 1, .14, .14), ("DRV8837C?|DRV8838", 1.8, 11, 12, .3, .14, .14), ("DRV8220", 4.5, 18, 20, .5, .5, .5), ("DRV8231A?", 4.5, 33, 35, 3, .3, .3),
           ("DRV8833", 2.7, 10.8, 11.8, 1.7, .2, .16), ("DRV8847", 2.7, 18, 20, 1.6, .5, .5), ("DRV8848", 4, 18, 20, 3, .55, .35), ("DRV887[0-2]", 6.5, 45, 50, 3, .3, .26), ("MAX2220[17]", 4.5, 36, 40, 3, .18, .18), ("CP2119", 3, 18, 20, 1, .036, .035), ("CP3119", 3, 30, 32, 1, .055, .055), ("TB6612", 2.5, 13.5, 15, 1.1, .25, .25))
CHOP = "that it never limits or chops the current, whatever its VREF, ILIM or sense pins get"


def motor_bridge(part: Part) -> Known | None:
    """MOSFET H-bridges with two inputs for each motor: one high drives it, both high brake it, both low let it run free."""
    row = next((r[1:] for r in BRIDGES if re.match(rf"(?:{r[0]})(?![0-9])", part.name)), None)
    vm, vcc = one(part, "VM[123]?|VMOT|VBB") or (like(part, "VM[123]") or [None])[0], one(part, "VCC")
    if not vm and part.name.startswith("CP"):
        vm, vcc = vcc, None
    ground = _ground(part, r"P?A?GND\w*")
    if not row or not vm or not ground:
        return None
    by = defaultdict(list)
    for p in part.legs:
        by[bare(p.raw)].append(p)
    get = lambda x: by[x][0].name if x in by else None
    gnd = ground[0]
    logic = vcc or vm
    d = Drive(logic.name, gnd, ttl=True)
    awake = [d.see(Leg(p.name, p.raw.replace("~", ""), p.num, p.type, p.unit), idle=False) for x in ("SLEEP", "STBY", "NSLEEP") for p in by.get(x, [])]
    bridges = []
    if "AIN1" in by:
        for x in "AB":
            ends = (f"{x}O1", f"{x}O2") if f"{x}O1" in by else (f"{x}OUT1", f"{x}OUT2")
            bridges.append((f"{x}IN1", f"{x}IN2", *ends, get(f"{x}ISEN") or gnd, by.get(f"PWM{x}")))
    elif {"IN1/PH", "IN2/EN"} <= set(by):
        bridges.append(("IN1/PH", "IN2/EN", "OUT1", "OUT2", gnd, None))
    elif {"PH", "EN"} <= set(by):
        bridges.append(("PH", "EN", "OUT1", "OUT2", gnd, "phase"))
    elif {"FI", "BI", "FO", "BO"} <= set(by):
        bridges.append(("FI", "BI", "FO", "BO", gnd, None))
    elif "IN1" in by:
        bridges.append(("IN1", "IN2", "OUT1", "OUT2", get("LSS") or get("ISEN") or get("ISEN12") or get("LSS12") or gnd, None))
        if "IN3" in by:
            bridges.append(("IN3", "IN4", "OUT3", "OUT4", get("ISEN34") or get("LSS34") or gnd, None))
    if not bridges or any(x not in by for b in bridges for x in b[:4]):
        return None
    lo, hi, top, ma, up, down = row
    model = []
    for a, b, o1, o2, foot, how in bridges:
        p, q = d.see(by[a][0], idle=False), d.see(by[b][0], idle=False)
        n = d.net
        if how == "phase":
            h1, h2 = n.all(p, q, *awake), n.all(n.no(p), q, *awake)
            l1, l2 = n.all(n.no(h1), *awake) if awake else n.no(h1), n.all(n.no(h2), *awake) if awake else n.no(h2)
        else:
            on = [d.see(how[0], idle=False)] if how else []
            any_, h1, h2 = n.any(p, q), n.all(p, n.no(q), *on, *awake), n.all(q, n.no(p), *on, *awake)
            l1, l2 = n.all(any_, n.no(h1), *awake), n.all(any_, n.no(h2), *awake)
        for h, l, o in ((h1, l1, o1), (h2, l2, o2)):
            pin = by[o][0].name
            d.push(h, l, vm.name, foot, pin)
            model += tie(by[o])
    feet = {b[4] for b in bridges} - {gnd}
    ties = [t for x in ("VM", "VBB", "VM1", "VM2", "VM3") for t in tie(by.get(x, []))] + ([("R", vm.name, by[x][0].name, .003) for x in ("VM2", "VM3") if x in by and "VM1" in by]) + ground[1]
    props = {**supply(lo, hi, top, ma / 1000), "r_up": up, "r_down": down}
    if vcc:
        props["v_logic_max"] = 6.0 if part.name.startswith("TB") else 7.0 if part.name.startswith("DRV883") else 5.75
    assumed = {"r_up": f"the resistance of its switches ({up:g} \u03a9 high and {down:g} \u03a9 low)", "v_max": f"its supply ({lo:g} to {hi:g} V, at most {top:g} V)", "amps": f"the current it uses ({ma:g} mA)", "level": "that its inputs switch at about 1.6 V", "limit": CHOP,
               "speed": "that it switches at once, with no dead time", **({"v_logic_max": f"the most its VCC takes ({props['v_logic_max']:g} V)"} if vcc else {})}
    if "MODE" in by:
        assumed["mode"] = "that its MODE pin asks for two inputs for each motor"
    others = {p.name: "bidirectional" for p in part.legs if p.type == "input" and p.name not in {x[1] for x in d.ins} and not re.fullmatch(r"[AB]?IN\d.*|PWM[AB]|PH|EN|~?\{?SLEEP\}?|STBY|IN\d.*", bare(p.raw))}
    return Known(props, {**SUPPLY, **UP, "v_logic_max": "V"}, [load(vm.name, gnd), *([("LIMIT", vcc.name, gnd, "$v_logic_max")] if vcc else []), *model, *d.parts(), *ties], assumed,
                 {gnd: "ground", **others, **{f: "passive" for f in feet}, **{p.name: "passive" for p in like(part, PAD + "|PPAD")}})


def half_bridges(part: Part) -> Known | None:
    """Motor drivers whose outputs each have inputs of their own."""
    by = {}
    for p in part.legs:
        by.setdefault(bare(p.raw), p)
    vm, grounds = one(part, "VS|VCC"), like(part, "GND[AB]?")
    if not vm or not grounds:
        return None
    g = grounds[0].name
    d = Drive(vm.name, g)
    see = lambda x, idle: d.see(Leg(by[x].name, by[x].raw.replace("~", ""), by[x].num, by[x].type, by[x].unit), idle=idle)
    rows = []
    if part.name.startswith("VNH"):
        lo, hi, top, ma, ohms = 5.5, 24.0, 41.0, 12, .0095 if part.name.startswith("VNH2") else .009
        chop = see("PWM", False)
        for x in "AB":
            on, sig = see(next(y for y in by if y.startswith("EN/") and y.endswith(x)), True), see("IN" + x, False)
            rows.append((d.net.all(sig, on), d.net.all(d.net.no(sig), chop, on), "OUT" + x, grounds[min("AB".index(x), len(grounds) - 1)].name))
    elif re.match("STSPIN23[03]", part.name):
        lo, hi, top, ma, ohms = 1.8, 10.0, 11.0, 1, .2
        on = [see(x, False) for x in by if x in ("STBY", "STBY/RESET")] + [see(x, True) for x in by if x in ("EN/FLT", "EN/FAULT")]
        for x in "UVW":
            if f"IN{x}H" in by:
                a, b = see(f"IN{x}H", False), see(f"IN{x}L", False)
                a, b = d.net.all(a, d.net.no(b), *on), d.net.all(b, d.net.no(a), *on)
            else:
                sig, use = see("IN" + x, False), see("EN" + x, False)
                a, b = d.net.all(sig, use, *on), d.net.all(d.net.no(sig), use, *on)
            rows.append((a, b, "OUT" + x, by.get("SENSE" + x, by.get("SENSEVW", by.get("SENSEU"))).name))
    else:
        return None
    model = [load(vm.name, g), *tie(like(part, "VS|VCC")), *tie(grounds)]
    for a, b, o, foot in rows:
        d.push(a, b, vm.name, foot, by[o].name)
        model += tie(like(part, o))
    assumed = {"r_up": f"the resistance of its switches ({ohms:g} \u03a9)", "v_max": f"its supply ({lo:g} to {hi:g} V, at most {top:g} V)", "amps": f"the current it uses ({ma:g} mA)", "level": "that its inputs switch at about 1.6 V", "limit": CHOP, "speed": "that it switches at once, with no dead time"}
    return Known({**supply(lo, hi, top, ma / 1000), "r_up": ohms, "r_down": ohms}, {**SUPPLY, **UP}, [*model, *d.parts()], assumed,
                 {g: "ground", **{x.name: "passive" for x in like(part, "SENSE\\w*|OUT[ABUVW]|" + PAD)}, **{p.name: "bidirectional" for p in part.legs if p.type in ("open_collector", "output") and not p.raw.startswith("OUT")}})


def bipolar_bridge(part: Part) -> Known | None:
    """The L293, SN754410 and L298: half-bridges of ordinary transistors, let go by an enable pin."""
    by = defaultdict(list)
    for p in part.legs:
        by[bare(p.raw)].append(p)
    ground = _ground(part, "GND")
    if m := re.match(r"L293D?$|SN754410|L293E", part.name):
        e = part.name == "L293E"
        logic, motor = ("VSS", "VS") if e else ("VCC1", "VCC2")
        rows = [(f"IN{i}" if e else f"{i}A", f"OUT{i}" if e else f"{i}Y", next((x for x in by if re.sub(r"[,EN]", "", x) == ("12" if i < 3 else "34")), None), f"SENSE{i}" if e else None) for i in range(1, 5)]
        lo, hi, amps, up, down = 4.5, 36.0, .6 if "D" in part.name else 1.0, 1.4, 1.2
        clamps = part.name != "L293" and not e
    elif re.match("L298", part.name):
        logic, motor = "VSS", "VS"
        rows = [(f"IN{i}", f"OUT{i}", "ENA" if i < 3 else "ENB", "SENSEA" if i < 3 else "SENSEB") for i in range(1, 5)]
        lo, hi, amps, up, down, clamps = 4.5, 46.0, 1.0, 1.35, 1.2, False
    else:
        return None
    if not ground or logic not in by or motor not in by or any(x not in by for r in rows for x in r if x) or any(r[2] is None for r in rows):
        return None
    v, vs, g = by[logic][0].name, by[motor][0].name, ground[0]
    d = Drive(v, g)
    on = {x: d.see(by[x][0], idle=True) for x in dict.fromkeys(r[2] for r in rows)}
    model = [("LIMIT", vs, g, hi if hi > 40 else 36.0), load(v, g)]
    for i, (a, y, e, s) in enumerate(rows):
        sig, pin, foot = d.see(by[a][0], idle=True), by[y][0].name, by[s][0].name if s else g
        # Its transistors drop a steady voltage, so each switch has a diode after it.
        d.pull(d.net.all(sig, on[e]), vs, f"*t{i}", "$ohms")
        d.pull(d.net.all(d.net.no(sig), on[e]), f"*b{i}", foot, "$ohms")
        model += [("D", f"*t{i}", pin, "$v_top", "$i_ref"), ("D", pin, f"*b{i}", "$v_low", "$i_ref"), *tie(by[y])]
        if clamps:
            model += [("D", pin, vs, 1.3, .6), ("D", g, pin, 1.3, .6)]
    props = {**supply(4.5, 7.0, 7.0, .03), "v_top": up, "v_low": down, "i_ref": amps, "ohms": .2}
    assumed = {"v_top": f"what its transistors drop ({up:g} V high and {down:g} V low, at {amps:g} A)", "v_max": "its logic supply (4.5 to 7 V)", "amps": "the current it uses (30 mA)", "ohms": "0.2 \u03a9 in each of its switches", "level": "that its inputs switch at about 1.6 V"}
    return Known(props, {**SUPPLY, "v_top": "V", "v_low": "V", "i_ref": "A", "ohms": "\u03a9"}, [*model, *d.parts(), *tie(by[logic]), *tie(by[motor]), *ground[1]], assumed,
                 {g: "ground", **{by[r[3]][0].name: "passive" for r in rows if r[3]}, **{p.name: "passive" for p in like(part, PAD)}})


# ---- power switches

def load_switch(part: Part) -> Known | None:
    """A switch between IN and OUT that its enable pin closes. Its current limit is left out."""
    vin, out, gnd = one(part, r"V?IN1?"), one(part, "V?OUT1?"), one(part, "GND|VSS")
    turns = [p for p in part.legs if re.fullmatch(r"EN|ON|ENABLE|EN/UVLO|EN[AB]|EN\d|ON/OFF", bare(p.raw))]
    known = r"VCC|VBIAS|FLG|FLAGB?|FAULT|FLT|OC\d?|SET|ILIM|ISET|CT|QOD|SS|PG|SR|BLEED|DV/DT|DVDT|CSLEW|ST|ILM|NC|OVLO/OVCSEL|FLG[AB]|OC\d|V?IN\d?|V?OUT\d?|V?OUT[AB]|GND|VSS|" + PAD
    if not vin or not gnd or not turns or not part.says(r"switch|fuse|\d ?A, .*active (?:high|low) en") or part.says("controller|HDMI|transformer|low.side"):
        return None
    if any(p not in turns and not re.fullmatch(known, bare(p.raw)) for p in part.legs):
        return None
    pairs = []
    for t in turns:
        tag = re.sub(r"^(EN|ON|ENABLE|EN/UVLO|ON/OFF)", "", bare(t.raw)) if bare(t.raw) not in ("ENABLE", "EN/UVLO", "ON/OFF") else ""
        outs = like(part, f"V?OUT{tag}")
        feed = like(part, f"V?IN{tag}") or (like(part, "V?IN1") if tag in ("1", "2") else like(part, "V?IN2") if tag in ("3", "4") else []) or like(part, "V?IN")
        if not outs or not feed:
            return None
        pairs.append((t, feed, outs))
    text = spoken(part)
    m = re.search(r"([\d.]+) ?m(?:\u03a9|\u2126|ohm)", text, re.I) or re.search(r"(\d+) ?mohms? on", text, re.I) or re.search(r"(\d+) milliohm", text)
    ohms = float(m[1]) / 1000 if m else .1
    props, assumed = taken(part, 2.7, 5.5, 6.0, 5e-5)
    if said := span(text, r"@ ?(?:input|,|V? ?load|low|-)", r", @,", r"^@,", r"\b@ operat", r"@ .*eFuse", r"^@"):
        props |= {"v_min": said[0], "v_max": said[1], "v_abs_max": max(round(said[1] * 1.1, 1), said[1])}
        assumed = {"v_abs_max": f"the most it survives ({props['v_abs_max']:g} V)", "amps": assumed["amps"]}
    elif v := re.match(r"5V/12V eFuse", text):
        props |= {"v_min": 4.5, "v_max": 18.0, "v_abs_max": 20.0}
        assumed["v_max"] = "the supply it takes (4.5 to 18 V)"
    props["r_on"] = ohms
    if not m:
        assumed["r_on"] = "its resistance while it is on (0.1 \u03a9)"
    assumed |= {"limit": "that it never limits the current or shuts down", "level": "that its enable pin switches at about 1 V"}
    g, model, ties = gnd.name, [load(vin.name, gnd.name)], tie(like(part, "GND|VSS"))
    model += [("LIMIT", p.name, g, 6.0) for p in like(part, "VCC|VBIAS")[:1]]
    for i, (t, feed, outs) in enumerate(pairs):
        f, on = feed[0].name, t.name
        if "~" in t.raw:
            model += [("NMOS", t.name, f"*n{i}", g, .6, 1.2, 100.0), ("R", f, f"*n{i}", 1e6)]
            on = f"*n{i}"
        model += [*contact(on, g, f, outs[0].name, "$r_on", f"s{i}"), *tie(outs)]
        if f != vin.name and ("LIMIT", f, g, "$v_abs_max") not in model:
            model.append(("LIMIT", f, g, "$v_abs_max"))
        ties += [t_ for t_ in tie(feed) if t_ not in ties]
    return Known(props, {**SUPPLY, "r_on": "\u03a9"}, [*model, *ties], assumed, {g: "ground", **{o.name: "passive" for _, _, outs in pairs for o in outs}, **{p.name: "bidirectional" for p in part.legs if p.type == "input" and p not in turns and p is not vin and not re.fullmatch("V?IN\\d?", bare(p.raw))},
                 **{p.name: "passive" for p in like(part, PAD)}})


def smart_high(part: Part) -> Known | None:
    """Protected high-side switches. With a ground pin the input switches on when high; without one it does when pulled down."""
    if not part.says("high.?side"):
        return None
    vcc, gnd = one(part, "VCC|VBB|VS"), one(part, "GND")
    chans, grounds = [], [p for p in part.legs if re.fullmatch(r"GND[\d/]+", p.raw)]
    gnd = gnd or (grounds or [None])[0]
    for n in ("", "1", "2", "3", "4"):
        i, o = one(part, f"IN{n}"), like(part, f"OUT{n}")
        if i and o:
            chans.append((i, o, next((p.name for p in grounds if n and n in p.raw), gnd.name if gnd else None)))
    known = r"IN\d?|OUT\d?|VCC|VBB|VS|GND[\d/]*|DG\d?|IS|IFB\d?|ST[\d/]*|DEN|CB|NC|" + PAD
    if not vcc or not chans or any(p.raw and not re.fullmatch(known, bare(p.raw)) for p in part.legs):
        return None
    text = spoken(part)
    m, amps = re.search(r"([\d.]+) ?m(?:\u03a9|\u2126|Ohm)", text, re.I), re.findall(r"(?<![\d.])([\d.]+) ?A\b", text)
    volts = [float(x) for x in re.findall(r"(?:(?<![\d.])|(?<=\.\.))(\d+(?:\.\d+)?) ?V\b", text)]
    if not volts:
        return None
    top, rate = max(volts), float(amps[0]) if amps else 5.0
    ohms = float(m[1]) / 1000 if m else float(f"{.35 / rate ** .95:.2g}")
    props = {**supply(5.5, round(min(top * .8, 60), 1), top, .003), "r_on": ohms}
    assumed = {"v_max": f"the supply it is meant for (5.5 to {props['v_max']:g} V)", "amps": "the current it uses (3 mA)", "limit": "that it never limits the current or shuts down, and that its status and sense pins do nothing",
               **({} if m else {"r_on": f"its resistance while it is on ({ohms * 1000:g} m\u03a9, going by its current)"})}
    v = vcc.name
    model = [("LIMIT", v, x.name, "$v_abs_max") for x in (chans[0][1][:1] if not gnd else [])] or [load(v, gnd.name)]
    if gnd:
        assumed["level"] = "that its input switches at about 2 V"
    else:
        assumed["pull_up"] = "that its input is held at its supply through 10 k\u03a9, and switches it on when pulled well below that"
        assumed.pop("amps")
        props = {k: x for k, x in props.items() if k in ("v_abs_max", "r_on")}
        assumed.pop("v_max")
    model += [("LIMIT", v, p.name, "$v_abs_max") for p in grounds if p is not gnd]
    for i, (a, outs, low) in enumerate(chans):
        if gnd:
            model += [("R", a.name, low, 1e5), ("CTRL", a.name, low, f"*c{i}", low, .5, {"how": "VCVS"}), *contact(f"*c{i}", low, v, outs[0].name, "$r_on", f"s{i}")]
        else:
            model += [("R", v, a.name, 1e4), ("CTRL", v, a.name, f"*c{i}", outs[0].name, .4, {"how": "VCVS"}), *contact(f"*c{i}", outs[0].name, v, outs[0].name, "$r_on", f"s{i}")]
        model += tie(outs)
    same = like(part, "VCC|VBB|VS") + [p for p in part.legs if not p.raw and part.name.startswith("IPS")]
    return Known(props, {**SUPPLY, "r_on": "\u03a9"}, [*model, *tie(same)], assumed, {**({gnd.name: "ground"} if gnd else {}), **{p.name: "ground" for p in grounds}, **{o.name: "passive" for _, outs, _ in chans for o in outs}, **({} if gnd else {c[0].name: "passive" for c in chans})})


def smart_low(part: Part) -> Known | None:
    """Protected low-side switches: a MOSFET with a logic-level gate."""
    if not part.says("low side switch"):
        return None
    volts, amps, model = part.amount(r"\b(\d+)V"), current(spoken(part)), []
    for n in ("", "1", "2"):
        d, i, s = like(part, f"D{n}"), like(part, f"IN{n}"), like(part, f"S{n}")
        if d and i and s:
            model += [("NMOS", i[0].name, d[0].name, s[0].name, 1.6, 4.5, "$r_on", {"v_ds": "$v_ds_max"}), ("R", i[0].name, s[0].name, 2e4), *tie(d), *tie(s)]
    if not model or not volts or not amps:
        return None
    ohms = float(f"{.25 / amps:.2g}")
    return Known({"r_on": ohms, "v_ds_max": volts}, {"r_on": "\u03a9", "v_ds_max": "V"}, model, {"r_on": f"its resistance while it is on ({ohms:g} \u03a9, going by its current)", "level": "that its input switches on between 1.6 and 4.5 V", "limit": "that it never limits the current or shuts down"},
                 {i.name: "passive" for i in part.legs if bare(i.raw).startswith("IN")})


# ---- analogue switches

SW_UNITS = {**SUPPLY, "r_on": "\u03a9"}
RAILS = {"DG": (5.0, 36.0, 44.0), "MAX": (4.5, 30.0, 44.0), "ADG4": (5.0, 30.0, 44.0), "ADG14": (5.0, 33.0, 35.0), "ADG12": (3.0, 33.0, 35.0), "ADG6": (2.0, 12.0, 13.0), "TS": (1.65, 5.5, 6.5), "FSA": (1.65, 5.5, 6.0), "NC7": (1.65, 5.5, 7.0), "TMUX405": (5.0, 24.0, 28.0),
         "TMUX": (1.1, 5.5, 6.0), "CD4": (3.0, 18.0, 20.0), "HEF": (3.0, 15.0, 18.0), "NX3L": (1.4, 4.3, 4.6), "ADG": (1.8, 5.5, 7.0), "CBT": (3.0, 3.6, 4.6), "SN74CBT": (4.0, 5.5, 7.0), "NMUX": (1.5, 5.5, 6.0), "MAX147": (3.0, 5.5, 6.0)}


def _switchboard(part: Part, ohms: float | None):
    """The logic, the supplies and the assumptions every analogue switch shares."""
    vcc, gnd = one(part, r"VDD|VCC|V\+"), one(part, "GND")
    if not vcc or not (gnd := gnd or one(part, "VSS|V-")):
        return None
    minus = one(part, "VSS|VEE|V-")
    low = minus.name if minus and minus is not gnd else None
    rails_ = next(v for k, v in sorted(RAILS.items(), key=lambda x: -len(x[0])) if part.name.startswith(k)) if any(part.name.startswith(k) for k in RAILS) else None
    if not rails_:
        return None
    text = spoken(part)
    m = re.search(r"([\d.]+) ?(?:-)?(?:\u03a9|\u2126|ohms?)", text, re.I)
    ohms = ohms or (float(m[1]) if m else None)
    props, assumed = taken(part, *rails_, 1e-5)
    if not low and rails_[1] < 8 and (said := span(text, r"@(?: |$|,)(?!.*\u00b1)")):
        props |= {"v_min": said[0], "v_max": said[1], "v_abs_max": max(round(said[1] * 1.15, 2), said[1])}
        assumed["v_max"] = f"the most it survives ({props['v_abs_max']:g} V)"
    if not ohms:
        ohms = 100.0 if rails_[1] > 8 else 5.0
        assumed["r_on"] = f"the resistance of a closed switch ({ohms:g} \u03a9)"
    props["r_on"] = ohms
    assumed["range"] = "that it passes any voltage, though it really only passes ones between its supplies"
    halves = part.name.startswith(("CD4", "HEF")) or rails_[1] < 8
    if not halves:
        assumed["level"] = "that its control pins switch at about 1.6 V"
    d = Drive(vcc.name, gnd.name, ttl=not halves)
    model = [load(vcc.name, low if low and rails_[1] > 8 and not part.name.startswith(("CD4", "HEF", "TMUX405")) else gnd.name)]
    if low:
        model.append(("LIMIT", vcc.name, low, "$v_abs_max"))
        if gnd.name not in model[0]:
            model.append(("LIMIT", vcc.name, gnd.name, "$v_abs_max"))
    if vl := one(part, "VL"):
        model.append(("LIMIT", vl.name, gnd.name, 7.0 if part.name.startswith("DG") else "$v_abs_max"))
    ties = [t for x in (r"VDD|VCC|V\+", "GND", "VSS|VEE|V-") for t in tie(like(part, x)) if len({bare(p.raw) for p in like(part, x)}) == 1]
    return d, model + ties, props, assumed, {gnd.name: "ground", **({low: "power_in"} if low else {}), **{p.name: "passive" for p in like(part, PAD)}}


def _finish(d, model, props, assumed, types) -> Known:
    return Known(props, dict(SW_UNITS), [*model, *d.parts()], assumed, types)


def mux(part: Part) -> Known | None:
    """One of 4, 8 or 16 channels chosen by address pins, singly or in pairs."""
    if not part.says("multiplex|mux|sp4t|differential channel|8-channel") or part.says("serial|I2C|2-wire"):
        return None
    by = {}
    for p in part.legs:
        by.setdefault(bare(p.raw), p)
    address = next((a for a in (["A0", "A1", "A2", "A3"], ["S0", "S1", "S2", "S3"], ["S1", "S2", "S3"], ["A", "B", "C"], ["IN1", "IN2"]) if a[0] in by and a[1] in by and by[a[0]].type == "input" and by[a[1]].type == "input"), None)
    if not address:
        return None
    address = [a for a in address if a in by and by[a].type == "input"]
    groups = []
    for com, ways in (("D", r"S(\d+)"), ("DA", r"S(\d+)A"), ("DB", r"S(\d+)B"), ("ACOM", r"A(\d)"), ("BCOM", r"B(\d)"), ("Z", r"Y(\d+)"), ("X", r"X(\d+)"), ("Y", r"Y(\d+)"), ("1Z", r"1Y(\d+)"), ("2Z", r"2Y(\d+)"), ("1D", r"1S(\d+)"), ("2D", r"2S(\d+)"), ("1A", r"1B(\d+)"), ("2A", r"2B(\d+)")):
        if com in by and by[com].type != "input":
            found = sorted((int(m[1]), p) for x, p in by.items() if (m := re.fullmatch(ways, x)) and p.type != "input")
            if len(found) == 2 ** len(address):
                groups.append((com[0] if com[0].isdigit() else "", by[com], [p for _, p in found]))
    if not groups:
        return None
    board = _switchboard(part, None)
    if not board:
        return None
    d, *rest = board
    model, props, assumed, types = rest
    bits = [d.see(by[a]) for a in address]
    enable = {}
    for x, p in by.items():
        if m := re.fullmatch(r"([12]?)(EN|E|INH|OE)", x):
            sig = d.see(Leg(p.name, p.raw.replace("~", ""), p.num, p.type, p.unit))
            enable[m[1]] = d.net.no(sig) if "~" in p.raw or m[2] == "INH" else sig
    codes = d.net.code(bits, 2 ** len(bits))
    for tag, com, ways in groups:
        gate = enable.get(tag) or enable.get("")
        for code, way in zip(codes, ways):
            d.join(d.net.all(code, gate) if gate else code, com.name, way.name, "$r_on")
    return _finish(d, model, props, assumed, types)


def toggles(part: Part) -> Known | None:
    """Single and changeover switches. KiCad leaves most of their pins without a name, so pin numbers tell the two ways apart."""
    if part.says("serial|I2C|crosspoint|2-wire"):
        return None
    by = {bare(p.raw): p for p in part.legs if p.raw}
    board = _switchboard(part, None)
    if not board:
        return None
    d, model, props, assumed, types = board
    hold = None
    for x in ("EN", "XSD"):
        if x in by and not any(re.fullmatch(r"EN\d", y) for y in by):
            p = by[x]
            sig = d.see(Leg(p.name, p.raw.replace("~", ""), p.num, p.type, p.unit))
            hold = d.net.no(sig) if "~" in p.raw or x == "XSD" else sig
    both = lambda s: d.net.all(s, hold) if hold else s
    done = 0
    if {"A", "A0", "A1", "B", "C", "S1", "S2", "S3", "INH"} <= set(by):
        on = d.net.no(d.see(by["INH"]))
        for com, s in zip("ABC", ("S1", "S2", "S3")):
            sig = d.see(by[s])
            d.join(d.net.all(d.net.no(sig), on), by[com].name, by[com + "0"].name, "$r_on")
            d.join(d.net.all(sig, on), by[com].name, by[com + "1"].name, "$r_on")
        return _finish(d, model, props, assumed, types)
    if {"COM", "NO0", "NO1", "NO2", "IN1", "IN2"} <= set(by) and part.name.startswith("TS5A3359"):
        for code, x in zip(d.net.code([d.see(by["IN1"]), d.see(by["IN2"])], 4)[1:], ("NO0", "NO1", "NO2")):
            d.join(code, by["COM"].name, by[x].name, "$r_on")
        return _finish(d, model, props, assumed, types)
    if select := by.get("SEL"):
        sig = d.see(select)
        pairs = [(com, a, b) for com, a, b in (*(("D%d" % i, "S%dA" % i, "S%dB" % i) for i in range(1, 5)), ("A", "A0", "A1"), ("B", "B0", "B1"), *((f"A{i}{s}", f"B{i}{s}", f"C{i}{s}") for i in "01" for s in ("P", "N"))) if {com, a, b} <= set(by)]
        for com, a, b in pairs:
            d.join(both(d.net.no(sig)), by[com].name, by[a].name, "$r_on")
            d.join(both(sig), by[com].name, by[b].name, "$r_on")
        done = len(pairs)
        return _finish(d, model, props, assumed, types) if done else None
    if named := [i for i in "12" if {f"S{i}A", f"D{i}", f"S{i}B", f"IN{i}"} <= set(by)]:
        if not part.name.startswith("ADG884"):
            return None
        for i in named:
            sig = d.see(by[f"IN{i}"])
            d.join(sig, by[f"D{i}"].name, by[f"S{i}A"].name, "$r_on")
            d.join(d.net.no(sig), by[f"D{i}"].name, by[f"S{i}B"].name, "$r_on")
        return _finish(d, model, props, assumed, types)
    if named := [(m[1], p) for x, p in by.items() if (m := re.fullmatch(r"(\d?)E(?:N(?=$))?", x)) and f"{m[1]}Y" in by and f"{m[1]}Z" in by]:
        for i, p in named:
            d.join(d.see(p), by[f"{i}Y"].name, by[f"{i}Z"].name, "$r_on")
        return _finish(d, model, props, assumed, types)
    if named := [i for i in ("", "1", "2") if {f"A{i}", f"B{i}", f"EN{i}"} <= set(by)]:
        for i in named:
            d.join(d.see(by[f"EN{i}"]), by[f"A{i}"].name, by[f"B{i}"].name, "$r_on")
        model += [("LIMIT", by[x].name, by["GND"].name, 40.0) for x in ("VP",) if x in by and by[x].type == "power_in"]
        return _finish(d, model, props, assumed, types)
    units = [legs for n, legs in sorted(part.units().items()) if sum(p.type == "input" and not p.raw for p in legs) == 1]
    state = "on" if part.says("normally ON\\b(?! \\+|.*1xON)") else "off" if part.says("normally OFF\\b") else None
    flips = {"DG413": (1, 0, 0, 1), "DG443": (1, 0, 0, 1), "MAX314": (1, 0, 0, 1), "MAX325": (1, 0)}
    if part.name.startswith("CD4066"):
        state = "off"
    for i, legs in enumerate(units):
        sig = d.see(next(p for p in legs if p.type == "input" and not p.raw))
        ends = [p for p in legs if p.type in ("passive", "bidirectional") and not p.raw]
        if len(ends) == 2:
            row = next((v for k, v in flips.items() if part.name.startswith(k)), None)
            if not row and not state or row and len(row) != len(units):
                return None
            high = row[i] if row else state == "off"
            d.join(both(sig if high else d.net.no(sig)), ends[0].name, ends[1].name, "$r_on")
        elif len(ends) == 3:
            nums = {re.sub(r"^[A-Z]", "", p.num) if p.num.isdigit() else p.num: p.name for p in ends}
            way = _changeover(part, frozenset(nums))
            if not way:
                return None
            com, low, high = (nums[x] for x in way)
            d.join(both(d.net.no(sig)), com, low, "$r_on")
            d.join(both(sig), com, high, "$r_on")
        else:
            return None
        done += 1
    return _finish(d, model, props, assumed, types) if done else None


# Pin numbers of the common pin, the one it joins while the control is low, and the one it joins while that is high.
WAYS = (("DG419|ADG419|MAX319", ("1 2 8",)), ("ADG734|MAX333|MAX394", ("3 4 2", "8 7 9", "13 14 12", "18 17 19")), ("ADG[67]33(?!YCP)", ("14 12 13", "15 2 1", "4 5 3")), ("TS5A3159|TS5A3160|TS5A63157|FSA3157|NC7SB3157|TS5A3157", ("4 3 1",)),
        ("TS3A24159D|TS3A5223", ("3 5 2", "9 7 10")), ("TS5A2315[79]", ("10 9 2", "6 7 4")))


def _changeover(part: Part, nums: frozenset) -> list[str] | None:
    rows = next((r for k, r in WAYS if re.match(k, part.name)), ())
    return next((r.split() for r in rows if set(r.split()) == nums), None)


# ---- protection

def clamps(part: Part) -> Known | None:
    """Arrays of surge protection: a clamp from each line to the common pin, or a pair of diodes on each line and one clamp across the supply."""
    if not part.says("ESD|TVS|surge|suppress|protect") or part.says("controller|switch|current.limit|filter"):
        return None
    text = spoken(part)
    letters = part.name.startswith(("SN652", "SN752"))
    lines = [p for p in part.legs if re.fullmatch(r"I/?O\d*|K\d?|TVS\d|D\d?[+-]|CH\d|LINE-?\d|IN" + ("|[A-D]" if letters else ""), bare(p.raw)) or not p.raw and like(part, "VSS")]
    low, high, idle = like(part, "GND|VN|VSS|COM|G" + ("" if letters else "|A")), like(part, "VP|VBUS|VCC"), like(part, "NC")
    if part.name.startswith("ESD224"):
        return None
    if not lines or not low or len(lines) + len(low) + len(high) + len(idle) != len(part.legs) or len({bare(p.raw) for p in low}) != 1 or len(high) and len({bare(p.raw) for p in high}) != 1:
        return None
    if m := re.search(r"([\d.]+)(?:-([\d.]+))? ?V? ?breakdown", text, re.I):
        volts, why = (float(m[1]) + float(m[2] or m[1])) / 2, None
    elif m := re.search(r"([\d.]+) ?V(?:RWM| ?Standoff| Reverse Working| ?,| ?$|rwm| .*diode array)", text, re.I) or re.search(r"([\d.]+)V? ?Vrwm", text, re.I):
        volts = round(max(float(m[1]) * 1.25, 1.5), 2)
        why = f"the voltage it starts to conduct at ({volts:g} V, for {float(m[1]):g} V that it stands)"
    else:
        volts, why = 6.5, "the voltage it starts to conduct at (6.5 V)"
    props = {"volts": volts, "i_ref": .001, "amps_max": float(f"{.2 / volts:.2g}")}
    assumed = {**({"volts": why} if why else {}), "amps_max": f"the most current it takes for long ({props['amps_max']:g} A); a surge may be far larger"}
    g, zener = low[0].name, lambda a, b: ("ZENER", a, b, "$volts", "$i_ref", {"i_max": "$amps_max"})
    each = {}
    for p in lines:
        each.setdefault(bare(p.raw) if bare(p.raw) not in ("K", "IO", "") else p.name, []).append(p)
    model = [t for legs in (low, high, *each.values()) for t in tie(legs)]
    both = part.says("bidirectional|CAN Bus")
    if high and not both:
        model.append(zener(g, high[0].name))
        model += [("D", *x, .8, .01) for legs in each.values() for x in ((legs[0].name, high[0].name), (g, legs[0].name))]
    else:
        for i, legs in enumerate(each.values()):
            model += clamp(g, legs[0].name, f"t{i}") if both else [zener(g, legs[0].name)]
    return Known(props, {"volts": "V", "i_ref": "A", "amps_max": "A"}, model, assumed, {**{p.name: "passive" for p in lines + high}, g: "passive"})


def filters(part: Part) -> Known | None:
    """Arrays that put a resistor and clamps into each line. The small capacitance is left out."""
    if not part.says("EMI filter|common.mode"):
        return None
    ends, low, high = defaultdict(list), like(part, "GND"), like(part, "VDD|VCC")
    for p in part.legs:
        if p in low or p in high or bare(p.raw) in ("NC", "ID"):
            continue
        m = re.fullmatch(r"(CH\d)|IN(\d)|OUT(\d)|(\w*[+-]?)_(?:IN|OUT)|(CH\d)_(?:IN|OUT)([+-])|(?:IN|OUT)_(\d[+-])", bare(p.raw))
        if not m:
            return None
        ends["".join(x or "" for x in m.groups())].append(p)
    if not low or not ends or any(len(x) != 2 for x in ends.values()):
        return None
    pair, m = part.says("common.mode"), re.search(r"([\d.]+) ?-?(?:\u03a9|\u2126|ohm)", spoken(part), re.I)
    ohms, g = float(m[1]) if m else 5.0 if pair else 100.0, low[0].name
    assumed = {**({} if m else {"ohms": f"the resistance of each line ({ohms:g} \u03a9)"}), "volts": "the voltage its clamps start to conduct at (7 V)", "amps_max": "the most current they take for long (0.03 A); a surge may be far larger",
               "caps": "that its few pF don't matter" + (", and that its coils pass the common signal too" if pair else "")}
    model = [*tie(low), *tie(high), *([("LIMIT", high[0].name, g, 6.0)] if high else [])]
    for a, b in ends.values():
        model += [("R", a.name, b.name, "$ohms"), *(("ZENER", g, x.name, "$volts", "$i_ref", {"i_max": "$amps_max"}) for x in (a, b))]
    return Known({"ohms": ohms, "volts": 7.0, "i_ref": .001, "amps_max": .03}, {"ohms": "\u03a9", "volts": "V", "i_ref": "A", "amps_max": "A"}, model, assumed, {g: "passive"})


def fuses(part: Part) -> Known | None:
    """Bourns TBU protectors, which go open above their trip current, and Zeners with a polymer fuse before them."""
    if m := re.search(r"(\d+)V (\d+)mA ([\d.]+)ohm", part.about):
        a, b = names(part.legs) if len(part.legs) == 2 else (None, None)
        amps, ohms = float(m[2]) / 1000, float(m[3])
        return a and Known({"i_trip": amps, "ohms": ohms, "v_max": float(m[1])}, {"i_trip": "A", "ohms": "\u03a9", "v_max": "V"}, [("FUSE", a, b, "$ohms", "$i_trip")], {"reset": "that it stays open once it has tripped"})
    by = {bare(p.raw): p.name for p in part.legs}
    if (m := re.search(r"Zener Diode, ([\d.]+)V, ([\d.]+)A, (\d+)V", part.about)) and {"VIN", "VOUT", "GND"} <= set(by):
        return Known({"volts": float(m[1]), "i_ref": .05, "i_trip": float(m[2]), "ohms": .15}, {"volts": "V", "i_ref": "A", "i_trip": "A", "ohms": "\u03a9"}, [("FUSE", by["VIN"], by["VOUT"], "$ohms", "$i_trip"), ("ZENER", by["GND"], by["VOUT"], "$volts", "$i_ref")],
                     {"ohms": "the resistance of its fuse (0.15 \u03a9)", "reset": "that it stays open once it has tripped, and trips at the current in its name", "i_ref": "that its voltage holds at 50 mA"})
    return None


KINDS = {"Driver_FET": [half_bridge, bridge_driver, low_side, follower_pair, isolated_driver], "Driver_Motor": [motor_bridge, half_bridges, bipolar_bridge], "Power_Management": [load_switch, smart_high, smart_low],
         "Power_Protection": [clamps, filters, fuses, load_switch], "Analog_Switch": [mux, toggles]}
