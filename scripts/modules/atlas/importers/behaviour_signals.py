"""What bus transceivers, clock oscillators, digital potentiometers, CMOS timers and light sensors in KiCad's library do."""
from __future__ import annotations

import re
from collections import defaultdict

from .behaviour import SUPPLY, Known, Leg, Part, _tie
from .behaviour_blocks import bare, like, load, span, spoken, supply
from .behaviour_chips import PAD, taken
from .behaviour_drivers import Drive, one

OHM = "\u03a9"


def _by(part: Part) -> dict[str, Leg]:
    by = {}
    for p in part.legs:
        by.setdefault(bare(p.raw), p)
    return by


def _same(part: Part) -> list[tuple]:
    """Ties between supply pins of one name."""
    names = dict.fromkeys(p.raw for p in part.legs if p.type in ("power_in", "ground"))
    return [t for x in names for t in _tie([p for p in part.legs if p.raw == x and bare(x) not in ("EP", "PAD", "EPAD")])]


def _asks(d: Drive, by: dict[str, Leg], off: str, on: str) -> list[str]:
    """What has to be true for it to run: the pins named in off low and those in on high. A bar over a name turns it round."""
    out = []
    for x, p in by.items():
        if re.fullmatch(f"{off}|{on}", x):
            stop = bool(re.fullmatch(off, x)) != ("~" in p.raw)
            sig = d.see(Leg(p.name, p.raw.replace("~", ""), p.num, p.type, p.unit), idle=stop is False)
            out.append(d.net.no(sig) if stop else sig)
    return out


# ---- buses

def rs485(part: Part) -> Known | None:
    """RS-485 and RS-422 transceivers, drivers and receivers, with their own supply on the bus side if they are isolated."""
    if not part.says(r"RS-?485|RS-?422|differential bus") or part.says("DC-DC|quad|power line|DC/DC"):
        return None
    by = _by(part)
    supplies = [p for x, p in by.items() if re.fullmatch(r"VCC[12]?|VDD[12]?", x)]
    level = by.get("VL") or by.get("VLOGIC")
    grounds = [p for x, p in by.items() if re.fullmatch(r"GND[12]?|VSS", x)]
    ro, di = by.get("RO") or by.get("R") or by.get("RXD"), by.get("DI") or by.get("D") or by.get("TXD")
    a, b, y, z = (by.get(x) for x in "ABYZ")
    y, z = (y, z) if y else (a, b)
    known = r"VCC[12]?|VDD[12]?|VL|VLOGIC|GND[12]?|VSS|RO|R|RXD|DI|D|TXD|[ABYZ]|DE|RE|SLR|PV|TE|SLO|NC|" + PAD
    isolated = len(supplies) == 2 and supplies[0].raw != supplies[1].raw and len(grounds) == 2
    if not grounds or not (isolated or len({p.raw for p in supplies}) == 1) or not (ro and a and b or di and y and z) or any(not re.fullmatch(known, x) for x in by):
        return None
    first, last = sorted(supplies, key=lambda p: p.raw)[0], sorted(supplies, key=lambda p: p.raw)[-1]
    g, far = sorted((p.name for p in grounds), key=lambda n: n)[0], sorted(p.name for p in grounds)[-1]
    vio, vcc = (level or first).name, last.name
    d = Drive(vio, g)
    model = [load(vcc, far), *_same(part)]
    if isolated or level:
        model.append(("LIMIT", vio, g, "$v_abs_max"))
    if di and y and z:
        go = [d.see(by["DE"], idle=False)] if "DE" in by else []
        sig = d.see(di, idle=True)
        for i, (pin, up) in enumerate(((y, sig), (z, d.net.no(sig)))):
            down = d.net.no(up)
            # As in the real ones, a diode in each half keeps the bus from feeding the chip.
            d.pull(d.net.all(up, *go), vcc, f"*u{i}", "$r_out")
            d.pull(d.net.all(down, *go), f"*l{i}", far, "$r_out")
            model += [("D", f"*u{i}", pin.name, .5, .03), ("D", pin.name, f"*l{i}", .5, .03)]
    if ro and a and b:
        # Reads high from -0.1 V up on 5 V.
        model += [("R", vio, "*m", 3e4), ("R", "*m", g, 7e4), ("CTRL", a.name, b.name, "*r", "*m", 10.0, {"how": "VCVS"}), ("R", a.name, far, "$r_in"), ("R", b.name, far, "$r_in")]
        d.ins.append(("hears", "*r"))
        d.net.given.add("hears")
        go = _asks(d, {x: p for x, p in by.items() if x == "RE" and "~" not in p.raw}, "-", "RE") + ([d.see(by["RE"], idle=False)] if "RE" in by and "~" in by["RE"].raw else [])
        d.push(d.net.all("hears", *go), d.net.all(d.net.no("hears"), *go), vio, g, ro.name, ohms=(50.0, 50.0))
    low = bool(re.search(r"3\.0? ?V|3\.3 ?-?V", spoken(part)) or re.search(r"3485|3488|3490|3491|HVD1[01]", part.name)) and not re.search(r"5(?:\.0)? ?V", spoken(part))
    props, assumed = taken(part, *((3.0, 3.6, 6.0, .001) if low else (3.0, 5.5, 6.0, .001) if re.search(r"3(?:\.\d)? ?V?.{0,8}5(?:\.\d)? ?V", spoken(part)) else (4.5, 5.5, 7.0, .001)))
    props |= {"r_out": 10.0, "r_in": 96000.0}
    if not (di and y):
        del props["r_out"]
    if not (ro and a):
        del props["r_in"]
    assumed |= {"r_out": f"the resistance of each half of its driver (10 {OHM}, and 0.5 V in a diode)", "r_in": f"the resistance of its bus pins to ground (96 k{OHM})", "level": "that its logic pins switch at about 1.6 V",
                "idle": "that an open or shorted bus reads as high, and that it never limits its current or shuts down"}
    others = {p.name: "bidirectional" for x, p in by.items() if re.fullmatch("SLR|PV|TE|SLO", x)}
    return Known(props, {**SUPPLY, "r_out": OHM, "r_in": OHM}, [*model, *d.parts()], {k: v for k, v in assumed.items() if k not in ("r_out", "r_in") or k in props},
                 {**others, **{p.name: "ground" for p in grounds}, **{p.name: "passive" for p in like(part, PAD)}})


def quad_line(part: Part) -> Known | None:
    """The AM26LS31 and AM26LV32: four line drivers or receivers that share their enable pins."""
    by = _by(part)
    drives = part.name.startswith("AM26LS31")
    if not drives and not part.name.startswith("AM26LV32") or not {"VDD", "GND", "G"} <= set(by) or not any(p.raw.startswith("~") for p in part.legs):
        return None
    v, g = by["VDD"].name, by["GND"].name
    d = Drive(v, g)
    on = d.net.any(d.see(next(p for p in part.legs if p.raw == "G"), idle=False), d.see(next(p for p in part.legs if p.raw.startswith("~")), idle=True))
    model, types = [load(v, g)], {}
    for n in "1234":
        if drives:
            sig = d.see(by[n + "A"], idle=True)
            for pin, x in ((by[n + "Y"], sig), (by[n + "Z"], d.net.no(sig))):
                d.push(d.net.all(x, on), d.net.all(d.net.no(x), on), v, g, pin.name, ohms=("$r_out", "$r_out"))
                types[pin.name] = "output"
        else:
            model += [("R", v, f"*m{n}", 4e4), ("R", f"*m{n}", g, 6e4), ("CTRL", by[n + "A"].name, by[n + "B"].name, f"*r{n}", f"*m{n}", 10.0, {"how": "VCVS"}), ("R", by[n + "A"].name, g, 17000.0), ("R", by[n + "B"].name, g, 17000.0)]
            d.ins.append((f"h{n}", f"*r{n}"))
            d.net.given.add(f"h{n}")
            d.push(d.net.all(f"h{n}", on), d.net.all(d.net.no(f"h{n}"), on), v, g, by[n + "Y"].name, ohms=("$r_out", "$r_out"))
            types[by[n + "Y"].name] = "output"
    row = (4.75, 5.25, 7.0, .032) if drives else (3.0, 3.6, 6.0, .008)
    return Known({**supply(*row), "r_out": 30.0}, {**SUPPLY, "r_out": OHM}, [*model, *d.parts()], {"v_max": f"its supply ({row[0]:g} to {row[1]:g} V)", "amps": f"the current it uses ({row[3] * 1000:g} mA)", "r_out": f"the resistance of its outputs (30 {OHM})", "level": "that its logic pins switch at about 1.6 V"}, {g: "ground", **types})


def can(part: Part) -> Known | None:
    """CAN transceivers: a low TXD pulls CANH up and CANL down, and more than about 0.7 V between them makes RXD low."""
    if not part.says(r"\bCAN\b|CAN[- ]FD") or part.says("controller|DC-DC|partial|sleep"):
        return None
    by = _by(part)
    supplies = sorted((p for x, p in by.items() if re.fullmatch(r"VCC[12]?|VDD[12]?", x)), key=lambda p: p.raw)
    grounds = sorted((p for x, p in by.items() if re.fullmatch(r"GND[12]?|VSS", x)), key=lambda p: p.raw)
    level, tx, rx = by.get("VIO") or by.get("VRXD"), by.get("TXD") or by.get("D"), by.get("RXD") or by.get("R")
    high, low = by.get("CANH") or by.get("CAN+"), by.get("CANL") or by.get("CAN-")
    known = r"VCC[12]?|VDD[12]?|VIO|VRXD|GND[12]?|VSS|TXD|D|RXD|R|CANH|CANL|CAN\+|CAN-|STBY?|S|RSL?|SHDN|EN|SPLIT|VREF|FAULT|NC|" + PAD
    if not supplies or not grounds or len(supplies) != len(grounds) or not (tx and rx and high and low) or any(not re.fullmatch(known, x) for x in by):
        return None
    vio, vcc, g, far = (level or supplies[0]).name, supplies[-1].name, grounds[0].name, grounds[-1].name
    d = Drive(supplies[0].name, g)
    go = _asks(d, by, "STBY?|S|RSL?|SHDN", "EN")
    sig = d.net.all(d.net.no(d.see(tx, idle=True)), *go)
    three = bool(re.search(r"3\.3 ?-?V", spoken(part))) and not re.search(r"\b5(?:\.0)? ?V", spoken(part)) or part.name.startswith(("SN65HVD23", "TCAN33", "MAX3051"))
    d.pull(sig, vcc, "*u", "$r_out")
    d.pull(sig, "*l", far, "$r_out")
    drop, rest = (.3, .7) if three else (.7, .5)
    model = [load(vcc, far), *_same(part), *([("LIMIT", vio, g, "$v_abs_max")] if vio != vcc else []), ("D", "*u", high.name, drop, .035), ("D", low.name, "*l", drop, .035),
             ("CTRL", vcc, far, "*h", far, rest, {"how": "VCVS"}), ("R", "*h", high.name, "$r_in"), ("R", "*h", low.name, "$r_in"),
             ("CTRL", high.name, low.name, "*q", g, 1.0, {"how": "VCVS"}), ("NMOS", "*q", rx.name, g, .5, .9, 50.0), ("R", vio, rx.name, 1000.0)]
    types = {}
    for x in ("SPLIT", "VREF"):
        if x in by:
            model.append(("R", "*h", by[x].name, 600.0))
            types[by[x].name] = "passive"
    row = (3.0, 3.6, 6.0, .01) if three else (4.5, 5.5, 7.0, .01)
    props, assumed = supply(*row), {"v_max": f"its supply ({row[0]:g} to {row[1]:g} V)", "amps": "the current it uses with the bus idle (10 mA)"}
    props |= {"r_out": 10.0 if three else 22.0, "r_in": 25000.0}
    assumed |= {"r_out": f"the resistance of each half of its driver ({props['r_out']:g} {OHM}, and {drop:g} V in a diode)", "r_in": f"the resistance that holds the idle bus at {rest * row[1] / 1.1:.2g} V (25 k{OHM})", "level": "that its logic pins switch at about 1.6 V",
                "idle": "that it still listens in standby, never wakes, and never times out"}
    return Known(props, {**SUPPLY, "r_out": OHM, "r_in": OHM}, [*model, *d.parts()], assumed, {**{p.name: "ground" for p in grounds}, **types, **{p.name: "passive" for p in like(part, PAD)}})


def lin(part: Part) -> Known | None:
    """The TJA1021 and TJA1029: a low TXD pulls the LIN bus down, and RXD follows the bus."""
    by = _by(part)
    if not re.match("TJA102[19]", part.name) or not {"VBAT", "GND", "TXD", "RXD", "LIN", "SLP"} <= set(by):
        return None
    v, g, bus = by["VBAT"].name, by["GND"].name, by["LIN"].name
    # Its logic side has no supply pin, so its inputs are read against a few volts made from the battery.
    model = [load(v, g), ("CTRL", v, g, "*p", g, .4, {"how": "VCVS"}), ("D", v, "*b", .7, .001), ("R", "*b", bus, 30000.0), ("CTRL", v, g, "*h", g, .5, {"how": "VCVS"}), ("CTRL", "*h", bus, "*t", g, 1.0, {"how": "VCVS"}), ("NMOS", "*t", by["RXD"].name, g, .1, .6, 50.0)]
    d = Drive("*p", g)
    d.pull(d.net.all(d.net.no(d.see(by["TXD"], idle=False)), d.see(Leg(by["SLP"].name, "SLP", by["SLP"].num, "input", 0), idle=False)), bus, g, "$r_out")
    return Known({**supply(5.5, 27.0, 40.0, .001), "r_out": 30.0}, {**SUPPLY, "r_out": OHM}, [*model, *_same(part), *d.parts()],
                 {"v_max": "its supply (5.5 to 27 V)", "amps": "the current it uses (1 mA)", "r_out": f"the resistance of its bus switch (30 {OHM})", "level": "that its logic pins switch at about 1.6 V", "idle": "that it never sleeps, wakes or times out by itself"},
                 {g: "ground", by["RXD"].name: "open_collector", **{x.name: "passive" for x in like(part, PAD)}, **({by["INH"].name: "passive"} if "INH" in by else {})})


def rs232(part: Part) -> Known | None:
    """RS-232 line drivers and receivers. Both turn the signal round. A charge pump in most of them makes the two line voltages."""
    if not part.says(r"RS-?232") or part.says("isolat"):
        return None
    by = _by(part)
    v, g = one(part, "VCC"), one(part, "GND")
    pairs = [(by[a], by[b]) for i in ("", *"12345") for a, b in ((f"T{i}IN", f"T{i}OUT"), (f"D{i}IN", f"D{i}OUT"), (f"DA{i}", f"DY{i}")) if a in by and b in by]
    ears = [(by[a], by[b]) for i in ("", *"12345") for a, b in ((f"R{i}IN", f"R{i}OUT"), (f"RA{i}", f"RY{i}")) if a in by and b in by]
    up, down = one(part, r"V\+|VS\+|VDD"), one(part, "V-|VS-|VSS")
    repeated = [x for x in {p.raw for p in part.legs if re.match(r"[TRD]", p.raw)} if sum(p.raw == x for p in part.legs) > 1]
    known = r"VCC|GND|V\+|V-|VS\+|VS-|VDD|VSS|C\d?[+-]|[TRD]\d?(?:IN|OUT)|[DR][AY]\d|EN|SD|SHDN|ON/OFF|READY|FORCEON|FORCEOFF|INVALID|NC|" + PAD
    if not v or not g or not pairs or not ears or repeated or any(not re.fullmatch(known, x) for x in by) or part.name.startswith("ADM209"):
        return None
    outside = "VDD" in by
    d = Drive(v.name, g.name)
    model = [load(v.name, g.name)]
    if outside:
        top, bottom = by["VDD"].name, by["VSS"].name
        model += [("LIMIT", top, g.name, 15.0), ("LIMIT", g.name, bottom, 15.0)]
    else:
        top, bottom = up.name if up else "*vp", down.name if down else "*vm"
        volts = 8.0 if re.search(r"^[^,]*,? ?5 ?V|5V (?:supply|powered)", spoken(part)) and not re.search("3(?:\\.\\d)? ?V", spoken(part)) else 5.5
        ratio = 1.7 if volts == 8 else 1.65
        model += [("CTRL", v.name, g.name, "*hp", g.name, ratio, {"how": "VCVS"}), ("R", "*hp", top, 150.0), ("CTRL", v.name, g.name, g.name, "*hm", ratio, {"how": "VCVS"}), ("R", "*hm", bottom, 150.0)]
    for a, y in pairs:
        sig = d.see(a, idle=True)
        d.pull(d.net.no(sig), top, y.name, "$r_out")
        d.pull(sig, y.name, bottom, "$r_out")
    for i, (a, y) in enumerate(ears):
        d.model += [("R", a.name, g.name, "$r_in"), ("NMOS", a.name, f"*e{i}", g.name, 1.2, 1.9, 100.0), ("R", v.name, f"*e{i}", 1e5)]
        d.ins.append((f"e{i}", f"*e{i}"))
        d.net.given.add(f"e{i}")
        d.push(f"e{i}", d.net.no(f"e{i}"), v.name, g.name, y.name, ohms=(100.0, 100.0))
    low = not outside and ratio != 1.7
    row = (3.0, 5.5, 6.0, .001) if low else (4.5, 5.5, 6.0 if not outside else 7.0, .008)
    assumed = {"v_max": f"its supply ({row[0]:g} to {row[1]:g} V)", "amps": f"the current it uses ({row[3] * 1000:g} mA, whatever its line outputs give)", "r_out": f"the resistance of its line outputs (300 {OHM})", "r_in": f"the resistance of its line inputs (5 k{OHM})",
               "level": "that all its inputs switch at about 1.6 V", "on": "that it is switched on, whatever its control pins get"}
    if not outside:
        assumed["pump"] = f"that its charge pump gives {ratio:g} times its supply, plus and minus, with the right capacitors"
    types = {g.name: "ground", **{p.name: "passive" for x, p in by.items() if re.fullmatch(r"C\d?[+-]|V[S]?[+-]|" + PAD, x)}, **{y.name: "output" for _, y in ears},
             **{p.name: "bidirectional" for x, p in by.items() if re.fullmatch("EN|SD|SHDN|ON/OFF|READY|FORCEON|FORCEOFF|INVALID", x)}}
    if outside:
        types |= {top: "power_in", bottom: "power_in"}
    return Known({**supply(*row), "r_out": 300.0, "r_in": 5000.0}, {**SUPPLY, "r_out": OHM, "r_in": OHM}, [*model, *_same(part), *d.parts()], assumed, types)


# ---- clocks and timers

def oscillator(part: Part) -> Known | None:
    """Oscillator modules: a square wave between their supplies at a frequency that is a property."""
    if part.says("sine|differential|complementary|PLL Clock|I2C|clock generator|multiphase|OCXO") or part.name.startswith(("JTOS", "CVCO", "MV", "TCXO3", "LTC", "OCXO")):
        return None
    vcc, gnd, out = one(part, r"\+?V[SC]C?|VDD|V\+|\+VS"), one(part, "GND"), one(part, "OUT|OUTPUT|CLOCK|CLK|RFOUT")
    held = [p for p in part.legs if re.fullmatch(r"OE|EN|ST|E/D|E/B|TRI-STATE|STANDBY|INH|VC|VCTRL|VCONTROL|VCONT|FS|VIO", bare(p.raw))]
    if not vcc or not gnd or not out or 1 + len(like(part, "GND")) + 1 + len(held) != len(part.legs):
        return None
    text = spoken(part)
    whole = None if re.search(r"\d ?(?:-|to|~|\.\.) ?\d+ ?MHz|MHz ?(?:-|to|~)|/\d+ ?MHz", text) else re.search(r"(?<![\d.])(\d+(?:\.\d+)?) ?([kM])Hz", text)
    hertz = float(whole[1]) * (1e3 if whole[2] == "k" else 1e6) if whole else 1e6
    props, assumed = taken(part, 1.6 if re.search(r"1\.8", text) else 2.7, 5.5, 7.0, .01)
    if re.search(r"3\.3 ?V", text) and not re.search(r"1\.8|5(?:\.0)? ?V", text):
        props |= {"v_min": 3.0, "v_max": 3.6, "v_abs_max": 7.0}
        assumed["v_max"] = "its supply (3 to 3.6 V)"
    props["hertz"] = hertz
    if not whole:
        assumed["hertz"] = "its frequency (1 MHz), because its name stands for many"
    if held:
        assumed["on"] = "that it is switched on, whatever its control pin gets"
    if like(part, "VC|VCTRL|VCONTROL|VCONT"):
        assumed["on"] = "that its control voltage doesn't move its frequency"
    assumed |= {"start": "that it starts at once, and that in a steady solve its output rests high", "r_out": f"the resistance of its output (50 {OHM})"}
    d = Drive(vcc.name, gnd.name)
    d.model += [("WAVE", "*w", gnd.name, 0.0, 50.0, {"wave": "clock", "hz": "$hertz", "peak": 5.0, "duty": .5}), ("NMOS", "*w", "*i", gnd.name, 1.2, 2.0, 100.0), ("R", vcc.name, "*i", 1e4)]
    d.ins.append(("clock", "*i"))
    d.net.given.add("clock")
    sig = d.net.no("clock")
    d.net.g("buf", sig, out="q")
    d.net.outs.append("q")
    d.ends.append(out.name)
    return Known(props, {**SUPPLY, "hertz": "Hz"}, [load(vcc.name, gnd.name), *([("LIMIT", p.name, gnd.name, 6.0) for p in held if bare(p.raw) == "VIO"]), *_tie(like(part, "GND")), *d.parts()], assumed,
                 {gnd.name: "ground", out.name: "output", **{p.name: "bidirectional" for p in held if bare(p.raw) != "VIO"}})


def cmos_timer(part: Part) -> Known | None:
    """The 555 in CMOS, whose output reaches both supplies, and the 556 with two timers."""
    legs = defaultdict(list)
    for p in part.legs:
        legs[bare(p.raw)].append(p.name)
    cmos, two = part.says("CMOS"), len(legs["OUT"]) == 2
    order = ("TRIG", "THRES", "CONT", "RST", "DISCH", "OUT")
    if not re.match("ICM755|LMC555|TLC555|[LNS][MAE]556", part.name) or any(len(legs[x]) != 1 + two for x in order) or len(legs["VCC"] + legs["VDD"]) != 1 or len(legs["GND"]) != 1 or len(part.legs) != 2 + 6 * (1 + two):
        return None
    v, g = (legs["VCC"] + legs["VDD"])[0], legs["GND"][0]
    row = (2.0, 15.0, 18.0, 1e-4 * (1 + two)) if cmos else (4.5, 16.0, 18.0, .006)
    # KiCad lists the pins of a 556 one timer after the other.
    sets = [[legs[x][i] for x in order] for i in range(1 + two)]
    model, d = [load(v, g)], Drive(v, g)
    for i, (trig, thr, ctrl, rst, dis, out) in enumerate(sets):
        model += [("R", v, ctrl, 1e5 if cmos else 5e3), ("R", ctrl, g, 2e5 if cmos else 1e4), ("TIMER", v, g, trig, thr, ctrl, rst, dis, f"*t{i}" if cmos else out)]
        if cmos:
            label = f"t{i}"
            d.net.given.add(label)
            d.ins.append((label, f"*{label}i"))
            d.model += [("NMOS", f"*t{i}", f"*{label}i", g, .4, .9, 100.0), ("R", v, f"*{label}i", 1e5)]
            d.push(d.net.no(label), label, v, g, out, ohms=("$r_up", "$r_down"))
    props = {**supply(*row), **({"r_up": 60.0, "r_down": 20.0} if cmos else {})}
    assumed = {"v_max": f"its supply ({row[0]:g} to {row[1]:g} V)", "amps": f"the current it uses ({row[3] * 1000:g} mA)", **({"r_up": f"the resistance of its output (60 {OHM} up and 20 {OHM} down)", "dis": f"that its discharge pin has 10 {OHM} while it is on"} if cmos else {})}
    return Known(props, {**SUPPLY, "r_up": OHM, "r_down": OHM}, [*model, *(d.parts() if cmos else [])], assumed, {g: "ground", **{s[4]: "open_collector" for s in sets}, **{s[2]: "analog" for s in sets}})


# ---- digital potentiometers

def digital_pot(part: Part) -> Known | None:
    """Digital potentiometers stay where the position property puts them."""
    ends = [one(part, "VDD|VCC|VDD\\+"), one(part, "VSS|GND|DGND")]
    if not ends[0]:
        return None
    if part.says("log audio") or not ends[1]:
        ends[1] = one(part, "GND|DGND")
    if not ends[1] or part.says("log audio"):
        return None
    v, g = ends[0].name, ends[1].name
    pots = defaultdict(dict)
    for p in part.legs:
        if p.type == "passive" and (m := re.fullmatch(r"P?(\d?)(R?[ABW]|R?[HLW])(\d?)|P([ABW])(\d)", bare(p.raw))):
            pots[m[1] or m[3] or m[5] or ""][(m[2] or m[4])[-1]] = p.name
    if not pots or any("W" not in x or len(x) < 2 for x in pots.values()):
        return None
    text = spoken(part)
    m = re.search(r"(?<![/\d])(\d+) ?k(?: ?ohms?| ?\u03a9)?\b(?!Hz|/)", re.sub(r"\d+(?:/\d+)+ ?kohm", "", text))
    ohms = float(m[1]) * 1000 if m else {"010": 1e4, "050": 5e4, "100": 1e5}.get(part.name[-3:], 1e4) if re.match("MCP4[12]", part.name) and part.name[-3:].isdigit() else 1e4
    if re.match("MCP4[12](?:010|050|100)$", part.name):
        ohms, m = {"010": 1e4, "050": 5e4, "100": 1e5}[part.name[-3:]], True
    model, types = [load(v, g), *_same(part)], {}
    for x in pots.values():
        a, b = x.get("A") or x.get("H"), x.get("B") or x.get("L")
        # position 1 is the wiper at A, or at H.
        if a and b:
            model.append(("POT", b, x["W"], a, "$ohms", "$position"))
        else:
            model.append(("POT", b or a, x["W"], f"*{len(model)}", "$ohms", "$position"))
        types |= {n: "passive" for n in x.values()}
    props, assumed = taken(part, *((9.0, 33.0, 40.0, 1e-4) if re.match("AD529", part.name) else (2.7, 5.5, 7.0, 1e-4)))
    used = {v, g, *types}
    for p in part.legs:
        if p.name not in used and p.type == "power_in":
            model.append(("LIMIT", p.name, g, 40.0 if re.fullmatch(r"V\+|V[DS]*S?-", bare(p.raw)) else 7.0))
    props |= {"ohms": ohms, "position": .5}
    assumed |= {"position": "where its program leaves the wiper (halfway; 1 is at its A or H end)", "wiper": "that its wiper has no resistance of its own, and that its ends may be at any voltage"}
    if not m:
        assumed["ohms"] = f"its resistance (10 k{OHM}), because its name stands for several"
    return Known(props, {**SUPPLY, "ohms": OHM, "position": ""}, model, assumed, {g: "ground", **types, **{p.name: "passive" for p in like(part, PAD)}})


# ---- light

def ir_receiver(part: Part) -> Known | None:
    """Remote-control receivers: their output is held up by a resistor and goes low while they see their carrier."""
    v, out = one(part, "VS|VCC"), one(part, "OUT")
    gnd = like(part, "GND")
    if not v or not out or not gnd or not re.match("TSOP|TSMP|TSDP|TSSP|IRM", part.name) or 2 + len(gnd) != len(part.legs):
        return None
    lo, hi = span(spoken(part), "@") or (2.5, 5.5)
    g = gnd[0].name
    model = [load(v.name, g), *_tie(gnd), ("R", v.name, out.name, "$r_up"), ("R", v.name, "*g", 1e6), ("R", "*g", g, 1e6), ("SW", out.name, "*d", "$seen"), ("NMOS", "*g", "*d", g, .5, 1.0, 100.0)]
    return Known({**supply(lo, hi, 6.0, 7e-4), "r_up": 30000.0, "seen": False}, {**SUPPLY, "r_up": OHM}, model,
                 {"v_max": f"its supply ({lo:g} to {hi:g} V)", "amps": "the current it uses (0.7 mA)", "r_up": f"the resistor that holds its output up (30 k{OHM})", "seen": "that it sees no signal (seen: true pulls its output low)"}, {g: "ground"})


def photo(part: Part) -> Known | None:
    """Photodiodes, phototransistors and light-dependent resistors. How much light falls on them is a property."""
    from .behaviour_passive import own
    a, k, c, e = (like(part, x) for x in "AKCE")
    if part.says("light dependent resistor") and len(part.legs) == 2:
        return own("LDR", *(p.name for p in part.legs))
    if part.says("photodiode") and not part.says("SiPM") and not part.name.startswith("S13360") and len(a) == len(k) == 1 and len(part.legs) in (2, 3):
        return Known({"light_amps": 2e-5, "vf": .6, "i_ref": .001, "v_reverse_max": 30.0}, {"light_amps": "A", "vf": "V", "i_ref": "A", "v_reverse_max": "V"},
                     [("D", a[0].name, k[0].name, "$vf", "$i_ref", {"v_rev": "$v_reverse_max"}), ("I", a[0].name, k[0].name, "$light_amps")],
                     {"light_amps": "the current the light makes in it (20 \u00b5A, about a well-lit room for a large one)", "vf": "the voltage it drops forwards (0.6 V at 1 mA)", "v_reverse_max": "the reverse voltage it takes (30 V)"}, {p.name: "passive" for p in part.legs})
    if part.says("photo-?transistor") and len(c) == len(e) == 1 and len(part.legs) in (2, 3):
        base = like(part, "B")
        b = base[0].name if base else "*b"
        return Known({"light_amps": 1e-5, "beta": 100.0}, {"light_amps": "A", "beta": ""}, [("NPN", b, c[0].name, e[0].name, "$beta"), ("I", b, e[0].name, "$light_amps")],
                     {"light_amps": "the current the light makes in its base (10 \u00b5A, for 1 mA through it)", "beta": "its gain (100)"}, {p.name: "passive" for p in part.legs})
    return None


def reflective(part: Part) -> Known | None:
    """An infrared LED beside a phototransistor. How much gets across is a property, and depends on what is in front."""
    if not part.says("reflecti") or len(part.legs) != 4:
        return None
    a, k = like(part, "A"), like(part, "K")
    rest = [p for p in part.legs if p not in a + k]
    c = [p for p in rest if bare(p.raw) == "C" or not p.raw and p.type == "open_collector"]
    if len(a) != 1 or len(k) != 1 or len(c) != 1:
        return None
    e = next(p for p in rest if p is not c[0])
    if e.raw and bare(e.raw) != "E":
        return None
    return Known({"vf": 1.2, "i_ref": .02, "transfer": .03, "amps_max": .05, "v_ce_max": 30.0}, {"vf": "V", "i_ref": "A", "transfer": "", "amps_max": "A", "v_ce_max": "V"},
                 [("OPTO", a[0].name, k[0].name, c[0].name, e.name, "$vf", "$i_ref", "$transfer", {"i_max": "$amps_max", "v_ce": "$v_ce_max"})],
                 {"transfer": "the share of its LED's current that comes back through its transistor (3%, for something white close by; nothing in front is about 0)", "vf": "the drop of its LED (1.2 V at 20 mA)", "amps_max": "the most its LED takes (50 mA)",
                  "v_ce_max": "the most its transistor holds back (30 V)"}, {c[0].name: "open_collector", e.name: "passive"})


KINDS = {"Interface_UART": [rs485, rs232], "Interface": [quad_line], "Interface_CAN_LIN": [can, lin], "Oscillator": [oscillator], "Timer": [cmos_timer], "Potentiometer_Digital": [digital_pot],
         "Interface_Optical": [ir_receiver], "Sensor_Optical": [photo], "Sensor_Proximity": [reflective, ir_receiver]}
