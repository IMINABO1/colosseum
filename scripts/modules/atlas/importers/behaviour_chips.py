"""What amplifiers, comparators, sensors and supply watchers in KiCad's library do."""
from __future__ import annotations

import functools
import re

from ..elec.logic import pack
from .behaviour import SUPPLY, Known, Part, _tie
from .behaviour_blocks import bare, like, load, names, span, spoken, supply
from .behaviour_logic import Net

# Name: least and most supply it is meant for, the most it survives, mA for each amplifier, gain-bandwidth in MHz, slew in V/us, and how close its output gets to each rail.
# These are the usual figures for the part, none of them looked up, so each is listed as assumed unless the description gives it.
OPAMPS = """
AD797 10 36 36 8.2 110 20 2 2|AD8001 6 12 12.6 5 800 1200 1.9 1.9|AD8021 4.5 24 26.4 7 490 130 1.2 1.2|AD817 5 36 36 7.5 50 350 1.5 1.5|AD8603 1.8 5.5 6 .05 .4 .1 .02 .02|AD8606 2.7 5.5 6 1.2 10 5 .04 .04
AD86[12]0 10 26 27.3 3 25 60 1.2 1.2|AD865[56] 2.7 5.5 6 3.7 28 11 .03 .03|AD8676 10 36 36 2.9 10 2.5 .3 .3|ADA4075 9 36 40 1.8 6.5 12 2 2|ADA4077 5 36 36 .4 4 1.2 1.2 1.2|ADA4084 3 30 36 .6 15.9 4.6 .1 .1
ADA4099 3.15 50 60 1.5 8 5 .1 .1|ADA4522 4.5 55 60 .83 3 1.7 .1 .1|ADA4530 4.5 16 16.5 .9 2 1.4 .03 .03|ADA4610 10 36 36 1.5 16 25 .4 .4|ADA4622 5 30 36 .7 8 23 .1 .1|ADA4625 5 36 40 4 18 48 .3 .3
ADA469[12] 2.7 5 6 .18 3.6 1.1 .03 .03|ADA4807 2.7 11 11.5 1 180 225 .05 .05|ADA4817 5 10 10.6 19 1050 870 1.4 1.4|ADA4841 2.7 12 12.6 1.1 80 13 .1 .1|ADA4898 10 33 36 7.9 65 55 2 2
CA3130 5 16 16 10 15 10 .01 .01|CA3140 4 36 36 4 4.5 9 3 .2|ISL28291 3 5.5 5.75 2.6 61 17 .05 .05|LF[13]55 10 36 44 2 2.5 5 2 2|LF[13]56 10 36 44 5 5 12 2 2|LF[13]57 10 36 44 5 20 50 2 2|LF351 10 36 36 1.8 4 13 1.5 1.5
LM[123]01 6 36 44 1.8 1 .5 2 2|LM2902 3 26 26 .175 1.2 .5 2 .005|LM318 10 40 40 5 15 70 2 2|LM321 3 30 32 .43 1 .4 2 .005|LM614[24] 2.7 24 35 .65 17 25 .1 .1|LM6171 5.5 34 36 2.5 100 3600 1.5 1.5
LM6172 5.5 34 36 2.3 100 3000 1.5 1.5|LM6361 4.75 32 36 5 50 300 1 1|LM7171 5.5 36 36 6.5 200 4100 1.6 1.6|LM7332 2.5 32 35 1 21 15 .1 .1|LM741 10 36 44 1.7 1 .5 2 2|LM8261 2.5 30 32 1 12 12 .1 .1
LMC6062 4.5 15.5 16 .016 .1 .035 .02 .02|LMC6082 4.5 15.5 16 .45 1.3 1.5 .02 .02|LMC6484 3 15.5 16 .5 1.5 1.3 .1 .1|LMH6609 6 12 13.2 7 280 1400 1.2 1.2|LMH6611 2.7 11 12 3.2 130 460 .1 .1
LMH6702 10 12 13.5 12.5 1700 3100 1.5 1.5|LMH6733 3 12 13.2 5.5 1000 3750 1 1|LMV601 2.7 5.5 6 .1 1 1 .05 .05|LPV81[12] 1.6 5.5 6 .000425 .008 .002 .01 .01|LT1012 4 40 40 .38 .5 .2 1 1|LT1014 3 44 44 .35 .7 .4 1 .02
LT1363 5 36 36 6.3 70 1000 1.2 1.2|LT149[23] 2.5 36 44 .45 5 3 .7 .04|LT6015 3 50 60 .315 3.2 .8 .1 .1|LT623[07] 3 12 12.6 3.15 215 70 .05 .05|LT6234 3 12 12.6 1.2 60 17 .05 .05|LTC1151 4.75 36 36 .9 2.5 2.5 .2 .2
LTC1152 2.7 14 14 2.2 .7 .5 .05 .05|LTC608[12] 2.7 5.5 6 .33 3.6 1 .03 .03|LTC6226 2.8 11.75 12.6 5.5 420 180 .1 .1|LTC622[89] 2.8 11.75 12.6 16 890 500 .1 .1|LTC6253 2.5 5.25 5.5 3.5 720 280 .06 .06
LTC626[89] 3.1 5.25 5.5 16.5 500 400 .2 .2|MAX4238 2.7 5.5 6 .6 1 .35 .01 .01|MAX4239 2.7 5.5 6 .6 6.5 1.6 .01 .01|MAX4395 4.5 11 12 5 85 500 .1 .1|MC33079 10 36 36 2.05 16 7 .9 .4|MC3317[24] 3 44 44 .18 1.8 2.1 1 .1
MC3317[89] 4 36 36 .42 5 2 1 1|MCP6002 1.8 6 7 .1 1 .6 .025 .025|MCP6022 2.5 5.5 7 1 10 7 .015 .015|MCP603 2.7 6 7 .23 2.8 2.3 .06 .045|MCP6401 1.8 6 7 .045 1 .5 .02 .02|MCP6L9[124] 2.4 6 7 .85 10 7 .02 .02
MCP6L0[124] 1.8 6 7 .085 1 .6 .02 .02|MCP6V67 1.8 5.5 6.5 .0074 .08 .03 .02 .02|NCS2007[124] 2.7 36 36 .42 3 2.8 .1 .1|NCS2?325|NCS4325 1.8 5.5 7 .035 .35 .16 .02 .02
NJM2043 8 36 36 3 14 6 2 2|NJM2114 6 44 44 4.5 15 15 2 2|NJM4556 4 36 36 4.5 8 3 2 2|NJM4558 8 36 36 1.75 3 1 1.5 1.5|NJM4560 8 36 36 2.2 10 4 1.5 1.5|NJM4580 4 36 36 3 15 5 1.5 1.5
NJM5532|SA5532 6 40 44 4 10 8 2 2|SA5534 6 40 44 4 10 6 2 2|OP1177 5 36 36 .4 1.3 .7 1 1|OP[12]79 4.5 12 16 2 5 3 .1 .1|OP249 9 36 36 2.8 4.7 22 2 2|OP275 9 44 44 2 9 22 1.5 1.5|OP77 6 36 44 1.7 .6 .3 2 2
OPA121 10 36 36 2.5 2 2 2 2|OPA1602|OPA1604 4.5 36 40 2.6 35 20 .6 .6|OPA1612 4.5 36 40 3.6 40 27 .6 .6|OPA1641 4.5 36 40 1.8 11 20 .3 .3|OPA165[56] 4.5 36 40 3.9 20 24 .25 .25|OPA166[24] 3 36 40 1.5 22 17 .6 .6
OPA167[89] 4.5 36 40 2 16 9 .8 .8|OPA1692 3.5 36 40 .65 5.1 5.3 .2 .2|OPA188 4 36 40 .425 2 .8 .03 .03|OPA[24]?189 4.5 36 40 1.3 14 20 .05 .05|OPA[24]?196 4.5 36 40 .14 2.25 7.5 .05 .05
OPA[24]?197 4.5 36 40 1 10 20 .1 .1|OPA2156 4.5 36 40 4.4 20 40 .2 .2|OPA2277 4 36 36 .79 1 .8 1.2 1.2|OPA2325 2.2 5.5 6 .65 10 5 .02 .02|OPA2?35[56] 2.5 5.5 7.5 8.3 200 360 .2 .2|OPA[24]?376 2.2 5.5 7 .76 5.5 2 .02 .02
OPA2604 9 48 50 5.25 10 25 3 3|OPA2691 5 12 13 5.1 280 2100 1 1|OPA2695 5 12 13 12.9 850 2900 1 1|OPA2?890 3 12 13 1.1 115 400 1 1|OPA2994 2.7 32 34 1.3 24 35 .1 .1|OPA310 1.5 5.5 6 .165 3 3 .02 .02
OPA330 1.8 5.5 7 .021 .35 .16 .03 .03|OPA336 2.3 5.5 7.5 .02 .1 .03 .01 .01|TLV365 2.2 5.5 6 4.6 50 27 .02 .02|OPA365 2.2 5.5 5.5 4.6 50 25 .02 .02|OPA4134 5 36 36 4 8 20 1.2 .5|OPA4340 2.7 5.5 5.5 .75 5.5 6 .01 .01
OPA690 5 12 13 5.5 300 1800 1 1|OPA810 4.75 27 28 3.7 70 200 .2 .2|OPA818 6 13 14 27.7 2700 1400 1.2 1.2|OPA842 7 12.6 13 20.2 200 400 1.8 1.8|OPA843 7 12.6 13 20.2 800 1000 1.8 1.8
OPA846 7 12.6 13 12.6 1750 600 1.6 1.6|OPA847 7 12.6 13 18.1 3900 950 1.6 1.6|OPA855 3.3 5.25 5.5 17.8 8000 2750 1 1|OPA858 3.3 5.25 5.5 20.5 5500 2000 1 1|OPA859 3.3 5.25 5.5 20.5 900 1150 1 1
RC4560 8 36 36 2.2 10 4 1.5 1.5|RC4580 4 36 36 3 12 5 1.5 1.5|THS4226 3 15 16.5 14 120 650 .2 .2|THS4631 10 30 33 11.5 210 900 2 2|TLC27[2479]|TLC277 3 16 18 .7 1.7 3.6 1.2 .05|TLC27M[27] 3 16 18 .105 .525 .43 1.2 .05
TLE2141 4 44 44 3.5 6 45 1 .1|TLV172 4.5 36 40 1.6 10 10 .1 .1|TLV3541 2.5 5.5 7.5 5.2 100 150 .05 .05|TLV6001 1.8 5.5 7 .075 1 .5 .02 .02|TLV9004 1.8 5.5 7 .06 1 2 .01 .01|TLV9054 1.8 5.5 6 .33 5 15 .02 .02
TLV9064 1.8 5.5 6 .538 10 6.5 .02 .02|TLV930[124] 4.5 40 42 .15 1 3 .1 .1|TSV524 2.7 5.5 6 .035 1.15 .5 .04 .04|TSV91[124] 2.5 5.5 6 .82 8 4.5 .03 .03|TSV99[14] 2.5 5.5 6 .82 20 10 .03 .03
"""
# Name: how it drives its output, then the supply as above and mA for the whole chip.
COMPARATORS = """
LM311 pull 5 30 36 5|LT1011 pull 5 36 40 3.2|LM319 pull 5 30 36 8|LM397 open 5 30 30 .4|LP2901 open 2 30 36 .06|LMV7219 push 2.7 5 5.5 1.1|LMV727[12] push 1.8 5 5.5 .009|LMV7275 open 1.8 5 5.5 .009|LTC6752 push 2.45 5.25 5.5 4.5
MAX9031 push 2.5 5.5 6 .035|MAX941 push 2.7 5.5 6 .35|MCP656[12] push 1.8 5.5 6.5 .1|TLV3501 push 2.7 5.5 5.5 3.2|TLV7031 push 1.6 6.5 7 .000335|TLV7041 open 1.6 6.5 7 .000335|TS881 push 1.6 5.5 6 .00022
AD8561 both 3 10.5 14 6|LT1016 both 4.75 10.5 15 25|LT1116 both 4.75 10.5 15 27|LT1711 both 2.4 12 12.6 22|TL3116 both 5 10 14 12.7
"""
UNITS = {**SUPPLY, "hertz": "Hz", "slew": "V/s", "head": "V", "foot": "V"}
PLUS, MINUS, PAD = r"V\+|\+VS?|VS\+?|VCCI?|VDD|\+", r"V-|-VS?|VS-|VEE|VSS|GND(?:/DIE)?|-", r"E?P?PAD|EPA?|PA|THPAD"
ON = "that it is switched on, whatever its control pins get"


@functools.cache
def _table(text: str) -> tuple:
    """Each row's numbers, under every name before them."""
    out, waiting = [], []
    for row in re.split(r"[|\n]", text.strip()):
        name, *rest = row.split()
        waiting.append(name)
        if rest:
            out += [(n, tuple(x if x.isalpha() else float(x) for x in rest)) for n in waiting]
            waiting = []
    return tuple(out)


def _row(text: str, name: str) -> tuple | None:
    return next((v for pattern, v in _table(text) if re.match(rf"(?:{pattern})(?![0-9])", name)), None)


def rails(part: Part) -> tuple[str, str, list[tuple], dict] | None:
    """The two supply pins, the ties to more pins of the same name, and the pad under the chip, which is left out."""
    plus, minus = [[p for p in like(part, x) if p.type in ("power_in", "ground", "passive")] for x in (PLUS, MINUS)]
    # Alone, + and - are supplies only if no other pin is called one.
    plus, minus = ([p for p in legs if p.raw not in "+-"] or legs for legs in (plus, minus))
    if not plus or not minus or len({bare(p.raw) for p in plus}) > 1 or len({bare(p.raw).partition("/")[0] for p in minus}) > 1:
        return None
    return plus[0].name, minus[0].name, _tie(plus) + _tie(minus), {**{p.name: "passive" for p in like(part, PAD)}, minus[0].name: "ground"}


def _units(part: Part) -> list[list]:
    """The legs of each piece of the symbol. With a single piece, what KiCad calls shared belongs to it."""
    each = part.units()
    return [part.legs] if len(each) == 2 and 0 in each else list(each.values())


def amplifiers(part: Part) -> list[tuple[str, str, str]] | None:
    """(plus, minus, output) of each amplifier."""
    each = []
    for legs in _units(part):
        ins = {s: [p for p in legs if bare(p.raw) in (s, "IN" + s, s + "IN") and p.type == "input"] for s in "+-"}
        outs = [p for p in legs if p.type in ("output", "open_collector") and bare(p.raw) not in ("FB", "CP")]
        if not any(ins.values()) and not outs:
            continue
        if not len(ins["+"]) == len(ins["-"]) == len(outs) == 1:
            return None
        each.append((ins["+"][0].name, ins["-"][0].name, outs[0].name))
    return each or None


def taken(part: Part, lo: float, hi: float, top: float, amps: float) -> tuple[dict, dict[str, str]]:
    """The supply, from the description where it says, and what of that is assumed."""
    text = spoken(part)
    if said := span(text, r"@ ?(?:single )?supply", r"supply(?: range| voltage)?:? ?@", r"VS ?= ?@", r"\b@ ?Vcc"):
        return supply(*said, max(top, said[1]), amps), {"v_abs_max": f"the most it survives ({max(top, said[1]):g} V)", "amps": f"the current it uses ({amps * 1000:g} mA)"}
    return supply(lo, hi, top, amps), {"v_max": f"the supply it takes ({lo:g} to {hi:g} V, at most {top:g} V)", "amps": f"the current it uses ({amps * 1000:g} mA)"}


def _odd(part: Part, used, assumed: dict) -> dict[str, str]:
    """Pins that switch or trim it, which are left alone."""
    spare = [p for p in part.legs if p.name not in used and p.type in ("input", "passive", "bidirectional")]
    if any(re.search("SH?DN?|DIS|EN|PD|^ON|LATCH|LE$|CS|STBY", bare(p.raw)) for p in spare):
        assumed["switched_on"] = ON
    return {p.name: "bidirectional" for p in spare if p.type == "input"}


def opamp(part: Part) -> Known | None:
    row, each, ends = _row(OPAMPS, part.name), amplifiers(part), rails(part)
    if not row or not each or not ends:
        return None
    vp, vm, ties, types = ends
    lo, hi, top, ma, mhz, slew, head, foot = row
    props, assumed = taken(part, lo, hi, top, round(ma * len(each) / 1000, 9))
    text = spoken(part)
    if m := re.search(r"(\d+(?:\.\d+)?) ?([kKMG])Hz(?:,)? (?:GBW|GBP|unity-gain bandwidth|gain bandwidth)", text, re.I):
        mhz = float(m[1]) * {"k": 1e-3, "m": 1.0, "g": 1e3}[m[2].lower()]
    else:
        assumed["hertz"] = f"its gain-bandwidth ({mhz:g} MHz)"
    if m := re.search(r"(\d+(?:\.\d+)?) ?k?V/(?:us|\u00b5s|\u03bcs)", text):
        slew = float(m[1]) * (1000 if "kV/" in m[0] else 1)
    else:
        assumed["slew"] = f"how fast its output can move ({slew:g} V/\u00b5s)"
    assumed |= {"head": f"how close its output gets to its supplies ({head:g} V from the top, {foot:g} V from the bottom)"}
    if part.says("current.feedback"):
        assumed["feedback"] = "that it works like an ordinary op-amp, though it is a current-feedback one"
    if re.match("LM[123]01|AD797|AD8021|CA3130", part.name):
        assumed["compensation"] = "that it has the usual compensation capacitor"
    props |= {"hertz": mhz * 1e6, "slew": slew * 1e6, "head": head, "foot": foot}
    model = [load(vp, vm), *ties, *(("OPAMP", *a, vp, vm, {"hz": "$hertz", "slew": "$slew", "head": "$head", "foot": "$foot"}) for a in each)]
    model += [("R", next(a[2] for a in each if a[2] in names(legs)), p.name, 1e-3) for legs in _units(part) for p in legs if bare(p.raw) == "FB"]
    return Known(props, dict(UNITS), model, assumed, {**_odd(part, sum(each, ()), assumed), **types})


FAST = {"hz": 1e8, "slew": 1e8, "head": .02, "foot": .02}


def pulled(plus: str, minus: str, out: str, vp: str, gnd: str, k: str, ohms=10.0) -> list[tuple]:
    """An output that lets go while plus is above minus, and otherwise joins gnd."""
    return [("OPAMP", minus, plus, f"*{k}", vp, gnd, FAST), ("NMOS", f"*{k}", out, gnd, .6, 1.5, ohms)]


def comparator(part: Part) -> Known | None:
    row, ends = _row(COMPARATORS, part.name), None
    if not row:
        return None
    how, lo, hi, top, ma = row
    props, assumed = taken(part, lo, hi, top, ma / 1000)
    if how in ("pull", "both"):
        grounds, minus, plus = like(part, "GND"), like(part, "V-"), like(part, r"V\+")
        if len(minus) != 1 or len(plus) != 1 or not grounds:
            return None
        vp, vm, gnd = plus[0].name, minus[0].name, grounds[0].name
        model, types = [load(vp, vm), ("LIMIT", vp, gnd, top)], {vm: "ground"}
        if how == "both":
            by = {bare(p.raw) + ("~" if "~" in p.raw else ""): p.name for p in part.legs}
            if not {"+", "-", "Q", "Q~"} <= set(by):
                return None
            each = [(by["+"], by["-"], by["Q"]), (by["-"], by["+"], by["Q~"])]
            model += [("OPAMP", *a, vp, gnd, {**FAST, "head": "$head"}) for a in each]
            props["head"], assumed["head"] = 1.0, "how close its outputs get to its supply (1 V)"
        else:
            each = amplifiers(part)
            if not each or len(grounds) not in (1, len(each)):
                return None
            for i, a in enumerate(each):
                own = [g.name for g in grounds if {p.name: p.unit for p in part.legs}[a[2]] == g.unit]
                model += pulled(*a, vp, own[0] if own else gnd, f"c{i}")
    else:
        each, ends = amplifiers(part), rails(part)
        if how == "push" and "V-" not in [bare(p.raw) for p in part.legs] and like(part, "VDD") and like(part, "VCC"):
            core, out = like(part, "VCC")[0].name, like(part, "VDD")[0].name
            vm = like(part, "VEE")[0].name
            ends, extra, high = (core, vm, [("LIMIT", out, vm, top)], {**{p.name: "passive" for p in like(part, PAD)}, vm: "ground"}), [], out
        elif not ends:
            return None
        else:
            extra, high = [], ends[0]
        if not each:
            return None
        vp, vm, ties, types = ends
        model = [load(vp, vm), *ties, *extra]
        for i, a in enumerate(each):
            model += [("OPAMP", *a, high, vm, FAST)] if how == "push" else pulled(*a, vp, vm, f"c{i}")
    assumed["speed"] = "that it answers at once, with no hysteresis"
    return Known(props, UNITS, model, assumed, {**_odd(part, sum(each, ()), assumed), **types})


def watcher(part: Part) -> Known | None:
    """Comparators with a reference of their own: the MIC845 and MCP65R4x."""
    by = {bare(p.raw): p.name for p in part.legs}
    ends = rails(part)
    if not ends:
        return None
    vp, vm, ties, types = ends
    out = [p for p in part.legs if p.type in ("output", "open_collector") and bare(p.raw) != "VREF"]
    if m := re.match(r"MCP65R4([16])", part.name):
        each = amplifiers(part) if "VREF" not in by else None
        plus, minus = by.get("+"), by.get("-")
        if each or not (plus and minus and "VREF" in by and len(out) == 1):
            return None
        props, assumed = taken(part, 1.8, 5.5, 7.0, 3e-6)
        props |= {"volts_ref": 1.21}
        assumed |= {"volts_ref": "its reference (1.21 V)", "speed": "that it answers at once, with no hysteresis"}
        model = [load(vp, vm), ("REG", vp, by["VREF"], vm, "$volts_ref", .1, .0005, {"iq": 0.0}),
                 *([("OPAMP", plus, minus, out[0].name, vp, vm, FAST)] if m[1] == "1" else pulled(plus, minus, out[0].name, vp, vm, "c"))]
        return Known(props, {**SUPPLY, "volts_ref": "V"}, model, assumed, types)
    if re.match("MIC845[HN]", part.name) and len(out) == 1 and "+" in by:
        props, assumed = taken(part, 1.5, 5.5, 7.0, 2e-6)
        props["volts_ref"] = 1.24
        assumed |= {"volts_ref": "its reference (1.24 V)", "speed": "that it answers at once, with no hysteresis"}
        a = (by["+"], "*ref", out[0].name, vp, vm)
        return Known(props, {**SUPPLY, "volts_ref": "V"}, [load(vp, vm), ("REG", vp, "*ref", vm, "$volts_ref", .1, .001, {"iq": 0.0}), *(pulled(*a, "c") if part.name[6] == "N" else [("OPAMP", *a, FAST)])], assumed, types)
    return None


# Name: the ohms that set the gain with Rg, the fixed gain after that, supply, and mA.
INSTRUMENTS = """
AD620 49400 1 4.6 36 36 .9|AD623 100000 1 2.7 12 12 .3|AD8236 84000 5 1.8 5.5 6 .04|AD8421 9900 1 5 36 40 2|AD8422 19800 1 4.6 36 40 .3|AD8429 6000 1 8 36 36 6.7|INA128 50000 1 4.5 36 36 .7|INA129 49400 1 4.5 36 36 .7
INA333 100000 1 1.8 5.5 7 .05|INA821 49400 1 4.5 36 40 .6|INA849 6000 1 8 36 40 6.2
"""


def instrument(part: Part) -> Known | None:
    """The usual three amplifiers: two that put the difference across Rg, and one that takes the common voltage away."""
    row, ends = _row(INSTRUMENTS, part.name), rails(part)
    by = {bare(p.raw): p.name for p in part.legs if p.type in ("input", "passive")}
    rg, out = like(part, "RG"), [p for p in part.legs if p.type == "output"]
    if not row or not ends or len(rg) != 2 or len(out) != 1 or not {"+", "-", "REF"} <= set(by):
        return None
    ohms, gain, lo, hi, top, ma = row
    vp, vm, ties, types = ends
    props, assumed = taken(part, lo, hi, top, ma / 1000)
    if not (m := re.search(r"G ?= ?1 ?\+ ?([\d.]+) ?k", spoken(part))):
        assumed["ohms_gain"] = f"its gain ({gain:g} \u00d7 (1 + {ohms / 1000:g} k\u03a9 / Rg))"
    elif float(m[1]) * 1000 != ohms:
        ohms = float(m[1]) * 1000
    assumed["head"] = "how close its output gets to its supplies (0.1 V) and that its inputs work anywhere between them"
    amp = {"hz": 1e6, "slew": 1e6, "head": "$head", "foot": "$head"}
    props |= {"ohms_gain": ohms / 2, "head": .1}
    model = [load(vp, vm), *ties, ("OPAMP", by["+"], rg[0].name, "*p", vp, vm, amp), ("R", "*p", rg[0].name, "$ohms_gain"), ("OPAMP", by["-"], rg[1].name, "*n", vp, vm, amp), ("R", "*n", rg[1].name, "$ohms_gain"),
             ("R", "*n", "*m", 1e4), ("R", "*m", out[0].name, 1e4 * gain), ("R", "*p", "*q", 1e4), ("R", "*q", by["REF"], 1e4 * gain), ("OPAMP", "*q", "*m", out[0].name, vp, vm, amp)]
    assumed["hertz"] = "its bandwidth (about 1 MHz at a gain of 1)"
    return Known(props, {**SUPPLY, "ohms_gain": "\u03a9", "head": "V"}, model, assumed, {**types, by["REF"]: "passive"})


def difference(part: Part) -> Known | None:
    """Unity-gain difference amplifiers: four equal resistors round an op-amp."""
    ends = rails(part)
    by, out = {bare(p.raw): p.name for p in part.legs}, [p for p in part.legs if p.type == "output"]
    ohms = 25000.0 if part.name.startswith("INA105") else 40000.0 if part.name.startswith("AD8276") else None
    if not ohms or not ends or len(out) != 1 or not {"+", "-", "SENSE", "REF"} <= set(by):
        return None
    vp, vm, ties, types = ends
    props, assumed = taken(part, *((10.0, 36.0, 36.0, .0015) if ohms == 25000 else (2.0, 36.0, 40.0, .0002)))
    head = 2.0 if ohms == 25000 else .2
    props |= {"ohms": ohms, "head": head}
    assumed |= {"ohms": f"its four resistors ({ohms / 1000:g} k\u03a9 each)", "head": f"how close its output gets to its supplies ({head:g} V)"}
    model = [load(vp, vm), *ties, ("R", by["+"], "*q", "$ohms"), ("R", "*q", by["REF"], "$ohms"), ("R", by["-"], "*m", "$ohms"), ("R", "*m", by["SENSE"], "$ohms"),
             ("OPAMP", "*q", "*m", out[0].name, vp, vm, {"hz": 1e6, "slew": 1e6, "head": "$head", "foot": "$head"})]
    return Known(props, {**SUPPLY, "ohms": "\u03a9", "head": "V"}, model, assumed, {**types, by["SENSE"]: "passive", by["REF"]: "passive"})


def follower(part: Part) -> Known | None:
    """Buffers with a gain of 1."""
    row = next((v for k, v in {"BUF602": (2.8, 12.6, 13.0, .0058, 1.2, 1000), "BUF634A": (4.5, 36.0, 40.0, .0085, 1.8, 210), "BUF634": (4.5, 36.0, 36.0, .015, 2.0, 180), "EL2001": (10.0, 30.0, 36.0, .0013, 2.0, 70), "LM6321": (5.0, 30.0, 36.0, .015, 1.5, 50)}.items()
                if part.name.startswith(k)), None)
    ends, ins, outs = rails(part), like(part, "V?IN"), [p for p in part.legs if p.type == "output"]
    if not row or not ends or len(ins) != 1 or len(outs) != 1:
        return None
    vp, vm, ties, types = ends
    props, assumed = taken(part, *row[:4])
    props |= {"head": row[4], "hertz": row[5] * 1e6}
    assumed |= {"head": f"how close its output gets to its supplies ({row[4]:g} V)", "hertz": f"its bandwidth ({row[5]:g} MHz)", "ohms": "that it can't give much current: 50 \u03a9 in series, taken up by its feedback until it runs out of volts"}
    model = [load(vp, vm), *ties, ("OPAMP", ins[0].name, outs[0].name, outs[0].name, vp, vm, {"hz": "$hertz", "slew": 1e9, "head": "$head", "foot": "$head"})]
    return Known(props, {**SUPPLY, "head": "V", "hertz": "Hz"}, model, assumed, {**_odd(part, {ins[0].name}, assumed), **types})


# Name: supply and mA for each amplifier of the parts that measure current across a resistor.
SENSORS = """
AD820|AD8210|AD8211|AD8213|AD8215|AD8216 4.5 5.5 12.5 1|AD8218 4 80 85 .4|AD8219 4 80 85 .4|AD841 2.7 5.5 6 4|INA180|INA181|INA185|INA2180|INA4180 2.7 5.5 6 .2|INA19[3-8] 2.7 18 18 .7|INA210|INA211|NCS21|NCV21 2.2 26 30 .065
INA240 2.7 5.5 6 1.8|INA241 2.7 20 22 2.5|INA28[2-6] 2.7 18 18 .6|INA28[01]|INA29[03] 2.7 20 22 .4|MAX408[01] 4.5 76 80 .075|BQ500100 2.7 26 26 .065
"""


def shunt(part: Part) -> Known | None:
    """Amplifiers for the drop on a current-sensing resistor, with a gain the description states."""
    row = next((v for pattern, v in _table(SENSORS) if re.match(pattern, part.name)), None)
    text = spoken(part)
    split = re.search(r"([\d.]+) ?V/V x ([\d.]+) ?V/V", text)
    m = split or re.search(r"([\d.]+) ?V/V", text)
    plus, minus = like(part, r"V\+|\+?VS|VCC"), like(part, "GND|V-")
    if not row or not m or len(plus) != 1 or not minus or len({bare(p.raw) for p in minus}) != 1:
        return None
    vp, vm, gain = plus[0].name, minus[0].name, float(m[1])
    each, model = [], []
    for legs in part.units().values():
        find = lambda pattern: [p.name for p in legs if re.fullmatch(pattern, bare(p.raw)) and p not in plus]
        a, b, out = find(r"\+|\+IN|V?IN\+|RS\+"), find("-|-IN|V?IN-|RS-"), [p.name for p in legs if p.type == "output" and p.raw != "A1" or p.raw == "OUT"]
        if a or b or out:
            if not len(a) == len(b) == len(out) == 1:
                return None
            each.append((a[0], b[0], out[0]))
    if not each:
        return None
    refs = sorted(p.name for p in part.legs if re.fullmatch(r"V?REF[12]?[AB]?", bare(p.raw)))
    if len(refs) > 2 or refs and len(each) > 1:
        return None
    zero = {0: vm, 1: refs[0] if refs else vm, 2: "*ref"}[len(refs)]
    if len(refs) == 2:
        model += [("R", refs[0], "*ref", 5e4), ("R", "*ref", refs[1], 5e4)]
    hz = re.search(r"([\d.]+)[ -]?([kKM])Hz", text)
    props, assumed = taken(part, *row[:3], row[3] * len(each) / 1000)
    props |= {"gain": gain, "hertz": float(hz[1]) * (1e6 if hz[2] == "M" else 1e3) if hz else 2e5, "head": .05}
    assumed |= {"head": "how close its output gets to its supplies (0.05 V)", **({} if hz else {"hertz": "its bandwidth (200 kHz)"})}
    amp = {"hz": "$hertz", "slew": 2e6, "head": "$head", "foot": .02}
    for i, (a, b, out) in enumerate(each):
        model += [("CTRL", a, b, f"*s{i}", zero, "$gain", {"how": "VCVS"})]
        if split:
            by = {bare(p.raw): p.name for p in part.legs}
            second = float(split[2])
            assumed["ohms"] = "the resistor in series with A1 (100 k\u03a9)"
            model += [("OPAMP", f"*s{i}", "*a", "*a", vp, vm, amp), ("R", "*a", by["A1"], 1e5), ("OPAMP", by["A2"], "*f", out, vp, vm, {**amp, "hz": 1e6}), ("R", out, "*f", 1e5 * (second - 1)), ("R", "*f", vm, 1e5)]
        else:
            model.append(("OPAMP", f"*s{i}", out, out, vp, vm, amp))
    assumed["range"] = "that it measures at any voltage on its two inputs"
    return Known(props, {**SUPPLY, "gain": "V/V", "hertz": "Hz", "head": "V"}, [load(vp, vm), *_tie(plus), *_tie(minus), *model], assumed, {**_odd(part, set(sum(each, ())), assumed), **{r: "passive" for r in refs}, vm: "ground", **{p.name: "passive" for p in like(part, PAD)}})


def shunt_current(part: Part) -> Known | None:
    """The kind whose output is a current: the INA138 and INA139 families and the ZXCT parts."""
    gm = next((v for k, v in {"INA138|INA168": 2e-4, "INA139|INA169": 1e-3, "ZXCT1009|ZXCT1010": .01, "ZXCT11(?:07|09|10)": .004}.items() if re.match(k, part.name)), None)
    out = [p.name for p in part.legs if p.type == "output" or re.fullmatch("I?OUT", bare(p.raw))]
    if not gm or len(out) != 1:
        return None
    ina = part.name.startswith("INA")
    a, b, gnd, vp = like(part, r"\+" if ina else r"VS\+"), like(part, "-" if ina else "VS-"), like(part, "GND"), like(part, r"V\+")
    if len(a) != 1 or len(b) != 1 or ina and (len(vp) != 1 or not gnd):
        return None
    top = 40.0 if part.name in ("INA138", "INA139") else 75.0 if ina else 20.0 if "ZXCT10" in part.name else 36.0
    props = {**supply(2.7 if ina else 2.5, 36.0 if top == 40 else 60.0 if ina else top, top, 4.5e-5), "siemens": gm}
    foot = gnd[0].name if gnd else out[0]
    model = [load(vp[0].name, gnd[0].name)] if ina else [("LIMIT", a[0].name, foot, "$v_abs_max")]
    assumed = {"siemens": f"the current it gives ({gm * 1000:g} mA for each volt between its inputs)", "v_max": f"the supply it takes (up to {props['v_max']:g} V)"}
    if not ina:
        props = {"v_abs_max": top, "siemens": gm}
        assumed["v_abs_max"] = f"the most it survives ({top:g} V)"
        del assumed["v_max"]
    model.append(("GM", a[0].name, b[0].name, vp[0].name if ina else a[0].name, out[0], foot, "$siemens"))
    return Known(props, {**SUPPLY, "siemens": "S"}, model, assumed, {foot: "ground"} if gnd else {})


# Name: volts at 0 C, volts for each degree, supply, and mA.
WARMTH = """
LM35 0 .01 4 30 35 .06|TMP36 .5 .01 2.7 5.5 7 .05|MCP9700 .5 .01 2.3 5.5 6 .006|MCP9701 .4 .0195 3.1 5.5 6 .006|TC1047 .5 .01 2.5 5.5 7 .035|LM20 1.8639 -.01177 2.4 5.5 6.5 .0045|TMP20 1.8639 -.01177 1.8 5.5 7 .004
LMT84 1.034 -.0055 1.5 5.5 6 .0054|LMT85 1.567 -.0082 1.8 5.5 6 .0054|LMT86 2.103 -.0109 2.2 5.5 6 .0054|LMT87 2.637 -.0136 2.7 5.5 6 .0054
"""


def thermometer(part: Part) -> Known | None:
    """Sensors whose output is a voltage in step with the temperature."""
    row, ends, out = _row(WARMTH, re.sub(r"^(LM20|TMP20|TMP36|MCP970[01]|TC1047).*", r"\1", part.name)), rails(part), like(part, "V?OUT|VO")
    if not row or not ends or len(out) != 1:
        return None
    zero, slope, lo, hi, top, ma = row
    vp, vm, ties, types = ends
    props, assumed = taken(part, lo, hi, top, ma / 1000)
    said = re.search(r"([\d.]+) ?mV/(?:\u00b0|\u00ba)?C", spoken(part))
    if said and abs(float(said[1]) - abs(slope) * 1000) > .06:
        return None
    props["celsius"] = 25.0
    assumed |= {"celsius": "that it is at 25 \u00b0C", "volts": f"its output ({zero:g} V at 0 \u00b0C and {slope * 1000:+g} mV for each degree)"}
    # A small current stands for the temperature, so that it can be a property: 1 A for each degree, through 0.1 m\u03a9.
    model = [load(vp, vm), *ties, ("I", "*c", vm, "$celsius"), ("R", "*c", vm, 1e-4), *([("I", "*c", vm, round(zero / slope, 6))] if zero else []), ("CTRL", "*c", vm, "*v", vm, slope * 1e4, {"how": "VCVS"}),
             ("OPAMP", "*v", out[0].name, out[0].name, vp, vm, {"hz": 1e5, "slew": 1e5, "head": .1, "foot": .001})]
    return Known(props, {**SUPPLY, "celsius": "\u00b0C"}, model, assumed, {**_odd(part, {out[0].name}, assumed), **types})


def platinum(part: Part) -> Known | None:
    """Resistors that measure temperature."""
    legs = [p.name for p in part.legs]
    if len(legs) != 2:
        return None
    if m := re.fullmatch(r"PT(\d+)", part.name):
        ohms = float(m[1])
        return Known({"ohms": round(ohms * 1.0973, 4)}, {"ohms": "\u03a9"}, [("R", *legs, "$ohms")], {"ohms": f"that it is at 25 \u00b0C ({ohms * 1.0973:g} \u03a9)"})
    if m := re.fullmatch(r"KTY(10|81|82|83|84|85)|KT100", part.name):
        ohms, a, b = {"83": (1000.0, 7.635e-3, 1.731e-5), "84": (603.0, 6.12e-3, 1.1e-5), "85": (1000.0, 7.635e-3, 1.731e-5)}.get(m[1], (2000.0 if m[1] in (None, "10") else 1000.0, 7.874e-3, 1.874e-5))
        return Known({"ohms": ohms}, {"ohms": "\u03a9"}, [("R", *legs, "$ohms")], {"ohms": f"that it is at 25 \u00b0C, and which of its family it is ({ohms:g} \u03a9)"})
    return None


def hall(part: Part) -> Known | None:
    """Hall switches and linear Hall sensors. The magnet is a property."""
    ends, out = rails(part), like(part, "V?OUT(?:PUT)?")
    if not ends or len(out) != 1:
        return None
    vp, vm, ties, types = ends
    if part.says("linear hall") and part.says("mV/G") or re.match("DRV5055", part.name):
        props, assumed = taken(part, 4.5, 5.5, 8.0, .009) if part.name[0] == "A" else taken(part, 3.0, 5.5, 7.0, .006)
        props["share"] = .5
        assumed["share"] = "that no magnet is near, so its output is at half its supply"
        model = [load(vp, vm), *ties, ("CTRL", vp, vm, "*h", vm, "$share", {"how": "VCVS"}), ("OPAMP", "*h", out[0].name, out[0].name, vp, vm, {"hz": 2e4, "slew": 1e6, "head": .1, "foot": .1})]
        return Known(props, {**SUPPLY, "share": ""}, model, assumed, types)
    if re.match("A110[1-6]x|A3214|AH1806|DRV5033", part.name):
        props, assumed = taken(part, *((3.8, 24.0, 30.0, .004) if part.name.startswith("A110") else (2.5, 38.0, 40.0, .0027) if part.name[0] == "D" else (2.4, 5.5, 7.0, 1e-5)))
        props["magnet"] = False
        assumed["magnet"] = "that no magnet is near (magnet: true turns its output on)"
        # The switch only pulls down while the chip has its supply.
        model = [load(vp, vm), *ties, ("R", vp, "*g", 1e6), ("R", "*g", vm, 1e6), ("SW", out[0].name, "*d", "$magnet"), ("NMOS", "*g", "*d", vm, .5, 1.0, 5.0)]
        return Known(props, dict(SUPPLY), model, assumed, {**types, out[0].name: "open_collector"})
    return None


ACS = (("ACS709", .0011), ("ACS710", .001), ("ACS711xE", .0006), ("ACS711", .0012), ("ACS71[2-5]", .0012), ("ACS716", .001), ("ACS706", .0015), ("ACS71[78]|ACS720", .00085), ("ACS72[2-5]xM", .00085), ("ACS72[2-5]|ACS730", .0012), ("ACS73[23]", .001),
       ("ACS756", .00013), ("ACS7(?:5[89]|70)", .0001), ("ACS78[01]", .0002), ("CQ-", .0003), ("CZ-", .0003))


def hall_current(part: Part) -> Known | None:
    """Sensors with a conductor in the package and an output in step with its current."""
    ohms = next((v for k, v in ACS if re.match(k, part.name)), None)
    text = spoken(part)
    m, plus, gnd = re.search(r"([\d.]+) ?mV/A", text), [p for p in like(part, "VCC|VDD")], like(part, "GND|VSS")
    a, b, out = like(part, r"IP\+|P|IP"), like(part, "IP-|N|IN"), like(part, "V?I?OUT|VOUT")
    if not ohms or not m or not plus or not gnd or not a or not b or len(out) != 1:
        return None
    volts = 3.3 if re.search(r"3\.3 ?V", text) and not re.search(r"5(?:\.0)? ?V", text) else 5.0
    one_way = bool(part.says("unidirectional")) and "\u00b1" not in part.about
    share = .1 if one_way else .5
    props = {**supply(volts * .9, volts * 1.1, 6.0 if volts < 4 or part.name[0] == "C" else 8.0 if re.match("ACS7[0123]|ACS75", part.name) else 6.0, .01), "ohms": ohms, "volts_per_amp": float(m[1]) / 1000, "share": share}
    assumed = {"ohms": f"the resistance of its conductor ({ohms * 1000:g} m\u03a9)", "amps": "the current it uses (10 mA)", "v_abs_max": f"the most supply it survives ({props['v_abs_max']:g} V)",
               "share": f"its output with no current ({share:g} of its supply)", "hertz": "that it is as fast as 100 kHz"}
    if re.search(r"3\.3 ?V", text) and re.search(r"5(?:\.0)? ?V", text):
        props["v_min"], assumed["v_max"] = 3.0, "that its gain is the same at 3.3 V and 5 V"
    elif not re.search(r"\d ?V supply", text):
        assumed["v_max"] = "that it runs from 5 V"
    vp, vm = plus[0].name, gnd[0].name
    model = [load(vp, vm), *_tie(plus), *_tie(gnd), *_tie(a), *_tie(b), ("R", a[0].name, b[0].name, "$ohms"), ("CTRL", vp, vm, "*z", vm, "$share", {"how": "VCVS"}), ("CTRL", a[0].name, b[0].name, "*s", "*z", round(props["volts_per_amp"] / ohms, 4), {"how": "VCVS"}),
             ("OPAMP", "*s", out[0].name, out[0].name, vp, vm, {"hz": 1e5, "slew": 1e6, "head": .1, "foot": .1})]
    del props["volts_per_amp"]
    types = {vm: "ground", **{p.name: "passive" for p in a + b}, **{p.name: "bidirectional" for p in part.legs if p.type == "input" and p not in a + b}}
    return Known(props, {**SUPPLY, "ohms": "\u03a9", "share": ""}, model, {**assumed, "volts_per_amp": f"that its {float(m[1]):g} mV/A holds only for that resistance"}, types)


LEM = {"LTSR": .625, "CKSR": .625, "HO": .8}


def transducer(part: Part) -> Known | None:
    """LEM's current transducers with a voltage output: 5 V ones that rest at 2.5 V, and the \u00b115 V HX family."""
    name = re.match(r"(LTSR|CKSR_|HO|HX)(\d+)", part.name)
    out, plus, gnd = like(part, "U?OUT|VOUT"), like(part, r"\+?UC|\+5V|\+"), like(part, "GND|0V")
    if not name or not plus or not gnd:
        return None
    kind, rated = name[1].strip("_"), float(name[2])
    ins = {bare(p.raw): p for p in part.legs if p.type in ("passive", "input") and re.fullmatch(r"I(?:N|P)\d*\+?", bare(p.raw))}
    pairs = [(p, next((q for q in part.legs if q is not p and q.type in ("passive", "output", "input") and bare(q.raw) in ({k[:-1] + "-"} if k.endswith("+") else {f"OUT{7 - int(k[2:])}"} if kind == "LTSR" else {k.replace("IN", "OUT")})), None)) for k, p in ins.items()]
    outs = out or [p for p in part.legs if p.raw == "Out"]
    if not pairs or any(q is None for _, q in pairs) or len(outs) != 1:
        return None
    vp, vm, y = plus[0].name, gnd[0].name, outs[0].name
    ohms, model = 2e-4, []
    if kind == "HX":
        minus = like(part, "-")
        per, low = 4 / rated, minus[0].name if minus else None
        if not low:
            return None
        props, zero = supply(28.0, 31.5, 36.0, .02), vm
        model = [load(vp, low)]
    else:
        per, low, zero = LEM[kind] / rated, vm, "*z"
        props = supply(4.5, 5.5, 6.5, .02)
        model = [load(vp, vm), ("REG", vp, "*z", vm, 2.5, .5, .001, {"iq": 0.0})]
        if ref := like(part, "U?REF|VREF"):
            model.append(("R", "*z", ref[0].name, 200.0))
    at = zero
    for i, (p, q) in enumerate(pairs):
        model += [("R", p.name, q.name, "$ohms"), ("CTRL", p.name, q.name, f"*s{i}", at, round(per / ohms, 4), {"how": "VCVS"})]
        at = f"*s{i}"
    model.append(("OPAMP", at, y, y, vp, low, {"hz": 1e5, "slew": 1e6, "head": .2, "foot": .2}))
    props["ohms"] = ohms
    assumed = {"ohms": "the resistance of each of its conductors (0.2 m\u03a9)", "volts_per_amp": f"its output ({'4' if kind == 'HX' else '2.5 V, and ' + format(LEM[kind], 'g')} V more at its rated {rated:g} A, all windings together)", "amps": "the current it uses (20 mA)",
               "v_max": f"its supply ({'\u00b115' if kind == 'HX' else '5'} V)"}
    return Known(props, {**SUPPLY, "ohms": "\u03a9"}, model, assumed, {vm: "ground", **({low: "power_in"} if low != vm else {}), **{x.name: "passive" for pair in pairs for x in pair}, **{p.name: "bidirectional" for p in part.legs if p.type == "input" and p not in ins.values()}})


def supervisor(part: Part) -> Known | None:
    """Watches its own supply and holds reset while that is too low."""
    text, name = spoken(part), part.name
    legs = {bare(p.raw): p for p in part.legs}
    vcc, gnd = next((legs[x] for x in ("VCC", "VDD", "IN") if x in legs), None), next((legs[x] for x in ("GND", "VSS") if x in legs), None)
    outs = [p for p in part.legs if bare(p.raw) in ("RESET", "RST")]
    extra = [p for p in part.legs if p not in (vcc, gnd, *outs) and bare(p.raw) not in ("MR", "WDI", "PFI", "PFO", "WDO", "TP")]
    if not vcc or not gnd or not outs or extra:
        return None
    m = re.search(r"([\d.]+) ?V(?:nom)? ?threshold|[Tt]hreshold(?: voltage)? ?([\d.]+) ?V", text)
    volts, assumed = float(m[1] or m[2]) if m else 4.6 if name.startswith("MC34064") else None, {}
    if not volts:
        return None
    open_ = [name.startswith(("MC34064", "MCP120", "MCP130")) or bool(part.says("open.drain")) or p.type == "open_collector" for p in outs]
    props = {**supply(1.0, 5.5 if not name.startswith("MC") or name.startswith("MCP") else 10.0, 6.0 if not name.startswith("MCP") else 7.0, 2e-5)}
    if name.startswith("MC34064"):
        props["v_abs_max"] = 10.0
    assumed |= {"v_max": f"the supply it takes (up to {props['v_max']:g} V)", "amps": "the current it uses (0.02 mA)", "delay": "that reset ends at once, though it really waits a good part of a second", "low_supply": "that its output is loose below 1.8 V"}
    v, g = vcc.name, gnd.name
    model = [load(v, g), ("REG", v, "*r", g, .6, .3, .001, {"iq": 0.0}), ("CTRL", v, g, "*d", g, round(.6 / volts, 6), {"how": "VCVS"}), ("OPAMP", "*d", "*r", "*ok", v, g, FAST)]
    if name.startswith("MC34064"):
        assumed["threshold"] = "the voltage it lets go at (4.6 V)"
    ins = ["*ok"]
    if "MR" in legs:
        model.append(("R", v, legs["MR"].name, 5e4))
        ins.append(legs["MR"].name)
        assumed["pull_up"] = "the resistor that holds its MR pin up (50 k\u03a9)"
    if "WDI" in legs:
        assumed["watchdog"] = "that its watchdog is always fed in time"
    net = Net()
    net.given = {f"I{i}" for i in range(len(ins))}
    net.ins = sorted(net.given)
    good = net.all(*net.ins) if len(ins) > 1 else "I0"
    ends = []
    for i, (p, loose) in enumerate(zip(outs, open_)):
        low = "~" in p.raw
        if loose:
            net.g("not" if low else "buf", good, out=f"o{i}")
            ends.append(f"*o{i}")
            model.append(("NMOS", f"*o{i}", p.name, g, .5, 1.2, 20.0))
        else:
            net.g("buf" if low else "not", good, out=f"o{i}")
            ends.append(p.name)
        net.outs.append(f"o{i}")
    if "PFI" in legs and "PFO" in legs:
        model += [("CTRL", "*r", g, "*pf", g, round(1.25 / .6, 6), {"how": "VCVS"}), ("OPAMP", legs["PFI"].name, "*pf", legs["PFO"].name, v, g, FAST)]
        assumed["power_fail"] = "the voltage its PFI pin compares with (1.25 V)"
    model.append(("LOGIC", v, g, ins, ends, pack(net)))
    return Known(props, dict(SUPPLY), model, assumed, {g: "ground"})


KINDS = {"Amplifier_Operational": [opamp, comparator], "Comparator": [comparator, watcher], "Amplifier_Instrumentation": [instrument], "Amplifier_Difference": [difference, shunt], "Amplifier_Buffer": [follower], "Amplifier_Current": [shunt, shunt_current],
         "Sensor_Temperature": [thermometer, platinum], "Sensor_Magnetic": [hall], "Sensor_Current": [hall_current, transducer], "Power_Supervisor": [supervisor]}
