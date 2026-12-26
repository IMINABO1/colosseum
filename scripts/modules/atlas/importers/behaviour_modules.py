"""Ready-made power modules in KiCad's library: isolated converters, mains supplies and drop-in regulators."""
from __future__ import annotations

import re

from .behaviour import Known, Part, _tie
from .behaviour_blocks import NEVER, across, bare, converter, current, like, load, number, span, spoken

PLUS, MINUS, MIDDLE = r"\+?V?OUT\+?|\+V?O(?:UT)?|VO?UT\+|\+VDC", r"-V?O(?:UT)?|V?OUT-|-VDC", r"COM(?:MON)?|0V|CM"
CONTROL = r"~?REMOTE(?:ON/OFF)?|ONOFF|ON/OFF|CTRL|CONTROL|DIS/SYNC|EN|INHIBIT"
UNITS = {"efficiency": "", "volts": "V", "volts_minus": "V", "amps_max": "A", "amps": "A", "v_min": "V", "v_max": "V", "v_abs_max": "V"}
FOLLOWS = r"I[AEHLM]\d|MEE|MGJ2|NMA|CRE|NXE|SMU|T[A-Z]+\d*-|TBA|TMA"       # makers' ranges with one input voltage and no regulation
STEADY = r"IT[QX]\d"


def _out(text: str) -> tuple[float, float | None] | None:
    """Volts of the output, and of the negative one if there are two."""
    text = re.sub(r"\d[\d.\-]*\s*k?V(?:DC|AC)?\s*(?:DC )?(?:isolat|input|Vin)", "", text, flags=re.I)
    if m := re.search(r"\u00b1\s*(\d+(?:\.\d+)?)\s*V\b", text):
        return float(m[1]), float(m[1])
    if m := re.search(r"\+(\d+(?:\.\d+)?)V/-(\d+(?:\.\d+)?)V(?! or)", text):
        return float(m[1]), float(m[2])
    for pattern in (r"\b(\d+(?:\.\d+)?)\s*V(?:DC)? (?:fixed )?output", r"(?:output voltage|output) \+?(\d+(?:\.\d+)?)\s*V", r"\bto (\d+(?:\.\d+)?)\s*V\b", r"fixed (\d+(?:\.\d+)?)\s*V"):
        if m := re.search(pattern, text, re.I):
            return float(m[1]), None
    return None


def isolated(part: Part) -> Known | None:
    text = spoken(part)
    text = re.sub(r"\d[\d.\-]*\s*k?V(?:DC|AC)?,? (?:reinforced )?isolat\w*|isolat\w* \d+ kV", "", text, flags=re.I)
    ins, back, plus, minus, mid = (like(part, x) for x in (r"\+V?IN|VIN\+", r"-V?IN|VIN-", PLUS, MINUS, MIDDLE))
    rest = [bare(p.raw) for p in part.legs if p not in (*ins, *back, *plus, *minus, *mid)]
    volts = _out(text)
    if not ins or not back or not plus or not volts or part.says(r" or \+") or any(not re.fullmatch(rf"{CONTROL}|TRIM|BUS|UVLO|NTC|CASE|PULSEOUT|[+-]SENSE", x) for x in rest):
        return None
    two = volts[1] is not None
    if not minus or two != bool(mid):
        return None
    watts, amps = 5.0 if part.name.startswith("TDN_5") else number((re.search(r"\b(\d+(?:\.\d+)?)\s*W(?:att)?\b", text) or [None, None])[1]), current(text)
    share = watts and watts / sum(v for v in volts if v)
    if not amps and not share or amps and share and not .4 < amps / share < 1.6:
        return None
    assumed = {"efficiency": "that it passes on 80% of the power it takes"}
    if not amps:
        amps = float(f"{share:.3g}")
        assumed["amps_max"] = f"the most each output gives ({amps:g} A, from its watts)"
    reach = span(text, r"@,? input", r"@ Vin", r"input:? @")
    if not reach:
        one = re.search(r"(\d+(?:\.\d+)?)V(?:DC)? (?:Vin|input)|(\d+(?:\.\d+)?)V to \d", text, re.I)
        if not one:
            return None
        rated = float(one[1] or one[2])
        reach = round(rated * .9, 3), round(rated * 1.1, 3)
        assumed["v_min"] = f"the input it works from ({reach[0]:g} to {reach[1]:g} V, a tenth either side of {rated:g} V)"
    middle = sum(reach) / 2
    fixed = bool(re.search(r"(?<!un)regulated|\d:1 input", text, re.I) or re.match(STEADY, part.name) or reach[1] / reach[0] > 1.5)
    if not fixed and "unregulated" not in text.lower():
        if not re.match(FOLLOWS, part.name):
            return None
        assumed["sag"] = "that its output follows its input and sags under load, as modules of this kind do"
    idle = float(f"{.05 * amps * sum(v for v in volts if v) / middle:.2g}")
    assumed |= {"v_abs_max": f"the most its input survives ({reach[1] * 1.1:.4g} V)", "amps": f"what it takes with nothing connected ({idle * 1000:g} mA)"}
    props = {"volts": volts[0], **({"volts_minus": volts[1]} if two else {}), "amps_max": amps, "v_min": reach[0], "v_max": reach[1], "v_abs_max": round(reach[1] * 1.1, 2), "amps": idle}
    ip, im, zero = ins[0].name, back[0].name, (mid or minus)[0].name
    model = [load(ip, im), *_tie(ins), *_tie(back), *_tie(plus), *_tie(minus), *_tie(mid)]
    sides = [(volts[0], plus[0].name, zero, "p", "$volts"), *([(volts[1], zero, minus[0].name, "n", "$volts_minus")] if two else [])]
    if fixed:
        props["efficiency"] = .8
        for v, hot, cold, k, own in sides:
            model += converter(ip, im, hot, cold, v, amps, reach[0], k, own)
    else:
        props = {k: v for k, v in props.items() if not k.startswith("volts")}      # its volts are its input's, times a fixed ratio
        assumed.setdefault("sag", "that its output falls by a tenth from no load to full load")
        for v, hot, cold, k, _ in sides:
            model += [*across(ip, im, f"*{k}", cold, 1.1 * v / middle, .1 * v / amps, k, 1 / (1.1 * .8)), ("R", f"*{k}", hot, 1e-3, {"i_max": "$amps_max"})]
    if any(re.fullmatch(CONTROL, x) for x in rest):
        assumed["switched_on"] = "that it is on, whatever its control pin gets"
    if "TRIM" in rest:
        assumed["trimmed"] = "that nothing trims its output"
    types = {p.name: "passive" for p in (*plus, *minus, *mid)} | {p.name: "ground" for p in back}
    types |= {p.name: "bidirectional" for p in part.legs if bare(p.raw) in rest}
    return Known(props, dict(UNITS), model, assumed, types)


def mains(part: Part) -> Known | None:
    """Supplies that take the mains and give one or two steady voltages."""
    text = spoken(part)
    line, neutral = (like(part, x) for x in (r"AC[(/]?L\)?|L", r"AC[(/]?N\)?|N"))
    if not line and len(ac := like(part, "AC")) == 2:
        line, neutral = ac[:1], ac[1:]
    plus, minus, mid = like(part, r"\+?V(?:O|OUT)?\+?|DC\+|VOUT\+"), like(part, r"-V(?:O|OUT)?|DC-|VOUT-"), like(part, MIDDLE)
    rest = [p for p in part.legs if p not in (*line, *neutral, *plus, *minus, *mid)]
    volts = _out(re.sub(r"\d+-\d+\s*VAC", "", text)) or ((float(m[1]), None) if (m := re.search(r"(?<![\d.k])(\d+(?:\.\d+)?)\s*V(?:DC)?\b(?!AC)", text)) else None)
    if not (len(line) == len(neutral) == len(plus) == len(minus) == 1) or not volts or bool(mid) != (volts[1] is not None) or any(not re.fullmatch(r"TRIM|[+-]V\(CAP\)", bare(p.raw)) for p in rest):
        return None
    watts, amps = number((re.search(r"(\d+(?:\.\d+)?)\s*(?:W(?:att)?s?|watts)\b", text, re.I) or [None, None])[1]), current(text)
    share = watts and watts / sum(v for v in volts if v)
    if not amps and not share or amps and share and not .5 < amps / share < 1.5:
        return None
    assumed = {"mains": "that it takes 85 to 264 V of mains", "efficiency": "that it passes on 80% of the power it takes", "bulk": "its size of capacitor after the rectifier"}
    if not amps:
        amps = float(f"{share:.3g}")
        assumed["amps_max"] = f"the most it gives ({amps:g} A, from its watts)"
    l, n = line[0].name, neutral[0].name
    props = {"volts": volts[0], **({"volts_minus": volts[1]} if mid else {}), "amps_max": amps, "efficiency": .8, "farads": float(f"{amps * .01 / (.2 * volts[0]):.2g}")}
    zero = (mid or minus)[0].name
    model = [("LIMIT", l, n, 375.0)]
    sides = [(volts[0], plus[0].name, zero, "p", "$volts"), *([(volts[1], zero, minus[0].name, "n", "$volts_minus")] if mid else [])]
    for v, hot, cold, k, own in sides:      # the mains made small, rectified and smoothed, then regulated
        rail = f"*{k}"
        model += [*across(l, n, f"*{k}l", f"*{k}n", 1.6 * v / 120, .02 * v / amps, k), *(("D", x, y, .7, amps) for x, y in ((f"*{k}l", rail), (f"*{k}n", rail), (cold, f"*{k}l"), (cold, f"*{k}n"))),
                  ("OPEN", rail, cold), ("REG", rail, hot, cold, own, NEVER, "$amps_max", {"iq": 0.0, "eff": "$efficiency"})]
    return Known(props, dict(UNITS) | {"farads": "F"}, model, assumed, {plus[0].name: "passive", minus[0].name: "passive"} | {p.name: "passive" for p in mid} | {p.name: "bidirectional" for p in rest})


def dropin(part: Part) -> Known | None:
    """Switching modules with everything inside, that go where a three-legged regulator does."""
    text = spoken(part)
    ins, outs, gnds = like(part, r"\+?V?IN|VI"), like(part, r"\+?V?OUT|VO"), [p for p in part.legs if p.type == "ground" or bare(p.raw) in ("GND", "COM")]
    rest = [p for p in part.legs if p not in (*ins, *outs, *gnds)]
    reach, amps = span(text, r"@,? input", r"Input @", r"input @"), current(text)
    from .behaviour_power import volts_of
    volts = volts_of(part, text)
    if not ins or not outs or not gnds or not reach or not amps or not volts or part.says("adjust") or any(not re.fullmatch(rf"{CONTROL}|RC|TRIM|SENSE|SEQ|PGOOD|NC", bare(p.raw)) for p in rest):
        return None
    up = part.says("step-up")
    if not up and volts > reach[1]:
        return None
    assumed = {"efficiency": "that it passes on 85% of the power it takes", "v_abs_max": f"the most its input survives ({reach[1] * 1.1:.4g} V)", "amps": "what it uses itself (2 mA)"}
    if rest:
        assumed["switched_on"] = "that it is on and nothing trims it, whatever its other pins get"
    props = {"volts": volts, "amps_max": amps, "efficiency": .85, "v_min": reach[0], "v_max": reach[1], "v_abs_max": round(reach[1] * 1.1, 2), "amps": .002}
    i, o, g = ins[0].name, outs[0].name, gnds[0].name
    model = [load(i, g), ("REG", i, o, g, "$volts", NEVER if up else 0.0, "$amps_max", {"iq": 0.0, "eff": "$efficiency"}), *_tie(ins), *_tie(outs), *_tie(gnds)]
    return Known(props, dict(UNITS), model, assumed, {p.name: "ground" for p in gnds} | {p.name: "bidirectional" for p in rest})


KINDS = {"Converter_DCDC_Isolated": [isolated], "Converter_ACDC": [mains], "Converter_DCDC": [dropin], "Regulator_Switching": [dropin, isolated]}
