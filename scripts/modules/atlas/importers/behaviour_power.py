"""Regulators, voltage references and charge pumps in KiCad's library that the plain fixed kind in behaviour.py leaves out."""
from __future__ import annotations

import re

from .behaviour import ENABLE, REGULATORS, Known, Part, _heat, _listed, _tie
from .behaviour_blocks import across, bare, current, like, load, span, spoken

UNITS = {"volts": "V", "volts_2": "V", "dropout": "V", "amps_max": "A", "v_in_max": "V", "iq": "A", "theta_ja": "\u00b0C/W", "v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}
IN, OUT, GROUND = r"V?IN|VI|I|VCC|VDD|VS|V\+|\+V?IN|PVIN|VINA|AVIN|VINSW|VIN[AD]|IN/VIN", r"V?OUTF?|VO|Q|VREF|OUT_?F|VO?UT|VOF", r"[APS]?GND.*|VSS|EP|EPAD|PAD|GNDPAD|PADGND|.*PAD|DAP|TAB"
FEEDBACK = r"ADJ|FB|VFB|V?SENSE/ADJ|VSENSE|VSNS|FEEDBACK|SET|VA|FB/VO(?:UT)?|SENSE/FB|FB/SENSE"
IDLE = (r"NC|LIMIT|BYP|BP|BYPASS|NR|NR/SS|SS|SS/TR|SS/TRK?|TR/SS|SS/TRK/TR|TRIM|TRIM/NR|TEMP(?:ER)?|FILTER|FILT|COMP\d?|PG|PGOOD|PWRGD|POK|~?ERROR|FLG|FLAG|~?FAULT|CC|CDELAY|SENSE|VOS?S|OUTS|OUT_?S|VOUTS|VO_?S|GNDS|MODE.*|SYNC.*|PS/SYNC|EN/SYNC"
        r"|RT|RT/CLK|RT/SYNC|FREQ|FSW|DEF|BOOT|BST|BS|CB|BOOST|VBST|CBOOT|VCC|BIAS|INTVCC|EXTVCC|VD|VBIAS|VREG5|V5V|RESET|LBI|LBO|SLEEP|PWM|AUTO|S/S|VC|ITH|ISET|ILIM|HYS|FBO|OVLO|VPRG[12]|SW2|TEST|RON|RCL|PLLLPF|NTC|LNM/LCM|CFF|INH|TON|TRIPS?|S-CONF|PSNS|OPT|CTRL")


# Ranges whose numbers only count the versions.
COUNTED = {"REF01": 10.0, "REF02": 5.0, "REF03": 2.5, "REF191": 2.048, "REF192": 2.5, "REF193": 3.0, "REF194": 4.5, "REF195": 5.0, "REF196": 3.3, "REF198": 4.096, "MAX6001": 1.25, "MAX6002": 2.5, "MAX6003": 3.0, "MAX6004": 4.096, "MAX6005": 5.0,
           "MAX6100": 1.8, "MAX6101": 1.25, "MAX6102": 2.5, "MAX6103": 3.0, "MAX6104": 4.096, "MAX6105": 5.0, "MAX6106": 2.048, "MAX6107": 4.5, "MAX872": 2.5, "MAX874": 4.096, "AD586": 5.0, "LM329": 6.9, "REF102": 10.0,
           **{f"ADR4{k}{n}": v for k in "234" for n, v in {0: 2.048, 1: 2.5, 3: 3.0, 4: 4.096, 5: 5.0}.items()}}


def _in_name(part: Part, v: float) -> bool:
    """Whether the part's name spells this voltage in one of the ways makers do: 3.3, 33, 3V3, 330, 05, J0 or A0 for 10."""
    name = part.name.upper()
    if known := next((x for k, x in COUNTED.items() if re.match(rf"{k}(?!\d)", name)), None):
        return known == v
    tenth, plain = f"{v:.1f}", f"{v:g}"
    ways = {plain, tenth, tenth.replace(".", ""), f"{v:.2f}".replace(".", ""), tenth.replace(".", "V"), f"{v:.2f}".replace(".", "V"), f"{v:.3f}".replace(".", "")[:3 if v > 1.1 else 4], f"{v:.3f}".replace(".", "")}
    if v in (2.048, 4.096):
        ways |= {"2.1", "21", "20"} if v < 3 else {"4", "4.1", "41", "40"}
    if v >= 10 and v == int(v):
        ways |= {f"J{int(v) - 10}", f"{chr(55 + int(v))}0"}
    if any(re.search(rf"(?<!\d){re.escape(w)}", name) for w in ways):
        return True
    after = {tenth.replace(".", ""), tenth, *([plain] if v >= 10 else []), *([f"0{plain}"] if v < 10 and v == int(v) else [])}
    return any(re.search(rf"\d[A-Z]*{re.escape(w)}(?!\d)", name) for w in after)


def volts_of(part: Part, text: str) -> float | None:
    """The output voltage: the one the description gives that the part's name gives too."""
    text = re.sub(r"[<\u2264\u00b1]\s*\d+(?:\.\d+)?\s*m?V|\d[\d.]*\s*V?\s*(?:-|to|\.\.+)\s*\d[\d.]*\s*V", "", text)
    named = {float(x) for x in re.findall(r"(?<![\d.])(\d+(?:\.\d*)?)\s*V(?:DC|out)?\b", text)}
    fits = {v for v in named if .3 < v <= 48 and _in_name(part, v)}
    if len(fits) == 1:
        return fits.pop()
    told = {float(x) for x in re.findall(r"(?:fixed(?: output)?(?: voltage)?|fixed positive|output(?: voltage)?)[ ,:]*(\d+(?:\.\d+)?)\s*V\b|(?<![\d.])(\d+(?:\.\d+)?)\s*V (?:fixed|output)", text, re.I) for x in x if x}
    return (fits & told).pop() if len(fits & told) == 1 else None


# What a feedback pin is held at, for ranges whose descriptions don't say. It is well known for each, but wasn't looked up here.
HELD = (
    ("LT1761|LT1762|LT1763|LT1962|LT3014|LT3080", 1.22), ("LT1963|LT1764|LT1965|TPS7A45|LP38512|LT1764A", 1.21), ("LT3010|LT3011", 1.275), ("LT3012|LT3013", 1.24), ("MIC29[1357]5[23]|MIC29[1357]0[23]|MIC29[357]1[23]", 1.24),
    ("SPX3819", 1.235), ("LDK130", 1.185), ("TLV758", .55), ("TLV767", .8), ("TPS769", 1.224), ("TPS7A70", .5), ("TPS7A41", 1.173), ("LP396[2-6]", 1.216), ("LP2980", 1.225), ("TPS793", 1.2246), ("TPS763", 1.192), ("TPS71", 1.178),
    ("TPS748|TPS744|TPS7A9[01]", .8), ("ADP7142|ADP7118|ADP7182", 1.2), ("MAX3890[89]|MAX38912", .6), ("MCP1727", .41), ("LTC3026", .4), ("ADP3336", 1.178), ("IFX27001", 1.25), ("MIC5205", 1.242), ("TPS77[78]", 1.1834), ("MIC5353", 1.25),
)


def linear(part: Part) -> Known | None:
    """Fixed regulators and references with pins to spare, adjustable ones with a feedback pin, and negative fixed ones."""
    text = spoken(part)
    if part.says(r"dual|triple|quad|tracking|termination|controller|preregulator|boost|sink|current limited|split|bias suppl|separate"):
        return None
    ins, outs, back = like(part, IN), like(part, OUT), like(part, FEEDBACK)
    gnds = [p for p in part.legs if p.type == "ground" or re.fullmatch(GROUND, bare(p.raw))] or like(part, "ADJ/GND")
    if part.says("adjust") and any(bare(p.raw) == "ADJ/GND" for p in gnds):
        return None
    rest = [p for p in part.legs if p not in (*ins, *outs, *back, *gnds)]
    fine = lambda p: ENABLE.fullmatch(p.raw) or re.fullmatch(rf"{IDLE}|.*(?:EN|SHDN|SHTD|STBY|SLEEP|ON/OFF|SHUTDOWN|ENABLE).*", bare(p.raw))
    if not ins or not outs or not gnds or not all(fine(p) for p in rest):
        return None
    reference = part.says(r"reference") and not part.says("regulator")
    negative = bool(part.says(r"negative") or re.search(r"(?<![\w.])-\d+(?:\.\d+)?\s*V\b", re.sub(r"\d\s*V?\s*-\s*\d", "", text)))
    volts, assumed = volts_of(part, text), {}
    held = _listed(HELD, part.name)
    adjustable = back and not volts and held and part.says("adj|variable|programmable")
    if not volts and not adjustable or adjustable and negative:
        return None
    amps = current(re.sub(r"\d[\d.]*\s*(?:u|\u00b5|\u03bc)A", "", text))
    if not amps:
        if not reference:
            return None
        amps = .01
        assumed["amps_max"] = "the most it gives (10 mA)"
    row = _listed(REGULATORS, part.name) or (None, None, None)
    low = part.says(r"low[- ]*drop|\bLDO\b|low input")
    if (drop := row[0]) is None:
        drop = 2.0 if reference and re.match(r"REF0[123]|REF102|AD58\d|ADR42\d|MAX6(?:225|241|250|325|341|350)", part.name) else .3 if reference else 1.3 if low and amps >= .8 else .5 if low else 2.0
        assumed["dropout"] = f"that its input must be {drop:g} V {'below' if negative else 'above'} its output"
    reach = span(text, r"@,? *(?:input|Vin)", r"(?:Vin|input)[ :]*@") or (None, None)
    one = re.search(r"max\.? input\s*(\d[\d.]*)\s*V|(\d[\d.]*)\s*V max\.? input|(\d[\d.]*)\s*V (?:input|Vin)|input up to (\d[\d.]*)\s*V", text, re.I)
    top = reach[1] or one and float(next(x for x in one.groups() if x)) or row[1]
    idle = row[2] if row[2] is not None else 1e-4 if reference or low else .005
    if any(re.fullmatch(r".*(?:EN|SHDN|SHTD|STBY|SLEEP|OFF|SHUTDOWN|ENABLE).*|SD|INH.*|CE|ON", bare(p.raw)) for p in rest):
        assumed["switched_on"] = "that it is always on, whatever its enable pin gets"
    props = {"volts": held if adjustable else volts, "dropout": drop, "amps_max": amps, "iq": idle}
    if adjustable:
        assumed["volts"] = f"the voltage it holds its {back[0].raw} pin at ({held:g} V)"
    model = [*_tie(ins), *_tie(outs), *_tie(gnds)]
    types = {p.name: "ground" for p in gnds}
    i, o, g = ins[0].name, outs[0].name, gnds[0].name
    if negative:
        top = top or max(30.0, volts + 5) if volts > 5 else top or 20.0
        assumed["v_abs_max"] = f"the most its input survives ({top:g} V)"
        props = {k: v for k, v in props.items() if k != "iq"} | {"v_min": 0.0, "v_max": top, "v_abs_max": top, "amps": idle}
        model = [load(g, i), *across(g, i, "*r", o, 1.0, .01, "r"), ("REG", "*r", g, o, "$volts", "$dropout", "$amps_max", {"iq": 0.0}), *model]
        types |= {p.name: "passive" for p in outs} | {p.name: "power_in" for p in ins}
        return Known(props, dict(UNITS), model, assumed, types)
    if top:
        props["v_in_max"] = top
    else:
        assumed["v_in_max"] = "that its input isn't too high for it, because the most it takes isn't known"
    if not reference:
        _heat(part, props, assumed)
    opts = {"v_in_max": "$v_in_max", "iq": "$iq", "theta": "$theta_ja"}
    model.insert(0, ("REGFB", i, o, back[0].name, g, "$volts", "$dropout", "$amps_max", opts) if adjustable else ("REG", i, o, g, "$volts", "$dropout", "$amps_max", opts))
    if adjustable:
        types[back[0].name] = "analog"
    return Known(props, dict(UNITS), model, assumed, types)


def shunt(volts: float, hot: str, cold: str, feel: str | None = None, k="z", least=0.0) -> list[tuple]:
    """Takes whatever current holds feel (or hot) at volts above cold, but can't bring hot nearer to cold than least. It is a regulator turned round: it feeds cold out of hot."""
    turned = [("CTRL", feel, cold, hot, f"*{k}f", 1.0, {"how": "VCVS"})] if feel else []
    return [("CTRL", hot, cold, f"*{k}h", hot, 1.0, {"how": "VCVS"}), *turned, ("REGFB", f"*{k}h", cold, f"*{k}f" if feel else cold, hot, -volts, 2 * least, "$amps_max", {"iq": 0.0})]


def zener_reference(part: Part) -> Known | None:
    """Two-pin precision references, and the TL431 kind that a third pin adjusts."""
    a, k, ref = like(part, "A|ANODE|-"), like(part, r"K|CATHODE|C|\+"), like(part, "REF")
    rest = [p for p in part.legs if p not in (*a, *k, *ref)]
    if not a or not k or not all(re.fullmatch("NC|TEST|FB|TRIM", bare(p.raw)) for p in rest):
        return None
    text = spoken(part)
    if ref:
        m = re.match(r"(?:TL|CJ|LM|KA|AZ|TS|NCP|AP|SC|ZTL|ATL|UA|MC|HA)[A-Z]*43[12]", part.name)
        if not m or rest or not part.says("shunt|regulator|reference"):
            return None
        volts, least = (1.24, .8) if re.match("TLV|ZTL|LMV|SC431L|NCP43", part.name) else (2.495, 1.6)
        amps = current(text) or (.02 if volts < 2 else .1)
        props = {"amps_max": amps}
        model = [*shunt(volts, k[0].name, a[0].name, ref[0].name, least=least + .2), *_tie(a), *_tie(k)]
        return Known(props, {"amps_max": "A"}, model, {"held": f"the voltage it holds its REF pin at ({volts:g} V)", "amps_max": f"the most current it takes ({amps:g} A)", "least": "that at least about 2 V stays across it" if volts > 2 else "that at least about 1 V stays across it"}, {ref[0].name: "analog"})
    if any(bare(p.raw) == "FB" for p in rest) and re.search("ADJ", part.name):
        return None
    volts = volts_of(part, text)
    if not volts:
        return None
    amps = current(re.sub(r"\d[\d.]*\s*(?:u|\u00b5|\u03bc)A", "", text)) or .02
    return Known({"amps_max": amps}, {"amps_max": "A"}, [*shunt(volts, k[0].name, a[0].name), *_tie(a), *_tie(k)], {"amps_max": f"the most current it takes ({amps * 1000:g} mA)", "least": "that it needs well under 0.1 mA to hold its voltage"},
                 {p.name: "passive" for p in rest})


def splitter(part: Part) -> Known | None:
    """TLE2426: half the supply, buffered."""
    vin, com, out = like(part, "IN"), like(part, "COMMON"), like(part, "OUT")
    if not re.match("TLE2426", part.name) or not (len(vin) == len(com) == len(out) == 1):
        return None
    vp, vm, o = vin[0].name, com[0].name, out[0].name
    return Known({"v_min": 4.0, "v_max": 40.0, "v_abs_max": 40.0, "amps": 1.7e-4}, {k: UNITS[k] for k in ("v_min", "v_max", "v_abs_max", "amps")},
                 [load(vp, vm), ("R", vp, "*half", 2e5), ("R", "*half", vm, 2e5), ("OPAMP", "*half", o, o, vp, vm)], {"amps": "what it uses itself (0.17 mA)"}, {vm: "ground"})


# Charge pumps that turn a supply over: ohms at their output, then least and most supply.
INVERTERS = (("ICL7660S?|MAX1044|LTC?7660|LTC1044", (55.0, 1.5, 10.0)), ("LTC660|MAX660", (6.5, 1.5, 5.5)), ("LT1054", (10.0, 3.5, 15.0)), ("TPS6040[0-3]", (15.0, 1.8, 5.5)), ("LM2776", (2.5, 2.7, 5.5)), ("TC7662A", (40.0, 3.0, 18.0)), ("TC7662B", (65.0, 1.5, 15.0)))


def inverter(part: Part) -> Known | None:
    row = _listed(INVERTERS, part.name)
    vin, out, gnd = like(part, r"V\+|V?IN|VDD"), like(part, r"-?V?OUT"), like(part, "GND")
    if not row or not (len(vin) == len(out) == len(gnd) == 1) or not like(part, r"C(?:AP|1|P|FLY)?\+"):
        return None
    ohms, lo, hi = row
    i, o, g = vin[0].name, out[0].name, gnd[0].name
    props = {"v_min": lo, "v_max": hi, "v_abs_max": round(hi * 1.1, 2), "amps": 2e-4}
    return Known(props, dict(UNITS), [load(i, g), *across(i, g, g, o, 1.0, ohms, "n")],
                 {"wired": "that it is wired as an inverter with its two capacitors, giving minus its supply", "output": f"that its output sags by {ohms:g} \u03a9 times its current", "v_max": f"that it works from {lo:g} to {hi:g} V", "amps": "what it uses itself (0.2 mA)"},
                 {o: "passive", g: "ground"} | {p.name: "passive" for p in part.legs if p.name not in (i, o, g)})


def doubler(part: Part) -> Known | None:
    """Charge pumps that hold a fixed voltage above their supply, taking twice what they give."""
    text = spoken(part)
    vin, out, gnd = like(part, "VIN"), like(part, "VOUT"), like(part, "[PS]?GND|EP|PAD")
    if not re.match("CAT3200-5|LTC3221.*-|RT9361|LM2775|TPS60151", part.name) or not vin or not out or not gnd:
        return None
    volts = next((float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*V\b", text) if float(x) in (5.0, 3.3)), None)
    amps, reach = current(text), span(text, "@ input") or (2.7, 5.5)
    if not volts or not amps:
        return None
    reach = (round(max(reach[0], volts / 2 * 1.05), 2), reach[1])
    i, o, g = vin[0].name, out[0].name, gnd[0].name
    return Known({"volts": volts, "amps_max": amps, "v_min": reach[0], "v_max": reach[1], "v_abs_max": round(reach[1] * 1.1, 2), "amps": 5e-4}, dict(UNITS),
                 [load(i, g), *across(i, g, "*r", g, 2.0, .5, "r"), ("REG", "*r", o, g, "$volts", 0.0, "$amps_max", {"iq": 0.0}), *_tie(gnd)],
                 {"wired": "that its flying capacitor is fitted, and it is on", "v_min": f"that it works from {reach[0]:g} to {reach[1]:g} V", "amps": "what it uses itself (0.5 mA)"}, {p.name: "ground" for p in gnd} | {p.name: "passive" for p in part.legs if re.match("C", bare(p.raw))})


# Switching step-down chips: what the feedback pin is held at, then the least and most input. The input is only used, and called assumed, where the description gives none.
BUCKS = (
    ("LM257[456]HV|LM259[4-9]HV", (1.23, 4.75, 60.0)), ("LM257[456]|LM259[4-9]|GL2576", (1.23, 4.75, 40.0)), ("LM267\\d", (1.21, 8.0, 40.0)), ("XL1509", (1.23, 4.5, 40.0)), ("APE1707", (1.23, 4.75, 24.0)), ("LM2267[68]", (1.285, 4.5, 42.0)),
    ("LMR140?20[36]|LMR14206|LMR16006|LV2862|LMR14203", (.765, 4.5, 40.0)), ("LMR336[1-6]0|LMR365[0-2]\\d", (1.0, 3.8, 36.0)), ("LMR140[2-5]0", (.75, 4.0, 40.0)), ("LM284[012]", (.765, 4.5, 42.0)), ("LM2734", (.8, 3.0, 20.0)), ("LM2736", (1.25, 3.0, 18.0)), ("LM500[67]", (2.5, 9.0, 75.0)),
    ("LM5017", (1.225, 7.5, 100.0)), ("LM5161", (2.0, 4.5, 100.0)), ("LM5164", (1.2, 6.0, 100.0)), ("LM5165", (1.223, 3.0, 65.0)), ("LMR10510", (.6, 3.0, 5.5)), ("TPS54[235]0D|TPS5[34]?[345][235]0D|TPS54[2-5]0", (1.221, 5.5, 36.0)),
    ("TPS5423[1-3]|TPS5433[1-6]|TPS54[2356][46][01]", (.8, 3.5, 28.0)), ("TPS54302|TPS54202", (.596, 4.5, 28.0)), ("TPS56[1-3]20[18]|TPS56[23]201", (.768, 4.5, 17.0)), ("TPS56[23]200", (.765, 4.5, 17.0)), ("TPS560200", (.8, 4.5, 17.0)),
    ("TPS566\\d+|TPS568215|TPS51396|TPS56528", (.6, 4.5, 17.0)), ("TPS6220\\d", (.5, 2.5, 6.0)), ("TPS6205\\d", (.5, 2.7, 10.0)), ("TPS621[3-7]\\d", (.8, 3.0, 17.0)), ("TPS62125", (.808, 3.0, 17.0)), ("TPS6282\\d", (.6, 2.4, 5.5)), ("TPS6293\\d", (.8, 3.8, 30.0)),
    ("TLV6256\\d|TLV6258\\d|TPS62A0\\d", (.6, 2.5, 5.5)), ("TLV6208[04]", (.45, 2.5, 6.0)), ("AP62[123][50]0", (.8, 4.2, 18.0)), ("AP61[23]0\\d", (.6, 2.3, 5.5)), ("AP63[23]0\\d", (.8, 3.8, 32.0)), ("AP3211", (.81, 4.5, 18.0)), ("AP3441|AP3402", (.6, 2.7, 5.5)),
    ("ADP230[23]", (.8, 3.0, 20.0)), ("ADP2108", (.5, 2.3, 5.5)), ("ADP2360", (.8, 4.5, 60.0)), ("MCP16301|MCP16311|MCP16312|MCP16331", (.8, 4.7, 30.0)), ("MAX503[35]", (1.221, 7.5, 76.0)), ("MAX15062|MAX17501|MAX1757[24]", (.9, 4.5, 60.0)),
    ("PAM230[1-6]", (.6, 2.5, 5.5)), ("LTC3406|LTC3407", (.6, 2.5, 5.5)), ("LTC3561|LTC1878", (.8, 2.65, 6.0)), ("LTC3630A?", (.8, 4.0, 65.0)), ("LTC363[89]|LTC7138", (.8, 4.0, 140.0)), ("LT8610AC", (.8, 3.0, 42.0)), ("LT8610", (.97, 3.4, 42.0)), ("LT3430", (1.22, 5.5, 60.0)),
    ("AOZ128\\d", (.8, 4.5, 26.0)), ("XL4015", (1.25, 8.0, 36.0)), ("L5973", (1.235, 4.4, 36.0)), ("L7980", (.6, 4.5, 28.0)), ("L7983", (.85, 3.5, 60.0)), ("L4962", (5.1, 9.0, 46.0)), ("ST1S10", (.8, 2.5, 18.0)), ("ST1S14", (1.22, 5.5, 48.0)), ("MIC2207", (1.0, 2.7, 5.5)),
    ("MIC4690", (1.23, 4.0, 30.0)), ("MIC217[78]", (1.245, 4.5, 16.5)), ("MIC23050", (.4, 2.7, 5.5)), ("SCT2650", (.8, 4.5, 60.0)), ("DIO6970", (.6, 4.5, 24.0)), ("HT7463", (.8, 4.5, 52.0)), ("TPS54061", (.8, 4.7, 60.0)), ("LM76002", (1.006, 3.5, 60.0)), ("SIC43\\d", (.6, 3.0, 24.0)),
    ("LMZ2\\d+|LMZ13608", (.8, 6.0, 36.0)), ("LMZM2360[01]", (1.0, 4.0, 36.0)), ("TPS821[3-5]0", (.8, 3.0, 17.0)), ("TPSM5360\\d", (1.0, 3.8, 36.0)), ("MUN12AD0[13]", (.6, 4.5, 16.0)), ("LTM8063", (.774, 3.2, 40.0)), ("1710[0-9]+", (.8, 6.0, 36.0)),
)
SWITCH = r"SW|LX|PH|PHASE|VSW|SWOUT|SW1"


def buck(part: Part) -> Known | None:
    """Step-down switchers, as the average of what they do: the switch pin sits at the voltage its coil needs, until the feedback pin is right."""
    text = spoken(part)
    row = _listed(BUCKS, part.name)
    if not row or part.says(r"boost|step-up|buck-boost|inverting|controller|dual|triple|quad|isolated|sepic|flyback|charge pump"):
        return None
    ins, back, gnds = like(part, IN + "|VCC"), like(part, FEEDBACK), [p for p in part.legs if p.type == "ground" or re.fullmatch(GROUND + "|RTN", bare(p.raw))]
    if len(ins) > 1 and any(bare(p.raw) != "VCC" for p in ins):
        ins = [p for p in ins if bare(p.raw) != "VCC"]
    sw = like(part, SWITCH)
    module = not sw
    out = like(part, r"OUT|VOUT|OUTPUT|VO")
    sw = sw or out
    if bare(ins[0].raw if ins else "") == "INPUT" or not ins:
        ins = like(part, "INPUT")
    sense = back or [p for p in out if p not in sw]
    rest = [p for p in part.legs if p not in (*ins, *back, *gnds, *sw, *out)]
    fine = lambda p: ENABLE.fullmatch(p.raw) or re.fullmatch(rf"{IDLE}|.*(?:EN|SHDN|RUN|ON/OFF|SHUTDOWN|INH|ULVO|UVLO|DIS|PG|SD).*|OSCILLATOR|FREQ_?COMP|SOFT_?START|VREF|SEL|RFREQ|STB", bare(p.raw))
    if not ins or not gnds or not sw or not sense or not all(fine(p) for p in rest):
        return None
    held, lo, hi = row
    fixed, assumed = volts_of(part, text), {"averaged": "that its coil, diode and capacitors are the ones its datasheet asks for. Only averages are worked out, not its switching or ripple", "switched_on": "that it is always on, whatever its enable pin gets"}
    if not fixed and not part.says(r"adj|variable"):       # a fixed one often has the same pins as its adjustable sister, and only its description tells
        said = re.search(r"fixed(?: output)?(?: voltage)?[ ,:]*(\d+(?:\.\d+)?)\s*V\b|(?<![\d.])(\d+(?:\.\d+)?)\s*V fixed|(?:^|A,? |, )(1\.2|1\.5|1\.8|2\.5|3\.3|5)\s*V (?:synchronous|step-down)", part.about, re.I)
        fixed = said and float(said[1] or said[2] or said[3])
        if not fixed and (part.says("fixed") or back and re.search("VO", bare(back[0].raw))):
            return None
    adjustable = part.says(r"adj|variable") or re.search("ADJ", part.name) or not fixed
    if adjustable and (not back or fixed and part.says("fixed")):
        return None
    if adjustable and (least := re.search(r"(\d+(?:\.\d+)?)\s*V?(?:-|to| to )\d+(?:\.\d+)?\s*V adjustable", text)) and float(least[1]) < held * .97:
        return None
    volts = held if adjustable else fixed
    amps = current(re.sub(r"\d[\d.]*\s*(?:u|\u00b5|\u03bc)A", "", text))
    if not amps:
        return None
    reach = span(text, r"@,? *(?:input|Vin)", r"(?:Vin|input|input voltage|input voltage range)[ :=]*@", r"Vin ?= ?@", r"@ In\b")
    if not reach:
        one = re.search(r"(?:Maximum VIN|Vin|Input up to) (\d+)V|(\d+)V (?:Vin|input)", text, re.I)
        reach = (lo, float(one[1] or one[2]) if one else hi)
        assumed["v_min"] = f"that it works from {reach[0]:g} to {reach[1]:g} V"
    if adjustable:
        assumed["volts"] = f"the voltage it holds its {back[0].raw} pin at ({held:g} V)"
    assumed |= {"efficiency": "that it passes on 85% of the power it takes", "dropout": "that its output can come within 0.5 V of its input", "v_abs_max": f"the most its input survives ({reach[1] * 1.1:.4g} V)", "amps": "what it uses itself (2 mA)"}
    props = {"volts": volts, "dropout": .5, "amps_max": amps, "efficiency": .85, "v_min": reach[0], "v_max": reach[1], "v_abs_max": round(reach[1] * 1.1, 2), "amps": .002}
    i, g = ins[0].name, gnds[0].name
    model = [load(i, g), ("REGFB", i, sw[0].name, sense[0].name, g, "$volts", "$dropout", "$amps_max", {"iq": 0.0, "eff": "$efficiency"}), *_tie(ins), *_tie(gnds), *_tie(sw)]
    if len(out) > 1 and out[0] not in sw:
        model += _tie(out)
    types = {p.name: "ground" for p in gnds} | {sense[0].name: "analog"} | ({} if module else {p.name: "passive" for p in sw})
    return Known(props, dict(UNITS), model, assumed, types)


KINDS = {"Regulator_Linear": [linear], "Reference_Voltage": [zener_reference, splitter, linear], "Regulator_SwitchedCapacitor": [inverter, doubler], "Converter_DCDC": [inverter, buck], "Regulator_Switching": [buck]}
