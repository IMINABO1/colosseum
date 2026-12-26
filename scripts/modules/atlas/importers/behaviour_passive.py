"""Passive parts: resistors, capacitors, coils, diodes and LEDs without a type, switches, relays, transformers, motors and connectors."""
from __future__ import annotations

import re

from .behaviour import Known, Leg, Part, _tie
from .behaviour_blocks import current, names

UNITS = {"ohms": "Ω", "watts": "W", "farads": "F", "volts_max": "V", "henries": "H", "dcr": "Ω", "amps_max": "A", "amps": "A", "volts": "V", "vf": "V", "i_ref": "A", "v_reverse_max": "V", "v_min": "V", "v_max": "V", "v_abs_max": "V", "amps_run": "A",
         "ohms_primary": "Ω", "ohms_secondary": "Ω", "celsius": "°C", "b_value": "K", "r_internal": "Ω", "v_gate": "V", "ohms_gate": "Ω", "hold": "A", "v_ce_max": "V", "v_ds_max": "V", "v_gs_max": "V", "v_gs_th": "V", "v_gs_on": "V",
         "r_on": "Ω", "theta_ja": "°C/W", "v_ge_th": "V", "v_ge_on": "V", "v_drop": "V", "idss": "A", "v_pinch": "V", "voc": "V", "vmp": "V", "isc": "A", "imp": "A"}
WORDS = {"ohms": "its resistance", "watts": "the heat it can take", "farads": "its capacitance", "volts_max": "the most volts it takes", "henries": "its inductance", "dcr": "the resistance of its wire", "amps_max": "the most current it takes",
         "volts": "its voltage", "vf": "the voltage it drops", "v_reverse_max": "the reverse voltage it takes", "position": "where its wiper stands", "amps": "the current it uses", "v_abs_max": "the most volts it survives", "ratio": "its turns ratio",
         "coupling": "how well its windings are coupled", "ohms_primary": "its primary's resistance", "ohms_secondary": "its secondary's resistance", "beta": "its current gain", "r_on": "its resistance when on", "hold": "the current that keeps it on",
         "v_min": "the least volts it works from", "v_max": "the most volts it is meant for", "amps_run": "the current it runs at", "b_value": "how fast its resistance falls with heat", "celsius": "its temperature", "r_internal": "its own resistance",
         "v_ce_max": "the most volts it takes", "v_ds_max": "the most volts it takes", "v_gs_max": "the most volts its gate takes", "v_gs_th": "the gate voltage it starts to turn on at", "v_gs_on": "the gate voltage it is fully on at",
         "theta_ja": "how well it sheds heat", "idss": "its current with the gate at the source", "v_pinch": "the gate voltage that cuts it off", "capacity_mah": "its capacity in mAh", "lux": "the light on it", "gamma": "how it follows light"}


def guess(props: dict, known=()) -> dict[str, str]:
    """Every value that isn't known, in words."""
    return {k: f"{WORDS.get(k, k.replace('_', ' '))} ({v:g}{' ' + UNITS[k] if k in UNITS else ''})" for k, v in props.items() if k not in known and isinstance(v, (int, float)) and not isinstance(v, bool)}


def own(kind: str, *pins: str, known: dict | None = None, **typical) -> Known:
    """Atlas's own general part with these pins, in the order Atlas has them. Its values are assumed, apart from the known ones."""
    from ..elec.library import DEVICES
    dev, known = DEVICES[kind], known or {}
    names_ = dict(zip((p.name for p in dev.pins), pins))
    props = {k: v for k, v in {**dev.props, **typical, **known}.items() if k not in ("part", "color")}
    model = [tuple(names_.get(x, x) if isinstance(x, str) else x for x in m) for m in dev.model]
    return Known(props, {**dev.units}, model, guess(props, known))


def merged(first: Known, *others: Known) -> Known:
    """Several alike in one package, which share their values."""
    return Known(first.props, first.units, sum((k.model for k in others), first.model), first.assumed, first.types)


def _by_number(part: Part) -> list[Leg]:
    return sorted(part.legs, key=lambda p: (len(p.num), p.num))


LED_VOLTS = {"red": 2.0, "green": 2.2, "blue": 3.2, "white": 3.0, "yellow": 2.1, "orange": 2.0, "infrared": 1.35}


def choke(a1: str, a2: str, b1: str, b2: str, henries=1e-3, ohms=.05) -> Known:
    """Two equal windings on one core, each from its first pin to its second."""
    k = own("TRANSFORMER", a1, a2, b1, b2, ratio=1.0, henries=henries, coupling=.99, ohms_primary=ohms, ohms_secondary=ohms)
    return k


def device(part: Part) -> Known | None:
    """KiCad's Device library: parts without a type, whose values the person puts in."""
    n, legs = part.name, _by_number(part)
    pins = names(legs)
    two = len(pins) == 2
    ordered = lambda *raw: [p.name for r in raw for p in legs if p.raw == r]
    if re.match(r"R_Pack\d+", n):
        found = {p.raw: p.name for p in legs}
        k = own("R", "1", "2")
        return Known(k.props, k.units, [("R", found[f"R{i}.1"], found[f"R{i}.2"], "$ohms", {"p_max": "$watts"}) for i in range(1, len(found) // 2 + 1)], k.assumed)
    if re.match(r"[RC]_Network\d+", n) and "Split" not in n:
        common, kind = next(p.name for p in legs if p.raw == "common"), n[0]
        return merged(*(own(kind, common, p.name) for p in legs if p.raw != "common"))
    if re.match(r"R_Network_Dividers", n):
        first, last = (p.name for p in legs if p.raw in ("COM1", "COM2"))
        return merged(*(own("R", p.name, x) for p in legs if not p.raw.startswith("COM") for x in (first, last)))
    if re.match(r"R_Potentiometer(?!_Dual)|R_Trim$|R_Variable", n):
        if two:
            k = own("R", *pins)
            return k
        return own("POT", *ordered("1", "3", "2"))
    if n.startswith("R_Potentiometer_Dual"):
        a, b, c, d, e, f = ordered("1", "3", "2", "4", "6", "5")
        return merged(own("POT", a, b, c), own("POT", d, e, f))
    if n.startswith("VoltageDivider"):
        mid = 1 if n.endswith("CenterPin1") else 3 if n.endswith("CenterPin3") else 2
        middle, ends = pins[mid - 1], [p for p in pins if p != pins[mid - 1]]
        return merged(own("R", ends[0], middle), own("R", middle, ends[1]))
    if n.startswith("R_Shunt"):
        k = own("R", pins[1], pins[2], ohms=.01, watts=1.0)
        return Known(k.props, k.units, [*k.model, ("R", pins[0], pins[1], 1e-4), ("R", pins[3], pins[2], 1e-4)], k.assumed) if len(pins) == 4 else None
    if n == "R_Photo":
        return own("LDR", *pins)
    if n.startswith(("Thermistor_PTC", "Thermistor_NTC_4", "Thermistor_NTC_3", "Thermistor_PTC_4")):
        return None
    if two and n.startswith("Thermistor"):
        return own("THERMISTOR", *pins)
    if two and re.match(r"R(_|$)|Heater$", n):
        return own("R", *pins, **({"ohms": 10.0, "watts": 50.0} if n == "Heater" else {}))
    if two and re.match(r"C(_|$)", n):
        return own("CP" if "Polarized" in n else "C", *pins)
    if "Series_2C" in n:
        return merged(own("CP", pins[0], pins[1]), own("CP", pins[1], pins[2]))
    if n == "C_Trim_Differential":
        return merged(own("C", pins[0], pins[1]), own("C", pins[2], pins[1]))
    if two and re.match(r"L(_|$)", n):
        return own("L", *pins)
    if n == "L_Pack04":
        return merged(*(own("L", pins[i], pins[7 - i]) for i in range(4)))
    if two and n.startswith("FerriteBead"):
        return own("L", *pins, henries=1e-6, dcr=.1)
    if re.match(r"L_(?:Iron_|Ferrite_)?Coupled", n) or n in ("Filter_EMI_CommonMode", "Filter_EMI_LL"):
        return choke(*pins) if n.startswith("Filter") else choke(*ordered("1", "2", "3", "4"))
    if m := re.match(r"Filter_EMI_L+(_|$)", n):
        half = len(pins) // 2
        return merged(*(own("L", *ordered(str(2 * i + 1), str(2 * i + 2))) for i in range(half))) if "_" not in n[11:] else None
    if two and re.match("Fuse|Polyfuse", n):
        k = own("FUSE", *pins)
        return Known(k.props, k.units, k.model, k.assumed, {p.name: "passive" for p in legs})
    if n.startswith("CircuitBreaker"):
        poles = len(pins) // 2
        return merged(*(own("FUSE", pins[2 * i], pins[2 * i + 1], amps=10.0, ohms=.005) for i in range(poles)))
    if n.startswith("NetTie"):
        return Known({}, {}, _tie(legs) if len(legs) == 2 or "4" not in n else _tie(legs), {})
    if n in ("Lamp",):
        return own("LAMP", *pins)
    if n.startswith(("Battery", "Solar_Cell")):
        plus, minus = ordered("+", "-")
        return own("BATTERY", plus, minus, **({"volts": 1.5, "r_internal": .3, "amps_max": 1.0} if n == "Battery_Cell" else {})) if n.startswith("B") else None
    if n in ("Buzzer", "Speaker", "Earphone"):
        return own("BUZZER", *ordered("+", "-")) if n == "Buzzer" else own("SPEAKER", *pins, **({"ohms": 32.0, "watts": .05} if n == "Earphone" else {}))
    if n.startswith(("Ammeter_DC", "Galvanometer", "Ammeter_AC")):
        return own("R", *pins, ohms=.05, watts=5.0)
    if n.startswith(("Voltmeter", "Oscilloscope")):
        return own("R", *pins, ohms=1e6 if n[0] == "O" else 1e7, watts=1.0)
    if n.startswith("Varistor"):
        return own("VARISTOR", *pins)
    if two and re.match(r"Crystal", n) or re.match(r"Crystal_GND", n):
        ends, case = [p for p in legs if p.raw in ("1", "2", "3", "4")], [p for p in legs if p.raw == "G"]
        if m := re.search(r"_GND(\d+)", n):
            case = case or [p for p in legs if p.num in m[1]]
            ends = [p for p in legs if p not in case]
        a, b = names(ends)
        return Known({"henries": .0198, "farads": 5e-15, "ohms": 30.0}, {"henries": "H", "farads": "F", "ohms": "Ω"}, [("R", a, "*x", "$ohms"), ("OPEN", "*x", b), *_tie(case)],
                     {"henries": "that it is a 16 MHz crystal (0.0198 H, 5 fF and 30 Ω in a row)", "holder": "that the few pF between its plates don't matter, so it resonates only in series"})
    if n.startswith(("D_TVS", "SparkGap", "GDT")):
        return tvs_like(part, legs)
    if n.startswith("DIAC"):
        return own("DIAC", *pins)
    if n.startswith(("LED", "D_Photo")):
        return leds(part) if n.startswith("LED") else None
    if n.startswith("D_Bridge"):
        plus, minus = ordered("+", "-")
        ac = [p.name for p in legs if p.raw not in ("+", "-")]
        return merged(*(own("D", a, k) for x in ac for a, k in ((x, plus), (minus, x))))
    if n.startswith("D_Zener") or re.fullmatch(r"D(_Schottky)?(_Small)?(_Filled)?(_45deg)?(_Filled)?|D(_Schottky)?_(Dual_.+|[AK]{3})", n):
        return diodes(part, legs)
    if n.startswith("Q_"):
        return bare_transistor(part)
    return None


def tvs_like(part: Part, legs: list[Leg]) -> Known | None:
    """A clamp that works both ways. Spark gaps and gas tubes fall to a low voltage once they strike, which a clamp doesn't show."""
    if not part.name.startswith("D_TVS"):
        return None
    common = [p.name for p in legs if p.raw == "common"]
    ends = [p.name for p in legs if p.raw != "common"]
    pairs = [(e, common[0]) for e in ends] if common else [tuple(ends)]
    props = {"volts": 6.0, "i_ref": 1e-3, "amps_max": 10.0}
    return Known(props, {"volts": "V", "i_ref": "A", "amps_max": "A"}, sum((clamp(a, b, f"t{i}") for i, (a, b) in enumerate(pairs)), []), {"volts": "the voltage it starts to conduct at (6 V)", "amps_max": "the most current it takes (10 A)"})


def clamp(a: str, b: str, k: str, volts="$volts", most="$amps_max") -> list[tuple]:
    """Two Zeners back to back, so it holds the voltage either way."""
    return [("ZENER", f"*{k}", a, volts, "$i_ref", {"i_max": most}), ("ZENER", f"*{k}", b, volts, "$i_ref", {"i_max": most})]


def diodes(part: Part, legs: list[Leg]) -> Known | None:
    a, k, mid = ([p for p in legs if p.raw == x] for x in ("A", "K", "common"))
    n = part.name
    if mid:
        pairs = [(a[0], mid[0]), (mid[0], k[0])]
    elif "Series" in n:
        return None         # these name their middle pin A or K, which says the wrong thing about one of the two
    elif not a or not k:
        return None
    else:
        pairs = [(x, y) for x in a for y in k]
        if "Dual" not in n:
            pairs = [(a[0], k[0])]
    kind = "ZENER" if "Zener" in n else "D"
    low = {"vf": .5, "amps_max": 1.0, "v_reverse_max": 40.0} if "Schottky" in n else {}
    found = merged(*(own(kind, x.name, y.name, **low) for x, y in pairs))
    if "Dual" not in n:
        found.model += [*_tie(a), *_tie(k)]
    return found


def bare_transistor(part: Part) -> Known | None:
    n = part.name[2:]
    if re.search("BRT|UJT|Photo|Depletion|Mirror", n):
        return None
    rows = {"NMOS": ("NMOS", "GDS"), "PMOS": ("PMOS", "GSD"), "NPN": ("NPN", "BCE"), "PNP": ("PNP", "BEC"), "NIGBT": ("IGBT", "GCE"), "NJFET": ("NJFET", "GDS"), "PJFET": ("PJFET", "GDS"), "SCR": ("SCR", "AKG")}
    kind = n.split("_")[0]
    if kind == "Triac":
        found = {p.raw: p.name for p in part.legs}
        return own("TRIAC", found["A2"], found["A1"], found["G"])
    if kind not in rows:
        return None
    by = {}
    for p in part.legs:
        by.setdefault(p.raw, []).append(p)
    atlas, order = rows[kind]
    k = own(atlas, *(by[x][0].name for x in order), **({"beta": 1000.0} if "Darlington" in n else {}))
    for same in by.values():
        k.model += _tie(same)
    return k


# ---- LEDs and displays

COLOURS = {"R": "red", "G": "green", "B": "blue", "W": "white", "Y": "yellow"}


def _shade(text: str) -> tuple[str, float] | None:
    """The one colour a description names, and what such an LED drops."""
    text = text.lower()
    found = {c for c in LED_VOLTS if re.search(rf"\b{c}\b", text)} | ({"infrared"} if re.search(r"infra ?red|\bir\b|\bir-|(?:8[5-9]|9[0-5])0 ?nm", text) else set())
    if re.search("yellow.?green", text):
        found = {"green"}
        return "green", 2.1
    if len(found) != 1:
        return None
    c = found.pop()
    return c, LED_VOLTS[c]


def light(a: str, k: str, vf="$vf") -> tuple:
    return "D", a, k, vf, "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max", "light": .001}


def leds(part: Part) -> Known | None:
    """LEDs without a chip: single, two or three in a package, and bars."""
    legs, about = part.legs, part.about
    if part.says("integrated|controller"):
        return None
    signal = {p.raw.upper(): p.name for p in legs}
    pad = [p for p in legs if p.raw == "PAD"]
    props = {"i_ref": .02, "amps_max": .03, "v_reverse_max": 5.0}
    limits = {"amps_max": "the most current it takes (30 mA)", "v_reverse_max": "the reverse voltage it takes (5 V)"}
    volts = {"i_ref": "A", "amps_max": "A", "v_reverse_max": "V"}
    letters = {}
    for x in "RGB":
        a = signal.get(f"{x}A") or signal.get(f"A{x}") or signal.get("A") or signal.get(f"A_{x}")
        k = signal.get(f"{x}K") or signal.get(f"K{x}") or signal.get("K") or (signal.get(x) if "A" in signal else None)
        if a and k and (a, k) != (signal.get("A"), signal.get("K")):
            letters[x] = (a, k)
    if len(letters) == 3 and len(legs) - len(pad) in (4, 6):
        three = {f"vf_{COLOURS[x]}": LED_VOLTS[COLOURS[x]] for x in letters}
        return Known({**three, **props}, {**{k: "V" for k in three}, **volts}, [light(a, k, f"$vf_{COLOURS[x]}") for x, (a, k) in letters.items()],
                     {**{k: f"the voltage its {k[3:]} LED drops ({v:g} V)" for k, v in three.items()}, **limits})
    shade = _shade(about)
    if m := re.search(r"XHP(\d+)\D+(\d+)\s*V", part.name + " " + about):
        shade, props = ("white", float(m[2])), {"i_ref": 1.4 if m[2] == "6" else .7 if m[2] == "12" else 2.8, "amps_max": 3.0 if m[2] == "6" else 1.5 if m[2] == "12" else 6.0, "v_reverse_max": 5.0}
        limits = {"amps_max": f"the most current it takes ({props['amps_max']:g} A)", "v_reverse_max": limits["v_reverse_max"]}
    named = shade or ("", 2.1)
    a, k = [p for p in legs if re.fullmatch(r"A\d?", p.raw)], [p for p in legs if re.fullmatch(r"K\d?", p.raw)]
    if {p.raw for p in legs} == {"KA", "AK"}:
        pairs = [(signal["KA"], signal["AK"]), (signal["AK"], signal["KA"])]
    elif len(a) + len(k) + len(pad) != len(legs) or not a or not k:
        return None
    elif len(a) == len(k) == 1:
        pairs = [(a[0].name, k[0].name)]
    elif 1 in (len(a), len(k)):
        pairs = [(x.name, y.name) for x in a for y in k]
    elif len(a) == len(k):
        end = len(a) + len(k) + 1
        pairs = [(x.name, y.name) for x in a for y in k if (x.raw[1:] == y.raw[1:] if x.raw[1:] else int(x.num) + int(y.num) == end)]
        if len(pairs) != len(a):
            return None
    else:
        return None
    vf, name = named[1], named[0]
    words = f"the voltage it drops ({vf:g} V{f', usual for {name}' if name else ''})"
    return Known({"vf": vf, **props}, {"vf": "V", **volts}, [light(x, y) for x, y in pairs], {"vf": words, **limits})


def digits(part: Part) -> Known | None:
    """Numeric LED displays: an LED for each segment, to its digit's common pin."""
    if part.says("LCD|RGB|intelligent|driver") or not part.says("segment|bar"):
        return None
    common = part.says(r"common (anode|cathode|A\b|K\b)") or part.says(r"\b(CA|CC)\b")
    if not common:
        return None
    anode = common[1].lower() in ("anode", "a", "ca")
    of = r"(?:C\.?A\.?|CA)" if anode else r"(?:C\.?[CK]\.?|CC)"
    commons, segments = {}, []
    for p in part.legs:
        raw = p.raw.strip()
        if raw == "CAL":
            continue
        if m := re.fullmatch(rf"(?:DIG(\d)_)?{of}(?:_?(?:DIG|D)?(\d))?|{of}_(AB|CD)", raw):
            commons.setdefault(m[1] or m[2] or m[3] or "", []).append(p)
        elif m := re.fullmatch(r"(?:DIG(\d)_)?(\d?[A-GMPa-g]\d?|D\.?P\.?|DPX|DP\d)", raw):
            segments.append((m[1], p))
        else:
            return None
    if not commons or not segments:
        return None
    pairs = []
    for digit, p in segments:
        whose = [digit] if digit else [c for c in commons if c not in ("AB", "CD") or p.raw in c]
        if not whose or any(w not in commons for w in whose):
            return None
        pairs += [(p.name, commons[w][0].name) for w in whose]
    name, vf = _shade(re.sub("high efficiency|hyper", "", part.about)) or ("", 2.1)
    return Known({"vf": vf, "i_ref": .01, "amps_max": .025, "v_reverse_max": 5.0}, {"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"},
                 [light(b, a) if anode else light(a, b) for a, b in pairs] + sum((_tie(c) for c in commons.values()), []),
                 {"vf": f"the voltage each segment drops ({vf:g} V{f', usual for {name}' if name else ''})", "amps_max": "the most current for each segment (25 mA)", "v_reverse_max": "the reverse voltage it takes (5 V)"},
                 {p.name: "passive" for p in part.legs})


# ---- switches, jumpers and relays

def _poles(part: Part) -> list[list[Leg]]:
    units = part.units()
    return [legs for unit, legs in sorted(units.items()) if unit] or [part.legs]


def switch(part: Part) -> Known | None:
    n = part.name
    legs = [p for p in part.legs if not re.fullmatch("MP|SH|MountPin", p.num) and p.raw not in ("MP", "MountPin", "SH")]
    if part.says("LCD") or n == "SW_Wuerth_450301014042" or "SPDT_XKB" in n:
        return None
    lamp, lit = [p.name for p in legs if p.raw == "L"], {p.raw: p.name for p in legs if p.raw in ("A", "K", "KR", "KG") and re.search("LED|MEC_5[EG]|GW12", n) and n != "SW_MEC_5G"}
    legs = [p for p in legs if p.name not in (*lamp, *lit.values())]
    closed = bool(re.search("Open(?!er)|Opener|_NC$", n)) or bool(part.says("push-to-open|normally closed|default-closed"))
    left, right = ([p for p in legs if p.side == s] for s in ("left", "right"))
    props: dict = {}
    model, assumed = [], {}
    throw = lambda a, b, prop, **opt: model.append(("SW", a.name, b.name, f"${prop}", *([opt] if opt else [])))
    if n.startswith("SW_Coded"):
        common = next(p for p in legs if p.raw in ("C", "CM"))
        for p in legs:
            if p is not common:
                props[f"closed_{p.raw}"] = "Complementary" in part.about
                throw(common, p, f"closed_{p.raw}")
        assumed["set_to"] = "that it stands at position 0. Set each of its closed_ values for another"
    elif n.startswith("SW_DIP"):
        half = len(legs) // 2
        order = {int(p.num): p for p in legs}
        for i in range(1, half + 1):
            props[f"closed_{i}"] = False
            throw(order[i], order[2 * half + 1 - i], f"closed_{i}")
        assumed["set_to"] = "that all its switches are open"
    elif re.search(r"Rotary|SP\dT|DP3T|SPDT_MSM", n):
        commons = [p for p in legs if p.side == "left"]
        throws = [p for p in legs if p.side == "right"]
        throws.sort(key=lambda p: (len(p.num), p.num))
        each = len(throws) // len(commons) if commons else 0
        if not each or each * len(commons) != len(throws):
            return None
        commons.sort(key=lambda p: (len(p.num), p.num))
        middle = "MSM" in n
        for i in range(each):
            props[f"at_{i + 1}"] = i == 0 and not middle
            for c, common in enumerate(commons):
                throw(common, throws[c * each + i], f"at_{i + 1}")
        assumed["set_to"] = "that it stands in the middle, off" if middle else "that it stands at its first position. Set at_1, at_2 and so on for another"
    elif re.search("DT|CAS-120", n):
        props["thrown"] = False
        for pole in ([[p for p in legs if p.num in "123"], [p for p in legs if p.num in "456"]] if n == "SW_Slide_DPDT" else _poles(Part(n, part.about, legs))):
            b = [p for p in pole if p.raw == "B"] or [p for p in pole if p.side == "left"]
            a, c = (sorted((p for p in pole if p not in b), key=lambda p: p.raw + p.num) + [None, None])[:2]
            if len(b) != 1 or not a or not c:
                return None
            model += [("SW", b[0].name, a.name, "$thrown", {"inverted": True}), ("SW", b[0].name, c.name, "$thrown")]
        assumed["thrown"] = "that it joins its common pin to " + model[0][2] + ". Set thrown for the other side"
    else:
        props["closed"] = closed
        if n == "SW_MEC_5G":
            pairs = [([p for p in legs if p.raw == "A"], [p for p in legs if p.raw == "B"])]
        else:
            contacts = sorted((p for p in legs if p.raw not in ("B", "SHIELD") or not part.says("shield")), key=lambda p: (len(p.num), p.num))
            if len(contacts) % 2:
                return None
            pairs = [([contacts[i]], [contacts[i + 1]]) for i in range(0, len(contacts), 2)]
        for a, b in pairs:
            throw(a[0], b[0], "closed")
            model += [*_tie(a), *_tie(b)]
        assumed["closed"] = f"that nobody presses or sets it, so it is {'closed' if closed else 'open'}"
    units = {}
    if lamp:
        props["ohms"], units["ohms"] = 100.0, "Ω"
        model.append(("R", *lamp, "$ohms"))
        assumed["ohms"] = "its lamp's resistance (100 Ω)"
    if lit:
        props |= {"vf": 2.1, "i_ref": .02, "amps_max": .03, "v_reverse_max": 5.0}
        units |= {"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"}
        assumed["vf"] = "the voltage its LED drops (2.1 V)"
        assumed["amps_max"] = "the most its LED takes (30 mA)"
        model += [light(lit["A"], lit[k]) for k in ("K", "KR", "KG") if k in lit]
    return Known(props, units, model, assumed)


def jumper(part: Part) -> Known | None:
    by = {p.raw: p.name for p in part.legs}
    if set(by) == {"A", "B"}:
        bridged = "Bridged" in part.name
        return Known({"closed": bridged}, {}, [("SW", by["A"], by["B"], "$closed")], {})
    middle = next((p.name for p in part.legs if p.num == "2"), None)
    ends = {p.num: p.name for p in part.legs if p.num in ("1", "3")}
    if not middle or len(ends) != 2:
        return None
    m = re.search(r"Bridged(\d+)", part.name)
    joined = m[1] if m else ""
    return Known({"closed_12": "12" in joined, "closed_23": "23" in joined}, {}, [("SW", ends["1"], middle, "$closed_12"), ("SW", middle, ends["3"], "$closed_23")], {})


# Relays whose pins only have numbers: coil, then common, normally closed and normally open of each pole. KiCad draws them in the same order as the ones with standard names.
RELAYS = (("IM\\d\\d", "1 8 3 2 4 6 7 5"), ("E[CE]2-|G6S-2", "1 12 4 3 5 9 10 8"), ("AZ850-|FRT5|G6H-2", "1 10 3 2 4 8 9 7"), ("G5V-2", "1 16 4 6 8 13 11 9"), ("G5LE-1|SANYOU_SRD", "2 5 1 4 3"), ("G6E$", "1 6 7 10 12"))


def relay(part: Part) -> Known | None:
    """One coil and up to four poles. The coil has one pull-in voltage; relays that stay where they were put aren't covered."""
    n = part.name
    if part.says(r"latching|bistable|dual coil|double.coil|twin make") and not part.says("non-latching") or re.search(r"Latching|xxD$|-12xD|-75D", n):
        return None
    legs = {p.num: p.name for p in part.legs}
    poles: list[tuple] = []
    if row := next((r.split() for pattern, r in RELAYS if re.match(pattern, n)), None):
        coil = [legs.get(x) for x in row[:2]]
        poles = [tuple(legs.get(x) for x in row[i:i + 3]) for i in range(2, len(row), 3)]
        used = set(row)
    elif m := re.match(r"(?:MS|SIL)xx-1([AB])xx-7", n):
        coil, used = [legs.get("3"), legs.get("5")], set("3517")
        poles = [(legs["1"], legs["7"], None) if m[1] == "B" else (legs["1"], None, legs["7"])]
    elif re.match(r"DIPxx-1Axx-1[123]x$", n):
        coil, used = [legs.get("2"), legs.get("6")], {"2", "6", "8", "14", "1", "7", "13"}
        poles = [(legs["14"], None, legs["8"])]
    else:
        coil, used = [legs.get("A1"), legs.get("A2")], {"A1", "A2", "PE", "SH"}
        for tens in "1234":
            commons = [x for x in legs if re.fullmatch(rf"{tens}[13][AB]?", x)]
            if not commons:
                continue
            poles.append((legs[commons[0]], legs.get(f"{tens}2"), legs.get(f"{tens}4")))
            used |= {*commons, f"{tens}2", f"{tens}4"}
    if not all(coil) or not poles or any(not com or not (nc or no) for com, nc, no in poles) or set(legs) - used and any(p.raw != "NC" for p in part.legs if p.num not in used):
        return None
    text = part.about
    found = {float(x) for x in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*V(?:DC)? (?:coil|DC)", text)} or {float(x) for x in re.findall(r"(\d+(?:\.\d+)?)Vdc\b", text)} or {float(x) for x in re.findall(r"^E[CE]2-(\d+)", n)}
    volts = found.pop() if len(found) == 1 else 12.0
    watts = .15 if part.says("signal|reed|DIP-like|miniature dual|microminiature|IM relay") else .4
    amps = current(re.sub(r"(\d+)A/(\d+)A", r"\2A", text)) or (.5 if part.says("reed") else 2.0 if watts < .2 else 5.0)
    given = {"amps_max": amps} if current(text) else {}
    props = {"volts": volts, "ohms": round(volts ** 2 / watts, 1), "henries": .1, "amps_max": amps}
    model = [("RELAY", *coil, com, no or f"*no{i}", nc or f"*nc{i}", "$volts", "$ohms" if i == 0 else 1e8, {"i_max": "$amps_max"}) for i, (com, nc, no) in enumerate(poles)]
    known = {**given, **({"volts": volts} if len(found) == 0 and volts != 12.0 or re.search(rf"\b{volts:g}\s*V", text) else {})}
    assumed = {"ohms": f"its coil's resistance ({props['ohms']:g} Ω)", "henries": "its coil's inductance (0.1 H)"}
    if "volts" not in known:
        assumed["volts"] = f"its coil's voltage ({volts:g} V)"
    if "amps_max" not in known:
        assumed["amps_max"] = f"the most its contacts carry ({amps:g} A)"
    return Known(props, {"volts": "V", "ohms": "Ω", "henries": "H", "amps_max": "A"}, [*model, *sum((_tie([p for p in part.legs if re.fullmatch(rf"{t}[13][AB]", p.num)]) for t in "12"), []),
                 *([("R", legs["1"], legs["14"], 1e-4), ("R", legs["7"], legs["8"], 1e-4)] if n.startswith("DIPxx") and "1" in legs and "7" in legs else [])], assumed)


# ---- transformers, chokes and filters

def _amount(text: str, unit: str) -> float | None:
    m = re.search(rf"(\d+(?:[.,]\d+)?)\s*([pnu\u00b5\u03bcmk]?)\s*{unit}\b", text)
    return round(float(m[1].replace(",", ".")) * {"p": 1e-12, "n": 1e-9, "u": 1e-6, "\u00b5": 1e-6, "\u03bc": 1e-6, "m": 1e-3, "k": 1e3, "": 1.0}[m[2]], 15) if m else None


def chokes(part: Part) -> Known | None:
    """Common mode chokes, whose two windings go from one side to the other."""
    n = part.name
    if not part.says("common.mode choke"):
        return None
    pins = names(_by_number(part))
    if len(pins) != 4:
        return None
    across = {"1423": (0, 3, 1, 2), "1324": (0, 2, 1, 3), "1342": (0, 2, 3, 1)}
    order = next((v for k, v in across.items() if n.endswith(k)), (0, 3, 1, 2) if "PulseElectronics" in n else (0, 1, 3, 2) if re.match("0603USB|Choke_Wurth|.*_1243", n) else (0, 1, 2, 3))
    henries, ohms, amps = _amount(part.about, "H"), _amount(part.about, "[oO]hms?"), current(part.about)
    k = choke(*(pins[i] for i in order), henries=henries or 1e-3, ohms=ohms or .05)
    for name, given in (("henries", henries), ("ohms_primary", ohms), ("ohms_secondary", ohms)):
        if given:
            k.assumed.pop(name, None)
    k.assumed.pop("ratio", None)
    return k


MAINS = 230.0, 12.0


def windings(p1: str, p2: str, *seconds: tuple[str, str], ratio: float, known=(), henries: float, primary: float, secondary: float) -> Known:
    """One primary and any number of equal secondaries: a two-winding transformer for each, side by side."""
    n = len(seconds)
    k = own("TRANSFORMER", "P1", "P2", "S1", "S2", known={"ratio": ratio} if "ratio" in known else {}, ratio=ratio, henries=henries * n, ohms_primary=primary * n, ohms_secondary=secondary)
    model = [("XFMR", p1, p2, a, b, "$ratio", "$henries", "$coupling", "$ohms_primary", "$ohms_secondary") for a, b in seconds]
    if n > 1:
        k.assumed["henries"] = f"its primary's inductance ({henries:g} H, shown as {n} times as much for each secondary)"
    return Known(k.props, k.units, model, k.assumed)


def transformer(part: Part) -> Known | None:
    """Windings drawn on the left as primary and on the right as secondary. KiCad doesn't say which ends agree, so the upper pins are taken as such."""
    n, text = part.name, part.about
    if part.says("transmission line|balun|DC blocking|current|flyback|auxiliary|microphone|unbalanced to unbalanced") or re.match(r"TR60|TRANSF[^1]|Triad|Wuerth_75|Wurth", n):
        return None
    left, right = ([p.name for p in part.legs if p.side == s] for s in ("left", "right"))
    if m := re.match(r"TEZ(\d+(?:\.\d+)?)-D-([12])", n):
        va, both = float(m[1]), int(m[2])
        if len(left) != 2 or len(right) != 2 * both:
            return None
        k = windings(*left, *((right[2 * i], right[2 * i + 1]) for i in range(both)), ratio=round(MAINS[0] / MAINS[1], 2), henries=float(f"{MAINS[0] ** 2 / (314 * va * .5):.3g}"),
                     primary=float(f"{.1 * MAINS[0] ** 2 / va:.3g}"), secondary=float(f"{.1 * MAINS[1] ** 2 * both / va:.3g}"))
        k.assumed["ratio"] = f"that it turns {MAINS[0]:g} V into {MAINS[1]:g} V{' twice' if both > 1 else ''} ({k.props['ratio']:g} to 1)"
        return k
    if part.says(r"\bLAN\b|ethernet"):
        return lan(part)
    m = re.search(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)(?::(\d+(?:\.\d+)?))?\b", text)
    ends = {"ends": "that the pins drawn at the top are the ends that agree"}
    if part.says("gate drive transformer") and m and len(left) == 2 and len(right) in (2, 4) and (len(right) == 4) == bool(m[3]) and m[2] == (m[3] or m[2]):
        k = windings(*left, *((right[i], right[i + 1]) for i in range(0, len(right), 2)), ratio=float(m[1]) / float(m[2]), known=("ratio",), henries=1e-3, primary=.5, secondary=.5)
        return Known(k.props, k.units, k.model, {**k.assumed, **ends})
    if part.says("RF transformer") and m and re.match("ADT", n):
        low = re.search(r"(\d+(?:\.\d+)?)-\d+(?:\.\d+)?MHz", text)
        turns = round((float(m[1]) / float(m[2])) ** .5, 5)
        henries = float(f"{50 / (6.28 * float(low[1]) * 1e6):.3g}")
        words = {"turns": f"that the {m[0]} in its description is the ratio of impedances, so its turns are 1 to {1 / turns:.3g}", **ends}
        if len(left) == 2 and len(right) == 2:
            k = windings(*left, tuple(right), ratio=turns, known=("ratio",), henries=henries, primary=.5, secondary=.5)
        elif len(left) == 2 and len(right) == 3:
            k = own("TRANSFORMER_CT", *left, *right, known={"ratio": turns}, henries=henries, coupling=.99, ohms_primary=.5, ohms_secondary=.5)
        else:
            return None
        return Known(k.props, k.units, k.model, {**k.assumed, **words})
    if n in ("TRANSF1", "TR1-SO8", "ED8_4", "ZMPT101K") and len(left) == len(right) == 2:
        k = windings(*left, tuple(right), ratio=1.0, known=("ratio",) if m else (), henries=1.0 if n != "TR1-SO8" else 1e-3, primary=1.0 if n[:2] == "TR" else 60.0, secondary=1.0 if n[:2] == "TR" else 60.0)
        return Known(k.props, k.units, k.model, {**k.assumed, **ends})
    return None


def lan(part: Part) -> Known | None:
    """Ethernet transformers: 1 to 1 for each pair, with a tap in the middle of both sides."""
    by = {p.raw: p.name for p in part.legs}
    if set(by) < {"TD+", "TX+", "RD+", "RX+", "C_TD", "C_TX", "C_RD", "C_RX"}:
        return None
    model = []
    for a, b in (("TD", "TX"), ("RD", "RX")):
        pins = [by.get(x) for x in (f"{a}+", f"C_{a}", f"{a}-", f"{b}+", f"C_{b}", f"{b}-")]
        if not all(pins):
            return None
        p1, c1, p2, s1, c2, s2 = pins
        model += [("XFMR", p1, c1, s1, c2, "$ratio", "$henries", "$coupling", "$ohms_primary", "$ohms_secondary"), ("XFMR", c1, p2, c2, s2, "$ratio", "$henries", "$coupling", "$ohms_primary", "$ohms_secondary")]
    k = own("TRANSFORMER", "a", "b", "c", "d", ratio=1.0, henries=9e-5, ohms_primary=.45, ohms_secondary=.45)
    return Known(k.props, k.units, model, k.assumed)


def general_transformer(part: Part) -> Known | None:
    by = {p.raw: p.name for p in part.legs}
    if part.name == "Transformer_1P_1S":
        return own("TRANSFORMER", by["AA"], by["AB"], by["SA"], by["SB"])
    if part.name == "Transformer_1P_1S_SO8":
        return own("TRANSFORMER", by["AA"], by["AB"], by["SA"], by["SB"])
    return None


def motor(part: Part) -> Known | None:
    by = {p.raw: p for p in part.legs}
    if part.name.startswith("Motor_DC"):
        return own("MOTOR", by["+"].name, by["-"].name)
    if part.name.startswith("Fan") and "+" in by:
        k = own("BUZZER", by["+"].name, by["-"].name, v_min=6.0, v_max=13.2, v_abs_max=15.0, amps=.15)
        extra = {"only_power": "that only what it draws counts: its speed pins do nothing here"} if len(by) > 2 else {}
        return Known(k.props, k.units, k.model, {**k.assumed, "v_max": "that it is a 12 V fan (6 to 13.2 V)", **extra}, {by["PWM"].name: "passive"} if "PWM" in by else {})
    if part.name.startswith("Motor_Servo"):
        k = own("BUZZER", by["+"].name, by["-"].name, v_min=4.8, v_max=6.0, v_abs_max=7.2, amps=.2)
        return Known(k.props, k.units, k.model, {**k.assumed, "only_power": "that only what it draws counts: it doesn't turn here"})
    if part.name == "Stepper_Motor_bipolar":
        one, two = ([p.name for p in part.legs if p.side == s] for s in ("right", "left"))
        k = merged(own("SPEAKER", *one, ohms=5.0, henries=5e-3, watts=5.0), own("SPEAKER", *two))
        return Known(k.props, k.units, k.model, {**k.assumed, "still": "that it stands still, so only the resistance and inductance of its two coils count"})
    return None


# ---- what only joins wires

def connector(part: Part) -> Known | None:
    """Pins that lead out of the circuit. Sockets with a switch have it closed, as with nothing plugged in."""
    if part.says("magjack|magnetic|transformer|LED|electronic") or part.name in ("SW_", "CoaxialSwitch_Testpoint"):
        return None
    amps = current(part.about) or (3.0 if re.search("Barrel|Screw|Generic", part.name) else 1.0)
    props, assumed = {"amps_max": amps}, {} if current(part.about) else {"amps_max": f"the most current for each pin ({amps:g} A)"}
    return Known(props, {"amps_max": "A"}, [], assumed, {p.name: "passive" for p in part.legs if p.type == "power_in"})


KINDS = {"Device": [device, general_transformer], "LED": [leds], "Display_Character": [digits], "Switch": [switch], "Jumper": [jumper], "Relay": [relay], "Filter": [chokes], "Transformer": [transformer], "Motor": [motor],
         **{lib: [connector] for lib in ("Connector", "Connector_Audio", "Connector_Generic", "Connector_Generic_Shielded", "Connector_Generic_MountingPin", "Mechanical")}}
