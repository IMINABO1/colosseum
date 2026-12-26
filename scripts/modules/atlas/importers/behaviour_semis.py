"""Diodes, clamps, transistors and parts with an LED inside, beyond the plain ones."""
from __future__ import annotations

import re
from collections import defaultdict

from .behaviour import FETS, NUM, Known, Leg, Part, _heat, _tie, bjt
from .behaviour_blocks import bare, current, load, number, supply
from .behaviour_passive import bare_transistor, clamp, own

# ---- diodes


def _volts(part: Part) -> float | None:
    m = re.search(rf"\b(?:VRRM|Vr)\s*=?\s*{NUM}\s*V", part.about, re.I) or re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*V\b", part.about)
    return number(m and m[1])


# SOT-23 pairs whose pins KiCad only numbers: 1 and 2 are the ends and 3 is what they share.
SHARED = (("BAS40-04|BAT160S", "series"), ("BAS40-05|BAT54C|BAT160C|BAS70-05", "cathode"), ("BAS40-06|BAT54A|BAT160A|BAS70-06", "anode"))


def _pairs(part: Part) -> list[tuple[Leg, Leg]] | None:
    """(anode, cathode) of each diode in the package."""
    legs = part.legs
    if all(not p.raw for p in legs):
        how = next((h for pattern, h in SHARED if re.match(f"(?:{pattern})", part.name)), None)
        how = how or ("series" if re.match("BAS40-04", part.name) else None)
        ends = sorted(legs, key=lambda p: p.num)
        if not how or len(ends) != 3:
            return None
        one, two, mid = ends
        return {"series": [(one, mid), (mid, two)], "cathode": [(one, mid), (two, mid)], "anode": [(mid, one), (mid, two)]}[how]
    kinds = {p.name: bare(p.raw) for p in legs}
    a, k = [p for p in legs if re.fullmatch(r"A\d?", kinds[p.name])], [p for p in legs if re.fullmatch(r"K\d?", kinds[p.name])]
    mid = [p for p in legs if kinds[p.name] == "COM"]
    if mid and len(a) == len(k) == 1:
        return [(a[0], mid[0]), (mid[0], k[0])]
    if len(a) + len(k) != len(legs) or not a or not k:
        return None
    if part.says(r"\bCom K\b|common cathode") and len(k) == 1 or part.says(r"\bCom A\b|common anode") and len(a) == 1 or 1 in (len(a), len(k)) and len(a) + len(k) == 3 and part.says("dual|double|SiC"):
        return [(x, y) for x in a for y in k]
    units = part.units()
    if 0 not in units and all({kinds[p.name][0] for p in u} == {"A", "K"} for u in units.values()):
        return [(x, y) for u in units.values() for x in u if x in a for y in u if y in k]
    if part.says(r"2 pair com a") and len(a) == 2 and len(k) == 4:
        out, waiting = [], []
        for _, u in sorted(units.items()):
            waiting += [p for p in u if p in k]
            if top := [p for p in u if p in a]:
                out += [(top[0], y) for y in waiting]
                waiting = []
        return out if len(out) == 4 else None
    return None


def diodes(part: Part) -> Known | None:
    """Pairs and arrays, power packages with several legs for one diode, and Zeners sold by a family name."""
    if part.says(r"\bTVS\b|suppress|ESD|tuner|asymmetric|independent.*tuner"):
        return None
    a, k = ([p for p in part.legs if re.fullmatch(rf"{x}", p.raw)] for x in "AK")
    alone = len(a) + len(k) == len(part.legs) and a and k and len(part.units()) == 1 and not part.says("dual|double|quad|array|pair|2x|separate")
    if part.says("zener"):
        watts = number((re.search(rf"{NUM}\s*mW\b", part.about) or [None, None])[1])
        if not watts or not a or not k or len(a) + len(k) != len(part.legs) or 1 not in (len(a), len(k)):
            return None
        volts = 5.1
        props = {"volts": volts, "i_ref": .005, "amps_max": float(f"{watts / 1000 / volts:.3g}")}
        return Known(props, {"volts": "V", "i_ref": "A", "amps_max": "A"}, [("ZENER", x.name, y.name, "$volts", "$i_ref", {"i_max": "$amps_max"}) for x in a for y in k],
                     {"volts": f"its voltage ({volts:g} V), because its name stands for a whole range", "amps_max": f"the most current it takes ({props['amps_max']:g} A, for {volts:g} V)"})
    pairs = [(a[0], k[0])] if alone else _pairs(part)
    if not pairs:
        return None
    volts, amps, assumed = _volts(part), current(part.about), {}
    schottky, sic = part.says("schottky"), part.says(r"\bSiC\b")
    if not volts:
        volts = 30.0 if schottky else 75.0
        assumed["v_reverse_max"] = f"the reverse voltage it takes ({volts:g} V)"
    if not amps:
        amps = .2
        assumed["amps_max"] = "the most current it takes (0.2 A)"
    if re.match(r"C[345]D\d+D$", part.name):
        amps /= 2       # Wolfspeed gives the two legs together
    small = amps < .5
    given = re.search(r"(\d?\.\d+)\s*Vf\b", part.about)
    vf, at = (float(given[1]), amps) if given else (1.5, amps) if sic else ((.4, .01) if small else (.5, amps)) if schottky else (.72, .005) if small else (1.0, amps)
    if not given:
        assumed["vf"] = f"the voltage it drops ({vf:g} V at {at:g} A)"
    props = {"vf": vf, "i_ref": at, "amps_max": amps, "v_reverse_max": volts}
    return Known(props, {"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"}, [*(("D", x.name, y.name, "$vf", "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max"}) for x, y in pairs), *(_tie(a) + _tie(k) if alone else [])],
                 assumed)


def surge(part: Part) -> Known | None:
    """Clamps against surges. A one-way one is a Zener with its cathode at pin 1; a two-way one is two of them back to back."""
    if not part.says(r"\bTVS\b|suppress|ESD protection") or part.says("array|asymmetric"):
        return None
    a, k = ([p for p in part.legs if re.fullmatch(x, p.raw)] for x in ("A", "K"))
    ends = sorted(part.legs, key=lambda p: p.num)
    both = bool(part.says("bidirectional")) or bool(re.search(r"ESD9B", part.name))
    if len(ends) != 2 or not both and not part.says("unidirectional") and not (a and k):
        return None
    text, assumed = part.about.replace("\u00b1", ""), {}
    broke = re.search(r"VBR\s*=\s*(\d+(?:\.\d+)?)(?:\s*\.\.\.\s*(\d+(?:\.\d+)?))?\s*V", text)
    stand = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*V(?:rwm|r|RM)?\b(?!.*VBR)", re.sub(r"VRM\s*=\s*", "", text))
    if broke:
        volts = (float(broke[1]) + float(broke[2] or broke[1])) / 2
    elif m := re.match(r"(?:SM6T|SM15T|P6KE|1\.5KE)(\d+)(V\d)?", part.name):
        volts = float(m[1] + (m[2] or "").replace("V", "."))
        assumed["volts"] = f"that the number in its name is the voltage it starts to conduct at ({volts:g} V)"
    elif stand and float(stand[1]) >= 1:
        volts = round(float(stand[1]) * (1.17 if part.says(r"\bTVS\b|suppress") else 1.25) if float(stand[1]) >= 5 else max(float(stand[1]) * 1.4, 5.6 if float(stand[1]) >= 3 else 0), 2)
        assumed["volts"] = f"the voltage it starts to conduct at ({volts:g} V, for {float(stand[1]):g} V that it stands)"
    elif re.search("xx", part.name):
        volts = 15.0
        assumed["volts"] = "the voltage it starts to conduct at (15 V), because its name stands for a whole range"
    else:
        return None
    steady = 1.0 if re.search("SMA|SMF|SM6T|SMB|SD\\d", part.name) else 5.0 if part.says(r"\b\d{4}W") else .2
    props = {"volts": volts, "i_ref": .001, "amps_max": float(f"{steady / volts:.3g}")}
    assumed["amps_max"] = f"the most current it takes for long ({props['amps_max']:g} A); a surge may be far larger"
    if both:
        model = clamp(ends[0].name, ends[1].name, "t")
    else:
        lo, hi = (a[0], k[0]) if a and k else (ends[1], ends[0])
        model = [("ZENER", lo.name, hi.name, "$volts", "$i_ref", {"i_max": "$amps_max"})]
        if not a:
            assumed["way"] = f"that {hi.name} is the end with the band"
    return Known(props, {"volts": "V", "i_ref": "A", "amps_max": "A"}, model, assumed)


def laser(part: Part) -> Known | None:
    a, k = part.named("A"), part.named("C")
    drop = {"Green": (6.0, .1), "Blue": (5.5, .1)}.get((re.match(r"(?:\d+mW, )?(\w+) Laser", part.about) or [None, None])[1])
    if not drop or len(a) != 1 or len(k) != 1:
        return None
    return Known({"vf": drop[0], "i_ref": drop[1], "amps_max": .15, "v_reverse_max": 2.0}, {"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"},
                 [("D", a[0].name, k[0].name, "$vf", "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max", "light": .02})],
                 {"vf": f"the voltage it drops ({drop[0]:g} V at {drop[1]:g} A)", "amps_max": "the most current it takes (0.15 A)", "v_reverse_max": "the reverse voltage it takes (2 V)"})


def bridges(part: Part) -> Known | None:
    """Three-phase bridges, and ones that KiCad gives a peak voltage for."""
    plus, minus = part.named("+"), part.named("-")
    ac = [p for p in part.legs if p.raw not in ("+", "-")]
    rms, peak = part.amount(rf"{NUM}\s*V\s*Vrms\b"), part.amount(rf"\bVrrm\s*=\s*{NUM}\s*V")
    amps = part.amount(rf"{NUM}\s*(m?)A\s*If\b", rf"\bIdav\s*=\s*{NUM}\s*(m?)A\b")
    if len(plus) != 1 or len(minus) != 1 or len(ac) not in (2, 3) or not (rms or peak) or not amps:
        return None
    props = {"vf": 1.0, "i_ref": amps, "amps_max": amps, "v_reverse_max": round(peak or rms / .7, 1)}
    model = [("D", x, y, "$vf", "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max"}) for p in ac for x, y in ((p.name, plus[0].name), (minus[0].name, p.name))]
    return Known(props, {"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"}, model, {"vf": f"the voltage each of its diodes drops (1 V at {amps:g} A)"})


# ---- transistors

ROLES = {"G": "G", "D": "D", "S": "S", "DS": "S", "SS": "S", "PS": "S", "KS": "S", "B": "B", "C": "C", "E": "E"}


def _sets(part: Part, letters: str) -> dict[str, dict[str, list[Leg]]] | None:
    """Each transistor's legs by letter. They are told apart by a number or N and P in the pin names, or by the piece of the symbol they are in."""
    out: dict = defaultdict(lambda: defaultdict(list))
    each = set()
    for p in part.legs:
        for one in bare(p.raw).split("/"):
            m = re.fullmatch(r"([A-Z]{1,2}?)([NP]?)(\d?)", one)
            if not m or ROLES.get(m[1]) not in set(letters):
                return None
            which = m[2] or m[3] or ""
            each.add(which)
            out[which][ROLES[m[1]]].append(p)
    if each == {""}:
        units = {p.unit for p in part.legs} - {0}
        if len(units) > 1:
            out = defaultdict(lambda: defaultdict(list))
            for p in part.legs:
                for u in ([p.unit] if p.unit else units):
                    out[str(u)][ROLES[bare(p.raw)]].append(p)
    elif "" in each:
        common = out.pop("")
        for one in out.values():
            for role, legs in common.items():
                one[role] += legs
    return {k: dict(v) for k, v in out.items()} if all(set(v) == set(letters) for v in out.values()) else None


FET_OPTIONS = {"i_max": "$amps_max", "v_ds": "$v_ds_max", "v_gs": "$v_gs_max", "theta": "$theta_ja"}


def fets(part: Part) -> Known | None:
    """MOSFETs whose resistance KiCad doesn't give, two in a package, half bridges, and gallium nitride."""
    if part.name.startswith("Q_"):
        return general(part)
    if part.says(r"JFET|depletion|load switch|dual.gate|protected|\bN-Channel FET\b") or re.match("BSP129|2N3819", part.name):
        return None
    n, p = bool(part.says(r"\bN-?\s?(?:Ch|MOS|/P)|GaN transistor")), bool(part.says(r"\bP-?\s?(?:Ch|MOS|/N)|N/P-ch"))
    sets = _sets(part, "GDS")
    if not sets or not (n or p):
        if re.match("SQJ409|Si7141|Si7617", part.name):
            p = True
        elif re.match("Si7336|Si7450", part.name):
            n = True
        if not sets or not (n or p):
            return None
    if n and p and not set(sets) <= {"N", "P"}:
        return None
    text = re.sub(r"\s*/\s*-?\d+\s*V", "V", part.about)
    amps = part.amount(rf"{NUM}\s*(m?)A?(?:/[+-]?[\d.]+A)?\s*Id\b", rf"^{NUM}\s*(m?)A\b", rf"{NUM}\s*(m?)A\b")
    volts = number((re.search(rf"{NUM}\s*V?\s*Vdss?\b|{NUM}\s*V\b", re.sub(r"/\s*[+-]?\d+\s*V", " V", text)) or [None, None])[1] or (re.search(rf"{NUM}\s*V\b", text) or [None, None])[1])
    if not amps or not volts:
        return None
    ohms = part.amount(rf"{NUM}\s*(m?)(?:Ohms?|Ω)(?![a-z])", rf"\bR(?:on\w*|ds\w*)\s*{NUM}\s*(m?)R\b")
    gan, sic, assumed = part.says(r"\bGaN\b|PowerGaN"), part.says(r"\bSiC\b|silicon carbide"), {}
    hit = next((FETS[k] for k in sorted(FETS, key=len, reverse=True) if part.name.upper().startswith(k)), None)
    if hit:
        props = dict(zip(("v_gs_th", "v_gs_on", "r_on", "v_gs_max"), hit))
    else:
        if not ohms:
            ohms = float(f"{.0085 * volts ** .92 / amps ** .98 * (2.25 if p and not n else 1):.2g}")
            assumed["r_on"] = f"its resistance when on ({ohms:g} Ω), guessed from its volts and amps. For parts that give it, such a guess is mostly within 2.5 times"
        th, on, top = (1.5, 5.0, 7.0) if gan else (3.0, 15.0, 20.0) if sic else (1.5, 4.5, 12.0) if volts <= 30 or part.says("logic.level") else (3.0, 10.0, 20.0)
        props = {"v_gs_th": th, "v_gs_on": on, "r_on": ohms, "v_gs_max": top}
        assumed["v_gs_on"] = f"that its gate starts to turn it on at {th:g} V and does so fully at {on:g} V"
        assumed["v_gs_max"] = f"that its gate survives {top:g} V"
    if gan:
        assumed["reverse"] = "that current runs backwards through it as through a diode, though it really drops about 2 V"
    props |= {"amps_max": amps, "v_ds_max": volts}
    _heat(part, props, assumed)
    model = []
    for which, t in sorted(sets.items()):
        kind = "PMOS" if which == "P" or p and not n else "NMOS"
        model += [(kind, t["G"][0].name, t["D"][0].name, t["S"][0].name, "$v_gs_th", "$v_gs_on", "$r_on", dict(FET_OPTIONS)), *sum((_tie(x) for x in t.values()), [])]
    if n and p:
        assumed["pair"] = "that its two transistors are alike but for their kind"
    return Known(props, {"theta_ja": "°C/W", "v_gs_th": "V", "v_gs_on": "V", "r_on": "Ω", "amps_max": "A", "v_ds_max": "V", "v_gs_max": "V"}, model, assumed)


def general(part: Part) -> Known | None:
    """KiCad's transistors without a type."""
    n = part.name[2:]
    if not n.startswith("Dual"):
        names_ = re.sub("Darlington_|_AvalancheRated", "", n)
        k = bare_transistor(Part("Q_" + ("NPN_Darlington" if n.startswith("NPN_D") else "PNP_Darlington" if n.startswith("PNP_D") else names_), part.about, [Leg(p.name, ROLES.get(re.sub(r"\d", "", p.raw), p.raw), p.num, p.type, p.unit, p.side) for p in part.legs])) \
            if "ACAB" not in n else None
        return k or digital(part)
    if "BRT" in n or part.says("mirror"):
        return digital(part)
    kinds = re.findall(r"NMOS|PMOS|NPN|PNP", n)
    letters = "GDS" if "MOS" in kinds[0] else "BCE"
    sets = _sets(part, letters)
    if not sets or len(sets) != 2:
        return None
    kinds = kinds if len(kinds) == 2 else kinds * 2
    first = own(kinds[0], "G", "S", "D") if kinds[0] == "PMOS" else own(kinds[0], *(("G", "D", "S") if letters == "GDS" else ("B", "C", "E") if kinds[0] == "NPN" else ("B", "E", "C")))
    options = first.model[0][-1]
    model = []
    for kind, (_, t) in zip(kinds, sorted(sets.items())):
        order = "GDS" if letters == "GDS" else "BCE"
        values = ("$v_gs_th", "$v_gs_on", "$r_on") if letters == "GDS" else ("$beta",)
        model += [(kind, *(t[x][0].name for x in order), *values, dict(options)), *sum((_tie(x) for x in t.values()), [])]
    return Known(first.props, first.units, model, first.assumed)


def bipolars(part: Part) -> Known | None:
    """Pairs of unlike transistors, and ones whose description leaves out the kind or an Ic."""
    n = part.name
    if n.startswith("Q_"):
        return general(part)
    text = re.sub(rf"{NUM}Vceo?\b", r"\1V Vce", part.about)
    if re.match(r"BCV[24]9", n):
        text = re.sub(r"(\d+)mA\b", r"\1mA Ic", text)
    if m := re.match(r"BD(\d+)$", n):
        kind = "NPN" if int(m[1]) % 2 else "PNP"
        if part.says("PNP") and kind == "NPN" or part.says("NPN") and kind == "PNP":
            return None
        volts = {"909": 80, "910": 80, "911": 100, "912": 100}.get(m[1])
        text = re.sub(r"Vce, (\d+)A,", r"Vce, \1A Ic,", text)
        text = re.sub(r"(?:BD910, )?15A,", f"15A Ic, {volts}V Vce,", text) if volts else text
        found = bjt(Part(n, text if part.says(kind) else f"{text} {kind}", part.legs))
        if found and volts:
            found.assumed["v_ce_max"] = f"the most volts it takes ({volts} V, from its type number)"
        return found
    if text != part.about:
        return bjt(Part(n, text, part.legs))
    if not part.says("NPN/PNP"):
        return None
    sets = _sets(part, "BCE")
    amps, volts = part.amount(rf"{NUM}\s*(m?)A\s*Ic\b"), part.amount(rf"{NUM}\s*V\s*Vceo?\b")
    if not sets or set(sets) != {"1", "2"} or not amps or not volts:
        return None
    props, assumed = {"beta": 100.0, "amps_max": amps, "v_ce_max": volts}, {"beta": "its current gain (100)", "order": "that the first of its two transistors is the NPN one, in the order of its description"}
    _heat(part, props, assumed)
    model = [(kind, *(sets[i][x][0].name for x in "BCE"), "$beta", {"i_max": "$amps_max", "v_ce": "$v_ce_max", "theta": "$theta_ja"}) for i, kind in (("1", "NPN"), ("2", "PNP"))]
    return Known(props, {"amps_max": "A", "v_ce_max": "V", "theta_ja": "°C/W"}, model, assumed)


def _ohms(text: str) -> float | None:
    if m := re.fullmatch(r"(\d+)[kK](\d*)", text):
        return float(f"{m[1]}.{m[2] or 0}") * 1000
    return None


def digital(part: Part) -> Known | None:
    """Transistors with resistors inside: one in series with the base, and mostly one from base to emitter."""
    if part.says("complementary|mirror"):
        return None
    kinds = re.findall("NPN|PNP", part.name if part.name.startswith("Q_") else part.about)
    sets, m = _sets(part, "BCE"), re.search(r"(\d+[kK]\d*)\s*/\s*(\d+[kK]\d*|NONE)", part.about)
    r1, r2 = (_ohms(m[1]), _ohms(m[2])) if m else (_amount(part, 1), _amount(part, 2))
    assumed = {}
    if part.name.startswith("Q_") and "BRT" in part.name:
        r1, r2 = 1e4, None if "No_R2" in part.name else 1e4
        assumed["r1"] = "the resistors inside it (10 kΩ)"
    if not sets or not kinds or r1 is None or not (r1 or r2) or not part.says("digital|bias resistor") and "BRT" not in part.name or len(set(kinds)) > 1 and len(kinds) != len(sets):
        return None
    kinds = kinds if len(kinds) == len(sets) else [kinds[0]] * len(sets)
    amps = current(part.about) or (.5 if re.match("DT[BD]", part.name) else .1)
    props = {**({"r1": r1} if r1 else {}), **({"r2": r2} if r2 else {}), "beta": 150.0, "amps_max": amps, "v_ce_max": 50.0}
    model = []
    for i, (kind, (_, t)) in enumerate(zip(kinds, sorted(sets.items()))):
        b, c, e = (t[x][0].name for x in "BCE")
        x = f"*b{i}" if r1 else b
        model += [*([("R", b, x, "$r1")] if r1 else []), *([("R", x, e, "$r2")] if r2 else []), (kind, x, c, e, "$beta", {"i_max": "$amps_max", "v_ce": "$v_ce_max"})]
    assumed["beta"] = "its current gain (150)"
    if not current(part.about):
        assumed["amps_max"] = f"the most current it takes ({amps:g} A)"
    if not part.says("Vce"):
        assumed["v_ce_max"] = "the most volts it takes (50 V)"
    return Known(props, {"r1": "Ω", "r2": "Ω", "amps_max": "A", "v_ce_max": "V"}, model, assumed)


def _amount(part: Part, n: int) -> float | None:
    m = re.search(rf"\bR{n}\s*=\s*(\d+(?:\.\d+)?)\s*(k?)\s*ohms?", part.about, re.I)
    return float(m[1]) * (1000 if m[2] else 1) if m else None


def jfet(part: Part) -> Known | None:
    """N-channel JFETs. The current with the gate at the source comes from the description, the rest is typical."""
    if not part.says(r"N-Channel (?:JFET|FET)\b") or part.says("dual") or re.match("JFE", part.name):
        return None
    sets = _sets(part, "GDS")
    if not sets or len(sets) != 1:
        return None
    t = next(iter(sets.values()))
    idss, volts, span = part.amount(rf"{NUM}\s*(m?)A Idss", rf"{NUM}\s*(m?)A min", rf"{NUM}\s*(m?)A Id\b"), part.amount(rf"{NUM}\s*V\b(?!gs\(off)"), re.search(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)V Vgs\(off\)", part.about)
    if not idss or not volts:
        return None
    assumed = {"idss": f"its current with the gate at the source ({idss:g} A)"}
    if part.says(r"\d\s*m?A Id\b"):
        idss = {"A": .004, "B": .01, "C": .018}.get(part.name[-1], .01)
        assumed["idss"] = f"its current with the gate at the source ({idss:g} A)"
    pinch = round((float(span[1]) * float(span[2])) ** .5, 2) if span else {"A": 1.5, "B": 2.5, "C": 4.5}.get(part.name[-1], 3.0)
    assumed["v_pinch"] = f"the gate voltage that cuts it off ({pinch:g} V)"
    return Known({"idss": idss, "v_pinch": pinch, "v_ds_max": volts}, {"idss": "A", "v_pinch": "V", "v_ds_max": "V"}, [("NJFET", *(t[x][0].name for x in "GDS"), "$idss", "$v_pinch", {"v_ds": "$v_ds_max"})], assumed)


def igbt(part: Part) -> Known | None:
    sets, amps, volts = _sets(part, "GCE"), current(part.about), part.amount(rf"{NUM}\s*V\b")
    if not sets or len(sets) != 1 or not amps or not volts or not part.says("IGBT"):
        return None
    t = next(iter(sets.values()))
    return own("IGBT", *(t[x][0].name for x in "GCE"), known={"amps_max": amps, "v_ce_max": volts}, r_on=round(1 / amps, 4))


def triac(part: Part) -> Known | None:
    """Thyristors without a type, and ones whose tab has a pin of its own."""
    from .behaviour import thyristor
    if part.name.startswith("Generic_Triac"):
        by = {p.raw: p.name for p in part.legs}
        return own("TRIAC", by["A2"], by["A1"], by["G"])
    legs, seen, extra = [], {}, []
    for p in part.legs:
        raw = "A2" if p.raw == "A4" and part.says("triac") else p.raw
        if raw in seen:
            extra.append((seen[raw], p))
        else:
            seen[raw] = p
            legs.append(Leg(p.name, raw, p.num, p.type, p.unit, p.side))
    known = thyristor(Part(part.name, re.sub(r"\s(Voff|VDRM)", r" \1", part.about), legs)) if extra else None
    if known:
        known.model += [("R", a.name, b.name, 1e-4) for a, b in extra]
    return known


def darlingtons(part: Part) -> Known | None:
    """The ULN2003 kind: each input pulls its output down, and a diode leads each output to the COM pin."""
    ohms = next((o for pattern, o in ((r"(?:UL[NQ]2003|MC1413|SN75468|ULN2803)", 2700.0), (r"(?:UL[NQ]2004|MC1416|SN75469|ULN2804)", 10500.0), (r"ULN2805", 1050.0)) if re.match(pattern, part.name)), None)
    com, gnd = part.named("COM"), [p for p in part.legs if p.type == "ground" or p.raw == "GND"]
    by = {p.raw: p.name for p in part.legs}
    if not ohms or len(com) != 1 or len(gnd) != 1:
        return None
    model = []
    for i in range(1, 9):
        if f"I{i}" in by:
            a, o, g = by[f"I{i}"], by[f"O{i}"], gnd[0].name
            model += [("R", a, f"*i{i}", "$r_in"), ("D", f"*i{i}", f"*b{i}", .7, .001), ("NPN", f"*b{i}", f"*c{i}", g, "$beta"), ("D", o, f"*c{i}", .75, .1, {"i_max": "$amps_max", "v_rev": 1000.0}),
                      ("D", o, com[0].name, 1.5, .35, {"v_rev": "$volts_max"})]
    volts = 100.0 if part.name.startswith("SN7546") else 50.0
    return Known({"r_in": ohms, "beta": 1000.0, "amps_max": .5, "volts_max": volts}, {"r_in": "Ω", "amps_max": "A", "volts_max": "V"}, model,
                 {"beta": "its current gain (1000)", "r_in": f"the resistor at each input ({ohms:g} Ω, usual for this type)", "volts_max": f"the most volts its outputs take ({volts:g} V)", "amps_max": "the most current for each output (0.5 A)"})


# ---- light from one side to the other

def lamp(a: str, k: str, tag: str, vf="$vf", most="$led_max") -> list[tuple]:
    """An LED whose current shows as volts over 1 Ω at *{tag}s, for the element that follows it."""
    return [("D", a, f"*{tag}s", vf, "$i_ref", {"i_max": most}), ("R", f"*{tag}s", k, 1.0)]


def _sides(part: Part) -> list[tuple[Leg, Leg, list[Leg]]] | None:
    """(anode, cathode, output legs from the top) for each channel, by where KiCad draws them."""
    units = [u for n, u in sorted(part.units().items()) if n] if len(part.units()) > 1 else [part.legs]
    out = []
    for legs in units:
        left, right = ([p for p in legs if p.side == s] for s in ("left", "right"))
        if len(left) in (4, 6, 8) and len(right) == len(left):
            out += [(left[i], left[i + 1], right[i:i + 2]) for i in range(0, len(left), 2)]
        elif len(left) == 2 and len(right) in (2, 3):
            out.append((left[0], left[1], right))
        else:
            return None
    return out


def _limits(part: Part) -> dict[str, str]:
    return {"vf": "the voltage its LED drops (1.2 V)", "led_max": "the most its LED takes (50 mA)"}


LED = {"vf": 1.2, "i_ref": .01, "led_max": .05}
LED_UNITS = {"vf": "V", "i_ref": "A", "led_max": "A"}


def optocoupler(part: Part) -> Known | None:
    """An LED and a transistor, one or more in a package, also with a base pin, a Darlington or LEDs both ways round."""
    if not part.says("optocoupler") or part.says(r"schmitt|triac|thyristor|zero|speed|logic|gate|relay|photovolt|linear|photocell"):
        return None
    if any(p.raw for p in part.legs):
        by = {bare(p.raw): p.name for p in part.legs}
        if part.name.startswith("PS8802"):
            rows = [("A", "C", "VO")] if "A" in by else [("A1", "C1", "VO1"), ("A2", "C2", "VO2")]
            return _coupled(part, [(by[a], by[c], by[o], by["GND"], None) for a, c, o in rows], .15, 35.0, {})
        return None
    sides = _sides(part)
    if not sides:
        return None
    rows = []
    for a, k, right in sides:
        base, (c, e) = (right[0].name, right[1:]) if len(right) == 3 else (None, right)
        rows.append((a.name, k.name, c.name, e.name, base))
    text, assumed = part.about, {}
    m = re.search(rf"\bCTR\s*%?\s*{NUM}", text)
    ratio = float(m[1]) / 100 if m else 10.0 if part.says("darlington") else .5
    if not m:
        assumed["transfer"] = f"how much of the LED's current the transistor passes ({ratio * 100:g} %)"
    volts = part.amount(rf"\bVceo?\s*{NUM}\s*V")
    if not volts:
        volts = 30.0
        assumed["v_ce_max"] = "the most volts its transistor takes (30 V)"
    return _coupled(part, rows, ratio, volts, assumed)


def _coupled(part: Part, rows, ratio: float, volts: float, assumed: dict) -> Known:
    both = part.says(r"AC/DC|AC DC")
    model = []
    for a, k, c, e, _ in rows:
        for x, y in ((a, k), (k, a)) if both else ((a, k),):
            model.append(("OPTO", x, y, c, e, "$vf", "$i_ref", "$transfer", {"i_max": "$amps_max", "v_ce": "$v_ce_max"}))
    if any(r[4] for r in rows):
        assumed["base"] = "that its base pin is left open: it does nothing here"
    if part.says("darlington"):
        assumed["drop"] = "that it drops as little as one transistor when on, though a Darlington drops about 0.6 V more"
    return Known({"vf": 1.2, "i_ref": .02, "transfer": ratio, "amps_max": .05, "v_ce_max": volts}, {"vf": "V", "i_ref": "A", "amps_max": "A", "v_ce_max": "V"}, model,
                 {"vf": "the voltage its LED drops (1.2 V)", "amps_max": "the most its LED takes (50 mA)", **assumed}, {r[4]: "passive" for r in rows if r[4]})


# Unnamed pins of the couplers with a logic output: anode, cathode, output, ground, supply.
LOGIC_OPTOS = (("H11L\\d", "1 2 4 5 6", True, True), ("HCNW22\\d\\d|HCPL-22\\d1", "2 3 7 5 8", False, False), ("HCPL-22\\d2", "2 3 6 5 8", False, False))


def logic_opto(part: Part) -> Known | None:
    """An LED that switches a logic output, which either pulls down only or drives both ways."""
    if not part.says("opto ?coupler|photocouple"):
        return None
    by, nums = {bare(p.raw): p.name for p in part.legs if p.raw}, {p.num: p.name for p in part.legs}
    enable = [p.name for p in part.legs if bare(p.raw) == "EN"]
    if row := next((r for r in LOGIC_OPTOS if re.match(r[0], part.name)), None):
        order = row[1].split()
        if set(order) != set(nums):
            return None
        a, k, o, gnd, vcc = (nums[x] for x in order)
        rows, inverts, pulls = [(a, k, o)], row[2], row[3]
    elif {"GND"} < set(by) and ("VCC" in by or "VDD" in by):
        gnd, vcc = by["GND"], by.get("VCC") or by.get("VDD")
        rows = [(by[a], by[c], by[o]) for a, c, o in (("A", "C", "VO"), ("A", "K", "VO"), ("A1", "C1", "VO1"), ("A2", "C2", "VO2")) if {a, c, o} <= set(by)]
        push = bool(part.says("push-pull"))
        if not rows or not push and not part.says("LSTTL|TTL compatible|CMOS compatible") or part.says("darlington|base connected|inverting") and not push:
            return None
        inverts, pulls = not push or not part.says("non inverting"), not push
    else:
        return None
    fire = part.amount(rf"{NUM}\s*(m?)A turn on") or (.0015 if row else .003)
    lo, hi = next(((float(m[1]), float(m[2])) for m in [re.search(r"(\d+(?:\.\d+)?) - (\d+(?:\.\d+)?) Vdd", part.about)] if m), (4.5, 5.5) if not row else (3.0, 15.0) if row[0].startswith("H11") else (4.5, 20.0))
    props = {**LED, **supply(lo, hi, 7.0 if hi == 5.5 else round(hi * 1.2, 1), .005 * len(rows)), "led_on": fire}
    model = [load(vcc, gnd)]
    for i, (a, k, o) in enumerate(rows):
        model += lamp(a, k, f"l{i}")
        if pulls:
            model += [("CTRL", f"*l{i}s", k, f"*g{i}", gnd, float(f"{1.2 / fire:.4g}"), {"how": "VCVS"}), ("NMOS", f"*g{i}", o, gnd, .6, 1.2, 20.0)]
        else:
            model += [("CTRL", f"*l{i}s", k, f"*g{i}", gnd, float(f"{hi / fire:.4g}"), {"how": "VCVS"}), ("LOGIC", vcc, gnd, [f"*g{i}"], [o], "not" if inverts else "buf")]
    assumed = {**_limits(part), "led_on": f"the LED current that switches it ({fire * 1000:g} mA)", "amps": f"the current it uses ({props['amps'] * 1000:g} mA)"}
    if not re.search("Vdd,", part.about):
        assumed["v_max"] = f"its supply ({lo:g} to {hi:g} V)"
    if part.says(r"turn on"):
        assumed.pop("led_on")
    if enable:
        assumed["switched_on"] = f"that it is always on, whatever {enable[0]} gets"
    del props["led_on"]
    return Known(props, {**LED_UNITS, "v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}, model, assumed, {**({o: "open_collector" for _, _, o in rows} if pulls else {}), **{e: "passive" for e in enable}})


def transistor_opto(part: Part) -> Known | None:
    """6N135 and 6N136: a photodiode with its own supply and a transistor with an open collector."""
    m = re.match(r"6N13[56]|TLP2703", part.name)
    ratio = re.search(r"CTR\s*(\d+)\s*%", part.about)
    nums = {p.num: p.name for p in part.legs}
    if not m or not ratio:
        return None
    a, k, o, gnd, vcc = (nums.get(x) for x in (("1", "3", "5", "4", "6") if m[0].startswith("TLP") else ("2", "3", "6", "5", "8")))
    if not all((a, k, o, gnd, vcc)):
        return None
    hi = 18.0 if m[0].startswith("TLP") else 15.0
    return Known({"vf": 1.45, "i_ref": .016, "transfer": float(ratio[1]) / 100, "amps_max": .025, "v_ce_max": hi, **supply(4.5, hi, hi + 2, 1e-4)}, {"vf": "V", "i_ref": "A", "amps_max": "A", "v_ce_max": "V", "v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"},
                 [load(vcc, gnd), ("OPTO", a, k, o, gnd, "$vf", "$i_ref", "$transfer", {"i_max": "$amps_max", "v_ce": "$v_ce_max"})],
                 {"vf": "the voltage its LED drops (1.45 V)", "amps_max": "the most its LED takes (25 mA)", "v_max": f"its supply (4.5 to {hi:g} V)", "amps": "the current it uses (0.1 mA)", "base": "that its base pin is left open"}, {o: "open_collector"})


def light_switch(part: Part) -> Known | None:
    """Solid-state relays with MOSFETs: an LED joins the two output pins, either way round."""
    if not part.says(r"photo ?MOSFET|photorelay|OptoMOS") or part.says("Form-C"):
        return None
    legs = part.legs
    if re.match(r"TLP354", part.name):
        nums = {p.num: p for p in legs}
        rows = [(nums["1"], nums["2"], [nums["6"], nums["4"]])]
    else:
        rows = _sides(part)
    if not rows or any(len(r[2]) != 2 for r in rows):
        return None
    text = part.about.replace("0,5A", "0.5A")
    volts, ohms, amps = number((re.search(r"(\d+)\s*V\b(?! ?RMS)", text) or [None, None])[1]), None, current(text, r"\bON @", r"\bIon @", "@")
    if m := re.search(r"(\d+(?:\.\d+)?)\s*(m?)[oO]hm", text):
        ohms = float(m[1]) * (1e-3 if m[2] else 1)
    assumed = {**_limits(part), "led_on": "the LED current that switches it (1 to 2 mA)"}
    if not ohms:
        ohms = 2.0 if amps and amps >= .3 else 25.0
        assumed["r_on"] = f"its resistance when on ({ohms:g} Ω)"
    if not amps:
        amps = .12
        assumed["amps_max"] = "the most current it switches (0.12 A)"
    if not volts:
        volts = 350.0
        assumed["volts_max"] = "the most volts it blocks (350 V)"
    shut = bool(part.says("Form B|normally closed"))
    model = []
    for i, (a, k, (x, y)) in enumerate(rows):
        g, m_, mid, end = f"*g{i}", f"*m{i}", f"*x{i}", f"*r{i}"
        th = (-.6, -1e-3) if shut else (.6, 1.2)
        options = {"i_max": "$amps_max", "v_ds": "$volts_max"}
        model += [*lamp(a.name, k.name, f"l{i}"), ("CTRL", *((k.name, f"*l{i}s") if shut else (f"*l{i}s", k.name)), g, m_, 600.0, {"how": "VCVS"}),
                  ("NMOS", g, x.name, m_, *th, "$r_half", options), ("NMOS", g, y.name, m_, *th, "$r_half", options)]
    return Known({**LED, "r_half": round(ohms / 2, 5), "amps_max": amps, "volts_max": volts}, {**LED_UNITS, "r_half": "Ω", "amps_max": "A", "volts_max": "V"}, model, {k.replace("r_on", "r_half"): v for k, v in assumed.items()})


def light_triac(part: Part) -> Known | None:
    """Opto-triacs: an LED that fires a triac, which stays on until its current stops."""
    if not part.says(r"opto-triac|photo-triac"):
        return None
    nums = {p.num: p.name for p in part.legs}
    fire, volts = part.amount(rf"\bIft\s*{NUM}\s*(m?)A"), part.amount(rf"\bVdrm\s*{NUM}\s*V")
    amps = part.amount(rf"\bITM?\s*{NUM}\s*(m?)A")
    if re.match("AQH|BC22", part.name):
        a, k, x, y, more = nums["2"], nums["3"], nums["8"], nums["6"], [("R", nums["3"], nums["1"], 1e-4), ("R", nums["3"], nums["4"], 1e-4)]
    else:
        sides = _sides(Part(part.name, part.about, [p for p in part.legs if p.raw != "NC"]))
        if not sides or len(sides) != 1 or len(sides[0][2]) != 2:
            return None
        (a, k, (x, y)), more = sides[0], []
        a, k, x, y = a.name, k.name, x.name, y.name
    if not fire or not volts:
        return None
    assumed = {**_limits(part), "hold": "the current that keeps it on (1 mA)" if (amps or 0) < 2 else "the current that keeps it on (25 mA)"}
    if not amps:
        amps = .1
        assumed["amps_max"] = "the most current it switches (0.1 A)"
    if part.says("zero"):
        assumed["zero"] = "that it fires at any point of the wave, though it really waits for the voltage to pass zero"
    props = {**LED, "hold": .001 if amps < 2 else .025, "amps_max": amps, "volts_max": volts}
    return Known(props, {**LED_UNITS, "hold": "A", "amps_max": "A", "volts_max": "V"},
                 [*lamp(a, k, "l"), ("CTRL", "*ls", k, "*g", y, round(1 / fire, 3), {"how": "VCVS"}), ("SCR", x, y, "*g", 1.0, "$hold", {"both": True, "i_max": "$amps_max", "v_off": "$volts_max"}), *more], assumed)


def isolator(part: Part) -> Known | None:
    """Digital isolators: each output follows its input on the other side, at its own side's supply."""
    if not part.says("digital,? isolator") and not re.match("HCPL-9000", part.name) or part.says(r"I2C|integrated|power|LVDS|SPI|six-channel digital isolator, bidirectional") and not part.says("low.power"):
        return None
    if part.says("integrated|DC-DC|dc-dc"):
        return None
    by = defaultdict(list)
    for p in part.legs:
        by[bare(p.raw)].append(p)
    side = {}
    for n in "12":
        vcc = sum((v for x, v in by.items() if re.fullmatch(rf"V(?:DD|CC)(?:{n}|{'AB'[int(n) - 1]}|{n}[AB])", x)), [])
        gnd = sum((v for x, v in by.items() if re.fullmatch(rf"GND(?:{n}|{'AB'[int(n) - 1]})", x)), [])
        if not vcc or not gnd:
            return None
        side[n] = (vcc, gnd)
    channels: dict = defaultdict(dict)
    enables = []
    for x, legs in by.items():
        p = legs[0]
        if any(p in legs_ for pair in side.values() for legs_ in pair) or x == "NC":
            continue
        if (x != "VOE" or "VIE" not in by) and re.fullmatch(r"V?~?(?:EN?\d?|E\d|OE|DISABLE|CTRL\d)|VE\d|V~?OE", x):
            enables.append(p)
            continue
        m = re.fullmatch(r"V?(I|O|IN|OUT)([A-F]|\d)", x) or (re.fullmatch(r"([AB])(\d)", x) if part.name.startswith("Si86") else None)
        if not m or p.type not in ("input", "output"):
            return None
        channels[m[2]]["i" if p.type == "input" else "o"] = p
    if not channels or any(set(c) != {"i", "o"} for c in channels.values()):
        return None
    high = bool(part.says("fail-safe high|default (?:output )?high"))
    upper = {p.num for v, g in (side["1"],) for p in (*v, *g)}
    half = max(int(p.num) for p in part.legs) // 2
    where = lambda p: "1" if int(p.num) <= half else "2"
    if {where(p) for p in part.legs if p.num in upper} != {"1"}:
        return None
    n = len(channels)
    lo, hi = (1.71, 5.5) if part.says(r"1\.8") else (2.5, 5.5) if re.match("Si86", part.name) else (2.7, 5.5)
    props = {**supply(lo, hi, 6.5, .001 * n)}
    model = [load(side[s][0][0].name, side[s][1][0].name) for s in "12"]
    op = "not" if high else "buf"
    for c, pins in sorted(channels.items()):
        i, o = where(pins["i"]), where(pins["o"])
        if i == o:
            return None
        (vi, gi), (vo, go) = side[i], side[o]
        model += [("LOGIC", vi[0].name, gi[0].name, [pins["i"].name], [f"*a{c}"], op), ("CTRL", f"*a{c}", gi[0].name, f"*b{c}", go[0].name, 2.5, {"how": "VCVS"}), ("LOGIC", vo[0].name, go[0].name, [f"*b{c}"], [pins["o"].name], op)]
    model += [t for v, g in side.values() for t in (*_tie(v), *_tie(g))]
    assumed = {"amps": f"the current each side uses ({n} mA)", "v_max": f"its supply ({lo:g} to {hi:g} V)"}
    if enables:
        assumed["switched_on"] = f"that it is always on, whatever {' and '.join(p.name for p in enables)} gets"
    return Known(props, {"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}, model, assumed, {p.name: "passive" for p in enables})


KINDS = {"Diode": [diodes, surge], "Diode_Laser": [laser], "Diode_Bridge": [bridges], "Transistor_FET": [fets, jfet], "Transistor_BJT": [digital, bipolars], "Transistor_IGBT": [igbt], "Triac_Thyristor": [triac], "Transistor_Array": [darlingtons],
         "Isolator": [optocoupler, transistor_opto, logic_opto, light_triac, isolator], "Relay_SolidState": [light_switch, light_triac]}
