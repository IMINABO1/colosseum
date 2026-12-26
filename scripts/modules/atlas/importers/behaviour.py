"""What the parts in KiCad's library do electrically.

The numbers come from the part's own description, from Atlas's part of the same name, or from the tables here. FETS, OPAMPS,
COMPARATORS and REGULATORS were read from datasheets. PACKAGES, TIMERS and FAMILIES are the usual figures for their kind and
were not looked up. Anything else is a typical value and is listed in `assumed`, so rule E21 can say so. A part that would
need more guessing than that gets nothing, and stays unchecked.
"""
from __future__ import annotations

import functools
import importlib
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .kicad import _numbers, kid, kids

NUM = r"(-?\d+(?:[.,]\d+)?|-?\.\d+)"


@dataclass
class Known:
    """assumed: what isn't from a source, by the property that corrects it, or by a name of its own if none does."""
    props: dict
    units: dict
    model: list
    assumed: dict[str, str] = field(default_factory=dict)
    types: dict[str, str] = field(default_factory=dict)     # pins KiCad calls an input that are nothing of the sort


@dataclass
class Leg:
    name: str       # as Atlas wires it: S_2
    raw: str        # as KiCad writes it: S
    num: str
    type: str
    unit: int
    side: str = ""


@dataclass
class Part:
    name: str
    about: str
    legs: list[Leg]

    def named(self, *raw) -> list[Leg]:
        return [p for p in self.legs if p.raw in raw]

    def units(self) -> dict[int, list[Leg]]:
        out = defaultdict(list)
        for p in self.legs:
            out[p.unit].append(p)
        return out

    def says(self, pattern) -> re.Match | None:
        return re.search(pattern, self.about, re.I)

    def amount(self, *patterns, flags=re.I) -> float | None:
        """The first pattern found: a number, then an m if it is in thousandths. Signs only say which way round the part is."""
        for pattern in patterns:
            if m := re.search(pattern, self.about, flags):
                return round(abs(float(m[1].replace(",", "."))) * (1e-3 if len(m.groups()) > 1 and m[2] else 1), 9)
        return None


def units_of(body: list) -> dict[str, int]:
    """Which piece of the symbol each pin number is in. 0 is shared by them all."""
    out = {}
    for unit in kids(body, "symbol"):
        m = re.search(r"_(\d+)_(\d+)$", unit[1])
        if m and int(m[2]) <= 1:
            for p in kids(unit, "pin"):
                out |= {n: int(m[1]) for n in _numbers(kid(p, "number")[1])}
    return out


def of(id_: str, about: str, raw: list[dict], named: list[dict], units: dict[str, int]) -> Known | None:
    """What is known about a part. raw and named are the same pins, before and after each got a name of its own."""
    lib, _, name = id_.partition(":")
    about = re.sub("[\u2010-\u2015\u2212]", "-", about).replace("\u2126", "\u03a9")
    legs = [Leg(b["name"], a["name"], a["num"], a["type"], units.get(a["num"], 0), a.get("side", "")) for a, b in zip(raw, named) if a["type"] != "no_connect"]
    part = Part(name, about, legs)
    known = next((found for make in _kinds().get(lib, ()) if (found := make(part))), None)
    if known:
        there = lambda v: not (isinstance(v, str) and v.startswith("$")) or v[1:] in known.props
        known.model = [[{k: v for k, v in x.items() if there(v)} if isinstance(x, dict) else x for x in m] for m in known.model]
        known.units = {k: u for k, u in known.units.items() if k in known.props}
    return known


def _tie(legs: list[Leg], ohms=1e-4) -> list[tuple]:
    """Pins that are the same piece of metal inside."""
    return [("R", legs[0].name, p.name, ohms) for p in legs[1:]]


# ---- transistors and diodes

# Heat, in °C/W from the chip to still air with no heatsink: typical for the package, the higher end where makers differ.
PACKAGES = (("TO-?92", 200.0), ("TO-?220", 62.5), ("TO-?2(?:47|64)|TO-?3PN?|TO-?218|SOT-?93", 45.0), ("TO-?126|SOT-?32\\b", 100.0), ("TO-?39\\b|TO-?205", 200.0), ("TO-?18\\b", 400.0), ("TO-?3\\b|TO-?204", 35.0),
            ("TO-?252|DPAK\\b|TO-?251", 100.0), ("TO-?263|D2-?PAK", 62.5), ("SOT-?223", 110.0), ("SOT-?89", 150.0), ("SOT-?23", 350.0), ("SC-?70|SOT-?323|SOT-?363|SC-?88", 420.0), ("SO-?8|SOIC-?8", 110.0))


def _heat(part: Part, props: dict, assumed: dict):
    hit = next((c for pattern, c in PACKAGES if part.says(rf"\b(?:{pattern})")), None)
    if hit:
        props["theta_ja"] = hit
    assumed["theta_ja"] = f"how well it sheds heat ({hit:g} °C/W with no heatsink)" if hit else "that it stays cool, because its package's heat figure isn't known"


def _own(name: str, *elements):
    """Atlas's own part of this name, if it is one of these kinds."""
    from ..elec.library import DEVICES
    return next((d for d in DEVICES.values() if d.props.get("part") == name and d.model and d.model[0][0] in elements), None)


def _transistors(part: Part, letters: str) -> list[dict[str, list[Leg]]] | None:
    """The legs of each transistor in the package by letter, or nothing if the pins don't sort themselves out."""
    units = part.units()
    shared = units.pop(0, [])
    if shared and len(units) > 1:
        return None
    if not units:
        units = {1: []}
    out = []
    for legs in units.values():
        found = defaultdict(list)
        for p in [*shared, *legs]:
            if not (m := re.fullmatch(rf"([{letters}])\d?", p.raw)):
                return None
            found[m[1]].append(p)
        if set(found) != set(letters) or len({p.raw for p in found[letters[0]]}) != 1 or len(found[letters[0]]) != 1:
            return None
        if any(len({p.raw for p in legs}) != 1 for legs in found.values()):
            return None
        out.append(found)
    return out


def bjt(part: Part) -> Known | None:
    kinds = {x for x in ("NPN", "PNP") if x in part.about}
    if len(kinds) != 1 or part.says(r"complement|digital|bias|\bR1\b|\bBRT\b"):
        return None
    kind, each = kinds.pop(), _transistors(part, "BCE")
    amps, volts = part.amount(rf"{NUM}\s*(m?)A\s*Ic\b", rf"\bIc\s*{NUM}\s*(m?)A\b"), part.amount(rf"{NUM}\s*V\s*Vceo?\b", rf"\bVceo?\s*{NUM}\s*V")
    if not each or not amps or not volts:
        return None
    units, assumed = {"amps_max": "A", "v_ce_max": "V", "theta_ja": "°C/W"}, {}
    if own := _own(part.name, kind):
        props = {k: own.props[k] for k in ("beta", "amps_max", "v_ce_max", "theta_ja")}
    else:
        beta = 1000.0 if part.says("darlington") else 100.0 if amps < 1 else 40.0
        props = {"beta": beta, "amps_max": amps, "v_ce_max": volts}
        assumed["beta"] = f"its current gain ({beta:g})"
        _heat(part, props, assumed)
    model = []
    for t in each:
        model += [(kind, t["B"][0].name, t["C"][0].name, t["E"][0].name, "$beta", {"i_max": "$amps_max", "v_ce": "$v_ce_max", "theta": "$theta_ja"}), *_tie(t["C"]), *_tie(t["E"])]
    return Known(props, units, model, assumed)


# Name begins with: gate voltage where it starts to turn on, one where its resistance is specified, that resistance, and the most the gate takes.
FETS: dict[str, tuple[float, float, float, float]] = {
    "2N7002": (1.75, 5.0, 7.5, 20.0), "BS170": (2.0, 10.0, 5.0, 20.0), "BSS138": (1.3, 4.5, 6.0, 20.0), "AO3400A": (1.05, 2.5, .048, 12.0), "IRLML2502": (.9, 2.5, .08, 12.0), "IRLML6344": (.8, 2.5, .037, 12.0),
    "IRLML0030": (1.7, 4.5, .04, 20.0), "IRLB8721": (1.8, 4.5, .016, 20.0), "IRLZ34N": (1.5, 4.0, .06, 16.0), "IRFZ44N": (3.0, 10.0, .0175, 20.0), "IRF3205": (3.0, 10.0, .008, 20.0), "IRF540N": (3.0, 10.0, .044, 20.0),
    "IRF530N": (3.0, 10.0, .09, 20.0), "IRF640N": (3.0, 10.0, .15, 20.0), "IRF740": (3.0, 10.0, .55, 20.0), "FQP30N06L": (1.75, 5.0, .045, 20.0), "SI2302": (.625, 2.5, .075, 8.0), "DMG2302U": (.7, 2.5, .12, 8.0),
    "IRLR2905": (1.5, 4.0, .04, 16.0), "BSS84": (1.4, 5.0, 10.0, 20.0), "BS250": (2.25, 10.0, 14.0, 20.0), "AO3401A": (.9, 2.5, .085, 12.0), "IRLML6402": (.55, 2.5, .135, 12.0), "IRLML6401": (.55, 2.5, .125, 8.0),
    "IRF9540N": (3.0, 10.0, .117, 20.0), "IRF9530N": (3.0, 10.0, .2, 20.0), "IRF4905": (3.0, 10.0, .02, 20.0), "FQP27P06": (3.0, 10.0, .07, 25.0), "SI2301": (.7, 2.5, .142, 8.0), "DMG2305UX": (.7, 1.8, .2, 8.0)}


def fet(part: Part) -> Known | None:
    if part.says(r"JFET|\bGaN\b|depletion|complement|\bN[- ]*(?:and|&|/|\+)[- ]*P\b|\bP[- ]*(?:and|&|/|\+)[- ]*N\b|N/P|P/N|half.bridge"):
        return None
    kinds = {k for k, pattern in (("NMOS", r"\bN-?\s?(?:Channel|MOS)"), ("PMOS", r"\bP-?\s?(?:Channel|MOS)")) if part.says(pattern)}
    each = _transistors(part, "GDS")
    amps, volts = part.amount(rf"{NUM}\s*(m?)A\s*Id\b"), part.amount(rf"{NUM}\s*V\s*Vdss?\b")
    if len(kinds) != 1 or not each:
        return None
    kind, assumed = kinds.pop(), {}
    units = {"theta_ja": "°C/W", "v_gs_th": "V", "v_gs_on": "V", "r_on": "Ω", "amps_max": "A", "v_ds_max": "V", "v_gs_max": "V"}
    if own := _own(part.name, kind):
        props = {k: own.props[k] for k in units}
    else:
        if not amps or not volts:
            return None
        if hit := next((FETS[k] for k in sorted(FETS, key=len, reverse=True) if part.name.upper().startswith(k)), None):
            props = dict(zip(("v_gs_th", "v_gs_on", "r_on", "v_gs_max"), hit))
        else:
            ohms = part.amount(rf"{NUM}\s*(m?)(?:Ohms?|Ω)(?![a-z])", rf"\bR(?:on|ds\w*)\s*{NUM}\s*(m?)R\b")
            if not ohms:
                return None
            th, on, top = (3.0, 15.0, 20.0) if part.says(r"\bSiC\b") else (1.5, 4.5, 12.0) if volts <= 30 or part.says("logic.level") else (3.0, 10.0, 20.0)
            props = {"v_gs_th": th, "v_gs_on": on, "r_on": ohms, "v_gs_max": top}
            assumed["v_gs_on"] = f"that its gate starts to turn it on at {th:g} V and does so fully at {on:g} V"
            assumed["v_gs_max"] = f"that its gate survives {top:g} V"
        props |= {"amps_max": amps, "v_ds_max": volts}
        _heat(part, props, assumed)
    model = []
    for t in each:
        model += [(kind, t["G"][0].name, t["D"][0].name, t["S"][0].name, "$v_gs_th", "$v_gs_on", "$r_on", {"i_max": "$amps_max", "v_ds": "$v_ds_max", "v_gs": "$v_gs_max", "theta": "$theta_ja"}),
                  *_tie(t["D"]), *_tie(t["S"])]
    return Known(props, units, model, assumed)


def _one(part: Part, pattern: str) -> float | None:
    """The value a description gives, if it gives only one."""
    found = {round(abs(float(m[1].replace(",", "."))) * (1e-3 if len(m.groups()) > 1 and m[2] else 1), 9) for m in re.finditer(pattern, part.about)}
    return found.pop() if len(found) == 1 else None


def diode(part: Part) -> Known | None:
    if part.says(r"TVS|ESD|suppress|varicap|varactor|tuning|tuner|tunnel|\bPIN\b|constant.current|protect|independent|series|array|quad|bridge"):
        return None
    a, k = ([p for p in part.legs if re.fullmatch(rf"{x}\d?", p.raw)] for x in "AK")
    if not a or not k or len(a) + len(k) != len(part.legs):
        return None
    if len(a) == len(k) == 1:
        pairs = [(a[0], k[0])]
    elif part.says(r"dual|double|common") and 1 in (len(a), len(k)):
        pairs = [(x, y) for x in a for y in k]
    else:
        return None
    volts = part.amount(rf"\bVRRM\s*=?\s*{NUM}\s*V") or _one(part, rf"{NUM}\s*V\b")
    if part.says("zener"):
        watts = part.amount(rf"{NUM}\s*(m?)W\b")
        if not volts or not watts or re.search("xx", part.name):
            return None
        props = {"volts": volts, "i_ref": .005, "amps_max": round(watts / volts, 6)}
        return Known(props, {"volts": "V", "i_ref": "A", "amps_max": "A"}, [("ZENER", x.name, y.name, "$volts", "$i_ref", {"i_max": "$amps_max"}) for x, y in pairs],
                     {"i_ref": "the current its voltage is given at (5 mA)"})
    units = {"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"}
    assumed = {}
    if own := _own(part.name, "D"):
        props = {x: own.props[x] for x in units}
    else:
        amps = part.amount(rf"\bIF?\(?AV\)?\s*=?\s*{NUM}\s*(m?)A\b") or _one(part, rf"{NUM}\s*(m?)A\b")
        if not volts or not amps:
            return None
        small = amps < .5
        vf, at = (1.5, amps) if part.says(r"\bSiC\b") else ((.4, .01) if small else (.5, amps)) if part.says("schottky") else (.72, .005) if small else (1.0, amps)
        props = {"vf": vf, "i_ref": at, "amps_max": amps, "v_reverse_max": volts}
        assumed["vf"] = f"the voltage it drops ({vf:g} V at {at:g} A)"
    return Known(props, units, [("D", x.name, y.name, "$vf", "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max"}) for x, y in pairs], assumed)


def bridge(part: Part) -> Known | None:
    plus, minus = part.named("+"), part.named("-")
    ac = [p for p in part.legs if p.raw not in ("+", "-")]
    rms, amps = part.amount(rf"{NUM}\s*V\s*Vrms\b"), part.amount(rf"{NUM}\s*(m?)A\s*If\b")
    if len(plus) != 1 or len(minus) != 1 or len(ac) != 2 or not rms or not amps:
        return None
    props = {"vf": 1.0, "i_ref": amps, "amps_max": amps, "v_reverse_max": round(rms / .7, 1)}
    model = [("D", x, y, "$vf", "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max"}) for p in ac for x, y in ((p.name, plus[0].name), (minus[0].name, p.name))]
    return Known(props, {"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"}, model, {"vf": f"the voltage each of its diodes drops (1 V at {amps:g} A)"})


def thyristor(part: Part) -> Known | None:
    gate, a, k, a1, a2 = (part.named(x) for x in ("G", "A", "K", "A1", "A2"))
    amps, volts = part.amount(rf"{NUM}\s*(m?)A\s*(?:RMS|Ion)\b"), part.amount(rf"{NUM}(?:-\d+)?\s*V\s*(?:Off|Voff|VDRM)", rf"{NUM}(?:-\d+)?\s*Voff")
    both = bool(part.says(r"\btriac\b"))
    top, foot = (a2, a1) if both else (a, k)
    if len(part.legs) != 3 or not (len(gate) == len(top) == len(foot) == 1) or not amps or not volts:
        return None
    fire = part.amount(rf"{NUM}\s*(m?)A\s*(?:Sensitivity|Igt)")
    hold = part.amount(rf"{NUM}\s*(m?)A\s*Ih\b")
    assumed = {"v_gate": "the gate voltage that turns it on (1 V)"}
    if not fire:
        fire = .035 if both else .0002 if amps < 1 or part.says("sensitive|logic") else .015
        assumed["ohms_gate"] = f"the gate current that turns it on ({fire * 1000:g} mA)"
    if not hold:
        hold = .025 if both else .005
        assumed["hold"] = f"the current that keeps it on ({hold * 1000:g} mA)"
    props = {"v_gate": 1.0, "ohms_gate": round(1 / fire, 1), "hold": hold, "amps_max": amps, "volts_max": volts}
    names = top[0].name, foot[0].name, gate[0].name
    model = [("R", names[2], names[1], "$ohms_gate"), ("SCR", *names, "$v_gate", "$hold", {**({"both": True} if both else {}), "i_max": "$amps_max", "v_off": "$volts_max"})]
    return Known(props, {"v_gate": "V", "ohms_gate": "Ω", "hold": "A", "amps_max": "A", "volts_max": "V"}, model, assumed)


def opto(part: Part) -> Known | None:
    """The plain kind: one LED and one transistor. KiCad doesn't name the pins, but makers all number them alike."""
    if not part.says("optocoupler") or part.says(r"AC/DC|dual|quad|darlington|schmitt|triac|zero|speed|logic|gate|relay|photovolt|linear|AC input"):
        return None
    legs = {p.num: p for p in part.legs}
    order = {frozenset("1234"): "1243", frozenset("12456"): "1254"}.get(frozenset(legs))
    volts, ratio = part.amount(rf"\bVceo?\s*{NUM}\s*V"), part.amount(rf"\bCTR\s*%?\s*{NUM}")
    if not order or any(p.raw for p in part.legs) or not volts or not ratio:
        return None
    props = {"vf": 1.2, "i_ref": .02, "transfer": ratio / 100, "amps_max": .05, "v_ce_max": volts}
    return Known(props, {"vf": "V", "i_ref": "A", "amps_max": "A", "v_ce_max": "V"}, [("OPTO", *(legs[n].name for n in order), "$vf", "$i_ref", "$transfer", {"i_max": "$amps_max", "v_ce": "$v_ce_max"})],
                 {"vf": "the voltage its LED drops (1.2 V)", "amps_max": "the most its LED takes (50 mA)"})


# ---- chips

SUPPLY = {"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}
# Name: least and most supply it is meant for, the most it survives, amps for each amplifier, bandwidth, volts per second, and how close its output gets to each rail.
OPAMPS = (
    ("LM358(?!B|LV)", (3.0, 30.0, 32.0, 3.5e-4, 7e5, 3e5, 2.0, .005)), ("LM2904(?![BV]|LV)", (3.0, 26.0, 26.0, 3.5e-4, 7e5, 3e5, 2.0, .005)), ("LM324(?!B|LV)", (3.0, 30.0, 32.0, 1.75e-4, 1.2e6, 5e5, 2.0, .005)),
    ("TL0[78][124](?!H)", (4.5, 30.0, 36.0, 1.4e-3, 3e6, 2e7, 1.5, 1.5)), ("TL06[124]", (10.0, 30.0, 36.0, 2e-4, 1e6, 3.5e6, 1.5, 1.5)), ("NE5532", (10.0, 30.0, 36.0, 3e-3, 1.2e7, 5e6, 2.0, 2.0)),
    ("NE5534", (10.0, 30.0, 44.0, 4e-3, 1e7, 6e6, 2.0, 2.0)), ("MCP600[124]", (1.8, 6.0, 7.0, 1e-4, 1e6, 6e5, .025, .025)), ("MCP60[124]", (2.7, 6.0, 7.0, 2.3e-4, 2.8e6, 2.3e6, .06, .045)),
    ("LMV3(?:21|58|24)", (2.7, 5.5, 5.5, 1.05e-4, 1e6, 1e6, .01, .065)), ("RC4558", (10.0, 30.0, 36.0, 1.25e-3, 4e6, 2.2e6, 1.0, 1.0)), ("OP07", (6.0, 36.0, 44.0, 2.7e-3, 6e5, 3e5, 2.0, 2.0)),
    ("OPA2?134", (5.0, 36.0, 36.0, 4e-3, 8e6, 2e7, 1.2, .5)), ("OPA2?340", (2.7, 5.5, 5.5, 7.5e-4, 5.5e6, 6e6, .01, .01)), ("OPA2?333", (1.8, 5.5, 7.0, 1.7e-5, 3.5e5, 1.6e5, .03, .03)),
    ("LMC6482", (3.0, 15.5, 16.0, 5e-4, 1.5e6, 1.3e6, .1, .1)), ("LM4562", (5.0, 34.0, 36.0, 5e-3, 5.5e7, 2e7, .9, .9)), ("MC33078", (10.0, 36.0, 36.0, 2.05e-3, 1.6e7, 7e6, .9, .4)),
    ("TLV906[12]", (1.8, 5.5, 6.0, 5.38e-4, 1e7, 6.5e6, .02, .02)), ("TLV9001", (1.8, 5.5, 7.0, 6e-5, 1e6, 2e6, .01, .01)), ("TS912", (2.7, 16.0, 18.0, 2.3e-4, 1e6, 6e5, .05, .04)),
    ("TLV237[12]", (2.7, 16.0, 16.5, 5.5e-4, 3e6, 2.4e6, .07, .05)),
)
# Name: least and most supply, the most it survives, and amps for the whole chip.
COMPARATORS = (
    ("LM393(?!B|LV)|LM2903(?![BV]|LV)|LM339(?!B|LV)|LM2901(?![BV]|LV)", (2.0, 30.0, 36.0, 8e-4)), ("LMV331", (2.7, 5.5, 5.5, 2.6e-5)), ("LMV393", (2.7, 5.5, 5.5, 5e-5)), ("LMV339", (2.7, 5.5, 5.5, 1e-4)),
    ("TL331(?!B)", (2.0, 36.0, 36.0, 4e-4)), ("MCP6566", (1.8, 5.5, 6.5, 1e-4)), ("MCP6567", (1.8, 5.5, 6.5, 2e-4)), ("MCP6569", (1.8, 5.5, 6.5, 4e-4)),
)
TIMERS = (("NE555|SA555|NA555|MC1455|LM555", (4.5, 16.0, 18.0, .003)), ("SE555", (4.5, 18.0, 18.0, .003)))


def _listed(table, name: str):
    return next((v for pattern, v in table if re.match(rf"(?:{pattern})(?![0-9])", name)), None)


def _amplifiers(part: Part) -> tuple[list[tuple[str, str, str]], str, str] | None:
    """(plus, minus, output) of each amplifier, then the two supply pins."""
    plus, minus = part.named("V+", "VCC", "VDD"), part.named("V-", "VEE", "VSS", "GND")
    if len(plus) != 1 or len(minus) != 1:
        return None
    each = []
    for legs in part.units().values():
        ins = {s: [p for p in legs if p.raw == s and p.type == "input"] for s in "+-"}
        outs = [p for p in legs if p.type in ("output", "open_collector")]
        if not any(ins.values()) and not outs:
            continue
        if not len(ins["+"]) == len(ins["-"]) == len(outs) == 1:
            return None
        each.append((ins["+"][0].name, ins["-"][0].name, outs[0].name))
    return (each, plus[0].name, minus[0].name) if each else None


def _spare(part: Part, used) -> dict[str, str]:
    """Pins for trimming that KiCad calls inputs, which are normally left alone."""
    return {p.name: "bidirectional" for p in part.legs if p.name not in used and p.type in ("input", "passive", "power_in")}


def opamp(part: Part) -> Known | None:
    row, found = _listed(OPAMPS, part.name), _amplifiers(part)
    if not row or not found:
        return None
    each, vp, vm = found
    lo, hi, top, amps, hertz, slew, head, foot = row
    props = {"v_min": lo, "v_max": hi, "v_abs_max": top, "amps": round(amps * len(each), 9), "hertz": hertz, "slew": slew, "head": head, "foot": foot}
    model = [("LOAD", vp, vm, "$amps", "$v_min", "$v_max", "$v_abs_max"),
             *(("OPAMP", *a, vp, vm, {"hz": "$hertz", "slew": "$slew", "head": "$head", "foot": "$foot"}) for a in each)]
    return Known(props, {**SUPPLY, "hertz": "Hz", "slew": "V/s", "head": "V", "foot": "V"}, model, {}, {**_spare(part, {vp, vm, *sum(each, ())}), vm: "ground"})


def comparator(part: Part) -> Known | None:
    row, found = _listed(COMPARATORS, part.name), _amplifiers(part)
    if not row or not found or not all(p.type == "open_collector" for p in part.legs if p.name in {a[2] for a in found[0]}):
        return None
    each, vp, vm = found
    model = [("LOAD", vp, vm, "$amps", "$v_min", "$v_max", "$v_abs_max"), *(("COMP", *a, vp, vm) for a in each)]
    return Known(dict(zip(SUPPLY, row)), dict(SUPPLY), model, {}, {vm: "ground"})


def timer(part: Part) -> Known | None:
    row, legs = _listed(TIMERS, re.sub("x[A-Z]+$", "", part.name)), {p.raw: p.name for p in part.legs}
    order = ("VCC", "GND", "TRIG", "THRES", "CONT", "~RST", "DISCH", "OUT")
    if not row or set(legs) != set(order) or len(part.legs) != 8:
        return None
    vcc, gnd, trig, thr, ctrl, rst, dis, out = (legs[x] for x in order)
    model = [("LOAD", vcc, gnd, "$amps", "$v_min", "$v_max", "$v_abs_max"), ("R", vcc, ctrl, 5000.0), ("R", ctrl, gnd, 10000.0), ("TIMER", vcc, gnd, trig, thr, ctrl, rst, dis, out)]
    return Known(dict(zip(SUPPLY, row)), dict(SUPPLY), model, {}, {dis: "open_collector", ctrl: "analog"})


# Name: volts it needs above its output, the most its input takes, and amps it uses itself.
REGULATORS = (
    ("AMS1117", (1.1, 15.0, 5e-3)), ("LM1117|LD1117", (1.2, 15.0, 5e-3)), ("TLV1117", (1.2, 15.0, 6e-5)), ("NCP1117", (1.07, 20.0, 5e-3)), ("L(?:M)?78(?:0[5689]|1[0258])", (2.0, 35.0, 8e-3)), ("L78L(?:33|0[5689])", (2.0, 30.0, 6e-3)),
    ("L78M(?:0[5689]|1[025])", (2.0, 35.0, 6e-3)), ("MCP1700", (.178, 6.0, 1.6e-6)), ("MCP1702", (.525, 13.2, 2e-6)), ("MCP1703", (.525, 16.0, 2e-6)), ("AP2112K?", (.25, 6.0, 5.5e-5)), ("AP7361C", (.36, 6.0, 6e-5)),
    ("ME6211", (.26, 6.5, 3e-5)), ("XC6206", (.25, 6.0, 1e-6)), ("LP2985", (.28, 16.0, 7.1e-5)), ("LP2950", (.38, 30.0, 7.5e-5)), ("LM2937", (.5, 26.0, 2e-3)), ("LM2940", (.5, 26.0, 1e-2)), ("AP2127K?", (.17, 6.0, 6e-5)),
    ("TPS7A05[0-9]{2}", (.235, 5.5, 1e-6)), ("SPX3819", (.34, 16.0, 9e-5)), ("RT9193", (.22, 5.5, 9e-5)), ("NCP114", (.15, 5.5, 5e-5)),
)
ENABLE = re.compile(r"~?(?:EN|ENABLE|CE|ON|OFF|SHDN|SHUTDOWN|SD|INH|INHIBIT|STBY|CTL|ON/~?OFF)\d?", re.I)


def _fixed_volts(part: Part) -> float | None:
    """The output voltage, only if the part's name says the same as its description: KiCad's text has slips."""
    in_name = lambda v: any(t in part.name.upper() for t in {f"{v:g}", f"{v:.1f}", f"{v:.1f}".replace(".", ""), f"{v:.2f}".replace(".", ""), f"{v:.1f}".replace(".", "V")})
    for pattern in (rf"fixed (?:output|vo|positive)?\s*(?:voltage)?\s*{NUM}\s*V\b", rf"{NUM}\s*V\s*(?:fixed|output)", rf"\bVout\s*{NUM}\s*V\b"):
        if v := part.amount(pattern):
            return v if in_name(v) else None
    v = _one(part, rf"{NUM}\s*V\b")
    return v if v and in_name(v) else None


def regulator(part: Part) -> Known | None:
    if part.says(r"negative|dual|triple|tracking|termination|bias|controller|preregulator|sink"):
        return None
    ins, outs = part.named("VI", "IN", "VIN", "V_{IN}", "Vin"), part.named("VO", "OUT", "VOUT", "V_{OUT}", "Vout")
    gnds, adj = [p for p in part.legs if p.type == "ground"], part.named("ADJ")
    rest = [p for p in part.legs if p not in (*ins, *outs, *gnds, *adj)]
    amps = part.amount(rf"{NUM}[\s-]*(m?)A\b", flags=0)
    if not ins or not outs or not amps:
        return None
    if adj:
        if gnds or rest or len(adj) != 1:
            return None
        volts, foot = 1.25, adj
    else:
        volts, foot = _fixed_volts(part), gnds
    if not volts or not foot:
        return None
    row, assumed = _listed(REGULATORS, part.name) or (None, None, None), {}
    drop, top, idle = row
    low = part.says(r"low[- ]*drop|\bLDO\b")
    if drop is None:
        drop = 1.3 if low and amps >= .8 else .5 if low else 2.0
        assumed["dropout"] = f"that its input must be {drop:g} V above its output"
    top = part.amount(rf"max\.? input\s*{NUM}\s*V", rf"{NUM}\s*V max\.? input", rf"\bVin (?:up to|max)\s*{NUM}\s*V", rf"\bVin\s*<=?\s*{NUM}\s*V", rf"\d\s*V?(?:-|\.\.| to ){NUM}\s*V?\s*(?:Vin|input)", rf"input voltage range\s*{NUM}\s*V",
                      rf"\d\s*m?A\s+{NUM}\s*V\b") or top
    idle = 5e-5 if adj else idle if idle is not None else .005 if not low else 1e-4
    if switched := [p.name for p in rest if ENABLE.fullmatch(p.raw)]:
        assumed["switched_on"] = f"that it is always on, whatever {' and '.join(switched)} gets"
    props, units = {"volts": volts, "dropout": drop, "amps_max": amps, "iq": idle}, {"volts": "V", "dropout": "V", "amps_max": "A", "v_in_max": "V", "iq": "A", "theta_ja": "°C/W"}
    if top:
        props["v_in_max"] = top
    _heat(part, props, assumed)
    model = [("REG", ins[0].name, outs[0].name, foot[0].name, "$volts", "$dropout", "$amps_max", {"v_in_max": "$v_in_max", "iq": "$iq", "theta": "$theta_ja"}), *_tie(ins), *_tie(outs), *_tie(foot)]
    return Known(props, units, model, assumed, {adj[0].name: "analog"} if adj else {})


# ---- logic

# Least and most supply, the most it survives, and amps when idle. LS chips draw far more than CMOS ones, and it depends on the chip.
FAMILIES = {"HC": (2.0, 6.0, 7.0, 2e-5), "HCT": (4.5, 5.5, 7.0, 2e-5), "AHC": (2.0, 5.5, 7.0, 2e-5), "AHCT": (4.5, 5.5, 7.0, 2e-5), "LS": (4.75, 5.25, 7.0, .008), "": (4.75, 5.25, 7.0, .02),
            "LVC": (1.65, 5.5, 6.5, 1e-5), "4": (3.0, 18.0, 20.0, 2e-5)}
GATES = {"nand": "00 10 20 30 37 40 133 4011 4012 4023", "nor": "02 27 28 4001 4002 4025", "and": "08 11 21 4073 4081", "or": "32 332 4071 4072 4075", "xor": "86 386 4070", "xnor": "4077", "not": "04 U04 4049 4069", "buf": "34 4050",
         "nand_schmitt": "13 132 4093", "not_schmitt": "14 40106", "buf_schmitt": "17"}
GATES = {number: op for op, numbers in GATES.items() for number in numbers.split()}


def logic(part: Part) -> Known | None:
    from ..elec.logic import CHIPS, chip
    from ..elec.parts import _CHIPS
    if m := re.match(r"(?:SN|CD)?74(HCT?|AHCT?|LVC|LS|)([123]G)?(U?\d+)(?:D[BCR]\w)?$", part.name):
        family, few, number = m[1], m[2], m[3]
        if family == "LVC" and not few or part.says("translat"):
            return None
    elif m := re.match(r"(?:HEF|CD)?(4\d{3,4})B?$", part.name):
        family, few, number = "4", None, m[1]
    else:
        return None
    vcc, gnd = part.named("VCC", "VDD"), [p for p in part.legs if p.type == "ground"]
    if len(vcc) != 1 or len(gnd) != 1 or part.says("open"):
        return None
    legs = {p.num: p for p in part.legs}
    model = []
    if op := GATES.get(number):
        for unit in part.units().values():
            ins, outs = [p.name for p in unit if p.type == "input"], [p.name for p in unit if p.type == "output"]
            if not ins and not outs:
                continue
            op_, _, schmitt = op.partition("_")
            name = f"{op_}{len(ins) if len(ins) > 2 else ''}{'_schmitt' if schmitt else ''}"
            if len(outs) != 1 or name not in CHIPS or len(chip(name).ins) != len(ins):
                return None
            model.append(("LOGIC", vcc[0].name, gnd[0].name, ins, outs, name))
    elif not few and (type_ := f"CD{number}" if family == "4" else f"74HC{number}") in _CHIPS:
        order = {n: legs.get(str(i + 1)) for i, n in enumerate(_CHIPS[type_][1].split())}
        net = chip(type_)
        kinds = [(net.ins, ("input",)), (net.outs, ("output", "bidirectional")), (["VCC"], ("power_in",)), (["GND"], ("ground",))]
        if len(order) != len(legs) or any(order[n] is None or order[n].type not in types for names, types in kinds for n in names):
            return None
        model.append(("LOGIC", vcc[0].name, gnd[0].name, [order[n].name for n in net.ins], [order[n].name for n in net.outs], type_))
    if not model:
        return None
    lo, hi, top, amps = FAMILIES[family]
    return Known({"v_min": lo, "v_max": hi, "v_abs_max": top, "amps": amps}, dict(SUPPLY), [("LOAD", vcc[0].name, gnd[0].name, "$amps", "$v_min", "$v_max", "$v_abs_max"), *model],
                 {"amps": f"the current it uses ({amps * 1000:g} mA)"} if family in ("LS", "") else {})


KINDS = {"Transistor_BJT": bjt, "Transistor_FET": fet, "Diode": diode, "Diode_Bridge": bridge, "Triac_Thyristor": thyristor, "Isolator": opto, "Amplifier_Operational": opamp, "Comparator": comparator,
         "Timer": timer, "Regulator_Linear": regulator, "74xx": logic, "74xGxx": logic, "4xxx": logic}
MORE = ("modules", "power", "passive", "semis", "logic", "chips", "drivers", "signals")     # behaviour_modules.py and so on, each with a KINDS of its own


@functools.lru_cache(maxsize=1)
def _kinds() -> dict[str, list]:
    """What to try for the parts of each library, in order."""
    out = {lib: [make] for lib, make in KINDS.items()}
    for name in MORE:
        for lib, makes in importlib.import_module(f".behaviour_{name}", __package__).KINDS.items():
            out.setdefault(lib, []).extend(makes)
    return out
