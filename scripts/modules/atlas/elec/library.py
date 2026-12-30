"""Devices: symbol, pin types, limits, electrical behaviour, wiring picture and footprint.

Symbol coordinates are in grid units (1 = 2.54 mm), y up. A pin's position is where a wire attaches,
and `out` is the direction a wire leaves it.
Behaviour is a list of elements the solver understands (see solve.py); "$x" reads a property.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field, replace

from ..doc import CommandError, real

DIRS = {"L": (-1, 0), "R": (1, 0), "U": (0, 1), "D": (0, -1)}
PIN_TYPES = ("power_in", "power_out", "ground", "input", "output", "bidirectional", "passive", "open_collector",
             "analog", "no_connect")


@dataclass
class Pin:
    name: str
    num: str
    type: str
    x: float
    y: float
    out: str
    length: float = 1.0
    show_name: bool = True
    can: tuple = ()     # jobs the pin can do; empty when nobody has said
    code: str = ""      # what a program calls it
    note: str = ""
    boot: dict | None = None      # the level the board needs here as it starts, and what happens otherwise
    reserved: str = ""            # what on the board already uses the pin
    reserved_when: str = ""       # the yes/no property that says this board has it; empty means always
    optional: bool = False        # fine to leave unwired
    takes_power: bool = False     # a supply pin that can power the board instead, if nothing else does
    drive_max: float = 0          # amps a very weak output can give before its voltage drops; 0 for ordinary pins
    pull_min: float = 0           # ohms; a smaller pull-up or pull-down overpowers the pin


@dataclass
class Device:
    type: str
    title: str
    ref: str
    pins: list[Pin]
    art: list = field(default_factory=list)
    props: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    model: list = field(default_factory=list)
    footprint: str | None = None
    module: dict | None = None
    source: str = ""
    category: str = "Other"
    value_prop: str | None = None
    board: dict | None = None     # how to compile for it, when it comes from a board pack
    pieces: list = field(default_factory=list)     # (x0, y0, x1, y1, letter) for a chip drawn in several places
    assumed: dict = field(default_factory=dict)    # what an importer had to assume, by property

    def pin(self, name: str) -> Pin | None:
        return next((p for p in self.pins if p.name == name or p.num == name), None)

    @property
    def bbox(self):
        xs = [p.x for p in self.pins] + [x for a in self.art for x in _xs(a)]
        ys = [p.y for p in self.pins] + [y for a in self.art for y in _ys(a)]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def body(self):
        xs, ys = [x for a in self.art for x in _xs(a)], [y for a in self.art for y in _ys(a)]
        if not xs:
            return self.bbox
        return min(xs), min(ys), max(xs), max(ys)


def _xs(a):
    if a[0] in ("line", "poly"):
        return [p[0] for p in a[1]]
    if a[0] in ("circle", "arc"):
        return [a[1] - a[3], a[1] + a[3]]
    return []


def _ys(a):
    if a[0] in ("line", "poly"):
        return [p[1] for p in a[1]]
    if a[0] in ("circle", "arc"):
        return [a[2] - a[3], a[2] + a[3]]
    return []


def two_pin(a="1", b="2", types=("passive", "passive"), half=2.0, names=False):
    return [Pin(a, "1", types[0], -half, 0, "L", half - 1, names), Pin(b, "2", types[1], half, 0, "R", half - 1, names)]


def box(left=(), right=(), top=(), bottom=(), width=None, pitch=1.0):
    """An IC-style rectangle. Pins are (name, num, type); None leaves a gap."""
    n = max(len(left), len(right), 1)
    longest = max([len(p[0]) for p in (*left, *right) if p] + [3])
    w = width or max(4, 2 * round((longest * 1.15 + 2) / 2), len(top) * 2 + 2, len(bottom) * 2 + 2)
    w += w % 2
    h = (n + 1) * pitch
    x0, y1 = -w / 2, h // 2 + (h % 2 and 1)
    y0 = y1 - h
    pins = []
    for side, x, out in ((left, x0 - 1, "L"), (right, x0 + w + 1, "R")):
        for i, p in enumerate(side):
            if p:
                pins.append(Pin(p[0], p[1], p[2], x, y1 - (i + 1) * pitch, out))
    for side, y, out in ((top, y1 + 1, "U"), (bottom, y0 - 1, "D")):
        for i, p in enumerate(side):
            if p:
                pins.append(Pin(p[0], p[1], p[2], -(len(side) - 1) + 2 * i, y, out))
    return pins, [("poly", [(x0, y0), (x0 + w, y0), (x0 + w, y1), (x0, y1)], "body")]


L = "line"
RES = [("poly", [(-1, -.4), (1, -.4), (1, .4), (-1, .4)], "body")]
CAP = [(L, [(-.2, -.8), (-.2, .8)], 2.5), (L, [(.2, -.8), (.2, .8)], 2.5), (L, [(-1, 0), (-.2, 0)]), (L, [(.2, 0), (1, 0)])]
DIODE = [("poly", [(-.6, -.7), (-.6, .7), (.6, 0)], "solid"), (L, [(.6, -.7), (.6, .7)], 2), (L, [(-1, 0), (-.6, 0)]), (L, [(.6, 0), (1, 0)])]
ARROWS = [(L, [(-.1, 1.0), (.5, 1.7)]), (L, [(.5, 1.7), (.45, 1.35)]), (L, [(.5, 1.7), (.17, 1.6)]),
          (L, [(.5, .8), (1.1, 1.5)]), (L, [(1.1, 1.5), (1.05, 1.15)]), (L, [(1.1, 1.5), (.77, 1.4)])]
BATT = [(L, [(-.5, -1), (-.5, 1)], 2), (L, [(-.2, -.5), (-.2, .5)], 4), (L, [(.2, -1), (.2, 1)], 2), (L, [(.5, -.5), (.5, .5)], 4),
        (L, [(-1, 0), (-.5, 0)]), (L, [(.5, 0), (1, 0)]), ("text", -1.1, .7, "+", .9)]
ROUND = [("circle", 0, 0, 1, "body")]

DEVICES: dict[str, Device] = {}


def add(type, title, ref, pins, art=(), category="Other", value=None, **kw):
    DEVICES[type] = Device(type, title, ref, list(pins), list(art), category=category, value_prop=value, **kw)


add("R", "Resistor", "R", two_pin(), RES, "Passive", "ohms", props={"ohms": 1000.0, "watts": 0.125},
    units={"ohms": "Ω", "watts": "W"}, model=[("R", "1", "2", "$ohms", {"p_max": "$watts"})], footprint="R_0805",
    module={"kind": "resistor", "size": (16, 5), "pins": {"1": (0, 2.5), "2": (16, 2.5)}})
add("C", "Capacitor", "C", two_pin(), CAP, "Passive", "farads", props={"farads": 1e-7, "volts_max": 50.0},
    units={"farads": "F", "volts_max": "V"}, model=[("OPEN", "1", "2", {"v_max": "$volts_max"})], footprint="C_0805",
    module={"kind": "ceramic", "size": (8, 8), "pins": {"1": (1.5, 0), "2": (6.5, 0)}})
add("CP", "Electrolytic capacitor", "C", two_pin("+", "-"), CAP + [("text", -.9, .55, "+", .8)], "Passive", "farads",
    props={"farads": 4.7e-5, "volts_max": 25.0}, units={"farads": "F", "volts_max": "V"},
    model=[("OPEN", "+", "-", {"v_max": "$volts_max", "polar": True})], footprint="CP_Radial_5.0_2.0",
    module={"kind": "electrolytic", "size": (9, 9), "pins": {"+": (2.5, 0), "-": (6.5, 0)}})
add("L", "Inductor", "L", two_pin(), [("arc", x, 0, .5, 0, 180) for x in (-.5, .5)] , "Passive", "henries",
    props={"henries": 1e-5, "dcr": 0.05, "amps_max": 1.0}, units={"henries": "H", "dcr": "Ω", "amps_max": "A"},
    model=[("R", "1", "2", "$dcr", {"i_max": "$amps_max"})], footprint="L_1210")
add("FUSE", "Fuse", "F", two_pin(), RES + [(L, [(-1, 0), (1, 0)])], "Passive", "amps",
    props={"amps": 1.0, "ohms": 0.05}, units={"amps": "A", "ohms": "Ω"}, model=[("FUSE", "1", "2", "$ohms", "$amps")],
    footprint="Fuse_1206", module={"kind": "fuse", "size": (22, 6), "pins": {"1": (0, 3), "2": (22, 3)}})
add("D", "Diode", "D", two_pin("A", "K"), DIODE, "Semiconductor", None,
    props={"part": "1N4007", "vf": 0.9, "i_ref": 1.0, "amps_max": 1.0, "v_reverse_max": 1000.0},
    units={"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"},
    model=[("D", "A", "K", "$vf", "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max"})], footprint="DO-41_10.16",
    module={"kind": "diode", "size": (14, 5), "pins": {"A": (0, 2.5), "K": (14, 2.5)}})
add("LED", "LED", "D", two_pin("A", "K"), DIODE + ARROWS, "Semiconductor", "color",
    props={"color": "green", "vf": 2.1, "i_ref": 0.02, "amps_max": 0.03, "v_reverse_max": 5.0},
    units={"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"},
    model=[("D", "A", "K", "$vf", "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max", "light": 0.001})],
    footprint="LED_0805", module={"kind": "led", "size": (8, 12), "pins": {"A": (2, 0), "K": (6, 0)}})
add("BATTERY", "Battery", "BT", two_pin("+", "-", ("power_out", "ground"), names=False), BATT, "Source", "volts",
    props={"volts": 9.0, "r_internal": 0.5, "amps_max": 2.0, "capacity_mah": 550.0, "charge": 100.0, "chemistry": "steady"},
    units={"volts": "V", "r_internal": "Ω", "amps_max": "A", "capacity_mah": "mAh", "charge": "%"},
    model=[("V", "+", "-", "$volts", "$r_internal", {"i_max": "$amps_max"})],
    module={"kind": "battery", "size": (48, 26), "pins": {"+": (48, 18), "-": (48, 8)}})
add("SUPPLY", "DC supply", "PS", two_pin("+", "-", ("power_out", "ground")),
    ROUND + [("text", -.5, 0, "+", .9), ("text", .5, 0, "–", .9)], "Source", "volts",
    props={"volts": 12.0, "r_internal": 0.05, "amps_max": 2.0}, units={"volts": "V", "r_internal": "Ω", "amps_max": "A"},
    model=[("V", "+", "-", "$volts", "$r_internal", {"i_max": "$amps_max"})],
    module={"kind": "supply", "size": (52, 32), "pins": {"+": (52, 22), "-": (52, 10)}})
add("PV", "Solar panel", "PV", two_pin("+", "-", ("power_out", "ground")),
    [("poly", [(-1, -1), (1, -1), (1, 1), (-1, 1)], "body"), (L, [(-1, 1), (0, .2)]), (L, [(1, 1), (0, .2)]),
     (L, [(-1.7, 2.2), (-.9, 1.4)]), (L, [(-.9, 1.4), (-1.3, 1.45)]), (L, [(-.9, 1.4), (-.95, 1.8)]), ("text", -.6, -.55, "+", .8)],
    "Source", None, props={"part": "20 W panel", "voc": 21.6, "isc": 1.2, "vmp": 17.5, "imp": 1.14, "sun": 1.0},
    units={"voc": "V", "isc": "A", "vmp": "V", "imp": "A", "sun": "× full sun"},
    model=[("PV", "+", "-", "$voc", "$isc", "$vmp", "$imp", "$sun")],
    module={"kind": "pv", "size": (46, 68), "pins": {"+": (46, 60), "-": (46, 10)}})
add("SWITCH", "Switch", "SW", two_pin(), [("circle", -.9, 0, .12, None), ("circle", .9, 0, .12, None), (L, [(-.8, .1), (.8, .75)])],
    "Input", None, props={"closed": True}, model=[("SW", "1", "2", "$closed")],
    module={"kind": "switch", "size": (14, 9), "pins": {"1": (0, 4.5), "2": (14, 4.5)}}, footprint="SW_Tactile_6x6")
add("POT", "Potentiometer", "RV", [Pin("1", "1", "passive", -2, 0, "L", 1, False), Pin("3", "3", "passive", 2, 0, "R", 1, False), Pin("W", "2", "passive", 0, -2, "D", 1.1, False)],
    RES + [(L, [(0, -.9), (0, -.45)], 1), ("poly", [(-.2, -.75), (.2, -.75), (0, -.42)], "solid")], "Input", "ohms",
    props={"ohms": 10000.0, "position": 0.5}, units={"ohms": "Ω"},
    model=[("POT", "1", "W", "3", "$ohms", "$position")], footprint="Pot_3362P",
    module={"kind": "pot", "size": (12, 12), "pins": {"1": (2, 0), "W": (6, 0), "3": (10, 0)}})
add("MOTOR", "DC motor", "M", two_pin("+", "-"), ROUND + [("text", 0, 0, "M", 1.0)], "Load", None,
    props={"v_min": 3.0, "volts": 12.0, "v_max": 14.0, "ohms": 6.0, "amps_run": 0.35, "stall": False},
    units={"v_min": "V", "volts": "V", "v_max": "V", "ohms": "Ω", "amps_run": "A"},
    model=[("MOTOR", "+", "-", "$volts", "$ohms", "$amps_run", {"v_min": "$v_min", "v_max": "$v_max", "stall": "$stall"})],
    module={"kind": "motor", "size": (34, 24), "pins": {"+": (0, 16), "-": (0, 8)}})
add("LAMP", "Lamp / resistive load", "LD", two_pin(), ROUND + [(L, [(-.7, -.7), (.7, .7)]), (L, [(-.7, .7), (.7, -.7)])], "Load", "ohms",
    props={"ohms": 15.0, "watts": 25.0}, units={"ohms": "Ω", "watts": "W"},
    model=[("R", "1", "2", "$ohms", {"p_max": "$watts"})],
    module={"kind": "load", "size": (18, 40), "pins": {"1": (9, 40), "2": (9, 0)}})
_p, _a = box([("V+", "1", "power_in")], [], bottom=[("GND", "2", "ground")], width=6)
add("DEVICE", "Generic powered device", "X", _p, _a, "Load", None,
    props={"part": "Device", "v_min": 9.0, "v_max": 11.0, "v_abs_max": 14.0, "amps": 0.2},
    units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"},
    model=[("LOAD", "V+", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max")],
    module={"kind": "generic", "size": (30, 22), "pins": {"V+": (0, 15), "GND": (0, 7)}})
add("NMOS", "N-channel MOSFET", "Q",
    [Pin("G", "1", "input", -2, 0, "L", 1.3, False), Pin("D", "3", "passive", 1, 2, "U", 1.2, False), Pin("S", "2", "passive", 1, -2, "D", 1.2, False)],
    [("circle", .3, 0, 1.25, "body"), (L, [(-.7, -.7), (-.7, .7)], 2), (L, [(-.35, -.9), (-.35, -.45)], 2), (L, [(-.35, -.22), (-.35, .22)], 2),
     (L, [(-.35, .45), (-.35, .9)], 2), (L, [(-.35, .68), (1, .68), (1, .9)]), (L, [(-.35, -.68), (1, -.68), (1, -.9)]),
     (L, [(-.35, 0), (1, 0), (1, -.68)]), ("poly", [(-.35, 0), (.1, .2), (.1, -.2)], "solid")], "Semiconductor", None,
    props={"part": "AO3400A", "v_gs_th": 1.45, "v_gs_on": 2.5, "r_on": 0.048, "amps_max": 5.8, "v_ds_max": 30.0, "v_gs_max": 12.0, "theta_ja": 125.0},
    units={"theta_ja": "°C/W", "v_gs_th": "V", "v_gs_on": "V", "r_on": "Ω", "amps_max": "A", "v_ds_max": "V", "v_gs_max": "V"},
    model=[("NMOS", "G", "D", "S", "$v_gs_th", "$v_gs_on", "$r_on", {"i_max": "$amps_max", "v_ds": "$v_ds_max", "v_gs": "$v_gs_max", "theta": "$theta_ja"})],
    footprint="SOT-23")
add("NPN", "NPN transistor", "Q",
    [Pin("B", "2", "input", -2, 0, "L", 1.4, False), Pin("C", "3", "passive", 1, 2, "U", 1.1, False), Pin("E", "1", "passive", 1, -2, "D", 1.1, False)],
    [("circle", .3, 0, 1.25, "body"), (L, [(-.6, -.8), (-.6, .8)], 2.5), (L, [(-.6, .3), (1, .95)]), (L, [(-.6, -.3), (1, -.95)]),
     ("poly", [(.85, -.89), (.35, -.92), (.55, -.5)], "solid")], "Semiconductor", None,
    props={"part": "2N3904", "beta": 100.0, "amps_max": 0.2, "v_ce_max": 40.0, "theta_ja": 200.0}, units={"amps_max": "A", "v_ce_max": "V", "theta_ja": "°C/W"},
    model=[("NPN", "B", "C", "E", "$beta", {"i_max": "$amps_max", "v_ce": "$v_ce_max", "theta": "$theta_ja"})], footprint="TO-92_Wide")
add("OPAMP", "Op-amp", "U",
    [Pin("+", "3", "analog", -3, 1, "L", 1, False), Pin("-", "2", "analog", -3, -1, "L", 1, False), Pin("OUT", "1", "output", 3, 0, "R", 1, False),
     Pin("V+", "8", "power_in", 0, 2, "U", 1, False), Pin("V-", "4", "ground", 0, -2, "D", 1, False)],
    [("poly", [(-2, -2), (-2, 2), (2, 0)], "body"), ("text", -1.4, 1, "+", .9), ("text", -1.4, -1, "–", .9)], "Integrated circuit", None,
    props={"part": "LMV358", "v_min": 2.7, "v_max": 5.5, "v_abs_max": 5.75, "amps": 0.0002},
    units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"},
    model=[("LOAD", "V+", "V-", "$amps", "$v_min", "$v_max", "$v_abs_max"), ("OPAMP", "+", "-", "OUT", "V+", "V-")], footprint="SOIC-8",
    source="https://www.ti.com/lit/ds/symlink/lmv358.pdf")
_p, _a = box([("IN", "3", "power_in")], [("OUT", "2", "power_out")], bottom=[("GND", "1", "ground")], width=6)
add("LDO", "Linear regulator", "U", _p, _a, "Power", None,
    props={"part": "NCP1117-5.0", "volts": 5.0, "dropout": 1.2, "amps_max": 1.0, "v_in_max": 20.0, "iq": 0.006, "theta_ja": 67.0},
    units={"volts": "V", "dropout": "V", "amps_max": "A", "v_in_max": "V", "iq": "A", "theta_ja": "°C/W"},
    model=[("REG", "IN", "OUT", "GND", "$volts", "$dropout", "$amps_max", {"v_in_max": "$v_in_max", "iq": "$iq", "theta": "$theta_ja"})],
    footprint="SOT-223", module={"kind": "to220", "size": (14, 16), "pins": {"IN": (3, 0), "GND": (7, 0), "OUT": (11, 0)}})
_p, _a = box([("IN+", "1", "power_in"), ("IN-", "2", "ground")], [("OUT+", "3", "power_out"), ("OUT-", "4", "ground")], width=8)
add("BUCK", "Step-down converter module", "U", _p, _a, "Power", None,
    props={"part": "LM2596 module", "volts": 5.0, "dropout": 1.5, "amps_max": 2.0, "v_in_max": 40.0, "iq": 0.005, "efficiency": 0.85},
    units={"volts": "V", "dropout": "V", "amps_max": "A", "v_in_max": "V", "iq": "A"},
    model=[("REG", "IN+", "OUT+", "IN-", "$volts", "$dropout", "$amps_max",
            {"v_in_max": "$v_in_max", "iq": "$iq", "eff": "$efficiency"}), ("R", "IN-", "OUT-", 0.001, {})],
    module={"kind": "pcb", "size": (43, 21), "color": "#1f5fa8", "pins": {"IN+": (0, 17), "IN-": (0, 4), "OUT+": (43, 17), "OUT-": (43, 4)},
            "chips": [(14, 6, 11, 9, "LM2596"), (28, 5, 11, 11, "47µH")]})
_p, _a = box([("VIN+", "3", "analog"), ("VIN-", "4", "analog")], [("OUT", "1", "output")], top=[("V+", "5", "power_in")], bottom=[("GND", "2", "ground")], width=8)
add("INA169", "High-side current monitor", "U", _p, _a, "Integrated circuit", None,
    props={"part": "INA169", "v_min": 2.7, "v_max": 60.0, "v_abs_max": 75.0, "amps": 6e-5, "gm": 0.001, "v_cm_abs": 75.0},
    units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A", "gm": "A/V"},
    model=[("LOAD", "V+", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"),
           ("GM", "VIN+", "VIN-", "V+", "OUT", "GND", "$gm", {"v_cm_abs": "$v_cm_abs"})], footprint="SOT-23-5",
    source="https://www.ti.com/lit/ds/symlink/ina169.pdf")
_p, _a = box([("VIN+", "1", "analog"), ("VIN-", "2", "analog")], [("VCC", "3", "power_in"), ("GND", "4", "ground"), ("VOUT", "5", "output")], width=8, pitch=2)
add("INA169_BREAKOUT", "INA169 current sensor board", "U", _p, _a, "Module", None,
    props={"part": "INA169 breakout", "shunt": 0.1, "r_load": 10000.0, "v_min": 2.7, "v_max": 60.0, "v_abs_max": 75.0, "amps": 6e-5,
           "amps_max": 5.0}, units={"shunt": "Ω", "r_load": "Ω", "v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A", "amps_max": "A"},
    model=[("R", "VIN+", "VIN-", "$shunt", {"i_max": "$amps_max"}), ("R", "VOUT", "GND", "$r_load", {}),
           ("LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"),
           ("GM", "VIN+", "VIN-", "VCC", "VOUT", "GND", 0.001, {"v_cm_abs": 75.0})],
    module={"kind": "pcb", "size": (26, 24), "color": "#1d3f73", "pins": {"VIN+": (0, 14), "VIN-": (0, 9), "VCC": (26, 18), "GND": (26, 14), "VOUT": (26, 10)},
            "chips": [(9, 1.6, 7, 4, "R100"), (17.2, 3, 3.4, 3.4, "")], "terminals": [(0, 6.5, 7, 10)]},
    source="https://www.adafruit.com/product/1164")
_p, _a = box([("VCC", "1", "analog"), ("GND", "2", "ground")], [("S", "3", "output"), ("+", "4", "no_connect"), ("-", "5", "ground")], width=6, pitch=1)
add("F031-06", "Voltage sensor board (0–25 V)", "U", _p, _a, "Module", None,
    props={"part": "F031-06", "r_top": 30000.0, "r_bottom": 7500.0, "v_max": 25.0}, units={"r_top": "Ω", "r_bottom": "Ω", "v_max": "V"},
    model=[("R", "VCC", "S", "$r_top", {}), ("R", "S", "-", "$r_bottom", {}), ("R", "GND", "-", 0.001, {}), ("LIMIT", "VCC", "GND", "$v_max")],
    module={"kind": "pcb", "size": (27, 14), "color": "#25477f", "pins": {"VCC": (0, 10), "GND": (0, 4), "S": (27, 11), "+": (27, 7), "-": (27, 3)},
            "terminals": [(0, 1, 7.5, 12)], "chips": [(14.5, 4, 6.4, 3.6, "0–25V")]})

_p, _a = box([("VCC", "7", "power_in"), ("AVCC", "20", "power_in"), ("AREF", "21", "analog"), ("GND", "8", "ground"), ("AGND", "22", "ground"), None,
              ("RESET", "1", "input"), ("XTAL1", "9", "analog"), ("XTAL2", "10", "analog"), None,
              *[(f"PC{i}", str(23 + i), "bidirectional") for i in range(6)]],
             [*[(f"PB{i}", str(14 + i), "bidirectional") for i in range(6)], None,
              *[(f"PD{i}", str(n), "bidirectional") for i, n in enumerate((2, 3, 4, 5, 6, 11, 12, 13))]], width=12)
add("ATMEGA328P", "ATmega328P microcontroller", "U", _p, _a, "Integrated circuit", None,
    props={"part": "ATmega328P-PU", "v_min": 4.5, "v_max": 5.5, "v_abs_max": 6.0, "amps": 0.012, "pins": {}, "io_amps_rec": 0.02, "io_amps_max": 0.04},
    units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"},
    model=[("LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"), ("R", "GND", "AGND", 0.1, {}),
           ("LOAD", "AVCC", "AGND", 0.0002, "$v_min", "$v_max", "$v_abs_max"),
           ("MCU", "VCC", "GND", [*[f"PC{i}" for i in range(6)], *[f"PB{i}" for i in range(6)], *[f"PD{i}" for i in range(8)]], "$pins")],
    footprint="DIP-28_7.62", source="https://ww1.microchip.com/downloads/en/DeviceDoc/Atmel-7810-Automotive-Microcontrollers-ATmega328P_Datasheet.pdf")
add("CRYSTAL", "Crystal", "Y", two_pin(), [("poly", [(-.35, -.8), (.35, -.8), (.35, .8), (-.35, .8)], "body"), (L, [(-.65, -.8), (-.65, .8)], 2),
    (L, [(.65, -.8), (.65, .8)], 2), (L, [(-1, 0), (-.65, 0)]), (L, [(.65, 0), (1, 0)])], "Passive", "hertz",
    props={"hertz": 1.6e7}, units={"hertz": "Hz"}, model=[], footprint="Crystal_HC49")
_p, _a = box([("VCC", "1", "power_in"), ("GND", "2", "ground"), ("SCL", "3", "input"), ("SDA", "4", "bidirectional")], [], width=8)
add("OLED", "0.96\" I²C display", "DS", _p, _a, "Module", None, props={"part": "SSD1306 module", "v_min": 3.0, "v_max": 5.5, "v_abs_max": 6.0, "amps": 0.02},
    units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"},
    model=[("LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"), ("R", "SCL", "VCC", 4700.0, {}), ("R", "SDA", "VCC", 4700.0, {})],
    module={"kind": "oled", "size": (27, 27), "color": "#14233f", "pins": {"GND": (9.7, 27), "VCC": (12.2, 27), "SCL": (14.8, 27), "SDA": (17.3, 27)}},
    footprint="PinHeader_1x04")
_p, _a = box([("VCC", "2", "power_in"), ("GND", "1", "ground"), ("SIG", "3", "input")], [], width=6)
add("SERVO", "Hobby servo", "M", _p, _a, "Load", None, props={"part": "SG90", "v_min": 4.8, "v_max": 6.0, "v_abs_max": 7.2, "amps": 0.25},
    units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}, model=[("LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max")],
    module={"kind": "servo", "size": (32, 24), "pins": {"GND": (0, 8), "VCC": (0, 12), "SIG": (0, 16)}}, footprint="PinHeader_1x03")


def _connector(n: int, kind: str) -> Device:
    pins = [Pin(str(i + 1), str(i + 1), "passive", 2, (n - 1) // 2 - i, "R", 1) for i in range(n)]
    top = (n - 1) // 2 + 1
    art = [("poly", [(-1, top - n - 1), (1, top - n - 1), (1, top), (-1, top)], "body")]
    art += [("circle", .55, p.y, .22, None) for p in pins]
    if kind == "TERMINAL":
        return Device(f"TERMINAL_{n}", f"Screw terminal, {n} way", "J", pins, art, category="Connector", props={"amps_max": 10.0}, units={"amps_max": "A"},
                      footprint=f"TerminalBlock_5.08_{n}", module={"kind": "terminal", "size": (5.08 * n, 10), "ways": n,
                                                                  "pins": {str(i + 1): (2.54 + 5.08 * i, 0) for i in range(n)}})
    return Device(f"HEADER_{n}", f"Pin header, 1×{n}", "J", pins, art, category="Connector", props={"amps_max": 3.0}, units={"amps_max": "A"},
                  footprint=f"PinHeader_1x{n:02d}", module={"kind": "header", "size": (2.54 * n, 2.54), "ways": n,
                                                           "pins": {str(i + 1): (1.27 + 2.54 * i, 1.27) for i in range(n)}})


for _n in (2, 3, 4):
    DEVICES[f"TERMINAL_{_n}"] = _connector(_n, "TERMINAL")
for _n in (1, 2, 3, 4, 5, 6, 8, 10):
    DEVICES[f"HEADER_{_n}"] = _connector(_n, "HEADER")


from . import parts  # noqa: E402, F401  the rest of the catalogue adds itself

KNOWN_PROPS = {k for d in DEVICES.values() for k in d.props}
WAVES = parts.WAVES


def device(circuit: dict, type_: str) -> Device | None:
    return custom(circuit["devices"][type_], type_) if type_ in circuit.get("devices", {}) else DEVICES.get(type_)


def drawn(dev: Device, how: dict) -> Device:
    """The same device with another app's drawing of it: where its pins are, its lines and its pieces."""
    pins = []
    for p in dev.pins:
        x, y, out, length, named = how["pins"][p.name]
        pins.append(replace(p, x=x, y=y, out=out, length=length, show_name=named))
    return replace(dev, pins=pins, art=[tuple(a) for a in how["art"]], pieces=how.get("pieces", []))


def custom(spec: dict, type_: str) -> Device:
    from .footprints import bring
    side = {"left": [], "right": [], "top": [], "bottom": []}
    for i, p in enumerate(spec["pins"]):
        side[p.get("side", "left")].append((p["name"], str(p.get("num", i + 1)), p.get("type", "passive")))
    pins, art = box(side["left"], side["right"], side["top"], side["bottom"])
    names = [p.name for p in pins]
    half = (len(names) + 1) // 2
    h = max(half, 2) * 5 + 4
    mod_pins = {n: ((0 if i < half else 34), h - 5 - 5 * (i % half)) for i, n in enumerate(names)}
    dev = Device(type_, spec.get("title", type_), spec.get("ref", "U"), pins, art, dict(spec.get("props", {})), spec.get("units", {}),
                  [tuple(m) for m in spec.get("model", [])], bring(fp) if isinstance(fp := spec.get("footprint"), dict) else fp,
                  {"kind": "pcb", "size": (34, h), "color": "#2b3a55", "pins": mod_pins, "chips": [(9, 4, 16, h - 8, spec.get("title", type_)[:12])]},
                  spec.get("source", ""), spec.get("category", "Custom"), assumed=spec.get("assumed", {}))
    if spec.get("board"):
        dev.board = {**spec["board"], "limits": {}}
        for p in spec["pins"]:
            q = dev.pin(p["name"])
            q.can, q.code, q.note, q.optional, q.takes_power = tuple(p.get("can", ())), p.get("code", ""), p.get("note", ""), p.get("optional", False), p.get("takes_power", False)
    return drawn(dev, spec["drawn"]) if spec.get("drawn") else dev


# How a part is used, as opposed to what it is: changing these leaves it the same part.
USAGE = {"part", "color", "pins", "usb", "sun", "closed", "position", "stall", "amps"}
NCP1117 = {1.5: "NCP1117-1.5", 1.8: "NCP1117-1.8", 2.0: "NCP1117-2.0", 2.5: "NCP1117-2.5", 2.85: "NCP1117-2.85", 3.3: "NCP1117-3.3", 5.0: "NCP1117-5.0",
           12.0: "NCP1117-12"}


def props_of(dev: Device, sym: dict) -> dict:
    p = {**copy.deepcopy(dev.props), **sym.get("props", {})}
    if "part" in p:
        p["part"] = _part_name(dev, p)
    return p


def _part_name(dev: Device, p: dict) -> str:
    """The part these values belong to. A library part with other ratings is no longer that part, so it goes by its plain title."""
    named = dev.type == "LDO" and p["part"] in NCP1117.values()
    if not named and p["part"] != dev.props["part"] or dev.type == "DEVICE":
        return p["part"]
    usage = USAGE | {"LDO": {"volts"}, "BUCK": {"volts"}, "PV": {"voc", "isc", "vmp", "imp"}}.get(dev.type, set())
    if any(p[k] != v for k, v in dev.props.items() if k not in usage):
        return dev.title
    if dev.type == "PV":
        return f"{p['vmp'] * p['imp']:.0f} W panel"
    return NCP1117.get(p["volts"], dev.title) if named else p["part"]


# element: how many pins it takes, then how many values
ELEMENTS = {"R": (2, 1), "OPEN": (2, 0), "LIMIT": (2, 1), "FUSE": (2, 2), "SW": (2, 1), "POT": (3, 2), "V": (2, 2), "USB": (2, 1), "PV": (2, 5), "D": (2, 2),
            "LOAD": (2, 4), "MOTOR": (2, 3), "REG": (3, 3), "REGFB": (4, 3), "NMOS": (3, 3), "NPN": (3, 1), "OPAMP": (5, 0), "GM": (5, 1), "MCU": (2, 2),
            "PNP": (3, 1), "PMOS": (3, 3), "NJFET": (3, 2), "PJFET": (3, 2), "IGBT": (3, 4), "ZENER": (2, 2), "SCR": (3, 2), "OPTO": (4, 3), "I": (2, 1), "WAVE": (2, 2), "CTRL": (4, 1),
            "RELAY": (5, 2), "TLINE": (4, 2), "NTC": (2, 3), "LDR": (2, 3), "MOV": (2, 1), "COMP": (5, 0), "TIMER": (8, 0), "XFMR": (4, 5), "XFMR_CT": (5, 5), "LOGIC": (2, 3)}
ANY_SIGN = {"offset", "gain", "celsius"}
ZERO_OK = {"ohms", "dcr", "r_internal", "iq", "dropout", "sun", "position", "v_min", "amps", "amps_run", "r_top", "r_bottom", "lux", "volts_peak", "mod_depth", "coupling", "head", "foot", "charge"}
AT_MOST = {"position": 1, "efficiency": 1, "duty": 1, "coupling": 1, "mod_depth": 1, "charge": 100}
IN_ORDER = [("v_min", "v_max"), ("v_max", "v_abs_max"), ("v_gs_th", "v_gs_on"), ("vmp", "voc"), ("imp", "isc"), ("io_amps_rec", "io_amps_max")]
PIN_MODES = ("input", "pullup", "high", "low")
YES_NO = {"true": True, "yes": True, "on": True, "closed": True, "1": True, "false": False, "no": False, "off": False, "open": False, "0": False}


def inner(model) -> list[str]:
    """The points inside a part, which its model names with a star: *gate. They have no pin, so nothing outside can reach them."""
    flat = lambda xs: (y for x in xs for y in (flat(x) if isinstance(x, (list, tuple)) else (x,)))
    return list(dict.fromkeys(x for x in flat(model) if isinstance(x, str) and re.fullmatch(r"\*\w+", x)))


def read_props(dev: Device, now: dict, changes: dict) -> dict:
    """The changes in the units the solver uses, or a refusal if the part could not have those values."""
    out = {}
    for k, v in changes.items():
        if k not in dev.props:
            raise CommandError(f"{dev.title} has no property {k!r}; it has {', '.join(dev.props) or 'none'}")
        base = dev.props[k]
        if isinstance(base, bool):
            out[k] = v if isinstance(v, bool) else YES_NO.get(str(v).strip().lower())
            if out[k] is None:
                raise CommandError(f"{k} must be true or false, not {v!r}")
        elif isinstance(base, dict):
            out[k] = _pin_modes(dev, v) if k == "pins" else v
        elif isinstance(base, str):
            if not isinstance(v, str):
                raise CommandError(f"{k} must be text, not {v!r}")
            if k == "wave" and v not in WAVES:
                raise CommandError(f"wave can be {', '.join(WAVES)}, not {v!r}")
            if k == "chemistry" and v not in cells.KINDS:
                raise CommandError(f"chemistry can be {', '.join(cells.KINDS)}, not {v!r}")
            if k == "bits" and not re.fullmatch(r"[01 ]*[01][01 ]*", v):
                raise CommandError(f"bits must be 0s and 1s, such as 01101, not {v!r}")
            out[k] = v
        elif k in ANY_SIGN:
            out[k] = real(parse_value(v), k)
        else:
            zero = k in ZERO_OK and not (k == "amps" and dev.type == "FUSE")
            out[k] = real(parse_value(v), k, least=0 if zero else None, over=None if zero else 0, most=AT_MOST.get(k))
    full = {**dev.props, **now, **out}
    for low, high in IN_ORDER:
        if low in full and high in full and full[low] > full[high]:
            raise CommandError(f"{low} ({full[low]:g}) can't be above {high} ({full[high]:g})")
    made = next((v for v, name in NCP1117.items() if name == out.get("part")), None)
    if dev.type == "LDO" and made is not None and made != full["volts"]:
        raise CommandError(f"an {out['part']} gives {made:g} V, but volts is {full['volts']:g}; change volts and the name follows")
    for low, high in (("vmp", "voc"), ("imp", "isc"), ("v_gs_th", "v_gs_on")):
        if low in full and full[low] == full.get(high):
            raise CommandError(f"{low} must be below {high}; both are {full[low]:g}")
    return out


def _pin_modes(dev: Device, modes) -> dict:
    allowed = {p for m in dev.model if m[0] == "MCU" for p in m[3]}
    if not isinstance(modes, dict):
        raise CommandError(f"pins must look like {{\"D9\": \"high\"}}, not {modes!r}")
    out = {}
    for pin, mode in modes.items():
        if pin not in allowed:
            raise CommandError(f"{dev.title} has no signal pin {pin!r}; it has {', '.join(sorted(allowed))}")
        text = str(mode).strip().lower()
        if text.startswith("pwm:"):
            text = f"pwm:{real(text[4:], f'the pwm duty of {pin}', least=0, most=1):g}"
        elif text not in PIN_MODES:
            raise CommandError(f"{pin} can be {', '.join(PIN_MODES)} or pwm:0.5, not {mode!r}")
        if (can := dev.pin(pin).can) and (job := boards.JOB_OF.get(text.partition(":")[0])) not in can:
            raise CommandError(f"{pin} can't do {boards.CALLED[job]} on {dev.title}; use {boards.one_of(boards.able(dev, job))}")
        out[pin] = text
    return out


def check_spec(spec: dict, type_: str):
    """Refuse a device the solver, schematic or rules could not use."""
    pins, props = spec["pins"], spec["props"]
    if not isinstance(pins, list) or not pins or not all(isinstance(p, dict) and isinstance(p.get("name"), str) for p in pins):
        raise CommandError("pins must be a list like [{\"name\": \"VCC\", \"num\": 1, \"type\": \"power_in\", \"side\": \"left\"}]")
    names, nums = [p["name"] for p in pins], [str(p.get("num", i + 1)) for i, p in enumerate(pins)]
    for p in pins:
        if not re.fullmatch(r"[^\s.]+", p["name"]):
            raise CommandError(f"pin name {p['name']!r} can't be empty or hold spaces or dots")
        if p.get("type", "passive") not in PIN_TYPES:
            raise CommandError(f"pin {p['name']}: type must be one of {', '.join(PIN_TYPES)}")
        if p.get("side", "left") not in ("left", "right", "top", "bottom"):
            raise CommandError(f"pin {p['name']}: side must be left, right, top or bottom")
    for what, seen in (("name", names), ("number", nums)):
        if twice := {x for x in seen if seen.count(x) > 1}:
            raise CommandError(f"two pins share the {what} {', '.join(sorted(twice))}")
    if spec.get("board"):
        from .boards import check_code
        check_code(spec["board"], pins)
    if not isinstance(props, dict) or not all(isinstance(v, (int, float, str, bool, dict)) for v in props.values()):
        raise CommandError("props must be names with a number, text or true/false")
    for k, v in props.items():
        if isinstance(v, float) and not math.isfinite(v):
            raise CommandError(f"{k} must be a finite number")

    def value(x, where):
        if isinstance(x, str) and x.startswith("$"):
            if x[1:] not in props:
                raise CommandError(f"{where} reads {x}, but props has no {x[1:]!r}")
            x = props[x[1:]]
        if not isinstance(x, (int, float, dict)):
            raise CommandError(f"{where} needs a number or a \"$property\", not {x!r}")

    inside = inner(spec["model"])
    for m in spec["model"]:
        if not isinstance(m, (list, tuple)) or not m or m[0] not in ELEMENTS:
            raise CommandError(f"unknown behaviour {m[0] if isinstance(m, (list, tuple)) and m else m!r}; use {', '.join(ELEMENTS)}")
        n_pins, n_values = ELEMENTS[m[0]]
        args = list(m[1:])
        options = args.pop() if len(args) > n_pins + n_values and isinstance(args[-1], dict) or m[0] != "MCU" and args and isinstance(args[-1], dict) else {}
        if len(args) != n_pins + n_values:
            raise CommandError(f"{m[0]} takes {n_pins} pins then {n_values} values, not {m[1:]!r}")
        used = args[:n_pins] + (list(args[2]) if m[0] == "MCU" else [])
        if m[0] == "LOGIC":
            from .logic import CHIPS, chip
            ins, outs, name = args[2:]
            if isinstance(name, str) and "\n" in name:
                try:
                    chip(name)
                except ValueError as e:
                    raise CommandError(f"these gates can't be read: {e}") from None
            elif name not in CHIPS:
                name = None
            if name is None or not all(isinstance(x, (list, tuple)) for x in (ins, outs)) or (len(ins), len(outs)) != (len(chip(name).ins), len(chip(name).outs)):
                raise CommandError(f"LOGIC takes VCC, GND, a list of inputs, a list of outputs and one of {', '.join(f'{c} ({len(chip(c).ins)} in, {len(chip(c).outs)} out)' for c in CHIPS)}")
            used, args = [*args[:2], *ins, *outs], args[:2]
        for p in used:
            if p not in names and p not in inside:
                raise CommandError(f"{m[0]} uses pin {p!r}, but the pins are {', '.join(names)}")
        for x in [*args[n_pins + (m[0] == "MCU"):], *(v for k, v in options.items() if k not in ("wave", "bits", "how"))]:
            value(x, m[0])
        if m[0] == "WAVE" and not {"wave", "hz"} <= set(options):
            raise CommandError('WAVE needs options such as {"wave": "sine", "hz": "$hertz", "peak": "$volts_peak"}')
        if m[0] == "CTRL" and options.get("how") not in ("VCVS", "VCCS", "CCVS", "CCCS"):
            raise CommandError('CTRL needs {"how": "VCVS"}, or VCCS, CCVS or CCCS')
    if spec["footprint"]:
        from .footprints import footprint, spec_problem
        if isinstance(spec["footprint"], dict):
            if why := spec_problem(spec["footprint"]):
                raise CommandError(f"footprint: {why}")
        elif footprint(spec["footprint"]) is None:
            raise CommandError(f"unknown footprint {spec['footprint']!r}")
    dev = custom(spec, type_)
    props.update(read_props(dev, {}, {k: v for k, v in props.items() if k in KNOWN_PROPS}))


SI = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}


def parse_value(text) -> float:
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    s = str(text).strip().replace(" ", "").replace("Ω", "").replace("ohm", "")
    m = re.fullmatch(r"([-+]?[\d.]+(?:e[-+]?\d+)?)([pnuµmkKMGR]?)(\d*)(?:F|H|V|A|W|Hz|s)?", s)
    if not m:
        raise ValueError(f"cannot read the value {text!r}; use e.g. 4k7, 100n, 3.3")
    num, unit, tail = m.groups()
    if tail:
        num = f"{num}.{tail}"
    return float(num) * SI.get(unit if unit != "R" else "", 1.0)


def fmt(v: float, unit: str = "", digits: int = 3) -> str:
    if v is None:
        return "–"
    a = abs(v)
    if a < 1e-15:
        return f"0 {unit}".strip()
    if unit.startswith("°") or unit in ("%", "h"):
        return f"{v:.{digits}g} {unit}"
    for mult, pre in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")):
        if a >= mult * 0.9995:
            return f"{v / mult:.{digits}g} {pre}{unit}".strip() if (pre or unit) else f"{v:.{digits}g}"
    return f"{v:.2g} {unit}".strip()


def in_words(texts) -> str:
    *most, last = texts
    return f"{', '.join(most)} and {last}" if most else last


def value_text(dev: Device, sym: dict) -> str:
    p = props_of(dev, sym)
    if dev.value_prop:
        v = p.get(dev.value_prop)
        return fmt(v, dev.units.get(dev.value_prop, "")) if isinstance(v, (int, float)) else str(v)
    return str(p.get("part", ""))


from . import boards, cells  # noqa: E402

boards.install()
