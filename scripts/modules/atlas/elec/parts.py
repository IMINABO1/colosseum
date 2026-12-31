"""The wider parts catalogue: batteries, signal sources, transformers, relays, more semiconductors and digital chips."""
from __future__ import annotations

import copy
import math
from dataclasses import replace

from .library import ARROWS, BATT, CAP, DEVICES, DIODE, RES, ROUND, Device, L, Pin, add, box, two_pin

IC, SEMI, SOURCE = "Integrated circuit", "Semiconductor", "Source"


def variant(base: str, type_: str, title: str, footprint=None, art=None, legs="", **props):
    """The same kind of part with other ratings. legs names its pins in the order of their numbers, where that differs."""
    d: Device = copy.deepcopy(DEVICES[base])
    if legs:
        nums = {name: str(i + 1) for i, name in enumerate(legs.split())}
        d.pins = [replace(p, num=nums[p.name]) for p in d.pins]
    d.type, d.title, d.footprint, d.art = type_, title, footprint or d.footprint, art or d.art
    if unknown := set(props) - set(d.props) - {"part"}:
        raise KeyError(f"{type_}: {unknown}")
    d.props.update(props)
    DEVICES[type_] = d


# ---- batteries: the volts on the label, ohms inside when full, the most amps it should give, and mAh

for _kind, _rows in {
        "alkaline": (("BATTERY_AA", "AA battery, alkaline", 1.5, .15, 1.0, 2500), ("BATTERY_AAA", "AAA battery, alkaline", 1.5, .25, .5, 1100), ("BATTERY_C", "C battery, alkaline", 1.5, .1, 2.0, 7800),
                     ("BATTERY_D", "D battery, alkaline", 1.5, .08, 3.0, 16000), ("BATTERY_9V", "9 V battery, alkaline", 9.0, 1.7, .5, 550), ("BATTERY_3AA", "3 × AA holder", 4.5, .45, 1.0, 2500), ("BATTERY_4AA", "4 × AA holder", 6.0, .6, 1.0, 2500)),
        "nimh": (("BATTERY_NIMH_AA", "AA battery, NiMH rechargeable", 1.2, .03, 4.0, 2000),),
        "lithium coin": (("BATTERY_CR2032", "CR2032 coin cell", 3.0, 15.0, .015, 220),),
        "li-ion": (("BATTERY_18650", "18650 Li-ion cell", 3.7, .04, 5.0, 2600), ("BATTERY_LIPO_1S", "LiPo battery, 1 cell", 3.7, .06, 2.0, 1000), ("BATTERY_LIPO_2S", "LiPo battery, 2 cells", 7.4, .03, 20.0, 2200),
                   ("BATTERY_LIPO_3S", "LiPo battery, 3 cells", 11.1, .03, 30.0, 2200)),
        "lead-acid": (("BATTERY_LEAD_12V", "12 V lead-acid battery", 12.6, .02, 20.0, 7000), ("BATTERY_CAR", "12 V car battery", 12.6, .005, 500.0, 50000))}.items():
    for _t, _title, _v, _r, _i, _mah in _rows:
        variant("BATTERY", _t, _title, volts=_v, r_internal=_r, amps_max=_i, capacity_mah=float(_mah), chemistry=_kind)

# ---- signal sources

_SINE = (L, [(-.6 + .1 * i, .45 * math.sin(math.pi * i / 6)) for i in range(13)])
_SQUARE = (L, [(-.6, -.4), (-.6, .4), (0, .4), (0, -.4), (.6, -.4), (.6, .4)])
_PM = [("text", -1.3, .6, "+", .8)]
WAVES = ("sine", "square", "triangle", "sawtooth", "am", "fm", "noise")
_module = lambda: copy.deepcopy(DEVICES["SUPPLY"].module)

add("SIGNAL", "Signal generator", "SG", two_pin("+", "-", ("power_out", "passive")), ROUND + [_SINE] + _PM, SOURCE, None,
    props={"wave": "sine", "hertz": 1000.0, "volts_peak": 1.0, "offset": 0.0, "duty": .5, "mod_hertz": 100.0, "mod_depth": .5, "r_internal": 0.05, "amps_max": 1.0},
    units={"hertz": "Hz", "volts_peak": "V", "offset": "V", "mod_hertz": "Hz", "r_internal": "Ω", "amps_max": "A"},
    model=[("WAVE", "+", "-", "$offset", "$r_internal", {"wave": "$wave", "hz": "$hertz", "peak": "$volts_peak", "duty": "$duty", "mod_hz": "$mod_hertz", "depth": "$mod_depth", "i_max": "$amps_max"})])
add("CLOCK", "Clock, 0 to 5 V square wave", "CK", two_pin("+", "-", ("output", "passive")), ROUND + [_SQUARE] + _PM, SOURCE, "hertz",
    props={"hertz": 1000.0, "volts": 5.0, "duty": .5}, units={"hertz": "Hz", "volts": "V"},
    model=[("WAVE", "+", "-", 0.0, 50.0, {"wave": "clock", "hz": "$hertz", "peak": "$volts", "duty": "$duty"})])
add("PATTERN", "Digital pattern, repeats its bits", "CK", two_pin("+", "-", ("output", "passive")), ROUND + [("text", 0, 0, "01", .8)] + _PM, SOURCE, "bits",
    props={"bits": "01101", "hertz": 1000.0, "volts": 5.0}, units={"hertz": "Hz", "volts": "V"},
    model=[("WAVE", "+", "-", 0.0, 50.0, {"wave": "bits", "hz": "$hertz", "peak": "$volts", "bits": "$bits"})])
for _t, _title, _v, _hz in (("MAINS_120", "Mains, 120 V 60 Hz", 120.0, 60.0), ("MAINS_230", "Mains, 230 V 50 Hz", 230.0, 50.0)):
    add(_t, _title, "V", two_pin("L", "N", ("power_out", "passive"), names=True), ROUND + [_SINE], SOURCE, "volts_rms",
        props={"volts_rms": _v, "hertz": _hz, "r_internal": .1, "amps_max": 10.0}, units={"volts_rms": "V", "hertz": "Hz", "r_internal": "Ω", "amps_max": "A"},
        model=[("WAVE", "L", "N", 0.0, "$r_internal", {"wave": "sine", "hz": "$hertz", "rms": "$volts_rms", "i_max": "$amps_max"})])
_p, _a = box([], [("L1", "1", "power_out"), ("L2", "2", "power_out"), ("L3", "3", "power_out"), ("N", "4", "passive")], width=6)
add("THREE_PHASE", "Three-phase supply", "V", _p, _a, SOURCE, None, props={"volts_rms": 230.0, "hertz": 50.0, "r_internal": .1, "amps_max": 16.0},
    units={"volts_rms": "V", "hertz": "Hz", "r_internal": "Ω", "amps_max": "A"},
    model=[("WAVE", f"L{i + 1}", "N", 0.0, "$r_internal", {"wave": "sine", "hz": "$hertz", "rms": "$volts_rms", "phase": -120.0 * i, "i_max": "$amps_max"}) for i in range(3)])
add("ISOURCE", "Constant current source", "I", two_pin("+", "-", ("power_out", "passive")), ROUND + [(L, [(.6, 0), (-.6, 0)]), (L, [(-.6, 0), (-.25, .25)]), (L, [(-.6, 0), (-.25, -.25)])], SOURCE, "amps_out",
    props={"amps_out": .01}, units={"amps_out": "A"}, model=[("I", "+", "-", "$amps_out")])
for _t, _title, _unit, _gain in (("VCVS", "Voltage-controlled voltage source", "V/V", 10.0), ("VCCS", "Voltage-controlled current source", "A/V", .01), ("CCVS", "Current-controlled voltage source", "V/A", 100.0),
                                 ("CCCS", "Current-controlled current source", "A/A", 10.0)):
    _p, _a = box([("IN+", "1", "analog"), ("IN-", "2", "analog")], [("OUT+", "3", "output"), ("OUT-", "4", "passive")], width=8)
    add(_t, _title, "E", _p, _a, SOURCE, None, props={"gain": _gain}, units={"gain": _unit}, model=[("CTRL", "IN+", "IN-", "OUT+", "OUT-", "$gain", {"how": _t})])

# ---- passives and electromechanical

_coil = lambda x, y0, n, side: [("arc", x, y0 - i, .5, *((-90, 90) if side > 0 else (90, 270))) for i in range(n)]
_side = lambda names, x, out: [Pin(n, str(k), "passive", x, y, out, 1.0) for n, k, y in names]
_CORE = [(L, [(-.15, -2), (-.15, 2)], 1.5), (L, [(.15, -2), (.15, 2)], 1.5)]
_LEADS = [(L, [(-2, 2), (-1, 2)]), (L, [(-2, -2), (-1, -2)]), (L, [(1, 2), (2, 2)]), (L, [(1, -2), (2, -2)])]
_XF = {"ratio": 10.0, "henries": 10.0, "coupling": .999, "ohms_primary": 20.0, "ohms_secondary": .5}
_XU = {"henries": "H", "ohms_primary": "Ω", "ohms_secondary": "Ω"}
add("TRANSFORMER", "Transformer", "T", _side((("P1", 1, 2), ("P2", 2, -2)), -3, "L") + _side((("S1", 3, 2), ("S2", 4, -2)), 3, "R"),
    _coil(-1, 1.5, 4, 1) + _coil(1, 1.5, 4, -1) + _CORE + _LEADS, "Passive", None, props=dict(_XF), units=_XU,
    model=[("XFMR", "P1", "P2", "S1", "S2", "$ratio", "$henries", "$coupling", "$ohms_primary", "$ohms_secondary")])
add("TRANSFORMER_CT", "Transformer, centre-tapped", "T", _side((("P1", 1, 2), ("P2", 2, -2)), -3, "L") + _side((("S1", 3, 2), ("CT", 4, 0), ("S2", 5, -2)), 3, "R"),
    _coil(-1, 1.5, 4, 1) + _coil(1, 1.5, 4, -1) + _CORE + _LEADS + [(L, [(1, 0), (2, 0)])], "Passive", None, props=dict(_XF), units=_XU,
    model=[("XFMR_CT", "P1", "P2", "S1", "CT", "S2", "$ratio", "$henries", "$coupling", "$ohms_primary", "$ohms_secondary")])
add("TLINE", "Transmission line", "TL", _side((("A1", 1, 1), ("A2", 2, -1)), -3, "L") + _side((("B1", 3, 1), ("B2", 4, -1)), 3, "R"), [("poly", [(-2, -1.5), (2, -1.5), (2, 1.5), (-2, 1.5)], "body")],
    "Passive", "z0", props={"z0": 50.0, "delay": 5e-9}, units={"z0": "Ω", "delay": "s"}, model=[("TLINE", "A1", "A2", "B1", "B2", "$z0", "$delay")])
_p, _a = box([("COIL1", "1", "passive"), ("COIL2", "2", "passive")], [("NO", "4", "passive"), ("COM", "3", "passive"), ("NC", "5", "passive")], width=10)
add("RELAY", "Relay, one changeover contact", "K", _p, _a, "Input", None, props={"volts": 5.0, "ohms": 70.0, "henries": .1, "amps_max": 10.0}, units={"volts": "V", "ohms": "Ω", "henries": "H", "amps_max": "A"},
    model=[("RELAY", "COIL1", "COIL2", "COM", "NO", "NC", "$volts", "$ohms", {"i_max": "$amps_max"})])
_LEVER = [("circle", -.8, 0, .15, None), ("circle", .8, .8, .15, None), ("circle", .8, -.8, .15, None), (L, [(-.8, 0), (.7, .7)])]
add("SWITCH_SPDT", "Changeover switch", "SW", [Pin("COM", "2", "passive", -2, 0, "L", 1.05, False), Pin("A", "1", "passive", 2, .8 + .2, "R", 1.05, False), Pin("B", "3", "passive", 2, -.8 - .2, "R", 1.05, False)],
    [("circle", -.8, 0, .15, None), ("circle", .8, 1, .15, None), ("circle", .8, -1, .15, None), (L, [(-.8, 0), (.7, .9)])], "Input", None, props={"closed": False},
    model=[("SW", "COM", "B", "$closed"), ("SW", "COM", "A", "$closed", {"inverted": True})], footprint="SW_Slide_SPDT")
add("PUSHBUTTON", "Push button", "SW", two_pin(), [("circle", -.8, 0, .15, None), ("circle", .8, 0, .15, None), (L, [(-.9, .5), (.9, .5)], 1.5), (L, [(0, .5), (0, 1.1)])], "Input", None,
    props={"closed": False}, model=[("SW", "1", "2", "$closed")], footprint="SW_Tactile_6x6")
_ARROW2 = [(L, [(-1.1, -1), (.9, 1)]), (L, [(.9, 1), (.45, .9)]), (L, [(.9, 1), (.8, .55)])]
add("THERMISTOR", "Thermistor, NTC", "RT", two_pin(), RES + [(L, [(-1.1, -.8), (-.7, -.8), (.9, .8)])], "Input", "ohms", props={"ohms": 10000.0, "b_value": 3950.0, "celsius": 25.0},
    units={"ohms": "Ω", "celsius": "°C"}, model=[("NTC", "1", "2", "$ohms", "$b_value", "$celsius")], footprint="R_0805")
add("LDR", "Light sensor (photoresistor)", "RL", two_pin(), RES + ARROWS, "Input", None, props={"ohms_10lux": 15000.0, "gamma": .7, "lux": 100.0}, units={"ohms_10lux": "Ω", "lux": "lx"},
    model=[("LDR", "1", "2", "$ohms_10lux", "$gamma", "$lux")])
add("VARISTOR", "Varistor (surge absorber)", "RV", two_pin(), RES + _ARROW2, "Passive", "volts", props={"volts": 30.0}, units={"volts": "V"}, model=[("MOV", "1", "2", "$volts")])
add("SPEAKER", "Speaker", "LS", two_pin("+", "-"), [("poly", [(-.5, -.4), (0, -.4), (0, .4), (-.5, .4)], "body"), ("poly", [(0, -.4), (.6, -1), (.6, 1), (0, .4)], "body")], "Load", "ohms",
    props={"ohms": 8.0, "henries": 5e-4, "watts": .5}, units={"ohms": "Ω", "henries": "H", "watts": "W"}, model=[("R", "+", "-", "$ohms", {"p_max": "$watts"})])
add("BUZZER", "Buzzer, active", "BZ", two_pin("+", "-", ("power_in", "ground")), ROUND + [("text", 0, 0, "BZ", .8)] + _PM, "Load", None,
    props={"v_min": 3.0, "v_max": 5.5, "v_abs_max": 7.0, "amps": .03}, units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}, model=[("LOAD", "+", "-", "$amps", "$v_min", "$v_max", "$v_abs_max")])
add("SUPERCAP", "Supercapacitor", "C", two_pin("+", "-"), CAP + [("text", -.9, .55, "+", .8)], "Passive", "farads", props={"farads": 1.0, "volts_max": 5.5}, units={"farads": "F", "volts_max": "V"},
    model=[("OPEN", "+", "-", {"v_max": "$volts_max", "polar": True})])

# ---- diodes and transistors

_D = {"vf": .9, "i_ref": 1.0, "amps_max": 1.0, "v_reverse_max": 1000.0}
for _t, _title, _fp, _vf, _ir, _im, _vr in (("1N4148", "Signal diode 1N4148", "DO-35_7.62", .72, .005, .2, 100.0), ("1N5819", "Schottky diode 1N5819", "DO-41_10.16", .45, 1.0, 1.0, 40.0),
                                           ("1N5408", "Rectifier diode 1N5408", "DO-201_15.24", 1.0, 3.0, 3.0, 1000.0),
                                           ("SS34", "Schottky diode SS34", "D_SMA", .5, 3.0, 3.0, 40.0)):
    variant("D", _t, _title, _fp, part=_t, vf=_vf, i_ref=_ir, amps_max=_im, v_reverse_max=_vr)
for _c, _vf in (("red", 1.9), ("yellow", 2.0), ("blue", 3.1), ("white", 3.1)):
    variant("LED", f"LED_{_c.upper()}", f"LED, {_c}", color=_c, vf=_vf)
variant("LED", "LED_IR", "LED, infrared", color="white", vf=1.25, amps_max=.05)
_ZEN = DIODE[:1] + [(L, [(.3, -.95), (.6, -.7), (.6, .7), (.9, .95)], 2)] + DIODE[2:]
add("ZENER", "Zener diode", "D", two_pin("A", "K"), _ZEN, SEMI, "volts", props={"volts": 5.1, "i_ref": .02, "amps_max": .1}, units={"volts": "V", "i_ref": "A", "amps_max": "A"},
    model=[("ZENER", "A", "K", "$volts", "$i_ref", {"i_max": "$amps_max"})], footprint="D_SMA")
for _v in (3.3, 5.1, 9.1, 12.0):
    variant("ZENER", "ZENER_" + (f"{_v:g}".replace(".", "V") if _v % 1 else f"{_v:g}V"), f"Zener diode, {_v:g} V", volts=_v)
_p, _a = box([("AC1", "1", "passive"), ("AC2", "2", "passive")], [("+", "3", "power_out"), ("-", "4", "passive")], width=6)
add("BRIDGE", "Bridge rectifier", "BR", _p, _a, SEMI, None, props={"vf": .95, "i_ref": 1.0, "amps_max": 1.5, "v_reverse_max": 600.0}, units={"vf": "V", "i_ref": "A", "amps_max": "A", "v_reverse_max": "V"},
    model=[("D", a, k, "$vf", "$i_ref", {"i_max": "$amps_max", "v_rev": "$v_reverse_max"}) for a, k in (("AC1", "+"), ("AC2", "+"), ("-", "AC1"), ("-", "AC2"))])

_TO92, _TO220 = "TO-92_Wide", "TO-220"
for _t, _title, _part, _fp, _legs, _beta, _im, _vce, _th in (("2N2222", "NPN transistor 2N2222", "PN2222A", _TO92, "E B C", 150.0, .6, 40.0, 200.0), ("BC547", "NPN transistor BC547", "BC547", _TO92, "C B E", 290.0, .1, 45.0, 250.0), ("TIP31", "NPN power transistor TIP31", "TIP31", _TO220, "B C E", 50.0, 3.0, 40.0, 62.5),
                                         ("TIP120", "NPN Darlington TIP120 (simplified)", "TIP120", _TO220, "B C E", 1000.0, 5.0, 60.0, 62.5)):
    variant("NPN", _t, _title, _fp, legs=_legs, part=_part, beta=_beta, amps_max=_im, v_ce_max=_vce, theta_ja=_th)
_flip = lambda art: [("poly", [(-.25, -.65), (.25, -.85), (0, -.35)], "solid") if a[0] == "poly" else a for a in art]
_n = DEVICES["NPN"]
add("PNP", "PNP transistor", "Q", [Pin("B", "2", "input", -2, 0, "L", 1.4, False), Pin("E", "1", "passive", 1, 2, "U", 1.1, False), Pin("C", "3", "passive", 1, -2, "D", 1.1, False)],
    [*_n.art[:4], ("poly", [(-.55, .32), (-.05, .28), (-.2, .72)], "solid")], SEMI, None, props={**_n.props, "part": "2N3906"}, units=_n.units,
    model=[("PNP", "B", "C", "E", "$beta", {"i_max": "$amps_max", "v_ce": "$v_ce_max", "theta": "$theta_ja"})], footprint=_TO92)
variant("PNP", "2N2907", "PNP transistor 2N2907", part="PN2907A", beta=150.0, amps_max=.6, v_ce_max=60.0)
variant("PNP", "BC557", "PNP transistor BC557", legs="C B E", part="BC557", beta=290.0, amps_max=.1, v_ce_max=45.0)
for _t, _title, _fp, _legs, _th, _on, _r, _im, _vds, _vgs, _tj in (("2N7000", "N-channel MOSFET 2N7000", _TO92, "S G D", 2.1, 4.5, 1.8, .2, 60.0, 20.0, 312.0), ("IRLZ44N", "N-channel MOSFET IRLZ44N", _TO220, "G D S", 1.6, 5.0, .025, 47.0, 55.0, 16.0, 62.0),
                                                      ("IRF520", "N-channel MOSFET IRF520", _TO220, "G D S", 3.0, 10.0, .27, 9.2, 100.0, 20.0, 62.0), ("IRF540N", "N-channel MOSFET IRF540N", _TO220, "G D S", 3.0, 10.0, .044, 33.0, 100.0, 20.0, 62.0)):
    variant("NMOS", _t, _title, _fp, legs=_legs, part=_t, v_gs_th=_th, v_gs_on=_on, r_on=_r, amps_max=_im, v_ds_max=_vds, v_gs_max=_vgs, theta_ja=_tj)
_n = DEVICES["NMOS"]
add("PMOS", "P-channel MOSFET", "Q", [Pin("G", "1", "input", -2, 0, "L", 1.3, False), Pin("S", "2", "passive", 1, 2, "U", 1.2, False), Pin("D", "3", "passive", 1, -2, "D", 1.2, False)],
    [*_n.art[:7], (L, [(-.35, 0), (1, 0), (1, .68)]), ("poly", [(.5, 0), (.05, .2), (.05, -.2)], "solid")], SEMI, None,
    props={**_n.props, "part": "AO3401A", "v_gs_th": .9, "v_gs_on": 4.5, "r_on": .06, "amps_max": 4.0}, units=_n.units,
    model=[("PMOS", "G", "D", "S", "$v_gs_th", "$v_gs_on", "$r_on", {"i_max": "$amps_max", "v_ds": "$v_ds_max", "v_gs": "$v_gs_max", "theta": "$theta_ja"})], footprint="SOT-23")
variant("PMOS", "IRF9540", "P-channel MOSFET IRF9540", _TO220, legs="G D S", part="IRF9540", v_gs_th=3.0, v_gs_on=10.0, r_on=.117, amps_max=19.0, v_ds_max=100.0, v_gs_max=20.0, theta_ja=62.0)
for _t, _title, _d, _part, _idss, _vp in (("NJFET", "N-channel JFET", 1, "MMBFJ201", 6e-4, .8), ("PJFET", "P-channel JFET", -1, "MMBF5460", 3e-3, 2.5)):
    _pins = [Pin("G", "3", "input", -2, 0, "L", 1.2, False), Pin("D", "1", "passive", 1, 2 * _d, "U" if _d > 0 else "D", 1.2, False), Pin("S", "2", "passive", 1, -2 * _d, "D" if _d > 0 else "U", 1.2, False)]
    add(_t, _title, "Q", _pins, [("circle", .3, 0, 1.25, "body"), (L, [(-.35, -.9), (-.35, .9)], 2.5), (L, [(-.8, 0), (-.35, 0)]), (L, [(-.35, .6), (1, .6), (1, .8)]), (L, [(-.35, -.6), (1, -.6), (1, -.8)]),
        ("poly", [(-.4, 0), (-.75, .18), (-.75, -.18)] if _d > 0 else [(-.8, 0), (-.45, .18), (-.45, -.18)], "solid")], SEMI, None,
        props={"part": _part, "idss": _idss, "v_pinch": _vp, "v_ds_max": 40.0}, units={"idss": "A", "v_pinch": "V", "v_ds_max": "V"}, model=[(_t, "G", "D", "S", "$idss", "$v_pinch", {"v_ds": "$v_ds_max"})], footprint="SOT-23")
add("IGBT", "IGBT", "Q", [Pin("G", "1", "input", -2, 0, "L", 1.3, False), Pin("C", "2", "passive", 1, 2, "U", 1.2, False), Pin("E", "3", "passive", 1, -2, "D", 1.2, False)],
    [("circle", .3, 0, 1.25, "body"), (L, [(-.7, -.7), (-.7, .7)], 2), (L, [(-.35, -.9), (-.35, .9)], 2), (L, [(-.35, .4), (1, .95)]), (L, [(-.35, -.4), (1, -.95)]), ("poly", [(.9, -.9), (.4, -.9), (.6, -.55)], "solid")],
    SEMI, None, props={"part": "IRG4BC30K", "v_ge_th": 4.5, "v_ge_on": 15.0, "v_drop": 1.0, "r_on": .05, "amps_max": 16.0, "v_ce_max": 600.0},
    units={"v_ge_th": "V", "v_ge_on": "V", "v_drop": "V", "r_on": "Ω", "amps_max": "A", "v_ce_max": "V"},
    model=[("IGBT", "G", "C", "E", "$v_ge_th", "$v_ge_on", "$v_drop", "$r_on", {"i_max": "$amps_max", "v_ce": "$v_ce_max"})], footprint=_TO220)
_GATE = [(L, [(.6, 0), (1, -.5), (1, -1)])]
add("SCR", "Thyristor (SCR)", "Q", [replace(p, num="2" if p.name == "A" else "1") for p in two_pin("A", "K")] + [Pin("G", "3", "input", 1, -2, "D", 1, False)], DIODE + _GATE, SEMI, None,
    props={"part": "C106", "v_gate": .8, "ohms_gate": 1000.0, "hold": .003, "amps_max": 4.0, "volts_max": 400.0}, units={"v_gate": "V", "ohms_gate": "Ω", "hold": "A", "amps_max": "A", "volts_max": "V"},
    model=[("R", "G", "K", "$ohms_gate"), ("SCR", "A", "K", "G", "$v_gate", "$hold", {"i_max": "$amps_max", "v_off": "$volts_max"})])
_BOTH = [("poly", [(-.6, 0), (-.6, 1), (.6, .5)], "solid"), ("poly", [(.6, 0), (.6, -1), (-.6, -.5)], "solid"), (L, [(.6, -1), (.6, 1)], 2), (L, [(-.6, -1), (-.6, 1)], 2), (L, [(-1, 0), (-.6, 0)]), (L, [(.6, 0), (1, 0)])]
add("TRIAC", "Triac", "Q", [replace(p, num="2" if p.name == "MT2" else "1") for p in two_pin("MT2", "MT1")] + [Pin("G", "3", "input", 1, -2, "D", 1, False)], _BOTH + _GATE, SEMI, None,
    props={"part": "BTA16", "v_gate": 1.0, "ohms_gate": 100.0, "hold": .025, "amps_max": 16.0, "volts_max": 600.0}, units={"v_gate": "V", "ohms_gate": "Ω", "hold": "A", "amps_max": "A", "volts_max": "V"},
    model=[("R", "G", "MT1", "$ohms_gate"), ("SCR", "MT2", "MT1", "G", "$v_gate", "$hold", {"both": True, "i_max": "$amps_max", "v_off": "$volts_max"})], footprint=_TO220)
add("DIAC", "Diac", "D", two_pin("1", "2"), _BOTH, SEMI, "volts", props={"volts": 32.0, "hold": .001, "amps_max": 2.0}, units={"volts": "V", "hold": "A", "amps_max": "A"},
    model=[("SCR", "1", "2", "2", 1e9, "$hold", {"both": True, "v_break": "$volts", "i_max": "$amps_max"})])
_p, _a = box([("A", "1", "passive"), ("K", "2", "passive")], [("C", "4", "passive"), ("E", "3", "passive")], width=8)
add("OPTO", "Optocoupler", "U", _p, _a, SEMI, None, props={"part": "PC817", "vf": 1.2, "i_ref": .02, "transfer": 1.0, "amps_max": .05, "v_ce_max": 80.0}, units={"vf": "V", "i_ref": "A", "amps_max": "A", "v_ce_max": "V"},
    model=[("OPTO", "A", "K", "C", "E", "$vf", "$i_ref", "$transfer", {"i_max": "$amps_max", "v_ce": "$v_ce_max"})], footprint="DIP-4_7.62")

# ---- op-amps, comparators, timer, regulators

_o = DEVICES["OPAMP"]
_load = ("LOAD", "V+", "V-", "$amps", "$v_min", "$v_max", "$v_abs_max")
for _t, _title, _p2 in (("LM358", "Op-amp LM358", dict(v_min=3.0, v_max=30.0, v_abs_max=32.0, amps=5e-4, hertz=7e5, slew=3e5, head=1.5, foot=.02)),
                        ("LM741", "Op-amp LM741", dict(v_min=10.0, v_max=36.0, v_abs_max=44.0, amps=1.7e-3, hertz=1e6, slew=5e5, head=2.0, foot=2.0)),
                        ("TL072", "Op-amp TL072, low noise", dict(v_min=7.0, v_max=30.0, v_abs_max=36.0, amps=1.4e-3, hertz=3e6, slew=1.3e7, head=1.5, foot=1.5)),
                        ("NE5532", "Op-amp NE5532, audio", dict(v_min=10.0, v_max=30.0, v_abs_max=44.0, amps=4e-3, hertz=1e7, slew=9e6, head=1.5, foot=1.5)),
                        ("MCP6002", "Op-amp MCP6002, rail to rail", dict(v_min=1.8, v_max=6.0, v_abs_max=7.0, amps=1e-4, hertz=1e6, slew=6e5, head=.025, foot=.025)),
                        ("OPAMP_IDEAL", "Op-amp, nearly ideal", dict(v_min=1.8, v_max=1000.0, v_abs_max=1000.0, amps=0.0, hertz=1e9, slew=1e9, head=.001, foot=.001))):
    _single = {"OUT": "6", "V+": "7"} if _t == "LM741" else {}     # the rest are the first of two in their package
    add(_t, _title, "U", [replace(p, num=_single.get(p.name, p.num)) for p in _o.pins], _o.art, IC, None, props={"part": _t, **_p2}, units={**_o.units, "hertz": "Hz", "slew": "V/s", "head": "V", "foot": "V"},
        model=[_load, ("OPAMP", "+", "-", "OUT", "V+", "V-", {"hz": "$hertz", "slew": "$slew", "head": "$head", "foot": "$foot"})], footprint="DIP-8_7.62" if _t == "LM741" else "SOIC-8")
add("LM393", "Comparator LM393 (output only pulls low)", "U", [Pin(p.name, p.num, "open_collector" if p.name == "OUT" else p.type, p.x, p.y, p.out, p.length, p.show_name) for p in _o.pins], _o.art, IC, None,
    props={"part": "LM393", "v_min": 2.0, "v_max": 36.0, "v_abs_max": 36.0, "amps": 4e-4}, units=_o.units, model=[_load, ("COMP", "+", "-", "OUT", "V+", "V-")], footprint="SOIC-8")
_p, _a = box([("TRIG", "2", "analog"), ("THR", "6", "analog"), ("DIS", "7", "open_collector")], [("OUT", "3", "output"), ("CTRL", "5", "analog"), ("RST", "4", "input")], top=[("VCC", "8", "power_in")], bottom=[("GND", "1", "ground")], width=8)
add("NE555", "Timer 555", "U", _p, _a, IC, None, props={"part": "NE555", "v_min": 4.5, "v_max": 16.0, "v_abs_max": 18.0, "amps": .003}, units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"},
    model=[("LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"), ("R", "VCC", "CTRL", 5000.0), ("R", "CTRL", "GND", 10000.0), ("TIMER", "VCC", "GND", "TRIG", "THR", "CTRL", "RST", "DIS", "OUT")],
    footprint="SOIC-8", source="https://www.ti.com/lit/ds/symlink/ne555.pdf")
for _t, _v in (("LM7805", 5.0), ("LM7809", 9.0), ("LM7812", 12.0)):
    variant("LDO", _t, f"Linear regulator {_t}, {_v:g} V", _TO220, legs="IN GND OUT", part=_t, volts=_v, dropout=2.0, amps_max=1.0, v_in_max=35.0, iq=.005, theta_ja=65.0)
variant("LDO", "AMS1117_3V3", "Linear regulator AMS1117, 3.3 V", part="AMS1117-3.3", volts=3.3, dropout=1.1, amps_max=.8, v_in_max=15.0, theta_ja=90.0)
_p, _a = box([("IN", "3", "power_in")], [("OUT", "2", "power_out")], bottom=[("ADJ", "1", "analog")], width=6)
add("LM317", "Adjustable regulator LM317", "U", _p, _a, "Power", None, props={"part": "LM317", "volts": 1.25, "dropout": 2.0, "amps_max": 1.5, "v_in_max": 40.0, "iq": 5e-5, "theta_ja": 50.0},
    units={"volts": "V", "dropout": "V", "amps_max": "A", "v_in_max": "V", "iq": "A", "theta_ja": "°C/W"},
    model=[("REG", "IN", "OUT", "ADJ", "$volts", "$dropout", "$amps_max", {"v_in_max": "$v_in_max", "iq": "$iq", "theta": "$theta_ja"})], footprint=_TO220)
_b = DEVICES["BUCK"]
add("BOOST", "Step-up converter module", "U", copy.deepcopy(_b.pins), _b.art, "Power", None, props={"part": "MT3608 module", "volts": 12.0, "amps_max": .8, "v_in_max": 24.0, "iq": .002, "efficiency": .88},
    units={"volts": "V", "amps_max": "A", "v_in_max": "V", "iq": "A"},
    model=[("REG", "IN+", "OUT+", "IN-", "$volts", -100.0, "$amps_max", {"v_in_max": "$v_in_max", "iq": "$iq", "eff": "$efficiency"}), ("R", "IN-", "OUT-", .001, {})], module=copy.deepcopy(_b.module))

# ---- indicators

for _t, _title, _common in (("SEVEN_SEG_CC", "7-segment display, common cathode", "K"), ("SEVEN_SEG_CA", "7-segment display, common anode", "A")):
    _p, _a = box([(s, n, "passive") for s, n in zip("abcdefg", "7 6 4 2 1 9 10".split())], [("DP", "5", "passive")], bottom=[("COM", "3", "passive")], width=6)
    add(_t, _title, "DS", _p, _a, "Load", None, props={"vf": 2.0, "i_ref": .01, "amps_max": .025}, units={"vf": "V", "i_ref": "A", "amps_max": "A"},
        model=[("D", *((s, "COM") if _common == "K" else ("COM", s)), "$vf", "$i_ref", {"i_max": "$amps_max"}) for s in (*"abcdefg", "DP")], footprint="7SEG_0.56in")

# ---- digital chips, by package pin

_CHIPS = {
    "74HC00": ("4 × NAND gate", "1A 1B 1Y 2A 2B 2Y GND 3Y 3A 3B 4Y 4A 4B VCC"), "74HC02": ("4 × NOR gate", "1Y 1A 1B 2Y 2A 2B GND 3A 3B 3Y 4A 4B 4Y VCC"),
    "74HC04": ("6 × inverter", "1A 1Y 2A 2Y 3A 3Y GND 4Y 4A 5Y 5A 6Y 6A VCC"), "74HC08": ("4 × AND gate", "1A 1B 1Y 2A 2B 2Y GND 3Y 3A 3B 4Y 4A 4B VCC"),
    "74HC14": ("6 × Schmitt inverter", "1A 1Y 2A 2Y 3A 3Y GND 4Y 4A 5Y 5A 6Y 6A VCC"), "74HC32": ("4 × OR gate", "1A 1B 1Y 2A 2B 2Y GND 3Y 3A 3B 4Y 4A 4B VCC"),
    "74HC86": ("4 × XOR gate", "1A 1B 1Y 2A 2B 2Y GND 3Y 3A 3B 4Y 4A 4B VCC"), "74HC74": ("2 × D flip-flop", "1CLR 1D 1CLK 1PRE 1Q 1NQ GND 2NQ 2Q 2PRE 2CLK 2D 2CLR VCC"),
    "74HC73": ("2 × JK flip-flop", "1CLK 1CLR 1K VCC 2CLK 2CLR 2J 2NQ 2Q 2K GND 1Q 1NQ 1J"), "74HC138": ("3 to 8 line decoder", "A B C G2A G2B G1 Y7 GND Y6 Y5 Y4 Y3 Y2 Y1 Y0 VCC"),
    "74HC157": ("4 × 2-way selector", "SEL 1A 1B 1Y 2A 2B 2Y GND 3Y 3B 3A 4Y 4B 4A G VCC"), "74HC161": ("4-bit counter", "CLR CLK A B C D ENP GND LOAD ENT QD QC QB QA RCO VCC"),
    "74HC283": ("4-bit adder", "S2 B2 A2 S1 A1 B1 C0 GND C4 S4 B4 A4 S3 A3 B3 VCC"), "74HC595": ("8-bit shift register", "QB QC QD QE QF QG QH GND QH2 SRCLR SRCLK RCLK OE SER QA VCC"),
    "74HC164": ("8-bit shift register, bits in one by one", "A B QA QB QC QD GND CLK CLR QE QF QG QH VCC"),
    "74HC165": ("8-bit shift register, bits out one by one", "LOAD CLK E F G H NQH GND QH SER A B C D INH VCC"),
    "74HC238": ("3 to 8 line decoder, outputs high", "A B C G2A G2B G1 Y7 GND Y6 Y5 Y4 Y3 Y2 Y1 Y0 VCC"),
    "74HC273": ("8 × D flip-flop", "CLR Q1 D1 D2 Q2 Q3 D3 D4 Q4 GND CLK Q5 D5 D6 Q6 Q7 D7 D8 Q8 VCC"),
    "74HC393": ("2 × 4-bit counter", "1CLK 1CLR 1QA 1QB 1QC 1QD GND 2QD 2QC 2QB 2QA 2CLR 2CLK VCC"),
    "CD4013": ("2 × D flip-flop", "1Q 1NQ 1CLK 1CLR 1D 1PRE GND 2PRE 2D 2CLR 2CLK 2NQ 2Q VCC"),
    "CD4040": ("12-bit counter", "Q12 Q6 Q5 Q7 Q4 Q3 Q2 GND Q1 CLK RST Q9 Q8 Q10 Q11 VCC"),
    "CD4017": ("Decade counter, 10 outputs", "Q5 Q1 Q0 Q2 Q6 Q7 Q3 GND Q8 Q4 Q9 CO EN CLK RST VCC"), "CD4511": ("7-segment driver", "B C LT BI LE D A GND e d c b a g f VCC")}
_CMOS = {"74HC": (2.0, 6.0, 7.0, .006), "CD4": (3.0, 15.0, 20.0, .0025)}


def _digital(type_, title, ins, outs, number, footprint, art=None, pins=None):
    lo, hi, top, amps = next(v for k, v in _CMOS.items() if type_.startswith(k) or k == "74HC")
    if type_.startswith("CD4"):
        lo, hi, top, amps = _CMOS["CD4"]
    if pins is None:
        pins, art = box([(n, number[n], "input") for n in ins], [(n, number[n], "output") for n in outs], top=[("VCC", number["VCC"], "power_in")], bottom=[("GND", number["GND"], "ground")], width=8)
    name = {"GATE_": type_[5:].lower()}.get(type_[:5], type_)
    name = {"DFF": "dff", "JKFF": "jkff", "SRLATCH": "srlatch"}.get(type_, name)
    add(type_, title, "U", pins, art, "Digital", None, props={"part": type_, "v_min": lo, "v_max": hi, "v_abs_max": top, "amps": 2e-5}, units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"},
        model=[("LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"), ("LOGIC", "VCC", "GND", list(ins), list(outs), name)], footprint=footprint)


NOBODY_SELLS = {"DFF": "D flip-flop", "JKFF": "JK flip-flop", "SRLATCH": "SR latch"}
UNREAL = ("SIGNAL", "CLOCK", "PATTERN", "ISOURCE", "VCVS", "VCCS", "CCVS", "CCCS", "TLINE")       # parts of a calculation that nobody wires up


def _digital_chips():
    from .logic import OPS, chip
    for type_, (title, order) in _CHIPS.items():
        order = order.split()
        _digital(type_, f"{title} {type_}", chip(type_).ins, chip(type_).outs, {n: str(i + 1) for i, n in enumerate(order)}, f"DIP-{len(order)}_7.62")
    arc = lambda cx, r, a, b, k=1.0: [(cx + r * k * math.cos(math.radians(t)), r * math.sin(math.radians(t))) for t in range(a, b + 1, 15)]
    d_shape, shield = [(-1.5, -1.5), *arc(0, 1.5, -90, 90), (-1.5, 1.5)], [(-1.5, -1.5), *arc(-.3, 1.5, -90, 90, 1.2), (-1.5, 1.5), *[(-1.5 + .4 * math.cos(math.radians(t)), 1.5 * math.sin(math.radians(t))) for t in range(75, -90, -15)]]
    for op in OPS:
        one, bar = op in ("not", "buf"), op in ("nand", "nor", "xnor", "not")
        shape = [(-1.5, -1.3), (-1.5, 1.3), (1.2, 0)] if one else d_shape if op in ("and", "nand") else shield
        art = [("poly", shape, "body")] + ([("circle", 1.7 if not one else 1.4, 0, .2, None)] if bar else [])
        if op in ("xor", "xnor"):
            art.append((L, [(-1.9 + .4 * math.cos(math.radians(t)), 1.5 * math.sin(math.radians(t))) for t in range(-90, 91, 15)]))
        end = 1.9 if bar and not one else 1.6 if bar else 1.2 if one else 1.5
        pins = ([Pin("A", "2", "input", -3, 0, "L", 1.5, False)] if one else [Pin("A", "1", "input", -3, 1, "L", 1.5, False), Pin("B", "2", "input", -3, -1, "L", 1.5, False)])
        pins += [Pin("Y", "4", "output", 3, 0, "R", 3 - end, False), Pin("VCC", "5", "power_in", 0, 3, "U", 1.5 if not one else 2.4, False), Pin("GND", "3", "ground", 0, -3, "D", 1.5 if not one else 2.4, False)]
        title = {"not": "Inverter", "buf": "Buffer"}.get(op, f"{op.upper()} gate")
        _digital(f"GATE_{op.upper()}", title, chip(op).ins, ["Y"], {}, "SOT-23-5", art, pins)
    for type_, title in NOBODY_SELLS.items():
        n = chip(type_.lower())
        _digital(type_, title, n.ins, n.outs, {x: str(i + 1) for i, x in enumerate([*n.ins, "GND", *n.outs, "VCC"])}, "SOIC-8")


_digital_chips()

# ---- sensors that a simulation of the movement drives; see mech/wired.py

_units = {"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"}
_feed = ("LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max")
_p, _a = box([("VCC", "1", "power_in"), ("GND", "2", "ground")], [("A", "3", "output"), ("B", "4", "output")], width=6)
add("ENCODER", "Rotary encoder, two channels", "EN", _p, _a, "Sensor", None, props={"part": "", "v_min": 3.0, "v_max": 5.5, "v_abs_max": 7.0, "amps": .01}, units=_units,
    model=[_feed, ("R", "A", "GND", 1e5, {}), ("R", "B", "GND", 1e5, {})], footprint="PinHeader_1x04")
_p, _a = box([("VCC", "1", "power_in"), ("TRIG", "2", "input")], [("ECHO", "3", "output"), ("GND", "4", "ground")], width=8)
add("SONAR", "Distance sensor, HC-SR04", "US", _p, _a, "Sensor", None, props={"part": "HC-SR04", "distance_mm": 1000.0, "v_min": 4.5, "v_max": 5.5, "v_abs_max": 6.0, "amps": .015}, units={**_units, "distance_mm": "mm"},
    model=[_feed, ("R", "ECHO", "GND", 1e5, {})], footprint="PinHeader_1x04", source="https://cdn.sparkfun.com/datasheets/Sensors/Proximity/HCSR04.pdf")
_p, _a = box([("VCC", "1", "power_in"), ("GND", "2", "ground"), ("SCL", "3", "input"), ("SDA", "4", "bidirectional")], [("INT", "8", "output"), ("AD0", "7", "input")], width=8)
add("MPU6050", "Motion sensor, 3 axes of turning and 3 of speeding up", "U", _p, _a, "Sensor", None, props={"part": "GY-521 module", "v_min": 3.3, "v_max": 5.5, "v_abs_max": 6.0, "amps": .005}, units=_units,
    model=[_feed, ("R", "SCL", "VCC", 4700.0, {}), ("R", "SDA", "VCC", 4700.0, {}), ("R", "AD0", "GND", 4700.0, {}), ("R", "INT", "GND", 1e5, {})], footprint="PinHeader_1x08",
    source="https://invensense.tdk.com/wp-content/uploads/2015/02/MPU-6000-Datasheet1.pdf")
