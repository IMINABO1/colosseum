"""What KiCad's parts are given to simulate with: read from their descriptions and tables, said when assumed, and left out when it can't be known."""
import sys
import time

from test_solve import build, run, supply, sym, wire
from test_spice import near

import atlas.elec.board  # noqa: F401
from atlas.elec import spice
from atlas.elec.circuit import Circuit
from atlas.importers import shelf
from atlas.rules import check


def taken(id_):
    """The command that adds the part, with its type name set to X."""
    cmds, _, _ = shelf.take(build().data, id_)
    return {**cmds[0], "type": "X"}


def both(d, pin, want, off=.03):
    """The steady answer and a settled simulation, each compared with what it should be."""
    _, r = run(d)
    near(r.volts[pin] - r.volts["PS1.-"], want, off)
    near(spice.over_time(Circuit(d.data), .001, pin, "settled")["traces"][0]["y"][-1], want, off)


def test_each_kind_gets_its_numbers():
    for id_, kinds, props in (
            ("Transistor_FET:IRLZ44N", {"NMOS"}, {"v_ds_max": 55, "amps_max": 47}),
            ("Transistor_FET:IRF9540N", {"PMOS"}, {"v_ds_max": 100, "r_on": .117}),
            ("Transistor_FET:2N7000", {"NMOS"}, {"v_ds_max": 60, "amps_max": .2}),
            ("Transistor_BJT:BC547", {"NPN"}, {"v_ce_max": 45, "amps_max": .1}),
            ("Diode:1N4007", {"D"}, {"v_reverse_max": 1000, "amps_max": 1}),
            ("Diode_Bridge:DF04M", {"D"}, {"v_reverse_max": 400}),
            ("Triac_Thyristor:BT136-600", {"R", "SCR"}, {"amps_max": 4}),
            ("Isolator:PC817", {"OPTO"}, {"v_ce_max": 35, "transfer": .5}),
            ("Amplifier_Operational:LM358", {"LOAD", "OPAMP"}, {"v_min": 3, "v_abs_max": 32}),
            ("Comparator:LM393", {"LOAD", "COMP"}, {"v_max": 30}),
            ("Regulator_Linear:AMS1117-3.3", {"REG"}, {"volts": 3.3, "amps_max": 1}),
            ("Timer:NE555P", {"LOAD", "R", "TIMER"}, {"v_max": 16}),
            ("74xx:74HC00", {"LOAD", "LOGIC"}, {"v_max": 6}),
            ("74xGxx:74LVC1G08", {"LOAD", "LOGIC"}, {"v_max": 5.5}),
            ("4xxx:4011", {"LOAD", "LOGIC"}, {"v_max": 18})):
        c = taken(id_)
        assert {m[0] for m in c["model"]} == kinds, (id_, c["model"])
        assert {k: c["props"][k] for k in props} == props, (id_, c["props"])


def test_what_cannot_be_known_is_left_unchecked():
    for id_ in ("Transistor_FET:DMC2053UVT", "MCU_ST_STM32F1:STM32F103C8Tx", "74xx:74LS181"):
        c = taken(id_)
        assert not c.get("model") and not c.get("assumed"), id_
    d = build(taken("74xx:74LS181"), sym("X", "U1"), supply(5), wire("PS1.+", "U1.VCC"), wire("PS1.-", "U1.GND"))
    assert "E16" in {f.rule for f in check(d, ["elec"]).findings}


def test_assumed_values_are_said_until_they_are_given():
    d = build(taken("Regulator_Linear:AMS1117-3.3"), sym("X", "U1"), supply(5), sym("R", "R1", ohms=330), wire("PS1.+", "U1.VI"), wire("U1.VO", "R1.1"), wire("R1.2", "PS1.-"), wire("U1.GND", "PS1.-"))
    said = lambda: [f.message for f in check(d, ["elec"]).findings if f.rule == "E21"]
    assert len(said()) == 1 and "sheds heat" in said()[0]
    d._one({"do": "set_behaviour", "type": "X", "props": {"theta_ja": 90.0}, "model": d.data["circuit"]["devices"]["X"]["model"]}, 0)
    assert not said()


def test_regulator_transistor_amplifier_and_gate_work_in_both_solvers():
    both(build(taken("Regulator_Linear:AMS1117-3.3"), sym("X", "U1"), supply(5), sym("R", "R1", ohms=330), wire("PS1.+", "U1.VI"), wire("U1.VO", "R1.1"), wire("R1.2", "PS1.-"), wire("U1.GND", "PS1.-")), "U1.VO", 3.3)
    d = build(taken("Transistor_FET:IRLZ44N"), sym("X", "Q1"), supply(5), sym("R", "R1", ohms=10), wire("PS1.+", "R1.1"), wire("R1.2", "Q1.D"), wire("Q1.S", "PS1.-"), wire("Q1.G", "PS1.+"))
    both(d, "Q1.D", 5 * .025 / 10.025, .3)
    divide = [sym("R", "R1", ohms=1e4), sym("R", "R2", ohms=1e4), wire("PS1.+", "R1.1"), wire("R1.2", "R2.1"), wire("R2.2", "PS1.-")]
    both(build(taken("Amplifier_Operational:LM358"), sym("X", "U1"), supply(9), *divide, wire("U1.V+", "PS1.+"), wire("U1.V-", "PS1.-"), wire("U1.+", "R1.2"), wire("U1.-", "U1.1")), "U1.1", 4.5)
    gate = [taken("74xx:74HC00"), sym("X", "U1"), supply(5), wire("U1.VCC", "PS1.+"), wire("U1.GND", "PS1.-"), wire("U1.1", "PS1.+")]
    both(build(*gate, wire("U1.2", "PS1.-")), "U1.3", 5)
    low = build(*gate, wire("U1.2", "PS1.+"))
    _, r = run(low)
    assert abs(r.volts["U1.3"] - r.volts["PS1.-"]) < .1 and abs(spice.over_time(Circuit(low.data), .001, "U1.3", "settled")["traces"][0]["y"][-1]) < .1


def level(name, volts):
    return sym("SUPPLY", name, volts=max(volts, 1e-6))


def levels(id_, nets, inputs, want, *extra, volts=5, off=.05, seconds=.0005):
    """Both solvers' volts at pins of U1 against want, with these volts on its inputs. nets: joined ends, PS1 being the supply."""
    ends = [wire(a, b) for a, *rest in nets for b in rest] + [w for i, pin in enumerate(inputs) for w in (wire(f"SI{i}.+", f"U1.{pin}"), wire(f"SI{i}.-", "PS1.-"))]
    d = build(taken(id_), sym("X", "U1"), supply(volts), *extra, *(level(f"SI{i}", v) for i, v in enumerate(inputs.values())), *ends)
    _, r = run(d)
    assert r.converged and not r.unsettled, id_
    pins = [f"U1.{p}" for p in want]
    traces = {t["name"]: t["y"][-1] for t in spice.over_time(Circuit(d.data), seconds, pins, "off")["traces"]}
    for pin, v in want.items():
        for got in (r.volts[f"U1.{pin}"] - r.volts["PS1.-"], traces[f"U1.{pin}"]):
            assert abs(got - v) <= off, (id_, inputs, pin, got, v)


R = lambda name, ohms: sym("R", name, ohms=ohms)


def test_logic_that_only_the_datasheet_order_tells():
    on = [["PS1.+", "U1.VCC"], ["PS1.-", "U1.GND"]]
    for a, b, c, d in ((0, 0, 0, 0), (5, 0, 5, 0), (5, 5, 0, 0), (0, 5, 5, 5)):
        levels("74xx:74LS51", on, {"2": a, "3": b, "4": c, "5": d}, {"6": 5 * (not (a and b or c and d))})
    for e in (0, 5):
        levels("74xx:74LS377", on, {"D0": 5, "~E": e, "CP": 0}, {"Q0": 0})
    for a, b in ((0, 0), (5, 0), (5, 5)):
        levels("74xx_IEEE:7428", on, {"2": a, "3": b}, {"1": 5 * (not (a or b))})


def test_parts_without_a_supply():
    levels("Diode:PTVS20VZ1USK", [["PS1.+", "R1.1"], ["R1.2", "U1.K"], ["U1.A", "PS1.-"]], {}, {"K": 23.6}, R("R1", 1000), volts=30, off=.4)
    # about 1.95 mA through its LED either way round, of which half pulls 1 kohm down
    for one, two in (("1", "2"), ("2", "1")):
        levels("Isolator:H11AA1", [["PS1.+", "R1.1", "R2.1"], ["R1.2", f"U1.{one}"], [f"U1.{two}", "PS1.-", "U1.4"], ["R2.2", "U1.5"]], {}, {"5": 4.02}, R("R1", 2000), R("R2", 1000), off=.1)
    for volts, pin in ((12, "14"), (1, "12")):
        levels("Relay:G2RL-1-H", [["U1.A1", "SC.+"], ["U1.A2", "SC.-", "PS1.-", "R1.2", "R2.2"], ["PS1.+", "U1.11"], ["U1.14", "R1.1"], ["U1.12", "R2.1"]], {}, {pin: 5, {"14": "12", "12": "14"}[pin]: 0}, level("SC", volts), R("R1", 1000), R("R2", 1000), seconds=.02)


def test_references_modules_amplifiers_and_potentiometers():
    levels("Reference_Voltage:REF02BU", [["PS1.+", "U1.VIN"], ["PS1.-", "U1.GND", "R1.2"], ["U1.VOUT", "R1.1"]], {}, {"VOUT": 5}, R("R1", 2000), volts=12)
    levels("Reference_Voltage:REF02BU", [["PS1.+", "U1.VIN"], ["PS1.-", "U1.GND", "R1.2"], ["U1.VOUT", "R1.1"]], {}, {"VOUT": 4}, R("R1", 2000), volts=6)
    levels("Converter_DCDC:TSR_1-2450", [["PS1.+", "U1.Vin"], ["PS1.-", "U1.GND", "R1.2"], ["U1.Vout", "R1.1"]], {}, {"Vout": 5}, R("R1", 10), volts=12)
    # inverting by 4 about 2.5 V, on 5 V
    levels("Amplifier_Operational:OPA810xD", [["PS1.+", "U1.V+"], ["PS1.-", "U1.V-"], ["SA.+", "R1.1"], ["SA.-", "PS1.-"], ["R1.2", "R2.1", "U1.-"], ["R2.2", "U1.6"]], {"+": 2.5}, {"6": 2.5 + 4 * .25}, level("SA", 2.25), R("R1", 1e4), R("R2", 4e4))
    levels("Potentiometer_Digital:MCP42050", [["PS1.+", "U1.VDD", "U1.PA0"], ["PS1.-", "U1.VSS", "U1.PB0"]], {}, {"PW0": 2.5})


def test_a_fixed_switcher_isnt_taken_for_its_adjustable_sister():
    for id_, volts in (("TPS62203DBV", 3.3), ("TPS62162DSG", 3.3), ("MAX15062A", 3.3), ("MAX17501FxTB", 5), ("MAX5035CUPA", 12)):
        assert shelf.bring(f"Regulator_Switching:{id_}")[0]["props"]["volts"] == volts, id_
    levels("Regulator_Switching:TPS62203DBV", [["PS1.+", "U1.VI"], ["PS1.-", "U1.GND", "R1.2"], ["U1.SW", "U1.FB", "R1.1"]], {}, {"FB": 3.3}, R("R1", 33))
    levels("Regulator_Switching:TPS62200DBV", [["PS1.+", "U1.VI"], ["PS1.-", "U1.GND", "R2.2"], ["U1.SW", "R1.1"], ["R1.2", "U1.FB", "R2.1"]], {}, {"SW": 1.5}, R("R1", 2e5), R("R2", 1e5))


def test_every_diode_leg_gets_its_share():
    c = taken("Diode:C3D20060D")
    assert c["props"]["amps_max"] == 10 and len([m for m in c["model"] if m[0] == "D"]) == 2


def test_parts_with_points_inside():
    on = [["PS1.+", "U1.VCC"], ["PS1.-", "U1.GND"]]
    levels("74xx:74HC245", on, {"A0": 5, "A->B": 5, "CE": 0}, {"B0": 5})
    levels("74xx:74HC245", [*on, ["U1.B0", "R1.1"], ["R1.2", "PS1.-"]], {"A0": 5, "A->B": 5, "CE": 5}, {"B0": 0}, R("R1", 1e4))
    bus = [*on, ["U1.A", "R1.1"], ["U1.B", "R1.2"], ["U1.RO", "R2.1"], ["R2.2", "PS1.-"]]
    for di in (0, 5):
        levels("Interface_UART:MAX485E", bus, {"DI": di, "DE": 5, "~RE": 0}, {"RO": di, "A": 3.93 if di else 1.07}, R("R1", 54), R("R2", 1e4), off=.15)
    for i, o in ((0, 7.8), (5, -7.8)):
        levels("Interface_UART:MAX232", [*on, ["U1.T1OUT", "U1.R1IN"]], {"T1IN": i}, {"T1OUT": o, "R1OUT": i}, off=.1)
    for off, out in ((0, 4.93), (5, 0)):
        levels("Power_Management:AP2161W", [["PS1.+", "U1.IN"], ["PS1.-", "U1.GND", "R1.2"], ["U1.OUT", "R1.1"]], {"~EN": off}, {"OUT": out}, R("R1", 10))


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t0:.1f}s")
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, str(e)[:600])
    sys.exit(bool(bad))
