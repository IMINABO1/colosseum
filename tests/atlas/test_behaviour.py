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
    for id_ in ("74xx:74HC245", "Transistor_FET:DMC2053UVT", "MCU_ST_STM32F1:STM32F103C8Tx"):
        c = taken(id_)
        assert not c.get("model") and not c.get("assumed"), id_
    d = build(taken("74xx:74HC245"), sym("X", "U1"), supply(5), wire("PS1.+", "U1.VCC"), wire("PS1.-", "U1.GND"))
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
