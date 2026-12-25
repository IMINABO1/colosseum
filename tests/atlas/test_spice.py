"""ngspice runs of Atlas circuits, checked against hand calculations and against the steady solver."""
import json
import math
import sys
import tempfile
import time

from test_solve import build, supply, sym, wire

from atlas.doc import CommandError
from atlas.draw import scope
from atlas.elec import spice
from atlas.elec.circuit import Circuit
from atlas.elec.library import fmt, parse_value
from atlas.elec.solve import solve


def near(got, want, off=.02):
    assert abs(got - want) <= abs(want) * off + 1e-9, f"{got} should be {want}"


def value(tr, t):
    k = min(range(len(tr["x"])), key=lambda i: abs(tr["x"][i] - t))
    return tr["y"][k]


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"accepted, though it should say {words!r}")


def rc(**k):
    return build(supply(5, r=.001), sym("R", "R1", ohms=1000), sym("C", "C1", farads=1e-6), wire("PS1.+", "R1.1"), wire("R1.2", "C1.1"), wire("C1.2", "PS1.-"))


def switched(diode, type="NMOS"):
    d = build(supply(12), sym("MOTOR", "M1"), sym("NMOS", "Q1"), sym("ATMEGA328P", "U1", pins={"PB1": "pwm:0.5"}), sym("SUPPLY", "PS2", volts=5), wire("PS1.+", "M1.+"), wire("M1.-", "Q1.D"),
              wire("Q1.S", "PS1.-"), wire("PS2.+", "U1.VCC"), wire("PS2.+", "U1.AVCC"), wire("PS2.-", "U1.GND"), wire("PS2.-", "PS1.-"), wire("U1.PB1", "Q1.G"))
    if diode:
        d._one(sym("D", "D1"), 0)
        d._one(wire("D1.A", "M1.-"), 0)
        d._one(wire("D1.K", "M1.+"), 0)
    return d


def test_capacitor_charges_as_calculated():
    r = spice.over_time(Circuit(rc().data), .005, ["C1", "I(R1)"])
    v, i = r["traces"]
    for t in (.0005, .001, .002, .004):
        near(value(v, t), 5 * (1 - math.exp(-t / .001)), .01)
    near(i["max"], .005)


def test_settled_start_stays_put_until_the_switch_opens():
    d = build(supply(10), sym("SWITCH", "SW1"), sym("R", "R1", ohms=1000), sym("C", "C1", farads=1e-6), wire("PS1.+", "SW1.1"), wire("SW1.2", "C1.1"), wire("C1.1", "R1.1"), wire("C1.2", "PS1.-"), wire("R1.2", "PS1.-"))
    tr = spice.over_time(Circuit(d.data), .004, "C1", "settled", {"SW1": [[0, "closed"], [.001, "open"]]})["traces"][0]
    near(value(tr, .0009), 10, .001)
    near(value(tr, .002), 10 * math.exp(-1), .02)


def test_ringing_coil_and_capacitor():
    d = build(supply(1, r=.001), sym("L", "L1", henries=1e-3, dcr=1), sym("C", "C1", farads=1e-7), wire("PS1.+", "L1.1"), wire("L1.2", "C1.1"), wire("C1.2", "PS1.-"))
    tr = spice.over_time(Circuit(d.data), .0005, "C1")["traces"][0]
    near(tr["hz"], 1 / (2 * math.pi * math.sqrt(1e-10)), .01)
    assert 1.9 < tr["max"] < 2.0, tr["max"]


def test_low_pass_filter_response():
    r = spice.over_frequency(Circuit(rc().data), "PS1", "C1", 1, 1e5)
    tr = r["traces"][0]
    near(tr["high_cut_hz"], 1 / (2 * math.pi * 1e-3), .01)
    near(value(tr, 15915), -40, .01)
    k = min(range(len(tr["x"])), key=lambda i: abs(tr["x"][i] - 159.15))
    assert abs(tr["phase"][k] + 45) < 1, tr["phase"][k]


def test_opamp_gain_and_its_speed_limit():
    d = build(supply(5), sym("SUPPLY", "SIG", volts=.2), sym("OPAMP", "U1"), sym("R", "RF", ohms=9000), sym("R", "RG", ohms=1000), wire("PS1.+", "U1.V+"), wire("PS1.-", "U1.V-"), wire("SIG.+", "U1.+"),
              wire("SIG.-", "PS1.-"), wire("U1.OUT", "RF.1"), wire("RF.2", "U1.-"), wire("U1.-", "RG.1"), wire("RG.2", "PS1.-"))
    tr = spice.over_frequency(Circuit(d.data), "SIG", "U1.OUT", 10, 1e7)["traces"][0]
    near(tr["peak_db"], 20, .005)
    near(tr["high_cut_hz"], 1e5, .03)
    tr = spice.over_time(Circuit(d.data), .005, "U1.OUT", "settled", {"SIG": {"wave": "sine", "hz": 1000, "low": .1, "high": .3}})["traces"][0]
    near(tr["max"] - tr["min"], 2, .01)
    near(tr["hz"], 1000, .01)


def test_opamp_oscillator():
    d = build(supply(5), sym("OPAMP", "U1"), sym("R", "RA", ohms=1e5), sym("R", "RB", ohms=1e5), sym("R", "RF", ohms=1e5), sym("R", "RT", ohms=1e4), sym("C", "C1", farads=1e-6),
              wire("PS1.+", "U1.V+"), wire("PS1.-", "U1.V-"), wire("PS1.+", "RA.1"), wire("RA.2", "U1.+"), wire("U1.+", "RB.1"), wire("RB.2", "PS1.-"), wire("U1.OUT", "RF.1"), wire("RF.2", "U1.+"),
              wire("U1.OUT", "RT.1"), wire("RT.2", "U1.-"), wire("U1.-", "C1.1"), wire("C1.2", "PS1.-"))
    tr = spice.over_time(Circuit(d.data), .15, "U1.OUT")["traces"][0]
    near(tr["hz"], 1 / (2 * .01 * math.log(2)), .02)
    near(tr["duty"], .5, .03)


def test_pwm_through_a_filter_averages_out():
    d = build(sym("ARDUINO_UNO", "A1", usb=True, pins={"D9": "pwm:0.25", "D6": "pwm:0.5"}), sym("SUPPLY", "PS1", volts=9), sym("R", "R1", ohms=10000), sym("C", "C1", farads=4.7e-6),
              wire("PS1.+", "A1.VIN"), wire("PS1.-", "A1.GND"), wire("A1.D9", "R1.1"), wire("R1.2", "C1.1"), wire("C1.2", "A1.GND"))
    pin, cap, fast = spice.over_time(Circuit(d.data), .4, ["A1.D9", "C1", "A1.D6"])["traces"]
    near(pin["hz"], 490.2, .01)
    near(fast["hz"], 976.6, .01)
    near(pin["duty"], .25, .03)
    near(cap["end"], 1.25, .05)


def test_coil_kick_is_caught_and_a_diode_cures_it():
    bad = spice.over_time(Circuit(switched(False).data), .02, ["Q1.D"])
    assert any("Q1" in s and "drain volts" in s for s in bad["over"]), bad["over"]
    assert 34 < bad["traces"][0]["max"] < 45, bad["traces"][0]["max"]     # a 30 V part gives way a little above its rating
    good = spice.over_time(Circuit(switched(True).data), .02, ["Q1.D"])
    assert not any("Q1" in s for s in good["over"]), good["over"]
    assert good["traces"][0]["max"] < 14


def test_led_gives_way_when_backwards():
    d = build(supply(12), sym("R", "R1", ohms=1000), sym("LED", "D1"), wire("PS1.+", "R1.1"), wire("R1.2", "D1.K"), wire("D1.A", "PS1.-"))
    r = spice.over_time(Circuit(d.data), .001, ["V(D1.K, D1.A)"])
    near(r["traces"][0]["end"], 6, .05)
    assert any("D1" in s and "reverse volts" in s for s in r["over"]), r["over"]


def test_agrees_with_the_steady_solver():
    pv = build(sym("PV", "PV1"), sym("BUCK", "U1"), sym("LAMP", "LD1", ohms=10), wire("PV1.+", "U1.IN+"), wire("PV1.-", "U1.IN-"), wire("U1.OUT+", "LD1.1"), wire("LD1.2", "U1.OUT-"))
    ldo = build(supply(9), sym("LDO", "U1"), sym("R", "R1", ohms=100), sym("LED", "D1"), sym("DEVICE", "X1", v_min=3, v_max=5.5, v_abs_max=6), wire("PS1.+", "U1.IN"), wire("PS1.-", "U1.GND"), wire("U1.OUT", "R1.1"),
                wire("R1.2", "D1.A"), wire("D1.K", "PS1.-"), wire("U1.OUT", "X1.V+"), wire("X1.GND", "PS1.-"))
    npn = build(supply(5), sym("NPN", "Q1"), sym("R", "RB", ohms=10000), sym("R", "RC", ohms=1000), wire("PS1.+", "RB.1"), wire("RB.2", "Q1.B"), wire("PS1.+", "RC.1"), wire("RC.2", "Q1.C"), wire("Q1.E", "PS1.-"))
    ina = build(supply(12), sym("INA169", "U1"), sym("R", "RS", ohms=.1, watts=5), sym("LAMP", "LD1", ohms=12), sym("R", "RL", ohms=10000), wire("PS1.+", "RS.1"), wire("RS.2", "LD1.1"), wire("LD1.2", "PS1.-"),
                wire("RS.1", "U1.VIN+"), wire("RS.2", "U1.VIN-"), wire("PS1.+", "U1.V+"), wire("U1.GND", "PS1.-"), wire("U1.OUT", "RL.1"), wire("RL.2", "PS1.-"))
    motor = build(supply(12), sym("MOTOR", "M1"), wire("PS1.+", "M1.+"), wire("M1.-", "PS1.-"))
    for d in (pv, ldo, npn, ina, motor):
        ckt = Circuit(d.data)
        dc = solve(ckt)
        net = spice.Netlist(ckt, None, .01, "settled")
        got = spice._run(net, ".tran 1e-5 0.01", lambda g: True, 30)
        probe = spice.Probe(net, got)
        for pin in dc.pin_amps:
            v, i = probe.volts(net.at(pin))[-1], got[f"i(vm{net.sense[pin]})"][-1]
            loose = .2 if pin in ("Q1.B", "RB.2") else .12     # the steady solver puts a transistor's base about 0.15 V low
            assert abs(v - dc.volts[pin]) < loose, (pin, v, dc.volts[pin])
            assert abs(i - dc.pin_amps[pin]) < .03 * abs(dc.pin_amps[pin]) + 2e-3, (pin, i, dc.pin_amps[pin])


def test_makers_model():
    d = build(supply(5), sym("R", "R1", ohms=430), sym("D", "D1"), wire("PS1.+", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "PS1.-"))
    d._one({"do": "set_spice_model", "ref": "D1", "model": ".MODEL D1N4148 D(IS=2.52n RS=.568 N=1.752 CJO=4p M=.4 TT=20n\n+ BV=100 IBV=100u)"}, 0)
    tr = spice.over_time(Circuit(d.data), .001, "D1", "settled")["traces"][0]
    i = (5 - tr["end"]) / 430.05
    near(tr["end"], 1.752 * .025865 * math.log(i / 2.52e-9 + 1) + i * .568, .005)
    half = ".subckt HALF in out com\nR1 in out {r}\nR2 out com {r}\n.param r=1k\n.ends"
    d = build(supply(6), sym("LDO", "U1"), wire("PS1.+", "U1.IN"), wire("PS1.-", "U1.GND"))
    refused("Give pins in HALF's order", d._one, {"do": "set_spice_model", "ref": "U1", "model": half}, 0)
    d._one({"do": "set_spice_model", "ref": "U1", "model": half, "pins": ["IN", "OUT", "GND"]}, 0)
    near(spice.over_time(Circuit(d.data), .001, "U1.OUT", "settled")["traces"][0]["end"], 3, .001)
    d._one({"do": "set_spice_model", "ref": "U1"}, 0)
    assert "spice" not in d.data["circuit"]["symbols"]["U1"]


def test_makers_model_with_older_syntax():
    d = build(supply(5), sym("LDO", "U1"), sym("R", "R1", ohms=1000), wire("PS1.+", "U1.IN"), wire("PS1.-", "U1.GND"), wire("U1.OUT", "R1.1"), wire("R1.2", "PS1.-"))
    text = ".subckt AMP in out com\nE1 a com POLY(1) (in,com) 0 0.4\nE2 b com TABLE {V(a,com)} = (0,0) (1,1) (5,1.5)\nR1 b out 1m\n.ends"
    d._one({"do": "set_spice_model", "ref": "U1", "model": text, "pins": ["IN", "OUT", "GND"]}, 0)
    near(spice.over_time(Circuit(d.data), .001, "U1.OUT", "settled")["traces"][0]["end"], 1.125, .001)


def test_a_model_cannot_run_or_read_anything():
    good = ".model X D(IS=1n)"
    for bad in (good + "\n.control\nshell calc\n.endc", good + "\n.include secrets.lib", good + "\nA1 1 2 m\n.model m d_process(process_file=\"calc.exe\")", good + "\n.csparam a=1",
                ".subckt X A K\nV1 A K PWL file=\"C:/a.txt\"\n.ends", good + "\nshell calc", ".sub\n+ckt X A K\n.ends\n!calc"):
        refused("", spice.read_model, bad)
    lines = spice.read_model(good + "\n*# shell calc\n* note\nR1 a b 1k ; tail")[3]
    assert lines == [good, "R1 a b 1k"], lines


def test_refusals_say_what_to_do():
    ckt = Circuit(rc().data)
    refused("must be", spice.over_time, ckt, 0)
    refused("no net or pin", spice.over_time, ckt, .001, "OUTT")
    refused("can't be driven", spice.over_time, ckt, .001, None, "off", {"R1": [[0, 1]]})
    refused("must go up", spice.over_time, ckt, .001, None, "off", {"PS1": [[1, 1], [0, 2]]})
    refused("isn't a battery or supply", spice.over_frequency, ckt, "R1")
    refused("too many", spice.over_time, ckt, 100, None, "off", {"PS1": {"hz": 1e6}})
    refused("no supply", spice.over_time, Circuit(build(sym("R", "R1")).data), .001)


def test_driving_a_pin_that_is_an_input_is_refused():
    d = build(supply(9), sym("ARDUINO_UNO", "A1", pins={"D4": "high"}), sym("R", "R1", ohms=1000), wire("PS1.+", "A1.VIN"), wire("PS1.-", "A1.GND"), wire("A1.D9", "R1.1"), wire("R1.2", "PS1.-"))
    drive = {"A1.D9": [[0, "low"], [.001, "high"]]}
    refused('{"D4": "high", "D9": "low"}', spice.over_time, Circuit(d.data), .002, ["R1"], drive=drive)
    d._one({"do": "set_props", "ref": "A1", "props": {"pins": {"D9": "low"}}}, 0)
    assert spice.over_time(Circuit(d.data), .002, ["R1"], drive=drive)["traces"][0]["max"] > 4


def test_kept_result_draws_and_knows_when_it_is_old():
    d = rc()
    with tempfile.TemporaryDirectory() as t:
        assert spice.load(t) is None
        spice.save(t, d.data, spice.over_time(Circuit(d.data), .005))
        r = spice.load(t)
        assert not spice.stale(d.data, r)
        d._one({"do": "move_symbol", "ref": "R1", "at": [9, 9]}, 0)
        assert not spice.stale(d.data, r)
        d._one({"do": "set_props", "ref": "R1", "props": {"ohms": 2000}}, 0)
        assert spice.stale(d.data, r)
    assert len(json.dumps(r)) < 200_000 and spice.words(r)
    for q in (r, None, {**r, "traces": []}, spice.over_frequency(Circuit(d.data), "PS1", "C1")):
        assert scope.draw(q, "x", True).ops
        for pane in ((190, 55), (60, 20), (120, 200)):
            x0, y0, x1, y1 = scope.draw(q, "x", True, pane).box()
            assert x1 - x0 <= max(pane[0], 88) + 25 and y1 - y0 <= max(pane[1], 90) + 1, (pane, x0, y0, x1, y1)


def test_dialog_values_read_back():
    for v, u in ((.02, "s"), (5e-4, "s"), (1.25, "s"), (10, "Hz"), (1e6, "Hz"), (2500, "Hz"), (3e-9, "s")):
        near(parse_value(fmt(v, u, 6)), v, 1e-5)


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
