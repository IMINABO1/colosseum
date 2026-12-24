"""Circuit answers checked against hand calculations."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import EMPTY, Design  # noqa: E402
from atlas.elec import circuit  # noqa: E402,F401
from atlas.elec.circuit import Circuit  # noqa: E402
from atlas.elec.solve import solve  # noqa: E402


def build(*cmds):
    d = Design.from_data(EMPTY)
    for i, c in enumerate(cmds):
        d._one(dict(c), i)
    return d


def run(d):
    ckt = Circuit(d.data)
    return ckt, solve(ckt)


def sym(type, ref, **props):
    return {"do": "add_symbol", "type": type, "ref": ref, "at": [0, 0], "props": props}


def wire(a, b):
    return {"do": "connect", "a": a, "b": b}


def close(got, want, tol=1e-3):
    assert abs(got - want) <= tol, f"got {got}, want {want}"


def supply(volts, r=1e-4):
    return sym("SUPPLY", "PS1", volts=volts, r_internal=r)


def test_divider():
    _, r = run(build(supply(12), sym("R", "R1", ohms=1000), sym("R", "R2", ohms=2000),
                     wire("PS1.+", "R1.1"), wire("R1.2", "R2.1"), wire("R2.2", "PS1.-")))
    close(r.volts["R2.1"], 8.0)
    close(r.wire_amps["W1"], 0.004, 1e-6)


def test_led_current_with_resistor():
    _, r = run(build(supply(5), sym("R", "R1", ohms=150), sym("LED", "D1"), wire("PS1.+", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "PS1.-")))
    close(r.pin_amps["D1.A"], (5 - 2.1) / 150, 1e-3)


def test_led_without_resistor_takes_far_too_much():
    _, r = run(build(supply(5, .05), sym("LED", "D1"), wire("PS1.+", "D1.A"), wire("D1.K", "PS1.-")))
    assert r.converged and r.pin_amps["D1.A"] > 10


def test_ten_volt_device_stays_off_at_one_volt():
    d = build(supply(1), sym("DEVICE", "X1"), wire("PS1.+", "X1.V+"), wire("X1.GND", "PS1.-"))
    _, r = run(d)
    assert next(e for e in r.elements if e.ref == "X1").state == "off"
    assert r.pin_amps["X1.V+"] < 1e-5
    d._one({"do": "set_props", "ref": "PS1", "props": {"volts": 10}}, 0)
    _, r = run(d)
    close(r.pin_amps["X1.V+"], 0.2, 1e-4)


def test_dead_short_current():
    _, r = run(build(sym("BATTERY", "BT1", volts=9, r_internal=0.5), wire("BT1.+", "BT1.-")))
    close(r.wire_amps["W1"], 18, 1e-2)


def test_fuse_opens():
    _, r = run(build(supply(12, .05), sym("FUSE", "F1", amps=1), sym("R", "R1", ohms=1), wire("PS1.+", "F1.1"), wire("F1.2", "R1.1"), wire("R1.2", "PS1.-")))
    assert r.blown == {"F1"} and r.wire_amps["W3"] < 1e-6


def test_regulator_and_dropout():
    for vin, vout in ((9, 5.0), (5.5, 4.3)):
        _, r = run(build(supply(vin), sym("LDO", "U1"), sym("R", "R1", ohms=50), wire("PS1.+", "U1.IN"), wire("U1.OUT", "R1.1"), wire("R1.2", "PS1.-"), wire("U1.GND", "PS1.-")))
        close(r.volts["R1.1"], vout, 5e-3)
        close(-r.pin_amps["PS1.+"], vout / 50 + 0.006, 1e-3)


def test_brownout():
    _, r = run(build(sym("BATTERY", "BT1", volts=9, r_internal=20), sym("DEVICE", "X1", v_min=8, amps=0.2), wire("BT1.+", "X1.V+"), wire("BT1.-", "X1.GND")))
    assert r.cycling == {"X1"}


def test_solar_panel_curve():
    for ohms in (1.0, 17.5 / 1.14, 1e5):
        _, r = run(build(sym("PV", "PV1"), sym("R", "R1", ohms=ohms, watts=100), wire("PV1.+", "R1.1"), wire("R1.2", "PV1.-")))
        v, i = r.volts["R1.1"], r.pin_amps["R1.1"]
        if ohms == 1.0:
            close(i, 1.2, .01)
        elif ohms == 1e5:
            close(v, 21.6, .05)
        else:
            close(v, 17.5, .02)


def test_current_monitor_reads_one_volt_per_amp():
    _, r = run(build(supply(12), sym("LAMP", "LD1", ohms=12), sym("INA169_BREAKOUT", "U1"), wire("PS1.+", "U1.VIN+"), wire("U1.VIN-", "LD1.1"),
                     wire("LD1.2", "PS1.-"), wire("PS1.+", "U1.VCC"), wire("U1.GND", "PS1.-")))
    close(r.volts["U1.VOUT"], 12 / 12.1 * 1.0, 2e-3)


def test_opamp_follower_and_transistors():
    _, r = run(build(supply(5), sym("OPAMP", "U1"), sym("R", "R1", ohms=1000), sym("R", "R2", ohms=1000), wire("PS1.+", "U1.V+"), wire("PS1.-", "U1.V-"),
                     wire("PS1.+", "R1.1"), wire("R1.2", "R2.1"), wire("R2.2", "PS1.-"), wire("R1.2", "U1.+"), wire("U1.OUT", "U1.-")))
    close(r.volts["U1.OUT"], 2.5, 2e-3)
    for level, amps in (("high", .5), ("low", 0)):
        _, r = run(build(sym("SUPPLY", "PS1", volts=12, r_internal=.01), sym("ARDUINO_UNO", "A1", usb=True, pins={"D9": level}), sym("NMOS", "Q1"), sym("R", "R1", ohms=24, watts=10),
                         wire("PS1.+", "R1.1"), wire("R1.2", "Q1.D"), wire("Q1.S", "PS1.-"), wire("A1.D9", "Q1.G"), wire("A1.GND", "PS1.-")))
        close(r.pin_amps["R1.1"], amps, 5e-3)


def test_long_thin_wire_drops_voltage():
    d = build(supply(5), sym("R", "R1", ohms=5, watts=10), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-"))
    d._one({"do": "set_wire", "wire": "W1", "awg": 28, "length_mm": 2000}, 0)
    _, r = run(d)
    close(r.volts["R1.1"], 5 * 5 / (5 + .426), 2e-3)


def test_current_is_conserved_on_wires():
    ckt, r = run(build(supply(10), sym("R", "R1", ohms=10), sym("R", "R2", ohms=20), wire("PS1.+", "R1.1"), wire("R1.1", "R2.1"), wire("R1.2", "PS1.-"), wire("R2.2", "PS1.-")))
    close(r.wire_amps["W1"], 1.5)
    close(r.wire_amps["W2"], .5)
    assert math.isclose(sum(r.pin_amps.values()), 0, abs_tol=1e-6)


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
