"""Sweeps, tolerances, spectra, noise, poles and truth tables against hand calculations."""
import math
import sys
import time

from test_solve import build, supply, sym, wire
from test_spice import near, value

from atlas.doc import CommandError
from atlas.elec import spice
from atlas.elec.analyses import run
from atlas.elec.circuit import Circuit


def divider():
    return build(sym("SUPPLY", "PS1", volts=10, r_internal=1e-3), sym("R", "R1", ohms=1000), sym("R", "R2", ohms=1000), sym("C", "C1", farads=1e-7), wire("PS1.+", "R1.1"), wire("R1.2", "R2.1"), wire("R2.2", "PS1.-"), wire("R2.1", "C1.1"), wire("C1.2", "PS1.-"))


def test_sweep_a_resistor():
    r = run(divider().data, "sweep", part="R2", low=1000, high=9000, points=5, show="C1")
    tr = r["traces"][0]
    for x, y in zip(tr["x"], tr["y"]):
        near(y, 10 * x / (1000 + x), 1e-3)
    assert run(divider().data, "sweep", part="R2", low=1000, high=9000, points=3)["traces"], "picks what moves"


def test_sweep_within_a_sweep():
    r = run(divider().data, "sweep", part="PS1", low=0, high=10, points=3, also={"part": "R2", "values": [1000, 3000]}, show="I(R1)")
    assert len(r["traces"]) == 2
    near(r["traces"][1]["y"][-1], 10 / 4000, 1e-3)


def test_sweep_reads_a_cutoff():
    tr = run(divider().data, "sweep", part="C1", values=[1e-8, 1e-7], show="C1", read="high_cut_hz", source="PS1")
    for x, y in zip(tr["traces"][0]["x"], tr["traces"][0]["y"]):
        near(y, 1 / (2 * math.pi * 500 * x), .01)


def test_diode_curve_and_temperature():
    d = build(supply(5, 1e-3), sym("R", "R1", ohms=1000), sym("D", "D1"), wire("PS1.+", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "PS1.-"))
    y = run(d.data, "sweep", part="PS1", low=.1, high=5, points=11, show="I(D1)")["traces"][0]["y"]
    assert y[0] < 1e-5 and .004 < y[-1] < .0047, y
    y = run(d.data, "sweep", part="temperature", low=0, high=50, points=3, show="D1")["traces"][0]["y"]
    assert -.003 < (y[-1] - y[0]) / 50 < -.001, y
    for part, lo, hi in (("LED", -.003, -.001), ("LED_BLUE", -.003, -.001), ("VARISTOR", -.01, .01)):
        d = build(supply(40, 1e-3), sym("R", "R1", ohms=4000), sym(part, "D1"), wire("PS1.+", "R1.1"), wire("R1.2", "D1." + ("1" if part == "VARISTOR" else "A")), wire("D1." + ("2" if part == "VARISTOR" else "K"), "PS1.-"))
        y = run(d.data, "sweep", part="temperature", low=0, high=50, points=3, show="D1")["traces"][0]["y"]
        assert lo < (y[-1] - y[0]) / 50 < hi, (part, y)
    d = build(sym("PV", "PV1"), sym("R", "R1", ohms=1e5), wire("PV1.+", "R1.1"), wire("PV1.-", "R1.2"))
    y = run(d.data, "sweep", part="temperature", values=[25, 65], show="R1")["traces"][0]["y"]
    assert -.0045 < (y[1] / y[0] - 1) / 40 < -.002, y
    d = build(supply(5), sym("R", "R1", ohms=10000), sym("THERMISTOR", "RT1"), wire("PS1.+", "R1.1"), wire("R1.2", "RT1.1"), wire("RT1.2", "PS1.-"))
    y = run(d.data, "sweep", part="temperature", values=[25, 50], show="RT1")["traces"][0]["y"]
    r = 10000 * math.exp(3950 * (1 / 323.15 - 1 / 298.15))
    near(y[1], 5 * r / (10000 + r), .003)


def test_spread_finds_the_worst_build():
    r = run(divider().data, "spread", tolerance={"R": .1}, show="C1", runs=100)
    row = r["table"][1]
    assert row[1:4] == ["5 V", "4.5 V", "5.5 V"], row
    assert sum(r["traces"][0]["y"][1:-1:2]) == 100


def test_sensitivity():
    t = run(divider().data, "sensitivity", show="C1")["table"]
    cells = {row[0].split()[0]: float(row[1].rstrip("%")) for row in t[1:]}
    near(cells["PS1"], 1, .01)
    near(cells["R1"], -.5, .02)
    near(cells["R2"], .5, .02)
    assert cells["C1"] == 0


def test_spectrum_of_a_square_wave_and_a_clean_sine():
    d = build(sym("SIGNAL", "SG1", wave="square", hertz=1000, volts_peak=1), sym("R", "R1", ohms=1e4), wire("SG1.+", "R1.1"), wire("SG1.-", "R1.2"))
    t = run(d.data, "spectrum", show="R1")["table"]
    want = 100 * math.sqrt(sum(1 / k ** 2 for k in (3, 5, 7, 9)))
    near(float(t[-1][1].rstrip("%")), want, .02)
    near(float(t[2][1].split()[0]), 4 / math.pi, .01)
    d = build(sym("SIGNAL", "SG1", hertz=1000, volts_peak=1), sym("R", "R1", ohms=1e4), wire("SG1.+", "R1.1"), wire("SG1.-", "R1.2"))
    assert float(run(d.data, "spectrum", show="R1")["table"][-1][1].rstrip("%")) < .02


def test_resistor_noise():
    r = run(divider().data, "noise", source="PS1", out="R2.1", low=1, high=1e6)
    near(r["traces"][0]["y"][0], math.sqrt(4 * 1.380649e-23 * 300.15 * 500), .01)
    total = float(r["traces"][0]["about"][1].split()[0]) * 1e-9
    near(total if "nV" in r["traces"][0]["about"][1] else total * 1000, math.sqrt(1.380649e-23 * 300.15 / 1e-7), .02)


def test_transfer_and_poles():
    t = run(divider().data, "transfer", source="PS1", out="R2.1")["table"]
    assert [row[1] for row in t[1:]] == ["0.5", "2 kΩ", "500 Ω"], t
    t = run(divider().data, "poles", source="PS1", out="R2.1")["table"]
    near(float(t[1][1].split()[0]) * 1000, 1 / (2 * math.pi * 500 * 1e-7), .01)
    d = build(supply(5, 10), sym("L", "L1", henries=1e-3, dcr=1e-3), sym("C", "C1", farads=1e-7), wire("PS1.+", "L1.1"), wire("L1.2", "C1.1"), wire("C1.2", "PS1.-"))
    t = run(d.data, "poles", source="PS1", out="C1.1")["table"]
    assert "Q = 10" in t[1][3], t


def test_truth_table():
    d = build(supply(5), sym("GATE_AND", "U1"), sym("GATE_NOT", "U2"), *(wire("PS1.+", f"U{i}.VCC") for i in (1, 2)), *(wire("PS1.-", f"U{i}.GND") for i in (1, 2)), wire("U2.Y", "U1.B"))
    r = run(d.data, "truth", inputs=["U1.A", "U2.A"], show="U1.Y")
    assert [row[-1] for row in r["table"][1:]] == ["0", "0", "1", "0"]
    assert r["notes"][0] == "U1.Y = U1_A and not U2_A", r["notes"]
    assert run(d.data, "truth")["notes"][0] == r["notes"][0], "finds the open inputs by itself"


def test_power_and_flat_note():
    d = divider()
    r = spice.over_time(Circuit(d.data), .01, ["P(R1)", "P(PS1)"], "settled")
    near(r["traces"][0]["end"], .025, .01)
    near(r["traces"][1]["end"], -.05, .01)
    assert "flat" in r["notes"][0]


def test_answers_draw_and_save():
    import json
    from atlas.draw.scope import draw
    for r in (run(divider().data, "sweep", part="R2", low=1, high=9000, points=4, show="C1"), run(divider().data, "sensitivity", show="C1"), run(divider().data, "spread", runs=20, show="C1"),
              run(divider().data, "frequency", source="PS1", show="C1"), run(divider().data, "time", seconds=.001)):
        json.dumps(r)
        assert spice.words(r)
        for pane in (None, (300, 90), (90, 30)):
            assert draw(r, "x", True, pane).box()


def test_clear_refusals():
    for ask in ({"kind": "sweep", "part": "R9", "low": 1, "high": 2}, {"kind": "sweep", "part": "R1.nope", "low": 1, "high": 2}, {"kind": "sweep", "part": "R1"}, {"kind": "noise", "source": "R1", "out": "C1.1"}, {"kind": "nope"},
                {"kind": "noise"}, {"kind": "sweep", "part": "R1", "low": 1, "high": 2, "bad": 1}, {"kind": "spread", "tolerance": {"R7": .1}}, {"kind": "truth"}, {"kind": "spectrum"}):
        try:
            run(divider().data, **ask)
        except CommandError as e:
            assert "<" not in str(e), e
            continue
        raise AssertionError(f"{ask} was accepted")


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t0:.1f}s")
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, str(e)[:900])
    sys.exit(bool(failed))
