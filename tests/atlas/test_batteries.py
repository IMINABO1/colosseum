"""Batteries that run down, against what is worked out here by other means."""
import math

import numpy as np

from test_solve import build, run, sym, wire
from test_spice import near

from atlas.doc import CommandError
from atlas.elec import analyses, cells, spice
from atlas.elec.circuit import Circuit
from atlas.elec.library import fmt
from atlas.faults import broken

LIPO = [3.27, 3.69, 3.73, 3.77, 3.80, 3.84, 3.87, 3.95, 4.02, 4.11, 4.20]


def loop(battery, ohms, **props):
    return build(sym(battery, "BT1", **props), sym("R", "R1", ohms=ohms, watts=50), wire("BT1.+", "R1.1"), wire("R1.2", "BT1.-"))


def over(d, seconds, *show, start="settled", **k):
    r = spice.over_time(Circuit(d.data), seconds, list(show), start, **k)
    return r, [(np.array(t["x"]), np.array(t["y"])) for t in r["traces"]]


def test_a_full_battery_gives_more_than_its_label_and_a_used_one_less():
    for type, charge, rest in (("BATTERY_LIPO_1S", 100, 4.2), ("BATTERY_LIPO_1S", 50, 3.84), ("BATTERY_LIPO_3S", 100, 12.6), ("BATTERY_9V", 100, 9.6), ("BATTERY_4AA", 0, 3.6),
                               ("BATTERY_LEAD_12V", 100, 12.73), ("BATTERY_LEAD_12V", 50, 12.10), ("BATTERY", 100, 9), ("BATTERY", 1, 9)):
        _, r = run(loop(type, 1e6, charge=charge))
        near(r.volts["BT1.+"] - r.volts["BT1.-"], rest, 1e-4)


def test_it_runs_down_as_its_charge_says():
    """The same discharge, stepped through here."""
    d = loop("BATTERY_LIPO_1S", 4, capacity_mah=100, r_internal=.1)
    _, [(t, left), (tv, v)] = over(d, 330, "charge(BT1)", "BT1")
    q, dt, times = 100.0, .05, []
    more = [3, 1.8, 1.3, 1.1, 1.05, 1, 1, 1, 1, 1, 1]
    for k in range(int(330 / dt) + 1):
        i = np.interp(q, range(0, 101, 10), LIPO) / (4 + .1 * np.interp(q, range(0, 101, 10), more))
        times.append((k * dt, q, 4 * i))
        q -= i * dt / 360 * 100
    times = np.array(times)
    assert np.abs(np.interp(times[:, 0], t, left) - times[:, 1]).max() < .05
    assert np.abs(np.interp(times[:, 0], tv, v) - times[:, 2]).max() < .004


def test_one_that_starts_half_empty_and_one_that_is_charged():
    _, [(_, left)] = over(loop("BATTERY", 9 - .5, capacity_mah=1000, charge=50), 360, "charge(BT1)")
    near(left[0], 50, 1e-6)
    near(left[-1], 40, 1e-3)
    d = build(sym("SUPPLY", "PS1", volts=5), sym("R", "R1", ohms=1), sym("BATTERY_LIPO_1S", "BT1", capacity_mah=100, charge=20), wire("PS1.+", "R1.1"), wire("R1.2", "BT1.+"), wire("PS1.-", "BT1.-"))
    r, [(t, left), (ti, i)] = over(d, 100, "charge(BT1)", "I(R1)")
    near(left[-1] - 20, np.trapezoid(i, ti) / 3.6 / 100 * 100, 1e-3)
    assert left[-1] > 40 and not r["over"]


def test_empty_is_said_and_steady_running_has_no_jump():
    r, [(t, v)] = over(loop("BATTERY_LIPO_1S", 4, capacity_mah=100), 450, "BT1", start="off")
    assert len(r["over"]) == 1 and "BT1 is empty after 38" in r["over"][0] and "harms" in r["over"][0], r["over"]
    assert v[-1] < 1
    r, _ = over(loop("BATTERY", 8.5, capacity_mah=1000), 36, "BT1")
    assert any("gave 10 mAh" in n and "99 % left" in n for n in r["notes"]), r["notes"]


def test_a_short_peak_is_told_and_only_what_it_cannot_keep_up_is_too_much():
    """Filling a capacitor, the current falls as e^(-t/RC), so that its heat over 1 s is known. Full, 4 AA cells give 6.4 V through 0.6 ohm, and may give 1 A."""
    for rc in (.1, .2):
        d = build(sym("BATTERY_4AA", "BT1"), sym("R", "R1", ohms=1, watts=50), sym("C", "C1", farads=rc / 1.6), wire("BT1.+", "R1.1"), wire("R1.2", "C1.1"), wire("C1.2", "BT1.-"))
        r, _ = over(d, 3, "C1", start="off")
        amps = 4 * math.sqrt(rc / 2 * (1 - math.exp(-2 / rc)))
        said = next(s for s in [*r["over"], *r["notes"]] if "keep up" in s)
        assert (said in r["over"]) == (amps > 1) == (rc == .2), said
        assert f" {fmt(amps, 'A')}" in said, said
    for seconds in (.1, 3):
        r, _ = over(loop("BATTERY_4AA", 3), seconds, "BT1")
        assert len(r["over"]) == 1 and "keep up: 1.78 A" in r["over"][0], r["over"]


def test_a_driven_battery_does_as_it_is_told():
    _, [(t, v)] = over(loop("BATTERY_LIPO_1S", 1e5), 1, "BT1", drive={"BT1": [[0, 4], [.5, 2]]})
    near(np.interp(.4, t, v), 4, 1e-3)
    near(v[-1], 2, 1e-3)
    d = loop("BATTERY_LIPO_1S", 100, charge=50)
    _, drive, _, words = broken(d.data, {"dip": "BT1", "from": .5}, 1)
    near(drive["BT1"][0][1], 3.84, 1e-6)
    assert "1.92 V" in words


def test_how_long_it_lasts():
    r = analyses.run(loop("BATTERY", 9 - .5, capacity_mah=1000).data, "life")
    near(r["x"]["high"], 1, 1e-3)
    assert "BT1 is empty after 1 hours" in r["notes"][0], r["notes"]
    d = loop("BATTERY_LIPO_1S", 4, capacity_mah=100)
    want = analyses.run(d.data, "life")
    _, [(t, left)] = over(d, 450, "charge(BT1)")
    near(want["x"]["high"] * 3600, t[np.argmax(left <= 0)], .003)
    near(analyses.run(d.data, "life", amps=.05)["x"]["high"], 2, 1e-6)
    r = analyses.run(d.data, "life", show="I(R1)", points=10)
    near(r["traces"][0]["y"][0], 4.2 / 4.06, 1e-3)


def test_what_stops_on_the_way():
    d = build(sym("BATTERY_9V", "BT1"), sym("DEVICE", "X1", v_min=7, v_max=11, amps=.05), wire("BT1.+", "X1.V+"), wire("X1.GND", "BT1.-"))
    r = analyses.run(d.data, "life", points=1000)
    left = next(c / 100 for c in range(0, 10001) if cells.pack({"volts": 9, "r_internal": 1.7, "capacity_mah": 550, "chemistry": "alkaline", "charge": c / 100}).at(c / 100)[0]
                - .05 * cells.pack({"volts": 9, "r_internal": 1.7, "capacity_mah": 550, "chemistry": "alkaline"}).at(c / 100)[1] >= 7)
    near(r["x"]["high"], 550 / 50 * (1 - left / 100), .003)
    assert "X1 no longer gets" in r["notes"][0]


def test_two_in_a_row_share_the_current():
    d = build(sym("BATTERY_AA", "BT1"), sym("BATTERY_AAA", "BT2"), sym("R", "R1", ohms=30), wire("BT1.+", "BT2.-"), wire("BT2.+", "R1.1"), wire("R1.2", "BT1.-"))
    r = analyses.run(d.data, "life")
    left = {t["name"]: t["y"][-1] for t in r["traces"]}
    assert left["charge(BT2)"] == 0
    near(100 - left["charge(BT1)"], 100 * 1100 / 2500, .01)


def test_what_is_refused():
    d = loop("BATTERY", 10)
    for cmd, words in (({"charge": 120}, "charge"), ({"chemistry": "plutonium"}, "chemistry can be"), ({"capacity_mah": 0}, "capacity_mah")):
        try:
            d._one({"do": "set_props", "ref": "BT1", "props": cmd}, 0)
        except CommandError as e:
            assert words in str(e), e
        else:
            raise AssertionError(cmd)
    for kind, ask, words in (("life", {"battery": "R1"}, "isn't a battery"), ("life", {"amps": -1}, "amps")):
        try:
            analyses.run(d.data, kind, **ask)
        except CommandError as e:
            assert words in str(e), e
        else:
            raise AssertionError(ask)
    plain = build(sym("SUPPLY", "PS1"), sym("R", "R1", ohms=100), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-"))
    try:
        analyses.run(plain.data, "life")
    except CommandError as e:
        assert "no battery" in str(e)
    assert math.isclose(cells.pack({"volts": 12, "capacity_mah": 1, "chemistry": "li-ion"}).cells, 3)
