"""Power on the board, against hand calculations: a track is length over cross-section, a via a thin tube, a sheet has so many ohms a square, and a capacitor on a short track is one coil, one resistor and one capacitor in a row."""
import math
import time

import numpy as np
from test_layers import refused, routed
from test_signals import pads
from test_solve import build, sym, wire

from atlas.elec.board import Board
from atlas.elec.circuit import Circuit
from atlas.elec.signals import impedance
from atlas.elec.supply import MU0, PLATING, WARM, Copper, capacitors, lost, steady
from atlas.rules import check

RHO = 1.72e-5 * WARM


def rail(amps=1.0, w=1.0, layers=2, pours=(), parts=(), x=36, size=(42, 20), caps=(), **wants):
    """A connector that feeds another 30 mm away: pin 1 is the supply and pin 4 ground, each on a straight track of its own."""
    d = build(sym("HEADER_4", "J1"), sym("HEADER_4", "J2"), wire("J1.1", "J2.1"), wire("J1.4", "J2.4"), {"do": "add_label", "net": "GND", "at": [9, 9], "id": "G"}, wire("G", "J1.4"), {"do": "add_label", "net": "V5", "at": [9, 2], "id": "P"}, wire("P", "J1.1"), *parts,
              {"do": "set_board", "size": list(size), "layers": layers, "pours": list(pours)}, {"do": "place_part", "ref": "J1", "at": [6, 14], "rot": 270}, {"do": "place_part", "ref": "J2", "at": [x, 14], "rot": 270}, *caps)
    p = pads(d)
    for k, net in ((1, "V5"), (4, "GND")):
        if w and not (k == 4 and pours):
            d._one({"do": "add_track", "net": net, "pts": [p[f"J1.{k}"], p[f"J2.{k}"]], "w": w, "id": f"T{k}"}, 0)
    if amps:
        d._one({"do": "set_supply", "net": "V5", "volts": 5, "source": "J1.1", "loads": {"J2.1": amps}, "drop": 1, **wants}, 0)
    return d


def board(d):
    return Board(Circuit(d.data))


def found(d, rule):
    return [f for f in check(d, ["board"]).findings if f.rule == rule]


def test_a_track_loses_its_length_over_its_cross_section():
    d = rail(amps=2)
    want = 2 * 2 * RHO * 30 / (1.0 * .035)
    got = lost(board(d), None, "V5", d.data["pcb"]["supplies"]["V5"])["loss"]["J2.1"]
    assert abs(got / want - 1) < .001, (got, want)
    f = found(d, "P14")
    assert len(f) == 1 and abs(f[0].measured - want) < 1e-4 and f[0].limit == .05, [x.message for x in f]
    assert not found(rail(amps=2, w=2.5), "P14")


def test_a_via_is_a_thin_tube():
    d = rail(w=0)
    p = pads(d)
    (ax, ay), (bx, by) = p["J1.1"], p["J2.1"]
    for k, (a, b, z) in enumerate((((ax, ay), (15, ay), "top"), ((15, ay), (25, ay), "bottom"), ((25, ay), (bx, by), "top"))):
        d._one({"do": "add_track", "net": "V5", "pts": [a, b], "layer": z, "w": 1, "id": f"T{k + 10}"}, 0)
    for x in (15, 25):
        d._one({"do": "add_via", "net": "V5", "at": [x, ay]}, 0)
    b = board(d)
    cu = Copper(b, "V5")
    v = cu.volts({"J2.1": -1.0}, "J1.1")
    tube = RHO * (1.6 - .035) / (math.pi * ((b.rules["via_drill"] / 2 + PLATING) ** 2 - (b.rules["via_drill"] / 2) ** 2))
    want = RHO * 30 / .035 + 2 * tube
    assert abs(-v[cu.pads["J2.1"]] / want - 1) < .002, (v[cu.pads["J2.1"]], want)
    assert all(abs(a - 1) < 1e-6 for a in cu.through_vias(v).values()) and len(cu.through_vias(v)) == 2


def test_a_sheet_between_two_round_contacts():
    """Two round contacts far from the edge of a wide sheet: R = (ohms a square / pi) * ln(D / r)."""
    d = rail(amps=0, w=0, size=(200, 200), pours=[{"net": "GND", "layer": "bottom"}])
    for ref, x in (("J1", 85), ("J2", 115)):
        d._one({"do": "place_part", "ref": ref, "at": [x, 100], "rot": 270}, 0)
    cu = Copper(board(d), "GND")
    v = cu.volts({"J2.4": -1.0}, "J1.4")
    pad = next(i for i in board(d).items if i.id == "J1.4")
    r = math.sqrt(abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pad.outline(), [*pad.outline()[1:], pad.outline()[0]]))) / 2 / math.pi)
    want = RHO / .035 / math.pi * math.log(30 / r)
    assert abs(-v[cu.pads["J2.4"]] / want - 1) < .1, (v[cu.pads["J2.4"]], want)


def test_a_filled_area_helps_and_a_cut_in_it_is_seen():
    g = dict(volts=5, source="J1.1", loads={"J2.1": 2.0}, drop=1)
    loss = lambda d: lost(board(d), None, "V5", g)["loss"]["J2.1"]
    tracks, filled = loss(rail(amps=0)), loss(rail(amps=0, pours=[{"net": "GND", "layer": "bottom"}]))
    assert filled < .7 * tracks
    d = rail(amps=0, pours=[{"net": "GND", "layer": "bottom"}])
    d._one({"do": "add_track", "net": "J1.3", "pts": [[20, .7], [20, 17.5]], "layer": "bottom", "w": .4}, 0)
    assert loss(d) > 1.1 * filled


def test_the_circuit_gives_the_currents_when_no_loads_are_given():
    d = build(sym("BATTERY", "BT1", volts=5, r_internal=.001), sym("HEADER_2", "J1"), sym("R", "R1", ohms=10), wire("BT1.+", "J1.1"), wire("BT1.-", "J1.2"), wire("J1.1", "R1.1"), wire("J1.2", "R1.2"), {"do": "add_label", "net": "GND", "at": [9, 9], "id": "G"}, wire("G", "J1.2"),
              {"do": "set_board", "size": [50, 20]}, {"do": "place_part", "ref": "J1", "at": [8, 10], "rot": 270}, {"do": "place_part", "ref": "R1", "at": [35, 10]}, {"do": "autoroute"})
    d._one({"do": "set_supply", "net": "J1.1", "drop": .1}, 0)
    f = found(d, "P14")
    assert f and f[0].title != "Supply not measured" and f[0].where["pins"] == ["R1.1"], [x.message for x in f]


def test_a_via_that_carries_too_much():
    d = rail(amps=8, w=0, drop=50)
    y = pads(d)["J1.1"][1]
    p = pads(d)
    for k, (a, b, z) in enumerate(((p["J1.1"], (20, y), "top"), ((20, y), p["J2.1"], "bottom"))):
        d._one({"do": "add_track", "net": "V5", "pts": [a, b], "layer": z, "w": 2.4, "id": f"T{k + 10}"}, 0)
    d._one({"do": "add_track", "net": "GND", "pts": [p["J1.4"], p["J2.4"]], "w": 2.4}, 0)
    d._one({"do": "add_via", "net": "V5", "at": [20, y]}, 0)
    f = found(d, "P15")
    assert len(f) == 1 and "8 A" in f[0].message and f[0].limit > f[0].measured, [x.message for x in f]
    d._one({"do": "set_supply", "net": "V5", "loads": {"J2.1": .5}}, 0)
    assert not found(d, "P15")


def test_copper_that_is_not_joined_is_not_a_pass():
    f = found(rail(w=0), "P14")
    assert [x.title for x in f] == ["Supply not measured"] and "isn't all joined" in f[0].message


PLANE = [{"net": "GND", "layer": "in1"}]
STEADY = dict(volts=5, ripple=5, step=1, at="J2.1")


def with_cap(farads=1e-6, x=26, own=None, grounded=True, **wants):
    """The rail over a ground plane, with a capacitor whose one pad is on the track, `x` mm from the left, and whose other has a via to the plane."""
    d = rail(amps=0, w=0, layers=4, pours=PLANE, size=(42, 30), parts=(sym("C", "C1", farads=farads), {"do": "set_footprint", "ref": "C1", "footprint": "C_0805"}, wire("C1.1", "J1.1"), wire("C1.2", "J1.4")))
    y = pads(d)["J1.1"][1]
    d._one({"do": "place_part", "ref": "C1", "at": [x, y], "rot": 90}, 0)
    q = pads(d)["C1.1"]
    d._one({"do": "place_part", "ref": "C1", "at": [x + x - q[0], y + y - q[1]], "rot": 90}, 0)
    p = pads(d)
    d._one({"do": "add_track", "net": "V5", "pts": [p["J1.1"], p["J2.1"]], "w": 1.0, "id": "T1"}, 0)
    if grounded:
        cx, cy = p["C1.2"]
        out = [cx, cy + math.copysign(2, cy - y)]
        d._one({"do": "add_track", "net": "GND", "pts": [[cx, cy], out], "w": .5}, 0)
        d._one({"do": "add_via", "net": "GND", "at": out}, 0)
    d._one({"do": "set_supply", "net": "V5", **STEADY, "caps": {"C1": own or {"esr": .01, "esl": 1e-9}}, **wants}, 0)
    return d


def seen(d):
    return steady(board(d), None, "V5", d.data["pcb"]["supplies"]["V5"])


def test_one_capacitor_on_a_track():
    d = with_cap()
    r = seen(d)
    q = pads(d)
    mm = q["J2.1"][0] - q["C1.1"][0]
    z, ps = impedance(1.0, .035, .21)
    henry, ohm = 1e-9 + mm * z * ps * 1e-12, .01 + RHO * mm / .035
    want = np.abs(ohm + 2j * math.pi * r["hz"] * henry + 1 / (2j * math.pi * r["hz"] * 1e-6))
    off = np.abs(r["ohms"] / want - 1)
    assert off.max() < .05, (off.max(), r["hz"][off.argmax()], r["ohms"][off.argmax()], want[off.argmax()])
    assert abs(r["most"] - .25) < 1e-9


def test_a_far_capacitor_is_worse_and_a_large_one_better():
    near, far = seen(with_cap(x=30)), seen(with_cap(x=14))
    assert far["ohms"][-1] > 1.5 * near["ohms"][-1]
    assert seen(with_cap(farads=1e-5))["ohms"][0] < .2 * near["ohms"][0]


def test_the_plane_carries_the_current_of_a_far_capacitor():
    """Between two contacts on a wide pair of planes: L = mu0 h / pi * ln(D / r), and the holes round the pins beside them make it up to a third more."""
    d = rail(amps=0, w=0, layers=4, size=(120, 120), pours=[{"net": "GND", "layer": "in1"}, {"net": "V5", "layer": "in2"}])
    for ref, x in (("J1", 45), ("J2", 75)):
        d._one({"do": "place_part", "ref": ref, "at": [x, 60], "rot": 270}, 0)
    b = board(d)
    cu = Copper(b, "V5", "GND")
    cu.cap[:] = 0
    f = 3e6
    got = cu.ohms_at("J2.1", [("J1.1", 1.0, 0.0, 0.0)], np.array([f]))[0] / (2 * math.pi * f)
    h = cu._under("in2")
    want = MU0 * h / math.pi * math.log(30 / 1.0)      # a square pad of 1.7 mm is about as good as a round one of 2
    assert want < got < 1.33 * want, (got, want)


def test_the_rule_names_what_is_wrong():
    assert not found(with_cap(farads=1e-5, x=30, ripple=20), "P16")
    f = found(with_cap(farads=1e-7), "P16")
    assert len(f) == 1 and "more capacitance" in f[0].fix and f[0].measured > f[0].limit
    f = found(with_cap(farads=1e-5, x=12, ripple=10, upto=30), "P16")
    assert len(f) == 1 and "closer" in f[0].fix, [(x.message, x.fix) for x in f]
    d = with_cap(farads=1e-5)
    d.data["pcb"]["supplies"]["V5"].pop("caps")
    assert capacitors(board(d), "V5", d.data["pcb"]["supplies"]["V5"])[1] == ["C1"] and "not from a datasheet" in found(with_cap(farads=1e-7, own={"esr": .01}), "P16")[0].message


def test_no_capacitor_or_no_plane_is_not_a_pass():
    d = rail(amps=0, layers=4, pours=PLANE)
    d._one({"do": "set_supply", "net": "V5", **STEADY}, 0)
    assert [f.title for f in found(d, "P16")] == ["Supply has no capacitor"]
    assert [f.title for f in found(with_cap(grounded=False), "P16")] == ["Supply has no capacitor"], "its other side goes nowhere"
    d = rail(amps=0)
    d._one({"do": "set_supply", "net": "V5", **STEADY}, 0)
    assert [f.title for f in found(d, "P16")] == ["Supply not measured"]


def test_a_big_board_stays_quick():
    d = rail(amps=0, layers=4, size=(160, 120), pours=[{"net": "GND", "layer": "in1"}, {"net": "V5", "layer": "in2"}])
    d._one({"do": "set_supply", "net": "V5", "volts": 5, "source": "J1.1", "loads": {"J2.1": 3.0}, "drop": 1}, 0)
    b, t = board(d), time.time()
    assert "loss" in lost(b, None, "V5", d.data["pcb"]["supplies"]["V5"])
    Copper(b, "V5", "GND").ohms_at("J2.1", [("J1.1", 1e-5, .01, 1e-9)], np.geomspace(5e4, 2e7, 49))
    assert time.time() - t < 30, time.time() - t


def test_refuses_what_makes_no_sense():
    d = rail(amps=0)
    for words, more in (("no net", {"net": "V9", "drop": 1}), ("say what", {"net": "V5"}), ("needs step", {"net": "V5", "ripple": 5}), ("source", {"net": "V5", "drop": 1, "loads": {"J2.1": 1}}), ("isn't a pin on", {"net": "V5", "drop": 1, "source": "J1.4"}), ("own ground", {"net": "V5", "drop": 1, "ground": "V5"})):
        refused(words, d, do="set_supply", **more)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print("ok", name, round(time.time() - t, 1), "s")
