"""Fast signals on a board. The expected ohms come from Hammerstad and Jensen's formula for a track over a plane and from the exact answer for a thin one between two; the lengths are added up by hand."""
import math

from test_layers import refused
from test_solve import build, sym, wire

from atlas.elec import signals
from atlas.elec.board import Board
from atlas.elec.circuit import Circuit
from atlas.elec.signals import Lines, impedance, width_of
from atlas.rules import check
from scipy.special import ellipk  # after atlas, which knows where scipy is

PLANE = [{"net": "GND", "layer": "in1"}]


def link(layers=4, pours=PLANE, w=.35, **wants):
    """Two headers 30 mm apart. Pins 1 and 2 are joined by straight tracks; 4 is ground."""
    d = build(sym("HEADER_4", "J1"), sym("HEADER_4", "J2"), *(wire(f"J1.{k}", f"J2.{k}") for k in range(1, 5)), {"do": "add_label", "net": "GND", "at": [9, 9], "id": "G"}, wire("G", "J1.4"),
              {"do": "set_board", "size": [42, 20], "layers": layers, "pours": pours}, *({"do": "place_part", "ref": r, "at": [x, 14], "rot": 270} for r, x in (("J1", 6), ("J2", 36))))
    pad = pads(d)
    for k in (1, 2):
        d._one({"do": "add_track", "net": f"J1.{k}", "pts": [pad[f"J1.{k}"], pad[f"J2.{k}"]], "w": w, "id": f"T{k}"}, 0)
    if wants:
        d._one({"do": "set_fast_nets", "name": "LINK", **wants}, 0)
    return d


def pads(d):
    return {i.id: i.center for i in Board(Circuit(d.data)).items if i.kind == "pad"}


def found(d, rule):
    return [f for f in check(d, ["board"]).findings if f.rule == rule]


def jensen(w, h, er):
    """A track without thickness over a plane, to 0.2 %."""
    u = w / h
    f = 6 + (2 * math.pi - 6) * math.exp(-(30.666 / u) ** .7528)
    a = 1 + math.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + .432)) / 49 + math.log(1 + (u / 18.1) ** 3) / 18.7
    k = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * .564 * ((er - .9) / (er + 3)) ** .053)
    return 376.73 / (2 * math.pi) * math.log(f / u + math.sqrt(1 + 4 / u ** 2)) / math.sqrt(k), math.sqrt(k) / .299792458


def test_a_track_over_a_plane():
    for w, h, er in ((.35, .21, 4.3), (.2, .1, 3.7), (1, .21, 4.3), (.15, .3, 4.3)):
        z, ps = impedance(w, .001, h, None, er)
        want, slow = jensen(w, h, er)
        assert abs(z / want - 1) < .02 and abs(ps / slow - 1) < .02, (w, h, z, want, ps, slow)
    assert impedance(.35, .035, .21)[0] < impedance(.35, .001, .21)[0], "thicker copper has fewer ohms"


def test_a_track_between_two_planes():
    for w, b in ((.2, .6), (.4, .6), (.15, .4)):
        k = 1 / math.cosh(math.pi * w / 2 / b)
        want = 30 * math.pi / math.sqrt(4.3) * ellipk(k * k) / ellipk(1 - k * k)
        z, ps = impedance(w, .001, (b - .001) / 2, (b - .001) / 2)
        assert abs(z / want - 1) < .02 and abs(ps - math.sqrt(4.3) / .299792458) < .01, (z, want, ps)


def test_a_pair_far_apart_is_two_single_tracks():
    one = impedance(.2, .035, .21)[0]
    assert abs(impedance(.2, .035, .21, gap=10.)[0] / (2 * one) - 1) < .01
    assert impedance(.2, .035, .21, gap=.15)[0] < 1.6 * one
    w = width_of(50, .035, .21)
    assert abs(impedance(w, .035, .21)[0] - 50) < .3 and width_of(500, .035, .21) is None


def test_the_length_goes_from_pad_to_pad_through_vias():
    d = link()
    lines = Lines(Board(Circuit(d.data)))
    assert abs(lines.way("N-J1.1")[0] - 30) < .01, lines.way("N-J1.1")
    p = pads(d)
    d._one({"do": "delete_track", "id": "T1"}, 0)
    (ax, ay), (bx, by) = p["J1.1"], p["J2.1"]
    for pts, layer in (([[ax, ay], [ax + 5, ay], [ax + 5, ay + 3], [ax + 10, ay + 3]], "top"), ([[ax + 10, ay + 3], [bx, ay + 3], [bx, by]], "bottom")):
        d._one({"do": "add_track", "net": "J1.1", "pts": pts, "layer": layer, "w": .35}, 0)
    lines = Lines(Board(Circuit(d.data)))
    assert lines.way("N-J1.1") is None, "the two halves aren't joined yet"
    d._one({"do": "add_via", "net": "J1.1", "at": [ax + 10, ay + 3]}, 0)
    mm, _, vias = Lines(Board(Circuit(d.data))).way("N-J1.1")
    assert abs(mm - (36 + 1.6 - .035)) < .01 and vias == 1, (mm, vias)


def test_the_right_width_passes_and_the_wrong_one_says_which_would():
    assert not found(link(nets=["J1.1"], ohms=50), "P10")
    f = found(link(w=.2, nets=["J1.1"], ohms=50), "P10")
    assert len(f) == 1 and 64 < f[0].measured < 70 and "Make it 0.3" in f[0].fix, [(x.message, x.fix) for x in f]


def test_a_better_board_material_changes_the_answer():
    d = link(nets=["J1.1"], ohms=50, tolerance=5)
    assert not found(d, "P10")
    d._one({"do": "set_laminate", "er": 3.0, "source": "a test"}, 0)
    assert found(d, "P10")


def test_a_track_over_nothing_or_over_a_gap_is_found():
    f = found(link(pours=[], nets=["J1.1"], ohms=50), "P12")
    assert f and "under it" in f[0].message
    d = link(nets=["J1.1"], ohms=50)
    assert not found(d, "P12")
    x = pads(d)["J1.1"][0]
    d._one({"do": "add_track", "net": "J1.3", "pts": [[x + 15, 2], [x + 15, 18]], "layer": "in1", "w": .3}, 0)
    f = found(d, "P12")
    assert f and .8 < f[0].measured < 4, [x.message for x in f]


def test_a_pair_is_judged_as_two():
    d = link(pairs=[["J1.1", "J1.2"]], pair_ohms=90, skew=.1)
    f = found(d, "P10")
    assert [x.title for x in f] == ["Pair comes apart"], [x.message for x in f]      # 2.54 mm is not side by side
    assert not found(d, "P11")
    p = pads(d)
    d._one({"do": "clear_tracks"}, 0)
    y = (p["J1.1"][1] + p["J1.2"][1]) / 2
    for k, off in ((1, .175), (2, -.175)):
        s = 1 if p[f"J1.{k}"][1] > y else -1
        (ax, ay), (bx, by) = p[f"J1.{k}"], p[f"J2.{k}"]
        d._one({"do": "add_track", "net": f"J1.{k}", "pts": [[ax, ay], [ax + 2, y + s * .175], [bx - 2, y + s * .175], [bx, by]], "w": .2}, 0)
    d._one({"do": "set_fast_nets", "name": "LINK", "pair_ohms": round(impedance(.2, .035, .21, gap=.15)[0]), "loose": 2.5}, 0)
    assert not found(d, "P10") and not found(d, "P11"), [x.message for r in ("P10", "P11") for x in found(d, r)]


def test_lengths_have_to_match():
    d = link(nets=["J1.1", "J1.2"], match=.5, longest=33)
    assert not found(d, "P11")
    p = pads(d)
    d._one({"do": "delete_track", "id": "T1"}, 0)
    (ax, ay), (bx, by) = p["J1.1"], p["J2.1"]
    d._one({"do": "add_track", "net": "J1.1", "pts": [[ax, ay], [ax, ay + 2], [bx, by + 2], [bx, by]], "w": .35}, 0)
    f = {x.where["kind"]: x for x in found(d, "P11")}
    assert set(f) == {"match", "long"} and abs(f["match"].measured - 4) < .01, f
    assert f["match"].key != f["long"].key, "accepting one must not accept the other"


def test_a_net_that_is_not_routed_is_not_a_pass():
    d = link(nets=["J1.3"], ohms=50, longest=40)
    assert {f.title for r in ("P10", "P11") for f in found(d, r)} == {"Fast track not measured"}


def test_refuses_wishes_that_make_no_sense():
    d = link(nets=["J1.1"], ohms=50)
    for words, more in (("no net", {"nets": ["J9.1"], "ohms": 50}), ("say what", {"nets": ["J1.2"]}), ("pair_ohms and skew", {"nets": ["J1.2"], "skew": 1}), ("already belongs", {"nets": ["J1.1"], "ohms": 50}), ("same net", {"pairs": [["J1.1", "J2.1"]], "pair_ohms": 90})):
        refused(words, d, do="set_fast_nets", name="OTHER", **more)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
