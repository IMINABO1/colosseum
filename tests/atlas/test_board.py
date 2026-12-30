import sys
import tempfile
import time

from test_code_tests import saved
from test_solve import build, sym, wire

from atlas.elec import board as pcb
from atlas.elec.board import Board, width_for
from atlas.elec.circuit import Circuit
from atlas.doc import CommandError
from atlas.rules import RULES, check


def small():
    d = build(sym("TERMINAL_2", "J1"), sym("R", "R1", ohms=1000), sym("LED", "D1"), sym("INA169", "U1"), sym("C", "C1"), sym("HEADER_4", "J2"),
              {"do": "add_label", "net": "GND", "at": [9, 9], "id": "G"}, wire("G", "J1.2"), wire("G", "U1.GND"), wire("G", "C1.2"), wire("G", "J2.4"), wire("G", "D1.K"),
              wire("J1.1", "U1.V+"), wire("U1.V+", "C1.1"), wire("J1.1", "J2.1"), wire("U1.VIN+", "J2.2"), wire("U1.VIN-", "J2.3"), wire("U1.OUT", "R1.1"), wire("R1.2", "D1.A"),
              {"do": "set_board", "size": [42, 32], "holes": [{"at": [3, 3], "d": 3.2}, {"at": [39, 29], "d": 3.2}], "pours": [{"net": "GND", "layer": "bottom"}]},
              {"do": "place_part", "ref": "J1", "at": [6, 16], "rot": 270}, {"do": "place_part", "ref": "U1", "at": [22, 16]}, {"do": "place_part", "ref": "C1", "at": [22, 21]},
              {"do": "place_part", "ref": "R1", "at": [16, 9]}, {"do": "place_part", "ref": "D1", "at": [23, 7]}, {"do": "place_part", "ref": "J2", "at": [35, 20], "rot": 270})
    return d


def errs(d):
    return {f.rule for f in check(d, ["board"]).errors}


def test_autoroute_finishes_clean():
    d = small()
    assert errs(d) == {"P03"}, [f.message for f in check(d, ["board"]).errors]
    out = d._one({"do": "autoroute"}, 0)
    assert out["unfinished"] == [], out
    assert errs(d) == set(), [f.message for f in check(d, ["board"]).errors]
    assert not Board(Circuit(d.data)).missing()


def test_slide_switch_and_5mm_led():
    d = build(sym("TERMINAL_2", "J1"), sym("SWITCH", "SW1"), sym("R", "R1", ohms=560), sym("LED", "D1"), wire("J1.1", "SW1.1"), wire("SW1.2", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "J1.2"),
              {"do": "set_footprint", "ref": "SW1", "footprint": "SW_Slide_SPDT"}, {"do": "set_footprint", "ref": "D1", "footprint": "LED_5mm"}, {"do": "set_board", "size": [40, 26]},
              {"do": "place_part", "ref": "J1", "at": [7, 13], "rot": 270}, {"do": "place_part", "ref": "SW1", "at": [22, 20]}, {"do": "place_part", "ref": "R1", "at": [22, 12]},
              {"do": "place_part", "ref": "D1", "at": [32, 8]})
    d._one({"do": "autoroute"}, 0)
    assert errs(d) == set(), [f.message for f in check(d, ["board"]).errors]
    try:
        d._one({"do": "set_footprint", "ref": "D1", "footprint": "LED_D5"}, 0)
    except Exception as e:
        assert "LED_5mm" in str(e), e
    else:
        raise AssertionError("a wrong footprint was accepted")


def test_short_on_the_board_and_edge():
    d = small()
    d._one({"do": "autoroute"}, 0)
    d._one({"do": "add_track", "net": "J1.1", "pts": [[6, 16], [6, 10.9]]}, 0)
    f = [x for x in check(d, ["board"]).errors if x.rule == "P01"]
    assert f and f[0].title == "Short circuit on the board"
    d = small()
    d._one({"do": "add_track", "net": "GND", "pts": [[10, .1], [20, .1]]}, 0)
    assert "P04" in errs(d)


def test_one_track_across_many_is_one_problem():
    from atlas.elec.board import Copper, distance, meeting
    from atlas.rules import Context
    d = small()
    d._one({"do": "autoroute"}, 0)
    net = next(t["net"] for t in d.data["pcb"]["tracks"].values())
    old, line = Context(d).board, [(1, 16), (41, 16)]
    hits = {}
    for y in range(2, 31):
        ends = [(1, y), (41, y)]
        got = old.in_the_way([Copper("", net, ("top",), ends, .15, "track")])
        if len(got) > len(hits):
            hits, line = got, ends
    assert len(hits) >= 3, hits
    new = d._one({"do": "add_track", "net": net, "pts": [list(p) for p in line], "w": .3}, 0)
    f = [x for x in check(d, ["board"]).errors if x.rule == "P01"]
    assert len(f) == 1 and f[0].where["tracks"] == [new] and set(f[0].where["items"]) == {new, *hits}, [x.message for x in f]
    assert len(f[0].where["points"]) == len(hits) and all(abs(y - line[0][1]) < 1 for _, y in f[0].where["points"]), "the marks are on the track"
    a, b = Copper("a", "A", ("top",), [(0, 0), (10, 0)], .1, "track"), Copper("b", "B", ("top",), [(4, -5), (4, 5)], .1, "track")
    c = Copper("c", "C", ("top",), [(7, 1), (7, 5)], .1, "track")
    assert meeting(a, b) == (4, 0) and meeting(a, c) == (7, .5) and distance(a, b) < 0


def test_labels_do_not_cover_each_other():
    from atlas.draw.board2d import _marks
    from atlas.draw.display import Drawing
    from atlas.rules import Context, found
    d, b = Drawing(unit=2), Context(small()).board
    _marks(d, b, [found("", title="Short circuit on the board", point=[10 + k * .2, 10]) for k in range(9)])
    assert len(d.tags) == 5 and sum(o.kind == "circle" for o in d.ops) == 9
    assert all(abs(p.at[1] - q.at[1]) > 1.6 for i, p in enumerate(d.tags) for q in d.tags[i + 1:])


def test_overlap_and_width():
    d = small()
    d._one({"do": "place_part", "ref": "C1", "at": [22.5, 16.5]}, 0)
    assert "P06" in errs(d)
    assert abs(width_for(1.0) - .30) < .02, width_for(1.0)
    assert abs(width_for(3.0) - 1.37) < .05, width_for(3.0)


def test_board_is_a_solid():
    from atlas.elec.board3d import board_solid
    b = board_solid(small().data)
    assert len(b.solid.solids()) == 1 and b.solid.is_valid
    assert 42 * 32 * 1.6 < b.solid.volume < 42 * 32 * 1.6 + 3000


def two_tracks(x, clearance=None):
    """Two nets side by side, the second track bent to this x."""
    d = build(sym("TERMINAL_2", "J1"), sym("TERMINAL_2", "J2"), wire("J1.1", "J2.1"), wire("J1.2", "J2.2"), {"do": "set_board", "size": [50, 32]},
              {"do": "place_part", "ref": "J1", "at": [15, 8]}, {"do": "place_part", "ref": "J2", "at": [15, 24]}, {"do": "add_track", "net": "J1.1", "id": "T1", "pts": [[15, 8], [15, 24]], "w": .3})
    lay(d, x)
    return d


def lay(d, x):
    if "T2" in d.data["pcb"]["tracks"]:
        d._one({"do": "delete_track", "id": "T2"}, 0)
    d._one({"do": "add_track", "net": "J1.2", "id": "T2", "pts": [[20.08, 8], [20.08, 11], [x, 16], [20.08, 21], [20.08, 24]], "w": .3}, 0)


def close_copper(d):
    return next(f for f in check(d, ["board"]).findings if f.rule == "P01")


def test_accepting_a_small_gap_does_not_accept_a_short_or_a_smaller_gap():
    d = two_tracks(15.4)
    f = close_copper(d)
    assert "0.10 mm apart" in f.message
    d._one({"do": "waive", "finding": f.key, "reason": "looked at it"}, 0)
    assert close_copper(d).waived and check(d, ["board"]).ok
    lay(d, 15.35)
    assert not close_copper(d).waived
    lay(d, 14.8)
    f = close_copper(d)
    assert "short circuit" in f.message and not f.waived and not check(d, ["board"]).ok
    d._one({"do": "waive", "finding": f.key, "reason": "joined on purpose"}, 0)
    assert close_copper(d).waived
    lay(d, 15.4)
    assert close_copper(d).waived == "looked at it"
    d.data["pcb"].setdefault("rules", {})["clearance"] = .25
    assert not close_copper(d).waived, "it was accepted against a smaller limit"


def test_accepting_a_track_across_many_does_not_accept_one_more():
    d = small()
    d._one({"do": "autoroute"}, 0)
    d._one({"do": "add_track", "net": "J1.1", "id": "T900", "pts": [[4, 9], [38, 9]]}, 0)
    f = next(f for f in check(d, ["board"]).errors if f.rule == "P01" and "T900" in f.where["items"])
    assert "Short circuit" in f.title and len(f.where["items"]) > 3, f
    d._one({"do": "waive", "finding": f.key, "reason": "x"}, 0)
    d._one({"do": "delete_track", "id": "T900"}, 0)
    d._one({"do": "add_track", "net": "J1.1", "id": "T900", "pts": [[4, 9], [35, 9], [35, 20]]}, 0)
    assert any(f.rule == "P01" and "T900" in f.where["items"] for f in check(d, ["board"]).errors)


def test_an_accepted_gap_follows_a_renamed_net():
    with tempfile.TemporaryDirectory() as t:
        d = saved(two_tracks(15.4), t)
        was = close_copper(d).key
        d.apply({"do": "waive", "finding": was, "reason": "x"})
        d.apply({"do": "rename_symbol", "ref": "J1", "to": "X1"})
        assert close_copper(d).key != was and close_copper(d).waived == "x", (close_copper(d).key, d.data["rules"]["waive"])


def test_rules_that_do_not_exist_are_refused():
    for wrong in (["pcb"], ["board", "pcb"], "board"):
        try:
            check(small(), wrong)
            raise AssertionError("not refused")
        except CommandError as e:
            assert "nothing was checked" in str(e)
    d = small()
    assert check(d, ["board"]).ran["board"] > 0
    d.data["rules"]["severity"] = {k: "off" for k, r in RULES.items() if r.domain == "board"}
    assert check(d, ["board"]).ran == {"board": 0}


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t:.1f}s")
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
