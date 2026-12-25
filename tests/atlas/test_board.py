import sys
import time

from test_solve import build, sym, wire

from atlas.elec import board as pcb
from atlas.elec.board import Board, width_for
from atlas.elec.circuit import Circuit
from atlas.rules import check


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
