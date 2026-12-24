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
