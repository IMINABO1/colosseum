"""The etching sheet is the right size, the right way round, and says what a home-made board needs."""
import re
import sys
import tempfile
import time
from pathlib import Path

from test_board import errs, small
from test_solve import build, sym, wire

from atlas import etch, export
from atlas.elec.board import HOME, Board
from atlas.elec.circuit import Circuit

PT = 25.4 / 72


def routed(made=None):
    d = small()
    if made:
        d._one({"do": "set_board", "made": made}, 0)
    out = d._one({"do": "autoroute"}, 0)
    assert out["unfinished"] == [], out
    return d


def pages(d):
    with tempfile.TemporaryDirectory() as t:
        raw = export.etching_sheet(d, Path(t))[0].read_bytes()
    assert raw.startswith(b"%PDF-") and raw.rstrip().endswith(b"%%EOF") and b"/PrintScaling /None" in raw
    for n, at in enumerate(re.findall(rb"^(\d{10}) 00000 n", raw, re.M), 1):
        assert raw[int(at):].startswith(b"%d 0 obj" % n), n
    boxes = [[float(v) * PT for v in m.split()] for m in re.findall(rb"/MediaBox \[([^\]]+)\]", raw)]
    return [(b[2], b[3], s.decode("cp1252")) for b, s in zip(boxes, re.findall(rb"stream\n(.*?)\nendstream", raw, re.S))]


def discs(body):
    """Centre and diameter of every filled circle, in mm on the paper."""
    assert body.startswith(f"{72 / 25.4:.6f} 0 0 {72 / 25.4:.6f} 0 0 cm")
    return [(float(x) - (float(x) - float(l)) / 2, float(y), round(float(x) - float(l), 2)) for x, y, l in
            re.findall(r"^(\S+) (\S+) m (?:\S+ ){6}c (?:\S+ ){4}(\S+) \S+ c .* f$", body, re.M)]


def test_top_is_mirrored_and_bottom_is_not():
    d = routed()
    b = Board(Circuit(d.data))
    (_, _, top), (_, _, bottom), *_ = pages(d)
    pads = {i.id: i.center for i in b.items if i.kind == "pad" and len(i.pts) == 1 and i.drill}
    far, near = pads["J2.4"], pads["J1.2"]
    for body, sign in ((top, -1), (bottom, 1)):
        got = discs(body)
        spots = [g for g in got if g[2] == .5]
        dx, dy = sign * (far[0] - near[0]), far[1] - near[1]
        assert any(abs(q[0] - p[0] - dx) < .001 and abs(q[1] - p[1] - dy) < .001 for p in spots for q in spots), sign
        assert len(spots) == len([i for i in b.items if i.drill]), len(spots)
    assert "top copper" in top and "bottom copper" in bottom


def test_paper_fits_a4_and_letter_and_grows_for_big_boards():
    d = routed()
    assert all(abs(w - 210) < .01 and abs(h - 279.4) < .01 for w, h, _ in pages(d))
    d._one({"do": "set_board", "size": [200, 100]}, 0)
    assert abs(pages(d)[0][0] - 279.4) < .01
    d._one({"do": "set_board", "size": [300, 250]}, 0)
    w, h, _ = pages(d)[0]
    assert w > 320 and h > 280


def test_a_side_with_nothing_to_etch_gets_no_page():
    d = build(sym("TERMINAL_2", "J1"), sym("HEADER_4", "J2"), wire("J1.1", "J2.1"), {"do": "set_board", "size": [40, 26]}, {"do": "place_part", "ref": "J1", "at": [7, 13], "rot": 270},
              {"do": "place_part", "ref": "J2", "at": [25, 13]}, {"do": "add_track", "net": "J1.1", "layer": "bottom", "pts": [[7, 13], [25, 13]]})
    b = Board(Circuit(d.data))
    assert etch.sides(b) == ["bottom"] and len(pages(d)) == 2
    assert etch.solder_on_top(b) == []
    d._one({"do": "clear_tracks"}, 0)
    d._one({"do": "add_track", "net": "J1.1", "layer": "top", "pts": [[7, 13], [25, 13]]}, 0)
    b = Board(Circuit(d.data))
    assert etch.sides(b) == ["top"] and etch.solder_on_top(b) == ["J1.1", "J2.1"]


def test_loose_islands_of_fill_are_left_out():
    d = routed()
    d._one({"do": "add_track", "net": "J1.1", "layer": "bottom", "pts": [[8, 22], [14, 22], [14, 28], [8, 28], [8, 22]]}, 0)
    b = Board(Circuit(d.data))
    x0, y0, _, _ = b.bounds
    i, j = round((11 - x0) / b.rules["grid"]), round((25 - y0) / b.rules["grid"])
    kept = etch._fill(b, "bottom")
    assert b.pours["bottom"][1][i, j] and not kept[i, j]
    assert kept.sum() > .8 * b.pours["bottom"][1].sum()


def test_home_settings_route_cleanly_and_go_back():
    d = routed("home")
    assert errs(d) == set(), errs(d)
    b = Board(Circuit(d.data))
    track, gap = etch.finest(b)
    assert track >= .3 and gap >= HOME["clearance"] - 1e-3, (track, gap)
    d._one({"do": "set_board", "made": "factory"}, 0)
    assert Board(Circuit(d.data)).rules["track"] == .3 and not d.data["pcb"]["rules"]
    d._one({"do": "set_board", "made": "home", "rules": {"track": .8}}, 0)
    assert Board(Circuit(d.data)).rules["track"] == .8
    try:
        d._one({"do": "set_board", "made": "garage"}, 0)
    except Exception as e:
        assert "home or factory" in str(e), e
    else:
        raise AssertionError("accepted")


def test_odd_names_do_not_break_the_file():
    d = routed()
    d.data["name"] = "Fan (12 V) \\ 10 Ω ☀ 温度"
    assert "Fan \\(12 V\\) \\\\ 10 ohm" in pages(d)[0][2]


def test_no_board_no_sheet():
    with tempfile.TemporaryDirectory() as t:
        assert export.etching_sheet(build(sym("R", "R1")), Path(t)) == []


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
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
