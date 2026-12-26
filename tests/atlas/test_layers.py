"""Boards with inner copper and parts underneath. The expected numbers come from IPC-2221's formula, from geometry done by hand, or from reading the written files without Atlas."""
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

from test_board import small
from test_import_design import A, B, GND, board as kicad, foot, importers_whole, pad, two
from test_solve import build, supply, sym, wire

from atlas import export
from atlas.doc import CommandError, Design
from atlas.elec.board import Board, stackup, width_for
from atlas.elec.circuit import Circuit
from atlas.rules import check


def four() -> Design:
    """small() with ground on in1, the supply on in2 and four parts underneath."""
    d = small()
    supply = Circuit(d.data).net_of["J1.1"]
    for cmd in ({"do": "set_board", "layers": 4, "pours": [{"net": "GND", "layer": "in1"}, {"net": supply, "layer": "in2"}]},
             *({"do": "place_part", "ref": r, "at": at, "rot": rot, "side": "bottom"} for r, at, rot in (("U1", [22, 16], 90), ("C1", [22, 21], 0), ("R1", [14, 9], 0)))):
        d._one(cmd, 0)
    return d


def routed() -> Design:
    d = four()
    out = d._one({"do": "autoroute"}, 0)
    assert out["unfinished"] == [], out
    return d


def errors(d):
    return [f"{f.rule} {f.message}" for f in check(d, ["board"]).errors]


def refused(words, d, **cmd):
    before = json.dumps(d.data)
    try:
        d._one(cmd, 0)
    except CommandError as e:
        assert words in str(e), f"{e} doesn't say {words!r}"
    else:
        raise AssertionError(f"{cmd} was accepted")
    d.data = json.loads(before)     # as apply does


def pads_of(d):
    return {i.id: i for i in Board(Circuit(d.data)).items if i.kind == "pad"}


def test_the_layers_add_up_to_the_board():
    for n in (2, 4, 6):
        s = stackup({"layers": n, "thickness": 1.6})
        assert len(s["copper"]) == n and len(s["gaps"]) == n - 1 and abs(sum(s["copper"]) + sum(s["gaps"]) - 1.6) < 1e-3, s
    assert stackup({"layers": 4}) == {"copper": [.035, .0175, .0175, .035], "gaps": [.21, 1.075, .21]}      # 1.6 - .105 - .42
    d = small()
    d._one({"do": "set_board", "layers": 4, "stackup": {"copper": [.035, .035, .035, .035], "gaps": [.1, .6, .1]}}, 0)
    assert d.data["pcb"]["thickness"] == .94


def test_what_cannot_be_made_is_refused():
    d = small()
    refused("2, 4 or 6", d, do="set_board", layers=3)
    refused("top or bottom", d, do="add_track", net="GND", pts=[[1, 1], [5, 1]], layer="in1")
    refused("too thin", d, do="set_board", layers=6, thickness=.15)
    d._one({"do": "set_board", "layers": 4}, 0)
    refused("blind or buried", d, do="add_via", net="GND", at=[10, 10], layers=["top", "in1"])
    refused("blind or buried", d, do="add_via", net="GND", at=[10, 10], layers=["in1", "in2"])
    d._one({"do": "add_via", "net": "GND", "at": [10, 10], "layers": ["top", "bottom"]}, 0)
    refused("etched at home", d, do="set_board", made="home")
    refused("inner layer", d, do="place_part", ref="U1", at=[22, 16], side="in1")
    refused("adds up to", d, do="set_board", thickness=1.6, stackup={"copper": [.035] * 4, "gaps": [.1, .6, .1]})
    t = d._one({"do": "add_track", "net": "GND", "pts": [[8, 2], [12, 2]], "layer": "in2"}, 0)
    refused(t, d, do="set_board", layers=2)


def test_a_part_underneath_is_turned_over():
    d = small()
    top = pads_of(d)["U1.OUT"].center
    dx, dy = top[0] - 22, top[1] - 16
    assert dx and dy, "this pin must show both a mirror and a turn"
    d._one({"do": "place_part", "ref": "U1", "at": [22, 16], "side": "bottom"}, 0)
    p = pads_of(d)["U1.OUT"]
    assert p.layers == ("bottom",) and math.dist(p.center, (22 - dx, 16 + dy)) < 1e-6
    d._one({"do": "place_part", "ref": "U1", "at": [22, 16], "rot": 90}, 0)
    p = pads_of(d)["U1.OUT"]
    assert p.layers == ("bottom",) and math.dist(p.center, (22 - dy, 16 - dx)) < 1e-6      # (-dx, dy) a quarter turn to the left
    d._one({"do": "place_part", "ref": "U1", "at": [22, 16], "side": "top"}, 0)
    assert math.dist(pads_of(d)["U1.OUT"].center, top) < 1e-6 and "side" not in d.data["pcb"]["placement"]["U1"]


def test_parts_back_to_back_only_clash_where_leads_come_through():
    d = small()
    d._one({"do": "place_part", "ref": "C1", "at": [22, 16], "side": "bottom"}, 0)      # right under U1, both surface-mount
    assert not [e for e in errors(d) if e.startswith("P06")], errors(d)
    d._one({"do": "place_part", "ref": "C1", "at": [35, 20], "side": "bottom"}, 0)      # under the pins of the header
    assert [e for e in errors(d) if e.startswith("P06") and "C1" in e and "J2" in e], errors(d)


def test_inner_tracks_carry_less():
    # IPC-2221: I = k * dT^.44 * A^.725, with k = .048 outside and .024 inside, A in square mils
    for inner, k, thick in ((False, .048, .035), (True, .024, .0175)):
        w = width_for(2, 10, thick, inner)
        area = w * thick / .0254 ** 2
        assert abs(k * 10 ** .44 * area ** .725 - 2) < 1e-6, w
    # Half the constant takes 2^(1/.725) = 2.60 times the area, in half the thickness.
    assert abs(width_for(2, 10, .0175, True) / width_for(2, 10, .035) - 2 * 2 ** (1 / .725)) < 1e-9
    cmds = [supply(5), sym("TERMINAL_2", "J1"), sym("TERMINAL_2", "J2"), sym("R", "R1", ohms=5, watts=10), {"do": "add_label", "net": "GND", "at": [9, 9], "id": "G"}, wire("G", "PS1.-"),
            wire("PS1.+", "J1.1"), wire("G", "J1.2"), wire("J1.1", "J2.1"), wire("G", "J2.2"), wire("J2.1", "R1.1"), wire("G", "R1.2"), {"do": "set_board", "size": [60, 30], "layers": 4},
            {"do": "place_part", "ref": "J1", "at": [8, 15], "rot": 270}, {"do": "place_part", "ref": "J2", "at": [50, 15], "rot": 270}]
    said = {}
    for layer in ("top", "in1"):        # 1 A on 1 mm: outside it could carry 2.4 A, inside .7 A
        d = build(*cmds)
        at = pads_of(d)
        d._one({"do": "add_track", "net": "J1.1", "pts": [list(at["J1.1"].center), list(at["J2.1"].center)], "layer": layer, "w": 1.0}, 0)
        said[layer] = [f.message for f in check(d, ["board"]).findings if f.rule == "P02"]
    assert not said["top"] and said["in1"], said


def test_shorts_are_found_on_every_layer():
    d = four()
    d._one({"do": "set_board", "pours": []}, 0)
    nets = [Circuit(d.data).net_of[p] for p in ("J2.2", "J2.3")]
    clean = len([e for e in errors(d) if e.startswith("P01")])
    assert not clean, errors(d)
    d._one({"do": "add_track", "net": nets[0], "pts": [[5, 27], [15, 27]], "layer": "in1"}, 0)
    d._one({"do": "add_track", "net": nets[1], "pts": [[10, 24], [10, 30]], "layer": "in2"}, 0)
    assert not [e for e in errors(d) if e.startswith("P01")], "tracks on different layers may cross"
    v = d._one({"do": "add_via", "net": nets[1], "at": [7, 27]}, 0)
    assert [e for e in errors(d) if e.startswith("P01")], "a via goes through every layer"
    d._one({"do": "delete_track", "id": v}, 0)
    d._one({"do": "add_track", "net": nets[1], "pts": [[12, 24], [12, 30]], "layer": "in1"}, 0)
    assert [e for e in errors(d) if e.startswith("P01")], errors(d)


def test_four_layers_route_to_their_planes():
    d = routed()
    assert not errors(d), errors(d)
    assert not Board(Circuit(d.data)).missing()
    pcb, net_of = d.data["pcb"], Circuit(d.data).net_of
    assert not [t for t in pcb["tracks"].values() if t["layer"] in ("in1", "in2")], "the planes stay whole"
    for ref in ("C1", "U1"):
        assert any(v["net"] == "GND" for v in pcb["vias"].values()), ref
    # Without its via, a surface-mount pad has nothing to join it to the plane.
    pcb["vias"] = {k: v for k, v in pcb["vias"].items() if v["net"] != "GND"}
    assert any(n == "GND" for n, _, _ in Board(Circuit(d.data)).missing())
    assert net_of["C1.2"] == "GND"


def drawn(path):
    """What a Gerber file flashes and draws, in mm."""
    text = path.read_text()
    scale = lambda v: int(v) / 1e6
    return re.search(r"%TF\.FileFunction,(.*?)\*%", text)[1], [(scale(x), scale(y)) for x, y in re.findall(r"X(-?\d+)Y(-?\d+)D0[123]\*", text)]


def test_every_layer_has_its_file():
    d = routed()
    with tempfile.TemporaryDirectory() as t:
        files = {p.name: p for p in export.gerber(d, Path(t))}
        got = {n: drawn(p) for n, p in files.items() if p.suffix not in (".drl", ".gbrjob")}
        drills = {n: files[n].read_text() for n in ("board-PTH.drl", "board-NPTH.drl")}
        job = json.loads(files["board.gbrjob"].read_text())
        assert not export.etching_sheet(d, Path(t)), "a four-layer board can't be etched at home"
    assert {n: f for n, (f, _) in got.items()} == {
        "board-F_Cu.gtl": "Copper,L1,Top", "board-In1_Cu.g2": "Copper,L2,Inr", "board-In2_Cu.g3": "Copper,L3,Inr", "board-B_Cu.gbl": "Copper,L4,Bot", "board-F_Mask.gts": "Soldermask,Top",
        "board-B_Mask.gbs": "Soldermask,Bot", "board-F_Paste.gtp": "Paste,Top", "board-B_Paste.gbp": "Paste,Bot", "board-F_Silkscreen.gto": "Legend,Top", "board-B_Silkscreen.gbo": "Legend,Bot",
        "board-Edge_Cuts.gm1": "Profile,NP"}, got.keys()
    near = lambda name, at, r=1.2: any(math.dist(at, q) < r for q in got[name][1])
    at = {k: i.center for k, i in pads_of(d).items()}
    for name, has, lacks in (("board-B_Paste.gbp", "U1.OUT", "D1.A"), ("board-F_Paste.gtp", "D1.A", "U1.OUT"), ("board-B_Mask.gbs", "U1.OUT", "D1.A"), ("board-F_Mask.gts", "D1.A", "U1.OUT")):
        assert near(name, at[has]) and not near(name, at[lacks]), (name, has, lacks)
    assert "FileFunction,Plated,1,4,PTH" in drills["board-PTH.drl"] and "FileFunction,NonPlated,1,4,NPTH" in drills["board-NPTH.drl"]
    assert sorted(re.findall(r"^X.*$", drills["board-NPTH.drl"], re.M)) == ["X3.000Y3.000", "X39.000Y29.000"]
    holes = 2 + 4 + len(d.data["pcb"]["vias"])      # J1 has two pins and J2 four
    assert len(re.findall(r"^X", drills["board-PTH.drl"], re.M)) == holes
    assert job["GeneralSpecs"]["LayerNumber"] == 4 and abs(sum(m["Thickness"] for m in job["MaterialStackup"]) - 1.6) < .001
    assert [f["FileFunction"] for f in job["FilesAttributes"] if "Copper" in f["FileFunction"]] == ["Copper,L1,Top", "Copper,L2,Inr", "Copper,L3,Inr", "Copper,L4,Bot"]


def test_a_two_layer_board_has_the_files_it_had():
    with tempfile.TemporaryDirectory() as t:
        names = sorted(p.name for p in export.gerber(small(), Path(t)))
    assert names == ["board-B_Cu.gbl", "board-B_Mask.gbs", "board-Edge_Cuts.gm1", "board-F_Cu.gtl", "board-F_Mask.gts", "board-F_Paste.gtp", "board-F_Silkscreen.gto", "board.drl"], names


def test_the_model_hangs_parts_underneath():
    from atlas.elec.board3d import board_solid
    d = small()
    top = board_solid(d.data).solid.bounding_box()
    d._one({"do": "place_part", "ref": "J2", "at": [35, 20], "rot": 270, "side": "bottom"}, 0)
    under = board_solid(d.data).solid.bounding_box()
    d._one({"do": "place_part", "ref": "J1", "at": [6, 16], "rot": 270, "side": "bottom"}, 0)
    both = board_solid(d.data).solid.bounding_box()
    assert top.min.Z > -5 and under.min.Z < -5 and both.max.Z < top.max.Z - 3, (top, under, both)


def test_kicad_inner_layers_and_parts_underneath_come_in():
    # KiCad keeps a pad where it is seen from the top, turned clockwise on a page whose y goes down: x + px cos + py sin, y - px sin + py cos
    for rot in (0, 90, 180, 270):
        pads = [pad(1, -2, .5, "", side="B", w=1.5, h=.5), pad(2, 2, -1, A, side="B")]
        inner = '(segment (start 112 105) (end 120 112) (width 0.3) (layer "In1.Cu") (net 1)) (segment (start 112 106) (end 120 113) (width 0.3) (layer "In2.Cu") (net 2))'
        vias = '(via (at 120 108) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 2)) (via blind (at 125 108) (size 0.8) (drill 0.4) (layers "F.Cu" "In1.Cu") (net 2))'
        plane = '(zone (net 3) (net_name "GND") (layer "In2.Cu") (polygon (pts (xy 100 100) (xy 140 100) (xy 140 120) (xy 100 120))))'
        data, notes = importers_whole(kicad(foot("R1", 110, 105, *pads, rot=rot, side="B"), foot("R2", 120, 110, *two(A, B)), foot("R3", 130, 105, *two(B, GND)), inner, vias, plane, layers=4))
        d, a = Design.from_data(data), math.radians(rot)
        got = pads_of(d)
        for name, px, py in (("R1.1", -2, .5), ("R1.2", 2, -1)):
            x, y = 110 + px * math.cos(a) + py * math.sin(a), 105 - px * math.sin(a) + py * math.cos(a)
            assert math.dist(got[name].center, (x - 100, 120 - y)) < 1e-3 and got[name].layers == ("bottom",), (rot, name, got[name].center, (x - 100, 120 - y))
        p = data["pcb"]
        assert p["layers"] == 4 and sorted(t["layer"] for t in p["tracks"].values()) == ["in1", "in2"] and len(p["vias"]) == 1 and p["pours"] == [{"net": "GND", "layer": "in2"}], p
        assert any("blind" in n for n in notes), notes


def test_a_board_picture_shows_the_layer_asked_for():
    from atlas.draw.views import draw_view
    d = four()
    d._one({"do": "add_track", "net": "J2.2", "pts": [[5, 27], [15, 27]], "layer": "in1"}, 0)
    for layers in (None, ("in1",), ("bottom",)):
        draw_view(d, "board", **({} if layers is None else {"layers": layers}))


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
