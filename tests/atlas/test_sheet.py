"""Drawings: the sizes written on them against the sizes the parts were made with, and that everything can be read."""
import itertools
import math
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import EMPTY, CommandError, Design  # noqa: E402
from atlas.draw import sheet  # noqa: E402
from atlas.mech import commands  # noqa: E402,F401


def f(id, type, **k):
    return {"id": id, "type": type, **k}


PARTS = {
    "bracket": ("6061", "CNC", [
        f("a", "box", size=[60, 40, 5]), f("b", "box", size=[5, 40, 35], at=[-27.5, 0, 5]), f("v", "fillet", edges={"parallel": "Z", "face": ">X"}, r=6),
        f("holes", "hole", face={"dir": ">Z", "near": [5, 0, 5]}, at=[[15, 12], [15, -12], [-10, 0]], size=4.5), f("t", "hole", face="<X", at=[[-10, -25], [10, -25]], kind="tapped", size="M3")]),
    "shaft": ("steel", "CNC", [f("a", "cylinder", d=12, h=80), f("b", "cylinder", d=20, h=10, at=[0, 0, 30]), f("c", "hole", face=">Z", size="M4", kind="tapped", depth=12)]),
    "plate": ("6061", "laser cut", [
        f("s", "sketch", shapes=[{"rect": [90, 50], "r": 6}, {"circle": 20, "cut": True}, *({"circle": 4.2, "at": [x, y], "cut": True} for x in (-38, 38) for y in (-18, 18))]), f("e", "extrude", sketch="s", distance=3)]),
    "box": ("PETG", "3D print", [
        f("body", "box", size=[60, 40, 20]), f("hollow", "shell", open=">Z", wall=2.4), f("post", "boss", face={"dir": ">Z", "near": [0, 0, 2.4]}, at=[[-22, -12], [22, -12], [22, 12], [-22, 12]], d=7, h=17.6, hole="M3", hole_depth=10)]),
    "sunk": ("6061", "CNC", [f("a", "box", size=[50, 30, 8]), f("h", "hole", at=[[-15, 0]], size="M4", kind="counterbore"), f("k", "hole", at=[[15, 0]], size="M4", kind="countersink")])}


def design():
    d = Design.from_data(EMPTY)
    for name, (material, process, features) in PARTS.items():
        d._one({"do": "add_part", "name": name, "material": material, "process": process, "features": features}, 0)
    return d


def words(d) -> list[str]:
    return [o.text for o in d.ops if o.kind == "text"]


def test_sizes_are_the_ones_it_was_made_with():
    d = design()
    got = words(sheet.draw(d, "bracket")[0])
    for want in ("60", "40", "3× Ø4.5 through", "2× M3 × 0.5 through (drill Ø2.5)", "2× R6", "aluminium 6061", "1:1", "first angle"):
        assert want in got, (want, got)
    # Holes at x = 15 and -10 from the middle, 30 from the left edge; at y = ±12 and 0, 20 from the lower edge.
    for want in ("45", "20", "32", "8", "25"):
        assert want in got, (want, got)
    got = words(sheet.draw(d, "shaft")[0])
    for want in ("80", "Ø20", "Ø12", "M4 × 0.7, 12 deep (drill Ø3.3)", "30", "68", "1:2"):
        assert want in got, (want, got)
    assert "40" in got and "2× Ø12" not in got
    got = " | ".join(words(sheet.draw(d, "sunk")[0]))
    assert "counterbore Ø" in got and "countersink Ø" in got and "× 90°" in got, got


def boxes(d):
    out = []
    for o in d.ops:
        if o.kind == "text":
            w, h, (x, y) = sheet.wide(o.text, o.size), o.size, o.pts[0]
            a = -w * {"l": 0, "c": .5, "r": 1}[o.ax]
            out.append((o.text, (x - h / 2, y + a, x + h / 2, y + a + w) if o.rot else (x + a, y - h / 2, x + a + w, y + h / 2)))
    return out


def test_nothing_is_written_over_anything_else():
    for d, part, paper, projection in ((d, *how) for d in (design(), asked()) for how in itertools.product(PARTS, ("A4", "A3"), ("first", "third"))):
        for s in sheet.draw(d, part, paper, projection):
            W, H = sheet.PAPER[paper]
            said = boxes(s)
            for i, (t, a) in enumerate(said):
                assert a[0] > 10 and a[1] > 10 and a[2] < W - 10 and a[3] < H - 10, (part, t, a)
                for u, b in said[:i]:
                    assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (part, paper, t, u)
                for o in s.ops:
                    if o.kind == "line" and o.w >= .3:
                        assert not any(sheet._crosses(p, q, a) for p, q in zip(o.pts, o.pts[1:])), (part, paper, projection, t)


def test_a_tolerance_of_a_dimension_is_on_the_drawing_of_each_part_it_makes():
    d = design()
    d._one({"do": "set_param", "name": "bore", "value": 4.5}, 0)
    for f in d.data["parts"]["bracket"]["features"]:
        if f["id"] == "holes":
            f["size"] = "=bore"
    d._one({"do": "set_tolerance", "of": "=bore", "plus": .1, "minus": 0}, 0)
    assert any("holes.size, 4.5: +0.1/-0" in w for w in words(sheet.draw(d, "bracket")[0])), words(sheet.draw(d, "bracket")[0])
    assert not any("holes.size" in w for w in words(sheet.draw(d, "plate")[0]))


def asked():
    """The same parts with datums, geometric tolerances and sections."""
    d = design()
    do = lambda what, part, **k: d._one({"do": what, "part": part, **k}, 0)
    must = lambda part, id, kind, of, mm, *datums, **k: do("add_geometric_tolerance", part, id=id, kind=kind, of=of, mm=mm, datums=list(datums), **k)
    for part, letters in {"bracket": {"A": "<Z", "B": "<X", "C": "<Y"}, "shaft": {"A": "a.top"}, "plate": {"A": "<Z"}, "box": {"A": "<Z", "B": "post.1"}, "sunk": {"A": "<Z", "B": "h"}}.items():
        for k, of in letters.items():
            do("set_datum", part, id=k, of=of)
    must("bracket", "flat", "flatness", "<Z", .05)
    must("bracket", "up", "perpendicularity", "<X", .1, "A")
    must("bracket", "holes_at", "position", "holes", .2, "A", "B", "C", at_size="most")
    must("bracket", "taps_at", "position", "t", .15, "B", "A", "C")
    must("bracket", "rim", "profile", {"near": [30, 0, 2.5]}, .3, "A", "B", "C")
    must("shaft", "round", "cylindricity", "a.bottom", .01)
    must("shaft", "true", "total_runout", "b.top", .02, "A")
    must("shaft", "shoulder", "runout", {"dir": ">Z", "near": [8, 0, 40]}, .02, "A")
    must("plate", "level", "parallelism", ">Z", .1, "A")
    must("box", "posts", "position", "post", .3, "A")
    must("box", "floor", "parallelism", {"dir": ">Z", "near": [0, 0, 2.4]}, .2, "A")
    must("sunk", "apart", "position", "k", .1, "A", "B")
    for part, across, at in (("shaft", "Y", "c.1"), ("box", "X", None), ("box", "Y", None), ("box", "Z", 5), ("plate", "Y", None)):
        do("add_section", part, across=across, at=at)
    return d


def test_views_are_where_the_projection_says():
    d = design()
    at = {}
    for projection in ("first", "third"):
        at[projection] = {o.text: o.pts[0] for o in sheet.draw(d, "bracket", projection=projection)[0].ops if o.kind == "text"}
    assert at["first"]["Top"][1] < at["first"]["Front"][1] and at["first"]["Left"][0] > at["first"]["Front"][0] and "Right" not in at["first"]
    assert at["third"]["Top"][1] > at["third"]["Front"][1] and at["third"]["Right"][0] > at["third"]["Front"][0] and "Left" not in at["third"]
    from atlas.mech.model import part_built
    solid = part_built(d.data, d.params, "bracket").solid
    # Seen from the left its upright is a full 40 × 40 square in front; from the right the foot is in front of it.
    left, right = sheet.look(solid, "left"), sheet.look(solid, "right")
    level = lambda rows: any(len(r) == 2 and abs(r[0][1] - 5) < 1e-6 and abs(r[1][1] - 5) < 1e-6 and abs(r[0][0] - r[1][0]) > 25 for r in rows)
    assert level(left.behind) and not level(left.seen) and level(right.seen)


def test_hidden_lines_are_dashed_and_in_the_right_place():
    d = design()
    from atlas.mech.model import part_built
    v = sheet.look(part_built(d.data, d.params, "plate").solid, "front")
    xs = sorted({round(r[0][0], 3) for r in v.behind if abs(r[0][0] - r[1][0]) < 1e-6})
    assert xs == [-40.1, -35.9, -10, 10, 35.9, 40.1], xs
    for pts, pattern in (([(0, 0), (30, 0)], (1.8, .9)), ([(0, 0), (3, 4), (3, 20)], (4, .8, .8, .8))):
        runs = sheet._dashes(pts, pattern)
        assert runs[0][0] == pts[0] and math.dist(runs[-1][-1], pts[-1]) < 1e-9 and len(runs) > 4


def test_files():
    d, root = design(), Path(tempfile.mkdtemp())
    pdf = sheet.save(d, "bracket", root / "a.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.count(b" Tj ET") == len(words(sheet.draw(d, "bracket")[0]))
    assert not re.search(rb"\d[eE][-+]?\d+ ", pdf), "PDF has no numbers with exponents, and drops what has one"
    import xml.etree.ElementTree as ET
    svg = ET.fromstring(sheet.save(d, "bracket", root / "a.svg", "A3").read_text(encoding="utf-8"))
    assert svg.get("width") == "420mm"
    for bad, said in ((lambda: sheet.save(d, "bracket", root / "a.doc"), ".pdf, .svg or .png"), (lambda: sheet.draw(d, "bracket", "A5"), "A4 or A3"), (lambda: sheet.draw(d, "bracket", projection="second"), "first or third"),
                      (lambda: sheet.dxf(d, "bracket", root / "a.dxf"), "isn't flat"), (lambda: sheet.dxf(d, "sunk", root / "a.dxf"), "isn't flat")):
        try:
            bad()
        except CommandError as e:
            assert said in str(e), str(e)
            continue
        raise AssertionError(said)


def test_dxf_is_full_size():
    import ezdxf
    d, f_ = design(), Path(tempfile.mkdtemp()) / "plate.dxf"
    assert abs(sheet.dxf(d, "plate", f_) - 3) < 1e-9
    doc = ezdxf.readfile(f_)
    assert doc.units == ezdxf.units.MM
    items = list(doc.modelspace())
    assert {e.dxf.layer for e in items} == {"CUT"}
    circles = sorted((round(e.dxf.center.x, 6), round(e.dxf.center.y, 6), round(e.dxf.radius, 6)) for e in items if e.dxftype() == "CIRCLE")
    assert circles == [(7, 7, 2.1), (7, 43, 2.1), (45, 25, 10), (83, 7, 2.1), (83, 43, 2.1)], circles
    assert sorted(e.dxftype() for e in items if e.dxftype() != "CIRCLE") == ["ARC"] * 4 + ["LINE"] * 4
    ends = [p for e in items if e.dxftype() == "LINE" for p in (e.dxf.start, e.dxf.end)]
    assert tuple(round(v, 6) for v in (max(p.x for p in ends), max(p.y for p in ends))) == (90, 50)


def test_drawings_of_a_design():
    d, root = design(), Path(tempfile.mkdtemp())
    d._one({"do": "add_bought_part", "name": "m3", "library": "screw", "params": {"size": "M3", "length": 8}}, 0)
    for p in ("plate", "shaft", "m3"):
        d._one({"do": "add_component", "part": p, "ground": p == "plate"}, 0)
    assert sorted(p.name for p in sheet.drawings(d, root)) == ["plate-drawing.pdf", "plate.dxf", "shaft-drawing.pdf"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            fn()
            print("ok", name, flush=True)
