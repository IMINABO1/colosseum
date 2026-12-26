"""Gears against the textbook formulas for involute teeth, and sweeps and lofts against volumes worked out by hand."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import EMPTY, CommandError, Design  # noqa: E402
from atlas.mech import commands  # noqa: E402,F401
from atlas.mech.gears import Gear, pair, rack, solid  # noqa: E402
from atlas.mech.model import Model  # noqa: E402
from atlas.mech.part import FEATURES, FeatureError, build_part  # noqa: E402

from build123d import Edge, Pos, Rectangle, Rot  # noqa: E402

PI, COS20 = math.pi, math.cos(math.radians(20))
INV20 = math.tan(math.radians(20)) - math.radians(20)


def near(got, want, tol=1e-6):
    assert abs(got - want) <= tol * max(1, abs(want)), f"got {got}, want {want}"


def fails(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except (ValueError, FeatureError) as e:
        assert words in str(e), str(e)
        return
    raise AssertionError(f"should have failed with {words!r}")


def build(*features, **params):
    return build_part({"features": [dict(f) for f in features]}, params)


def top(s):
    return max(s.faces(), key=lambda f: f.center().Z)


def common(a, b) -> float:
    c = a & b
    return c.volume if c else 0.0


def test_span_over_three_teeth():
    for m, play in ((1, 0), (2.5, 0), (2, .2)):
        g = solid(Gear(m, 20, backlash=play), 4)
        x = 10 * m * COS20          # a line that touches the base circle meets both flanks square on
        cut = Edge.make_line((x, -20 * m, 4), (x, 20 * m, 4)).intersect(top(g))
        ys = [v.Y for e in cut for v in e.vertices()]
        near(max(ys) - min(ys), m * COS20 * (2.5 * PI + 20 * INV20) - play / 2 * COS20, 1e-5)


def test_flanks_are_involutes_and_radii_are_standard():
    for z in (8, 20, 45):
        m, g = 2, solid(Gear(2, z), 4)
        face = top(g)
        near(g.bounding_box().size.X if z % 2 == 0 else 2 * (m * z / 2 + m), m * z + 2 * m, 1e-6)
        base, seen = m * z / 2 * COS20, 0
        near(min(math.hypot(v.X, v.Y) for e in face.outer_wire().edges() for v in e.positions([i / 8 for i in range(9)])), m * z / 2 - 1.25 * m, 1e-6)
        for e in face.outer_wire().edges():
            for p in e.positions([i / 40 for i in range(41)]):
                r, a = math.hypot(p.X, p.Y), abs(math.remainder(math.atan2(p.Y, p.X), 2 * PI / z))
                if not m * z / 2 - .2 * m < r < m * z / 2 + .999 * m or r <= base:
                    continue
                c = math.acos(base / r)
                assert abs(a - (PI / (2 * z) + INV20 - (math.tan(c) - c))) * r < 1e-6, (z, r, a)
                seen += 1
        assert seen > 20 * z


def test_pairs_mesh_without_touching():
    for za, zb, play in ((12, 20, .1), (17, 34, .2)):
        p = pair(2, za, zb)
        near(p["centre_distance"], za + zb)
        near(p["ratio"], zb / za)
        a, b = solid(Gear(2, za, backlash=play), 3), solid(Gear(2, zb, backlash=play), 3)
        b = Pos(p["centre_distance"], 0, 0) * Rot(0, 0, p["turn"]) * b
        assert common(a, b) < 1e-9
        near(a.distance_to(b), play / 2 * COS20, 2e-3)      # half the play on each side, measured square to the flank


def test_contact_ratio_and_shift():
    # Two 20-tooth wheels of module 1: 2 (sqrt(11² - rb²) - 10 sin 20) / (pi cos 20)
    near(pair(1, 20, 20)["contact_ratio"], 2 * (math.sqrt(121 - 100 * COS20 ** 2) - 10 * math.sin(math.radians(20))) / (PI * COS20), 1e-9)
    c = pair(1, 12, 30, shift_a=.4, shift_b=.2)["centre_distance"]
    w = math.acos(21 * COS20 / c)
    near(math.tan(w) - w, INV20 + 2 * .6 / 42 * math.tan(math.radians(20)), 1e-9)
    assert any("undercut" in n for n in pair(1, 10, 40)["notes"]) and not pair(1, 20, 40)["notes"]


def test_helical():
    a, b = (solid(Gear(2, z, helix=h, backlash=.1), 8) for z, h in ((16, 20), (24, -20)))
    p = pair(2, 16, 24, helix=20)
    near(p["centre_distance"], 40 / math.cos(math.radians(20)))
    flat = top(a).area
    for h in (.5, 3, 6):
        near((a & (Pos(0, 0, h) * Rectangle(100, 100))).area, flat, 1e-5)
    near(a.volume, flat * 8, 2e-3)      # the kernel adds up twisted faces to about 0.1 %
    assert common(a, Pos(p["centre_distance"], 0, 0) * Rot(0, 0, p["turn"]) * b) < 1e-6
    lead = 2 * PI * 16 / math.cos(math.radians(20)) / math.tan(math.radians(20))
    for hand in (1, -1):        # right-handed teeth turn anticlockwise going up, once round in a lead
        g = solid(Gear(2, 16, helix=20 * hand), 8)
        back = Rot(0, 0, -hand * 360 * 8 / lead) * top(g)
        low = min(g.faces(), key=lambda f: f.center().Z)
        near((Pos(0, 0, -8) * back & -low).area, low.area, 1e-5)


def test_ring_and_rack():
    p = pair(2, 12, 36, internal=True)
    near(p["centre_distance"], 24)
    near(p["ratio"], 3)
    ring, pinion = solid(Gear(2, 36, backlash=.1, internal=True, short=p["short"]), 3), solid(Gear(2, 12, backlash=.1), 3)
    pinion_at = Pos(24, 0, 0) * pinion
    assert common(ring, pinion_at) < 1e-9
    near(ring.distance_to(pinion_at), .05 * COS20, 2e-3)
    bar = rack(Gear(2, 8, backlash=.1), 3)
    over = Pos(0, 12, 0) * Rot(0, 0, -90) * pinion
    assert common(bar, over) < 1e-9
    near(bar.distance_to(over), .05 * COS20, 2e-3)
    near(bar.bounding_box().size.X, 8 * PI * 2, 1e-6)


def test_gear_feature():
    b = build({"id": "g", "type": "gear", "module": "=m", "teeth": 20, "width": 6, "bore": 5, "at": [10, 0, 2]}, {"id": "hub", "type": "cylinder", "d": 12, "h": 10, "at": [10, 0, 2]}, m=1.5)
    assert b.solid.is_valid and tuple(round(v, 6) for v in b.connectors["g.top"].loc.position) == (10, 0, 8)
    near(b.solid.bounding_box().size.X, 1.5 * 22, 1e-6)
    side = build({"id": "g", "type": "gear", "module": 1, "teeth": 20, "width": 6, "axis": "X"}).solid.bounding_box().size
    near(side.X, 6)
    for name in ("gear", "sweep", "loft", "holes", "step"):
        assert name in FEATURES
    g = {"id": "g", "type": "gear", "module": 1, "teeth": 20, "width": 6}
    fails("whole number", build, {**g, "teeth": 7.5})
    fails("bore must be below", build, {**g, "bore": 18})
    fails("kind must be one of", build, {**g, "kind": "bevel"})
    fails("module must be above 0", build, {**g, "module": 0})


def test_add_gears():
    d = Design.from_data(EMPTY)
    said = d._one({"do": "add_gears", "a": "pinion", "b": "wheel", "module": 1, "teeth": [16, 48], "width": 6, "bores": [5, 8]}, 0)
    assert "32 mm apart" in said and "0.3333 times" in said and "the other way" in said, said
    d._one({"do": "add_component", "part": "pinion", "ground": True}, 1)
    d._one({"do": "add_component", "part": "wheel", "at": [32, 0, 0]}, 2)
    a, b = (c.shape for c in Model.of(d).components.values())
    assert common(a, b) < 1e-9 and a.distance_to(b) < .06
    for bad, words in (({"teeth": [16]}, "two whole numbers"), ({"module": 0}, "module"), ({"b": "pinion2", "a": "pinion"}, "already exists")):
        try:
            d._one({"do": "add_gears", "a": "x", "b": "y", "module": 1, "teeth": [16, 48], "width": 6, **bad}, 3)
        except (CommandError, ValueError) as e:
            assert words in str(e), str(e)
            continue
        raise AssertionError(bad)


def swept(shape, **k):
    return build({"id": "s", "type": "sketch", "shapes": [shape]}, {"id": "w", "type": "sweep", "sketch": "s", **k}).solid


def test_sweeps_follow_pappus():
    A = PI * 4
    corner, square = [[0, 0, 0], [0, 0, 20], [30, 0, 20]], [[0, 0, 0], [60, 0, 0], [60, 40, 0], [0, 40, 0]]
    near(swept({"circle": 4}, path=corner).volume, A * 50, 1e-9)        # mitred: what the corner loses inside it gains outside
    near(swept({"circle": 4}, path=corner, r=5).volume, A * (40 + 5 * PI / 2), 1e-9)
    near(swept({"rect": [4, 2]}, path=[*corner, [30, 30, 20]], r=5).volume, 8 * (60 + 5 * PI), 1e-9)
    near(swept({"circle": 4}, path=square, r=5, closed=True).volume, A * (160 + 10 * PI), 1e-9)
    near(swept({"circle": 2}, helix={"d": 20, "pitch": 5, "h": 25}).volume, PI * 5 * math.hypot(20 * PI, 5), 1e-5)
    s = swept({"circle": 4}, path=[[0, 0, 0], [10, 0, 0], [20, 10, 0], [30, 0, 10]], smooth=True)
    assert s.is_valid and len(s.solids()) == 1
    fails("", swept, {"circle": 6}, path=corner, r=2.5)
    fails("", swept, {"rect": [2, 5]}, helix={"d": 20, "pitch": 5, "h": 25})


def lofted(a, b, h, **k):
    return build({"id": "a", "type": "sketch", "shapes": a}, {"id": "b", "type": "sketch", "plane": {"base": "XY", "offset": h}, "shapes": b}, {"id": "l", "type": "loft", "sketches": ["a", "b"], **k}).solid


def test_lofts_are_prismatoids():
    near(lofted([{"rect": [20, 20]}], [{"rect": [10, 10]}], 12).volume, 12 / 6 * (400 + 4 * 225 + 100), 1e-9)
    near(lofted([{"rect": [20, 10]}], [{"rect": [10, 20]}], 12, ruled=True).volume, 12 / 6 * (200 + 4 * 225 + 200), 1e-9)
    cone = 12 * PI / 3 * (100 + 50 + 25)
    near(lofted([{"circle": 20}], [{"circle": 10}], 12).volume, cone, 1e-7)
    near(lofted([{"circle": 20}, {"circle": 10, "cut": True}], [{"circle": 10}, {"circle": 5, "cut": True}], 12).volume, cone * .75, 1e-7)
    fails("hole", lofted, [{"circle": 20}, {"circle": 10, "cut": True}], [{"circle": 10}], 12)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            fn()
            print("ok", name, flush=True)
