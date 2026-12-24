"""Sketch solving and part features against closed-form volumes."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.mech import sketch  # noqa: E402
from atlas.mech.part import FeatureError, build_part  # noqa: E402


def close(a, b, tol=1e-2):
    assert abs(a - b) <= tol, f"got {a}, want {b}"


RECT = {"points": {"a": [0, 0], "b": [9, 1], "c": [11, 6], "d": [-1, 5]},
        "curves": {"ab": {"line": ["a", "b"]}, "bc": {"line": ["b", "c"]}, "cd": {"line": ["c", "d"]}, "da": {"line": ["d", "a"]}},
        "constraints": [{"type": "fix", "of": ["a"]}, {"type": "horizontal", "of": ["ab"]}, {"type": "horizontal", "of": ["cd"]},
                        {"type": "vertical", "of": ["bc"]}, {"type": "vertical", "of": ["da"]}, {"type": "length", "of": ["ab"], "value": "=w"},
                        {"type": "length", "of": ["bc"], "value": 5}]}


def test_sketch_fully_constrained():
    s = sketch.solve(RECT, {"w": 20})
    assert s.ok and s.dof == 0 and not s.redundant
    close(s.points["c"][0], 20, 1e-6)
    close(s.points["c"][1], 5, 1e-6)


def test_sketch_freedom_redundancy_and_conflict():
    loose = {**RECT, "constraints": RECT["constraints"][:-1]}
    assert sketch.solve(loose, {"w": 20}).dof == 1
    twice = {**RECT, "constraints": [*RECT["constraints"], {"type": "length", "of": ["cd"], "value": 20}]}
    s = sketch.solve(twice, {"w": 20})
    assert s.ok and s.redundant == [7]
    clash = {**RECT, "constraints": [*RECT["constraints"], {"type": "length", "of": ["cd"], "value": 30}]}
    s = sketch.solve(clash, {"w": 20})
    assert not s.ok and 7 in s.conflicts


def test_sketch_tangent_circle():
    s = sketch.solve({"points": {"o": [0, 0], "p": [10, 0], "m": [4, 3]}, "curves": {"l": {"line": ["o", "p"]}, "c": {"circle": ["m"], "r": 1}},
                      "constraints": [{"type": "fix", "of": ["o"]}, {"type": "fix", "of": ["p"]}, {"type": "tangent", "of": ["l", "c"]},
                                      {"type": "radius", "of": ["c"], "value": 2.5}, {"type": "dx", "of": ["o", "m"], "value": 6}]}, {})
    assert s.ok and s.dof == 0
    close(abs(s.points["m"][1]), 2.5, 1e-6)


def f(id, type, **k):
    return {"id": id, "type": type, **k}


def build(*features, **params):
    return build_part({"features": list(features)}, params)


def test_constrained_extrude():
    b = build(f("s", "sketch", **RECT), f("e", "extrude", sketch="s", distance="=h"), w=20, h=3)
    close(b.solid.volume, 20 * 5 * 3)
    assert b.solid.is_valid


def test_box_with_holes_and_connectors():
    b = build(f("b", "box", size=[40, 30, 10]), f("h", "hole", face=">Z", at=[[10, 5], [-10, 5]], size="M3", kind="clearance"),
              f("t", "hole", face=">Z", at=[0, -8], size="M4", kind="tapped", depth=8))
    close(b.solid.volume, 40 * 30 * 10 - 2 * math.pi * 1.7 ** 2 * 10 - math.pi * 1.65 ** 2 * 8, .05)
    c = b.connectors["h.2"]
    assert c.kind == "hole" and c.through and tuple(round(v, 6) for v in c.loc.position) == (-10, 5, 10)
    close(c.depth, 10, .02)
    assert b.connectors["t.1"].thread == "M4"


def test_shell_boss_fillet_pattern_cut():
    b = build(f("b", "box", size=[40, 30, 20]), f("s", "shell", open=">Z", wall=2))
    close(b.solid.volume, 40 * 30 * 20 - 36 * 26 * 18, .05)
    b = build(f("b", "box", size=[40, 30, 20]), f("s", "shell", open=">Z", wall=2),
              f("p", "boss", face={"dir": ">Z", "near": [0, 0, 2]}, at=[[10, 5]], d=6, h=5, hole="M3"))
    close(tuple(b.connectors["p.1"].loc.position)[2], 7)
    b = build(f("b", "box", size=[40, 10, 4]), f("k", "sketch", plane=">Z", shapes=[{"circle": 4, "at": [-15, 0]}]), f("c", "extrude", sketch="k", distance=4, op="cut"),
              f("n", "pattern", of="c", linear={"dir": [1, 0, 0], "step": 10, "count": 4}), f("r", "fillet", edges="|Z", r=1))
    close(b.solid.volume, 40 * 10 * 4 - 4 * math.pi * 4 * 4 - (4 - math.pi) * 4, .05)


def test_side_face_sketch_and_revolve():
    b = build(f("b", "box", size=[20, 20, 20]), f("s", "sketch", plane=">X", shapes=[{"circle": 6, "at": [0, 10]}]), f("c", "extrude", sketch="s", distance=20, op="cut"))
    close(b.solid.volume, 8000 - math.pi * 9 * 20, .05)
    b = build(f("s", "sketch", plane="XZ", shapes=[{"rect": [2, 5], "at": [6, 0]}]), f("r", "revolve", sketch="s", axis="Y"))
    close(b.solid.volume, math.pi * (49 - 25) * 5, .05)


def test_errors_name_the_feature():
    for bad, word in ((f("x", "fillet", edges="|Z", r=99), "smaller"), (f("x", "extrude", sketch="nope", distance=1), "no sketch"),
                      (f("x", "box", size=[1, 1, 1], at=[100, 0, 0], op="cut"), "removes nothing")):
        try:
            build(f("b", "box", size=[10, 10, 10]), bad)
        except FeatureError as e:
            assert e.feature == "x" and word in str(e), str(e)
        else:
            raise AssertionError(f"{bad} was accepted")


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
