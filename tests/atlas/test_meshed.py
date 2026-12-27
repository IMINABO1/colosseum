"""Gears and racks that turn each other, against answers worked out by hand."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_motion import around, make, near, part, put, run  # noqa: E402
from atlas.doc import CommandError  # noqa: E402
from atlas.mech import rules  # noqa: E402
from atlas.mech.model import Model  # noqa: E402

NOTHING = around(gravity=0, medium="vacuum", floor=False)


def plate(*spots):
    return part("plate", {"type": "box", "size": [200, 120, 4], "at": [0, 0, -4]}, *({"type": "connector", "name": n, "origin": [x, y, 0], "z": z} for n, x, y, z in spots))


def turning(id, spot, part):
    return {"do": "add_joint", "a": f"plate.{spot}", "b": f"{part}.teeth.bottom", "type": "revolute", "id": id}


def two(teeth=(20, 40), apart=None, tie=True, **k):
    apart = apart or 1.5 * (teeth[1] + (-1 if k.get("internal") else 1) * teeth[0]) / 2 / math.cos(math.radians(k.get("helix", 0)))
    up = [0, 0, 1]
    a, b = (("a", 0, 0, up), ("b", apart, 0, up)) if not k.get("internal") else (("a", apart, 0, up), ("b", 0, 0, up))
    return make(plate(a, b), {"do": "add_gears", "a": "small", "b": "big", "module": 1.5, "teeth": list(teeth), "width": 8, "material": "steel", **k}, put("plate", ground=True), put("small"), put("big"),
                turning("ja", "a", "small"), turning("jb", "b", "big"), *([{"do": "gear_joints", "a": "ja", "b": "jb"}] if tie else []), NOTHING)


def test_the_teeth_say_how_they_turn():
    for k, want in (({}, -.5), ({"internal": True, "teeth": (20, 60)}, 1 / 3), ({"helix": 20}, -.5)):
        m = Model.of(two(**k))
        assert not m.mesh_errors and math.isclose(m.meshes["jb"].ratio, want, rel_tol=1e-9), (k, m.meshes, m.mesh_errors)
        before, after = m.posed({}), m.posed({"ja": 30})
        turned = after["big"].orientation.Z - before["big"].orientation.Z
        assert math.isclose(turned, 30 * want, abs_tol=1e-6), turned
        back = m.spread({"jb": 6})
        assert math.isclose(back["ja"], 6 / want)


def test_posing_one_turns_the_other():
    d = two()
    d._one({"do": "set_joint", "id": "jb", "changes": {"value": 9}}, 0)
    assert math.isclose(d.data["assembly"]["joints"]["ja"]["value"], -18)
    d._one({"do": "delete_joint", "id": "ja"}, 0)
    assert "geared" not in d.data["assembly"]["joints"]["jb"]


def refused(words, *cmds, **k):
    try:
        d = two(tie=False, **k)
        for i, c in enumerate(cmds):
            d._one(dict(c), i)
    except CommandError as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"{cmds} was taken")


def test_what_cannot_mesh_is_refused():
    tie = {"do": "gear_joints", "a": "ja", "b": "jb"}
    refused("too far apart", tie, apart=47)
    refused("too close", tie, apart=43)
    refused("already turns", tie, {**tie, "a": "jb", "b": "ja"})
    refused("use gear_joints", {"do": "set_joint", "id": "jb", "changes": {"geared": "ja"}})
    refused("no joint", {"do": "gear_joints", "a": "ja", "b": "nope"})


def test_a_wheel_is_felt_through_the_teeth():
    """Turning one pushes the other round: the inertia that is felt is Ja + Jb ratio squared."""
    for k, ratio in (({}, .5), ({"helix": 25}, .5), ({"internal": True, "teeth": (20, 60)}, 1 / 3)):
        d = two(**k)
        r, t = run(d, .2, "ja", "jb", drive={"ja": {"torque": "0.002"}})
        x, a = t["ja"]
        got, J = math.radians(2 * a[-1] / x[-1] ** 2), []
        for j, other in (("ja", "big"), ("jb", "small")):
            alone = two(tie=False, **k)
            alone._one({"do": "delete_component", "id": other}, 0)
            _, only = run(alone, .1, j, drive={j: {"torque": "0.002"}})
            tt, y = only[j]
            J.append(.002 / math.radians(2 * y[-1] / tt[-1] ** 2))
        near(got, .002 / (J[0] + J[1] * ratio ** 2), .01)
        b = t["jb"][1]
        teeth = k.get("teeth", (20, 40))[1]
        late = math.degrees(.05 / (1.5 * teeth / 2 / math.cos(math.radians(k.get("helix", 0)))))        # half of the 0.1 mm of play
        assert abs(abs(b[-1]) + late - abs(a[-1]) * ratio) < .005, (a[-1], b[-1])


def test_a_rack_goes_straight():
    d = make(plate(("a", 0, 0, [0, 0, 1]), ("r", 0, -15, [1, 0, 0])),
             part("pinion", {"id": "teeth", "type": "gear", "module": 1.5, "teeth": 20, "width": 8, "backlash": .1}), part("bar", {"id": "teeth", "type": "gear", "kind": "rack", "module": 1.5, "teeth": 30, "width": 8, "backlash": .1, "at": [0, 0, 0]},
                                                                                                         {"type": "connector", "name": "end", "origin": [0, 0, 0], "z": [1, 0, 0]}),
             put("plate", ground=True), put("pinion"), put("bar"), turning("ja", "a", "pinion"), {"do": "add_joint", "a": "plate.r", "b": "bar.end", "type": "slider", "flush": True, "id": "jr", "value": 0}, NOTHING)
    d._one({"do": "gear_joints", "a": "ja", "b": "jr"}, 0)
    near(abs(Model.of(d).meshes["jr"].ratio), 15 * math.pi / 180, 1e-6)
    _, t = run(d, 1, "ja", "jr", drive={"ja": [[0, 0], [1, 90]]})
    near(abs(t["jr"][1][-1]) * 1000, 15 * math.pi / 2, .01)


def test_the_check_moves_them_together():
    """Two arms on a pair of discs, 30 mm apart: each leans 20 degrees when they meet. If only one moved it would be 43."""
    up = [0, 0, 1]
    d = make(plate(("a", 0, 0, up), ("b", 30, 0, up)), {"do": "add_gears", "a": "small", "b": "big", "module": 1.5, "teeth": [20, 20], "width": 4},
             part("arm", {"type": "box", "size": [6, 40, 4], "at": [0, 17, 0]}, {"id": "c", "type": "connector", "name": "c", "origin": [0, 0, 0], "z": [0, 0, -1]}),
             put("plate", ground=True), put("small"), put("big"), put("arm", id="arm_a"), put("arm", id="arm_b"), turning("ja", "a", "small"), turning("jb", "b", "big"),
             {"do": "add_joint", "a": "small.teeth.top", "b": "arm_a.c", "type": "rigid"}, {"do": "add_joint", "a": "big.teeth.top", "b": "arm_b.c", "type": "rigid"}, {"do": "gear_joints", "a": "ja", "b": "jb"})

    def found():
        m = Model.of(d)

        class All:
            model, data = m, d.data
        return [f.measured if hasattr(f, "measured") else f for f in getattr(rules.sweep, "fn", rules.sweep)(All)]
    hits = found()
    assert len(hits) == 1, hits
    lean = next(a / 100 for a in range(9000) if 37 * math.sin(math.radians(a / 100)) + 3 * math.cos(math.radians(a / 100)) > 15)
    assert abs(abs(hits[0] if isinstance(hits[0], float) else hits[0]["measured"]) - lean) < 1.5, (hits, lean)
    d._one({"do": "set_joint", "id": "jb", "changes": {"limits": [-15, 15]}}, 0)
    assert not found()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
