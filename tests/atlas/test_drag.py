"""Dragging a part with the Move or Rotate button does what its joints allow, and repeated shapes are judged once."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import EMPTY, Design  # noqa: E402
from atlas.mech import commands, model, rules  # noqa: E402,F401
from atlas.mech.drag import copied, dragged  # noqa: E402
from atlas.mech.model import Model, _mat  # noqa: E402
from atlas.rules import check  # noqa: E402


def make(*cmds):
    d = Design.from_data(EMPTY)
    for i, c in enumerate(cmds):
        d._one(dict(c), i)
    return d


def block(name, size, **places):
    return {"do": "add_part", "name": name, "features": [{"id": "body", "type": "box", "size": size}, *({"id": k, "type": "connector", "name": k, "origin": o, "z": z} for k, (o, z) in places.items())]}


def arm(type="revolute", **k):
    """An arm on a base, with a tip fixed to the arm. The joint's axis is vertical."""
    return make(block("base", [20, 20, 10], top=([0, 0, 10], [0, 0, 1])), block("arm", [40, 6, 4], hub=([-15, 0, 0], [0, 0, -1]), end=([15, 0, 4], [0, 0, 1])), block("tip", [5, 5, 5], foot=([0, 0, 0], [0, 0, -1])),
                {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "arm"}, {"do": "add_component", "part": "tip"},
                {"do": "add_joint", "id": "swing", "type": type, "a": "base.top", "b": "arm.hub", **k}, {"do": "add_joint", "id": "fixed", "a": "arm.end", "b": "tip.foot"})


def moved(T, by=(0, 0, 0), deg=0.0):
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return np.column_stack([R @ T[:, :3], T[:, 3] + by])


def places(d):
    return {k: _mat(c.loc) for k, c in Model.of(d).components.items()}


def after(d, cmds):
    for i, c in enumerate(cmds):
        d._one(dict(c), i)
    return places(d)


def test_turning_an_arm_or_what_is_fixed_to_it_turns_the_hinge():
    for what in ("arm", "tip"):
        d = arm()
        at = places(d)
        cmds, said = dragged(Model.of(d), {what: moved(at[what], deg=25)})
        assert [c["do"] for c in cmds] == ["set_joint"] and not said
        now = after(d, cmds)
        assert np.allclose(now[what][:, :3], moved(at[what], deg=25)[:, :3], atol=1e-6), what


def test_pulling_an_arm_sideways_turns_it_towards_the_place():
    d = arm()
    m, at = Model.of(d), places(d)
    hub, tip = m.components["base"].world("top").position, np.array(m.components["tip"].centre)
    a = math.radians(30)
    off = tip - np.array(tuple(hub))
    want = np.array([off[0] * math.cos(a) - off[1] * math.sin(a), off[0] * math.sin(a) + off[1] * math.cos(a), off[2]]) - off
    cmds, _ = dragged(m, {"tip": moved(at["tip"], by=want)})
    after(d, cmds)
    assert np.allclose(np.array(Model.of(d).components["tip"].centre), tip + want, atol=.05)


def test_a_slide_moves_along_and_stops_at_its_limit():
    d = arm("slider", limits=[0, 12])
    at = places(d)
    cmds, said = dragged(Model.of(d), {"arm": moved(at["arm"], by=(3, 0, 7))})
    assert not said and np.allclose(after(d, cmds)["arm"][:, 3], at["arm"][:, 3] + [0, 0, 7], atol=1e-6)
    cmds, said = dragged(Model.of(d), {"arm": moved(places(d)["arm"], by=(0, 0, 50))})
    assert "stops at 12 mm" in said[0] and np.allclose(after(d, cmds)["arm"][:, 3], at["arm"][:, 3] + [0, 0, 12], atol=1e-6)


def test_a_fixed_part_moves_by_itself_and_what_hangs_from_it_goes_along():
    for flush in (False, True):
        d = arm("rigid", flush=flush, angle=30, offset=2)
        at = places(d)
        want = moved(at["arm"], by=(5, 6, 7), deg=40)
        cmds, said = dragged(Model.of(d), {"arm": want})
        now = after(d, cmds)
        assert [(c["do"], c["id"]) for c in cmds] == [("set_joint", "swing")] and "off its place on base" in said[0] and "drag base" in said[0]
        assert np.allclose(now["base"], at["base"]) and np.allclose(now["arm"], want, atol=.02)
        T = np.vstack([at["arm"], [0, 0, 0, 1]])
        along = np.vstack([want, [0, 0, 0, 1]]) @ np.linalg.inv(T) @ np.vstack([at["tip"], [0, 0, 0, 1]])
        assert np.allclose(now["tip"], along[:3], atol=.03)
        cmds, said = dragged(Model.of(d), {"arm": moved(now["arm"], by=(1, 0, 0))})
        assert np.allclose(after(d, cmds)["arm"][:, 3], now["arm"][:, 3] + [1, 0, 0], atol=.02), "again, from where it is"
        cmds, said = dragged(Model.of(d), {"arm": at["arm"]})
        after(d, cmds)
        assert "back in its place" in said[0] and not {"shift", "tilt"} & set(d.data["assembly"]["joints"]["swing"])
        assert np.allclose(places(d)["arm"], at["arm"], atol=1e-6)


def test_the_end_that_is_placed_can_be_either():
    d = arm("rigid")
    j = d.data["assembly"]["joints"]["swing"]
    j["a"], j["b"] = j["b"], j["a"]
    at = places(d)
    want = moved(at["arm"], by=(5, 6, 7), deg=40)
    cmds, _ = dragged(Model.of(d), {"arm": want})
    assert np.allclose(after(d, cmds)["arm"], want, atol=.02)


def test_dragging_what_everything_stands_on_moves_it_all():
    d = arm("rigid")
    at = places(d)
    for what in (["base"], list(at)):
        cmds, said = dragged(Model.of(d), {k: moved(at[k], by=(5, 6, 0)) for k in what})
        assert [c["do"] for c in cmds] == ["move_component"] and cmds[0]["id"] == "base" and not said
    now = after(d, cmds)
    assert all(np.allclose(now[k], moved(at[k], by=(5, 6, 0)), atol=.02) for k in at)


def test_several_fixed_parts_each_go_where_they_were_dragged():
    d = arm("rigid")
    for i in range(3):
        after(d, [{"do": "add_component", "part": "tip", "id": f"t{i}"}, {"do": "add_joint", "id": f"h{i}", "a": "base.top", "b": f"t{i}.foot", "offset": 9 * i}])
    at = places(d)
    cmds, _ = dragged(Model.of(d), {f"t{i}": moved(at[f"t{i}"], by=(20, 0, 0)) for i in range(3)})
    now = after(d, cmds)
    assert len(cmds) == 3 and all(np.allclose(now[k][:, 3] - at[k][:, 3], [20, 0, 0] if k in ("t0", "t1", "t2") else 0, atol=.02) for k in at)


def test_only_a_fixed_joint_can_be_moved_off_its_place():
    from atlas.doc import CommandError
    d = arm()
    try:
        after(d, [{"do": "set_joint", "id": "swing", "changes": {"shift": [1, 0, 0]}}])
        raise AssertionError("a hinge took a shift")
    except CommandError as e:
        assert "only a rigid joint" in str(e)
    m = Model.of(arm("rigid"))
    m.joints["fixed"].data = {**m.joints["fixed"].data, "shift": ["=w", 0, 0]}
    cmds, said = dragged(m, {"tip": moved(_mat(m.components["tip"].loc), by=(1, 0, 0))})
    assert not cmds and "formula" in said[0]


def test_dragged_freely_a_hinge_and_a_slide_follow_the_mouse():
    view = np.array([-1, -1.2, 1]) / np.linalg.norm([-1, -1.2, 1])
    flat = lambda p: p - (p @ view) * view
    d = arm(limits=[-170, 170])
    m = Model.of(d)
    at, middle = _mat(m.components["arm"].loc), np.array(m.components["arm"].centre)
    axis = _mat(m.components["base"].world("top"))[:, 3]
    for deg in (-60, 25, 80):
        there = moved(np.column_stack([np.eye(3), middle - axis]), deg=deg)[:, :3] @ (middle - axis) + axis
        by = flat(there - middle)       # the mouse goes there, in the plane of the screen
        cmds, said = dragged(m, {"arm": moved(at, by=by)}, view)
        turned = abs(cmds[0]["changes"]["value"])
        assert abs(turned - abs(deg)) < .2 and not said, (deg, cmds)
    d = arm("slider", limits=[0, 50])
    m = Model.of(d)
    cmds, _ = dragged(m, {"arm": moved(_mat(m.components["arm"].loc), by=flat(np.array([0, 0, 12])))}, view)
    assert abs(cmds[0]["changes"]["value"] - 12) < .02
    cmds, said = dragged(m, {"arm": moved(_mat(m.components["arm"].loc), by=(3, 0, 0))}, np.array([0, 0, 1.0]))
    assert not cmds and "Turn the view" in said[0]


def test_a_copy_goes_where_it_was_put_and_the_first_stays():
    d = arm("rigid")
    at = places(d)
    put = {k: moved(at[k], by=(0, 40, 0)) for k in ("arm", "tip")}
    cmds, new = copied(Model.of(d), put)
    now = after(d, cmds)
    assert new == {"arm": "arm_2", "tip": "tip_2"} and all(np.allclose(now[k], at[k]) for k in at)
    assert all(np.allclose(now[new[k]], put[k], atol=.03) for k in put)
    joints = d.data["assembly"]["joints"]
    assert joints["swing_2"]["a"] == "base.top" and joints["swing_2"]["b"] == "arm_2.hub" and joints["fixed_2"]["a"] == "arm_2.end" and joints["fixed_2"]["b"] == "tip_2.foot" and "shift" not in joints["fixed_2"]


def test_a_copy_of_what_hangs_on_a_hinge_or_on_nothing_is_loose():
    d = arm(limits=[-90, 90], value=20)
    d._one({"do": "group", "name": "Both", "members": ["arm", "tip"]}, 0)
    d._one({"do": "set_physics", "id": "tip", "friction": .7}, 0)
    at = places(d)
    put = {k: moved(at[k], by=(0, 50, 5)) for k in ("tip", "arm")}
    cmds, new = copied(Model.of(d), put)
    now, asm = after(d, cmds), d.data["assembly"]
    assert all(np.allclose(now[new[k]], put[k], atol=.03) for k in put) and "swing_2" not in asm["joints"] and "fixed_2" in asm["joints"] and asm["components"]["arm_2"]["ground"]
    assert set(asm["groups"]["Both copy"]) == {"arm_2", "tip_2"} and asm["components"]["tip_2"]["physics"] == asm["components"]["tip"]["physics"]
    cmds, new = copied(Model.of(d), {"base": moved(at["base"], by=(100, 0, 0))})
    assert np.allclose(after(d, cmds)["base_2"], moved(at["base"], by=(100, 0, 0))) and asm["components"]["base_2"]["ground"]
    cmds, new = copied(Model.of(d), {"arm": put["arm"]})
    assert new == {"arm": "arm_3"}


def test_what_a_joint_cant_do_is_said_and_changes_nothing():
    d = arm()
    at = places(d)
    cmds, said = dragged(Model.of(d), {"arm": moved(at["arm"], by=(0, 0, 9))})
    assert not cmds and "one way" in said[0]
    d = arm("ball")
    cmds, said = dragged(Model.of(d), {"arm": moved(at["arm"], deg=9)})
    assert not cmds and "swing" in said[0]


def row(many):
    """Swinging arms side by side, each of which hits the post next to it. Every other one is turned round."""
    cmds = [block("base", [20, 20, 10], top=([0, 0, 10], [0, 0, 1])), block("arm", [40, 6, 4], hub=([-15, 0, 0], [0, 0, -1])), block("post", [6, 6, 30])]
    for i in range(many):
        turned = 90 * (i % 2)
        x, y = (12, 22) if not turned else (-22, 12)
        cmds += [{"do": "add_component", "part": "base", "id": f"b{i}", "ground": True, "at": [200 * i, 0, 0], "rot": [0, 0, turned]}, {"do": "add_component", "part": "arm", "id": f"a{i}"},
                 {"do": "add_component", "part": "post", "id": f"p{i}", "ground": True, "at": [200 * i + x, y, 0], "rot": [0, 0, turned]},
                 {"do": "add_joint", "id": f"j{i}", "type": "revolute", "a": f"b{i}.top", "b": f"a{i}.hub", "limits": [-60, 80]}]
    return make(*cmds)


def test_repeated_shapes_are_judged_once_and_get_the_answer_they_would_get_alone():
    def hits(d):
        return [(f.measured, f.message.replace(f.where["parts"][0], "A").replace(f.where["parts"][1], "P").replace(f.where["joints"][0], "J")) for f in check(d, ["mech"]).findings if f.rule == "M05"]
    model._known.clear()
    one = hits(row(1))
    assert len(one) == 1
    alone, tried = len(model._known), []
    touch = rules._first_touch
    rules._first_touch = lambda *a, **k: tried.append(a[1:3]) or touch(*a, **k)
    try:
        assert hits(row(6)) == one * 6
        assert not tried, tried
    finally:
        rules._first_touch = touch
    assert len(model._known) < 3 * alone + 40


def test_a_changed_shape_is_judged_again():
    d = row(1)
    assert any(f.rule == "M05" for f in check(d, ["mech"]).findings)
    d._one({"do": "edit_feature", "part": "post", "id": "body", "changes": {"size": [6, 6, 4]}}, 0)
    assert not any(f.rule == "M05" for f in check(d, ["mech"]).findings)


def test_a_long_wait_is_told_in_hours_and_minutes():
    from atlas.jobs import long
    assert [long(x) for x in (95, 60 * 12, 60 * 119.8, 19065)] == ["95 s", "12 min", "2 h 0 min", "5 h 18 min"]
