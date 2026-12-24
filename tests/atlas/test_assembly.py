"""Assembly placement and each mechanical rule, on a small screwed-together box."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import EMPTY, Design  # noqa: E402
from atlas.mech import commands  # noqa: E402,F401
from atlas.mech.model import Model  # noqa: E402
from atlas.rules import check  # noqa: E402

POSTS = [[-22, -12], [22, -12], [22, 12], [-22, 12]]


def make(*cmds):
    d = Design.from_data(EMPTY)
    for i, c in enumerate(cmds):
        d._one(dict(c), i)
    return d


def f(id, type, **k):
    return {"id": id, "type": type, **k}


def box_design(screw=8, lid_hole=3.4, shift=0):
    lid_at = [[x + shift, y] for x, y in POSTS]
    cmds = [
        {"do": "add_part", "name": "base", "features": [
            f("body", "box", size=[60, 40, 20]), f("hollow", "shell", open=">Z", wall=2.4),
            f("post", "boss", face={"dir": ">Z", "near": [0, 0, 2.4]}, at=POSTS, d=7, h=17.6, hole="M3", hole_depth=10),
            f("rim", "connector", name="rim", origin=[0, 0, 20], z=[0, 0, 1])]},
        {"do": "add_part", "name": "lid", "features": [
            f("plate", "box", size=[60, 40, 3]), f("h", "hole", face=">Z", at=lid_at, size=lid_hole),
            f("under", "connector", name="under", face="<Z")]},
        {"do": "add_bought_part", "name": "m3", "library": "screw", "params": {"size": "M3", "length": screw}},
        {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "lid"},
        {"do": "add_joint", "a": "base.rim", "b": "lid.under"}]
    for i in range(1, 5):
        cmds += [{"do": "add_component", "part": "m3", "id": f"s{i}"}, {"do": "add_fastener", "screw": f"s{i}", "through": [f"lid.h.{i}"], "into": f"base.post.{i}"}]
    return make(*cmds)


def ids(d):
    return {x.rule for x in check(d, ["mech"]).errors}


def same(got, want):
    assert got == want, f"got {sorted(got)}, want {sorted(want)}"


def test_good_box_passes_and_comes_apart():
    d = box_design()
    r = check(d, ["mech"])
    same({x.rule for x in r.errors}, set())
    m = Model.of(d)
    assert abs(m.components["lid"].world("under").position.Z - 20) < 1e-9
    order = [k for k, _ in m.removal_order()]
    assert set(order[:4]) == {"s1", "s2", "s3", "s4"} and order[4] == "lid", order
    off = m.exploded()
    assert off["s1"][2] > off["lid"][2] > 5
    assert m.freedom()["dof"] == 0


def test_one_part_and_no_parts():
    d = make({"do": "add_part", "name": "base", "features": [f("body", "box", size=[60, 40, 20])]}, {"do": "add_component", "part": "base", "ground": True})
    assert Model.of(d).freedom()["dof"] == 0
    for x in (d, make()):
        assert not check(x, ["mech"]).findings, [q.message for q in check(x, ["mech"]).findings]


def test_screw_too_short_and_too_long():
    same(ids(box_design(screw=4)), {"M06"})
    assert "M06" in ids(box_design(screw=16))


def test_hole_too_small_or_out_of_line():
    assert "M03" in ids(box_design(lid_hole=2.5))
    r = check(box_design(shift=1.5), ["mech"])
    assert any(x.title == "Holes don't line up" for x in r.errors)


def test_overlap_and_floating():
    d = box_design()
    d._one({"do": "set_joint", "id": "joint_1", "changes": {"offset": -1}}, 0)
    f1 = next(x for x in check(d, ["mech"]).errors if x.rule == "M01")
    assert set(f1.where["parts"]) == {"base", "lid"}
    d = box_design()
    d._one({"do": "add_component", "part": "m3", "id": "loose", "at": [100, 0, 0]}, 0)
    same(ids(d), {"M02"})


def arm(torque, limits=(0, 90), post=False, bore=8.2):
    parts = [
        {"do": "add_part", "name": "stand", "material": "aluminium 6061", "process": "CNC", "features": [
            f("foot", "box", size=[120, 120, 8]), f("col", "box", size=[16, 16, 80], at=[0, 0, 8]),
            f("pin", "cylinder", d=8, h=14, at=[0, 8, 78], axis="Y")]},
        {"do": "add_part", "name": "arm", "material": "aluminium 6061", "process": "CNC", "features": [
            f("bar", "box", size=[120, 20, 10], at=[50, 0, 0]), f("bore", "hole", face=">Z", at=[[0, 0]], size=bore)]},
        {"do": "add_component", "part": "stand", "ground": True}, {"do": "add_component", "part": "arm"},
        {"do": "add_joint", "id": "shoulder", "type": "revolute", "a": "stand.pin.bottom", "b": "arm.bore.1", "flush": False, "limits": list(limits), "torque_nm": torque}]
    if post:
        parts += [{"do": "add_part", "name": "wall", "features": [f("b", "box", size=[10, 60, 60])]},
                  {"do": "add_component", "part": "wall", "ground": True, "at": [-50, 20, 90]}]
    return make(*parts)


def test_motor_torque_against_gravity():
    d = arm(5)
    r = check(d, ["mech"])
    m = Model.of(d)
    want = m.components["arm"].mass / 1000 * 9.80665 * .05
    weak = check(arm(0.01), ["mech"])
    hit = next(x for x in weak.errors if x.rule == "M10")
    assert abs(hit.measured - want) < want * .05, (hit.measured, want)
    assert not any(x.rule == "M10" for x in r.errors)


def test_moving_arm_hits_wall_and_tight_shaft():
    assert "M05" not in ids(arm(5, (0, 360)))
    assert "M05" in ids(arm(5, (0, 360), post=True))
    assert "M03" in ids(arm(5, bore=8.0))


def test_trapped_part_cannot_be_assembled():
    d = make({"do": "add_part", "name": "shellbox", "features": [f("o", "box", size=[30, 30, 30]), f("i", "box", size=[20, 20, 20], at=[0, 0, 5], op="cut"),
                                                                f("c", "connector", name="floor", origin=[0, 0, 5], z=[0, 0, 1])]},
             {"do": "add_part", "name": "cube", "features": [f("b", "box", size=[10, 10, 10]), f("c", "connector", name="under", face="<Z")]},
             {"do": "add_component", "part": "shellbox", "ground": True}, {"do": "add_component", "part": "cube"},
             {"do": "add_joint", "a": "shellbox.floor", "b": "cube.under"})
    same(ids(d), {"M09"})


if __name__ == "__main__":
    import time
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
