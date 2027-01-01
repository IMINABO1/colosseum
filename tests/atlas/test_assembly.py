"""Assembly placement and each mechanical rule, on a small screwed-together box."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
import numpy as np  # noqa: E402
from atlas.doc import EMPTY, Design  # noqa: E402
from atlas.mech import apart, commands  # noqa: E402,F401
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


def test_only_the_chosen_parts_come_out():
    m = Model.of(box_design())
    whole = m.exploded()
    for only in ({"s1"}, {"lid"}, {"s1", "s2", "lid"}, {"lid", "base"}):
        off = m.exploded(only=only)
        assert {k for k, v in off.items() if v.any()} == only - {"base"}, (only, off)
    # The lid goes past the heads of the screws that stay, and a screw doesn't have to make room for a lid that stays.
    boxes = apart.boxes_of(m)
    assert boxes["lid"][2] + m.exploded(only={"lid"})["lid"][2] > boxes["s1"][5]
    assert 0 < m.exploded(only={"s1"})["s1"][2] < whole["s1"][2]
    both = m.exploded(only={"s1", "lid"})
    assert boxes["s1"][2] + both["s1"][2] > boxes["lid"][5] + both["lid"][2]
    assert not any(v.any() for v in m.exploded(only={"base"}).values()), "the others come off the base"
    assert all((a == b).all() for a, b in zip(m.exploded(only=set(m.components)).values(), whole.values()))


def test_chosen_parts_stay_near_where_they_were():
    """A row of ten boxes on a mat, each with a pin that leaves sideways through all the others."""
    boxes, steps = {"mat": [-100, -100, -2, 600, 100, 0]}, []
    for i in range(10):
        x = 40 * i
        boxes |= {f"box{i}": [x, 0, 0, x + 40, 40, 20], f"lid{i}": [x, 0, 20, x + 40, 40, 22], f"pin{i}": [x + 10, 15, 5, x + 40, 20, 10]}
        steps += [(f"lid{i}", (0, 0, 1)), (f"pin{i}", (1, 0, 0)), (f"box{i}", (0, 0, 1))]
    clear = lambda a, b: any(a[q] >= b[q + 3] or b[q] >= a[q + 3] for q in range(3))
    for only in ({"box2", "lid2", "pin2"}, {"box2", "lid2", "pin2", "mat"}, {"pin2"}, {"lid2", "pin7"}):
        off = apart.exploded(boxes, steps, only)
        assert {k for k, v in off.items() if v.any()} == only - {"mat"}, off
        assert all(np.linalg.norm(off[k]) < 160 for k in only), {k: off[k] for k in only}
        at = {k: np.array(b) + np.tile(off[k], 2) for k, b in boxes.items()}
        assert all(clear(at[a], at[b]) for a in only - {"mat"} for b in at if a != b), at
    assert apart.exploded(boxes, steps)["pin2"][0] > 300, "all of it at once still clears the whole row"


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


def block(name, *features, **k):
    return {"do": "add_part", "name": name, "features": [*features, f("o", "connector", name="o", origin=[0, 0, 0], z=[0, 0, 1])], **k}


def fixed(*names):
    """Each in its place on the first, which is on the ground."""
    return [{"do": "add_component", "part": names[0], "ground": True, "rot": [0, 0, 30]}, *[{"do": "add_component", "part": n} for n in names[1:]],
            *[{"do": "add_joint", "id": f"{n}_in", "a": f"{names[0]}.o", "b": f"{n}.o", "flush": True} for n in names[1:]]]


def test_a_part_leaves_through_a_side_that_is_not_along_an_axis():
    drawer = lambda *more: make(block("case", f("b", "box", size=[30, 30, 30]), f("room", "box", size=[20, 22, 20], at=[0, 0, 5], op="cut"), *more), block("drawer", f("b", "box", size=[19, 20, 19], at=[0, 0, 5.5])), *fixed("case", "drawer"))
    assert "M09" in ids(drawer())
    d = drawer(f("side", "box", size=[20, 10, 20], at=[0, -12, 5], op="cut"))
    assert "M09" not in ids(d)
    (k, way), = Model.of(d).removal_order()
    assert k == "drawer" and abs(way[0] - .5) < 1e-6 and abs(way[1] + .866) < 1e-3, way


def test_parts_that_only_come_out_together():
    """A wheel on a shaft, in a box too short to pull them apart in."""
    d = make(block("tray", f("b", "box", size=[24, 20, 20]), f("room", "box", size=[20, 14, 20], at=[0, 0, 4], op="cut")),
             block("motor", f("can", "box", size=[13, 8, 8], at=[-3, 0, 6]), f("shaft", "cylinder", d=2, h=6, at=[3.5, 0, 10], axis="X")),
             block("wheel", f("b", "box", size=[5, 8, 8], at=[6.5, 0, 6]), f("bore", "cylinder", d=2.2, h=8, at=[3, 0, 10], axis="X", op="cut")), *fixed("tray", "motor", "wheel"))
    assert "M09" not in ids(d)
    m = Model.of(d)
    steps = m.removal_order()
    assert set(steps[0][0]) == {"motor", "wheel"} and steps[0][1] == (0, 0, 1) and len(steps) == 2 and abs(steps[1][1][2]) < 1e-9, steps
    off = m.exploded(steps)
    assert min(off["motor"][2], off["wheel"][2]) > 10 and abs(off["motor"] - off["wheel"]).max() > 5, off
    off = m.exploded(steps, {"wheel"})
    assert off["wheel"][2] > 10 and not off["motor"].any() and not off["tray"].any(), off
    d._one({"do": "add_feature", "part": "tray", "feature": f("roof", "box", size=[24, 20, 2], at=[0, 0, 20])}, 0)
    hit = next(x for x in check(d, ["mech"]).errors if x.rule == "M09")
    assert set(hit.where["parts"]) == {"motor", "wheel"}


def hook(limits, latched=True, first=False):
    """A curved hook through an eye. Only turning on its hinge gets it out."""
    import math
    bend = [[r * math.cos(math.radians(a)), r * math.sin(math.radians(a))] for r, way in ((21, 1), (19, -1)) for a in range(-60 * way, 61 * way, 10 * way)]
    spin = {"do": "add_joint", "id": "spin", "type": "revolute", "a": "eye.hub", "b": "hook.hub", "flush": True, "limits": limits}
    snap = [{"do": "add_joint", "id": "snap", "a": "eye.o", "b": "hook.o", "flush": True}] if latched else []
    return make(block("eye", f("wall", "box", size=[60, 4, 60], at=[0, 10, -30]), f("ring", "box", size=[10, 15, 4], at=[20, 2.5, -2]), f("way", "box", size=[4, 4, 8], at=[20, 0, -4], op="cut"), f("hub", "connector", name="hub", origin=[0, 0, 0], z=[0, 1, 0])),
                block("hook", f("plan", "sketch", plane="XZ", shapes=[{"polygon": bend}]), f("body", "extrude", sketch="plan", distance=1, both=True), f("hub", "connector", name="hub", origin=[0, 0, 0], z=[0, 1, 0])),
                {"do": "add_component", "part": "eye", "ground": True}, {"do": "add_component", "part": "hook"}, *([*snap, spin] if first else [spin, *snap]))


def test_a_hook_lets_go_on_its_own_hinge():
    for latched in (True, False):
        for first in (True, False):
            assert "M09" not in ids(hook([-180, 180], latched, first)), (latched, first)
            assert "M09" in ids(hook([-10, 10], latched, first)), (latched, first)


def test_a_joined_hook_moves_without_what_it_holds():
    """The catch is fixed in its own box, however the hook was joined to it. So only the hook moves, and it is never skipped."""
    for first in (True, False):
        parts = [block("box", f("b", "box", size=[80, 20, 2], at=[20, 0, -12]), f("hub", "connector", name="hub", origin=[0, 0, 0], z=[0, -1, 0])),
                 block("catch", f("b", "box", size=[10, 10, 6], at=[30, 0, -10])), block("lid", f("b", "box", size=[10, 10, 2], at=[30, 0, 14])),
                 block("arm", f("b", "box", size=[34, 4, 3], at=[17, 0, -3.5]), f("hub", "connector", name="hub", origin=[0, 0, 0], z=[0, -1, 0]))]
        spin = {"do": "add_joint", "id": "spin", "type": "revolute", "a": "box.hub", "b": "arm.hub", "flush": True, "limits": [-10, 60]}
        snap = {"do": "add_joint", "id": "snap", "a": "arm.o", "b": "catch.o", "flush": True}
        d = make(*parts, {"do": "add_component", "part": "box", "ground": True}, *[{"do": "add_component", "part": k} for k in ("catch", "lid", "arm")], *([snap, spin] if first else [spin, snap]),
                 *[{"do": "add_joint", "id": f"{k}_in", "a": "box.o", "b": f"{k}.o", "flush": True} for k in ("catch", "lid")])
        assert Model.of(d).locked == {"spin": ["arm"]}
        hits = [x for x in check(d, ["mech"]).findings if x.rule == "M05"]
        assert [set(x.where["parts"]) for x in sorted(hits, key=lambda x: x.measured)] == [{"arm", "catch"}, {"arm", "lid"}], [x.message for x in hits]


def test_what_is_known_about_the_other_parts_still_holds_once_a_hook_moved():
    d = hook([-180, 180])
    way = apart.Apart(Model.of(d))
    assert way.turned and way.swung, "nothing moved, so this shows nothing"
    for (i, along, moves), _ in list(way._lines.items()):
        if moves == way.moves[i]:
            patched = way._in_line(i, along)
            del way._lines[i, along, moves]
            anew = way._in_line(i, along)
            assert [x[0] for x in patched] == [x[0] for x in anew] and all(abs(p - q) < 1e-9 for x, y in zip(patched, anew) for p, q in zip(x[1:], y[1:]))
    for (i, r, along, *moves), met in way._met.items():
        if moves == [way.moves[i], way.moves[r]]:
            (_, start, end), = [x for x in way._in_line(i, along) if x[0] == r]
            assert way._look_meet(i, r, along, start, end) == met


def test_a_dimension_only_changes_the_parts_that_use_it():
    d = make({"do": "set_param", "name": "wall", "value": 2}, {"do": "set_param", "name": "deep", "value": "=wall*3"}, block("a", f("b", "box", size=[10, 10, "=1 +\twall"])), block("b", f("b", "box", size=[10, 10, "=deep"])), block("c", f("b", "box", size=[10, 10, 4])),
             {"do": "add_component", "part": "a", "ground": True}, {"do": "add_component", "part": "b"}, {"do": "add_component", "part": "c"})
    was = Model.of(d)
    d._one({"do": "set_param", "name": "wall", "value": 3}, 0)
    now = Model.of(d)
    assert [round(now.components[k].shape.bounding_box().size.Z, 3) for k in "abc"] == [4, 9, 4]
    assert [now.components[k].built is was.components[k].built for k in "abc"] == [False, False, True]


def test_how_it_comes_apart_is_worked_out_again_only_when_the_assembly_changed():
    d, real, ran = box_design(), apart.Apart, []
    apart.Apart = lambda m: ran.append(1) or real(m)
    try:
        def order():
            before = len(ran)
            m = Model.of(d)
            steps = m.removal_order()
            fresh = real(Model.of(d))
            assert (steps, m.stuck, m.turned) == (fresh.steps, fresh.stuck, fresh.turned)
            steps.clear()
            return len(ran) - before
        order()
        assert order() == 0
        d._one({"do": "set_param", "name": "unrelated", "value": 3}, 0)
        assert order() == 0
        joint = next(k for k, j in d.data["assembly"]["joints"].items() if j["type"] != "fastener")
        d.data["assembly"]["joints"][joint]["offset"] = 1
        assert order() == 1, "a part lies elsewhere"
        d.data["parts"][next(iter(d.data["parts"]))]["features"][0]["size"][2] += 1
        assert order() == 1, "a part has another shape"
    finally:
        apart.Apart = real


def test_accepting_one_hit_does_not_hide_the_other():
    from test_mech_limits import found, turntable
    d = turntable([-90, 90], posts=(30, -50))
    near, far = found(d, "M05")
    assert near.measured > 0 > far.measured
    d.data["rules"]["waive"][near.key] = "meant to touch"
    assert {x.key: bool(x.waived) for x in found(d, "M05")} == {near.key: True, far.key: False}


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
