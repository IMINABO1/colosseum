"""Motion, support, weight and nonsense: what the mechanical rules must not let through."""
import math
import re
import sys
import time

from test_assembly import box_design, f, ids, make
from test_elec_limits import refuse

from atlas.mech.model import Model
from atlas.rules import check


def found(d, rule):
    return [x for x in check(d, ["mech"]).findings if x.rule == rule]


def turntable(limits=None, value=0, posts=(45,), d=2, swap=False):
    at = [[40 * math.cos(math.radians(a)), 40 * math.sin(math.radians(a)), 5] for a in posts]
    ends = ("arm.hub", "base.hub") if swap else ("base.hub", "arm.hub")
    return make({"do": "add_part", "name": "base", "features": [f("plate", "box", size=[120, 120, 5]), *[f(f"p{i}", "box", size=[d, d, 10], at=p) for i, p in enumerate(at)],
                                                               f("hub", "connector", name="hub", origin=[0, 0, 5], z=[0, 0, 1])]},
                {"do": "add_part", "name": "arm", "features": [f("bar", "box", size=[50, 2, 5], at=[25, 0, 0]), f("hub", "connector", name="hub", origin=[0, 0, 0], z=[0, 0, -1])]},
                {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "arm"},
                {"do": "add_joint", "a": ends[0], "b": ends[1], "type": "revolute", "id": "spin", "value": value, **({"limits": limits} if limits else {})})


def test_a_thin_post_is_not_jumped_over():
    for post in (7, 45, 93, 133, 171):
        for swap in (False, True):
            hit = found(turntable([0, 180], posts=(post,), swap=swap), "M05")
            if hit:
                assert post - 5 < hit[0].measured <= post, (post, hit[0].measured)
            other = found(turntable([-180, 0], posts=(-post,), swap=swap), "M05")
            assert len(hit) + len(other) == 2, (post, swap, len(hit), len(other))
    assert not found(turntable([0, 40]), "M05") and not found(turntable([50, 300], value=60), "M05")


def test_a_joint_without_limits_is_swept():
    hit = found(turntable(posts=(100, 200)), "M05")
    assert hit and "no limits" in hit[0].message and "between" in hit[0].fix, [h.message for h in hit]
    assert not found(turntable(posts=()), "M05")
    assert found(turntable([0, 40], value=300, posts=()), "M05")[0].title == "Posed outside its limits"


def test_the_limits_it_advises_are_free():
    for posts, lim in (((100, 200), None), ((93,), [0, 180]), ((-93, 50), [-180, 180])):
        fix = found(turntable(lim, posts=posts), "M05")[0].fix
        ends = [float(x) for x in re.findall(r"-?[\d.]+(?= and |°)", fix)]
        assert "about 1 mm short" in fix and len(ends) == (1 if lim == [0, 180] else 2), fix
        assert not found(turntable([min(0, *ends), max(ends)], posts=posts), "M05"), fix


def carriage(limits):
    return make({"do": "add_part", "name": "base", "features": [f("b", "box", size=[200, 30, 5]), f("wall", "box", size=[1, 30, 20], at=[52.5, 0, 5]),
                                                               f("rail", "connector", name="rail", origin=[0, 0, 5], z=[1, 0, 0])]},
                {"do": "add_part", "name": "car", "features": [f("a", "box", size=[1, 10, 5]), f("in", "connector", name="in", origin=[0, 0, 0], z=[-1, 0, 0])]},
                {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "car"},
                {"do": "add_joint", "a": "base.rail", "b": "car.in", "type": "slider", "id": "slide", **({"limits": limits} if limits else {})})


def test_a_slider_meets_a_thin_wall():
    for lim in ([0, 90], None):
        hit = found(carriage(lim), "M05")
        assert hit and 51 < hit[0].measured < 52.6, (lim, [h.message for h in hit])
    assert not found(carriage([0, 50]), "M05")


def motor(swap, torque=.001, limits=None):
    ends = ("arm.pivot", "base.pivot") if swap else ("base.pivot", "arm.pivot")
    return make({"do": "add_part", "name": "base", "material": "steel", "features": [f("body", "box", size=[40, 40, 10]), f("col", "box", size=[10, 10, 30], at=[0, -15, 10]),
                                                                                    f("pivot", "connector", name="pivot", origin=[0, -10, 30], z=[0, 1, 0])]},
                {"do": "add_part", "name": "arm", "features": [f("bar", "box", size=[100, 10, 10], at=[50, 0, 0]), f("pivot", "connector", name="pivot", origin=[0, -5, 5], z=[0, -1, 0])]},
                {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "arm"},
                {"do": "add_joint", "a": ends[0], "b": ends[1], "type": "revolute", "torque_nm": torque, "id": "elbow", **({"limits": limits} if limits else {})})


def test_motor_load_does_not_depend_on_which_end_comes_first():
    want = 100 * 10 * 10 * 1.27e-6 * 9.80665 * .05
    for swap in (False, True):
        hit = found(motor(swap), "M10")
        assert hit and abs(hit[0].measured - want) < .001 and hit[0].where["parts"] == ["arm"], (swap, [(h.measured, h.where) for h in hit])
        assert not found(motor(swap, torque=.02), "M10")


def lid(offset=0, spacer=False, kind="rigid"):
    cmds = [{"do": "add_part", "name": "base", "features": [f("b", "box", size=[60, 40, 10]), f("c", "connector", name="top", face=">Z")]},
            {"do": "add_part", "name": "lid", "features": [f("b", "box", size=[60, 40, 3]), f("h", "hole", at=[[0, 0]], size="M3", kind="clearance"), f("c", "connector", name="under", face="<Z")]},
            {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "lid"}, {"do": "add_joint", "a": "base.top", "b": "lid.under", "offset": offset, "type": kind}]
    if spacer:
        cmds += [{"do": "add_part", "name": "leg", "features": [f("b", "box", size=[10, 10, offset]), f("c", "connector", name="foot", face="<Z")]}, {"do": "add_component", "part": "leg"},
                 {"do": "add_joint", "a": "base.top", "b": "leg.foot"}]
    return make(*cmds)


def test_a_joint_across_empty_space():
    hit = found(lid(50), "M02")
    assert len(hit) == 1 and abs(hit[0].measured - 50) < .01, [h.message for h in hit]
    assert found(lid(50, kind="revolute"), "M02")
    assert not found(lid(0), "M02") and not found(lid(20, spacer=True), "M02")


def test_a_screw_into_nothing():
    d = lid(0)
    d._one({"do": "add_bought_part", "name": "m3", "library": "screw", "params": {"size": "M3", "length": 8}}, 0)
    d._one({"do": "add_component", "part": "m3"}, 0)
    d._one({"do": "add_fastener", "screw": "m3", "through": ["lid.h.1"]}, 0)
    assert [h.title for h in found(d, "M02")] == ["Screw holds nothing"]


def test_a_nut_holds_a_screw():
    plates = []
    for n in ("base", "lid"):
        plates.append({"do": "add_part", "name": n, "features": [f("b", "box", size=[30, 30, 3]), f("h", "hole", at=[[0, 0]], size="M3", kind="clearance"),
                                                               f("t", "connector", name="top", face=">Z"), f("u", "connector", name="under", face="<Z")]})
    d = make(*plates, {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "lid"}, {"do": "add_joint", "a": "base.top", "b": "lid.under"},
             {"do": "add_bought_part", "name": "m3", "library": "screw", "params": {"size": "M3", "length": 10}}, {"do": "add_bought_part", "name": "nut", "library": "nut", "params": {"size": "M3"}},
             {"do": "add_component", "part": "m3"}, {"do": "add_component", "part": "nut"}, {"do": "add_fastener", "screw": "m3", "through": ["lid.h.1", "base.h.1"]},
             {"do": "add_joint", "a": "base.under", "b": "nut.top"})
    assert not found(d, "M02"), [h.message for h in found(d, "M02")]


def recessed(kind, depth=15, length=None):
    cmds = [{"do": "add_part", "name": "base", "features": [f("b", "box", size=[40, 40, 20]), f("t", "hole", at=[[0, 0]], size="M3", kind="tapped", depth=depth), f("c", "connector", name="top", face=">Z")]},
            {"do": "add_part", "name": "lid", "features": [f("b", "box", size=[40, 40, 8]), f("h", "hole", at=[[0, 0]], size="M3", kind=kind), f("c", "connector", name="under", face="<Z")]},
            {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "lid"}, {"do": "add_joint", "a": "base.top", "b": "lid.under"}]
    if length:
        return make(*cmds, {"do": "add_bought_part", "name": "m3", "library": "screw", "params": {"size": "M3", "length": length}}, {"do": "add_component", "part": "m3", "id": "s"},
                    {"do": "add_fastener", "screw": "s", "through": ["lid.h.1"], "into": "base.t.1"})
    return make(*cmds, {"do": "add_screw", "hole": "lid.h.1"})


def test_screw_heads_sit_in_their_recess():
    d = recessed("counterbore")
    m = Model.of(d)
    s = next(c for c in m.components.values() if c.id.startswith("screw"))
    assert abs(s.world("seat").position.Z - (28 - 3.2)) < 1e-6, s.world("seat").position.Z
    assert s.shape.distance_to(m.components["lid"].shape) < 1e-3
    assert not check(d, ["mech"]).findings, [x.message for x in check(d, ["mech"]).findings]
    assert "M06" in ids(recessed("counterbore", 7, 14)) and ids(recessed("counterbore", 7, 10)) == set()
    m = Model.of(recessed("countersink"))
    s = next(c for c in m.components.values() if c.id.startswith("screw"))
    assert s.shape.distance_to(m.components["lid"].shape) < 1e-3 and not m.overlaps()


def block(material):
    return make({"do": "add_part", "name": "b", "material": material, "features": [f("b", "box", size=[100, 100, 10])]}, {"do": "add_component", "part": "b", "ground": True})


def test_materials_are_known_or_refused():
    for name, grams in {"Steel": 785, "aluminum": 270, "aluminium": 270, "stainless steel": 790, "Titanium": 443, "petg": 127}.items():
        got = Model.of(block(name)).components["b"].mass
        assert abs(got - grams) < .5, (name, got)
    d = block("PETG")
    refuse(d, {"do": "add_part", "name": "x", "material": "unobtainium"}, {"do": "set_part", "name": "b", "material": "unobtainium"})
    d.data["parts"]["b"]["material"] = "unobtainium"
    assert found(d, "M13")


def cart(wheels=(-40,), weight=0, hang=0.0, kind="revolute"):
    """A plate on a peg at x = 60, with a pair of wheels at each x of wheels. weight: where a steel block lies on it. hang: how far beside its hinge what holds it up touches the floor."""
    out = [{"do": "add_part", "name": "plate", "features": [f("plate", "box", size=[160, 60, 4], at=[0, 0, 30]), f("peg", "box", size=[6, 6, 30], at=[60, 0, 0]),
                                                           *[f(f"axle{i}", "connector", name=f"axle{i}", origin=[x, 30, 20], z=[0, 1, 0] if kind == "revolute" else [0, 0, 1]) for i, x in enumerate(wheels)],
                                                           *[f(f"other{i}", "connector", name=f"other{i}", origin=[x, -30, 20], z=[0, -1, 0]) for i, x in enumerate(wheels)], f("on", "connector", name="on", origin=[weight, 0, 34], z=[0, 0, 1])]},
           {"do": "add_part", "name": "wheel", "features": [f("disc", "cylinder", d=40, h=8, axis="Y", at=[0, 0, 0]) if not hang else f("bar", "box", size=[4, 8, 20], at=[hang, 4, -20]),
                                                          f("hub", "connector", name="hub", origin=[0, 0, 0], z=[0, -1, 0] if kind == "revolute" else [0, 0, -1])]},
           {"do": "add_part", "name": "block", "material": "steel", "features": [f("block", "box", size=[20, 40, 20]), f("under", "connector", name="under", origin=[0, 0, 0], z=[0, 0, -1])]},
           {"do": "add_component", "part": "plate", "ground": True}, {"do": "add_component", "part": "block"}, {"do": "add_joint", "a": "plate.on", "b": "block.under"}]
    for i, _ in enumerate(wheels):
        for side in ("axle", "other"):
            out += [{"do": "add_component", "part": "wheel", "id": f"{side}{i}"}, {"do": "add_joint", "a": f"plate.{side}{i}", "b": f"{side}{i}.hub", "type": kind}]
    return make(*out)


def test_wheels_hold_a_cart_up():
    assert found(cart(wheels=()), "M12"), "only the peg stands on the floor"
    assert not found(cart(), "M12") and not found(cart(weight=-30), "M12")
    behind = found(cart(weight=-75), "M12")
    assert behind and 5 < behind[0].measured < 15, "the weight is behind the wheels"
    assert found(cart(wheels=(50,)), "M12"), "both wheels are in front of the weight"


def test_what_gives_way_holds_nothing_up():
    assert found(cart(hang=15), "M12"), "a flap swings away when it is pushed from below"
    assert found(cart(kind="slider"), "M12"), "a leg that slides up holds nothing"


def test_nonsense_is_refused():
    d = box_design()
    setj = lambda **k: {"do": "set_joint", "id": "joint_1", "changes": k}
    bolt = lambda **k: {"do": "set_joint", "id": "bolt_1", "changes": k}
    edit = lambda **k: {"do": "edit_feature", "part": "lid", "id": "plate", "changes": k}
    add = lambda **k: {"do": "add_joint", "a": "base.rim", "b": "lid.under", "id": "j9", **k}
    refuse(d, setj(type="wobbly"), setj(limits="abc"), setj(limits=[10]), setj(limits=[90, 0]), setj(torque_nm="strong"), setj(torque_nm=-1), setj(a=None), setj(colour="red"), setj(offset="=nonsense"),
           bolt(load_n="heavy"), bolt(load_n=-500), bolt(through=None), bolt(offset=3), add(value="abc"), add(offset="=nonsense"), add(type="revolute", limits=["x"]), add(type="revolute", limits=[90, 0]))
    refuse(d, {"do": "add_component", "part": "lid", "at": [1, 2]}, {"do": "add_component", "part": "lid", "at": ["a", 0, 0]}, {"do": "move_component", "id": "base", "at": 5},
           {"do": "move_component", "id": "base", "rot": ["x", 0, 0]}, {"do": "set_part", "name": "lid", "color": "red"}, {"do": "set_part", "name": "lid", "color": [300, 0, 0]})
    refuse(d, edit(size=[-60, 40, 3]), edit(size=[0, 40, 3]), edit(id="h"), edit(type="banana"), {"do": "add_feature", "part": "lid", "feature": {"type": "box", "size": [1, 1, 1]}, "after": "nope"},
           {"do": "add_feature", "part": "lid", "feature": {"type": "cylinder", "d": -3, "h": 4}},
           {"do": "add_feature", "part": "lid", "feature": {"type": "pattern", "of": "h", "linear": {"dir": [1, 0, 0], "step": 5, "count": 2.5}}})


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
