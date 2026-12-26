"""Tolerance stacks against sums done by hand."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import EMPTY, CommandError, Design  # noqa: E402
from atlas.mech import commands, stack  # noqa: E402,F401
from atlas.rules import check  # noqa: E402


def near(got, want, tol=1e-6):
    assert abs(got - want) <= tol, f"got {got}, want {want}"


def fails(words, fn, *a):
    try:
        fn(*a)
    except CommandError as e:
        assert words in str(e), str(e)
        return
    raise AssertionError(f"should have failed with {words!r}")


def f(id, type, **k):
    return {"id": id, "type": type, **k}


def do(d, name_, **k):
    return d._one({"do": name_, **k}, 0)


def part(d, name, *features, process="CNC"):
    do(d, "add_part", name=name, features=list(features), process=process, material="steel")


def rack(spacers=3):
    """Spacers of 16 mm on the floor beside a post of 50 mm: 2 mm is left above three of them."""
    d = Design.from_data(EMPTY)
    part(d, "frame", f("post", "box", size=[10, 10, 50], at=[30, 0, 0]), f("floor", "connector", name="floor", origin=[0, 0, 0], z=[0, 0, 1]), f("foot", "box", size=[10, 10, 5], at=[-30, 0, 0]), f("bar", "box", size=[60, 2, 2], at=[0, 9, 0]),
         f("tie1", "box", size=[2, 12, 2], at=[30, 4, 0]), f("tie2", "box", size=[2, 12, 2], at=[-30, 4, 0]))
    part(d, "spacer", f("a", "box", size=[20, 14, 16]), f("under", "connector", name="under", face="<Z"), f("top", "connector", name="top", face=">Z"))
    do(d, "add_component", part="frame", ground=True)
    below = "frame.floor"
    for i in range(1, spacers + 1):
        do(d, "add_component", part="spacer", id=f"s{i}")
        do(d, "add_joint", a=below, b=f"s{i}.under", id=f"j{i}")
        below = f"s{i}.top"
    return d


def test_gap_over_three_spacers():
    d = rack()
    s = stack.of(d, "s3.top", "frame.>Z")
    near(s.nominal, 2)
    assert s.chain == ["s3", "s2", "s1", "frame"], s.chain
    near(s.worst[0], 2 - 4 * .125)
    near(s.worst[1], 2 + 4 * .125)
    near(s.usual[0], 2 - .125 * 2)          # the root of four equal squares
    do(d, "set_tolerance", of="frame.post.size.2", plus=.1)
    do(d, "set_tolerance", of="spacer", plus=.05)
    s = stack.of(d, "s3.top", "frame.>Z")
    near(s.worst[0], 2 - .1 - .15)
    near(s.usual[1], 2 + math.sqrt(.1 ** 2 + 3 * .05 ** 2))
    assert s.biggest[0].what == "frame: post.size.2" and len(s.shares) == 4, s.shares
    near(sum(x.spread for x in s.shares), .5)


def test_random_assemblies_agree_with_the_sum_of_squares():
    for n in (1, 3, 5):
        s = stack.of(rack(n), f"s{n}.top", "frame.>Z")
        half = (s.usual[1] - s.usual[0]) / 2
        near(half, .125 * math.sqrt(n + 1))
        near((s.sampled[1] - s.sampled[0]) / 2, half, .03 * half)
        near(sum(s.sampled) / 2, s.nominal, .02 * half)      # two far ends counted in 200,000 leave the middle uncertain by 0.0045 of it
        assert s.sampled == stack._measured(*_again(s, n)).sampled, "the same seed gives the same answer"
        # Half of a bell curve is above its middle, and 2.275 % is more than two sigmas below it.
        near(s.outside(least=s.nominal), .5, .005)
        near(s.outside(least=s.nominal - half * 2 / 3), .02275, .002)


def _again(s, n):
    from atlas.mech.model import Model
    m = Model.of(rack(n))
    return m, stack._Chain(m, s.a, s.b, ""), s.a, s.b


def test_defaults_follow_the_process():
    for process, size, want in (("CNC", 50, .125), ("3D print", 50, .25), ("3D print", 16, .2), ("laser cut", 50, .15), ("ISO 2768-m", 3, .1), ("ISO 2768-m", 16, .2), ("ISO 2768-m", 50, .3), ("ISO 2768-m", 200, .5),
                                ("bought", 900, .8), ("ISO 2768-f", 50, .15), ("", 20, .2)):
        near(stack.grade(process)[1](size), want)
    d = rack(1)
    do(d, "set_part", name="spacer", process="ISO 2768-f")
    s = stack.of(d, "s1.top", "frame.>Z")
    near(s.worst[1] - s.nominal, .125 + .1)


def test_named_dimensions_and_uneven_tolerances():
    d = rack(1)
    do(d, "set_param", name="tall", value=100)
    do(d, "edit_feature", part="frame", id="post", changes={"size": [10, 10, "=tall/2"]})
    do(d, "set_tolerance", of="spacer", plus=0)
    do(d, "set_tolerance", of="=tall", plus=.3, minus=.1)
    s = stack.of(d, "s1.top", "frame.>Z")
    near(s.nominal, 34)
    near(s.worst[0], 34 - .05)
    near(s.worst[1], 34 + .15)
    near(s.usual[0], 34 - .05)
    near(sum(s.sampled) / 2, 34.05, .002)
    do(d, "set_tolerance", of="=tall", plus=None)
    near(stack.of(d, "s1.top", "frame.>Z").worst[1], 34.125)
    assert "tolerances" in d.data["rules"]


def test_play_of_a_pin_in_a_hole_adds_up():
    d = Design.from_data(EMPTY)
    part(d, "plate", f("a", "box", size=[40, 40, 10]), f("h", "hole", size=10))
    part(d, "pin", f("rod", "cylinder", d=9.6, h=30), f("end", "connector", name="end", origin=[0, 0, 30], z=[0, 0, 1], kind="shaft", d=9.6))
    do(d, "add_component", part="plate", ground=True)
    do(d, "add_component", part="pin")
    do(d, "add_joint", a="plate.h.1", b="pin.end", id="fit")
    s = stack.of(d, "pin.end", "plate.>X", "X")
    near(s.nominal, 20)
    near(s.worst[0], 20 - .2 - .0625)       # half the 0.4 between them, and half of ±0.125 on the 40 mm plate
    near(s.usual[1], 20 + .2 + .0625)
    assert [x.what for x in s.biggest] == ["play in fit", "plate: a.size.0"]
    near(stack.of(d, "plate.>Z", "pin.end", "Z").worst[1] - stack.of(d, "plate.>Z", "pin.end", "Z").nominal, 0)


def test_joint_gaps_and_bought_parts():
    d = rack(1)
    do(d, "set_joint", id="j1", changes={"offset": 1})
    do(d, "set_tolerance", of="j1", plus=.4)
    for of in ("frame", "spacer"):
        do(d, "set_tolerance", of=of, plus=0)
    s = stack.of(d, "s1.top", "frame.>Z")
    near(s.nominal, 50 - 1 - 16)
    near(s.worst[0], s.nominal - .4)
    do(d, "add_bought_part", name="m3", library="screw", params={"size": "M3", "length": 8})
    do(d, "add_component", part="m3", id="bolt")
    do(d, "add_joint", a="s1.top", b="bolt.seat")
    s = stack.of(d, "s1.top", "bolt.tip", "Z")
    near(abs(s.nominal), 8)
    near(s.worst[1] - s.nominal, .2)        # 8 mm in ISO 2768-m


def test_rule():
    d = rack()
    assert "2.000 mm" in do(d, "add_fit", id="room", a="s3.top", b="frame.>Z", least=1.6, why="so a hand fits")
    found = [x for x in check(d, ["mech"]).findings if x.rule == "M14"]
    assert len(found) == 1 and found[0].measured == 1.5 and found[0].limit == 1.6 and "so a hand fits" in found[0].message and "0.10 mm larger" in found[0].fix, found
    do(d, "add_fit", id="room", a="s3.top", b="frame.>Z", least=1.6, judge="statistical")       # 1.75 in 99.7 %
    assert not [x for x in check(d, ["mech"]).findings if x.rule == "M14"]
    do(d, "add_fit", id="room", a="s3.top", b="frame.>Z", most=2.4)
    assert "at most 2.4" in next(x for x in check(d, ["mech"]).findings if x.rule == "M14").message
    do(d, "delete_component", id="s2")
    assert "can't be checked" in next(x for x in check(d, ["mech"]).findings if x.rule == "M14").message
    do(d, "remove_fit", id="room")
    assert "fits" not in d.data["rules"]


def test_what_is_wrong_is_said():
    d = rack()
    fit = lambda **k: do(d, "add_fit", **{"id": "x", "a": "s3.top", "b": "frame.>Z", "least": 1, **k})
    fails("least, most or both", lambda: fit(least=None))
    fails("no connector", lambda: fit(a="s3.lid"))
    part(d, "peg", f("c", "cylinder", d=5, h=5), f("under", "connector", name="under", face="<Z"))
    do(d, "add_component", part="peg")
    fails("isn't joined", lambda: fit(a="peg.>X"))
    do(d, "add_joint", a="s3.top", b="peg.under")
    fails("no flat face", lambda: fit(a="peg.>X"))
    fails("component.connector", lambda: fit(a="s3"))
    fails("worst or statistical", lambda: fit(judge="maybe"))
    fails("has no size", lambda: do(d, "set_tolerance", of="frame.post.colour", plus=.1))
    fails("has no feature", lambda: do(d, "set_tolerance", of="frame.wall", plus=.1))
    fails("name its part", lambda: do(d, "set_tolerance", of="s1", plus=.1))
    assert "fits" not in d.data["rules"] and "tolerances" not in d.data["rules"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            fn()
            print("ok", name, flush=True)
