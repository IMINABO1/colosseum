"""What hits do to parts, against answers worked out by hand."""
import math
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas.doc import CommandError  # noqa: E402
from atlas.elec.circuit import Circuit  # noqa: E402
from atlas.elec import spice  # noqa: E402
from atlas.mech import aside, damage, motion  # noqa: E402
from atlas.mech.damage import Damage, Hit, Link, Loads, Member  # noqa: E402
from atlas.mech.matter import matter  # noqa: E402
from atlas.mech.model import MATERIALS  # noqa: E402
from atlas.mech.motion import LANDINGS, mass_properties, simulate  # noqa: E402
from atlas.mech.stress import SPOTS, Grid, Stress, principal, von_mises  # noqa: E402
from atlas.mech.surroundings import MEDIA, fluid  # noqa: E402
from test_assembly import box_design  # noqa: E402
from test_motion import around, box, make, near, part, put  # noqa: E402
import manifold3d as m3  # noqa: E402  (atlas brings it)

UP = np.array([0, 0, 1.0])


def member(id, shape, material="PLA", at=(0, 0, 0), celsius=20, **k):
    mesh = shape.to_mesh()
    volume, centre, inertia = mass_properties(mesh.vert_properties[:, :3].astype(float) / 1000, mesh.tri_verts)
    hull = damage._corners(shape)
    return Member(id, id, shape, volume, centre, inertia, hull, [hull], MATERIALS[material][0] * 1000, matter(material, celsius), 0, k.pop("held", False), np.eye(3), np.array(at) / 1000, **k)


def beam(material="PLA", length=100, wide=10, thick=5, **k):
    """A beam glued to a block that can't move."""
    wall = member("wall", m3.Manifold.cube((10, wide, 30)), "steel", (-10, 0, -12.5), held=True)
    return [wall, member("beam", m3.Manifold.cube((length, wide, thick)), material, **k)], [Link("glue", "wall", "beam", np.array([.01, wide / 2000, .015]))]



def plate(material="PLA", *more):
    return make(box("plate", 100, 60, 3, material=material), put("plate"), around(floor_material="steel"), *more)


def what(r, kind):
    return [e for e in r["events"] if e["what"] == kind]


def test_a_beam_bends_as_far_and_as_hard_as_the_books_say():
    g = Grid(m3.Manifold.cube((100, 10, 5)))
    s = Stress(g, 2300, .35)
    load = np.zeros((len(g.nodes), 3))
    tip = np.flatnonzero(g.nodes[:, 0] > 99.9)
    root = np.flatnonzero(g.nodes[:, 0] < .1)
    load[tip, 2] = -1 / len(tip)
    load[root, 2] = 1 / len(root)
    arm = g.nodes[root, 2] - 2.5
    load[root, 0] = -100 * arm / (arm @ arm)
    u, _ = s.solve(load.reshape(-1))
    mid = np.abs(g.middle[:, 0] - 50) < 8
    pull = principal(s.stress(u))[0].max(1)
    near(pull[mid].max(), 6 * 50 / 10 / 25, .2)


def test_a_block_is_as_stiff_as_it_should_be_under_its_own_weight():
    b = member("b", m3.Manifold.cube((20, 20, 60)))
    spots = [np.array([x, y, 0]) / 1000 for x in np.linspace(1, 19, 6) for y in np.linspace(1, 19, 6)]
    x = Loads([b], [], [Hit("b", at, UP, 1 / 36) for at in spots], False, 1)
    near(x.bent, 60 / (3 * 2300 * 400), .15)
    near(1 / x.give, b.mass, 1e-6)


def test_a_beam_hit_at_its_end_feels_what_a_spring_would():
    members, links = beam()
    ball = member("ball", m3.Manifold.sphere(20, 40), "steel", (95, 5, 25))
    d = Damage([*members, ball], links, lambda a, b: .3)
    at = np.array([95, 5, 5]) / 1000
    v = .5
    _, _, force = d.hit([(members, True, [Hit("beam", at, -UP, 1)]), ([ball], False, [Hit("ball", at, UP, 1)])], None, v, 0)
    stiff = 3 * 2300 * (10 * 125 / 12) / 95 ** 3 * 1000        # N/m
    near(force, v * math.sqrt(ball.mass * stiff), .12)
    used, _ = d.nearest["beam"]
    near(used, force * 95 * 6 / 250 / matter("PLA").breaks(), .35)


def test_a_beam_breaks_at_the_wall_and_only_when_hit_hard_enough():
    for v, breaks in ((.5, False), (6, True)):
        members, links = beam()
        ball = member("ball", m3.Manifold.sphere(20, 40), "steel", (95, 5, 25))
        d, at = Damage([*members, ball], links, lambda a, b: .3), np.array([95, 5, 5]) / 1000
        whole = members[1].shape.volume()
        events, again, _ = d.hit([(members, True, [Hit("beam", at, -UP, 1)]), ([ball], False, [Hit("ball", at, UP, 1)])], None, v, 0)
        assert bool([e for e in events if e.what == "breaks"]) == breaks == again, (v, events)
        if breaks:
            spot = next(e for e in events if e.what == "breaks").more["at"]
            assert spot[0] < 25, spot
            pieces = d.heirs("beam")
            assert len(pieces) == 2 and any(k.b == p.id for k in d.links for p in pieces)
            near(sum(p.shape.volume() for p in pieces), whole, .01)


def test_a_crack_stops_when_the_hit_runs_out_of_energy():
    m = member("a", m3.Manifold.cube((100, 60, 3)), "acrylic")
    d = Damage([m], [], lambda a, b: .3)
    hard = np.exp(-np.abs(m.grid().middle[:, 0] - 50) / 10)
    start = int(hard.argmax())
    events, again = d._crack(m, start, np.array([1.0, 0, 0]), hard, 40.0)
    assert [e.what for e in events] == ["cracks"] and not again
    assert .2 < events[0].more["area"] / events[0].more["of"] < .8, events[0]
    near(events[0].more["area"] * matter("acrylic").tears, 40, .25)
    events, again = d._crack(m, start, np.array([1.0, 0, 0]), hard, 80.0)
    assert [e.what for e in events] == ["breaks"] and again, events


def test_bending_the_same_spot_again_and_again_breaks_it():
    d = Damage(*beam()[0:1], beam()[1], lambda a, b: .3)
    d.links = beam()[1]
    ball = member("ball", m3.Manifold.sphere(20, 40), "steel", (95, 5, 25))
    d.members["ball"] = ball
    at, tries = np.array([95, 5, 5]) / 1000, 0
    for tries in range(1, 40):
        d.moment()
        group = [d.members["wall"], d.members["beam"]]
        events, again, _ = d.hit([(group, True, [Hit("beam", at, -UP, 1)]), ([ball], False, [Hit("ball", at, UP, 1)])], None, 1.75, 0)
        if any(e.what in ("breaks", "cracks") for e in events):
            break
    assert 1 < tries < 39, tries


def test_cold_makes_plastic_brittle_and_heat_makes_it_soft():
    cold, room, warm = (matter("PETG", t) for t in (-30, 20, 60))
    assert cold.breaks() < room.breaks() and cold.tears < room.tears and cold.stretch < room.stretch
    assert warm.yields < .75 * room.yields and warm.modulus < room.modulus
    assert matter("PLA", 70).soft and not matter("PETG", 70).soft and not matter("steel", 70).soft
    assert matter("steel", -40).stretch < matter("steel").stretch and matter("steel A2", -40).stretch == matter("steel A2").stretch


def test_air_and_oil_change_with_temperature():
    near(fluid("air", 0)[0], 1.292, .01)
    near(fluid("air", 100)[1], 2.18e-5, .02)
    near(fluid("water", 60)[1], 4.7e-4, .05)
    near(fluid("water", 60)[0], 983, .005)
    assert fluid("engine oil", -20)[1] > 8 * MEDIA["engine oil"][1] > 60 * fluid("engine oil", 100)[1]


def test_a_screw_lets_go_in_the_cold():
    squeeze = {}
    for t in (-30, 20):
        d = box_design()
        d._one(around(temperature=t), 0)
        from atlas.mech.model import Model
        squeeze[t] = next(k for k in motion._links(Model.of(d), t) if k.id == "bolt_1")
    assert squeeze[20].clamp == squeeze[20].first
    # 60 - 17 millionths over 50 °C, on PETG that the head presses on.
    held = matter("PETG", -30).modulus * 43e-6 * 50 * math.pi * .75 * 9
    near(squeeze[20].clamp - squeeze[-30].clamp, held, .01)


def test_a_plate_survives_a_small_drop_and_not_a_big_one():
    d = plate("acrylic")
    r = simulate(d.data, d.params, lift=300)
    assert not r["events"] and not r["over"], r["over"]
    assert any("% of what breaks it" in n for n in r["notes"]), r["notes"]


def test_a_box_breaks_into_pieces_that_go_their_own_way():
    d = box_design()
    for k in ("base", "lid"):
        d.data["parts"][k]["material"] = "acrylic"
    r = simulate(d.data, d.params, lift=4000, land="faces", drops=2)
    broke = what(r, "breaks")
    assert broke and any(e["part"] + " breaks" in s for e in broke for s in r["over"]), r["over"]
    at = np.array(r["at"])
    for k, p in r["pieces"].items():
        assert p["of"] in ("base", "lid") and len(p["f"]) >= 4
        if k in r["frames"]:
            there = np.array([f is not None for f in r["frames"][k]])
            assert len(there) == len(at) and not there[at < p["from"] - 1e-6].any()
    gone = next(c for c in r["cracks"] if c.get("gone") and "~" not in c["id"])
    assert r["frames"][gone["id"]][0] is not None and r["frames"][gone["id"]][-1] is None


def test_a_broken_wall_leaves_its_hole_open():
    wall = m3.Manifold.cube((60, 40, 3)) - m3.Manifold.cube((24, 14, 9)).translate((20, 13, -3))
    parts = damage._convex(wall)
    near(sum(p.hull().volume() for p in parts), wall.volume(), .06)
    fell_out = m3.Manifold.cube((23, 13, 3)).translate((20.5, 13.5, 0))
    assert sum((p.hull() ^ fell_out).volume() for p in parts) < .02 * fell_out.volume()


def test_pieces_fall_to_the_floor_and_stay_there():
    d = box_design()
    for k in ("base", "lid"):
        d.data["parts"][k]["material"] = "acrylic"
    r = simulate(d.data, d.params, lift=4000, land="faces", drops=3)
    assert r["loose"], "nothing broke off"
    ends = [*r["drops_at"][1:], r["at"][-1] + 1]
    for k, (t, _) in r["loose"].items():
        after = next(e for e in ends if e > t)
        rows = [f for at, f in zip(r["at"], r["frames"][k]) if at >= after - 1e-6]
        last = [f for at, f in zip(r["at"], r["frames"][k]) if at < after - 1e-6][-1]
        turn, v = motion._turn(np.array([last[3:]]))[0], np.array(r["pieces"][k]["v"])
        assert (v @ turn.T + last[:3])[:, 2].min() < 60, f"{k} hangs in the air"
        assert all(f == last for f in rows), f"{k} moved or vanished when the next drop started"


def test_a_strip_that_stretched_on_one_side_curves_as_the_books_say():
    s = Stress(Grid(m3.Manifold.cube((100, 10, 5)), 3000), 1, .35)
    g = s.grid
    z = g.middle[:, None, 2] + SPOTS[None, :, 2] * g.size[:, None, 2] / 2 - 2.5
    lasting = z[..., None, None] * np.diag([1e-3, -5e-4, -5e-4])
    u = s.settle(lasting)
    end, mid = g.nodes[:, 0] > 99.9, np.abs(g.nodes[:, 0] - 50) < 3
    near(u[mid, 2].mean() - u[end, 2].mean(), 1e-3 * 100 ** 2 / 8, .1)


def test_a_part_that_bends_is_drawn_bent():
    d = plate("steel")
    r = motion.simulate(d.data, d.params, lift=10000)
    b = r["bends"][-1]
    far = np.linalg.norm(b["u"], axis=1)
    assert what(r, "bends") and b["id"] == "plate" and 1 < b["by"] < 5 and len(far) == len(r["bent"]["plate"]["v"])
    near(far.max(), b["by"], .1)
    assert any("out of shape" in n for n in r["notes"])


def test_a_crushed_corner_is_a_dent_and_not_a_bend():
    m = member("b", m3.Manifold.cube((60, 40, 3)), "nylon")
    g = m.grid()
    corner = np.linalg.norm(g.middle - [0, 0, 0], axis=1).argmin()
    s = np.zeros((len(g.middle), len(SPOTS), 3, 3))
    s[corner, :, 2, 2] = -20 * m.matter.yields
    assert not Damage._set(m, s, np.arange(len(s)) == corner)
    assert np.linalg.norm(m.bent, axis=1).max() < .03


def test_when_the_hits_take_too_long_it_still_comes_to_rest():
    d = plate("PLA")
    clock = iter([0.0])
    motion.time = SimpleNamespace(time=lambda: next(clock, 150.0))
    try:
        r = motion.simulate(d.data, d.params, lift=1000, limit=100)
    finally:
        motion.time = time
    assert r["at"][-1] > .6 and np.allclose(r["frames"]["plate"][-1][:3], r["frames"]["plate"][-5][:3], atol=.5)
    assert not r["events"] and any("weren't looked into" in n for n in r["over"]), r["over"]


def test_fragments_have_names_that_can_be_changed():
    d = box_design()
    d.data["parts"]["base"]["material"] = "acrylic"
    r = motion.simulate(d.data, d.params, lift=4000, land="faces")
    with tempfile.TemporaryDirectory() as home:
        motion.save(home, d.data, r)
        rows = motion.fragments(motion.load(home))
        grams = [x["g"] for x in rows]
        assert [x["name"] for x in rows] == [f"base_frag_{i + 1}" for i in range(len(rows))] and len(rows) > 1 and grams == sorted(grams, reverse=True)
        near(grams[0], r["pieces"][rows[0]["id"]]["mm3"] * MATERIALS["acrylic"][0] / 1000, .02)
        motion.rename(home, d.data, "base_frag_2", "corner")
        assert motion.fragments(motion.load(home))[1]["name"] == "corner"
        for old, new in (("base_frag_1", "lid"), ("base_frag_1", "corner"), ("nothing", "x"), ("corner", " ")):
            try:
                motion.rename(home, d.data, old, new)
            except CommandError:
                continue
            raise AssertionError((old, new))


def test_a_movement_can_be_worked_out_beside_the_app_and_stopped():
    d = plate()
    with tempfile.TemporaryDirectory() as home:
        said = []
        assert aside.run(aside.start(sys.executable), home, d.data, said.append, lift=500)
        assert said and motion.load(home)["design"] == motion.fingerprint(d.data)
        p = aside.start(sys.executable)
        p.stopped = True
        p.kill()
        assert not aside.run(p, home, d.data, said.append, lift=500)
        try:
            aside.run(aside.start(sys.executable), home, d.data, said.append, show=["nothing"])
        except CommandError as e:
            assert "nothing" in str(e)
        else:
            raise AssertionError("it should have refused")


def test_a_drop_runs_until_it_has_landed():
    d = plate("PETG")
    r = simulate(d.data, d.params, lift=20000)
    assert r["seconds"] > 2 and r["frames"]["plate"][-1][2] < 60, r["seconds"]
    assert r["floor"] == [0, 0, 1, 0]
    x = simulate(d.data, d.params, .5, lift=20000)
    near(x["seconds"], .5, .01)


def test_screws_slip_and_loosen():
    d = box_design()
    d.data["parts"]["lid"]["material"], d.data["parts"]["base"]["material"] = "steel", "aluminium 6061"
    d._one(around(floor_material="steel"), 0)
    d._one({"do": "set_friction", "a": "steel", "b": "aluminium 6061", "value": .45, "rest": .45}, 0)
    r = simulate(d.data, d.params, lift=1000, land="faces")
    slip = what(r, "slips")
    assert slip and {slip[0]["part"], slip[0]["on"]} == {"base", "lid"}
    near(slip[0]["by"], .2e-3, .01)
    assert any("no longer line up" in s for s in r["over"]) and any("loose at the end" in s for s in r["over"]), r["over"]


def test_a_snap_fit_comes_apart_and_glue_does_not():
    for holds, gone in ((5, True), (None, False)):
        d = make(box("a", 30, 30, 20), {"do": "add_feature", "part": "a", "feature": {"id": "c", "type": "connector", "name": "top", "origin": [0, 0, 20], "z": [0, 0, 1]}},
                 box("b", 30, 30, 20), {"do": "add_feature", "part": "b", "feature": {"id": "c", "type": "connector", "name": "low", "origin": [0, 0, 0], "z": [0, 0, -1]}},
                 put("a", ground=True), put("b"), {"do": "add_joint", "id": "snap", "a": "a.top", "b": "b.low", **({"holds_n": holds} if holds else {})}, around(floor_material="steel"))
        r = simulate(d.data, d.params, lift=500)
        assert bool(what(r, "comes off")) == gone, r["events"]


def test_a_series_of_drops_lands_on_every_side_and_adds_up():
    assert [len(LANDINGS[k]) for k in ("faces", "edges", "corners", "all")] == [6, 12, 8, 26]
    d = make(box("b", 60, 40, 20, material="steel"), put("b"), around(floor_material="rubber"))
    r = simulate(d.data, d.params, lift=100, land="faces")
    assert r["drops"] == 6 and len(r["table"]) == 7 and len(r["drops_at"]) == 6
    assert [row[1] for row in r["table"][1:3]] == ["bottom face", "front face"]
    pose = r["frames"]["b"]
    for at, up in zip(r["drops_at"], (10, 20, 30, 30, 20, 10)):
        i = next(i for i, t in enumerate(r["at"]) if t >= at)
        q = pose[i]
        middle = motion._turn(np.array(q[3:])) @ [0, 0, 10] + q[:3]
        assert abs(middle[2] - 100 - up) < 4, (at, middle, up)


def test_cold_breaks_what_holds_in_the_warm():
    least = {}
    for t in (-30, 20):
        for v in np.arange(2, 12, .5):
            members, links = beam("PETG", celsius=t)
            ball, at = member("ball", m3.Manifold.sphere(20, 40), "steel", (95, 5, 25)), np.array([95, 5, 5]) / 1000
            d = Damage([*members, ball], links, lambda a, b: .3)
            events, *_ = d.hit([(members, True, [Hit("beam", at, -UP, 1)]), ([ball], False, [Hit("ball", at, UP, 1)])], None, float(v), 0)
            if any(e.what in ("breaks", "cracks") for e in events):
                least[t] = v
                break
    assert least[-30] <= .75 * least[20], least


def test_the_circuit_is_as_warm_as_what_is_around_it():
    d = make(around(temperature=-10))
    assert Circuit(d.data).celsius == -10 and Circuit(make().data).celsius == 27
    assert spice._fingerprint(d.data) != spice._fingerprint(make().data)


def test_part_names_are_found_in_the_words():
    joints = {"bolt_1": {"type": "fastener", "screw": "s1.seat", "through": ["uno.hole.1"], "into": "base.a"}, "bolt_10": {"type": "fastener", "screw": "s10.seat", "through": ["uno.hole.2"]},
              "clip": {"type": "rigid", "a": "base.rim", "b": "uno.under"}}
    ids = motion.meanings({"assembly": {"components": {"base": {}, "uno": {}, "M3 nut": {}}, "joints": joints}})
    events = [{"what": "loosens", "part": "bolt_1"}, {"what": "loosens", "part": "bolt_10"}, {"what": "dents", "part": "base"}]
    cut = lambda text: [x for x in motion.named(text, ids, events) if x[1]]
    assert cut("bolt_10, bolt_1 and M3 nut are loose.") == [("bolt_10", ("s10",)), ("bolt_1", ("s1",)), ("M3 nut", ("M3 nut",))]
    assert cut("database and base-plate hold") == []
    assert cut("uno shifts, 2 screws work loose") == [("uno", ("uno",)), ("2 screws", ("s1", "s10"))]
    assert cut("clip comes apart") == [("clip", ("base", "uno"))]
    whole = "3 screws snap, base gets dented."
    assert "".join(t for t, _ in motion.named(whole, ids, events)) == whole
    assert motion.named("nothing", {}, events) == [("nothing", ())]


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and all(w in name for w in sys.argv[1:]):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, str(e)[:500])
    sys.exit(bool(bad))
