"""Moving assemblies against answers worked out by hand."""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import EMPTY, CommandError, Design  # noqa: E402
from atlas.draw import scope  # noqa: E402
from atlas.elec import spice  # noqa: E402
from atlas.mech import commands, motion  # noqa: E402,F401
from atlas.mech.model import Model  # noqa: E402
from atlas.mech.motion import convex_pieces, mass_properties, simulate, solid_of  # noqa: E402
from atlas.mech.surroundings import MEDIA, edits, surroundings  # noqa: E402
from atlas.rules import check  # noqa: E402

import manifold3d as m3  # noqa: E402

G = 9.80665


def make(*cmds):
    d = Design.from_data(EMPTY)
    for i, c in enumerate(cmds):
        d._one(dict(c), i)
    return d


def part(name, *features, material="steel"):
    return {"do": "add_part", "name": name, "material": material, "features": [{"id": f"f{i}", **f} for i, f in enumerate(features)]}


def put(name, **k):
    return {"do": "add_component", "part": name, **k}


def box(name, x, y, z, **k):
    return part(name, {"type": "box", "size": [x, y, z]}, **k)


def ball(name, d, **k):
    return part(name, {"id": "half", "type": "sketch", "plane": "XZ", "shapes": [{"circle": d}, {"rect": [d, 2 * d], "at": [-d / 2, 0], "cut": True}]},
                {"type": "revolve", "sketch": "half", "axis": "Y"}, **k)


def around(**k):
    return {"do": "set_surroundings", **k}


def run(d, seconds, *show, **k):
    r = simulate(d.data, d.params, seconds, list(show), **k)
    return r, {t["name"]: (np.array(t["x"]), np.array(t["y"])) for t in r["traces"]}


def near(got, want, rel=.02):
    assert abs(got - want) <= rel * abs(want), f"got {got:.5g}, want {want:.5g}"


def test_mass_and_inertia_of_a_box():
    d = make(box("b", 20, 30, 40), put("b"))
    s = solid_of(Model.of(d).components["b"])
    near(s.volume, 24e-6, 1e-4)
    near(s.inertia[0, 0], 24e-6 * (.03 ** 2 + .04 ** 2) / 12, 1e-4)
    near(s.inertia[2, 2], 24e-6 * (.02 ** 2 + .03 ** 2) / 12, 1e-4)


def test_falls_as_fast_as_gravity_says():
    for place, g in (("space", 0), ("moon", 1.62), ("earth", G)):
        d = make(box("b", 20, 20, 20), put("b"), around(place=place, medium="vacuum", floor=False))
        _, t = run(d, 1, "z(b)")
        fell = t["z(b)"][1][0] - t["z(b)"][1][-1]
        assert abs(fell - g / 2) < 1e-3 * max(g, 1), (place, fell)


def test_a_block_slides_only_on_a_steep_enough_floor():
    for lean, mu in ((15, .3), (25, .3), (35, .5), (20, .5)):
        d = make(box("b", 40, 40, 15), put("b"), around(medium="vacuum", floor_tilt=[0, lean], floor_material="steel"), {"do": "set_friction", "a": "steel", "b": "steel", "value": mu, "rest": mu})
        d.data["assembly"]["components"]["b"]["rot"] = [0, lean, 0]
        _, t = run(d, .5, "speed(b)")
        a = max(G * (math.sin(math.radians(lean)) - mu * math.cos(math.radians(lean))), 0)
        assert abs(t["speed(b)"][1][-1] - a * .5) < .02 * a * .5 + .005, (lean, mu, t["speed(b)"][1][-1], a * .5)


def arm(**joint):
    return [box("post", 10, 10, 200), part("bar", {"type": "box", "size": [10, 6, 100]}, {"type": "connector", "name": "top", "origin": [0, 3, 95], "z": [0, 1, 0]}),
            {"do": "add_feature", "part": "post", "feature": {"id": "pin", "type": "connector", "name": "pin", "origin": [0, -5, 190], "z": [0, -1, 0]}},
            put("post", ground=True), put("bar"), {"do": "add_joint", "id": "swing", "a": "post.pin", "b": "bar.top", "type": "revolute", **joint}]


def swing_inertia():
    m, h = .010 * .006 * .100 * 7850, .045
    return m, h, m * (.01 ** 2 + .1 ** 2) / 12 + m * h * h


def test_a_pendulum_keeps_time():
    d = make(*arm(value=8), around(medium="vacuum", floor=False))
    r, t = run(d, 3, "swing")
    x, y = t["swing"]
    m, h, I = swing_inertia()
    ups = [a - va * (b - a) / (vb - va) for a, b, va, vb in zip(x, x[1:], y, y[1:]) if va < 0 <= vb]
    near(np.diff(ups).mean(), 2 * math.pi * math.sqrt(I / (m * G * h)) * (1 + math.radians(8) ** 2 / 16), .01)
    near(y[x > 2].max(), 8, .05)


def test_friction_in_a_joint_stops_it():
    d = make(*arm(value=60, friction=.002), around(floor=False))
    _, t = run(d, 3, "swing", "speed(bar)")
    assert t["speed(bar)"][1][-1] < .01
    held = .002 / (swing_inertia()[0] * G * .045)
    assert abs(math.sin(math.radians(t["swing"][1][-1]))) <= held * 1.05


def test_a_torque_of_a_formula_works_against_the_friction():
    I = swing_inertia()[2]
    d = make(*arm(friction=.001), around(gravity=0, medium="vacuum", floor=False))
    _, t = run(d, .4, "swing", drive={"swing": {"torque": ".003 - .006 * after(.2)"}})
    x, y = t["swing"]
    near(np.interp(.2, x, y), math.degrees(.002 / I * .2 ** 2 / 2), .03)
    fast, back = .002 / I * .2, .004 / I        # and slowing down, the friction helps
    near(np.interp(.25, x, y) - np.interp(.2, x, y), math.degrees(fast * .05 - back * .05 ** 2 / 2), .03)
    _, t = run(d, .3, "swing", drive={"swing": {"torque": ".0009"}})
    assert abs(t["swing"][1] - t["swing"][1][0]).max() < .01, "a push weaker than the friction moved it"


def test_limits_stop_a_joint():
    d = make(*arm(value=60, limits=[20, 90]), around(floor=False))
    _, t = run(d, 1, "swing")
    assert t["swing"][1].min() > 18, t["swing"][1].min()


def test_a_motor_lifts_what_it_is_strong_enough_for():
    m, h, _ = swing_inertia()
    need = m * G * h
    for strength, ok in ((need * 3, True), (need * .5, False)):
        d = make(*arm(torque_nm=strength), around(floor=False))
        r, t = run(d, 2, "swing", drive={"swing": [[0, 0], [1, 90]]})
        assert (abs(t["swing"][1][-1] - 90) < 3) == ok, (strength, t["swing"][1][-1])
        assert bool(r["over"]) != ok, r["over"]


def test_a_slider_motor():
    for strength, ok in ((20, True), (.2, False)):
        d = make(box("rail", 10, 10, 200), {"do": "add_feature", "part": "rail", "feature": {"id": "c", "type": "connector", "name": "up", "origin": [0, 0, 200], "z": [0, 0, 1]}},
                 box("car", 20, 20, 20), {"do": "add_feature", "part": "car", "feature": {"id": "c", "type": "connector", "name": "under", "origin": [0, 0, 0], "z": [0, 0, -1]}},
                 put("rail", ground=True), put("car"), {"do": "add_joint", "id": "lift", "a": "rail.up", "b": "car.under", "type": "slider", "value": 5, "limits": [0, 100], "force_n": strength})
        r, t = run(d, 1.5, "lift", drive={"lift": [[0, 5], [1, 80]]})
        assert (abs(t["lift"][1][-1] - .08) < .002) == ok, (strength, t["lift"][1][-1])
        assert bool(r["over"]) != ok
        near(t["lift"][1][0], .005, .01)


def test_a_ball_reaches_the_speed_drag_allows():
    d = make(ball("b", 40, material="ABS"), put("b"), around(floor=False))
    _, t = run(d, 8, "speed(b)")
    got = t["speed(b)"][1][-1]
    c = Model.of(d).components["b"]
    weight = c.mass / 1000 * G - 1.204 * c.built.solid.volume * 1e-9 * G
    Re = 1.204 * got * .04 / 1.81e-5
    near(got, math.sqrt(2 * weight / (1.204 * math.pi * .02 ** 2 * (24 / Re + 6 / (1 + math.sqrt(Re)) + .4))))


def test_a_small_ball_creeps_through_thick_fluid():
    d = make(ball("b", 2), put("b"), around(medium="engine oil", viscosity=10, floor=False))
    _, t = run(d, .5, "speed(b)")
    near(t["speed(b)"][1][-1], (7850 - 880) * G * .002 ** 2 / 18 / 10, .03)


def test_things_float_or_sink():
    for material, rho in (("plywood", 680), ("steel", 7850)):
        d = make(box("b", 20, 20, 20, material=material), put("b"), around(medium="water", viscosity=0, floor=False))
        _, t = run(d, .02, "z(b)")
        rose = t["z(b)"][1][-1] - t["z(b)"][1][0]
        near(rose, (998.2 - rho) * G / (rho + 499.1) * .02 ** 2 / 2, .05)


def test_wind_pushes():
    d = make(box("b", 100, 100, 100, material="PLA"), put("b"), around(gravity=0, wind=[10, 0, 0], floor=False))
    _, t = run(d, .1, "speed(b)")
    near(t["speed(b)"][1][-1], .5 * 1.204 * 1.05 * .01 * 100 / 1.24 * .1, .02)


def test_wind_is_weaker_near_the_ground():
    d = make(box("b", 100, 100, 100, material="PLA"), put("b"), around(gravity=0, wind=[10, 0, 0]))
    low, high = (run(d, .1, "speed(b)", release=True, lift=lift)[1]["speed(b)"][1][-1] for lift in (1, 9950))
    near(high, .5 * 1.204 * 1.05 * .01 * 100 / 1.24 * .1, .02)
    near(low / high, (math.log1p(51) / math.log1p(1e4)) ** 2, .03)


def test_a_magnet_swings_like_a_compass():
    d = make(box("needle", 4, 40, 2), put("needle", rot=[0, 0, 10]), {"do": "set_physics", "id": "needle", "magnet": [0, .5, 0]},
             around(gravity=0, medium="vacuum", magnetic_ut=[0, 40, 0], floor=False))
    _, t = run(d, 10, "tilt(needle)", "spin(needle)")
    x, y = t["spin(needle)"]
    rest = x[1:-1][(y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:])]
    I = .004 * .04 * .002 * 7850 * (.004 ** 2 + .04 ** 2) / 12
    near(np.diff(rest).mean() * 2, 2 * math.pi * math.sqrt(I / (.5 * 40e-6)), .02)


def test_the_earths_field_follows_the_latitude():
    level = surroundings(make(around(latitude=0)).data).magnetic_ut
    pole = surroundings(make(around(latitude=90)).data).magnetic_ut
    near(level[1], 31), near(pole[2], -62)
    assert abs(level[2]) < 1e-9 and abs(pole[1]) < 1e-9


def test_two_magnets_pull_together():
    gap, m = .05, .2
    d = make(box("a", 10, 10, 10), {"do": "add_part", "name": "b", "material": "steel", "features": [{"id": "f", "type": "box", "size": [10, 10, 10]}]}, put("a", ground=True), put("b", at=[0, 0, gap * 1000]),
             {"do": "set_physics", "id": "a", "magnet": [0, 0, m]}, {"do": "set_physics", "id": "b", "magnet": [0, 0, m]}, around(place="space", floor=False))
    _, t = run(d, .04, "z(b)")
    near(t["z(b)"][1][0] - t["z(b)"][1][-1], 6e-7 * m * m / gap ** 4 / (1e-6 * 7850) * .04 ** 2 / 2, .03)


def test_a_ball_bounces_as_high_as_it_should():
    for e in (.5, .8):
        d = make(ball("b", 30), put("b"), {"do": "set_physics", "id": "b", "bounce": e}, around(medium="vacuum", floor_material="steel"))
        _, t = run(d, 1, "z(b)", lift=300)
        x, z = t["z(b)"]
        z = z - z.min()
        first = int(np.argmax(z < .003))
        keeps = math.sqrt(e * .5)
        near(z[first:].max(), .3 * keeps ** 2, .06)


def test_resting_things_stay_put_and_tall_ones_tip():
    d = make(box("b", 40, 30, 20), put("b"))
    r, t = run(d, 2, "z(b)", "tilt(b)", "speed(b)")
    assert np.ptp(t["z(b)"][1]) < 1e-4 and t["tilt(b)"][1].max() < .2, (np.ptp(t["z(b)"][1]), t["tilt(b)"][1].max())
    assert not r["over"] and t["speed(b)"][1][-1] < 1e-3
    d = make(box("b", 10, 10, 100, material="rubber"), put("b", rot=[0, 12, 0]))
    r, _ = run(d, 1, "tilt(b)")
    assert any("tips over" in s for s in r["over"]), r


def test_hollow_things_hold_what_is_inside():
    d = make(part("cup", {"type": "box", "size": [60, 60, 40]}, {"type": "shell", "open": ">Z", "wall": 3}, material="PLA"), ball("b", 15), put("cup", ground=True), put("b", at=[5, 0, 60]))
    pieces = convex_pieces(Model.of(d).components["cup"].mesh)
    assert 5 <= len(pieces) <= 9, len(pieces)
    _, t = run(d, 1.5, "z(b)")
    near(t["z(b)"][1][-1], .0105, .03)


def test_driven_parts_keep_their_pockets_open():
    grid = [(x, y) for x in range(-40, 41, 10) for y in (-10, 0, 10)]
    d = make(part("rack", {"type": "box", "size": [90, 30, 10]}, *({"type": "box", "size": [6, 6, 8], "at": [x, y, 2], "op": "cut"} for x, y in grid)),
             {"do": "add_component", "id": "rack", "part": "rack", "ground": True})
    c = Model.of(d).components["rack"]
    volume = lambda hulls: sum(m3.Manifold.hull_points(p).volume() for p in hulls) * 1e9 / c.mesh.volume()
    assert volume(motion._hulls(c, True)) < 1.005 and volume(motion._hulls(c, False)) < 1.031


def test_a_parked_part_is_let_go_for_one_run():
    d = make(part("block", {"type": "box", "size": [20, 20, 20]}, {"type": "connector", "name": "out", "origin": [10, 0, 0], "z": [1, 0, 0]}, {"type": "connector", "name": "in", "origin": [-10, 0, 0], "z": [1, 0, 0]}),
             put("block", id="shelf", ground=True), put("block", id="toy"),
             {"do": "add_joint", "id": "parked", "type": "rigid", "a": "shelf.out", "b": "toy.in", "flush": True}, around(medium="vacuum", floor=False))
    before = repr(d.data)
    for ask, says in (({}, "held still"), ({"free": ["nothing"]}, "there is parked")):
        try:
            run(d, .1, **ask)
            raise AssertionError(f"{ask} went through")
        except CommandError as e:
            assert says in str(e), e
    r, t = run(d, .1, "z(toy)", free=["parked"])
    near(t["z(toy)"][1][0] - t["z(toy)"][1][-1], G * .1 ** 2 / 2)
    assert r["free"] == ["parked"] and repr(d.data) == before


def test_the_floor_is_named_in_what_happened():
    d = make(box("b", 20, 20, 20), put("b"))
    r, _ = run(d, .6, "z(b)", lift=100)
    hit = next(n for n in r["notes"] if "hits the floor" in n)
    assert "1.4 m/s" in hit, hit
    assert any("steel on plywood" in n and "typical" in n for n in r["notes"]), r["notes"]
    assert len(r["frames"]["b"]) == len(r["at"])


def test_what_cannot_be_simulated_is_refused():
    still = make(box("b", 20, 20, 20), put("b", ground=True))
    for d, k in ((still, {}), (make(), {}), (still, {"release": True, "drive": {"nope": [[0, 1]]}}), (still, {"release": True, "push": [{"on": "x", "force": [1, 0, 0]}]})):
        try:
            simulate(d.data, d.params, .1, **k)
        except CommandError:
            continue
        raise AssertionError(k)
    for bad in ({"place": "venus"}, {"density": -1}, {"wind": [1, 2]}, {"floor_tilt": [89, 0]}, {"floor_material": "cheese"}):
        try:
            make(around(**bad))
        except CommandError:
            continue
        raise AssertionError(bad)


def test_a_changed_form_gives_only_what_was_changed():
    d = make(around(place="mars", gravity=3))
    form = {k: v for k, v in vars(surroundings(d.data)).items() if k in ("gravity", "medium", "density", "viscosity", "wind", "floor", "floor_tilt")}
    form |= {"place": "mars", "latitude": 45}
    assert edits(d.data, form) == {}
    water = {**form, "place": "earth", "gravity": 9.80665, "medium": "water", "density": 1100, "viscosity": MEDIA["water"][1]}
    assert edits(d.data, water) == {"place": "earth", "medium": "water", "density": 1100}
    assert d.data["surroundings"] == {"place": "mars", "gravity": 3}


def test_a_result_is_kept_until_the_design_changes():
    d = make(ball("b", 20), put("b", at=[0, 0, 200]))
    with tempfile.TemporaryDirectory() as home:
        motion.save(home, d.data, simulate(d.data, d.params, .3))
        graphs, film = spice.load(home), motion.load(home)
        assert graphs["kind"] == "motion" and "frames" not in graphs and not spice.stale(d.data, graphs)
        assert film["design"] == motion.fingerprint(d.data) and len(film["frames"]["b"]) == len(film["at"])
        assert "how it moves" in str(vars(scope.draw(graphs, "x")))
        d._one(around(gravity=5), 0)
        assert spice.stale(d.data, graphs) and film["design"] != motion.fingerprint(d.data)


def test_the_motor_rule_uses_the_gravity_that_is_set():
    m, h, _ = swing_inertia()
    d = make(*arm(torque_nm=m * G * h, limits=[0, 90]))
    assert any(f.rule == "M10" for f in check(d, ["mech"]).findings)
    d._one(around(place="moon"), 0)
    assert not any(f.rule == "M10" for f in check(d, ["mech"]).findings)


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and all(w in name for w in sys.argv[1:]):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, str(e)[:300])
    sys.exit(bool(bad))
