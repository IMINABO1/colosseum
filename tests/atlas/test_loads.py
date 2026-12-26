"""Strength, vibration and fatigue against answers worked out by hand."""
import math
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import EMPTY, CommandError, Design  # noqa: E402
from atlas.mech import commands, loads, loads_fatigue, loads_picture  # noqa: E402,F401
from atlas.mech.loads import work_out  # noqa: E402
from atlas.mech.matter import GROWS, matter  # noqa: E402
from atlas.mech.model import material  # noqa: E402
from atlas.rules import check  # noqa: E402

E, NU = matter("steel").modulus, matter("steel").nu
G = E / (2 * (1 + NU))
RHO = material("steel")[0] * 1e-9       # t/mm³


def make(*cmds, d=None):
    d = d or Design.from_data(EMPTY)
    for i, c in enumerate(cmds):
        d._one(dict(c), i)
    return d


def part(name, *features, material="steel"):
    return {"do": "add_part", "name": name, "material": material, "features": [{"id": f"f{i}", **f} for i, f in enumerate(features)]}


def put(name, **k):
    return {"do": "add_component", "part": name, "id": name, "ground": True, **k}


def bar(x=100, y=10, z=10, material="steel"):
    """Lies along X, with its underside on Z = 0."""
    return make(part("bar", {"type": "box", "size": [x, y, z]}, material=material), put("bar"))


def ask(d, supports, given, on=None, **k):
    f, seen = work_out(d.data, d.params, on or list(d.data["assembly"]["components"]), supports, given, **k)
    assert loads.words(f)
    ask.seen = seen
    return f


def near(got, want, rel=.02, what=""):
    assert abs(got - want) <= rel * abs(want), f"{what} got {got:.5g}, want {want:.5g} ({got / want - 1:+.1%})"


def refused(fn, words):
    try:
        fn()
    except CommandError as e:
        assert words in str(e), f"said {e}"
        return
    raise AssertionError(f"it was not refused: {words}")


CLAMP = [{"at": "bar.<X"}]


# ---- steady

def test_a_bar_clamped_at_one_end_bends_as_beam_theory_says():
    f = ask(bar(), CLAMP, [{"on": "bar.>X", "force": [0, 0, -100]}])
    I = 10 * 10 ** 3 / 12
    near(f["deflection"], 100 * 100 ** 3 / (3 * E * I) + 100 * 100 / (5 / 6 * 100 * G), .01, "deflection")
    x = f["stress_at"]["at"][0]
    near(f["stress"], 100 * (50 - x) * 5 / I, .04, f"stress at {x}")
    assert x < -40
    near(f["reactions"][0]["force"][2], 100, 1e-6)
    near(f["reactions"][0]["torque"][1], -100 * 100 / 1000, .001)
    assert f["off"]["deflection"]["settled"] and f["off"]["deflection"]["share"] < .02
    near(f["safety"], 250 / f["stress"], .001)


def test_a_bar_on_two_supports_under_an_even_load():
    ends = [{"at": "bar.<X", "hold": ["y", "z"]}, {"at": "bar.>X", "hold": ["y", "z"]}, {"at": {"component": "bar", "at": [0, 5, 5]}, "r": 1.5, "hold": ["x"]}]
    f = ask(bar(200), ends, [{"on": "bar.>Z", "pressure": 1}])
    w, L, I = 10, 200, 10 ** 4 / 12
    near(f["deflection"], 5 * w * L ** 4 / (384 * E * I) + w * L ** 2 / (8 * 5 / 6 * 100 * G), .01, "deflection")
    near(f["stress"], w * L ** 2 / 8 * 5 / I, .02, "stress")
    near(sum(r["force"][2] for r in f["reactions"]), w * L, 1e-6, "reactions")


def _holed(wide, d, thick=2, long=None):
    long = long or 2 * wide
    p = make(part("plate", {"type": "box", "size": [long, wide, thick]}, {"type": "cylinder", "d": d, "h": 3 * thick, "at": [0, 0, -thick], "op": "cut"}), put("plate"))
    return ask(p, [], [{"on": "plate.>X", "pressure": -10}, {"on": "plate.<X", "pressure": -10}], mesh="normal")


def test_a_hole_in_a_pulled_plate_raises_the_stress_as_the_handbook_says():
    a = 12 / 60
    f = _holed(60, 12)
    most = (3 - 3.13 * a + 3.66 * a ** 2 - 1.53 * a ** 3) / (1 - a) * 10
    near(f["stress"], most, .04, "stress")
    at = f["stress_at"]["at"]
    assert abs(math.hypot(*at[:2]) - 6) < .1 and abs(at[0]) < 1.5, at


def test_a_small_hole_in_a_wide_plate_triples_the_stress():
    near(_holed(50, 5, 1.5, 60)["stress"], 30, .04)


def test_a_thick_pipe_under_pressure_follows_lame():
    d = make(part("pipe", {"type": "cylinder", "d": 40, "h": 30}, {"type": "cylinder", "d": 20, "h": 60, "at": [0, 0, -10], "op": "cut"}), put("pipe"))
    f = ask(d, [], [{"on": {"component": "pipe", "face": {"near": [10, 0, 15]}}, "pressure": 10}])
    hoop, radial = 10 * (20 ** 2 + 10 ** 2) / (20 ** 2 - 10 ** 2), -10
    near(f["stress"], math.sqrt(hoop ** 2 - hoop * radial + radial ** 2), .02, "stress")


def test_a_twisted_shaft():
    d = make(part("shaft", {"type": "cylinder", "d": 10, "h": 100}), put("shaft"))
    f = ask(d, [{"at": "shaft.<Z"}], [{"on": "shaft.>Z", "torque": 5}])
    J = math.pi * 10 ** 4 / 32
    near(f["stress"], math.sqrt(3) * 5000 * 5 / J, .03, "stress")
    near(f["deflection"], 5000 * 100 / (G * J) * 5, .01, "turn at the rim")
    near(f["reactions"][0]["torque"][2], -5, .001)


def test_a_slender_strut_buckles_at_eulers_load():
    f = ask(bar(200), CLAMP, [{"on": "bar.>X", "force": [-1000, 0, 0]}], mesh="quick")
    near(f["buckling"], math.pi ** 2 * E * (10 ** 4 / 12) / (4 * 200 ** 2) / 1000, .01)
    assert ask(bar(), CLAMP, [{"on": "bar.>X", "force": [1000, 0, 0]}], mesh="quick")["buckling"] is None


def test_a_warmed_bar_between_walls():
    walls = [{"at": "bar.<X", "hold": ["x"]}, {"at": "bar.>X", "hold": ["x"]}, {"at": "bar.<Y", "hold": ["y"]}, {"at": "bar.<Z", "hold": ["z"]}]
    f = ask(bar(), walls, [{"temperature": 70}])
    near(f["stress"], E * GROWS["steel"] * 1e-6 * 50, .001, "stress")
    near(abs(f["reactions"][0]["force"][0]), f["stress"] * 100, .001, "push on the wall")
    free = ask(bar(), [], [{"temperature": 70}], mesh="quick")
    assert free["stress"] < .01, free["stress"]


def test_two_metals_glued_together_curl_when_warmed():
    d = make(part("low", {"type": "box", "size": [100, 5, 1]}), part("top", {"type": "box", "size": [100, 5, 1]}, material="aluminium 6061"), put("low"), put("top", at=[0, 0, 1]))
    f = ask(d, [{"at": ["low.<X", "top.<X"]}], [{"temperature": 70}])
    n = E / matter("aluminium 6061").modulus
    bend = 6 * (23.6 - 12) * 1e-6 * 50 * 4 / (2 * (3 * 4 + (1 + n) * (1 + 1 / n)))
    assert abs(f["touching"][0]["area"] - 500) < 1
    near(abs(f["deflection_way"][2]), bend * 100 ** 2 / 2, .03)


def test_a_part_hanging_by_its_own_weight():
    d = make(part("rod", {"type": "box", "size": [5, 5, 200]}), put("rod"))
    f = ask(d, [{"at": "rod.>Z", "hold": ["z"]}, {"at": "rod.<X", "hold": ["x"]}, {"at": "rod.<Y", "hold": ["y"]}], [{"gravity": True}])
    near(f["deflection"], RHO * 9806.65 * 200 ** 2 / (2 * E), .01, "stretch")
    near(f["reactions"][0]["force"][2], RHO * 25 * 200 * 9806.65, .001, "weight")
    near(f["mass"], RHO * 25 * 200 * 1000, .001, "mass")


# ---- several parts, prints, sharp corners

def test_two_halves_that_touch_bend_like_one_bar():
    d = make(part("a", {"type": "box", "size": [50, 10, 10]}), part("b", {"type": "box", "size": [50, 10, 10]}), put("a", at=[-25, 0, 0]), put("b", at=[25, 0, 0]))
    f = ask(d, [{"at": "a.<X"}], [{"on": "b.>X", "force": [0, 0, -100]}])
    near(f["deflection"], 100 * 100 ** 3 / (3 * E * 10 ** 4 / 12) + 100 * 100 / (5 / 6 * 100 * G), .015)
    force = f["joints"][0]["force_on_a"]
    near(abs(force[2]), 100, .001, "carried")


def test_a_screw_carries_what_is_hung_on_the_plate_it_holds():
    d = make(part("base", {"type": "box", "size": [20, 20, 12]}, {"id": "h", "type": "hole", "face": ">Z", "at": [0, 0], "size": "M3", "kind": "tapped", "depth": 10}),
             part("plate", {"type": "box", "size": [20, 20, 3]}, {"id": "h", "type": "hole", "face": ">Z", "at": [0, 0], "size": "M3", "kind": "clearance"}),
             {"do": "add_bought_part", "name": "screw", "library": "screw", "params": {"size": "M3", "length": 10}}, put("base"), put("plate", at=[0, 0, 12.2]), {"do": "add_component", "part": "screw", "id": "screw"},
             {"do": "add_fastener", "screw": "screw.seat", "through": ["plate.h.1"], "into": "base.h.1"})
    f = ask(d, [{"at": "base.<Z"}], [{"on": "plate.<Z", "force": [0, 0, 50]}], mesh="quick")
    pairs = {frozenset((j["a"], j["b"])): j for j in f["joints"]}
    assert frozenset(("plate", "base")) not in pairs, "the plate floats .2 mm above the base"
    for other in ("plate", "base"):
        near(abs(pairs[frozenset(("screw", other))]["force_on_a"][2]), 50, .001, other)
    screw = next(c for c in f["components"] if c["component"] == "screw")
    assert screw["stress"] > 50 / (math.pi * 1.5 ** 2)


def test_a_print_is_weaker_across_its_layers():
    d = make(part("bar", {"type": "box", "size": [10, 10, 60]}, material="PLA"), put("bar"))
    pull = [{"on": "bar.>Z", "pressure": -5}, {"on": "bar.<Z", "pressure": -5}]
    f = ask(d, [], pull, mesh="quick")
    assert f["between_layers"]
    assert "coming apart" in loads.words(f)
    pressed = {**f, "layers": {"pull": -6.4, "shear": 3.7, "bears": 25.0}}
    assert "sliding" in loads.words(pressed) and "6.4 MPa presses" in loads.words(pressed) and "-6.4" not in loads.words(pressed)
    near(f["safety"], .3 * 55 / 5, .02)
    near(ask(d, [], pull, mesh="quick", layers={"bar": ">X"})["safety"], 55 / 5, .02)
    near(ask(d, [], pull, mesh="quick", layers="none")["safety"], 55 / 5, .02)


def test_a_sharp_inner_corner_is_named_as_one():
    d = make(part("ell", {"type": "box", "size": [40, 8, 6]}, {"type": "box", "size": [6, 8, 40], "at": [-17, 0, 0]}), put("ell"))
    f = ask(d, [{"at": "ell.>Z"}], [{"on": "ell.>X", "force": [0, 0, -50]}])
    assert f["stress_at"]["sharp_inner_corner"] and "sharp inner corner" in loads.words(f)


def test_a_push_on_a_spot_and_on_a_hinge():
    d = make(part("arm", {"type": "box", "size": [80, 12, 6]}, {"id": "h", "type": "cylinder", "d": 6, "h": 20, "at": [-34, 0, -5], "op": "cut"}), put("arm"))
    bore = {"component": "arm", "face": {"near": [-31, 0, 3]}}
    f = ask(d, [{"at": bore, "hold": "hinge"}, {"at": "arm.>X", "hold": ["y"]}], [{"on": {"component": "arm", "at": [3, 6, 3]}, "r": 2, "force": 30}], mesh="quick")
    # it pushes along -Y halfway between the hinge and the held end
    near(f["reactions"][0]["force"][1], 30 * 37 / 74, .02, "at the hinge")
    near(f["reactions"][1]["force"][1], 30 * 37 / 74, .02, "at the end")


# ---- vibration

def _first(L, h):
    return [k ** 2 / (2 * math.pi * L ** 2) * math.sqrt(E * h ** 2 / (12 * RHO)) for k in (1.87510, 4.69409, 7.85476)]


def test_the_first_three_notes_of_a_clamped_bar():
    f = ask(bar(300, 9, 6), CLAMP, [], kind="vibration", modes=8)
    flat = [m["hz"] for m in f["modes"] if abs(m["way"][2]) > .9]
    for got, want in zip(flat, _first(300, 6)):
        near(got, want, .01)
    near(f["modes"][0]["mass_share"][2], .613, .01, "share of the mass")


def test_a_free_bar():
    f = ask(bar(300, 9, 6), [], [], kind="vibration", modes=2, mesh="quick")
    assert f["free"]
    near(f["modes"][0]["hz"], 4.73004 ** 2 / (2 * math.pi * 300 ** 2) * math.sqrt(E * 36 / (12 * RHO)), .01)


def test_a_weight_on_the_end_slows_it():
    f = ask(bar(200, 10, 5), CLAMP, [{"on": "bar.>X", "mass": .5}], kind="vibration", modes=1, mesh="quick")
    k, m = 3 * E * 10 * 5 ** 3 / 12 / 200 ** 3, .5e-3 + .2357 * RHO * 10 * 5 * 200
    near(f["modes"][0]["hz"], math.sqrt(k / m) / (2 * math.pi), .01)


def test_shaking_at_resonance():
    f = ask(bar(300, 9, 6), CLAMP, [], kind="vibration", mesh="quick", sweep={"g": 2, "dir": "z", "from": 20, "to": 120, "damping": .02})
    hz = f["modes"][0]["hz"]
    near(f["sweep"]["worst_hz"], hz, .005)
    # its first mode alone: the tip goes 1.566 times as far as a single weight on a spring
    tip = 1.566 * 2 * 9806.65 / (2 * .02 * (2 * math.pi * hz) ** 2)
    near(f["deflection"], tip, .02)
    x = f["stress_at"]["at"][0]
    assert x < -130 and .8 < f["stress"] / (3.516 * tip * E * 3 / 300 ** 2) <= 1.02


def test_random_shaking_follows_miles():
    f = ask(bar(300, 9, 6), CLAMP, [], kind="vibration", mesh="quick", random={"psd": [[10, .02], [2000, .02]], "dir": "z", "damping": .02, "hours": 1})
    hz = f["modes"][0]["hz"]
    near(f["deflection"] / 3, 1.566 * 9806.65 * math.sqrt(math.pi / 2 * hz * 25 * .02) / (2 * math.pi * hz) ** 2, .02)
    near(f["random"]["input_g_rms"], math.sqrt(.02 * 1990), .01)
    assert .9 * hz < f["random"]["rate"] < 3 * hz and f["hours"]["surely"] < f["hours"]["lasts"] or f["hours"]["lasts"] == math.inf


# ---- fatigue

def test_the_worked_example_of_astm_e1049():
    got = {}
    for wide, _, n in loads_fatigue.rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2]):
        got[wide] = got.get(wide, 0) + n
    assert got == {3: .5, 4: 1.5, 6: .5, 8: 1.0, 9: .5}, got


def test_cycles_that_are_put_together_never_do_less_harm():
    luck = np.random.default_rng(1)
    c = loads_fatigue.rainflow(np.cumsum(luck.normal(size=20000)))
    few = loads_fatigue.gathered(c)
    near(sum(w["cycles"] for w in few), sum(n for *_, n in c), 1e-9)
    harm = lambda rows: sum(n * r ** 5 for r, n in rows)
    a, b = harm((r, n) for r, _, n in c), harm((w["to"] - w["from"], w["cycles"]) for w in few)
    assert len(few) < 1000 and a <= b < 1.3 * a, (len(few), b / a)


def test_the_curve_and_the_average_stress_by_hand():
    t = loads_fatigue.tired("aluminium 6061", 276)
    near(t.cycles(150 * .85), (14479 / (150 - 96.5)) ** 2, 1e-9)
    near(t.level(60, 80), 60 / (1 - 80 / 290), 1e-9)
    assert t.level(60, -80) == 60 and t.cycles(300) == 0 and t.cycles(50) == math.inf
    near(t.level(200, 200), 200 / (1 - 76 / 290), 1e-9)
    p = loads_fatigue.tired("PLA", 55)
    near(p.cycles(p.level(5, 6)), 2e6 * 2 ** -5.5, 1e-9)
    refused(lambda: loads_fatigue.tired("rubber", 10), "no fatigue figures")


def test_miners_sum_over_a_list_of_loads():
    d = bar(60, 10, 10, "aluminium 6061")
    pull = [{"on": "bar.>X", "pressure": -100}, {"on": "bar.<X", "pressure": -100}]
    f = ask(d, [], pull, kind="fatigue", mesh="quick", blocks=[{"cycles": 1000, "from": -1.5, "to": 1.5}, {"cycles": 200, "from": 0, "to": 2}])
    N = lambda s: (14479 / (s / .85 - 96.5)) ** 2
    near(f["life_average"], 1 / (1000 / N(150) + 200 / N(100 / (1 - 100 / 290))), .01)
    assert f["life"] < f["life_average"] / 19.9
    held = ask(d, [], [{**pull[0], "steady": True}, {**pull[1], "steady": True}, *({**p, "pressure": -60} for p in pull)], kind="fatigue", mesh="quick", blocks=[{"cycles": 1, "from": -1, "to": 1}])
    near(held["middle"], 100, .01)
    near(held["swing"], 60, .01)


def test_a_load_that_goes_up_and_down_over_time():
    d = bar(60, 10, 10)
    pull = [{"on": "bar.>X", "force": [300, 0, 0]}, {"on": "bar.<X", "force": [-300, 0, 0]}]
    f = ask(d, [], pull, kind="fatigue", mesh="quick", trace=[-20, 10, -30, 50, -10, 30, -40, 40, -20])
    near(sum(w["cycles"] for w in f["blocks"]), 4, 1e-9)
    near(f["swing"], 45 * 3, .01)


def test_a_kept_run_gives_the_load():
    from atlas.mech import motion
    with tempfile.TemporaryDirectory() as tmp:
        d = Design(Path(tmp))
        d.apply([part("bar", {"type": "box", "size": [60, 10, 10]}), {"do": "add_component", "part": "bar", "id": "bar", "ground": True, "at": [0, 0, 30]}])
        r = motion.simulate(d.data, d.params, .3, ["z(bar)"], lift=30)
        n = motion.save(d.root, d.data, r, {"seconds": .3, "show": ["z(bar)"], "lift": 30})
        f, _ = work_out(d.data, d.params, ["bar"], [], [{"on": "bar.>X", "force": [300, 0, 0]}, {"on": "bar.<X", "force": [-300, 0, 0]}], "fatigue", "quick", root=d.root, trace={"run": n, "what": "z(bar)", "times": 2})
        near(f["swing"], 30 * 2 * 3 / 2, .1)


# ---- kept with the design, and what is refused

def test_a_load_case_is_kept_worked_out_and_goes_old():
    with tempfile.TemporaryDirectory() as tmp:
        d = Design(Path(tmp))
        d.apply([{"do": "set_param", "name": "thick", "value": 10}, part("bar", {"type": "box", "size": [100, 10, "=thick"]}, material="PLA"), put("bar")])
        case = {"do": "add_load_case", "name": "shelf", "on": ["bar"], "supports": CLAMP, "loads": [{"on": "bar.>X", "force": [0, 0, -10]}], "needs": {"deflection": 2, "safety": 3}, "options": {"mesh": "quick"}, "why": "holds a cup"}
        d.apply([case])
        rows = lambda: [f for f in check(d, ["sim"]).findings if f.rule == "L01"]
        assert [f.severity for f in rows()] == ["warning"] and "not worked out" in rows()[0].message, rows()
        loads.work_out_case(d, "shelf")
        assert loads.standing(d)[0]["state"] == "met" and not rows(), loads.standing(d)
        d.apply([{"do": "set_param", "name": "thick", "value": 6}])
        assert loads.standing(d)[0]["state"] == "old" and "changed" in rows()[0].message
        loads.work_out_case(d, "shelf")
        assert loads.standing(d)[0]["state"] == "missed" and rows()[0].severity == "error" and "deflection" in rows()[0].message
        assert "NOT MET" in loads.in_words(loads.standing(d)[0])
        refused(lambda: d.apply([{**case, "name": "x", "needs": {"life": 5}}]), "doesn't come out of")
        beside = {"safety": 5, "beside": [{"what": "a support", "safety": 1.2}]}
        (ok, said, *_), = loads.judge(beside, {"safety": 2}, {})
        assert ok and "beside a support it reads only 1.2" in said, said
        for safety, share, settled, doubt in ((3.1, .02, True, False), (3.1, .1, True, True), (9.7, .3, False, False), (4, .3, False, True)):
            (ok, said, *_, open_), = loads.judge({"safety": safety, "off": {"used": {"share": share, "settled": settled}}}, {"safety": 3}, {})
            assert ok and open_ == doubt and ("closer than the mesh" in said) == doubt, said
        d.apply([{"do": "remove_load_case", "name": "shelf"}])
        assert not rows() and "load_cases" not in d.data["rules"]


def test_what_cant_be_worked_out_is_refused_in_words():
    d = bar()
    push = [{"on": "bar.>X", "force": [0, 0, -1]}]
    refused(lambda: ask(d, [{"at": "bar.<X", "hold": ["x"]}], push), "nothing stops bar from moving")
    refused(lambda: ask(d, CLAMP, []), "at least one load")
    two = make(part("bar", {"type": "box", "size": [100, 10, 10]}), put("bar"), {**put("bar"), "id": "far", "at": [0, 0, 80]})
    begun = time.time()
    refused(lambda: work_out(two.data, two.params, ["bar", "far"], CLAMP, push), "nothing stops far from moving")
    assert time.time() - begun < 5
    refused(lambda: ask(d, CLAMP, [{"on": "bar", "force": [0, 0, -1]}]), "say where on bar")
    refused(lambda: ask(d, CLAMP, [{"on": "bar.nose", "force": [0, 0, -1]}]), "no connector")
    refused(lambda: ask(d, CLAMP, push, sweep={"g": 1}), "doesn't go with")
    refused(lambda: ask(d, CLAMP, push, kind="static"), "kind is one of")
    refused(lambda: ask(d, CLAMP, [{"on": "bar.>X", "force": 1, "steady": True}], kind="fatigue"), "nothing comes and goes")
    two = make(part("b", {"type": "box", "size": [10, 10, 10]}), {**put("b"), "at": [0, 40, 0]}, d=d)
    refused(lambda: ask(two, CLAMP, push), "nothing stops b from moving")


def test_the_picture():
    from PIL import Image
    ask(bar(), CLAMP, [{"on": "bar.>X", "force": [0, 0, -100]}], mesh="quick")
    with tempfile.TemporaryDirectory() as tmp:
        for what in ("stress", "deflection", "safety"):
            w, h, times = loads_picture.draw(ask.seen, Path(tmp) / "a.png", what)
            with Image.open(Path(tmp) / "a.png") as im:
                px = np.asarray(im.convert("RGB")).astype(int)
        assert px.shape[:2] == (h, w) and times > 1
        body = px[:, :w - 190]
        red, blue = ((body[..., 0] > body[..., 2] + 80) & (body[..., 1] < 140)).any(0), (body[..., 2] > body[..., 0] + 60).any(0)
        assert np.flatnonzero(red).mean() < np.flatnonzero(blue).max(), "the clamped end is the hard worked one"
        refused(lambda: loads_picture.draw(ask.seen, Path(tmp) / "a.png", "heat"), "picture of")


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


def test_what_can_still_move_is_found_with_few_supports_and_with_very_many():
    from types import SimpleNamespace as Some
    x = np.random.default_rng(3).random((10, 3))
    body = Some(of=np.arange(10)[None], bonds=[], n=10, x=x, pieces=[Some(id="bar")], node_of=np.zeros(10, int))

    def ways(held):
        found = loads.fe.loose(body, Some(ways=held))
        return len(found[0][1]) if found else 0
    up, all_three = [(np.eye(3)[2], 0)], [(w, 0) for w in np.eye(3)]
    assert ways({}) == 6 and ways({0: up}) == 5 and ways({0: all_three}) == 3
    assert ways({k: up for k in range(10)}) == 3
    tracemalloc.start()
    assert ways({k: all_three * 200 for k in range(10)}) == 0
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert most < 50e6, most
