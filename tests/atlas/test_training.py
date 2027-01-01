"""The robot in its scanned room for other simulators, the second opinion of MuJoCo, and movements as a dataset, against answers worked out by hand.
MuJoCo itself takes part where ATLAS_MUJOCO_PYTHON names a Python that has it, and LeRobot and the USD reader where ATLAS_LEROBOT_PYTHON does."""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from test_coupled import SWEEP, UNO, arm, design
from test_motion import G, around, make, near, part, put
from test_robot import geared
from test_room import CRATE, TABLE, heavy, robot as wheeled, stand, thing
from test_solve import sym, wire

from atlas import episodes, parquet, robot, runs, second, training, trials
from atlas.doc import CommandError
from atlas.kit import learn
from atlas.mech import motion
from atlas.mech.motion import _meet
from atlas.mech.room import Room
from atlas.mech.surroundings import surroundings


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
        return str(e)
    raise AssertionError(f"not refused: {words}")


def python(which):
    if not (found := os.environ.get(f"ATLAS_{which}_PYTHON")):
        print(f"     (no Python was named in ATLAS_{which}_PYTHON)")
    return found


def needs_mujoco(fn):
    fn.skip = not os.environ.get("ATLAS_MUJOCO_PYTHON")
    return fn


def ask(which, code, **job):
    """Run a program in another Python. It has `job`, and answers by setting `out`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")} | {"HF_HUB_OFFLINE": "1"}
    done = subprocess.run([python(which), "-B", "-c", "import json, sys\njob = json.loads(sys.stdin.read())\n" + code + "\nprint(json.dumps(out))"], input=json.dumps(job), capture_output=True, text=True, env=env, cwd=tempfile.gettempdir())
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout.splitlines()[-1])


def exported(d, t, **k):
    r, files = robot.export(d, Path(t), **k)
    return r, Path(t) / r.name


def nums(e, k):
    return np.array([float(x) for x in e.get(k).split()])


def turned(q):
    return motion._turn(np.roll(np.array(q, float), -1))


def furnished(guess=False, **k):
    """The wheeled robot, and a crate that weighs 2 kg."""
    d = wheeled(**{"at": (1800, 2500), "turn": 30, **k})
    crate = thing(d, CRATE)
    heavy(d, crate, 2.0, material="cardboard", guess=guess)
    return d, crate


def kept(d, t, seconds, **k):
    """Simulate a movement and keep it."""
    k = {"release": True, "damage": False, **k}
    r = motion.simulate(d.data, d.params, seconds, **k)
    return r, motion.save(t, d.data, r, {"seconds": seconds, **k})


# ---- the files

def test_the_room_is_where_atlas_has_it():
    """Every wall, thing and box in the MuJoCo file, against the room that Atlas itself moves in."""
    d, crate = furnished()
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, held=False)
        room, T = motion.in_room(r.model, d.data)
        T = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, r.lift], [0, 0, 0, 1]]) @ T
        top = ET.parse(own / "mjcf" / f"{r.name}_in_room.xml").getroot()
        corners = lambda name: np.array([[float(x) for x in line.split()[1:]] for line in (own / "meshes" / name).read_text().splitlines() if line.startswith("v ")])
        flexes = top.findall("worldbody/flexcomp")
        got = np.vstack([corners(f) for f in dict.fromkeys(x.get("file") for x in flexes)])
        v, f, _ = room.fixed()
        want = v[np.unique(f)] @ T[:3, :3].T + T[:3, 3]
        assert np.abs(np.sort(got, 0) - np.sort(want, 0)).max() < 1e-5 if len(got) == len(want) else np.abs([got.min(0) - want.min(0), got.max(0) - want.max(0)]).max() < 1e-5
        body, x = top.find(f"worldbody/body[@name='room_{crate}']"), room.loose(crate)
        R, p = turned(nums(body, "quat")), nums(body, "pos")
        assert float(body.find("inertial").get("mass")) == 2.0
        near_ = lambda a, b: np.abs(np.sort(a.round(5), 0) - np.sort(b.round(5), 0)).max() < 3e-5
        mine = [np.array([(s * nums(g, "size")) @ turned(nums(g, "quat")).T + nums(g, "pos") for s in np.stack(np.meshgrid(*[[-1, 1]] * 3), -1).reshape(-1, 3)]) @ R.T + p for g in body.findall("geom") if re.fullmatch(rf"room_{crate}_\d+", g.get("name"))]
        assert len(mine) == len(x.boxes) and all(near_(a, b @ T[:3, :3].T + T[:3, 3]) for a, b in zip(mine, x.boxes))
        assert np.abs(nums(top.find("worldbody/geom[@name='floor']"), "pos")).max() == 0


def test_on_a_table_the_floor_is_that_much_lower():
    d = stand((3300, 1900), on=thing(stand((700, 2500)), TABLE))
    room = Room.of(d.data)
    assert room.stands > .5
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, held=False)
        near(nums(ET.parse(own / "mjcf" / f"{r.name}_in_room.xml").getroot().find("worldbody/geom[@name='floor']"), "pos")[2], -room.stands, 1e-9)


def test_every_two_surfaces_grip_as_in_atlas():
    """By MuJoCo's own rules for which geoms touch and whose friction counts, for each part of the robot against everything in the room."""
    d, crate = furnished()
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, held=False)
        top, place = ET.parse(own / "mjcf" / f"{r.name}_in_room.xml").getroot(), r.place
    all_ = {}
    for g in [*top.findall("worldbody//geom"), *top.findall("worldbody/flexcomp")]:
        e = g.find("contact") if g.tag == "flexcomp" else g
        if (e.get("contype"), e.get("conaffinity")) != ("0", "0") and g.get("class") != "seen":
            all_[g.get("name")] = int(e.get("contype")), int(e.get("conaffinity")), int(e.get("priority", 1 if g.get("class") == "hit" else 0)), float(e.get("friction").split()[0])
    surface = dict(zip(place.room.names(), place.room.surfaces()))
    surface["the floor"] = place.floor

    def grips(one, others):
        a, out = all_[one], []
        for k in others:
            b = all_[k]
            if a[0] & b[1] or b[0] & a[1]:
                out.append(a[3] if a[2] > b[2] else b[3] if b[2] > a[2] else max(a[3], b[3]))
        return out
    for c in ("chassis", "wheel_l"):
        kind = place.kinds[place.faces[c]]
        for name, its in surface.items():
            its_own = ["floor"] if name == "the floor" else [k for k in all_ if re.fullmatch(rf"room_{training._safe(name.removeprefix('the '))}(_1)?(_for_\w+)?", k)]
            got = grips(f"{c}_hit1", its_own)
            assert len(got) == 1, (c, name, its_own, got)
            near(got[0], _meet(kind, its, place.around)[0], 1e-6)
    near(grips(f"room_{crate}_1", ["floor"])[0], _meet(surface[crate], place.floor, place.around)[0], 1e-6)
    assert len(grips(f"room_{crate}_1", [k for k in all_ if k.startswith("room_wall")])) == 1


def test_isaac_multiplies_to_the_same_grip():
    d, crate = furnished()
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, held=False)
        room, parts = r.place.isaac_grips()
        for share, on in parts.values():
            for k, s in enumerate(r.place.room.surfaces()):
                slides, bounce, rests = _meet(r.place.kinds[r.place.faces[on[0]]], s or r.place.floor, r.place.around)
                assert np.allclose(np.multiply(share, room[k]), [rests, slides, bounce], rtol=1e-9), (on, k)
        text = (own / "isaac" / "room.usda").read_text(encoding="utf-8")
        assert text.count('frictionCombineMode = "multiply"') == len(set(re.findall(r'def Material "(\w+)"', text))) and "hasn't been opened in Isaac" in (own / "README.md").read_text(encoding="utf-8")
        if not python("LEROBOT"):
            return
        got = ask("LEROBOT", """from pxr import Usd, UsdGeom, UsdPhysics
s = Usd.Stage.Open(job["file"]); out = {"up": str(UsdGeom.GetStageUpAxis(s)), "metre": UsdGeom.GetStageMetersPerUnit(s), "bodies": {}, "size": {}}
cache = UsdGeom.BBoxCache(0, ["default", "guide"])
for p in s.Traverse():
    if p.HasAPI(UsdPhysics.RigidBodyAPI): out["bodies"][p.GetName()] = [UsdPhysics.MassAPI(p).GetMassAttr().Get(), [list(r)[:3] for r in UsdGeom.XformCache().GetLocalToWorldTransform(p)]]
    if p.HasAPI(UsdPhysics.CollisionAPI): b = cache.ComputeWorldBound(p).ComputeAlignedRange(); out["size"][str(p.GetPath())] = [list(b.GetMin()), list(b.GetMax())]""", file=str(own / "isaac" / "room.usda"))
        assert got["up"] == "Z" and got["metre"] == 1 and list(got["bodies"]) == [crate]
        mass, T = got["bodies"][crate]
        x, M = r.place.room.loose(crate), r.place.T
        near(mass, 2.0, 1e-6)
        assert np.abs(np.array(T[3]) - M[:3, :3] @ x.centre - M[:3, 3]).max() < 1e-6 and np.abs(np.array(T[:3]).T - M[:3, :3] @ x.axes).max() < 1e-6
        boxes = np.array([v for k, v in got["size"].items() if f"/{crate}/hit_" in k])
        want = np.array([(lambda q: [q.min(0), q.max(0)])(b @ M[:3, :3].T + M[:3, 3]) for b in x.boxes])
        assert np.abs(boxes - want).max() < 1e-5
        wall = np.array(got["size"]["/Room/wall"])
        v, f, tag = r.place.room.fixed()
        q = v[np.unique(f[tag == 1])] @ M[:3, :3].T + M[:3, 3]
        assert np.abs(wall - [q.min(0), q.max(0)]).max() < 1e-5


def test_what_is_lost_and_guessed_is_said():
    d, crate = furnished(guess=True)
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, held=False)
        said = "\n".join(robot.words(r))
        for words in ("scanned room furnished.glb", f"{crate} can be pushed", "nobody said what they weigh", "let nothing break", f"the weight of {crate}", "harder grip until they slip is left out", "how much things bounce", "size(room) has a range that isn't used"):
            assert words in said, (words, said)
        assert "vary in MuJoCo only" in said
        assert said.split("\n")[-1] in (own / "README.md").read_text(encoding="utf-8")
        about = json.loads((own / "train" / "ranges.json").read_text(encoding="utf-8"))
        by = {x["key"]: x for x in about["ranges"]}
        assert by[f"weight({crate})"]["from"] == "a guess" and by["size(room)"]["left_out"] and "left_out" not in by["grip(rubber)"]
        d._one({"do": "set_range", "what": "grip(rubber)", "between": [90, 95], "why": "measured"}, 0)
        exported(d, t, held=False)
        by = {x["key"]: x for x in json.loads((own / "train" / "ranges.json").read_text(encoding="utf-8"))["ranges"]}
        d.data["assembly"]["components"]["chassis"]["ground"] = True
        assert not any("held still" in n for n in r.notes) and any("chassis is held still" in n for n in exported(d, t)[0].notes)
        assert by["grip(rubber)"]["from"] == "you" and by["grip(rubber)"]["low"] == 90


def test_the_room_can_stay_out():
    d, _ = furnished()
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, held=False)
        assert (own / "isaac" / "room.usda").exists() and "_in_room.xml" in (own / "README.md").read_text(encoding="utf-8")
        exported(d, t, held=False, room=False)
        assert not (own / "isaac" / "room.usda").exists() and not list((own / "meshes").glob("room_*")) and len(list((own / "mjcf").iterdir())) == 1 and (own / "train" / "vary.py").exists()
        refused("no scanned room", exported, geared(), t, room=True)
        d.data["surroundings"]["floor"] = False
        refused("no floor", exported, d, t, held=False, room=True)


# ---- values that vary

LOOK = """import sys; sys.path.insert(0, job["at"])
import mujoco, numpy as np
from vary import Vary
w = Vary(); w.set(job["values"]); m, d = w.model, w.start()
name = lambda kind, i: mujoco.mj_id2name(m, kind, i)
out = {"friction": {name(mujoco.mjtObj.mjOBJ_GEOM, i): float(m.geom_friction[i, 0]) for i in range(m.ngeom)} | {name(mujoco.mjtObj.mjOBJ_FLEX, i): float(m.flex_friction[i, 0]) for i in range(m.nflex)},
  "mass": {name(1, i): float(m.body_mass[i]) for i in range(1, m.nbody)}, "centre": {name(1, i): m.body_ipos[i].tolist() for i in range(1, m.nbody)}, "inertia": {name(1, i): sorted(m.body_inertia[i].tolist()) for i in range(1, m.nbody)},
  "gain": m.actuator_gainprm[:, 0].tolist(), "bias": m.actuator_biasprm[:, 1:3].tolist(), "force": m.actuator_forcerange.tolist(), "armature": m.dof_armature.tolist(), "rubs": m.dof_frictionloss.tolist(), "damping": m.dof_damping.tolist(), "play": m.tendon_range.tolist(),
  "gravity": m.opt.gravity.tolist(), "at": {name(1, i): [d.xpos[i].tolist(), d.xmat[i].tolist()] for i in range(1, m.nbody)}, "blocked": w.blocked(d)}"""


@needs_mujoco
def test_varying_a_value_is_the_same_as_designing_with_it():
    """Each value set in the finished files, against files made of a design that has it."""
    if not python("MUJOCO"):
        return
    d, crate = furnished()
    d.data["assembly"]["joints"]["l"]["friction"] = .004
    d.data["assembly"]["joints"]["l"]["wired"]["M1"]["play"] = 3.0
    sets = [{}, {"weight(rubber)": 130.0, "weight(nylon)": 80.0, f"weight({crate})": 3.1}, {"grip(rubber)": 70.0, "grip(floor)": 120.0, f"grip({crate})": 80.0, "grip(walls)": 90.0},
            {"l.M1.rpm": 120.0, "l.M1.stall_nm": .1, "r.M2.stall_nm": .12, "l.friction": .006, "l.M1.play": 5.0}, {"start(x)": 15.0, "start(y)": -12.0, "start(turn)": 3.0}, {"lean(x)": .4, "lean(y)": -.3}]
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, held=False)
        keys = {x["key"] for x in json.loads((own / "train" / "ranges.json").read_text(encoding="utf-8"))["ranges"] if "left_out" not in x}
        for k, values in enumerate(sets):
            assert set(values) <= keys, set(values) - keys
            got = ask("MUJOCO", LOOK, at=str(own / "train"), values=values)
            other, _ = trials.applied(d.data, values)
            r2, own2 = exported(other, Path(t) / str(k), held=False)
            want = ask("MUJOCO", LOOK, at=str(own2 / "train"), values={})
            assert not got["blocked"]
            for key in ("gain", "bias", "force", "armature", "rubs", "damping", "play"):
                assert np.allclose(got[key], want[key], rtol=2e-4, atol=1e-9), (values, key, got[key], want[key])
            if k == 2:
                share = lambda *names: math.prod(values.get(f"grip({n})", 100) / 100 for n in names)
                for geom, on in (("wheel_l_hit1", ("rubber", "floor")), ("chassis_hit1", ("nylon", "floor")), ("room_wall_for_2", ("rubber", "walls")), (f"room_{crate}_1", (crate, "floor")), (f"room_{crate}_1_for_2", ("rubber", crate))):
                    near(got["friction"][geom], want["friction"][geom] * share(*on), 1e-6)
            elif k == 1:
                near(got["mass"]["wheel_l"], want["mass"]["wheel_l"] * 1.3, 1e-6)
                near(got["mass"]["chassis"], want["mass"]["chassis"] * .8, 1e-6)
                assert np.allclose(got["inertia"]["chassis"], np.array(want["inertia"]["chassis"]) * .8, rtol=1e-6) and np.allclose(got["centre"]["chassis"], want["centre"]["chassis"], atol=1e-9)
                near(got["mass"][f"room_{crate}"], 3.1, 1e-6)
                assert np.allclose(got["inertia"][f"room_{crate}"], want["inertia"][f"room_{crate}"], rtol=1e-5)
            if k == 4:
                def seen(x):
                    """The crate as the chassis sees it."""
                    (p, R), (q, S) = ((np.array(a), np.array(b).reshape(3, 3)) for a, b in (x["at"]["chassis"], x["at"][f"room_{crate}"]))
                    return np.concatenate([(q - p) @ R, (R.T @ S).ravel()])
                assert np.abs(seen(got) - seen(want)).max() < 2e-4, seen(got) - seen(want)
                assert np.abs(seen(got) - seen(ask("MUJOCO", LOOK, at=str(own / "train"), values={}))).max() > .005
            if k == 5:
                down = lambda x: np.array(x["gravity"]) @ np.array(x["at"][f"room_{crate}"][1]).reshape(3, 3) / G      # as the crate, which stands on the floor, feels it
                assert np.abs(down(got) - down(want)).max() < 1e-5 < .004 < np.abs(down(got) - down(ask("MUJOCO", LOOK, at=str(own / "train"), values={}))).max()


def test_isaac_gets_the_ranges_too():
    d, crate = furnished()
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, held=False)
        x = json.loads((own / "train" / "ranges.json").read_text(encoding="utf-8"))
    events, by = x["isaac"]["events"], {k["key"]: k for k in x["ranges"]}
    find = lambda key: next(e for e in events if key in e["ranges"])
    share = r.place.isaac_grips()[1]["Grip_rubber"][0]
    near(find("grip(rubber)")["params"]["dynamic_friction_range"][1], share[1] * by["grip(rubber)"]["high"] / 100, 1e-9)
    assert find("grip(rubber)")["asset"] == {"robot": ["wheel_l", "wheel_r"]}
    assert find(f"weight({crate})")["params"]["mass_distribution_params"] == [by[f"weight({crate})"]["low"], by[f"weight({crate})"]["high"]]
    low, high = find("lean(x)")["params"]["gravity_distribution_params"]
    near(high[0], G * math.sin(math.radians(by["lean(y)"]["high"])), 1e-6)
    assert {*x["isaac"]["left_out"], *(k for e in events for k in e["ranges"])} == set(by)


# ---- the second opinion

def gap(r, name):
    return next(g for g in r["gaps"] if g["name"] == name)


def checked(d, seconds, **k):
    with tempfile.TemporaryDirectory() as t:
        kept(d, t, seconds, **k)
        return second.check(t)


@needs_mujoco
def test_a_slide_stops_in_mujoco_where_friction_says():
    """v²/2µg, and Atlas within 1 % of it."""
    if not python("MUJOCO"):
        return
    d = stand((700, 2500))
    d._one({"do": "set_thing", "id": "floor", "material": "wooden floor"}, 0)
    want = 1500 * 1.5 / (2 * surroundings(d.data).grip("aluminium 6061", "wooden floor") * G)
    r = checked(d, 1.5, throw={"block": {"speed": [1.5, 0, 0]}})
    g = gap(r, "block")
    near(g["net_there"], want, .01)
    assert g["end"] < .01 * g["went"] and second.headline(r).startswith("block ends")


@needs_mujoco
def test_a_block_stops_at_the_wall_in_mujoco():
    if not python("MUJOCO"):
        return
    d = stand((3500, 2700))
    d._one({"do": "set_friction", "a": "aluminium 6061", "b": "concrete", "value": .01}, 0)
    d._one({"do": "set_thing", "id": "floor", "material": "concrete"}, 0)
    with tempfile.TemporaryDirectory() as t:
        kept(d, t, .7, throw={"block": {"speed": [1, 0, 0]}})
        r = second.check(t)
        far = np.array(json.loads((Path(r["folder"]) / "train" / "mujoco_run.json").read_text())["parts"]["block"])[:, 0]
    assert abs(far.max() - far[0] - .45) < .006, far.max() - far[0]
    assert any("bounces isn't in the MuJoCo file" in n for n in second.words(r))


@needs_mujoco
def test_wheels_roll_as_far_as_they_turn():
    """Two turns at one a second with wheels of 60 mm, on a floor that hardly lets them slip: 2 pi r for each, less what they slip while they start."""
    if not python("MUJOCO"):
        return
    d, _ = furnished(turn=0)
    r = checked(d, 2.0, circuit=False, drive={"l": [[0, 0], [.2, -36], [2, -684]], "r": [[0, 0], [.2, 36], [2, 684]]})
    g = gap(r, "chassis")
    near(g["net_there"], 684 / 360 * math.pi * 60, .03)
    assert g["end"] < .015 * g["went"], g
    assert gap(r, "l")["end"] < .01


@needs_mujoco
def test_a_grip_that_holds_is_found_to_be_the_reason():
    """A push between the grip while sliding and the one at rest: Atlas holds it, and MuJoCo, which has only the first, lets it go."""
    if not python("MUJOCO"):
        return
    d = stand((1000, 2500))
    e = surroundings(d.data)
    slides, rests = e.grip("aluminium 6061", e.floor_material), e.rest("aluminium 6061", e.floor_material)
    push = (slides + rests) / 2 * .1 * .1 * .06 * 2700 * G
    r = checked(d, .6, push=[{"on": "block", "force": [push, 0, 0], "from": .1, "to": .6}])
    assert gap(r, "block")["net"] < .5 < 5 < gap(r, "block")["net_there"], gap(r, "block")
    assert any("until they slip" in w and "apart instead of" in w for w in second.words(r)), second.words(r)


@needs_mujoco
def test_a_circuit_drives_the_wheels_in_mujoco_too():
    """The motors get the volts that the Arduino let through in Atlas."""
    if not python("MUJOCO"):
        return
    d, _ = furnished(turn=0)
    r = checked(d, 1.0)
    g = gap(r, "chassis")
    assert g["went"] > 300 and g["end"] < .015 * g["went"], g
    assert not any("exactly as in Colosseum" in n for n in r["notes"]), r["notes"]


def servo(**k):
    return design(*arm(), around(medium="vacuum", floor=False), *UNO, sym("SERVO", "M1"), sym("SUPPLY", "PS1", volts=5.0), wire("PS1.+", "M1.VCC"), wire("PS1.-", "M1.GND"), wire("M1.GND", "A1.GND"), wire("A1.D9", "M1.SIG"),
                  code={"A1": SWEEP}, lift={"M1": {"at_1ms": 0, "at_2ms": 90, **k}})


@needs_mujoco
def test_a_servo_follows_its_pulses_in_mujoco_too():
    if not python("MUJOCO"):
        return
    r = checked(servo(), 1.0, release=False)
    g = gap(r, "lift")
    assert g["net"] > 43 and g["end"] < .5, g


@needs_mujoco
def test_a_servo_with_play_keeps_still_in_mujoco():
    """It holds its arm up at one end of the play, as in Atlas, and nothing shakes."""
    if not python("MUJOCO"):
        return
    r = checked(servo(play=4), 1.2, release=False)
    g = gap(r, "lift")
    assert g["net"] > 40 and g["end"] < .6 and not r["warnings"], g


@needs_mujoco
def test_a_plan_a_formula_and_what_cant_be_done_again():
    if not python("MUJOCO"):
        return
    d = design(*arm(friction=.001), around(medium="vacuum", floor=False))
    r = checked(d, .8, release=False, drive={"lift": {"follow": "20 * sin(360 * t)"}})
    assert gap(r, "lift")["most"] < .2 and any("a formula" in n for n in r["notes"]), (gap(r, "lift"), r["notes"])
    with tempfile.TemporaryDirectory() as t:
        kept(d, t, .3, release=False, drive={"lift": [[0, 0], [.3, 20]]})
        refused("there is no", second.check, t, 0, str(Path(t) / "nothing.exe"))
        block = make(part("block", {"type": "box", "size": [40, 40, 40]}), put("block", ground=True))
        kept(block, t, .5, lift=20, drops=2, release=True)
        refused("only do one drop", second.check, t)


def test_a_run_from_an_older_atlas_is_simulated_again():
    """The same movement comes out, as a run of its own, and the answer says so."""
    d = design(*arm(friction=.001), around(medium="vacuum", floor=False))
    with tempfile.TemporaryDirectory() as t:
        _, n = kept(d, t, .3, release=False, drive={"lift": [[0, 0], [.3, 20]]})
        file, said, read = runs.reader(t, n), [], runs.reader
        now = np.array(file.more["joints"]["lift"][1])
        assert episodes.movement(t, file, said.append) is file and not said
        del file.more["events"]
        new = episodes.movement(t, file, said.append)
        assert new.facts["run"] == n + 1 and "events" in new.more and np.allclose(new.more["joints"]["lift"][1], now) and "older version" in said[0]
        if not python("MUJOCO"):
            return
        runs.reader = lambda root, k=0: file if k in (0, n) else read(root, k)
        try:
            r = second.check(t, tell=said.append)
        finally:
            runs.reader = read
        assert r["run"] == n + 2 and any(f"kept as run {n + 2}" in x for x in second.words(r)) and gap(r, "lift")["end"] < .2, r["notes"]


@needs_mujoco
def test_what_mujoco_lacks_is_said_with_its_opinion():
    if not python("MUJOCO"):
        return
    d = stand((700, 2500))
    d.data["assembly"]["components"]["block"].setdefault("physics", {})["magnet"] = [0, 0, .01]
    r = checked(d, .1)
    assert any("Magnets" in x for x in second.words(r)) and any("one grip for each pair" in x for x in second.words(r))


@needs_mujoco
def test_mujoco_going_wrong_stops_the_rest():
    if not python("MUJOCO"):
        return
    with tempfile.TemporaryDirectory() as t:
        kept(stand((700, 2500)), t, .1)
        was, second.training.KIT = second.training.KIT, Path(t)
        for name in ("vary.py", "replay.py"):
            (Path(t) / name).write_text("raise SystemExit('no such thing')")
        try:
            refused("no such thing", second.check, t)
        finally:
            second.training.KIT = was


PLAY = """import mujoco, numpy as np
m = mujoco.MjModel.from_xml_path(job["file"]); d = mujoco.MjData(m); out = {}
m.dof_armature[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, job["held"])]] = 1e3
j = lambda n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
for way in (1, -1):
    mujoco.mj_setConst(m, d); mujoco.mj_resetData(m, d); m.opt.gravity[:] = 0
    for _ in range(int(job["seconds"] / m.opt.timestep)):
        d.qfrc_applied[j(job["pushed"])] = way * job["push"]; mujoco.mj_step(m, d)
    out[way] = float(np.degrees(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, job["pushed"])]]))"""


@needs_mujoco
def test_play_is_as_wide_in_mujoco():
    """With one side held, the other goes from one end of the play to the other: between teeth, and between a servo and its arm."""
    if not python("MUJOCO"):
        return
    with tempfile.TemporaryDirectory() as t:
        d = geared()
        r, own = exported(d, t, collision="none")
        got = ask("MUJOCO", PLAY, file=str(own / "mjcf" / f"{r.name}.xml"), held="fast", pushed="slow", push=2e-4, seconds=1)
        x = r.model.meshes["slow"]
        near(got["1"] - got["-1"], x.loose / abs(x.pace), .05)
        r, own = exported(servo(play=4), t, collision="none")
        got = ask("MUJOCO", PLAY, file=str(own / "mjcf" / f"{r.name}.xml"), held="lift_rotor", pushed="lift", push=2e-4, seconds=1)
        near(got["1"] - got["-1"], 4, .05)
        assert any("play in what turns lift" in n for n in r.notes)


# ---- the dataset

def test_a_table_is_written_as_parquet():
    """The same bytes that PyArrow 26 read back as they were meant, and PyArrow itself where there is one."""
    with tempfile.TemporaryDirectory() as t:
        file = Path(t) / "x.parquet"
        parquet.write(file, {"n": ("int64", [1, -2, 3]), "x": ("float32", [.5, 1.5, -2]), "ok": ("bool", [True, False, True]), "s": ("string", ["a", "é", ""]), "v": ("float32[]", [[1, 2], [3, 4], [5, 6]]), "w": ("float64[]", [[1], [2, 3], [4, 5, 6]]), "t": ("string[]", [["a"], ["b", "c"], ["d"]])}, {"k": "v"})
        body = file.read_bytes()
        assert body[:4] == body[-4:] == b"PAR1"
        print("    ", hashlib.sha256(body).hexdigest()[:16])
        if python("LEROBOT"):
            got = ask("LEROBOT", "import pyarrow.parquet as pq\nt = pq.read_table(job['file']); out = [t.to_pydict(), {k.decode(): v.decode() for k, v in t.schema.metadata.items()}]", file=str(file))
            assert got == [{"n": [1, -2, 3], "x": [.5, 1.5, -2], "ok": [True, False, True], "s": ["a", "é", ""], "v": [[1, 2], [3, 4], [5, 6]], "w": [[1], [2, 3], [4, 5, 6]], "t": [["a"], ["b", "c"], ["d"]]}, {"k": "v"}], got


def test_a_dataset_has_what_was_done_and_what_came_of_it():
    d, crate = furnished(turn=90)
    plan = {"l": [[0, 0], [1, -360]], "r": [[0, 0], [1, 180]]}
    with tempfile.TemporaryDirectory() as t:
        d.root = Path(t)
        _, a = kept(d, t, 1.0, circuit=False, drive=plan)
        _, b = kept(d, t, .5, circuit=False, drive=plan)
        r = episodes.save(t, d, "two", [a, b], task="Turn", fps=20)
        assert (r["episodes"], r["frames"], r["units"]) == (2, 21 + 11, {"l.target": "rad", "r.target": "rad"}), r
        e = episodes.episode(runs.reader(t, a), 20)["rows"]
        assert np.allclose(e["action"][1][:, 0], -2 * math.pi * np.minimum(np.arange(1, 22), 20) / 20, atol=1e-5)      # where to be by the next frame
        names, state = e["observation.state"]
        assert names == ["l.pos", "r.pos", "l.vel", "r.vel"] and np.abs(state[2:, 0] - e["action"][1][1:-1, 0]).max() < .02 and np.abs(state[4:-1, 3] - math.pi).max() < .1
        names, seen = e["observation.environment_state"]
        assert names[:3] == ["chassis.x", "chassis.y", "chassis.z"] and names[7] == f"{crate}.x"
        assert np.abs(seen[0, 7:10] - Room.of(d.data).loose(crate).centre).max() < 1e-3 and np.abs(np.linalg.norm(seen[:, 3:7], axis=1) - 1).max() < 1e-5
        at = Room.of(d.data).matrix(motion.foot(motion.ends_of(runs.reader(t, a).model), np.eye(3)), np.eye(3))
        want = np.linalg.inv(at)[:3, :3] @ np.array([0, 0, .013]) + np.linalg.inv(at)[:3, 3]
        assert np.abs(seen[0, :3] - want).max() < 1e-3, (seen[0, :3], want)
        about = json.loads((Path(r["folder"]) / "meta" / "atlas.json").read_text(encoding="utf-8"))
        assert "not measured" in about["about"] and [x["run"] for x in about["episodes"]] == [a, b]
        info = json.loads((Path(r["folder"]) / "meta" / "info.json").read_text(encoding="utf-8"))
        assert info["codebase_version"] == "v3.0" and info["features"]["action"]["shape"] == [2]
        (Path(t) / "export" / "dataset_mine").mkdir()
        (Path(t) / "export" / "dataset_mine" / "x.txt").write_text("mine")
        refused("isn't a dataset of Colosseum", episodes.save, t, d, "mine", [a])
        if python("LEROBOT"):
            got = ask("LEROBOT", """import pandas as pd, pyarrow.parquet as pq
from datasets import Dataset
at = job["at"]; t = pd.read_parquet(at + "/meta/tasks.parquet"); e = Dataset.from_parquet(at + "/meta/episodes/chunk-000/file-000.parquet", cache_dir=job["tmp"]); x = pq.read_table(at + "/data/chunk-000/file-000.parquet").to_pydict()
out = {"task": [str(t.index[0]), t.index.name, int(t.iloc[0].task_index)], "episodes": [e["dataset_from_index"][:], e["dataset_to_index"][:], e["tasks"][:]], "last": [i for i, y in enumerate(x["next.done"]) if y], "time": x["timestamp"][20:23], "columns": sorted(x), "mean": e["stats/action/mean"][:]}""", at=r["folder"], tmp=t)
            assert got["task"] == ["Turn", "task", 0] and got["episodes"] == [[0, 21], [21, 32], [["Turn"], ["Turn"]]] and got["last"] == [20, 31] and got["time"][0] == 1.0 and got["time"][1] == 0.0, got
            near(got["mean"][0][0], -2 * math.pi * 11.5 / 21, 1e-5)


def test_a_dataset_of_tries_says_which_worked():
    """Each try with its own values. One that didn't do what it should is kept and marked."""
    d = design(*arm(friction=.001), around(medium="vacuum", floor=False))
    d.data["assembly"]["joints"]["lift"]["torque_nm"] = .02
    with tempfile.TemporaryDirectory() as t:
        d.root = Path(t)
        refused("no movement has been tried", episodes.save, t, d, tries=2)
        trials.run(t, d, {"seconds": .4, "drive": {"lift": [[0, 0], [.3, -30]]}}, 3, ["end('lift') < 0"])
        r = episodes.save(t, d, "tries", tries=3)
        about = json.loads((Path(r["folder"]) / "meta" / "atlas.json").read_text(encoding="utf-8"))["episodes"]
        assert r["episodes"] == 3 and len({json.dumps(x["values"]) for x in about}) == 3 and r["success"] == sum(x["works"] for x in about)
        assert f"{r['success']} of them did what they should." in episodes.words(r)
        refused("not both", episodes.save, t, d, "", [1], 2)


def test_what_is_held_out_is_nowhere_in_what_is_learned_from():
    d, _ = furnished()
    with tempfile.TemporaryDirectory() as t:
        d.root = Path(t)
        ns = [kept(d, t, .3, circuit=False, drive={"l": [[0, 0], [.3, turn]], "r": [[0, 0], [.3, 90]]})[1] for turn in (100, 200, 300)]
        r = episodes.save(t, d, "x", ns, fps=20, held_out=1)
        folder, about = Path(r["folder"]), lambda f, name: json.loads((f / "meta" / name).read_text(encoding="utf-8"))
        beside = folder.with_name("dataset_x_held_out")
        assert [[e["run"] for e in about(f, "atlas.json")["episodes"]] for f in (folder, beside)] == [ns[:2], ns[2:]] and "held out" in " ".join(episodes.words(r)), episodes.words(r)
        most = [about(f, "stats.json")["action"]["max"][0] for f in (folder, beside)]
        near(most[0], math.radians(200), 1e-5)
        near(most[1], math.radians(300), 1e-5)
        refused("can't be held out", episodes.save, t, d, "x", ns, held_out=3)
        twice = kept(d, t, .3, circuit=False, drive={"l": [[0, 0], [.3, 100]], "r": [[0, 0], [.3, 90]]})[1]
        refused("is the same movement", episodes.save, t, d, "x", [*ns, twice], held_out=1)
        episodes.save(t, d, "x", ns, fps=20)
        assert not beside.exists(), "episodes that are learned from now were still there as held out"


def moved(t, d, turn, seconds=.4):
    d.root = Path(t)
    return kept(d, t, seconds, release=False, drive={"lift": [[0, 0], [.4, turn]]})[1]


def lifting(**joint):
    return design(*arm(**joint), around(medium="vacuum", floor=False))


def test_a_dataset_never_takes_the_place_of_another():
    """One called x_held_out that stands by itself, when x is saved, and the one that was held out from x, when x_held_out is."""
    about = lambda f: json.loads((Path(f) / "meta" / "atlas.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as t:
        d = lifting()
        a, b = moved(t, d, 20), moved(t, d, 30)
        own = Path(episodes.save(t, d, "x_held_out", [a], task="Mine")["folder"])
        was = {p: p.read_bytes() for p in own.rglob("*") if p.is_file()}
        folder = Path(episodes.save(t, d, "x", [a, b])["folder"])
        refused("wasn't held out from dataset_x", episodes.save, t, d, "x", [a, b], held_out=1)
        assert {p: p.read_bytes() for p in own.rglob("*") if p.is_file()} == was and learn.held_out(folder) == []
        r = episodes.save(t, d, "y", [a, b], held_out=1)
        assert about(r["beside"])["held_out_from"] == "dataset_y" and about(r["beside"])["saved"] == about(r["folder"])["saved"]
        refused("holds what was held out from dataset_y", episodes.save, t, d, "y_held_out", [a])
        Path(r["folder"]).rename(Path(r["folder"]).with_name("dataset_older"))
        episodes.save(t, d, "y", [a])
        assert Path(r["beside"]).is_dir(), "it was held out from the one that has another name now"
        r = episodes.save(t, d, "z", [a, b], held_out=1)
        mine = Path(r["beside"]) / "notes.txt"
        mine.write_text("mine")
        episodes.save(t, d, "z", [a, b])
        assert mine.read_text() == "mine" and [p for p in mine.parent.rglob("*")] == [mine]


def test_a_dataset_held_out_by_an_older_version_is_known():
    with tempfile.TemporaryDirectory() as t:
        d = lifting()
        r = episodes.save(t, d, "x", [moved(t, d, 20), moved(t, d, 30)], held_out=1)
        for f in (r["folder"], r["beside"]):
            file = Path(f) / "meta" / "atlas.json"
            file.write_text(json.dumps({k: v for k, v in json.loads(file.read_text(encoding="utf-8")).items() if k not in ("saved", "held_out_from")}), encoding="utf-8")
        refused("holds what was held out", episodes.save, t, d, "x_held_out")
        episodes.save(t, d, "x")
        assert not Path(r["beside"]).exists()


def test_a_dataset_that_cannot_be_written_leaves_the_last_one_whole():
    with tempfile.TemporaryDirectory() as t:
        d = lifting()
        a, b = moved(t, d, 20), moved(t, d, 30)
        episodes.save(t, d, "x", [a, b], held_out=1)
        export = Path(t) / "export"
        was, replace = {p: p.read_bytes() for p in export.rglob("*") if p.is_file()}, os.replace

        def held(x, y):
            if Path(y) == export / "dataset_x" / "meta" / "info.json" and "new" in Path(x).parts:
                raise PermissionError(13, "in use")
            replace(x, y)
        os.replace = held
        try:
            refused("couldn't be written", episodes.save, t, d, "x", [a])
        finally:
            os.replace = replace
        assert {p: p.read_bytes() for p in export.rglob("*") if p.is_file()} == was


def test_the_same_movement_is_never_on_both_sides():
    with tempfile.TemporaryDirectory() as t:
        d = lifting()
        a, b, other, short = moved(t, d, 20), moved(t, d, 20.0), moved(t, d, 21), moved(t, d, 20, .3)
        refused("is the same movement", episodes.save, t, d, "x", [a, b], held_out=1)
        refused("or a part of it", episodes.save, t, d, "x", [a, other, short], held_out=1)
        refused("or a part of it", episodes.save, t, d, "x", [short, other, a], held_out=1)
        assert episodes.save(t, d, "x", [a, short, other], held_out=1)["episodes"] == 2


def test_numbers_of_a_dataset_mean_the_same_in_every_episode():
    with tempfile.TemporaryDirectory() as t:
        d = lifting()
        a, b = moved(t, d, 20), moved(t, lifting(type="slider"), 20)
        said = refused("would mean something else", episodes.save, t, d, "x", [a, b])
        assert "lift.target in m instead of rad" in said and not (Path(t) / "export").exists(), said


def test_an_episode_works_only_if_it_would_pass_the_test():
    with tempfile.TemporaryDirectory() as t:
        d = lifting()
        a, b = moved(t, d, 20), moved(t, d, 30)
        r = episodes.save(t, d, "x", [a, b], fps=20, worked=lambda rows: rows[0]["t"] == 0 and len(rows) == 9 and rows[-1]["lift.pos"] > math.radians(25))
        about = json.loads((Path(r["folder"]) / "meta" / "atlas.json").read_text(encoding="utf-8"))["episodes"]
        assert [e["works"] for e in about] == [False, True] and "the task" in about[0]["wrong"] and r["success"] == 1


@needs_mujoco
def test_pictures_show_things_where_their_calibration_says():
    """The outline of the crate in a picture, against its corners seen through K, position_m and rotation of meta/atlas.json, from the room and from the moving robot. And the files hold the pictures that the world gives."""
    if not python("MUJOCO"):
        return
    d, crate = furnished(turn=20)
    at = Room.of(d.data).loose(crate).centre * 1000
    there = math.atan2(at[1] - 2500, at[0] - 1800) - math.radians(20)
    cams = {"on_it": {"on": "chassis", "at": [0, 0, 160], "looks": [math.cos(there), math.sin(there), .05]}, "over": {"at": [at[0] + 150, at[1] - 100, at[2] + 1200], "looks": [.05, 0, -1], "up": [0, 1, 0], "size": [160, 120]}}
    refused("isn't a component", episodes.save, Path("nowhere"), d, "x", cameras={"a": {"on": "nose"}})
    with tempfile.TemporaryDirectory() as t:
        d.root = Path(t)
        kept(d, t, .3)
        r = episodes.save(t, d, "x", fps=10, cameras=cams, world=True, python=python("MUJOCO"))
        info = json.loads((Path(r["folder"]) / "meta" / "info.json").read_text(encoding="utf-8"))["features"]["observation.images.over"]
        assert (info["dtype"], info["shape"]) == ("image", [120, 160, 3]), info
        got = ask("MUJOCO", """import io, mujoco, numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, job["world"] + "/train")
from world import World, plainly
w = World(); seen, _ = w.reset(values={}); m, d = w.model, w.data
kept = pq.read_table(job["folder"] + "/data/chunk-000/file-000.parquet").to_pylist()[0]
out = {"cams": {}, "off": {k: float((np.abs(np.array(Image.open(io.BytesIO(kept[f"observation.images.{k}"]["bytes"]))).astype(int) - seen[f"observation.images.{k}"]).max(2) > 3).mean()) for k in w.cameras}}
crate = [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "") == w.about["places"][job["crate"]]["body"]]
for k, c in w.cameras.items():
    r = mujoco.Renderer(m, c["size"][1], c["size"][0]); r.enable_segmentation_rendering(); r.update_scene(d, f"camera_{k}", scene_option=plainly()); s = r.render()
    y, x = np.nonzero(np.isin(s[:, :, 0], crate) & (s[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
    shown = {int(g) for g in np.unique(s[:, :, 0]) if g in crate}
    spots = [d.geom_xpos[g] + m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]] @ d.geom_xmat[g].reshape(3, 3).T for g in shown for i in [m.geom_dataid[g]]]
    out["cams"][k] = {"seen": [int(x.min()), int(x.max()) + 1, int(y.min()), int(y.max()) + 1] if len(x) else None, "spots": np.concatenate(spots).tolist() if spots else []}
b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, w.about["places"]["chassis"]["body"]); x = w.about["places"]["chassis"]
R = d.xmat[b].reshape(3, 3)
q, bright = m.jnt_qposadr[m.body_jntadr[b]], []
for tip in (-.001, 0, .001):
    s = d.qpos[q + 3:q + 7].copy(); mujoco.mju_mulQuat(d.qpos[q + 3:q + 7], s, np.array([1, 0, tip / 2, 0])); mujoco.mj_forward(m, d)
    bright.append(float(w.observe()["observation.images.on_it"][-15:].mean())); d.qpos[q + 3:q + 7] = s; mujoco.mj_forward(m, d)
out["bright"] = bright
out["frame"] = w.frame.tolist(); out["chassis"] = [(d.xpos[b] + R @ np.array(x["at"])).tolist(), (R @ np.array(x["turn"]).reshape(3, 3)).tolist()]""", world=r["world"], folder=r["folder"], crate=crate)
        assert max(got["off"].values()) < .004, got["off"]       # some pixels on edges
        assert np.ptp(got["bright"]) < 1, ("the floor's brightness hangs on a hair", got["bright"])
        room = np.array(got["frame"])
        for k, c in json.loads((Path(r["folder"]) / "meta" / "atlas.json").read_text(encoding="utf-8"))["cameras"].items():
            seen, spots = got["cams"][k]["seen"], np.array(got["cams"][k]["spots"])
            if k == "over":
                spots = spots @ room[:3, :3].T + room[:3, 3]
            else:
                p, R = map(np.array, got["chassis"])
                spots = (spots - p) @ R
            p = (spots - c["position_m"]) @ np.array(c["rotation"]) @ np.array(c["K"]).T
            u, v = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
            assert seen, f"the crate isn't in {k}"
            want = [max(u.min(), 0), min(u.max(), c["width"]), max(v.min(), 0), min(v.max(), c["height"])]
            assert np.abs(np.subtract(seen, want)).max() < 1.5, (k, seen, want)


@needs_mujoco
def test_the_same_actions_do_the_same_in_the_world_of_a_dataset():
    """Every action of an episode is given to train/world.py again. rad that a joint may end up elsewhere, for each way to drive it."""
    if not python("MUJOCO"):
        return
    air = around(medium="vacuum", floor=False)
    for name, joint, drive, most in (("a plan", {"torque_nm": .3}, [[0, 0], [.8, -30]], .002), ("a formula", {"torque_nm": .3}, {"follow": "20 * sin(360 * t)"}, .01), ("a speed", {"torque_nm": .3}, {"speed": "100 * t"}, .004),
                                     ("a torque", {}, {"torque": "0.0013 + 0.0005 * sin(720 * t)"}, .1)):
        d = design(*arm(friction=.001, **joint), air)
        with tempfile.TemporaryDirectory() as t:
            d.root = Path(t)
            kept(d, t, .8, release=False, drive={"lift": drive})
            r = episodes.save(t, d, "x", fps=50, world=True)
            got = ask("MUJOCO", """sys.path.insert(0, job["world"] + "/train")
from learn import read
from world import World
w = World(); e = read(job["folder"])[0]; w.reset(values={})
for a in e["action"][:-1]: w.step(a)
out = [[x["lift.pos"] for x in w.rows], e["observation.state"][:, 0].tolist()]""", world=r["world"], folder=r["folder"])
        off = np.abs(np.subtract(*got)).max()
        print(f"     {name}: at most {off:.4f} rad apart, of {np.ptp(got[1]):.2f}")
        assert off < most and np.ptp(got[1]) > .3, (name, off, np.ptp(got[1]))


@needs_mujoco
def test_a_policy_that_learned_from_tries_drives_the_held_out_ones():
    if not python("MUJOCO"):
        return
    d = design(*arm(friction=.001), around(medium="vacuum", floor=False))
    d.data["assembly"]["joints"]["lift"]["torque_nm"] = .022       # a stronger motor does exactly the same in every try
    with tempfile.TemporaryDirectory() as t:
        d.root = Path(t)
        trials.run(t, d, {"seconds": .6, "drive": {"lift": [[0, 0], [.4, -30]]}}, 5, ["end('lift') < 0"])
        r = episodes.save(t, d, "x", tries=5, fps=20, held_out=2, world=True)
        got = ask("MUJOCO", """sys.path.insert(0, job["world"] + "/train")
from learn import learn, read
from tryout import compare
out = compare(learn(read(job["folder"]), steps=1500), job["folder"], lambda rows: abs(rows[-1]["lift.pos"] + .5236) < .06)""", world=r["world"], folder=r["folder"])
    drove = {k: (x["worked"], x["of"]) for k, x in got["drove"].items()}
    assert drove == {"policy": (2, 2), "by_heart": (2, 2), "copies": (0, 2)} and got["episodes_learned_from"] == 3, got


def test_volts_and_pulses_are_actions():
    d = servo()
    with tempfile.TemporaryDirectory() as t:
        kept(d, t, .8, release=False)
        e = episodes.episode(runs.reader(t), 30)
        assert e["units"] == {"lift.target": "rad"}
        near(math.degrees(e["rows"]["action"][1][-1, 0]), 45, .01)
    d, _ = furnished()
    with tempfile.TemporaryDirectory() as t:
        kept(d, t, .5)
        e = episodes.episode(runs.reader(t), 30)
        assert e["units"] == {"l.volts": "V", "r.volts": "V"} and 5 < e["rows"]["action"][1][-3, 0] < 6.6, e["rows"]["action"][1][:, 0]
        kept(stand((2100, 1000)), t, .2)
        refused("nothing drives a joint", episodes.episode, runs.reader(t), 30)


def formula(t, target, seconds=.6, **k):
    """An arm that a formula moves, in frames of 1/20 s."""
    d = design(*arm(torque_nm=.3), around(medium="vacuum", floor=False), **k)
    _, n = kept(d, t, seconds, release=False, drive={"lift": target if isinstance(target, dict) else {"follow": target}})
    return episodes.episode(runs.reader(t, n), 20)


def test_what_is_seen_does_not_depend_on_what_comes_later():
    """Two movements that are told the same until 0.3 s look the same until then, whatever they are told after it."""
    same = "20 * sin(360 * t)"
    with tempfile.TemporaryDirectory() as t:
        a, b = (formula(t, f"{same} + ({x}) * (t >= 0.3) * (t - 0.3)")["rows"] for x in ("400", "-400"))
        seen, other = a["observation.state"][1], b["observation.state"][1]
        assert np.array_equal(seen[:7], other[:7]) and not np.allclose(seen[8:], other[8:], atol=.01)
        assert np.array_equal(a["action"][1][:5], b["action"][1][:5]) and not np.allclose(a["action"][1][6:], b["action"][1][6:], atol=.01)
        whole, half = formula(t, same, .6)["rows"]["observation.state"][1], formula(t, same, .3)["rows"]["observation.state"][1]
        assert np.allclose(whole[:7], half, atol=1e-5), "where a run ends is later too"


def test_places_are_worked_out_from_the_past_only():
    at, times = np.arange(11) / 10, np.arange(5) * .23
    p = np.column_stack([at * 2, np.zeros(11), np.where(at > .65, 9.0, 0)])
    R = np.array([motion._turn(np.array([0, 0, math.sin(a / 2), math.cos(a / 2)])) for a in at * .5])
    got = episodes._placed(R, p, at, times)
    assert np.allclose(got[1:, 0], times[1:] * 2) and np.allclose(got[1:, 6], np.sin(times[1:] * .25), atol=1e-9) and got[2, 2] == 0, "it goes on as it went"
    for k, now in enumerate(times):
        cut = int(np.searchsorted(at, now + 1e-9, "right"))
        assert np.allclose(episodes._placed(R[:cut], p[:cut], at[:cut], times[:k + 1])[-1], got[k]), now


def test_a_formula_is_told_apart_from_what_the_joint_did():
    with tempfile.TemporaryDirectory() as t:
        e = formula(t, "20 * sin(360 * t)")
        (names, state), (told, action) = e["rows"]["observation.state"], e["rows"]["action"]
        frames = np.arange(len(state)) / 20
        want = np.radians(20 * np.sin(2 * np.pi * np.minimum(frames + .05, .6)))
        assert told == ["lift.target"] and e["units"] == {"lift.target": "rad"} and np.abs(action[:, 0] - want).max() < np.radians(20) * 2 * np.pi * .006, "the formula is worked out every 5 ms"
        assert np.abs(action[:, 0] - state[:, names.index("lift.pos")]).max() > .05
        still = design(*arm(torque_nm=1e-6), around(medium="vacuum", floor=False))
        _, n = kept(still, t, .4, release=False, drive={"lift": {"follow": "20 * sin(360 * t)"}})
        weak = episodes.episode(runs.reader(t, n), 20)["rows"]["action"][1]
        assert np.allclose(weak[:7], action[:7], atol=1e-5), "a motor too weak to follow was told the same"


def test_speeds_and_torques_of_a_formula_are_averages_until_the_next_frame():
    with tempfile.TemporaryDirectory() as t:
        e = formula(t, {"speed": "100 * t"}, .4)
        names, y = e["rows"]["action"]
        assert names == ["lift.speed"] and e["units"] == {"lift.speed": "rad/s"} and np.abs(y[:-1, 0] - np.radians(100 * (np.arange(len(y) - 1) / 20 + .025))).max() < np.radians(100 * .006), y[:, 0]
        e = formula(t, {"torque": "0.01 * (t >= 0.125)"}, .4)
        names, y = e["rows"]["action"]
        assert names == ["lift.torque"] and e["units"] == {"lift.torque": "N m"} and y[1, 0] == 0 and abs(y[2, 0] - .005) < .0011 and np.allclose(y[3:, 0], .01), y[:, 0]


def test_a_run_without_speeds_is_simulated_again_for_a_dataset():
    d = design(*arm(friction=.001), around(medium="vacuum", floor=False))
    with tempfile.TemporaryDirectory() as t:
        d.root = Path(t)
        _, n = kept(d, t, .3, release=False, drive={"lift": [[0, 0], [.3, 20]]})
        old, read = runs.reader(t, n), runs.reader
        del old.more["speeds"]
        refused("Simulate it again", episodes.episode, old, 20)
        runs.reader = lambda root, k=0: old if k in (0, n) else read(root, k)
        try:
            r = episodes.save(t, d, "again", [n], fps=20)
        finally:
            runs.reader = read
        assert r["episodes"] == 1 and json.loads((Path(r["folder"]) / "meta" / "atlas.json").read_text(encoding="utf-8"))["episodes"][0]["run"] == n + 1


def test_frames_without_pulses_are_counted_and_no_commands():
    with tempfile.TemporaryDirectory() as t:
        d = servo()
        d.root = Path(t)
        _, n = kept(d, t, .8, release=False)
        read = runs.reader(t, n)
        first = next(at for at, goal in read.more["sent"]["M1"] if goal is not None)
        silent = int(np.sum(np.arange(17) / 20 < first - 1e-9))
        assert episodes.episode(read, 20)["unled"] == ({"lift": silent} if silent else {})
        read.more["sent"]["M1"] = [x for x in read.more["sent"]["M1"] if x[0] < .6] + [[.6, None]]
        e = episodes.episode(read, 20)
        assert e["unled"] == {"lift": silent + 5}, (e["unled"], silent)


def test_a_job_says_how_far_it_is():
    """Started as a program, the way that Atlas does."""
    import runpy
    from atlas import jobs
    from atlas.agent import server
    with tempfile.TemporaryDirectory() as t:
        file, seen = jobs._folder(t) / "00001.json", []
        file.parent.mkdir(parents=True)
        file.write_text(json.dumps({"id": 1, "tool": "slow_thing", "args": {}, "state": "working", "begun": 0}))
        jobs.doing("nobody waits for this")

        def slow_thing():
            jobs.doing("In MuJoCo, 12% done")
            seen.append(jobs.line(jobs.every(t)[0]))
            seen.append(open(file.with_suffix(".doing")))       # a form that reads it just as the job ends
            return "done"
        was, argv = (server.design, server.IN_JOB), sys.argv
        server.slow_thing, server.design, sys.argv = slow_thing, lambda: design(part("block", {"type": "box", "size": [40, 40, 40]}), put("block", ground=True)), ["jobs", t, "1"]
        try:
            runpy.run_module("atlas.jobs", run_name="__main__")
        finally:
            (server.design, server.IN_JOB), sys.argv = was, argv
            del server.slow_thing
            seen[1].close()
            jobs._told.update(file=None, at=0.0)
        after = jobs.every(t)[0]
        assert "(In MuJoCo, 12% done)" in seen[0] and after["state"] == "done" and "doing" not in after, (seen, after)


@needs_mujoco
def test_a_motor_that_lifts_a_load_pulls_with_all_it_has_in_mujoco_too():
    """An arm that needs 4/5 of its motor's torque keeps up with its plan in both, and one that needs 1.2 times as much sinks in both."""
    if not python("MUJOCO"):
        return
    needs = .0031 * G * .05        # 3.1 g of PLA, 50 mm out
    for share, goes in ((1.25, 30), (.83, None)):
        r = checked(design(*arm(torque_nm=needs * share), around(medium="vacuum", floor=False)), 1.0, release=False, drive={"lift": [[0, 0], [1, -30]]})
        g = gap(r, "lift")
        assert g["end"] < 1 and (abs(g["net_there"] + 30) < .5 if goes else g["net_there"] > 5), (share, g)


@needs_mujoco
def test_two_motors_on_one_hinge_pull_together_in_mujoco_too():
    """As between two tiles that each hook into the other: one joint closes a loop, and neither motor can lift it alone. It comes back down, so only the way there tells."""
    if not python("MUJOCO"):
        return
    half = dict(torque_nm=.0031 * G * .05 * .7)
    d = design(*arm(**half), around(medium="vacuum", floor=False))
    j = d.data["assembly"]["joints"]
    j["other"] = dict(j["lift"])
    there = {"drive": {"lift": [[0, 0], [1, -30], [2, 0]], "other": [[0, 0], [1, -30], [2, 0]]}}
    r = checked(type(d).from_data(d.data), 1.0, release=False, drive={k: v[:2] for k, v in there["drive"].items()})
    assert abs(gap(r, "lift")["net_there"] + 30) < .5 and abs(gap(r, "other")["net_there"] + 30) < .5 and gap(r, "lift")["end"] < .5, r["gaps"]
    assert not any("On the way" in x for x in second.words(r))


def test_what_stands_loose_on_the_design_is_in_mujoco_too():
    """A block pushed along a plate that is held still, and nothing joins them. It goes as far as the grip between those two lets it, which isn't the grip of either on the floor."""
    block = part("block", {"type": "box", "size": [40, 40, 40]}, material="steel")
    plate = part("plate", {"type": "box", "size": [900, 200, 20]}, material="nylon")
    d = make(plate, block, put("plate", ground=True), put("block", at=[-300, 0, 20]), around(medium="vacuum", floor_material="rubber"))
    near_grip, floor = surroundings(d.data).grip("steel", "nylon"), surroundings(d.data).grip("steel", "rubber")
    assert abs(floor - near_grip) > .1
    with tempfile.TemporaryDirectory() as t:
        r, own = exported(d, t, apart=True)
        assert {k.name for k in (r.links[0], *r.beside)} == {"plate", "block"} and r.still == {"plate"}
        assert not (own / "urdf").exists() and (own / "mjcf" / f"{r.name}.xml").read_text().count("<freejoint") == 1
        refused("nothing joins these 2 things", exported, d, t)
    if not python("MUJOCO"):
        return
    kg, push, slows = .04 ** 3 * 7850, 5.0, near_grip * G
    a = push / kg - slows
    want = (a * .2 ** 2 / 2 + (a * .2) ** 2 / (2 * slows)) * 1000
    r = checked(d, 1.0, release=False, push=[{"on": "block", "force": [push, 0, 0], "from": 0, "to": .2}])
    g = gap(r, "block")
    near(g["net_there"], want, .03)
    assert g["end"] < .03 * g["went"] and not any("isn't joined" in n for n in r["notes"]), (want, g)


def test_a_gap_that_closes_again_is_said():
    row = lambda name, end, most: {"name": name, "unit": "mm", "went": 40.0, "net": 0.0, "net_there": 0.0, "end": end, "most": most, "at": 4.5}
    r = {"version": "4", "run": 1, "called": "a run", "warnings": [], "notes": [], "gaps": [row("tip", .1, 24), row("wrist", .1, 20), row("base", .2, .3)], "tries": {"hard": [row("tip", .1, 5)], "steps": [row("tip", .1, 24)]}}
    said = "\n".join(second.words(r))
    assert "further apart: tip by 24 mm, 4.5 s in, and 1 more" in said and "harder contacts, which sink in less: 5 mm apart at most instead of 24 mm" in said and "half as long" not in said, said
