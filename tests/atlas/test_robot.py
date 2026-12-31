"""Robots written for simulators, read back by a reader of our own and compared with the design. Where a Python with MuJoCo is named in ATLAS_MUJOCO_PYTHON, MuJoCo itself loads them too."""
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

from test_motion import around, box, make, near, part, put
from test_solve import sym, wire

from atlas import robot
from atlas.doc import COMMANDS, CommandError
from atlas.elec.circuit import Circuit
from atlas.mech.model import Model, _mat
from atlas.mech.motion import mass_properties, solid_of
from atlas.mech.wired import motor

VOID = around(place="space", medium="vacuum", floor=False)


def needs_mujoco(fn):
    fn.skip = not os.environ.get("ATLAS_MUJOCO_PYTHON")
    return fn


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
        return
    raise AssertionError(f"not refused: {words}")


# ---- designs

def link(name, x, y, z, **k):
    """A block that is joined at its left end and carries the next one at its right, off the middle and at odd angles."""
    return part(name, {"type": "box", "size": [x, y, z], "at": [x / 2, 1, -2]}, {"type": "connector", "name": "in", "origin": [3, 2, z / 3], "z": [.2, -.3, 1], "x": [1, .4, 0]},
                {"type": "connector", "name": "out", "origin": [x - 4, -1, 2], "z": [-.5, .7, .4], "x": [0, 1, 1]}, **k)


def joint(id, a, b, type, **k):
    return {"do": "add_joint", "id": id, "a": a, "b": b, "type": type, **k}


def chain(ground=True, start=0.0):
    """Every kind of joint, some written from the far part to the near one, and a lump held on by a rigid joint."""
    return make(link("base", 60, 50, 20), link("one", 50, 14, 10, material="PLA"), link("two", 40, 12, 9, material="brass"), link("three", 30, 10, 8), link("four", 35, 9, 9, material="nylon"), link("five", 25, 12, 6), link("six", 20, 8, 8),
                link("lump", 15, 15, 5, material="steel"), put("base", ground=ground, at=[10, -20, 30], rot=[10, 20, 30]), *(put(k) for k in ("one", "two", "three", "four", "five", "six", "lump")),
                joint("turn", "base.out", "one.in", "revolute", limits=[-40, 100], angle=15, offset=1.5, value=start, friction=.01, torque_nm=.4),
                joint("slide", "two.in", "one.out", "slider", limits=[-5, 20], value=start / 10, force_n=12, flush=True),
                joint("both", "two.out", "three.in", "cylindrical", limits=[-3, 9], value=start / 20), joint("spin", "four.in", "three.out", "revolute", value=start),
                joint("table", "four.out", "five.in", "planar", value=start), joint("socket", "five.out", "six.in", "ball"), joint("glue", "two.out", "lump.in", "rigid", offset=9))


def geared():
    return make({"do": "add_gears", "a": "pinion", "b": "wheel", "module": 1, "teeth": [16, 48], "width": 6, "bores": [5, 8]},
                part("plate", {"type": "box", "size": [80, 30, 4]}, {"type": "connector", "name": "p", "origin": [-20, 0, 6], "z": [0, 0, 1]}, {"type": "connector", "name": "w", "origin": [12, 0, 6], "z": [0, 0, -1]}),
                put("plate", ground=True), put("pinion"), put("wheel"),
                joint("fast", "plate.p", "pinion.teeth.bottom", "revolute"), joint("slow", "wheel.teeth.bottom", "plate.w", "revolute", flush=True), {"do": "gear_joints", "a": "fast", "b": "slow"})


def four_bar(**closing):
    """A frame of 100 mm, a crank of 30, a rod of 90 and a rocker of 60, all in one plane, posed where they meet with the crank straight up."""
    bar = lambda name, long, z: part(name, {"type": "box", "size": [long + 8, 8, 4], "at": [long / 2, 0, 0]}, {"type": "connector", "name": "a", "origin": [0, 0, z], "z": [0, 0, 1], "x": [1, 0, 0]},
                                     {"type": "connector", "name": "b", "origin": [long, 0, z], "z": [0, 0, 1], "x": [1, 0, 0]})
    top, right = np.array([0, 30.0]), np.array([100.0, 0])
    d = np.linalg.norm(right - top)
    along = (90 ** 2 - 60 ** 2 + d * d) / (2 * d)
    u = (right - top) / d
    p = top + along * u + math.sqrt(90 ** 2 - along ** 2) * np.array([-u[1], u[0]])
    rod, rocker = math.degrees(math.atan2(*(p - top)[::-1])), math.degrees(math.atan2(*(p - right)[::-1]))
    return make(bar("frame", 100, 10), bar("crank", 30, 0), bar("rod", 90, 6), bar("rocker", 60, 0), put("frame", ground=True), put("crank"), put("rod"), put("rocker"),
                joint("drive", "frame.a", "crank.a", "revolute", flush=True, value=90, torque_nm=1), joint("knee", "crank.b", "rod.a", "revolute", flush=True, value=rod - 90),
                joint("rock", "frame.b", "rocker.a", "revolute", flush=True, value=rocker), joint("close", "rod.b", "rocker.b", "revolute", flush=True, value=rocker - rod, **closing), VOID)


def rover():
    """A free body with a motor on a wheel, a servo on a mast with a distance sensor, a motion sensor and a bumper."""
    d = make(part("body", {"type": "box", "size": [80, 50, 20]}, {"type": "connector", "name": "axle", "origin": [20, 25, 5], "z": [0, 1, 0], "x": [1, 0, 0]}, {"type": "connector", "name": "top", "origin": [0, 0, 20], "z": [0, 0, 1]}, material="PLA"),
             part("wheel", {"type": "cylinder", "d": 40, "h": 8, "axis": "Y"}, {"type": "connector", "name": "hub", "origin": [0, 0, 0], "z": [0, -1, 0], "x": [1, 0, 0]}, material="rubber"),
             part("mast", {"type": "box", "size": [10, 10, 40]}, {"type": "connector", "name": "foot", "origin": [0, 0, 0], "z": [0, 0, -1], "x": [1, 0, 0]}),
             put("body", at=[0, 0, 100]), put("wheel"), put("mast"), joint("roll", "body.axle", "wheel.hub", "revolute", offset=1, friction=.002), joint("look", "body.top", "mast.foot", "revolute", limits=[-80, 80], offset=.2),
             sym("SUPPLY", "PS1", volts=12.0), sym("MOTOR", "M1"), sym("SERVO", "S1"), sym("MPU6050", "U2"), sym("SONAR", "U3"), sym("SWITCH", "SW1"), sym("ENCODER", "E1"), wire("PS1.+", "M1.+"), wire("PS1.-", "M1.-"), around(floor_material="steel"))
    for c, a in (("wire_joint", ("roll", "M1", {"rpm": 200, "stall_nm": .5, "reverse": True})), ("wire_joint", ("look", "S1", {"at_1ms": -90, "at_2ms": 90, "s_per_60": .12, "stall_nm": .2})), ("wire_joint", ("roll", "E1", {"per_turn": 360})),
                 ("mount_sensor", ("U2", "body", [5, 6, 20], [0, 0, 1], [1, 0, 0])), ("mount_sensor", ("U3", "mast", [5, 0, 35], [1, 0, 0])), ("mount_sensor", ("SW1", "body"))):
        COMMANDS[c](d, *a)
    return d


# ---- a reader of our own: only what the formats' documents say, and nothing from robot.py

def nums(e, key=None, usual="0 0 0"):
    text = (e.get(key) if key else e.text) if e is not None else None
    return np.array([float(x) for x in (text or usual).split()])


def turned(rpy):
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def placed(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def about(axis, angle, at=(0, 0, 0)):
    from scipy.spatial.transform import Rotation
    R, at = Rotation.from_rotvec(np.array(axis) / np.linalg.norm(axis) * angle).as_matrix(), np.array(at, float)
    return placed(R, at - R @ at)


def tensor(ixx, ixy, ixz, iyy, iyz, izz):
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])


class Read:
    """A file's links with their mass, and where everything is with the joints at some values."""

    def __init__(self):
        self.mass, self.joints, self.shapes, self.hits, self.start = {}, {}, {}, {}, {}

    def at(self, q):
        q = {**{k: j["ref"] for k, j in self.joints.items()}, **q}
        for k, j in self.joints.items():
            if j.get("mimic"):
                lead, m, off = j["mimic"]
                q[k] = m * q.get(lead, 0) + off
        out = dict(self.start)
        for _ in range(len(self.joints) + len(self.start) + 1):
            for k, j in self.joints.items():
                if j["parent"] in out and j["child"] not in out:
                    v = q.get(k, 0) - j["ref"]
                    move = np.eye(4) if j["type"] in ("fixed", "ball") else placed(np.eye(3), j["axis"] / np.linalg.norm(j["axis"]) * v) if j["type"] == "prismatic" else about(j["axis"], v)
                    out[j["child"]] = out[j["parent"]] @ j["origin"] @ move
        return out

    def parts(self, q):
        links = self.at(q)
        return {c: links[k] @ T for c, (k, T) in self.shapes.items()}

    def whole(self, q):
        """Mass, centre and inertia of everything together."""
        links = self.at(q)
        rows = [(m, (links[k] @ [*c, 1])[:3], links[k][:3, :3] @ I @ links[k][:3, :3].T) for k, (m, c, I) in self.mass.items()]
        return together(rows)


def together(rows):
    m = sum(r[0] for r in rows)
    c = sum(r[0] * r[1] for r in rows) / m
    return m, c, sum(r[2] + r[0] * ((r[1] - c) @ (r[1] - c) * np.eye(3) - np.outer(r[1] - c, r[1] - c)) for r in rows)


def read_urdf(text):
    out, top = Read(), ET.fromstring(text)
    assert top.tag == "robot" and top.get("name")
    names = [e.get("name") for e in top.findall("link")]
    assert len(set(names)) == len(names)
    pose = lambda e: placed(turned(nums(e, "rpy")), nums(e, "xyz")) if e is not None else np.eye(4)
    for e in top.findall("link"):
        box = e.find("inertial")
        if box is not None:
            T, i = pose(box.find("origin")), box.find("inertia")
            I = tensor(*(float(i.get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")))
            out.mass[e.get("name")] = float(box.find("mass").get("value")), T[:3, 3], T[:3, :3] @ I @ T[:3, :3].T
        for v in e.findall("visual"):
            out.shapes[v.get("name")] = e.get("name"), pose(v.find("origin"))
        out.hits[e.get("name")] = [(v.find("geometry/mesh").get("filename"), pose(v.find("origin"))) for v in e.findall("collision")]
    children = [e.find("child").get("link") for e in top.findall("joint")]
    roots = [n for n in names if n not in children]
    assert len(set(children)) == len(children) and len(roots) == 1, "URDF is a tree with one root"
    for e in top.findall("joint"):
        kind, lim = e.get("type"), e.find("limit")
        assert kind in ("revolute", "continuous", "prismatic", "fixed") and {e.find("parent").get("link"), e.find("child").get("link")} <= set(names)
        if kind in ("revolute", "prismatic"):
            assert float(lim.get("lower")) <= float(lim.get("upper"))
        if lim is not None:
            assert float(lim.get("effort")) >= 0 and float(lim.get("velocity")) > 0
        m = e.find("mimic")
        out.joints[e.get("name")] = {"type": {"continuous": "revolute"}.get(kind, kind), "parent": e.find("parent").get("link"), "child": e.find("child").get("link"), "origin": pose(e.find("origin")), "ref": 0.0,
                                     "axis": nums(e.find("axis"), "xyz", "1 0 0"), "limits": (float(lim.get("lower")), float(lim.get("upper"))) if kind in ("revolute", "prismatic") else None, "e": e,
                                     "mimic": (m.get("joint"), float(m.get("multiplier")), float(m.get("offset"))) if m is not None else None}
    out.start = {roots[0]: np.eye(4)}
    return out


SDF_LINK = {"pose", "inertial", "collision", "visual", "sensor"}


def read_sdf(text):
    out, top = Read(), ET.fromstring(text)
    assert top.tag == "sdf" and top.get("version") == "1.12"
    world = top.find("world")
    model = next(m for m in world.findall("model") if m.get("name") != "floor")
    pose = lambda e: placed(turned(nums(e, None, "0 0 0 0 0 0")[3:]), nums(e, None, "0 0 0 0 0 0")[:3])
    here = pose(model.find("pose"))
    everyone = [e.get("name") for e in model if e.tag in ("link", "joint")]
    assert len(set(everyone)) == len(everyone), "links and joints share one set of names in SDF"
    for e in model.findall("link"):
        name = e.get("name")
        assert {x.tag for x in e} <= SDF_LINK
        out.start[name] = here @ pose(e.find("pose"))
        box = e.find("inertial")
        T, i = pose(box.find("pose")), box.find("inertia")
        out.mass[name] = float(box.find("mass").text), T[:3, 3], T[:3, :3] @ tensor(*(float(i.find(k).text) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))) @ T[:3, :3].T
        hits = [h.get("name") for h in e.findall("collision")]
        assert len(set(hits)) == len(hits)
        for v in e.findall("visual"):
            out.shapes[v.get("name")] = name, pose(v.find("pose"))
        for s in e.findall("sensor"):
            assert s.get("type") in ("imu", "gpu_lidar", "contact") and all(c.text in hits for c in s.iter("collision"))
    links, fixed = dict(out.start), {}
    for e in model.findall("joint"):
        kind, child, parent = e.get("type"), e.find("child").text, e.find("parent").text
        assert kind in ("revolute", "continuous", "prismatic", "ball", "fixed") and child in links and (parent in links or parent == "world")
        J = links[child] @ pose(e.find("pose"))
        ax = e.find("axis")
        lim = ax.find("limit") if ax is not None else None
        # As a tree again: the joint's frame seen from the parent, which is where the child is when the joint is at 0.
        out.joints[e.get("name")] = {"type": "revolute" if kind == "continuous" else kind, "parent": parent, "child": child, "ref": 0.0, "at": J, "e": e, "axis": J[:3, :3] @ nums(ax.find("xyz")) if ax is not None else None,
                                     "limits": (float(lim.find("lower").text), float(lim.find("upper").text)) if lim is not None else None}
    out.rest = links

    def at(q):
        placed_, todo = {}, dict(out.joints)
        root = next(k for k in links if all(j["child"] != k or j["parent"] == "world" for j in todo.values()))
        placed_[root] = np.eye(4)            # how far each link has moved from where it is drawn
        for _ in links:
            for k, j in todo.items():
                if j["parent"] in placed_ and j["child"] not in placed_:
                    v = q.get(k, 0)
                    move = np.eye(4) if j["type"] in ("ball", "fixed") else placed(np.eye(3), j["axis"] * v) if j["type"] == "prismatic" else about(j["axis"], v, j["at"][:3, 3])
                    placed_[j["child"]] = placed_[j["parent"]] @ move
        return {k: placed_[k] @ links[k] for k in links}
    out.at = at
    return out


def quat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_mjcf(text):
    out, top = Read(), ET.fromstring(text)
    assert top.tag == "mujoco" and top.find("compiler").get("angle") == "radian"
    pose = lambda e: placed(quat(nums(e, "quat", "1 0 0 0")), nums(e, "pos"))
    out.bodies, out.parent, out.moves = {}, {}, {}

    def walk(e, up):
        for b in e.findall("body"):
            name = b.get("name")
            out.bodies[name], out.parent[name] = pose(b), up
            out.moves[name] = [(j.get("name"), j.get("type"), nums(j, "axis", "0 0 1"), nums(j, "pos"), float(j.get("ref", 0)), j) for j in b.findall("joint")]
            i = b.find("inertial")
            xx, yy, zz, xy, xz, yz = nums(i, "fullinertia")
            out.mass[name] = float(i.get("mass")), nums(i, "pos"), tensor(xx, xy, xz, yy, yz, zz)
            for g in b.findall("geom"):
                if g.get("name"):
                    out.shapes[g.get("name")] = name, pose(g)
            walk(b, name)
    walk(top.find("worldbody"), None)

    def at(q):
        done = {}
        for name, T in out.bodies.items():          # parents come first
            T = (done[out.parent[name]] if out.parent[name] else np.eye(4)) @ T
            for j, kind, axis, pos, ref, _ in out.moves[name]:
                v = q.get(j, ref) - ref
                T = T @ (np.eye(4) if kind == "ball" else placed(np.eye(3), axis * v) if kind == "slide" else about(axis, v, pos))
            done[name] = T
        return done
    out.at, out.top = at, top
    return out


READERS = {"urdf": (robot.urdf, read_urdf), "sdf": (robot.sdf, read_sdf), "mjcf": (robot.mjcf, read_mjcf)}


def files(d, **k):
    k.setdefault("collision", "none")
    r = robot.robot(d, **k)
    shapes = robot.Meshes(r)
    return r, {name: read(write(r, shapes)) for name, (write, read) in READERS.items()}


def atlas_whole(m, places, ids=None):
    """All parts together, worked out from their triangles, without the links."""
    rows = []
    for c in ids or m.components:
        comp, T = m.components[c], places[c]
        s = solid_of(comp)
        kg = s.volume * robot.material(comp.material)[0] * 1000
        rows.append((kg, T[:3, :3] @ s.centre + T[:3, 3], T[:3, :3] @ s.inertia @ T[:3, :3].T * kg / s.volume))
    return together(rows)


def metres(loc, up=0.0):
    M = _mat(loc)
    return placed(M[:, :3], M[:, 3] / 1000 + [0, 0, up])


def same_places(got, want, tol=1e-8):
    assert set(got) == set(want), set(got) ^ set(want)
    for c in want:
        assert np.abs(got[c] - want[c]).max() < tol, (c, np.abs(got[c] - want[c]).max())


def valid(mass):
    for k, (m, _, I) in mass.items():
        a, b, c = np.sort(np.linalg.eigvalsh(I))
        assert m > 0 and a > 0 and a + b >= c * (1 - 1e-9), (k, m, a, b, c)


# ---- where things are, and what they weigh

def test_every_format_puts_the_parts_where_atlas_does():
    for ground in (True, False):
        d = chain(ground)
        r, got = files(d, base="base")
        m = r.model
        assert not any("apart" in n for n in r.notes), r.notes
        for turn, slide, both, spin, table in ((0, 0, 0, 0, 0), (35, 12, 4, -70, 20), (-40, -5, 9, 200, -130), (100, 20, -3, 5, 91)):
            want = {k: metres(v, r.lift) for k, v in m.posed({"turn": turn, "slide": slide, "both": both, "spin": spin, "table": table}).items()}
            q = {"turn": math.radians(turn), "slide": slide / 1000, "both": both / 1000, "spin": math.radians(spin), "table": math.radians(table)}
            for name, f in got.items():
                if name == "urdf" and not ground:       # a free base is wherever the simulator puts it
                    here = f.parts(q)
                    f.start = {k: want["base"] @ np.linalg.inv(here["base"]) @ T for k, T in f.start.items()}
                same_places(f.parts(q), want)
                f.start = {"base_link": np.eye(4)} if name == "urdf" and not ground else f.start
            if ground:
                for name, f in got.items():
                    (a, b, c), (x, y, z) = f.whole(q), atlas_whole(m, want)
                    assert abs(a - x) < 1e-9 * x and np.abs(b - y).max() < 1e-6 and np.abs(c - z).max() < 2e-4 * np.abs(z).max(), (name, a, x, b - y, np.abs(c - z).max() / np.abs(z).max())


def test_a_design_posed_away_from_zero_reads_the_same():
    d = chain(True, 30)
    r, got = files(d)
    m = Model.of(d)
    q = {"turn": math.radians(30), "slide": .003, "both": .0015, "spin": math.radians(30), "table": math.radians(30)}
    for name, f in got.items():
        same_places(f.parts(q), {k: metres(c.loc, r.lift) for k, c in m.components.items()})
    same_places(got["mjcf"].parts({}), {k: metres(c.loc, r.lift) for k, c in m.components.items()})
    near(got["mjcf"].moves["one"][0][4], math.radians(30), 1e-9)


def test_the_parts_weigh_what_they_weigh():
    """A steel cube on a plate through a screw: by hand, and against mass_properties of all their triangles in one go."""
    d = make(box("plate", 60, 40, 5), box("cube", 20, 20, 20, material="aluminium 6061"), put("plate", ground=True), put("cube", at=[10, 5, 5]))
    d.data["assembly"]["components"]["cube"]["ground"] = True
    r, got = files(d)
    assert len(r.links) == 1
    want = .06 * .04 * .005 * 7850, .02 ** 3 * 2700
    kg = sum(want)
    middle = (want[0] * np.array([0, 0, .0025]) + want[1] * np.array([.01, .005, .015])) / kg
    slab = lambda m, x, y, z, at: m / 12 * np.diag([y * y + z * z, x * x + z * z, x * x + y * y]) + m * ((at - middle) @ (at - middle) * np.eye(3) - np.outer(at - middle, at - middle))
    I = slab(want[0], .06, .04, .005, np.array([0, 0, .0025])) + slab(want[1], .02, .02, .02, np.array([.01, .005, .015]))
    for f in got.values():
        m, c, J = f.whole({})
        near(m, kg, 1e-9)
        assert np.abs(c - middle).max() < 1e-9 and np.abs(J - I).max() < 1e-7 * I.max()


def test_inertias_are_ones_a_body_can_have():
    for d in (chain(), four_bar(), rover(), geared()):
        for f in files(d)[1].values():
            valid(f.mass)
    assert robot.sound(1, np.diag([1, 1, 2.5])) and robot.sound(1, np.diag([1, 1, -1])) and robot.sound(0, np.eye(3)) and not robot.sound(1, np.eye(3))


def test_limits_motors_and_friction_are_in_the_units_of_the_formats():
    r, got = files(chain())
    u, s, m = got["urdf"], got["sdf"], got["mjcf"]
    for f in (u, s):
        near(f.joints["turn"]["limits"][0], -math.radians(40), 1e-9)
        near(f.joints["slide"]["limits"][1], .02, 1e-9)
    assert u.joints["turn"]["e"].find("limit").get("effort") == "0.4" and u.joints["slide"]["e"].find("limit").get("effort") == "12" and u.joints["turn"]["e"].find("dynamics").get("friction") == "0.01"
    assert u.joints["spin"]["e"].get("type") == "continuous" and s.joints["turn"]["e"].find("axis/limit/effort").text == "0.4"
    j = m.moves["one"][0][5]
    near(nums(j, "range")[1], math.radians(100), 1e-9)
    assert j.get("frictionloss") == "0.01" and m.top.find("actuator/position[@name='turn']").get("forcerange") == "-0.4 0.4"


def test_gears_tie_their_joints():
    """16 teeth on 48: a third of the turns, the other way. The wheel's joint is written from the wheel, and faces down, so its own sign has to be found out."""
    d = geared()
    r, got = files(d)
    m = Model.of(d)
    for name, f in got.items():
        if name == "urdf":
            same_places(f.parts({"fast": math.radians(30)}), {k: metres(v, r.lift) for k, v in m.posed({"fast": 30}).items()})
            turns = lambda c: (lambda R: math.degrees(math.atan2(R[1, 0], R[0, 0])))(f.parts({"fast": math.radians(30)})[c][:3, :3] @ f.parts({"fast": 0})[c][:3, :3].T)
            near(turns("wheel") / turns("pinion"), -1 / 3, 1e-9)
    k = got["urdf"].joints["slow"]["mimic"][1]
    near(float(got["sdf"].joints["slow"]["e"].find("axis/mimic/multiplier").text), k, 1e-9)
    held = got["mjcf"].top.find("tendon/fixed[@name='slow_follows']")        # it follows within the play between the teeth
    near(-float(held.find("joint[@joint='fast']").get("coef")), k, 1e-9)
    near(np.diff(nums(held, "range"))[0], math.radians(m.meshes["slow"].loose / abs(m.meshes["slow"].pace)), 1e-6)
    near(k, m.meshes["slow"].ratio, 1e-9)
    assert any("play in what turns slow is in the MuJoCo file only" in n for n in r.notes)
    assert not files(chain())[0].axes[0].follows


def test_what_gears_turn_has_no_motor_of_its_own():
    """The wheel has a torque too, but follows the pinion: a mimic tag, and only something to read in ros2_control. A rack's multiplier is in m for each rad."""
    d = geared()
    for k in ("fast", "slow"):
        d.data["assembly"]["joints"][k]["torque_nm"] = .05
    d.data["assembly"]["joints"]["fast"]["value"] = 12
    r = robot.robot(d, collision="none")
    x = ET.fromstring(robot.urdf(r, robot.Meshes(r), ros=True))
    control = {j.get("name"): j for j in x.findall("ros2_control/joint")}
    assert control["fast"].find("command_interface") is not None and control["slow"].find("command_interface") is None and len(control["slow"].findall("state_interface")) == 2
    e = x.find("joint[@name='slow']/mimic")
    assert e.get("joint") == "fast" and x.find("joint[@name='fast']/mimic") is None
    q = {a.name: a.rest for a in r.axes}
    assert abs(q["slow"] - float(e.get("multiplier")) * q["fast"] - float(e.get("offset"))) < 1e-9 and abs(q["fast"] - math.radians(12)) < 1e-9
    assert "slow" not in robot._controllers(r)[0] and any("slow has a torque of its own" in n for n in r.notes)
    top = ET.fromstring(robot.mjcf(r, robot.Meshes(r)))
    assert [a.get("joint") for a in top.find("actuator")] == ["fast"] and top.find("tendon/fixed").get("name") == "slow_follows"
    d.data["assembly"]["joints"]["fast"].pop("torque_nm")       # only the wheel has a motor now, so it leads
    r = robot.robot(d, collision="none")
    assert [a.name for a in r.axes if a.follows] == ["fast"] and any("slow leads" in n for n in r.notes)
    r = robot.robot(d, collision="none", geared={"fast": ["slow", -5]})       # what was asked for counts more than the teeth
    near(next(a for a in r.axes if a.follows).follows[1], -5, 1e-9)
    assert ET.fromstring(robot.mjcf(r, robot.Meshes(r))).find("equality/joint").get("joint1") == "fast"      # nobody said it has play
    d.data["parts"]["wheel"]["features"][0]["module"] = 1.25
    refused("fix the gears of slow", robot.robot, d)


def test_a_ring_and_a_rack_turn_and_slide_the_right_way():
    ring = make({"do": "add_gears", "a": "small", "b": "ring", "module": 1, "teeth": [16, 48], "width": 6, "bores": [5, 60], "internal": True},
                part("plate", {"type": "box", "size": [80, 30, 4], "at": [0, 0, -10]}, {"type": "connector", "name": "p", "origin": [16, 0, 0], "z": [0, 0, 1]}, {"type": "connector", "name": "w", "origin": [0, 0, 0], "z": [0, 0, 1]}),
                put("plate", ground=True), put("small"), put("ring"), joint("fast", "plate.p", "small.teeth.bottom", "revolute"), joint("slow", "plate.w", "ring.teeth.bottom", "revolute"), {"do": "gear_joints", "a": "fast", "b": "slow"})
    a = {a.name: a for a in robot.robot(ring).axes}
    near(a["slow"].follows[1], 1 / 3, 1e-9)
    rack = make(part("bar", {"id": "teeth", "type": "gear", "kind": "rack", "module": 1, "teeth": 20, "width": 6}), part("pin", {"id": "teeth", "type": "gear", "module": 1, "teeth": 20, "width": 6}),
                part("plate", {"type": "box", "size": [80, 30, 4], "at": [0, 0, -10]}, {"type": "connector", "name": "p", "origin": [0, 10, 0], "z": [0, 0, 1]}, {"type": "connector", "name": "s", "origin": [0, 0, 3], "z": [1, 0, 0], "x": [0, 1, 0]}),
                {"do": "add_feature", "part": "bar", "feature": {"id": "end", "type": "connector", "name": "end", "origin": [0, 0, 3], "z": [1, 0, 0], "x": [0, 1, 0]}},
                put("plate", ground=True), put("bar"), put("pin"), joint("turn", "plate.p", "pin.teeth.bottom", "revolute", torque_nm=.1), joint("slide", "plate.s", "bar.end", "slider", flush=True), {"do": "gear_joints", "a": "slide", "b": "turn"})
    a = {a.name: a for a in robot.robot(rack).axes}
    # Turning by +1 rad about +Z, the lowest point of the pinion, 10 mm under its axis, goes along +X.
    assert a["slide"].follows[0].name == "turn"
    near(a["slide"].follows[1], .010, 1e-9)


def test_you_can_say_what_follows_what():
    d = chain()
    r, got = files(d, geared={"spin": ["turn", -2], "slide": ["turn", .1]})
    u = got["urdf"]
    assert u.joints["spin"]["mimic"][:2] == ("turn", -2.0)
    near(u.joints["slide"]["mimic"][1], .1e-3 / math.radians(1), 1e-9)
    refused("isn't a joint", robot.robot, d, geared={"nothing": ["turn", 1]})
    refused("ratio", robot.robot, d, geared={"spin": ["turn", 0]})


# ---- loops

def test_a_loop_is_closed_where_the_format_can():
    d = four_bar()
    r, got = files(d)
    assert [e.id for e in r.loops] == ["close"] and r.loops[0].off[0] < 1e-9, [(e.id, e.off) for e in r.loops]
    assert set(got["urdf"].joints) == {"base_joint", "drive", "knee", "rock"} and "close" in got["sdf"].joints
    m = Model.of(d)
    here = {k: metres(c.loc) for k, c in m.components.items()}
    same_places(got["sdf"].parts({}), here)
    same_places(got["mjcf"].parts({}), here)
    pin = (here["rod"] @ [.09, 0, .006, 1])[:3]
    assert np.abs(got["sdf"].joints["close"]["at"][:3, 3] - pin).max() < 1e-9 and np.abs(got["sdf"].joints["close"]["axis"] - [0, 0, 1]).max() < 1e-9
    top = got["mjcf"].top
    sites = {}
    links = got["mjcf"].at({})
    for b in top.iter("body"):
        for s in b.findall("site"):
            sites[s.get("name")] = (links[b.get("name")] @ [*nums(s, "pos"), 1])[:3]
    pairs = [(c.get("site1"), c.get("site2")) for c in top.findall("equality/connect")]
    assert len(pairs) == 2 and all(np.abs(sites[a] - sites[b]).max() < 1e-9 for a, b in pairs)
    apart = sites[pairs[1][0]] - sites[pairs[0][0]]
    assert np.abs(np.cross(apart, [0, 0, 1])).max() < 1e-9 < np.linalg.norm(apart)
    assert any("URDF can't hold that" in n and "DART" in n for n in r.notes)
    r, got = files(four_bar(limits=[-180, 170], friction=.001))
    assert r.loops[0].id != "close"           # the joint without limits closes the loop


def test_a_loop_that_does_not_meet_is_pointed_out():
    d = four_bar()
    d.data["assembly"]["joints"]["rock"]["value"] += 5
    assert any("apart" in n for n in robot.robot(d).notes)


# ---- what to take

def test_choosing_what_to_export():
    d = make(box("mat", 200, 200, 5), box("a", 20, 20, 20), box("b", 20, 20, 20), part("arm", {"type": "box", "size": [40, 5, 5]}, {"type": "connector", "name": "in", "origin": [-20, 0, 2], "z": [-1, 0, 0]}),
             put("mat", ground=True), put("a", id="a_1"), put("arm", id="arm_1"), put("a", id="a_2"), put("arm", id="arm_2"), put("b", at=[300, 0, 0]),
             *({"do": "add_feature", "part": p, "feature": {"id": f"f{n}", "type": "connector", "name": n, "origin": o, "z": z}} for p, n, o, z in (("a", "under", [0, 0, 0], [0, 0, -1]), ("a", "side", [10, 0, 10], [1, 0, 0]), ("mat", "one", [-50, 0, 5], [0, 0, 1]), ("mat", "two", [50, 0, 5], [0, 0, 1]))),
             *(j for k, spot in ((1, "one"), (2, "two")) for j in (joint(f"park_{k}", f"mat.{spot}", f"a_{k}.under", "rigid"), joint(f"bend_{k}", f"a_{k}.side", f"arm_{k}.in", "revolute", torque_nm=.1))),
             {"do": "group", "name": "Bot 2", "members": ["*_2"]})
    refused("list its parts", robot.robot, d)
    r = robot.robot(d, base="mat")
    assert r.held and {c for k in r.links for c in k.members} == {"mat", "a_1", "arm_1", "a_2", "arm_2"} and any("1 parts" in n or "left out" in n for n in r.notes)
    r = robot.robot(d, base="a_1", free=["park_1", "park_2"])
    assert not r.held and {c for k in r.links for c in k.members} == {"a_1", "arm_1"} and r.links[0].name == "a_1"
    r = robot.robot(d, what=["Bot 2"])
    assert r.name == "bot_2" and not r.held and {c for k in r.links for c in k.members} == {"a_2", "arm_2"} and any("park_2" in n for n in r.notes)
    r = robot.robot(d, what=["Bot 2"], base="arm_2", held=True)
    assert r.held and r.links[0].name == "arm_2"
    for f in files(d, what=["Bot 2"], base="arm_2", held=True)[1].values():
        q = {"bend_2": math.radians(40)}
        got, want = f.parts(q), {k: metres(v) for k, v in Model.of(d).posed({"bend_2": 40}).items()}
        rel = lambda P: np.linalg.inv(P["arm_2"]) @ P["a_2"]
        assert np.abs(rel(got) - rel(want)).max() < 1e-9
    refused("free takes rigid joints", robot.robot, d, free=["bend_1"])
    refused("isn't among", robot.robot, d, what=["Bot 2"], base="mat")
    refused("collision must be", robot.robot, d, base="mat", collision="fine")


# ---- the circuit

def test_motors_servos_and_sensors():
    d = rover()
    r, got = files(d, collision="hull")
    assert not r.held and r.links[0].name == "body"
    n = motor(Circuit(d.data), "M1", {"rpm": 200, "stall_nm": .5})
    axes = {a.name: a for a in r.axes}
    near(axes["roll"].most, .5, 1e-9)
    near(axes["roll"].fast, 200 * math.pi / 30, 1e-9)
    near(axes["look"].fast, math.radians(60) / .12, 1e-9)
    top = got["mjcf"].top
    m = top.find("actuator/general[@name='M1']")
    gain, bias, volts = -float(m.get("gainprm")), nums(m, "biasprm")[2], nums(m, "ctrlrange")[1]
    rubs = float(got["mjcf"].moves["wheel"][0][5].get("frictionloss")) - .002
    near(gain * volts - rubs, .5, 1e-6)                                     # stuck
    near((gain * volts - rubs) / -bias, 200 * math.pi / 30, 1e-6)           # with nothing to turn
    near(rubs, n["rubs"], 1e-6)
    s = top.find("actuator/position[@name='S1']")
    assert s.get("forcerange") == "-0.2 0.2" and np.abs(nums(s, "ctrlrange") - np.radians([-80, 80])).max() < 1e-9
    M, up = r.model, r.lift
    body, mast = (metres(M.components[c].loc, up) for c in ("body", "mast"))
    links = got["mjcf"].at({})
    sites = {s.get("name"): links[b.get("name")] @ placed(quat(nums(s, "quat", "1 0 0 0")), nums(s, "pos")) for b in top.iter("body") for s in b.findall("site")}
    assert np.abs(sites["U2"][:3, 3] - (body @ [.005, .006, .02, 1])[:3]).max() < 1e-9 and np.abs(sites["U2"][:3, 2] - body[:3, 2]).max() < 1e-9 and np.abs(sites["U2"][:3, 1] - body[:3, 0]).max() < 1e-9
    assert np.abs(sites["U3_0"][:3, 3] - (mast @ [.005, 0, .035, 1])[:3]).max() < 1e-9 and np.abs(sites["U3_0"][:3, 2] - mast[:3, 0]).max() < 1e-9
    assert all(abs(sites[f"U3_{k}"][:3, 2] @ mast[:3, 0] - math.cos(math.radians(7.5))) < 1e-9 for k in range(1, 7))
    assert {e.tag for e in top.find("sensor")} == {"accelerometer", "gyro", "rangefinder", "touch", "jointpos"}
    shapes = robot.Meshes(r)
    w = ET.fromstring(robot.sdf(r, shapes))
    lidar = w.find(".//sensor[@name='U3']")
    T = placed(turned(nums(lidar.find("pose"))[3:]), nums(lidar.find("pose"))[:3])
    assert np.abs((got["sdf"].at({})["mast"] @ T)[:3, 0] - mast[:3, 0]).max() < 1e-9 and lidar.find("lidar/range/max").text == "4"
    u = got["urdf"]
    assert np.abs(np.linalg.inv(u.at({})["mast"]) @ u.at({})["U3_link"] - T).max() < 1e-9
    assert w.find(".//sensor[@name='SW1']/contact/collision").text == "body_hit1"


# ---- the package

def test_the_package_hangs_together():
    d = rover()
    with tempfile.TemporaryDirectory() as home:
        r, out = robot.export(d, Path(home), name="My Röver-2")
        own = Path(home) / r.name
        assert re.fullmatch(r"[a-z][a-z0-9_]*[a-z0-9]", r.name) and "__" not in r.name and all(p.is_file() for p in out)
        pkg = ET.parse(own / "package.xml").getroot()
        order = ["name", "version", "description", "maintainer", "license", "buildtool_depend", "exec_depend", "export"]
        tags = [e.tag for e in pkg]
        assert pkg.get("format") == "3" and tags == sorted(tags, key=order.index) and pkg.find("name").text == r.name and pkg.find("export/build_type").text == "ament_cmake"
        needs = {e.text for e in pkg.findall("exec_depend")}
        for f in (own / "launch").glob("*.py"):
            text = f.read_text(encoding="utf-8")
            compile(text, f.name, "exec")
            assert set(re.findall(r"package='(\w+)'", text)) | set(re.findall(r"FindPackageShare\('(\w+)'\)", text)) <= needs, f.name
            for folder, file in re.findall(r"\[share, '(\w+)', '([\w.]+)'\]", text):
                assert (own / folder / file).is_file(), file
            assert "PACKAGE + '.sdf'" not in text or (own / "worlds" / f"{r.name}.sdf").is_file()
        listed = re.search(r"DIRECTORY ([\w ]+)", (own / "CMakeLists.txt").read_text())[1].split()
        assert set(listed) == {p.name for p in own.iterdir() if p.is_dir()}
        x = ET.parse(own / "urdf" / f"{r.name}.urdf.xacro").getroot()
        control = {j.get("name"): j for j in x.findall("ros2_control/joint")}
        movable = {j.get("name") for j in x.findall("joint") if j.get("type") != "fixed"}
        assert set(control) == movable == {"roll", "look"}
        assert [c.get("name") for c in control["roll"].findall("command_interface")] == ["velocity"] and [c.get("name") for c in control["look"].findall("command_interface")] == ["position"]
        assert {c.get("name") for c in control["roll"].findall("state_interface")} == {"position", "velocity"}
        yaml = (own / "config" / "controllers.yaml").read_text()
        assert "forward_command_controller/ForwardCommandController" in yaml and "joint_trajectory_controller/JointTrajectoryController" in yaml and "\t" not in yaml
        for path, tag, key in ((f"urdf/{r.name}.urdf", "mesh", "filename"), (f"mjcf/{r.name}.xml", "mesh", "file"), (f"sdf/{r.name}.sdf", "uri", None)):
            for e in ET.parse(own / path).getroot().iter(tag):
                name = e.get(key) if key else e.text
                if name:
                    where = own / "meshes" / name if key == "file" else own / Path(path).parent / name
                    assert where.resolve().is_file(), name
        assert all(e.get("filename").startswith(f"package://{r.name}/meshes/") for e in x.iter("mesh"))
        old = len(out)
        _, out = robot.export(d, Path(home), name="My Röver-2", collision="none")
        assert len(out) < old and {p for p in own.rglob("*.stl")} == {p for p in out if p.suffix == ".stl"}
        refused("no setting", robot.export, d, Path(home), colour="red")


def test_a_robot_is_kept_up_to_date():
    from test_runs import saved
    d = saved()
    d.data.update(geared().data)
    r, out = robot.save(d, name="Gears", collision="none")
    own = d.root / "export" / "gears"
    d.data["assembly"]["joints"]["fast"]["limits"] = [-20, 30]
    assert set(robot.again(d, d.root / "export")) == set(out)
    near(float(ET.parse(own / "urdf" / "gears.urdf").getroot().find("joint[@name='fast']/limit").get("upper")), math.radians(30), 1e-9)
    d.data["parts"]["wheel"]["features"][0]["module"] = 1.25        # it can't be made any more, so what is there stays
    assert set(robot.again(d, d.root / "export")) == set(out) and all(p.is_file() for p in out)
    assert robot.again(d, d.root / "elsewhere") == []


def read_stl(path):
    raw = path.read_bytes()
    n = int(np.frombuffer(raw[80:84], "<u4")[0])
    assert len(raw) == 84 + 50 * n and not raw.startswith(b"solid")
    rows = np.frombuffer(raw[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rows["v"].astype(float), rows["n"].astype(float)


def test_meshes_are_closed_in_metres_and_the_pieces_fill_the_part():
    d = make(part("cup", {"type": "box", "size": [40, 30, 20]}, {"type": "box", "size": [30, 20, 18], "at": [0, 0, 2], "op": "cut"}), put("cup", ground=True))
    with tempfile.TemporaryDirectory() as home:
        r, out = robot.export(d, Path(home), name="cup")
        folder = Path(home) / "cup" / "meshes"
        v, n = read_stl(folder / "cup.stl")
        volume = mass_properties(v.reshape(-1, 3), np.arange(3 * len(v)).reshape(-1, 3))[0]
        near(volume, 24e-6 - .03 * .02 * .018, 1e-5)
        assert np.abs(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) / np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)[:, None] - n).max() < 1e-4
        hits = [read_stl(p)[0] for p in folder.glob("cup-hit*.stl")]
        near(sum(mass_properties(h.reshape(-1, 3), np.arange(3 * len(h)).reshape(-1, 3))[0] for h in hits), volume, .005)
        for h in hits:                      # every corner is behind every face
            face = np.cross(h[:, 1] - h[:, 0], h[:, 2] - h[:, 0])
            face /= np.linalg.norm(face, axis=1)[:, None]
            assert (np.einsum("fi,pi->fp", face, h.reshape(-1, 3)) - np.einsum("fi,fi->f", face, h[:, 0])[:, None]).max() < 1e-7


def test_a_round_piece_may_keep_all_its_corners():
    d = make(part("skid", {"type": "box", "size": [40, 30, 3]}, {"type": "cylinder", "d": 24, "h": 11, "at": [0, 0, -11]}), put("skid", ground=True))
    with tempfile.TemporaryDirectory() as home:
        robot.export(d, Path(home), name="round")
        own, said = Path(home) / "round", {}
        for m in ET.parse(own / "mjcf" / "round.xml").iter("mesh"):
            said[m.get("file")] = (len(np.unique(read_stl(own / "meshes" / m.get("file"))[0].reshape(-1, 3), axis=0)), m.get("maxhullvert"))
        many = {k: most for k, (n, most) in said.items() if "-hit" in k and n > 64}
        assert many and len(many) < len(said) - 1 and all(int(most or 0) >= said[k][0] for k, most in many.items()) and {k for k, (_, most) in said.items() if most} == set(many), said


# ---- in MuJoCo itself

ASK = r'''
import json, sys
import mujoco, numpy as np
job, out = json.loads(sys.stdin.read()), {}
m = mujoco.MjModel.from_xml_path(job["file"])
d = mujoco.MjData(m)
name = lambda kind, i: mujoco.mj_id2name(m, kind, i)
B, J, G = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_GEOM
out["mass"] = float(m.body_mass.sum())
out["version"] = mujoco.__version__
out["poses"] = []
for q in job.get("poses", []):
    mujoco.mj_resetData(m, d)
    for k, v in q.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, J, k)]] = v
    mujoco.mj_forward(m, d)
    out["poses"].append({name(B, i): [d.xpos[i].tolist(), d.xmat[i].tolist()] for i in range(1, m.nbody)})
    I, c = np.zeros((3, 3)), d.subtree_com[0]
    for i in range(1, m.nbody):
        R, r = d.ximat[i].reshape(3, 3), d.xipos[i] - c
        I += R @ np.diag(m.body_inertia[i]) @ R.T + m.body_mass[i] * (r @ r * np.eye(3) - np.outer(r, r))
    out.setdefault("whole", []).append([c.tolist(), I.tolist()])
if job.get("run"):
    mujoco.mj_resetData(m, d)
    if job.get("still"):
        m.opt.gravity[:] = 0
    for k, v in job.get("ctrl", {}).items():
        d.ctrl[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, k)] = v
    mujoco.mj_forward(m, d)
    out["deepest"] = float(min([c.dist for c in d.contact[:d.ncon]], default=0))
    rows = []
    for i in range(int(job["run"] / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if i % 20 == 0:
            rows.append([d.time, {name(J, k): float(d.qpos[m.jnt_qposadr[k]]) for k in range(m.njnt) if m.jnt_type[k] >= 2}, {name(J, k): float(d.qvel[m.jnt_dofadr[k]]) for k in range(m.njnt) if m.jnt_type[k] >= 2},
                         float(np.abs(d.efc_pos[d.efc_type == 0]).max()) if (d.efc_type == 0).any() else 0.0, [w.number for w in d.warning]])
    out["rows"] = rows
    out["sensors"] = {name(mujoco.mjtObj.mjOBJ_SENSOR, k): d.sensordata[m.sensor_adr[k]:m.sensor_adr[k] + m.sensor_dim[k]].tolist() for k in range(m.nsensor)}
print(json.dumps(out))
'''


def ask(file, **job):
    python = os.environ.get("ATLAS_MUJOCO_PYTHON")
    if not python:
        return None
    done = subprocess.run([python, "-I", "-B", "-c", ASK], input=json.dumps({"file": str(file), **job}), capture_output=True, text=True, env={k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}, cwd=tempfile.gettempdir())
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout.splitlines()[-1])


def mujoco_has(d, **k):
    home = tempfile.TemporaryDirectory()
    r, _ = robot.export(d, Path(home.name), **k)
    return home, r, Path(home.name) / r.name


@needs_mujoco
def test_mujoco_puts_them_there_too():
    if not os.environ.get("ATLAS_MUJOCO_PYTHON"):
        print("     (no Python with MuJoCo was named)")
        return
    d = chain(True, 10)
    m = Model.of(d)
    home, r, own = mujoco_has(d, collision="hull")
    sets = [(0, 0, 0, 0, 0), (35, 12, 4, -70, 20), (-40, -5, 9, 170, -130)]
    q = [{"turn": math.radians(a), "slide": b / 1000, "both": c / 1000, "spin": math.radians(e), "table": math.radians(f)} for a, b, c, e, f in sets]
    for file, extra in ((own / "mjcf" / f"{r.name}.xml", {}), (own / "urdf" / f"{r.name}.urdf", {})):
        got = ask(file, poses=q)
        for k, at in enumerate(sets):
            want = {c: metres(v, r.lift) for c, v in m.posed(dict(zip(("turn", "slide", "both", "spin", "table"), at))).items()}
            links = {n: placed(np.array(R).reshape(3, 3), p) for n, (p, R) in got["poses"][k].items()}
            for link_ in r.links:
                for c in link_.members:
                    T = links[link_.name] @ np.linalg.inv(link_.at) @ metres(m.components[c].loc)
                    assert np.abs(T - want[c]).max() < 1e-6, (file.suffix, c, np.abs(T - want[c]).max())
            kg, c, I = atlas_whole(m, want)
            near(got["mass"], kg, 1e-7)
            assert np.abs(np.array(got["whole"][k][0]) - c).max() < 1e-6 and np.abs(np.array(got["whole"][k][1]) - I).max() < 3e-4 * I.max(), file.suffix
    home.cleanup()


@needs_mujoco
def test_mujoco_runs_the_loop_and_keeps_it_closed():
    if not os.environ.get("ATLAS_MUJOCO_PYTHON"):
        return
    for closing in ({}, {"limits": [-180, 170], "friction": .0001}):
        home, r, own = mujoco_has(four_bar(**closing), collision="none")
        got = ask(own / "mjcf" / f"{r.name}.xml", run=1.0, ctrl={"drive": math.radians(120)}, still=True)
        end = got["rows"][-1]
        assert max(row[3] for row in got["rows"]) < 1e-3 and not any(end[4]), (max(row[3] for row in got["rows"]), end[4])
        q = math.radians(120)
        near(end[1]["drive"], q, .02)
        q = end[1]["drive"]
        top, right = np.array([30 * math.cos(q), 30 * math.sin(q)]), np.array([100.0, 0])
        far = np.linalg.norm(right - top)
        along, u = (90 ** 2 - 60 ** 2 + far ** 2) / (2 * far), (right - top) / far
        p = top + along * u + math.sqrt(90 ** 2 - along ** 2) * np.array([-u[1], u[0]]) - right
        if "rock" in end[1]:
            assert abs(end[1]["rock"] - math.atan2(p[1], p[0])) < .01, (end[1]["rock"], math.atan2(p[1], p[0]))
        home.cleanup()


@needs_mujoco
def test_mujoco_turns_the_motor_as_its_numbers_say():
    """In space, the wheel against the body: it ends at 200 rpm, the way that reverse says, and the servo gets to where it is told."""
    if not os.environ.get("ATLAS_MUJOCO_PYTHON"):
        return
    d = rover()
    d.data["assembly"]["joints"]["roll"].pop("friction")
    d._one(VOID, 0)
    home, r, own = mujoco_has(d, held=True, collision="hull")
    got = ask(own / "mjcf" / f"{r.name}.xml", run=2.0, ctrl={"M1": 12.0, "S1": .5})
    near(got["rows"][-1][2]["roll"], -200 * math.pi / 30, .01)
    near(got["rows"][-1][1]["look"], .5, .01)
    quickest = max(abs(row[2]["look"]) for row in ask(own / "mjcf" / f"{r.name}.xml", run=.4, ctrl={"S1": 1.3})["rows"])
    assert .9 * math.radians(60) / .12 < quickest < 1.001 * math.radians(60) / .12, quickest
    near(got["sensors"]["E1"][0], got["rows"][-1][1]["roll"], .02)
    assert not any(got["rows"][-1][4]) and got["deepest"] > -1e-4
    home.cleanup()


@needs_mujoco
def test_mujoco_sensors_feel_the_floor():
    """The rover drops onto a steel floor and rests: its chip feels 1 g upwards, and its bumper touches with its weight."""
    if not os.environ.get("ATLAS_MUJOCO_PYTHON"):
        return
    d = rover()
    home, r, own = mujoco_has(d, collision="pieces")
    got = ask(own / "mjcf" / f"{r.name}.xml", run=3.0)
    near(np.linalg.norm(got["sensors"]["U2_speeding"]), 9.80665, .02)
    assert abs(got["rows"][-1][2]["roll"]) < .05 and not any(got["rows"][-1][4])
    home.cleanup()


@needs_mujoco
def test_mujoco_gears_turn_together():
    if not os.environ.get("ATLAS_MUJOCO_PYTHON"):
        return
    d = geared()
    d.data["assembly"]["joints"]["fast"]["torque_nm"] = .05
    home, r, own = mujoco_has(d, collision="hull")
    got = ask(own / "mjcf" / f"{r.name}.xml", run=1.0, ctrl={"fast": 1.2})
    q, k = got["rows"][-1][1], next(a for a in r.axes if a.name == "slow").follows[1]
    near(q["fast"], 1.2, .02)
    near(q["slow"], 1.2 * k, .02)
    home.cleanup()


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or any(w in name for w in sys.argv[1:])):
            try:
                fn()
                print("ok  ", name, flush=True)
            except Exception as e:
                bad += 1
                import traceback
                print("FAIL", name, type(e).__name__, str(e)[:500], traceback.format_exc().splitlines()[-4:-1] if os.environ.get("WHERE") else "", flush=True)
    sys.exit(bool(bad))
