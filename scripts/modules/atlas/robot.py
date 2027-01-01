"""The assembly for robot simulators: URDF, MuJoCo's MJCF and Gazebo's SDF with the same links, joints, motors and sensors, inside a ROS 2 package."""
from __future__ import annotations

import json
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import view
from .doc import CommandError, locked, real
from .elec import answer
from .elec.circuit import Circuit
from .elec.library import in_words, props_of
from .elec.solve import _val
from .mech import wired
from .mech.coupled import CONE, SOFT
from .mech.meshed import links as geared_to
from .mech.model import Model, _mat, material, material_name, triangles
from .mech.motion import _hulls, _parked, _shift, _tilt, solid_of
from .mech.surroundings import GRIP, OTHER, surroundings

RELEASE = "ROS 2 Lyrical Luth with Gazebo Jetty"
SDF_VERSION = "1.12"
SHARE = 1e-3            # of a link's mass that goes to each in-between link, where a format needs one for a joint that moves in more than one way
ANY_SPEED = {False: 100.0, True: 10.0}      # rad/s and m/s, where URDF wants a top speed and the design has none
ANY_REACH = 100.0       # m, where URDF wants an end for a slide that has none
MOST_FACES = 200000     # MuJoCo reads no larger STL
DETAIL = ("pieces", "rough", "hull", "none")
SETTINGS = ("what", "base", "free", "held", "geared", "name", "collision", "room")
MANIFEST = ".atlas_robot.json"
KEPT = "robots.json"
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass
class Axis:
    """One way a joint moves, in m or rad. way is its direction along the joint's frame, and rest is where the design has it."""
    name: str
    joint: str
    slides: bool
    way: np.ndarray
    rest: float = 0.0
    limits: tuple[float, float] | None = None
    friction: float = 0.0
    most: float | None = None       # what its motor can do, in N m or N
    fast: float | None = None       # and how quickly, in rad/s or m/s
    motor: tuple | None = None      # (kind, name, numbers)
    follows: tuple | None = None    # (another axis, multiplier, offset)
    teeth: tuple | None = None      # (the axis whose teeth turn it, how far it goes for each unit of that, the play between them in its own unit)
    play: float = 0.0               # between it and its motor
    sensors: list[tuple[str, str]] = field(default_factory=list)

    @property
    def moves(self) -> bool:
        """Does a command move it?"""
        return self.motor is not None and self.follows is None


@dataclass
class Link:
    """What moves as one piece. at is its frame in the design, 4 by 4 in metres: the frame of the joint that holds it."""
    name: str
    members: list[str]
    at: np.ndarray = None
    mass: float = 0.0
    centre: np.ndarray = None       # in its own frame
    inertia: np.ndarray = None      # about the centre, along its own axes


@dataclass
class Edge:
    """A joint between two links. zero is its frame in the parent when every axis is at 0; the axes follow one after another from there to the child."""
    id: str
    type: str
    parent: Link
    child: Link
    zero: np.ndarray
    axes: list[Axis]
    off: tuple[float, float] = (0.0, 0.0)       # how far the design has it from closed, in m and rad

    def reach(self, values: dict[str, float]) -> np.ndarray:
        """The child's joint frame in the parent."""
        T = self.zero
        for a in self.axes:
            T = T @ _step(a, values.get(a.name, 0.0))
        return T


@dataclass
class Sensor:
    ref: str
    kind: str                       # imu, sonar or bumper
    link: Link
    at: np.ndarray                  # in the link; a sonar looks along x, as ROS has it
    component: str


@dataclass
class Robot:
    name: str
    title: str
    model: Model
    data: dict
    links: list[Link]
    joints: list[Edge]              # the tree, each parent before its children
    loops: list[Edge]
    held: bool
    sensors: list[Sensor]
    lift: float                     # how far up everything goes so that it stands on z = 0
    collision: str
    notes: list[str]
    lost: list = field(default_factory=list)        # those of the notes that make it move otherwise in MuJoCo
    place: object = None            # the scanned room round it, if that was exported too
    plain: object = None            # and only the floor
    beside: list[Link] = field(default_factory=list)        # what else nothing hangs from, when what isn't joined to the robot is in it too
    still: set[str] = field(default_factory=set)            # which of the base and those are fixed to the world

    @property
    def axes(self) -> list[Axis]:
        return [a for j in self.joints for a in j.axes]

    @property
    def mass(self) -> float:
        return sum(link.mass for link in self.links)

    def rest(self) -> dict[str, float]:
        return {a.name: a.rest for a in self.axes}

    def poses(self, values: dict[str, float]) -> dict[str, np.ndarray]:
        """Each link's frame in the design's world, with its joints at these values in m and rad."""
        out = {k.name: k.at for k in (self.links[0], *self.beside)}
        for j in self.joints:
            out[j.child.name] = out[j.parent.name] @ j.reach(values)
        return out


# ---- small sums

def _move(R=None, p=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def _about(way, angle: float) -> np.ndarray:
    x, y, z = way
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _step(a: Axis, v: float) -> np.ndarray:
    return _move(p=a.way * v) if a.slides else _move(_about(a.way, v))


def _metres(loc) -> np.ndarray:
    M = _mat(loc)
    return _move(M[:, :3], M[:, 3] / 1000)


def _back(T: np.ndarray) -> np.ndarray:
    return _move(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def _angles(R: np.ndarray) -> tuple[float, float, float]:
    """Roll, pitch and yaw about fixed axes, as URDF and SDF write a turn."""
    if math.hypot(R[0, 0], R[1, 0]) > 1e-9:
        return math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0])), math.atan2(R[1, 0], R[0, 0])
    return math.atan2(-R[1, 2], R[1, 1]), math.atan2(-R[2, 0], 0.0), 0.0


def _quat(R: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


def _some(names: list[str]) -> str:
    return in_words(names if len(names) < 6 else [*names[:4], f"{len(names) - 4} more"])


def _n(*v) -> str:
    return " ".join("0" if abs(x) < 1e-14 else f"{x:.10g}" for x in np.ravel(v).astype(float))


def _near(angle: float, to: float, limits) -> float:
    """The same angle, with the turns that bring it inside the limits or closest to what the design says."""
    angle += round((to - angle) / (2 * math.pi)) * 2 * math.pi
    if limits:
        for k in (0, 1, -1):
            if limits[0] - 1e-6 <= angle + 2 * math.pi * k <= limits[1] + 1e-6:
                return angle + 2 * math.pi * k
    return angle


# ---- what belongs together

class _Sets:
    def __init__(self, keys):
        self.up = {k: k for k in keys}

    def find(self, k):
        while self.up[k] != k:
            k = self.up[k]
        return k

    def join(self, a, b) -> bool:
        a, b = self.find(a), self.find(b)
        self.up[b] = a
        return a != b

    def groups(self) -> list[list[str]]:
        out = {}
        for k in self.up:
            out.setdefault(self.find(k), []).append(k)
        return list(out.values())


def _plain(name: str, taken: set[str]) -> str:
    """A name that ROS, SDF and MuJoCo all take, and nothing else has."""
    base = name = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "part"
    k = 2
    while name.lower() in taken:
        name, k = f"{base}_{k}", k + 1
    taken.add(name.lower())
    return name


def _package(name: str) -> str:
    name = re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower())).strip("_")
    return name if len(name) > 1 and name[0].isalpha() else f"robot_{name}".strip("_")


def _thing(design, m: Model, ids: list[str], free: list[str], base: str, held: bool | None, apart: bool):
    """The components to export, the pieces they move as, and the joints between those."""
    ends = {k: [c for c, _ in j.ends] for k, j in m.joints.items() if k not in free}
    cut_off = [k for k, cs in ends.items() if 0 < sum(c in ids for c in cs) < len(cs)]
    solid, all_ = _Sets(ids), _Sets(ids)
    moving = {}
    for k, cs in ends.items():
        inside = [c for c in cs if c in ids]
        if len(inside) < 2:
            continue
        for c in inside[1:]:
            all_.join(inside[0], c)
            if m.joints[k].type in ("rigid", "fastener"):
                solid.join(inside[0], c)
        if m.joints[k].type not in ("rigid", "fastener"):
            moving[k] = m.joints[k]
    ground = [c for c in ids if design.data["assembly"]["components"][c].get("ground")]
    if held is not False:
        for c in ground[1:]:
            solid.join(ground[0], c)
            all_.join(ground[0], c)
    things = all_.groups()
    if base:
        found = view.pick(design.data, [base])
        if outside := [c for c in found if c not in ids]:
            raise CommandError(f"the base {outside[0]} isn't among the parts to export")
        base = max(found, key=lambda c: m.components[c].mass)
        thing = next(t for t in things if base in t)
    elif len(things) == 1:
        thing = things[0]
    elif apart:
        thing = ids
    else:
        big = sorted(things, key=lambda t: -sum(m.components[c].mass for c in t))
        named = [f"{max(t, key=lambda c: m.components[c].mass)} ({len(t)} part{'s' * (len(t) > 1)})" for t in big[:6]]
        raise CommandError(f"nothing joins these {len(things)} things to each other, and a robot is one of them: {', '.join(named)}{' and more' if len(big) > 6 else ''}. "
                           "Name a part of the one you want as base, or list its parts or its group in what")
    things = [set(t) for t in things if t[0] in thing]
    return thing, things, [sorted(g, key=lambda c: -m.components[c].mass) for g in solid.groups() if g[0] in thing], {k: j for k, j in moving.items() if j.ends[0][0] in thing}, base, [c for c in ground if c in thing], cut_off, len(ids) - len(thing)


# ---- the joints

def _axes(j, m: Model, name: str) -> list[Axis]:
    """How a joint moves from its first component to its second, in the order the formats apply them. The one the design's value is about keeps the joint's name."""
    x, y, z = np.eye(3)
    size = .001 if j.type in ("slider", "cylindrical") else math.radians(1)
    lim = j.data.get("limits")
    lim = (lim[0] * size, lim[1] * size) if lim else None
    if lim and j.type in ("revolute", "planar") and lim[1] - lim[0] >= math.radians(359):
        lim = None
    if j.type == "ball":
        return [Axis(f"{name}_r{k}", j.id, False, a) for k, a in zip("xyz", (x, y, z))]
    main = Axis(name, j.id, size == .001, z, j.value * size, lim, j.data.get("friction", 0.0), j.data.get("force_n" if size == .001 else "torque_nm"))
    if j.type == "cylindrical":
        return [main, Axis(f"{name}_turn", j.id, False, z)]
    if j.type == "planar":
        return [Axis(f"{name}_x", j.id, True, x), Axis(f"{name}_y", j.id, True, y), main]
    return [main]


def _stands(axes: list[Axis], type_: str, D: np.ndarray) -> tuple[float, float]:
    """Reads the axes' positions off where the design has the parts. Returns what is left over, which a closed joint doesn't have."""
    R, p = D[:3, :3], D[:3, 3]
    turn = math.atan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])
    if type_ == "ball":
        got = [math.atan2(-R[1, 2], R[2, 2]), math.asin(min(max(R[0, 2], -1), 1)), math.atan2(-R[0, 1], R[0, 0])]
    elif type_ == "planar":
        got = [p[0], p[1], turn]
    else:
        got = {"slider": [p[2]], "cylindrical": [p[2], turn]}.get(type_, [turn])
    T = np.eye(4)
    for a, v in zip(axes, got):
        a.rest = float(v if a.slides or type_ == "ball" else _near(v, a.rest, a.limits))
        T = T @ _step(a, a.rest)
    left = _back(T) @ D
    return float(np.linalg.norm(left[:3, 3])), math.acos(min(max((np.trace(left[:3, :3]) - 1) / 2, -1), 1))


def _drives(data: dict, main: dict[str, Axis], notes: list[str]):
    """What the circuit ties to the joints: motors and servos that move them, and what reads them."""
    ckt = None
    for jid, ref, s in wired.links(data):
        if jid not in main:
            continue
        ckt = ckt or Circuit(data)
        kind, dev = wired.kind_of(ckt.devices.get(ref)), ckt.devices.get(ref)
        a = main[jid]
        size = .001 if a.slides else math.radians(1)
        if kind in ("MOTOR", "SERVO"):
            a.play = s.get("play", 0.0) * size
        if kind == "MOTOR":
            n = wired.motor(ckt, ref, s)
            volts, ohm, idle = (float(_val(x, props_of(dev, ckt.symbols[ref]))) for x in next(k for k in dev.model if k[0] == "MOTOR")[3:6])
            a.fast = s["rpm"] * math.pi / 30 if "rpm" in s else s["mm_s"] / 1000
            a.most = n["push"] * (1 - n["lost"]) * (volts / ohm - idle)
            a.motor = ("motor", ref, {**n, "volts": volts, "way": -1 if s.get("reverse") else 1})
            if n["guessed"]:
                notes.append(f"{ref}'s gears are taken to lose 30 %, because its stall torque isn't in the design.")
        elif kind == "SERVO":
            a.fast, a.most = 60 * size / s.get("s_per_60", .1), s.get("stall_n", 10.) if a.slides else s.get("stall_nm", .17)
            a.motor = ("servo", ref, {"ends": sorted((s["at_1ms"] * size, s["at_2ms"] * size))})
        elif kind in ("ENCODER", "POT", "SWITCH"):
            a.sensors.append((ref, kind))
    for a in main.values():
        if a.motor is None and a.most:
            a.motor = ("ideal", a.joint, {})


def _meshing(m: Model, by_joint: dict[str, Axis], notes: list[str]) -> list[tuple[Axis, Axis, float, float]]:
    """Pairs of joints that gears tie together: (one, the other, how much the other moves for each unit of the first, how far the other can move by itself)."""
    out = []
    size = lambda a: .001 if a.slides else math.radians(1)
    for x in m.meshes.values():
        a, b = by_joint.get(x.a), by_joint.get(x.b)
        if a and b:
            out.append((a, b, x.ratio * size(b) / size(a), x.loose / abs(x.pace) * size(b) if x.loose > 1e-4 else 0.0))
        elif a or b:
            notes.append(f"{(a or b).joint} is geared to {x.b if a else x.a}, which isn't one of the joints in the files, so {(a or b).name} moves by itself there.")
    if wrong := {k: why for k, why in m.mesh_errors.items() if k in by_joint}:
        raise CommandError(f"fix the gears of {in_words(sorted(wrong)[:4])} first: {next(iter(wrong.values()))}")
    return out


def _tie(axes: list[Axis], pairs: list[tuple[Axis, Axis, float, float]], notes: list[str]):
    """Turns pairs that move together into followers of one leader each: the one with a motor, or else the one that the design has lead."""
    follow = {b.name for _, b, *_ in pairs}
    near: dict[str, list] = {}
    for a, b, k, play in pairs:
        near.setdefault(a.name, []).append((b, k, play))
        near.setdefault(b.name, []).append((a, 1 / k, play / abs(k)))
    done = set()
    for lead in sorted((a for a in axes if a.name in near), key=lambda a: (a.motor is None or a.motor[0] == "ideal", a.motor is None, a.name in follow)):
        if lead.name in done:
            continue
        if lead.name in follow:
            notes.append(f"{lead.name} leads its gears in the files, because the motor is on it.")
        done.add(lead.name)
        todo = [(lead, 1.0)]
        while todo:
            at, so_far = todo.pop()
            for b, k, play in near[at.name]:
                if b.name in done:
                    continue
                done.add(b.name)
                b.teeth = (at, k, play)
                k *= so_far
                b.follows = (lead, k, b.rest - k * lead.rest)
                if b.motor:
                    notes.append(f"{b.name} has a {'torque' if b.motor[0] == 'ideal' else 'motor'} of its own{'' if b.motor[0] == 'ideal' else ', ' + b.motor[1]}, but follows {lead.name}, so it isn't in the files.")
                todo.append((b, k))


def _asked_ties(geared, by_joint: dict[str, Axis]) -> list[tuple[Axis, Axis, float, float]]:
    out = []
    if not isinstance(geared, dict):
        raise CommandError('geared looks like {"wheel_spin": ["motor_spin", -0.25]}: the joint that follows, the one that leads, and how many degrees or mm it moves for each of the leader\'s')
    for f, v in geared.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise CommandError(f"geared needs [the joint that leads, the ratio] for {f}, such as [\"motor_spin\", -0.25]")
        for k in (f, v[0]):
            if k not in by_joint:
                raise CommandError(f"{k} isn't a joint of this robot that turns or slides; there is {', '.join(by_joint) or 'none'}")
        ratio = real(v[1], f"the ratio of {f}")
        if not ratio or f == v[0]:
            raise CommandError(f"{f} must follow another joint, with a ratio that isn't 0")
        lead, own = by_joint[v[0]], by_joint[f]
        size = lambda a: .001 if a.slides else math.radians(1)
        out.append((lead, own, ratio * size(own) / size(lead), 0.0))
    return out


# ---- putting it together

def _weigh(m: Model, link: Link):
    rows = []
    for c in link.members:
        comp, s = m.components[c], solid_of(m.components[c])
        T, kg = _back(link.at) @ _metres(comp.loc), s.volume * material(comp.material)[0] * 1000
        rows.append((kg, T[:3, :3] @ s.centre + T[:3, 3], T[:3, :3] @ (s.inertia * kg / s.volume) @ T[:3, :3].T))
    link.mass = sum(r[0] for r in rows)
    link.centre = sum(r[0] * r[1] for r in rows) / link.mass
    inertia = sum(r[2] + r[0] * _shift(r[1] - link.centre) for r in rows)
    link.inertia = (inertia + inertia.T) / 2


def sound(mass: float, inertia: np.ndarray) -> str:
    """Why no real body could have this mass and inertia, or nothing."""
    if not mass > 0:
        return "its mass isn't above 0"
    a, b, c = np.sort(np.linalg.eigvalsh(inertia))
    return "its inertia isn't above 0" if a <= 0 else "one of its inertias is more than the other two together" if a + b < c * (1 - 1e-9) else ""


def robot(design, what: list | str | None = None, base: str = "", free: list | str | None = None, held: bool | None = None, geared: dict | None = None, name: str = "", collision: str = "pieces", apart: bool = False) -> Robot:
    """The assembly as links and joints. what: components, groups or patterns to take, or all. base: the part the others hang from. free: rigid joints that only park something.
    held: whether the base is fixed to the world; without it, it is if the design grounds it. geared: {"follower": ["leader", ratio]}. collision: "pieces" (to 0.4 % of each part's volume), "rough" (3 %), "hull" or "none".
    apart: also what nothing joins to the robot, each thing by itself. Only MuJoCo's format holds that."""
    if collision not in DETAIL:
        raise CommandError(f"collision must be one of {', '.join(DETAIL)}, not {collision!r}")
    data, m, notes = design.data, Model.of(design), []
    if not data["assembly"]["components"]:
        raise CommandError("there is nothing in the assembly to export")
    what = [what] if isinstance(what, str) else list(what or [])
    ids = view.pick(data, what) if what else list(data["assembly"]["components"])
    if broken := [c for c in ids if c not in m.components]:
        raise CommandError(f"fix {in_words(broken[:4])} first, because {'it does' if len(broken) == 1 else 'they do'}n't build")
    if m.joint_errors:
        raise CommandError(f"fix {in_words(sorted(m.joint_errors)[:4])} first: {next(iter(m.joint_errors.values()))}")
    ids, things, groups, moving, base, ground, cut_off, left = _thing(design, m, ids, _parked(free, m.joints), base, held, apart)
    if left:
        notes.append(f"{left} part{'s' * (left > 1)} {'isn' if left == 1 else 'aren'}'t joined to it and {'was' if left == 1 else 'were'} left out.")
    if cut_off:
        notes.append(f"{_some(cut_off)} {'leads' if len(cut_off) == 1 else 'lead'} to parts that aren't in it, and {'was' if len(cut_off) == 1 else 'were'} left out.")
    taken = {"world", "base_link"}
    links = [Link(_plain(g[0], taken), g) for g in groups]
    of = {c: link for link in links for c in link.members}
    heavy = lambda cs: sum(m.components[c].mass for c in cs)
    things.sort(key=heavy, reverse=True)
    roots = [of[base]] if base else [of[next((c for c in ground if c in t), None) or max((k.members for k in links if k.members[0] in t), key=heavy)[0]] for t in things]
    root, *beside = roots
    if astray := [k.members[0] for k in roots if not m.components[k.members[0]].placed]:        # nothing it hangs from is grounded, so Atlas hasn't put its parts together
        asm = data["assembly"]
        m = Model({**data, "assembly": {**asm, "components": {**asm["components"], **{c: {**asm["components"][c], "ground": True} for c in astray}}}}, design.params)
    still = {k.name for k in roots if held or held is None and k in [of[c] for c in ground]}
    if held is None:
        held = root.name in still
        if ground and not still:
            notes.append(f"{ground[0]} is grounded in the design, but here it hangs from {root.name}, which is free. Say held if the base is fixed.")
    joints, loops = _tree(m, data, links, roots, of, moving, taken, notes)
    robot_axes = [a for j in joints for a in j.axes]
    by_joint = {a.joint: a for j in joints for a in j.axes if a.name == j.id}
    pairs = _asked_ties(geared or {}, by_joint) + _meshing(m, by_joint, notes)
    _tie(robot_axes, pairs, notes)
    sensors = _sensors(data, of, m, notes)
    around = surroundings(data)
    up = _tilt(around.floor_tilt)[:, 2]
    low = min(float(((solid_of(m.components[c]).points @ (T := _metres(m.components[c].loc))[:3, :3].T + T[:3, 3]) @ up).min()) for c in ids) / up[2]
    out = Robot(_package(name or (what[0] if len(what) == 1 and what[0] in view.groups(data) else data["name"])), name or data["name"], m, data, [*roots, *(j.child for j in joints)], joints, loops, held, sensors, -low if around.floor else 0.0, collision, notes, beside=beside, still=still)
    for link in out.links:
        if why := sound(link.mass, link.inertia):
            raise CommandError(f"{link.name} can't be simulated: {why}. Check that its parts are whole solids")
    _remarks(out, around)
    return out


def _tree(m, data, links, roots, of, moving, taken, notes) -> tuple[list[Edge], list[Edge]]:
    """Which joints hold the links, starting at the roots, and which only close a loop. Those that lose least by it close the loops."""
    ties = {jid for jid, ref, _ in wired.links(data)}
    meshed = {k for pair in geared_to(data["assembly"]["joints"]).items() for k in pair}

    def rank(j):
        return (j.id not in ties, j.id not in meshed, not (j.data.get("torque_nm") or j.data.get("force_n")), j.type in ("revolute", "ball"), not j.data.get("limits"), not j.data.get("friction"), j.type == "ball")
    same, tree, rest, inside = _Sets(k.name for k in links), [], [], []
    for j in sorted(moving.values(), key=rank):
        a, b = of[j.ends[0][0]], of[j.ends[1][0]]
        (inside if a is b else tree if same.join(a.name, b.name) else rest).append(j)
    if inside:
        notes.append(f"{_some([j.id for j in inside])} can't move, because what {'it joins' if len(inside) == 1 else 'they join'} is fixed together some other way.")
    names = {j.id: _plain(j.id, taken) for j in (*tree, *rest)}
    axes_of = {j.id: _axes(j, m, names[j.id]) for j in (*tree, *rest)}
    _drives(data, {k: a for k, axes in axes_of.items() for a in axes if a.name == names[k]}, notes)

    def edge(j, parent: Link) -> Edge:
        (ca, na), (cb, nb) = j.ends
        axes, flip = axes_of[j.id], np.eye(4) if j.data.get("flush") else FLIP
        zero, end = _metres(m.components[ca].world(na)) @ _metres(m.transform(j, 0.0)) @ flip, _metres(m.components[cb].world(nb)) @ flip
        off = _stands(axes, j.type, _back(zero) @ end)
        turned = zero
        for a in axes:
            turned = turned @ _step(a, a.rest)
        child, start = of[cb], zero
        if of[cb] is parent:                # it hangs from the second component, so it goes the other way round
            child, start, turned = of[ca], turned, zero
            axes.reverse()
            for a in axes:
                a.way = -a.way
        if child.at is None:
            child.at = turned
        return Edge(names[j.id], j.type, parent, child, _back(parent.at) @ start, axes, off)

    for root in roots:
        root.at = _move(p=_metres(m.components[root.members[0]].loc)[:3, 3])
    joints, reached, todo = [], {k.name for k in roots}, list(tree)
    while todo:
        j = next(j for j in todo if of[j.ends[0][0]].name in reached or of[j.ends[1][0]].name in reached)
        a, b = of[j.ends[0][0]], of[j.ends[1][0]]
        joints.append(edge(j, a if a.name in reached else b))
        reached.add(joints[-1].child.name)
        todo.remove(j)
    loops = [edge(j, of[j.ends[0][0]]) for j in rest]
    for e in (*joints, *loops):
        if e.off[0] > 2e-5 or e.off[1] > 2e-3:
            notes.append(f"The ends of {e.id} are {e.off[0] * 1000:.3g} mm and {math.degrees(e.off[1]):.3g}° apart in the design{', where it closes a loop' * (e in loops)}. Pose the joints so that they meet.")
    for link in links:
        _weigh(m, link)
    return joints, loops


def _sensors(data, of, m, notes) -> list[Sensor]:
    out = []
    for cid, ref, s in wired.carried(data):
        if cid not in of:
            continue
        up, z = np.array(s["up"], float), np.array(s["facing"], float)
        kind = {"MPU6050": "imu", "SONAR": "sonar"}.get(data["circuit"]["symbols"][ref]["type"], "bumper")
        R = np.column_stack([z, np.cross(up, z), up] if kind == "sonar" else [np.cross(up, z), up, z])
        out.append(Sensor(ref, kind, of[cid], _back(of[cid].at) @ _metres(m.components[cid].loc) @ _move(R, np.array(s["at"], float) / 1000), cid))
    return out


def _remarks(r: Robot, around):
    """What the formats can't hold, or what was filled in."""
    data, notes = r.data, r.notes
    comps, mine = data["assembly"]["components"], {c for k in r.links for c in k.members}
    if r.loops:
        names = _some([e.id for e in r.loops])
        notes.append(f"{names} close{'s' * (len(r.loops) == 1)} a loop. URDF can't hold that, so there it is open at that joint. The MuJoCo file closes it. The SDF file has the joint too, but Gazebo's usual engine, DART, refuses it and leaves the loop open.")
    several = [j for j in (*r.joints, *r.loops) if len(j.axes) > 1]
    if several:
        notes.append(f"{_some([j.id for j in several])} move{'s' * (len(several) == 1)} in more than one way. URDF and SDF get in-between links for that, each with a thousandth of the next link's mass.")
    if any(a.follows for a in r.axes):
        notes.append("Geared joints follow each other through a mimic tag in URDF and SDF. With ROS, gz_ros2_control obeys it; some of Gazebo's engines don't.")
    if any(j.type == "ball" for j in r.joints):
        notes.append("In URDF a ball joint is three hinges in a row, which lock up when the middle one is at 90°.")
    idle = [a for a in r.axes if a.fast is None and not a.follows and (a.limits or a.slides or a.most)]
    if idle:
        notes.append(f"The design doesn't say how fast {_some([a.name for a in idle])} may go, so URDF says {ANY_SPEED[False]:g} rad/s or {ANY_SPEED[True]:g} m/s, which it has to say something for.")
    if ends := [a.name for a in r.axes if a.slides and not a.limits]:
        notes.append(f"{_some(ends)} {'has' if len(ends) == 1 else 'have'} no limits in the design; URDF needs some, so it says {ANY_REACH:g} m each way.")
    if out := [a.name for a in r.axes if a.limits and not a.limits[0] - 1e-6 <= a.rest <= a.limits[1] + 1e-6]:
        notes.append(f"{_some(out)} stand{'s' * (len(out) == 1)} outside {'its' if len(out) == 1 else 'their'} limits in the design.")
    if zero := [a.name for a in r.axes if a.limits and not a.limits[0] - 1e-9 <= 0 <= a.limits[1] + 1e-9]:
        notes.append(f"The limits of {_some(zero)} leave out 0, where Gazebo and RViz start. ros2_control starts it where the design has it.")
    if loose := [a.name for a in r.axes if a.teeth and a.teeth[2] or _loose(a)]:
        notes.append(f"The play in what turns {_some(loose)} is in the MuJoCo file only. URDF and SDF can't hold it.")
    r.lost.append("MuJoCo has one grip for each pair of surfaces, so it gets the one while they slide. The harder grip until they slip is left out, and so is how much things bounce.")
    if stuck := [j.id for j in (*r.joints, *r.loops) if r.model.joints[_of(r, j)].data.get("rest_friction")]:
        r.lost.append(f"The extra friction in {_some(stuck)} until it moves isn't in the files.")
    if any(comps[c].get("physics", {}).get("magnet") for c in mine):
        r.lost.append("Magnets aren't in the files.")
    if around.density > 100:
        r.lost.append(f"The files leave out that things float in {around.medium}.")
    notes += r.lost
    if any(s.kind == "sonar" for s in r.sensors):
        notes.append(f"A distance sensor is a fan of rays {2 * CONE:g}° wide; the nearest of them is what it would measure, less those that only skim the floor, which echo away from it in reality.")
    if any(s.kind == "imu" for s in r.sensors):
        notes.append("Motion sensors give m/s² and rad/s here, and g and degrees a second on the real chip.")
    if any(s.kind == "bumper" for s in r.sensors):
        notes.append("The bumper switches are in the MuJoCo and SDF files, not in the URDF, which can't name what they touch with.")
    if any(kind == "SWITCH" for a in r.axes for _, kind in a.sensors):
        notes.append("End switches on joints aren't in the files; compare the joint's position instead.")


def _of(r: Robot, e: Edge) -> str:
    return e.axes[0].joint


def _loose(a: Axis) -> bool:
    """Whether its motor turns something that the joint has play against."""
    return a.play > 0 and a.moves and a.motor[0] != "ideal"


# ---- meshes

def _stl(path: Path, v: np.ndarray, f: np.ndarray):
    rows = np.zeros(len(f), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rows["n"], rows["v"] = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None], tri
    path.write_bytes(b"Colosseum, in metres".ljust(80) + np.uint32(len(f)).tobytes() + rows.tobytes())


def _shapes(r: Robot, c: str) -> list[np.ndarray]:
    """The convex pieces a component touches others with, in metres along its own axes."""
    comp = r.model.components[c]
    if r.collision == "none":
        return []
    if r.collision == "hull":
        return [solid_of(comp).points]
    pieces, whole = _hulls(comp, r.collision == "pieces"), solid_of(comp).volume
    return [p for p in pieces if _volume(p) > 1e-7 * whole]


def _hull(points: np.ndarray):
    import manifold3d as m3
    return m3.Manifold.hull_points(points * 1000)


def _volume(points: np.ndarray) -> float:
    return _hull(points).volume() * 1e-9


class Meshes:
    """Which file each part's shape and each of its convex pieces is in. Instances of a part share them."""

    def __init__(self, r: Robot):
        self.r, self.names, self.pieces, self.touching, taken = r, {}, {}, None, set()
        for link in r.links:
            for c in link.members:
                part = r.model.components[c].part
                if part not in self.names:
                    self.names[part] = _plain(part, taken)
                    self.pieces[part] = _shapes(r, c)

    def visual(self, c: str) -> str:
        return f"{self.names[self.r.model.components[c].part]}.stl"

    def solid(self, c: str) -> list[str]:
        part = self.r.model.components[c].part
        return [f"{self.names[part]}-hit{k + 1}.stl" for k in range(len(self.pieces[part]))]

    def corners(self) -> dict[str, int]:
        """At most how many corners each convex piece has."""
        return {file: len(points) for link in self.r.links for c in link.members for file, points in zip(self.solid(c), self.pieces[self.r.model.components[c].part])}

    def write(self, folder: Path) -> list[Path]:
        folder.mkdir(parents=True, exist_ok=True)
        out, done = [], set()
        for link in self.r.links:
            for c in link.members:
                comp = self.r.model.components[c]
                if comp.part in done:
                    continue
                done.add(comp.part)
                for tol, turn in ((.03, .25), (.1, .4), (.3, .6), (1, .8)):
                    meshes = [triangles(s, tol, turn) for s in comp.built.solid.solids()]
                    if sum(len(f) for _, f in meshes) <= MOST_FACES:
                        break
                starts = np.cumsum([0, *(len(v) for v, _ in meshes)])
                out.append(folder / self.visual(c))
                _stl(out[-1], np.vstack([v for v, _ in meshes]) / 1000, np.vstack([f + s for (_, f), s in zip(meshes, starts)]))
                for file, points in zip(self.solid(c), self.pieces[comp.part]):
                    mesh = _hull(points).to_mesh()
                    out.append(folder / file)
                    _stl(out[-1], mesh.vert_properties[:, :3].astype(float) / 1000, mesh.tri_verts)
        return out


def _colour(r: Robot, c: str) -> list[float]:
    comp = r.model.components[c]
    return [*(r.data["parts"][comp.part].get("color") or material(comp.material)[2])[:3], .45 if material(comp.material)[3] == "clear" else 1.0]


def _grip(r: Robot, c: str) -> float:
    """What a component's surface has on the floor's material."""
    own, around = r.data["assembly"]["components"][c].get("physics", {}).get("friction"), surroundings(r.data)
    mine = material_name(r.model.components[c].material) or r.model.components[c].material
    return around.grip(mine, around.floor_material) if own is None else own


def _bounce(r: Robot, c: str) -> float:
    own, comp = r.data["assembly"]["components"][c].get("physics", {}).get("bounce"), r.model.components[c]
    return GRIP.get(material_name(comp.material), OTHER)[1] if own is None else own


# ---- XML

def _el(up, tag: str, text=None, **attrs):
    e = ET.Element(tag, {k.rstrip("_"): v if isinstance(v, str) else _n(v) for k, v in attrs.items() if v is not None})
    if text is not None:
        e.text = text if isinstance(text, str) else _n(text)
    if up is not None:
        up.append(e)
    return e


def _written(root, r: Robot, about: str) -> str:
    said = "\n".join([about, *r.notes]).replace("--", "- -")
    ET.indent(root)
    return f'<?xml version="1.0"?>\n<!--\n{said}\n-->\n' + ET.tostring(root, encoding="unicode") + "\n"


def _inertial(link_mass, centre, I) -> dict:
    return {"mass": link_mass, "centre": centre, "ixx": I[0, 0], "ixy": I[0, 1], "ixz": I[0, 2], "iyy": I[1, 1], "iyz": I[1, 2], "izz": I[2, 2]}


@dataclass
class _Row:
    """A joint that moves in one way only, for URDF and SDF. origin is its frame in the parent."""
    axis: Axis | None
    name: str
    parent: str
    child: str
    origin: np.ndarray


def _rows(e: Edge, at_rest: bool, whole=False) -> tuple[list[_Row], list[tuple[str, np.ndarray]]]:
    """A joint as a row of single ones with links in between, and those links with their frames in the parent. whole: the format has the joint as it is."""
    if whole or len(e.axes) == 1:
        return [_Row(None if whole else e.axes[0], e.id, e.parent.name, e.child.name, e.zero)], []
    rows, between, T, up = [], [], e.zero, e.parent.name
    for k, a in enumerate(e.axes):
        last = k == len(e.axes) - 1
        name = e.child.name if last else f"{e.id}_between{k + 1}"
        rows.append(_Row(a, a.name, up, name, T))
        if at_rest:
            T = T @ _step(a, a.rest)
        if not last:
            between.append((name, T))
        T, up = np.eye(4) if not at_rest else T, name
    return rows, between


def _shares(r: Robot, whole=()) -> dict[str, int]:
    """How many in-between links take a share of each link's mass."""
    out = {}
    for e in (*r.joints, *r.loops):
        if e.type not in whole:
            out[e.child.name] = out.get(e.child.name, 0) + len(e.axes) - 1
    return out


# ---- URDF

def _kind(a: Axis) -> str:
    return "prismatic" if a.slides else "revolute" if a.limits else "continuous"


def urdf(r: Robot, meshes: Meshes, where: str = "../meshes/", ros=False) -> str:
    """The robot as URDF, every joint at 0. where: what goes before a mesh's file name."""
    top = _el(None, "robot", name=r.name)
    if not ros:
        _el(_el(top, "mujoco"), "compiler", meshdir="../meshes", discardvisual="false", fusestatic="false")
    shares, base = _shares(r), r.links[0]
    first = "world" if r.held else "base_link"
    _el(top, "link", name=first)
    j = _el(top, "joint", name=_free_name(r, "base_joint"), type="fixed")
    start = _move(p=[0, 0, r.lift]) @ base.at
    _origin(j, start if r.held else np.eye(4))
    _el(j, "parent", link=first)
    _el(j, "child", link=base.name)

    def link_(name, mass, centre, inertia, members=(), at=None):
        e = _el(top, "link", name=name)
        i = _inertial(mass, centre, inertia)
        box = _el(e, "inertial")
        _el(box, "origin", xyz=i.pop("centre"), rpy="0 0 0")
        _el(box, "mass", value=i.pop("mass"))
        _el(box, "inertia", **i)
        for c in members:
            T = _back(at) @ _metres(r.model.components[c].loc)
            v = _el(e, "visual", name=c)
            _origin(v, T)
            _el(_el(v, "geometry"), "mesh", filename=where + meshes.visual(c))
            _el(_el(v, "material", name=f"colour_{'_'.join(f'{x * 255:.0f}' for x in _colour(r, c))}"), "color", rgba=_colour(r, c))
            for k, file in enumerate(meshes.solid(c)):
                h = _el(e, "collision", name=f"{c}_hit{k + 1}")
                _origin(h, T)
                _el(_el(h, "geometry"), "mesh", filename=where + file)

    for link in r.links:
        keep = 1 - SHARE * shares.get(link.name, 0)
        link_(link.name, link.mass * keep, link.centre, link.inertia * keep, link.members, link.at)
    for e in r.joints:
        rows, between = _rows(e, False)
        for name, _ in between:
            link_(name, e.child.mass * SHARE, e.child.centre, e.child.inertia * SHARE)
        for row in rows:
            a = row.axis
            j = _el(top, "joint", name=row.name, type=_kind(a))
            _origin(j, row.origin)
            _el(j, "parent", link=row.parent)
            _el(j, "child", link=row.child)
            _el(j, "axis", xyz=a.way)
            most, fast = _strength(a)
            lim = a.limits or ((-ANY_REACH, ANY_REACH) if a.slides else (None, None))
            if a.limits or a.slides or most:
                _el(j, "limit", lower=lim[0], upper=lim[1], effort=most, velocity=fast or ANY_SPEED[a.slides])
            _el(j, "dynamics", damping=0.0, friction=a.friction)
            if a.follows:
                lead, k, off = a.follows
                _el(j, "mimic", joint=lead.name, multiplier=k, offset=off)
    for s in r.sensors:
        if s.kind == "bumper":
            continue
        _el(top, "link", name=_sensor_link(r, s))
        j = _el(top, "joint", name=f"{_sensor_link(r, s)}_joint", type="fixed")
        _origin(j, s.at)
        _el(j, "parent", link=s.link.name)
        _el(j, "child", link=_sensor_link(r, s))
        _sdf_sensor(_el(top, "gazebo", reference=_sensor_link(r, s)), r, s, None, _sensor_link(r, s))
    for link in r.links:
        g = _el(top, "gazebo", reference=link.name)
        for mu in ("mu1", "mu2"):
            _el(g, mu, _grip(r, link.members[0]))
    if ros:
        _control(top, r)
    head = f"{r.title}, written by Colosseum. Metres, kilograms, seconds and radians."
    if ros:
        top.set("xmlns:xacro", "http://www.ros.org/wiki/xacro")
    return _written(top, r, head)


def _free_name(r: Robot, name: str) -> str:
    return _plain(name, {n.lower() for j in (*r.joints, *r.loops) for n in (j.id, *(a.name for a in j.axes))})


def _sensor_link(r: Robot, s: Sensor) -> str:
    return _plain(f"{s.ref}_link", {k.name.lower() for k in r.links})


def _origin(up, T):
    _el(up, "origin", xyz=T[:3, 3], rpy=_angles(T[:3, :3]))


def _strength(a: Axis) -> tuple[float, float | None]:
    """The most force or torque, and speed, that reach this axis from its own motor or the one it follows."""
    if a.follows:
        lead, k, _ = a.follows
        return (lead.most or 0.0) / abs(k), lead.fast * abs(k) if lead.fast else None
    return a.most or 0.0, a.fast


def _control(top, r: Robot):
    """What ros2_control needs to know. The hardware is pretend unless Gazebo or a real driver is named."""
    _el(top, "xacro:arg", name="hardware", default="mock_components/GenericSystem")
    _el(top, "xacro:arg", name="gazebo", default="false")
    c = _el(top, "ros2_control", name=f"{r.name}_system", type="system")
    _el(_el(c, "hardware"), "plugin", "$(arg hardware)")
    for a in r.axes:
        j = _el(c, "joint", name=a.name)
        if a.moves:
            kind = _command(a)
            e = _el(j, "command_interface", name=kind)
            low, high = _reach(a) if kind == "position" else (-a.fast, a.fast)
            if low is not None:
                _el(e, "param", low, name="min")
                _el(e, "param", high, name="max")
        _el(_el(j, "state_interface", name="position"), "param", a.rest, name="initial_value")
        _el(j, "state_interface", name="velocity")
    g = _el(_el(top, "xacro:if", value="$(arg gazebo)"), "gazebo")
    p = _el(g, "plugin", filename="libgz_ros2_control-system.so", name="gz_ros2_control::GazeboSimROS2ControlPlugin")
    _el(p, "parameters", f"$(find {r.name})/config/controllers.yaml")


def _command(a: Axis) -> str:
    return "velocity" if a.motor[0] == "motor" else "position"


def _reach(a: Axis) -> tuple[float | None, float | None]:
    ends = [a.motor[2]["ends"]] if a.motor[0] == "servo" else []
    ends += [a.limits] if a.limits else []
    return (max(e[0] for e in ends), min(e[1] for e in ends)) if ends else (None, None)


# ---- SDF

def _pose(up, T, to: str | None = None):
    _el(up, "pose", [*T[:3, 3], *_angles(T[:3, :3])], relative_to=to)


def _sdf_sensor(up, r: Robot, s: Sensor, touching: list[str] | None, frame: str):
    e = _el(up, "sensor", name=s.ref, type={"imu": "imu", "sonar": "gpu_lidar", "bumper": "contact"}[s.kind])
    if touching is not None:
        _pose(e, s.at)
    _el(e, "always_on", "true")
    _el(e, "update_rate", {"imu": 200.0, "sonar": 20.0, "bumper": 200.0}[s.kind])
    if s.kind == "bumper":
        c = _el(e, "contact")
        for name in touching:
            _el(c, "collision", name)
        _el(c, "topic", f"{r.name}/{s.ref}")
        return
    _el(e, "topic", f"{r.name}/{s.ref}")
    _el(e, "gz_frame_id" if touching is None else "frame_id", frame)
    if s.kind == "sonar":
        box = _el(e, "lidar")
        scan = _el(box, "scan")
        for way in ("horizontal", "vertical"):
            w = _el(scan, way)
            for k, v in (("samples", "7"), ("resolution", "1"), ("min_angle", -math.radians(CONE)), ("max_angle", math.radians(CONE))):
                _el(w, k, v)
        rng = _el(box, "range")
        for k, v in (("min", answer.NEAR), ("max", answer.FAR), ("resolution", .003)):
            _el(rng, k, v)


def _world(top, r: Robot):
    around = surroundings(r.data)
    w = _el(top, "world", name=f"{r.name}_world")
    p = _el(w, "physics", name="steps", type="ignored")
    _el(p, "max_step_size", .001)
    _el(p, "real_time_factor", 1.0)
    for file, name in (("physics", "Physics"), ("user-commands", "UserCommands"), ("scene-broadcaster", "SceneBroadcaster"), ("contact", "Contact"), ("imu", "Imu"), ("sensors", "Sensors")):
        e = _el(w, "plugin", filename=f"gz-sim-{file}-system", name=f"gz::sim::systems::{name}")
        if name == "Sensors":
            _el(e, "render_engine", "ogre2")
    _el(w, "gravity", [0, 0, -around.gravity])
    _el(w, "magnetic_field", np.array(around.magnetic_ut) * 1e-6)
    _el(_el(w, "atmosphere", type="adiabatic"), "temperature", around.temperature + 273.15)
    _el(_el(w, "wind"), "linear_velocity", around.wind)
    sun = _el(w, "light", name="sun", type="directional")
    _pose(sun, _move(p=[0, 0, 10]))
    _el(sun, "direction", [-.5, .1, -.9])
    if around.floor:
        m = _el(w, "model", name="floor")
        _el(m, "static", "true")
        link = _el(m, "link", name="link")
        for tag in ("collision", "visual"):
            e = _el(link, tag, name=tag)
            plane = _el(_el(e, "geometry"), "plane")
            _el(plane, "normal", _tilt(around.floor_tilt)[:, 2])
            _el(plane, "size", "100 100")
            if tag == "collision":
                # The engine takes the lower friction of the two, and each part has its own on this floor.
                _friction(e, max(1.0, *(_grip(r, c) for k in r.links for c in k.members)))
    return w


def _friction(up, mu: float, bounce: float | None = None):
    s = _el(up, "surface")
    if bounce is not None:
        b = _el(s, "bounce")
        _el(b, "restitution_coefficient", bounce)
    ode = _el(_el(s, "friction"), "ode")
    _el(ode, "mu", mu)
    _el(ode, "mu2", mu)


def sdf(r: Robot, meshes: Meshes, where: str = "../meshes/", world=True, model=True) -> str:
    """A world for Gazebo with the robot in it. Without loops the joints stand at 0; with them the robot stands as it is designed, and the joints count from there."""
    top = _el(None, "sdf", version=SDF_VERSION)
    w = _world(top, r) if world else top
    if model:
        _sdf_model(w, r, meshes, where)
    shift = " Its joints count from where the design has them, because a loop only closes there." if r.loops and any(abs(a.rest) > 1e-9 for a in r.axes) else ""
    return _written(top, r, f"{r.title}, written by Colosseum for {RELEASE.split(' with ')[1]}. Metres, kilograms, seconds and radians.{shift}")


def _sdf_model(up, r: Robot, meshes: Meshes, where: str):
    whole, rest = ("ball",), {a.name: a.rest for x in (*r.joints, *r.loops) for a in x.axes} if r.loops else {}
    e, shares, poses = _el(up, "model", name=r.name), _shares(r, whole), r.poses(rest)
    _pose(e, _move(p=[0, 0, r.lift]))

    def link_(name, T, mass, centre, inertia, link=None):
        x = _el(e, "link", name=name)
        _pose(x, T)
        i = _inertial(mass, centre, inertia)
        box = _el(x, "inertial")
        _pose(box, _move(p=i.pop("centre")))
        _el(box, "mass", i.pop("mass"))
        t = _el(box, "inertia")
        for k, v in i.items():
            _el(t, k, v)
        for c in link.members if link else ():
            C, colour = _back(link.at) @ _metres(r.model.components[c].loc), _colour(r, c)
            v = _el(x, "visual", name=c)
            _pose(v, C)
            _el(_el(_el(v, "geometry"), "mesh"), "uri", where + meshes.visual(c))
            m = _el(v, "material")
            _el(m, "ambient", colour)
            _el(m, "diffuse", colour)
            for k, file in enumerate(meshes.solid(c)):
                h = _el(x, "collision", name=f"{c}_hit{k + 1}")
                _pose(h, C)
                _el(_el(_el(h, "geometry"), "mesh", optimization="convex_hull"), "uri", where + file)
                _friction(h, _grip(r, c), _bounce(r, c))
        for s in r.sensors:
            if s.link is link:
                _sdf_sensor(x, r, s, [f"{s.component}_hit{k + 1}" for k in range(len(meshes.solid(s.component)))], name)

    for link in r.links:
        keep = 1 - SHARE * shares.get(link.name, 0)
        link_(link.name, poses[link.name], link.mass * keep, link.centre, link.inertia * keep, link)
    if r.held:
        j = _el(e, "joint", name=_free_name(r, "base_joint"), type="fixed")
        _el(j, "parent", "world")
        _el(j, "child", r.links[0].name)
    for x in (*r.joints, *r.loops):         # the ones that close a loop last, because an engine that can't do loops drops the later of two
        rows, between = _rows(x, bool(rest), x.type in whole)
        child = poses[x.child.name]
        end = poses[x.parent.name] @ x.reach(rest)
        frames = {}
        for name, T in between:
            frames[name] = poses[x.parent.name] @ T if rest else end
            link_(name, frames[name], x.child.mass * SHARE, *_seen_from(_back(frames[name]) @ child, x.child))
        for row in rows:
            a = row.axis
            j = _el(e, "joint", name=row.name, type="ball" if a is None else _kind(a))
            _pose(j, _back(child) @ end if row.child == x.child.name else np.eye(4))
            _el(j, "parent", row.parent)
            _el(j, "child", row.child)
            if a is None:
                continue
            ax = _el(j, "axis")
            _el(ax, "xyz", a.way)
            low, high = a.limits or (-1e16, 1e16)
            shift = rest.get(a.name, 0.0)
            lim = _el(ax, "limit")
            _el(lim, "lower", low - shift if a.limits else low)
            _el(lim, "upper", high - shift if a.limits else high)
            most, fast = _strength(a)
            if most:
                _el(lim, "effort", most)
            if fast:
                _el(lim, "velocity", fast)
            d = _el(ax, "dynamics")
            for k, v in (("damping", 0.0), ("friction", a.friction), ("spring_reference", 0.0), ("spring_stiffness", 0.0)):
                _el(d, k, v)
            if a.follows:
                lead, k, off = a.follows
                m = _el(ax, "mimic", joint=lead.name)
                for tag, v in (("multiplier", k), ("offset", off + k * rest.get(lead.name, 0.0) - rest.get(a.name, 0.0)), ("reference", 0.0)):
                    _el(m, tag, v)


def _seen_from(T: np.ndarray, link: Link) -> tuple[np.ndarray, np.ndarray]:
    """A link's centre and a share of its inertia, in another frame. T: the link in that frame."""
    return T[:3, :3] @ link.centre + T[:3, 3], T[:3, :3] @ link.inertia @ T[:3, :3].T * SHARE


# ---- MuJoCo

def mjcf(r: Robot, meshes: Meshes, where: str = "../meshes", place=None) -> str:
    """The robot as MJCF, standing as it is designed. Every joint reads as it does in the design, in rad and m. place: a training.Place with what is round it and how its surfaces grip."""
    around, rest = surroundings(r.data), r.rest()
    top = _el(None, "mujoco", model=r.name)
    _el(top, "compiler", angle="radian", meshdir=where, autolimits="true")
    dt = _pace(r)
    # With the usual pyramids and impratio 1, wheels creep: a 30 mm one that turns once a second goes 183.7 mm instead of 188.5. With these it goes 186.5.
    _el(top, "option", timestep=dt, integrator="implicitfast", cone="elliptic", impratio=10, gravity=[0, 0, -around.gravity], density=around.density, viscosity=around.viscosity, wind=around.wind, magnetic=np.array(around.magnetic_ut) * 1e-6)
    default = _el(top, "default")
    for name, more in (("seen", {"contype": "0", "conaffinity": "0", "group": "2"}), ("hit", {"group": "3", "priority": "1"})):
        _el(_el(default, "default", class_=name), "geom", type="mesh", **more)
    asset, world = _el(top, "asset"), _el(top, "worldbody")
    files = {f for k in r.links for c in k.members for f in (meshes.visual(c), *meshes.solid(c))}
    corners = meshes.corners()
    for f in sorted(files):
        # Newton leaves a hull 64 corners unless it is told more. A round skid that lost some on one side pulled the rover of doc/robot-learning 60 mm aside in a metre.
        _el(asset, "mesh", name=f.removesuffix(".stl"), file=f, maxhullvert=n if (n := corners.get(f, 0)) > 64 else None)
    _el(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    if around.floor and place is None:
        _el(world, "geom", name="floor", type="plane", size="0 0 0.05", quat=_quat(_tilt(around.floor_tilt)), friction=[around.grip(around.floor_material, around.floor_material), .005, .0001], rgba="0.55 0.5 0.45 1")
    stiff = {"solref": [4 * dt, 1], "solimp": [.99, .999, .001]}
    equal, actuators, sensors, contact, tendons = (_el(None, k) for k in ("equality", "actuator", "sensor", "contact", "tendon"))
    children, extra, taken = {}, {}, {}
    for e in r.joints:
        children.setdefault(e.parent.name, []).append(e)
    closing = _closing(r)
    for e in closing:
        extra.setdefault(e.parent.name, []).append(e)
        taken[e.child.name] = taken.get(e.child.name, 0) + 1

    def within(name: str, middle: float, play: float, **joints):
        """Keeps a sum of joints within a play."""
        t = _el(tendons, "fixed", name=name, range=[middle - play / 2, middle + play / 2], solreflimit=stiff["solref"], solimplimit=stiff["solimp"])
        for k, times in joints.items():
            _el(t, "joint", joint=k, coef=times)

    def moves(up, body, e: Edge):
        """MuJoCo turns and slides the body from where it is drawn, so each axis is given as it lies there."""
        if e.type == "ball":
            _el(body, "joint", name=e.id, type="ball")
            return
        end, T = _back(e.reach({a.name: a.rest for a in e.axes})), e.zero
        for a in e.axes:
            here, kind = end @ T, "slide" if a.slides else "hinge"
            rotor = dict(armature=a.motor[2]["rotor"] if a.moves and a.motor[0] == "motor" else None, damping=a.most / a.fast if a.moves and a.motor[0] == "servo" else None)
            rubs = a.motor[2]["rubs"] if a.moves and a.motor[0] == "motor" else 0
            if _loose(a):       # what the motor turns is a body of its own, and the joint has the play to it. Much lighter than what its damping does in a step, a servo's would shake itself to pieces
                w = _el(up, "body", name=f"{a.name}_rotor", pos=T[:3, 3], quat=_quat(T[:3, :3]))
                _el(w, "inertial", pos="0 0 0", mass=1e-6, diaginertia="1e-12 1e-12 1e-12")
                _el(w, "joint", name=f"{a.name}_rotor", type=kind, axis=a.way, ref=a.rest, frictionloss=rubs or None, **{**rotor, "armature": rotor["armature"] or dt * a.most / a.fast})
                within(f"{a.name}_play", 0.0, a.play, **{a.name: 1, f"{a.name}_rotor": -1})
                rotor, rubs = {}, 0
            _el(body, "joint", name=a.name, type=kind, pos=None if a.slides else here[:3, 3], axis=here[:3, :3] @ a.way, ref=a.rest, range=a.limits, frictionloss=(a.friction + rubs) or None, **rotor)
            T = T @ _step(a, a.rest)

    def body_(up, link: Link, T, e: Edge | None):
        b = _el(up, "body", name=link.name, pos=T[:3, 3], quat=_quat(T[:3, :3]))
        if e:
            moves(up, b, e)
        elif link.name not in r.still:
            _el(b, "freejoint", name=_free_name(r, f"{link.name}_free" if link in r.beside else "free"))
        keep, I = 1 - SHARE * taken.get(link.name, 0), link.inertia
        _el(b, "inertial", pos=link.centre, mass=link.mass * keep, fullinertia=np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]) * keep)
        for c in link.members:
            C = _back(link.at) @ _metres(r.model.components[c].loc)
            pose = dict(pos=C[:3, 3], quat=_quat(C[:3, :3]))
            _el(b, "geom", class_="seen", name=c, mesh=meshes.visual(c).removesuffix(".stl"), rgba=_colour(r, c), **pose)
            for k, f in enumerate(meshes.solid(c)):
                name, mesh = f"{c}_hit{k + 1}", f.removesuffix(".stl")
                if place and r.beside and link.name in r.still:
                    for grip, more in place.stands(c, name):
                        _el(b, "geom", class_="hit", mesh=mesh, friction=[grip, .005, .0001], **more, **pose)
                    continue
                _el(b, "geom", class_="hit", name=name, mesh=mesh, friction=[_grip(r, c), .005, .0001], **(place.meets(c, name) if place else {}), **pose)
        for s in r.sensors:
            if s.link is link:
                _mj_sensor(b, sensors, r, s)
        for x in r.loops:
            for one, side in ((x.parent, "a"), (x.child, "b")):
                if one is link and x not in closing:
                    J = _back(link.at) @ x.parent.at @ x.reach({a.name: a.rest for a in x.axes})
                    for k, z in enumerate(_grips(x)):
                        _el(b, "site", name=f"{x.id}_{side}{k + 1}", pos=J[:3, 3] + J[:3, :3] @ z, size=.001)
        for x in extra.get(link.name, []):
            near = x.reach({a.name: a.rest for a in x.axes})
            g = _el(b, "body", name=f"{x.id}_end", pos=near[:3, 3], quat=_quat(near[:3, :3]))
            moves(b, g, x)
            centre, I = _seen_from(_back(x.parent.at @ near) @ x.child.at, x.child)
            _el(g, "inertial", pos=centre, mass=x.child.mass * SHARE, fullinertia=[I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])
        for x in children.get(link.name, []):
            body_(b, x.child, x.reach({a.name: a.rest for a in x.axes}), x)

    for root in (r.links[0], *r.beside):
        body_(world, root, _move(p=[0, 0, r.lift]) @ root.at, None)
    for x in r.loops:
        if x in closing:
            _el(equal, "weld", name=x.id, body1=f"{x.id}_end", body2=x.child.name, **stiff)
        else:
            for k in range(len(_grips(x))):
                _el(equal, "connect", name=f"{x.id}_{k + 1}", site1=f"{x.id}_a{k + 1}", site2=f"{x.id}_b{k + 1}", **stiff)
    for a in [a for e in (*r.joints, *closing) if e.type != "ball" for a in e.axes]:
        if a.follows:
            by, k, play = a.teeth
            if play:
                within(f"{a.name}_follows", a.rest - k * by.rest, play, **{a.name: 1, by.name: -k})
            else:
                _el(equal, "joint", name=f"{a.name}_follows", joint1=a.name, joint2=by.name, polycoef=[0, k, 0, 0, 0], **stiff)
        elif a.motor:
            _mj_motor(actuators, a)
        for ref, kind in a.sensors:
            if kind != "SWITCH":
                _el(sensors, "jointpos", name=ref, joint=a.name)
    meshes.touching = _touching(r, meshes) if meshes.touching is None else meshes.touching
    for one, other in meshes.touching:
        _el(contact, "exclude", body1=one, body2=other)
    if place:
        place.fill(asset, world)
    for e in (contact, tendons, equal, actuators, sensors):
        if len(e):
            top.append(e)
    return _written(top, r, f"{r.title}, written by Colosseum for MuJoCo. Metres, kilograms, seconds and radians. Motors take volts, and servos and joints with only a torque take a position.")


def _closing(r: Robot) -> list[Edge]:
    """The joints that close a loop with a body of their own in the MuJoCo file. The others are held by points."""
    return [e for e in r.loops if e.type != "ball" and not (e.type == "revolute" and not e.axes[0].limits and not e.axes[0].friction and not e.axes[0].motor)]


def _grips(e: Edge) -> list[np.ndarray]:
    """The points along a joint that hold two links together. Two points make a hinge."""
    if e.type == "ball":
        return [np.zeros(3)]
    wide = max(.001, 2 * math.sqrt(max(np.linalg.eigvalsh(e.child.inertia)) / e.child.mass))
    return [np.array([0, 0, -wide / 2]), np.array([0, 0, wide / 2])]


def _heavy(j: Edge, a: Axis) -> float:
    """What the link behind a joint weighs along it, in kg or kg m2."""
    return j.child.mass if a.slides else float(a.way @ (j.child.inertia + j.child.mass * _shift(j.child.centre)) @ a.way)


def _pace(r: Robot) -> float:
    """Steps short enough that a joint's full push can't throw a light link past where it should stop."""
    dt = .001
    for j in r.joints:
        for a in j.axes:
            if a.moves and a.motor[0] != "motor":
                soft = .002 if a.slides else SOFT
                if a.fast:
                    dt = min(dt, .2 * soft / a.fast)
                    continue
                dt = min(dt, math.sqrt(_heavy(j, a) * soft / (4 * a.most)))
    return float(f"{max(dt, 2e-5):.1g}")


def _mj_motor(up, a: Axis):
    kind, ref, n = a.motor
    joint = f"{a.name}_rotor" if _loose(a) else a.name
    if kind == "motor":
        # The torque from the volts, less what the turning motor makes against them. What rubs is in the joint.
        k = n["push"] * (1 - n["lost"]) / n["ohm"]
        _el(up, "general", name=ref, joint=joint, gaintype="fixed", biastype="affine", gainprm=k * n["way"], biasprm=[0, 0, -k * n["push"]], ctrlrange=[-n["volts"], n["volts"]])
        return
    # A servo's push falls evenly with its speed. That part is the joint's damping, so that it still holds when the push is at its most.
    soft = SOFT if not a.slides else .002
    low, high = _reach(a)
    _el(up, "position", name=ref, joint=joint, kp=a.most / soft, ctrlrange=None if low is None else [low, high], forcerange=[-a.most, a.most], dampratio=None if a.fast else 1.0)


def _mj_sensor(body, sensors, r: Robot, s: Sensor):
    if s.kind == "imu":
        _el(body, "site", name=s.ref, pos=s.at[:3, 3], quat=_quat(s.at[:3, :3]), size=.002)
        _el(sensors, "accelerometer", name=f"{s.ref}_speeding", site=s.ref)
        _el(sensors, "gyro", name=f"{s.ref}_turning", site=s.ref)
    elif s.kind == "sonar":
        for k in range(7):
            tilt, turn = (0.0, 0.0) if k == 0 else (math.radians(CONE), (k - 1) * math.pi / 3)
            z = np.array([math.cos(tilt), math.sin(tilt) * math.cos(turn), math.sin(tilt) * math.sin(turn)])
            y = np.cross(z, [0, 1, 0]) / np.linalg.norm(np.cross(z, [0, 1, 0]))
            _el(body, "site", name=f"{s.ref}_{k}", pos=s.at[:3, 3], quat=_quat(s.at[:3, :3] @ np.column_stack([np.cross(y, z), y, z])), size=.001)
            _el(sensors, "rangefinder", name=f"{s.ref}_{k}", site=f"{s.ref}_{k}", cutoff=answer.FAR)
    else:
        comp = r.model.components[s.component]
        T, points = _back(s.link.at) @ _metres(comp.loc), solid_of(comp).points
        middle, half = (points.max(0) + points.min(0)) / 2, np.ptp(points, 0) / 2 + .0005
        _el(body, "site", name=s.ref, type="box", pos=T[:3, :3] @ middle + T[:3, 3], quat=_quat(T[:3, :3]), size=half, rgba="0 0 0 0")
        _el(sensors, "touch", name=s.ref, site=s.ref)


def _touching(r: Robot, meshes: Meshes) -> list[tuple[str, str]]:
    """Links that a joint or gears tie together, or whose pieces already overlap in the design. They don't push on each other, as in Atlas's own movement for the jointed ones."""
    pairs = {frozenset((e.parent.name, e.child.name)) for e in (*r.joints, *r.loops)}
    axis = {a.name: e.child.name for e in r.joints for a in e.axes}
    pairs |= {frozenset((axis[a.name], axis[a.follows[0].name])) for a in r.axes if a.follows}
    shapes = {}
    for link in r.links:
        placed = [p @ T[:3, :3].T + T[:3, 3] for c in link.members for T in [_metres(r.model.components[c].loc)] for p in meshes.pieces[r.model.components[c].part]]
        shapes[link.name] = placed, np.array([[*p.min(0), *p.max(0)] for p in placed]).reshape(-1, 6)
    names, overlap = [k.name for k in r.links], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if frozenset((a, b)) in pairs:
                continue
            (pa, ba), (pb, bb) = shapes[a], shapes[b]
            hit = (ba[:, None, :3] < bb[None, :, 3:]).all(2) & (bb[None, :, :3] < ba[:, None, 3:]).all(2)
            if any((_hull(pa[k]) ^ _hull(pb[q])).volume() > 1e-4 * min(_volume(pa[k]), _volume(pb[q])) * 1e9 for k, q in np.argwhere(hit)):
                overlap.append((a, b))
    if overlap and not any("don't push on each other" in n for n in r.notes):
        shown = ", ".join(f"{a} and {b}" for a, b in overlap[:4])
        r.notes.append(f"The simplified shapes of {shown}{' and others' if len(overlap) > 4 else ''} overlap where they stand, so in MuJoCo they don't push on each other.")
    return [tuple(sorted(p)) for p in sorted(pairs, key=sorted) if len(p) == 2] + overlap


# ---- the ROS 2 package

def _package_xml(r: Robot) -> str:
    top = _el(None, "package", format="3")
    for tag, text in (("name", r.name), ("version", "0.1.0"), ("description", f"{r.title}: its description, controllers and simulation, written by Colosseum")):
        _el(top, tag, text)
    _el(top, "maintainer", "Your name", email="you@example.com")
    _el(top, "license", "TODO: choose a licence")
    _el(top, "buildtool_depend", "ament_cmake")
    needs = ["controller_manager", "gz_ros2_control", "joint_state_broadcaster", "joint_state_publisher_gui", "launch", "launch_ros", "robot_state_publisher", "ros_gz_bridge", "ros_gz_sim", "rviz2", "xacro"]
    kinds = {_command(a) for a in r.axes if a.moves}
    needs += ["joint_trajectory_controller"] * ("position" in kinds) + ["forward_command_controller"] * ("velocity" in kinds)
    for n in sorted(needs):
        _el(top, "exec_depend", n)
    x = _el(top, "export")
    _el(x, "build_type", "ament_cmake")
    _el(x, "gazebo_ros", gazebo_model_path="${prefix}/..")
    ET.indent(top)
    return ('<?xml version="1.0"?>\n<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>\n' + ET.tostring(top, encoding="unicode") + "\n")


def _cmake(r: Robot) -> str:
    return f"""cmake_minimum_required(VERSION 3.20)
project({r.name})

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch meshes mjcf sdf train urdf worlds{" isaac" if r.place else ""}
  DESTINATION share/${{PROJECT_NAME}})

ament_package()
"""


def _controllers(r: Robot) -> tuple[str, list[str]]:
    by = {k: [a.name for a in r.axes if a.moves and _command(a) == k] for k in ("position", "velocity")}
    names, lines = ["joint_state_broadcaster"], ["controller_manager:", "  ros__parameters:", "    update_rate: 500  # Hz", "    joint_state_broadcaster:", "      type: joint_state_broadcaster/JointStateBroadcaster"]
    lists = lambda key, joints: [f"    {key}:", *(f"      - {j}" for j in joints)]
    if by["position"]:
        names.append("position_controller")
        lines += ["", "position_controller:", "  ros__parameters:", "    type: joint_trajectory_controller/JointTrajectoryController", *lists("joints", by["position"]), *lists("command_interfaces", ["position"]), *lists("state_interfaces", ["position", "velocity"])]
    if by["velocity"]:
        names.append("velocity_controller")
        lines += ["", "velocity_controller:", "  ros__parameters:", "    type: forward_command_controller/ForwardCommandController", *lists("joints", by["velocity"]), "    interface_name: velocity"]
    return "\n".join(lines) + "\n", names


def _bridge(r: Robot) -> str:
    rows = [("/clock", "clock", "rosgraph_msgs/msg/Clock", "gz.msgs.Clock")]
    rows += [(f"/{r.name}/{s.ref}", f"{r.name}/{s.ref}", *(("sensor_msgs/msg/Imu", "gz.msgs.IMU") if s.kind == "imu" else ("sensor_msgs/msg/LaserScan", "gz.msgs.LaserScan"))) for s in r.sensors if s.kind != "bumper"]
    return "\n".join(f'- ros_topic_name: "{a}"\n  gz_topic_name: "{b}"\n  ros_type_name: "{c}"\n  gz_type_name: "{d}"\n  direction: GZ_TO_ROS' for a, b, c, d in rows) + "\n"


def _rviz(r: Robot) -> str:
    return f"""Visualization Manager:
  Displays:
    - Class: rviz_default_plugins/Grid
      Enabled: true
      Name: Grid
    - Class: rviz_default_plugins/RobotModel
      Description Source: Topic
      Description Topic:
        Value: /robot_description
      Enabled: true
      Name: RobotModel
    - Class: rviz_default_plugins/TF
      Enabled: false
      Name: TF
  Global Options:
    Fixed Frame: {'world' if r.held else 'base_link'}
  Tools:
    - Class: rviz_default_plugins/Interact
    - Class: rviz_default_plugins/MoveCamera
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: {max(.2, 4 * _size(r)):.3g}
"""


def _size(r: Robot) -> float:
    spots = [_metres(r.model.components[c].loc)[:3, 3] for k in r.links for c in k.members]
    return float(np.ptp(np.array(spots), 0).max()) + max(float(np.ptp(solid_of(r.model.components[c]).points, 0).max()) for k in r.links for c in k.members)


_LAUNCH = '''"""{about}"""
from launch import LaunchDescription
{imports}

PACKAGE = {name!r}


def generate_launch_description():
    share = FindPackageShare(PACKAGE)
    description = ParameterValue(Command(['xacro ', PathJoinSubstitution([share, 'urdf', PACKAGE + '.urdf.xacro']){hardware}]), value_type=str)
    return LaunchDescription([
{nodes}
    ])
'''


def _launches(r: Robot, controllers: list[str]) -> dict[str, str]:
    start = r.links[0].at[:3, 3] + [0, 0, r.lift]
    usual = ["from launch.substitutions import Command, PathJoinSubstitution", "from launch_ros.actions import Node", "from launch_ros.parameter_descriptions import ParameterValue", "from launch_ros.substitutions import FindPackageShare"]
    state = lambda sim: f"        Node(package='robot_state_publisher', executable='robot_state_publisher', parameters=[{{'robot_description': description{', ' + repr('use_sim_time') + ': True' if sim else ''}}}]),"
    look = "        Node(package='rviz2', executable='rviz2', arguments=['-d', PathJoinSubstitution([share, 'config', 'view.rviz'])]),"
    spawn = f"        Node(package='controller_manager', executable='spawner', arguments=[{', '.join(map(repr, controllers))}, '--param-file', PathJoinSubstitution([share, 'config', 'controllers.yaml'])]),"
    text = lambda about, nodes, more=(), hardware="": _LAUNCH.format(about=about, name=r.name, nodes="\n".join(nodes), hardware=hardware,
                                                                     imports="\n".join(sorted([*usual, *more])).replace("import Command,", "import Command, LaunchConfiguration," if "LaunchConfiguration" in hardware else "import Command,"))
    where = [] if r.held else [f"'-x', '{start[0]:.6g}', '-y', '{start[1]:.6g}', '-z', '{start[2]:.6g}'"]
    return {
        "view.launch.py": text("Look at the robot in RViz and move its joints with sliders.", [state(False), "        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui'),", look]),
        "control.launch.py": text("Run the controllers with pretend motors. Name a real driver with hardware:= to run the real ones.",
                                  ["        DeclareLaunchArgument('hardware', default_value='mock_components/GenericSystem', description='The ros2_control hardware plugin'),", state(False),
                                   "        Node(package='controller_manager', executable='ros2_control_node', parameters=[PathJoinSubstitution([share, 'config', 'controllers.yaml'])], output='both'),", spawn, look],
                                  ["from launch.actions import DeclareLaunchArgument"], ", ' hardware:=', LaunchConfiguration('hardware')"),
        "gazebo.launch.py": text("Run the robot and its controllers in Gazebo.",
                                 ["        IncludeLaunchDescription(PathJoinSubstitution([FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py']),",
                                  f"                                 launch_arguments={{'gz_args': ['-r ', PathJoinSubstitution([share, 'worlds', PACKAGE + '.sdf'])], 'on_exit_shutdown': 'true'}}.items()),", state(True),
                                  f"        Node(package='ros_gz_sim', executable='create', arguments=[{', '.join(["'-topic'", "'robot_description'", "'-name'", 'PACKAGE', *where])}]),",
                                  "        Node(package='ros_gz_bridge', executable='parameter_bridge', parameters=[{'config_file': PathJoinSubstitution([share, 'config', 'bridge.yaml'])}]),", spawn],
                                 ["from launch.actions import IncludeLaunchDescription"], ", ' gazebo:=true hardware:=gz_ros2_control/GazeboSimSystem'")}


def _readme(r: Robot, controllers: list[str], place=None) -> str:
    drives = "\n".join(f"- `{a.name}`: {_command(a)} in {('m' if a.slides else 'rad') + ('/s' if _command(a) == 'velocity' else '')}" + (f", by {a.motor[1]}" if a.motor[0] != "ideal" else "") for a in r.axes if a.moves) or "- none: no joint has a motor"
    return f"""# {r.name}

{r.title}, written by Colosseum as a package for {RELEASE}. Lengths are in metres and angles in radians.

Put this folder in the `src` of a workspace, then:

```
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select {r.name}
source install/setup.bash
ros2 launch {r.name} view.launch.py       # look at it in RViz
ros2 launch {r.name} control.launch.py    # its controllers, with pretend motors
ros2 launch {r.name} gazebo.launch.py     # in Gazebo, with its controllers
```

Without ROS: `gz sim sdf/{r.name}.sdf`, or open `mjcf/{r.name}.xml` in MuJoCo.

Joints with a motor:
{drives}

{_training(r, place)}
Fill in the maintainer and the licence in `package.xml` before you share it. For the real motors, give `control.launch.py` your board's ros2_control driver as `hardware`.

{chr(10).join('- ' + n for n in r.notes)}
"""


def _training(r: Robot, place) -> str:
    vary = "`train/ranges.json` has between what everything may lie that nobody knows exactly, and where each range comes from. `train/vary.py` gives MuJoCo a new set of values for each run of a training. Run it to see them."
    if place is None:
        return vary + "\n"
    at = _move(p=[0, 0, r.lift]) @ r.links[0].at
    p, q = at[:3, 3], _quat(at[:3, :3])
    return f"""In the scanned room {place.room.spec['file']}:

- MuJoCo: open `mjcf/{r.name}_in_room.xml`. The robot starts where it stands in the design.
- Isaac Sim and Isaac Lab: load `isaac/room.usda`, import `urdf/{r.name}.urdf` with {'a fixed' if r.held else 'a moving'} base, and put the robot at {_n(p)} m, turned by the quaternion {_n(q)} (w x y z). The room is in the same axes. Set gravity to {_n(place.around.gravity)} m/s². {place.isaac_note()} `isaac` in `train/ranges.json` has the same ranges as events for Isaac Lab. This robot hasn't been opened in Isaac.
- Isaac Lab on Newton: import `mjcf/{r.name}.xml` instead, which has the grip, the floor and the motors' friction and rotors, and leave the room's own floor out. Newton doesn't multiply grips.

{vary}
"""


def export(design, folder: Path, apart: bool = False, **settings) -> tuple[Robot, list[Path]]:
    """Writes the ROS 2 package with every file in it, to a folder named after the robot. Files from an earlier time that it no longer has are removed, unless they were changed.
    apart: also what nothing joins to the robot. If there is any, only the files for MuJoCo are written."""
    if strange := [k for k in settings if k not in SETTINGS]:
        raise CommandError(f"there is no setting {', '.join(strange)}; there is {', '.join(SETTINGS)}")
    from . import training
    room = settings.pop("room", None)
    r = robot(design, apart=apart, **settings)
    own, shapes = Path(folder) / r.name, Meshes(r)
    out = shapes.write(own / "meshes")
    found = training.around(r) if room is not False else None
    if room and not found:
        raise CommandError("there is no scanned room round this design" if not r.data.get("room") else "there is no floor now, so the scanned room is left out. Set the surroundings to have a floor")
    places = {f"{r.name}.xml": training.Place(r, None, None)}
    models = {f"mjcf/{r.name}.xml": mjcf(r, shapes, place=places[f"{r.name}.xml"])}      # first, because it finds what overlaps, which the other files mention
    inside = None
    if found:
        inside = places[f"{r.name}_in_room.xml"] = training.Place(r, *found)
        r.notes += inside.notes()
        if r.held and settings.get("held") is None:
            r.notes.append(f"{r.links[0].name} is held still, because the design grounds it. If it should drive or walk about, export it with a base that can move.")
        models[f"mjcf/{r.name}_in_room.xml"] = mjcf(r, shapes, place=inside)
        models |= {f"meshes/{k}": text for k, text in inside.files.items()} | {"isaac/room.usda": training.usda(r, inside)}
    unsure = training.ranges(design, r, places)
    r.notes += training.untaken(unsure)
    r.place, r.plain = inside, places[f"{r.name}.xml"]
    models |= {"train/ranges.json": json.dumps(unsure, indent=1), "train/vary.py": (training.KIT / "vary.py").read_text(encoding="utf-8")}
    texts = models
    if not r.beside:
        yaml, controllers = _controllers(r)
        texts = {"package.xml": _package_xml(r), "CMakeLists.txt": _cmake(r), "README.md": _readme(r, controllers, inside), "config/controllers.yaml": yaml, "config/bridge.yaml": _bridge(r), "config/view.rviz": _rviz(r),
                 f"urdf/{r.name}.urdf": urdf(r, shapes), f"urdf/{r.name}.urdf.xacro": urdf(r, shapes, f"package://{r.name}/meshes/", ros=True), **models,
                 f"sdf/{r.name}.sdf": sdf(r, shapes), f"worlds/{r.name}.sdf": sdf(r, shapes, model=False), **{f"launch/{k}": v for k, v in _launches(r, controllers).items()}}
    for name, text in texts.items():
        out.append(own / name)
        out[-1].parent.mkdir(parents=True, exist_ok=True)
        out[-1].write_text(text, encoding="utf-8", newline="\n")
    now = {p.relative_to(own).as_posix(): p.stat().st_mtime_ns for p in out}
    for name in stale(own, now):
        (own / name).unlink()
    (own / MANIFEST).write_text(json.dumps(now), encoding="utf-8")
    return r, out


def stale(own: Path, now) -> list[str]:
    """Files of an earlier export into this folder that are not among those of now, and that nobody changed since."""
    try:
        before = json.loads((own / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [name for name, stamp in before.items()
            if name not in now and ".." not in Path(name).parts and not Path(name).is_absolute() and (own / name).is_file() and (own / name).stat().st_mtime_ns == stamp]


def _kept(root) -> dict:
    try:
        return json.loads((Path(root) / ".atlas" / KEPT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(design, **settings) -> tuple[Robot, list[Path]]:
    """Exports a robot into the design's export folder, and remembers how, so that the next export of everything brings it up to date."""
    r, out = export(design, design.root / "export", **settings)
    file = design.root / ".atlas" / KEPT
    file.parent.mkdir(parents=True, exist_ok=True)
    with locked(file.with_suffix(".lock")):
        tmp = file.with_name(f"{KEPT}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({**_kept(design.root), r.name: {k: v for k, v in settings.items() if v not in (None, "", [], {})}}), encoding="utf-8")
        os.replace(tmp, file)
    return r, out


def again(design, folder: Path) -> list[Path]:
    """The robots that were exported before, as the design is now. One whose folder was deleted is left out, and one that can't be made any more stays as it was."""
    out = []
    for name, settings in _kept(design.root).items():
        own = Path(folder) / name
        if not own.is_dir():
            continue
        try:
            out += export(design, folder, **settings)[1]
        except CommandError:
            try:
                out += [own / k for k in json.loads((own / MANIFEST).read_text(encoding="utf-8")) if (own / k).is_file()]
            except (OSError, ValueError):
                pass
    return out


def words(r: Robot) -> list[str]:
    """What was exported, in short."""
    def of(a: Axis) -> str:
        size, unit = (1000, "mm") if a.slides else (180 / math.pi, "°")
        said = [f"{a.limits[0] * size:.4g} to {a.limits[1] * size:.4g} {unit}" if a.limits else "no limits"]
        if a.follows:
            said.append(f"follows {a.follows[0].name}")
        elif a.motor:
            said.append(f"{a.motor[1] if a.motor[0] != 'ideal' else 'a motor'}, {a.most:.3g} {'N' if a.slides else 'N m'}")
        return f"{a.name} ({', '.join(said)})"
    base = r.links[0]
    return [f"{r.name}: {len(r.links)} links, {len(r.axes)} joints, {r.mass * 1000:.4g} g. {base.name} is the base, {'fixed to the world' if r.held else 'free to move'}.",
            *([r.place.words()] if r.place else []),
            *(["Joints: " + "; ".join(of(a) for a in r.axes[:20]) + (f"; and {len(r.axes) - 20} more" if len(r.axes) > 20 else "")] if r.axes else ["It has no joints that move."]),
            *(["Sensors: " + ", ".join(f"{s.ref} on {s.component}" for s in r.sensors)] if r.sensors else []), *r.notes]
