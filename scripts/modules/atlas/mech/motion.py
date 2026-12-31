"""How the assembly moves: gravity, friction, drag, buoyancy, magnets and motors acting on the real solids over time.

Parts that rigid joints and screws hold together move as one body. Contacts and joints are Bullet's; the other forces are
worked out here, in SI units, at every step. What a hard hit does to the parts is worked out in damage.py.
"""
from __future__ import annotations

import json
import math
import re
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import runs
from ..doc import CommandError, numbers, real
from ..elec import programs, spice
from ..elec.circuit import Circuit
from ..elec.library import fmt, in_words
from ..elec.live import Stuck
from . import under as circumstances
from .coupled import Coupled, wanted
from .damage import SHAKES, Damage, Hit, Link, Member
from .engine import CREEPS, FREE, EngineMissing, World
from .matter import GROWS, ROOM, Matter, matter
from .meshed import Teeth
from .model import Model, _mat, material, material_name, triangles
from .part import THREADS
from .reacts import Look, Rule
from .room import Room, Scene
from .surroundings import GRIP, OTHER, Surroundings, fingerprint, surroundings

FILE = "motion.json"
SKIMS = 45              # degrees from straight down. Sound that meets the floor flatter than this goes on instead of coming back.
KEPT = ("at", "frames", "pieces", "cracks", "floor", "room", "drops_at", "follow", "captions", "loose", "bends", "bent")
STORY = ("kind", "over", "notes", "events", "table")      # kept with the frames too, because the next circuit simulation takes the graphs' place
LONGEST, FRAMES, POINTS = 60.0, 900, 1500
MOST_FRAMES, MOST_PIECES = 5000, 30
MU0_4PI = 1e-7
FLOOR = "the floor"
CALM = .001          # m, how rough smooth ground is to the wind
EASE = .15e-3        # m that a piece which has broken off is made smaller all round, so that it can leave its hole
BLUFF, BALL = 1.05, .4      # drag coefficients: a cube's, and a ball's before the part that fades with speed
UNITS = {"x": "m", "y": "m", "z": "m", "speed": "m/s", "tilt": "°", "spin": "rad/s"}


# ---- shape

def mass_properties(v: np.ndarray, f: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, centre and inertia about the centre at density 1, exact for the mesh."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    volume = vol6.sum() / 6
    centre = (vol6[:, None] * (a + b + c)).sum(0) / 24 / volume
    a, b, c = a - centre, b - centre, c - centre
    s = a + b + c
    second = sum(np.einsum("i,ij,ik->jk", vol6, p, p) for p in (a, b, c, s)) / 120
    return float(volume), centre, np.trace(second) * np.eye(3) - second


def _notches(m) -> list[tuple[np.ndarray, float]]:
    """The planes of faces that meet in an inside corner, longest corner first: the places to cut a shape into convex pieces."""
    mesh = m.to_mesh()
    v, f = mesh.vert_properties[:, :3].astype(float), mesh.tri_verts
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    size = np.linalg.norm(n, axis=1)
    n = n / np.maximum(size, 1e-12)[:, None]
    seen, found = {}, defaultdict(float)
    for t, tri in enumerate(f):
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            other = seen.pop((b, a), None)
            if other is None:
                seen[a, b] = (t, int(tri[(i + 2) % 3]))
                continue
            u, tip = other
            if (v[tip] - v[a]) @ n[t] > 1e-3 and size[t] > 1e-9 and size[u] > 1e-9:
                for k in (t, u):
                    found[*np.round(n[k], 3), round(float(n[k] @ v[a]), 2)] += float(np.linalg.norm(v[b] - v[a]))
    return [(np.array(k[:3]), k[3]) for k in sorted(found, key=found.get, reverse=True)[:16]]


def convex_pieces(m, spare=.03, most=500) -> list[np.ndarray]:
    """Convex pieces whose hulls together fill the shape to within `spare` of its volume, or the best of `most`."""
    whole = m.volume()
    extra = lambda p: p.hull().volume() - p.volume()
    pieces = [(extra(p), p) for p in m.decompose()]
    while len(pieces) < most and sum(e for e, _ in pieces) > spare * whole:
        pieces.sort(key=lambda t: t[0])
        worst = pieces.pop()
        best = None
        for normal, offset in _notches(worst[1]):
            halves = [q for h in worst[1].split_by_plane(tuple(normal), offset) for q in h.decompose() if q.volume() > 1e-6 * whole]
            if len(halves) > 1 and (best is None or sum(map(extra, halves)) < best[0]):
                best = (sum(map(extra, halves)), halves)
        if best is None:
            pieces.append((0.0, worst[1]))      # nowhere to cut it: leave it whole
            continue
        pieces += [(extra(p), p) for p in best[1]]
    out = []
    for _, p in pieces:
        h = p.hull()
        if h.num_vert() > 240:
            h = h.simplify(.05)
        out.append(h.to_mesh().vert_properties[:, :3].astype(float))
    return out


@dataclass
class Solid:
    """What moving needs to know about a part, in metres in the part's own axes."""
    volume: float
    centre: np.ndarray
    inertia: np.ndarray
    points: np.ndarray


def solid_of(c) -> Solid:
    keep = c.built.__dict__
    if "_moving" not in keep:
        parts = [mass_properties(v / 1000, f) for v, f in (triangles(s) for s in c.built.solid.solids())]
        volume = sum(p[0] for p in parts)
        centre = sum(p[0] * p[1] for p in parts) / volume
        inertia = sum(i + v * _shift(at - centre) for v, at, i in parts)
        keep["_moving"] = Solid(volume, centre, inertia, c.mesh.hull().to_mesh().vert_properties[:, :3].astype(float) / 1000)
    return keep["_moving"]


def _hulls(c, driven: bool) -> list[np.ndarray]:
    """What it touches others with, in metres. A dropped part hits with its outside, but one that is driven may have to reach into a pocket."""
    kept = c.built.__dict__.setdefault("_hulls", {})
    if driven not in kept:
        kept[driven] = [p / 1000 for p in convex_pieces(c.mesh, .004 if driven else .03)]
    return kept[driven]


def _shift(r) -> np.ndarray:
    return (r @ r) * np.eye(3) - np.outer(r, r)


# ---- turning

def _turn(q: np.ndarray) -> np.ndarray:
    """Rotation matrices from quaternions x y z w."""
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _quat(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def _pose(R, p) -> np.ndarray:
    return np.array([*p, *_quat(R)])


# ---- bodies

@dataclass
class Body:
    members: list[Member]
    fixed: bool
    mass: float
    centre: np.ndarray          # in the world, when it was put together
    axes: np.ndarray            # principal axes then, as columns
    inertia: np.ndarray
    volume: float
    float_at: np.ndarray        # centre of the space it takes up, in body axes
    drag: float
    ball: bool
    places: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)      # member to its rotation and origin in body axes

    @property
    def name(self) -> str:
        return self.members[0].id


def _body(members: list[Member], drags: dict[str, float]) -> Body:
    mass, volume = sum(m.mass for m in members), sum(m.volume for m in members)
    centre = sum(m.mass * m.middle for m in members) / mass
    inertia, axes = np.linalg.eigh(sum(m.turning() + m.mass * _shift(m.middle - centre) for m in members))
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    ball = len(members) == 1 and "~" not in members[0].id and _is_ball(members[0].points)
    given = next((drags[m.of] for m in members if m.of in drags), None)
    return Body(members, any(m.held for m in members), mass, centre, axes, inertia, volume, axes.T @ (sum(m.volume * m.middle for m in members) / volume - centre),
                given if given is not None else BALL if ball else BLUFF, ball and given is None, {m.id: (axes.T @ m.R, axes.T @ (m.p - centre)) for m in members})


def _is_ball(points: np.ndarray) -> bool:
    import manifold3d as m3
    h = m3.Manifold.hull_points(points * 1000)
    return math.pi ** (1 / 3) * (6 * h.volume()) ** (2 / 3) / h.surface_area() > .985


# ---- forces

class Forces:
    """Everything that acts without touching, plus pushes."""

    def __init__(self, bodies: list[Body], hulls: list[np.ndarray], around: Surroundings, magnets, pushes, dt: float, floor=None):
        self.bodies, self.around, self.dt, self.n = bodies, around, dt, len(bodies)
        self.pushes = pushes
        self.mass = np.array([b.mass for b in bodies])
        self.volume = np.array([b.volume for b in bodies])
        # A body speeding up drags fluid along: half of what it displaces, exact for a ball.
        self.moved = self.mass + .5 * around.density * self.volume
        self.weight = np.outer(self.mass, [0, 0, -around.gravity])
        self.lift = np.outer(around.density * self.volume, [0, 0, around.gravity])
        self.float_at = np.array([b.float_at for b in bodies])
        self.least = np.array([b.inertia.min() for b in bodies])
        self.wind, self.floor = np.tile(np.array(around.wind, float), (self.n, 1)), floor       # floor: the way up from it, and how high it is
        self.most_wind = self.wind
        self.field = np.array(around.magnetic_ut, float) * 1e-6
        rows = [self._panels(h) for h in hulls]
        self.of = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(rows)])
        self.at, self.normal = np.vstack([r[0] for r in rows]), np.vstack([r[1] for r in rows])
        area = np.concatenate([r[2] for r in rows])
        self.across = np.array([math.sqrt(r[2].sum() / math.pi) for r in rows])      # the ball with as much surface
        self.push = .5 * around.density * area * np.array([b.drag for b in bodies])[self.of]
        self.balls = np.array([b.ball for b in bodies])
        self.magnet_of = np.array([k for k, _, _ in magnets], int)
        self.magnet_at = np.array([a for _, a, _ in magnets]).reshape(-1, 3)
        self.magnet = np.array([m for _, _, m in magnets]).reshape(-1, 3)

    @staticmethod
    def _panels(points: np.ndarray):
        """The outside of the hull as flat pieces, small enough that each part of a turning body feels its own speed."""
        import manifold3d as m3
        mesh = m3.Manifold.hull_points(points * 1000).to_mesh()
        tri = mesh.vert_properties[:, :3].astype(float)[mesh.tri_verts] / 1000
        longest = np.ptp(points, 0).max() / 5
        for _ in range(4):
            side = np.linalg.norm(tri - np.roll(tri, -1, 1), axis=2)
            k = side.argmax(1)
            big = side.max(1) > longest
            if not big.any() or len(tri) > 600:
                break
            t, k = tri[big], k[big]
            i = np.arange(len(t))
            a, b, c = t[i, k], t[i, (k + 1) % 3], t[i, (k + 2) % 3]
            mid = (a + b) / 2
            tri = np.concatenate([tri[~big], np.stack([a, mid, c], 1), np.stack([mid, b, c], 1)])
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / 2
        area = np.linalg.norm(cross, axis=1)
        ok = area > 0
        return tri.mean(1)[ok], cross[ok] / area[ok, None], area[ok]

    def _sum(self, of, v) -> np.ndarray:
        return np.stack([np.bincount(of, v[:, i], self.n) for i in range(3)], 1)

    def _drag(self, R, v, w):
        rho, mu = self.around.density, self.around.viscosity
        of = self.of
        r = np.einsum("nij,nj->ni", R[of], self.at)
        flow = v[of] + np.cross(w[of], r) - self.wind[of]
        hard = self.push * np.maximum(np.einsum("ij,ij->i", np.einsum("nij,nj->ni", R[of], self.normal), flow), 0)
        f = -hard[:, None] * flow
        force, torque = self._sum(of, f), self._sum(of, np.cross(r, f))
        stiff, twist = np.bincount(of, hard, self.n), np.bincount(of, hard * np.einsum("ij,ij->i", r, r), self.n)
        # Creeping flow, plus the middle of White's curve for a ball: Cd = 24/Re + 6/(1 + sqrt(Re)) + 0.4.
        past = v - self.wind
        speed = np.linalg.norm(past, axis=1)
        slow = 3 * math.pi * mu * self.across
        if mu:
            middle = self.balls * .5 * rho * math.pi / 4 * self.across ** 2 * speed * 6 / (1 + np.sqrt(rho * speed * self.across / mu))
            slow = slow + middle
        spin = math.pi * mu * self.across ** 3
        return force - slow[:, None] * past, torque - spin[:, None] * w, (stiff + slow) / self.moved, (twist + spin) / self.least

    def _magnets(self, p, R):
        k = self.magnet_of
        at = p[k] + np.einsum("nij,nj->ni", R[k], self.magnet_at)
        m = np.einsum("nij,nj->ni", R[k], self.magnet)
        force, torque = np.zeros_like(m), np.cross(m, self.field)
        for i in range(len(k)):
            for j in range(len(k)):
                if k[i] == k[j]:
                    continue
                gap = at[i] - at[j]
                r = max(float(np.linalg.norm(gap)), 1e-4)
                u, a, b = gap / r, m[j], m[i]
                torque[i] += np.cross(b, MU0_4PI / r ** 3 * (3 * u * (a @ u) - a))
                force[i] += 3 * MU0_4PI / r ** 4 * ((a @ u) * b + (b @ u) * a + (a @ b) * u - 5 * (a @ u) * (b @ u) * u)
        return self._sum(k, force), self._sum(k, torque + np.cross(at - p[k], force))

    def at_time(self, t, p, q, v, w):
        R = _turn(q)
        if self.floor and self.most_wind.any():
            # Wind is measured 10 m up. Near the ground it drops with the logarithm of the height, to nothing at the floor.
            high = np.clip(p @ self.floor[0] - self.floor[1], 0, 10)
            self.wind = self.most_wind * (np.log1p(high / CALM) / math.log1p(10 / CALM))[:, None]
        force, torque = self.weight + self.lift, np.cross(np.einsum("nij,nj->ni", R, self.float_at), self.lift)
        slowing = turning = np.zeros(self.n)
        if self.around.density or self.around.viscosity:
            f, m, slowing, turning = self._drag(R, v, w)
            force, torque = force + f, torque + m
        if len(self.magnet_of):
            f, m = self._magnets(p, R)
            force, torque = force + f, torque + m
        for k, at, f, a, b in self.pushes:
            if a <= t < b:
                force = force.copy()
                force[k] += f
                torque[k] += np.cross(R[k] @ at, f)
        # Solving for the speed at the end of the step, or thick fluid would throw light parts backwards.
        return force / (1 + self.dt * slowing)[:, None], torque / (1 + self.dt * turning)[:, None]


TURNS = .1      # rad/s, around which the friction of a joint that turns falls from its value at rest


# ---- joints

LASTS = .25         # s that a joint has to be off before its motor fell behind. Even a strong one needs a moment after a jump in what it is told
PASSES = .05        # s that a joint can be in place on its way through without having caught up


@dataclass
class Lag:
    """A while that a joint isn't where its motor should have it, and the worst of it."""
    since: float
    last: float
    drop: int = 1
    by: float = 0.0
    at: float = 0.0
    now: float = 0.0
    used: float = 0.0           # in N or N m
    against: tuple = ()         # what touched its bodies


@dataclass
class Hinge:
    """A joint while it moves. What the design calls its value, in metres or radians, and the motor or friction on it."""
    id: str
    type: str
    on: tuple[tuple[str, np.ndarray, np.ndarray], tuple[str, np.ndarray, np.ndarray]]      # each end: its part, and its frame in that part's axes
    middle: float
    start: float
    most: float | None
    rubs: float
    sticks: float = 0.0         # the friction until it moves, if that is more
    plan: list | None = None
    now: float = 0.0
    index: int = -1
    late: float = 0.0
    a: int = -1
    b: int = -1
    in_a: tuple | None = None
    in_b: tuple | None = None
    rule: Rule | None = None
    powered: bool = False       # a motor of the circuit turns it
    stuck: float | None = None  # where it jammed
    limits: list | None = None
    pair: tuple = ()            # the two bodies it is between at first. Joints with the same two share a hinge
    lag: Lag | None = None
    worst: Lag | None = None    # of the lags that lasted

    @property
    def slides(self) -> bool:
        return self.type in ("slider", "cylindrical")

    @property
    def direction(self) -> int:
        return 2 if self.slides else 5

    @property
    def off(self) -> bool:
        """Whether it is clearly not where its motor should have it."""
        return abs(self.late) > (.002 if self.slides else math.radians(3))

    def says(self, v: float) -> str:
        return fmt(v, "m") if self.slides else f"{math.degrees(v):.0f}°"

    def speed(self, state, R) -> float:
        """How fast its value changes, in m or rad a second."""
        p, _, v, w = state
        axis = (R[self.a] @ self.in_a[0])[:, 2]
        if not self.slides:
            return float((w[self.b] - w[self.a]) @ axis)
        rb = R[self.b] @ self.in_b[1]
        return float((v[self.b] + np.cross(w[self.b], rb) - v[self.a] - np.cross(w[self.a], p[self.b] + rb - p[self.a])) @ axis)

    def rub(self, state, R) -> float:
        """The most its friction holds back now, in N or N m."""
        if self.sticks <= self.rubs:
            return self.rubs
        return self.rubs + (self.sticks - self.rubs) * math.exp(-(self.speed(state, R) / (CREEPS if self.slides else TURNS)) ** 2)

    def read(self, p, R) -> float:
        Ra, Rb = R[self.a] @ self.in_a[0], R[self.b] @ self.in_b[0]
        if self.slides:
            self.now = float((p[self.b] + R[self.b] @ self.in_b[1] - p[self.a] - R[self.a] @ self.in_a[1]) @ Ra[:, 2])
        else:
            T = Ra.T @ Rb
            turned = math.atan2(T[1, 0] - T[0, 1], T[0, 0] + T[1, 1]) + self.middle
            self.now += (turned - self.now + math.pi) % (2 * math.pi) - math.pi
        return self.now

    def target(self, t) -> float:
        return float(np.interp(t, [x for x, _ in self.plan], [y for _, y in self.plan])) if self.plan else self.start


def _hinges(m: Model, drive) -> list[Hinge]:
    out = []
    for j in m.joints.values():
        if j.type in ("rigid", "fastener"):
            continue
        (ca, na), (cb, nb) = j.ends
        slides, turns = j.type in ("slider", "cylindrical"), j.type in ("revolute", "planar")
        size = .001 if slides else math.radians(1)
        lim, value = j.data.get("limits"), j.value * size
        middle = math.radians(sum(lim) / 2) if lim and turns else 0.0
        zero = m.transform(j, 0.0)
        flip = np.eye(3) if j.data.get("flush") else np.diag([1.0, -1.0, -1.0])
        A, B, Z = _mat(m.components[ca].world(na)), _mat(m.components[cb].world(nb)), _mat(zero)
        Ra, pa = A[:, :3] @ Z[:, :3] @ flip, (A[:, :3] @ Z[:, 3] + A[:, 3]) / 1000
        c, s = math.cos(middle), math.sin(middle)
        Ra = Ra @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        Rb, pb = B[:, :3] @ flip, B[:, 3] / 1000
        local = lambda c, R, p: (c, _mat(m.components[c].loc)[:, :3].T @ R, _mat(m.components[c].loc)[:, :3].T @ (p - _mat(m.components[c].loc)[:, 3] / 1000))
        most = j.data.get("torque_nm") if not slides else j.data.get("force_n")
        h = Hinge(j.id, j.type, (local(ca, Ra, pa), local(cb, Rb, pb)), middle, value, most, j.data.get("friction", 0.0), j.data.get("rest_friction", 0.0), now=value, limits=lim)
        if j.id in drive:
            plan = drive[j.id]
            if isinstance(plan, dict):
                h.rule = Rule(j.id, plan, [k for k, x in m.joints.items() if x.type not in ("rigid", "fastener")], m.components)
                if h.rule.way == ("torque" if slides else "force"):
                    raise CommandError(f"{j.id} {'slides, so it takes a force' if slides else 'turns, so it takes a torque'}")
            elif plan == "loose":
                h.most = None
            else:
                h.plan = [(t, v * size) for t, v in plan]
        out.append(h)
    # In a train of gears only the joint that is driven has a motor on it; the others would fight it.
    for one in list(drive):
        for h in out:
            if h.id not in drive and h.id in m.spread({one: 0.0}):
                h.most = None
    return out


def _ranges(h: Hinge, data: dict) -> list[tuple[float, float]]:
    lim = data["assembly"]["joints"][h.id].get("limits")
    lock, free = (0.0, 0.0), FREE
    along = turn = free
    if lim and h.slides:
        along = (lim[0] / 1000, lim[1] / 1000)
    elif lim and lim[1] - lim[0] < 359:
        half = math.radians(lim[1] - lim[0]) / 2
        turn = (-half, half)
    return {"revolute": [lock] * 5 + [turn], "slider": [lock, lock, along, lock, lock, lock], "cylindrical": [lock, lock, along, lock, lock, free],
            "planar": [free, free, lock, lock, lock, turn], "ball": [lock] * 3 + [free] * 3}[h.type]


# ---- running it

def _drive(d, joints) -> dict:
    out = {}
    for k, plan in (d or {}).items():
        if k not in joints or joints[k].type in ("rigid", "fastener", "ball"):
            raise CommandError(f"{k} isn't a joint that a motor can move; there is {', '.join(i for i, j in joints.items() if j.type not in ('rigid', 'fastener', 'ball')) or 'none'}")
        if plan == "loose" or isinstance(plan, dict):
            out[k] = plan
            continue
        if not isinstance(plan, (list, tuple)) or not plan:
            raise CommandError(f"{k} needs a list of [seconds, position], such as [[0, 0], [1, 90]], a formula such as {{\"follow\": \"30 * sin(360 * t)\"}}, or \"loose\"")
        out[k] = sorted(numbers(p, 2, f"each step of {k}") for p in plan)
    return out


def _apart(m: Model) -> list[str]:
    """Parts that no grounded part holds, and that aren't where their joints would have them."""
    out = set()
    for j in m.joints.values():
        (a, at), (b, bt) = ((m.components[c], con) for c, con in j.ends[:2])
        if j.type in ("rigid", "revolute", "ball") and not (a.placed or b.placed):
            now = [_mat(c.loc * c.connector(con).loc)[:3, 3] for c, con in ((a, at), (b, bt))]
            if abs(np.linalg.norm(now[1] - now[0]) - np.linalg.norm(_mat(m.transform(j))[:3, 3])) > 1:
                out.add(b.id)
    return sorted(out)


def simulate(data: dict, params: dict, seconds: float | None = None, show=None, release: bool = False, lift: float = 0, drive: dict | None = None, push: list | None = None, throw: dict | None = None,
             limit: float = spice.PATIENCE, damage: bool = True, drops: int = 1, land: str = "as it is", free: list | None = None, circuit: bool = True, inputs: dict | None = None, tell=None, jam: dict | None = None, other: dict | None = None, under: dict | None = None) -> dict:
    """seconds: how long, or None to go on until everything has settled.
    release: let go of what is grounded, so it stands on the floor. lift: how many mm above the floor or its place it starts, which also lets go.
    drive: what the motors do, {"elbow": [[0, 0], [1, 90]]} in degrees or mm, a formula (see reacts.py), or "loose". A joint with a motor and no plan holds where it is.
    circuit: run the circuit and its programs along with it when joints or sensors are tied to it. inputs: what is done to the circuit meanwhile, as in spice.over_time.
    push: [{"on": "lid", "force": [x, y, z] in N, "from": 0, "to": 0.1}]. throw: {"ball": {"speed": [x, y, z] in m/s, "spin": [x, y, z] in rad/s}}.
    jam: joints that seize for a while, {"elbow": [from, to]} in seconds.
    other: what is other than usual this once, as a share of it: {"grip": {"rubber": .9, "floor": .8, "walls": 1.1}, "thing_grip": {"chair": 1.1}, "weight": {"PLA": .8}, "strength": {"PLA": .6}}, by material or thing in the room.
    under: other circumstances than the design's own, {"floor": "carpet", "battery": {"BT1": 30} in % left, "load": {"base": 300} in grams on top of it, "loose": ["US1.TRIG"]}; see under.py.
    damage: hard hits bend, crack and break parts and work on the screws. limit: after this many seconds of work the hits are no longer looked into, so that it can still come to rest. drops: how many times in a row, keeping the damage.
    free: rigid joints that only park something where it starts, and hold nothing during this run.
    land: "as it is", or on every one of its "faces", "edges", "corners" or "all" 26 in turn, going round again if there are more drops."""
    seconds = None if seconds is None else real(seconds, "seconds", over=0, most=LONGEST)
    lift = real(lift, "lift", least=0, most=1e5) / 1000
    if land not in LANDINGS:
        raise CommandError(f"land must be one of {', '.join(LANDINGS)}, not {land!r}")
    drops = int(real(drops, "drops", least=1, most=200))
    if land != "as it is" and drops == 1:
        drops = len(LANDINGS[land])
    if drops > 1 and not lift:
        raise CommandError("give a height to drop it from (lift)")
    under = circumstances.checked(data, under)
    data = circumstances.put(data, under)
    m, around = Model(data, params), surroundings(data)
    m.meshes  # noqa: B018  finds the gears that don't meet
    if wrong := {**m.part_errors, **m.joint_errors, **m.mesh_errors}:
        raise CommandError(f"fix {in_words(sorted(wrong)[:4])} first, because the model isn't complete")
    if not m.components:
        raise CommandError("there is nothing in the assembly to move")
    if apart := _apart(m):
        raise CommandError(f"{in_words(apart[:4])} {'are' if len(apart) > 1 else 'is'} joined to other parts but not in place, because nothing they are joined to is grounded. Ground one of them, such as the chassis, and let go of it for this run (release)")
    release = bool(release or lift)
    drive, free = _drive(drive, m.joints), _parked(free, m.joints)
    asked = dict(release=release, lift=lift * 1000, push=push or [], throw=throw or {}, damage=bool(damage), drops=drops, land=land, free=free)
    powered = bool(circuit) and wanted(data)
    if inputs and not powered:
        raise CommandError("nothing ties the assembly to the circuit, so inputs would do nothing. Use wire_joint or mount_sensor, or atlas_simulate for the circuit alone")
    if powered and drops > 1:
        raise CommandError("the circuit can only run along with one drop. Set drops to 1, or circuit to false")
    if seconds is None and (powered or any(isinstance(p, dict) for p in drive.values())):
        seconds = 3.0
    asked.update(circuit=bool(circuit), inputs=inputs or {}, jam=_jams(jam, m.joints), other={**(other or {}), **({"load": under["load"]} if "load" in under else {})}, under=under)
    if powered:
        ckt = Circuit(data)
        powered = ckt, programs.loaded(ckt, without=True)
    for care in (0, 1, 2) if powered else (0,):
        try:
            return _simulate(m, data, around, drive, asked, seconds, limit, tell, show, powered, care)
        except Stuck as e:
            why = str(e)
    raise CommandError(f"ngspice couldn't work the circuit out while the assembly moved. It said: {why[:200]}")


def _simulate(m, data, around, drive, asked, seconds, limit, tell, show, powered, care) -> dict:
    drops = asked["drops"]
    try:
        run = Run(m, data, around, drive, asked, seconds, limit * (1 + .5 * (drops - 1)), tell)
        if all(b.fixed for b in run.bodies):
            raise CommandError("everything is held still, by the ground or by rigid joints. Let go of it (release), or add a joint that moves")
        try:
            if powered:
                run.circuit = Coupled(run, *powered, asked["inputs"], seconds, care)
            for n in range(drops):
                if not run.drop(n):
                    break
            if powered:
                run.circuit.finish()
            return run.result([show] if isinstance(show, str) else list(show or []))
        finally:
            run.world.close()
            if run.scene:
                run.scene.close()
            if run.circuit:
                run.circuit.close()
    except EngineMissing as e:
        raise CommandError(str(e)) from None


def _jams(jam, joints) -> dict[str, tuple[float, float]]:
    out = {}
    for id, when in (jam or {}).items():
        if id not in joints or joints[id].type in ("rigid", "fastener"):
            raise CommandError(f"{id} isn't a joint that moves, so it can't jam")
        out[id] = tuple(numbers(when, 2, "jam"))
    return out


def _parked(free, joints) -> list[str]:
    free = [free] if isinstance(free, str) else list(free or [])
    rigid = [i for i, j in joints.items() if j.type == "rigid"]
    if wrong := [j for j in free if j not in rigid]:
        raise CommandError(f"free takes rigid joints, and {in_words(wrong)} {'is' if len(wrong) == 1 else 'are'} not; there is {', '.join(rigid) or 'none'}")
    return free


SIDES = (("left", "right"), ("front", "back"), ("bottom", "top"))
_all = [tuple(p) for p in np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3).tolist() if any(p)]
_all.sort(key=lambda p: (sum(map(abs, p)), p[2], p[1], p[0]))
LANDINGS = {"as it is": [(0, 0, 0)], "faces": [p for p in _all if sum(map(abs, p)) == 1], "edges": [p for p in _all if sum(map(abs, p)) == 2], "corners": [p for p in _all if sum(map(abs, p)) == 3], "all": _all}


def _landing(p) -> str:
    names = [SIDES[i][p[i] > 0] for i in (2, 1, 0) if p[i]]
    return f"{'-'.join(names)} {('face', 'edge', 'corner')[len(names) - 1]}" if names else "as it is"


def _made_of(c) -> str:
    return material_name(c.material) or c.material


def _strong(name: str, celsius: float, other: dict) -> Matter:
    x, share = matter(name, celsius), other.get("strength", {}).get(material_name(name) or name, 1.0)
    return x if share == 1 else replace(x, yields=x.yields * share, tears=x.tears * share)


def _members(m: Model, data: dict, faces: dict, let_go: bool, celsius: float, driven=False, other: dict = {}) -> list[Member]:
    out = []
    for k, c in m.components.items():
        T, s = _mat(c.loc), solid_of(c)
        out.append(Member(k, k, c.mesh, s.volume, s.centre, s.inertia, s.points, _hulls(c, driven), material(c.material)[0] * 1000 * other.get("weight", {}).get(_made_of(c), 1.0), _strong(c.material, celsius, other), faces[k],
                          not let_go and bool(data["assembly"]["components"][k].get("ground")), T[:, :3], T[:, 3] / 1000, kept=c.built.__dict__.setdefault("_bricks", {}),
                          solid=data["parts"][c.part].get("library") != "screw"))
        if k in other.get("load", {}):
            _burden(out[-1], other["load"][k] / 1000)
    return out


def _burden(x: Member, kg: float):
    """Fix a weight on top of a part, in its middle. It stays the same part, only heavier and with another centre."""
    here = x.points @ x.R.T + x.p
    low, high = here.min(0), here.max(0)
    top = x.R.T @ (np.array([*(low + high)[:2] / 2, high[2]]) - x.p)
    mass = x.mass + kg
    centre = (x.centre * x.mass + top * kg) / mass
    turning = (x.inertia + x.volume * _shift(x.centre - centre)) * x.density + kg * _shift(top - centre)
    x.density = mass / x.volume
    x.centre, x.inertia = centre, turning / x.density


def _links(m: Model, celsius: float, free=(), other: dict = {}) -> list[Link]:
    """Screws are taken as tightened at 20 °C to half of what they can hold. From there heat and cold change the squeeze."""
    from .rules import SCREW_PROOF_MPA
    out, bolted = [], set()
    inside = lambda c, p: _mat(m.components[c].loc)[:, :3].T @ (p - _mat(m.components[c].loc)[:, 3] / 1000)
    spot = lambda c, n: _mat(m.components[c].world(n))
    for j in m.joints.values():
        if j.type != "fastener":
            continue
        (sc, scon), *rest = j.ends
        seat, way = m.components[sc].connector(scon), spot(sc, scon)[:, 2]
        out.append(Link(f"{j.id} head", rest[0][0], sc, inside(rest[0][0], spot(sc, scon)[:, 3] / 1000)))
        size = seat.thread if seat.thread in THREADS else "M3"
        wide = float(size[1:])
        proof, strips = THREADS[size][2] * SCREW_PROOF_MPA, False
        first = .5 * proof
        if j.data.get("into"):
            host = m.components[rest[-1][0]]
            thread = math.pi * wide * m.engagement(j)[0] * .5 * .577
            strip = thread * _strong(host.material, celsius, other).yields
            if 0 < strip < proof:
                proof, strips = strip, True
                first = min(first, .5 * thread * _strong(host.material, ROOM, other).yields)
        for (a, an), (b, bn) in zip(rest, rest[1:]):
            bolted.add(frozenset((a, b)))
            hole = m.components[a].connector(an).d or wide
            # The part under the head swells and shrinks more than the screw does, and so do the few mm of it that the head presses on.
            held = matter(m.components[a].material, celsius)
            swell = (GROWS.get(held.name, 60) - GROWS["steel A2"]) * 1e-6 * (celsius - ROOM) * held.modulus * math.pi * .75 * wide ** 2
            out.append(Link(j.id, a, b, inside(a, spot(b, bn)[:, 3] / 1000), along=_mat(m.components[a].loc)[:, :3].T @ -way, screw=sc, room=max(hole - wide, 0) / 2000,
                            clamp=min(max(first + swell, 0), .8 * proof), first=first, proof=proof, shear=.6 * THREADS[size][2] * SCREW_PROOF_MPA, strips=strips, radius=wide))
    for j in m.joints.values():
        if j.type == "rigid" and j.id not in free and frozenset((j.ends[0][0], j.ends[1][0])) not in bolted:
            (a, an), (b, _) = j.ends
            out.append(Link(j.id, a, b, inside(a, spot(a, an)[:, 3] / 1000), holds=j.data.get("holds_n")))
    return out


class Run:
    """The scene as it moves. When something breaks, comes loose or shifts, it is put together anew from what is left."""

    def __init__(self, m: Model, data: dict, around: Surroundings, drive: dict, asked: dict, seconds: float | None, limit: float, tell=None):
        self.m, self.data, self.around, self.drive, self.asked, self.seconds, self.limit = m, data, around, drive, asked, seconds, limit
        self.surfaces, faces = _surfaces(m, data, asked["other"].get("grip", {}))
        self.ground_face = faces[FLOOR]
        members = _members(m, data, faces, asked["release"], around.temperature, bool(drive), asked["other"])
        self.home = {x.id: (x.R.copy(), x.p.copy()) for x in members}
        self.damage = Damage(members, _links(m, around.temperature, asked["free"], asked["other"]), lambda a, b: around.rest(a.matter.name, b.matter.name))
        self.squeezed = [replace(k) for k in self.damage.links]
        self.floor = matter(around.floor_material, around.temperature)
        self.drags = {c: v["physics"]["drag"] for c, v in data["assembly"]["components"].items() if v.get("physics", {}).get("drag") is not None}
        self.magnets = {c: np.array(v["physics"]["magnet"], float) for c, v in data["assembly"]["components"].items() if v.get("physics", {}).get("magnet")}
        self.hinges = _hinges(m, drive)
        self.teeth = [Teeth(x, {h.id: h for h in self.hinges}) for x in m.meshes.values()]
        self.pushes = [_push(p, self._part, seconds or LONGEST) for p in asked["push"]]
        self.tilt = _tilt(around.floor_tilt)
        ends = np.vstack([x.points @ x.R.T + x.p for x in members])
        room = Room.of(data) if around.floor else None
        self.foot, self.middle = float((ends @ self.tilt[:, 2]).min()), ends.mean(0)
        self.bottom = self.foot - (room.stands if room else 0)      # how high the floor is, and foot: what the design stands on
        self.size = float(np.median([np.ptp(np.vstack([x.points @ x.R.T + x.p for x in g]), 0).max() for g in self.damage.groups() if not any(x.held for x in g)] or [np.ptp(ends, 0).max()]))
        self.scene = Scene(room, foot(ends, self.tilt), self.tilt, self.size / 2, self.surfaces, self.ground_face, asked["other"]) if room else None
        if self.scene:
            self.scene.clear([h @ x.R.T + x.p + [0, 0, asked["lift"] / 1000] for x in members if not x.held for h in x.hulls], ends)
        self.foreign = {FLOOR, *(self.scene.names if self.scene else ())}
        self.own_faces = {faces[k] for k in m.components}
        self.t, self.log, self.epochs, self.starts = 0.0, [], [], [0.0]
        self.touches, self.met, self.events, self.rows, self.cracks = {}, set(), [], [], []
        self.hits = {}      # for each two that have hit each other: when first, and how hard and when the hardest was
        self.shapes, self.touched, self.stopped, self.tired, self.bends, self.bent = {}, set(), "", None, [], {}
        self.began, self.world, self.tell, self.told = time.time(), None, tell, 0.0
        self.circuit: Coupled | None = None
        self.touching, self.look, self.faces = [], Look(self), {}
        self.build()
        self.first = self.bodies

    def _part(self, c) -> str:
        return c if c in self.m.components else _nobody(c, self.m.components)

    # ---- putting it together

    def build(self, was=None):
        """was: how each member was moving, as (velocity, turning speed) at its own middle."""
        self.bodies = [_body(g, self.drags) for g in self.damage.groups()]
        self.body_of = {x.id: i for i, b in enumerate(self.bodies) for x in b.members}
        outer = [np.vstack([x.points @ b.places[x.id][0].T + b.places[x.id][1] for x in b.members]) for b in self.bodies]
        self.reach = np.array([np.linalg.norm(o, axis=1).max() for o in outer])
        heir = {c: self.damage.heirs(c)[0] for c in {*self.magnets, *(p[0] for p in self.pushes)} if self.damage.heirs(c)}
        spot = lambda x: self.bodies[self.body_of[x.id]].places[x.id]
        magnets = [(self.body_of[heir[c].id], spot(heir[c])[0] @ heir[c].centre + spot(heir[c])[1], spot(heir[c])[0] @ v) for c, v in self.magnets.items() if c in heir]
        pushes = [(self.body_of[heir[c].id], *rest) for c, *rest in self.pushes if c in heir]
        self.forces = Forces(self.bodies, outer, self.around, magnets, pushes, 1 / 2000, (self.tilt[:, 2], self.bottom) if self.around.floor else None)
        if self.world:
            self.world.close()
        if was and self.scene:
            self.scene.now(self.state)
        w = self.world = World(self.size / 2)
        self.hull_of = []
        for i, b in enumerate(self.bodies):
            hulls, on, who = [], [], []
            for x in b.members:
                R, p = b.places[x.id]
                for piece in x.hulls:
                    if "~" in x.id and len(b.members) == 1:
                        middle, half = (piece.max(0) + piece.min(0)) / 2, np.ptp(piece, 0) / 2
                        piece = middle + (piece - middle) * np.maximum(1 - EASE / np.maximum(half, 1e-9), .5)
                    hulls.append(piece @ R.T + p)
                    on.append(x.face)
                    who.append(x.id)
            self.hull_of.append(who)
            w.body(0 if b.fixed else self.forces.moved[i], b.inertia, _pose(b.axes, b.centre), hulls, on)
        self.floor_at = self.room_at = -1
        if self.scene:
            self.room_at = self.scene.enter(w, len(self.bodies))
        if self.around.floor and not (self.scene and self.scene.drops):
            wide = 400 * self.size
            slab = np.array([[x, y, z] for x in (-wide, wide) for y in (-wide, wide) for z in (-wide / 4, 0)])
            middle = np.array([*np.mean([b.centre for b in self.bodies], 0)[:2], self.middle[2]])
            self.floor_at = w.body(0, np.ones(3), _pose(self.tilt, middle + self.tilt[:, 2] * (self.bottom - middle @ self.tilt[:, 2])), [slab], [self.ground_face])
        for a, sa in enumerate(self.surfaces):
            for b, sb in enumerate(self.surfaces):
                if a <= b:
                    w.pair(a, b, *_meet(sa, sb, self.around))
        for i, b in enumerate(self.bodies):
            if was and not b.fixed:
                rows = [(x.mass, x.middle, *was[x.id]) for x in b.members if x.id in was]
                if rows:
                    kg = sum(r[0] for r in rows)
                    v, spin = sum(r[0] * r[2] for r in rows) / kg, sum(r[0] * r[3] for r in rows) / kg
                    w.velocity(i, v + np.cross(spin, b.centre - sum(r[0] * r[1] for r in rows) / kg), spin)
        self.live = []
        for h in self.hinges:
            ends = [self._end(*e) for e in h.on]
            if None in ends or ends[0][0] == ends[1][0]:
                continue
            (h.a, *h.in_a), (h.b, *h.in_b) = ends
            h.pair = h.pair or (h.slides, *sorted((h.a, h.b)))
            h.index = w.joint(h.a, h.b, _pose(*h.in_a), _pose(*h.in_b), _ranges(h, self.data))
            self.live.append(h)
        for x in self.teeth:
            x.join(w, self._end)
        self.epochs.append({"bodies": [b.name for b in self.bodies], "fixed": [b.fixed for b in self.bodies], "of": dict(self.body_of), "part": {x.id: x.of for x in self.damage.members.values()},
                            "volume": {x.id: x.volume for x in self.damage.members.values()}, "at": {x.id: b.places[x.id] for b in self.bodies for x in b.members}})
        self.state = w.state()
        self.turned = _turn(self.state[1])

    def effort(self, h: Hinge) -> float:
        """What the joint's motor and whatever holds it did along its own direction in the last step, in N m or N."""
        f, turn = self.world.effort(h.index)
        axis = (self.turned[h.a] @ h.in_a[0])[:, 2]
        return float(f @ axis if h.slides else (turn - np.cross(self.turned[h.b] @ h.in_b[1], f)) @ axis)

    def against(self, h: Hinge, who: np.ndarray) -> tuple:
        """What else touches the two bodies of a joint. who: the contacts."""
        name = lambda i, k: self._other(i, k) if i >= len(self.bodies) else self.bodies[i].name
        mine = who[np.isin(who[:, :2], (h.a, h.b)).any(1)]
        return tuple(sorted({name(x, k) for a, b, i, j in mine.tolist() for x, k in ((a, i), (b, j)) if x not in (h.a, h.b)}))

    def _watch(self, h: Hinge, who: np.ndarray):
        """Note how far the joint is from where its motor should have it, after a step."""
        if h.stuck is not None or not h.off:
            return
        if h.lag is None or self.t - h.lag.last > PASSES or h.lag.drop != len(self.rows) + 1:
            h.lag = Lag(self.t, self.t, len(self.rows) + 1)
        lag, by = h.lag, abs(h.late)
        lag.last = self.t
        if by > lag.by:
            lag.by, lag.at, lag.now, lag.used, lag.against = by, self.t, h.now, abs(self.effort(h)), self.against(h, who)
        if lag.last - lag.since > LASTS and (h.worst is None or lag.by > h.worst.by):
            h.worst = lag

    def sees(self, p: np.ndarray, rays: np.ndarray, but: str) -> float:
        """How far it is from a point to the nearest surface along any of these rays, past the component it is on."""
        best = math.inf
        if self.around.floor:
            down = rays @ self.tilt[:, 2]
            high = p @ self.tilt[:, 2] - self.bottom
            if self.scene:
                far = self.world.rays(len(self.bodies), p, rays, 30.0)
                floor = np.abs(high + np.where(np.isfinite(far), far, 0) * down) < .001
            else:
                far = np.where((down < -1e-6) & (high > 0), high / np.maximum(-down, 1e-6), math.inf)
                floor = np.ones(len(rays), bool)
            far[floor & (down > -math.cos(math.radians(SKIMS)))] = math.inf
            best = float(far.min())
        for x in self.damage.members.values():
            if x.of == but:
                continue
            i = self.body_of[x.id]
            Rx, px = self.bodies[i].places[x.id]
            R = self.turned[i] @ Rx
            o, d = R.T @ (p - self.state[0][i] - self.turned[i] @ px), rays @ R
            if self.faces.get(x.id, (None,))[0] is not x.shape:
                mesh = x.shape.to_mesh()
                tri = mesh.vert_properties[:, :3].astype(float)[mesh.tri_verts] / 1000
                self.faces[x.id] = x.shape, tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], x.points.mean(0), np.linalg.norm(x.points - x.points.mean(0), axis=1).max()
            _, a, e1, e2, middle, wide = self.faces[x.id]
            along = d @ (middle - o)
            if not (np.linalg.norm(middle - o - along[:, None] * d, axis=1)[along > -wide] < wide).any():
                continue
            for ray in d:
                h = np.cross(ray, e2)
                det = np.einsum("ij,ij->i", e1, h)
                ok = np.abs(det) > 1e-15
                f = 1 / det[ok]
                s = o - a[ok]
                u = f * np.einsum("ij,ij->i", s, h[ok])
                q = np.cross(s, e1[ok])
                v, t = f * (q @ ray), f * np.einsum("ij,ij->i", e2[ok], q)
                hit = t[(u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)]
                if len(hit):
                    best = min(best, float(hit.min()))
        return best

    def _other(self, i: int, k: int) -> str:
        """What a body that isn't one of ours is called. k: which of its triangles, for the room."""
        return self.scene.called(i, k) if self.scene and i != self.floor_at else FLOOR

    def _touched(self, i: int, k: int) -> str:
        """The part, or what of the room, that touches there. k: which piece of the body."""
        return self._other(i, k) if i >= len(self.bodies) else self.hull_of[i][k] if 0 <= k < len(self.hull_of[i]) else self.bodies[i].name

    def _note_hit(self, a: str, b: str, speed: float):
        two = tuple(sorted(x.partition("~")[0] for x in (a, b)))
        first, hardest, when = self.hits.get(two, (self.t, 0.0, 0.0))
        self.hits[two] = (first, speed, self.t) if speed > hardest else (first, hardest, when)

    def _end(self, c, R, p):
        """A joint's end on the piece of its part that it is still on, in that body's axes."""
        pieces = self.damage.heirs(c)
        if not pieces:
            return None
        x = min(pieces, key=lambda q: np.linalg.norm(q.points - p, axis=1).min()) if len(pieces) > 1 else pieces[0]
        i = self.body_of[x.id]
        Rb, pb = self.bodies[i].places[x.id]
        return i, Rb @ R, Rb @ p + pb

    def _bring(self, state):
        """Put the members where the bodies are. Returns how each is moving."""
        p, q, v, w = state
        R, was = _turn(q), {}
        for i, b in enumerate(self.bodies):
            for x in b.members:
                Rx, px = b.places[x.id]
                x.R, x.p = R[i] @ Rx, R[i] @ px + p[i]
                was[x.id] = (v[i] + np.cross(w[i], x.middle - p[i]), w[i])
        return was

    # ---- one drop

    def drop(self, n: int) -> bool:
        """Set it up and let it go. False when there is no time or nothing left to go on with."""
        members, lift, land = self.damage.members, self.asked["lift"] / 1000, LANDINGS[self.asked["land"]][n % len(LANDINGS[self.asked["land"]])]
        if n:
            self._bring(self.state)
            self.t += .01
            self.starts.append(round(self.t, 5))
            groups = sorted(self.damage.groups(), key=lambda g: -sum(x.mass for x in g))
            for g in groups[1:]:
                for x in g:
                    del members[x.id]
            self.damage.links = [k for k in self.damage.links if k.a in members and k.b in members]
            big = groups[0][0]
            (R0, p0), p1 = self.home[big.of], big.p
            turn = R0 @ big.R.T
            for x in groups[0]:
                x.R, x.p = turn @ x.R, turn @ (x.p - p1) + p0
        if lift or any(land):
            free = [x for x in members.values() if not x.held]
            points = np.vstack([x.points @ x.R.T + x.p for x in free])
            if any(land):
                middle, half = (points.max(0) + points.min(0)) / 2, np.ptp(points, 0) / 2
                way = np.array(land) * half
                turn = _onto(way / np.linalg.norm(way), -self.tilt[:, 2])
                for x in free:
                    x.R, x.p = turn @ x.R, turn @ (x.p - middle) + middle
                points = np.vstack([x.points @ x.R.T + x.p for x in free])
            up = self.tilt[:, 2] * (self.foot - (points @ self.tilt[:, 2]).min()) if n or any(land) else 0
            for x in free:
                x.p = x.p + up + [0, 0, lift]
        if n and self.scene:
            self.scene.tidy()
        if n or lift or any(land):
            self.build()
        for k, v in self.asked["throw"].items():
            v = {"speed": v} if isinstance(v, (list, tuple)) else v
            self.world.velocity(self.body_of[self.damage.heirs(self._part(k))[0].id], numbers(v.get("speed", [0, 0, 0]), 3, "speed"), numbers(v.get("spin", [0, 0, 0]), 3, "spin"))
        self.state = self.world.state()
        first = len(self.events)
        going = self.go()
        done = self.events[first:]
        hardest = max((e["speed"] for e in done), default=max((s for (t, s) in self.touches.values()), default=0))
        self.rows.append({"land": land, "speed": hardest, "events": done, "pieces": sum("~" in k for k in members)})
        return going and self.tired is None and max(sum(x.mass for x in g) for g in self.damage.groups()) > .3 * sum(c.mass for c in self.m.components.values()) / 1000

    def _until(self, begun, last, quiet, slow) -> bool:
        """Whether there is nothing more to see."""
        if self.seconds is not None:
            return self.t - begun >= self.seconds - 1e-9
        plan = max((t for h in self.hinges for t, _ in h.plan or []), default=0)
        plan = max([plan, *(b for *_, b in self.pushes if b < LONGEST)])
        here = self.t - begun
        if here < plan + .2:
            return False
        if quiet > (.15 if self.asked["drops"] > 1 else .3):
            return True
        if last is None:
            return here > (LONGEST if self.around.floor and self.around.gravity and self.asked["lift"] else plan + 4)
        settles = 1 if self.asked["drops"] > 1 else 2.5
        if self.asked["lift"] and slow > settles:
            return True         # only rocking, which can go on for a minute
        if self._flying() and self.t - last < 60:
            return False
        return here > max(last - begun + settles, plan + 1)

    def _flying(self) -> bool:
        """Whether anything is still in the air, on its way down to the floor."""
        if not (self.around.floor and self.around.gravity):
            return False
        n = len(self.bodies)
        p, _, v, _ = (x[:n] for x in self.state)
        return bool(((p @ self.tilt[:, 2] - self.bottom > self.reach) & (np.linalg.norm(v, axis=1) > .5)).any())

    def go(self) -> bool:
        begun, last, quiet, slow, again, before = self.t, None, 0.0, 0.0, 0, set()
        usual = 1 / 2000 if (self.seconds or 1) <= 10 else 1 / 1000
        steps = 0
        while True:
            n = len(self.bodies)
            p, q, v, w = self.state
            R = self.turned = _turn(q)
            for h in self.live:
                h.read(p, R)
            over = self._until(begun, last, quiet, slow)
            if not self.log or self.t - self.log[-1][0] >= .001 - 1e-9 or over or self.log[-1][1] != len(self.epochs) - 1:
                self.log.append((self.t, len(self.epochs) - 1, p[:n].copy(), q[:n].copy(), v[:n].copy(), w[:n].copy(), [h.now for h in self.hinges], self.scene.now(self.state) if self.scene else None, [h.speed(self.state, R) if h in self.live else 0.0 for h in self.hinges]))
            if over:
                return True
            dt = usual
            pace = np.linalg.norm(v[:n], axis=1)
            if pace.max() * dt > .03 * self.size:
                # So fast that it would sink into what it hits: take small steps when it is about to.
                high = p[:n] @ self.tilt[:, 2] - self.bottom - self.reach if self.around.floor and not self.scene else np.zeros(n)
                if (high < pace * dt * 2).any() or len(before):
                    dt = max(.03 * self.size / pace.max(), dt / 12)
            elif self.seconds is None and not self.live and not before and self.around.floor and not self.scene and (p[:n] @ self.tilt[:, 2] - self.bottom - self.reach > pace * .02 + .02 * self.size).all() and n == 1:
                dt = 1 / 500        # nothing but falling
            if self.seconds is not None:
                dt = min(dt, max(begun + self.seconds - self.t, 1e-6))
            if self.circuit:
                self.circuit.push(dt)
            for x in self.teeth:
                x.push(self.world, p, R, dt)
            for h in self.live:
                direction = h.direction
                if (when := self.asked.get("jam", {}).get(h.id)) and when[0] <= self.t - begun < when[1]:
                    h.stuck = h.now if h.stuck is None else h.stuck
                    self.world.motor(h.index, direction, 40 * (h.stuck - h.now), 1e6)
                    continue
                h.stuck = None
                if h.powered:
                    continue
                if h.rule:
                    self._react(h, self.t - begun, dt, R)
                elif h.plan or h.most is not None:
                    goal, soon = h.target(self.t - begun), h.target(self.t - begun + dt)
                    self.world.motor(h.index, direction, (soon - goal) / dt + 40 * (goal - h.now), 1e6 if h.most is None else max(h.most, 1e-9))
                    h.late = goal - h.now
                elif h.rubs or h.sticks:
                    self.world.motor(h.index, direction, 0, h.rub(self.state, R))
            self.forces.dt = dt
            f, t = self.forces.at_time(self.t - begun, p[:n], q[:n], v[:n], w[:n])
            if self.world.count > n:
                more = np.zeros((self.world.count - n, 3))
                t = np.vstack([t, more])
                if self.scene:
                    more[:len(self.scene.mass), 2] = -self.around.gravity * self.scene.mass
                f = np.vstack([f, more])
            self.world.step(f, t, dt)
            who, at, way, much = self.world.contacts()
            who, at, way, much = (x[who[:, :2].min(1) < n] for x in (who, at, way, much))
            names_ = self.scene.tags(who, self.room_at) if self.scene else np.zeros(len(who), int)
            now = set(map(tuple, np.column_stack([who[:, :2], names_]).tolist()))
            if self.circuit:
                self.touching = {(self._touched(a, x), self._touched(b, y)) for a, b, x, y in who.tolist()}
            if len(who):
                a, b = who[:, 0], who[:, 1]
                closing = -np.einsum("ni,ni->n", v[a] + np.cross(w[a], at - p[a]) - v[b] - np.cross(w[b], at - p[b]), way)
                for pair in now - before:
                    mine = np.flatnonzero((a == pair[0]) & (b == pair[1]) & (names_ == pair[2]))
                    names = tuple(sorted(self._other(i, int(k)) if i >= n else self.bodies[i].name for i, k in zip(pair, who[mine[0], 2:])))
                    speed = float(closing[mine].max())
                    if speed > .05:
                        last = self.t
                        hard = mine[np.argmax(closing[mine])]
                        self._note_hit(self._touched(pair[0], int(who[hard, 2])), self._touched(pair[1], int(who[hard, 3])), speed)
                    if names not in self.touches:
                        self.touches[names] = (self.t, speed)
                if self.asked["damage"] and self.tired is None and closing.max() > SHAKES and again < 40 and self._hit(who, at, way, much, closing):
                    again += 1
                    last = self.t
                    self.build(self.was)
                    before = set()
                    continue
            for h in self.live:
                self._watch(h, who)
            self.met |= set(map(tuple, self.world.met()))
            before, again = now, 0
            self.damage.moment()
            self.state = self.world.state()
            self.t += dt
            if self.circuit:
                self.turned = _turn(self.state[1])
                self.circuit.follow(dt)
            steps += 1
            moving = [i for i, b in enumerate(self.bodies) if not b.fixed] + (list(range(n, n + len(self.scene.mass))) if self.scene else [])
            still = not moving or np.linalg.norm(self.state[2][moving], axis=1).max() < .02 and np.linalg.norm(self.state[3][moving], axis=1).max() < .3
            quiet = quiet + dt if still else 0.0
            slow = slow + dt if not moving or np.linalg.norm(self.state[2][moving], axis=1).max() < .15 else 0.0
            if not steps % 50 and self.tell and time.time() - self.told > .7:
                self.told = time.time()
                self.tell(self._sofar(begun))
            if self.tired is None and self.asked["damage"] and time.time() - self.began > self.limit:
                self.tired = self.t
            if not steps % 200:
                if not np.isfinite(self.state[0]).all():
                    raise CommandError("the simulation came apart. Look for parts that overlap or joints that fight each other")
                if time.time() - self.began > 2 * self.limit:
                    if self.seconds is not None and self.asked["drops"] == 1:
                        raise CommandError(f"that takes too long: {self.t:.2g} of {self.seconds:g} s were done in {2 * self.limit:g} s. Ask for less time")
                    self.stopped = f"Stopped after {self.t:.2g} s, because working it out took more than {2 * self.limit:.0f} s."
                    return False

    def _react(self, h: Hinge, t: float, dt: float, R):
        rule, size = h.rule, .001 if h.slides else math.radians(1)
        v = rule.at(t, self.look)
        most = 1e6 if h.most is None else max(h.most, 1e-9)
        if rule.way == "follow":
            soon = (v - rule.before) / rule.every if rule.before is not None else 0.0
            self.world.motor(h.index, h.direction, soon * size + 40 * (v * size - h.now), most)
            h.late = v * size - h.now
        elif rule.way == "speed":
            self.world.motor(h.index, h.direction, v * size, most)
        else:
            push, rubs, fast = min(abs(v), most), h.rub(self.state, R), h.speed(self.state, R) * math.copysign(1, v)
            if push > rubs or fast < 0:        # against the way it turns, both hold it back until it stops
                self.world.motor(h.index, h.direction, math.copysign(1e4, v) if push > rubs else 0, push + rubs if fast < 0 else push - rubs)
            else:
                self.world.motor(h.index, h.direction, 0, rubs - push)

    def _sofar(self, begun) -> str:
        drops, n = self.asked["drops"], len(self.rows) + 1
        broke = list(dict.fromkeys(e["part"] for e in self.events if e["what"] == "breaks"))
        return (f"Drop {n} of {drops}, " if drops > 1 else "Working it out: ") + f"{self.t - begun:.1f} s in" + (f". {in_words(broke[:3])} broke" if broke else "") + "…"

    def _hit(self, who, at, way, much, closing) -> bool:
        """Work out what the hits of this step do. True when the scene has to be put together anew."""
        n, pairs = len(self.bodies), {}
        for k in np.flatnonzero(closing > SHAKES):
            pairs.setdefault((int(who[k, 0]), int(who[k, 1])), []).append(int(k))
        ready = False
        for (a, b), rows in sorted(pairs.items(), key=lambda r: -closing[r[1]].max()):
            share = much[rows] / much[rows].sum()
            speed = float(share @ closing[rows])
            other = next(((i, int(who[rows[0], side])) for i, side in ((a, 2), (b, 3)) if i >= n), None)
            hit = self._other(*other) if other else None
            key = tuple(sorted(tuple(x.id for x in self.bodies[i].members) if i < n else (hit,) for i in (a, b)))
            if speed < .3 * self.damage.fastest.get(key, 0) or all(i >= n or self.bodies[i].fixed for i in (a, b)):
                continue
            self.damage.fastest[key] = max(speed, self.damage.fastest.get(key, 0))
            if not ready:
                self.was, ready = self._bring(self.state), True
            sides = []
            for i, sign, side in ((a, 1, 2), (b, -1, 3)):
                if i >= n:
                    continue
                hulls = self.hull_of[i]
                hits = [Hit(hulls[who[k, side]] if 0 <= who[k, side] < len(hulls) else hulls[0], at[k], sign * way[k], float(s)) for k, s in zip(rows, share)]
                self.touched |= {self.damage.members[h.member].of for h in hits}
                sides.append((self.bodies[i].members, self.bodies[i].fixed, hits))
            if sum("~" in k for k in self.damage.members) >= MOST_PIECES:
                return False
            before = dict(self.damage.members)
            split = {k: None if x.split is None else x.split.copy() for k, x in before.items()}
            made_of, yields = (self.scene.meets(*other, self.around.temperature) if hit != FLOOR else (self.floor, 0.0)) if other else (None, 0.0)
            events, again, _ = self.damage.hit(sides, made_of, speed, self.t, yields)
            for e in events:
                part = before[e.who].of if e.who in before else e.who
                others = sorted({x.of for i in (a, b) if i < n for x in self.bodies[i].members[:1]} - {part})
                against = hit or (in_words(others) if others else "a piece of itself")
                self.events.append({"t": round(self.t, 5), "drop": len(self.rows) + 1, "what": e.what, "who": e.who, "part": part, "speed": speed, "force": e.force, "ratio": e.ratio, "against": against, "inside": part in self.m.components and part not in self.touched, **e.more})
                if e.what == "breaks":
                    for k in e.more["pieces"]:
                        self.shapes[k] = {"of": part, "from": round(self.t, 5), "g": round(self.damage.members[k].mass * 1000, 3), **_torn(self.damage.members[k].shape, self.m.components[part].mesh)}
                    self.cracks.append({"t": round(self.t, 5), "id": e.who, "gone": True})
                elif e.what in ("cracks", "chips"):
                    x = before[e.who]
                    fresh = x.split if split[e.who] is None else x.split & ~split[e.who]
                    self.cracks.append({"t": round(self.t, 5), "id": e.who, "at": np.round(x.grid().middle[fresh], 1).tolist(), "size": np.round(x.grid().size[fresh], 1).tolist()})
                elif e.what in ("strips out", "snaps"):
                    for x in self.damage.members.values():
                        if any(k.id == f"{e.who} head" and x.id == k.b for k in self.damage.links):
                            x.hulls = []        # its shank is still in the old hole, and would push the parts apart
            self._bend()
            if again:
                return True
        return False

    def _bend(self):
        """Note how each member is bent now, if it can be told from the last time."""
        for k, x in self.damage.members.items():
            if x.bent is None or x.bent is self.bent.get(k):
                continue
            old = self.bent.get(k)
            if np.linalg.norm(x.bent - (0 if old is None else old), axis=1).max() > .03:
                self.bends.append((round(self.t, 5), x, x.bent))
                self.bent[k] = x.bent

    # ---- what came of it

    def result(self, show: list[str]) -> dict:
        ts = np.array([r[0] for r in self.log])
        probe = _Probe(self, ts)
        traces = [row if isinstance(row, dict) else _trace(ts, *row) for row in probe.rows(show)]
        count = min(max(FRAMES, int(ts[-1] * 60)), MOST_FRAMES, len(ts))
        pick = np.linspace(0, len(ts) - 1, count).astype(int)
        # Every step we have just after something gives, so it can be watched in slow motion.
        for t in list(dict.fromkeys(e["t"] for e in self.events))[:40]:
            pick = np.append(pick, np.arange(np.searchsorted(ts, t - .005), np.searchsorted(ts, t + .06)))
        pick = np.unique(pick)
        frames = probe.frames(pick)
        name_pieces(self.shapes, {c["id"] for c in self.cracks if c.get("gone")}, self.m.components)
        over, notes = _story(self, probe)
        notes = [*circumstances.notes(self.asked["under"]), *notes]
        powered = {}
        if self.circuit:
            more, said, told = self.circuit.story()
            over, notes, powered = over + more, notes + said, {"signals": self.circuit.signals(), "sent": {s.ref: s.sent for s in self.circuit.servos}, **({"told": told} if told else {})}
        out = {"kind": "motion", "title": "how it moves", "seconds": float(ts[-1]), "drive": self.drive, "show": show, **self.asked, "x": {"log": False, "low": 0.0, "high": float(ts[-1]), "unit": "s"},
               "traces": traces, "over": over, "notes": notes, "events": self.events, "hits": [[*two, round(first, 5), round(speed, 5), round(when, 5)] for two, (first, speed, when) in self.hits.items()], "at": [round(float(t), 5) for t in ts[pick]], "frames": frames, "joints": probe.joints(pick), "speeds": probe.speeds(pick), "asked_for": {h.id: [h.rule.way, h.rule.sent] for h in self.hinges if h.rule}, "pieces": self.shapes, "cracks": self.cracks,
               "floor": [*map(float, self.tilt[:, 2]), self.bottom * 1000] if self.around.floor else None, "drops_at": self.starts, "room": self.scene.film(self.log, pick) if self.scene else None, "follow": self._follow(probe, pick), "loose": probe.loose(), "captions": self._captions(), **self._bent_shapes(), **powered}
        if self.asked["drops"] > 1:
            out["table"] = [["Drop", "Lands on", "What happened"], *([str(i + 1), _landing(r["land"]), _what(r["events"]) or "nothing"] for i, r in enumerate(self.rows))]
        return out

    def main(self) -> str | None:
        e = self.epochs[0]
        return max(((b.mass, name) for b, name, fixed in zip(self.first, e["bodies"], e["fixed"]) if not fixed), default=(0, None))[1]

    def _follow(self, probe, pick) -> dict | None:
        """The heaviest part that moves: its middle, how high its lowest point is and how fast it goes in each frame, in mm and m/s."""
        c = self.main()
        if c is None:
            return None
        R, p, v, _ = (x[pick] for x in probe.part(c))
        s, (R0, p0) = solid_of(self.m.components[c]), self.home[c]
        up = np.array([(p[i] + (s.points - s.centre) @ R[i].T) @ self.tilt[:, 2] for i in range(len(pick))]).min(1) - self.bottom
        return {"part": c, "home": np.round((R0 @ s.centre + p0) * 1000, 2).tolist(), "path": np.round(np.column_stack([p * 1000, up * 1000, np.linalg.norm(v, axis=1)]), 3).tolist()}

    def _bent_shapes(self) -> dict:
        """bent: a finer mesh of each member that bends. bends: from when on its corners are how many mm away from there."""
        from scipy.spatial import cKDTree
        out, bends = {}, {}
        for t, x, bent in self.bends:
            if x.id not in out:
                long = np.ptp(np.array(x.shape.bounding_box()).reshape(2, 3), 0).max()
                out[x.id] = _torn(x.shape.refine_to_length(max(long / 30, 2.5)), self.m.components[x.of].mesh)
            far, near = cKDTree(x.grid().nodes).query(np.array(out[x.id]["v"]), 6)
            w = 1 / (far + .05) ** 2
            u = np.einsum("nk,nki->ni", w / w.sum(1, keepdims=True), bent[near])
            bends[x.id, round(t, 2)] = {"t": t, "id": x.id, "u": np.round(u, 3).tolist(), "by": round(float(np.linalg.norm(bent, axis=1).max()), 3)}
        return {"bent": out, "bends": list(bends.values())}

    def _captions(self) -> list:
        """[time, what gives] for each moment that something does."""
        out = []
        for e in self.events:
            if not out or e["t"] - out[-1][0] > .02:
                out.append((e["t"], []))
            out[-1][1].append(e)
        return [[t, _what(es)] for t, es in out]


def _torn(piece, whole) -> dict:
    """A piece's mesh in mm: its corners, its triangles with the freshly broken ones last, where those start, and the edges round them."""
    mesh = piece.to_mesh()
    v = np.round(mesh.vert_properties[:, :3].astype(float), 2)
    v, same = np.unique(v, axis=0, return_inverse=True)
    f, runs, ids = same.reshape(-1)[mesh.tri_verts], np.asarray(mesh.run_index) // 3, np.asarray(mesh.run_original_id)
    first = np.isin(ids, np.asarray(whole.to_mesh().run_original_id))
    fresh = ~np.repeat(first, np.diff(runs))
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    f, fresh = f[ok], fresh[ok]
    edges = lambda t: set(map(tuple, np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1).tolist()))
    return {"v": v.tolist(), "f": np.concatenate([f[~fresh], f[fresh]]).tolist(), "mm3": round(float(piece.volume()), 2), "fresh": int((~fresh).sum()), "rim": sorted(edges(f[fresh]) & edges(f[~fresh]))}


def _onto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The turn that takes one direction onto another."""
    c, x = float(a @ b), np.cross(a, b)
    if c < -.999999:
        side = np.cross(a, [1, 0, 0] if abs(a[0]) < .9 else [0, 1, 0])
        side /= np.linalg.norm(side)
        return 2 * np.outer(side, side) - np.eye(3)
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def foot(ends: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    """The middle of what a design stands on, from all its outermost points, in m."""
    up = tilt[:, 2]
    middle = np.array([*(ends[:, :2].min(0) + ends[:, :2].max(0)) / 2, ends[:, 2].min()])
    return middle + up * ((ends @ up).min() - middle @ up)


def ends_of(m: Model) -> np.ndarray:
    """The outermost points of everything as it is put together, in m."""
    spots = [(solid_of(c).points, _mat(c.loc)) for c in m.components.values()]
    return np.vstack([p @ T[:3, :3].T + T[:3, 3] / 1000 for p, T in spots]) if spots else np.zeros((1, 3))


def in_room(m: Model, data: dict) -> tuple[Room, np.ndarray] | None:
    """The scanned room and where it is round the design before anything moves, from the room's axes to the design's, in m."""
    around = surroundings(data)
    room = Room.of(data) if around.floor else None
    if room is None:
        return None
    tilt = _tilt(around.floor_tilt)
    return room, room.matrix(foot(ends_of(m), tilt), tilt)


def _nobody(c, body_of):
    raise CommandError(f"there is no component {c!r}; there is {', '.join(list(body_of)[:12])}")


def _push(p, known, seconds):
    if not isinstance(p, dict) or "on" not in p or "force" not in p:
        raise CommandError(f"a push needs \"on\" and \"force\", not {p!r}")
    return known(p["on"]), np.zeros(3), np.array(numbers(p["force"], 3, "force")), real(p.get("from", 0), "from", least=0), real(p.get("to", seconds), "to", least=0)


def _tilt(degrees) -> np.ndarray:
    x, y = map(math.radians, degrees)
    return np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]]) @ np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])


def _surfaces(m: Model, data: dict, shares: dict = {}):
    """The different surfaces in the scene, and which one each component and the floor has. shares: how much of its usual grip each has."""
    kinds, faces = {}, {}
    for c, comp in [*m.components.items(), (FLOOR, None)]:
        own = data["assembly"]["components"][c].get("physics", {}) if comp else {}
        key = (material_name(comp.material) or comp.material if comp else surroundings(data).floor_material, own.get("friction"), own.get("bounce"), own.get("rest_friction"), shares.get(_made_of(comp) if comp else "floor", 1.0))
        faces[c] = kinds.setdefault(key, len(kinds))
    return list(kinds), faces


def _meet(a, b, around: Surroundings) -> tuple[float, float, float]:
    """Friction while sliding, bounce, and friction at rest where two surfaces touch. A friction set on a component wins over the materials."""
    (ma, fa, ba, ra, sa), (mb, fb, bb, rb, sb) = a, b
    own = [f for f in (fa, fb) if f is not None]
    slides = min(own) if own else around.grip(ma, mb)
    still = [r for f, r in ((fa, ra), (fb, rb)) if r is not None and (f == slides or not own)]
    bounce = lambda name, given: GRIP.get(name, OTHER)[1] if given is None else given
    rests = max(slides, min(still) if still else around.rest(ma, mb, slides if own else None))
    return slides * sa * sb, math.sqrt(bounce(ma, ba) * bounce(mb, bb)), rests * sa * sb


def _trace(t, name, unit, y) -> dict:
    each = max(len(t) // POINTS, 1)
    short = lambda a: [float(f"{x:.6g}") for x in a[::each]]
    return {"name": name, "unit": unit, "x": short(t), "y": short(y), "min": float(y.min()), "max": float(y.max()), "mean": float(y.mean()), "end": float(y[-1])}


class _Probe:
    """Reads the log by part. A part that broke is followed by its largest piece."""

    def __init__(self, run: Run, t: np.ndarray):
        self.run, self.t = run, t
        self.epoch = np.array([r[1] for r in run.log])
        self.J = np.array([r[6] for r in run.log]).reshape(len(t), len(run.hinges))
        self.kept = {}

    def member(self, k: str, rows: np.ndarray):
        """Rotation and origin of a member at these rows of the log, all in one epoch, and how its body moves there."""
        log, e = self.run.log, self.run.epochs[self.epoch[rows[0]]]
        i = e["of"][k]
        P, Q, V, W = (np.array([log[r][c][i] for r in rows]) for c in (2, 3, 4, 5))
        T, (R, p) = _turn(Q), e["at"][k]
        return T @ R, P + T @ p, V, W, P

    def part(self, c: str):
        if c not in self.kept:
            self.run._part(c)
            out = []
            for n, e in enumerate(self.run.epochs):
                rows = np.flatnonzero(self.epoch == n)
                if not len(rows):
                    continue
                mine = [k for k, of in e["part"].items() if of == c]
                if mine:
                    R, p, V, W, P = self.member(max(mine, key=e["volume"].get), rows)
                    middle = p + R @ solid_of(self.run.m.components[c]).centre
                    out.append((R, middle, V + np.cross(W, middle - P), W))
                elif out:
                    R, p, *_ = out[-1]
                    out.append((np.repeat(R[-1:], len(rows), 0), np.repeat(p[-1:], len(rows), 0), np.zeros((len(rows), 3)), np.zeros((len(rows), 3))))
            self.kept[c] = tuple(np.concatenate(x) for x in zip(*out))
        return self.kept[c]

    def frames(self, pick: np.ndarray) -> dict:
        """Each member's origin in mm and quaternion x y z w at each frame, or None while it doesn't exist. What never moves is left out.
        What is left behind when the next drop starts stays where it lay."""
        out = {}
        for n, e in enumerate(self.run.epochs):
            rows = np.flatnonzero(self.epoch[pick] == n)
            if not len(rows):
                continue
            for k, i in e["of"].items():
                if e["fixed"][i] and "~" not in k and all(x["fixed"][x["of"][k]] for x in self.run.epochs if k in x["of"]):
                    continue
                R, p, *_ = self.member(k, pick[rows])
                line = out.setdefault(k, [None] * len(pick))
                for r, a, b in zip(rows, p * 1000, _quat(R)):
                    line[r] = [*(round(float(v), 4) for v in a), *(round(float(v), 6) for v in b)]
        broke = {c["id"] for c in self.run.cracks if c.get("gone")}
        for k, line in out.items():
            last = max(i for i, x in enumerate(line) if x)
            if k not in broke:
                line[last + 1:] = [line[last]] * (len(line) - last - 1)
        return out

    def joints(self, pick: np.ndarray) -> dict:
        """Where each joint that moves is at each frame: its unit and values."""
        return {h.id: ["mm", (self.J[pick, k] * 1000).round(5).tolist()] if h.slides else ["°", np.degrees(self.J[pick, k]).round(5).tolist()] for k, h in enumerate(self.run.hinges)}

    def speeds(self, pick: np.ndarray) -> dict:
        """In mm or degrees a second."""
        rows = np.array([self.run.log[i][8] for i in pick]).reshape(len(pick), len(self.run.hinges))
        return {h.id: (rows[:, k] * 1000 if h.slides else np.degrees(rows[:, k])).round(4).tolist() for k, h in enumerate(self.run.hinges)}

    def loose(self) -> dict:
        """Member to when it came away from the heaviest part, and what it came away with: {id: [time, the largest thing in its lump]}."""
        run, out = self.run, {}
        main = run.main()
        for n, e in enumerate(run.epochs):
            mine = [k for k, of in e["part"].items() if of == main]
            rows = np.flatnonzero(self.epoch == n)
            if not mine or not len(rows):
                continue
            body = e["of"][max(mine, key=e["volume"].get)]
            for k, i in e["of"].items():
                if i == body:
                    out.pop(k, None)
                elif n and not e["fixed"][i] and k not in out:
                    out[k] = [round(float(self.t[rows[0]]), 5), None]
            for k in out:
                if k in e["of"]:
                    out[k][1] = max((x for x, i in e["of"].items() if i == e["of"][k]), key=e["volume"].get)
        whole = set(run.epochs[0]["of"].values())
        return out if len(whole) == 1 else {k: v for k, v in out.items() if "~" in k}

    def tilt(self, c: str) -> np.ndarray:
        """How far it leans from how it started, in degrees."""
        R = self.part(c)[0]
        return np.degrees(np.arccos(np.clip((R @ R[0].T)[:, 2, 2], -1, 1)))

    def rows(self, show):
        if not show:
            show = [h.id for h in self.run.hinges]
            e = self.run.epochs[0]
            moved = sorted((k for k, fixed in zip(e["bodies"], e["fixed"]) if not fixed), key=lambda c: -float(np.linalg.norm(np.ptp(self.part(c)[1], 0))))
            for c in moved[:2]:
                show += [f"z({c})", f"speed({c})"]
            show = show[:4 if self.run.circuit else 6]
            if self.run.circuit:
                show += [f"I({m.ref})" for m in self.run.circuit.motors[:2]]
        if len(show) > 8:
            raise CommandError("show at most 8 things at once")
        return [self.named(s) for s in show]

    def named(self, text: str):
        text = text.strip()
        for k, h in enumerate(self.run.hinges):
            if h.id == text:
                return (text, "m", self.J[:, k]) if h.slides else (text, "°", np.degrees(self.J[:, k]))
        what, _, c = text.rstrip(")").partition("(")
        if what in UNITS and self.run.scene and c in self.run.scene.moving and c not in self.run.m.components:
            return text, UNITS[what], self.run.scene.trace(self.run.log, what, c)
        if what not in UNITS or not c:
            if self.run.circuit:
                return self.run.circuit.named(text)
            raise CommandError(f"{text!r} can't be shown; use a joint that moves, or {', '.join(f'{k}(part)' for k in UNITS)}")
        _, p, v, w = self.part(c)
        y = p[:, "xyz".index(what)] if what in "xyz" else self.tilt(c) if what == "tilt" else np.linalg.norm(v if what == "speed" else w, axis=1)
        return text, UNITS[what], y


SAYS = {"breaks": "break{s}", "cracks": "crack{s}", "chips": "lose{s} a chip", "bends": "bend{s} for good", "dents": "get{s} dented", "slips": "shift{s}", "loosens": "work{s} loose", "strips out": "strip{s} out of the thread", "snaps": "snap{s}", "comes off": "come{s} apart"}
WORST = tuple(SAYS)[:2] + ("snaps", "strips out", "comes off", "slips", "loosens", "bends", "chips", "dents")


def _what(events: list[dict]) -> str:
    """What a drop did, worst first: base breaks, bolt_1 and bolt_2 work loose."""
    out = []
    for kind in WORST:
        who = list(dict.fromkeys(e["part"] for e in events if e["what"] == kind))
        screws = kind in ("snaps", "strips out", "loosens")
        if who:
            out.append(f"{in_words(who) if len(who) < (3 if screws else 5) else f'{len(who)} ' + ('screws' if screws else 'parts')} {SAYS[kind].format(s='s' if len(who) == 1 else '')}")
    return ", ".join(out)


def meanings(data: dict) -> dict[str, tuple]:
    """The parts each name stands for: a part itself, the screw of a screwed joint, or both sides of any other joint."""
    a = data["assembly"]
    of = lambda *ends: tuple(dict.fromkeys(e.partition(".")[0] for e in ends))
    return {**{k: of(j["screw"]) if j["type"] == "fastener" else of(j["a"], j["b"]) for k, j in a["joints"].items()}, **{k: (k,) for k in a["components"]}}


def named(text: str, means: dict[str, tuple], events=()) -> list[tuple[str, tuple]]:
    """The text cut where it names parts: [(words, the parts they mean)]. "3 screws work loose" means the ones in these events."""
    names = "|".join(re.escape(k) for k in sorted(means, key=len, reverse=True))
    out, at = [], 0
    for m in re.finditer(rf"(?<![\w~.-])(?:({names or '(?!)'})|(\d+ (?:screws|parts)))(?![\w~-])", text):
        if m[1]:
            who = means[m[1]]
        else:
            does = next((k for k, v in SAYS.items() if text[m.end():].startswith(" " + v.format(s=""))), None)
            who = tuple(dict.fromkeys(k for e in events if e["what"] == does for k in means.get(e["part"], ())))
        if who:
            out += [(text[at:m.start()], ()), (m[0], who)]
            at = m.end()
    return [x for x in [*out, (text[at:], ())] if x[0]]


def _far(run: Run, part: str) -> str:
    by = max((float(np.linalg.norm(x.bent, axis=1).max()) for x in run.damage.members.values() if x.of == part and x.bent is not None), default=0)
    return f" It is up to {by:.2g} mm out of shape." if by > .03 else ""


def _damage_story(run: Run) -> tuple[list[str], list[str]]:
    over, notes, many = [], [], run.asked["drops"] > 1
    by = defaultdict(list)
    for e in run.events:
        by[e["what"], e["part"]].append(e)
    when = lambda e: (f"on drop {e['drop']}" if many else f"{fmt(e['t'], 's')} in") + f", when it hits {e['against']} at {fmt(e['speed'], 'm/s')}"
    shows = any(e["what"] in ("breaks", "cracks", "chips", "bends", "dents") and not e["inside"] for e in run.events)
    inside = lambda e: " Nothing outside touched it, so from outside it may look fine." * (e["inside"] and not shows)
    over_by = lambda e: "just over" if e["ratio"] < 1.05 else f"{e['ratio']:.1f} times"
    for kind in ("breaks", "cracks", "comes off"):
        for (what, part), rows in by.items():
            if what != kind or kind == "cracks" and ("breaks", part) in by:
                continue
            e = rows[0]
            if kind == "breaks":
                left = sum(x.of == part for x in run.damage.members.values())
                over.append(f"{part} breaks {when(e)}: about {fmt(e['force'], 'N')} at the peak, {over_by(e)} what it can take." + (f" It ends up in {left} pieces." if left > 1 else "") + inside(e))
            elif kind == "cracks":
                area, of = sum(r["area"] for r in rows), max(r.get("of", 0) for r in rows)
                far = f", {min(area / of, .99) * 100:.0f}% of the way through" if of else ""
                over.append(f"{part} cracks but holds {when(e)}{far}." + (f" The crack grows on {len(rows) - 1} more hit{'s' * (len(rows) > 2)}." if len(rows) > 1 else "") + inside(e))
            else:
                over.append(f"{part} comes apart {when(e)}: it feels {fmt(e['force'], 'N')} in all.")
    for kind, text in (("snaps", "snap"), ("strips out", "strip out of the thread")):
        if who := [p for (w, p) in by if w == kind]:
            e = by[kind, who[0]][0]
            over.append(f"{in_words(who)} {text}{'s' * (len(who) == 1)}, the first {when(e)}.")
    slips = defaultdict(float)
    for (what, _), rows in by.items():
        for e in rows if what == "slips" else ():
            slips[e["part"], e["on"].partition("~")[0]] += e["by"] * 1000
    for (part, on), far in slips.items():
        over.append(f"{part} shifts {far:.2g} mm on {on}, as far as its screws can move in their holes, so they no longer line up as designed.")
    loose = sorted({k.id for k in run.damage.links if k.screw and k.loose} | {e["part"] for e in run.events if e["what"] == "loosens" and any(k.id == e["part"] and k.loose for k in run.damage.links)})
    if loose:
        over.append(f"{in_words(loose[:6])} {'are' if len(loose) > 1 else 'is'} loose at the end, with less than half the clamping left.")
    chilled = [k for k in run.squeezed if k.screw and k.clamp < .9 * k.first]
    if chilled:
        worst = min(k.clamp / k.first for k in chilled)
        (over if worst < .5 else notes).append(f"At {run.around.temperature:g} °C {in_words([k.id for k in chilled[:6]])} {'have' if len(chilled) > 1 else 'has'} only {worst * 100:.0f}% of the clamping from when {'they were' if len(chilled) > 1 else 'it was'} tightened at 20 °C, before anything hits.")
    slack = [p for (w, p) in by if w == "loosens" and p not in loose and not any(k in by for k in (("snaps", p), ("strips out", p)))]
    if slack:
        notes.append(f"{in_words(slack[:6])} loosen{'s' * (len(slack) == 1)} a little.")
    for (what, part), rows in by.items():
        if what == "bends" and ("breaks", part) not in by:
            e = max(rows, key=lambda r: r["stretch"])
            (over if e["stretch"] > .3 * matter(run.m.components[part].material, run.around.temperature).stretch else notes).append(f"{part} bends for good {when(e)}." + inside(e) + _far(run, part))
    if dents := [p for (w, p) in by if w == "dents" and not any((k, p) in by for k in ("breaks", "bends"))]:
        notes.append(f"{in_words(dents[:4])} get{'s' * (len(dents) == 1)} dented.")
    if chips := [p for (w, p) in by if w == "chips" and ("breaks", p) not in by]:
        notes.append(f"{in_words(chips[:4])} lose{'s' * (len(chips) == 1)} a chip where it hits.")
    broken = {p for (w, p) in by if w in ("breaks", "cracks", "chips")}
    fine = sorted(((r, p) for p, (r, _) in run.damage.nearest.items() if p not in broken), reverse=True)
    if fine:
        notes.append(f"The hardest worked part that holds is {fine[0][1]}, at {int(min(fine[0][0], .99) * 100)}% of what breaks it.")
    if run.events or fine:
        notes.append("Strength is an estimate from typical figures for each material. A real print can be weaker between its layers.")
    return over, notes


def _tips(t, lean) -> float:
    """When it leaned past 45° for the last time."""
    return float(t[min(np.flatnonzero(lean <= 45)[-1] + 1, len(t) - 1)]) if (lean <= 45).any() else float(t[0])


def _why(hinges: list[Hinge], lags: list[Lag], was: bool) -> tuple[bool, str]:
    """Whether the motors on a hinge gave all they have, and what kept them from where they should be."""
    h, lag = hinges[0], lags[0]
    unit, near = ("N", .0005) if h.slides else ("N·m", math.radians(.5))
    full = all(k.most is not None and x.used > .95 * k.most for k, x in zip(hinges, lags))
    if full:
        each = list(dict.fromkeys(f"{k.most:g}" for k in hinges))
        why = f"{' and '.join(each)} {unit} {'each ' * (len(hinges) > 1 and len(each) == 1)}{'are' if len(each) > 1 else 'is'} too weak"
    elif stop := next((v for v in h.limits or () if abs(lag.now - v * (.001 if h.slides else math.radians(1))) < near), None) if not lag.against else None:
        return full, f"its limits stop it at {stop:g}{' mm' if h.slides else '°'}"
    else:
        why = f"something {'held' if was else 'holds'} it"
    return full, why + (f", or {in_words(list(lag.against))} {'was' if was else 'is'} in the way" if lag.against else "")


def _behind(run: Run) -> list[str]:
    """What motors didn't keep up with, at the end or on the way. One sentence for all that turn the same hinge."""
    out, shared = [], defaultdict(list)
    for h in run.hinges:
        shared[h.pair].append(h)
    who, *_ = run.world.contacts()
    for hinges in shared.values():
        short = sorted((h for h in hinges if h in run.live and h.off and not h.powered), key=lambda h: -abs(h.late))
        fell = sorted((h for h in hinges if h.worst), key=lambda h: -h.worst.by)
        names = lambda some: f"The motor{'s' * (len(some) > 1)} on {in_words([h.id for h in some])}"
        when = lambda x: f"{fmt(x.at, 's')} in" + f", on drop {x.drop}" * (run.asked["drops"] > 1)
        strength = lambda full: f"{'' if full else 'not '}at {'their' if len(fell) > 1 else 'its'} full strength"
        if fell:
            worst = fell[0].worst
            full, why = _why(fell, [h.worst for h in fell], True)
        if short:
            h = short[0]
            ends = [Lag(run.t, run.t, by=abs(x.late), now=x.now, used=abs(run.effort(x)), against=run.against(x, who)) for x in short]
            said = f"{names(short)} {'are' if len(short) > 1 else 'is'} {h.says(abs(h.late))} away from where {'they' if len(short) > 1 else 'it'} should be at the end: {_why(short, ends, False)[1]}."
            if fell and worst.by > 1.25 * abs(h.late):
                said += f" The most was {h.says(worst.by)}, {when(worst)}, {strength(full)}."
            out.append(said)
        elif fell:
            later = ", and caught up later" * all(h in run.live and h.stuck is None for h in fell)
            out.append(f"{names(fell)} fell {fell[0].says(worst.by)} behind, {when(worst)}{later}. {'It was' if len(fell) == 1 else 'They were'} {strength(full)} then: {why}.")
    return out


def _story(run: Run, probe: _Probe) -> tuple[list[str], list[str]]:
    around, asked, touches = run.around, run.asked, run.touches
    over, notes = _damage_story(run) if asked["damage"] else ([], [])
    broken = any(e["what"] in ("breaks", "comes off", "snaps", "strips out") for e in run.events)
    soft = Counter((x.matter.name, x.of) for x in run.damage.members.values() if x.matter.soft)
    if soft:
        names = sorted({n for n, _ in soft})
        over.append(f"At {around.temperature:g} °C {in_words(names)} {'are' if len(names) > 1 else 'is'} soft, so {in_words(sorted({p for _, p in soft})[:4])} would sag and lose shape. That isn't shown.")
    first = run.epochs[0]
    jointed = {c for h in run.hinges for c, *_ in h.on}
    if asked["drops"] == 1 and not broken:
        for b, fixed in zip(first["bodies"], first["fixed"]):
            mine = [k for k, i in first["of"].items() if first["bodies"][i] == b]
            if fixed or jointed & set(mine) or b in asked["throw"] or _is_ball(solid_of(run.m.components[b]).points):
                continue
            lean = probe.tilt(b)
            if lean[-1] > 45 and any(b in k and run.foreign & set(k) for k in touches):
                if asked["lift"]:
                    notes.append(f"{b} doesn't land the way it started: it ends up turned {lean[-1]:.0f}°.")
                else:
                    over.append(f"{b} tips over {fmt(_tips(probe.t, lean), 's')} in: it leans {lean[-1]:.0f}° at the end.")
    over += _behind(run)
    for h in run.live:
        if h.rule and h.most is None and h.rule.way in ("follow", "speed"):
            notes.append(f"{h.id} has no motor strength, so it moved as if nothing could stop it. Set {'force_n' if h.slides else 'torque_nm'}.")
        if h.plan and h.most is None:
            notes.append(f"{h.id} has no motor strength, so it moved as if nothing could stop it. Set {'force_n' if h.slides else 'torque_nm'}.")
    hits = sorted((t, *names, s) for names, (t, s) in touches.items() if s > .05 and t > .002 and not any("~" in k for k in names))
    for t, a, b, s in hits[:4]:
        a, b = (b, a) if a in run.foreign else (a, b)
        notes.insert(0 if asked["drops"] == 1 and t == hits[0][0] else len(notes), f"{a} hits {b} at {fmt(s, 'm/s')} after {fmt(t, 's')}.")
    still = [b.name for i, b in enumerate(run.bodies) if not b.fixed and np.linalg.norm(run.state[2][i]) > .02 and "~" not in b.name]
    if still and asked["drops"] == 1:
        notes.append(f"Still moving at the end: {in_words(still[:4])}.")
    if run.stopped:
        over.insert(0, run.stopped)
    elif run.tired is not None:
        over.append(f"Hits after {fmt(run.tired, 's')} weren't looked into for damage, because that was taking too long.")
    if run.m.data.get("room") and not run.scene:
        notes.append("The scanned room is left out, because the surroundings have no floor.")
    if run.scene:
        if "floor_material" not in run.m.data["surroundings"]:
            notes.append(f"Nobody said what the floor is made of, so it was taken for {around.floor_material}.")
        for x, y in zip((over, notes), run.scene.story(run.log, run.touches, probe.part(run.main())[1] if run.main() else None, run.main())):
            x += y
    notes.append(f"Around it: {around.words()}.")
    pairs = []
    for a, b in sorted(p for p in run.met if run.own_faces & set(p))[:4]:
        (ma, fa, _, ra, sa), (mb, fb, _, rb, sb) = a, b = run.surfaces[a], run.surfaces[b]
        usual = fa is fb is ra is rb is None and sa == sb == 1 and "|".join(sorted((ma, mb))) not in around.pairs
        slides, _, rest = _meet(a, b, around)
        pairs.append(f"{ma} on {mb} {slides:.2g}" + f", and {rest:.2g} until it slips" * (rest > slides) + " (typical, dry)" * usual)
    for x in run.teeth:
        if x.play and x.index >= 0:
            unit = "mm" if x.b.slides else "°"
            free = x.play / abs(x.pace) / (.001 if x.b.slides else math.radians(1))
            notes.append(f"The teeth between {x.a.id} and {x.b.id} have {x.play * 1000:.2g} mm of play, so {x.b.id} can move {free:.2g}{'' if unit == '°' else ' '}{unit} by itself.")
    if pairs:
        notes.append(f"Friction: {'; '.join(pairs)}.")
    return over, notes


# ---- what broke off

def name_pieces(pieces: dict, gone: set, taken=()):
    """base_frag_1 and so on, the largest first. The ones that broke again later come last."""
    count = Counter()
    for k in sorted(pieces, key=lambda k: (k in gone, -pieces[k]["mm3"])):
        p = pieces[k]
        while "name" not in p:
            count[p["of"]] += 1
            if (name := f"{p['of']}_frag_{count[p['of']]}") not in taken:
                p["name"] = name


def fragments(film: dict) -> list[dict]:
    """What the parts are in at the end, largest first. away_mm: how far from the rest it ended up, or None if it is still held on."""
    broke, out = {c["id"] for c in film["cracks"] if c.get("gone")}, []
    f = film["follow"]
    for k, p in film["pieces"].items():
        last = film["frames"].get(k, [None])[-1]
        if k in broke or last is None:
            continue
        v = np.array(p["v"])
        at = _turn(np.array([last[3:]]))[0] @ ((v.max(0) + v.min(0)) / 2) + last[:3]
        out.append({"id": k, "name": p["name"], "of": p["of"], "size_mm": np.round(np.ptp(v, 0), 1).tolist(), "g": p.get("g"), "broke_off_s": p["from"], "at_mm": np.round(at, 1).tolist(),
                    "away_mm": round(float(np.linalg.norm(at - f["path"][-1][:3])), 1) if f and k in film["loose"] else None, "stuck_to": _held_with(film, k)})
    return sorted(out, key=lambda x: -film["pieces"][x["id"]]["mm3"])


def _held_with(film, k) -> list[str]:
    """The names of what flew off together with it."""
    if k not in film["loose"]:
        return []
    lead = film["loose"][k][1]
    return [film["pieces"][x]["name"] if x in film["pieces"] else x for x, (_, y) in film["loose"].items() if y == lead and x != k]


def in_short(x: dict) -> str:
    size = " × ".join(f"{v:g}" for v in x["size_mm"])
    held = f" with {in_words(x['stuck_to'][:5])}" if x["stuck_to"] else ""
    end = "still held on" if x["away_mm"] is None else f"ended {fmt(x['away_mm'] / 1000, 'm')} from the rest{held}"
    return f"{x['name']}: a piece of {x['of']}, {size} mm" + (f", {x['g']:.3g} g" if x["g"] is not None else "") + f", broke off {fmt(x['broke_off_s'], 's')} in, {end}"


def piece(film: dict, name: str) -> str | None:
    return next((k for k, p in film["pieces"].items() if p["name"] == name), None)


def rename(root, data: dict, old: str, new: str) -> dict:
    """Give a fragment another name, in the last simulation. Returns that."""
    film, new = load(root), new.strip()
    if film is None or film["design"] != fingerprint(data):
        raise CommandError("there is no simulation of the design as it is now")
    k = piece(film, old)
    if k is None:
        raise CommandError(f"there is no fragment {old!r}; there is {', '.join(p['name'] for p in film['pieces'].values()) or 'none'}")
    if not re.fullmatch(r"\w[\w .-]{0,39}", new):
        raise CommandError("a name is up to 40 letters, numbers, spaces, dots, dashes and underscores")
    if new != old and (new in data["assembly"]["components"] or piece(film, new)):
        raise CommandError(f"there already is a {new}")
    film["pieces"][k]["name"] = new
    _write(root, film)
    return film


# ---- keeping it

def save(root, data: dict, result: dict, ask: dict | None = None) -> int:
    """The frames, for playing in the 3D view, and what was asked for. The graphs are kept with the circuit's. Returns the number of the run."""
    _write(root, {"design": fingerprint(data), "ask": ask, **{k: result[k] for k in (*KEPT, *STORY) if k in result}})
    spice._write(root, data, {k: v for k, v in result.items() if k not in (*KEPT, "joints", "speeds", "asked_for")})
    return runs.keep(root, data, result, ask or {})


def _write(root, film: dict):
    folder = Path(root) / ".atlas"
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{FILE}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(film), encoding="utf-8")
    os.replace(tmp, folder / FILE)


def load(root) -> dict | None:
    try:
        r = json.loads((Path(root) / ".atlas" / FILE).read_text(encoding="utf-8"))
        if not r["frames"] or not r["at"] or "loose" not in r:       # older ones can't be followed
            return None
        name_pieces(r["pieces"], {c["id"] for c in r["cracks"] if c.get("gone")})
        return r
    except (OSError, ValueError, KeyError, TypeError):
        return None
