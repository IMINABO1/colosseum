"""Gears that turn each other: which way and how far one joint goes when the other does, and where their teeth meet."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..doc import CommandError, Design, command, get
from .gears import Gear, pair


@dataclass
class Mesh:
    """Joint b follows joint a. Places and directions are in the parts' own axes, in mm."""
    a: str
    b: str
    ratio: float            # how far b goes for each degree or mm of a
    parts: tuple[str, str]
    point: tuple[np.ndarray, np.ndarray]    # the middle of each gear, or a place on a rack's pitch line
    axis: tuple[np.ndarray, np.ndarray]     # the axis of a gear, or the way a rack's pitch line runs
    out: np.ndarray                         # for a rack, the way its teeth point
    share: float            # how far along the line between the two middles the teeth meet
    reach: float            # the pitch radius of the gear on a rack
    rack: int               # which of the two is a rack, or -1
    sizes: tuple
    loose: float            # how much play there is between the teeth, in mm along the pitch line
    pace: float             # how fast b's teeth go along the direction in which they push, in mm for each degree or mm of b


def _sizes(f: dict, params):
    from ..expr import number
    n = lambda k, d=None: number(f.get(k, d), params) if f.get(k, d) is not None else None
    return Gear(n("module"), int(n("teeth")), n("angle", 20), n("helix", 0), n("shift", 0), n("backlash", 0), f.get("kind") == "internal", n("short", 0))


def _toothed(m, comps) -> list[tuple]:
    """The gears on these components: component, sizes, whether it is a rack, middle, axis or run, and which way a rack's teeth point."""
    from build123d import Rot
    from ..expr import number
    from .part import AXES, frame
    out = []
    for k in comps:
        c = m.components[k]
        for f in m.data["parts"][c.part]["features"]:
            if f["type"] != "gear" or f.get("op", "add") != "add":
                continue
            loc = frame([number(v, m.params) for v in f.get("at", (0, 0, 0))], AXES[f.get("axis", "Z").upper()]) * Rot(0, 0, number(f.get("turn", 0), m.params))
            T, rack = _mat(loc), f.get("kind") == "rack"
            middle = T[:, 3] + T[:, 2] * number(f["width"], m.params) / 2
            out.append((k, _sizes(f, m.params), rack, middle, T[:, 0] if rack else T[:, 2], T[:, 1]))
    return out


def _mat(loc) -> np.ndarray:
    from .model import _mat as plain
    return plain(loc)


def mesh(m, a: str, b: str) -> Mesh:
    """How two joints' gears run together, from their teeth and from where they are."""
    ja, jb = m.joints[a], m.joints[b]
    on = {j.id: m.moved_by(j, alone=True) for j in (ja, jb)}
    both = set(on[a]) & set(on[b])
    ours = [_toothed(m, [k for k in on[j] if k not in both]) for j in (a, b)]
    if not all(ours):
        none = [j for j, got in zip((a, b), ours) if not got]
        raise ValueError(f"nothing that only {' or '.join(none)} moves has a gear feature")
    now = {k: _mat(c.loc) for k, c in m.components.items()}
    turn, place = (lambda k, v: now[k][:, :3] @ v), (lambda k, p: now[k][:, :3] @ p + now[k][:, 3])
    best, near = None, []
    for x in ours[0]:
        for y in ours[1]:
            if got := _fit(x, y, turn, place):
                near.append(got[0])
                if abs(got[0]) <= .35 * x[1].module and (best is None or abs(got[0]) < abs(best[0])):
                    best = *got, x, y
    if best is None:
        raise ValueError(f"the teeth of {ours[0][0][0]} and {ours[1][0][0]} don't meet" + (f": their axes are {abs(min(near, key=abs)):.3g} mm too {'far apart' if min(near, key=abs) > 0 else 'close'}" if near else
                         "; gears need the same module, pressure angle and parallel axes"))
    _, share, reach, rack, spot, way, x, y = best

    def pace(j, k):
        step = 1e-2
        T = [_mat(m.posed({j.id: j.value + s}, alone=True)[k]) for s in (-step, step)]
        local = now[k][:, :3].T @ (spot - now[k][:, 3])
        ahead, behind = (t[:, :3] @ local + t[:, 3] for t in T[::-1])
        return float((ahead - behind) @ way) / (2 * step)
    pa, pb = pace(ja, x[0]), pace(jb, y[0])
    if min(abs(pa), abs(pb)) < 1e-6:
        raise ValueError(f"{a if abs(pa) < 1e-6 else b} doesn't move its teeth past the other's; the joint has to turn about the gear's own axis, or slide along the rack")
    travel = [math.radians(1) * g[1].pitch if not g[2] else 1.0 for g in (x, y)]
    if any(abs(abs(p) - t) > .02 * t for p, t in zip((pa, pb), travel) if t != 1.0):
        raise ValueError(f"{a if abs(abs(pa) - travel[0]) > .02 * travel[0] else b} doesn't turn about its gear's own axis")
    exact = x[1].teeth / y[1].teeth if rack < 0 else travel[0] / travel[1]
    return Mesh(a, b, math.copysign(exact, pa * pb), (x[0], y[0]), (x[3], y[3]), (x[4], y[4]), (x if rack == 0 else y)[5], share, reach, rack, (x[1], y[1]), _loose(best[0], x[1], y[1], rack), math.copysign(travel[1], pb))


def _loose(far: float, ga: Gear, gb: Gear, rack: int) -> float:
    """The play between two gears' teeth: what their own teeth leave, and what the distance between them adds or takes."""
    inside = ga.internal or gb.internal
    if rack >= 0:
        far -= (ga.shift + gb.shift) * ga.module        # a shifted gear's teeth are thicker where the rack's pitch line is
    return max((ga.backlash + gb.backlash) / 2 + (-2 if inside else 2) * far * math.tan(math.radians(ga.angle)), 0.0)


def _fit(x, y, turn, place):
    """How far two gears are from where they should be, then where and which way their teeth push. None if they could never mesh."""
    (ka, ga, ra, pa, na, _), (kb, gb, rb, pb, nb, _) = x, y
    if ra and rb or abs(ga.module - gb.module) > 1e-6 or abs(ga.angle - gb.angle) > 1e-6 or ga.internal and gb.internal:
        return None
    A, B, na, nb = place(ka, pa), place(kb, pb), turn(ka, na), turn(kb, nb)
    if ra or rb:
        (wheel, n, g), (bar, run, up) = ((B, nb, gb), (A, na, turn(ka, x[5]))) if ra else ((A, na, ga), (B, nb, turn(kb, y[5])))
        if g.internal or abs(n @ run) > 1e-3 or abs(n @ up) > 1e-3:
            return None
        return float((wheel - bar) @ up) - g.pitch, 0.0, g.pitch, 0 if ra else 1, wheel - up * g.pitch, run
    if abs(na @ nb) < 1 - 1e-6 or abs(abs(ga.helix) - abs(gb.helix)) > 1e-6:
        return None
    d = B - A
    along = na * (na @ d)
    d = d - along
    inside = ga.internal or gb.internal
    small, big = (gb, ga) if ga.internal else (ga, gb)
    try:
        want = pair(small.module, small.teeth, big.teeth, small.angle, abs(small.helix), small.shift, big.shift, inside)["centre_distance"]
    except ValueError:
        return None
    far = float(np.linalg.norm(d))
    if far < 1e-6:
        return None
    share = ga.teeth / (ga.teeth + (-1 if inside else 1) * gb.teeth)
    return far - want, share, 0.0, -1, A + share * d + along / 2, np.cross(na, d / far)


class Teeth:
    """One mesh while everything moves, in metres."""

    def __init__(self, of: Mesh, hinges):
        self.of, self.a, self.b = of, hinges[of.a], hinges[of.b]
        size = lambda h: .001 if h.slides else math.radians(1)
        self.ratio, self.pace = of.ratio * size(self.b) / size(self.a), of.pace * .001 / size(self.b)
        self.play = of.loose / 1000 if of.loose > 1e-4 else 0.0
        self.index, self.ends, self.apart = -1, None, None

    def join(self, world, end):
        """end finds a place of a part on its body, or None if it has gone."""
        self.index, of = -1, self.of
        frame = lambda k: np.stack([of.axis[k], of.out if of.rack == k else np.zeros(3), np.zeros(3)], 1)
        self.ends = [end(of.parts[k], frame(k), of.point[k] / 1000) for k in (0, 1)]
        if None not in self.ends and self.ends[0][0] != self.ends[1][0] and self.apart is not False:
            self.index = world.teeth(self.ends[0][0], self.ends[1][0])

    def push(self, world, p, R, dt):
        """Say where and which way the teeth push now. Without play, the flank that carried the load last carries it again."""
        if self.index < 0:
            return
        of, (ga, gb) = self.of, self.of.sizes
        (ia, Fa, pa), (ib, Fb, pb) = self.ends
        A, B, Fa, Fb = p[ia] + R[ia] @ pa, p[ib] + R[ib] @ pb, R[ia] @ Fa, R[ib] @ Fb
        if of.rack >= 0:
            wheel, n, bar, F, g = (B, Fb[:, 0], A, Fa, gb) if of.rack == 0 else (A, Fa[:, 0], B, Fb, ga)
            way, up, gap = F[:, 0], F[:, 1], float((wheel - bar) @ F[:, 1])
            spot, slope = wheel - up * of.reach / 1000, math.tan(g.pressure)
            into = -up if of.rack == 0 else up      # from where they touch into a
            lean, around = g.helix, float(way @ np.cross(n, -up))
        else:
            n, d = Fa[:, 0], B - A
            along = n * (n @ d)
            d = d - along
            gap = float(np.linalg.norm(d))
            out = d / gap
            spot, way = A + of.share * d + along / 2, np.cross(n, out)
            slope = math.tan(math.acos(min(abs(gb.base - ga.base if ga.internal or gb.internal else ga.base + gb.base) / 1000 / gap, 1)))
            toward = 1 if (spot - A) @ out > 0 else -1
            into = (toward if ga.internal else -toward) * out
            lean, around = ga.helix, float(toward)
        self.apart = gap if self.apart is None else self.apart
        if gap - self.apart > 2 * ga.module / 1000 or gb.internal != ga.internal and self.apart - gap > 2 * ga.module / 1000:
            world.part(self.index)
            self.index, self.apart = -1, False
            return
        flank = lambda side: way + side * slope * into - around * math.tan(math.radians(lean)) * n
        ahead = (self.b.now - self.b.start - self.ratio * (self.a.now - self.a.start)) * self.pace     # how far b's teeth are past the middle of their gap
        if not self.play:
            full = flank(float(np.sign(world.pushed(self.index))))
            size = float(np.linalg.norm(full))
            world.mesh(self.index, spot, full / size, 40 * ahead / size)
            return
        ways, speeds = np.array([flank(1), flank(-1)]), []
        size = float(np.linalg.norm(ways[0]))
        for side in (1, -1):
            deep = side * ahead - self.play / 2
            speeds.append(side * deep * (40 if deep > 0 else 1 / dt) / size)
        world.flanks(self.index, spot, ways / size, speeds)


def links(joints: dict) -> dict[str, str]:
    """Which joint each geared one follows."""
    return {k: j["geared"] for k, j in joints.items() if j.get("geared")}


@command
def gear_joints(d: Design, a: str, b: str):
    """Let two joints run together through the teeth of their gears: joint b turns or slides as joint a turns it, and the other way round. The ratio and the direction come from the teeth.
    Both gears have to be in place, each on a joint about its own axis, or a rack on a slider. It works for gears on parallel axes, ring gears and racks, but not for planet gears, whose axes move.
    Move or drive only one of the two afterwards."""
    from .model import Model
    joints = d.data["assembly"]["joints"]
    for k in (a, b):
        if get(joints, k, "joint")["type"] not in ("revolute", "slider", "cylindrical"):
            raise CommandError(f"{k} is a {joints[k]['type']} joint; gears need revolute joints, or a slider for a rack")
    at = a
    while at:
        if at == b:
            raise CommandError(f"{b} already turns {a}")
        at = joints[at].get("geared")
    if joints[b].get("geared"):
        raise CommandError(f"{b} already follows {joints[b]['geared']}; use ungear_joint first")
    m = Model.of(d)
    if bad := next((m.joint_errors[k] for k in (a, b) if k in m.joint_errors), None):
        raise CommandError(bad)
    try:
        got = mesh(m, a, b)
    except ValueError as e:
        raise CommandError(str(e)) from None
    joints[b]["geared"] = a
    unit = lambda k: "°" if joints[k]["type"] == "revolute" else " mm"
    return f"{b} goes {got.ratio:.5g}{unit(b)} for each 1{unit(a)} of {a}"


@command
def ungear_joint(d: Design, id: str):
    """Let a joint that gear_joints tied to another move by itself again."""
    if not get(d.data["assembly"]["joints"], id, "joint").pop("geared", None):
        raise CommandError(f"{id} doesn't follow another joint")
