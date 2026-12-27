"""What a hit does to the parts of an assembly: bending, cracks, breaks, and screws that slip, loosen, strip or snap.

A hit is over in a moment, so it is treated as one steady push. How hard comes from energy: the parts behave as springs that
must stop the weight behind the hit. That push, and the inertia of everything it slows down, runs through the screws and
joints into every part, whose stress decides what gives.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .matter import Matter
from .stress import Grid, Stress, hardest, principal, von_mises

GRAIN = .02             # stiffness left in a brick that has cracked
SMALLEST = 10           # bricks a piece must have to crack again
SCRAP = .03             # pieces smaller than this share of their part are left alone
LOOSENS = .7            # what is left of a screw's clamping each time it slips
SHAKES = .3             # hits slower than this in m/s are left out


@dataclass
class Member:
    """A part, or a piece of one. R and p place it in the world, in metres."""
    id: str
    of: str
    shape: object                   # a manifold, in mm in the part's own axes
    volume: float                   # m³ and the rest in metres, in the part's own axes
    centre: np.ndarray
    inertia: np.ndarray             # at density 1
    points: np.ndarray
    hulls: list[np.ndarray]
    density: float
    matter: Matter
    face: int
    held: bool
    R: np.ndarray
    p: np.ndarray
    share: float = 1.0              # of the whole part
    kept: dict = field(default_factory=dict)        # where a whole part keeps its grid between runs
    worn: np.ndarray | None = None  # how far each brick has been stretched for good
    split: np.ndarray | None = None  # which bricks have cracked
    bent: np.ndarray | None = None  # how many mm each node of its grid has moved for good
    solid: bool = True              # False for screws and nuts, which are judged as fasteners

    @property
    def mass(self) -> float:
        return self.volume * self.density

    @property
    def middle(self) -> np.ndarray:
        return self.R @ self.centre + self.p

    def turning(self) -> np.ndarray:
        return self.R @ (self.inertia * self.density) @ self.R.T

    def grid(self) -> Grid:
        if "grid" not in self.kept:
            self.kept["grid"] = Grid(self.shape, max(int(4000 * self.share ** .5), 300))
        return self.kept["grid"]

    def stress(self) -> Stress:
        """For a Young's modulus of 1, so that it serves at any temperature."""
        key = f"stress {self.matter.nu}"
        if self.split is not None and self.split.any():
            key = f"{key} {self.split.sum()} {hash(self.split.tobytes())}"
        if key not in self.kept:
            for old in [k for k in self.kept if k.startswith(f"stress {self.matter.nu} ")]:
                del self.kept[old]
            grid = self.grid()
            if self.split is not None and self.split.any():
                whole, grid = grid, object.__new__(Grid)
                grid.__dict__.update(whole.__dict__)
                grid.full = np.where(self.split, whole.full * GRAIN, whole.full)
            self.kept[key] = Stress(grid, 1.0, self.matter.nu)
        return self.kept[key]

    def tops(self) -> np.ndarray:
        """The most tension each brick can show."""
        return np.broadcast_to(self.matter.breaks(0.0 if self.worn is None else self.worn), len(self.grid().cells))


@dataclass
class Link:
    """What holds two members together. Without a screw, or a strength someone gave, it is taken as never letting go."""
    id: str
    a: str
    b: str
    anchor: np.ndarray              # in the world, in m, when it was made: kept in a's axes
    holds: float | None = None      # N it takes to pull apart
    along: np.ndarray | None = None  # for a screw: from b towards a, in a's axes
    screw: str | None = None
    room: float = 0.0               # m the screw can move sideways in its hole
    clamp: float = 0.0
    first: float = 0.0
    proof: float = 0.0
    shear: float = 0.0
    strips: bool = False
    radius: float = 3.0             # mm of material round it that carries the load
    slipped: float = 0.0
    spots: dict[str, np.ndarray] = field(default_factory=dict)       # member to the nodes that carry it

    @property
    def loose(self) -> bool:
        return bool(self.first) and self.clamp < .4 * self.first


@dataclass
class Hit:
    """One body's share of a hit: where, which way it is pushed, and what part of the total."""
    member: str
    at: np.ndarray
    push: np.ndarray
    share: float


@dataclass
class Event:
    what: str           # breaks, cracks, chips, bends, dents, slips, loosens, strips out, snaps, comes off
    who: str
    ratio: float
    force: float = 0.0
    more: dict = field(default_factory=dict)


def _nodes(member: Member, link: Link, other: Member) -> np.ndarray:
    """The nodes where a link's load goes in: all round a screw, or all over where the two parts touch."""
    if member.id in link.spots:
        return link.spots[member.id]
    grid = member.grid()
    world = grid.nodes / 1000 @ member.R.T + member.p
    if link.screw is None:
        g = other.grid()
        from scipy.spatial import cKDTree
        local = (world - other.p) @ other.R * 1000
        _, near = cKDTree(g.middle).query(local, k=min(12, len(g.middle)))
        away = np.abs(local[:, None] - g.middle[near.reshape(len(local), -1)]) - g.size[near.reshape(len(local), -1)] / 2
        got = np.flatnonzero((away.max(2) < .35).any(1))
    else:
        got = np.zeros(0, int)
    if len(got) < 3:
        d = np.linalg.norm(world - link.world(member, other), axis=1) * 1000
        got = np.flatnonzero(d <= max(link.radius, np.partition(d, min(5, len(d) - 1))[min(5, len(d) - 1)]))
    link.spots[member.id] = got
    return got


def _place(link: Link, member: Member, other: Member) -> np.ndarray:
    a = member if member.id == link.a else other
    return a.R @ link.anchor + a.p


Link.world = _place


def _across(member: Member, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where a link's nodes are about their middle, in m in the world, how much each carries, and that middle."""
    grid, s = member.grid(), member.stress()
    at = grid.nodes[nodes] / 1000 @ member.R.T + member.p
    w = s.mass[nodes] + 1e-12
    w = w / w.sum()
    middle = w @ at
    return at - middle, w, middle


def _sound(m: Member, at: np.ndarray) -> np.ndarray:
    """The nearest spot to this that hasn't cracked, because that is what takes the load."""
    if m.split is None or not m.split.any() or m.split.all():
        return at
    grid = m.grid()
    gap = np.maximum(np.abs(grid.middle - at) - grid.size / 2, 0)
    far = np.linalg.norm(gap, axis=1)
    if m.split[i := int(far.argmin())]:
        i = int(np.where(m.split, np.inf, far).argmin())
        return np.clip(at, grid.middle[i] - grid.size[i] / 2, grid.middle[i] + grid.size[i] / 2)
    return at


def _wrench(member: Member, nodes, force, torque) -> np.ndarray:
    """Forces at the nodes, in the part's own axes, that add up to a force and a torque about their middle."""
    r, w, _ = _across(member, nodes)
    I = np.einsum("n,nij->ij", w, np.einsum("ni,ni->n", r, r)[:, None, None] * np.eye(3) - np.einsum("ni,nj->nij", r, r))
    turn = np.linalg.pinv(I, rcond=1e-3) @ torque
    out = np.zeros((len(member.grid().nodes), 3))
    out[nodes] = w[:, None] * (force + np.cross(turn, r)) @ member.R
    return out.reshape(-1)


class Loads:
    """What a push of one newton in all does to a body, from the inertia of its parts to the stress in each."""

    def __init__(self, members: list[Member], links: list[Link], hits: list[Hit], fixed: bool, radius: float):
        self.members = {m.id: m for m in members}
        self.links = [k for k in links if k.a in self.members and k.b in self.members]
        self.hits, self.fixed = hits, fixed
        mass = sum(m.mass for m in members)
        centre = sum(m.mass * m.middle for m in members) / mass
        total = sum((h.share * h.push for h in hits), np.zeros(3))
        twist = sum((np.cross(h.at - centre, h.share * h.push) for h in hits), np.zeros(3))
        if fixed:
            a, spin, self.give = np.zeros(3), np.zeros(3), 0.0
        else:
            I = sum(m.turning() + m.mass * ((m.middle - centre) @ (m.middle - centre) * np.eye(3) - np.outer(m.middle - centre, m.middle - centre)) for m in members)
            a, spin = total / mass, np.linalg.solve(I, twist)
            self.give = float(total @ a + twist @ spin)         # 1 / the weight that the push has to stop
        self.passed = self._through(a, spin, centre)
        self.moved, self.bent, self.pressed = {}, 0.0, {}
        for m in members:
            if m.held or not m.solid or m.share < SCRAP:
                continue
            s, load = m.stress(), 0
            for h in hits:
                if h.member == m.id:
                    at = _sound(m, (h.at - m.p) @ m.R * 1000)
                    load = load + s.spread(at, h.share * h.push @ m.R, radius)
                    grid = m.grid()
                    gap = np.linalg.norm(np.maximum(np.abs(grid.middle - at) - grid.size / 2, 0), axis=1)
                    self.pressed[m.id] = self.pressed.get(m.id, False) | (gap <= max(2 * radius, float(np.median(grid.size))))
            for link, (force, torque) in zip(self.links, self.passed):
                if m.id in (link.a, link.b):
                    sign = 1 if m.id == link.b else -1
                    other = self.members[link.a if m.id == link.b else link.b]
                    load = load + _wrench(m, _nodes(m, link, other), sign * force, sign * torque)
            if np.ndim(load) == 0:
                continue
            u, whole = s.solve(load)
            self.moved[m.id] = u
            self.bent += float(u @ whole) / m.matter.modulus

    def _through(self, a, spin, centre) -> list[tuple[np.ndarray, np.ndarray]]:
        """The force and torque each link passes to its second member. Where there are several ways round, the load is shared evenly."""
        if not self.links:
            return []
        row = {m.id: 6 * i for i, m in enumerate(m for m in self.members.values() if not m.held)}
        A, want = np.zeros((6 * len(row), 6 * len(self.links))), np.zeros(6 * len(row))
        cross = lambda r: np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        scale = []
        for k, link in enumerate(self.links):
            ends = [self.members[link.a], self.members[link.b]]
            solid = next((i for i in (1, 0) if ends[i].solid), 1)
            r, w, at = _across(ends[solid], _nodes(ends[solid], link, ends[1 - solid]))
            size = max(float(np.sqrt(w @ np.einsum("ni,ni->n", r, r))), 1e-4)
            scale.append(size)
            for m, sign in ((ends[0], -1), (ends[1], 1)):
                if m.id in row:
                    i = row[m.id]
                    A[i:i + 3, 6 * k:6 * k + 3] = sign * np.eye(3)
                    A[i + 3:i + 6, 6 * k:6 * k + 3] = sign * cross(at - m.middle)
                    A[i + 3:i + 6, 6 * k + 3:6 * k + 6] = sign * np.eye(3) * size
        for name, i in row.items():
            m = self.members[name]
            want[i:i + 3] = m.mass * (a + np.cross(spin, m.middle - centre))
            want[i + 3:i + 6] = m.turning() @ spin
        for h in self.hits:
            if h.member in row:
                i, m = row[h.member], self.members[h.member]
                want[i:i + 3] -= h.share * h.push
                want[i + 3:i + 6] -= np.cross(h.at - m.middle, h.share * h.push)
        # Torques count in the size of the arms they work on, or metres and newtons would be weighed against each other.
        size = np.array([.02 if i % 6 > 2 else 1 for i in range(len(want))])
        x = np.linalg.lstsq(A / size[:, None], want / size, rcond=1e-9)[0].reshape(-1, 6)
        return [(row[:3], row[3:] * s) for row, s in zip(x, scale)]


def _tension(link: Link, a: Member, force: np.ndarray) -> tuple[float, np.ndarray]:
    """What a push on b means for a screw: the pull along it, and what is left sideways."""
    way = a.R @ link.along
    pull = -float(force @ way)
    return pull, force + pull * way


class Damage:
    """The members of the scene and what holds them, as hits wear them down."""

    def __init__(self, members: list[Member], links: list[Link], grip, seed=1):
        self.members = {m.id: m for m in members}
        self.links, self.grip = links, grip
        self.luck = np.random.default_rng(seed)
        self.number = itertools.count(1)
        self.nearest: dict[str, tuple[float, float]] = {}       # part to the most of its strength it has used, and when
        self.fastest: dict[tuple, float] = {}
        self.moment()

    def moment(self):
        """A new moment: nothing has been taken out of the next hit yet, and no screw has slipped in it."""
        self.spent, self.shaken = 0.0, set()        # spent: N·mm

    def heirs(self, part: str) -> list[Member]:
        return sorted((m for m in self.members.values() if m.of == part), key=lambda m: -m.volume)

    def groups(self) -> list[list[Member]]:
        root = {k: k for k in self.members}

        def find(k):
            while root[k] != k:
                k = root[k]
            return k

        for link in self.links:
            root[find(link.b)] = find(link.a)
        out: dict[str, list[Member]] = {}
        for k, m in self.members.items():
            out.setdefault(find(k), []).append(m)
        return [sorted(g, key=lambda m: -m.mass) for g in out.values()]

    # ---- one hit

    def hit(self, sides: list[tuple[list[Member], bool, list[Hit]]], floor: Matter | None, speed: float, t: float, yields: float = 0.0) -> tuple[list[Event], float, float]:
        """sides: each body in it. floor: what the other side is made of when it isn't one of ours, and yields: 1 / its mass in kg if it can be pushed away. Returns what happened, whether the parts have to be put together anew, and the peak force."""
        out, top = [], 0.0
        for _ in range(4):
            events, again, force = self._once(sides, floor, speed, t, yields)
            out, top = out + events, max(top, force)
            if again or not any(e.what == "chips" for e in events):     # a chip leaves the rest of the hit to what is behind it
                break
        return out, again, top

    def _once(self, sides, floor, speed, t, yields=0.0) -> tuple[list[Event], bool, float]:
        softest = min([self.members[h.member].matter.yields for _, _, hits in sides for h in hits] + ([floor.yields] if floor else []))
        shares = [h.share for h in sides[0][2]]
        force, radius, loads = 0.0, 1.0, []
        for turn in range(2):
            loads = [Loads(g, self.links, hits, fixed, radius) for g, fixed, hits in sides]
            give = sum(x.give for x in loads) + yields
            if give <= 0:
                return [], False, 0.0
            soft = sum(x.bent for x in loads)       # mm/N
            left = math.sqrt(max(speed ** 2 - 2 * self.spent / 1000 * give, 0))
            if not left:
                return [], False, 0.0
            stiff = [m for m in ([floor] if floor else [])] + [self.members[h.member].matter for _, _, hits in sides for h in hits[:1]]
            for _ in range(6):
                spots = [max(math.sqrt(force * s / (3 * math.pi * softest)), .3) for s in shares]
                local = sum(s * s * (1 - x.nu ** 2) / (2 * x.modulus * r) for x in stiff for s, r in zip(shares, spots))
                force = left * math.sqrt(1 / give / ((soft + local) / 1000))
            if turn == 0 and max(spots) > 1.5:
                radius = min(max(spots), 12.0)
            else:
                break
        spent = .5 * force ** 2 * (soft + local)       # N·mm
        return *self._judge(loads, force, spent, t), force

    def _judge(self, loads: list[Loads], force: float, energy: float, t: float) -> tuple[list[Event], bool]:
        out, again = self._slip(loads, force)
        if again:
            return out, True
        worst, bends = (1.0, None), []
        for x in loads:
            for k, u in x.moved.items():
                m = x.members[k]
                s = m.stress().stress(u) * force
                pull = hardest(s)
                spot = pull.argmax(1)
                whole = np.arange(len(spot))
                hard = pull[whole, spot] / m.tops()
                if m.split is not None:
                    hard = np.where(m.split, 0, hard)
                mises = von_mises(s).max(1)
                over = mises / m.matter.yields
                # A crack that has started runs on through what was pressed together before, as the load shifts ahead of it.
                run = np.maximum(hard, .7 * mises / m.tops())
                if k in x.pressed:
                    # Right under the hit the material is crushed from all sides, which dents it but doesn't pull it apart.
                    hard, over = (np.where(x.pressed[k], 0, a) for a in (hard, over))
                i = int(hard.argmax())
                if hard[i] > self.nearest.get(m.of, (0, 0))[0]:
                    self.nearest[m.of] = (float(hard[i]), t)
                if hard[i] > worst[0] and len(m.grid().cells) >= SMALLEST and not m.matter.soft:
                    worst = (float(hard[i]), lambda m=m, i=i, hard=hard, run=run, way=s[i, spot[i]]: self._crack(m, i, principal(way)[1], hard, energy, run))
                if over.max() > 1:
                    bends.append((m, over, pull.max(1) > .5 * m.matter.yields, s))
            for link, (f, _) in zip(x.links, x.passed):
                ratio, act = self._link(link, x.members, f * force)
                if ratio > worst[0]:
                    worst = (ratio, act)
        if worst[1] is not None:
            got, again = worst[1]()
            for e in got:
                e.ratio, e.force = worst[0], force
            if got:
                return out + got, again
        for m, over, pulled, s in bends:
            if m.worn is None:
                m.worn = np.zeros(len(over))
            more = np.where(over > 1, (over ** 2 - 1) * m.matter.yields / (2 * m.matter.modulus), 0)
            if m.split is not None:
                more[m.split] = 0
            m.worn = m.worn + np.minimum(more, m.matter.stretch)
            whole = self._set(m, s, over > 1)
            if more.max() > .002:
                i = int(more.argmax())
                out.append(Event("bends" if pulled[i] and whole else "dents", m.id, float(over.max()), force, {"stretch": float(min(more[i], m.matter.stretch)), "at": self._spot(m, i)}))
        return out, False

    @staticmethod
    def _set(m: Member, s: np.ndarray, where: np.ndarray) -> bool:
        """Bend it for good: what gave stays longer or shorter, and the rest has to follow. False if only a spot gave."""
        from scipy.spatial import cKDTree
        mises = von_mises(s)
        more = np.where(mises > m.matter.yields, ((mises / m.matter.yields) ** 2 - 1) * m.matter.yields / (2 * m.matter.modulus), 0) * where[:, None]
        if m.split is not None:
            more[m.split] = 0
        away = s - np.trace(s, axis1=-2, axis2=-1)[..., None, None] / 3 * np.eye(3)
        bent = m.stress().settle(1.5 * away * (np.minimum(more, m.matter.stretch) / np.maximum(mises, 1e-9))[..., None, None])
        # A corner that is crushed moves on its own. In a bend everything around it moves along.
        nodes = m.grid().nodes
        around = np.median(bent[cKDTree(nodes).query(nodes, min(27, len(nodes)))[1]], 1)
        far, most = np.linalg.norm(bent, axis=1).max(), np.linalg.norm(around, axis=1).max()
        alone = np.linalg.norm(bent - around, axis=1) > .25 * most
        bent[alone] = around[alone]
        m.bent = bent if m.bent is None else m.bent + bent
        return most > .25 * far

    # ---- screws and joints

    def _link(self, link: Link, members, force: np.ndarray):
        if link.screw is None:
            if link.holds is None:
                return 0.0, None
            return float(np.linalg.norm(force)) / link.holds, lambda: self._gone(link, "comes off")
        pull, side = _tension(link, members[link.a], force)
        # Until the pull beats the clamping, the parts pressed together carry most of it and the screw hardly feels it.
        pull = pull if pull > link.clamp else 0.0
        side = max(float(np.linalg.norm(side)) - self.grip(members[link.a], members[link.b]) * link.clamp, 0.0)
        return math.hypot(max(pull, 0) / link.proof, side / link.shear), lambda: self._gone(link, "strips out" if link.strips and pull / link.proof > side / link.shear else "snaps")

    def _gone(self, link: Link, what: str):
        self.links.remove(link)
        return [Event(what, link.id, 0)], True

    def _slip(self, loads: list[Loads], force: float) -> tuple[list[Event], bool]:
        out, again, pairs = [], False, {}
        for x in loads:
            for link, (f, _) in zip(x.links, x.passed):
                if link.screw is not None:
                    pull, side = _tension(link, x.members[link.a], f * force)
                    pairs.setdefault((link.a, link.b), []).append((link, pull, side, x.members))
        for (a, b), rows in pairs.items():
            members = rows[0][3]
            grip = self.grip(members[a], members[b])
            for link, pull, _, _ in rows:
                if pull > link.clamp and link.id not in self.shaken:
                    link.clamp *= LOOSENS
                    self.shaken.add(link.id)
                    out.append(Event("loosens", link.id, pull / link.proof, force))
            side = sum(r[2] for r in rows)
            if np.linalg.norm(side) <= grip * sum(max(r[0].clamp - r[1], 0) for r in rows):
                continue
            left = min(r[0].room - r[0].slipped for r in rows)
            fresh = [r[0] for r in rows if r[0].id not in self.shaken]
            for link in fresh:
                link.clamp *= LOOSENS
                self.shaken.add(link.id)
            if left > 1e-6 and (far := self._shift(a, b, side / np.linalg.norm(side), left)):
                again = True
                for link, *_ in rows:
                    link.slipped += far
                a, b = sorted((a, b), key=lambda k: -members[k].mass)
                out.append(Event("slips", b, 0, force, {"on": a, "by": far, "screws": [r[0].id for r in rows]}))
            else:
                out += [Event("loosens", link.id, 0, force) for link in fresh]
        return out, again

    def _shift(self, a: str, b: str, way: np.ndarray, far: float) -> float:
        """Move b and all that hangs on it along a, unless something else also holds the two together."""
        reach, new = {b}, [b]
        while new:
            k = new.pop()
            for link in self.links:
                if k in (link.a, link.b) and {link.a, link.b} != {a, b}:
                    other = link.b if k == link.a else link.a
                    if other not in reach:
                        reach.add(other)
                        new.append(other)
        if a in reach:
            return 0.0
        if any(self.members[k].held for k in reach) or sum(self.members[k].mass for k in reach) > sum(m.mass for m in self.members.values()) / 2:
            reach, way = set(self._joined(a, b)), -way
        for k in reach:
            self.members[k].p = self.members[k].p + way * far
        return far

    def _joined(self, start: str, but: str) -> list[str]:
        reach, new = {start}, [start]
        while new:
            k = new.pop()
            for link in self.links:
                if k in (link.a, link.b):
                    other = link.b if k == link.a else link.a
                    if other not in reach and other != but:
                        reach.add(other)
                        new.append(other)
        return list(reach)

    # ---- cracks

    def _crack(self, m: Member, start: int, way: np.ndarray, hard: np.ndarray, energy: float, run: np.ndarray | None = None) -> tuple[list[Event], bool]:
        """Follow the cheapest path through the strained material. If the hit has the energy for all of it the part comes in two; if not the crack stops partway."""
        grid = m.grid()
        a, b, area = _borders(grid)
        if m.split is None:
            m.split = np.zeros(len(grid.cells), bool)
        open_ = m.split[a] | m.split[b]
        eager = np.maximum(hard if run is None else run, 0)
        strain = np.sqrt(eager[a] * eager[b]) / hard[start]
        price = np.where(open_, 1e-3, area / (.05 + strain ** 2))
        m.split[first := start] = True
        ends = _ends(grid, start, way)
        if ends is None:
            # At the very end of the part, such as where it is glued on, there is nothing on one side to pull. It gives a little further in.
            along = np.abs((grid.middle - grid.middle[start]) @ way)
            inner = np.flatnonzero((hard > .4 * hard[start]) & (along > .3 * float(np.median(grid.size[start]))))
            inner = inner[np.argsort(-hard[inner])][:60]
            start, ends = next(((int(i), e) for i in inner if (e := _ends(grid, i, way)) is not None), (start, None))
        side = None if ends is None else _cut(grid, a, b, price, *ends)
        if side is None:
            return [Event("chips", m.id, 0, more={"volume": float(grid.volume[start]), "at": self._spot(m, start)})], False
        path = np.flatnonzero(side[a] != side[b])
        cost = np.where(open_[path], 0, area[path]) * m.matter.tears
        if grid.volume[side].sum() > grid.volume[~side].sum():
            side = ~side
        if cost.sum() <= energy and grid.volume[side].sum() < .003 * grid.volume.sum():
            m.split |= side
            self.spent += float(cost.sum())
            return [Event("chips", m.id, 0, more={"volume": float(grid.volume[side].sum()), "at": self._spot(m, start)})], False
        if cost.sum() <= energy:
            m.split[first] = False
            pieces = self._split(m, side)
            if len(pieces) > 1:
                self.spent += float(cost.sum())
                return [Event("breaks", m.id, 0, more={"pieces": [p.id for p in pieces], "area": float(cost.sum() / m.matter.tears), "at": self._spot(m, start)})], True
        order = path[np.argsort(-strain[path])]
        done = order[np.cumsum(np.where(open_[order], 0, area[order]) * m.matter.tears) <= energy]
        before = m.split.sum() - 1
        m.split[np.where(side[a[done]], a[done], b[done])] = True
        m.split[start] = True
        torn = float(area[done].sum())
        self.spent += torn * m.matter.tears
        return [Event("cracks", m.id, 0, more={"area": max(torn, float(grid.size[start].prod() ** (2 / 3))), "of": float(area[path].sum()), "new": int(m.split.sum() - before), "at": self._spot(m, start)})], False

    @staticmethod
    def _spot(m: Member, i: int) -> list[float]:
        return [round(float(x), 2) for x in m.grid().middle[i]]

    def _split(self, m: Member, side: np.ndarray) -> list[Member]:
        import manifold3d as m3
        half = _wavy(m.grid(), side, self.luck)
        parts = [p for h in (m.shape ^ half, m.shape - half) for p in h.decompose()]
        whole = m.shape.volume()
        parts = [p for p in parts if p.volume() > 1e-3 * whole]
        if len(parts) < 2:
            return []
        out = []
        for p in parts:
            mesh = p.to_mesh()
            from .motion import mass_properties
            volume, centre, inertia = mass_properties(mesh.vert_properties[:, :3].astype(float) / 1000, mesh.tri_verts)
            box = np.array(p.bounding_box()).reshape(2, 3)
            hulls = []
            for h in m.hulls:
                if (h.max(0) * 1000 < box[0]).any() or (h.min(0) * 1000 > box[1]).any():
                    continue
                old = m3.Manifold.hull_points(h * 1000)
                shared = old ^ p
                if shared.volume() > .999 * old.volume():
                    hulls.append(h)
                elif shared.volume() > 1e-4 * whole:
                    hulls += [_corners(q) for q in _convex(shared)]
            hulls = hulls or [_corners(q) for q in _convex(p)]
            out.append(replace(m, id=f"{m.of}~{next(self.number)}", shape=p, volume=volume, centre=centre, inertia=inertia, points=_corners(p), hulls=hulls,
                               share=m.share * p.volume() / whole, kept={}, worn=None, split=None, bent=None))
        del self.members[m.id]
        for n in out:
            self._carry_over(m, n)
            self.members[n.id] = n
        self._hand_on(m, out)
        return out

    @staticmethod
    def _carry_over(old: Member, new: Member):
        """The wear, the cracks and the bend of the whole, brick by brick."""
        from scipy.spatial import cKDTree
        if old.bent is not None:
            new.bent = old.bent[cKDTree(old.grid().nodes).query(new.grid().nodes)[1]]
        if old.worn is None and not old.split.any() or new.share < .02:
            return
        _, near = cKDTree(old.grid().middle).query(new.grid().middle)
        new.worn = None if old.worn is None else old.worn[near]
        new.split = old.split[near].copy() if old.split.any() else None
        if new.split is not None and new.split.mean() > .5:
            new.split = None

    def _hand_on(self, old: Member, pieces: list[Member]):
        """Give each link of a broken part to the pieces it touches."""
        out = []
        for link in self.links:
            if old.id not in (link.a, link.b):
                out.append(link)
                continue
            other = self.members[link.b if old.id == link.a else link.a]
            spots = old.grid().nodes[_nodes(old, link, other)]
            near = np.array([_away(p, spots) for p in pieces])
            count = np.bincount(near.argmin(0), minlength=len(pieces))
            takes = [int(count.argmax())] if link.screw is not None else [i for i, n in enumerate(count) if n >= .12 * len(spots)]
            for i in takes:
                spots_left = {k: v for k, v in link.spots.items() if k == other.id and len(takes) == 1}
                out.append(replace(link, **{"a" if link.a == old.id else "b": pieces[i].id}, spots=spots_left))
        self.links = out


def _convex(shape, spare=.03, most=16) -> list:
    """Cut into pieces that their hulls fit closely, or a wall with a hole broken in it would still push on what fell out of the hole."""
    extra = lambda p: p.hull().volume() - p.volume()
    todo, done, enough = [(extra(p), p) for p in shape.decompose()], [], spare * shape.volume()
    while todo and len(todo) + len(done) < most and sum(e for e, _ in todo) > enough:
        todo.sort(key=lambda t: t[0])
        much, worst = todo.pop()
        box, best, corners = np.array(worst.bounding_box()).reshape(2, 3), None, worst.to_mesh().vert_properties[:, :3]
        wide = box[1] - box[0]
        for i in np.argsort(-wide)[:2]:
            inner = np.unique(corners[:, i].round(2))
            inner = inner[(inner > box[0, i] + .02 * wide[i]) & (inner < box[1, i] - .02 * wide[i])]
            for at in np.unique(np.quantile(inner, (.25, .5, .75), method="nearest")) if len(inner) else [box[:, i].mean()]:
                halves = [(extra(q), q) for h in worst.split_by_plane(tuple(np.eye(3)[i]), float(at)) for q in h.decompose() if q.volume() > 1e-3 * worst.volume()]
                if best is None or sum(e for e, _ in halves) < sum(e for e, _ in best):
                    best = halves
        # The first cut through a window makes nothing better yet, but the ones after it do.
        if best and len(best) > 1:
            todo += best
        else:
            done.append((much, worst))
    solid = [p for _, p in todo + done if p.hull().volume() > 1e-3 * shape.volume()]
    return solid or [shape]


def _corners(shape) -> np.ndarray:
    h = shape.hull()
    if h.num_vert() > 120:
        fewer = h.simplify(.15)
        h = h if fewer.is_empty() else fewer
    return h.to_mesh().vert_properties[:, :3].astype(float) / 1000


def _away(piece: Member, spots: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree
    return cKDTree(piece.grid().nodes).query(spots)[0]


def _borders(grid: Grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair of bricks that share a face, and the area of material across it."""
    shape = [len(n) - 1 for n in grid.lines]
    index = np.full(shape, -1)
    index[tuple(grid.cells.T)] = np.arange(len(grid.cells))
    out = []
    for i in range(3):
        a = np.moveaxis(index, i, 0)
        a, b = a[:-1].ravel(), a[1:].ravel()
        ok = (a >= 0) & (b >= 0)
        a, b = a[ok], b[ok]
        j, k = (i + 1) % 3, (i + 2) % 3
        out.append((a, b, grid.size[a, j] * grid.size[a, k] * np.minimum(grid.full[a], grid.full[b])))
    return tuple(np.concatenate(x) for x in zip(*out))


def _ends(grid: Grid, start: int, way: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The bricks on either side of a crack that opens at `start` along `way`."""
    r = grid.middle - grid.middle[start]
    far, along = np.linalg.norm(r, axis=1), r @ way
    step = float(np.median(grid.size[start]))
    reach = max(4 * step, .16 * float(np.ptp(grid.middle, 0).max()))
    near = (far < reach) & (far > step * .5) & (np.abs(along) > .5 * far)
    plus, minus = np.flatnonzero(near & (along > 0)), np.flatnonzero(near & (along < 0))
    return (plus, minus) if len(plus) and len(minus) else None


def _cut(grid: Grid, a, b, price, plus: np.ndarray, minus: np.ndarray) -> np.ndarray | None:
    """Which bricks end up on one side of the cheapest crack that parts these bricks from those."""
    from scipy import sparse
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow
    n = len(grid.cells)
    big = 2 ** 30
    cap = np.clip(price / price.max() * 2e6, 1, 2e6).astype(np.int32)
    rows = np.concatenate([a, b, np.full(len(plus), n), minus])
    cols = np.concatenate([b, a, plus, np.full(len(minus), n + 1)])
    graph = sparse.csr_matrix((np.concatenate([cap, cap, np.full(len(plus) + len(minus), big // 512, np.int32)]), (rows, cols)), (n + 2, n + 2), dtype=np.int32)
    flow = maximum_flow(graph, n, n + 1).flow
    left = graph - flow
    left.data[left.data < 0] = 0
    left.eliminate_zeros()
    side = np.zeros(n + 2, bool)
    side[breadth_first_order(left, n, return_predecessors=False)] = True
    side = side[:n]
    return side if side.any() and not side.all() else None


def _wavy(grid: Grid, side: np.ndarray, luck):
    """The space on one side of a crack, with the roughness a real one has."""
    import manifold3d as m3
    from scipy.ndimage import gaussian_filter, zoom
    from scipy.spatial import cKDTree
    low, high = grid.middle.min(0) - grid.size.max(0), grid.middle.max(0) + grid.size.max(0)
    step = float(max((high - low).max() / 44, np.median(grid.size) * .6))
    count = np.ceil((high - low) / step).astype(int) + 1
    axes = [low[i] + step * np.arange(count[i]) for i in range(3)]
    where = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    _, near = cKDTree(grid.middle).query(where.reshape(-1, 3))
    f = gaussian_filter(np.where(side[near], 1.0, -1.0).reshape(count), 1.0)
    rough = luck.normal(size=np.maximum(count // 2, 1) + 1)
    rough = zoom(rough, np.array(count) / rough.shape, order=1)
    f = f + .25 * rough[:count[0], :count[1], :count[2]]
    # Further from the crack than this the sides are certain, and roughness must not open holes there.
    sure = gaussian_filter(np.where(side[near], 1.0, -1.0).reshape(count), 1.6)
    f = np.where(np.abs(sure) > .8, np.sign(sure), f)
    values, (nx, ny, nz), (x0, y0, z0) = f.ravel().tolist(), count.tolist(), low.tolist()

    def at(x, y, z):
        x, y, z = min(max((x - x0) / step, 0), nx - 1.001), min(max((y - y0) / step, 0), ny - 1.001), min(max((z - z0) / step, 0), nz - 1.001)
        i, j, k = int(x), int(y), int(z)
        x, y, z = x - i, y - j, z - k
        n = (i * ny + j) * nz + k
        m = n + ny * nz
        a = (values[n] * (1 - z) + values[n + 1] * z) * (1 - y) + (values[n + nz] * (1 - z) + values[n + nz + 1] * z) * y
        b = (values[m] * (1 - z) + values[m + 1] * z) * (1 - y) + (values[m + nz] * (1 - z) + values[m + nz + 1] * z) * y
        return a * (1 - x) + b * x

    return m3.Manifold.level_set(at, [*low.tolist(), *high.tolist()], step * 1.4)
