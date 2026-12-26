"""Ways for wires through the assembly: clear of the solids, short, and with bends that a wire can take. Millimetres."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np

from .mech.model import Model, _mat, triangles

CELLS = 6_000_000       # the most cells of a search grid; a bigger space is searched more coarsely
BACK = 2.9              # a corner turning more than this, in radians, goes straight back and can't be rounded
_tris: dict[int, tuple] = {}


def part_triangles(built) -> np.ndarray:
    got = _tris.get(id(built))
    if got is None or got[0] is not built:
        if len(_tris) > 400:
            _tris.clear()
        v, f = triangles(built.solid, .05, .3)
        got = _tris[id(built)] = built, v[f].reshape(-1, 3, 3)
    return got[1]


# ---- distances

def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _seg_seg(p, q, a, b):
    """The least distance between segments pq and ab, pair by pair."""
    d1, d2, r = q - p, b - a, p - a
    e, f, c, h, g = _dot(d2, d2), _dot(d2, r), _dot(d1, r), _dot(d1, d2), _dot(d1, d1)
    gs, es = np.where(g > 1e-12, g, 1.0), np.where(e > 1e-12, e, 1.0)
    den = g * e - h * h
    s = np.where(den > 1e-9 * gs * es, np.clip((h * f - c * e) / np.where(den > 1e-12, den, 1.0), 0, 1), 0.0)
    t = np.where(e > 1e-12, (h * s + f) / es, 0.0)
    tc = np.clip(t, 0, 1)
    s = np.where(g > 1e-12, np.clip((h * tc - c) / gs, 0, 1), 0.0)
    return np.linalg.norm(p + d1 * s[..., None] - a - d2 * tc[..., None], axis=-1)


def seg_tri(p, q, T):
    """The least distance between segment pq and triangle T, pair by pair. 0 if they cross."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    d = np.minimum(np.minimum(_seg_seg(p, q, a, b), _seg_seg(p, q, b, c)), _seg_seg(p, q, c, a))
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    size = _dot(n, n)
    flat = size > 1e-18
    nn = np.where(flat, size, 1.0)

    def inside(x):
        w = x - a
        u, v = _dot(np.cross(w, ac), n) / nn, _dot(np.cross(ab, w), n) / nn
        return flat & (u >= 0) & (v >= 0) & (u + v <= 1)
    hp, hq = _dot(p - a, n) / np.sqrt(nn), _dot(q - a, n) / np.sqrt(nn)
    for x, h in ((p, hp), (q, hq)):
        d = np.where(inside(x), np.minimum(d, abs(h)), d)
    k = np.where(abs(hp - hq) > 1e-12, hp / np.where(abs(hp - hq) > 1e-12, hp - hq, 1.0), 0.0)
    return np.where((hp * hq < 0) & inside(p + (q - p) * k[:, None]), 0.0, d)


@dataclass
class Near:
    """The triangles in some region, and the component of each."""
    tri: np.ndarray
    owner: np.ndarray

    def __post_init__(self):
        self.lo, self.hi = (self.tri.min(1), self.tri.max(1)) if len(self.tri) else (np.zeros((0, 3)),) * 2

    def pairs(self, A, B, reach):
        """(segment, triangle, distance) wherever they are closer than reach, which can differ by segment."""
        reach = np.broadcast_to(np.asarray(reach, float), (len(A),))
        lo, hi = np.minimum(A, B) - reach[:, None], np.maximum(A, B) + reach[:, None]
        out = []
        for k in range(0, len(A), step := max(1, 4_000_000 // max(len(self.tri), 1))):
            on = np.ones((len(A[k:k + step]), len(self.tri)), bool)
            for ax in range(3):
                on &= (lo[k:k + step, ax, None] < self.hi[None, :, ax]) & (hi[k:k + step, ax, None] > self.lo[None, :, ax])
            s, t = np.nonzero(on)
            for m in range(0, len(s), 300_000):
                i, j = s[m:m + 300_000] + k, t[m:m + 300_000]
                d = seg_tri(A[i], B[i], self.tri[j])
                hit = d < reach[i]
                out.append((i[hit], j[hit], d[hit]))
        return tuple(np.concatenate(x) for x in zip(*out)) if out else (np.zeros(0, int), np.zeros(0, int), np.zeros(0))

    def room(self, A, B, reach, skip=None):
        """How far each segment is from the nearest solid, up to reach. skip: for each segment, the component it may touch, or -1."""
        i, j, d = self.pairs(A, B, reach)
        if skip is not None and len(i):
            keep = self.owner[j] != np.asarray(skip)[i]
            i, d = i[keep], d[keep]
        out = np.broadcast_to(np.asarray(reach, float), (len(A),)).copy()
        np.minimum.at(out, i, d)
        return out

    def within(self, pts, reach) -> "Near":
        """Only the triangles this close to a line of points."""
        _, j, _ = self.pairs(pts[:-1], pts[1:], reach)
        j = np.unique(j)
        return Near(self.tri[j], self.owner[j])


class Space:
    """Every solid of the assembly where it stands, or in another pose of its joints."""

    def __init__(self, model: Model, where: dict | None = None):
        self.model, self.where = model, where
        self.ids = [c.id for c in model.components.values() if c.placed]
        self.index = {k: i for i, k in enumerate(self.ids)}
        self._world, self._mats, self._grids, self._holes = {}, {}, {}, {}
        ends = []
        for k in self.ids:
            t = part_triangles(model.components[k].built)
            ends.append((t.min((0, 1)), t.max((0, 1))) if len(t) else (np.zeros(3), np.zeros(3)))
        box = np.array(ends).reshape(-1, 2, 3)
        M = np.array([self.mat(k) for k in self.ids]).reshape(-1, 3, 4)
        mid, half = box.mean(1), (box[:, 1] - box[:, 0]) / 2
        at = np.einsum("nij,nj->ni", M[:, :, :3], mid) + M[:, :, 3]
        out = np.einsum("nij,nj->ni", abs(M[:, :, :3]), half)
        self.lo, self.hi = at - out, at + out

    def mat(self, cid) -> np.ndarray:
        if cid not in self._mats:
            self._mats[cid] = _mat(self.where[cid] if self.where else self.model.components[cid].loc)
        return self._mats[cid]

    def out_of(self, cid, p, turn=False) -> np.ndarray:
        """A point, or with turn a direction, of a component in the assembly's own axes."""
        M = self.mat(cid)
        return M[:, :3] @ np.asarray(p, float) + (0 if turn else M[:, 3])

    def into(self, cid, p, turn=False) -> np.ndarray:
        M = self.mat(cid)
        return M[:, :3].T @ (np.asarray(p, float) - (0 if turn else M[:, 3]))

    def world(self, i) -> np.ndarray:
        if i not in self._world:
            M = self.mat(self.ids[i])
            self._world[i] = part_triangles(self.model.components[self.ids[i]].built) @ M[:, :3].T + M[:, 3]
        return self._world[i]

    def near(self, lo, hi) -> Near:
        some = np.flatnonzero((self.lo < hi).all(1) & (self.hi > lo).all(1))
        T, own = [np.zeros((0, 3, 3))], [np.zeros(0, int)]
        for i in some:
            t = self.world(i)
            t = t[(t.min(1) < hi).all(1) & (t.max(1) > lo).all(1)]
            T.append(t)
            own.append(np.full(len(t), i))
        return Near(np.concatenate(T), np.concatenate(own))

    def along(self, pts, reach) -> Near:
        pts = np.asarray(pts, float).reshape(-1, 3)
        return self.near(pts.min(0) - reach, pts.max(0) + reach)

    def inside(self, P) -> np.ndarray:
        """Whether points are in the material of a part, however far from its surface: a line from there goes out through it an odd number of times."""
        P = np.asarray(P, float).reshape(-1, 3)
        way, out = np.array([.5377, .2991, .7883]), np.zeros(len(P), bool)
        for i in np.flatnonzero(((self.lo <= P[:, None]) & (self.hi >= P[:, None])).all(2).any(0)):
            t = self.world(i)
            some = np.flatnonzero(((self.lo[i] <= P) & (self.hi[i] >= P)).all(1))
            e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            h = np.cross(way, e2)
            det = _dot(e1, h)
            ok = abs(det) > 1e-14
            inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
            for k in some:
                w = P[k] - t[:, 0]
                u, q = _dot(w, h) * inv, np.cross(w, e1)
                v = q @ way * inv
                out[k] |= bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (_dot(e2, q) * inv > 0)).sum() % 2)
        return out

    def closest(self, p, among=None) -> str | None:
        """The component nearest to a point."""
        p = np.asarray(p, float)
        gap = np.linalg.norm(np.maximum(np.maximum(self.lo - p, p - self.hi), 0), axis=1)
        best, who = 1e9, None
        for i in np.argsort(gap):
            if gap[i] >= best:
                break
            if among is not None and self.ids[i] not in among:
                continue
            t = self.world(i)
            d = seg_tri(np.tile(p, (len(t), 1)), np.tile(p, (len(t), 1)), t).min() if len(t) else 1e9
            if d < best:
                best, who = d, self.ids[i]
        return who


# ---- the shape of a wire

def rounded(V, radius):
    """A line of points with its corners rounded as far as there is room, up to this radius (one for all, or one for each point).
    Returns the points along it, the leg each piece belongs to, its length, and the radius and turn at every corner."""
    V = np.asarray(V, float)
    n = len(V)
    R = np.broadcast_to(np.asarray(radius, float), (n,))
    leg = np.diff(V, axis=0)
    L = np.linalg.norm(leg, axis=1)
    keep = [0]
    for i in range(1, n):       # a point on top of the one before it is no corner
        if np.linalg.norm(V[i] - V[keep[-1]]) > 1e-6:
            keep.append(i)
    turn, tan, u = np.zeros(n), np.zeros(n), {}
    for a, b in zip(keep, keep[1:]):
        d = V[b] - V[a]
        u[a] = d / np.linalg.norm(d)
    for a, b in zip(keep, keep[1:-1]):
        turn[b] = math.atan2(np.linalg.norm(np.cross(u[a], u[b])), float(u[a] @ u[b]))
        tan[b] = R[b] * math.tan(turn[b] / 2) if turn[b] < BACK else 0
    fit = tan.copy()
    for a, b in zip(keep, keep[1:]):
        room, want = np.linalg.norm(V[b] - V[a]), tan[a] + tan[b]
        if want > room:
            fit[a], fit[b] = min(fit[a], tan[a] * room / want), min(fit[b], tan[b] * room / want)
    rad = np.array([(fit[i] / math.tan(turn[i] / 2) if turn[i] < BACK else 0) if turn[i] > 1e-6 else math.inf for i in range(n)])
    pts, legs, length, after = [V[keep[0]]], [], 0.0, dict(zip(keep, keep[1:]))
    for a, b in zip(keep, keep[1:]):
        length += float(np.linalg.norm(V[b] - V[a]))
        if fit[b] <= 1e-9 or turn[b] < 1e-4:
            pts.append(V[b])
            legs.append(b - 1)
            continue
        p, q = V[b] - u[a] * fit[b], V[b] + u[b] * fit[b]
        length += rad[b] * turn[b] - 2 * fit[b]
        side = u[b] - u[a] * float(u[a] @ u[b])
        side /= np.linalg.norm(side)
        m = max(2, math.ceil(turn[b] / math.radians(12)))
        pts.append(p)
        legs.append(b - 1)
        for k in range(1, m + 1):
            t = turn[b] * k / m
            pts.append(p + rad[b] * (u[a] * math.sin(t) + side * (1 - math.cos(t))) if k < m else q)
            legs.append(b - 1 if 2 * k <= m else after[b] - 1)
    return np.array(pts), np.array(legs, int), length, rad, turn


# ---- leaving a pin, and passing through a hole

def leave(space: Space, p, out, need, limit=30.0) -> float | None:
    """How far a wire goes straight on from a point before there is room round it. None if it never gets out."""
    p, out = np.asarray(p, float), np.asarray(out, float)
    s = np.arange(0, limit + .01, .1)
    P = p + s[:, None] * out
    clear = np.flatnonzero(space.along(P, need).room(P, P, need) >= need - 1e-6)
    clear = clear[~space.inside(P[clear])] if len(clear) else clear
    return float(s[clear[0]]) if len(clear) else None


def way_out(space: Space, p, need, toward) -> tuple[np.ndarray, float] | None:
    """The direction in which a point is soonest clear of the solids, and how far that is."""
    best = None
    aim = np.asarray(toward, float) - p
    aim /= np.linalg.norm(aim) + 1e-9
    for d in product((-1, 0, 1), repeat=3):
        if any(d):
            u = np.array(d, float) / math.sqrt(sum(x * x for x in d))
            s = leave(space, p, u, need)
            if s is not None and (best is None or s - .2 * float(u @ aim) < best[0]):
                best = s - .2 * float(u @ aim), u, s
    return best and (best[1], best[2])


def through_hole(space: Space, at, z, d, wire_r, need) -> tuple[np.ndarray, np.ndarray] | None:
    """Where a wire goes into a hole and comes out of it, along its axis. None if it is blind, blocked or too small. z points out of the hole."""
    key = (*np.round([*at, *z], 4), d, wire_r, need)
    if key not in space._holes:
        space._holes[key] = _through(space, np.asarray(at, float), np.asarray(z, float), d, wire_r, need)
    return space._holes[key]


def _through(space, at, z, d, wire_r, need):
    step, limit = .2, max(d / 2 * 1.02, d / 2 + .05, need)
    after = int(2 * need / step) + 1        # this many clear places in a row and the wire is out
    P = at - np.array([.1, .5, 1.0])[:, None] * z
    if space.along(P, wire_r).room(P, P, wire_r).min() < wire_r:     # something is in it
        return None
    s, room, start = np.zeros(0), np.zeros(0), d + 2 * need + 2
    while start > -200:
        more = start - step * np.arange(60)
        P = at + more[:, None] * z
        s, room, start = np.append(s, more), np.append(room, space.along(P, limit).room(P, P, limit)), more[-1] - step
        tight = np.flatnonzero(room < limit - 1e-9)
        ends = [k for k, nxt in zip(tight, np.append(tight[1:], len(s))) if nxt - k > after and s[k] <= .3]
        if ends:
            last = ends[0]
            first = last
            for k in tight[tight < last][::-1]:
                if first - k > after:
                    break
                first = k
            if first == 0 or last + 1 >= len(s) or room[first:last + 1].min() < wire_r:
                return None
            return at + s[first - 1] * z, at + s[last + 1] * z
    return None


# ---- searching a grid

STEPS = np.array([d for d in product((-2, -1, 0, 1, 2), repeat=3) if any(d) and sorted(map(abs, d)) in ([0, 0, 1], [0, 1, 1], [1, 1, 1], [0, 1, 2], [1, 1, 2])])


class Grid:
    """Which cells of a box a wire's middle can be in."""

    def __init__(self, space: Space, lo, hi, need, wire_r):
        from scipy.ndimage import distance_transform_edt
        from scipy.spatial import cKDTree
        size = np.maximum(hi - lo, 1.0)
        self.h = h = max(float(np.prod(size) / CELLS) ** (1 / 3), need / 2, .15)
        self.close, self.need = need, max(need, .87 * h)
        need = self.need
        self.shape = np.ceil(size / h).astype(int) + 5
        self.origin = lo - 2 * h
        step = .5 * h
        slack = .71 * step
        got = space.near(lo - need - 2 * h, hi + need + 2 * h)
        self.free = np.ones(self.shape, bool)
        pts = _speckle(got.tri, step, lo - need - 2 * h, hi + need + 2 * h)
        if len(pts):
            pad = math.ceil(need / h) + 1
            full = np.zeros(self.shape + 2 * pad, bool)
            cell = np.round((pts - self.origin) / h).astype(int) + pad
            cell = cell[((cell >= 0) & (cell < full.shape)).all(1)]
            full[tuple(cell.T)] = True
            reach = math.hypot(need, slack)
            if full.any():
                far = distance_transform_edt(~full)[pad:-pad, pad:-pad, pad:-pad] * h
                unsure = np.argwhere(far <= reach + .87 * h)
                d, _ = cKDTree(pts).query(self.origin + unsure * h, distance_upper_bound=reach, workers=2)
                self.free[tuple(unsure.T)] = d > reach
        self.free[[0, 1, -2, -1]] = self.free[:, [0, 1, -2, -1]] = self.free[:, :, [0, 1, -2, -1]] = False
        self.lo, self.hi = lo, hi
        self.doors = self._doors(space, wire_r)

    def _doors(self, space, wire_r):
        """Holes that are too narrow for the grid to see: a cell at one end, a cell at the other, and the way between them."""
        out, seen = [], set()
        for i in np.flatnonzero((space.lo < self.hi).all(1) & (space.hi > self.lo).all(1)):
            c = space.model.components[space.ids[i]]
            for con in c.built.connectors.values():
                if con.kind != "hole" or not con.d or not 2 * wire_r + .1 <= con.d < 2 * self.need + 2.5 * self.h:
                    continue
                M = _mat(con.loc)
                at, z = space.out_of(c.id, M[:, 3]), space.out_of(c.id, M[:, 2], True)
                if (at < self.lo - 5).any() or (at > self.hi + 5).any():
                    continue
                ends = through_hole(space, at, z, con.d, wire_r, self.close)
                if ends is None:
                    continue
                key = tuple(sorted(tuple(np.round(e / .5).astype(int)) for e in ends))
                if key in seen:
                    continue
                seen.add(key)
                a, b = (self.around(space, e, u) for e, u in zip(ends, (z, -z)))
                if a is not None and b is not None:
                    out.append((a, b, ends))
        return out

    @cached_property
    def rooms(self) -> tuple[np.ndarray, np.ndarray]:
        """The number of the hollow that each cell is in, with hollows that a door joins taken together, and for each whether it goes on beyond this box."""
        from scipy.ndimage import label
        where, n = label(self.free, np.ones((3, 3, 3)))
        up = np.arange(n + 1)

        def find(a):
            while up[a] != a:
                a = up[a]
            return a
        for a, b, _ in self.doors:
            up[find(where.flat[a])] = find(where.flat[b])
        up = np.array([find(a) for a in range(n + 1)])
        beyond = np.zeros(n + 1, bool)
        for ax in range(3):
            for k in (2, -3):
                beyond[up[np.unique(np.take(where, k, ax))]] = True
        return up[where], beyond

    def around(self, space, p, way=None):
        """The free cell nearest to a point that a wire can go straight to."""
        for reach in (3, 7):
            c = np.round((p - self.origin) / self.h).astype(int)
            lo, hi = np.maximum(c - reach, 0), np.minimum(c + reach + 1, self.shape)
            if (lo >= hi).any():
                return None
            some = np.argwhere(self.free[tuple(slice(a, b) for a, b in zip(lo, hi))]) + lo
            if not len(some):
                continue
            q = self.origin + some * self.h
            d = np.linalg.norm(q - p, axis=1) - (0 if way is None else .5 * (q - p) @ way)
            for k in np.argsort(d)[:40:4 if len(d) > 40 else 1]:
                if space.along([p, q[k]], self.close).room(p[None], q[k][None], self.close * .8)[0] >= self.close * .8 - 1e-6:
                    return int(np.ravel_multi_index(tuple(some[k]), self.shape))
        return None

    def at(self, flat) -> np.ndarray:
        return self.origin + np.stack(np.unravel_index(flat, self.shape), -1) * self.h

    def search(self, a: int, b: int) -> list | None:
        """The shortest way over the grid, as points. All cells of about the same promise are worked on together, and one that turns out nearer is done again."""
        free, h = self.free.ravel(), self.h
        strides = np.array([self.shape[1] * self.shape[2], self.shape[2], 1])
        off, cost = STEPS @ strides, np.linalg.norm(STEPS, axis=1) * h
        mids = []
        for s in STEPS:
            if abs(s).max() < 2:
                mids.append(())
            else:
                one = np.where(abs(s) == 2, np.sign(s), 0)
                mids.append((int(one @ strides), int(np.sign(s) @ strides)))
        g, came = np.full(free.size, np.inf, np.float32), np.full(free.size, -1, np.int32)
        done = np.full(free.size, np.inf, np.float32)
        goal, doors = self.at(b), defaultdict(list)
        for p, q, ends in self.doors:
            way = float(np.linalg.norm(ends[0] - ends[1]))
            for x, y, ex, ey in ((p, q, *ends), (q, p, *ends[::-1])):
                doors[x].append((y, way + float(np.linalg.norm(self.at(x) - ex) + np.linalg.norm(self.at(y) - ey))))
        # A door is about as long as the straight line, so the straight line stays a fair promise of what is left.
        guess = lambda i: np.linalg.norm(self.at(i) - goal, axis=-1)
        g[a] = 0
        todo = {int(guess(np.array([a]))[0] / h): [np.array([a])]}
        while todo:
            k = min(todo)
            if g[b] <= k * h:
                break
            idx = np.unique(np.concatenate(todo.pop(k)))
            idx = idx[g[idx] < done[idx]]
            if not len(idx):
                continue
            done[idx] = g[idx]
            fresh = []
            for s in range(len(off)):
                n = idx + off[s]
                ok = free[n]
                for m in mids[s]:
                    ok = ok & free[idx + m]
                new = (g[idx] + cost[s]).astype(np.float32)
                ok = ok & (new < g[n] - 1e-4)
                n = n[ok]
                g[n], came[n] = new[ok], idx[ok]
                fresh.append(n)
            for i in idx[np.isin(idx, list(doors))] if doors else ():
                for y, way in doors[int(i)]:
                    if g[i] + way < g[y] - 1e-4:
                        g[y], came[y] = g[i] + way, i
                        fresh.append(np.array([y]))
            n = np.unique(np.concatenate(fresh))
            if len(n):
                f = ((g[n] + guess(n)) / h).astype(int)
                order = np.argsort(f)
                f, n = f[order], n[order]
                cuts = np.flatnonzero(np.diff(f)) + 1
                for part, key in zip(np.split(n, cuts), f[np.concatenate([[0], cuts]).astype(int)]):
                    todo.setdefault(max(int(key), k), []).append(part)
        if not np.isfinite(g[b]):
            return None
        way = [b]
        while way[-1] != a:
            way.append(int(came[way[-1]]))
        way, out = way[::-1], []
        pairs = {(p, q): e for p, q, e in self.doors} | {(q, p): e[::-1] for p, q, e in self.doors}
        for i, k in enumerate(way):
            out.append((self.at(k), False))
            if i + 1 < len(way) and (k, way[i + 1]) in pairs:
                e = pairs[k, way[i + 1]]
                out += [(e[0], True), (e[1], False)]
        return out


def _speckle(T, step, lo, hi) -> np.ndarray:
    """Points all over some triangles. Nowhere on them is further than .71 of a step from one."""
    if not len(T):
        return np.zeros((0, 3))
    side = np.linalg.norm(np.roll(T, -1, 1) - T, axis=2)
    first = side.argmax(1)
    r = np.arange(len(T))
    a, b, c = (T[r, (first + k) % 3] for k in range(3))
    long = side[r, first]
    tall = np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.maximum(long, 1e-12)
    n, m = np.maximum(np.ceil(long / step), 1).astype(int), np.maximum(np.ceil(tall / step), 1).astype(int)
    out = []
    order = np.lexsort((m, n))
    key = np.stack([n, m], 1)[order]
    for part in np.split(order, np.flatnonzero((np.diff(key, axis=0) != 0).any(1)) + 1):
        i, j = np.meshgrid(np.linspace(0, 1, n[part[0]] + 1), np.linspace(0, 1, m[part[0]] + 1), indexing="ij")
        i, j = i.ravel()[:, None], j.ravel()[:, None]
        for k in range(0, len(part), many := max(1, 2_000_000 // len(i))):
            s = part[k:k + many]
            p = ((a[s, None] * (1 - i) + b[s, None] * i) * (1 - j) + c[s, None] * j).reshape(-1, 3)
            out.append(p[((p > lo) & (p < hi)).all(1)])
    return np.concatenate(out)


class Blocked(ValueError):
    pass


def shortest(space: Space, a, b, need, wire_r, names=("the start", "the end")) -> list[tuple[np.ndarray, bool]]:
    """Points from a to b with clear lines between them, each with whether the line after it runs inside a hole."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (reach := np.linalg.norm(b - a)) < 1e-6 or space.along([a, b], need).room(a[None], b[None], need)[0] >= need - 1e-6:
        return [(a, False), (b, False)]
    all_lo, all_hi = np.minimum(space.lo.min(0), np.minimum(a, b)) - 3 * need - 2, np.maximum(space.hi.max(0), np.maximum(a, b)) + 3 * need + 2
    margin, found = max(12 * need, .4 * reach), None
    while True:
        lo, hi = np.maximum(np.minimum(a, b) - margin, all_lo), np.minimum(np.maximum(a, b) + margin, all_hi)
        whole = (lo <= all_lo).all() and (hi >= all_hi).all()
        grid = next((g for (n, w), gs in space._grids.items() if n == need and w == wire_r for g in gs if (g.lo <= lo).all() and (g.hi >= hi).all()), None)
        if grid is None:
            grid = Grid(space, lo, hi, need, wire_r)
            space._grids.setdefault((need, wire_r), []).append(grid)
        i, j = grid.around(space, a), grid.around(space, b)
        if i is not None and j is not None:
            room, beyond = grid.rooms
            x, y = room.flat[i], room.flat[j]
            found = grid.search(i, j) if x == y else None
            if x != y and (shut := [n for n, k in ((names[0], x), (names[1], y)) if not beyond[k]]):
                raise Blocked(f"{' and '.join(shut)} {'are' if len(shut) > 1 else 'is'} shut in: no opening round there lets {2 * grid.need:.2g} mm through (the wire with its clearance)")
        if whole:
            break
        if found:       # nothing outside this box can be shorter than a line that bounces off its nearest side
            length = sum(np.linalg.norm(q[0] - p[0]) for p, q in zip(found, found[1:]))
            side = np.concatenate([(a - lo) + (b - lo), (hi - a) + (hi - b)])
            across = np.array([reach ** 2 - (b - a)[k % 3] ** 2 for k in range(6)])
            if length <= math.sqrt(max((side ** 2 + across).min(), 0)):
                break
        margin *= 2.5
    if not found:
        raise Blocked(f"no way was found that keeps {need:.2g} mm round the middle of the wire" + (f"; gaps narrower than {2 * grid.need:.2g} mm can't be seen in a space this big, unless they are holes with a connector" if grid.need > need else ""))
    return _pulled(space, [(a, False), *found, (b, False)], need)


def _pulled(space, way, need):
    """Take out every point that a straight line can skip. Holes stay."""
    P, hole = np.array([p for p, _ in way]), [h for _, h in way]
    near, out, i = space.along(P, need), [way[0]], 0
    while i < len(P) - 1:
        last = next((k for k in range(i, len(P)) if hole[k]), len(P) - 1)
        if hole[i]:
            i += 1
            out.append(way[i])
            continue
        js = np.arange(i + 1, last + 1)
        ok = near.room(np.repeat(P[i][None], len(js), 0), P[js], need) >= need * .985
        i = int(js[ok][-1]) if ok.any() else i + 1
        out.append(way[i])
    return out


# ---- a whole wire

@dataclass
class Gate:
    """A place the wire has to pass: an end, a point or a hole. run: its fixed points. before and after: the direction out of it on either side, or None if any will do."""
    run: list
    cid: str
    before: np.ndarray | None = None
    after: np.ndarray | None = None
    end: bool = False
    name: str = ""

    def turned(self) -> "Gate":
        return Gate(self.run[::-1], self.cid, self.after, self.before, self.end, self.name)


def end_gate(space: Space, p, out, cid, wire_r, need, toward, name="") -> Gate | None:
    """An end of a wire: the pin, and the place straight out from it where there is room to turn. None if the pin is buried."""
    p = np.asarray(p, float)
    for room in (need, wire_r + .05):
        if out is None:
            got = way_out(space, p, room, toward)
        else:
            s = leave(space, p, out, room)
            got = None if s is None else (np.asarray(out, float), s)
        if got:
            return Gate([p, p + got[0] * got[1]] if got[1] > 1e-6 else [p], cid, None, None if out is None and got[1] <= 1e-6 else got[0], True, name)
    return None


@dataclass
class Line:
    """A wire's points on their way to becoming its path. kind: fix, free, or (start, direction) for one that slides along a line."""
    V: list
    kind: list
    need: list          # the room each leg must have round its middle
    skip: list          # the component each leg may touch, or -1
    cid: list           # the component each point goes with, or None
    miss: float = 0.0

    def copy(self) -> "Line":
        return Line([*self.V], [*self.kind], [*self.need], [*self.skip], [*self.cid], self.miss)

    def drop(self, i):
        for t in (self.V, self.kind, self.need, self.skip, self.cid):
            if i < len(t):
                del t[i]


def lay(space: Space, gates: list[Gate], need, wire_r, bend, exact=True) -> Line:
    """The way through these gates: found on a grid, then pulled tight and bent no tighter than allowed."""
    gates = [*gates]
    for k in range(1, len(gates) - 1):
        a, b, g = gates[k - 1].run[-1], gates[k + 1].run[0], gates[k]
        if np.linalg.norm(a - g.run[-1]) + np.linalg.norm(b - g.run[0]) < np.linalg.norm(a - g.run[0]) + np.linalg.norm(b - g.run[-1]) - 1e-9:
            gates[k] = g.turned()
    L = Line([], [], [], [], [])

    def add(p, kind, cid, before=None, skip=-1):
        if L.V:
            L.need.append(need if before is None else before)
            L.skip.append(skip)
        L.V.append(np.asarray(p, float))
        L.kind.append(kind)
        L.cid.append(cid)

    def ahead(g, p, way):
        """As far as a bend needs straight ahead, or as far as there is room."""
        if way is None:
            return p
        s = np.arange(0, 1.2 * bend + need + .01, max(bend / 12, .1))
        Q = p + s[:, None] * way
        ok = space.along(Q, need).room(Q, Q, need) >= need * .98
        ok[0] = True
        return Q[len(ok) - 1 if ok.all() else int(np.argmin(ok)) - 1]

    for k, g in enumerate(gates):
        own = space.index.get(g.cid, -1) if g.end else -1
        for i, p in enumerate(g.run):
            add(p, "fix", g.cid, None if i == 0 and not g.end else wire_r * .98, own if i else -1)
            if i == 0 and L.need and (k and not g.end or k == len(gates) - 1):
                L.need[-1] = need
        if k == len(gates) - 1:
            break
        nxt = gates[k + 1]
        a, b = ahead(g, g.run[-1], g.after), ahead(nxt, nxt.run[0], nxt.before)
        try:
            way = shortest(space, a, b, need, wire_r, (g.name, nxt.name))
        except Blocked as e:
            raise Blocked(f"from {g.name} to {nxt.name}, {e}" if len(gates) > 2 else str(e)) from None
        if g.after is not None:
            add(a, (g.run[-1], g.after), g.cid)
        tight = None
        for m, (p, hole) in enumerate(way[:-1]):
            if m == 0:
                continue
            if hole:
                tight = p - way[m + 1][0]
                tight = tight / np.linalg.norm(tight)
                add(ahead(g, p, tight), (p, tight), None)
                add(p, "fix", None)
            elif tight is not None:
                add(p, "fix", None, wire_r * .98)
                add(ahead(g, p, -tight), (p, -tight), None)
                tight = None
            else:
                add(p, "free", None)
        if nxt.before is not None:
            add(b, (nxt.run[0], nxt.before), nxt.cid)
    return relax(space, L, need, bend) if exact else L


def _into(pts, short) -> float:
    """How much of a wire is too close to a solid: its length there times how much too close."""
    return float((np.where(short > 1e-3, short, 0) * (np.linalg.norm(np.diff(pts, axis=0), axis=1) + .1)).sum())


def _cost(near, V, need, skip, bend):
    pts, legs, length, rad, turn = rounded(V, bend)
    want = np.asarray(need)[legs]
    short = want - near.room(pts[:-1], pts[1:], want, np.asarray(skip)[legs])
    tight = np.maximum(bend - np.where(np.isfinite(rad), rad, bend), 0) * np.minimum(turn, 1)
    return length + 1000 * _into(pts, short) + 10 * float(tight.sum())


def relax(space: Space, L: Line, need, bend) -> Line:
    """Move the points about for as long as that makes the wire shorter, and out of the way of solids and tight bends before anything else."""
    L = L.copy()
    reach = need + 2 * bend + 4
    near = space.along(L.V, reach).within(np.array(L.V), reach)
    step, moves = max(bend, need), 0

    def cost(V, i):
        lo, hi = max(i - 3, 0), min(i + 4, len(V))
        return _cost(near, V[lo:hi], L.need[lo:hi - 1], L.skip[lo:hi - 1], bend)

    while step > .02 and moves < 600:
        better = False
        i = 0
        while i < len(L.V):
            kind = L.kind[i]
            if isinstance(kind, str) and kind == "fix":
                i += 1
                continue
            V, now = L.V, cost(L.V, i)
            if kind == "free":
                W, nd, sk = V[:i] + V[i + 1:], L.need[:i] + L.need[i + 1:], L.skip[:i] + L.skip[i + 1:]
                if _cost(near, W, nd, sk, bend) < _cost(near, V, L.need, L.skip, bend) - 1e-6:
                    L.drop(i)
                    better = True
                    continue
                into = (V[i - 1] + V[i + 1]) / 2 - V[i] if 0 < i < len(V) - 1 else np.zeros(3)
                size = np.linalg.norm(into)
                ways = [*np.eye(3), *-np.eye(3)]
                if size > 1e-9:
                    along = V[i + 1] - V[i - 1]
                    along = along / (np.linalg.norm(along) + 1e-12)
                    ways += [into / size, -into / size, along, -along]
                tries = [V[i] + w * step for w in ways]
            else:
                start, way = kind
                s = float((V[i] - start) @ way)
                tries = [start + way * t for t in (s + step, max(s - step, 0.0)) if abs(t - s) > 1e-9]
            best = None
            for p in tries:
                c = cost([*V[:i], p, *V[i + 1:]], i)
                if c < now - 1e-4 and (best is None or c < best[0]):
                    best = c, p
            if best:
                L.V[i], better, moves = best[1], True, moves + 1
            i += 1
        if not better:
            step /= 2
    L.miss = _cost(near, L.V, L.need, L.skip, bend) - rounded(L.V, bend)[2]
    return L


# ---- joints

class Travel:
    """The poses of the assembly as its joints go through their limits. They are worked out once for all wires."""

    def __init__(self, model: Model, space: Space | None = None):
        self.model, self.rest = model, space or Space(model)
        self._spaces, self._hosts = {(): self.rest}, None

    @property
    def groups(self) -> dict[str, int]:
        """Components that can't move against each other have the same number."""
        if self._hosts is None:
            up = {k: k for k in self.model.components}

            def find(a):
                while up[a] != a:
                    up[a] = a = up[up[a]]
                return a
            for j in self.model.joints.values():
                if j.type in ("rigid", "fastener"):
                    for end in j.ends[1:]:
                        up[find(end[0])] = find(j.ends[0][0])
            number = {}
            self._hosts = {k: number.setdefault(find(k), len(number)) for k in up}
        return self._hosts

    def between(self, a: str, b: str) -> list | None:
        """The joints from one component to another. None if nothing connects them."""
        g = self.groups
        links = defaultdict(list)
        for j in self.model.joints.values():
            if j.type not in ("rigid", "fastener"):
                p, q = g[j.ends[0][0]], g[j.ends[1][0]]
                links[p].append((q, j))
                links[q].append((p, j))
        way, todo = {g[a]: []}, [g[a]]
        for p in todo:
            for q, j in links[p]:
                if q not in way:
                    way[q] = [*way[p], j]
                    todo.append(q)
        return way.get(g[b])

    def beyond(self, j, cid: str) -> set[str]:
        """The components on the other side of a joint, seen from this one. Empty if they are also held together some other way."""
        near, todo = {cid}, [cid]
        for c in todo:
            for x, y in self._held[c]:
                if x != j.id and y not in near:
                    near.add(y)
                    todo.append(y)
        ends = {e[0] for e in j.ends}
        return set() if ends <= near or not ends & near else set(self.model.components) - near

    @cached_property
    def _held(self) -> dict[str, list]:
        out = defaultdict(list)
        for j in self.model.joints.values():
            for e in j.ends[1:]:
                out[j.ends[0][0]].append((j.id, e[0]))
                out[e[0]].append((j.id, j.ends[0][0]))
        return out

    def swept(self, pts, half, cids, known):
        """Parts that a joint swings into a wire which doesn't cross that joint: (component, how deep, joint, its value, which piece of the wire)."""
        space, pad = self.rest, float(half.max()) + .1
        for j in self.model.joints.values():
            if j.type not in ("revolute", "slider", "cylindrical") or j.id in known or not (lim := self.reach(j)):
                continue
            far = [space.index[c] for c in self.beyond(j, cids[0]) if c in space.index]
            if not far or not {space.ids[i] for i in far}.isdisjoint(cids):
                continue
            at, axis = self.model.motion(j, [space.ids[i] for i in far])
            o, z = axis[:, 3], axis[:, 2]
            corner = np.stack([np.where(np.array(c), space.hi[far], space.lo[far]) for c in product((0, 1), repeat=3)], 1) - o
            up, wire = corner @ z, (pts - o) @ z
            turn = j.type == "revolute"
            if turn:
                out = np.linalg.norm(corner - up[..., None] * z, axis=2).max(1)
                a, b = pts[:-1] - o - wire[:-1, None] * z, pts[1:] - o - wire[1:, None] * z
                t = np.clip(-_dot(a, b - a) / np.maximum(_dot(b - a, b - a), 1e-12), 0, 1)
                hit = (np.linalg.norm(a + (b - a) * t[:, None], axis=1).min() - pad < out) & (up.min(1) - pad < wire.max()) & (up.max(1) + pad > wire.min())
                many = lambda i: int(np.clip(math.radians(lim[1] - lim[0]) * out[i] / (2 * pad), 8, 180)) + 1
            else:
                lo, hi = space.lo[far] + np.minimum(z * (lim[0] - j.value), z * (lim[1] - j.value)), space.hi[far] + np.maximum(z * (lim[0] - j.value), z * (lim[1] - j.value))
                hit = (np.minimum(lo, hi) - pad < pts.max(0)).all(1) & (np.maximum(lo, hi) + pad > pts.min(0)).all(1)
                many = lambda i: int(np.clip((lim[1] - lim[0]) / pad, 8, 180)) + 1
            for i in np.flatnonzero(hit):
                T, worst = space.world(far[i]), None
                for v in np.linspace(*lim, many(i)):
                    M = at(float(v))
                    back = (pts - M[:, 3]) @ M[:, :3]       # the wire as the moving part sees it, which is less to work out than the part
                    s, _, d = Near(T, np.zeros(len(T), int)).pairs(back[:-1], back[1:], half)
                    if len(d) and (worst is None or (half[s] - d).max() > worst[1] + 1e-6):
                        k = int((half[s] - d).argmax())
                        worst = space.ids[far[i]], float(half[s][k] - d[k]), j.id, float(v), int(s[k])
                if worst:
                    yield worst

    @staticmethod
    def reach(j) -> tuple[float, float] | None:
        """How far a joint can go. None if that can't be known."""
        if j.type == "planar" or j.type == "ball":
            return None
        if lim := j.data.get("limits"):
            return tuple(lim)
        return (j.value - 180, j.value + 180) if j.type == "revolute" else None

    def values(self, joints, many=13) -> list[dict]:
        """Each joint through its limits with the others where they are, then every corner of up to five of them together."""
        out = [{}]
        free = [(j.id, self.reach(j)) for j in joints if self.reach(j)]
        for k, (lo, hi) in free:
            out += [{k: float(v)} for v in np.linspace(lo, hi, many)]
        if 1 < len(free) <= 5:
            out += [dict(zip((k for k, _ in free), corner)) for corner in product(*(r for _, r in free))]
        return out

    def at(self, values: dict) -> Space:
        key = tuple(sorted((k, round(v, 6)) for k, v in values.items()))
        if key not in self._spaces:
            if len(self._spaces) > 200:
                self._spaces = {(): self.rest}
            self._spaces[key] = Space(self.model, self.model.posed(values))
        return self._spaces[key]


def carried(space: Space, rest: Space, V, cids) -> np.ndarray:
    """Points that go with components, in another pose."""
    return np.array([space.out_of(c, rest.into(c, p)) for p, c in zip(V, cids)]) if space is not rest else np.array(V)


def _bother(travel, joints, V, cids, need, skip, bend, many) -> tuple[float, float]:
    """How bad a way across moving joints is, and the longest it gets. Solids in the way count most, then tight bends, then length."""
    worst, longest = 0.0, 0.0
    for v in travel.values(joints, many):
        s = travel.at(v)
        P = carried(s, travel.rest, V, cids)
        pts, legs, length, rad, turn = rounded(P, bend)
        want = np.asarray(need)[legs]
        short = want - s.along(pts, float(want.max())).room(pts[:-1], pts[1:], want, np.asarray(skip)[legs])
        tight = np.maximum(bend - np.where(np.isfinite(rad), rad, bend), 0) * np.minimum(turn, 1)
        worst = max(worst, 1e4 * _into(pts, short) + 5 * float(tight.sum()))
        longest = max(longest, length)
    return worst + longest, longest


def across(travel: Travel, L: Line, joints, wire_r, bend) -> tuple[Line, float]:
    """Decide which side of each joint every point goes with, so that the wire neither pulls tight nor gets caught anywhere in the joint's travel."""
    L = L.copy()
    for n, j in enumerate(joints):
        first = max((i for i, c in enumerate(L.cid) if c is not None and _before(travel, c, L.cid[0], j)), default=0)
        last = min((i for i, c in enumerate(L.cid) if i > first and c is not None), default=len(L.V) - 1)
        host_a, host_b = _hosts(travel, L.cid[first], L.cid[-1], j)
        fine = Line([], [], [], [], [])
        for i in range(len(L.V)):       # more places to hold the wire, on the straight parts between the last fixed point on one side and the first on the other
            if i and first < i <= last and L.need[i - 1] > wire_r * 1.01:
                gap = np.linalg.norm(L.V[i] - L.V[i - 1])
                for t in np.linspace(0, 1, max(1, min(8, int(gap / max(2 * wire_r, 3)))) + 1)[1:-1]:
                    _push(fine, L.V[i - 1] * (1 - t) + L.V[i] * t, "hold", None, L.need[i - 1], L.skip[i - 1])
            _push(fine, L.V[i], L.kind[i], L.cid[i], L.need[i - 1] if i else 0, L.skip[i - 1] if i else -1)
        k0 = max(i for i, p in enumerate(fine.V) if p is L.V[first])
        k1 = min(i for i, p in enumerate(fine.V) if p is L.V[last])
        best = None
        for a in range(k0, k1):
            for b in range(a + 1, k1 + 1):
                V = fine.V[:a + 1] + fine.V[b:]
                kind = fine.kind[:a + 1] + fine.kind[b:]
                need = fine.need[:a] + [wire_r + .1] + fine.need[b:]
                need = [min(x, wire_r + .1) for x in need]
                skip = fine.skip[:a] + [-1 if b - a > 1 else fine.skip[a]] + fine.skip[b:]
                cid = [c or host_a for c in fine.cid[:a + 1]] + [c or host_b for c in fine.cid[b:]]
                keep = [i for i in range(len(V)) if kind[i] != "hold" or i in (a, a + 1)]
                legs = [(need[i], skip[i]) for i in keep[:-1]]
                T = Line([V[i] for i in keep], [kind[i] if kind[i] != "hold" else "free" for i in keep], [x for x, _ in legs], [y for _, y in legs], [cid[i] for i in keep])
                s, _ = _bother(travel, [j], T.V, T.cid, T.need, T.skip, bend, 5)
                if best is None or s < best[0] - 1e-6:
                    best = s, T
        L = best[1]
        for i, c in enumerate(L.cid):       # what lies beyond this joint is still open for the ones after it
            if n + 1 < len(joints) and c == host_b and L.kind[i] == "free" and i not in (0, len(L.cid) - 1):
                L.cid[i] = None
    score, _ = _bother(travel, joints, L.V, L.cid, L.need, L.skip, bend, 9)
    return L, score


def settle(travel: Travel, L: Line, joints, bend, most=400) -> Line:
    """Move the points of a way across joints for as long as that makes it better over the whole travel, each still going with its own component."""
    L, done = L.copy(), 0
    judge = lambda V, cid, need, skip: _bother(travel, joints, V, cid, need, skip, bend, 5)[0]
    now, step = judge(L.V, L.cid, L.need, L.skip), bend / 2
    while step > .25 and done < most:
        better, i = False, 0
        while i < len(L.V) and done < most:
            kind = L.kind[i]
            if isinstance(kind, str) and kind != "free":
                i += 1
                continue
            if kind == "free" and L.cid[i] in (L.cid[i - 1], L.cid[i + 1]):
                T = L.copy()
                T.drop(i)
                done += 1
                if (c := judge(T.V, T.cid, T.need, T.skip)) < now - 1e-6:
                    L, now, better = T, c, True
                    continue
            if kind == "free":
                tries = [L.V[i] + w * step for w in (*np.eye(3), *-np.eye(3))]
            else:
                s = float((L.V[i] - kind[0]) @ kind[1])
                tries = [kind[0] + kind[1] * t for t in (s + step, max(s - step, 0.0)) if abs(t - s) > 1e-9]
            for p in tries:
                done += 1
                V = [*L.V[:i], p, *L.V[i + 1:]]
                if (c := judge(V, L.cid, L.need, L.skip)) < now - 1e-3:
                    L.V, now, better = V, c, True
                    break
            i += 1
        if not better:
            step /= 2
    return L


def _push(L, p, kind, cid, need, skip):
    if L.V:
        L.need.append(need)
        L.skip.append(skip)
    L.V.append(p)
    L.kind.append(kind)
    L.cid.append(cid)


def _before(travel, c, start, j) -> bool:
    """Whether a component is on the near side of a joint, coming from start."""
    way = travel.between(start, c)
    return way is not None and all(x.id != j.id for x in way)


def _hosts(travel, a, b, j) -> tuple[str, str]:
    """The components a joint joins, the one on a's side first."""
    p, q = j.ends[0][0], j.ends[1][0]
    return (p, q) if _before(travel, p, a, j) else (q, p)


def on_axis(travel: Travel, j, need) -> list[tuple[np.ndarray, str]]:
    """Clear places on a hinge's axis. A wire through one of them stays the same length however the hinge turns."""
    space, (cid, con) = travel.rest, j.ends[0]
    M = _mat(travel.model.components[cid].world(con))
    p, z = M[:, 3], M[:, 2]
    i, k = (space.index[e[0]] for e in j.ends)
    half = np.linalg.norm(np.maximum(space.hi[i], space.hi[k]) - np.minimum(space.lo[i], space.lo[k])) + 3 * need
    s = np.arange(-half, half, max(need / 2, half / 200))
    P = p + s[:, None] * z
    ok = space.along(P, 2 * need).room(P, P, 2 * need) >= 1.2 * need
    ok[ok] = ~space.inside(P[ok])
    runs = np.split(np.arange(len(s)), np.flatnonzero(np.diff(ok.astype(int))) + 1)
    out = []
    for r in runs:
        if ok[r[0]]:
            inner = [x for x in (r[0], r[-1]) if 0 < x < len(s) - 1]
            out += [r[len(r) // 2]] if len(inner) == 2 else inner
    return [(P[x], cid) for x in sorted(out, key=lambda x: abs(s[x]))[:4]]


def hold(travel: Travel, L: Line, a: str) -> Line:
    """Tie the points that are still free to the nearest solid that doesn't move against this one."""
    g = travel.groups
    for i, c in enumerate(L.cid):
        if c is None:
            L.cid[i] = travel.rest.closest(L.V[i], {k for k in g if g[k] == g[a]}) or a
    return L


def find(travel: Travel, gates: list[Gate], wire_r, room, bend, bend_moving) -> tuple[Line, list]:
    """The way for one wire or bundle, with every point tied to a component, and the joints it crosses."""
    space, need = travel.rest, wire_r + room
    joints = travel.between(gates[0].cid, gates[-1].cid) or []
    joints = [j for j in joints if j.type in ("revolute", "slider", "cylindrical")]
    straight = lay(space, gates, need, wire_r, bend)
    if not joints:
        return hold(travel, straight, gates[0].cid), []
    tries = [across(travel, straight, joints, wire_r, bend_moving)]
    if bend_moving > bend:
        tries.append(across(travel, lay(space, gates, need, wire_r, bend_moving), joints, wire_r, bend_moving))
    if len(joints) == 1 and joints[0].type == "revolute":
        for p, cid in on_axis(travel, joints[0], need):
            spot = next((k for k in range(1, len(gates)) if not _before(travel, gates[k].cid, gates[0].cid, joints[0])), len(gates) - 1)
            for host in {cid, joints[0].ends[1][0]}:
                try:
                    L = lay(space, [*gates[:spot], Gate([p], host, name=f"the axis of {joints[0].id}"), *gates[spot:]], need, wire_r, bend_moving)
                except Blocked:
                    break
                tries.append(across(travel, L, joints, wire_r, bend_moving))
    L, g = settle(travel, min(tries, key=lambda t: t[1])[0], joints, bend_moving), travel.groups
    for i, k in enumerate(L.kind):
        if k == "free":
            L.cid[i] = space.closest(L.V[i], {c for c in g if g[c] == g[L.cid[i]]})
    return L, joints


def length_over(travel: Travel, joints, V, cids, bend, many=25) -> tuple[float, dict]:
    """The longest a path gets as its joints go through their limits, and where that is."""
    def at(values):
        return rounded(carried(travel.at(values), travel.rest, V, cids), bend)[2]
    if not joints:
        return at({}), {}
    all_ = travel.values(joints, many)
    got = [at(v) for v in all_]
    k = int(np.argmax(got))
    best, where = got[k], all_[k]
    if len(where) == 1:     # between two samples it can be a little longer still
        (j, v), = where.items()
        lo, hi = travel.reach(next(x for x in joints if x.id == j))
        a, b = max(lo, v - (hi - lo) / (many - 1)), min(hi, v + (hi - lo) / (many - 1))
        for _ in range(12):
            m1, m2 = a + (b - a) * .382, a + (b - a) * .618
            if at({j: m1}) > at({j: m2}):
                b = m2
            else:
                a = m1
        if (c := at({j: (a + b) / 2})) > best:
            best, where = c, {j: (a + b) / 2}
    return best, where


# ---- bundles and tubes

PACKED = {1: 1.0, 2: 2.0, 3: 2.1547, 4: 2.4142, 5: 2.7013, 6: 3.0, 7: 3.0}      # circles in a circle, in diameters of one


def bundle_d(diameters: list[float]) -> float:
    """How thick wires are together, tied round."""
    n = len(diameters)
    return max(diameters) * PACKED[n] if n in PACKED else 1.2 * math.sqrt(sum(d * d for d in diameters))


def packing(n: int, d: float) -> np.ndarray:
    """Where each wire is in a bundle's cross-section."""
    if n <= 1:
        return np.zeros((n, 2))
    if n <= 6:
        r = d / 2 / math.sin(math.pi / n)
        return np.array([(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)])
    spots = [(d * (i + j / 2), d * j * math.sqrt(3) / 2) for i in range(-9, 10) for j in range(-9, 10)]
    return np.array(sorted(spots, key=lambda p: (round(math.hypot(*p), 6), math.atan2(p[1], p[0])))[:n])


def frames(P) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The direction of a line at each of its points, and two directions across it that don't twist along the way."""
    d = np.diff(np.asarray(P, float), axis=0)
    size = np.linalg.norm(d, axis=1, keepdims=True)
    for i in range(1, len(d)):
        if size[i] < 1e-9:
            d[i], size[i] = d[i - 1], size[i - 1]
    d /= np.maximum(size, 1e-12)
    T = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    u, U = np.cross(T[0], [0, 0, 1] if abs(T[0][2]) < .9 else [1, 0, 0]), []
    for t in T:
        u = u - t * (u @ t)
        u = u / max(np.linalg.norm(u), 1e-9)
        U.append(u)
    U = np.array(U)
    return T, U, np.cross(T, U)


def tube(pts, r, sides=10) -> tuple[np.ndarray, np.ndarray]:
    """Triangles round a line, closed at both ends."""
    P = np.asarray(pts, float)
    P = P[np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6])]
    _, U, W = frames(P)
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None]
    n = len(P)
    v = np.vstack([(P[:, None] + r * ring).reshape(-1, 3), P[:1], P[-1:]])
    i, k = np.meshgrid(np.arange(n - 1) * sides, np.arange(sides), indexing="ij")
    p, q = (i + k).ravel(), (i + (k + 1) % sides).ravel()
    k, k1 = np.arange(sides), (np.arange(sides) + 1) % sides
    last = (n - 1) * sides
    f = np.vstack([np.stack([p, q, q + sides], 1), np.stack([p, q + sides, p + sides], 1), np.stack([np.full(sides, n * sides), k1, k], 1), np.stack([np.full(sides, n * sides + 1), last + k, last + k1], 1)])
    return v, f
