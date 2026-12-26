"""Fills an exact part with ten-node tetrahedra: small ones at tight curves, thin walls and wherever they are asked for."""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field
from itertools import chain

import numpy as np

from ..doc import CommandError

SHARP = math.radians(20)        # two flats that meet at more than this make an edge the mesh has to follow
GROWS = .35                     # how much bigger a tetrahedron may be for each mm further from what made it small
FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])                   # of a tetrahedron, looking outwards
SIDES = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]])                # which corners nodes 4 to 9 are between
REGULAR = 6 * 2 ** .5


def _cores(p) -> int:
    """How many to search with: starting them takes longer than a small search, and half stay free for the person."""
    return max(1, (os.cpu_count() or 2) // 2) if len(p) > 3000 else 1


class NoMesh(Exception):
    """The shape can't be filled with good tetrahedra this way."""


@dataclass
class Tets:
    """mm, in the part's own axes. The corners come first among the nodes, then those halfway along each side."""
    nodes: np.ndarray
    of: np.ndarray                  # tetrahedron: 10 nodes
    corners: int
    skin: np.ndarray                # outer triangle: 6 nodes, looking outwards
    face: np.ndarray                # which of the part's faces each outer triangle is on
    exact: bool = True              # False when curved and slanted faces are made of small steps
    full: np.ndarray | None = None  # how much of each tetrahedron is material, if not all
    size: np.ndarray = field(default=None)      # of the tetrahedra round each corner


# ---- the shape

def _triangles(solid, tol: float, turn: float):
    """Welded triangles and which face each is on. Works on a copy, because a kernel shape keeps the finest triangles it was ever given."""
    from build123d import Shape
    try:
        from nanocct.BRepBuilderAPI import BRepBuilderAPI_Copy
        solid = Shape.cast(BRepBuilderAPI_Copy(solid.wrapped).Shape()) if hasattr(Shape, "cast") else type(solid)(BRepBuilderAPI_Copy(solid.wrapped).Shape())
    except Exception:
        solid = copy.deepcopy(solid)
    solid.mesh(tol, turn)
    points, tris, of, n = [], [], [], 0
    for k, face in enumerate(solid.faces()):
        v, f = face.tessellate(tol, turn)
        points.append(np.array([[p.X, p.Y, p.Z] for p in v], float).reshape(-1, 3))
        tris.append(np.array(f, int).reshape(-1, 3) + n)
        of.append(np.full(len(f), k))
        n += len(v)
    p = np.vstack(points)
    _, first, back = np.unique(np.round(p / 1e-4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f, of = back.reshape(-1)[np.vstack(tris)], np.concatenate(of)
    good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return p[first], f[good], of[good]


class Skin:
    """The outside of a part as fine triangles: where its edges are, how tight its curves, what is inside."""

    def __init__(self, solid):
        import manifold3d as m3
        box = solid.bounding_box().size
        self.long = max(box.X, box.Y, box.Z)
        self.v, self.f, self.of = _triangles(solid, min(.02, self.long * 5e-4), .07)
        if not len(self.f):
            raise CommandError("there is no solid to work on")
        self.body = m3.Manifold(m3.Mesh64(vert_properties=self.v, tri_verts=self.f.astype(np.uint64)))
        if self.body.is_empty() or abs(self.body.volume() - solid.volume) > .02 * abs(solid.volume):
            raise NoMesh("its surface isn't closed")
        tri = self.v[self.f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.area = np.linalg.norm(n, axis=1) / 2
        self.normal = n / np.maximum(2 * self.area, 1e-30)[:, None]
        self._edges()
        self._small()
        self.near, self.asked = {}, {}

    def _edges(self):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        e = np.sort(self.f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
        t = np.repeat(np.arange(len(self.f)), 3)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, t = e[order], t[order]
        if len(e) % 2 or (e[::2] != e[1::2]).any():
            raise NoMesh("its surface touches itself")
        self.edge, self.sides = e[::2], np.stack([t[::2], t[1::2]], 1)
        long = np.linalg.norm(self.v[self.edge[:, 0]] - self.v[self.edge[:, 1]], axis=1)
        turn = np.arccos(np.clip((self.normal[self.sides[:, 0]] * self.normal[self.sides[:, 1]]).sum(1), -1, 1))
        self.sharp = turn > SHARP
        wide = self.area[self.sides].sum(1) / np.maximum(long, 1e-12)
        with np.errstate(divide="ignore"):
            self.radius = np.where((turn > .01) & ~self.sharp, wide / np.maximum(turn, 1e-9), np.inf)
        a, b = self.sides[~self.sharp].T
        self.patch = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(self.f),) * 2), directed=False)[1]
        self._chains()

    def _chains(self):
        """The sharp edges as lines from corner to corner, or as closed loops."""
        meet: dict[int, list[int]] = {}
        for a, b in self.edge[self.sharp].tolist():
            meet.setdefault(a, []).append(b)
            meet.setdefault(b, []).append(a)

        def bends(k):
            if len(meet[k]) != 2:
                return True
            a, b = (self.v[j] - self.v[k] for j in meet[k])
            return a @ b > -math.cos(math.radians(30)) * np.linalg.norm(a) * np.linalg.norm(b)
        self.corner = {k for k in meet if bends(k)}
        self.chain, used = [], set()

        def walk(a, b):
            line = [a, b]
            used.add(frozenset((a, b)))
            while line[-1] not in self.corner and line[-1] != line[0]:
                here = line[-1]
                nxt = next((k for k in meet[here] if frozenset((here, k)) not in used), None)
                if nxt is None:
                    break
                used.add(frozenset((here, nxt)))
                line.append(nxt)
            self.chain.append(self.v[line])
        for k in [*self.corner, *meet]:
            for j in meet[k]:
                if frozenset((k, j)) not in used:
                    walk(k, j)

    def _small(self):
        """The triangles cut up until they are all short, so that a middle says where one is."""
        most = self.long / 40
        tri, own = self.v[self.f], np.arange(len(self.f))
        while len(tri) < 400000:
            side = np.linalg.norm(tri - np.roll(tri, -1, 1), axis=2)      # from corner 0, 1 and 2 to the next
            many = (side > most).sum(1)
            if not many.any():
                break
            # turned round so that a lone long side comes first, or a lone short one
            first = np.where(many == 1, side.argmax(1), np.where(many == 2, side.argmin(1), 0))
            a, b, c = (tri[np.arange(len(tri)), (first + i) % 3] for i in range(3))
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            out, of = [tri[many == 0]], [own[many == 0]]
            for n, cut in ((1, ((a, ab, c), (ab, b, c))), (3, ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))):
                for piece in cut:
                    out.append(np.stack(piece, 1)[many == n])
                    of.append(own[many == n])
            # a needle is sliced across all at once: halving it makes ever more of them
            slices = np.where(many == 2, np.ceil(side.max(1) / most * 1.01), 0).astype(int)
            for n in np.unique(slices[slices > 0]).tolist():
                k = slices == n
                for i in range(n):
                    p, q, r, s = (x[k] + (c[k] - x[k]) * t / n for t in (i, i + 1) for x in (a, b))
                    out += [np.stack([p, q, s], 1)] + [np.stack([p, s, r], 1)] * (i < n - 1)
                    of += [own[k]] * (1 + (i < n - 1))
            tri, own = np.concatenate(out), np.concatenate(of)
        self.bits, self.whose = tri, own
        # each as a rod along its longest side: most are long and thin, and a rod is quick to rule out
        rows, side = np.arange(len(tri)), np.roll(tri, -1, 1) - tri
        rod = side[rows, np.linalg.norm(side, axis=2).argmax(1)]
        self.rod = rod / np.maximum(np.linalg.norm(rod, axis=1, keepdims=True), 1e-30)
        self.middle = tri.mean(1)
        off = tri - self.middle[:, None]
        along = np.einsum("ijk,ik->ij", off, self.rod)
        self.half = np.abs(along).max(1)
        self.wide = np.linalg.norm(off - along[..., None] * self.rod[:, None], axis=2).max(1)

    def _could(self, p, bit, far) -> np.ndarray:
        """Which triangles can be nearer to their point than far."""
        w = p - self.middle[bit]
        along = _dot(w, self.rod[bit])
        aside = np.sqrt(np.maximum(_dot(w, w) - along ** 2, 0)) - self.wide[bit]
        return np.maximum(aside, 0) ** 2 + np.maximum(np.abs(along) - self.half[bit], 0) ** 2 <= (far + 1e-7 * self.long) ** 2

    def nearest(self, p: np.ndarray, patch: np.ndarray | None = None, along: np.ndarray | None = None, about=False):
        """The closest point of the skin, how far that is, and on which triangle. patch: keep each point to that smooth part of the skin; along: to where the skin looks that way; about: near enough will do."""
        if patch is None and (along is not None or about):
            return self._nearest(p, None, along, about)
        if patch is None:       # much of a mesh stays as it was from one mending to the next
            keys = [x.tobytes() for x in np.ascontiguousarray(p, float)]
            new = np.array([k for k, key in enumerate(keys) if key not in self.asked], int)
            if len(new):
                self.asked.update(zip([keys[k] for k in new], zip(*self._nearest(p[new], None, None, False))))
            if not len(p):
                return self._nearest(p, None, None, False)
            return tuple(np.array(x) for x in zip(*(self.asked[key] for key in keys)))
        out, far, which = np.empty_like(p), np.empty(len(p)), np.empty(len(p), int)
        for k in np.unique(patch):
            mine = patch == k
            out[mine], far[mine], which[mine] = self._nearest(p[mine], int(k), None if along is None else along[mine], about)
        return out, far, which

    def _nearest(self, p, patch, along, about):
        from scipy.spatial import cKDTree
        if patch not in self.near:
            on = np.arange(len(self.bits)) if patch is None else np.flatnonzero(self.patch[self.whose] == patch)
            mid = self.bits[on].mean(1)
            reach = np.linalg.norm(self.bits[on] - mid[:, None], axis=2).max(1)
            kind = np.floor(np.log2(np.maximum(reach, 1e-9))).astype(int)
            self.near[patch] = cKDTree(mid), on, [(float(reach[kind == k].max()), on[kind == k], cKDTree(mid[kind == k])) for k in np.unique(kind)]
        tree, on, kinds = self.near[patch]
        out, far, which = np.empty_like(p), np.empty(len(p)), np.empty(len(p), int)

        def off(q, own, bit):
            at = _on_triangles(q, self.bits[bit])
            d = np.linalg.norm(at - q, axis=1)
            return at, d if along is None else d + np.where((self.normal[self.whose[bit]] * along[own]).sum(1) > .5, 0, 1e6)
        many = min(40 if along is not None else 16, len(on))
        for s in range(0, len(p), 20000):
            own = np.arange(s, min(s + 20000, len(p)))
            near = on[tree.query(p[own], many, workers=_cores(own))[1].reshape(len(own), -1)]
            at, d = off(np.repeat(p[own], near.shape[1], 0), np.repeat(own, near.shape[1]), near.ravel())
            k, r = d.reshape(near.shape).argmin(1), np.arange(len(own))
            out[own], far[own], which[own] = at.reshape(*near.shape, 3)[r, k], d.reshape(near.shape)[r, k], near[r, k]
        # many thin triangles can hide the right one from that search, so look again at every one that could be closer
        left = np.flatnonzero((far > 1e-9 * self.long) & (far < (0 if about else .6 * max(k[0] for k in kinds))))
        for s in range(0, len(left), 2000):
            own = left[s:s + 2000]
            for reach, bits, tree_ in kinds:
                who, bit = _joined(tree_.query_ball_point(p[own], far[own] + reach, workers=_cores(own)))
                if not len(who):
                    continue
                who, bit = own[who], bits[bit]
                could = self._could(p[who], bit, far[who])
                who, bit = who[could], bit[could]
                if not len(who):
                    continue
                at, d = off(p[who], who, bit)
                order = np.lexsort((d, who))
                first = order[np.concatenate([[True], who[order][1:] != who[order][:-1]])]
                better = first[d[first] < far[who[first]]]
                out[who[better]], far[who[better]], which[who[better]] = at[better], d[better], bit[better]
        return out, far, self.whose[which]

    def deeper(self, p: np.ndarray, than: np.ndarray) -> np.ndarray:
        """Which points are further from the skin than that, as nearest(about=True) tells it. Most are clear from the middles of the nearest triangles."""
        if None not in self.near:
            self._nearest(p[:1], None, None, True)
        tree, _, kinds = self.near[None]
        d = tree.query(p, workers=_cores(p))[0]
        out = np.ones(len(p), bool)
        for reach, _, tree_ in kinds:
            out[out] = tree_.query(p[out], workers=_cores(p))[0] - reach > than[out] * (1 + 1e-9)
        near = np.flatnonzero(~out & (d > than * (1 - 1e-9)))
        out[near] = self.nearest(p[near], about=True)[1] > than[near]
        return out

    def inside(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(self.body.winding_number(np.ascontiguousarray(p, float))) != 0


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Like np.cross for rows of three, in a fraction of its time."""
    (x, y, z), (u, v, w) = a.T, b.T
    return np.stack([y * w - z * v, z * u - x * w, x * v - y * u], 1)


def _dot(a, b) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def _on_triangles(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The closest point of each triangle to its point."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    ab, ac = b - a, c - a
    n = _cross(ab, ac)
    nn = np.maximum(_dot(n, n), 1e-30)
    w = p - a
    v = _dot(_cross(w, ac), n) / nn
    u = _dot(_cross(ab, w), n) / nn
    flat = a + v[:, None] * ab + u[:, None] * ac
    out = np.flatnonzero((v < 0) | (u < 0) | (u + v > 1))
    if len(out):
        q, best, least = p[out], None, None
        a, b, c = a[out], b[out], c[out]
        for x, d in ((a, b - a), (b, c - b), (c, a - c)):
            s = np.clip(_dot(q - x, d) / np.maximum(_dot(d, d), 1e-30), 0, 1)
            at = x + s[:, None] * d
            far = _dot(at - q, at - q)
            best, least = (at, far) if best is None else (np.where((far < least)[:, None], at, best), np.minimum(far, least))
        flat[out] = best
    return flat


# ---- how big the tetrahedra should be

class Sizes:
    """The side a tetrahedron should have at each point: the least asked for nearby, growing slowly away from it."""

    def __init__(self, most: float):
        self.most, self.levels = most, []
        self.at, self.h = [], []

    def ask(self, at: np.ndarray, h):
        at = np.asarray(at, float).reshape(-1, 3)
        h = np.broadcast_to(np.asarray(h, float), len(at))
        keep = h < self.most
        self.at.append(at[keep])
        self.h.append(h[keep])

    def settle(self, times: float = 1.0) -> "Sizes":
        from scipy.spatial import cKDTree
        out = Sizes(self.most * times)
        if not self.at:
            return out
        at, h = np.vstack(self.at), np.concatenate(self.h) * times
        step = np.ceil(np.log2(out.most / np.maximum(h, 1e-6)) * 2 - 1e-9).astype(int)
        for k in np.unique(step):
            size, p = out.most * 2 ** (-k / 2), at[step == k]
            _, one = np.unique(np.round(p / (size * .5)).astype(np.int64), axis=0, return_index=True)
            out.levels.append((size, cKDTree(p[one])))
        return out

    def __call__(self, p: np.ndarray) -> np.ndarray:
        out = np.full(len(p), self.most)
        for size, tree in reversed(self.levels):        # the smallest first, because where it is that small already the others have no say
            left = np.flatnonzero(out > size)
            d = tree.query(p[left], distance_upper_bound=(self.most - size) / GROWS + 1e-9, workers=_cores(left))[0]
            out[left] = np.minimum(out[left], size + GROWS * d)
        return out


def sizes(skin: Skin, h: float, turn: float, flat: float, extra=()) -> tuple[Sizes, Sizes]:
    """h: the largest side. turn: how far round a curve one side may go, in radians. flat: how many times as long as a wall is thick.
    The second one is what the shape's own short edges ask, which can't be made coarser."""
    soft, hard = Sizes(h), Sizes(h)
    tight = np.flatnonzero(skin.radius * turn < h)
    if len(tight):
        a, b = skin.v[skin.edge[tight, 0]], skin.v[skin.edge[tight, 1]]
        r = skin.radius[tight] * turn
        many = np.minimum(np.ceil(np.linalg.norm(b - a, axis=1) / (r * .7)).astype(int) + 1, 200)
        i = np.repeat(np.arange(len(tight)), many)
        s = (np.arange(len(i)) - np.repeat(np.cumsum(many) - many, many)) / np.maximum(np.repeat(many, many) - 1, 1)
        soft.ask(a[i] + s[:, None] * (b - a)[i], r[i])
    luck = np.random.default_rng(1)
    bits = skin.bits
    area = np.linalg.norm(np.cross(bits[:, 1] - bits[:, 0], bits[:, 2] - bits[:, 0]), axis=1)
    pick = luck.choice(len(bits), min(12000, 4 * len(bits)), p=area / area.sum())
    a, b = luck.random((2, len(pick), 1))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    p = bits[pick, 0] + a * (bits[pick, 1] - bits[pick, 0]) + b * (bits[pick, 2] - bits[pick, 0])
    n = skin.normal[skin.whose[pick]]
    tiny = 1e-4 * skin.long
    for way, times in ((-1, flat), (1, flat * .6)):
        gap = np.full(len(p), np.inf)
        reach = h / times
        for i, (x, y) in enumerate(zip((p + way * tiny * n).tolist(), (p + way * reach * n).tolist())):
            for hit in skin.body.ray_cast(x, y):
                if abs(np.dot(hit.normal, n[i])) > .8:
                    gap[i] = np.linalg.norm(np.subtract(hit.position, x)) + tiny
                    break
        # across a wall that is far thinner than anything else a few long tetrahedra still bend well
        soft.ask(p[gap < reach], np.maximum(gap[gap < reach] * times, h / 24))
    for line in skin.chain:
        long = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        if long < h:
            hard.ask(line, long)
    _close(skin, h, soft)
    for at, size in extra:
        soft.ask(at, size)
    return soft, hard


def _close(skin: Skin, h: float, soft: Sizes):
    """Edges that run close beside each other need short sides, except near a corner they share."""
    from scipy.spatial import cKDTree
    at, own, ends = [], [], []
    for k, line in enumerate(skin.chain):
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        t = np.linspace(0, s[-1], min(int(s[-1] / h * 6) + 3, 400))
        at.append(np.stack([np.interp(t, s, line[:, i]) for i in range(3)], 1))
        own.append(np.full(len(t), k))
        ends.append(np.repeat(line[None, [0, -1]], len(t), 0))
    if len(at) < 2:
        return
    at, own, ends = np.vstack(at), np.concatenate(own), np.vstack(ends)
    near = cKDTree(at).query_pairs(h / 2.5, output_type="ndarray")
    a, b = near[own[near[:, 0]] != own[near[:, 1]]].T
    d = np.linalg.norm(at[a] - at[b], axis=1)
    apart = np.linalg.norm(ends[a][:, :, None] - ends[b][:, None], axis=3) < 1e-6      # which ends they share
    away = np.where(apart, np.linalg.norm(at[a][:, None] - ends[a], axis=2)[:, :, None], np.inf).min((1, 2))
    ok = (d > 1e-6) & (d < .3 * away)
    soft.ask((at[a] + at[b])[ok] / 2, d[ok] * 2.5)


class Both:
    def __init__(self, soft: Sizes, hard: Sizes, times: float):
        self.soft, self.hard = soft.settle(times), hard.settle(1.0)

    def __call__(self, p):
        return np.minimum(self.soft(p), np.maximum(self.hard(p), 1e-3))


def count(skin: Skin, size) -> float:
    """About how many tetrahedra that makes."""
    luck = np.random.default_rng(2)
    low, high = skin.v.min(0), skin.v.max(0)
    p = low + luck.random((60000, 3)) * (high - low)
    p = p[skin.inside(p)]
    inner = (skin.body.volume() / max(len(p), 1) / (.125 * size(p) ** 3)).sum() if len(p) else 0
    bits = skin.bits
    area = np.linalg.norm(np.cross(bits[:, 1] - bits[:, 0], bits[:, 2] - bits[:, 0]), axis=1) / 2
    return float(max(inner, (area / size(bits.mean(1)) ** 2).sum() * 3.5))


# ---- points

def _joined(got) -> tuple[np.ndarray, np.ndarray]:
    """What a search round many points found, as pairs: whose search, and what it found."""
    many = np.fromiter(map(len, got), int, len(got))
    return np.repeat(np.arange(len(got)), many), np.fromiter(chain.from_iterable(got), int, int(many.sum()))


def _thin(p, r, kept, luck, rounds=60) -> np.ndarray:
    """Which of many points to keep so that each is alone within its own r, starting beside those already kept."""
    from scipy.spatial import cKDTree
    left = np.arange(len(p))
    if len(kept):
        left = left[cKDTree(kept).query(p, workers=_cores(p))[0] >= r]
    out = []
    for _ in range(rounds):
        if not len(left):
            break
        some = left if len(left) < 400 else luck.choice(left, max(len(left) // 6, 400), replace=False)
        some = luck.permutation(some)
        # each looks only as far as its own r, because one coarse place would otherwise make all the fine ones look that far
        a, b = _joined(cKDTree(p[some]).query_ball_point(p[some], r[some] * (1 + 1e-9), workers=_cores(some), return_sorted=False))
        close = np.linalg.norm(p[some[a]] - p[some[b]], axis=1) < np.maximum(r[some[a]], r[some[b]])
        a, b = np.minimum(a, b)[close & (a != b)], np.maximum(a, b)[close & (a != b)]
        order = np.argsort(a, kind="stable")
        a, b = a[order], b[order]
        lose = np.zeros(len(some), bool)
        first = np.flatnonzero(np.diff(a, prepend=-1))
        for k, i, j in zip(a[first].tolist(), first.tolist(), [*first[1:].tolist(), len(a)]):
            if not lose[k]:
                lose[b[i:j]] = True
        new = some[~lose]
        out.append(new)
        left = left[cKDTree(p[new]).query(p[left], workers=_cores(left))[0] >= r[left]]
    return np.concatenate(out) if out else np.zeros(0, int)


class _Cloud:
    """The corners of the mesh. kind: 0 fixed on an edge, 1 on the skin, 2 inside."""

    def __init__(self, skin: Skin, size, luck):
        self.skin, self.size, self.luck = skin, size, luck
        at, self.lines = [], []
        known: dict[tuple, int] = {}

        def add(p):
            key = tuple(np.round(p, 5))
            if key not in known:
                known[key] = len(at)
                at.append(p)
            return known[key]
        for line in skin.chain:
            add(line[0])
            add(line[-1])
        for line in skin.chain:
            seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
            s = np.concatenate([[0], np.cumsum(seg)])
            fine = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / max(size(line).min(), 1e-6) * 6)), 24) + 1)
            points = np.stack([np.interp(fine, s, line[:, i]) for i in range(3)], 1)
            want = np.concatenate([[0], np.cumsum(np.diff(fine) / ((h := size(points))[1:] + h[:-1]) * 2)])
            loop = np.linalg.norm(line[0] - line[-1]) < 1e-9
            many = max(int(round(want[-1])), 6 if loop else 1)
            even = np.linspace(0, want[-1], many + 1)
            if many > 1:        # two edges that match exactly make flat tetrahedra between them
                even[1:-1] += luck.uniform(-.09, .09, many - 1) * even[1]
            where = np.interp(even, want, fine)
            stops = np.stack([np.interp(where, s, line[:, i]) for i in range(3)], 1)
            # where two edges run into each other at no angle at all, their points become one
            old, ids = np.array(at), [add(stops[0])]
            for q, near in zip(stops[1:-1], .15 * size(stops[1:-1])):
                d = np.linalg.norm(old - q, axis=1)
                ids.append(int(d.argmin()) if d.min() < near else add(q))
            ids.append(add(stops[-1]))
            keep = [k for k in range(len(ids)) if k == 0 or ids[k] != ids[k - 1]]
            if len(keep) > 1:
                self.lines.append(((s, line), where[keep], [ids[k] for k in keep]))
        self.p = np.array(at, float).reshape(-1, 3)
        self.kind = np.zeros(len(self.p), int)
        self.patch = np.full(len(self.p), -1)
        self._skin()
        self._inside()

    def add(self, p, kind, patch=-1):
        self.p = np.vstack([self.p, p])
        self.kind = np.concatenate([self.kind, np.full(len(p), kind)])
        self.patch = np.concatenate([self.patch, np.broadcast_to(patch, len(p))])

    def _skin(self):
        bits, whose, luck = self.skin.bits, self.skin.whose, self.luck
        area = np.linalg.norm(np.cross(bits[:, 1] - bits[:, 0], bits[:, 2] - bits[:, 0]), axis=1) / 2
        h = self.size(bits.mean(1))
        many = luck.poisson(np.minimum(area / h ** 2 * 18, 4000))
        i = np.repeat(np.arange(len(bits)), many)
        a, b = luck.random((2, len(i), 1))
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        p = bits[i, 0] + a * (bits[i, 1] - bits[i, 0]) + b * (bits[i, 2] - bits[i, 0])
        # opposite skins of a thin wall don't keep each other away
        for k in np.unique(patch := self.skin.patch[whose[i]]):
            mine = np.flatnonzero(patch == k)
            keep = mine[_thin(p[mine], .8 * self.size(p[mine]), self.p[self.kind == 0], luck)]
            self.add(p[keep], 1, k)

    def _inside(self):
        low, high, luck = self.skin.v.min(0), self.skin.v.max(0), self.luck
        cell = max(high - low) / 60
        shape = np.maximum(np.ceil((high - low) / cell).astype(int), 1)
        where = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1).reshape(-1, 3)
        h = self.size(low + (where + .5) * cell)
        h = np.maximum(h - GROWS * cell * .87, h * .3)      # the least it can be anywhere in the cell
        many = luck.poisson(np.minimum(cell ** 3 / h ** 3 * 14, 200000))
        out = []
        for part in np.array_split(np.arange(len(where)), max(int(many.sum() // 1500000), 1)):
            i = np.repeat(part, many[part])
            p = low + (where[i] + luck.random((len(i), 3))) * cell
            r = self.size(p)
            fair = luck.random(len(p)) < (h[i] / r) ** 3        # as many as its own size asks for, not the least in its cell
            p, r = p[fair], r[fair]
            within = self.skin.inside(p)
            p, r = p[within], r[within]
            p = p[self.skin.deeper(p, .5 * r)]
            out.append(p)
        p = np.vstack(out)
        if len(p):
            p = p[_thin(p, .85 * self.size(p), self.p, luck)]
            p = p[self.skin.nearest(p)[1] > .5 * self.size(p)] if len(p) else p
            self.add(p, 2)

    def slide(self, i: int, at: np.ndarray, much: float) -> np.ndarray:
        """Somewhere near on its own edge, for a point that isn't a corner of the part."""
        on = [(n, j) for n, (_, _, ids) in enumerate(self.lines) for j, k in enumerate(ids) if k == i]
        if len(on) != 1 or on[0][1] in (0, len(self.lines[on[0][0]][2]) - 1):
            return at
        (s, line), where, _ = self.lines[on[0][0]]
        j = on[0][1]
        here = float(np.clip(((at - line[:-1]) * np.diff(line, axis=0)).sum(1) / np.maximum((np.diff(line, axis=0) ** 2).sum(1), 1e-30), 0, 1)[0]) if len(line) == 2 else None
        here = s[0] + here * (s[1] - s[0]) if here is not None else where[j]
        new = here + self.luck.normal() * much * min(where[j + 1] - where[j], where[j] - where[j - 1])
        new = min(max(new, where[j] - .25 * (where[j] - where[j - 1])), where[j] + .25 * (where[j + 1] - where[j]))
        return np.array([np.interp(new, s, line[:, i]) for i in range(3)])

    def drop(self, gone: np.ndarray):
        keep = np.ones(len(self.p), bool)
        keep[gone] = False
        keep |= self.kind == 0
        new = np.cumsum(keep) - 1
        self.p, self.kind, self.patch = self.p[keep], self.kind[keep], self.patch[keep]
        self.lines = [(line, where, [int(new[k]) for k in ids]) for line, where, ids in self.lines]


def _volume(p, t) -> np.ndarray:
    a, b, c, d = (p[t[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6


def quality(p, t) -> np.ndarray:
    """1 for a regular tetrahedron, 0 for a flat one."""
    side = p[t[:, SIDES[:, 0]]] - p[t[:, SIDES[:, 1]]]
    return REGULAR * _volume(p, t) / np.maximum((side ** 2).sum(2).mean(1), 1e-30) ** 1.5


def _outer(t: np.ndarray):
    """The triangles only one tetrahedron has, looking outwards, and whose they are."""
    f = t[:, FACES].reshape(-1, 3)
    a, b, c = f.T
    low, high = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    n = int(high.max(initial=0)) + 1
    key = (low * n + a + b + c - low - high) * n + high
    order = np.argsort(key, kind="stable")
    same = np.diff(key[order]) == 0
    alone = np.ones(len(key), bool)
    alone[1:] &= ~same
    alone[:-1] &= ~same
    k = np.sort(order[alone])
    return f[k], k // 4


def _once(x: np.ndarray) -> np.ndarray:
    """Like np.unique, whose hashing is very slow on numbers made of two others."""
    x = np.sort(x, axis=None)
    return x[np.concatenate([[True], x[1:] != x[:-1]])] if len(x) else x


def _among(x: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Which of x are in known, which is sorted."""
    if not len(known):
        return np.zeros(len(x), bool)
    return known[np.minimum(np.searchsorted(known, x), len(known) - 1)] == x


def _filled(cloud: _Cloud) -> np.ndarray:
    """The tetrahedra between the points that are inside the part, without those that have been pressed flat onto its skin."""
    from scipy.spatial import Delaunay
    p, skin = cloud.p, cloud.skin
    # four far points round it all: points that lie flat on the outside otherwise make this many times slower
    far = p.mean(0) + 50 * np.ptp(p, 0).max() * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    t = Delaunay(np.vstack([p, far])).simplices.astype(int)
    t = t[(t < len(p)).all(1)]
    v = _volume(p, t)
    t[v < 0] = t[v < 0][:, [1, 0, 2, 3]]
    q, c = quality(p, t), p[t].mean(1)
    keep = skin.inside(c)
    flat = q < 1e-7
    keep[flat] |= skin.nearest(c[flat])[1] < 1e-6 * skin.long
    t, q = t[keep], q[keep]
    n = len(p)
    ends = [np.stack([ids[:-1], ids[1:]], 1) for _, _, ids in cloud.lines]
    edge = _once(np.sort(np.vstack(ends), 1) @ np.array([n, 1])) if ends else np.zeros(0, int)
    for _ in range(12):
        f, of = _outer(t)
        many = np.bincount(of, minlength=len(t))
        flat = (many >= 2) & (q < .3) & (cloud.kind[t] < 2).all(1)
        # without it, an edge of the part that lies between two of its outsides would be gone
        sides = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1) @ np.array([n, 1])
        key = np.repeat(of, 3) * (n * n) + sides
        one, times = np.unique(key[_among(sides, edge)], return_counts=True)
        flat[one[times > 1] // (n * n)] = False
        if not flat.any():
            break
        # one that has two outsides on the same smooth skin would be bent flat when the mesh is curved to follow it
        way = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-30)
        alike = np.linalg.norm(np.stack([np.bincount(of, way[:, i], len(t)) for i in range(3)], 1), axis=1) > .85 * many
        c = p[t[flat]].mean(1)
        size = np.sqrt(((p[t[flat, 0]] - p[t[flat, 1]]) ** 2).sum(1) + ((p[t[flat, 2]] - p[t[flat, 3]]) ** 2).sum(1)) / 2 ** .5
        near = skin.nearest(c)[1] < np.where(alike[flat], .12, np.where(q[flat] < .12, .04, 0)) * size
        gone = np.flatnonzero(flat)[near]
        if not len(gone):
            break
        t, q = np.delete(t, gone, 0), np.delete(q, gone)
    return t


def _repair(cloud: _Cloud, t: np.ndarray) -> tuple[int, float]:
    """Mend the places where the mesh doesn't follow the skin or an edge of the part yet: clear away what crowds an edge, or give the edge or the skin another point.
    Returns how many places were wrong, and the worst distance."""
    from scipy.spatial import cKDTree
    p, skin = cloud.p, cloud.skin
    n = len(p)
    pairs = _once(np.sort(t[:, SIDES].reshape(-1, 2), 1) @ np.array([n, 1]))
    loose = np.flatnonzero(cloud.kind > 0)
    tree = cKDTree(p[loose]) if len(loose) else None
    gone, wrong = set(), 0
    f, _ = _outer(t)
    mid, long = p[f].mean(1), np.linalg.norm(p[f] - np.roll(p[f], -1, 1), axis=2).max(1)
    at, far, tri = skin.nearest(mid)
    deep = (cloud.kind[f] == 2).any(1)
    bad = (far > np.maximum(.12 * long, 1e-4 * skin.long)) & ~deep
    sunk = np.unique(f[cloud.kind[f] == 2])
    wrong += int(bad.sum()) + len(sunk)
    worst = float((far / long).max()) if len(far) else 0.0
    gone |= set(sunk.tolist())
    q, r = at[bad], .3 * long[bad]
    pick = _thin(q, r, p, cloud.luck) if len(q) else np.zeros(0, int)
    if len(q) and not len(pick):
        pick = _thin(q, r * .2, p, cloud.luck)
    new = [] if not len(pick) else [(q[k], int(skin.patch[tri[bad][k]])) for k in pick]
    fresh = cKDTree(np.array([x[0] for x in new])) if new else None
    crowd, added, extra, lines = set(), [], len(p), []
    for (s, line), where, ids in cloud.lines:
        a, b = np.array(ids[:-1]), np.array(ids[1:])
        lost = ~_among(np.minimum(a, b) * n + np.maximum(a, b), pairs) & (a != b)
        c, half = (p[a] + p[b]) / 2, np.linalg.norm(p[a] - p[b], axis=1) / 2
        lost &= 2 * half > .12 * cloud.size(c)       # splitting any further would go on for ever
        wrong += int(lost.sum())
        cut = np.zeros(len(a), bool)
        if fresh is not None:       # a new point too close to an edge would push the edge out of the mesh, so the edge gets one instead
            for k, near in enumerate(fresh.query_ball_point(c, half * .99)):
                if near and 2 * half[k] > .12 * cloud.size(c[k:k + 1])[0]:
                    crowd |= set(near)
                    cut[k] = True
        for k in np.flatnonzero(lost):
            near = [int(loose[i]) for i in tree.query_ball_point(c[k], half[k] * 1.001)] if tree is not None else []
            if near:
                gone |= set(near)
            else:
                cut[k] = True
        if cut.any():
            w2, i2 = [where[0]], [ids[0]]
            for k in range(len(a)):
                if cut[k] and where[k + 1] - where[k] > 1e-4 * skin.long:
                    m = (where[k] + where[k + 1]) / 2
                    added.append([np.interp(m, s, line[:, i]) for i in range(3)])
                    w2.append(m)
                    i2.append(extra)
                    extra += 1
                w2.append(where[k + 1])
                i2.append(ids[k + 1])
            where, ids = np.array(w2), i2
        lines.append(((s, line), where, ids))
    cloud.lines = lines
    if added:
        cloud.add(np.array(added), 0)
    keep = [x for k, x in enumerate(new) if k not in crowd]
    if keep:
        at = np.array([x[0] for x in keep])
        inner = np.flatnonzero(cloud.kind == 2)     # what lies just under a new point on the skin would make flat ones
        if len(inner):
            d, k = cKDTree(at).query(p[inner])
            gone |= set(inner[d < .3 * cloud.size(at)[k]].tolist())
        cloud.add(at, 1, np.array([x[1] for x in keep]))
    if gone:
        cloud.drop(np.array(sorted(gone)))
    return wrong, worst


def _smooth(cloud: _Cloud, t: np.ndarray):
    """Move each point towards the middle of what surrounds it; those on the skin stay on it."""
    p, kind = cloud.p, cloud.kind
    h = cloud.size(p)
    v = np.abs(_volume(p, t))
    c = p[t].mean(1)
    w = v / np.maximum(cloud.size(c) ** 3, 1e-12)
    total = np.bincount(t.ravel(), np.repeat(w, 4), len(p))
    mean = np.stack([np.bincount(t.ravel(), np.repeat(w * c[:, i], 4), len(p)) for i in range(3)], 1) / np.maximum(total, 1e-30)[:, None]
    inner = (kind == 2) & (total > 0)
    p = p.copy()
    p[inner] = mean[inner]
    f, _ = _outer(t)
    a, b, d = (cloud.p[f[:, i]] for i in range(3))
    m, w = (a + b + d) / 3, np.linalg.norm(np.cross(b - a, d - a), axis=1)
    w = w / cloud.size(m) ** 2
    own = np.zeros(len(p), bool)
    own[np.unique(f)] = True
    own &= kind == 1
    total = np.bincount(f.ravel(), np.repeat(w, 3), len(p))
    mean = np.stack([np.bincount(f.ravel(), np.repeat(w * m[:, i], 3), len(p)) for i in range(3)], 1) / np.maximum(total, 1e-30)[:, None]
    k = np.flatnonzero(own)
    if len(k):
        at, far, _ = cloud.skin.nearest(mean[k], cloud.patch[k])
        good = far < .5 * h[k]
        p[k[good]] = at[good]
    cloud.p = p


def _shake(cloud: _Cloud, t: np.ndarray, least: float, rounds: int) -> np.ndarray:
    """Flat tetrahedra inside the mesh go when their corners are moved a little. Keeps the best that was found."""
    best = (int((quality(cloud.p, t) < least).sum()), cloud.p.copy(), t)
    for n in range(rounds):
        q = quality(cloud.p, t)
        bad = np.flatnonzero(q < least)
        if not len(bad):
            break
        k = np.unique(t[bad])
        k = k[cloud.luck.random(len(k)) < .6]
        old = cloud.p.copy()
        p = old.copy()
        free = k[cloud.kind[k] > 0]
        p[free] += cloud.luck.normal(size=(len(free), 3)) * (.07 * cloud.size(p[free]))[:, None]
        on = k[cloud.kind[k] == 1]
        if len(on):
            p[on] = cloud.skin.nearest(p[on], cloud.patch[on])[0]
        for i in k[cloud.kind[k] == 0].tolist():
            p[i] = cloud.slide(i, p[i], .1)
        worst = _worst(q, t, len(p))
        cloud.p = p
        s = _filled(cloud)
        now = _worst(quality(p, s), s, len(p))
        back = k[now[k] < np.minimum(worst[k], least)]
        if len(back):
            cloud.p[back] = old[back]
            s = _filled(cloud)
        t = s
        many = int((quality(cloud.p, t) < least).sum())
        if many < best[0]:
            best = (many, cloud.p.copy(), t)
    cloud.p = best[1]
    return best[2]


def _worst(q, t, n) -> np.ndarray:
    out = np.full(n, 2.0)
    np.minimum.at(out, t.ravel(), np.repeat(q, 4))
    return out


def _polish(cloud: _Cloud, t: np.ndarray, least: float):
    """With the tetrahedra fixed, move single corners of the flattest ones to where the worst one round them is best."""
    p = cloud.p
    around = None
    for _ in range(4):
        q = quality(p, t)
        bad = np.unique(t[q < least])
        bad = bad[cloud.kind[bad] > 0]
        if not len(bad):
            break
        if around is None:
            order = np.argsort(t.ravel(), kind="stable")
            around = (order // 4, np.searchsorted(t.ravel()[order], np.arange(len(p) + 1)))
        for k in bad[:3000].tolist():
            star = t[around[0][around[1][k]:around[1][k + 1]]]
            r = .15 * float(cloud.size(p[k:k + 1])[0])
            tries = np.vstack([p[k], p[k] + cloud.luck.normal(size=(30, 3)) * r * cloud.luck.random((30, 1))])
            if cloud.kind[k] == 1:
                tries[1:] = cloud.skin.nearest(tries[1:], np.full(30, cloud.patch[k]))[0]
            corner = p[star][None].repeat(len(tries), 0)
            corner[:, star == k] = tries[:, None]
            side = corner[:, :, SIDES[:, 0]] - corner[:, :, SIDES[:, 1]]
            a, b, c, d = (corner[:, :, i] for i in range(4))
            each = REGULAR * (np.cross(b - a, c - a) * (d - a)).sum(-1) / 6 / np.maximum((side ** 2).sum(-1).mean(-1), 1e-30) ** 1.5
            p[k] = tries[each.min(1).argmax()]


def _mended(cloud: _Cloud, t: np.ndarray, rounds: int) -> np.ndarray:
    """Mends until nothing is wrong or it stops helping: a crevice between two skins that nearly touch can take new points for ever."""
    least, since = math.inf, 0
    for _ in range(rounds):
        wrong, _ = _repair(cloud, t)
        if not wrong:
            break
        t = _filled(cloud)
        least, since = (wrong, 0) if wrong < .9 * least else (least, since + 1)
        if since == 2:
            break
    return t


def fill(skin: Skin, size, least=.08) -> Tets:
    """The mesh of a part whose tetrahedra have about this size."""
    skin.asked.clear()
    luck = np.random.default_rng(7)
    cloud = _Cloud(skin, size, luck)
    if len(cloud.p) < 4:
        raise NoMesh("it has too few points")
    t = _filled(cloud)
    for n in range(8):
        if n < 5:
            _smooth(cloud, t)
        t = _filled(cloud)
        _repair(cloud, t)
        t = _filled(cloud)
    t = _mended(cloud, t, 14)
    t = _shake(cloud, t, .15, 30)
    stuck = t[(quality(cloud.p, t) < .03) & (cloud.kind[t] == 0).all(1)]
    if len(stuck):
        c = cloud.p[stuck].mean(1)
        c = c[skin.nearest(c)[1] > .1 * np.linalg.norm(cloud.p[stuck[:, 0]] - cloud.p[stuck[:, 1]], axis=1)]
        if len(c):
            cloud.add(c[_thin(c, np.full(len(c), .1) * cloud.size(c), cloud.p, luck)], 2)
            t = _shake(cloud, _filled(cloud), .15, 10)
    t = _mended(cloud, t, 6)
    _polish(cloud, t, .15)
    done = _finish(cloud, t, least)
    skin.asked.clear()
    return done


def _finish(cloud: _Cloud, t: np.ndarray, least: float) -> Tets:
    p, skin = cloud.p, cloud.skin
    q = quality(p, t)
    whole = skin.body.volume()
    if (q < 1e-3).any():
        raise NoMesh("some tetrahedra stayed flat")
    used, back = np.unique(t, return_inverse=True)
    t, p, kind = back.reshape(-1, 4), p[used], cloud.kind[used]
    f, _ = _outer(t)
    pairs, back = np.unique(np.sort(t[:, SIDES].reshape(-1, 2), 1), axis=0, return_inverse=True)
    n = len(p)
    mid = p[pairs].mean(1)
    of = np.hstack([t, n + back.reshape(-1, 6)])
    lookup = pairs @ np.array([n, 1])
    side = lambda a, b: n + np.searchsorted(lookup, np.minimum(a, b) * n + np.maximum(a, b))
    outer = np.column_stack([f, side(f[:, 0], f[:, 1]), side(f[:, 1], f[:, 2]), side(f[:, 0], f[:, 2])])
    nodes = np.vstack([p, mid])
    a, b, c = (p[f[:, i]] for i in range(3))
    way = np.cross(b - a, c - a)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-30)
    _, far, tri = skin.nearest((a + b + c) / 3, along=way)
    far = np.where(far > 1e5, np.inf, far)
    tri = np.where(np.isfinite(far), tri, skin.nearest((a + b + c) / 3)[2])
    bow = _bow(nodes, outer, skin, tri)[n:]
    long = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
    moved = np.linalg.norm(bow, axis=1)
    bow[moved > .2 * long] = 0
    nodes[n:] += bow
    for tries in range(12):      # a bowed side must not turn a tetrahedron inside out
        bent = _pinched(nodes, of)
        if not len(bent):
            break
        k = np.unique(of[bent, 4:])
        nodes[k] = (.6 if tries < 10 else 0) * (nodes[k] - mid[k - n]) + mid[k - n]
    curved = _curved(nodes, of)
    if abs(curved - whole) > .01 * whole:
        raise NoMesh(f"the mesh holds {curved / whole:.1%} of its volume")
    total = np.bincount(t.ravel(), minlength=n)
    size = np.bincount(t.ravel(), np.repeat(np.cbrt(np.abs(_volume(p, t)) * REGULAR), 4), n) / total
    return Tets(nodes, of, n, outer, skin.of[tri], size=size)


def _bow(nodes, outer, skin: Skin, tri) -> np.ndarray:
    """How far the middle of each side must move so that it lies on the part: on its edge if both ends are on one, else on the skin."""
    k = np.concatenate([outer[:, 3], outer[:, 4], outer[:, 5]])
    patch = np.concatenate([skin.patch[tri]] * 3)
    at = skin.nearest(nodes[k], patch)[0]
    move = np.zeros_like(nodes)
    order = np.argsort(k, kind="stable")
    k, at, patch = k[order], at[order], patch[order]
    first, second = slice(0, None, 2), slice(1, None, 2)
    if len(k) % 2 or (k[first] != k[second]).any():
        raise NoMesh("its outside isn't closed")
    a, b, m = at[first], at[second], nodes[k[first]]
    smooth = patch[first] == patch[second]
    move[k[first][smooth]] = (a - m)[smooth]
    edge = np.flatnonzero(~smooth)
    if len(edge):       # where two skins meet, step onto one and then the other until both hold it
        q = m[edge].copy()
        for _ in range(12):
            q = skin.nearest(q, patch[first][edge])[0]
            q = skin.nearest(q, patch[second][edge])[0]
        move[k[first][edge]] = q - m[edge]
    return move


BARY = np.array([[.58541020, .13819660, .13819660, .13819660], [.13819660, .58541020, .13819660, .13819660], [.13819660, .13819660, .58541020, .13819660], [.13819660, .13819660, .13819660, .58541020]])


def shape(L: np.ndarray) -> np.ndarray:
    """The ten shape functions at places given by their share of each corner."""
    return np.hstack([L * (2 * L - 1), 4 * L[:, SIDES[:, 0]] * L[:, SIDES[:, 1]]])


def slopes(L: np.ndarray) -> np.ndarray:
    """How they change along three axes from corner 0: place, function, axis."""
    out = np.zeros((len(L), 10, 4))
    for i in range(4):
        out[:, i, i] = 4 * L[:, i] - 1
    for k, (a, b) in enumerate(SIDES):
        out[:, 4 + k, a], out[:, 4 + k, b] = 4 * L[:, b], 4 * L[:, a]
    return out[:, :, 1:] - out[:, :, :1]


def _dets(nodes, of, L) -> np.ndarray:
    J = np.einsum("enj,gnk->egjk", nodes[of], slopes(L))
    return np.linalg.det(J)


def _pinched(nodes, of) -> np.ndarray:
    flat = 6 * _volume(nodes, of[:, :4])[:, None]
    return np.flatnonzero((_dets(nodes, of, BARY) < .2 * flat).any(1) | (_dets(nodes, of, np.eye(4)) < .03 * flat).any(1))


def _curved(nodes, of) -> float:
    return float(sum((_dets(nodes, of[s:s + 50000], BARY) / 24).sum() for s in range(0, len(of), 50000)))
