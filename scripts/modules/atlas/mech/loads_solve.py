"""Finite elements for steady loads, buckling and vibration: parts meshed one by one and bonded where they touch. N, mm, MPa, s and tonnes."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..doc import CommandError
from .loads_mesh import BARY, SIDES, Tets, _on_triangles, shape, slopes

STIFF = 200.0           # how much stiffer a bond is than the material just beside it
DIRECT = 15000          # unknowns up to which the equations are solved in one go
_a, _b, _c = .31088591926330061, .092735250310891226, .045503704125649649
MANY = np.array([[1 - 3 * _a if i == j else _a for j in range(4)] for i in range(4)] + [[1 - 3 * _b if i == j else _b for j in range(4)] for i in range(4)]
                + [[_c if k in pair else .5 - _c for k in range(4)] for pair in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
MANY_W = np.array([.11268792571801585] * 4 + [.07349304311636195] * 4 + [.042546020777081466] * 6) / 6
_p, _q = .10128650732345634, .47014206410511509
TRI = np.array([[1 / 3] * 3] + [[1 - 2 * _p if i == j else _p for j in range(3)] for i in range(3)] + [[1 - 2 * _q if i == j else _q for j in range(3)] for i in range(3)])
TRI_W = np.array([.225] + [.12593918054482715] * 3 + [.13239415278850618] * 3) / 2


def tri_shape(L: np.ndarray) -> np.ndarray:
    a, b, c = L.T
    return np.stack([a * (2 * a - 1), b * (2 * b - 1), c * (2 * c - 1), 4 * a * b, 4 * b * c, 4 * a * c], 1)


def tri_slopes(L: np.ndarray) -> np.ndarray:
    a, b, c = L.T
    o = np.zeros_like(a)
    d = np.stack([np.stack([4 * a - 1, o, o], 1), np.stack([o, 4 * b - 1, o], 1), np.stack([o, o, 4 * c - 1], 1),
                  np.stack([4 * b, 4 * a, o], 1), np.stack([o, 4 * c, 4 * b], 1), np.stack([4 * c, o, 4 * a], 1)], 1)
    return d[:, :, 1:] - d[:, :, :1]


@dataclass
class Piece:
    """One component's mesh where it is in the assembly."""
    id: str
    mesh: Tets
    R: np.ndarray
    p: np.ndarray
    modulus: float
    nu: float
    density: float              # t/mm³
    grows: float = 0.0          # per °C
    warm: float = 0.0           # °C above where it has no stress
    start: int = 0              # its first node
    first: int = 0              # its first tetrahedron

    @property
    def nodes(self) -> slice:
        return slice(self.start, self.start + len(self.mesh.nodes))

    @property
    def cells(self) -> slice:
        return slice(self.first, self.first + len(self.mesh.of))


@dataclass
class Bond:
    """Where two pieces touch: at each point, which nodes of either carry it and how much area it stands for."""
    a: int
    b: int
    of: np.ndarray              # point: 6 nodes of a, then 6 of b
    share: np.ndarray           # the same, + for a and - for b
    push: np.ndarray            # N/mm that one point carries for each mm the two sides part
    at: np.ndarray
    area: float
    gap: float


class Body:
    """All pieces as one set of equations."""

    def __init__(self, pieces: list[Piece]):
        n = e = 0
        for q in pieces:
            q.start, q.first = n, e
            n, e = n + len(q.mesh.nodes), e + len(q.mesh.of)
        self.pieces = pieces
        self.x = np.vstack([q.mesh.nodes @ q.R.T + q.p for q in pieces])
        self.of = np.vstack([q.mesh.of + q.start for q in pieces])
        self.whose = np.repeat(np.arange(len(pieces)), [len(q.mesh.of) for q in pieces])
        self.node_of = np.repeat(np.arange(len(pieces)), [len(q.mesh.nodes) for q in pieces])
        each = lambda f: np.array([f(q) for q in pieces])[self.whose]
        E, nu = each(lambda q: q.modulus), each(lambda q: q.nu)
        self.full = np.concatenate([np.ones(len(q.mesh.of)) if q.mesh.full is None else q.mesh.full for q in pieces])
        self.lam, self.mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        self.rho, self.hot = each(lambda q: q.density), each(lambda q: q.grows * q.warm)
        self.bonds: list[Bond] = []
        self.extra: list[tuple[np.ndarray, np.ndarray]] = []            # nodes and the mass each carries for something that isn't modelled
        self.n = n

    # ---- one tetrahedron after another

    def _parts(self, L, w, many=8000):
        """For groups of tetrahedra: which ones, the slopes of their functions at each point in mm⁻¹, and the volume each point stands for."""
        d = slopes(L)
        for s in range(0, len(self.of), many):
            k = slice(s, s + many)
            J = np.einsum("enj,gnk->egjk", self.x[self.of[k]], d)
            det = np.linalg.det(J)
            G = np.einsum("gnk,egkj->egnj", d, np.linalg.inv(J))
            yield k, G, np.abs(det) * w

    def _pairs(self):
        """Which pairs of nodes share a tetrahedron, and where each of its 100 goes."""
        if not hasattr(self, "_where"):
            key = (self.of[:, :, None].astype(np.int64) * self.n + self.of[:, None, :]).reshape(-1)
            one, where = np.unique(key, return_inverse=True)
            self._where = where.reshape(len(self.of), 100).astype(np.int32)
            self._col = (one % self.n).astype(np.int32)
            self._ptr = np.searchsorted(one, np.arange(self.n + 1, dtype=np.int64) * self.n).astype(np.int32)
        return self._where, self._ptr, self._col

    def stiffness(self):
        from scipy import sparse
        where, ptr, col = self._pairs()
        data = np.zeros((9, len(col)))
        for k, G, w in self._parts(BARY, np.full(4, 1 / 24)):
            g = G.reshape(len(G), 4, 30)
            S = np.matmul((g * w[:, :, None]).transpose(0, 2, 1), g).reshape(-1, 10, 3, 10, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 100, 3, 3)
            lam, mu = (self.lam[k] * self.full[k])[:, None], (self.mu[k] * self.full[k])[:, None]
            mid = mu * np.trace(S, axis1=2, axis2=3)
            i = where[k].ravel()
            for a in range(3):
                for b in range(3):
                    v = lam * S[:, :, a, b] + mu * S[:, :, b, a] + (mid if a == b else 0)
                    data[3 * a + b] += np.bincount(i, v.ravel(), len(col))
        K = sparse.bsr_matrix((data.T.reshape(-1, 3, 3), col, ptr), (3 * self.n,) * 2)
        if self.bonds:
            K = (K + sparse.kron(self._bonded(), sparse.identity(3), "bsr")).tobsr((3, 3))
        return K

    def _bonded(self):
        from scipy import sparse
        out = sparse.csr_matrix((self.n, self.n))
        for b in self.bonds:
            v = b.push[:, None, None] * b.share[:, :, None] * b.share[:, None, :]
            i, j = np.repeat(b.of, 12, 1).ravel(), np.tile(b.of, (1, 12)).ravel()
            out = out + sparse.csr_matrix((v.ravel(), (i, j)), (self.n, self.n))
        return out

    def mass(self):
        """The mass of each pair of nodes; the same along x, y and z."""
        from scipy import sparse
        where, ptr, col = self._pairs()
        N, data = shape(MANY), np.zeros(len(col))
        NN = (N[:, :, None] * N[:, None, :]).reshape(len(N), 100)
        for k, _, w in self._parts(MANY, MANY_W):
            data += np.bincount(where[k].ravel(), ((w * (self.rho[k] * self.full[k])[:, None]) @ NN).ravel(), len(col))
        M = sparse.csr_matrix((data, col, ptr), (self.n, self.n))
        if self.extra:
            M = M + sparse.diags(sum(np.bincount(i, m, self.n) for i, m in self.extra)).tocsr()
        return M

    def taut(self, s: np.ndarray):
        """What the stress already in it adds to its stiffness, for each pair of nodes. s: stress at each tetrahedron's four points."""
        from scipy import sparse
        where, ptr, col = self._pairs()
        data = np.zeros(len(col))
        for k, G, w in self._parts(BARY, np.full(4, 1 / 24)):
            v = np.einsum("eg,egia,egab,egjb->eij", w * self.full[k][:, None], G, _square(s[k]), G, optimize=True)
            data += np.bincount(where[k].ravel(), v.ravel(), len(col))
        return sparse.csr_matrix((data, col, ptr), (self.n, self.n))

    def heat(self) -> np.ndarray:
        """The pushes that make each piece as long as its temperature asks."""
        out = np.zeros((self.n, 3))
        if not self.hot.any():
            return out
        for k, G, w in self._parts(BARY, np.full(4, 1 / 24)):
            p = (3 * self.lam[k] + 2 * self.mu[k]) * self.hot[k] * self.full[k]
            f = np.einsum("eg,egnj->enj", w * p[:, None], G)
            for j in range(3):
                out[:, j] += np.bincount(self.of[k].ravel(), f[:, :, j].ravel(), self.n)
        return out

    def stress(self, u: np.ndarray, warm=True) -> np.ndarray:
        """Stress in MPa at the four points of each tetrahedron: xx yy zz xy yz zx."""
        out = np.empty((len(self.of), 4, 6))
        for k, G, _ in self._parts(BARY, np.ones(4)):
            H = np.einsum("egnj,eni->egij", G, u.reshape(-1, 3)[self.of[k]])
            e = np.stack([H[..., 0, 0], H[..., 1, 1], H[..., 2, 2], H[..., 0, 1] + H[..., 1, 0], H[..., 1, 2] + H[..., 2, 1], H[..., 2, 0] + H[..., 0, 2]], -1)
            if warm:
                e[..., :3] -= self.hot[k][:, None, None]
            lam, mu = self.lam[k][:, None, None], self.mu[k][:, None, None]
            out[k, :, :3] = lam * e[..., :3].sum(-1, keepdims=True) + 2 * mu * e[..., :3]
            out[k, :, 3:] = mu * e[..., 3:]
        return out

    def at_nodes(self, s: np.ndarray) -> np.ndarray:
        """The stress carried out to each node and averaged over the tetrahedra round it. Pieces don't share nodes, so nothing is averaged across a bond."""
        if not hasattr(self, "_heavy"):
            a, b, c, d = (self.x[self.of[:, i]] for i in range(4))
            self._heavy = np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) * self.full
            self._round = np.bincount(self.of.ravel(), np.repeat(self._heavy, 10), self.n)
        corner = np.einsum("cg,egk->eck", np.linalg.inv(BARY), s)
        all_ = np.concatenate([corner, (corner[:, SIDES[:, 0]] + corner[:, SIDES[:, 1]]) / 2], 1) * self._heavy[:, None, None]
        return np.stack([np.bincount(self.of.ravel(), all_[:, :, i].ravel(), self.n) for i in range(6)], 1) / np.maximum(self._round, 1e-300)[:, None]

    # ---- bonds

    def outside(self, k: int) -> np.ndarray:
        return self.pieces[k].mesh.skin + self.pieces[k].start

    def bond(self, a: int, b: int, reach: float) -> Bond | None:
        """Join two pieces wherever their skins face each other within reach. The one with the smaller triangles there says where."""
        from scipy.spatial import cKDTree
        F = [self.outside(a), self.outside(b)]
        box = [(self.x[f].min((0, 1)) - reach, self.x[f].max((0, 1)) + reach) for f in F]
        near = []
        for f, (low, high) in zip(F, box[::-1]):
            p = self.x[f[:, :3]]
            near.append(f[((p.max(1) >= low) & (p.min(1) <= high)).all(1)])
        if not len(near[0]) or not len(near[1]):
            return None
        size = [np.linalg.norm(self.x[f[:, 0]] - self.x[f[:, 1]], axis=1) for f in near]
        flip = np.median(size[1]) < np.median(size[0])
        if flip:
            near, size, a, b = near[::-1], size[::-1], b, a
        # each triangle is cut in 16, so that the rim of where they touch is followed closely
        cut = [np.array([[i, j], [i + 1, j], [i, j + 1]]) / 4 for i in range(4) for j in range(4 - i)] + [np.array([[i + 1, j], [i + 1, j + 1], [i, j + 1]]) / 4 for i in range(3) for j in range(3 - i)]
        L = np.vstack([np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]) @ c for c in cut])
        L = np.column_stack([1 - L.sum(1), L])
        N, D = tri_shape(L), tri_slopes(L)
        X = self.x[near[0]]
        x = np.einsum("gn,fni->fgi", N, X)
        way = np.cross(np.einsum("gn,fni->fgi", D[:, :, 0], X), np.einsum("gn,fni->fgi", D[:, :, 1], X))
        area = np.linalg.norm(way, axis=2)
        way = (way / np.maximum(area, 1e-30)[..., None]).reshape(-1, 3)
        q, area = x.reshape(-1, 3), area.reshape(-1) / 2 / len(L)
        T = self.x[near[1][:, :3]]
        other = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        other /= np.maximum(np.linalg.norm(other, axis=1, keepdims=True), 1e-30)
        many = min(16, len(T))
        k = cKDTree(T.mean(1)).query(q, many)[1].reshape(len(q), -1)
        at = _on_triangles(np.repeat(q, many, 0), T[k.ravel()]).reshape(len(q), many, 3)
        far = np.linalg.norm(at - q[:, None], axis=2) + np.where(np.einsum("qkj,qj->qk", other[k], way) < -.5, 0, 1e6)
        j, r = far.argmin(1), np.arange(len(q))
        hit = np.flatnonzero(far[r, j] <= reach)
        if not len(hit) or area[hit].sum() < 1e-6:
            return None
        at, tri = at[hit, j[hit]], k[hit, j[hit]]
        p0, p1, p2 = T[tri, 0], T[tri, 1], T[tri, 2]
        n = np.cross(p1 - p0, p2 - p0)
        nn = (n * n).sum(1)
        v, w = (np.cross(at - p0, p2 - p0) * n).sum(1) / nn, (np.cross(p1 - p0, at - p0) * n).sum(1) / nn
        M = tri_shape(np.stack([1 - v - w, v, w], 1))
        face = hit // len(L)
        soft = min(self.pieces[a].modulus, self.pieces[b].modulus)
        out = Bond(a, b, np.hstack([near[0][face], near[1][tri]]), np.hstack([N[hit % len(L)], -M]), area[hit] * STIFF * soft / size[0][face], q[hit], float(area[hit].sum()), float(np.median(far[hit, j[hit]])))
        self.bonds.append(out)
        return out

    def carried(self, b: Bond, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The force that piece b.a feels through a bond, and its turning effect about the middle of the bond, in N mm."""
        f = -b.push[:, None] * np.einsum("qn,qni->qi", b.share, u.reshape(-1, 3)[b.of])
        return f.sum(0), np.cross(b.at - b.at.mean(0), f).sum(0)


def _square(s: np.ndarray) -> np.ndarray:
    xx, yy, zz, xy, yz, zx = np.moveaxis(s, -1, 0)
    return np.stack([np.stack([xx, xy, zx], -1), np.stack([xy, yy, yz], -1), np.stack([zx, yz, zz], -1)], -2)


def mises(s: np.ndarray) -> np.ndarray:
    xx, yy, zz, xy, yz, zx = np.moveaxis(s, -1, 0)
    return np.sqrt(np.maximum(((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) / 2 + 3 * (xy ** 2 + yz ** 2 + zx ** 2), 0))


# ---- what holds it

class Held:
    """Which ways each node can't move, and how far it is moved instead."""

    def __init__(self, n: int):
        self.n, self.ways = n, {}

    def fix(self, node: int, way, much: float = 0.0):
        self.ways.setdefault(int(node), []).append((np.asarray(way, float), much))

    def settle(self):
        """For each held node a set of axes of its own, whose first ones are fixed. Two supports that ask for different things on one node are met as nearly as can be."""
        self.nodes = np.array(sorted(self.ways), int)
        self.axes = np.tile(np.eye(3), (len(self.nodes), 1, 1))
        self.fixed, self.value = np.zeros((self.n, 3), bool), np.zeros((self.n, 3))
        for k, node in enumerate(self.nodes.tolist()):
            A = np.array([w for w, _ in self.ways[node]])
            g = np.array([m for _, m in self.ways[node]])
            if (np.abs(A).max(1) > .9999999).all():        # along x, y or z: no need to turn anything
                for w, m in zip(A, g):
                    i = int(np.abs(w).argmax())
                    self.fixed[node, i], self.value[node, i] = True, m * np.sign(w[i])
                continue
            _, s, vt = np.linalg.svd(A)
            many = int((s > 1e-3 * s[0]).sum())
            self.axes[k] = vt.T
            self.fixed[node, :many] = True
            self.value[node, :many] = vt[:many] @ np.linalg.lstsq(A, g, 1e-3)[0]
        return self

    def turn(self):
        """From each node's own axes to x, y and z, or None if none are turned."""
        from scipy import sparse
        odd = np.abs(self.axes - np.eye(3)).max((1, 2)) > 0 if len(self.nodes) else np.zeros(0, bool)
        if not odd.any():
            return None
        data = np.tile(np.eye(3), (self.n, 1, 1))
        data[self.nodes[odd]] = self.axes[odd]
        return sparse.bsr_matrix((data, np.arange(self.n), np.arange(self.n + 1)), (3 * self.n,) * 2)


def loose(body: Body, held: Held) -> list[tuple[list[str], np.ndarray]]:
    """Groups of bonded pieces that nothing stops from moving, each with the ways it can: three shifts, then three turns about its middle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    # by corners rather than by piece, because one part can be several solids
    e = body.of[:, [0, 1, 0, 2, 0, 3]].reshape(-1, 2)
    link = [e] + [np.stack([np.repeat(b.of[:, 0], 11), b.of[:, 1:].ravel()], 1) for b in body.bonds]
    e = np.vstack(link)
    many, group = connected_components(coo_matrix((np.ones(len(e)), e.T), (body.n,) * 2), directed=False)
    group[body.of[:, 4:]] = group[body.of[:, :1]]
    out = []
    of = {}
    for node in held.ways:
        of.setdefault(int(group[node]), []).append(node)
    long = np.ptp(body.x, 0).max()
    for g in np.unique(group):
        mine = np.flatnonzero(group == g)
        mid = body.x[mine].mean(0)
        rows = [np.concatenate([w, np.cross((body.x[k] - mid) / long, w)]) for k in of.get(int(g), []) for w, _ in held.ways[k]]
        # six empty rows give all six directions even with few supports, without the huge square matrix that many would bring
        _, s, vt = np.linalg.svd(np.vstack([np.zeros((6, 6)), *rows]), full_matrices=False)
        rank = int((s > 1e-4 * max(s.max(), 1e-12)).sum()) if rows else 0
        if rank < 6:
            out.append((sorted({body.pieces[k].id for k in np.unique(body.node_of[mine])}), vt[rank:]))
    return out


# ---- solving

class Solver:
    """K x = f with some unknowns fixed. Small sets are solved in one go. Big ones step by step, each step helped by an exact answer on the corners alone."""

    def __init__(self, body: Body, K, held: Held):
        from scipy import sparse
        self.body, self.n = body, 3 * body.n
        self.T = held.turn()
        self.K = K if self.T is None else (self.T.T @ K @ self.T).tobsr((3, 3))
        self.free = (~held.fixed).reshape(-1)
        self.value = held.value.reshape(-1)
        self.steps = 0
        A = self._masked()
        if self.n <= DIRECT:
            self.exact, self.lu = True, _factor(A, body.x)
            return
        self.exact, self.A = False, A
        i = np.repeat(np.arange(len(A.indptr) - 1), np.diff(A.indptr))
        own = np.flatnonzero(i == A.indices)
        self.own = np.linalg.inv(A.data[own])
        P = _corners(body)
        P = sparse.kron(P, sparse.identity(3), "csr")
        if self.T is not None:
            P = (self.T.T @ P).tocsr()
        self.P = (sparse.diags(self.free.astype(float)) @ P).tocsr()
        C = (self.P.T @ (A @ self.P)).tocsr()
        d = C.diagonal()
        C = C + sparse.diags(np.where(d <= 1e-9 * d.mean(), d.mean(), d * 1e-10))
        corner = np.unique(body.of[:, :4])
        self.lu = _factor(C, body.x[corner])
        x = np.random.default_rng(0).normal(size=self.n)
        for _ in range(15):
            y = self._own(A @ x)
            top = np.linalg.norm(y) / np.linalg.norm(x)
            x = y / np.linalg.norm(y)
        self.top = top * 1.1

    def _masked(self):
        """K with a 1 in place of each fixed unknown."""
        K, free = self.K, self.free.reshape(-1, 3)
        row = np.repeat(np.arange(len(K.indptr) - 1), np.diff(K.indptr))
        data = K.data * free[row][:, :, None] * free[K.indices][:, None, :]
        own = np.flatnonzero(row == K.indices)
        level = np.einsum("kii->ki", K.data[own]).mean()
        for i in range(3):
            data[own, i, i] += np.where(free[:, i], 0, level)
        return type(K)((data, K.indices, K.indptr), K.shape)

    def _own(self, r):
        return np.einsum("kij,kj->ki", self.own, r.reshape(-1, 3)).reshape(-1)

    def _smooth(self, b, x=None):
        """Three Chebyshev steps, which take out what the corners can't show."""
        high, low = self.top, self.top / 12
        mid, half = (high + low) / 2, (high - low) / 2
        r = b if x is None else b - self.A @ x
        d = self._own(r) / mid
        x = d.copy() if x is None else x + d
        rho = half / mid
        for _ in range(2):
            r = b - self.A @ x
            new = 1 / (2 * mid / half - rho)
            d = new * rho * d + 2 * new / half * self._own(r)
            x, rho = x + d, new
        return x

    def _help(self, b):
        x = self._smooth(b)
        x = x + self.P @ self.lu(self.P.T @ (b - self.A @ x))
        return self._smooth(b, x)

    def inner(self, b: np.ndarray, tol=1e-9) -> np.ndarray:
        """Solve for the free unknowns; b must be 0 at the fixed ones."""
        if self.exact:
            return self.lu(b)
        x, r = np.zeros_like(b), b.copy()
        size = np.linalg.norm(b)
        if size == 0:
            return x
        z = self._help(r)
        p, rz = z.copy(), r @ z
        for k in range(1500):
            q = self.A @ p
            a = rz / (p @ q)
            x += a * p
            r -= a * q
            self.steps += 1
            if np.linalg.norm(r) < tol * size:
                break
            z = self._help(r)
            new = r @ z
            p = z + new / rz * p
            rz = new
        else:
            raise CommandError("the equations didn't settle; make the mesh coarser or leave out very soft or tiny parts")
        return x

    def __call__(self, f: np.ndarray, moved=True) -> np.ndarray:
        """How far each node moves under these forces, and under the given movements of its supports too if moved."""
        b = f.reshape(-1) if self.T is None else self.T.T @ f.reshape(-1)
        g = self.value if moved else np.zeros(self.n)
        b = np.where(self.free, b - (self.K @ g if g.any() else 0), 0)
        x = self.inner(b) + g
        return (x if self.T is None else self.T @ x).reshape(-1, 3)

    def pull(self, u: np.ndarray, f: np.ndarray) -> np.ndarray:
        """What the supports push with at each node."""
        x, b = (v.reshape(-1) if self.T is None else self.T.T @ v.reshape(-1) for v in (u, f))
        r = np.where(self.free, 0, self.K @ x - b)
        return (r if self.T is None else self.T @ r).reshape(-1, 3)


def _corners(body: Body):
    """From movements of the corners alone to those of every node."""
    from scipy import sparse
    corner = np.unique(body.of[:, :4])
    new = np.full(body.n, -1)
    new[corner] = np.arange(len(corner))
    mid, first = np.unique(body.of[:, 4:], return_index=True)
    e, k = first // 6, first % 6
    ends = np.stack([body.of[e, SIDES[k, 0]], body.of[e, SIDES[k, 1]]], 1)
    row = np.concatenate([corner, np.repeat(mid, 2)])
    col = np.concatenate([new[corner], new[ends].ravel()])
    return sparse.csr_matrix((np.concatenate([np.ones(len(corner)), np.full(2 * len(mid), .5)]), (row, col)), (body.n, len(corner)))


def _factor(A, x: np.ndarray):
    from scipy import sparse
    from scipy.sparse.linalg import splu

    from .stress import _order
    n = A.shape[0]
    # nearly equal coordinates are rounded into sheets, because the ordering cuts along those
    long = np.ptp(x, 0).max()
    order = _order(np.round(x / (long / max(round(len(x) ** (1 / 3) * 1.5), 8))), 60)
    dof = (order[:, None] * 3 + np.arange(3)).reshape(-1)
    at = np.empty(n, int)
    at[dof] = np.arange(n)
    C = sparse.coo_matrix(A)
    B = sparse.csc_matrix((C.data, (at[C.row], at[C.col])), (n, n))
    try:
        lu = splu(B, permc_spec="MMD_AT_PLUS_A" if n < 15000 else "NATURAL", diag_pivot_thresh=0, options={"SymmetricMode": True})
    except MemoryError:
        raise CommandError("there isn't enough free memory for this mesh; use mesh \"quick\", fewer parts, or close other programs") from None

    def solve(b):
        return lu.solve(b[dof])[at]
    solve.nnz = lu.nnz
    return solve


def free_memory() -> float:
    """Bytes that can still be used without swapping."""
    import os
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((k, ctypes.c_ulonglong) for k in ("total", "free", "page", "page_free", "virtual", "virtual_free", "more"))]
        s = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return float(s.free)
    except AttributeError:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))


# ---- vibration and buckling

def modes(body: Body, K, M, held: Held, many: int, free: bool) -> tuple[np.ndarray, np.ndarray, Solver]:
    """The slowest natural vibrations: each one's frequency in Hz, and its shape with a modal mass of 1 t."""
    from scipy import sparse
    from scipy.sparse.linalg import LinearOperator, eigsh
    M3 = sparse.kron(M, sparse.identity(3), "bsr")
    n = 3 * body.n
    shift = 0.0
    if free:        # something that isn't held also has vibrations of 0 Hz, which would stop the solver
        shift = 1e-7 * K.diagonal().sum() / M3.diagonal().sum()
    S = Solver(body, (K + shift * M3).tobsr((3, 3)) if shift else K, held)
    Mt = M3 if S.T is None else (S.T.T @ M3 @ S.T).tocsr()
    F = S.free
    low = np.flatnonzero(F)

    def up(x):
        out = np.zeros(n)
        out[low] = x
        return out
    m = LinearOperator((len(low),) * 2, matvec=lambda x: (Mt @ up(x.ravel()))[low], dtype=float)
    # one over each wanted value, so the slowest come out first; K takes the place of the mass
    inv = LinearOperator((len(low),) * 2, matvec=lambda x: S.inner(up(x.ravel()), 1e-10)[low], dtype=float)
    k = LinearOperator((len(low),) * 2, matvec=lambda x: ((S.K @ up(x.ravel()))[low]), dtype=float)
    many = min(many, len(low) - 2)
    v0 = np.random.default_rng(3).normal(size=len(low))
    value, x = eigsh(k, many, m, sigma=0, OPinv=inv, which="LM", v0=v0, ncv=min(max(2 * many + 8, 24), len(low)))
    order = np.argsort(value)
    value, x = value[order] - shift, x[:, order]
    out = np.zeros((n, many))
    out[low] = x
    if S.T is not None:
        out = S.T @ out
    return np.sqrt(np.maximum(value, 0)) / (2 * math.pi), out, S


def buckles(body: Body, S: Solver, taut, beyond=100.0, most=150) -> float | None:
    """How many times the load can grow before it buckles, or None if that is certainly more than beyond.
    Lanczos steps with the stiffness as the measure of length, which can stop as soon as either is plain."""
    def bent(x):
        v = x if S.T is None else S.T @ x
        v = -(taut @ v.reshape(-1, 3)).reshape(-1)
        return np.where(S.free, v if S.T is None else S.T.T @ v, 0)
    v = np.where(S.free, np.random.default_rng(3).normal(size=3 * body.n), 0)
    v = S.inner(v, 1e-8)        # smooth, as buckled shapes are
    Kv = np.where(S.free, S.K @ v, 0)
    size = math.sqrt(v @ Kv)
    V, KV, a, b = [v / size], [Kv / size], [], []
    top = off = 0.0
    for k in range(min(most, int(S.free.sum()))):
        w = S.inner(bent(V[-1]), 1e-10)
        a.append(float(w @ KV[-1]))
        for _ in range(2):
            w = w - np.array(V).T @ (np.array(KV) @ w)
        Kw = np.where(S.free, S.K @ w, 0)
        size = math.sqrt(max(w @ Kw, 0))
        value, x = np.linalg.eigh(np.diag(a) + np.diag(b, 1) + np.diag(b, -1))
        top, off = float(value[-1]), float(abs(size * x[-1, -1]))
        if size < 1e-12 * max(abs(value).max(), 1e-300) or (k > 8 and (off < 1e-4 * top or top + off < 1 / beyond)):
            break
        b.append(size)
        V.append(w / size)
        KV.append(Kw / size)
    top += off
    return 1 / top if top > 1 / beyond else None
