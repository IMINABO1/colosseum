"""Stress in one part under a set of forces, by finite elements on a grid of bricks.

The grid's lines run along the part's own flat faces, so a wall is as thick as it really is, and each brick can bend, so a
thin wall needs only one. A part that is free to move is held by its own inertia, as it is during a hit.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

CORNERS = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float)
SPOTS = np.vstack([np.eye(3), -np.eye(3), np.zeros((1, 3))])     # where stress is read in a brick: its faces and its middle


def _stiff(nu: float) -> np.ndarray:
    """Hooke's law for a Young's modulus of 1: xx yy zz xy yz zx."""
    a = 1 / ((1 + nu) * (1 - 2 * nu))
    D = np.diag([1 - nu] * 3 + [(1 - 2 * nu) / 2] * 3) * a
    D[:3, :3] += nu * a * (1 - np.eye(3))
    return D


def _strain(size, at) -> np.ndarray:
    """Strain at a spot from the 24 corner movements, then from 9 bending shapes inside the brick."""
    d = 2 / np.asarray(size, float)
    grown = 1 + CORNERS * at
    slope = np.stack([CORNERS[:, i] * grown[:, (i + 1) % 3] * grown[:, (i + 2) % 3] / 8 * d[i] for i in range(3)], 1)
    inner = np.diag(-2 * np.asarray(at, float) * d)
    B = np.zeros((6, 33))
    for k, (x, y, z) in enumerate(np.vstack([slope, inner])):
        B[:, 3 * k:3 * k + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
    return B


@lru_cache(4096)
def _brick(size: tuple[float, float, float], nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Stiffness of a brick, and what turns its corner movements into stress at each of SPOTS, for a Young's modulus of 1."""
    D, g = _stiff(nu), 3 ** -.5
    K = np.zeros((33, 33))
    for at in CORNERS * g:
        B = _strain(size, at)
        K += B.T @ D @ B * np.prod(size) / 8
    inner = -np.linalg.solve(K[24:, 24:], K[24:, :24])
    return K[:24, :24] + K[:24, 24:] @ inner, np.stack([D @ (B[:, :24] + B[:, 24:] @ inner) for B in (_strain(size, at) for at in SPOTS)])


def _lines(v, f, axis: int, low: float, high: float, step: float) -> np.ndarray:
    """Grid lines along one axis: through every large flat face across it, then as many more as `step` asks for."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(n, axis=1)
    flat = np.abs(n[:, axis]) > .999 * np.maximum(area, 1e-15)
    at, back = np.unique(np.round(v[f[flat, 0], axis], 3), return_inverse=True)
    size = np.bincount(back.reshape(-1), area[flat], len(at))
    kept = [low, high]
    for k in np.argsort(-size):
        if min(abs(at[k] - x) for x in kept) > step * .22:
            kept.append(at[k])
    kept = np.sort(kept)
    return np.concatenate([np.linspace(a, b, max(int(np.ceil((b - a) / step - .05)), 1) + 1)[:-1] for a, b in zip(kept, kept[1:])] + [[high]])


def _inside(rings: list[np.ndarray], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Which points of a grid are inside a cross-section, by counting its edges to the right of each."""
    a = np.vstack(rings)
    b = np.vstack([np.roll(r, -1, 0) for r in rings])
    up = (a[:, 1] > y[:, None]) != (b[:, 1] > y[:, None])
    out = np.zeros((len(x), len(y)), bool)
    for j in np.flatnonzero(up.any(1)):
        e = up[j]
        cross = np.sort(a[e, 0] + (y[j] - a[e, 1]) * (b[e, 0] - a[e, 0]) / (b[e, 1] - a[e, 1]))
        out[:, j] = np.searchsorted(cross, x) % 2 == 1
    return out


class Grid:
    """A part as bricks, in mm. full: how much of each brick is material."""

    def __init__(self, solid, bricks=5000):
        mesh = solid.to_mesh()
        v, f = mesh.vert_properties[:, :3].astype(float), mesh.tri_verts
        low, high = v.min(0), v.max(0)
        step = (solid.volume() / bricks) ** (1 / 3)
        thin = 2 * solid.volume() / solid.surface_area()
        for _ in range(5):
            self.lines = [_lines(v, f, i, low[i], high[i], max(step, thin * .5)) for i in range(3)]
            full = self._fill(solid)
            if (full > .1).sum() <= 1.35 * bricks:
                break
            step = max(step, thin * .5) * 1.25
        from scipy import ndimage
        named, count = ndimage.label(full > .1)
        if count > 1:
            sizes = np.bincount(named.ravel(), full.ravel(), count + 1)
            sizes[0] = 0
            full = np.where(sizes[named] == sizes.max(), full, 0)
        self.use(np.argwhere(full > .1), full[full > .1])

    def _fill(self, solid) -> np.ndarray:
        three = np.array([1, 3, 5]) / 6
        x, y = (np.concatenate([a + (b - a) * three for a, b in zip(n, n[1:])]) for n in self.lines[:2])
        out = np.zeros([len(n) - 1 for n in self.lines])
        for k, (a, b) in enumerate(zip(self.lines[2], self.lines[2][1:])):
            for t in (.25, .75):
                rings = [np.asarray(r, float) for r in solid.slice(a + (b - a) * t).to_polygons()]
                if rings:
                    out[:, :, k] += _inside(rings, x, y).reshape(len(x) // 3, 3, len(y) // 3, 3).mean((1, 3)) / 2
        return out

    def use(self, cells: np.ndarray, full: np.ndarray):
        self.cells, self.full = cells, full
        low = np.stack([self.lines[i][cells[:, i]] for i in range(3)], 1)
        high = np.stack([self.lines[i][cells[:, i] + 1] for i in range(3)], 1)
        self.size, self.middle = high - low, (low + high) / 2
        shape = np.array([len(n) for n in self.lines])
        corners = cells[:, None, :] + (CORNERS > 0).astype(int)
        flat = np.ravel_multi_index(np.moveaxis(corners, -1, 0), shape)
        used, where = np.unique(flat, return_inverse=True)
        self.nodes = np.stack([self.lines[i][k] for i, k in enumerate(np.unravel_index(used, shape))], 1)
        self.of = where.reshape(-1, 8)
        self.volume = self.size.prod(1) * full

    def part(self, keep: np.ndarray) -> "Grid":
        out = object.__new__(Grid)
        out.lines = self.lines
        out.use(self.cells[keep], self.full[keep])
        return out


class Stress:
    """A part's bricks with a material, ready to be loaded as often as needed. Newtons, mm and MPa."""

    def __init__(self, grid: Grid, modulus: float, nu: float):
        from scipy import sparse
        from scipy.sparse.linalg import splu
        self.grid, self.modulus = grid, modulus
        kinds, which = np.unique(np.round(grid.size, 3), axis=0, return_inverse=True)
        self.which = which.reshape(-1)
        made = [_brick(tuple(k), nu) for k in kinds]
        K = np.stack([m[0] for m in made])
        self.read = np.stack([m[1] for m in made])
        self.dof = (grid.of[:, :, None] * 3 + np.arange(3)).reshape(-1, 24)
        n = 3 * len(grid.nodes)
        values = K[self.which] * (modulus * grid.full)[:, None, None]
        order = _order(grid.nodes)
        self.at = np.empty(n, int)
        self.at[(order[:, None] * 3 + np.arange(3)).reshape(-1)] = np.arange(n)
        dof = self.at[self.dof]
        A = sparse.csc_matrix((values.ravel(), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), (n, n))
        # A whisper of ground under every node, because a free part has nothing else to stop it drifting away.
        self.solver = splu(A + sparse.identity(n) * A.diagonal().mean() * 1e-9, permc_spec="NATURAL", diag_pivot_thresh=0, options={"SymmetricMode": True})
        self.mass = np.bincount(grid.of.ravel(), np.repeat(grid.volume / 8, 8), len(grid.nodes))
        self.rigid = np.zeros((n, 6))
        middle = self.mass @ grid.nodes / self.mass.sum()
        r = grid.nodes - middle
        for i in range(3):
            self.rigid[i::3, i] = 1
            turn = np.cross(np.eye(3)[i], r)
            self.rigid[:, 3 + i] = turn.reshape(-1)
        self.heavy = self.rigid * np.repeat(self.mass, 3)[:, None]
        self.back = np.linalg.inv(self.rigid.T @ self.heavy)

    def spread(self, at: np.ndarray, force: np.ndarray, radius: float) -> np.ndarray:
        """Nodal forces for a force at a point, pressed onto the material within `radius` and keeping its turning effect as near as that allows."""
        d = np.linalg.norm(self.grid.nodes - at, axis=1)
        near = np.flatnonzero(d <= max(radius, d.min() * 1.001 + 1e-9))
        w = self.mass[near] * np.maximum(1 - d[near] / (d[near].max() * 1.5 + 1e-9), .1)
        out = np.zeros((len(d), 3))
        out[near] = np.outer(w / w.sum(), force)
        return out.reshape(-1)

    def solve(self, load: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How each node moves (mm), and the load once the part's own inertia balances it."""
        whole = load - self.heavy @ (self.back @ (self.rigid.T @ load))
        x = np.empty_like(whole)
        x[self.at] = whole
        u = self.solver.solve(x)[self.at]
        return u - self.rigid @ (self.back @ (self.heavy.T @ u)), whole

    def settle(self, lasting: np.ndarray) -> np.ndarray:
        """How each node moves (mm) when the material has stretched for good by this much: brick, spot, 3 x 3."""
        e = np.stack([lasting[..., i, i] for i in range(3)] + [2 * lasting[..., i, j] for i, j in ((0, 1), (1, 2), (2, 0))], -1)
        share = self.grid.size.prod(1) * self.grid.full * self.modulus / e.shape[1]
        push = np.einsum("nsij,nsi->nj", self.read[self.which], e) * share[:, None]
        return self.solve(np.bincount(self.dof.ravel(), push.ravel(), 3 * len(self.grid.nodes)))[0].reshape(-1, 3)

    def stress(self, u: np.ndarray) -> np.ndarray:
        """Stress tensors in MPa: brick, spot, 3 x 3."""
        s = np.einsum("nsij,nj->nsi", self.read[self.which], u[self.dof]) * self.modulus
        xx, yy, zz, xy, yz, zx = np.moveaxis(s, -1, 0)
        return np.stack([np.stack([xx, xy, zx], -1), np.stack([xy, yy, yz], -1), np.stack([zx, yz, zz], -1)], -2)


def _order(nodes: np.ndarray, least=60) -> np.ndarray:
    """Nested dissection: halve the part again and again and number each cut last, which keeps the solve small."""
    out = []

    def cut(k):
        if len(k) <= least:
            return [k]
        p = nodes[k]
        best = None
        for i in range(3):
            at, back, many = np.unique(p[:, i], return_inverse=True, return_counts=True)
            if len(at) < 3:
                continue
            below = np.cumsum(many) - many
            ok = np.flatnonzero((below > .3 * len(k)) & (below + many < .7 * len(k)))
            for j in (ok if len(ok) else [int(np.clip(np.searchsorted(below, len(k) / 2), 1, len(at) - 2))]):
                if best is None or many[j] < best[0]:
                    best = (many[j], back.reshape(-1), j)
        if best is None:
            return [k]
        _, back, j = best
        return [*cut(k[back < j]), *cut(k[back > j]), k[back == j]]

    for k in cut(np.arange(len(nodes))):
        out.append(k)
    return np.concatenate(out)


def principal(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The hardest pull at each place and the direction it pulls in."""
    value, way = np.linalg.eigh(s)
    return value[..., -1], way[..., -1]


def hardest(s: np.ndarray) -> np.ndarray:
    """The hardest pull in any direction, like principal but without the directions, which is much quicker."""
    mean = np.trace(s, axis1=-2, axis2=-1) / 3
    d = s - mean[..., None, None] * np.eye(3)
    size = np.sqrt(np.einsum("...ij,...ij->...", d, d) / 6)
    low = np.maximum(size, 1e-30)
    det = d[..., 0, 0] * (d[..., 1, 1] * d[..., 2, 2] - d[..., 1, 2] ** 2) - d[..., 0, 1] * (d[..., 0, 1] * d[..., 2, 2] - d[..., 1, 2] * d[..., 0, 2]) + \
        d[..., 0, 2] * (d[..., 0, 1] * d[..., 1, 2] - d[..., 1, 1] * d[..., 0, 2])
    return mean + 2 * size * np.cos(np.arccos(np.clip(det / (2 * low ** 3), -1, 1)) / 3)


def von_mises(s: np.ndarray) -> np.ndarray:
    d = s - np.trace(s, axis1=-2, axis2=-1)[..., None, None] / 3 * np.eye(3)
    return np.sqrt(1.5 * np.einsum("...ij,...ij->...", d, d))
