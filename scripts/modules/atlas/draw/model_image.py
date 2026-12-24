"""A shaded picture of the assembly without a GPU, so agents can look at what they built."""
from __future__ import annotations

import math

import numpy as np

from ..mech.model import Model, _mat, material, triangles

ANGLES = {"iso": (-55, 28), "back": (125, 28), "top": (-90, 89.9), "front": (-90, 0), "side": (0, 0), "under": (-55, -28)}


def render_model(design, path, angle="iso", explode=0.0, only="", hidden=(), width=1100):
    from PIL import Image
    from ..mech.hardware import LOOK
    m = Model.of(design)
    comps = m.find(only) if only else [c for c in m.components.values() if c.id not in hidden]
    if not comps:
        raise ValueError("every part is hidden" if m.components else "the assembly is empty")
    off = m.exploded() if explode else {}
    az, el = (math.radians(a) for a in ANGLES.get(angle, ANGLES["iso"]))
    fwd = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.array([-math.sin(az), math.cos(az), 0])
    up = np.cross(right, fwd)
    V, F, C = [], [], []
    n = 0
    for c in comps:
        spec = design.data["parts"][c.part]
        base = spec.get("color") or (LOOK.get(spec.get("library")) or material(c.material)[2:])[0]
        T = _mat(c.loc)
        shift = np.array(off.get(c.id, (0, 0, 0)), float) * explode
        for shape, color, _ in c.built.looks or [(c.built.solid, base, "")]:
            v, f = triangles(shape, .15, .35)
            V.append(v @ T[:, :3].T + T[:, 3] + shift)
            F.append(f + n)
            C.append(np.tile(np.array(color[:3], float), (len(f), 1)))
            n += len(v)
    V, F, C = np.vstack(V), np.vstack(F), np.vstack(C)
    P = np.stack([V @ right, V @ up, V @ fwd], 1)
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    k = (width - 60) / max(hi[0] - lo[0], (hi[1] - lo[1]) * 1.2, 1e-6)
    W, H = int((hi[0] - lo[0]) * k) + 60, int((hi[1] - lo[1]) * k) + 60
    X = np.stack([(P[:, 0] - lo[0]) * k + 30, H - 30 - (P[:, 1] - lo[1]) * k, P[:, 2]], 1)
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    light = np.array([-.35, -.55, .75])
    shade = .45 + .55 * np.clip(nrm @ (light / np.linalg.norm(light)), 0, 1)
    depth, img, ids = np.full((H, W), 1e18), np.ones((H, W, 3)), np.full((H, W), -1)
    face = np.round(nrm, 2) @ np.array([1, 37, 1009]) + np.round((nrm * tri[:, 0]).sum(1), 1) * 7
    for i in np.flatnonzero(nrm @ fwd < 1e-6):
        a, b, c = X[F[i]]
        x0, x1 = max(int(min(a[0], b[0], c[0])), 0), min(int(max(a[0], b[0], c[0])) + 2, W)
        y0, y1 = max(int(min(a[1], b[1], c[1])), 0), min(int(max(a[1], b[1], c[1])) + 2, H)
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-9 or x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        u = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / den
        w = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / den
        z = u * a[2] + w * b[2] + (1 - u - w) * c[2]
        hit = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (z < depth[y0:y1, x0:x1])
        depth[y0:y1, x0:x1][hit] = z[hit]
        img[y0:y1, x0:x1][hit] = np.clip(C[i] * .85 + .12, 0, 1) * shade[i]
        ids[y0:y1, x0:x1][hit] = hash(float(round(face[i], 1))) % 100003
    edge = np.zeros((H, W), bool)
    for ax in (0, 1):
        d = np.diff(ids, axis=ax) != 0
        s = [slice(None)] * 2
        s[ax] = slice(0, -1)
        edge[tuple(s)] |= d
    img[edge] *= .25
    Image.fromarray((img * 255).astype(np.uint8)).save(path)
    return W, H
