"""A shaded picture of the assembly without a GPU, so agents can look at what they built."""
from __future__ import annotations

import math

import numpy as np

from .. import view
from ..doc import CommandError
from ..mech.model import Model, _mat, material, triangles
from .closeup import framed

ANGLES = {"iso": (-55, 28), "back": (125, 28), "top": (-90, 89.9), "front": (-90, 0), "side": (0, 0), "under": (-55, -28)}
SEEN = .75      # share of a named part that must be in sight


def _spans(X, F, which, H, W):
    """Each triangle's patch of the picture: its number, where the patch is, how deep, and which pixels are on the triangle."""
    for i in which:
        a, b, c = X[F[i]]
        x0, x1 = max(int(min(a[0], b[0], c[0])), 0), min(int(max(a[0], b[0], c[0])) + 2, W)
        y0, y1 = max(int(min(a[1], b[1], c[1])), 0), min(int(max(a[1], b[1], c[1])) + 2, H)
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-9 or x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        u = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / den
        w = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / den
        yield i, (slice(y0, y1), slice(x0, x1)), u * a[2] + w * b[2] + (1 - u - w) * c[2], (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)


def _in_front(P, F, owner, facing, named, size=300) -> tuple[list[int], list[int]]:
    """Which components to leave out so the named ones can be seen, and which named ones are still hidden by other named ones."""
    own = np.unique(F[np.isin(owner, named)])
    lo, hi = P[own, :2].min(0), P[own, :2].max(0)
    k = size / max(*(hi - lo), 1e-6)
    W, H = (int(v) + 1 for v in (hi - lo) * k)
    X = np.column_stack([(P[:, :2] - lo) * k, P[:, 2]])
    T = X[F]
    near = facing & (T[:, :, :2].max(1) >= 0).all(1) & (T[:, :, 0].min(1) <= W) & (T[:, :, 1].min(1) <= H) & (T[:, :, 2].min(1) < P[own, 2].max())

    def depth(c):
        out = np.full((H, W), 1e18)
        for _, at, z, on in _spans(X, F, np.flatnonzero(near & (owner == c)), H, W):
            out[at] = np.where(on, np.minimum(out[at], z), out[at])
        return out
    mine = {c: depth(c) for c in named}
    front = np.min(list(mine.values()), 0)
    over = {c: depth(c) for c in np.unique(owner[near]) if c not in mine}
    gone, buried = [], []
    for c, z in mine.items():
        whole = z < 1e17
        shown = whole & (z <= front + .02)
        if shown.sum() < .25 * whole.sum():
            buried.append(c)
        covers = {o: shown & (zo < z - .02) for o, zo in over.items() if o not in gone}
        while covers and np.any(list(covers.values()), 0).sum() > (1 - SEEN) * shown.sum():
            worst = max(covers, key=lambda o: covers[o].sum())
            gone.append(worst)
            del covers[worst]
    return gone, buried


def render_model(design, path, angle="iso", explode=0.0, only="", hidden=(), width=1100, around=()):
    """Draw the assembly and return the picture's width and height.
    around: components, groups or patterns to look at closely. The rest is drawn paler, what hides them is left out, and a third value says in words what that was."""
    from PIL import Image
    from ..mech.hardware import LOOK
    if angle not in ANGLES:
        raise CommandError(f"angle must be one of {', '.join(ANGLES)}")
    m = Model.of(design)
    comps = m.find(only) if only else [c for c in m.components.values() if c.id not in hidden]
    asked = [around] if isinstance(around, str) else around
    around = view.pick(design.data, asked)
    if broken := [c for c in around if c not in m.components]:
        raise CommandError(f"{', '.join(broken)} can't be drawn, because the part doesn't build")
    comps += [m.components[c] for c in around if m.components[c] not in comps]
    if not comps:
        raise ValueError("every part is hidden" if m.components else "the assembly is empty")
    off = m.exploded() if explode else {}
    az, el = (math.radians(a) for a in ANGLES[angle])
    fwd = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.array([-math.sin(az), math.cos(az), 0])
    up = np.cross(right, fwd)
    V, F, C, owner = [], [], [], []
    n = 0
    for j, c in enumerate(comps):
        spec = design.data["parts"][c.part]
        base = spec.get("color") or (LOOK.get(spec.get("library")) or material(c.material)[2:])[0]
        T = _mat(c.loc)
        shift = np.array(off.get(c.id, (0, 0, 0)), float) * explode
        for shape, color, _ in c.built.looks or [(c.built.solid, base, "")]:
            v, f = triangles(shape, .15, .35)
            V.append(v @ T[:, :3].T + T[:, 3] + shift)
            F.append(f + n)
            C.append(np.tile(np.array(color[:3], float), (len(f), 1)))
            owner.append(np.full(len(f), j))
            n += len(v)
    if not explode and not only and design.data["wiring"].get("harness"):
        from ..harness import tubes
        for t in tubes(design, m):
            V.append(t["v"])
            F.append(t["f"] + n)
            C.append(np.tile(np.array(t["color"], float), (len(t["f"]), 1)))
            owner.append(np.full(len(t["f"]), len(comps)))
            n += len(t["v"])
    V, F, C = np.vstack(V), np.vstack(F), np.vstack(C)
    P = np.stack([V @ right, V @ up, V @ fwd], 1)
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    facing = nrm @ fwd < 1e-6
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    if around:
        owner = np.concatenate(owner)
        named = [j for j, c in enumerate(comps) if c.id in around]
        gone, buried = _in_front(P, F, owner, facing, named)
        gone = [j for j in gone if j < len(comps)]      # wires stay in sight
        facing &= ~np.isin(owner, gone)
        rest = ~np.isin(owner, named)
        pale = rest & (owner < len(comps))
        C[pale] = C[pale] * .4 + .6
        own = P[np.unique(F[~rest]), :2]
        size = float(max(np.ptp(own, 0)))
        box = framed((*own.min(0), *own.max(0)), .3 * size, 0, (*lo, *hi))
        lo, hi = np.array(box[:2]), np.array(box[2:])
    k = (width - 60) / max(hi[0] - lo[0], (hi[1] - lo[1]) * 1.2, 1e-6)
    W, H = int((hi[0] - lo[0]) * k) + 60, int((hi[1] - lo[1]) * k) + 60
    X = np.stack([(P[:, 0] - lo[0]) * k + 30, H - 30 - (P[:, 1] - lo[1]) * k, P[:, 2]], 1)
    light = np.array([-.35, -.55, .75])
    shade = .45 + .55 * np.clip(nrm @ (light / np.linalg.norm(light)), 0, 1)
    depth, img, ids, tri_at = np.full((H, W), 1e18), np.ones((H, W, 3)), np.full((H, W), -1), np.full((H, W), -1)
    part_of = np.concatenate(owner) if isinstance(owner, list) else owner
    face = np.round(nrm, 2) @ np.array([1, 37, 1009]) + np.round((nrm * tri[:, 0]).sum(1), 1) * 7
    for i, at, z, on in _spans(X, F, np.flatnonzero(facing), H, W):
        hit = on & (z < depth[at])
        depth[at][hit] = z[hit]
        img[at][hit] = np.clip(C[i] * .85 + .12, 0, 1) * shade[i]
        tri_at[at][hit] = i
        ids[at][hit] = hash(float(round(face[i], 1))) % 100003
    # A line belongs where two parts meet, a face turns sharply or one lies behind the other, not between the flat pieces of a round face.
    edge = np.zeros((H, W), bool)
    turned = np.stack([nrm @ right, nrm @ up, nrm @ fwd], 1)
    row, col = np.mgrid[0:H, 0:W]
    spots = np.stack([col / k, -row / k, np.where(tri_at >= 0, depth, 0)], 2)
    for ax in (0, 1):
        first, second = ([slice(None)] * 2 for _ in range(2))
        first[ax], second[ax] = slice(0, -1), slice(1, None)
        first, second = tuple(first), tuple(second)
        a, b = tri_at[first], tri_at[second]
        d = (ids[first] != ids[second]) & ((a < 0) != (b < 0))
        both = (a >= 0) & (b >= 0) & (ids[first] != ids[second])
        n, o, step = turned[a[both]], turned[b[both]], spots[second][both] - spots[first][both]
        apart = np.minimum(np.abs((n * step).sum(1)), np.abs((o * step).sum(1))) > 1.5 / k
        d[both] = apart | ((n * o).sum(1) < .9) | (part_of[a[both]] != part_of[b[both]])
        edge[first] |= d
    img[edge] *= .25
    Image.fromarray((img * 255).astype(np.uint8)).save(path)
    if not around:
        return W, H
    buried = [j for j in buried if comps[j].id in asked]       # inside a whole group, that is only to be expected
    some = lambda js: ", ".join(comps[j].id for j in js[:20]) + (f" and {len(js) - 20} more" if len(js) > 20 else "")
    return W, H, " ".join([f"Left out because they were in front: {some(gone)}."] * bool(gone) + [f"Still mostly hidden behind the other parts you named: {some(buried)}."] * bool(buried))
