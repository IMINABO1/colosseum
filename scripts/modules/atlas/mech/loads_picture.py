"""A picture of a part under load: its shape as it bends, much exaggerated, coloured by stress or movement."""
from __future__ import annotations

import math

import numpy as np

from ..doc import CommandError
from ..draw.model_image import ANGLES, _spans

RAMP = np.array([[.17, .28, .62], [.16, .56, .73], [.42, .75, .50], [.93, .82, .30], [.93, .50, .20], [.75, .12, .15]])
SHOWN = .06         # how far the picture lets it bend, as a share of its size


def _colour(v: np.ndarray) -> np.ndarray:
    x = np.clip(v, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(x.astype(int), len(RAMP) - 2)
    return RAMP[i] + (x - i)[..., None] * (RAMP[i + 1] - RAMP[i])


def draw(seen: dict, path, what: str = "stress", angle: str = "iso", stretch: float | None = None, width: int = 1100) -> tuple[int, int, float]:
    """Draws one of the pictures that work_out returns. Gives its width and height, and how many times larger than life the bending is drawn."""
    from PIL import Image, ImageDraw, ImageFont
    if what not in seen:
        raise CommandError(f"there is a picture of {', '.join(seen)}")
    if angle not in ANGLES:
        raise CommandError(f"angle must be one of {', '.join(ANGLES)}")
    s = seen[what]
    x, u, v = s["x"].astype(float), s["u"].astype(float), s["v"].astype(float)
    size, most = float(np.ptp(x, 0).max()), float(np.linalg.norm(u, axis=1).max())
    if stretch is None:
        stretch = SHOWN * size / most if most > 0 else 0.0
        stretch = 1.0 if 1 > stretch > .2 else float(f"{stretch:.1g}")
    y = x + stretch * u
    f, piece = s["f"], np.repeat(s["piece"], 4)
    small = np.concatenate([f[:, [0, 3, 5]], f[:, [3, 1, 4]], f[:, [5, 4, 2]], f[:, [3, 4, 5]]], 1).reshape(-1, 3)
    az, el = (math.radians(a) for a in ANGLES[angle])
    fwd = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.array([-math.sin(az), math.cos(az), 0])
    up = np.cross(right, fwd)
    turn = np.stack([right, up, fwd], 1)
    P, still = y @ turn, x @ turn
    lo, hi = np.minimum(P.min(0), still.min(0))[:2], np.maximum(P.max(0), still.max(0))[:2]
    side = 190
    k = min((width - side - 60) / max(hi[0] - lo[0], 1e-6), 900 / max(hi[1] - lo[1], 1e-6))
    W, H = int((hi[0] - lo[0]) * k) + 60 + side, max(int((hi[1] - lo[1]) * k) + 60, 340)
    flat = lambda q: np.stack([(q[:, 0] - lo[0]) * k + 30, H - 30 - (q[:, 1] - lo[1]) * k, q[:, 2]], 1)
    X = flat(P)
    tri = y[small]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    light = np.array([-.35, -.55, .75])
    shade = .62 + .38 * np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
    # the scale ends at the marked place, so that a needle of stress beside a support doesn't turn all the rest blue
    top = float(v.max()) if s["mark"] is None else float(v[np.linalg.norm(s["x"] - s["mark"], axis=1).argmin()])
    top = top if top > 0 else max(float(v.max()), 1e-12)
    depth, img, own = np.full((H, W), 1e18), np.ones((H, W, 3)), np.full((H, W), -1)
    as_value = np.column_stack([X[:, :2], v / top])
    which = np.flatnonzero(n @ fwd < 0)
    for (i, at, z, on), (_, _, c, _) in zip(_spans(X, small, which, H, W), _spans(as_value, small, which, H, W)):
        hit = on & (z < depth[at])
        if hit.any():
            depth[at][hit] = z[hit]
            img[at][hit] = _colour(c[hit]) * shade[i]
            own[at][hit] = piece[i]
    edge = np.zeros((H, W), bool)
    edge[:-1] |= own[:-1] != own[1:]
    edge[:, :-1] |= own[:, :-1] != own[:, 1:]
    img[edge] *= .3
    pic = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(pic)
    try:
        font = ImageFont.load_default(15)
    except TypeError:
        font = ImageFont.load_default()
    dark = (40, 44, 52)
    left, high, low = W - side + 20, 60, min(H - 60, 420)
    for j in range(high, low):
        d.line([(left, j), (left + 22, j)], fill=tuple(int(c * 255) for c in _colour(np.array(1 - (j - high) / (low - high)))))
    head = s["what"] + (f", {s['unit']}" if s["unit"] else "")
    lines, line = [], ""
    for w in head.split():
        if d.textlength(f"{line} {w}", font=font) > side - 25 and line:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    for i, t in enumerate([*lines, line][:3]):
        d.text((left, 4 + 17 * i), t, fill=dark, font=font)
    for part in (1, .75, .5, .25, 0):
        text = f"{top * part:.3g}" + (" and up" if part == 1 and v.max() > 1.02 * top else "")
        d.text((left + 30, high + (1 - part) * (low - high) - 9), text, fill=dark, font=font)
    d.text((left, low + 12), "drawn as it is" if stretch == 1 else f"bending drawn\n{stretch:.3g} times larger" if stretch else "doesn't bend", fill=dark, font=font)
    if s["mark"] is not None:
        a, b, z = flat(((s["mark"] + stretch * s["mark_u"]).astype(float) @ turn)[None])[0]
        seen_ = 0 <= int(b) < H and 0 <= int(a) < W and z < depth[int(b), int(a)] + .01 * size
        d.ellipse([a - 9, b - 9, a + 9, b + 9], outline=dark if seen_ else (150, 150, 150), width=2)
        d.text((min(a + 12, W - side - 90), max(b - 24, 2)), f"{top:.3g} {s['unit']}" + ("" if seen_ else " (behind)"), fill=dark, font=font)
    pic.save(path)
    return W, H, stretch
