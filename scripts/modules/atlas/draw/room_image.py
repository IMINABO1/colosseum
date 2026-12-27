"""Pictures of a scanned room: from above with its things named, and as if looking in from two corners."""
from __future__ import annotations

import math

import numpy as np

from ..mech.room import CEILING, FLOOR, WALL, Room, _faces, spread

PAPER, INK, HERE = (247, 247, 245), (25, 25, 25), (214, 72, 20)
LIGHT = np.array([-.35, -.55, .75]) / np.linalg.norm([-.35, -.55, .75])


def _drawn(r: Room, keep: np.ndarray, axes: np.ndarray, size: tuple[int, int], just: np.ndarray | None = None):
    """The triangles as pixels. axes: right, up and towards the eye. Returns the picture and where a point lands in it. just: triangles to fill the picture with."""
    f = r.f[keep]
    q = r.v[(f if just is None else r.f[just]).reshape(-1)] @ axes.T
    low, high = q[:, :2].min(0), q[:, :2].max(0)
    (W, H), edge = size, 72
    k = min((W - 2 * edge) / max(high[0] - low[0], .05), (H - 2 * edge) / max(high[1] - low[1], .05))
    off = np.array([W / 2 - k * (low[0] + high[0]) / 2, H / 2 + k * (low[1] + high[1]) / 2])
    at = lambda p: (np.atleast_2d(p) @ axes.T)[:, :2] * [k, -k] + off
    p, of = spread(r.v, f, .55 / k)
    xy = at(p).astype(int)
    ok = ((xy >= 0) & (xy < [W, H])).all(1)
    xy, of, deep = xy[ok], of[ok], (p[ok] @ axes.T)[:, 2]
    order = np.argsort(deep)
    n = _faces(r.v, f)[0]
    n *= np.where(n @ axes[2] < 0, -1, 1)[:, None]
    shade = .6 + .4 * np.clip(n @ LIGHT, 0, 1)
    img = np.tile(np.array(PAPER, float), (H, W, 1))
    img[xy[order, 1], xy[order, 0]] = np.clip(r.colour[keep][of[order]] * shade[of[order], None], 0, 255)
    return img.astype(np.uint8), at


def picture(r: Room, out, wide: tuple[float, float] = (0, 0), look: str = ""):
    """Save the room to a file. wide: how large the design is, in m, to show where it stands. look: a thing to show close up instead."""
    from PIL import Image, ImageDraw

    from .display import _font
    n, _, middle = _faces(r.v, r.f)
    centre = (r.v.min(0) + r.v.max(0)) / 2
    tiles = []
    only = np.zeros(len(r.f), bool)
    if look:
        only[r.things[look].rows] = True
    for turn in (None, 225, 45):
        if turn is None:
            axes, keep = np.eye(3), r.label != CEILING
        else:
            a, b = math.radians(turn), math.radians(38)
            eye = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)])
            right = np.array([-math.sin(a), math.cos(a), 0])
            axes = np.stack([right, np.cross(eye, right), eye])
            between = (r.label == WALL) & (((middle - centre) @ [eye[0], eye[1], 0]) > 0) & (np.abs(n @ [eye[0], eye[1], 0]) > .2)
            keep = (r.label != CEILING) & ~between
        img, at = _drawn(r, only | (keep & (r.label == FLOOR)) if look else keep, axes, (900, 760), only if look else None)
        img = Image.fromarray(img)
        draw = ImageDraw.Draw(img)
        if turn is None and not look:
            _scale(draw, at, r, _font(15, False))
        a = math.radians(r.spec.get("turn", 0))
        way = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        half = np.maximum(np.array(wide) / 2, .03)
        spot = np.array([*(np.array(r.spec["at"]) / 1000), r.stands])
        flat = lambda c: spot + [*(np.array(c) * half @ way), 0]
        ring = [tuple(at(flat(c))[0]) for c in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        draw.line(ring, fill=HERE, width=3)
        draw.line([tuple(at(spot)[0]), tuple(at(flat((1.8, 0)))[0])], fill=HERE, width=3)
        for x in [r.things[look]] if look else r.things.values():
            q = at([[(x.low[0] + x.high[0]) / 2, (x.low[1] + x.high[1]) / 2, x.high[2]]])[0]
            box = draw.textbbox(tuple(q), x.id, font=_font(17, True), anchor="mm")
            draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(255, 255, 255), outline=INK)
            draw.text(tuple(q), x.id, fill=INK, font=_font(17, True), anchor="mm")
        tiles.append(img)
    sheet = Image.new("RGB", (900 * 3 + 20, 760), (255, 255, 255))
    for i, img in enumerate(tiles):
        sheet.paste(img, (i * 910, 0))
    sheet.save(out)


def _scale(draw, at, r: Room, font):
    """Marks every metre or half of one along two walls, in mm."""
    size = np.array(r.spec["size"][:2]) / 1000 * r.scale
    step = next(s for s in (.25, .5, 1, 2, 5, 10, 50) if size.max() / s < 9)
    for axis in (0, 1):
        for k in range(int(size[axis] / step) + 1):
            p = np.zeros(3)
            p[axis] = k * step
            x, y = at(p)[0]
            if axis:
                draw.line((x - 26, y, x - 18, y), fill=INK)
                draw.text((x - 28, y), f"{k * step * 1000:g}", fill=INK, font=font, anchor="rm")
            else:
                draw.line((x, y + 18, x, y + 26), fill=INK)
                draw.text((x, y + 28), f"{k * step * 1000:g}", fill=INK, font=font, anchor="mt")
