"""What a camera on a component sees, in the design or at a moment of a movement simulation."""
from __future__ import annotations

import math

import numpy as np

from ..doc import CommandError, get, numbers, real
from ..mech.model import Model, _mat, material, triangles
from .model_image import _spans

NEAR = 1.0                      # mm
SKY, FLOOR = (.80, .87, .94), ((.62, .62, .60), (.74, .74, .72))        # the floor has squares of 100 mm, so that distance and speed can be seen


def _scene(m: Model, data: dict, read, t: float | None):
    """The triangles of everything in mm, with their colours, and where each component is."""
    from ..mech.hardware import LOOK
    V, F, C, poses, n = [], [], [], {}, 0
    k = int(np.abs(np.asarray(read.more["at"]) - t).argmin()) if read else 0
    base = lambda c: (lambda spec: spec.get("color") or (LOOK.get(spec.get("library")) or material(c.material)[2:])[0])(data["parts"][c.part])

    def put(v, f, color, T):
        nonlocal n
        V.append(v @ T[:3, :3].T + T[:3, 3])
        F.append(f + n)
        C.append(np.tile(np.array(color[:3], float), (len(f), 1)))
        n += len(v)

    for c in m.components.values():
        T = read._pose(c.id)[k] if read else np.vstack([_mat(c.loc)[:3], [0, 0, 0, 1]])
        poses[c.id] = T
        if np.isfinite(T).all():
            for shape, color, _ in c.built.looks or [(c.built.solid, base(c), "")]:
                put(*triangles(shape, .15, .35), color, T)
    for name, piece in (read.more.get("pieces") or {}).items() if read else ():
        if name in read.more["frames"] and np.isfinite(T := read._pose(name)[k]).all():
            put(np.array(piece["v"]), np.array(piece["f"]), base(m.components[piece["of"]]), T)
    both = n        # from this corner on, seen from either side: a scan has only one skin
    if (r := _room(m, data, read, k)):
        room, T, moved = r
        rows = np.arange(len(room.f))
        for x, own in moved.items():
            mine = room.things[x].rows
            put(room.v * 1000, room.f[mine], (0, 0, 0), own)
            C[-1] = room.colour[mine] / 255
            rows = np.setdiff1d(rows, mine)
        put(room.v * 1000, room.f[rows], (0, 0, 0), T)
        C[-1] = room.colour[rows] / 255
    return np.vstack(V), np.vstack(F), np.vstack(C), poses, both


def _room(m, data, read, k: int):
    """The scanned room, where it is in mm, and where the things are that have been pushed."""
    from ..mech.motion import _turn, in_room
    from ..mech.room import Room
    if read:
        film = read.more.get("room")
        if not film:
            return None
        moved = {}
        for x, rows in film["things"].items():
            moved[x] = np.eye(4)
            moved[x][:3, :3], moved[x][:3, 3] = _turn(np.array(rows[k][3:])), rows[k][:3]
        return Room.of(data), np.array(film["at"]), moved
    if not (now := in_room(m, data)):
        return None
    T = now[1].copy()
    T[:3, 3] *= 1000
    return now[0], T, {}


def _clipped(P, F, C):
    """The triangles cut off where they come closer than the lens."""
    T = P[F]
    inside = T[:, :, 2] > NEAR
    whole, cut = inside.all(1), inside.any(1) & ~inside.all(1)
    out, colors, of = [T[whole]], [C[whole]], [np.flatnonzero(whole)]
    for i in np.flatnonzero(cut):
        poly = []
        for a, b in zip(T[i], np.roll(T[i], -1, 0)):
            if a[2] > NEAR:
                poly.append(a)
            if (a[2] > NEAR) != (b[2] > NEAR):
                poly.append(a + (b - a) * (NEAR - a[2]) / (b[2] - a[2]))
        tri = np.array([[poly[0], poly[j], poly[j + 1]] for j in range(1, len(poly) - 1)])
        out.append(tri)
        colors.append(np.repeat(C[i:i + 1], len(tri), 0))
        of.append(np.full(len(tri), i))
    return np.concatenate(out), np.concatenate(colors), np.concatenate(of)


def picture(design, on: str, at, facing, up=None, angle: float = 60, read=None, t: float | None = None, size=(640, 480)) -> np.ndarray:
    """What it sees, as rows of pixels with colours from 0 to 1. angle: how wide it sees, from left to right, in degrees."""
    angle = real(angle, "angle", least=5, most=170)
    m, data = (read.model, read.more["data"]) if read else (Model.of(design), design.data)
    get(m.components, on, "component")
    look, at = np.array(numbers(facing, 3, "facing"), float), np.array(numbers(at, 3, "at"), float)
    if np.linalg.norm(look) < 1e-9:
        raise CommandError("facing can't be zero")
    look /= np.linalg.norm(look)
    top = np.array(numbers(up, 3, "up"), float) if up is not None else np.array([0, 0, 1.]) if abs(look[2]) < .9 else np.array([0, 1., 0])
    right = np.cross(look, top)
    if np.linalg.norm(right) < 1e-6:
        raise CommandError("up can't point the same way as facing")
    right /= np.linalg.norm(right)
    V, F, C, poses, both = _scene(m, data, read, t)
    T = poses[on]
    if not np.isfinite(T).all():
        raise CommandError(f"{on} is in pieces at {t:g} s, so its camera is gone")
    eye, axes = T[:3, :3] @ at + T[:3, 3], np.stack([right, np.cross(right, look), look]) @ T[:3, :3].T
    (W, H), f = size, size[0] / 2 / math.tan(math.radians(angle) / 2)
    tri, colors, of = _clipped((V - eye) @ axes.T, F, C)
    world = V[F]
    normal = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    away = (F[:, 0] >= both) & (np.einsum("ij,ij->i", normal, world[:, 0] - eye) > 0)
    normal[away] *= -1
    light = np.array([-.35, -.55, .75])
    shade = .45 + .55 * np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)
    yy, xx = np.mgrid[0:H, 0:W]
    rays = np.stack([(xx + .5 - W / 2) / f, -(yy + .5 - H / 2) / f, np.ones((H, W))], -1) @ axes
    img, depth = np.tile(np.array(SKY), (H, W, 1)), np.zeros((H, W))        # depth is -1 / distance, which is what is even across a flat face
    ground = read.more.get("floor") if read and not read.more.get("room") else None
    if ground:
        n = np.array(ground[:3])
        down = rays @ n
        far = np.where(down < -1e-6, (ground[3] - eye @ n) / np.where(down < -1e-6, down, -1), np.inf)
        hit = np.isfinite(far) & (far > NEAR)
        spot = eye + rays[hit] * far[hit][:, None]
        squares = (np.floor(spot[:, 0] / 100) + np.floor(spot[:, 1] / 100)) % 2
        fade = np.clip(far[hit] / 5000, 0, 1)[:, None]
        img[hit] = np.where(squares[:, None] > 0, FLOOR[0], FLOOR[1]) * (1 - fade) + np.array(SKY) * fade
        depth[hit] = -1 / far[hit]
    z = tri[:, :, 2]
    X = np.stack([tri[:, :, 0] / z * f + W / 2, -tri[:, :, 1] / z * f + H / 2, -1 / z], -1).reshape(-1, 3)
    facing_it = np.einsum("ij,ij->i", normal[of], world[of, 0] - eye) < 0
    for i, at_, d, inside in _spans(X, np.arange(len(X)).reshape(-1, 3), np.flatnonzero(facing_it), H, W):
        hit = inside & (d < depth[at_])
        depth[at_][hit] = d[hit]
        img[at_][hit] = np.clip(colors[i] * .85 + .12, 0, 1) * shade[of[i]]
    return img


def save(images: list[np.ndarray], path):
    from PIL import Image
    gap = np.ones((images[0].shape[0], 6, 3))
    row = [x for im in images for x in (im, gap)][:-1]
    Image.fromarray((np.concatenate(row, 1) * 255).astype(np.uint8)).save(path)
