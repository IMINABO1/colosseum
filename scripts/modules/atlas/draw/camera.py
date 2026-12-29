"""What a camera on a component sees, in the design or at a moment of a movement simulation."""
from __future__ import annotations

import math

import numpy as np

from ..doc import CommandError, Design, get, numbers, real
from ..mech.model import Model, _mat, material, triangles
from .model_image import _spans

NEAR = 1.0                      # mm
SKY, FLOOR = (.80, .87, .94), ((.62, .62, .60), (.74, .74, .72))        # the floor has squares of 100 mm, so that distance and speed can be seen


def _colour(data: dict, c):
    from ..mech.hardware import LOOK
    spec = data["parts"][c.part]
    return spec.get("color") or (LOOK.get(spec.get("library")) or material(c.material)[2:])[0]


def _skins(data: dict, c) -> list[tuple]:
    """The triangles and colours of a component in its own axes."""
    return [(*triangles(shape, .15, .35), color) for shape, color, _ in c.built.looks or [(c.built.solid, _colour(data, c), "")]]


def _scene(m: Model, data: dict, read, t: float | None):
    """The triangles of everything in mm, with their colours, and where each component is."""
    V, F, C, poses, n = [], [], [], {}, 0
    k = int(np.abs(np.asarray(read.more["at"]) - t).argmin()) if read else 0

    def put(v, f, color, T):
        nonlocal n
        V.append(v @ T[:3, :3].T + T[:3, 3])
        F.append(f + n)
        C.append(np.tile(np.array(color[:3], float), (len(f), 1)))
        n += len(v)

    for c in m.components.values():
        T = read._pose(c.id)[k] if read else _still(c)
        poses[c.id] = T
        if np.isfinite(T).all():
            for v, f, color in _skins(data, c):
                put(v, f, color, T)
    for name, piece in (read.more.get("pieces") or {}).items() if read else ():
        if name in read.more["frames"] and np.isfinite(T := read._pose(name)[k]).all():
            put(np.array(piece["v"]), np.array(piece["f"]), _colour(data, m.components[piece["of"]]), T)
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
    at, own = np.array(numbers(at, 3, "at"), float), axes_of(facing, up)
    V, F, C, poses, both = _scene(m, data, read, t)
    T = poses[on]
    if not np.isfinite(T).all():
        raise CommandError(f"{on} is in pieces at {t:g} s, so its camera is gone")
    ground = read.more.get("floor") if read and not read.more.get("room") else None
    return _drawn(V, F, C, both, T[:3, :3] @ at + T[:3, 3], own @ T[:3, :3].T, angle, size, ground)


def axes_of(facing, up=None) -> np.ndarray:
    """Which ways are right, up and ahead in the picture, along the axes of what the camera is on."""
    look = np.array(numbers(facing, 3, "facing"), float)
    if np.linalg.norm(look) < 1e-9:
        raise CommandError("facing can't be zero")
    look /= np.linalg.norm(look)
    top = np.array(numbers(up, 3, "up"), float) if up is not None else np.array([0, 0, 1.]) if abs(look[2]) < .9 else np.array([0, 1., 0])
    right = np.cross(look, top)
    if np.linalg.norm(right) < 1e-6:
        raise CommandError("up can't point the same way as facing")
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(right, look), look])


def _drawn(V, F, C, both, eye, axes, angle, size, ground) -> np.ndarray:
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


class Eyes:
    """The cameras of the design's boards, as their programs see through them: while it moves, or standing still if nothing does."""

    def __init__(self, data: dict, run=None):
        self.data, self.run, self.skins = data, run, {}
        self.m = run.m if run else None

    def _where(self) -> dict[str, np.ndarray]:
        """Where each component and each piece that broke off is now, in mm."""
        run, out = self.run, {}
        if run is None:
            return {c.id: _still(c) for c in self.m.components.values()}
        for b, R, p in zip(run.bodies, run.turned, run.state[0]):
            for name, (Rx, px) in b.places.items():
                out[name] = _whole(R @ Rx, (R @ px + p) * 1000)
        return out

    def _skin(self, name: str):
        if name not in self.skins:
            if self.run and (piece := self.run.shapes.get(name)):
                self.skins[name] = [(np.array(piece["v"], float), np.array(piece["f"]), _colour(self.data, self.m.components[piece["of"]]))]
            else:
                self.skins[name] = _skins(self.data, self.m.components[name])
        return self.skins[name]

    def _lens(self, on: str, at: np.ndarray) -> np.ndarray | None:
        """Where the part is that the camera is on, or the piece of it that still has the camera."""
        if self.run is None:
            return _still(self.m.components[on])
        if (end := self.run._end(on, np.eye(3), at / 1000)) is None:
            return None
        i, R, p = end
        return _whole(self.run.turned[i] @ R, (self.run.turned[i] @ p + self.run.state[0][i]) * 1000 - self.run.turned[i] @ R @ at)

    def _room(self):
        from ..mech.motion import _turn, in_room
        if self.run is None:
            now = in_room(self.m, self.data)
            return now and (now[0], _whole(now[1][:3, :3], now[1][:3, 3] * 1000), {})
        scene = self.run.scene
        if scene is None:
            return None
        film = scene.film([(None,) * 7 + (scene.now(self.run.state),)], [0])
        return scene.room, np.array(film["at"]), {x: _whole(_turn(np.array(rows[0][3:])), np.array(rows[0][:3])) for x, rows in film["things"].items()}

    def picture(self, on: str, spec: dict, size) -> np.ndarray:
        """What a camera sees now, as rows of red, green and blue from 0 to 255. If the size has another shape than the camera, it is cut from the middle of the whole picture, as cameras do."""
        self.m = self.m or Model.of(Design.from_data(self.data))
        W, H = size
        at = np.array(spec["at"], float)
        T = self._lens(on, at) if on in self.m.components else None
        if T is None:
            return np.zeros((H, W, 3), np.uint8)
        whole_w, whole_h = spec["size"]
        half = math.tan(math.radians(spec["angle"]) / 2) * min(1.0, W / H * whole_h / whole_w)
        V, F, C, n = [], [], [], 0
        for name, own in self._where().items():
            for v, f, color in self._skin(name):
                V.append(v @ own[:3, :3].T + own[:3, 3])
                F.append(f + n)
                C.append(np.tile(np.array(color[:3], float), (len(f), 1)))
                n += len(v)
        both = n
        if (r := self._room()):
            room, place, moved = r
            rows = np.arange(len(room.f))
            for own, mine in [*((went, room.things[x].rows) for x, went in moved.items()), (place, None)]:
                rows = rows if mine is None else np.setdiff1d(rows, mine)
                V.append(room.v * 1000 @ own[:3, :3].T + own[:3, 3])
                F.append(room.f[rows if mine is None else mine] + n)
                C.append(room.colour[rows if mine is None else mine] / 255)
                n += len(room.v)
        run = self.run
        ground = [*run.tilt[:, 2], run.bottom * 1000] if run and run.around.floor and not run.scene else None
        img = _drawn(np.vstack(V), np.vstack(F), np.vstack(C), both, T[:3, :3] @ at + T[:3, 3], axes_of(spec["facing"], spec["up"]) @ T[:3, :3].T, math.degrees(2 * math.atan(half)), size, ground)
        return (img * 255 + .5).astype(np.uint8)


def _whole(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _still(c) -> np.ndarray:
    T = _mat(c.loc)
    return _whole(T[:, :3], T[:, 3])


def encoded(rgb: np.ndarray, kind: str, quality: int = 90) -> bytes:
    import io
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "PNG" if kind == "png" else "JPEG", **({} if kind == "png" else {"quality": quality}))
    return out.getvalue()


def save(images: list[np.ndarray], path):
    from PIL import Image
    gap = np.ones((images[0].shape[0], 6, 3))
    row = [x for im in images for x in (im, gap)][:-1]
    Image.fromarray((np.concatenate(row, 1) * 255).astype(np.uint8)).save(path)
