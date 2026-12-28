"""A scanned place round the design: what in it is floor, wall or a thing of its own, what each thing weighs and how it grips, and where the design stands.

A scan has the shape and the look of a place. It can't tell what anything weighs or how slippery it is, so that is always said by somebody, and
kept with whether it was a guess. Nothing in a room can be pushed until its weight is known.
In here lengths are metres: x and y along the walls from the corner of the scan, z up from the floor. Commands and answers are in millimetres.
"""
from __future__ import annotations

import base64
import hashlib
import math
import zlib
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from ..doc import CommandError, Design, check_id, command, fresh_id, get, numbers, real

FLOOR, WALL, CEILING, REST, THING = 0, 1, 2, 3, 10      # what a triangle belongs to; from THING on, one number for each thing
UPS = {"x": [[0, 0, -1], [0, 1, 0], [1, 0, 0]], "y": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "z": np.eye(3), "-x": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], "-y": [[1, 0, 0], [0, 0, 1], [0, -1, 0]], "-z": [[1, 0, 0], [0, -1, 0], [0, 0, -1]]}
UNITS = {"m": 1.0, "cm": .01, "mm": .001, "ft": .3048, "in": .0254}
SMOOTH = 15.0           # mm: what lies this close to the floor is taken for the floor, because a phone's scan is about that rough
SPECK = .04             # m: loose bits smaller than this are errors in the scan more often than things
LEAST = .06
MOST_THINGS, MOST_TRIANGLES, MOST_BOXES = 60, 120_000, 400
STEP = .06              # m that the place has to go down before it counts as a drop
CELL = .05
SAFE = 1e-3             # m that something may reach into the room before it counts as standing inside it
WHOLE = ("walls", "floor")


# ---- triangles

def spread(v: np.ndarray, f: np.ndarray, step: float, most=6_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Points all over the triangles, no further apart than about step, and the triangle each is on."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    long = np.sqrt(np.maximum.reduce([((a - b) ** 2).sum(1), ((b - c) ** 2).sum(1), ((c - a) ** 2).sum(1)]))
    n = np.maximum(np.ceil(long / step).astype(int), 1)
    if (n * (n + 1) / 2).sum() > most:
        return spread(v, f, step * 1.4, most)
    out, of = [], []
    for k in np.unique(n):
        mine = np.flatnonzero(n == k)
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        ok = i + j < k
        s, t = (i[ok] + 1 / 3) / k, (j[ok] + 1 / 3) / k
        out.append((a[mine, None] + s[None, :, None] * (b - a)[mine, None] + t[None, :, None] * (c - a)[mine, None]).reshape(-1, 3))
        of.append(np.repeat(mine, ok.sum()))
    return np.concatenate(out), np.concatenate(of)


def _faces(v, f) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The direction, area and middle of each triangle."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    long = np.linalg.norm(n, axis=1)
    return n / np.maximum(long, 1e-15)[:, None], long / 2, v[f].mean(1)


# ---- reading a scan

def _up(v, f, metres: bool) -> str:
    """Rooms have more level surface than wall facing any one way. Scanning apps have Y or Z up."""
    if metres:
        return "y"
    n, area, _ = _faces(v, f)
    return max("yz", key=lambda k: area[np.abs(n[:, "xyz".index(k)]) > .95].sum())


def _level(v, f) -> tuple[np.ndarray, float]:
    """The turn that makes the floor level and moves nothing round z, and how high the floor is then."""
    n, area, middle = _faces(v, f)
    n = n * np.where(n[:, 2] < 0, -1, 1)[:, None]
    up = np.array([0, 0, 1.0])
    for wide in (30, 15, 8, 4, 4):
        near = n @ up > math.cos(math.radians(wide))
        if area[near].sum() < .2:
            raise CommandError("there is no floor in this scan: no level surface is large enough. If the scan lies on its side, say which way is up")
        up = (n[near] * area[near, None]).sum(0)
        up /= np.linalg.norm(up)
    for wide in (.08, .03, .02, .02):
        flat = n @ up > .93
        high = middle @ up
        lines = np.arange(high[flat].min() - .02, high[flat].max() + .03, .01)
        much = np.convolve(np.histogram(high[flat], lines, weights=area[flat])[0], np.ones(3), "same")
        first = int(np.argmax(much >= .25 * much.max()))
        first += int(np.argmax(much[first:first + 6]))      # up the side of the first peak
        near = flat & (np.abs(high - lines[first] - .005) < wide)
        p, w = middle[near], area[near]
        at = (p * w[:, None]).sum(0) / w.sum()
        if len(p) > 3:
            _, side = np.linalg.eigh(((p - at) * w[:, None]).T @ (p - at))
            fit = side[:, 0] * np.sign(side[2, 0] or 1)
            if fit @ up > math.cos(math.radians(8)) and np.linalg.eigvalsh(((p - at) * w[:, None]).T @ (p - at) / w.sum())[1] > .01:
                up = fit
    from .motion import _onto
    return _onto(up, np.array([0, 0, 1.0])), float(at @ up)


def _square(v, f) -> float:
    """How far round z the walls are from the axes, in radians."""
    n, area, _ = _faces(v, f)
    side = np.abs(n[:, 2]) < .25
    if not side.any():
        return 0.0
    way = np.arctan2(n[side, 1], n[side, 0]) % (math.pi / 2)
    much, edges = np.histogram(way, 90, (0, math.pi / 2), weights=area[side])
    best = edges[int(np.argmax(much + np.roll(much, 1) + np.roll(much, -1)))] + math.pi / 360
    off = (way - best + math.pi / 4) % (math.pi / 2) - math.pi / 4
    near = np.abs(off) < math.radians(4)
    best += float((off[near] * area[side][near]).sum() / area[side][near].sum())
    return (best + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _walls(n, area, middle, tall, high, free) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Upright planes that go up nearly as high as the room does: which triangles lie in each, its direction and how far along that it is."""
    out, left = [], free & (np.abs(n[:, 2]) < .3)
    way = np.arctan2(n[:, 1], n[:, 0]) % math.pi
    for _ in range(60):
        much = np.histogram(way[left], 90, (0, math.pi), weights=area[left])[0]
        if not len(much) or much.max() < .3:
            break
        turn = (int(much.argmax()) + .5) * math.pi / 90
        normal = np.array([math.cos(turn), math.sin(turn), 0])
        like = left & (np.abs(n @ normal) > math.cos(math.radians(20)))
        far = middle[like] @ normal
        lines = np.arange(far.min() - .02, far.max() + .04, .02)
        much = np.convolve(np.histogram(far, lines, weights=area[like])[0], np.ones(2), "same")
        k = int(much.argmax())
        near = like.copy()
        near[like] = np.abs(far - lines[k]) < .04
        if area[near].sum() < .3:
            left &= ~near
            left[np.flatnonzero(like)[:1]] = False
            continue
        if area[near].sum() > .6 and high[near].max() > .8 * tall:
            p, w = middle[near], area[near]
            for wide in (.04, .02):
                at = (p[:, :2] * w[:, None]).sum(0) / w.sum()
                _, side = np.linalg.eigh(((p[:, :2] - at) * w[:, None]).T @ (p[:, :2] - at))
                flat = np.abs((p[:, :2] - at) @ side[:, 0]) < wide
                p, w = p[flat], w[flat]
            out.append((near, np.array([*side[:, 0], 0]), float(at @ side[:, 0])))
        left &= ~near
    return out


def _sides(n, area, middle, wall, low, high) -> tuple[np.ndarray, np.ndarray]:
    """The room's outermost walls where there are any. The middle of a wall's points is far more exact than the outermost of them."""
    ends = [low.copy(), high.copy()]
    for axis in (0, 1):
        for end in ends:
            near = wall & (np.abs(n[:, axis]) > .8) & (np.abs(middle[:, axis] - end[axis]) < .1)
            if area[near].sum() > .5:
                order = np.argsort(middle[near, axis])
                much = np.cumsum(area[near][order])
                end[axis] = middle[near, axis][order][np.searchsorted(much, much[-1] / 2)]
    return ends[0], ends[1]


def _lumps(p, of, faces: int, size: float) -> np.ndarray:
    """A number for each triangle that is the same for all that hang together."""
    from scipy import ndimage
    low = p.min(0) - size
    shape = np.ceil((p.max(0) - low) / size).astype(int) + 2
    if np.prod(shape.astype(float)) > 8e7:
        return _lumps(p, of, faces, size * 1.3)
    at = tuple(((p - low) / size).astype(int).T)
    grid = np.zeros(shape, bool)
    grid[at] = True
    lump = ndimage.label(grid, np.ones((3, 3, 3)))[0][at]
    out = np.zeros(faces, int)
    out[of] = lump
    return out


def _flatten(v, f, close: float):
    """Make the flat level tops of a thing flat, where they are only rough because the scan is: a table, shelves, stairs. What is curved, such as a cushion, stays as it is."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n, area, middle = _faces(v, f)
    level = np.abs(n[:, 2]) > .8
    f, area, z = f[level], area[level], middle[level, 2]
    if not len(f):
        return
    # Each surface by itself, because a table's underside is close to its top.
    links = coo_matrix((np.ones(f.size), (f.ravel(), np.repeat(np.arange(len(f)), 3) + len(v))), shape=(len(v) + len(f),) * 2)
    of = connected_components(links, directed=False)[1][len(v):]
    much = np.bincount(of, area)
    for k in np.flatnonzero(much > .02):
        mine = np.flatnonzero(of == k)
        order = mine[np.argsort(z[mine])]
        top = z[order[min(np.searchsorted(np.cumsum(area[order]), much[k] / 2), len(order) - 1)]]
        if area[mine[np.abs(z[mine] - top) < close]].sum() > .8 * much[k]:
            own = np.unique(f[mine])
            v[own[np.abs(v[own, 2] - top) < 1.5 * close], 2] = top


def _fewer(v, f, label, colour) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """The same surfaces with fewer triangles, and how far they may have moved, in m. Corners are kept apart by what they belong to."""
    cell = 0.0
    while True:
        key = np.column_stack([np.repeat(label, 3), np.round(v[f.reshape(-1)] / (cell or 1e-5)).astype(np.int64)])
        _, same = np.unique(key, axis=0, return_inverse=True)
        same = same.reshape(-1)
        count = np.bincount(same)
        corners = np.stack([np.bincount(same, v[f.reshape(-1), i]) / count for i in range(3)], 1)
        g = same.reshape(-1, 3)
        ok = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 2] != g[:, 0])
        rows = np.flatnonzero(ok)
        rows = rows[np.unique(np.sort(g[ok], 1), axis=0, return_index=True)[1]]
        if len(rows) <= MOST_TRIANGLES:
            used, g = np.unique(g[rows], return_inverse=True)
            return corners[used], g.reshape(-1, 3), label[rows], colour[rows], cell * .87
        cell = max(cell * 1.3, .006)


def survey(scan, name: str, unit: str = "", up: str = "", smooth: float = SMOOTH) -> tuple[dict, str, list[str]]:
    """Make a room of a scan: what the design keeps of it, its triangles packed, and what to know about it."""
    if unit and unit not in UNITS:
        raise CommandError(f"unit must be one of {', '.join(UNITS)}, not {unit!r}")
    if up and up not in UPS:
        raise CommandError(f"up must be one of {', '.join(UPS)}, not {up!r}")
    smooth = real(smooth, "smooth", least=1, most=100)
    v, f, notes = scan.corners, scan.triangles, []
    known_unit, known_up = unit, up
    up = up or _up(v, f, scan.metres)
    v = v @ np.array(UPS[up], float).T
    if not unit:
        unit = "m"
        if not scan.metres:
            tall = float(np.ptp(np.percentile(v[f].reshape(-1, 3)[:, 2], [1, 99])))
            unit = next((u for u in ("m", "cm", "mm") if 1.2 <= tall * UNITS[u] <= 4.5), None)
            if unit is None:
                wide = float(np.ptp(v[f].reshape(-1, 3), 0).max())
                unit = next((u for u in ("m", "cm", "mm") if .5 <= wide * UNITS[u] <= 60), "m")
    v = v * UNITS[unit]
    if (wide := float(np.ptp(v, 0).max())) > 300 or wide < .2:
        raise CommandError(f"the scan would be {wide:.3g} m across, so its unit isn't {unit}. Say which unit it is in")
    if not scan.metres and not (known_unit and known_up):
        notes.append(f"The file doesn't say its unit or which way is up. It was taken as {unit} with {up.upper()} up; check a length that you know.")

    turn, floor = _level(v, f)
    lean = math.degrees(math.acos(min(turn[2, 2], 1)))
    v = v @ turn.T - [0, 0, floor]
    if lean > 1:
        notes.append(f"The floor leaned {lean:.1f}° in the scan and was made level. If the real floor slopes, set how it leans in the surroundings.")
    a = _square(v, f)
    v = v @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]).T

    close = smooth / 1000
    n, area, middle = _faces(v, f)
    p, of = spread(v, f, .025)
    heights = v[f][:, :, 2]
    label = np.full(len(f), -1)
    label[(np.abs(heights) < close).all(1)] = FLOOR
    if not (label == FLOOR).any():
        raise CommandError("there is no floor in this scan that is smooth enough. Give a larger smooth")
    tall = float(np.percentile(p[:, 2], 99.5))
    top = (label < 0) & (np.abs(n[:, 2]) > .8) & (middle[:, 2] > tall - .15)
    if tall > 1.8 and area[top].sum() > .1 * area[label == FLOOR].sum():
        label[top] = CEILING
        tall = float(np.median(middle[top, 2]))
    planes = _walls(n, area, middle, tall, heights.max(1), label < 0)
    for mine, way, far in planes:
        label[mine] = WALL
        own = np.unique(f[mine])
        off = v[own] @ way - far
        flat = np.abs(off) < close
        v[own[flat]] -= off[flat, None] * way
    # A wall as a whole says far better than its triangles do how the room is turned.
    off = np.array([(math.atan2(way[1], way[0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4 for _, way, _ in planes])
    much = np.array([area[mine].sum() for mine, *_ in planes])
    if (true := np.abs(off) < math.radians(3)).any():
        a = float((off[true] * much[true]).sum() / much[true].sum())
        v = v @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]).T
    p, of = spread(v, f, .025)
    n, area, middle = _faces(v, f)
    low, high = _sides(n, area, middle, label == WALL, np.percentile(p[:, :2], .05, 0), np.percentile(p[:, :2], 99.95, 0))
    shift = np.array([*low, 0])
    v, p, middle = v - shift, p - shift, middle - shift

    rest = np.flatnonzero(label < 0)
    if len(rest):
        q, own = spread(v, f[rest], .015)
        lump = _lumps(q, own, len(rest), .03)
        kinds, lump = np.unique(lump, return_inverse=True)
        lows, highs = np.full((len(kinds), 3), np.inf), np.full((len(kinds), 3), -np.inf)
        np.minimum.at(lows, lump, v[f[rest]].min(1))
        np.maximum.at(highs, lump, v[f[rest]].max(1))
        size, much = highs - lows, np.bincount(lump, area[rest])
        speck = size.max(1) < SPECK
        steep = np.bincount(lump, area[rest] * (np.abs(n[rest, 2]) < .8)) > .1 * much
        rough = ~steep & (highs[:, 2] < 2 * close) & (lows[:, 2] > -2 * close) & (size[:, :2].max(1) < .3)       # a dent or bump in the floor
        speck &= ~rough
        things = [k for k in np.argsort(-much) if size[k].max() >= LEAST and much[k] > .005 and not speck[k] and not rough[k]][:MOST_THINGS]
        number = np.full(len(kinds), REST)
        number[things] = THING + np.arange(len(things))
        number[speck], number[rough] = -2, FLOOR
        label[rest] = number[lump]
        if few := int(speck.sum()):
            notes.append(f"{few} loose speck{'s' * (few > 1)} smaller than {SPECK * 1000:.0f} mm {'were' if few > 1 else 'was'} left out as errors in the scan.")
    # Floors look up, ceilings down and outer walls into the room, whichever way round the file has them.
    around = (label == FLOOR) & (area > 0)
    wrong = (label == FLOOR) & (n[:, 2] < 0) | (label == CEILING) & (n[:, 2] > 0)
    for mine, *_ in planes:
        mine = mine & (label == WALL)
        if not mine.any():
            continue
        way = _faces(v, f[mine])[0]
        way = way[np.argmax(area[mine])]
        at = float((middle[mine] @ way * area[mine]).sum() / area[mine].sum())
        front = area[around & (middle @ way > at)].sum() / area[around].sum()
        if not .1 < front < .9:
            wrong |= mine & ((n @ way > 0) == (front < .5))
    f = np.where(wrong[:, None], f[:, ::-1], f)
    f, label, colour = f[label >= 0], label[label >= 0], scan.colours[label >= 0]
    was = len(f)
    v, f, label, colour, moved = _fewer(v, f, label, colour)
    flat = np.zeros(len(v), bool)
    flat[f[label == FLOOR]] = True
    v[flat, 2] = 0
    v[~flat & (np.abs(v[:, 2]) < 1.5 * close), 2] = -.005        # what stands on the floor reaches down to it
    for k in np.unique(label[label >= REST]):
        _flatten(v, f[label == k], close)
    if moved:
        notes.append(f"The scan was simplified from {was:,} to {len(f):,} triangles, which moves surfaces by up to {moved * 1000:.0f} mm.")

    text = _packed(v, f, label, colour)
    key = f"room:{hashlib.sha1(text.encode()).hexdigest()[:12]}"
    room = {"scan": key, "file": name, "size": [round(float(x) * 1000) for x in (*(high - low), tall)], "smooth": smooth, "scale": 1.0, "turn": 0.0, "walls": {}, "floor": {},
            "things": {f"thing_{k - THING + 1}": {"of": [int(k)]} for k in np.unique(label) if k >= THING}}
    got = Room(room, text)
    room["at"] = [round(x * 1000) for x in got.open_spot()[0]]
    if got.drops.any():
        notes.append(f"The floor has {got.drops.sum() * CELL ** 2:.2g} m² where it goes down, such as stairs. Things can fall there.")
    notes.append(f"Whatever is lower than {smooth:g} mm, such as a door sill, a thin rug or a cable, was taken for floor, and walls are as flat. A phone's scan is usually right to 1 or 2%.")
    return room, text, notes


def _packed(v, f, label, colour) -> str:
    """Text of about ten letters for each triangle. Corners are kept to .1 mm."""
    v = np.round(v * 1e4).astype(np.int64)
    planes = lambda a: np.ascontiguousarray(a, "<i4").reshape(-1, 1).view(np.uint8).reshape(-1, 4).T.tobytes()
    step = lambda a: np.diff(a, axis=0, prepend=np.zeros((1, a.shape[1]), a.dtype))
    head = np.array([len(v), len(f)], "<i4").tobytes()
    return base64.b64encode(zlib.compress(head + planes(step(v)) + planes(step(f)) + label.astype("<i2").tobytes() + colour.astype(np.uint8).tobytes(), 9)).decode()


@lru_cache(4)
def _unpacked(text: str):
    raw = zlib.decompress(base64.b64decode(text))
    n, m = np.frombuffer(raw, "<i4", 2)
    at = 8

    def planes(rows):
        nonlocal at
        a = np.frombuffer(raw, np.uint8, rows * 12, at).reshape(4, -1).T
        at += rows * 12
        return np.cumsum(np.ascontiguousarray(a).view("<i4").reshape(-1, 3).astype(np.int64), 0)
    v, f = planes(n) / 1e4, planes(m)
    label = np.frombuffer(raw, "<i2", m, at).astype(int)
    colour = np.frombuffer(raw, np.uint8, m * 3, at + 2 * m).reshape(-1, 3)
    return v, f, label, colour


# ---- the room as it is used

@dataclass
class Thing:
    id: str
    spec: dict
    rows: np.ndarray            # its triangles
    low: np.ndarray
    high: np.ndarray

    @property
    def moves(self) -> bool:
        return bool(self.spec.get("mass_kg")) and self.spec.get("moves", True)

    @property
    def material(self) -> str:
        return self.spec.get("material", "unknown")


@dataclass
class Loose:
    """A thing that can be pushed, as the engine needs it: in m and kg, in the room's axes."""
    mass: float
    centre: np.ndarray
    axes: np.ndarray
    inertia: np.ndarray
    boxes: list[np.ndarray]


class Blocked(CommandError):
    """The design can't stand where it is put."""


class Room:
    def __init__(self, spec: dict, text: str):
        self.spec, self.scale = spec, spec.get("scale", 1.0)
        v, self.f, self.label, self.colour = _unpacked(text)
        self.v = v * self.scale
        self.smooth = spec["smooth"] / 1000

    @classmethod
    def of(cls, data: dict) -> Room | None:
        spec = data.get("room")
        if not spec:
            return None
        text = data.get("solids", {}).get(spec["scan"])
        if text is None:
            raise CommandError("the scan of the room is missing from this design. Bring the room in again")
        return cls(spec, text)

    @cached_property
    def things(self) -> dict[str, Thing]:
        out = {}
        middle = self.v[self.f][:, :, 2].mean(1)
        for k, spec in self.spec["things"].items():
            mine = np.isin(self.label, spec["of"])
            low, high = spec.get("from"), spec.get("to")
            mine &= (middle >= low / 1000 * self.scale if low is not None else True) & (middle < high / 1000 * self.scale if high is not None else True)
            rows = np.flatnonzero(mine)
            if len(rows):
                p = self.v[self.f[rows]].reshape(-1, 3)
                out[k] = Thing(k, spec, rows, np.maximum(p.min(0), [-np.inf, -np.inf, 0 if p[:, 2].min() > -STEP else -np.inf]), p.max(0))
        return out

    @cached_property
    def points(self) -> tuple[np.ndarray, np.ndarray]:
        return spread(self.v, self.f, .02)

    @cached_property
    def _grid(self):
        """The corner of a grid of cells over the whole floor, and which cells have floor, and which only something lower."""
        from scipy import ndimage
        p, of = self.points
        low = np.floor(p[:, :2].min(0) / CELL) * CELL
        size = np.ceil((p[:, :2].max(0) - low) / CELL).astype(int) + 1
        cell = ((p[:, :2] - low) / CELL).astype(int)
        has, under = np.zeros(size, bool), np.zeros(size, bool)
        floor = self.label[of] == FLOOR
        has[tuple(cell[floor].T)] = True
        deep = (p[:, 2] < -STEP) & ~floor
        under[tuple(cell[deep].T)] = True
        under &= ~has
        lumps, n = ndimage.label(ndimage.binary_closing(under, np.ones((3, 3))) & ~has)
        big = np.flatnonzero(np.bincount(lumps.ravel())[1:] * CELL ** 2 > .02) + 1 if n else []
        return low, has, np.isin(lumps, big)

    @property
    def drops(self) -> np.ndarray:
        return self._grid[2]

    def closed_in(self, tall: float) -> dict[str, np.ndarray]:
        """The cells inside each thing that a design this tall can't be in. A scan has only the outside of a cupboard."""
        from scipy import ndimage
        low, has, _ = self._grid
        p, of = self.points
        cell = ((p[:, :2] - low) / CELL).astype(int)
        up = (p[:, 2] > self.smooth) & (p[:, 2] < tall)
        wall = np.zeros(has.shape, bool)
        wall[tuple(cell[up & (self.label[of] == WALL)].T)] = True
        out = {}
        for k, x in self.things.items():
            mine = up & np.isin(of, x.rows)
            if mine.any():
                a, b = np.maximum(cell[mine].min(0) - 2, 0), cell[mine].max(0) + 3
                s = tuple(slice(i, j) for i, j in zip(a, b))
                ring = np.zeros(has.shape, bool)
                ring[tuple(cell[mine].T)] = True
                out[k] = np.zeros(has.shape, bool)
                out[k][s] = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(ring[s] | wall[s], 2), np.ones((3, 3))))[2:-2, 2:-2] & ~wall[s]
        return out

    def open_spot(self, near=None, wide: float = 0, tall: float = 1.0) -> tuple[np.ndarray, float]:
        """The middle of the largest open bit of floor, or the nearest to a place that has this much room round it, and how far it is from there to anything."""
        from scipy import ndimage
        low, has, drops = self._grid
        p, of = self.points
        busy = (self.label[of] != FLOOR) & (p[:, 2] > self.smooth) & (p[:, 2] < tall)
        cell = ((p[busy, :2] - low) / CELL).astype(int)
        free = ndimage.binary_closing(np.pad(has, 6), np.ones((9, 9)))[6:-6, 6:-6] & ~drops
        free[tuple(cell.T)] = False
        for closed in self.closed_in(tall).values():
            free &= ~closed
        far = ndimage.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * CELL
        at = np.stack(np.meshgrid(*(np.arange(k) for k in has.shape), indexing="ij"), -1) * CELL + low + CELL / 2
        if near is not None and (fits := far > wide + CELL).any():
            away = np.where(fits, np.linalg.norm(at - near, axis=-1), np.inf)
            k = np.unravel_index(away.argmin(), away.shape)
        else:
            k = np.unravel_index(far.argmax(), far.shape)
        return at[k], float(far[k])

    def covers(self, p: np.ndarray) -> np.ndarray:
        """Whether each place on the floor, in m, is inside what was scanned."""
        from scipy import ndimage
        low, has, _ = self._grid
        q, _ = self.points
        seen = np.zeros(has.shape, bool)
        seen[tuple(((q[:, :2] - low) / CELL).astype(int).T)] = True
        seen = np.pad(ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(seen, 6), np.ones((9, 9)))), 1)
        at = np.clip(((np.asarray(p)[:, :2] - low) / CELL).astype(int) + 7, 0, np.array(seen.shape) - 1)
        return seen[tuple(at.T)]

    def level_at(self, id: str, at) -> float:
        """How high the top of a thing is at a place, in m."""
        x = get(self.things, id, "thing")
        n, area, middle = _faces(self.v, self.f[x.rows])
        p, of = spread(self.v, self.f[x.rows], .02)
        near = (np.abs(n[of, 2]) > .8) & (np.linalg.norm(p[:, :2] - np.asarray(at)[:2], axis=1) < .15)
        if not near.any():
            raise Blocked(f"{id} has no level top at {at[0] * 1000:.0f}, {at[1] * 1000:.0f} mm")
        z = np.sort(p[near, 2])
        top = z[z > z[-1] - 2 * self.smooth]
        return float(np.median(top))

    @property
    def stands(self) -> float:
        """How high above the floor the design stands."""
        return self.level_at(self.spec["on"], np.array(self.spec["at"]) / 1000) if self.spec.get("on") else 0.0

    def matrix(self, base: np.ndarray, tilt: np.ndarray, turn: float | None = None) -> np.ndarray:
        """From the room's axes to the design's, in m. base: the middle of the design's foot, tilt: how the floor leans."""
        a = -math.radians(self.spec.get("turn", 0) if turn is None else turn)
        T = np.eye(4)
        T[:3, :3] = tilt @ np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        T[:3, 3] = base - T[:3, :3] @ np.array([*(np.array(self.spec["at"]) / 1000), self.stands])
        return T

    def names(self) -> list[str]:
        """What each number of the tags from fixed() is called."""
        return ["the floor", "the wall", "the ceiling", "something in the room", *self.things]

    def surfaces(self, other: dict = {}) -> list[tuple | None]:
        """What each of names() is made of and how it grips, as motion._meet takes it. None for the floor. other: as in motion.simulate."""
        walls = self.spec["walls"].get("material", "plaster")
        same, things = (None, None, None, other.get("grip", {}).get("walls", 1.0)), other.get("thing_grip", {})
        return [None, (walls, *same), (walls, *same), ("unknown", None, None, None, 1.0), *((x.material, x.spec.get("friction"), x.spec.get("bounce"), x.spec.get("rest_friction"), things.get(k, 1.0)) for k, x in self.things.items())]

    def fixed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Everything that stays where it is: corners, triangles and which of names() each belongs to. The floor is only in it where it has drops."""
        keep, tag = self.label != FLOOR, np.minimum(self.label, REST)
        for i, x in enumerate(self.things.values()):
            tag[x.rows] = REST + 1 + i
            keep[x.rows] = not x.moves
        v, f, tag = self.v.copy(), self.f[keep], tag[keep]
        if on := self.spec.get("on"):
            # A top that the design stands on is as smooth as the floor is taken to be.
            high = self.stands
            top = np.unique(self.f[self.things[on].rows][np.abs(_faces(self.v, self.f[self.things[on].rows])[0][:, 2]) > .8])
            v[top[np.abs(v[top, 2] - high) < self.smooth], 2] = high
        if self.drops.any():
            floor = self._floor()
            f, tag, v = np.vstack([f, floor[1] + len(v)]), np.concatenate([tag, np.zeros(len(floor[1]), int)]), np.vstack([v, floor[0]])
        used, f = np.unique(f, return_inverse=True)
        return v[used], f.reshape(-1, 3), tag

    def _floor(self) -> tuple[np.ndarray, np.ndarray]:
        """The floor without its drops, as triangles that share their corners."""
        low, _, drops = self._grid
        wide = np.pad(drops, 1)
        lines = []
        for axis in (0, 1):
            edge = np.flatnonzero((np.diff(wide.astype(int), axis=axis) != 0).any(1 - axis))
            lines.append(np.unique(np.concatenate([[low[axis] - 30], low[axis] + edge * CELL, [low[axis] + drops.shape[axis] * CELL + 30]])))
        x, y = lines
        corners = np.stack([*(a.ravel() for a in np.meshgrid(x, y, indexing="ij")), np.zeros(len(x) * len(y))], 1)
        i, j = (a.ravel() for a in np.meshgrid(np.arange(len(x) - 1), np.arange(len(y) - 1), indexing="ij"))
        mid = np.stack([(x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2], 1)
        cell = np.floor((mid - low) / CELL).astype(int)
        inside = ((cell >= 0) & (cell < drops.shape)).all(1)
        open_ = np.zeros(len(i), bool)
        open_[inside] = drops[tuple(cell[inside].T)]
        i, j = i[~open_], j[~open_]
        at = lambda a, b: a * len(y) + b
        return corners, np.concatenate([np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1)], 1), np.stack([at(i, j), at(i + 1, j + 1), at(i, j + 1)], 1)])

    def loose(self, id: str) -> Loose:
        """A thing that can be pushed, as boxes. Its weight is taken to be spread evenly over the surface that was scanned."""
        x = self.things[id]
        v = self.v.copy()
        v[:, 2] = np.maximum(v[:, 2], 0) if x.low[2] >= 0 else v[:, 2]
        size = float(np.clip((x.high - x.low).max() / 40, .01, .03))
        while True:
            p, _ = spread(v, self.f[x.rows], size / 2.5)
            turn = _narrowest(p[:, :2])
            boxes = _boxes(p @ turn, size)
            if len(boxes) <= MOST_BOXES:
                break
            size *= 1.3
        centre = p.mean(0)
        r = p - centre
        mass = float(x.spec["mass_kg"])
        inertia, axes = np.linalg.eigh(mass * ((r ** 2).sum() * np.eye(3) - r.T @ r) / len(r) + mass * size ** 2 / 12 * np.eye(3))
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
        return Loose(mass, centre, axes, inertia, [b @ turn.T for b in boxes])


def _narrowest(p: np.ndarray) -> np.ndarray:
    """The axes, as columns, in which a shape seen from above fits the smallest rectangle."""
    from scipy.spatial import ConvexHull, QhullError
    try:
        q = p[ConvexHull(p).vertices]
    except QhullError:
        return np.eye(3)
    side = np.roll(q, -1, 0) - q
    a = np.arctan2(side[:, 1], side[:, 0])
    turns = np.stack([np.stack([np.cos(a), -np.sin(a)], 1), np.stack([np.sin(a), np.cos(a)], 1)], 1)
    best = turns[np.prod(np.ptp(np.einsum("ki,nij->nkj", q, turns), 1), 1).argmin()]
    out = np.eye(3)
    out[:2, :2] = best
    return out


def _boxes(p: np.ndarray, size: float) -> list[np.ndarray]:
    """Boxes that together cover the points, as eight corners each. Outer sides are where the points end, not where the grid does."""
    low = p.min(0) - size * .01
    at = ((p - low) / size).astype(int)
    grid = np.zeros(at.max(0) + 3, bool)         # with an empty layer all round
    grid[tuple((at + 1).T)] = True
    left, number, ends = grid.copy(), np.full(grid.shape, -1), []
    for i, j, k in np.argwhere(grid):
        if not left[i, j, k]:
            continue
        a, b = [i, j, k], [i + 1, j + 1, k + 1]
        for axis in (0, 1, 2):
            while True:
                s = [slice(x, y) for x, y in zip(a, b)]
                s[axis] = slice(b[axis], b[axis] + 1)
                if not left[tuple(s)].all():
                    break
                b[axis] += 1
        s = tuple(slice(x, y) for x, y in zip(a, b))
        left[s], number[s] = False, len(ends)
        ends.append((a, b))
    mine = number[tuple((at + 1).T)]
    lows, highs = np.full((len(ends), 3), np.inf), np.full((len(ends), 3), -np.inf)
    np.minimum.at(lows, mine, p)
    np.maximum.at(highs, mine, p)
    out = []
    for n, (a, b) in enumerate(ends):
        lo, hi = low + (np.array(a) - 1) * size, low + (np.array(b) - 1) * size
        for axis in (0, 1, 2):
            for end, line in ((0, a[axis] - 1), (1, b[axis])):
                s = [slice(x, y) for x, y in zip(a, b)]
                s[axis] = line
                if not grid[tuple(s)].all():        # partly bare, so it ends where its points do
                    (hi if end else lo)[axis] = (highs if end else lows)[n, axis]
        thin = np.maximum(.006 - (hi - lo), 0) / 2
        # A top grows down into the thing, so that it stays as high as it is. An underside, with the top close above it, grows up, and so does what lies on the ground.
        under = grid[a[0]:b[0], a[1]:b[1], b[2] + 1:b[2] + 1 + math.ceil(.05 / size)].any(2).mean() > .5 or lo[2] - 2 * thin[2] < low[2]
        out.append(np.array([[x, y, z] for x in (lo[0] - thin[0], hi[0] + thin[0]) for y in (lo[1] - thin[1], hi[1] + thin[1]) for z in ((lo[2], hi[2] + 2 * thin[2]) if under else (lo[2] - 2 * thin[2], hi[2]))]))
    return out


def inside(hulls: list[np.ndarray], v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Which triangles reach into any of these convex shapes by more than a hair."""
    from scipy.spatial import ConvexHull, QhullError
    hit, t = np.zeros(len(f), bool), v[f]
    low, high = t.min(1), t.max(1)
    for h in hulls:
        near = np.flatnonzero(((low < h.max(0) - SAFE) & (high > h.min(0) + SAFE)).all(1) & ~hit)
        if not len(near):
            continue
        try:
            sides = np.unique(np.round(ConvexHull(h).equations, 9), axis=0)
        except QhullError:
            continue
        for i in near:
            poly = t[i]
            for *n, d in sides:
                far = poly @ n + d + SAFE
                if (far < 0).all():
                    continue
                nxt, then = np.roll(poly, -1, 0), np.roll(far, -1)
                out = []
                for a, b, x, y in zip(poly, nxt, far, then):
                    if x < 0:
                        out.append(a)
                    if (x < 0) != (y < 0):
                        out.append(a + (b - a) * x / (x - y))
                poly = np.array(out)
                if len(poly) < 3:
                    break
            hit[i] = len(poly) >= 3
    return hit


class Scene:
    """The room in one run of the physics, in the design's axes."""

    def __init__(self, room: Room, foot: np.ndarray, tilt: np.ndarray, unit: float, surfaces: list, floor: int, other: dict = {}):
        from .engine import Ground
        self.room, self.names, self.T = room, room.names(), room.matrix(foot, tilt)
        self.up, self.low = tilt[:, 2], float(self.T[:3, 3] @ tilt[:, 2])
        v, f, self.tag = room.fixed()
        self.v, self.f = v @ self.T[:3, :3].T + self.T[:3, 3], f
        kinds, of = room.surfaces(other), []
        for k in kinds:
            if k and k not in surfaces:
                surfaces.append(k)
            of.append(surfaces.index(k) if k else floor)
        self.surface = np.array(of)
        self.made_of = [k[0] if k else None for k in kinds]
        self.drops = bool(room.drops.any())
        self.moving = [k for k, x in room.things.items() if x.moves]
        self.loose = [room.loose(k) for k in self.moving]
        self.mass = np.array([x.mass for x in self.loose])
        self.start = [(self.T[:3, :3] @ x.axes, self.T[:3, :3] @ x.centre + self.T[:3, 3]) for x in self.loose]
        self.last, self.first, self.at, self.floor = None, 0, -1, surfaces[floor][0]
        self.ground = Ground(self.v, self.f, self.surface[self.tag], unit) if len(self.f) else None

    def close(self):
        if self.ground:
            self.ground.close()

    def clear(self, hulls: list[np.ndarray], ends: np.ndarray):
        """Refuse a place where the design would stand inside something."""
        room = self.room
        rows = room.label != FLOOR
        v = room.v @ self.T[:3, :3].T + self.T[:3, 3]
        solid = np.zeros(len(room.f), bool)
        solid[np.flatnonzero(rows)[inside(hulls, v, room.f[rows])]] = True
        here = (np.vstack(hulls) - self.T[:3, 3]) @ self.T[:3, :3] if hulls else np.zeros((0, 3))
        if len(here):
            low, has, _ = room._grid
            for k, closed in room.closed_in(float(here[:, 2].max())).items():
                at = np.array([(h.mean(0) - self.T[:3, 3]) @ self.T[:3, :3] for h in hulls])
                cell = ((at[:, :2] - low) / CELL).astype(int)
                cell = cell[((cell >= 0) & (cell < has.shape)).all(1) & (at[:, 2] < room.things[k].high[2])]
                if closed[tuple(cell.T)].any():
                    solid[room.things[k].rows] = True
        if on := room.spec.get("on"):
            solid[room.things[on].rows] = False
        if not solid.any():
            return
        tag = np.minimum(room.label, REST)
        for i, x in enumerate(room.things.values()):
            tag[x.rows] = REST + 1 + i
        names = [self.names[k] for k in np.unique(tag[solid])]
        spot, far = room.open_spot(np.array(room.spec["at"]) / 1000, float(np.linalg.norm(np.ptp(ends[:, :2], 0)) / 2), float(np.ptp(ends[:, 2])))
        raise Blocked(f"the design would start inside {' and '.join(names[:3])}. Move it with place_in_room, for example to [{spot[0] * 1000:.0f}, {spot[1] * 1000:.0f}], where {far * 1000:.0f} mm all round is free")

    def enter(self, world, first: int) -> int:
        """Put the room in a world, its loose things first. Returns which body the fixed part is."""
        from .motion import _pose
        self.first = first
        for i, x in enumerate(self.loose):
            hulls = [(b - x.centre) @ x.axes for b in x.boxes]
            R, p = self.start[i]
            pose = _pose(R, p) if self.last is None else self.last[i][:7]
            world.body(x.mass, x.inertia, pose, hulls, [self.surface[self.names.index(self.moving[i])]] * len(hulls))
            if self.last is not None:
                world.velocity(first + i, self.last[i][7:10], self.last[i][10:])
        self.at = world.stand(self.ground, np.array([0, 0, 0, 0, 0, 0, 1.0])) if self.ground else -1
        return self.at

    def tidy(self):
        """Put everything back where it was scanned."""
        self.last = None

    def now(self, state) -> np.ndarray:
        """Where each loose thing is and how it moves. Remembered, for when the world has to be put together anew."""
        self.last = np.hstack([x[self.first:self.first + len(self.loose)] for x in state])
        return self.last

    def tags(self, who: np.ndarray, at: int) -> np.ndarray:
        """Which part of the room each contact is with, or 0."""
        out = np.zeros(len(who), int)
        for body, piece in ((0, 2), (1, 3)):
            mine = who[:, body] == at
            out[mine] = self.tag[who[mine, piece]]
        return out

    def called(self, body: int, piece: int) -> str:
        return self.moving[body - self.first] if self.first <= body < self.first + len(self.moving) else self.names[self.tag[piece]]

    def meets(self, body: int, piece: int, celsius: float):
        """What is hit there: what it is made of, and 1 / its mass if it can be pushed away."""
        from .matter import matter
        i = body - self.first
        loose = 0 <= i < len(self.moving)
        kind = self.names.index(self.moving[i]) if loose else int(self.tag[piece])
        return matter(self.made_of[kind], celsius), 1 / self.mass[i] if loose else 0.0

    # ---- what came of it

    def _way(self, log) -> tuple[np.ndarray, np.ndarray]:
        """The turn and place of each loose thing against where it was scanned, at each moment."""
        from .motion import _turn
        rows = np.array([r[7] for r in log]).reshape(len(log), len(self.loose), 13)
        R = _turn(rows[:, :, 3:7])
        return np.stack([R[:, i] @ self.start[i][0].T for i in range(len(self.loose))], 1) if self.loose else R, rows

    def film(self, log, pick) -> dict:
        """For playing: where the room is, and each thing that moved at each frame, as an origin in mm and a quaternion for its shape in the room's axes."""
        from .motion import _quat
        T = self.T.copy()
        T[:3, 3] *= 1000
        out = {"at": np.round(T, 6).tolist(), "things": {}}
        turn, rows = self._way([log[i] for i in pick])
        for i, k in enumerate(self.moving):
            at = rows[:, i, :3] + np.einsum("nij,j->ni", turn[:, i], self.T[:3, 3] - self.start[i][1])
            if np.linalg.norm(rows[:, i, :3] - self.start[i][1], axis=1).max() < .001 and np.abs(turn[:, i] - np.eye(3)).max() < .005:
                continue
            q = _quat(turn[:, i] @ self.T[:3, :3])
            out["things"][k] = np.hstack([np.round(at * 1000, 3), np.round(q, 6)]).tolist()
        return out

    def trace(self, log, what: str, id: str) -> np.ndarray:
        turn, rows = self._way(log)
        i = self.moving.index(id)
        if what in "xyz":
            return rows[:, i, "xyz".index(what)]
        if what == "tilt":
            return self._lean(turn[:, i])
        return np.linalg.norm(rows[:, i, 7:10] if what == "speed" else rows[:, i, 10:], axis=1)

    def _lean(self, turn) -> np.ndarray:
        return np.degrees(np.arccos(np.clip(np.einsum("nij,j,i->n", turn, self.up, self.up), -1, 1)))

    def story(self, log, touches: dict, way: np.ndarray | None, main: str | None) -> tuple[list[str], list[str]]:
        from ..elec.library import fmt
        from .motion import _tips
        over, notes, s = [], [], self.room.spec
        met = {x for names in touches for x in names} & {*self.names}
        notes.append(f"It is in the scan {s['file']}, starting at {s['at'][0]:g}, {s['at'][1]:g} mm" + (f" on {s['on']}." if s.get("on") else "."))
        turn, rows = self._way(log)
        ts = np.array([r[0] for r in log])
        for i, k in enumerate(self.moving):
            far = float(np.linalg.norm(rows[-1, i, :3] - rows[0, i, :3])) * 1000
            lean = self._lean(turn[:, i])
            if lean[-1] > 45:
                over.append(f"{k} falls over {fmt(_tips(ts, lean), 's')} in.")
            elif k in met and far > 2:
                notes.append(f"{k} is pushed {far:.0f} mm.")
        if way is not None:
            high = way @ self.up - self.low
            if self.drops and (gone := np.flatnonzero(high < -STEP / 2)).size:
                over.append(f"{main} goes down where the floor ends, {ts[gone[0]]:.2g} s in.")
            here = (way - self.T[:3, 3]) @ self.T[:3, :3]
            inside_ = self.room.covers(here)
            if inside_[0] and not inside_.all():
                over.append(f"{main} leaves the scanned part of the room after {ts[int(np.argmin(inside_))]:.2g} s. Past there nothing is known, and the floor just goes on.")
        stiff = [k for k, x in self.room.things.items() if k in met and not x.spec.get("mass_kg") and x.spec.get("moves") is not False]
        if stiff:
            notes.append(f"{' and '.join(stiff[:4])} can't be pushed, because nobody said what {'they weigh' if len(stiff) > 1 else 'it weighs'}.")
        words = {"mass_kg": "weight", "material": "material", "friction": "grip", "rest_friction": "grip", "bounce": "bounce"}
        guesses = [f"the {words[g]} of {k}" for k, x in self.room.things.items() if k in met or k == s.get("on") for g in x.spec.get("guess", ())]
        guesses += ["what the floor is made of"] * (bool(s["floor"].get("guess")) and s["floor"].get("material") == self.floor) + ["what the walls are made of"] * (bool(s["walls"].get("guess")) and "the wall" in met)
        if guesses := list(dict.fromkeys(guesses)):
            notes.append(f"This rests on guesses: {', '.join(guesses[:8])}.")
        return over, notes


# ---- in words

SHADES = {"white": (235, 235, 230), "light grey": (190, 190, 190), "grey": (130, 130, 130), "dark grey": (75, 75, 75), "black": (25, 25, 25), "brown": (110, 75, 45), "light brown": (185, 145, 100), "red": (180, 40, 40), "orange": (220, 130, 40), "yellow": (225, 205, 70),
          "green": (60, 130, 60), "blue": (50, 80, 170), "light blue": (140, 180, 220), "pink": (225, 150, 170), "purple": (110, 60, 140)}


def shade(rgb) -> str:
    return min(SHADES, key=lambda k: float(np.linalg.norm(np.array(SHADES[k]) - rgb)))


def said(spec: dict, key: str) -> str:
    """" (a guess)" when it is one."""
    return " (a guess)" if key in spec.get("guess", ()) else ""


def behaves(x: Thing) -> str:
    s = x.spec
    if not s.get("mass_kg"):
        text = "can't be pushed, because nobody said what it weighs" if s.get("moves") is not False else "fixed"
    else:
        spread_ = f", between {s['mass_between'][0]:g} and {s['mass_between'][1]:g}" if s.get("mass_between") else ""
        text = f"{s['mass_kg']:g} kg{spread_}{said(s, 'mass_kg')}" + ("" if x.moves else ", fixed")
    if s.get("material"):
        text += f", {s['material']}{said(s, 'material')}"
    for k, word in (("friction", "friction"), ("rest_friction", "friction at rest"), ("bounce", "bounce")):
        if k in s:
            text += f", {word} {s[k]:g}{said(s, k)}"
    return text


def describe(r: Room) -> list[str]:
    s, mm = r.spec, lambda *a: " x ".join(f"{x * 1000:.0f}" for x in a)
    out = [f"{s['file']}: {mm(*np.array(s['size']) / 1000 * r.scale)} mm. Places are in mm from the corner of the scan, x and y along the walls.",
           f"The design stands at {s['at'][0]:g}, {s['at'][1]:g}, turned {s.get('turn', 0):g}°" + (f", on {s['on']}." if s.get("on") else ".")]
    if s["walls"].get("material"):
        out.append(f"walls: {s['walls']['material']}{said(s['walls'], 'material')}")
    for x in r.things.values():
        colour = shade(np.average(r.colour[x.rows], axis=0))
        middle = (x.low + x.high) / 2
        up = f", {x.low[2] * 1000:.0f} mm off the floor" if x.low[2] > .05 else ""
        out.append(f"{x.id}: {mm(*(x.high - x.low))} mm, at {middle[0] * 1000:.0f}, {middle[1] * 1000:.0f}{up}, {colour}; {behaves(x)}" + (f". {x.spec['why']}" if x.spec.get("why") else ""))
    return out


# ---- commands

def _room(d: Design) -> dict:
    if not d.data.get("room"):
        raise CommandError("there is no scanned room in this design. Bring one in first")
    return d.data["room"]


def _surface(name) -> str:
    from .surroundings import SURFACES
    known = " ".join(str(name).lower().split())
    if known in SURFACES:
        return known
    from .commands import _material
    try:
        return _material(name)
    except CommandError as e:
        raise CommandError(f"{e}, or for a room {', '.join(SURFACES)}") from None


@command
def store_room(d: Design, room: dict, triangles: str):
    """Put in a room that atlas_room made of a scan. Use atlas_room instead."""
    if hashlib.sha1(triangles.encode()).hexdigest()[:12] != str(room.get("scan", "")).removeprefix("room:"):
        raise CommandError("that isn't a room that atlas_room made")
    Room(room, triangles)
    d.data["room"] = room
    d.data.setdefault("solids", {})[room["scan"]] = triangles
    _forget(d)


def _forget(d: Design):
    from .commands import _forget_solids
    _forget_solids(d)


@command
def remove_room(d: Design):
    """Take the scanned room away. The design then stands on an ordinary floor again."""
    _room(d)
    del d.data["room"]
    _forget(d)


@command
def place_in_room(d: Design, at: list | None = None, turn: float | None = None, on: str | None = None, scale: float | None = None):
    """Say where in the scanned room the design stands. Only what you give changes, and the design itself stays as it is.
    at: [x, y] in mm from the corner of the scan, along the walls, for the middle of the design's foot. turn: degrees it is turned, counterclockwise from above.
    on: the thing it stands on, such as a table; "floor" puts it back on the floor. scale: corrects the size of the scan: 1.02 when what is 1020 mm in reality measures 1000 mm in it."""
    r = dict(_room(d))
    if scale is not None:
        was, r["scale"] = r["scale"], real(scale, "scale", least=.2, most=5)
        r["at"] = [round(x * r["scale"] / was, 1) for x in r["at"]]
    if at is not None:
        r["at"] = numbers(at, 2, "at")
    if turn is not None:
        r["turn"] = real(turn, "turn") % 360
    if on is not None:
        if on == "floor":
            r.pop("on", None)
        else:
            get(r["things"], on, "thing")
            r["on"] = on
    now = Room(r, d.data["solids"][r["scan"]])
    size = np.array(r["size"]) * r["scale"]
    if not all(-500 <= a <= b + 500 for a, b in zip(r["at"], size)):
        raise CommandError(f"{r['at'][0]:g}, {r['at'][1]:g} is outside the room, which goes from 0, 0 to {size[0]:.0f}, {size[1]:.0f}")
    now.stands  # noqa: B018  refuses a place that isn't on top of the thing
    d.data["room"] = r


KNOWS = ("material", "mass_kg", "friction", "rest_friction", "bounce")


@command
def set_thing(d: Design, id: str, name: str | None = None, material: str | None = None, mass_kg: float | None = None, mass_between: list | None = None, friction: float | None = None, rest_friction: float | None = None, bounce: float | None = None,
              moves: bool | None = None, guess: bool = False, why: str | None = None):
    """Say what one thing in the scanned room is and how it behaves, because a scan shows only shape and colour. Only what you give changes. "walls" and "floor" work too, and take a material.
    mass_kg: once it is given, the thing can be pushed and tipped over, and 0 forgets it; moves=False keeps it fixed all the same, as for a kitchen. mass_between: [least, most] kg it could weigh. material: what its outside is made of, which says how it grips.
    friction, rest_friction and bounce replace what the material suggests. guess: these are estimates, not measured or known; they never replace what somebody knew. why: what the guess rests on, in a few words. name: call it something better, such as chair."""
    r = dict(_room(d))
    if id not in WHOLE:
        get(r["things"], id, "thing")
    given = {"material": None if material is None else _surface(material)}
    for k, v, least, most in (("mass_kg", mass_kg or None, .001, 5000), ("friction", friction, 0, 5), ("rest_friction", rest_friction, 0, 5), ("bounce", bounce, 0, 1)):
        given[k] = None if v is None else real(v, k, least=least, most=most)
    given = {k: v for k, v in given.items() if v is not None}
    s = dict(r[id] if id in WHOLE else r["things"][id])
    if id in WHOLE and (name is not None or moves is not None or mass_between is not None or set(given) - {"material"}):
        raise CommandError(f"the {id} take{'s' * (id == 'floor')} only a material. For their grip, use set_friction between two materials")
    guesses = set(s.get("guess", ()))
    if guess and (kept := [k for k in given if k in s and k not in guesses]):
        raise CommandError(f"somebody said the {' and '.join(k.partition('_')[0] for k in kept)} of {id} for certain, so a guess can't replace it. Leave it out")
    if id == "floor" and material is not None:
        if guess and d.data["surroundings"].get("floor_material", s.get("material")) != s.get("material"):
            raise CommandError("somebody already said what the floor is made of, so a guess can't replace it")
        d.data["surroundings"]["floor_material"] = given["material"]
    s.update(given)
    if mass_kg == 0:
        s.pop("mass_kg", None)
        s.pop("mass_between", None)
        guesses.discard("mass_kg")
    if mass_between is not None:
        low, high = numbers(mass_between, 2, "mass_between")
        if not 0 < low <= s.get("mass_kg", low) <= high:
            raise CommandError("mass_between must be [least, most] with mass_kg between them")
        s["mass_between"] = [low, high]
    elif "mass_kg" in given and "mass_between" in s and not s["mass_between"][0] <= s["mass_kg"] <= s["mass_between"][1] or "mass_kg" in given and not guess:
        s.pop("mass_between", None)
    guesses = guesses | set(given) if guess else guesses - set(given)
    s["guess"] = [k for k in KNOWS if k in guesses]
    if not s["guess"]:
        del s["guess"]
    if moves is not None:
        if not isinstance(moves, bool):
            raise CommandError(f"moves must be true or false, not {moves!r}")
        s["moves"] = moves
        if moves and not s.get("mass_kg"):
            raise CommandError(f"say what {id} weighs too (mass_kg), or it can't move")
    if why is not None:
        s["why"] = str(why).strip()[:200]
        if not s["why"]:
            del s["why"]
    if id in WHOLE:
        r[id] = s
    else:
        to = id if name is None or name == id else check_id(name)
        if to != id and (to in r["things"] or to in WHOLE):
            raise CommandError(f"there is already something called {to!r} in the room; try {to}_2")
        r["things"] = {to if k == id else k: s if k == id else v for k, v in r["things"].items()}
        if r.get("on") == id:
            r["on"] = to
    d.data["room"] = r


@command
def split_thing(d: Design, id: str, height: float):
    """Cut a thing in the scanned room in two at a height above the floor in mm, when the scan has run two together, such as a lamp and the table it stands on. The upper one gets a new name."""
    r = dict(_room(d))
    s = get(r["things"], id, "thing")
    x = Room(r, d.data["solids"][r["scan"]]).things[id]
    cut = real(height, "height") / r["scale"]
    if not x.low[2] * 1000 < height < x.high[2] * 1000:
        raise CommandError(f"{id} goes from {x.low[2] * 1000:.0f} to {x.high[2] * 1000:.0f} mm, so it can't be cut at {height:g}")
    new = fresh_id(r["things"], "thing_")
    keep = lambda k: {a: b for a, b in s.items() if a in k}
    r["things"] = {**r["things"], id: {**s, "to": cut}, new: {**keep(("of", "to")), "from": cut}}
    try:
        both = Room(r, d.data["solids"][r["scan"]]).things
        both[id], both[new]  # noqa: B018
    except KeyError:
        raise CommandError(f"there is nothing of {id} on one side of {height:g} mm") from None
    if "mass_kg" in s:      # what it weighed was the weight of both
        for k in ("mass_kg", "mass_between"):
            r["things"][id].pop(k, None)
        r["things"][id]["guess"] = [k for k in s.get("guess", ()) if k != "mass_kg"]
    d.data["room"] = r
    return new


@command
def join_things(d: Design, ids: list, name: str | None = None):
    """Make one thing of several in the scanned room, when the scan has one thing in pieces. It keeps the name of the first unless you give one. Say what it weighs afterwards."""
    r = dict(_room(d))
    ids = list(dict.fromkeys([ids] if isinstance(ids, str) else ids))
    if len(ids) < 2:
        raise CommandError("give at least two things to join")
    specs = [get(r["things"], k, "thing") for k in ids]
    if any("from" in s or "to" in s for s in specs):
        raise CommandError("a thing that was cut in two can't be joined to another. Undo the cut first")
    whole = {k: v for k, v in specs[0].items() if k not in ("mass_kg", "mass_between")} | {"of": sorted({k for s in specs for k in s["of"]})}
    whole["guess"] = [k for k in whole.get("guess", ()) if k != "mass_kg"]
    to = name or ids[0]
    if to != ids[0]:
        check_id(to)
        if to in WHOLE or to in r["things"] and to not in ids:
            raise CommandError(f"there is already something called {to!r} in the room")
    r["things"] = {to if k == ids[0] else k: whole if k == ids[0] else v for k, v in r["things"].items() if k not in ids[1:]}
    if r.get("on") in ids:
        r["on"] = to
    d.data["room"] = r


def wide(d: Design) -> tuple[float, float]:
    """How much room the design takes seen from above, in m."""
    from .model import Model
    from .motion import ends_of
    m = Model.of(d)
    return tuple(np.ptp(ends_of(m)[:, :2], 0).tolist()) if m.components else (0.0, 0.0)


def bring(d: Design, file: str, author: str, unit: str = "", up: str = "", smooth: float = SMOOTH) -> list[str]:
    """Read a scan and put it round the design. Returns what to know about it."""
    from pathlib import Path

    from ..importers import scan
    room, text, notes = survey(scan.read(file), Path(file).name, unit, up, smooth)
    if len(text) > 8_000_000:
        raise CommandError(f"{Path(file).name} is too detailed to keep in a design")
    d.apply([{"do": "store_room", "room": room, "triangles": text}], author, f"bring in the room {Path(file).stem}")
    return notes
