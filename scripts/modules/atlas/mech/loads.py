"""Steady loads, vibration and fatigue of parts as they are assembled, and load cases that are kept with the design."""
from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .. import runs, view
from ..doc import CommandError, Design, check_id, command, get
from ..expr import ExprError, number
from ..rules import ERROR, WARNING, found, rule
from . import loads_fatigue as tiring
from . import loads_solve as fe
from .loads_mesh import SIDES, Both, NoMesh, Skin, Tets, _outer, count, fill, sizes
from .hardware import SOCKET_HEAD
from .matter import GROWS, ROOM, matter
from .model import Model, _mat, material
from .part import THREADS, pick_face
from .stack import _told, split
from .surroundings import surroundings

VERSION = 1                 # raise it when answers change, so that kept ones count as old
KINDS = ("steady", "vibration", "fatigue")
MESH = {"quick": (2, 1.0, 40000), "normal": (3, .55, 150000), "fine": (4, .38, 400000)}      # how many meshes, how small the last one is, and at most how many tetrahedra it has
FINER = 1.35
# How strong a print is when its layers are pulled apart, as a share of its strength along them. Published tests of upright prints: PLA 14 to 18 MPa, PETG 19 to 31 (doi 10.3390/jmmp8060295).
# For ABS the same paper quotes about half. Nylon and polycarbonate are typical values.
LAYERS = {"PLA": .3, "PETG": .5, "ABS": .5, "nylon": .5, "polycarbonate": .5}
SNAPS = ("acrylic",)
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
LOADS = {"on", "r", "head", "force", "torque", "pressure", "mass", "gravity", "acceleration", "temperature", "from", "steady"}
SUPPORTS = {"at", "r", "head", "hold", "move"}
NEEDS = {"safety": ("the safety factor", "at least", ""), "deflection": ("the deflection", "at most", "mm"), "buckling": ("the load it buckles at, as a multiple of this one,", "at least", ""),
         "frequency": ("the lowest natural frequency", "at least", "Hz"), "life": ("the life", "at least", "times")}
CASES, SEEN = "load_cases", "loads"
_skins: OrderedDict = OrderedDict()
_meshes: OrderedDict = OrderedDict()


# ---- where

@dataclass
class Place:
    """Part of a component's outside. at and way are in the part's own axes; way points out of the material."""
    comp: str
    told: str
    faces: np.ndarray
    at: np.ndarray
    way: np.ndarray
    within: tuple[float, float] | None = None          # only this far from the line through at along way
    round: bool = False


def _skin(built, name: str) -> Skin:
    key = id(built)
    if key not in _skins:
        try:
            _skins[key] = built, Skin(built.solid)
        except NoMesh as e:
            raise CommandError(f"{name} can't be worked on: {e}. Repair the part, or leave it out") from None
        while len(_skins) > 80:
            _skins.popitem(last=False)
    _skins.move_to_end(key)
    return _skins[key][1]


def _whole(ref) -> str | None:
    return ref if isinstance(ref, str) and "." not in ref else ref["component"] if isinstance(ref, dict) and set(ref) == {"component"} else None


def place(m: Model, comps: list[str], ref, r=None, head=False) -> Place:
    """ref: "lid.under", "lid.>Z", {"component": "lid", "face": {...}} or {"component": "lid", "at": [x, y, z]} with an r."""
    if isinstance(ref, dict) and "at" in ref:
        comp, end = ref.get("component"), {"near": [float(number(v, m.params)) for v in ref["at"]]}
        if r is None:
            raise CommandError(f"say how big the spot on {comp} is, with r in mm")
    elif (comp := _whole(ref)) is not None:
        raise CommandError(f'say where on {comp}: a connector such as "{comp}.top", a side such as "{comp}.>Z", or {{"component": "{comp}", "face": {{"dir": ">Z", "near": [x, y, z]}}}}')
    else:
        comp, end = split(ref)
    if comp not in comps:
        raise CommandError(f"{comp} is not among the components that are looked at ({', '.join(comps[:20])})" if comp in m.components else f"there is no component {comp!r}")
    c = m.components[comp]
    k = _skin(c.built, comp)
    told = _told(ref) if not (isinstance(ref, dict) and "at" in ref) else f"{comp} at {ref['at']}"
    mids = k.v[k.f].mean(1)
    if isinstance(end, dict):
        try:
            f = pick_face(c.built.solid, end)
        except (ValueError, KeyError) as e:
            raise CommandError(f"{told}: {e}") from None
        faces = [i for i, g in enumerate(c.built.solid.faces()) if g.is_same(f)]
        mine = np.isin(k.of, faces)
        way, flat = _way(k, mine)
        at = np.array(end["near"], float) if "near" in end and r is not None else np.average(mids[mine], axis=0, weights=k.area[mine])
        out = Place(comp, told, np.array(faces), at, way, round=not flat)
    else:
        try:
            con = c.connector(end)
        except ValueError as e:
            raise CommandError(str(e)) from None
        T = _mat(con.loc)
        at, way = T[:, 3], T[:, 2]
        off = k.v - at
        z = off @ way
        rho = np.linalg.norm(off - z[:, None] * way, axis=1)
        all_ = lambda good: np.array([i for i in np.unique(k.of) if good[k.f[k.of == i]].all()], int)
        if con.kind in ("hole", "shaft") and con.d and not head:
            deep = (con.depth or np.inf) + .5
            faces = all_((np.abs(rho - con.d / 2) < .02 + .002 * con.d) & (np.abs(z) < deep if not con.through else True))
            if not len(faces):
                raise CommandError(f"{told}: the wall of that hole wasn't found; name a face instead")
            out = Place(comp, told, faces, at, way, round=True)
        else:
            if head:
                at = at - con.seat * way
                z = z + con.seat
            faces = all_(np.abs(z) < .002 + 1e-5 * k.long)
            faces = np.array([i for i in faces if (k.normal[k.of == i] @ way).mean() > .99], int)
            if len(faces):
                near = [np.linalg.norm(k.v[k.f[k.of == i]].reshape(-1, 3) - at, axis=1).min() if not _covers(k, i, at, way) else 0 for i in faces]
                faces = faces[[int(np.argmin(near))]]
            else:
                _, far, tri = k.nearest(at[None])
                if far[0] > .02 * k.long:
                    raise CommandError(f"{told} is {far[0]:.3g} mm away from the part's surface; name a face instead")
                faces = np.array([k.of[tri[0]]])
            out = Place(comp, told, faces, at, way)
            if head:
                if con.kind != "hole" or not con.d:
                    raise CommandError(f"{told}: head is for a screw hole")
                size = con.thread or min(THREADS, key=lambda s: abs(THREADS[s][1] - con.d))
                out.within = con.d / 2, SOCKET_HEAD[size][0] / 2 if size in SOCKET_HEAD else con.d
                out.told = f"under the screw head at {told}"
    if r is not None:
        r = float(number(r, m.params))
        if r <= 0:
            raise CommandError("r must be more than 0 mm")
        out.within = 0.0, r
    return out


def _covers(k: Skin, face: int, at, way) -> bool:
    x = np.cross(way, [1, 0, 0] if abs(way[0]) < .9 else [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(way, x)
    p = (k.v[k.f[k.of == face]] - at) @ np.stack([x, y], 1)
    s = np.stack([p[:, i, 0] * p[:, (i + 1) % 3, 1] - p[:, i, 1] * p[:, (i + 1) % 3, 0] for i in range(3)], 1)
    return bool(((s >= 0).all(1) | (s <= 0).all(1)).any())


def _way(k: Skin, mine) -> tuple[np.ndarray, bool]:
    """Which way a face looks, or the axis of a round one."""
    n, a = k.normal[mine], k.area[mine]
    mean = (n * a[:, None]).sum(0) / a.sum()
    if np.linalg.norm(mean) > .999:
        return mean / np.linalg.norm(mean), True
    w, v = np.linalg.eigh((n * a[:, None]).T @ n)
    return v[:, 0] * (1 if v[np.abs(v[:, 0]).argmax(), 0] > 0 else -1), False


# ---- what is asked

@dataclass
class Asked:
    kind: str
    comps: list[str]
    supports: list[dict]
    loads: list[dict]
    layers: dict[str, np.ndarray | None]
    warm: dict[str, tuple[float, float]]            # component: its temperature, and the one at which it has no stress
    notes: list[str] = field(default_factory=list)


def _three(v, params, what) -> np.ndarray:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise CommandError(f"{what} is three numbers, [x, y, z]")
    return np.array([_one(x, params, what) for x in v])


def _one(v, params, what) -> float:
    try:
        out = float(number(v, params))
    except (ExprError, TypeError, ValueError) as e:
        raise CommandError(f"{what}: {e}") from None
    if not math.isfinite(out):
        raise CommandError(f"{what} must be a number")
    return out


def _some(refs) -> list:
    return list(refs) if isinstance(refs, (list, tuple)) else [refs]


def _ask(m: Model, on, supports, loads, kind, layers) -> Asked:
    p, data = m.params, m.data
    if kind not in KINDS:
        raise CommandError(f"kind is one of {', '.join(KINDS)}")
    comps = view.pick(data, _some(on))
    if broken := [c for c in comps if c not in m.components]:
        raise CommandError(f"{', '.join(broken)} can't be worked on, because the part doesn't build")
    if not comps:
        raise CommandError('say which components, such as on=["lid", "base"]')
    out = Asked(kind, comps, [], [], {}, {c: (None, None) for c in comps})
    around = surroundings(data).temperature
    for s in supports or []:
        if not isinstance(s, dict) or "at" not in s or set(s) - SUPPORTS:
            raise CommandError(f'write a support as {{"at": "base.under", "hold": "all"}}; it can have {", ".join(sorted(SUPPORTS))}')
        places = [place(m, comps, x, s.get("r"), s.get("head", False)) for x in _some(s["at"])]
        hold, move = s.get("hold", "all"), None
        if "move" in s:
            if not isinstance(s["move"], (list, tuple)) or len(s["move"]) != 3:
                raise CommandError("move is [x, y, z] in mm, with null for a way it is free to go")
            move = [None if v is None else _one(v, p, "move") for v in s["move"]]
        elif hold not in ("all", "slide", "hinge") and not (isinstance(hold, (list, tuple)) and hold and all(a in AXES for a in hold)):
            raise CommandError('hold is "all", "slide" (free to move along the surface), "hinge" (free to turn about the hole) or some of ["x", "y", "z"]')
        out.supports.append({"places": places, "hold": hold, "move": move})
    for w in loads or []:
        if not isinstance(w, dict) or set(w) - LOADS:
            raise CommandError(f'write a load as {{"on": "lid.top", "force": [0, 0, -10]}}; it can have {", ".join(sorted(LOADS))}')
        what = [k for k in ("force", "torque", "pressure", "mass", "gravity", "acceleration", "temperature") if k in w]
        if not what:
            raise CommandError("each load needs a force, torque, pressure, mass, gravity, acceleration or temperature")
        steady = bool(w.get("steady", "gravity" in w))
        if "temperature" in w:
            warm = _one(w["temperature"], p, "temperature"), _one(w.get("from", ROOM), p, "from")
            for c in view.pick(data, [_whole(x) or x for x in _some(w["on"])]) if "on" in w else comps:
                if c not in comps:
                    raise CommandError(f"{c} is not among the components that are looked at")
                out.warm[c] = warm
            if hot := next((x for x in out.loads if x.get("heat")), None):
                if hot["steady"] != steady:
                    raise CommandError("temperatures must be all steady or all coming and going")
            else:
                out.loads.append({"steady": steady, "heat": True})
        if "gravity" in w or "acceleration" in w:
            if "gravity" in w:
                g = w["gravity"]
                pull = np.array([0, 0, -surroundings(data).gravity]) if g is True else _three(g, p, "gravity") if g else np.zeros(3)
            else:
                pull = -_three(w["acceleration"], p, "acceleration")
            out.loads.append({"steady": steady, "pull": pull * 1000})
        if set(what) & {"force", "torque", "pressure", "mass"}:
            if "on" not in w:
                raise CommandError(f'say where the {what[0]} is, such as "on": "lid.top"')
            load = {"steady": steady, "places": [place(m, comps, x, w.get("r"), w.get("head", False)) for x in _some(w["on"])]}
            for k in ("force", "torque"):
                if k in w:
                    load[k] = _three(w[k], p, k) if isinstance(w[k], (list, tuple)) else _one(w[k], p, k)
            for k in ("pressure", "mass"):
                if k in w:
                    load[k] = _one(w[k], p, k)
            if load.get("mass", 0) < 0:
                raise CommandError("mass is in kg and can't be less than 0")
            out.loads.append(load)
    for c in comps:
        spec = data["parts"][m.components[c].part]
        warm = out.warm[c]
        out.warm[c] = (around, around) if warm[0] is None else warm
        out.layers[c] = np.array([0, 0, 1.0]) if m.components[c].material in LAYERS and not spec.get("library") else None
    if isinstance(layers, str):
        layers = {c: layers for c in comps}
    for name, way in (layers or {}).items():
        for c in view.pick(data, [name]):
            if c in comps:
                if way not in ("none", "") and (len(way) != 2 or way[0] not in "<>+-" or way[1].lower() not in AXES):
                    raise CommandError('layers says which way each part was built up, in its own axes, such as {"lid": ">Z"}, or "none" for one that wasn\'t printed')
                out.layers[c] = None if way in ("none", "") else np.array(AXES[way[1].lower()], float)
    out.notes += _left_out(m, comps)
    return out


def _left_out(m: Model, comps) -> list[str]:
    out, inside = [], set(comps)
    gone = {c for j in m.joints.values() if {e[0] for e in j.ends} & inside for c, _ in j.ends if c not in inside}
    if gone:
        out.append(f"Joined to these but left out, with their weight: {', '.join(sorted(gone)[:12])}{' and more' if len(gone) > 12 else ''}.")
    turning = [j.id for j in m.joints.values() if j.type not in ("rigid", "fastener") and {e[0] for e in j.ends} <= inside]
    if turning:
        out.append(f"{', '.join(turning[:12])} can't turn or slide here: whatever touches is taken as glued together.")
    return out


# ---- meshes

def _bricks(built, skin: Skin, many: int) -> Tets:
    """The part as small bricks, each cut in six: what is left when its real shape can't be filled."""
    from .model import manifold
    from .stress import Grid
    g = Grid(manifold(built.solid), many)
    cells, full = g.cells, g.full
    lines = g.lines
    n = np.array([len(x) for x in lines])
    six = np.array([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])
    corner = np.array([[i & 1, i >> 1 & 1, i >> 2] for i in range(8)])
    ijk = cells[:, None] + corner[None]
    ids = (ijk[..., 0] * n[1] + ijk[..., 1]) * n[2] + ijk[..., 2]
    used, back = np.unique(ids[:, six].reshape(-1), return_inverse=True)
    t = back.reshape(-1, 4)
    i, rest = np.divmod(used, n[1] * n[2])
    j, k = np.divmod(rest, n[2])
    p = np.stack([lines[0][i], lines[1][j], lines[2][k]], 1)
    pairs, back = np.unique(np.sort(t[:, SIDES].reshape(-1, 2), 1), axis=0, return_inverse=True)
    of = np.hstack([t, len(p) + back.reshape(-1, 6)])
    nodes = np.vstack([p, p[pairs].mean(1)])
    f, _ = _outer(t)
    look = pairs @ np.array([len(p), 1])
    side = lambda a, b: len(p) + np.searchsorted(look, np.minimum(a, b) * len(p) + np.maximum(a, b))
    outer = np.column_stack([f, side(f[:, 0], f[:, 1]), side(f[:, 1], f[:, 2]), side(f[:, 0], f[:, 2])])
    way = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    _, far, tri = skin.nearest(p[f].mean(1), along=way)
    tri = np.where(far < 1e5, tri, skin.nearest(p[f].mean(1))[2])
    long = np.linalg.norm(p[t[:, 0]] - p[t[:, 3]], axis=1) / 3 ** .5
    return Tets(nodes, of, len(p), outer, skin.of[tri], False, np.repeat(full, 6), np.bincount(t.ravel(), np.repeat(long, 4), len(p)) / np.bincount(t.ravel(), minlength=len(p)))


def _mesh(built, skin: Skin, soft, hard, times: float) -> Tets:
    for finer in (1, .87, .74):
        try:
            return fill(skin, Both(soft, hard, times * finer))
        except NoMesh:
            pass
    return _bricks(built, skin, int(min(max(count(skin, Both(soft, hard, times)) / 3, 1500), 30000)))


class Job:
    """One question, and the meshes it is answered on."""

    def __init__(self, m: Model, ask: Asked, gap: float, mesh: str):
        self.m, self.ask = m, ask
        self.gap = gap
        self.skins = {c: _skin(m.components[c].built, c) for c in ask.comps}
        self._apart()
        self.peaks: dict[int, list] = {}            # by the part's shape: where it needs smaller tetrahedra, and how small
        for q in [q for s in (*ask.supports, *ask.loads) for q in s.get("places", [])]:
            if q.within:
                self._spot(q)
        self.levels, last, most = MESH[mesh]
        self.last = last
        many = self.size(last)
        room = .6 * fe.free_memory()
        limit = min(most, next((n for n in (400000, 250000, 150000, 100000, 60000, 40000, 25000, 15000, 8000) if _bytes(n) < room), 5000))
        while many > limit and self.last < 12:
            self.last *= 1.15
            many = self.size(self.last)
        if many > 1.3 * limit:
            raise CommandError(f"these need about {many:,.0f} tetrahedra even when they are large, and there is memory for {limit:,}; look at fewer components at once, or close other programs")
        if self.last > last * 1.2:
            ask.notes.append(f"The mesh is {self.last / last:.1f} times coarser than usual, to fit in {'memory' if limit < most else 'its limit'}.")
        self.near = {}

    def _apart(self):
        """Refuses parts that hang from nothing at once, instead of after minutes of meshing. Only what is clearly too far off: the mesh decides the close ones."""
        bodies = {c: k.body.transform(_mat(self.m.components[c].loc)) for c, k in self.skins.items()}
        group = {q.comp for s in self.ask.supports for q in s["places"]} or {self.ask.comps[0]}
        left, new = [c for c in self.ask.comps if c not in group], list(group)
        room = self.gap + .2
        while new and left:
            near = [c for c in left if any(bodies[c].min_gap(bodies[o], room * 2) <= room for o in new)]
            left, new = [c for c in left if c not in near], near
        if left:
            raise self._loose([left])

    def _loose(self, groups: list[list[str]]) -> CommandError:
        names = [", ".join(ids[:6]) + (" and more" if len(ids) > 6 else "") for ids in groups[:4]]
        return CommandError(f"nothing stops {'; or '.join(names)} from moving. Parts are only joined where they touch, within {self.gap:g} mm: add what holds them to the components, add a support, or raise gap")

    def _spot(self, q: Place):
        a, b = q.within
        r = np.linspace(a, b, 4) if a else np.array([0, b / 2, b])
        x = np.cross(q.way, [1, 0, 0] if abs(q.way[0]) < .9 else [0, 1, 0])
        x /= np.linalg.norm(x)
        y = np.cross(q.way, x)
        t = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        at = q.at + (r[:, None, None] * (np.cos(t)[:, None] * x + np.sin(t)[:, None] * y)).reshape(-1, 3)
        self.peaks.setdefault(id(self.m.components[q.comp].built), []).append((at, (b - a) / 2.5))

    def _sizes(self, comp: str):
        k, built = self.skins[comp], self.m.components[comp].built
        return sizes(k, k.long / 9, .6, 2.4, self.peaks.get(id(built), ()))

    def size(self, times: float) -> float:
        out, seen = 0, {}
        for c in self.ask.comps:
            key = id(self.m.components[c].built)
            if key not in seen:
                k = self.skins[c]
                self.sized = getattr(self, "sized", {})
                if key not in self.sized:
                    self.sized[key] = self._sizes(c)
                seen[key] = count(k, Both(*self.sized[key], times))
            out += seen[key]
        return out

    def body(self, times: float) -> fe.Body:
        pieces, steps = [], []
        for c in self.ask.comps:
            comp = self.m.components[c]
            asked = self.peaks.get(id(comp.built), ())
            key = id(comp.built), round(times, 4), json.dumps([[np.round(a, 4).tolist(), round(float(h), 5)] for a, h in asked])
            if key not in _meshes:
                _meshes[key] = comp.built, _mesh(comp.built, self.skins[c], *self._sizes(c), times)
                while len(_meshes) > 200:
                    _meshes.popitem(last=False)
            _meshes.move_to_end(key)
            tets, T = _meshes[key][1], _mat(comp.loc)
            if not tets.exact:
                steps.append(c)
            warm, free = self.ask.warm[c]
            mat = matter(comp.material, warm)
            pieces.append(fe.Piece(c, tets, T[:, :3], T[:, 3], mat.modulus, min(mat.nu, .49), material(comp.material)[0] * 1e-9, GROWS.get(mat.name, 70) * 1e-6, warm - free))
        if steps:
            note = f"{', '.join(steps)} couldn't be filled in its exact shape, so its curves are made of small steps; stress at its surface is rough."
            if note not in self.ask.notes:
                self.ask.notes.append(note)
        b = fe.Body(pieces)
        self._bond(b)
        self.place_of = {q.id: k for k, q in enumerate(pieces)}
        return b

    def _bond(self, b: fe.Body):
        reach = {}
        for j in self.m.joints.values():
            if j.type == "fastener" and j.data.get("into"):
                screw, into = j.ends[0], j.ends[-1]
                s, h = self.m.components[screw[0]].connector(screw[1]), self.m.components[into[0]].connector(into[1])
                if s.d and h.d:
                    reach[frozenset((screw[0], into[0]))] = max((s.d - h.d) / 2, 0) + .05
        low = np.array([b.x[q.nodes].min(0) for q in b.pieces])
        high = np.array([b.x[q.nodes].max(0) for q in b.pieces])
        for i in range(len(b.pieces)):
            for j in range(i + 1, len(b.pieces)):
                r = max(self.gap, reach.get(frozenset((b.pieces[i].id, b.pieces[j].id)), 0))
                if (low[i] <= high[j] + r).all() and (low[j] <= high[i] + r).all():
                    b.bond(i, j, r)

    # ---- loads on one mesh

    def surface(self, b: fe.Body, q: Place):
        """A place on this mesh: its triangles, then at each of their points the shape functions, where it is, its area and which way it looks."""
        piece = b.pieces[self.place_of[q.comp]]
        t = piece.mesh.skin[np.isin(piece.mesh.face, q.faces)] + piece.start
        if not len(t):
            raise CommandError(f"{q.told} was lost in the mesh; use mesh \"fine\"")
        at, way = piece.R @ q.at + piece.p, piece.R @ q.way
        L, w = fe.TRI, fe.TRI_W
        if q.within:
            cut = [np.array([[i, j], [i + 1, j], [i, j + 1]]) / 5 for i in range(5) for j in range(5 - i)] + [np.array([[i + 1, j], [i + 1, j + 1], [i, j + 1]]) / 5 for i in range(4) for j in range(4 - i)]
            P = np.array([c.mean(0) for c in cut])
            L, w = np.column_stack([1 - P.sum(1), P]), np.full(len(P), .5 / len(P))
        N, D = fe.tri_shape(L), fe.tri_slopes(L)
        X = b.x[t]
        x = np.einsum("gn,fni->fgi", N, X)
        n = np.cross(np.einsum("gn,fni->fgi", D[:, :, 0], X), np.einsum("gn,fni->fgi", D[:, :, 1], X))
        area = np.linalg.norm(n, axis=2)
        n /= np.maximum(area, 1e-30)[..., None]
        area = area * w
        if q.within:
            area = area * _within(x, at, way, q.within)
            if area.sum() <= 0:
                raise CommandError(f"{q.told}: nothing of that face is within {q.within[1]:g} mm")
        return t, N, x, area, n, at, way

    def push(self, b: fe.Body, load: dict) -> np.ndarray:
        """The force on each node, in N."""
        f = np.zeros((b.n, 3))
        if "pull" in load:
            f += b.mass() @ np.tile(load["pull"], (b.n, 1))
        if load.get("heat"):
            f += b.heat()
        if not {"force", "torque", "pressure"} & set(load):
            return f
        got = [self.surface(b, q) for q in load["places"]]
        total = sum(g[3].sum() for g in got)
        mid = sum((g[2] * g[3][..., None]).sum((0, 1)) for g in got) / total
        way = sum(g[6] for g in got)
        way = way / max(np.linalg.norm(way), 1e-12)
        F, M = load.get("force", np.zeros(3)), load.get("torque", np.zeros(3))
        F = -F * way if isinstance(F, float) else F
        M = (M * way if isinstance(M, float) else M) * 1000
        J = np.zeros((3, 3))
        for _, _, x, area, *_ in got:
            r = x - mid
            J += np.einsum("fg,fg->", area, (r * r).sum(-1)) * np.eye(3) - np.einsum("fg,fgi,fgj->ij", area, r, r)
        turn = np.linalg.lstsq(J, M, 1e-9)[0]
        for t, N, x, area, n, *_ in got:
            pull = F / total + np.cross(turn, x - mid) - load.get("pressure", 0) * n
            v = np.einsum("fg,gn,fgi->fni", area, N, pull)
            for i in range(3):
                f[:, i] += np.bincount(t.ravel(), v[:, :, i].ravel(), b.n)
        return f

    def weigh(self, b: fe.Body):
        for load in self.ask.loads:
            if load.get("mass"):
                got = [self.surface(b, q) for q in load["places"]]
                total = sum(g[3].sum() for g in got)
                for t, N, _, area, *_ in got:
                    share = np.maximum(np.einsum("fg,gn->fn", area, N), 0)
                    b.extra.append((t.ravel(), (share / share.sum() * area.sum() / total * load["mass"] / 1000).ravel()))

    def hold(self, b: fe.Body) -> tuple[fe.Held, list[np.ndarray]]:
        held, own = fe.Held(b.n), []
        corners = np.vstack([np.eye(3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])
        D = fe.tri_slopes(corners)
        for s in self.ask.supports:
            mine = []
            for q in s["places"]:
                piece = b.pieces[self.place_of[q.comp]]
                on = np.isin(piece.mesh.face, q.faces)
                axis = piece.R @ q.way
                for face in q.faces:
                    t = piece.mesh.skin[on & (piece.mesh.face == face)] + piece.start
                    X = b.x[t]
                    n = np.cross(np.einsum("gn,fni->fgi", D[:, :, 0], X), np.einsum("gn,fni->fgi", D[:, :, 1], X)).reshape(-1, 3)
                    nodes, back = np.unique(t.ravel(), return_inverse=True)
                    n = np.stack([np.bincount(back, n[:, i]) for i in range(3)], 1)
                    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
                    if q.within:
                        ok = _within(b.x[nodes], piece.R @ q.at + piece.p, axis, (q.within[0] - 1e-6, q.within[1] + 1e-6))
                        nodes, n = nodes[ok], n[ok]
                    for node, way in zip(nodes.tolist(), n):
                        if s["move"] is not None:
                            for i, much in enumerate(s["move"]):
                                if much is not None:
                                    held.fix(node, np.eye(3)[i], much)
                        elif s["hold"] == "all":
                            for i in range(3):
                                held.fix(node, np.eye(3)[i])
                        elif s["hold"] in ("slide", "hinge"):
                            held.fix(node, np.where(np.abs(way) > 1 - 1e-9, np.round(way), way))
                            if s["hold"] == "hinge":
                                held.fix(node, axis)
                        else:
                            for a in s["hold"]:
                                held.fix(node, AXES[a])
                    mine.append(nodes)
            mine = np.unique(np.concatenate(mine)) if mine else np.zeros(0, int)
            if not len(mine):
                raise CommandError(f"{s['places'][0].told}: no part of the mesh is there; make r larger")
            own.append(mine)
        return held, own

    def held(self, b: fe.Body) -> tuple[fe.Held, list[np.ndarray], bool]:
        held, own = self.hold(b)
        free = fe.loose(b, held)
        if not free:
            return held.settle(), own, False
        if not self.ask.supports and len(free) == 1:
            return held, own, True
        raise self._loose([ids for ids, _ in free])


def _within(x, at, way, ring):
    off = x - at
    rho = np.linalg.norm(off - (off @ way)[..., None] * way, axis=-1)
    return (rho >= ring[0]) & (rho <= ring[1])


def _bytes(tets: float) -> float:
    """What the equations of so many tetrahedra need while they are solved: the lists, then the exact answer on the corners."""
    return 6e3 * tets + 12 * 64e6 * (.65 * tets / 36000) ** (4 / 3)


# ---- how hard it is on the material

class Limits:
    """What each piece bears."""

    def __init__(self, job: Job, b: fe.Body):
        self.b = b
        self.rows = []
        for q in b.pieces:
            c = job.m.components[q.id]
            mat = matter(c.material, job.ask.warm[q.id][0])
            way = job.ask.layers[q.id]
            self.rows.append((mat, None if way is None else q.R @ way, LAYERS.get(mat.name, .5)))

    def used(self, s: np.ndarray, lone=None) -> tuple[np.ndarray, np.ndarray]:
        """The share of its strength each node uses, and whether that is between the layers."""
        out, across = fe.mises(s), np.zeros(len(s), bool)
        for q, (mat, way, weak) in zip(self.b.pieces, self.rows):
            k = q.nodes
            out[k] /= mat.yields
            if mat.name in SNAPS:
                out[k] = np.maximum(out[k], np.linalg.eigvalsh(fe._square(s[k]))[:, -1] / mat.yields)
            if way is not None:
                pull, slip = _peel(s[k], way)
                part = np.sqrt(np.maximum(pull, 0) ** 2 + 3 * slip ** 2) / (weak * mat.yields)
                across[k] = part > out[k]
                out[k] = np.maximum(out[k], part)
        return out, across


def _peel(s, way):
    """The pull straight across the layers, and the shear between them."""
    t = np.einsum("nij,j->ni", fe._square(s), way)
    pull = t @ way
    return pull, np.linalg.norm(t - pull[:, None] * way, axis=1)


def _mean(s):
    return s[:, :3].sum(1)


# ---- answers

def _settles(v: list[float]) -> tuple[float, bool]:
    """How far the last of a row of answers on ever finer meshes may still be off, and whether they are closing in."""
    if len(v) < 2 or not all(map(math.isfinite, v)):
        return math.nan, False
    d = v[-1] - v[-2]
    if len(v) == 2:
        return 3 * abs(d) / (FINER ** 2 - 1), abs(d) < .05 * abs(v[-1])
    before = v[-2] - v[-3]
    if d * before > 0 and abs(before) > abs(d):
        p = min(max(math.log(before / d) / math.log(FINER), 1), 4)
        off = 1.25 * abs(d) / (FINER ** p - 1)
    else:
        off = 1.25 * max(abs(d), abs(before) / 3)
    return max(off, abs(d)), off < .1 * abs(v[-1])


def _hollow(k: Skin) -> np.ndarray:
    """Points along the sharp inner corners of a part."""
    if not hasattr(k, "hollow"):
        e, (a, b) = k.edge[k.sharp], k.sides[k.sharp].T
        far = np.array([next(v for v in k.f[t] if v not in pair) for t, pair in zip(b, e)], int) if len(e) else np.zeros(0, int)
        inner = ((k.v[far] - k.v[e[:, 0]]) * k.normal[a]).sum(1) > 0 if len(e) else np.zeros(0, bool)
        p, q = k.v[e[inner, 0]], k.v[e[inner, 1]]
        many = np.minimum(np.ceil(np.linalg.norm(q - p, axis=1) / (k.long / 400)).astype(int) + 1, 400)
        k.hollow = np.vstack([a_ + np.linspace(0, 1, n)[:, None] * (b_ - a_) for a_, b_, n in zip(p, q, many)]) if len(p) else np.zeros((0, 3))
    return k.hollow


class Work:
    """Goes from coarse to fine, and keeps what was found on each mesh."""

    def __init__(self, job: Job):
        self.job, self.found, self.held_near, self.joint_near = job, [], None, None

    def zones(self, b: fe.Body, own) -> np.ndarray:
        """0 for the open part, 1 beside a support, 2 where two pieces are bonded. The reach is set by the first mesh, so that all are read at the same places."""
        from scipy.spatial import cKDTree
        size = np.ones(b.n)
        for q in b.pieces:
            size[q.start:q.start + q.mesh.corners] = q.mesh.size
        if self.held_near is None:
            near = lambda p: cKDTree(b.x[b.of[:, :4]].mean(1)).query(p)[1]
            cell = size[b.of[:, :4]].mean(1)
            h = np.concatenate(own) if own else np.zeros(0, int)
            self.held_near = (cKDTree(b.x[h]), .5 * cell[near(b.x[h])]) if len(h) else ()
            t = np.vstack([w.at for w in b.bonds]) if b.bonds else np.zeros((0, 3))
            self.joint_near = (cKDTree(t), .5 * cell[near(t)]) if len(t) else ()
        zone = np.zeros(b.n, int)
        for k, what in ((2, self.joint_near), (1, self.held_near)):
            if what:
                d, i = what[0].query(b.x)
                zone[d < what[1][i]] = k
        return zone

    def peak(self, b: fe.Body, value: np.ndarray, zone) -> int:
        open_ = np.where(zone == 0, value, -1)
        return int(open_.argmax()) if (zone == 0).any() else int(value.argmax())

    def tell(self, b: fe.Body, node: int) -> dict:
        """Where a node is, in words and numbers."""
        q = b.pieces[b.node_of[node]]
        own = (b.x[node] - q.p) @ q.R
        k = self.job.skins[q.id]
        hollow = _hollow(k)
        local = q.mesh.size[np.linalg.norm(q.mesh.nodes[:q.mesh.corners] - own, axis=1).argmin()]
        sharp = bool(len(hollow) and np.linalg.norm(hollow - own, axis=1).min() < .6 * local)
        return {"component": q.id, "at": np.round(own, 3).tolist(), "in_assembly": np.round(b.x[node], 3).tolist(), "sharp_inner_corner": sharp, "_size": float(local)}

    def sharpen(self, b: fe.Body, node: int):
        """Ask for smaller tetrahedra round this node on the next mesh."""
        t = self.tell(b, node)
        built = self.job.m.components[t["component"]].built
        self.job.peaks.setdefault(id(built), []).append((np.array([t["at"]]), t["_size"] * .5))

    def times(self) -> list[float]:
        n = self.job.levels
        return [self.job.last * FINER ** (n - 1 - k) for k in range(n)]


def _relief(b: fe.Body, f: np.ndarray, M) -> np.ndarray:
    """What is left of the forces once the whole thing accelerates freely under them."""
    r = b.x - b.x.mean(0)
    R = np.stack([np.tile(np.eye(3)[i], (b.n, 1)) for i in range(3)] + [np.cross(np.eye(3)[i], r) for i in range(3)], 0)
    MR = np.stack([M @ q for q in R])
    A = np.einsum("aij,bij->ab", R, MR)
    return f - np.einsum("a,aij->ij", np.linalg.solve(A, np.einsum("aij,ij->a", R, f)), MR)


def _three_two_one(b: fe.Body, held: fe.Held) -> fe.Held:
    """Just enough nodes held to keep a balanced thing in place, without straining it."""
    c = np.unique(b.of[:, :4])
    x = b.x[c]
    i = np.linalg.norm(x - x.mean(0), axis=1).argmax()
    j = np.linalg.norm(x - x[i], axis=1).argmax()
    u = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
    off = np.cross(x - x[i], u)
    k = np.linalg.norm(off, axis=1).argmax()
    n = off[k] / np.linalg.norm(off[k])
    for w in np.eye(3):
        held.fix(c[i], w)
    held.fix(c[j], n)
    held.fix(c[j], np.cross(u, n))
    held.fix(c[k], n)
    return held.settle()


def _run(job: Job, options: dict) -> tuple[dict, dict]:
    ask, work = job.ask, Work(job)
    kind = ask.kind
    rows, facts, seen = [], {}, {}
    for level, times in enumerate(work.times()):
        b = job.body(times)
        job.weigh(b)
        held, own, free = job.held(b)
        K, M = b.stiffness(), b.mass()
        zone, lim = work.zones(b, own), Limits(job, b)
        if kind == "vibration":
            row, facts, seen, at = _shake(job, work, b, held, own, free, K, M, zone, lim, options)
        else:
            if free:
                held = _three_two_one(b, held)
            solve = fe.Solver(b, K, held)
            f = {k: sum((job.push(b, w) for w in ask.loads if w["steady"] == k), np.zeros((b.n, 3))) for k in (True, False)}
            if kind == "steady":
                f = {False: f[True] + f[False]}
            if free:
                f = {k: _relief(b, v, M) for k, v in f.items()}
            u = {k: solve(v, moved=not k) for k, v in f.items()}
            hot = {k: any(w.get("heat") for w in ask.loads if kind == "steady" or w["steady"] == k) for k in f}
            cells = {k: b.stress(v, hot[k]) for k, v in u.items()}
            s = {k: b.at_nodes(v) for k, v in cells.items()}
            if kind == "steady":
                row, facts, seen, at = _steady(job, work, b, solve, own, u[False], f[False], s[False], zone, lim, free)
                if level == work.job.levels - 1 or len(b.of) < 60000:
                    small = b, solve, cells[False]
            else:
                row, facts, seen, at = _tire(job, work, b, u, s, zone, lim, options)
        rows.append({**row, "tetrahedra": len(b.of)})
        if at is not None and level < job.levels - 1:
            work.sharpen(b, at)
    if kind == "steady":
        facts["buckling"] = _buckle(*small)
    facts["meshes"] = rows
    facts["off"] = {}
    for k in ("deflection", "stress", "used", "level", "lowest"):
        v = [r[k] for r in rows if k in r]
        if len(v) == len(rows) and v[-1]:
            off, ok = _settles(v)
            facts["off"][k] = {"by": off, "share": off / abs(v[-1]), "settled": ok}
    facts["joints"] = facts.get("joints", [])
    facts["touching"] = [{"a": b.pieces[w.a].id, "b": b.pieces[w.b].id, "area": w.area, "gap": w.gap} for w in b.bonds]
    facts["mass"] = float(M.sum() * 1000)
    facts["notes"] = ask.notes
    return facts, seen


def _look(b: fe.Body, u, value, unit: str, what: str, mark: int | None) -> dict:
    """What the picture needs: the outside, how it moved and what colours it."""
    skin = np.vstack([b.outside(k) for k in range(len(b.pieces))])
    used, back = np.unique(skin, return_inverse=True)
    return {"x": b.x[used].astype(np.float32), "u": u[used].astype(np.float32), "v": np.asarray(value)[used].astype(np.float32), "f": back.reshape(-1, 6).astype(np.int32), "piece": b.node_of[skin[:, 0]].astype(np.int32),
            "unit": unit, "what": what, "mark": None if mark is None else b.x[mark].astype(np.float32), "mark_u": None if mark is None else u[mark].astype(np.float32)}


def _worst(job, b, s, used, across, zone, lim) -> list[dict]:
    """For each component, the hardest worked place away from supports and joints."""
    vm, out = fe.mises(s), []
    for k, q in enumerate(b.pieces):
        n = np.arange(q.start, q.start + len(q.mesh.nodes))
        n = n[zone[n] == 0] if (zone[n] == 0).any() else n
        i = n[used[n].argmax()]
        out.append({"component": q.id, "material": lim.rows[k][0].name, "stress": float(vm[n].max()), "yields": lim.rows[k][0].yields, "safety": float(1 / max(used[i], 1e-12)), "between_layers": bool(across[i])})
    return sorted(out, key=lambda r: r["safety"])


def _steady(job, work, b, solve, own, u, f, s, zone, lim, free):
    used, across = lim.used(s)
    vm, far = fe.mises(s), np.linalg.norm(u, axis=1)
    at, most = work.peak(b, used, zone), int(far.argmax())
    mat = lim.rows[b.node_of[at]][0]
    facts = {"deflection": float(far[most]), "deflection_way": u[most].tolist(), "deflection_at": work.tell(b, most), "stress": float(vm[at]), "stress_at": work.tell(b, at), "material": mat.name, "yields": mat.yields,
             "between_layers": bool(across[at]), "safety": float(1 / max(used[at], 1e-12)), "components": _worst(job, b, s, used, across, zone, lim), "beside": [], "reactions": []}
    if across[at]:
        way, weak = lim.rows[b.node_of[at]][1:]
        pull, slip = _peel(s[[at]], way)
        facts["layers"] = {"pull": float(pull[0]), "shear": float(slip[0]), "bears": weak * mat.yields}
    for k, name in ((1, "a support"), (2, "where two parts meet")):
        n = np.flatnonzero(zone == k)
        if len(n) and used[n].max() > used[at]:
            i = n[used[n].argmax()]
            facts["beside"].append({"what": name, "stress": float(vm[i]), "safety": float(1 / used[i]), "at": work.tell(b, i)})
    if not free:
        pull, taken = solve.pull(u, f), np.zeros(b.n, bool)
        for sup, n in zip(job.ask.supports, own):
            n = n[~taken[n]]
            taken[n] = True
            mid = b.x[n].mean(0)
            facts["reactions"].append({"at": ", ".join(q.told for q in sup["places"]), "force": pull[n].sum(0).tolist(), "torque": (np.cross(b.x[n] - mid, pull[n]).sum(0) / 1000).tolist()})
    facts["pushed"] = f.sum(0).tolist()
    facts["joints"] = []
    for w in b.bonds:
        force, torque = b.carried(w, u)
        facts["joints"].append({"a": b.pieces[w.a].id, "b": b.pieces[w.b].id, "force_on_a": force.tolist(), "torque_on_a": (torque / 1000).tolist()})
    return ({"deflection": facts["deflection"], "stress": facts["stress"], "used": float(used[at])}, facts, {"stress": _look(b, u, vm, "MPa", "stress", at), "safety": _look(b, u, used * 100, "%", "strength used", at), "deflection": _look(b, u, far, "mm", "deflection", most)}, at)


def _buckle(b, solve, cells) -> float | None:
    """How many times the loads can grow before it buckles; None if that is beyond a hundred or never."""
    if (_mean(b.at_nodes(cells)) > -1e-9).all():
        return None
    return fe.buckles(b, solve, b.taut(cells))


# ---- vibration

def _direction(d) -> np.ndarray:
    if isinstance(d, str) and d.lower() in AXES:
        return np.array(AXES[d.lower()], float)
    if isinstance(d, (list, tuple)) and len(d) == 3 and any(d):
        return np.array(d, float) / np.linalg.norm(d)
    raise CommandError('the direction of shaking is "x", "y", "z" or [x, y, z]')


V = np.array([[1, -.5, -.5, 0, 0, 0], [-.5, 1, -.5, 0, 0, 0], [-.5, -.5, 1, 0, 0, 0], [0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 3, 0], [0, 0, 0, 0, 0, 3]])


def _swing(re, im):
    """The largest von Mises stress in the course of one turn, when the parts of the stress don't peak together."""
    p, q, r = (np.einsum("ni,ij,nj->n", a, V, b) for a, b in ((re, re), (im, im), (re, im)))
    return np.sqrt(np.maximum((p + q) / 2 + np.sqrt(((p - q) / 2) ** 2 + r ** 2), 0))


def _shake(job, work, b, held, own, free, K, M, zone, lim, o):
    many = int(o.get("modes", 6))
    sweep, noise = o.get("sweep"), o.get("random")
    if not 1 <= many <= 60:
        raise CommandError("modes must be from 1 to 60")
    held = held.settle() if free else held
    # shaking also wakes modes above the ones asked for, so more are found than told
    n = max(many, 12) if sweep or noise else many
    hz, shapes, solve = fe.modes(b, K, M, held, n + (6 if free else 0), free)
    if free:
        hz, shapes = hz[6:], shapes[:, 6:]
    phi = shapes.reshape(b.n, 3, -1)
    total = M.sum()
    far = np.linalg.norm(phi, axis=1)
    facts = {"modes": []}
    for i in range(min(many, len(hz))):
        part = (M @ phi[:, :, i]).sum(0)
        weight = np.bincount(b.node_of, far[:, i] ** 2 * np.asarray(M.sum(1)).ravel(), len(b.pieces))
        move = phi[far[:, i].argmax(), :, i]
        facts["modes"].append({"hz": float(hz[i]), "mass_share": (part ** 2 / total).tolist(), "moves": b.pieces[int(weight.argmax())].id, "way": (move / np.linalg.norm(move)).tolist()})
    facts["free"] = free
    row = {"lowest": float(hz[0])}
    seen = {f"mode {i + 1}": _look(b, phi[:, :, i] / far[:, i].max(), far[:, i] / far[:, i].max(), "", f"mode {i + 1}, {hz[i]:.4g} Hz", None) for i in range(min(many, len(hz)))}
    if not (sweep or noise):
        return row, facts, seen, None
    if free:
        raise CommandError("shaking comes in through the supports, so there must be at least one")
    if sweep and noise:
        raise CommandError("give a sweep or random shaking, not both")
    x = sweep or noise
    z = float(x.get("damping", .02))
    if not .0005 <= z < .7:
        raise CommandError("damping is the ratio to critical, such as 0.02")
    if "g" in x or noise:
        d = _direction(x.get("dir", "z"))
        f = -(M @ np.tile(d * 9806.65, (b.n, 1)))         # for 1 g
    elif sweep:
        f = sum((job.push(b, w) for w in job.ask.loads if not w["steady"]), np.zeros((b.n, 3)))
        if not f.any():
            raise CommandError('a sweep needs "g" for a shaking support, or a load that isn\'t steady, whose force then swings')
    w = 2 * math.pi * hz
    push = np.einsum("ni,nik->k", f, phi)
    rest = solve(f, moved=False) - phi @ (push / w ** 2)       # what all the faster modes add, as if they followed at once
    S = np.stack([b.at_nodes(b.stress(phi[:, :, i], False)) for i in range(len(hz))] + [b.at_nodes(b.stress(rest, False))], 2)
    U = np.concatenate([phi, rest[:, :, None]], 2)
    base = [w_ for w_ in job.ask.loads if w_["steady"]]
    s0 = b.at_nodes(b.stress(solve(sum((job.push(b, q) for q in base), np.zeros((b.n, 3))), moved=False), any(q.get("heat") for q in base))) if base else np.zeros((b.n, 6))

    def answers(hz_):
        turn = 2 * math.pi * hz_[:, None]
        return np.concatenate([push / (w ** 2 - turn ** 2 + 2j * z * w * turn), np.ones((len(hz_), 1))], 1)
    if sweep:
        lo, hi = float(x.get("from", 5)), float(x.get("to", 2000))
        if not 0 < lo < hi:
            raise CommandError("a sweep goes from a low to a higher frequency in Hz")
        g = _table(x.get("g", 1.0), "g")
        grid = np.unique(np.concatenate([np.geomspace(lo, hi, 80), *[h * (1 + z * np.linspace(-6, 6, 25)) for h in hz if lo * .9 < h < hi * 1.1]]))
        grid = grid[(grid >= lo) & (grid <= hi)]
        if hz[-1] < hi:
            note = f"Only modes up to {hz[-1]:.4g} Hz are in it one by one; faster ones are taken to follow at once. Ask for more modes if that matters."
            if note not in job.ask.notes:
                job.ask.notes.append(note)
        A = answers(grid) * _read(g, grid)[:, None]
        best, trace = (-1,), []
        for i, a in enumerate(A):
            re, im = S @ a.real, S @ a.imag
            vm = _swing(re, im)
            used, across = _shaken_used(lim, re, im, vm, s0)
            k = work.peak(b, used, zone)
            much = float(np.sqrt((np.abs(U @ a) ** 2).sum(1)).max())
            trace.append((float(grid[i]), float(vm[k]), much))
            if used[k] > best[0]:
                best = float(used[k]), i, k, vm, used, much, bool(across[k])
        _, i, k, vm, used, much, across = best
        facts["sweep"] = {"worst_hz": float(grid[i]), "trace": trace, "damping": z}
        a, rms = A[i], None
        amp = vm
        u = np.real(U @ (a * np.exp(-1j * np.angle(a[np.abs(a[:-1]).argmax()]))))
        rate = float(grid[i])
    else:
        psd = _table(x.get("psd"), "psd")
        lo, hi = psd[0, 0], psd[-1, 0]
        if len(psd) < 2 or lo <= 0:
            raise CommandError('random shaking is {"psd": [[20, 0.01], [80, 0.04], [2000, 0.007]], "dir": "z"}: Hz and g²/Hz')
        grid = np.unique(np.concatenate([np.geomspace(lo, hi, 2000), *[h * (1 + z * np.linspace(-30, 30, 601)) for h in hz]]))
        grid = grid[(grid >= lo) & (grid <= hi)]
        A, G = answers(grid), _read(psd, grid)
        part = lambda power: np.real(np.trapezoid(A[:, :, None] * A.conj()[:, None, :] * (G * (2 * math.pi * grid) ** power)[:, None, None], grid, axis=0))
        C, C2 = part(0), part(2)
        ms = np.maximum(np.einsum("nia,ij,njb,ab->n", S, V, S, C, optimize=True), 0)
        rms = np.sqrt(ms)
        amp = 3 * rms
        used, across = _random_used(lim, S, C, amp, s0)
        k = work.peak(b, used, zone)
        across = bool(across[k])
        much = 3 * float(np.sqrt(np.einsum("nia,nib,ab->n", U, U, C, optimize=True).max()))
        rate = float(np.sqrt(max(np.einsum("ia,ij,jb,ab->", S[k], V, S[k], C2), 0) / max(ms[k], 1e-30)) / (2 * math.pi))
        facts["random"] = {"input_g_rms": float(math.sqrt(np.trapezoid(G, grid))), "stress_rms": float(rms[k]), "rate": rate, "damping": z}
        u = U @ np.sqrt(np.diag(C))
    mat = lim.rows[b.node_of[k]][0]
    facts.update(stress=float(amp[k]), stress_at=work.tell(b, k), deflection=much, safety=float(1 / max(used[k], 1e-12)), material=mat.name, yields=mat.yields, between_layers=across, steady=float(fe.mises(s0[[k]])[0]))
    if x.get("hours"):
        t = _tired(job, lim, b, k, across)
        level, middle = (amp[k], _mean(s0[[k]])[0]) if not across else (used[k] * t.strong, 0.0)
        if noise:
            harm = [tiring.shaken(level / 3, t, middle, rate, 3600 * float(x["hours"]), sure) for sure in (False, True)]
        else:
            n = 3600 * float(x["hours"]) * rate
            harm = [n / max(float(f_(t.level(level, middle))), 1e-300) for f_ in (t.cycles, t.surely)]
        facts["hours"] = {"asked": float(x["hours"]), "lasts": float(x["hours"]) / harm[0] if harm[0] else math.inf, "surely": float(x["hours"]) / harm[1] if harm[1] else math.inf, "from": t.source}
    seen["stress"] = _look(b, u, amp, "MPa", "stress at its worst" if sweep else "stress, three times its RMS", k)
    return {**row, "stress": facts["stress"], "used": float(used[k]), "deflection": much}, facts, seen, k


def _shaken_used(lim: Limits, re, im, vm, s0):
    """Strength used when the swing is added to the steady stress, both at their worst."""
    out, across = vm + fe.mises(s0), np.zeros(len(vm), bool)
    for q, (mat, way, weak) in zip(lim.b.pieces, lim.rows):
        k = q.nodes
        out[k] /= mat.yields
        if way is not None:
            (a, c), (d, e), (f, g) = _peel(re[k], way), _peel(im[k], way), _peel(s0[k], way)
            part = np.sqrt((np.hypot(a, d) + np.maximum(f, 0)) ** 2 + 3 * (np.hypot(c, e) + g) ** 2) / (weak * mat.yields)
            across[k], out[k] = part > out[k], np.maximum(out[k], part)
    return out, across


def _random_used(lim: Limits, S, C, amp, s0):
    out, across = amp + fe.mises(s0), np.zeros(len(amp), bool)
    for q, (mat, way, weak) in zip(lim.b.pieces, lim.rows):
        k = q.nodes
        out[k] /= mat.yields
        if way is not None:
            T = np.stack([np.einsum("nij,j->ni", fe._square(S[k][:, :, a]), way) for a in range(S.shape[2])], 2)
            pull = np.einsum("nia,i->na", T, way)
            slip = T - pull[:, None] * way[None, :, None]
            a = 3 * np.sqrt(np.maximum(np.einsum("na,nb,ab->n", pull, pull, C), 0))
            c = 3 * np.sqrt(np.maximum(np.einsum("nia,nib,ab->n", slip, slip, C, optimize=True), 0))
            f, g = _peel(s0[k], way)
            part = np.sqrt((a + np.maximum(f, 0)) ** 2 + 3 * (c + g) ** 2) / (weak * mat.yields)
            across[k], out[k] = part > out[k], np.maximum(out[k], part)
    return out, across


def _table(v, what) -> np.ndarray:
    try:
        t = np.array([[1, v]] if isinstance(v, (int, float)) else v, float).reshape(-1, 2)
    except (TypeError, ValueError):
        raise CommandError(f"{what} is a number, or pairs of Hz and value such as [[10, 1], [200, 5]]") from None
    if (t[:, 1] < 0).any() or (np.diff(t[:, 0]) <= 0).any():
        raise CommandError(f"{what} needs rising frequencies and values that aren't negative")
    return t


def _read(t: np.ndarray, hz) -> np.ndarray:
    """Straight lines between the points on a plot with two logarithmic scales, as shaking is specified."""
    return np.exp(np.interp(np.log(hz), np.log(t[:, 0]), np.log(np.maximum(t[:, 1], 1e-30))))


# ---- fatigue

def _tired(job, lim, b, node, across) -> tiring.Tired:
    q = b.pieces[b.node_of[node]]
    return tiring.tired(job.m.components[q.id].material, lim.rows[b.node_of[node]][0].yields, lim.rows[b.node_of[node]][2] if across else 1.0)


def _tire(job, work, b, u, s, zone, lim, o):
    blocks = o["blocks"]
    harm, sure = np.zeros(b.n), np.zeros(b.n)
    between = np.zeros(b.n, bool)
    each = []
    for w in blocks:
        half, mid = abs(w["to"] - w["from"]) / 2, (w["to"] + w["from"]) / 2
        middle = s[True] + mid * s[False]
        one, two, lay = np.zeros(b.n), np.zeros(b.n), np.zeros(b.n, bool)
        for i, (q, (mat, way, weak)) in enumerate(zip(b.pieces, lim.rows)):
            k = q.nodes
            t = _tired(job, lim, b, q.start, False)
            level = t.level(half * fe.mises(s[False][k]), _mean(middle[k]))
            with np.errstate(divide="ignore"):
                one[k], two[k] = w["cycles"] / t.cycles(level), w["cycles"] / t.surely(level)
            if way is not None:
                t = _tired(job, lim, b, q.start, True)
                (a, c), (d, _) = _peel(half * s[False][k], way), _peel(middle[k], way)
                level = t.level(np.sqrt(a ** 2 + 3 * c ** 2), d)
                with np.errstate(divide="ignore"):
                    more, surer = w["cycles"] / t.cycles(level), w["cycles"] / t.surely(level)
                lay[k] = more > one[k]
                one[k], two[k] = np.maximum(one[k], more), np.maximum(two[k], surer)
        harm, sure, between = harm + one, sure + two, between | lay
        each.append(one)
    # where nothing wears out the harm is 0 everywhere, so the place is then found by stress
    vm = max(max(abs(w["to"]), abs(w["from"])) for w in blocks) * fe.mises(s[False]) + fe.mises(s[True])
    rank = np.where(np.isfinite(sure), sure, 1e30) + 1e-20 * vm
    at = work.peak(b, rank, zone)
    top = max(blocks, key=lambda w: abs(w["to"] - w["from"]))
    q, across = b.pieces[b.node_of[at]], bool(between[at])
    t = _tired(job, lim, b, at, across)
    half, mid = abs(top["to"] - top["from"]) / 2, (top["to"] + top["from"]) / 2
    middle = s[True][[at]] + mid * s[False][[at]]
    if across:
        way = lim.rows[b.node_of[at]][1]
        (a, c), (d, _) = _peel(half * s[False][[at]], way), _peel(middle, way)
        swing, mean = float(np.sqrt(a ** 2 + 3 * c ** 2)[0]), float(d[0])
    else:
        swing, mean = float(half * fe.mises(s[False][[at]])[0]), float(_mean(middle)[0])
    level = float(t.level(swing, mean))
    life = lambda h: math.inf if h <= 0 else 0.0 if not math.isfinite(h) else 1 / h
    beside = [n for k in (1, 2) if len(n := np.flatnonzero(zone == k)) and sure[n].max() > sure[at]]
    facts = {"life": life(sure[at]), "life_average": life(harm[at]), "swing": swing, "middle": mean, "level": level, "stress_at": work.tell(b, at), "material": t.name, "between_layers": across, "from": t.source,
             "blocks": [{**w, "harm": float(e[at])} for w, e in sorted(zip(blocks, each), key=lambda x: -x[1][at])[:12]], "count": sum(w["cycles"] for w in blocks),
             "beside": [{"what": "a support" if zone[n[0]] == 1 else "where two parts meet", "life": life(sure[n].max()), "at": work.tell(b, n[sure[n].argmax()])} for n in beside]}
    more = u[True] + top["to"] * u[False]
    return {"level": level}, facts, {"stress": _look(b, more, half * fe.mises(s[False]), "MPa", "half the stress range of the largest swing", at)}, at


def _blocks(o: dict, root) -> list[dict]:
    trace = o.get("trace")
    if trace is not None:
        if isinstance(trace, dict):
            if not {"run", "what"} <= set(trace):
                raise CommandError('write trace as {"run": 3, "what": "V(OUT)", "times": 0.5}, or as a list of numbers')
            if root is None:
                raise CommandError("a kept run needs a design that is saved")
            y = runs.reader(root, int(trace["run"])).line(trace["what"]).y * float(trace.get("times", 1))
        else:
            y = trace
        out = tiring.gathered(tiring.rainflow(y))
        if not out:
            raise CommandError("the load never changes, so nothing wears out")
        return out
    out = []
    for w in o.get("blocks") or [{"cycles": 1}]:
        if not isinstance(w, dict) or set(w) - {"cycles", "from", "to"}:
            raise CommandError('write blocks as [{"cycles": 1000, "from": 0, "to": 1}], from and to being multiples of the loads')
        w = {"cycles": float(w.get("cycles", 1)), "from": float(w.get("from", 0)), "to": float(w.get("to", 1))}
        if w["cycles"] <= 0 or w["from"] == w["to"]:
            raise CommandError("a block needs more than 0 cycles, and a from that isn't its to")
        out.append(w)
    return out


OPTIONS = {"steady": set(), "vibration": {"modes", "sweep", "random"}, "fatigue": {"blocks", "trace"}}


def work_out(data: dict, params: dict, on, supports=None, loads=None, kind: str = "steady", mesh: str = "normal", gap: float = .05, layers=None, root=None, **options) -> tuple[dict, dict]:
    """The answer as facts, and what pictures of it need. The arguments are those of atlas_stress; root is the design's folder, for reading its kept runs."""
    if mesh not in MESH:
        raise CommandError(f"mesh is one of {', '.join(MESH)}")
    options = {k: v for k, v in options.items() if v}
    m = Model(data, params)
    ask = _ask(m, on, supports, loads, kind, layers)
    if odd := set(options) - OPTIONS[kind]:
        raise CommandError(f"{', '.join(sorted(odd))} doesn't go with kind {kind!r}")
    if kind != "vibration" and not ask.loads and not any(s["move"] for s in ask.supports):
        raise CommandError('give at least one load, such as {"on": "lid.top", "force": [0, 0, -10]}')
    if kind == "fatigue":
        options["blocks"] = _blocks(options, root)
        for c in ask.comps:
            tiring.tired(m.components[c].material, 1.0)
        if all(w["steady"] for w in ask.loads) and not any(s["move"] for s in ask.supports):
            raise CommandError("every load is steady, so nothing comes and goes; leave steady out of the one that does")
    facts, seen = _run(Job(m, ask, float(gap), mesh), options)
    return _plain({"kind": kind, "on": ask.comps, "mesh": mesh, **facts}), seen


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


# ---- in words

def _n(v: float) -> str:
    return "0" if abs(v) < 1e-12 else f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"


def _vec(v) -> str:
    tiny = 1e-5 * max(map(abs, v))
    return "[" + ", ".join(_n(0 if abs(x) <= tiny else x) for x in v) + "]"


def _times(v: float) -> str:
    if v == math.inf:
        return f"more than {tiring.MOST:,.0f} times"
    return "less than once" if v < 1 else f"about {float(f'{v:.2g}'):,.0f} times"


def _spot(w: dict) -> str:
    return f"{w['component']} at [{', '.join(f'{x:.4g}' for x in w['at'])}] (in its own axes)" + (", in a sharp inner corner" if w["sharp_inner_corner"] else "")


def _within_words(f: dict, k: str) -> str:
    o = f["off"].get(k)
    if not o or not math.isfinite(o["share"]):
        return ""
    return f" ±{max(o['share'] * 100, .1):.2g} %" if o["settled"] else " (not settled: it still changes with the mesh)"


def words(f: dict) -> str:
    out = []
    if f["kind"] == "steady":
        out.append(f"Largest deflection {_n(f['deflection'])} mm{_within_words(f, 'deflection')}, {_vec(f['deflection_way'])}, on {_spot(f['deflection_at'])}.")
        out.append(f"Hardest worked place: {_spot(f['stress_at'])}. Stress (von Mises) {_n(f['stress'])} MPa{_within_words(f, 'stress')}; {f['material']} yields at {_n(f['yields'])} MPa. Safety factor {_n(f['safety'])}.")
        if f["between_layers"]:
            w = f["layers"]
            how = f"coming apart: {_n(w['pull'])} MPa pulls across them and {_n(w['shear'])} MPa shears" if w["pull"] > 0 else f"sliding on each other: {_n(w['shear'])} MPa shears, while {_n(-w['pull'])} MPa presses them together, which isn't counted as a help"
            out.append(f"That is for the layers of the print {how}. They bear about {_n(w['bears'])} MPa in a straight pull.")
        if f["safety"] < 1:
            out.append("It gives there. Past that point these numbers no longer hold, because they take the material as springy.")
        for w in f["beside"]:
            out.append(f"Harder worked right beside {w['what']}, which is left out above: {_n(w['stress'])} MPa on {_spot(w['at'])}, safety {_n(w['safety'])}. A rigid hold or a glued rim exaggerates this, so judge it by eye.")
        if f.get("buckling"):
            out.append(f"It would buckle at {_n(f['buckling'])} times these loads if it were perfectly straight; real parts buckle sooner.")
        if len(f["components"]) > 1:
            out.append("Each component, weakest first: " + "; ".join(f"{c['component']} {_n(c['stress'])} MPa, safety {_n(c['safety'])}{' between layers' if c['between_layers'] else ''}" for c in f["components"][:12]) + ".")
        for r in f["reactions"]:
            out.append(f"Support at {r['at']} pushes with {_vec(r['force'])} N and turns with {_vec(r['torque'])} N·m.")
        if f["joints"]:
            out.append("Carried between parts: " + "; ".join(f"{j['b']} on {j['a']} {_vec(j['force_on_a'])} N" for j in f["joints"][:16]) + ".")
    elif f["kind"] == "vibration":
        out.append(("Free in space, so its six ways of drifting are left out. " if f["free"] else "") + "Natural frequencies: " + "; ".join(
            f"{i + 1}: {_n(w['hz'])} Hz, mostly {w['moves']} along {max(zip(map(abs, w['way']), 'xyz'))[1]}" for i, w in enumerate(f["modes"])) + f". The lowest{_within_words(f, 'lowest') or ' is as found on one mesh'}.")
        if "stress" in f:
            how = f"worst at {_n(f['sweep']['worst_hz'])} Hz" if "sweep" in f else f"three times the RMS, for {_n(f['random']['input_g_rms'])} g RMS of shaking"
            x = f.get("sweep") or f["random"]
            out.append(f"Shaken ({how}, damping {x['damping']:g}): stress swings by {_n(f['stress'])} MPa either way{_within_words(f, 'stress')} on {_spot(f['stress_at'])}, on top of {_n(f['steady'])} MPa steady. "
                       f"Safety factor {_n(f['safety'])} against {f['material']} giving{' between the layers' if f['between_layers'] else ''}. It moves {_n(f['deflection'])} mm.")
            out.append("Stress and movement at a resonance grow almost as fast as damping falls, and damping is a guess until it is measured.")
        if "hours" in f:
            h = f["hours"]
            much = lambda v: "without end" if v == math.inf else f"{_n(v)} hours"
            out.append(f"At that shaking it lasts {much(h['surely'])} with a design margin, {much(h['lasts'])} on average. Fatigue figures: {h['from']}.")
    else:
        sets = " of that list" if f["count"] != 1 else ""
        out.append(f"It lasts {_times(f['life'])}{sets} with a design margin, {_times(f['life_average'])} on average.")
        out.append(f"It cracks first on {_spot(f['stress_at'])}{', between the layers' if f['between_layers'] else ''}: in the largest swing {f['material']} there sees ±{_n(f['swing'])} MPa round {_n(f['middle'])} MPa, as bad as ±{_n(f['level'])} MPa{_within_words(f, 'level')} round 0.")
        if len(f["blocks"]) > 1:
            total = sum(w["harm"] for w in f["blocks"]) or 1
            out.append("Most of the harm: " + "; ".join(f"{w['cycles']:g} × from {_n(w['from'])} to {_n(w['to'])}: {w['harm'] / total:.0%}" for w in f["blocks"][:5]) + ".")
        for w in f["beside"]:
            out.append(f"Sooner right beside {w['what']}, {_times(w['life'])}, on {_spot(w['at'])}; a rigid hold or a glued rim exaggerates this.")
        out.append(f"Fatigue figures: {f['from']}. Real life easily differs by ten times.")
    if f.get("stress_at", {}).get("sharp_inner_corner"):
        out.append("In a perfectly sharp inner corner stress has no true value: the finer the mesh, the higher it reads. Round the corner in the design to get one.")
    if f["touching"]:
        out.append(f"Glued where they touch: {', '.join(w['a'] + '-' + w['b'] for w in f['touching'][:16])}.")
    out += f["notes"]
    out.append(f"Meshes: {', '.join(f'{r['tetrahedra']:,}' for r in f['meshes'])} tetrahedra; {f['mass'] * 1000:.4g} g.")
    return "\n".join(out)


# ---- kept with the design

def of(data: dict) -> dict[str, dict]:
    return data["rules"].get(CASES, {})


@command
def add_load_case(d: Design, name: str, on: list[str], supports: list[dict], loads: list[dict], needs: dict, kind: str = "steady", why: str = "", options: dict | None = None):
    """Keep a question about strength with the design, and what its answer has to be: what atlas_stress takes (on, supports, loads, kind, and in options anything else, such as {"sweep": {...}} or {"mesh": "fine"}).
    needs: any of {"safety": 2, "deflection": 0.5, "buckling": 3, "frequency": 80, "life": 100000}: safety, buckling, lowest frequency (Hz) and life (times) at least that, deflection (mm) at most that.
    It is worked out by atlas_stress with case=name; atlas_check says when it isn't met, or hasn't been worked out since the design changed."""
    check_id(name)
    if not isinstance(needs, dict) or not needs or set(needs) - set(NEEDS):
        raise CommandError(f"needs is one or more of {', '.join(NEEDS)}, such as {{\"safety\": 2}}")
    wanted = {"steady": {"safety", "deflection", "buckling"}, "vibration": {"frequency", "safety", "deflection"}, "fatigue": {"life"}}
    if kind in wanted and (odd := set(needs) - wanted[kind]):
        raise CommandError(f"{', '.join(sorted(odd))} doesn't come out of kind {kind!r}, which gives {', '.join(sorted(wanted[kind]))}")
    for k, v in needs.items():
        if _one(v, d.params, k) <= 0:
            raise CommandError(f"{k} must be more than 0")
    options = dict(options or {})
    if odd := set(options) - {"mesh", "gap", "layers", *OPTIONS.get(kind, ())}:
        raise CommandError(f"options can't have {', '.join(sorted(odd))} for kind {kind!r}")
    if kind == "vibration" and not (options.get("sweep") or options.get("random")) and set(needs) - {"frequency"}:
        raise CommandError("safety and deflection need shaking: put a sweep or random in options")
    if d.root is None:
        raise CommandError("a load case needs a design that is saved")
    m = Model.of(d)
    _ask(m, on, supports, loads, kind, options.get("layers"))
    d.data["rules"].setdefault(CASES, {})[name] = {"on": _some(on), "supports": supports, "loads": loads, "needs": needs, "kind": kind, **({"options": options} if options else {}), **({"why": why} if why else {})}
    return f"{name} is kept; work it out with atlas_stress(case=\"{name}\")"


@command
def remove_load_case(d: Design, name: str):
    """Delete a load case."""
    table = of(d.data)
    get(table, name, "load case")
    del table[name]
    if not table:
        del d.data["rules"][CASES]


def fingerprint(data: dict, case: dict) -> str:
    """Changes whenever something that could change the answer does. The circuit and colours don't."""
    asm = data["assembly"]
    core = {"version": VERSION, "case": {k: v for k, v in case.items() if k not in ("needs", "why")}, "params": data.get("params"), "surroundings": [data.get("surroundings", {}).get(k) for k in ("place", "gravity", "temperature")],
            "parts": {k: {a: b for a, b in v.items() if a != "color"} for k, v in data["parts"].items()}, "components": asm["components"], "joints": asm["joints"], "groups": asm.get("groups"), "solids": data.get("solids")}
    if any(p.get("library") == "pcb" for p in data["parts"].values()):
        core["pcb"] = data["pcb"]
    return hashlib.sha1(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _file(root, name: str):
    from pathlib import Path
    return Path(root) / ".atlas" / SEEN / f"{name}.json"


def kept(root, name: str) -> dict | None:
    try:
        return json.loads(_file(root, name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def work_out_case(design: Design, name: str) -> tuple[dict, dict]:
    """Works a kept case out and keeps the answer beside the design. Slow; not for inside a command."""
    case = get(of(design.data), name, "load case")
    mark = fingerprint(design.data, case)
    facts, seen = work_out(design.data, design.params, case["on"], case["supports"], case["loads"], case["kind"], root=design.root, **case.get("options", {}))
    path = _file(design.root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    runs._write(path, json.dumps({"print": mark, "facts": facts}).encode())
    return facts, seen


def judge(facts: dict, needs: dict, params: dict) -> list[tuple[bool, str, float | None, float, bool]]:
    """For each need: whether it is met, how to say it, what was found, what was wanted, and whether that is open to doubt."""
    out = []
    for k, want in needs.items():
        name, way, unit = NEEDS[k]
        want = float(number(want, params))
        got = facts["modes"][0]["hz"] if k == "frequency" else facts.get(k)
        if k == "buckling" and got is None:
            got = math.inf
        ok = got is not None and (got <= want if k == "deflection" else got >= want)
        said = "wasn't worked out" if got is None else f"is {'beyond what was looked at' if got == math.inf else _n(got) + (' ' + unit if unit else '')}"
        less = [w for w in facts.get("beside", ()) if k in w and w[k] < want]
        off = facts.get("off", {}).get({"safety": "used", "frequency": "lowest"}.get(k, k))
        room = off["share"] * (1 if off["settled"] else 3) if off else 0
        close = ok and bool(off) and got != math.inf and not (got * (1 + room) <= want if k == "deflection" else got / (1 + room) >= want)
        but = f"; right beside {less[0]['what']} it reads only {_n(less[0][k])}, which is not counted" if less else ""
        but += "; that is closer than the mesh can tell" if close else ""
        out.append((ok, f"{name} {said} and must be {way} {_n(want)}{' ' + unit if unit else ''}{but}", got, want, bool(less or close)))
    return out


def standing(design) -> list[dict]:
    """Each load case and how it stands: met, missed, old when the design has changed since, or unrun."""
    out = []
    for name, case in of(design.data).items():
        had = kept(design.root, name) if design.root is not None else None
        row = {"name": name, "why": case.get("why", ""), "on": case["on"], "said": [], "state": "unrun"}
        if had:
            got = judge(had["facts"], case["needs"], design.params)
            met = all(g[0] for g in got)
            row.update(said=got, was=met, state="old" if had["print"] != fingerprint(design.data, case) else "met" if met else "missed")
        out.append(row)
    return out


def in_words(row: dict) -> str:
    why = f" ({row['why']})" if row["why"] else ""
    if row["state"] == "unrun":
        return f"{row['name']}: not worked out yet{why}"
    if row["state"] == "old":
        return f"{row['name']}: the design has changed since it was worked out, when it was {'met' if row['was'] else 'not met'}{why}"
    return f"{row['name']}: {'met' if row['state'] == 'met' else 'NOT MET'}{why}. " + "; ".join(g[1] for g in row["said"])


@rule("L01", "Load case", "sim", ERROR)
def load_cases(ctx):
    """A load case kept with add_load_case isn't met, or hasn't been worked out for the design as it is now."""
    if ctx.design.root is None:
        return
    for row in standing(ctx.design) if of(ctx.data) else []:
        why = f" ({row['why']})" if row["why"] else ""
        if row["state"] == "met":
            for _, said, got, want, doubt in row["said"]:
                if doubt:
                    yield found(f"Load case {row['name']}{why} is met, but not for certain: {said}.", "Look at that place in the picture, and work it out with a finer mesh or a softer support if it matters.", WARNING, "Load case in doubt", got, want, items=[row["name"]])
        elif row["state"] == "missed":
            for ok, said, got, want, _ in row["said"]:
                if not ok:
                    yield found(f"In load case {row['name']}{why}, {said}.", f"Change the design, then work it out again with atlas_stress(case=\"{row['name']}\").", ERROR, "Load case not met", got, want, items=[row["name"]])
        else:
            yield found(in_words(row).replace(": ", " is ", 1) + "." if row["state"] == "unrun" else in_words(row) + ".", f"Work it out with atlas_stress(case=\"{row['name']}\").", WARNING, "Load case not checked", items=[row["name"]])
