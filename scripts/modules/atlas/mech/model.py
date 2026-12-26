"""The assembly: every component's exact solid, placed by its joints."""
from __future__ import annotations

import fnmatch
import itertools
import json
import math
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..expr import number
from .part import THREADS, Built, Connector, FeatureError, build_part
from build123d import Compound, Location, Part, Pos, Rot, Vector  # noqa: E402

MATERIALS = {  # density g/cm³, yield MPa, colour, finish
    "PETG": (1.27, 50, (.13, .15, .17), "plastic"), "PLA": (1.24, 55, (.82, .83, .82), "plastic"), "ABS": (1.04, 40, (.12, .13, .14), "plastic"),
    "nylon": (1.14, 70, (.1, .1, .11), "plastic"), "polycarbonate": (1.20, 62, (.75, .82, .85), "clear"), "acrylic": (1.18, 70, (.8, .87, .9), "clear"),
    "aluminium 6061": (2.70, 276, (.68, .7, .72), "metal"), "steel": (7.85, 250, (.5, .52, .55), "metal"), "steel A2": (7.90, 450, (.62, .65, .68), "metal"),
    "titanium": (4.43, 880, (.55, .54, .53), "metal"), "brass": (8.50, 300, (.78, .6, .27), "metal"), "plywood": (.68, 30, (.72, .56, .38), "plastic"), "FR4": (1.85, 300, (.02, .25, .16), "pcb"), "rubber": (1.20, 10, (.05, .05, .055), "rubber"),
}
ALSO_CALLED = {"aluminium": "aluminium 6061", "aluminum": "aluminium 6061", "aluminum 6061": "aluminium 6061", "6061": "aluminium 6061", "mild steel": "steel", "carbon steel": "steel",
               "stainless steel": "steel A2", "stainless": "steel A2", "steel 304": "steel A2", "304": "steel A2", "ti-6al-4v": "titanium", "pc": "polycarbonate", "pmma": "acrylic", "pa": "nylon",
               "pa12": "nylon"}
FREEDOM = {  # directions each joint leaves free: translations x y z, rotations x y z, in the joint frame
    "rigid": "", "revolute": "rz", "slider": "tz", "cylindrical": "tz rz", "planar": "tx ty rz", "ball": "rx ry rz"}
FLIP = Rot(180, 0, 0)
_cache: OrderedDict[str, Built | FeatureError] = OrderedDict()
_known: dict[tuple, object] = {}
_serials = itertools.count()


def known(key: tuple, work):
    """What was found before for two shapes that lie the same way to each other. A design often repeats one thing many times, and most of it stays as it was from one change to the next."""
    out = _known.get(key, _known)
    if out is _known:
        if len(_known) >= 200000:
            _known.clear()
        out = _known[key] = work()
    return out


def seen_from(A: np.ndarray, B: np.ndarray) -> bytes:
    """Where B is as seen from A, both 3×4, to a millionth of a millimetre."""
    turn = A[:, :3].T
    return (np.round(np.column_stack([turn @ B[:, :3], turn @ (B[:, 3] - A[:, 3])]), 6) + 0.0).tobytes()


def material_name(name) -> str | None:
    """The table's name for a material, whatever its case or common alias. None if it isn't known."""
    key = " ".join(str(name).lower().split())
    return next((k for k in MATERIALS if k.lower() == key), ALSO_CALLED.get(key))


def material(name: str):
    name = material_name(name)
    return MATERIALS.get(name) or (1.2, 40, (.5, .52, .55), "plastic")


def _once(built: Built, name: str, work):
    kept = built.__dict__.setdefault("_kept", {})
    if name not in kept:
        kept[name] = work()
    return kept[name]


@dataclass
class Component:
    id: str
    part: str
    built: Built
    loc: Location
    material: str
    placed: bool = True
    via: str | None = None

    @cached_property
    def shape(self) -> Part:
        return self.loc * self.built.solid

    @cached_property
    def centre(self) -> tuple[float, float, float]:
        return tuple(self.shape.center())

    @cached_property
    def mass(self) -> float:
        return _once(self.built, "volume", lambda: self.built.solid.volume) * material(self.material)[0] / 1000

    def connector(self, name: str) -> Connector:
        if name not in self.built.connectors:
            raise ValueError(f"{self.id} has no connector {name!r}; it has {', '.join(self.built.connectors) or 'none'}")
        return self.built.connectors[name]

    def world(self, name: str) -> Location:
        return self.loc * self.connector(name).loc

    @property
    def mesh(self):
        return _once(self.built, "mesh", lambda: manifold(self.built.solid))

    @property
    def serial(self) -> int:
        """The same for components of one shape."""
        return _once(self.built, "serial", lambda: next(_serials))


@dataclass
class Joint:
    id: str
    type: str
    a: str
    b: str
    data: dict
    ends: list[tuple[str, str]] = field(default_factory=list)
    value: float = 0.0


def part_built(data: dict, params: dict, name: str) -> Built:
    spec = data["parts"][name]
    key = json.dumps([spec, params, data["pcb"] if spec.get("library") == "pcb" else None,
                      {r: [s["type"], s.get("props")] for r, s in data["circuit"]["symbols"].items()} if spec.get("library") == "pcb" else None,
                      [f.get("solid") in data.get("solids", {}) for f in spec.get("features", []) if f.get("type") == "step"]],
                     sort_keys=True, default=str)
    if key not in _cache:
        try:
            if spec.get("library") == "pcb":
                from ..elec.board3d import board_solid
                _cache[key] = board_solid(data)
            elif spec.get("library"):
                from .hardware import LIBRARY
                fn = LIBRARY[spec["library"]][0]
                _cache[key] = fn(**{k: (v if isinstance(v, str) and not v.startswith("=") else number(v, params)) for k, v in spec.get("params", {}).items()})
            else:
                _cache[key] = build_part(spec, params, data.get("solids"))
        except FeatureError as e:
            _cache[key] = e
        except (ValueError, KeyError, TypeError) as e:
            _cache[key] = FeatureError("", str(e))
        while len(_cache) > 400:
            _cache.popitem(last=False)
    _cache.move_to_end(key)
    got = _cache[key]
    if isinstance(got, FeatureError):
        raise got
    return got


def _steps(far: float, thin: float) -> np.ndarray:
    return np.concatenate([[.15, .5], np.arange(1, 6, 1.0), np.linspace(6, max(far, 7), int(min(28, max(6, far / thin))))])


class _Room:
    """How far the parts that are still in place reach, with any one of them left out."""

    def __init__(self, boxes: np.ndarray, there: np.ndarray):
        self.there, n = there, int(there.sum())
        rows = np.flatnonzero(there)
        ends = np.column_stack([boxes[rows, :3], -boxes[rows, 3:]])
        order = np.argsort(ends, axis=0, kind="stable")[:2]
        self.who, self.ends, self.n = rows[order], np.take_along_axis(ends, order, 0), n

    def without(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        e = np.where(self.who[0] == row, self.ends[min(1, self.n - 1)], self.ends[0])
        return e[:3], -e[3:]


def split_end(ref: str) -> tuple[str, str]:
    comp, dot, con = ref.partition(".")
    if not dot:
        raise ValueError(f"{ref!r}: write component.connector, e.g. lid.bottom")
    return comp, con


class Model:
    def __init__(self, data: dict, params: dict):
        self.data, self.params = data, params
        self.components: dict[str, Component] = {}
        self.joints: dict[str, Joint] = {}
        self.part_errors: dict[str, FeatureError] = {}
        self.joint_errors: dict[str, str] = {}
        self.mesh_errors: dict[str, str] = {}
        self.order: list | None = None      # how it comes apart, once that is worked out
        self._build()

    @classmethod
    def of(cls, design) -> "Model":
        return cls(design.data, design.params)

    def _build(self):
        asm = self.data["assembly"]
        for cid, c in asm["components"].items():
            name = c["part"]
            if name in self.part_errors:
                continue
            try:
                built = part_built(self.data, self.params, name)
            except FeatureError as e:
                self.part_errors[name] = e
                continue
            except KeyError:
                self.part_errors[name] = FeatureError("", f"there is no part {name!r}")
                continue
            spec = self.data["parts"][name]
            mat = spec.get("material")
            if not mat and spec.get("library"):
                from .hardware import LIBRARY
                mat = LIBRARY.get(spec["library"], (0, 0, "FR4"))[2]
            at = [number(v, self.params) for v in c.get("at", (0, 0, 0))]
            rot = [number(v, self.params) for v in c.get("rot", (0, 0, 0))]
            self.components[cid] = Component(cid, name, built, Location(tuple(at), tuple(rot)), mat or "PETG", placed=bool(c.get("ground")))
        for jid, j in asm["joints"].items():
            try:
                if j["type"] == "fastener":
                    ends = [split_end(j["screw"]), *[split_end(t) for t in j["through"]], *([split_end(j["into"])] if j.get("into") else [])]
                    joint = Joint(jid, "fastener", j["through"][0], j["screw"], j, ends)
                else:
                    ends = [split_end(j["a"]), split_end(j["b"])]
                    joint = Joint(jid, j["type"], j["a"], j["b"], j, ends, number(j.get("value", 0), self.params))
                for comp, con in ends:
                    if comp not in self.components:
                        if comp in asm["components"]:
                            break
                        raise ValueError(f"there is no component {comp!r}")
                    self.components[comp].connector(con)
                else:
                    self.joints[jid] = joint
            except ValueError as e:
                self.joint_errors[jid] = str(e)
        self._place()

    def transform(self, j: Joint, value: float | None = None) -> Location:
        """From connector a's frame to connector b's frame."""
        v = j.value if value is None else value
        off, ang = number(j.data.get("offset", 0), self.params), number(j.data.get("angle", 0), self.params)
        t = Pos(0, 0, off)
        if j.type in ("slider", "cylindrical"):
            t = t * Pos(0, 0, v)
        elif j.type in ("revolute", "planar"):
            ang += v
        if j.data.get("shift") or j.data.get("tilt"):
            t = Location(*(tuple(number(v, self.params) for v in j.data.get(k) or (0, 0, 0)) for k in ("shift", "tilt"))) * t
        return t * Rot(0, 0, ang) * (Location() if j.data.get("flush") else FLIP)

    def _place(self, override: dict[str, float] | None = None):
        todo = list(self.joints.values())
        progress = True
        while progress:
            progress, later = False, []
            for j in todo:
                if j.type == "fastener":
                    (sc, scon), (host, hcon) = j.ends[0], j.ends[1]
                    A, B, acon, bcon = self.components[host], self.components[sc], hcon, scon
                else:
                    (ac, acon), (bc, bcon) = j.ends
                    A, B = self.components[ac], self.components[bc]
                if A.placed == B.placed:
                    later.append(j)
                    continue
                T = self.transform(j, (override or {}).get(j.id))
                if A.placed:
                    seat = Pos(0, 0, -A.connector(acon).seat) if j.type == "fastener" else Location()
                    B.loc = A.loc * A.connector(acon).loc * seat * T * B.connector(bcon).loc.inverse()
                    B.placed, B.via = True, j.id
                    B.__dict__.pop("shape", None)
                elif j.type != "fastener":
                    A.loc = B.loc * B.connector(bcon).loc * T.inverse() * A.connector(acon).loc.inverse()
                    A.placed, A.via = True, j.id
                    A.__dict__.pop("shape", None)
                else:
                    later.append(j)
                    continue
                progress = True
            todo = later
        self.floating = [c.id for c in self.components.values() if not c.placed]

    @cached_property
    def meshes(self) -> dict:
        """The joints that gears tie to another one. What can't be is in mesh_errors."""
        from .meshed import mesh
        out, self.mesh_errors = {}, {}
        for j in self.joints.values():
            if a := j.data.get("geared"):
                try:
                    if a not in self.joints:
                        raise ValueError(f"{j.id} follows {a}, which isn't there any more")
                    out[j.id] = mesh(self, a, j.id)
                except ValueError as e:
                    self.mesh_errors[j.id] = str(e)
        return out

    def spread(self, values: dict[str, float]) -> dict[str, float]:
        """These joint values, with those that gears bring along."""
        if not any(j.data.get("geared") for j in self.joints.values()):
            return values
        out, going = dict(values), True
        while going:
            going = False
            for x in self.meshes.values():
                for near, far, ratio in ((x.a, x.b, x.ratio), (x.b, x.a, 1 / x.ratio)):
                    if near in out and far not in out:
                        out[far] = self.joints[far].value + ratio * (out[near] - self.joints[near].value)
                        going = True
        return out

    def posed(self, values: dict[str, float], alone=False) -> dict[str, Location]:
        """Component locations with some joints moved, without disturbing this model. alone: as if no gears turned each other."""
        values = values if alone else self.spread(values)
        keep = {k: (c.loc, c.placed, c.via) for k, c in self.components.items()}
        try:
            for k, c in self.components.items():
                c.placed = bool(self.data["assembly"]["components"][k].get("ground"))
            self._place(values)
            return {k: c.loc for k, c in self.components.items()}
        finally:
            for k, (loc, placed, via) in keep.items():
                c = self.components[k]
                c.loc, c.placed, c.via = loc, placed, via
                c.__dict__.pop("shape", None)
            self.floating = [c.id for c in self.components.values() if not c.placed]

    def find(self, pattern: str) -> list[Component]:
        hit = [c for c in self.components.values() if fnmatch.fnmatchcase(c.id, pattern)]
        if not hit:
            raise ValueError(f"no component matches {pattern!r}")
        return hit

    def moved_by(self, j: Joint, alone=False) -> list[str]:
        """Everything that was placed by way of this joint, and of those that gears tie to it."""
        movers = {k for k in ({j.id} if alone else self.spread({j.id: j.value})) if self.joints[k].type in ("revolute", "planar", "slider", "cylindrical")}
        ways = self._ways
        return [k for k, c in self.components.items() if c.placed and not movers.isdisjoint(ways[k])]

    @property
    def _ways(self) -> dict[str, frozenset]:
        """The joints between the ground and each component."""
        via = {k: c.via for k, c in self.components.items()}
        if (kept := self.__dict__.get("_kept_ways")) and kept[0] == via:
            return kept[1]
        out: dict = {}
        for k in via:
            chain = []
            while k and k not in out:
                chain.append(k)
                ends = [e[0] for e in self.joints[via[k]].ends[:2]] if via[k] in self.joints else []
                k = next((e for e in ends if e != k), None)
            for c in reversed(chain):
                out[c] = out.get(k, frozenset()) | ({via[c]} if via[c] in self.joints else set())
                k = c
        self.__dict__["_kept_ways"] = via, out
        return out

    def motion(self, j: Joint, carried: list[str]):
        """A function from a joint value to the 3×4 matrix that takes what it carries from where it is now to there, and the axis."""
        carries_a = j.ends[0][0] in carried
        comp, con = j.ends[1 if carries_a else 0]
        axis = self.components[comp].world(con)
        back, turn, side = axis.inverse(), j.type == "revolute", -1 if carries_a and j.data.get("flush") else 1

        def at(v: float) -> np.ndarray:
            step = side * (v - j.value)
            return _mat(axis * (Rot(0, 0, step) if turn else Pos(0, 0, step)) * back)
        return at, _mat(axis)

    def touching(self, tol: float) -> dict[str, set[str]]:
        items = [c for c in self.components.values() if c.placed]
        at, meshes, boxes = _laid(items)
        out = {c.id: set() for c in items}
        for i, k in _pairs(boxes, tol):
            a, b = items[i], items[k]
            if known(("gap", tol, a.serial, b.serial, seen_from(at[i], at[k])), lambda: meshes[i].min_gap(meshes[k], tol * 2) <= tol):
                out[a.id].add(b.id)
                out[b.id].add(a.id)
        return out

    def gap(self, a: str, b: str) -> float:
        return min(x.shape.distance_to(y.shape) for x in self.find(a) for y in self.find(b) if x is not y)

    def size(self, pattern="*") -> tuple[float, float, float]:
        s = Compound(children=[c.shape for c in self.find(pattern)]).bounding_box().size
        return s.X, s.Y, s.Z

    def fastened(self) -> dict[frozenset, Joint]:
        """Pairs that overlap by design: a screw's thread in the thing it screws into."""
        out = {}
        for j in self.joints.values():
            if j.type == "fastener" and j.data.get("into"):
                out[frozenset((j.ends[0][0], j.ends[-1][0]))] = j
        return out

    def overlaps(self, exact=True) -> list[dict]:
        """Pairs of parts that occupy the same space, with the volume and place."""
        items = [c for c in self.components.values() if c.placed]
        at, meshes, boxes = _laid(items)
        thread = self.fastened()
        out = []
        for i, k in _pairs(boxes):
            a, b = items[i], items[k]
            way = a.serial, b.serial, seen_from(at[i], at[k])
            vol = known(("mesh", *way), lambda: (meshes[i] ^ meshes[k]).volume())
            if vol < 1e-4:
                continue
            if exact:
                vol = known(("solid", *way), lambda: sum(x.volume for x in _common(a, b)))
                if vol < 1e-3:
                    continue
            j = thread.get(frozenset((a.id, b.id)))
            if j is not None:
                size = self.components[j.ends[0][0]].connector(j.ends[0][1]).thread
                tap = self.components[j.ends[-1][0]].connector(j.ends[-1][1]).d or 0
                ring = math.pi / 4 * (float(size[1:]) ** 2 - tap ** 2) if size else 0
                if vol <= ring * (self.engagement(j)[0] + .1) * 1.05 + 1e-3:
                    continue
            if exact:
                bb = Compound(children=_common(a, b)).bounding_box()
                box = (*tuple(bb.min), *tuple(bb.max))
            else:
                box = (meshes[i] ^ meshes[k]).bounding_box()
            out.append({"a": a.id, "b": b.id, "volume": vol, "box": [float(x) for x in box]})
        return out

    @cached_property
    def _spread(self) -> tuple:
        items = [c for c in self.components.values() if c.placed]
        return (items, *_laid(items))

    def would_hit(self, id: str, built: Built, seconds=.25) -> tuple[list[str], bool]:
        """What a component would newly run into if it were built like this, as far as that is known within the time, and whether that is all.
        Parts held by a connector that moves with the change are left out, since they go along."""
        c, begun = self.components[id], time.perf_counter()
        moved = {k for k, a in c.built.connectors.items() if k not in built.connectors or not np.allclose(_mat(a.loc), _mat(built.connectors[k].loc), atol=1e-4)}
        near: dict[str, set] = {}
        for j in self.joints.values():
            for a, _ in j.ends:
                near.setdefault(a, set()).update(b for b, _ in j.ends if b != a)
        along = [b for j in self.joints.values() if any(a == id and k in moved for a, k in j.ends) for b, _ in j.ends if b != id]
        out = {id}
        while along:
            if (b := along.pop()) not in out:
                out.add(b)
                along += near.get(b, ())
        fastened = {x for pair in self.fastened() if id in pair for x in pair}
        items, _, meshes, boxes = self._spread
        T = _mat(c.loc)
        was, now = c.mesh.transform(T), Component(id, c.part, built, c.loc, c.material).mesh.transform(T)
        box, hits = now.bounding_box(), []
        for k in np.flatnonzero((boxes[:, :3] < box[3:]).all(1) & (boxes[:, 3:] > box[:3]).all(1)):
            if time.perf_counter() - begun > seconds:
                return hits, False
            o = items[k].id
            if o not in out and o not in fastened and (now ^ meshes[k]).volume() > .05 and (was ^ meshes[k]).volume() <= .05:
                hits.append(o)
        return hits, True

    def engagement(self, j: Joint) -> tuple[float, float]:
        """How far a screw goes into its thread, and how much thread there is."""
        s = self.components[j.ends[0][0]]
        seat = s.connector(j.ends[0][1])
        host = self.components[j.ends[-1][0]]
        into = host.connector(j.ends[-1][1])
        tip = s.loc * seat.loc * Pos(0, 0, seat.depth or 0)
        local = host.world(j.ends[-1][1]).inverse() * tip
        inside = -local.position.Z
        return max(0.0, min(inside, into.depth or inside)), into.depth or 0.0

    def freedom(self) -> dict:
        """Degrees of freedom left in the whole assembly, and which components can move."""
        moving = [c.id for c in self.components.values() if not self.data["assembly"]["components"][c.id].get("ground")]
        root = {c: c for c in moving} | {"": ""}        # "" is the ground

        def top(c):
            c = c if c in root else ""
            while root[c] != c:
                root[c] = c = root[root[c]]
            return c

        def tie(a, b):
            a, b = top(a), top(b)
            root[b if a == "" else a] = a if a == "" else b
        # Parts that are held rigidly move as one body, and bodies that no joint connects can be worked out apart. Neither changes the answer.
        loose = []
        for j in self.joints.values():
            if j.type in ("rigid", "fastener"):
                for e in j.ends[1:]:
                    tie(j.ends[0][0], e[0])
            else:
                loose.append(j)
        body = {c: top(c) for c in moving}
        bodies = [b for b in dict.fromkeys(body.values()) if b]
        for j in loose:
            a, b = (top(e[0]) for e in j.ends)
            if a and b:
                tie(a, b)
        groups: dict = {}
        for b in bodies:
            groups.setdefault(top(b), []).append(b)
        rows: dict = {g: [] for g in groups}
        for j in loose:
            a, b = (body.get(e[0], "") for e in j.ends)
            if a == b:
                continue
            at = _mat(self.components[j.ends[0][0]].world(j.ends[0][1]))
            group = groups[top(a or b)]
            for kind in ("t", "r"):
                for k, ax in enumerate("xyz"):
                    if kind + ax in FREEDOM[j.type].split():
                        continue
                    u, row = at[:, k], np.zeros(6 * len(group))
                    for c, sign in ((b, 1), (a, -1)):
                        if c:
                            n = 6 * group.index(c)
                            row[n:n + 6] = np.concatenate([u, np.cross(at[:, 3], u) / 50] if kind == "t" else [np.zeros(3), u]) * sign
                    rows[top(a or b)].append(row)
        dof, free = 0, {}
        for g, group in groups.items():
            null = np.eye(6 * len(group))
            if rows[g]:
                _, s, vt = np.linalg.svd(np.array(rows[g]))
                null = vt[int((s > 1e-6).sum()):]
            dof += len(null)
            for n, b in enumerate(group):
                free[b] = int(np.linalg.matrix_rank(null[:, 6 * n:6 * n + 6], tol=1e-6)) if len(null) else 0
        return {"dof": dof, "moving": {c: free[b] for c, b in body.items() if free.get(b)}}

    def removal_order(self) -> list[tuple[str, tuple[float, float, float]]]:
        """Takes the assembly apart one piece at a time along a clear straight path. Anything left can't be assembled."""
        left = {c.id: c for c in self.components.values() if c.placed}
        at, laid, B = _laid(list(left.values()))
        at, meshes, boxes = dict(zip(left, at)), dict(zip(left, laid)), dict(zip(left, B.tolist()))
        ground = {k for k, c in self.data["assembly"]["components"].items() if c.get("ground")}
        screws = {j.ends[0][0]: j for j in self.joints.values() if j.type == "fastener"}
        order = []
        axes = [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
        names = list(left)
        there, row = np.ones(len(names), bool), {k: i for i, k in enumerate(names)}
        room = _Room(B, there)
        blocked = {}        # what stopped a part from leaving that way: no use trying again until it has gone
        progress = True
        while progress and len(left) > 1:
            progress = False
            for k in sorted(left, key=lambda k: (k in ground, k not in screws, -boxes[k][5])):
                if len(left) == 1 or (k in ground and any(o not in ground for o in left)):
                    continue
                held = [j for j in self.joints.values() if j.type == "fastener" and j.ends[0][0] in left and j.ends[0][0] != k
                        and any(e[0] == k for e in j.ends[1:])]
                if held:
                    continue
                dirs = axes
                if k in screws:
                    z = _mat(self.components[k].world(screws[k].ends[0][1]))[:, 2]
                    dirs = [tuple(-z)]
                else:
                    via = self.components[k].via
                    j = self.joints.get(via) if via else None
                    if j:
                        z = _mat(self.components[j.ends[0][0]].world(j.ends[0][1]))[:, 2]
                        dirs = [tuple(z), tuple(-z), *axes]
                for d in dirs:
                    if blocked.get((k, d)) in left:
                        continue
                    blocked[k, d] = self._in_the_way(k, d, names, B, room, row[k], meshes, screws, at)
                    if blocked[k, d] is None:
                        order.append((k, tuple(float(x) for x in d)))
                        del left[k]
                        there[row[k]] = False
                        room = _Room(B, there)
                        progress = True
                        break
        self.stuck = [k for k in left if k not in ground] if len(left) > 1 else []
        return order

    def _in_the_way(self, k, d, names, boxes, room, row, meshes, screws, at) -> str | None:
        """The first part it would hit on its way out in this direction."""
        d = np.array(d, float)
        b = boxes[row]
        low, high = room.without(row)
        far = float(max(high[i] - b[i] if d[i] > 0 else b[i + 3] - low[i] if d[i] < 0 else 0 for i in range(3))) + 1
        thin = max(1.0, min(b[i + 3] - b[i] for i in range(3)) / 2)
        ok = {screws[k].ends[-1][0]} if k in screws else set()
        steps = _steps(far, thin)
        end = d * steps[-1]
        way = np.concatenate([b[:3] + np.minimum(end, 0), b[3:] + np.maximum(end, 0)])
        others = np.flatnonzero(room.there & (way[:3] < boxes[:, 3:]).all(1) & (boxes[:, :3] < way[3:]).all(1))
        others = [i for i in others if i != row and names[i] not in ok]
        near = boxes[others]
        me = self.components[k]
        most = max(.05, _once(me.built, "bulk", lambda: me.mesh.volume()) * 1e-4)
        for s in steps if others else ():
            t = d * s
            for i in np.flatnonzero((b[:3] + t < near[:, 3:]).all(1) & (near[:, :3] < b[3:] + t).all(1)):
                o = names[others[i]]
                its = self.components[o].serial
                base = known(("mesh", me.serial, its, seen_from(at[k], at[o])), lambda: (meshes[k] ^ meshes[o]).volume())
                there = at[k] + np.column_stack([np.zeros((3, 3)), t])
                if known(("mesh", me.serial, its, seen_from(there, at[o])), lambda: (meshes[k].translate(tuple(t)) ^ meshes[o]).volume()) > base + most:
                    return o
        return None

    def exploded(self, order=None) -> dict[str, np.ndarray]:
        """Offset for each component at full explosion, following the way it comes apart."""
        order = self.removal_order() if order is None else order
        boxes = {c.id: _aabb(c) for c in self.components.values()}
        off = {k: np.zeros(3) for k in self.components}
        gone: list[str] = []
        seq = [k for k, _ in order]
        for idx in range(len(order) - 1, -1, -1):
            k, d = order[idx]
            d = np.array(d)
            stay = [o for o in self.components if o not in seq[:idx + 1]]
            need = 0.0
            for o in stay:
                bo = np.array(boxes[o]) + np.tile(off[o], 2)
                bk = np.array(boxes[k])
                ax = int(np.argmax(np.abs(d)))
                lateral = all(bk[i] < bo[i + 3] + 1 and bk[i + 3] > bo[i] - 1 for i in range(3) if i != ax)
                if lateral:
                    size = min(np.max(bk[3:] - bk[:3]), 60) * .25 + 6
                    need = max(need, (bo[ax + 3] - bk[ax] if d[ax] > 0 else bk[ax + 3] - bo[ax]) + size)
            off[k] = d * need
            gone.append(k)
        return off


def _mat(loc: Location) -> np.ndarray:
    t = loc.wrapped.Transformation()
    return np.array([[t.Value(r, c) for c in range(1, 5)] for r in range(1, 4)])


def _laid(items: list[Component]) -> tuple[list, list, np.ndarray]:
    """Where each component is, its mesh there, and the box round it."""
    at = [_mat(c.loc) for c in items]
    meshes = [c.mesh.transform(T) for c, T in zip(items, at)]
    return at, meshes, np.array([x.bounding_box() for x in meshes], float).reshape(-1, 6)


def _pairs(boxes: np.ndarray, pad=0.0) -> list[tuple[int, int]]:
    """Which boxes touch each other, as _touch has it."""
    low, high = boxes[:, :3], boxes[:, 3:]
    out = []
    for i in range(len(boxes) - 1):
        near = (low[i] - pad < high[i + 1:]).all(1) & (low[i + 1:] - pad < high[i]).all(1)
        out += [(i, i + 1 + int(k)) for k in np.flatnonzero(near)]
    return out


def _common(a: Component, b: Component) -> list:
    both = a.shape & b.shape
    return list(both.solids()) if both else []


def _aabb(c: Component) -> list[float]:
    m = c.mesh.transform(_mat(c.loc)).bounding_box()
    return [float(x) for x in m]


def _touch(a, b, pad=0.0) -> bool:
    return all(a[i] - pad < b[i + 3] and b[i] - pad < a[i + 3] for i in range(3))


def triangles(solid, tol=.03, ang=.25) -> tuple[np.ndarray, np.ndarray]:
    """Watertight triangles: the kernel meshes face by face, so shared edge points are welded here."""
    v, f = solid.tessellate(tol, ang)
    pts = np.array([[p.X, p.Y, p.Z] for p in v], float).reshape(-1, 3)
    _, first, inverse = np.unique(np.round(pts / 1e-4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    tri = inverse.reshape(-1)[np.array(f, int).reshape(-1, 3)]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    return pts[first], tri


def manifold(solid: Part, tol=.03, ang=.25):
    import manifold3d as m3
    whole = m3.Manifold()
    for s in solid.solids():
        v, f = triangles(s, tol, ang)
        whole = whole + m3.Manifold(m3.Mesh(vert_properties=v.astype(np.float32), tri_verts=f.astype(np.uint32)))
    return whole
