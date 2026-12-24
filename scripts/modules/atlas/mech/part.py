"""Turns a part's feature list into an exact solid, with named connectors for joining it to other parts.

Features run in order, like a history tree. Lengths may be numbers or "=expressions" of the design's parameters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .. import env

env.activate()

from build123d import (Align, Axis, Box, Circle, Cone, Cylinder, Edge, Face, Kind, Location, Part, Plane, Polygon, Pos, RectangleRounded,  # noqa: E402
                       Rectangle, Rot, Shell, SlotOverall, Sketch, Solid, Vector, Wire, chamfer, extrude, fillet, offset, revolve)

from ..expr import ExprError, number  # noqa: E402
from . import sketch as sk  # noqa: E402

AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
THREADS = {  # tap drill, clearance (ISO 273 medium), stress area mm², coarse pitch
    "M2": (1.6, 2.4, 2.07, .4), "M2.5": (2.05, 2.9, 3.39, .45), "M3": (2.5, 3.4, 5.03, .5), "M4": (3.3, 4.5, 8.78, .7),
    "M5": (4.2, 5.5, 14.2, .8), "M6": (5.0, 6.6, 20.1, 1.0), "M8": (6.8, 9.0, 36.6, 1.25)}
CSK = {"M2": 4.4, "M2.5": 5.5, "M3": 6.7, "M4": 9.4, "M5": 11.5, "M6": 13.6, "M8": 18.0}
CBORE = {"M2": (4.4, 2.0), "M2.5": (5.5, 2.5), "M3": (6.5, 3.0), "M4": (8.0, 4.0), "M5": (10.0, 5.0), "M6": (11.0, 6.0), "M8": (15.0, 8.0)}


class FeatureError(ValueError):
    def __init__(self, feature, message):
        super().__init__(f"{feature}: {message}" if feature else message)
        self.feature = feature


@dataclass
class Connector:
    """A named place to join to. z points out of the material; joined connectors face each other."""
    name: str
    loc: Location
    kind: str = "face"          # face, hole, shaft
    d: float | None = None
    thread: str | None = None
    depth: float | None = None
    through: bool = False
    seat: float = 0.0           # how far below the opening a screw head comes to rest


@dataclass
class Built:
    solid: Part
    connectors: dict[str, Connector] = field(default_factory=dict)
    sketches: dict[str, dict] = field(default_factory=dict)
    looks: list = field(default_factory=list)      # (shape, color, finish) drawn but not in the solid
    places: dict = field(default_factory=dict)     # circuit name to the box its body fills, as (low corner, high corner)
    faces_color: list = field(default_factory=list)


def _num(v, params):
    return number(v, params)


def frame(origin, z, x=None) -> Location:
    z = Vector(*z).normalized()
    if x is None:
        x = Vector(1, 0, 0) if abs(z.X) < .9 else Vector(0, 1, 0)
    x = Vector(*x) if not isinstance(x, Vector) else x
    x = (x - z * x.dot(z)).normalized()
    return Plane(origin=Vector(*origin), x_dir=x, z_dir=z).location


def pick_face(solid, sel) -> Face:
    """">Z": the outermost flat face looking along +Z. {"near": [x,y,z]}: the face closest to a point.
    {"dir": ">Z", "near": [...]}: the closest of the flat faces looking that way."""
    if isinstance(sel, str):
        sel = {"dir": sel}
    faces = list(solid.faces())
    if not faces:
        raise ValueError("there is no solid yet to pick a face on")
    if "dir" in sel:
        sign, ax = sel["dir"][0], sel["dir"][1:].upper()
        if sign not in "<>" or ax not in AXES:
            raise ValueError(f"face {sel['dir']!r}: write >Z, <Z, >X and so on")
        n = Vector(*AXES[ax]) * (1 if sign == ">" else -1)
        faces = [f for f in faces if f.is_planar and (f.normal_at().dot(n)) > .999]
        if not faces:
            raise ValueError(f"no flat face looks along {sel['dir']}")
        if "near" not in sel:
            return max(faces, key=lambda f: (round(f.center().dot(n), 4), f.area))
    p = Vector(*sel["near"])
    return min(faces, key=lambda f: f.distance_to(p))


def pick_edges(solid, sel) -> list[Edge]:
    """"all"; "|Z": edges parallel to Z; ">Z": edges around that face; {"near": [[x,y,z], ...]}: the closest edges;
    {"parallel": "Z", "face": ">Z"} combines."""
    if sel == "all":
        return list(solid.edges())
    if isinstance(sel, str):
        sel = {"parallel": sel[1:]} if sel.startswith("|") else {"face": sel}
    if "near" in sel:
        pts = sel["near"] if isinstance(sel["near"][0], (list, tuple)) else [sel["near"]]
        es = list(solid.edges())
        return list({id(e): e for e in (min(es, key=lambda e: e.distance_to(Vector(*p))) for p in pts)}.values())
    es = list(pick_face(solid, sel["face"]).edges()) if "face" in sel else list(solid.edges())
    if "parallel" in sel:
        es = list(es and type(solid.edges())(es).filter_by(getattr(Axis, sel["parallel"].upper())))
    if not es:
        raise ValueError(f"no edges match {sel}")
    return es


def plane_of(spec, solid, params) -> Plane:
    off = 0.0
    if isinstance(spec, dict) and "base" in spec:
        off, spec = _num(spec.get("offset", 0), params), spec["base"]
    if spec in ("XY", "XZ", "YZ"):
        base = {"XY": Plane.XY, "XZ": Plane((0, 0, 0), (1, 0, 0), (0, -1, 0)), "YZ": Plane((0, 0, 0), (0, 1, 0), (1, 0, 0))}[spec]
    else:
        f = pick_face(solid, spec)
        n = f.normal_at()
        x = Vector(1, 0, 0) if abs(n.X) < .9 else Vector(0, 1, 0)
        o = Vector(0, 0, 0) + n * f.center().dot(n)
        base = Plane(origin=o, x_dir=(x - n * x.dot(n)).normalized(), z_dir=n)
    return base.offset(off) if off else base


def build_sketch(f: dict, plane: Plane, params) -> tuple[Sketch, sk.Solved | None]:
    faces = None
    solved = None

    def merge(shape, cut=False):
        nonlocal faces
        faces = shape if faces is None else (faces - shape if cut else faces + shape)

    if f.get("curves"):
        solved = sk.solve(f, params)
        if not solved.ok:
            names = ", ".join(f"{f['constraints'][i]['type']}({', '.join(f['constraints'][i]['of'])})" for i in solved.conflicts[:4])
            raise ValueError(f"these constraints can't all hold: {names}")
        edges = []
        for k, c in f["curves"].items():
            if c.get("construction"):
                continue
            P = solved.points
            if "line" in c:
                a, b = P[c["line"][0]], P[c["line"][1]]
                if math.dist(a, b) > 1e-6:
                    edges.append(Edge.make_line(Vector(*a), Vector(*b)))
            elif "circle" in c:
                edges.append(Edge.make_circle(solved.radii[k], Plane(Vector(*P[c["circle"][0]]))))
            elif "arc" in c:
                m, s, e = (P[n] for n in c["arc"])
                a0, a1 = (math.degrees(math.atan2(q[1] - m[1], q[0] - m[0])) for q in (s, e))
                if a1 <= a0:
                    a1 += 360
                edges.append(Edge.make_circle(math.dist(m, s), Plane(Vector(*m)), a0, a1))
        wires = Wire.combine(edges, 1e-4)
        open_ = [w for w in wires if not w.is_closed]
        if open_:
            raise ValueError("the outline isn't closed; join the loose ends with a coincident constraint or a line")
        flats = sorted((Face(w) for w in wires), key=lambda x: -x.area)
        for i, fc in enumerate(flats):
            depth = sum(1 for o in flats[:i] if Face(o.outer_wire()).is_inside(fc.outer_wire().position_at(0)))
            merge(Sketch() + fc, cut=depth % 2 == 1)
    for s in f.get("shapes", []):
        n = lambda k, d=None: _num(s[k] if k in s else d, params)
        at = Pos(*(_num(v, params) for v in s.get("at", (0, 0)))) * Rot(0, 0, n("rot", 0))
        if "rect" in s:
            w, h = (_num(v, params) for v in s["rect"])
            r = n("r", 0)
            shape = RectangleRounded(w, h, r) if r > 0 else Rectangle(w, h)
        elif "circle" in s:
            shape = Circle(_num(s["circle"], params) / 2)
        elif "slot" in s:
            shape = SlotOverall(*(_num(v, params) for v in s["slot"]))
        elif "polygon" in s:
            shape = Polygon(*[tuple(_num(v, params) for v in p) for p in s["polygon"]], align=None)
        else:
            raise ValueError(f"a shape needs rect, circle, slot or polygon: {s}")
        merge(at * shape, cut=bool(s.get("cut")))
    if faces is None:
        raise ValueError("the sketch is empty")
    return faces, solved


def hole_tool(kind, size, depth, params):
    """Material removed by a hole whose opening is at z=0, going down. Returns (solid, diameter, thread, depth a screw head sits at)."""
    thread = size if isinstance(size, str) and size in THREADS else None
    if thread:
        tap, clear, _, _ = THREADS[thread]
        d = tap if kind == "tapped" else clear
    else:
        d = _num(size, params)
        if kind == "tapped":
            raise ValueError(f"a tapped hole needs a thread size: {', '.join(THREADS)}")
    if d <= 0 or depth <= 0:
        raise ValueError("a hole needs a positive size and depth")
    top, seat = (Align.CENTER, Align.CENTER, Align.MAX), 0.0
    tool = Pos(0, 0, .01) * Cylinder(d / 2, depth + .01, align=top)
    if kind == "counterbore":
        D, h = CBORE[thread] if thread else (d * 1.9, d)
        seat = h + .2
        tool += Pos(0, 0, .01) * Cylinder(D / 2, seat + .01, align=top)
    elif kind == "countersink":
        D = CSK[thread] if thread else d * 2
        tool += Pos(0, 0, 0) * Cone(d / 2, D / 2, (D - d) / 2, align=top)
        if thread:
            from .hardware import SOCKET_HEAD
            seat = max(0.0, (D - SOCKET_HEAD[thread][0]) / 2)
    elif kind not in ("simple", "clearance", "tapped"):
        raise ValueError("hole kind must be simple, clearance, tapped, counterbore or countersink")
    return tool, d, thread, seat


FEATURES = {
    "sketch": "plane (XY, XZ, YZ, a face like >Z, or {base, offset}); shapes: [{rect:[w,h], r, at, rot, cut}, {circle:d}, {slot:[l,w]}, {polygon:[[x,y]..]}]; or points, curves {id:{line:[p,q]}|{circle:[c],r}|{arc:[c,from,to]}} and constraints [{type, of, value}]",
    "extrude": "sketch, distance, op add|cut|intersect, both (symmetric), taper (degrees), reverse",
    "revolve": "sketch, axis X|Y (sketch axes), angle, op",
    "box": "size [x,y,z], at [x,y,z], r (vertical corner radius), op; sits on at z",
    "cylinder": "d, h, at, axis X|Y|Z, op; makes shaft connectors <id>.top and <id>.bottom",
    "hole": "face, at [[u,v],...] on that face, size (M3 or mm), kind simple|clearance|tapped|counterbore|countersink, depth (omit = through); makes connectors <id>.1, <id>.2 ...",
    "boss": "face, at [[u,v],...], d, h, hole (M3 tapped, or mm), hole_depth; makes connectors <id>.1 ...",
    "fillet": "edges, r", "chamfer": "edges, d", "shell": "open (face or list of faces), wall",
    "pattern": "of (feature id or list), linear: {dir:[x,y,z], step, count} or circular: {axis, at, count, angle}",
    "mirror": "of (feature id or list), plane XY|XZ|YZ",
    "connector": "name, face + at [u,v], or origin + z [x,y,z]; kind face|hole|shaft, d",
}


def build_part(spec: dict, params: dict) -> Built:
    solid: Part | None = None
    out = Built(Part())
    tools: dict[str, tuple[Part, str]] = {}
    sketches: dict[str, tuple[Sketch, Plane]] = {}

    def combine(a, tool, op):
        if op == "add":
            return tool if a is None else a + tool
        if a is None:
            raise ValueError("there is nothing to cut yet; add material first")
        if op == "cut":
            return a - tool
        if op == "intersect":
            return a & tool
        raise ValueError("op must be add, cut or intersect")

    for f in spec.get("features", []):
        fid, t = f["id"], f["type"]
        if f.get("off"):
            continue
        n = lambda k, d=None: _num(f[k] if k in f else d, params)
        try:
            tool, op = None, f.get("op", "add")
            if t == "sketch":
                pl = plane_of(f.get("plane", "XY"), solid, params)
                flat, solved = build_sketch(f, pl, params)
                sketches[fid] = (flat, pl)
                out.sketches[fid] = {"plane": pl, "solved": solved, "shape": pl.location * flat}
            elif t in ("extrude", "revolve"):
                if f.get("sketch") not in sketches:
                    raise ValueError(f"no sketch {f.get('sketch')!r} before this feature")
                flat, pl = sketches[f["sketch"]]
                if t == "extrude":
                    dist = n("distance")
                    if dist == 0:
                        raise ValueError("distance is 0")
                    down = bool(f.get("reverse", op == "cut")) != (dist < 0)
                    raw = extrude(flat, amount=abs(dist) / (2 if f.get("both") else 1), both=bool(f.get("both")), taper=n("taper", 0),
                                  dir=(0, 0, -1) if down and not f.get("both") else None) if not n("taper", 0) or not down else \
                        Rot(180, 0, 0) * extrude(Rot(180, 0, 0) * flat, amount=abs(dist), taper=n("taper", 0))
                else:
                    raw = revolve(flat, getattr(Axis, f.get("axis", "Y").upper()), n("angle", 360))
                tool = pl.location * raw
            elif t == "box":
                x, y, z = (_num(v, params) for v in f["size"])
                if min(x, y, z) <= 0:
                    raise ValueError(f"a box needs three sizes above 0, not {x:g} × {y:g} × {z:g}")
                raw = Box(x, y, z, align=(Align.CENTER, Align.CENTER, Align.MIN))
                if n("r", 0) > 0:
                    raw = fillet(raw.edges().filter_by(Axis.Z), n("r"))
                tool = Pos(*(_num(v, params) for v in f.get("at", (0, 0, 0)))) * raw
            elif t == "cylinder":
                at, ax = [_num(v, params) for v in f.get("at", (0, 0, 0))], AXES[f.get("axis", "Z").upper()]
                loc = frame(at, ax)
                d, h = n("d"), n("h")
                if d <= 0 or h <= 0:
                    raise ValueError(f"a cylinder needs d and h above 0, not {d:g} and {h:g}")
                tool = loc * Cylinder(d / 2, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
                kind = "shaft" if op == "add" else "hole"
                top = [a + b * h for a, b in zip(at, ax)]
                back = [-a for a in ax]
                out.connectors[f"{fid}.top"] = Connector(f"{fid}.top", frame(top, ax), kind, d, depth=h)
                out.connectors[f"{fid}.bottom"] = Connector(f"{fid}.bottom", frame(at, back), kind, d, depth=h)
            elif t in ("hole", "boss"):
                pl = plane_of(f.get("face", ">Z"), solid, params)
                spots = f.get("at", [[0, 0]])
                spots = spots if spots and isinstance(spots[0], (list, tuple)) else [spots]
                bb = solid.bounding_box()
                through = "depth" not in f if t == "hole" else False
                reach = bb.diagonal + 1
                for i, uv in enumerate(spots, 1):
                    u, v = (_num(x, params) for x in uv)
                    at = pl.location * Pos(u, v, 0)
                    if t == "hole":
                        cut, d, thread, seat = hole_tool(f.get("kind", "simple"), f["size"], reach if through else n("depth"), params)
                        piece = at * cut
                        depth = _thickness(solid, at, reach) if through else n("depth")
                        out.connectors[f"{fid}.{i}"] = Connector(f"{fid}.{i}", at, "hole", d, thread, depth, through, seat)
                        tool, op = (piece if tool is None else tool + piece), "cut"
                    else:
                        h, D = n("h"), n("d")
                        if D <= 0 or h <= 0:
                            raise ValueError(f"a boss needs d and h above 0, not {D:g} and {h:g}")
                        solid = solid + at * Pos(0, 0, -.01) * Cylinder(D / 2, h + .01, align=(Align.CENTER, Align.CENTER, Align.MIN))
                        top = at * Pos(0, 0, h)
                        con = Connector(f"{fid}.{i}", top, "face", D)
                        if f.get("hole"):
                            size = f["hole"]
                            dep = n("hole_depth", h - .8)
                            cut, d, thread, _ = hole_tool("tapped" if size in THREADS else "simple", size, dep, params)
                            solid = solid - top * cut
                            con = Connector(f"{fid}.{i}", top, "hole", d, thread, dep)
                        out.connectors[f"{fid}.{i}"] = con
            elif t in ("fillet", "chamfer"):
                es = pick_edges(solid, f.get("edges", "all"))
                try:
                    solid = fillet(es, n("r")) if t == "fillet" else chamfer(es, n("d"))
                except Exception:
                    raise ValueError(f"the {t} doesn't fit on those edges; try a smaller size") from None
            elif t == "shell":
                sel = f.get("open", ">Z")
                opens = [pick_face(solid, s) for s in (sel if isinstance(sel, list) else [sel])]
                if n("wall") <= 0:
                    raise ValueError(f"wall must be above 0, not {n('wall'):g}")
                solid = offset(solid, -n("wall"), openings=opens, kind=Kind.INTERSECTION)
            elif t in ("pattern", "mirror"):
                ids = f["of"] if isinstance(f["of"], list) else [f["of"]]
                for i in ids:
                    if i not in tools:
                        raise ValueError(f"{i!r} isn't an earlier feature that adds or cuts material")
                    base, bop = tools[i]
                    for loc in _copies(t, f, params):
                        solid = combine(solid, loc(base), bop)
            elif t == "connector":
                name = f.get("name", fid)
                if "face" in f:
                    pl = plane_of(f["face"], solid, params)
                    loc = pl.location * Pos(*(_num(v, params) for v in f.get("at", (0, 0))))
                else:
                    loc = frame([_num(v, params) for v in f.get("origin", (0, 0, 0))], f.get("z", (0, 0, 1)), f.get("x"))
                out.connectors[name] = Connector(name, loc, f.get("kind", "face"), n("d") if "d" in f else None, f.get("thread"),
                                                 n("depth") if "depth" in f else None)
            else:
                raise ValueError(f"unknown feature type {t!r}; use {', '.join(FEATURES)}")
            if tool is not None:
                tools[fid] = (tool, op)
                before = solid.volume if solid is not None else 0
                solid = combine(solid, tool, op)
                if op == "cut" and abs(solid.volume - before) < 1e-6:
                    raise ValueError("this cut removes nothing; check its position and direction")
        except FeatureError:
            raise
        except (ValueError, ExprError, KeyError, TypeError, ZeroDivisionError) as e:
            raise FeatureError(fid, f"needs {e}" if isinstance(e, KeyError) else str(e)) from None
        except Exception as e:
            raise FeatureError(fid, f"the CAD kernel could not build it ({type(e).__name__}); check its sizes") from None
    out.solid = solid if solid is not None else Part()
    return out


def _thickness(solid, at: Location, reach) -> float:
    ray = Cylinder(.05, reach, align=(Align.CENTER, Align.CENTER, Align.MAX))
    hit = solid & (at * ray)
    if not hit or not hit.solids():
        return 0.0
    near = max(hit.solids(), key=lambda s: (at.inverse() * s).bounding_box().max.Z)
    bb = (at.inverse() * near).bounding_box()
    return bb.size.Z


def _count(v, params) -> int:
    n = _num(v, params)
    if n != int(n) or not 1 <= n <= 1000:
        raise ValueError(f"count must be a whole number from 1 to 1000, not {n:g}")
    return int(n)


def _copies(t, f, params):
    if t == "mirror":
        pl = {"XY": Plane.XY, "XZ": Plane.XZ, "YZ": Plane.YZ}[f.get("plane", "YZ")]
        return [lambda s: s.mirror(pl)]
    if "linear" in f:
        q = f["linear"]
        d, step = Vector(*q["dir"]).normalized(), _num(q["step"], params)
        return [(lambda s, k=k: Pos(*(d * (step * k))) * s) for k in range(1, _count(q["count"], params))]
    q = f["circular"]
    cnt = _count(q["count"], params)
    ax = Axis(Vector(*[_num(v, params) for v in q.get("at", (0, 0, 0))]), Vector(*AXES[q.get("axis", "Z").upper()]))
    step = _num(q.get("angle", 360), params) / cnt
    return [(lambda s, k=k: s.rotate(ax, step * k)) for k in range(1, cnt)]
