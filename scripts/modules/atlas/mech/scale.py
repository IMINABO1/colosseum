"""Making a part larger or smaller, or longer one way, by changing its dimensions. Round things stay round and threads stay threads."""
from __future__ import annotations

import copy
import math
import re

from ..doc import CommandError, Design, _param_users, command, get, numbers
from ..expr import names_used, number
from . import sketch as sk
from .part import AXES, FeatureError, Vector, build_part, plane_of
from .push import _tidy

ROUND = "goes round an axis, so it can only be stretched along that axis or evenly"


def scaled(data: dict, params: dict, part: str, by: list[float]) -> tuple[list[dict], dict]:
    """The steps of a part and the named dimensions when it is made so many times larger along x, y and z."""
    spec = data["parts"][part]
    plan = _Scaling(spec, params, data.get("solids"), by)
    plan.run()
    own = {n: next(iter(k)) for n, k in plan.asked.items() if len(k) == 1 and None not in k and isinstance(data["params"].get(n), (int, float))
           and _param_users(data, n) == [f"part {part}"] and plan.used[n] == sum(1 for t in _texts(spec) if n in names_used(t[1:]))}
    plan.named = own
    return plan.run(), {k: _tidy(v * own[k]) if k in own else v for k, v in data["params"].items()}


def _texts(x):
    if isinstance(x, str):
        if x.startswith("="):
            yield x
    elif isinstance(x, (dict, list)):
        for y in x.values() if isinstance(x, dict) else x:
            yield from _texts(y)


def times(raw, k: float):
    """A number or a formula, k times as large."""
    if abs(k - 1) < 1e-9:
        return raw
    if not isinstance(raw, str):
        return _tidy(raw * k)
    text = raw.removeprefix("=")
    if (m := re.fullmatch(r"\((.*)\)\*([\d.]+)", text)) and _closed(m[1]):
        text, k = m[1], k * float(m[2])
    return f"={text}" if abs(k - 1) < 1e-9 else f"=({text})*{k:.6g}"


def _closed(text: str) -> bool:
    deep = 0
    for c in text:
        deep += (c == "(") - (c == ")")
        if deep < 0:
            return False
    return deep == 0


class _Scaling:
    def __init__(self, spec, params, solids, by):
        self.spec, self.params, self.solids, self.by = spec, params, solids, by
        self.even = max(by) - min(by) < 1e-9
        self.after: dict = {}
        build_part(spec, params, solids, after=self.after)
        self.named: dict[str, float] = {}

    def run(self) -> list[dict]:
        self.asked, self.used = {}, {}
        self.planes, out, state = {}, [], (None, {}, {})
        for f in copy.deepcopy(self.spec["features"]):
            self.solid = state[0]
            if f.get("off") and not self.even:
                raise CommandError(f"{f['id']} is switched off, so it can't be stretched along. Switch it on or delete it first.")
            out.append(self.step(f))
            state = self.after.get(f["id"], state)
        return out

    # ---- one number

    def n(self, raw, k: float):
        if isinstance(raw, str) and raw.startswith("="):
            name = raw[1:].strip()
            for x in names_used(name):
                self.asked.setdefault(x, set()).add(round(k, 9) if x == name else None)
                self.used[x] = self.used.get(x, 0) + 1
            if name in self.named:
                return raw
        return times(raw, k)

    def three(self, p):
        return [self.n(v, k) for v, k in zip(p, self.by)]

    def along(self, way) -> float:
        """How much longer something gets that lies along this direction."""
        way = Vector(*way).normalized()
        return Vector(*(v * k for v, k in zip(way, self.by))).length

    def across(self, way, what: str) -> float:
        """How much wider something gets that is round about this axis."""
        if self.even:
            return self.by[0]
        ax = max(range(3), key=lambda i: abs(tuple(way)[i]))
        a, b = (k for i, k in enumerate(self.by) if i != ax)
        if abs(tuple(way)[ax]) < .9999 or abs(a - b) > 1e-9:
            raise CommandError(f"{what} {ROUND}")
        return a

    def flat(self, plane, what: str) -> tuple[float, float, float]:
        """How much longer things on a plane get along its x, its y and away from it."""
        ways = [tuple(v) for v in (plane.x_dir, plane.y_dir, plane.z_dir)]
        if not self.even and any(max(map(abs, w)) < .9999 for w in ways):
            raise CommandError(f"{what} lies at a slant, so the part can't be stretched one way. Scale it evenly, or drag a face")
        return tuple(self.along(w) for w in ways)

    def spots(self, x):
        """Points inside a choice of faces or edges."""
        point = lambda p: isinstance(p, (list, tuple)) and len(p) == 3 and not isinstance(p[0], (list, tuple))
        if isinstance(x, dict):
            return {k: (self.three(v) if point(v) else [self.three(p) for p in v]) if k == "near" else self.spots(v) for k, v in x.items()}
        return [self.spots(v) for v in x] if isinstance(x, list) else x

    # ---- one step

    def step(self, f: dict) -> dict:
        t, fid = f["type"], f["id"]
        for k in ("face", "open", "edges"):
            if k in f:
                f[k] = self.spots(f[k])
        s = self.by[0] if self.even else None
        if t == "step":
            raise CommandError("it came from an imported file, so it has no dimensions to change")
        if t == "sketch":
            return self.sketch(f)
        if t in ("box", "cylinder", "gear") and "at" in f:
            f["at"] = self.three(f["at"])
        way = AXES[str(f.get("axis", "Z")).upper()] if t in ("cylinder", "gear") else None
        if t == "box":
            f["size"] = self.three(f["size"])
            self.each(f, ("r",), s)
        elif t == "cylinder":
            f["h"] = self.n(f["h"], self.along(way))
            round_ = [k for a, k in zip(way, self.by) if not a]
            if abs(round_[0] - round_[1]) < 1e-9:
                f["d"] = self.n(f["d"], round_[0])
        elif t == "gear":
            k = self.across(way, fid)
            if k != 1 and (f.get("teeth") is None or not self.even):
                raise CommandError(f"{fid} is a gear, and its teeth come in one shape. Scale it evenly, or change its module")
            self.each(f, ("module", "bore", "outer", "height"), k)
            self.each(f, ("width",), self.along(way))
        elif t == "extrude":
            f["distance"] = self.n(f["distance"], self.planes[f["sketch"]][2])
            if f.get("taper") and not self.even:
                raise CommandError(f"{fid} has slanted sides, so the part can't be stretched one way. Scale it evenly, or drag a face")
        elif t == "revolve":
            u, v, w = self.planes[f["sketch"]]
            if abs(w - (v if f.get("axis", "Y").upper() == "X" else u)) > 1e-9:
                raise CommandError(f"{fid} {ROUND}")
        elif t in ("hole", "boss"):
            u, v, w = self.flat(plane_of(self.old(fid).get("face", ">Z"), self.solid, self.params), fid)
            spots = f.get("at", [[0, 0]])
            f["at"] = [[self.n(p[0], u), self.n(p[1], v)] for p in (spots if isinstance(spots[0], (list, tuple)) else [spots])]
            self.each(f, ("depth", "h", "hole_depth"), w)
            self.each(f, ("size", "d", "hole"), s)
        elif t in ("fillet", "chamfer", "shell"):
            self.each(f, ("r", "d", "wall"), s)
        elif t == "pattern":
            if "linear" in f:
                q = f["linear"]
                q["step"] = self.n(q["step"], self.along(q["dir"]))
                q["dir"] = [_tidy(a * k) for a, k in zip(q["dir"], self.by)] if not self.even else q["dir"]
            else:
                q = f["circular"]
                self.across(AXES[q.get("axis", "Z").upper()], fid)
                if "at" in q:
                    q["at"] = self.three(q["at"])
        elif t == "sweep":
            if s is None:
                raise CommandError(f"{fid} is a sketch carried along a path, so the part can't be stretched one way. Scale it evenly")
            for k in ("at", "path"):
                if k in f:
                    f[k] = self.three(f[k]) if k == "at" else [self.three(p) for p in f[k]]
            self.each(f, ("r",), s)
            if "helix" in f:
                self.each(f["helix"], ("d", "pitch", "h"), s)
        elif t == "connector":
            for k in ("origin", "hole"):
                if k in f:
                    f[k] = self.three(f[k])
            if "face" in f and "at" in f:
                u, v, _ = self.flat(plane_of(self.old(fid)["face"], self.solid, self.params), fid)
                f["at"] = [self.n(f["at"][0], u), self.n(f["at"][1], v)]
            self.each(f, ("d", "depth"), s)
        elif t == "holes":
            self.each(f, ("d",), s)
        return f

    def old(self, fid) -> dict:
        return next(f for f in self.spec["features"] if f["id"] == fid)

    def each(self, f, keys, k):
        for key in keys if k is not None else ():
            v = f.get(key)
            if v is not None and (not isinstance(v, str) or v.startswith("=")):
                f[key] = self.n(v, k)

    def sketch(self, f: dict) -> dict:
        fid, was = f["id"], self.old(f["id"])
        plane = plane_of(was.get("plane", "XY"), self.solid, self.params)
        u, v, w = self.planes[fid] = self.flat(plane, fid)
        if isinstance(f.get("plane"), dict):
            f["plane"] = self.spots(f["plane"])
            if "offset" in f["plane"]:
                f["plane"]["offset"] = self.n(f["plane"]["offset"], w)
        same = u if abs(u - v) < 1e-9 else None
        two = lambda p: [self.n(p[0], u), self.n(p[1], v)]
        for c in f.get("shapes", []):
            if "at" in c:
                c["at"] = two(c["at"])
            turned = number(c.get("rot", 0), self.params) % 180
            if turned % 90 and same is None and "circle" not in c:
                raise CommandError(f"{fid} has a shape at a slant, so the part can't be stretched one way. Scale it evenly, or drag a face")
            a, b = (v, u) if turned == 90 else (u, v)
            if "rect" in c:
                c["rect"] = [self.n(c["rect"][0], a), self.n(c["rect"][1], b)]
            elif "slot" in c:
                c["slot"] = [self.n(c["slot"][0], a), self.n(c["slot"][1], b) if same is not None else c["slot"][1]]
            elif "polygon" in c:
                c["polygon"] = [[self.n(p[0], a), self.n(p[1], b)] for p in c["polygon"]]
            self.each(c, ("circle", "r"), same)
        if f.get("curves"):
            self.held(f, u, v, same)
        return f

    def held(self, f, u, v, same):
        """Points, and the dimensions that hold them. Each dimension is measured again where the points have gone."""
        got = sk.solve(f, self.params)
        at = {k: Vector(*p) for k, p in got.points.items()}
        to = {k: Vector(p.X * u, p.Y * v) for k, p in at.items()}
        ends = lambda p, k: tuple(p[x] for x in f["curves"][k]["line"])

        def turn(p, of):
            (a, b), (c, d) = ends(p, of[0]), ends(p, of[1])
            m, n = b - a, d - c
            return math.degrees(math.atan2(m.X * n.Y - m.Y * n.X, m.dot(n)))

        def size(p, c):
            of = c["of"]
            if c["type"] == "length":
                a, b = ends(p, of[0])
                return (b - a).length
            if of[0] in p and of[1] in p:
                return (p[of[1]] - p[of[0]]).length
            q, k = (of[0], of[1]) if of[0] in p else (of[1], of[0])
            a, b = ends(p, k)
            return abs((b - a).normalized().cross(p[q] - a).Z)

        for c in f.get("constraints", []):
            if c["type"] in ("dx", "dy"):
                c["value"] = self.n(c["value"], u if c["type"] == "dx" else v)
            elif c["type"] in ("radius", "diameter"):
                self.each(c, ("value",), same)
            elif c["type"] in ("length", "distance") and (was := size(at, c)) > 1e-9:
                c["value"] = self.n(c["value"], _near(size(to, c) / was))
            elif c["type"] == "angle" and abs(turn(to, c["of"]) - turn(at, c["of"])) > 1e-6:
                c["value"] = _tidy(turn(to, c["of"]))
        for k, p in f["points"].items():
            f["points"][k] = [self.n(p[0], u), self.n(p[1], v)]
        for c in f["curves"].values():
            self.each(c, ("r",), same)


def _near(k: float) -> float:
    return round(k, 9)


def _box(data, params, part) -> tuple[float, float, float]:
    from .model import part_built
    b = part_built(data, params, part).solid.bounding_box().size
    return b.X, b.Y, b.Z


@command
def scale_part(d: Design, part: str, by: list):
    """Make a part you design yourself larger or smaller by changing its dimensions. by: how many times along its own x, y and z, e.g. [1.5, 1, 1] for half as long again.
    The same three times scales everything evenly, wall thickness too. Otherwise walls, rounded edges and holes keep their size and only what lies that way grows. Threads never change.
    Every component made from the part changes with it. A size that follows a named dimension other parts use too gets a factor, so the others stay as they are."""
    spec = get(d.data["parts"], part, "part")
    if "library" in spec:
        raise CommandError(f"{spec.get('title', part)} is a bought part and comes in fixed sizes. Choose another size for it instead.")
    by = [float(k) for k in numbers(by, 3, "by")]
    if min(by) <= .001 or max(by) > 1000:
        raise CommandError("by must be three numbers from 0.001 to 1000")
    try:
        was = _box(d.data, d.params, part)
        steps, params = scaled(d.data, d.params, part, by)
        d.data["parts"][part]["features"], d.data["params"] = steps, params
        now = _box(d.data, d.params, part)
    except (FeatureError, sk.SketchError) as e:
        raise CommandError(f"part {part}: {e}") from None
    except CommandError as e:
        raise CommandError(f"{part} can't be scaled like that: {e}") from None
    if max(by) - min(by) > 1e-9 and all(abs(a - b) < 1e-4 for a, b in zip(was, now)):
        raise CommandError(f"{part} has nothing that can be stretched that way: round things and walls keep their size. Scale it evenly, or drag a face.")
    show = lambda s: " × ".join(f"{v:.4g}" for v in s)
    out = f"{part}: {show(was)} → {show(now)} mm."
    if any(abs(a * k - b) > max(.01 * a, .05) for a, b, k in zip(was, now, by)):
        out += f" Not quite {show([a * k for a, k in zip(was, by)])}: round things, walls and threads keep their size."
    return out
