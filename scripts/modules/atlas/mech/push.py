"""Dragging a face: which dimension sets it, and what to change so that it goes where it is put.

Every dimension that could matter is nudged and the part is built again, to see which faces move with it. So this works for
any step, for sketches held by constraints, and for sizes that follow a named dimension.
"""
from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from ..doc import CommandError, Design, _param_users, _refuse_if_broken, command, get, real
from ..expr import ExprError, names_used, number, resolve_params
from .part import THREADS, FeatureError, Vector, build_part, pick_face
from .stack import ANGLES, _set, _sizes

NUDGE = .01
SAME = .02              # rates closer than this are the same
MOST_FACES = 40
MOST_TOGETHER = 14      # more numbers than this are only tried two at a time
WORDS = {"size": "size", "at": "place", "d": "diameter", "h": "height", "r": "radius", "distance": "distance", "wall": "wall", "depth": "depth", "hole": "hole", "hole_depth": "hole depth",
         "plane": "start", "width": "width", "bore": "bore", "linear": "spacing", "circular": "axis", "path": "path", "points": "point"}
ON_OTHERS = ("fillet", "chamfer", "shell")
PLACES = {"at", "plane", "points", "circular", "dx", "dy"}


@dataclass
class Handle:
    """One number that can change: in a step of the part, or a named dimension."""
    step: str               # "" for a named dimension
    path: tuple
    raw: object
    value: float
    name: str
    place: bool = False
    own: bool = True        # it belongs to the step that made the face, not to one before it

    @property
    def tied(self) -> bool:
        return isinstance(self.raw, str)


@dataclass
class Way:
    """One way to move the face. Each change is for every millimetre that the face moves the way it looks."""
    changes: list[tuple[Handle, float]]
    cost: float
    moves: list = field(default_factory=list)       # (face, the way it looks, how far it goes along) for every face that moves
    stops: list[tuple[str, float]] = field(default_factory=list)    # threads to choose from, and how far each puts the face
    still: bool = False     # nothing else moves

    @property
    def main(self) -> tuple[Handle, float]:
        return next(((h, k) for h, k in self.changes if not h.place), self.changes[0])

    @property
    def name(self) -> str:
        return self.main[0].name

    @property
    def value(self):
        return self.main[0].raw if self.stops else self.main[0].value

    def snapped(self, by: float, step: float) -> float:
        """The nearest move that leaves a round dimension."""
        if self.stops:
            return min(self.stops, key=lambda s: abs(s[1] - by))[1]
        h, k = self.main
        return (round((h.value + k * by) / step) * step - h.value) / k

    def to(self, value) -> float:
        """How far the face goes for its dimension to become this."""
        if self.stops:
            if value not in dict(self.stops):
                raise CommandError(f"{self.name} can be {', '.join(s for s, _ in self.stops)}, not {value!r}")
            return dict(self.stops)[value]
        h, k = self.main
        return (real(value, h.name) - h.value) / k

    def becomes(self, by: float):
        if self.stops:
            return min(self.stops, key=lambda s: abs(s[1] - by))[0]
        h, k = self.main
        return _tidy(h.value + k * by)

    def said(self, by: float) -> str:
        show = lambda v: v if isinstance(v, str) else f"{v:.4g}" if abs(v) < 1000 else f"{v:g}"
        return f"{self.name} {show(self.value)} → {show(self.becomes(by))}" + ("" if self.stops else " mm")


@dataclass
class Pull:
    """How a drag on the screen moves a face. Following the mouse exactly runs away as the face's way points at the eye, or as the mouse nears the point
    where that way vanishes, so there a pixel counts for at most a few of the pixels that the face is seen in."""
    along: tuple[float, float]      # which way to drag, a unit vector on the screen
    rate: float                     # pixels for every millimetre
    bend: float = 0.0               # how much nearer or further it gets for every millimetre, as a share of how far it is

    @classmethod
    def seen(cls, foot, way, right, view, size) -> Pull:
        """From where the face is held, the way it looks, what is right on the screen, the 4×4 matrix of the view, and how many pixels the view has."""
        m, half = np.array(view, float), np.array(size, float) / 2
        p = m @ [*foot, 1]

        def pace(v):
            d = m @ [*v, 0]
            return (d[:2] - p[:2] / p[3] * d[3]) / p[3] * half, d[3] / p[3]

        (go, bend), sure = pace(way), float(np.linalg.norm(pace(right)[0]))
        rate = float(np.linalg.norm(go))
        if rate < .35 * sure:           # looking almost straight at it: up is out
            return cls((0.0, 1.0), sure)
        return cls(tuple(float(x) for x in go / rate), rate, float(bend))

    def by(self, dx: float, dy: float) -> float:
        even = (dx * self.along[0] + dy * self.along[1]) / self.rate
        return even / min(max(1 - even * self.bend, .5), 2)


def _tidy(v: float) -> float:
    v = round(v, 4) + 0.0
    return int(v) if v == int(v) else v


class Face:
    """A face of a part as somebody grabs it, and the ways it can go."""

    def __init__(self, data: dict, part: str, sel, point=None):
        spec = get(data["parts"], part, "part")
        if "library" in spec:
            raise CommandError(f"{spec.get('title', part)} is a bought part, so its faces stay where they are. Choose another size for it instead.")
        self.data, self.part, self.params = data, part, resolve_params(data["params"])
        self.steps = [f for f in spec["features"] if not f.get("off")]
        self.solids = data.get("solids")
        try:
            after: dict = {}
            solid = build_part({"features": self.steps}, self.params, self.solids, after=after).solid
            face = pick_face(solid, sel)
        except (FeatureError, ValueError, KeyError) as e:
            raise CommandError(f"part {part}: {e}") from None
        self.after, state = [], None
        for f in self.steps:
            state = after.get(f["id"], state)
            self.after.append(state)
        near = point or (sel.get("near") if isinstance(sel, dict) else None)
        self.at = Vector(*near) if near else _inside(face)
        if near:
            self.at = Vector(*face.distance_to_with_closest_points(self.at)[1])
        self.way = face.normal_at(self.at)
        self.flat = face.is_planar
        self.furthest = max(2 * solid.bounding_box().diagonal, 20.0)      # a drag that goes further is a slip; a size can still be typed
        self.owner = self._owner()
        self.ways = self._ways()
        if not self.ways:
            f = self.steps[self.owner]
            raise CommandError("This face came from an imported file, so no dimension sets it. Draw on it to add or cut material instead." if f["type"] == "step" else
                               f"No dimension of {f['id']} moves this face. Change {f['id']} in the Selected panel, or draw on the face to add or cut material.")

    def _owner(self) -> int:
        """The step that made the face: it has been there ever since."""
        k = len(self.steps) - 1
        while k > 0 and self.after[k - 1] and self.after[k - 1][0] is not None and (t := _shift(self.after[k - 1][0], self.at, self.way)) is not None and abs(t) < 1e-3:
            k -= 1
        return k

    def _about(self) -> list[int]:
        ids, todo, out = {f["id"]: i for i, f in enumerate(self.steps)}, [self.owner], set()
        while todo:
            i = todo.pop()
            if i in out:
                continue
            out.add(i)
            f = self.steps[i]
            if f["type"] in ON_OTHERS:
                todo += range(i)
            for k in ("sketch", "sketches", "of"):
                todo += [ids[x] for x in (f.get(k) if isinstance(f.get(k), list) else [f.get(k)]) if x in ids]
        return sorted(out)

    def _built(self, steps: dict[int, dict], params=None):
        """The solid after the owner, with some steps replaced or other dimensions."""
        first = min(steps, default=0) if params is None else 0
        todo = [steps.get(i, self.steps[i]) for i in range(first, self.owner + 1)]
        begun = self.after[first - 1] if first else None
        return build_part({"features": todo}, params or self.params, self.solids, begun=begun).solid

    def _seen(self, solid) -> np.ndarray:
        return np.array([np.nan if (t := _shift(solid, p, n)) is None else t for p, n in self.spots])

    def _nudged(self, change) -> np.ndarray | None:
        """How far each spot goes for every unit of a change."""
        for d in (NUDGE, -NUDGE):
            try:
                got = self._seen(change(d)) / d
            except (FeatureError, ExprError):
                continue
            if not math.isnan(got[0]):
                return got
        return None

    def _look(self):
        """Choose spots to watch: some on the face, then up to three on every other face that this step made."""
        solid = self.after[self.owner][0]
        mine = pick_face(solid, {"near": tuple(self.at)})
        self.spots, self.group = [(self.at, self.way)], [(mine, self.way)]
        self.spots += [(p, mine.normal_at(p)) for p in _some(mine)[:4]]
        self.own = len(self.spots)
        first = min(self._about())
        before = self.after[first - 1][0] if first and self.after[first - 1] else None
        self.others = []
        for f in solid.faces():
            if len(self.others) == MOST_FACES or f.wrapped.IsSame(mine.wrapped):
                continue
            if not (some := _some(f)[:3]):
                continue
            p, n = some[0], f.normal_at(some[0])
            if self.flat and f.is_planar and n.dot(self.way) > .9999 and abs((p - self.at).dot(self.way)) < 1e-3:
                self.group.append((f, n))
            elif before is None or (t := _shift(before, p, n)) is None or abs(t) > 1e-3:
                self.others.append((f, n, range(len(self.spots), len(self.spots) + len(some))))
                self.spots += [(q, f.normal_at(q)) for q in some]

    def _handles(self) -> list[tuple[Handle, np.ndarray]]:
        out = []
        for i in self._about():
            f = _whole(self.steps[i])
            for path, raw, value, angle in _sizes(f, self.params):
                if angle or path[-1] in ANGLES:
                    continue
                kind = f["constraints"][int(path[1])]["type"] if path[0] == "constraints" else path[2] if path[0] == "shapes" else path[0]
                h = Handle(f["id"], path, raw, value, _called(f, path), kind in PLACES, i == self.owner or self.steps[self.owner]["type"] not in ON_OTHERS)
                got = self._nudged(lambda d: self._built({i: _set(f, path, value + d)}))
                if got is not None and np.nanmax(np.abs(got)) > SAME:
                    out.append((h, got))
        return out

    def _named(self, tied: list[tuple[Handle, np.ndarray]]) -> list[tuple[Handle, np.ndarray]]:
        """The named dimensions that these numbers follow."""
        raws, out = self.data["params"], []
        names, todo = set(), [h.raw for h, _ in tied]
        while todo:
            for n in names_used(todo.pop().removeprefix("=")) - names:
                if n in raws:
                    names.add(n)
                    if isinstance(raws[n], str):
                        todo.append(raws[n])
        for n in sorted(k for k in names if not isinstance(raws[k], str)):
            other = lambda d: resolve_params({**raws, n: raws[n] + d})
            try:
                follow = [(h, got, (number(h.raw, other(NUDGE)) - h.value) / NUDGE) for h, got in tied]
            except ExprError:
                continue
            guess = sum(np.nan_to_num(got) * k for _, got, k in follow)
            if np.abs(guess).max() > SAME and (got := self._nudged(lambda d: self._built({}, other(d)))) is not None and np.nanmax(np.abs(got)) > SAME:
                out.append((Handle("", (n,), raws[n], float(raws[n]), n, own=any(h.own and abs(k) > SAME for h, _, k in follow)), got))
        return out

    def _ways(self) -> list[Way]:
        self._look()
        every = self._handles()
        free, tied = [h for h in every if not h[0].tied], [h for h in every if h[0].tied]
        named = self._named(tied)
        out = self._threads() + self._best([*named, *free])
        if tied:
            out += self._best(every, only=lambda hs: any(h.tied for h in hs), extra=5)
        if not out:         # it changes shape as it moves, like a rounded edge: go by the spot that is held
            out = [Way([(h, float(1 / got[0]))], 3 + 2.5 * (not h.own), self._moved(got / got[0])) for h, got in [*named, *free, *tied] if not h.place and abs(got[0]) > .05]
        seen, kept = set(), []
        for w in sorted(out, key=lambda w: w.cost):
            key = frozenset((h.step, h.path) for h, _ in w.changes)
            if key not in seen:
                seen.add(key)
                kept.append(w)
        return kept[:6]

    def _best(self, cols, only=lambda hs: True, extra=0.0) -> list[Way]:
        """The fewest numbers that move the whole face evenly, and if they can, nothing else."""
        if not cols:
            return []
        J = np.nan_to_num(np.column_stack([got for _, got in cols]))
        own, out = self.own, []
        users = {h.name: len([u for u in _param_users(self.data, h.name) if u != f"part {self.part}"]) for h, _ in cols if not h.step}
        for size in (1, 2, 3, 4):
            if size > 1 and (any(w.still for w in out) or out and not self.flat) or size > 2 and len(cols) > MOST_TOGETHER:
                break
            for pick in itertools.combinations(range(len(cols)), size):
                hs = [cols[i][0] for i in pick]
                if not only(hs):
                    continue
                A = J[:, pick] if size > 1 else J[:own, pick]
                want = np.r_[np.ones(own), np.zeros(len(A) - own)]
                k, *_ = np.linalg.lstsq(A, want, rcond=None)
                if np.abs(A @ k - want).max() > SAME or not 1e-3 < np.abs(k).min() <= np.abs(k).max() < 1 / SAME:
                    continue
                k = np.array([_plain(x) for x in k])
                every, places = J[:, pick] @ k, sum(h.place for h in hs)
                drags = sum(min(float(np.abs(every[at]).max()), 1.0) for _, _, at in self.others)
                shared = size > 1 and any(users.get(h.name) for h in hs if not h.step)
                cost = 2 * drags / (1 + drags) + (1.0 if places == size else .5 * places / size) + .25 * (size - 1) + .1 * any(not h.step for h in hs) + shared + 2.5 * any(not h.own for h in hs) + extra
                w = Way(list(zip(hs, map(float, k))), cost, self._moved(every), still=drags < SAME)
                if size == 1 or self._holds(w):
                    out.append(w)
        return sorted(out, key=lambda w: w.cost)[:4]

    def _moved(self, rates) -> list:
        return [(f, n, 1.0) for f, n in self.group] + [(f, n, float(rates[at[0]])) for f, n, at in self.others if abs(np.nan_to_num(rates[at[0]])) > SAME]

    def _holds(self, w: Way) -> bool:
        """Whether numbers that change together still do as told further away, not only for a nudge."""
        want = np.r_[np.ones(self.own), np.zeros(len(self.spots) - self.own)]
        for by in (1.0, -1.0, .2):
            try:
                steps, params = self._changed(w, by)
                got = self._seen(self._built({i: f for i, f in enumerate(steps) if f is not self.steps[i]}, resolve_params(params) if params != self.data["params"] else None))
            except (FeatureError, ExprError):
                continue
            return bool(np.nanmax(np.abs(got - want * by)) < 2 * SAME)
        return False

    def _threads(self) -> list[Way]:
        """A hole for a thread goes from one thread to the next."""
        f = self.steps[self.owner]
        key = {"hole": "size", "boss": "hole"}.get(f["type"])
        if not key or f.get(key) not in THREADS:
            return []
        stops = []
        for t in THREADS:
            try:
                got = self._seen(self._built({self.owner: {**f, key: t}}))[:self.own]
            except FeatureError:
                continue
            if not np.isnan(got).any() and np.ptp(got) < SAME:
                stops.append((t, float(got.mean())))
        if len(stops) < 2 or np.ptp([s for _, s in stops]) < SAME:
            return []
        return [Way([(Handle(f["id"], (key,), f[key], 0.0, _called(f, (key,))), 1.0)], 0.0, self._moved(np.zeros(len(self.spots))), stops)]

    def _changed(self, w: Way, by: float) -> tuple[list[dict], dict]:
        """The steps that are on, and the named dimensions, when the face has gone this far."""
        steps, params = list(self.steps), dict(self.data["params"])
        for h, k in w.changes:
            v = w.becomes(by) if w.stops else _tidy(h.value + k * by)
            if h.step:
                i = next(i for i, f in enumerate(steps) if f["id"] == h.step)
                steps[i] = _with(steps[i], h.path, v)
            else:
                params[h.path[0]] = v
        return steps, params

    def moved(self, w: Way, by: float) -> tuple[list[dict], dict]:
        """All the steps of the part and the named dimensions when the face has gone this far. What was picked by a point on a face that moves goes along."""
        steps, params = self._changed(w, by)
        new = {f["id"]: _taken_along(f, w.moves, by) for f in steps}
        return [new.get(f["id"], f) for f in self.data["parts"][self.part]["features"]], params


def _whole(f: dict) -> dict:
    """A step with the places written in that count as nought when they are left out."""
    if f["type"] in ("box", "cylinder", "gear"):
        return {**f, "at": f.get("at", [0, 0, 0])}
    if f["type"] != "sketch":
        return f
    plane = f.get("plane", "XY")
    plane = {"offset": 0, **plane} if isinstance(plane, dict) and "base" in plane else {"base": plane, "offset": 0}
    return {**f, "plane": plane, **({"shapes": [{"at": [0, 0], **s} for s in f["shapes"]]} if f.get("shapes") else {})}


def _with(f: dict, path: tuple, value) -> dict:
    """A step with one number changed, and nothing else written in."""
    out = _set(_whole(f), path, value)
    if path[0] != "plane" and f["type"] == "sketch":
        out["plane"] = f.get("plane", "XY")
    if path[0] == "shapes":
        for new, was in zip(out["shapes"], f["shapes"]):
            if "at" not in was and new["at"] == [0, 0]:
                del new["at"]
    elif "shapes" in f:
        out["shapes"] = f["shapes"]
    if path[0] != "at" and "at" not in f:
        out.pop("at", None)
    return out


def _called(f: dict, path: tuple) -> str:
    """What to call one number of a step, such as "body size x"."""
    head, last = path[0], path[-1]
    if head == "constraints":
        c = f["constraints"][int(path[1])]
        return f"{f['id']} {({'dx': 'x', 'dy': 'y'}).get(c['type'], c['type'])} of {' to '.join(c['of'])}"
    if head == "shapes":
        words = {"rect": ("width", "height"), "slot": ("length", "width"), "at": ("place x", "place y")}
        kind = path[2]
        if kind == "polygon":
            return f"{f['id']} corner {int(path[3]) + 1} {'xy'[int(last)]}"
        return f"{f['id']} {words[kind][int(last)] if kind in words else {'circle': 'diameter', 'r': 'corner radius'}.get(kind, kind)}"
    if head == "curves":
        return f"{f['id']} radius of {path[1]}"
    axes = "uv" if f["type"] in ("hole", "boss") and head == "at" else "xyz"
    more = [axes[int(last)] if last.isdigit() and int(last) < 3 else ""]
    if head in ("path", "points") or head == "at" and len(path) == 3:
        more.insert(0, path[1] if head == "points" else str(int(path[1]) + 1))
    return " ".join(x for x in (f["id"], WORDS.get(head, head), *more) if x)


def _plain(x: float) -> float:
    """Take the noise of a nudge off a rate that is really ½, 1 or 2."""
    near = round(x * 24) / 24
    return near if abs(x - near) < 2e-3 and near else x


def _shift(solid, p, n) -> float | None:
    """How far along n from p the solid has a face that looks the same way. The nearest one."""
    from nanocct.BRepIntCurveSurface import BRepIntCurveSurface_Inter
    from nanocct.gp import gp_Dir, gp_Lin, gp_Pnt
    from build123d import Face as Side
    hits = BRepIntCurveSurface_Inter()
    hits.Init(solid.wrapped, gp_Lin(gp_Pnt(*p), gp_Dir(*n)), 1e-6)
    found = []
    while hits.More():
        found.append((abs(hits.W()), hits.W(), hits.Pnt(), hits.Face()))
        hits.Next()
    for _, t, q, face in sorted(found, key=lambda h: h[0]):
        if Side(face).normal_at(Vector(q.X(), q.Y(), q.Z())).dot(n) > .95:
            return t
    return None


def _some(face) -> list[Vector]:
    """Spots well inside a face, the middle first."""
    out = []
    for u, v in ((.5, .5), (.27, .31), (.71, .29), (.31, .73), (.69, .67), (.1, .12), (.9, .11), (.12, .88), (.87, .9), (.5, .04), (.5, .96), (.04, .5), (.96, .5)):
        p = face.position_at(u, v)
        if face.distance_to(p) < 1e-5 and all(e.distance_to(p) > 1e-3 for e in face.edges()):
            out.append(p)
        if len(out) == 5:
            break
    return out


def _inside(face) -> Vector:
    return next(iter(_some(face)), None) or Vector(*face.distance_to_with_closest_points(face.center())[1])


def _taken_along(f: dict, moves: list, by: float) -> dict:
    """A step with the points that name a face or an edge moved with the faces they lie on."""
    numbers = lambda p: isinstance(p, (list, tuple)) and len(p) == 3 and all(isinstance(v, (int, float)) for v in p)

    def there(p, only=None):
        q = Vector(*p)
        gone = [n * (k * by) for face, n, k in moves if (only is None or abs(n.dot(only)) > .999) and face.distance_to(q) < .06]
        if not gone:
            return p
        for g in gone:
            q += g
        return [_tidy(round(v, 3)) for v in q]

    def walk(x):
        if isinstance(x, dict):
            return {k: there(v) if k == "near" and numbers(v) else [there(p) if numbers(p) else p for p in v] if k == "near" and isinstance(v, list) and v and isinstance(v[0], (list, tuple)) else walk(v) for k, v in x.items()}
        return [walk(v) for v in x] if isinstance(x, list) else x

    f = {k: walk(v) if k in ("face", "plane", "open", "edges") else v for k, v in f.items()}
    if f["type"] == "connector" and numbers(f.get("origin")) and numbers(z := f.get("z", (0, 0, 1))) and any(z):
        f["origin"] = there(f["origin"], Vector(*z).normalized())
    return copy.deepcopy(f)


def tell(data: dict, held: Face, w: Way, by: float) -> str:
    """What was changed, and what else it reaches."""
    out = w.said(by) + "."
    follow = sorted({u.removeprefix("part ") for h, _ in w.changes if not h.step for u in _param_users(data, h.name)} - {held.part})
    if follow:
        out += f" {', '.join(follow[:4])}{' and more' if len(follow) > 4 else ''} follow{'s' * (len(follow) == 1)} it too."
    n = sum(c["part"] == held.part for c in data["assembly"]["components"].values())
    return out + (f" All {n} of {held.part} changed." if n > 1 else "")


@command
def move_face(d: Design, part: str, face: str | dict, by: float | None = None, to: float | str | None = None, way: int = 0):
    """Move a face of a part you design yourself by changing the dimension that sets it, as a person does by dragging it.
    by: mm the way the face looks, minus to push it in; or to: what its dimension should become, a number or a thread such as M4 for a threaded hole.
    way: 0 takes the dimension that moves the least else; 1, 2 ... the other ones that move the face too. The answer says which one it was, and what the others are."""
    if (by is None) == (to is None):
        raise CommandError("say either by, how far the face goes, or to, what its dimension becomes")
    held = Face(d.data, part, face)
    if isinstance(way, bool) or not isinstance(way, int) or not 0 <= way < len(held.ways):
        raise CommandError(f"way goes from 0 to {len(held.ways) - 1} for this face: {', '.join(w.name for w in held.ways)}")
    w = held.ways[way]
    by = w.to(to) if by is None else real(by, "by")
    if w.stops:
        by = w.snapped(by, 0)
    was = copy.deepcopy(d.data)
    steps, params = held.moved(w, by)
    d.data["parts"][part]["features"], d.data["params"] = steps, params
    if params != was["params"]:
        _refuse_if_broken(d, was)
    from .commands import _try_part
    _try_part(d, part)
    others = [f"{i} {o.name}" for i, o in enumerate(held.ways) if i != way]
    return tell(d.data, held, w, by) + (f" Other ways: {', '.join(others)}." if others else "")
