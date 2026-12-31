"""How far a gap in the assembly can drift when every part is a little off: worst case, and what most assemblies will do."""
from __future__ import annotations

import copy
import functools
import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..doc import CommandError, Design, check_id, command, get, real
from ..expr import ExprError, names_used, number, resolve_params
from ..rules import found, rule
from .gdt import freedom

ISO_M = ((3, .1), (6, .1), (30, .2), (120, .3), (400, .5), (1000, .8), (2000, 1.2), (math.inf, 2.0))
ISO_F = ((3, .05), (6, .05), (30, .1), (120, .15), (400, .2), (1000, .3), (math.inf, .5))
_steps = lambda table: lambda v: next(t for most, t in table if v <= most)
GRADES = {  # words in a part's process, what to call it, and ± mm for a size in mm
    "2768-f": (("2768-f",), "ISO 2768-f", _steps(ISO_F)),
    "2768-m": (("2768",), "ISO 2768-m", _steps(ISO_M)),
    "print": (("print", "sla", "sls", "fdm"), "3D print, ±0.2 mm or 0.5 %", lambda v: max(.2, .005 * v)),
    "laser": (("laser", "waterjet"), "laser cut, ±0.15 mm", lambda v: .15),
    "cnc": (("cnc", "mill", "turn", "lathe", "machin"), "CNC, ±0.125 mm", lambda v: .125)}
DEGREES = .5            # what an angle may be off by, unless it is said
SAMPLES, SEED = 200_000, 1
ANGLES = {"angle", "rot", "taper", "turn"}
FIELDS = {  # the numbers of a feature that somebody has to make to size
    "box": ("size", "at", "r"), "cylinder": ("d", "h", "at"), "hole": ("at", "size", "depth"), "boss": ("at", "d", "h", "hole", "hole_depth"),
    "sketch": ("plane.offset", "shapes", "constraints", "points", "curves"), "extrude": ("distance", "taper"), "revolve": ("angle",), "fillet": ("r",), "chamfer": ("d",),
    "shell": ("wall",), "pattern": ("linear.step", "circular.at"), "connector": ("at", "origin", "d", "depth"), "sweep": ("path", "r", "at", "helix.d", "helix.pitch", "helix.h"), "gear": ("width", "bore", "at")}
_cache: OrderedDict[str, "Stack"] = OrderedDict()


def grade(process: str) -> tuple[str, callable]:
    """What a process is called and how exact it is. Anything unknown, and what is bought, counts as ISO 2768-m."""
    p = (process or "").lower()
    _, name, fn = next((g for g in GRADES.values() if any(w in p for w in g[0])), GRADES["2768-m"])
    return name, fn


@dataclass
class Share:
    """One thing that isn't exact, and how far it moves the gap down and up."""
    what: str
    size: float
    plus: float
    minus: float
    low: float
    high: float
    unit: str = "mm"
    play: bool = False      # parts settle anywhere in it, so it never averages out

    @property
    def spread(self) -> float:
        return self.high - self.low


@dataclass
class Stack:
    a: str
    b: str
    nominal: float
    chain: list[str]
    shares: list[Share] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def worst(self) -> tuple[float, float]:
        return self.nominal + sum(s.low for s in self.shares), self.nominal + sum(s.high for s in self.shares)

    def _centred(self):
        random = [s for s in self.shares if not s.play]
        play = [s for s in self.shares if s.play]
        return self.nominal + sum(s.low + s.high for s in random) / 2, np.array([s.spread / 2 for s in random]), sum(s.low for s in play), sum(s.high for s in play)

    @property
    def usual(self) -> tuple[float, float]:
        """The root of the summed squares: 99.7 % of assemblies, if every size is spread evenly round the middle of its tolerance with three sigmas inside it."""
        mid, half, down, up = self._centred()
        rss = math.sqrt(float(half @ half))
        return mid - rss + down, mid + rss + up

    @functools.cached_property
    def drawn(self) -> np.ndarray:
        """The gap in many assemblies made at random, without the play between parts."""
        mid, half, _, _ = self._centred()
        dice, out = np.random.default_rng(SEED), np.full(SAMPLES, mid)
        for h in half:
            out += h * np.clip(dice.standard_normal(SAMPLES) / 3, -1, 1)
        return out

    @property
    def sampled(self) -> tuple[float, float]:
        """The same 99.7 % counted in the random assemblies."""
        _, _, down, up = self._centred()
        lo, hi = np.percentile(self.drawn, [.135, 99.865])
        return float(lo) + down, float(hi) + up

    def outside(self, least=None, most=None) -> float:
        """The share of assemblies that miss the limits, with the play taken the wrong way."""
        _, _, down, up = self._centred()
        bad = np.zeros(SAMPLES, bool)
        if least is not None:
            bad |= self.drawn + down < least - 1e-9
        if most is not None:
            bad |= self.drawn + up > most + 1e-9
        return float(bad.mean())

    @property
    def biggest(self) -> list[Share]:
        return sorted(self.shares, key=lambda s: -s.spread)


def words(s: Stack, most: int = 8) -> list[str]:
    rng = lambda r: f"{r[0]:.3f} to {r[1]:.3f} mm"
    total = sum(x.spread for x in s.shares) or 1
    rows = [f"From {s.a} to {s.b}: {s.nominal:.3f} mm as drawn, through {', '.join(s.chain)}.", f"Worst case: {rng(s.worst)}.",
            f"99.7 % of assemblies: {rng(s.usual)} by root-sum-square, {rng(s.sampled)} in {SAMPLES:,} random ones."]
    if s.shares:
        rows.append("What moves it most:")
        for x in s.biggest[:most]:
            tol = f"±{x.plus:.3g}" if abs(x.plus - x.minus) < 1e-9 else f"+{x.plus:.3g} −{x.minus:.3g}"
            rows.append(f"  {x.what}{'' if x.play else f' {x.size:.4g}'} {tol} {x.unit}: {x.low:+.3f} to {x.high:+.3f} mm ({100 * x.spread / total:.0f} %)")
        if len(s.shares) > most:
            rows.append(f"  and {len(s.shares) - most} smaller ones")
    return rows + s.notes


def split(ref) -> tuple[str, str | dict]:
    """"lid.under" is a connector, "lid.>Z" the outermost flat face looking up, {"component": "lid", "face": {...}} any face."""
    if isinstance(ref, dict):
        if not {"component", "face"} <= set(ref):
            raise CommandError('write a face as {"component": "lid", "face": {"dir": ">Z", "near": [x, y, z]}}')
        return ref["component"], ref["face"]
    comp, dot, end = str(ref).partition(".")
    if not dot or not end:
        raise CommandError(f'{ref!r}: write component.connector, such as "lid.under", or component.face, such as "lid.<Z"')
    return comp, {"dir": end} if end[0] in "<>" else end


def _told(ref) -> str:
    return ref if isinstance(ref, str) else f"{ref['component']} {json.dumps(ref['face'])}"


class _Chain:
    """The parts between two places, and where those places are when one of the parts comes out different."""

    def __init__(self, m, a, b, along: str):
        self.m, self.ends, self.along = m, [split(a), split(b)], along.upper()
        if self.along not in ("", "X", "Y", "Z"):
            raise CommandError(f"along must be X, Y or Z, or left out to measure the way {_told(a)} faces; got {along!r}")
        for comp, end in self.ends:
            c = get(m.components, comp, "component")
            if not c.placed:
                raise CommandError(f"{comp} isn't joined to anything, so it has no fixed place; join it first")
            if isinstance(end, str):
                c.connector(end)
        ups = [self._up(comp) for comp, _ in self.ends]
        top = [c for c in ups[0] if c in ups[1]][:1]
        below = [up[:up.index(top[0])] if top else up for up in ups]
        self.ids = [*below[0], *top, *reversed(below[1])]
        self.joints = [m.joints[m.components[c].via] for c in self.ids if m.components[c].via and c not in top]
        self.uses: dict[str, list] = {c: [] for c in self.ids}
        for comp, end in [*self.ends, *(e for j in self.joints for e in self._sides(j))]:
            if end not in self.uses[comp]:
                self.uses[comp].append(end)
        pts = self.spots({})
        if self.along:
            self.way = np.eye(3)["XYZ".index(self.along)]
            face = float(pts[0][1] @ self.way)
            if face < -.5 or abs(face) <= .5 and (pts[1][0] - pts[0][0]) @ self.way < 0:
                self.way = -self.way
        self.nominal = self.gap({})

    @staticmethod
    def _sides(j):
        return (j.ends[1], j.ends[0]) if j.type == "fastener" else j.ends

    def _up(self, comp) -> list[str]:
        out = [comp]
        while via := self.m.components[out[-1]].via:
            (a, _), (b, _) = self._sides(self.m.joints[via])
            out.append(a if out[-1] == b else b)
        return out

    def _con(self, comp, name, built):
        cons = (built.get(comp) or self.m.components[comp].built).connectors
        if name not in cons:
            raise ValueError(f"{comp} loses its connector {name}")
        return cons[name]

    def loc(self, comp, built):
        from build123d import Pos
        c = self.m.components[comp]
        if not c.via:
            return c.loc
        j = self.m.joints[c.via]
        (a, an), (b, bn) = self._sides(j)
        A, B, T = self._con(a, an, built), self._con(b, bn, built), self.m.transform(j)
        if comp == b:
            seat = Pos(0, 0, -A.seat) if j.type == "fastener" else Pos(0, 0, 0)
            return self.loc(a, built) * A.loc * seat * T * B.loc.inverse()
        return self.loc(b, built) * B.loc * T.inverse() * A.loc.inverse()

    def spot(self, comp, end, built) -> tuple[np.ndarray, np.ndarray]:
        from .model import _mat
        from .part import pick_face
        at = _mat(self.loc(comp, built))
        if isinstance(end, str):
            m = _mat(self._con(comp, end, built).loc)
            p, z = m[:, 3], m[:, 2]
        else:
            f = pick_face((built.get(comp) or self.m.components[comp].built).solid, end)
            p, z = np.array(tuple(f.center())), np.array(tuple(f.normal_at()))
        return at[:, :3] @ p + at[:, 3], at[:, :3] @ z

    def spots(self, built):
        return [self.spot(comp, end, built) for comp, end in self.ends]

    def gap(self, built) -> float:
        (pa, za), (pb, _) = self.spots(built)
        return float((pb - pa) @ (self.way if self.along else za))

    def direction(self) -> np.ndarray:
        return self.way if self.along else self.spots({})[0][1]


def _leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, (*path, str(k)))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _leaves(v, (*path, str(i)))
    elif not isinstance(x, bool):
        yield path, x


def _sizes(f: dict, params: dict):
    """The sizes in one feature: where each one is, its value, and whether it is an angle."""
    for want in FIELDS.get(f["type"], ()):
        head, _, sub = want.partition(".")
        x = f.get(head)
        if sub:
            x = x.get(sub) if isinstance(x, dict) else None
        if x is None or (f["type"] == "sketch" and head in ("points", "curves") and f.get("constraints")):
            continue
        for path, v in _leaves(x, tuple(want.split("."))):
            if f["type"] == "sketch" and (head == "constraints" and path[-1] != "value" or head == "curves" and path[-1] != "r" or "cut" in path):
                continue
            try:
                value = number(v, params) if not isinstance(v, str) or v.startswith("=") else None
            except ExprError:
                value = None
            if value is not None:
                angle = path[-1] in ANGLES or head == "constraints" and f["constraints"][int(path[1])]["type"] == "angle"
                yield path, v, value, angle


def _set(f: dict, path, value) -> dict:
    out = copy.deepcopy(f)
    x = out
    for k in path[:-1]:
        x = x[int(k) if isinstance(x, list) else k]
    x[int(path[-1]) if isinstance(x, list) else path[-1]] = value
    return out


def _needed(features: list[dict], uses: list) -> list[dict]:
    """The features that the places in use depend on, so nothing else is built again and again."""
    if any(not isinstance(u, str) for u in uses):
        return features
    maker = {}
    for i, f in enumerate(features):
        for u in uses:
            if u == f.get("name", f["id"]) and f["type"] == "connector" or u.startswith(f["id"] + "."):
                maker[u] = i
    if len(maker) < len(uses):
        return features
    alone = lambda f: f["type"] in ("cylinder", "gear") and f.get("op", "add") == "add" or f["type"] == "connector" and "face" not in f and "hole" not in f
    if all(alone(features[i]) for i in maker.values()):
        return [features[i] for i in sorted(set(maker.values()))]
    return features[:max(maker.values()) + 1]


def given(m, part: str):
    """The sizes of a part that a tolerance was given for, or for the step they are in or a dimension they are made from."""
    said = [k for k in tolerances(m.data) if k.startswith("=") or k.startswith(part + ".")]
    for f in m.data["parts"][part].get("features", []) if said else ():
        for path, raw, value, angle in () if f.get("off") else _sizes(f, m.params):
            full = ".".join([part, f["id"], *path])
            if any(full == k or full.startswith(k + ".") for k in said) or isinstance(raw, str) and any(k[0] == "=" and names_used(raw[1:]) & _from(m.data["params"], k[1:]) for k in said):
                yield f["id"], path, raw, value, angle


def _tolerance(m, part: str, fid: str, path, raw, value: float, angle: bool) -> tuple[float, float]:
    """What is allowed above and below a size: said for it, for the dimension it is made from, for its part, or usual for the process."""
    said = tolerances(m.data)
    if (place := freedom(m.data, m.params, part, fid, path)) is not None:
        return (place[0] + _grown(m, part, fid, path) / 2 if place[1] else place[0],) * 2
    full = [part, fid, *path]
    for n in range(len(full), 1, -1):
        if (key := ".".join(full[:n])) in said:
            return tuple(said[key])
    if isinstance(raw, str):
        up = down = 0.0
        for p, (plus, minus) in ((k[1:], v) for k, v in said.items() if k.startswith("=")):
            if p not in m.params or not (names_used(raw[1:]) & _from(m.data["params"], p)):
                continue
            for d in (plus, -minus):
                got = number(raw, resolve_params({**m.data["params"], p: m.params[p] + d})) - value
                up, down = up + max(got, 0), down + max(-got, 0)
        if up or down:
            return up, down
    if angle:
        return DEGREES, DEGREES
    if part in said:
        return tuple(said[part])
    if value == 0:          # drawn from the middle or an edge: a place to measure from, which has no size of its own
        return 0.0, 0.0
    t = grade(m.data["parts"][part].get("process", "3D print"))[1](abs(value))
    return t, t


def _grown(m, part: str, fid: str, path) -> float:
    """How much larger than its tightest size a hole can come out, which a position with a modifier lets it be off by as well."""
    from .model import part_built
    con = part_built(m.data, m.params, part).connectors.get(f"{fid}.{int(path[1]) + 1 if len(path) > 2 else 1}")
    f = next(f for f in m.data["parts"][part]["features"] if f["id"] == fid)
    field = "size" if f["type"] == "hole" else "hole" if f.get("hole") else "d"
    return sum(_tolerance(m, part, fid, (field,), f.get(field), con.d, False)) if con and con.d else 0.0


def _from(params: dict, name: str) -> set[str]:
    """A dimension, and those worked out from it."""
    out, grew = {name}, True
    while grew:
        more = {k for k, v in params.items() if isinstance(v, str) and names_used(v.removeprefix("=")) & out} - out
        out, grew = out | more, bool(more)
    return out


def tolerances(data: dict) -> dict[str, list[float]]:
    return data["rules"].get("tolerances", {})


def measure(m, a, b, along: str = "") -> Stack:
    """The gap from a to b with everything that makes it uncertain. Lengths count the way a faces, so a gap that closed up is negative."""
    ch = _Chain(m, a, b, along)
    data, parts = m.data, {c: m.components[c].part for c in ch.ids}
    key = json.dumps([_told(a), _told(b), along, ch.ids, {p: data["parts"][p] for p in parts.values()}, {j.id: j.data for j in ch.joints}, {c: data["assembly"]["components"][c] for c in ch.ids},
                      data["params"], tolerances(data)], sort_keys=True, default=str)
    if key not in _cache:
        _cache[key] = _measured(m, ch, _told(a), _told(b))
        while len(_cache) > 30:
            _cache.popitem(last=False)
    _cache.move_to_end(key)
    return _cache[key]


def _measured(m, ch: _Chain, a: str, b: str) -> Stack:
    out, way = Stack(a, b, ch.nominal, ch.ids), ch.direction()
    built_before: dict[tuple, object] = {}
    for c in ch.ids:
        part, spec = m.components[c].part, m.data["parts"][m.components[c].part]
        if "library" in spec or any(f["type"] == "step" for f in spec["features"]):
            out.shares += _as_bought(m, ch, c, spec, way)
            continue
        out.shares += _own(m, ch, c, part, spec, built_before, out.notes)
    said = tolerances(m.data)
    for j in ch.joints:
        if j.id in said:
            plus, minus = said[j.id]
            off, got = number(j.data.get("offset", 0), m.params), []
            was = j.data
            try:
                for d in (plus, -minus):
                    j.data = {**was, "offset": off + d}
                    got.append(ch.gap({}) - ch.nominal)
            finally:
                j.data = was
            out.shares.append(Share(f"the gap set in {j.id}", off, plus, minus, min(*got, 0), max(*got, 0)))
        if (loose := _play(m, j)) > 1e-6:
            from .model import _mat
            host, name = ch._sides(j)[0]
            axis = _mat(m.components[host].world(name))[:, 2]
            side = math.sqrt(max(1 - float(axis @ way) ** 2, 0))
            if side > 1e-6:
                out.shares.append(Share(f"play in {j.id}", 0, loose, loose, -loose * side, loose * side, play=True))
    out.shares = [s for s in out.shares if s.spread > 1e-9]
    return out


def _own(m, ch, c, part, spec, before, notes) -> list[Share]:
    """Build a part again with each of its sizes at its limits, and see what the gap does."""
    from .part import FeatureError, build_part
    needed, out = _needed([f for f in spec["features"] if not f.get("off")], ch.uses[c]), []
    smooth = all(isinstance(u, str) for u in ch.uses[c])       # the outermost face can become another one, but only in one direction
    for i, f in enumerate(needed):
        for path, raw, value, angle in _sizes(f, m.params):
            plus, minus = _tolerance(m, part, f["id"], path, raw, value, angle)
            name, got = ".".join([f["id"], *path]), []
            for d in (plus, -minus):
                if d == 0:
                    got.append(0.0)
                    continue
                key = (part, tuple(str(u) for u in ch.uses[c]), name, d)
                if key not in before:
                    try:
                        before[key] = build_part({**spec, "features": [*needed[:i], _set(f, path, value + d), *needed[i + 1:]]}, m.params, m.data.get("solids"))
                    except FeatureError:
                        before[key] = None
                try:
                    got.append(ch.gap({c: before[key]}) - ch.nominal if before[key] else None)
                except ValueError:
                    got.append(None)
                if smooth and got[-1] is not None and abs(got[-1]) < 1e-9:      # this size has nothing to do with the gap
                    break
            if None in got:
                other = next((g for g in got if g is not None), None)
                if other is None:
                    notes.append(f"{part} can't be built with {name} at its limits, so that one isn't counted.")
                    continue
                got = [-other if g is None else g for g in got]
            if len(got) == 2:
                out.append(Share(f"{c}: {name}", value, plus, minus, min(*got, 0), max(*got, 0), "°" if angle else "mm"))
    return out


def _as_bought(m, ch, c, spec, way) -> list[Share]:
    """A bought part is one size here: how far apart its two places in the chain are."""
    if len(ch.uses[c]) < 2:
        return []
    pts = [ch.spot(c, u, {})[0] for u in ch.uses[c][:2]]
    span = abs(float((pts[1] - pts[0]) @ way))
    part = m.components[c].part
    plus, minus = tolerances(m.data).get(part) or [0 if span < 1e-9 else grade(spec.get("process", "bought"))[1](span)] * 2
    names = " to ".join(u if isinstance(u, str) else u.get("dir", "a face") for u in ch.uses[c][:2])
    return [Share(f"{c}: {names}", span, plus, minus, -minus, plus)] if span > 1e-9 or part in tolerances(m.data) else []


def _play(m, j) -> float:
    """How far a shaft can shift sideways in its hole."""
    from .part import THREADS
    ends = [m.components[c].connector(n) for c, n in _Chain._sides(j)]
    hole, shaft = next((k for k in ends if k.kind == "hole"), None), next((k for k in ends if k.kind == "shaft"), None)
    if not hole or not shaft or not hole.d or not shaft.d or hole.thread and hole.d <= THREADS[hole.thread][0] + .01:
        return 0.0
    return max(0.0, (hole.d - shaft.d) / 2)


def of(design, a, b, along: str = "") -> Stack:
    from .model import Model
    return measure(Model.of(design), a, b, along)


@command
def set_tolerance(d: Design, of: str, plus: float | None, minus: float | None = None):
    """Say how exact something is made, in mm (degrees for an angle): plus above its size and minus below, or both the same. null takes it away.
    of: one size "lid.plate.size.2" (part, feature, field), a whole feature "lid.plate", a whole part "lid", every size made from a named dimension "=wall", or the gap set in a joint "joint_1".
    A hole's place follows its position instead, if add_geometric_tolerance gives it one. What isn't said follows the part's process: 3D print ±0.2 mm or 0.5 %, laser cut ±0.15, CNC ±0.125, and ISO 2768-m for the rest and for bought parts. set_part changes the process, which can also be "ISO 2768-f"."""
    table = d.data["rules"].get("tolerances", {})
    if plus is None:
        get(table, of, "tolerance")
        del table[of]
        if not table:
            del d.data["rules"]["tolerances"]
        return
    _check_target(d, of)
    up = real(plus, "plus", least=0)
    d.data["rules"].setdefault("tolerances", {})[of] = [up, up if minus is None else real(abs(real(minus, "minus")), "minus")]


def _check_target(d, of):
    if not isinstance(of, str) or not of:
        raise CommandError('say what is that exact, such as "lid", "lid.plate.size.2" or "=wall"')
    if of.startswith("="):
        return get(d.data["params"], of[1:], "dimension")
    part, *rest = of.split(".")
    if not rest and part in d.data["assembly"]["joints"]:
        return
    if part not in d.data["parts"] and any(c["part"] != part for k, c in d.data["assembly"]["components"].items() if k == part):
        raise CommandError(f"{part} is a component; name its part, {d.data['assembly']['components'][part]['part']}")
    spec = get(d.data["parts"], part, "part")
    if not rest:
        return
    f = next((f for f in spec.get("features", []) if f["id"] == rest[0]), None)
    if f is None:
        raise CommandError(f"{part} has no feature {rest[0]!r}; it has {', '.join(f['id'] for f in spec.get('features', [])) or 'none'}")
    have = [".".join(p) for p, *_ in _sizes(f, d.params)]
    if rest[1:] and not any(h == (w := ".".join(rest[1:])) or h.startswith(w + ".") for h in have):
        raise CommandError(f"{part}.{rest[0]} has no size {'.'.join(rest[1:])!r}; it has {', '.join(have[:20]) or 'none'}")


@command
def add_fit(d: Design, id: str, a: str | dict, b: str | dict, least: float | None = None, most: float | None = None, along: str = "", judge: str = "worst", why: str = ""):
    """Ask that a gap stays right when the parts aren't exact, e.g. id="lid_clears", a="base.rim", b="lid.under", least=0.1. Checked with the other rules, through every part between the two.
    a and b: a connector "lid.under", or a flat face "lid.<Z" (the outermost one that way in the part's own directions), or {"component": "lid", "face": {"dir": "<Z", "near": [x, y, z]}}.
    The gap counts from a to b the way a faces, or along X, Y or Z of the assembly. least and most in mm. judge: worst (every size at its limit at once) or statistical (99.7 % of assemblies). set_tolerance says how exact things are."""
    from .model import Model
    if least is None and most is None:
        raise CommandError("say least, most or both, in mm")
    lo, hi = (None if v is None else real(v, k) for k, v in (("least", least), ("most", most)))
    if lo is not None and hi is not None and lo > hi:
        raise CommandError(f"least can't be above most; got {lo:g} and {hi:g}")
    if judge not in ("worst", "statistical"):
        raise CommandError("judge must be worst or statistical")
    ch = _Chain(Model.of(d), a, b, along)
    d.data["rules"].setdefault("fits", {})[check_id(id)] = {"a": a, "b": b, **{k: v for k, v in (("least", lo), ("most", hi), ("along", along.upper()), ("judge", judge), ("why", why)) if v not in (None, "")}}
    return f"{ch.nominal:.3f} mm as drawn, through {', '.join(ch.ids)}"


@command
def remove_fit(d: Design, id: str):
    """Stop asking for a gap."""
    table = d.data["rules"].get("fits", {})
    get(table, id, "fit")
    del table[id]
    if not table:
        del d.data["rules"]["fits"]


@rule("M14", "Doesn't fit when parts aren't exact", "mech")
def fits(ctx):
    """Works out each gap asked for with add_fit from the tolerances of every part between its two ends."""
    for id, q in ctx.data["rules"].get("fits", {}).items():
        why = f" ({q['why']})" if q.get("why") else ""
        try:
            s = measure(ctx.model, q["a"], q["b"], q.get("along", ""))
        except ValueError as e:
            yield found(f"{id} can't be checked: {e}", "Change it with add_fit, or take it away with remove_fit.", title="Fit can't be checked", features=[id])
            continue
        least, most = q.get("least"), q.get("most")
        lo, hi = s.worst if q.get("judge", "worst") == "worst" else s.usual
        low, high = least is not None and lo < least - 1e-6, most is not None and hi > most + 1e-6
        if not low and not high:
            continue
        got, limit = (lo, least) if low else (hi, most)
        case = "in the worst case" if q.get("judge", "worst") == "worst" else "in 99.7 % of assemblies"
        first = "; ".join(f"{x.what} {x.low:+.2f}/{x.high:+.2f}" for x in s.biggest[:3])
        share = s.outside(least, most)
        often = "Almost none made at random fail" if share < 1e-4 else f"Made at random, {100 * share:.2g} % of them fail"
        off = f"The gap {id}{why} from {s.a} to {s.b} is {s.nominal:.2f} mm as drawn but {got:.2f} mm {case}; it must be at {'least' if low else 'most'} {limit:g}. {often}."
        lack = (least - lo) if low else (hi - most)
        yield found(off + (f" Most of it comes from {first}." if first else ""), f"Make the gap {lack:.2f} mm {'larger' if low else 'smaller'}, or make the first of these more exact and say so with set_tolerance.",
                    measured=round(got, 3), limit=limit, unit="mm", parts=list(dict.fromkeys(split(q[k])[0] for k in "ab")), features=[id])
