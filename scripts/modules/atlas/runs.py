"""The simulations of a design, kept so that they can be read, zoomed into and compared afterwards."""
from __future__ import annotations

import difflib
import functools
import gzip
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from .doc import CommandError, _files, locked
from .versions import Versions

FOLDER = "runs"
KEEP = 20                   # the newest ones; older ones stay only while a goal needs them
GRAPHED = ("time", "motion", "frequency")
SETUP = {"time": ("seconds", "start", "drive"), "frequency": ("source", "low", "high", "show")}
MOVES = {"x": "mm", "y": "mm", "z": "mm", "went": "mm", "speed": "m/s", "tilt": "°", "heading": "°", "spin": "rad/s"}


# ---- keeping

def _folder(root) -> Path:
    return Path(root) / ".atlas" / FOLDER


def _numbers(root) -> list[int]:
    return sorted(int(f.stem) for f in _folder(root).glob("*.json") if f.stem.isdigit())


def _write(path: Path, body: bytes):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(body)
    os.replace(tmp, path)


def keep(root, data: dict, result: dict, ask: dict | None = None) -> int:
    """Keep a simulation with the design it was made of. Returns its number."""
    from .elec.spice import _fingerprint
    from .mech import moves
    kind = result["kind"]
    if ask is None:
        ask = {k: result[k] for k in SETUP[kind]} if kind in SETUP else result.get("ask") or {}
    ask = _asked(kind, ask)
    name = next((k for k, m in moves.load(root).items() if alike(kind, m["ask"], ask)), "") if kind == "motion" else ""
    more = {"data": data, **{k: result[k] for k in ("at", "frames", "joints", "signals", "told", "pieces", "floor", "room", "hits", "events", "sent", "speeds", "asked_for") if result.get(k) is not None}}
    facts = {"time": time.time(), "kind": kind, "name": name, "title": result.get("title", ""), "ask": ask, "print": _fingerprint(data, kind),
             "tree": Versions(Path(root)).tree(_files(data)), **{k: result.get(k) for k in ("show", "x", "seconds", "low", "high", "traces", "table", "over", "notes")}}
    folder = _folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder / "lock"):
        n = max(_numbers(root), default=0) + 1
        _write(folder / f"{n:05d}.more.gz", gzip.compress(json.dumps(more).encode(), 3))
        _write(folder / f"{n:05d}.json", json.dumps({"run": n, **facts}).encode())
        _tidy(root, data)
    return n


def adopt(root, other, n: int) -> int:
    """Take a run over from another folder. Returns its number here."""
    a, b = _folder(other) / f"{n:05d}.json", _folder(root)
    r, more = json.loads(a.read_text(encoding="utf-8")), (_folder(other) / f"{n:05d}.more.gz").read_bytes()
    b.mkdir(parents=True, exist_ok=True)
    with locked(b / "lock"):
        new = max(_numbers(root), default=0) + 1
        _write(b / f"{new:05d}.more.gz", more)
        _write(b / f"{new:05d}.json", json.dumps({**r, "run": new}).encode())
    return new


def show(root, other, data: dict):
    """Put the last simulation of another folder on the graphs and in the 3D view, as one of this design."""
    from .elec import spice
    from .mech import motion
    for file, key, now in ((motion.FILE, "design", lambda: motion.fingerprint(data)), (spice.FILE, "circuit", lambda: spice._fingerprint(data, kept["kind"]))):
        try:
            kept = json.loads((Path(other) / ".atlas" / file).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        _write(Path(root) / ".atlas" / file, json.dumps({**kept, key: now()}).encode())


def _tidy(root, data: dict):
    old = _numbers(root)[:-KEEP]
    if not old:
        return
    from . import goals
    needed = {r["run"] for g in goals.of(data).values() if (r := goals.latest(root, g))}
    for n in old:
        if n not in needed:
            for end in ("json", "more.gz"):
                (_folder(root) / f"{n:05d}.{end}").unlink(missing_ok=True)


def _asked(kind: str, ask: dict) -> dict:
    """What makes a simulation the same one. What it shows of it doesn't, except over frequency, where nothing else is kept."""
    return {k: v for k, v in ask.items() if k != "show" or kind == "frequency"}


def alike(kind: str, a: dict, b: dict) -> bool:
    a, b = _asked(kind, a), _asked(kind, b)
    if kind == "motion":
        from .mech import moves
        return moves.same(a, b)
    plain = lambda x: json.loads(json.dumps(x, sort_keys=True), parse_float=lambda v: round(float(v), 9), parse_int=float)
    return plain(a) == plain(b)


# ---- finding them again

@functools.lru_cache(64)
def _facts(path: str, stamp: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def facts(root, n: int) -> dict | None:
    f = _folder(root) / f"{n:05d}.json"
    try:
        return _facts(str(f), f.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


def every(root) -> list[dict]:
    """What is known about each kept run, the oldest first."""
    return [r for n in _numbers(root) if (r := facts(root, n))]


def pick(root, n: int = 0) -> dict:
    """The run with this number, or the last one for 0."""
    known = _numbers(root)
    if not known:
        raise CommandError("nothing has been simulated yet; run atlas_simulate or atlas_motion")
    r = facts(root, n or known[-1])
    if r is None:
        raise CommandError(f"there is no run {n}; the kept ones are {', '.join(map(str, known))}")
    return r


def called(r: dict) -> str:
    """What a run was, in a few words."""
    if r["kind"] == "motion":
        ends = f" for {r['seconds']:.3g} s" if r.get("seconds") else ""
        return (r["name"] or "how it moves") + ends
    if r["kind"] == "time":
        return f"the circuit for {r['seconds']:.3g} s"
    return "the frequency response" if r["kind"] == "frequency" else r["title"] or r["kind"]


# ---- reading them

def say(v: float, unit: str) -> str:
    from .elec.library import fmt
    if v is None or not math.isfinite(v):
        return "nothing"
    if unit == "mm":
        return "0 mm" if abs(v) < 5e-4 else f"{v:.4g} mm"
    return f"{v:.4g} dB" if unit == "dB" else fmt(v, unit, 4)


class Line:
    """One quantity over a whole run."""

    def __init__(self, name: str, unit: str, x, y):
        self.name, self.unit = name, unit
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)

    def _part(self, a=None, b=None):
        """The points from a to b, with the ends worked out."""
        x, y = self.x, self.y
        a, b = x[0] if a is None else max(a, x[0]), x[-1] if b is None else min(b, x[-1])
        if a > b:
            raise CommandError(f"the run goes from {x[0]:.4g} to {x[-1]:.4g}")
        inside = (x > a) & (x < b)
        return np.array([a, *x[inside], b]), np.array([self.at(a), *y[inside], self.at(b)])

    def at(self, t: float) -> float:
        if not self.x[0] - 1e-9 <= t <= self.x[-1] + 1e-9 * max(1, abs(self.x[-1])):
            raise CommandError(f"the run goes from {self.x[0]:.4g} to {self.x[-1]:.4g}, so there is nothing at {t:.4g}")
        return float(np.interp(t, self.x, self.y))

    def _most(self, sign, a, b) -> tuple[float, float]:
        x, y = self._part(a, b)
        if np.isnan(y).all():
            raise CommandError(f"there is no {self.name} then")
        i = int(np.nanargmax(sign * y))
        return float(y[i]), float(x[i])

    def lowest(self, a=None, b=None) -> tuple[float, float]:
        return self._most(-1, a, b)

    def highest(self, a=None, b=None) -> tuple[float, float]:
        return self._most(1, a, b)

    def average(self, a=None, b=None) -> float:
        x, y = self._part(a, b)
        good = ~np.isnan(y)
        x, y = x[good], y[good]
        return float(np.trapezoid(y, x) / (x[-1] - x[0])) if len(x) > 1 and x[-1] > x[0] else float(y[0]) if len(y) else math.nan

    def crossings(self, level: float, a=None, b=None) -> list[tuple[float, bool]]:
        """When it passes a level, and whether it was going up."""
        x, y = self._part(a, b)
        over, out = y >= level, []
        for i in np.flatnonzero(over[1:] != over[:-1]):
            if not np.isnan(y[i:i + 2]).any():
                out.append((float(x[i] + (level - y[i]) / (y[i + 1] - y[i]) * (x[i + 1] - x[i])), bool(over[i + 1])))
        return out

    def first(self, level: float) -> float | None:
        got = self.crossings(level)
        return self.x[0] if self.y[0] == level else got[0][0] if got else None

    def curve(self, a=None, b=None):
        return self._part(a, b)


class Gap(Line):
    """The space between two things. Each moment takes a while to work out, so only those that can matter are.

    From one moment to another a gap can't change by more than the point of b that moves most as a sees it. That shows which
    moments can't hold the smallest or largest gap, or be where it passes a level."""

    def __init__(self, name: str, at, pairs):
        self.name, self.unit, self.x = name, "mm", np.asarray(at, float)
        self.pairs, self.known, self.same = pairs, {}, {}

    def _value(self, i: int) -> float:
        if i not in self.known:
            placed = b"".join(p.T[i].round(6).tobytes() for p in self.pairs)       # what has come to rest is measured once
            if placed not in self.same:
                self.same[placed] = min(p.gap(i) for p in self.pairs)
            self.known[i] = self.same[placed]
        return self.known[i]

    def _moved(self, i: int) -> np.ndarray:
        return np.max([p.moved(i) for p in self.pairs], 0)

    def at(self, t):
        if not self.x[0] - 1e-9 <= t <= self.x[-1] + 1e-9:
            raise CommandError(f"the run goes from {self.x[0]:.4g} to {self.x[-1]:.4g} s, so there is nothing at {t:.4g} s")
        j = int(np.clip(np.searchsorted(self.x, t), 1, len(self.x) - 1)) if len(self.x) > 1 else 0
        near = [i for i in (j - 1, j) if i >= 0 and abs(self.x[i] - t) < 1e-6]
        return self._value(near[0]) if near else float(np.interp(t, self.x[[j - 1, j]], [self._value(j - 1), self._value(j)]))

    def _within(self, a, b) -> np.ndarray:
        i = np.flatnonzero((self.x >= (self.x[0] if a is None else a) - 1e-9) & (self.x <= (self.x[-1] if b is None else b) + 1e-9))
        if not len(i):
            raise CommandError(f"the run goes from {self.x[0]:.4g} to {self.x[-1]:.4g} s")
        return i

    def _most(self, sign, a, b):
        rows = self._within(a, b)
        reach = np.full(len(self.x), np.inf)        # the most that sign * gap can be at each moment
        first = rows[np.linspace(0, len(rows) - 1, min(9, len(rows))).astype(int)].tolist()
        best, where = max(((sign * v, -i) for i, v in self.known.items() if rows[0] <= i <= rows[-1] and v == v), default=(-math.inf, 0))
        while True:
            left = rows[[i not in self.known and (reach[i] > best + 1e-3 or i < -where and reach[i] >= best) for i in rows]]
            if not len(left):
                break
            i = next((i for i in first if i in left), int(left[np.argmax(reach[left])]))
            v = sign * self._value(i)
            if v == v:
                reach = np.minimum(reach, v + self._moved(i))
                best, where = max((best, where), (v, -i))      # the first moment of several alike
        if best == -math.inf:
            raise CommandError(f"there is no {self.name} then")
        return float(sign * best), float(self.x[-where])

    def average(self, a=None, b=None):
        return Line(self.name, "mm", *self.curve(a, b)).average()

    def curve(self, a=None, b=None):
        rows = self._within(a, b)
        return self.x[rows], np.array([self._value(int(i)) for i in rows])

    def crossings(self, level, a=None, b=None):
        rows, out = self._within(a, b), []
        i, last, v = int(rows[0]), int(rows[-1]), self._value(int(rows[0]))
        while i < last:
            if v != v:
                i, v = i + 1, self._value(i + 1)
                continue
            can = np.flatnonzero(self._moved(i)[i + 1:last + 1] >= abs(v - level))
            if not len(can):
                break
            j = i + 1 + int(can[0])
            before, now = (self._value(j - 1), self._value(j)) if j - 1 > i else (v, self._value(j))
            if now == now and before == before and (now >= level) != (before >= level):
                out.append((float(np.interp(0, *zip(*sorted([(before - level, self.x[j - 1]), (now - level, self.x[j])])))), now >= level))
            i, v = j, now
        return out

    def first(self, level):
        got = self.crossings(level)
        return got[0][0] if got else None


class _Pair:
    """Two rigid parts, and how b moves as a sees it."""

    def __init__(self, a, b, A: np.ndarray, B: np.ndarray):
        from .mech.motion import solid_of
        self.a, self.b = a.built.solid, b.built.solid
        self.T = np.linalg.inv(A) @ B
        s = solid_of(b)
        self.far = float(np.linalg.norm((s.points - s.centre) * 1000, axis=1).max())
        self.mid = np.einsum("nij,j->ni", self.T[:, :3, :3], s.centre * 1000) + self.T[:, :3, 3]

    def gap(self, i: int) -> float:
        from build123d import Location, Plane, Vector
        M = self.T[i]
        if np.isnan(M).any():
            return math.nan
        return float(self.a.distance_to(Location(Plane(origin=Vector(*M[:3, 3]), x_dir=Vector(*M[:3, 0]), z_dir=Vector(*M[:3, 2]))) * self.b))

    def moved(self, i: int) -> np.ndarray:
        turned = np.linalg.norm(self.T[:, :3, :3] - self.T[i, :3, :3], ord=2, axis=(1, 2))
        return np.nan_to_num(np.linalg.norm(self.mid - self.mid[i], axis=1) + turned * self.far, nan=np.inf) + 1e-6


def told_line(lines, ref: str, word: str, seconds: float, where: str) -> Line:
    """A number that a program prints after a word, as in "speed: 12.5", from each time it did to the next. lines: [when, text]."""
    if not lines:
        raise CommandError(f"{ref} printed nothing {where}")
    rows = [(t, float(m[1])) for t, text in lines if (m := re.search(rf"(?<![\w.]){re.escape(word)}\s*[:=]?\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text))]
    if not rows:
        raise CommandError(f"{ref} never printed a number after {word!r}; it printed lines such as {lines[-1][1]!r}")
    x, y = np.array(rows).T
    return Line(f"told({ref}, {word})", "", np.append(np.repeat(x, 2)[1:], seconds), np.repeat(y, 2))


class Reader:
    """Reads any quantity out of a kept run, also those that nobody asked to see when it was simulated."""

    def __init__(self, root, n: int = 0):
        self.root, self.facts = Path(root), pick(root, n)
        self.kind, self.lines = self.facts["kind"], {}

    @functools.cached_property
    def more(self) -> dict:
        try:
            return json.loads(gzip.decompress((_folder(self.root) / f"{self.facts['run']:05d}.more.gz").read_bytes()))
        except (OSError, ValueError, EOFError):
            raise CommandError(f"what run {self.facts['run']} kept can't be read; simulate it again") from None

    @functools.cached_property
    def model(self):
        from .doc import Design
        from .mech.model import Model
        return Model.of(Design.from_data(self.more["data"]))

    @functools.cached_property
    def ckt(self):
        from .elec.circuit import Circuit
        from .mech import under
        return Circuit(under.put(self.more["data"], (self.facts.get("ask") or {}).get("under")))

    def hits(self, a: str | None = None, b: str | None = None) -> tuple[float, float, str]:
        """The hardest hit between two things in a movement, in m/s, when it was and what hit what. One thing: whatever hits it. None: whatever hits the room, but not its floor or what the design stands on."""
        if self.kind != "motion" or "hits" not in self.more:
            raise CommandError("that simulation didn't keep what hits what; simulate the movement again")
        room = self.more["data"].get("room") if self.more["data"].get("surroundings", {}).get("floor", True) else None
        around = ["the wall", "the ceiling", "something in the room", *room["things"]] if room else []
        for x in (a, b):
            if x is not None and x not in ("the floor", *around, *self.more["data"]["assembly"]["components"]):
                raise CommandError(f"there is no {x} to hit; there is the floor, {', '.join([*around, *self.more['data']['assembly']['components']][:20])}")
        if a is None:
            if not room:
                raise CommandError("there is no scanned room here, so say what isn't to be hit, such as hits('base')")
            mine, on = self.more["data"]["assembly"]["components"], room.get("on")
            rows = [r for r in self.more["hits"] if any(x in mine and y in around and y != on for x, y in ((r[0], r[1]), (r[1], r[0])))]
        else:
            rows = [r for r in self.more["hits"] if a in r[:2] and (b is None or b in r[:2] and (a != b or r[0] == r[1]))]
        if not rows:
            return 0.0, 0.0, ""
        x, y, _, speed, when = max(rows, key=lambda r: r[3])
        return speed, when, f"{y} hits {x}" if x in ("the floor", *around) else f"{x} hits {y}"

    def line(self, text: str) -> Line:
        key = re.sub(r"\s+", "", str(text))
        if key not in self.lines:
            self.lines[key] = self._line(str(text).strip(), key)
        return self.lines[key]

    def _line(self, text: str, key: str) -> Line:
        for tr in self.facts["traces"] or []:
            if re.sub(r"\s+", "", tr["name"]) == key:
                metres = tr["unit"] == "m"
                return Line(tr["name"], "mm" if metres else tr["unit"], tr["x"], np.array(tr["y"]) * (1000 if metres else 1))
        if self.kind == "motion":
            return self._moving(text)
        if self.kind == "time":
            return self._signal(text)
        raise CommandError(f"run {self.facts['run']} is {called(self.facts)} and holds only {', '.join(tr['name'] for tr in self.facts['traces'] or []) or 'a table'}")

    # how it moves

    def _moving(self, text: str) -> Line:
        at, joints = self.more["at"], self.more.get("joints") or {}
        if text in joints:
            unit, y = joints[text]
            return Line(text, unit, at, y)
        m = re.fullmatch(r"(\w+)\s*\((.*)\)", text)
        what, inside = (m[1], [s.strip().strip("'\"") for s in m[2].split(",")]) if m else ("", [])
        if what in ("gap", "distance") and len(inside) == 2:
            a, b = (self._parts(s) for s in inside)
            if what == "distance":
                p, q = (self._middle(x[0]) for x in (a, b))
                return Line(text, "mm", at, np.linalg.norm(p - q, axis=1))
            pairs = [(x, y) for x in a for y in b if x != y]
            if not pairs or len(pairs) > 40:
                raise CommandError(f"{text} means {len(pairs)} pairs of parts; name two parts")
            return Gap(text, at, [_Pair(self.model.components[x], self.model.components[y], self._pose(x), self._pose(y)) for x, y in pairs])
        if what not in MOVES or len(inside) != 1:
            if self.more.get("signals"):
                return self._signal(text)
            raise CommandError(f"{text!r} can't be read; use a joint that moves, gap(a, b), distance(a, b) or {', '.join(f'{k}(part)' for k in MOVES)}")
        c = self._parts(inside[0])[0]
        T, t = self._pose(c), np.asarray(at, float)
        R = T[:, :3, :3]
        if what in "xyz":
            y = self._middle(c)[:, "xyz".index(what)]
        elif what == "went":
            y = np.linalg.norm(self._middle(c) - self._middle(c)[0], axis=1)
        elif what == "tilt":
            y = np.degrees(np.arccos(np.clip((R @ R[0].T)[:, 2, 2], -1, 1)))
        elif what == "heading":
            flat = np.hypot(R[:, 0, 0], R[:, 1, 0]) > 1e-3
            y = np.full(len(t), np.nan)
            y[flat] = np.degrees(np.unwrap(np.arctan2(R[flat, 1, 0], R[flat, 0, 0])))
        elif len(t) < 2:
            y = np.zeros(len(t))
        elif what == "speed":
            y = np.linalg.norm(np.gradient(self._middle(c) / 1000, t, axis=0), axis=1)
        else:
            step = np.einsum("nji,njk->nik", R[:-1], R[1:])
            each = np.arccos(np.clip((np.trace(step, axis1=1, axis2=2) - 1) / 2, -1, 1)) / np.diff(t)
            y = np.interp(t, (t[1:] + t[:-1]) / 2, each)
        return Line(text, MOVES[what], t, y)

    def _parts(self, name: str) -> list[str]:
        import fnmatch
        have = self.model.components
        found = [name] if name in have else [c for c in have if fnmatch.fnmatchcase(c, name)]
        if not found:
            near = difflib.get_close_matches(name, have, 4, .5)
            raise CommandError(f"there is no part {name!r} in run {self.facts['run']}" + (f"; did you mean {', '.join(near)}?" if near else ""))
        return found

    def _pose(self, c: str) -> np.ndarray:
        """Where a part is at each moment, as 4 by 4 matrices in mm. Not a number after it has broken."""
        from .mech.model import _mat
        from .mech.motion import _turn
        frames, n = self.more["frames"].get(c), len(self.more["at"])
        out = np.zeros((n, 4, 4))
        out[:, 3, 3] = 1
        if frames is None:
            out[:, :3] = _mat(self.model.components[c].loc)
            return out
        rows = np.array([f or [math.nan] * 7 for f in frames], float)
        out[:, :3, :3], out[:, :3, 3] = _turn(rows[:, 3:]), rows[:, :3]
        return out

    def _middle(self, c: str) -> np.ndarray:
        from .mech.motion import solid_of
        T = self._pose(c)
        return T[:, :3, :3] @ (solid_of(self.model.components[c]).centre * 1000) + T[:, :3, 3]

    # the circuit

    def _signal(self, text: str) -> Line:
        if m := re.fullmatch(r"told\s*\(\s*(\w+)\s*,(.+)\)", text):
            return told_line((self.more.get("told") or {}).get(m[1]), m[1], m[2].strip().strip("'\""), self.facts["seconds"], f"in run {self.facts['run']}")
        if m := re.fullmatch(r"charge\s*\(\s*(\w+)\s*\)", text, re.I):
            kept = (self.more.get("signals") or {}).get("charge", {})
            if m[1] not in kept:
                raise CommandError(f"{m[1]} isn't a battery that ran down in run {self.facts['run']}" + (f"; {', '.join(kept)} can be read" if kept else ""))
            return Line(text, "%", *kept[m[1]])
        m = re.fullmatch(r"([VIP])\s*\((.+)\)", text, re.I)
        what, inside = (m[1].upper(), [s.strip().strip("'\"") for s in m[2].split(",")]) if m else ("V", [text])
        dev = self.ckt.devices.get(inside[0])
        amps = (self.more.get("signals") or {}).get("amps", {})
        if what == "I":
            pin = inside[0] if "." in inside[0] else f"{inside[0]}.{dev.pins[0].name}" if dev else ""
            if pin not in amps:
                raise CommandError(f"there is no current to read at {inside[0]!r}; name a part or a pin that conducts, such as I(R1)")
            return Line(text, "A", *amps[pin])
        if what == "P":
            pins = [q for q in (f"{inside[0]}.{p.name}" for p in dev.pins) if q in amps] if dev else []
            if not pins:
                raise CommandError(f"there is no power to read at {inside[0]!r}; name a part that conducts, such as P(R1)")
            rows = [(self._volts(q), Line(q, "A", *amps[q])) for q in pins]
            x = np.unique(np.concatenate([r.x for pair in rows for r in pair]))
            return Line(text, "W", x, sum(np.interp(x, v.x, v.y) * np.interp(x, i.x, i.y) for v, i in rows))
        if len(inside) == 1 and dev:
            if len(dev.pins) != 2:
                raise CommandError(f"{inside[0]} has {len(dev.pins)} pins; name one, such as {inside[0]}.{dev.pins[0].name}")
            inside = [f"{inside[0]}.{p.name}" for p in dev.pins]
        ends = [self._volts(s) for s in inside[:2]]
        if len(ends) == 1:
            return Line(text, "V", ends[0].x, ends[0].y)
        x = np.unique(np.concatenate([e.x for e in ends]))
        return Line(text, "V", x, np.interp(x, ends[0].x, ends[0].y) - np.interp(x, ends[1].x, ends[1].y))

    def _volts(self, name: str) -> Line:
        nets = (self.more.get("signals") or {}).get("nets", {})
        net = self.ckt.net_of.get(name, name)
        if net not in nets:
            near = difflib.get_close_matches(name, [*nets, *self.ckt.net_of], 4, .5)
            raise CommandError(f"there is no net or pin {name!r} in run {self.facts['run']}" + (f"; did you mean {', '.join(near)}?" if near else ""))
        return Line(name, "V", *nets[net])


def unit_of(r: dict) -> str:
    return "s" if r["kind"] in ("time", "motion") else "Hz" if r["kind"] == "frequency" else (r.get("x") or {}).get("unit", "")


def tell(read: Reader, what: str, at=(), span=(), level: float | None = None) -> str:
    """One quantity in words."""
    q, along = read.line(what), unit_of(read.facts)
    a, b = span or (None, None)
    say_x = lambda v: say(v, along)
    x0, x1 = (q.x[0] if a is None else max(a, q.x[0])), (q.x[-1] if b is None else min(b, q.x[-1]))
    (lo, lo_at), (hi, hi_at) = q.lowest(a, b), q.highest(a, b)
    out = [f"{q.name}: {say(q.at(x0), q.unit)} at {say_x(x0)}, {say(q.at(x1), q.unit)} at {say_x(x1)}", f"lowest {say(lo, q.unit)} at {say_x(lo_at)}", f"highest {say(hi, q.unit)} at {say_x(hi_at)}", f"average {say(q.average(a, b), q.unit)}"]
    out += [f"at {say_x(t)} it is {say(q.at(t), q.unit)}" for t in at]
    if level is not None:
        got = q.crossings(level, a, b)
        said = ", ".join(f"{'up' if up else 'down'} at {say_x(t)}" for t, up in got[:12])
        out.append(f"passes {say(level, q.unit)} {said}" + (f" and {len(got) - 12} more times" if len(got) > 12 else "") if got else f"never passes {say(level, q.unit)}")
    return "; ".join(out)


def graph(reads: list[Reader], what: list[str], span=()) -> dict:
    """The quantities as a result that draw.scope draws, one strip for each. Only the part in span."""
    traces, a, b = [], *(span or (None, None))
    if len(what) * len(reads) > 8:
        raise CommandError("show at most 8 lines at once")
    for w in what:
        for r in reads:
            q = r.line(w)
            x, y = q.curve(a, b)
            good = ~np.isnan(y)
            x, y, unit = x[good], y[good] / (1000 if q.unit == "mm" else 1), "m" if q.unit == "mm" else q.unit
            if len(x):
                traces.append({"name": f"run {r.facts['run']}: {q.name}" if len(reads) > 1 else q.name, "unit": unit, "x": x.tolist(), "y": y.tolist(), "min": float(y.min()), "max": float(y.max()), "mean": Line("", "", x, y).average()})
    low = min((tr["x"][0] for tr in traces), default=0.0)
    high = max((tr["x"][-1] for tr in traces), default=1.0)
    log = reads[0].kind == "frequency"
    title = "run " + " and ".join(str(r.facts["run"]) for r in reads)
    return {"kind": "read", "title": title, "x": {"log": log, "low": low, "high": high if high > low else low + 1e-9, "unit": unit_of(reads[0].facts)}, "traces": traces, "over": [], "notes": [], "table": None}


@functools.lru_cache(4)
def _reader(root: str, n: int, stamp: float) -> Reader:
    return Reader(root, n)


def reader(root, n: int = 0) -> Reader:
    """A run to read from, kept in memory with what was already worked out."""
    r = pick(root, n)
    return _reader(str(root), r["run"], r["time"])


def changes(a, b, path="") -> list[str]:
    """What differs from one design to another, in short."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [s for k in dict.fromkeys([*a, *b]) if k not in ("rev", "groups") and a.get(k) != b.get(k) for s in changes(a.get(k), b.get(k), f"{path} {k}".strip())]
    short = lambda v: "nothing" if v is None else (t := json.dumps(v, ensure_ascii=False))[:60] + ("…" if len(t) > 60 else "")
    return [f"{path}: {short(a)} became {short(b)}"]
