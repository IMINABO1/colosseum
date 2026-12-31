"""Real drives: a robot drives by itself while a second board on it measures, the raw readings are kept, and the goals that judge a simulation judge the drive.

What the robot's own program says never decides anything. What wasn't measured is never called passed, and a drive that the model was corrected with never counts as a check of it.
"""
from __future__ import annotations

import collections
import datetime
import functools
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import goals, measured, runs, spans
from .doc import CommandError, Design, command, get, locked, real
from .elec import gauge, plugged, programs
from .elec.circuit import Circuit
from .elec.live import SERIAL
from .expr import ExprError
from .mech import motion, moves, under, wired
from .rules import ERROR, Accepted, Finding, digest
from .runs import Line, say

NEEDED = 5              # drives that must all pass before a revision counts as proven
REST = .6               # s that it is watched before it is told to go
AFTER = .5              # s without a movement that count as standing still
LONGER = 3.0            # s that a drive may take beyond what was simulated
QUIET = .1              # s without a word from the gauge that count as a gap
SIZE = .03              # how much a wheel's turns can mislead: its size under load, and slip
SHUNT = .02             # how far a resistor of the kind that measures current can be off
TAPE = 5.0              # mm that a tape measure is off by, when nobody says
GRID = .005
SPENT = .05             # how far a battery's voltage may be from the one it was simulated with
GUESS = .2              # how far the gauge alone can be off when it reads that voltage
TRIES = 1000            # pieces that what was read is cut into, to find out whether a goal holds for all of it
SAID = {"passed": "passed", "failed": "FAILED", "close": "too close to tell", "unmeasured": "not measured"}
UNUSED = "The drive can't be judged: "


# ---- how it is set up

def of(data: dict) -> dict | None:
    return data["rules"].get("drive")


@command
def set_drive(d: Design, robot: str, gauge: str, go: str, base: str, stop: str = "s", front: list = [1, 0, 0], wheel_mm: float = 0, track_mm: float = 0):
    """Set up real drives, where a second Arduino Uno on the robot measures what it does. Writes the program of that second board from its wiring; do this again whenever the wiring changes.
    robot: the board that drives, such as A1. gauge: the one that only measures, such as A2. go: the pin that is high while the motors run, such as A1.D9; the gauge must be wired to it.
    Wire to the gauge's digital pins also the A of each wheel's ENCODER, which wire_joint ties to that wheel. Its analog pins read up to 1.1 V: the top of a small resistor between the motors and ground for their current, and the middle of two resistors for the battery's voltage.
    base: the component whose way is followed. front: which way it drives, along the base's own axes. stop: what the robot's program is sent to make it stop.
    wheel_mm and track_mm: the wheels' diameter and the distance between their middles as measured on the real robot; 0 takes them from the model."""
    from .elec import gauge as gauges
    if robot == gauge:
        raise CommandError("the gauge has to be a board of its own, or a mistake in the robot's program could hide itself")
    ckt = Circuit(d.data)
    get(programs.of(d.data), robot, "program for")
    get(d.data["assembly"]["components"], base, "component")
    if go not in ckt.net_of or not go.startswith(f"{robot}."):
        raise CommandError(f"go is a pin of {robot}, such as {robot}.D9, not {go!r}")
    if not stop:
        raise CommandError("give stop, what the robot's program is sent to make it stop, because a drive that goes wrong has to be stopped from here")
    w = gauges.wiring(ckt, gauge)
    if ckt.net_of[go] not in w.watches.values():
        raise CommandError(f"wire {go} to a digital pin of {gauge}, so that it sees when the motors are switched on")
    files = gauges.program(ckt, gauge)
    needs = (of(d.data) or {}).get("needs")
    d.data["rules"]["drive"] = {"robot": robot, "gauge": gauge, "go": go, "base": base, "stop": stop, "front": [real(v, "front") for v in front], "wheel_mm": real(wheel_mm, "wheel_mm", least=0), "track_mm": real(track_mm, "track_mm", least=0), **({"needs": needs} if needs else {})}
    programs.set_code(d, gauge, files)
    missing = [] if len(w.turns) == 2 else ["both wheels' sensors, so how far it went can only be measured by hand"]
    told = gauges.meanings(ckt, w)
    missing += [] if any(q.startswith("I(") for q, _ in told.values()) else ["a current"]
    return f"{gauge} measures {', '.join([*(f'the turns of {j}' for j in w.turns), *(q for q, _ in told.values())]) or 'only what is high or low'}" + (f". Not measured: {'; '.join(missing)}" if missing else "")


@command
def require_drives(d: Design, movement: str, times: int = NEEDED):
    """Say how many real drives of a movement must all pass before the design counts as proven on the real robot. Every movement with goals needs five unless you say otherwise.
    A movement under other circumstances (under in atlas_motion: another floor, a weak battery, a load, a sensor's wire off) can need fewer, but one as the design is needs at least five. 0: this movement isn't driven for real."""
    s, times = of(d.data), int(real(times, "times", least=0, most=100))
    if s is None:
        raise CommandError("real drives aren't set up yet; do that with set_drive")
    judged = _judged(d.data)
    if movement not in judged:
        raise CommandError(f"no goal is about a movement {movement!r}" + (f"; there is {', '.join(judged)}" if judged else ". Simulate it, keep it under a name and add goals to it first"))
    saved = moves.load(d.root).get(movement) if d.root else None
    if 0 < times < NEEDED and not (saved and saved["ask"].get("under")):
        raise CommandError(f"{movement} is driven as the design is, and that takes at least {NEEDED} drives. Only one under other circumstances can need fewer")
    needs = {**{k: v for k, v in s.get("needs", {}).items() if k in judged}, movement: times}
    if not any(needs.get(m, NEEDED) for m in judged):
        raise CommandError("then no real drive would be needed at all. Use remove_drive for that")
    s["needs"] = needs
    return f"{movement}: " + (f"{times} real drive{'s' * (times != 1)} must pass" if times else "not driven for real")


@command
def remove_drive(d: Design):
    """Forget how real drives are set up. The program of the gauge stays."""
    if of(d.data) is None:
        raise CommandError("real drives aren't set up")
    del d.data["rules"]["drive"]


def _judged(data: dict) -> list[str]:
    """The movements that have goals."""
    return list(dict.fromkeys(g["movement"] for g in goals.of(data).values() if g.get("movement")))


def renamed(data: dict, ref: str, to: str):
    if s := of(data):
        s.update({k: to for k in ("robot", "gauge") if s[k] == ref})
        if s["go"].startswith(f"{ref}."):
            s["go"] = to + s["go"][len(ref):]


@dataclass
class Shape:
    """What turns of the wheels mean for the base, in mm."""
    left: str
    right: str
    ways: dict[str, int]        # which way each joint turns as it drives forward
    wheel: float
    track: float
    middle: tuple[float, float]     # from midway between the wheels to the middle of the base, forward and to the left
    skew: float = 0.0               # from the base's own x to its front, in radians


def shape(design, s: dict, joints) -> Shape:
    from .mech.model import Model
    from .mech.motion import solid_of
    m = Model.of(design)
    base = m.components[s["base"]]
    turn = np.array([[*v] for v in (base.loc.x_axis.direction, base.loc.y_axis.direction, base.loc.z_axis.direction)]).T
    up = np.array([0, 0, 1.0])
    front = turn @ np.array(s["front"], float)
    front = front - up * front[2]
    if np.linalg.norm(front) < 1e-6:
        raise CommandError("front has to point along the floor")
    front /= np.linalg.norm(front)
    side = np.cross(up, front)
    at, ways, wheels = {}, {}, {}
    for j in joints:
        jd = design.data["assembly"]["joints"][j]
        (a, ca), (b, _) = (jd[k].split(".", 1) for k in "ab")
        axis = m.components[a].world(ca)
        z = np.array([*axis.z_axis.direction])
        at[j], ways[j] = np.array([*axis.position]), 1 if np.dot(np.cross(z, up), front) > 0 else -1
        wheels[j] = s["wheel_mm"] or max(m.size(b))
    left, right = sorted(at, key=lambda j: -np.dot(at[j], side))
    mid = (at[left] + at[right]) / 2
    # The track is between the middles of the wheels, not the ends of their axles.
    centre = {j: np.array(m.components[design.data["assembly"]["joints"][j]["b"].split(".", 1)[0]].centre) for j in joints}
    middle = np.array([*(base.loc * _location(solid_of(base).centre * 1000)).position]) - mid
    return Shape(left, right, ways, float(np.mean(list(wheels.values()))), s["track_mm"] or float(np.dot(centre[left] - centre[right], side)), (float(np.dot(middle, front)), float(np.dot(middle, side))),
                 math.atan2(front[1], front[0]) - math.atan2(turn[1, 0], turn[0, 0]))


def _location(p):
    from build123d import Location, Vector
    return Location(Vector(*map(float, p)))


# ---- the kept drives

def _folder(root) -> Path:
    return Path(root) / ".atlas" / "drives"


def numbers(root) -> list[int]:
    return sorted(int(f.stem) for f in _folder(root).glob("[0-9]*.json") if f.stem.isdigit())


def _file(root, n: int, end: str = "json") -> Path:
    return _folder(root) / f"{n:04d}.{end}"


def load(root, n: int = 0) -> dict:
    have = numbers(root)
    if not have:
        raise CommandError("the real robot hasn't driven yet")
    n = n or have[-1]
    if n not in have:
        raise CommandError(f"there is no drive {n}; there is {', '.join(map(str, have))}")
    return json.loads(_file(root, n).read_text(encoding="utf-8"))


def _save(root, r: dict):
    runs._write(_file(root, r["n"]), json.dumps(r, ensure_ascii=False).encode())


def keep(root, r: dict, raw: list[str], data: dict) -> int:
    """Keep a drive with what it was measured with. Nothing of it is ever thrown away by itself."""
    _folder(root).mkdir(parents=True, exist_ok=True)
    body = "\n".join(raw).encode()
    with locked(_folder(root) / "lock"):
        r["n"] = max(numbers(root), default=0) + 1
        runs._write(_file(root, r["n"], "txt"), body)
        runs._write(_file(root, r["n"], "design"), json.dumps(data).encode())
        _save(root, {**r, "raw": hashlib.sha256(body).hexdigest()})
    return r["n"]


def by_hand(root, n: int, went=None, aside=None, error=None, touched: bool | None = None, battery=None, battery_error=None, note: str = "") -> dict:
    """Add what was measured by hand after a drive: lengths in mm, aside to the left, and the battery in V while the motors rest."""
    with locked(_folder(root) / "lock"):
        r = load(root, n)
        h = dict(r["hand"])
        for key, value, least in (("went", went, 0), ("aside", aside, None), ("error", error, 0), ("battery", battery, 0), ("battery_error", battery_error, 0)):
            if value is not None:
                h[key] = real(value, key) if least is None else real(value, key, least=least)
        if "went" not in h and ("aside" in h or "error" in h):
            raise CommandError("give also how far it went, in a straight line from start to end")
        if "went" in h and abs(h.get("aside", 0)) > h["went"]:
            raise CommandError("it can't be further to the side than it went")
        if touched is not None:
            h["touched"] = bool(touched)
        r["hand"] = h
        r.setdefault("hands", []).append({"when": time.time(), **h})     # so that a value that was changed later can be seen
        if note:
            r["note"] = note
        _save(root, r)
    return r


# ---- what a drive shows

@dataclass
class Known:
    """A quantity over a drive, and how far it can be off either way at each moment."""
    line: Line
    under: np.ndarray
    over: np.ndarray

    def three(self) -> tuple[Line, Line, Line]:
        q = self.line
        return tuple(Line(q.name, q.unit, q.x, q.y + d) for d in (-self.under, 0, self.over))


@dataclass
class Reading:
    """Everything that a drive tells, in the same words as a simulation."""
    lines: dict[str, Known] = field(default_factory=dict)
    ends: dict[str, tuple[float, float, str]] = field(default_factory=dict)      # measured by hand where it stood: value, error, unit
    touched: bool | None = None
    told: dict[str, list] = field(default_factory=dict)
    ckt: Circuit | None = None
    seconds: float = 0.0
    wrong: str = ""                 # why the drive can't be judged at all
    notes: list[str] = field(default_factory=list)
    why: dict[str, str] = field(default_factory=dict)       # why a kind of quantity is missing
    began: float = 0.0              # when the motors came on, and went off, by the simulation's clock
    ended: float = math.nan

    def known(self, q: str) -> Known:
        key = re.sub(r"\s+", "", q)
        if key in self.lines:
            return self.lines[key]
        if m := re.fullmatch(r"told\((\w+),(.+)\)", key):
            line = runs.told_line(self.told.get(m[1]), m[1], re.fullmatch(r"\s*told\s*\(\s*\w+\s*,(.+)\)\s*", q)[1].strip().strip("'\""), self.seconds, "in this drive")
            return Known(line, np.zeros(len(line.x)), np.zeros(len(line.x)))
        if (m := re.fullmatch(r"(?:V\()?([\w.+\-]+)\)?", key)) and self.ckt:
            name, dev = m[1], self.ckt.devices.get(m[1])
            if dev and len(dev.pins) == 2:
                ends = [self.ckt.net_of[f"{name}.{p.name}"] for p in dev.pins]
                if ends[1] == self.why.get("ground"):
                    name = f"{name}.{dev.pins[0].name}"
            if (got := self.lines.get(f"V({self.ckt.net_of.get(name, name)})")):
                return got
        what = key.partition("(")[0]
        raise CommandError(self.why.get(what) or f"nothing measured {q} in this drive")


@functools.lru_cache(256)
def _reading(root: str, n: int, stamp: int) -> Reading:
    r = load(root, n)
    raw = _file(root, n, "txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != r["raw"]:
        return Reading(wrong="its raw readings were changed after it")
    return work_out(Design.from_data(json.loads(_file(root, n, "design").read_text(encoding="utf-8"))), r, raw.decode().split("\n"))


def reading(root, n: int = 0) -> Reading:
    n = n or load(root)["n"]
    return _reading(str(root), n, _file(root, n).stat().st_mtime_ns)


def work_out(design, r: dict, raw: list[str]) -> Reading:
    """What the raw readings of a gauge mean."""
    s, ckt = r["setup"], Circuit(under.put(design.data, r.get("under")))
    w = gauge.wiring(ckt, s["gauge"])
    seen, out = gauge.read(raw, len(w.volts)), Reading(ckt=ckt, touched=r["hand"].get("touched"))
    out.why["ground"] = w.ground
    if r["state"] != "done":
        out.wrong = (r.get("fault") or r["said"]).rstrip(".")
        out.wrong = out.wrong[:1].lower() + out.wrong[1:]
        return out
    if seen.mark != gauge.mark_of(programs.of(design.data)[s["gauge"]]):
        out.wrong = "the gauge didn't run the program that fits its wiring"
        return out
    if seen.lost or seen.bad:
        out.wrong = f"{seen.lost + seen.bad} readings of the gauge were lost on the way"
        return out
    go_pin = next(p for p, n in w.watches.items() if n == ckt.net_of[s["go"]])
    at, on = seen.edges(go_pin)
    if not len(at) or not on[0]:
        out.wrong = f"{s['go']} never went high" if not len(at) else f"{s['go']} was high before it was told to go"
        return out
    clock = lambda t: t - at[0] + r["began"]        # the simulation's clock, on which the motors come on at the same moment
    out.began, out.ended = r["began"], float(clock(at[1])) if len(at) > 1 else math.nan
    last = max([*seen.at[-1:], *seen.t[-1:]])
    out.seconds = max(r["seconds"], float(clock(last)))
    if len(w.volts):
        beat = np.concatenate([seen.t, [last]])
        if np.diff(beat).max() > QUIET:
            out.wrong = f"the gauge was silent for {say(float(np.diff(beat).max()), 's')}"
            return out
    if len(at) > 1 and not on[1::2].any() and len(at) > 2:
        out.notes.append(f"The motors were switched on {int(on.sum())} times.")
    x = np.arange(0, out.seconds + GRID / 2, GRID)
    for pin, net in w.watches.items():
        _level(out, seen, pin, net, x, clock)
    _volts(out, seen, gauge.meanings(ckt, w), r["hand"], x, clock)
    _ways(out, design, seen, w, s, r, x, clock)
    zero = r.get("robot_zero")
    if zero is not None:
        out.told = {s["robot"]: [[t - zero + r["began"], text] for t, text in r["told"]]}
    return out


def _level(out, seen, pin, net, x, clock):
    at, on = clock(seen.at), seen.level(pin)
    t = np.concatenate([[min(x[0], at[0])], np.repeat(at[1:], 2), [max(x[-1], at[-1])]])
    y = 5.0 * np.repeat(on, 2)
    # A digital pin tells only on which side of the chip's threshold a voltage is.
    out.lines[f"V({net})"] = Known(Line(f"V({net})", "V", t, y), np.where(y > 0, 2.0, 0.0), np.where(y > 0, .5, 1.5))


def _volts(out, seen, meant, hand, x, clock):
    if not len(seen.t):
        return
    t, scale, off = clock(seen.t) - gauge.EVERY / 2, 1.0, gauge.LOOSE     # each stands for the time since the one before
    volts = lambda i, y: y[:, i] * gauge.REF / gauge.STEPS
    supply = next((i for i, (q, by) in enumerate(meant.values()) if q.startswith("V(") and by > 1), None)
    if supply is not None and hand.get("battery"):
        rest = t < out.began - .02
        if rest.sum() > 5:
            read = float(np.mean(volts(supply, seen.mean)[rest])) * list(meant.values())[supply][1]
            scale = hand["battery"] / read if read > .1 else 1.0
            off = .01 + hand.get("battery_error", .05) / hand["battery"]
            if abs(scale - 1) > .2:
                out.notes.append(f"The battery is {say(hand['battery'], 'V')} by hand and {say(read, 'V')} by the gauge, which is more than its reference can be off. Check the two resistors. The voltages and currents aren't used.")
                out.why |= {"V": "the gauge and the voltage measured by hand don't agree", "I": "the gauge and the voltage measured by hand don't agree"}
                return
    for i, (q, by) in enumerate(meant.values()):
        mean, *ends = (volts(i, y) * by * scale for y in (seen.mean, seen.least, seen.most))
        least, most = np.minimum(*ends), np.maximum(*ends)
        # A step that falls between two readings shows in neither, so between them it can have been what either of them saw.
        least, most = (f.reduce([y, np.append(y[:1], y[:-1]), np.append(y[1:], y[-1:])]) for f, y in ((np.minimum, least), (np.maximum, most)))
        full = seen.most[:, i] >= gauge.STEPS
        if full.any():
            out.why[q.partition("(")[0]] = f"{q} was more than the gauge can measure"
            out.notes.append(f"{q} was more than the gauge can measure, at {say(float(t[full][0]), 's')} first.")
            continue
        step = abs(gauge.REF / gauge.STEPS * by)
        # The first is also off by what its own resistors are, which a reading of the battery takes out only for the battery.
        part = off + (SHUNT if q.startswith("I(") else 0 if i == supply and scale != 1 else .05 if by > 1 else 0)
        slack = np.abs(mean) * part + 2 * step
        line = Line(q, "A" if q.startswith("I(") else "V", t, mean)
        out.lines[q] = Known(line, slack + (mean - least) * (1 + part), slack + (most - mean) * (1 + part))


def _ways(out, design, seen, w, s, r, x, clock):
    """How far the wheels turned, and where that brought the base."""
    hand, turned, edge = r["hand"], {}, {}
    if len(w.turns) != 2:
        _by_hand_only(out, r)
        return
    f = shape(design, s, w.turns)
    for j, (pin, n) in w.turns.items():
        at, _ = seen.edges(pin)
        at = clock(at)
        if len(at) and at[0] < out.began - .02:
            out.wrong = f"{j} turned before it was told to go"
            return
        each = 180 / n
        # Nobody knows where in a slot it stood at first, so the first edge came after half of one, give or take the other half.
        turned[j] = np.interp(x, [out.began, *at], [0, *(np.arange(len(at)) + .5)]) if len(at) else np.zeros(len(x))
        edge[j] = each
        deg = turned[j] * each * f.ways[j]
        out.lines[j] = Known(Line(j, "°", x, deg), np.full(len(x), each), np.full(len(x), each))
        gone = at[-1] if len(at) else out.began
        if out.ended == out.ended and gone > out.ended and out.seconds - gone < AFTER / 2:
            out.notes.append(f"{j} was still turning when the recording ended.")
    mm = {j: turned[j] * edge[j] / 360 * math.pi * f.wheel for j in turned}
    slot = {j: edge[j] / 360 * math.pi * f.wheel for j in turned}
    most = np.where(x > out.began, max(slot.values()), 0.0)      # it starts exactly where it was put
    if min(v[-1] for v in mm.values()) < 4 * max(slot.values()) < max(v[-1] for v in mm.values()):
        still = min(mm, key=lambda j: mm[j][-1])
        out.wrong = f"{still} hardly turned while the other wheel did: its motor, its sensor or a wire is off"
        return
    left, right = mm[f.left], mm[f.right]
    x0, y0, h0 = r["from"]
    step, dh = (np.diff(left) + np.diff(right)) / 2, np.diff(right - left) / f.track
    h = math.radians(h0) + f.skew + np.concatenate([[0], np.cumsum(dh)])
    way = np.concatenate([[0], np.cumsum(np.abs(step))])
    mid = (h[1:] + h[:-1]) / 2
    px, py = (np.concatenate([[0], np.cumsum(step * g(mid))]) for g in (np.cos, np.sin))
    ahead, aside = f.middle
    px, py = px + ahead * (np.cos(h) - np.cos(h[0])) - aside * (np.sin(h) - np.sin(h[0])), py + ahead * (np.sin(h) - np.sin(h[0])) + aside * (np.cos(h) - np.cos(h[0]))
    far = np.hypot(px, py)
    off_way = most + SIZE * way
    off_turn = (2 * most + SIZE * way * .5) / f.track + SIZE * np.abs(h - h[0])
    off_side = way * off_turn + most
    # Along and across the way it started in.
    c, sn = math.cos(h[0]), math.sin(h[0])
    along, across = px * c + py * sn, -px * sn + py * c
    share = way / way[-1] if way[-1] > 0 else np.zeros(len(x))
    if "went" in hand:
        tape = hand.get("error", TAPE)
        side = hand.get("aside")
        ends = (hand["went"], side if side is not None else float(across[-1]))
        end = math.sqrt(max(ends[0] ** 2 - ends[1] ** 2, 0)), ends[1]
        misses = [(f"it went {say(hand['went'], 'mm')} by hand and {say(float(far[-1]), 'mm')} by its wheels", abs(far[-1] - hand["went"]) > off_way[-1] + tape)]
        if side is not None:
            misses.append((f"it stood {say(side, 'mm')} aside by hand and {say(float(across[-1]), 'mm')} by its wheels", abs(across[-1] - side) > off_side[-1] + tape))
        if bad := [text for text, wrong in misses if wrong]:
            out.notes.append(f"{'; '.join(bad)}. ".capitalize() + "A wheel slipped, or its size or the number of slots is wrong. Only what was measured by hand counts, and only for where it stood.")
            for k in ("x", "y", "went", "heading", "speed"):
                out.why[k] = "the wheels and the tape don't agree, so only where it stood at the end is known"
            _by_hand_only(out, r, f.skew)
            return
        along, off_along = _pulled(along, off_way + np.abs(across) * off_turn, end[0], tape, share)
        far, off_far = _pulled(far, off_way, hand["went"], tape, share)
        if side is not None:
            across, off_across = _pulled(across, off_side, side, tape, share)
        else:
            off_across = off_side
    else:
        off_along, off_far, off_across = off_way + np.abs(across) * off_turn, off_way, off_side
    px, py = along * c - across * sn, along * sn + across * c
    off_x, off_y = off_along * abs(c) + off_across * abs(sn), off_along * abs(sn) + off_across * abs(c)
    b = s["base"]
    put = lambda q, unit, y, off: out.lines.__setitem__(f"{q}({b})", Known(Line(f"{q}({b})", unit, x, y), off, off))
    put("x", "mm", x0 + px, off_x)
    put("y", "mm", y0 + py, off_y)
    put("went", "mm", far, off_far)
    put("heading", "°", np.degrees(h - f.skew), np.degrees(off_turn))
    v, off_v = (sum(both) / 2 for both in zip(*(_speed(clock(seen.edges(w.turns[j][0])[0]), slot[j], x, out.began) for j in turned)))
    put("speed", "m/s", v, off_v)


def _pulled(y, off, end: float, tape: float, share):
    """A line brought to what was measured by hand where it ends, and how far it can still be off."""
    miss = end - y[-1]
    return y + miss * share, off * (1 - share) + tape * share + abs(miss) * share * (1 - share)


def _speed(at, slot: float, x, began: float) -> tuple[np.ndarray, np.ndarray]:
    """m/s from the time between edges, and how far that can be off. Pairs of edges, because a slot isn't as wide as what is between two."""
    if len(at) < 3:
        most = np.where(x > began, slot / 1000 / np.maximum(x - began, .01), 0.0) / 2
        return most, most
    t, v = (at[2:] + at[:-2]) / 2, 2 * slot / (at[2:] - at[:-2]) / 1000
    out = np.interp(x, [began, *t], [0, *v])
    late = x > at[-1]
    out[late] = np.minimum(v[-1], slot / 1000 / np.maximum(x[late] - at[-1], 1e-6)) / 2      # had it been faster, another edge would have come
    return out, np.where(late, out, np.where(x > began, .05 * out + .04, 0.0))


def _by_hand_only(out, r, skew: float = 0.0):
    hand, b = r["hand"], r["setup"]["base"]
    if "went" not in hand:
        out.why.setdefault("went", "neither the wheels nor a tape measured how far it went")
        return
    x0, y0, h0 = r["from"]
    tape, h = hand.get("error", TAPE), math.radians(h0) + skew
    out.ends[f"went({b})"] = hand["went"], tape, "mm"
    if "aside" in hand:
        ahead = math.sqrt(hand["went"] ** 2 - hand["aside"] ** 2)
        for q, v in (("x", x0 + ahead * math.cos(h) - hand["aside"] * math.sin(h)), ("y", y0 + ahead * math.sin(h) + hand["aside"] * math.cos(h))):
            out.ends[f"{q}({b})"] = v, tape * 1.5, "mm"


# ---- the verdict

class _Calls:
    """Between what each call of a goal can have been, however far each reading is off."""

    def __init__(self, got: Reading):
        self.got, self.said, self.kept, self.box = got, {}, {}, {}
        self.never = False      # whether something may never have passed the level that a goal names
        self.unseen = ""        # what nobody saw, so that no better reading of the others could settle the goal

    def table(self) -> dict:
        return {k: functools.partial(self.call, k) for k in goals.CALLS}

    def call(self, kind: str, *a) -> tuple:
        key = (kind, *a)
        if key not in self.kept:
            self.kept[key] = self.hits(*a) if kind == "hits" else self.reach(kind, *a)
        span, never = self.kept[key]
        self.never |= never
        if span is None:
            raise goals.Never()
        return self.box.get(key, span)

    def tell(self, key: tuple, text: str):
        """Only of the whole of each reading, not of the pieces it is cut into."""
        if not self.box:
            self.said[key] = text

    def hits(self, a: str | None = None, b: str | None = None) -> tuple:
        """What a person who only says whether it touched something can tell about a hit. Not what it touched, how hard, or anything of the floor or between its own parts."""
        key = ("hits", a, b)
        if self.got.touched is None:
            raise CommandError("nobody said whether it touched anything")
        own = self.got.ckt.data["assembly"]["components"] if self.got.ckt else ()
        if "the floor" in (a, b) or a in own and b in own:
            raise CommandError(f"nobody saw whether {a} and {b} hit each other")
        if not self.got.touched:
            self.said[key] = "it touched nothing"
            return (0.0, 0.0), False
        self.said[key] = "it touched something"
        self.unseen = "it touched something, but " + ("nobody measured how hard" if a is None else "nobody saw what it was")
        return (math.ulp(0.0) if a is None else 0.0, math.inf), False

    def reach(self, kind: str, *a) -> tuple:
        """(the least and the most it can have been, or None if it never was, and whether it may never have been)"""
        q, *more = (a[1], a[0]) if kind == "at" else a
        end = self.got.ends.get(re.sub(r"\s+", "", q)) if kind == "end" else None
        never = False
        if end:
            v, off, unit = end
            least, mid, most = v - off, v, v + off
        else:
            known = self.got.known(q)
            unit = "s" if kind == "first" else known.line.unit
            low, line, high = known.three()
            if kind == "first":
                (least, most), mid, never = _first(low, high, more[0]) or (None, None), line.first(sum(more[0]) / 2), False
                if least is not None and most is None:
                    most, never = float(line.x[-1]), True
            else:
                least, mid, most = _between(kind, low, line, high, more)
            if any(v is not None and not math.isfinite(v) for v in (least, mid, most)):
                raise CommandError(f"there is a gap in {q}")
        at = [f"{(x + y) / 2:g}" for x, y in more]
        name = {"at": f"{q} at {at and at[0]} s", "first": f"the moment {q} passes {at and at[-1]}", "start": f"{q} at the start", "end": f"{q} at the end"}.get(kind, f"the {kind} {q}")
        if least is None:
            self.tell((kind, *a), f"{q} doesn't pass {at[-1]}")
            return None, True
        sure = f"{say(mid, unit)} ± {say(max(mid - least, most - mid), unit)}" if mid is not None and least <= mid <= most else f"between {say(least, unit)} and {say(most, unit)}"
        self.tell((kind, *a), f"{name} is {sure}" + (", if it does at all" if never else ""))
        return (least, most), never


def _between(kind: str, low: Line, line: Line, high: Line, when: list[tuple]) -> tuple:
    """The least, the usual and the most of a line that lies between two others. when: the moments it is asked for, each as a span."""
    if kind in ("start", "end"):
        return tuple(n.at(n.x[0 if kind == "start" else -1]) for n in (low, line, high))
    read = {"lowest": lambda n, t: n.lowest(*t)[0], "highest": lambda n, t: n.highest(*t)[0], "average": lambda n, t: n.average(*t), "at": lambda n, t: n.at(t[0])}[kind]
    if all(a == b for a, b in when):
        return tuple(read(n, [a for a, _ in when]) for n in (low, line, high))
    mid = read(line, [(a + b) / 2 for a, b in when])
    # Between which moments it can have been at most, and was at least.
    wide = [when[0][0], when[-1][1]] if len(when) > 1 or kind == "at" else [when[0][0], None]
    sure = [when[0][1], when[-1][0]] if len(when) > 1 else [when[0][1], None]
    least, most = low.lowest(*wide)[0], high.highest(*wide)[0]
    if kind in ("lowest", "highest") and (sure[1] is None or sure[0] <= sure[1]):
        if kind == "lowest":
            most = high.lowest(*sure)[0]
        else:
            least = low.highest(*sure)[0]
    return least, mid, most


def _first(low: Line, high: Line, level: tuple) -> tuple | None:
    """Between when a line that lies between two others can first have passed a level. None if it can't have. The second is None if it may never have."""
    a, b = level
    if low.y[0] == high.y[0] == a == b:
        return float(low.x[0]), float(low.x[0])
    if high.y[0] < a:
        soon, late = high.first(a), low.first(b)
    elif low.y[0] > b:
        soon, late = low.first(b), high.first(a)
    else:       # nobody knows on which side it began
        return float(low.x[0]), None
    return None if soon is None else (soon, late)


def judge(got: Reading, expect: str, params: dict) -> tuple[str, str]:
    """Whether a goal held in a drive: passed, failed, close or unmeasured, and what was measured. It passes only if it holds for everything that each reading can have been, not only at the ends."""
    calls, came, todo, tried = _Calls(got), set(), collections.deque([{}]), 0
    try:
        while todo and len(came) < 2 and tried < TRIES:
            calls.box, calls.never, tried = todo.popleft(), False, tried + 1
            try:
                least, most = spans.truth(spans.evaluate(expect, params, calls.table()))
            except goals.Never:
                least = most = 0
            if calls.never:
                came.add(False)
            if least == most:
                came.add(bool(least))
            elif parts := _halves(calls):
                todo += parts
            else:
                came |= {True, False}
    except (CommandError, ExprError, IndexError, KeyError, TypeError) as e:
        return "unmeasured", str(e)
    if len(came) == 1 and not todo:
        return "passed" if came.pop() else "failed", "; ".join(calls.said.values())
    return ("unmeasured", calls.unseen) if calls.unseen else ("close", "; ".join(calls.said.values()))


def _halves(calls: _Calls) -> list[dict]:
    """The box of readings that was looked at, cut in two where it is widest. Nothing if it can't be cut."""
    wide = {}
    for key, (span, _) in calls.kept.items():
        if span and math.isfinite(span[1]) and all(isinstance(a, str) or a[0] == a[1] for a in key[1:]):
            a, b = calls.box.get(key, span)
            if a < b:
                wide[key] = (b - a) / (span[1] - span[0]), a, b
    if not wide:
        return []
    key = max(wide, key=lambda k: wide[k][0])
    _, a, b = wide[key]
    mid = (a + b) / 2
    return [{**calls.box, key: part} for part in (((a, mid), (mid, b)) if a < mid < b else ((a, a), (b, b)))]


def verdict(root, n: int = 0) -> dict:
    """A drive, judged by the goals it was made for: {"goals": [{id, expect, state, said, predicted}], "wrong": why it can't be judged, "came": ...}."""
    r = load(root, n)
    got = reading(root, r["n"])
    rows = [{**g, "state": "unmeasured", "said": ""} if got.wrong else {**g, **dict(zip(("state", "said"), judge(got, g["expect"], r["params"])))} for g in r["goals"]]
    states = {g["state"] for g in rows}
    came = "failed" if r.get("fault") else "unusable" if got.wrong else "failed" if "failed" in states else "passed" if states == {"passed"} else "unsure"
    wrong, notes = got.wrong, [*([r["fault"]] if r.get("fault") else []), *got.notes]
    # Only what speaks for the robot hangs on this. A drive that failed stays failed, whatever is said of its battery afterwards.
    if came in ("passed", "unsure") and (volts := r.get("volts")):
        read, off = r["hand"].get("battery"), r["hand"].get("battery_error", .05)
        if read is None or off > SPENT * volts:
            came = "unsure"
            notes.append(f"Measure the battery with a multimeter, to {say(SPENT * volts, 'V')} or better, while the motors rest. This drive counts only if it gives about {say(volts, 'V')}.")
        elif abs(read - volts) > SPENT * volts + off:
            came, wrong = "unusable", f"the battery gave {say(read, 'V')}, not the {say(volts, 'V')} that it was simulated with"
    return {"n": r["n"], "drive": r, "goals": rows, "wrong": wrong, "notes": notes, "came": came, "reading": got}


def counts(r: dict) -> str:
    """Why a drive doesn't count towards proving a design, or nothing if it does."""
    if not r["real"]:
        return "a stand-in drove, not a real robot"
    if r["purpose"] == "fit":
        return "the model was corrected with it"
    return ""


def standing(design) -> dict:
    """Whether the real robot has shown what the design promises. state: none, old, failed, few or proven."""
    root, out = design.root, {"rows": [], "state": "none", "said": "The real robot hasn't driven yet."}
    now, wants, have = motion.fingerprint(design.data), {}, moves.load(root)
    for id, g in goals.of(design.data).items():
        if g.get("movement"):
            wants.setdefault(g["movement"], {})[id] = g["expect"]
    needs = {**{move: NEEDED for move in wants}, **(of(design.data) or {}).get("needs", {})}
    for n in numbers(root):
        r, v = load(root, n), verdict(root, n)
        old = r["print"] != now or {g["id"]: g["expect"] for g in r["goals"]} != wants.get(r["movement"]) or _other(r, have)
        out["rows"].append({**{k: v[k] for k in ("n", "came", "wrong")}, **{k: r[k] for k in ("purpose", "when", "movement", "where", "real")}, "old": old, "why_not": counts(r)})
    fresh = [x for x in out["rows"] if not x["old"] and not x["why_not"]]
    good = {move: sum(x["came"] == "passed" for x in fresh if x["movement"] == move) for move, k in needs.items() if k}
    out["left"] = {move: max(needs[move] - k, 0) for move, k in good.items() if move in wants and move in have}
    if bad := [x["n"] for x in out["rows"] if missed(x)]:
        return {**out, "state": "failed", "said": f"The real robot failed drive {', '.join(map(str, bad))} of this revision."}
    if not out["rows"]:
        return out
    if not fresh:
        old = all(x["old"] for x in out["rows"])
        return {**out, "state": "old" if old else "none", "said": "The design or its goals have changed since the last drives, so they say nothing about this revision." if old else "No drive counts as a check of this revision yet."}
    spoilt = sum(x["came"] == "unusable" for x in fresh)
    also = f" {spoilt} more couldn't be judged." if spoilt else ""
    if skipped := [move for move, k in needs.items() if not k]:
        also += f" Not driven for real, as you said: {', '.join(skipped)}."
    called = lambda move: move + (f" ({words})" if (words := under.in_words(have.get(move, {}).get("ask", {}).get("under"))) else "")
    if not good:
        return {**out, "state": "none", "said": f"No movement has goals that a real drive is needed for.{also}"}
    if all(good[move] >= needs[move] for move in good):
        each = f": {', '.join(f'{k} of {called(move)}' for move, k in good.items())}" if len(good) > 1 else ""
        return {**out, "state": "proven", "said": f"The real robot met every goal in {sum(good.values())} drives of this revision that the model had never seen{each}.{also}"}
    return {**out, "state": "few", "said": "; ".join(f"{called(move)}: " + (f"{k} good drive{'s' * (k != 1)} of this revision so far" + (f", {needs[move] - k} more to go" if k < needs[move] else "") if move in wants else "it has no goals any more, so no drive can show it") for move, k in good.items()) + f".{also}"}


def _other(r: dict, have: dict) -> bool:
    """Whether the movement of this name is another one now than the one that was driven."""
    return bool(r.get("ask") and r["movement"] in have and not moves.same(r["ask"], have[r["movement"]]["ask"]))


def missed(x: dict) -> bool:
    """Whether a drive showed that the robot, as it is designed now, misses a goal. That stays so when the model was corrected with it."""
    return x["real"] and not x["old"] and x["came"] == "failed"


def in_words(v: dict) -> list[str]:
    r = v["drive"]
    about = [f"Drive {v['n']}, {r['movement']}, {time.strftime('%d %b %H:%M', time.localtime(r['when']))}{', ' + r['where'] if r.get('where') else ''}: " + {"unusable": f"{UNUSED}{v['wrong']}", "failed": "FAILED", "passed": "passed", "unsure": "not settled"}[v["came"]] + "."]
    if words := under.in_words(r.get("under")):
        about.append(f"It drove {words}. That was made by hand, and nothing measured it" + (" but the battery's voltage." if r.get("volts") else "."))
    if why := counts(r):
        about.append(f"It doesn't count as a check of the design, because {why}.")
    for g in v["goals"] if not v["wrong"] else []:
        about.append(f"  {g['id']}: {SAID[g['state']]}{', because ' if g['state'] == 'unmeasured' else '. Measured: '}{g['said']}. Predicted: {g['predicted']}.")
    if v["came"] == "unsure" and "went" not in r["hand"]:
        about.append("Measure with a tape how far it went and how far it stands aside, and give that to it.")
    return [*about, *v["notes"]]


def findings(design) -> list[Finding]:
    out, accepted = [], Accepted(design.data["rules"]["waive"])
    for x in standing(design)["rows"]:
        if not missed(x):
            continue
        for g in verdict(design.root, x["n"])["goals"]:
            if g["state"] == "failed":
                out.append(accepted.settle(Finding("drive", f"The real robot missed goal {g['id']}", f"In drive {x['n']}, {g['expect']} was not true. Measured: {g['said']}. Predicted: {g['predicted']}.", "Correct the model with fitting drives, change the design, and drive again.", ERROR, "sim",
                                                   bound=digest([g["expect"], g["said"]])), f"drive:{g['id']}:{x['n']}"))
    return out


# ---- correcting the model

def learn(root, design, n: int) -> list[str]:
    """Give a drive to Real versus predicted, which finds the values that explain it. From then on it can't be a check any more."""
    from . import reality
    r, v = load(root, n), verdict(root, n)
    if v["wrong"]:
        raise CommandError(f"{UNUSED[0].lower()}{UNUSED[1:]}{v['wrong']}")
    if r["print"] != motion.fingerprint(design.data) or _other(r, moves.load(root)):
        raise CommandError(f"the design or the movement has changed since drive {n}, so it can't correct this one")
    folder = reality.of_movement(root, design, moves.load(root)[r["movement"]]["ask"])
    b, got = r["setup"]["base"], v["reading"]
    use = [q for q in (f"went({b})", f"heading({b})", *(q for q in got.lines if q.startswith("I("))) if q in got.lines]
    if not use:
        raise CommandError("nothing in this drive says how it moved or what current it took")
    with locked(_folder(root) / "lock"):        # before anything is learned from it, so that it can't be both
        r = load(root, n)
        r["purpose"] = "fit"
        _save(root, r)
    x = got.lines[use[0]].line.x
    end = min(got.seconds, json.loads((folder / "set.json").read_text(encoding="utf-8"))["ask"]["seconds"] if (folder / "set.json").is_file() else r["seconds"])
    x = x[x <= end + 1e-9]
    sheet = measured.Sheet(x, [measured.Column(q, got.lines[q].line.unit, np.interp(x, got.lines[q].line.x, got.lines[q].line.y)) for q in use], source=f"drive {n}", taken=datetime.datetime.fromtimestamp(r["when"]).isoformat(" ", "seconds"), loaded=datetime.datetime.now().isoformat(" ", "seconds"), print=r["raw"][:16])
    measured.keep(root, sheet, f"drive {n}")
    had, out = reality.given(root), []
    for q in use:
        if (name := f"drive {n} {re.sub(r'[^A-Za-z0-9]+', ' ', q).strip()}") in had:
            continue
        k = got.lines[q]
        off = float(np.max(np.maximum(k.under, k.over)[k.line.x <= end + 1e-9])) if not q.startswith("I(") else float(np.median(k.under))
        out.append(reality.give(root, design, q, error=off, recording=f"drive {n}", columns=[q], align="as it is", movement=r["movement"], name=name))
    return out


# ---- driving

def movement(design, name: str = "") -> str:
    """The movement to drive: the one with this name, or the only one with goals."""
    have = moves.load(design.root)
    judged = [m for m in _judged(design.data) if m in have]
    if name:
        if name not in have:
            raise CommandError(f"there is no movement {name!r}" + (f"; there is {', '.join(have)}" if have else ""))
        if name not in judged:
            raise CommandError(f"{name} has no goals, so there is nothing to judge a drive by. Add them with add_goal")
        return name
    if len(judged) != 1:
        raise CommandError(f"several movements have goals: {', '.join(judged)}. Say which one" if judged else "a drive is judged by the goals of a movement that has a name. Simulate it, keep it under a name and add goals to it first")
    return judged[0]


def by_hand_before(data: dict, s: dict, given: dict) -> dict:
    """What a person has to do for a drive under these circumstances: while everything is off, at the start and afterwards. Refuses what a person shouldn't do to a real robot, or what would spoil the measuring."""
    given, ckt = under.checked(data, given), Circuit(data)
    out = {"off": [], "start": [], "after": [], "volts": 0.0, "beware": []}
    w, boards = gauge.wiring(ckt, s["gauge"]), (s["robot"], s["gauge"])
    then = Circuit(under.put(data, given))
    counters = {ref for j in w.turns for ref in data["assembly"]["joints"][j]["wired"] if ckt.symbols[ref]["type"] == "ENCODER"}
    others = lambda c, pin: [p for p in c.pins_on(c.net_of[pin]) if p.partition(".")[0] not in boards]
    for pin in given.get("loose", ()):
        ref = pin.partition(".")[0]
        dev, kind = ckt.devices[ref], ckt.pin(pin).type
        if ref in boards or dev.category != "Sensor" and dev.type not in wired.SENSORS or kind == "ground":
            raise CommandError(f"a real drive can only have a sensor's wire off, and not its ground, and {pin} isn't one. Pulling others could harm the robot or make it run away")
        if ref in counters:
            raise CommandError(f"{s['gauge']} counts the turns of a wheel with {ref}, so without {pin} nothing would be measured")
        watched = [p for p in w.watches if f"{s['gauge']}.{p}" in ckt.pins_on(ckt.net_of[pin]) and not others(then, f"{s['gauge']}.{p}")]
        if watched:
            better = [f"{ref}.{p.name}" for p in dev.pins if p.type == "input" and others(ckt, f"{ref}.{p.name}") != ckt.pins_on(ckt.net_of[f"{ref}.{p.name}"])]
            raise CommandError(f"without {pin}, {s['gauge']}.{watched[0]} hangs loose and picks up so much noise that readings get lost" + (f". Take off {' or '.join(better)} instead" if better else ""))
        if kind == "output":
            out["beware"].append(f"Without {pin} the board's pin hangs loose and can read anything. The simulation takes it as low.")
        out["off"].append(f"pull the wire off {pin} so that it touches nothing")
        out["after"].append(f"put the wire back on {pin}")
    if "floor" in given:
        out["start"].append(f"use a floor of {given['floor']}")
    for id, grams in given.get("load", {}).items():
        out["start"].append(f"fix {grams:g} g in the middle on top of {id} so that it can't slide")
        out["after"].append(f"take the {grams:g} g off {id}")
    if len(low := given.get("battery", {})) > 1:
        raise CommandError("a real drive can have only one battery that is low, because only one is measured")
    for ref, left in low.items():
        out["volts"] = under.pack(data, ref, ckt).at(left)[0]
        out["start"].append(f"put in a battery {ref} that gives about {say(out['volts'], 'V')} at rest")
    return out


def ready(design, name: str = "") -> dict:
    """All that is settled before a drive: the setup, what is predicted, and what the robot is sent. Refuses one that couldn't show anything."""
    s, data, root = of(design.data), design.data, design.root
    if s is None:
        raise CommandError("real drives aren't set up yet; do that with set_drive")
    ckt, code = Circuit(data), programs.of(data)
    for ref in (s["robot"], s["gauge"]):
        if ref not in code:
            raise CommandError(f"{ref} has no program any more")
    if gauge.program(ckt, s["gauge"]) != code[s["gauge"]]:
        raise CommandError(f"the wiring of {s['gauge']} has changed since its program was written, or its program was edited. Use set_drive again")
    name = movement(design, name)
    ask = moves.load(root)[name]["ask"]
    if ask.get("drive") or ask.get("push") or ask.get("throw") or ask.get("lift"):
        raise CommandError(f"{name} is moved by a plan or a push in the simulation, and a real drive is moved only by the robot's own program")
    send = []
    for key, rows in (ask.get("inputs") or {}).items():
        if key != f"{s['robot']}.{SERIAL}":
            raise CommandError(f"{name} also sets {key} while it runs, which a real drive can't do yet")
        send += [[float(t), str(text)] for t, text in rows]
    if not send:
        raise CommandError(f"{name} starts by itself. A robot that is plugged in must wait until it is told to go, so have the program of {s['robot']} wait for a letter on its serial port, and send that in the movement's inputs")
    given = ask.get("under") or {}
    todo = by_hand_before(data, s, given)
    want = {id: g for id, g in goals.of(data).items() if g.get("movement") == name}
    r = goals.latest(root, next(iter(want.values())))
    if r is None or r["print"] != motion.fingerprint(data):
        raise CommandError(f"simulate {name} on the design as it is now first, so that there is a prediction from before the drive")
    read, b = runs.reader(root, r["run"]), s["base"]
    first = lambda q: read.line(q).at(read.line(q).x[0])
    began = read.line(f"V({s['go']})").first(2.5)
    if began is None:
        raise CommandError(f"in the simulation {s['go']} never goes high, so the motors never start")
    rows = []
    for id, g in want.items():
        ok, said = goals.judge(root, r["run"], g["expect"], design.params)
        rows.append({"id": id, "expect": g["expect"], "predicted": f"{'met' if ok else 'not met' if ok is False else 'unclear'}, {said}"})
    return {"setup": s, "movement": name, "ask": ask, "under": given, "todo": {k: todo[k] for k in ("off", "start", "after")}, "beware": todo["beware"], "volts": todo["volts"], "send": sorted(send), "goals": rows, "run": r["run"], "print": r["print"], "params": dict(design.params), "seconds": float(r["seconds"]), "began": float(began), "from": [first(f"{q}({b})") for q in ("x", "y", "heading")]}


def pair(root, data: dict, have: list, port: str = "", gauge_port: str = "") -> tuple:
    """Which plugged-in board is the robot's and which is the gauge: as said, or as Atlas last put their programs on them."""
    have = [p for p in have if not p.far]
    if len(have) < 2:
        raise CommandError("a real drive needs two boards on USB, the robot's and the gauge" + (f"; only {have[0].called} is plugged in" if have else ""))
    s, by = of(data), {p.port.lower(): p for p in have}
    for x in (port, gauge_port):
        if x and x.lower() not in by:
            raise CommandError(f"there is no board on {x}")
    from . import bench
    was = {p.port: (bench._known(root).get(p.key) or {}).get("ref") for p in have}
    pick = lambda said, ref: by.get(said.lower()) or next((p for p in have if was[p.port] == ref), None)
    robot, other = pick(port, s["robot"]), pick(gauge_port, s["gauge"])
    if len(have) == 2:
        robot = robot or next((p for p in have if other and p != other), None)
        other = other or next((p for p in have if robot and p != robot), None)
    if robot is None or other is None or robot == other:
        raise CommandError(f"say which board is {s['robot']} and which is {s['gauge']}: {', '.join(p.called for p in have)}")
    return robot, other


def take(heart, d: Design, job: dict):
    """One real drive, from putting both programs on to writing it down. heart: the program that holds the robot's line."""
    plan = ready(d, job.get("movement", ""))
    s = plan["setup"]
    other = plugged.at(job["gauge_port"])
    if other.port == heart.plug.port:
        raise CommandError("the robot's board and the gauge are two boards; give the port of each")
    if (key := job.get("gauge_key")) and key != other.key:
        raise CommandError(f"another board is on {other.port} now. Look at which board is there, and try again")
    code = programs.of(d.data)
    r = {**plan, "when": time.time(), "purpose": job.get("purpose", "check"), "where": job.get("where", ""), "state": "broken off", "said": "", "hand": {}, "told": [], "real": heart.plug.vid != "0000" and other.vid != "0000",
         "boards": {k: {"port": p.port, "title": p.title, "vid": p.vid, "serial": p.serial} for k, p in (("robot", heart.plug), ("gauge", other))}, "programs": {}}
    heart.please(_and("Switch the motors' battery off", *r["todo"]["off"], "keep the robot's wheels off the floor"), "The programs are put on now")
    for ref, p in ((s["robot"], heart.plug), (s["gauge"], other)):
        r["programs"][ref] = hashlib.sha256(heart._upload(d, ref, code[ref], p).program).hexdigest()
    heart.line = heart.open(d, heart.plug, heart.speed, s["robot"], True)
    heart.show(state="driving", speed=heart.speed)
    heart.begin_record()
    two = _Gauge(heart, heart.open(d, other, gauge.SPEED, s["gauge"], True), gauge.mark_of(code[s["gauge"]]))
    try:
        _drive(heart, two, plan, r, Circuit(d.data))
    except CommandError as e:
        r["said"] = f"{str(e)[:1].upper()}{str(e)[1:]}."
        raise
    except BaseException:
        r["said"] = "It was stopped."
        raise
    finally:
        two.close()
        if two.going:
            r["told"] = [[t, text] for t, text, _ in heart.lines]
            n = keep(d.root, r, two.text(), d.data)
            heart.show(drive=n)
    try:
        heart.please(_and("Switch the motors' battery off", *r["todo"]["after"]), "The drive is over")
    except CommandError:
        pass        # the drive is kept, whatever they say
    heart.show(state="ended", said=f"Drive {r['n']} is kept. Now measure with a tape how far it went and how far it stands aside, and give that to it.", wants="")


def _and(*things: str) -> str:
    return ", ".join(things[:-1]) + ", and " + things[-1] if len(things) > 1 else things[0]


class _Gauge:
    """The line to the gauge, beside the robot's."""

    def __init__(self, heart, line, mark: str):
        self.heart, self.line, self.mark = heart, line, mark
        self.raw, self.asked, self.pairs, self.going = bytearray(), [], [], False
        self.line.begin()
        self.raw += self.line.read(0)
        end = time.perf_counter() + 4
        while self.greeted() is None:
            if time.perf_counter() > end:
                self.close()
                raise CommandError("the gauge doesn't answer. Check its USB cable, and that it is the board on that port")
            self.hear()
        if self.greeted() != mark:
            self.close()
            raise CommandError("the gauge has another program than the one that fits its wiring")

    def greeted(self) -> str | None:
        m = re.search(rb"gauge 1 ([0-9a-f]{8})\r?\n", self.raw)
        return m[1].decode() if m else None

    def text(self) -> list[str]:
        """The whole lines since it began, without what was cut off at the end."""
        whole = self.raw[max(self.raw.find(b"gauge 1 "), 0):self.raw.rfind(b"\n") + 1].decode("ascii", "replace")
        return [x.rstrip("\r") for x in whole.split("\n")]

    def hear(self, wait: float = .002):
        """Take what both boards say."""
        self.heart.hear(wait)
        got = self.line.read(wait)
        now = time.perf_counter()
        self.raw += got
        if self.asked and (m := re.search(rb"\nP \d+ (\d+)\r?\n", self.raw[self.asked[1]:])):
            self.pairs.append((now - self.asked[0], (now + self.asked[0]) / 2, int(m[1]) / 1e6))
            self.asked = []

    def forget(self, before: int):
        """Leave out what was moved by hand before the start, all but its greeting and how its pins stood last."""
        here = self.raw.rfind(b"\n", 0, before) + 1
        rows = [x for x in self.raw[:here].splitlines(True) if x.startswith((b"gauge 1 ", b"E "))]
        self.raw[:here] = rows[0] + (rows[-1] if len(rows) > 1 else b"")

    def ask(self):
        """Compare the clocks once more."""
        if not self.asked or time.perf_counter() - self.asked[0] > .5:
            self.asked = [time.perf_counter(), max(len(self.raw) - 1, 0)]
            self.line.write(b"p")

    def seen(self, many: int) -> gauge.Seen:
        return gauge.read(self.text(), many)

    def close(self):
        self.line.close()


def _drive(heart, two: _Gauge, plan: dict, r: dict, ckt: Circuit):
    s, w = plan["setup"], gauge.wiring(ckt, plan["setup"]["gauge"])
    go_pin = next(p for p, n in w.watches.items() if n == ckt.net_of[s["go"]])
    wheels = [p for p, _ in w.turns.values()]
    heart.restart()
    _listen(two, .5)
    if two.seen(len(w.volts)).level(go_pin)[-1:].any():
        raise CommandError(f"{s['go']} is high although nobody told the robot to go, so its motors would start as soon as the battery is on")
    where = f" {r['where']}" if r["where"] else ""
    extra = f"{_and(*r['todo']['start'])}. " if r["todo"]["start"] else ""
    heart.please(f"{extra[:1].upper()}{extra[1:]}Put the robot at its start{where}, clear its way, stay within reach of its switch, and switch the battery on. Done starts it", "Waiting for you to put it at its start", two.hear)
    mark = len(two.raw)
    _listen(two, REST)
    before = two.seen(len(w.volts))
    if before.level(go_pin)[-1:].any():
        raise CommandError(f"{s['go']} is high although nobody told the robot to go")
    if r["volts"]:
        _low_enough(before, plan, w, ckt)
    if (lost := heart.falls):
        raise CommandError(f"the robot's board {lost[0][1].replace('{}', 'the start')}")
    heart.note("Told to go")
    two.forget(mark)
    two.going, zero, first = True, time.perf_counter(), plan["send"][0][0]
    left, over, still = [(t - first, text) for t, text in plan["send"]], plan["seconds"] - first + LONGER, 0.0
    try:
        while True:
            now = time.perf_counter() - zero
            while left and left[0][0] <= now:
                heart.send(left.pop(0)[1])
            two.ask()
            two.hear()
            if heart.falls:
                r["fault"] = f"The robot's board {heart.falls[0][1].replace('{}', runs.say(now, 's'))} into the drive."
                raise CommandError(r["fault"][:1].lower() + r["fault"][1:-1])
            if now - still > .1:
                still = now
                got = two.seen(len(w.volts))
                on, last = got.level(go_pin), max([*got.at[-1:], *got.t[-1:], 0])
                moved = max([e[-1] for p in wheels if len(e := got.edges(p)[0])], default=0)
                if now >= plan["seconds"] - first and not on[-1:].any() and last - moved > AFTER or now > over:
                    break
                if now > 1.5 and not on.any():
                    break
    finally:
        try:
            heart.send(s["stop"])
        except CommandError:
            pass        # its line is gone; the program's own limits have to stop it
    on = got.level(go_pin)
    if not on.any():
        raise CommandError(f"the gauge never saw {s['go']} go high. The robot's program didn't start, that wire is off, or the two boards are swapped")
    if on[-1:].any():
        r["fault"] = f"The motors were still on after {runs.say(now, 's')}, so it was told to stop."
    if two.pairs:
        _, pc, own = min(two.pairs)
        r["robot_zero"] = float(got.edges(go_pin)[0][0]) - own + pc
    r["state"] = "done"


def _low_enough(seen, plan: dict, w, ckt: Circuit):
    """Refuse a battery that is clearly another than the one that was simulated, if the gauge is wired to it. The multimeter has the last word."""
    ref = next(iter(plan["under"]["battery"]))
    nets = {ckt.net_of[f"{ref}.{p.name}"] for p in ckt.devices[ref].pins} - {w.ground}
    for i, (q, by) in enumerate(gauge.meanings(ckt, w).values()):
        if q[2:-1] in nets and q.startswith("V(") and len(seen.t):
            read = float(np.mean(seen.mean[:, i])) * gauge.REF / gauge.STEPS * by
            if abs(read - plan["volts"]) > GUESS * plan["volts"]:
                raise CommandError(f"{ref} gives about {say(read, 'V')}, and {plan['movement']} was simulated with {say(plan['volts'], 'V')}. Put in one that is as low as that")


def _listen(two: _Gauge, seconds: float):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        two.hear()
