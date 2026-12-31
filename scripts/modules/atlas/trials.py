"""Will it work for real? A movement simulated many times, each with other values for what nobody knows exactly: how often it works, what goes wrong first, and which of those values decide it."""
from __future__ import annotations

import ast
import copy
import functools
import hashlib
import io
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import bound, goals, jobs, runs
from .code_tests import upsets
from .doc import CommandError, Design, command, numbers, real
from .elec import analyses, programs
from .elec.cells import STEADY, packs
from .elec.circuit import Circuit
from .elec.library import fmt, in_words, props_of
from .expr import ExprError, evaluate
from .mech import commands, motion, moves, under  # noqa: F401 (a run changes joints with the commands)
from .mech.model import material_name
from .mech.room import Blocked, Room
from .mech.surroundings import surroundings
from .mech.wired import kind_of, links, motor

HOME = "trials"         # under .atlas, a folder for each set of runs, so that they don't push the person's own simulations out
SETS = 6                # the newest ones that are kept
ALIKE = 8               # more joints than this with the same reason are told in one line
FILMS = 12              # how many of the runs that failed can be watched without working them out again
LARGEST = 6             # how many things that move by themselves have their lines kept from every run
MOST = 5000
ROOM = 1.5               # GB that a run with a circuit and a program needs, about
RULES = 1               # goes up when the same runs would be judged another way
PRINTED = ("PETG", "PLA", "ABS", "nylon", "polycarbonate")
TIME = r"([\d.]+) ?(ms|µs|s)\b"


# ---- what nobody knows exactly

@dataclass
class Unknown:
    """One value that differs from run to run. In %, it is a share of the usual."""
    key: str
    label: str
    unit: str
    usual: float
    low: float
    high: float
    why: str
    many: bool = False      # one of many alike, which are told in one line
    own: bool = False       # the person gave this range


WIRED = {"rpm": ("speed of", "rpm"), "mm_s": ("speed of", "mm/s"), "stall_nm": ("strength of", "N·m"), "stall_n": ("strength of", "N"), "s_per_60": ("time for 60° of", "s"), "play": ("play in", "°"), "spin_up": ("spin-up time of", "s")}
JOINT = {"torque_nm": ("strength of the motor on", "N·m"), "force_n": ("strength of the motor on", "N"), "friction": ("friction in", "")}
CELL = {"charge": "charge in", "volts": "voltage of", "r_internal": "resistance inside"}
START = {"x": ("where it starts, x", "mm"), "y": ("where it starts, y", "mm"), "turn": ("which way it faces", "°")}


def _materials(data: dict) -> list[str]:
    parts = (data["parts"][c["part"]] for c in data["assembly"]["components"].values() if c.get("part") in data["parts"])
    return sorted({material_name(p["material"]) or p["material"] for p in parts if p.get("material") and p.get("library") != "screw"})


def named(design, key: str) -> tuple[str, str, float]:
    """What a key stands for in words, its unit and its usual value. Refuses one that means nothing in this design."""
    data = design.data
    room = data.get("room")
    things = room["things"] if room else {}
    if key == "temperature":
        return "temperature", "°C", surroundings(data).temperature
    if m := re.fullmatch(r"(grip|weight|strength|start|lean|size)\s*\(\s*(.+?)\s*\)", key):
        kind, of = m.groups()
        if kind == "start" and of in START and room:
            return *START[of], 0.0
        if kind == "lean" and of in ("x", "y"):
            return f"floor leans about {of}", "°", 0.0
        if kind == "size" and of == "room" and room:
            return "size of the scan", "%", 100.0
        if kind == "weight" and of in things:
            if not things[of].get("mass_kg"):
                raise CommandError(f"nobody said what {of} weighs, so it can't be pushed. Give it a weight first")
            return f"weight of {of}", "kg", things[of]["mass_kg"]
        if kind == "grip" and (of in things or of == "floor" or of == "walls" and room):
            return f"grip of {of}" if of in things else f"grip of the {of}", "%", 100.0
        if kind in ("grip", "weight", "strength") and (name := material_name(of) or of) in _materials(data):
            return f"{kind} of {name}", "%", 100.0
        has = {"start": [*START] if room else [], "lean": ["x", "y"], "size": ["room"] if room else []}.get(kind)
        raise CommandError(f"there is no {key}; {kind} can be of {', '.join(has if has is not None else [*(['floor', *(['walls'] if room else [])] if kind == 'grip' else []), *(things if kind != 'strength' else []), *_materials(data)]) or 'nothing here'}")
    from .measured import _target
    try:
        now, _ = _target(design, key)
    except CommandError as e:
        raise CommandError(f"{e}. Or grip(rubber), grip(floor), weight(PLA), strength(PLA), lean(x), temperature, and with a scanned room start(x), start(y), start(turn), size(room), or weight and grip of a thing in it") from None
    if now is None:
        raise CommandError(f"{key} isn't set, so there is nothing to vary")
    of, _, what = key.rpartition(".")
    joint, _, part = of.rpartition(".")
    if joint in data["assembly"]["joints"] and what in WIRED:
        word, unit = WIRED[what]
        slides = data["assembly"]["joints"][joint]["type"] in ("slider", "cylindrical")
        return f"{word} {part} on {joint}", "mm" if what == "play" and slides else unit, float(now)
    if of in data["assembly"]["joints"] and what in JOINT:
        word, unit = JOINT[what]
        return f"{word} {of}", unit or ("N" if data["assembly"]["joints"][of]["type"] in ("slider", "cylindrical") else "N·m"), float(now)
    if of in data["circuit"]["symbols"]:
        dev = Circuit(data).devices[of]
        return f"{CELL.get(what, what.replace('_', ' ') + ' of') if dev.model and dev.model[0][0] == 'V' else what.replace('_', ' ') + ' of'} {of}", dev.units.get(what, ""), float(now)
    return key, "mm" if key in data["params"] else "", float(now)


def ranges(data: dict) -> dict[str, dict]:
    return data["rules"].get("ranges", {})


@command
def set_range(d: Design, what: str, between: list | None = None, why: str = ""):
    """Say between what a value that nobody knows exactly may lie, for when atlas_trials runs a movement many times. The design itself stays as it is. atlas_trials with runs=0 lists what varies, and between what.
    what: grip(rubber), grip(floor), grip(walls) or grip(crate), weight(PLA) and strength(PLA), and size(room), all in % of the usual, so [80, 110]. weight(crate) in kg for a thing in the scanned room. start(x) and start(y) in mm and start(turn) in degrees, off from where it stands.
    lean(x) and lean(y): degrees the floor isn't level. temperature in °C. A value of the design by its name: BT1.charge, R1.ohms, left.M1.rpm, left.M1.stall_nm, elbow.friction, or a named dimension such as wheel_d.
    between: [least, most], every value in it as likely as another. The same number twice keeps it at that. Left out, it goes back to what Colosseum takes by itself.
    why: where the range comes from, such as "measured 5 of them"."""
    table = d.data["rules"].get("ranges", {})
    if between is None:
        if what not in table:
            named(d, what)
        table.pop(what, None)
        if not table:
            d.data["rules"].pop("ranges", None)
        return
    label, unit, _ = named(d, what)
    low, high = numbers(between, 2, "between")
    if low > high:
        raise CommandError("between is [least, most]")
    if low <= 0 and re.match(r"(grip|weight|strength|size)\s*\(", what) or low < 0 and not (re.match(r"(start|lean)\s*\(", what) or what == "temperature" or what in d.data["params"]):
        raise CommandError(f"the {label} has to be more than 0")
    for v in (low, high):
        applied(d.data, {what: v})
    d.data["rules"].setdefault("ranges", {})[what] = {"between": [low, high], **({"why": why} if why else {})}
    return f"{label}: {between_words(unit, low, high)}"


def between_words(unit: str, low: float, high: float) -> str:
    say = lambda v: f"{v:.4g}{'' if unit in ('%', '°') else ' '}{unit}".strip() if unit in ("%", "°", "", "mm", "kg", "°C", "rpm", "N·m", "N", "mm/s") else fmt(v, unit)
    if low == high:
        return f"always {say(low)}"
    if abs(low + high) < 1e-9:
        return f"±{say(high)}"
    a, b = say(low), say(high)
    return f"{a.removesuffix(unit).strip() if unit and a.endswith(unit) and b.endswith(' ' + unit if ' ' in b else unit) else a} to {b}"


def unknowns(design, ask: dict) -> list[Unknown]:
    """What differs from run to run in a movement, and between what: what the person said, or what is usual."""
    other = ask.get("under") or {}
    data, out = under.put(design.data, {"floor": other.get("floor")}), []
    around, room = surroundings(data), data.get("room")

    def add(key, low, high, why, many=False, share=False):
        """share: low and high are times the value it has."""
        try:
            label, unit, usual = named(design, key)
        except CommandError:
            return
        if share and not usual:
            return
        out.append(Unknown(key, label, unit, usual, *((usual * low, usual * high) if share else (low, high)), why, many))

    room = room if around.floor else None
    if room:
        for k in "xy":
            add(f"start({k})", -20, 20, "nobody puts it down to the millimetre")
        add("start(turn)", -3, 3, "nobody aims it exactly")
        add("size(room)", 99, 101, "a phone's scan is about 1% out")
    if around.floor and around.gravity:
        for k in "xy":
            add(f"lean({k})", -.5, .5, "few floors are quite level")
        made, spec = data["surroundings"].get("floor_material"), (room or {}).get("floor", {})
        guess = made is None or bool(spec.get("guess")) and spec.get("material") == made
        add("grip(floor)", *((65, 135) if guess else (85, 115)), "nobody knows for certain what it is made of" if guess else f"{around.floor_material} is typical here, but this floor can be dusty, waxed or worn")
    if room:
        add("grip(walls)", 80, 120, "typical, not measured")
        for k, x in Room.of(data).things.items():
            s = x.spec
            if x.moves:
                guess = "mass_kg" in s.get("guess", ())
                low, high = s.get("mass_between") or ((s["mass_kg"] / 2, s["mass_kg"] * 2) if guess else (s["mass_kg"] * .95, s["mass_kg"] * 1.05))
                add(f"weight({k})", low, high, (s.get("why") or "a guess") if guess or s.get("mass_between") else "as you said, about 5% either way")
            guess = {"material", "friction"} & set(s.get("guess", ())) or not s.get("material") and "friction" not in s
            add(f"grip({k})", *((65, 135) if guess else (85, 115)), "its material is a guess" if guess else "typical, not measured")
    for name in _materials(data):
        add(f"grip({name})", 80, 120, "typical for clean, dry surfaces, not measured")
    for name in _materials(data):
        if name in PRINTED:
            add(f"weight({name})", 75, 102, "a print is seldom solid all through")
        else:
            add(f"weight({name})", 97, 103, "materials differ a little")
    if ask.get("damage", True):
        for name in _materials(data):
            add(f"strength({name})", *((50, 105, "a print is weaker between its layers") if name in PRINTED else (90, 110, "materials differ a little")))
    powered = motion.wanted(data) and ask.get("circuit", True)
    tied = {j for j, ref, _ in links(data) if kind_of(Circuit(data).devices[ref]) in ("MOTOR", "SERVO")} if powered else set()
    for j, x in data["assembly"]["joints"].items():
        if j not in tied:
            for k in ("torque_nm", "force_n"):
                add(f"{j}.{k}", .85, 1.15, "no two motors are the same", share=True)
        if isinstance(x.get("friction"), (int, float)) and x["friction"] > 0:
            add(f"{j}.friction", .5, 1.5, "friction in a joint changes with dirt, grease and wear", share=True)
    if powered:
        ckt = Circuit(data)
        for j, ref, s in links(data):
            if kind_of(ckt.devices[ref]) not in ("MOTOR", "SERVO"):
                continue
            for k in ("rpm", "mm_s", "s_per_60", "stall_nm", "stall_n"):
                if k in s:
                    add(f"{j}.{ref}.{k}", .9, 1.1, "no two motors are the same", share=True)
            if s.get("play"):
                add(f"{j}.{ref}.play", .5, 1.5, "gears wear", share=True)
        cells = packs(ckt)
        for ref, sym in ckt.symbols.items():
            if not sym["type"].startswith("BATTERY"):
                continue
            pack = cells.get(ref)
            if ref in other.get("battery", {}):
                add(f"{ref}.r_internal", .8, 1.6, "it rises with age and cold", share=True)
                continue
            if pack and pack.kind != STEADY:
                add(f"{ref}.charge", .4, 1, "it won't always be freshly charged", share=True)
            else:
                add(f"{ref}.volts", .9, 1.03, "a battery's voltage falls as it empties", share=True)
            add(f"{ref}.r_internal", .8, 1.6, "it rises with age and cold", share=True)
        try:
            loose = analyses._loose(data, None)
        except CommandError:
            loose = {}
        for k, t in loose.items():
            add(k, 1 - t, 1 + t, f"within its tolerance of {t * 100:g}%", many=True, share=True)
    joints = data["assembly"]["joints"]
    alike = [u.why for u in out if u.key.partition(".")[0] in joints]
    for u in out:
        u.many |= u.key.partition(".")[0] in joints and alike.count(u.why) > ALIKE
    return _with_own(design, out)


def _with_own(design, out: list[Unknown]) -> list[Unknown]:
    have = {u.key: u for u in out}
    for key, r in ranges(design.data).items():
        try:
            label, unit, usual = named(design, key)
        except CommandError:
            continue        # what it was about is gone
        have[key] = Unknown(key, label, unit, usual, *r["between"], r.get("why") or "as you said", own=True)
    return list(have.values())


# ---- a design with other values

def applied(data: dict, values: dict[str, float]) -> tuple[Design, dict]:
    """A copy of the design with these values, and what is other than usual about how its surfaces and materials behave, for motion.simulate."""
    from .measured import _target
    d = Design.from_data({**copy.deepcopy({k: v for k, v in data.items() if k != "solids"}), "solids": data.get("solids", {})})
    room, other = d.data.get("room"), {}
    things = room["things"] if room else {}
    order = sorted(values, key=lambda k: (k != "size(room)", ".stall_" in k))      # the place is measured in the room's size, and a motor's strength depends on its speed
    for key in order:
        v, m = values[key], re.fullmatch(r"(grip|weight|strength|start|lean|size)\s*\(\s*(.+?)\s*\)", key)
        if key == "temperature":
            d.data["surroundings"]["temperature"] = v
        elif m and m[1] == "size":
            room["scale"], room["at"] = room.get("scale", 1.0) * v / 100, [x * v / 100 for x in room["at"]]
        elif m and m[1] == "start":
            if m[2] == "turn":
                room["turn"] = room.get("turn", 0) + v
            else:
                room["at"]["xy".index(m[2])] += v
        elif m and m[1] == "lean":
            tilt = list(surroundings(d.data).floor_tilt)
            tilt["xy".index(m[2])] += v
            d.data["surroundings"]["floor_tilt"] = tilt
        elif m and m[2] in things:
            if m[1] == "weight":
                things[m[2]]["mass_kg"] = v
            else:
                other.setdefault("thing_grip", {})[m[2]] = v / 100
        elif m:
            other.setdefault(m[1], {})[material_name(m[2]) or m[2]] = v / 100
        else:
            _put(d, key, v, _target)
    return d, other


def _put(d: Design, key: str, v: float, target):
    joint, _, rest = key.partition(".")
    part, _, what = rest.rpartition(".")
    x = d.data["assembly"]["joints"].get(joint)
    if x and part in x.get("wired", {}):
        settings = x["wired"][part]
        settings[what] = v
        if what in ("stall_nm", "stall_n"):
            most = {**settings}
            del most[what]
            dev = motor(Circuit(d.data), part, most) if kind_of(Circuit(d.data).devices[part]) == "MOTOR" else None
            if dev:         # a motor can't be stronger than its current and speed allow
                settings[what] = min(v, dev["most"])
        return
    if x and not part and what in JOINT:        # not with set_joint, which poses the whole assembly each time
        if what == "friction" and x.get("friction") and x.get("rest_friction"):
            x["rest_friction"] *= v / x["friction"]
        x[what] = v
        return
    d._one(target(d, key)[1](v), 0)


# ---- a set of runs

def home(root) -> Path:
    return Path(root) / ".atlas" / HOME


def wanted(root, data: dict, ask: dict, expect=()) -> dict[str, str]:
    """What has to hold in this movement: {expression: the name of its goal}."""
    return goals.about(root, data, "motion", ask) | {e: "" for e in expect}


def asked(root, movement: str = "", settings: dict | None = None) -> dict:
    """What to simulate: a kept movement, these settings, or the last movement that was simulated."""
    if settings:
        if odd := set(settings) - set(moves.PLAIN):
            raise CommandError(f"there is no setting {', '.join(sorted(odd))} for a movement; there is {', '.join(moves.PLAIN)}")
        ask = settings
    else:
        have = moves.load(root)
        if movement:
            if movement not in have:
                raise CommandError(f"there is no saved movement {movement!r}" + (f"; there is {', '.join(have)}" if have else ""))
            ask = have[movement]["ask"]
        elif film := motion.load(root):
            ask = film.get("ask") or {}
        elif have:
            ask = next(iter(have.values()))["ask"]
        else:
            raise CommandError("simulate the movement once first, or give its settings, so that it is clear what to try many times")
    return {k: v for k, v in ask.items() if k != "show" and v is not None}


def plan(root, design, ask: dict, expect=(), only_goals=False, movement: str = "") -> dict:
    """All that decides what the runs are and how they are judged. mark is the same for the same."""
    want = wanted(root, design.data, ask, expect)
    if only_goals and not want:
        raise CommandError("there is no goal for this movement, so nothing would be judged. Add one, or say what it must do")
    vary = [u for u in unknowns(design, ask)]
    if not any(u.low < u.high for u in vary):
        raise CommandError("nothing varies, so every run would be the same. Give something a range")
    about = {"ask": ask, "want": want, "only_goals": bool(only_goals), "vary": [asdict(u) for u in vary]}
    said = json.dumps([RULES, motion.fingerprint(design.data), {**about, "vary": [[u.key, u.low, u.high] for u in vary]}, design.params], sort_keys=True, default=str)
    return {**about, "mark": hashlib.sha1(said.encode()).hexdigest()[:16], "movement": movement or next(iter(goals.named(root, ask)), ""), "print": motion.fingerprint(design.data)}


def drawn(s: dict, n: int, again: int = 0) -> dict[str, float]:
    """The values of run n, always the same ones. Run 0 is the design as drawn. again: another place to start, when it can't stand at the first."""
    if n == 0:
        return {}
    u, place = np.random.default_rng([1, n]).random(len(s["vary"])), np.random.default_rng([2, n, again]).random(len(s["vary"]))
    pick = lambda i, x: place[i] if again and x["key"].startswith("start(") else u[i]
    return {x["key"]: float(f"{x['low'] + (x['high'] - x['low']) * pick(i, x):.6g}") for i, x in enumerate(s["vary"]) if x["low"] < x["high"] or x["own"]}


@functools.lru_cache(4)
def _set(folder: str) -> dict:
    return json.loads((Path(folder) / "set.json").read_text(encoding="utf-8"))


def _film(folder: Path, n: int) -> Path:
    return Path(folder) / "films" / f"{n:05d}"


def one(folder, n: int, keep: bool = False) -> dict:
    """Simulate one run and judge it. Its film is kept if it fails, or if asked for."""
    s, began, row = _set(str(folder)), time.time(), {"n": n}
    try:
        for again in range(50):
            row["values"] = drawn(s, n, again)
            d, other = applied(s["data"], row["values"])
            try:
                result = motion.simulate(d.data, d.params, **s["ask"], other=other)
                break
            except Blocked:
                if not n or not any(k.startswith("start(") for k in row["values"]) or again == 49:
                    raise
        where = _film(folder, n)
        shutil.rmtree(where, ignore_errors=True)
        ask = {**s["ask"], "show": []}
        motion.save(where, d.data, result, ask)
        row |= judged(where, s, result, d.params)
        _keep_lines(folder, n, runs.reader(where, 1), [*measurable(d.data, result), *_also(folder)])
        if row["ok"] and n and not keep:
            shutil.rmtree(where, ignore_errors=True)
    except CommandError as e:
        row["refused"] = str(e)
    row["took"] = round(time.time() - began, 1)
    (Path(folder) / "rows").mkdir(parents=True, exist_ok=True)
    runs._write(Path(folder) / "rows" / f"{n:05d}.json", json.dumps(row, default=float).encode())
    return row


# ---- judging one

def judged(where, s: dict, result: dict, params: dict) -> dict:
    """Whether a run did what it should, what went wrong and when, the first of it first, and the numbers its goals are about."""
    reader, end, wrong, found = runs.reader(where, 1), float(result["seconds"]), [], {}
    if not s["only_goals"]:
        wrong += [[_when(t, end), t, _bare(t)] for t in [*result["over"], *upsets(result["notes"])]]
    for expect, id in s["want"].items():
        ok, said = goals.judge(where, 1, expect, params, found=found)
        if ok is None:
            raise CommandError(said)
        if not ok:
            alone = re.fullmatch(r"hits\([^()]*\) (==|<=) 0", expect) and not id
            wrong.append([_since(reader, expect, params, end), said[:1].upper() + said[1:] if alone else f"{id or expect} isn't met: {said}", _bare(said) if alone else id or expect])
    wrong.sort(key=lambda w: w[0])
    return {"ok": not wrong, "wrong": wrong, "found": found, "seconds": end}


def _when(text: str, end: float) -> float:
    """The moment that a sentence of the simulation names. The end if it names none."""
    m = re.search(TIME + " in\\b", text) or re.search(r"\b(?:after|at) " + TIME, text)
    return min(float(m[1]) * {"s": 1, "ms": 1e-3, "µs": 1e-6}[m[2]], end) if m else end


def _bare(text: str) -> str:
    """What went wrong without its numbers, to tell that two runs failed the same way."""
    return re.sub(r"(?<![\w.])\d[\d.,]*(?: ?(?:ms|µs|s))?(?![\w])", "#", re.split(r"[:;]|\. ", text)[0].rstrip("."))


def _since(reader, expect: str, params: dict, end: float) -> float:
    """When a goal was first missed, if that can be told from what it says."""
    tree = ast.parse(expect, mode="eval").body
    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
    if len(calls) != 1:
        return end
    words = [a.value for a in calls[0].args if isinstance(a, ast.Constant)]
    name = calls[0].func.id
    try:
        if name == "hits":
            _, when, _ = reader.hits(*words)
            return when or end
        if name == "at" and isinstance(words[0], (int, float)):
            return float(words[0])
        if name in ("lowest", "highest") and len(words) == 1 and isinstance(tree, ast.Compare) and len(tree.ops) == 1:
            level = next(x for x in (tree.left, *tree.comparators) if x is not calls[0])
            when = reader.line(words[0]).first(float(evaluate(ast.unparse(level), params, {})))
            return end if when is None else float(when)
    except (CommandError, ExprError, IndexError, StopIteration, TypeError, ValueError):
        pass
    return end


# ---- the lines of every run, for laying what was measured over them. Its film is too large to keep.

def measurable(data: dict, result: dict) -> list[str]:
    """What people measure first: the way and speed of the largest part of everything that moves by itself, and what its batteries give."""
    from .mech.model import Model
    comps, tied = Model.of(Design.from_data(data)).components, {}

    def top(c):
        while tied.get(c, c) != c:
            c = tied[c]
        return c
    for j in data["assembly"]["joints"].values():
        a, b = (str(j.get(e, "")).partition(".")[0] for e in "ab")
        if a in comps and b in comps:
            tied[top(a)] = top(b)
    alone = {}
    for c in result.get("frames") or {}:
        if c in comps:
            alone.setdefault(top(c), []).append(c)
    size = lambda c: comps[c].built.solid.volume
    large = sorted((max(them, key=size) for them in alone.values()), key=size, reverse=True)[:LARGEST]
    cells = (result.get("signals") or {}).get("charge", {})
    return [*(f"{q}({c})" for c in large for q in runs.MOVES), *(f"{q}({ref})" for ref in cells for q in ("charge", "V", "I"))]


def _also(folder) -> list[str]:
    try:
        return json.loads((Path(folder) / "also.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _keep_lines(folder, n: int, reader, names: list[str]):
    about, arrays = [], {}
    for name in dict.fromkeys(names):
        try:
            q = reader.line(name)
            x, y = q.curve()
        except CommandError as e:
            about.append([name, None, str(e)])
            continue
        arrays |= {f"x{len(about)}": x.astype(np.float32), f"y{len(about)}": np.asarray(y, np.float32)}
        about.append([name, q.unit, ""])
    body = io.BytesIO()
    np.savez_compressed(body, about=np.frombuffer(json.dumps(about).encode(), np.uint8), **arrays)
    where = Path(folder) / "lines"
    where.mkdir(parents=True, exist_ok=True)
    runs._write(where / f"{n:05d}.npz", body.getvalue())


@functools.lru_cache(2000)
def _lines(path: str, stamp: int) -> dict[str, runs.Line | str]:
    with np.load(path, allow_pickle=False) as z:
        return {name: wrong or runs.Line(name, unit, z[f"x{i}"], z[f"y{i}"]) for i, (name, unit, wrong) in enumerate(json.loads(bytes(z["about"])))}


def lines(folder, n: int) -> dict[str, runs.Line | str]:
    """What was kept of a run: each quantity as a line, or why it can't be read."""
    f = Path(folder) / "lines" / f"{n:05d}.npz"
    try:
        return _lines(str(f), f.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError):
        return {}


def unread(folder, names: list[str]) -> list[int]:
    """The runs of which these quantities weren't kept."""
    return [r["n"] for r in rows(folder) if "refused" not in r and not set(names) <= set(lines(folder, r["n"]))]


def reread(folder, names: list[str], processes: int | None = None, python: str | None = None):
    """Work out these quantities for every run. The runs come out as they did, so only those whose film is gone are simulated again."""
    folder = Path(folder)
    if left := unread(folder, names):
        runs._write(folder / "also.json", json.dumps(list(dict.fromkeys([*_also(folder), *names]))).encode())
        _share_out(folder, left, lambda n, fine: jobs.doing(f"{len(unread(folder, names))} runs left to read again"), processes, python, "again")
        if left := unread(folder, names):
            raise CommandError(f"{len(left)} of the runs couldn't be done again; try them again with atlas_trials")


def _read_again(folder, n: int):
    where = _film(folder, n)
    if not where.is_dir():
        return one(folder, n)
    _keep_lines(folder, n, runs.reader(where, 1), [*lines(folder, n), *_also(folder)])


# ---- running them

class _Worker(threading.Thread):
    """Works runs out one after another in a program of its own, so that what one has built serves the next. If it dies, that run is lost and another program goes on."""

    def __init__(self, folder: Path, todo: queue.SimpleQueue, done, python: str, stop: threading.Event, how: str = ""):
        super().__init__(daemon=True)
        self.folder, self.todo, self.done, self.python, self.stopped, self.how, self.p = folder, todo, done, python, stop, how, None

    def run(self):
        while not self.stopped.is_set():
            try:
                n = self.todo.get_nowait()
            except queue.Empty:
                break
            said = self._ask(n)
            if self.stopped.is_set():
                break
            self.done(n, said)
        self.close()

    def _ask(self, n: int) -> bool:
        if self.p is None:
            env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8", "OPENBLAS_NUM_THREADS": "2"}
            self.log = open(self.folder / f"worker_{self.ident}.txt", "w+", encoding="utf-8", errors="replace")
            self.p = bound.to_me(subprocess.Popen([self.python, "-m", "atlas.trials", str(self.folder)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
        try:
            self.p.stdin.write(f"{n} {self.how}\n")
            self.p.stdin.flush()
            while line := self.p.stdout.readline():
                if line.strip() == f"done {n}":
                    return True
        except OSError:
            pass
        self.p.wait()
        self.log.seek(0)
        last = (self.log.read().strip().splitlines() or [""])[-1]
        self.close()
        if not self.stopped.is_set() and not self.how:
            runs._write(self.folder / "rows" / f"{n:05d}.json", json.dumps({"n": n, "values": {}, "refused": f"the simulation stopped by itself. {last}", "died": True}).encode())
        return False

    def close(self):
        if self.p is None:
            return
        if self.p.poll() is None:
            self.p.kill() if self.stopped.is_set() else self.p.stdin.close()
            self.p.wait()
        self.log.close()
        Path(self.log.name).unlink(missing_ok=True)
        self.p = None


def run(root, design, ask: dict, count: int = 50, expect=(), only_goals=False, movement: str = "", processes: int | None = None, python: str | None = None) -> dict:
    """Do these runs, going on from the ones that are there. count: how many there should be in all. Returns the set."""
    count = int(real(count, "runs", least=1, most=MOST))
    s = plan(root, design, ask, expect, only_goals, movement)
    folder = home(root) / s["mark"]
    (folder / "rows").mkdir(parents=True, exist_ok=True)
    if not (folder / "set.json").exists():
        runs._write(folder / "set.json", json.dumps({**s, "data": {k: v for k, v in design.data.items() if k != "rev"}}, default=float).encode())
    runs._write(folder / "aim.json", json.dumps({"count": count}).encode())
    _forget_old(root)
    have = {r["n"] for r in rows(folder) if not r.get("died")}
    left = [n for n in range(count + 1) if n not in have]
    if left and motion.wanted(design.data) and ask.get("circuit", True):
        programs.loaded(Circuit(design.data))       # once, so that the runs don't all compile the same program, or all ask whether it may run
    wrong = []

    def done(n, fine):
        _tidy(folder)
        if n == 0 and (r := row(folder, 0)) and "refused" in r:
            wrong.append(r["refused"])
        return not wrong
    _share_out(folder, left, done, processes, python)
    if wrong or "refused" in (first := row(folder, 0) or {}):
        shutil.rmtree(folder, ignore_errors=True)
        raise CommandError(wrong[0] if wrong else first["refused"])
    return {**s, "folder": str(folder)}


def _share_out(folder: Path, left: list[int], done, processes: int | None, python: str | None, how: str = ""):
    """Do these runs, a few at a time. done(n, fine) is called after each, and stops it all by returning False. how: "again" to only read what is missing, "keep" to keep the films."""
    import psutil
    stop, todo = threading.Event(), queue.SimpleQueue()
    for n in left:
        todo.put(n)

    def after(n, fine):
        if done(n, fine) is False:
            stop.set()
    fit = int(psutil.virtual_memory().available / 2 ** 30 / ROOM)
    team = [_Worker(folder, todo, after, python or sys.executable, stop, how) for _ in range(min(processes or max(1, min(4, (os.cpu_count() or 4) // 3, fit)), len(left)))]
    for w in team:
        w.start()
    try:
        while any(w.is_alive() for w in team):
            time.sleep(.1)
            if stop.is_set():
                for w in team:
                    if w.p and w.p.poll() is None:
                        w.p.kill()
    finally:
        stop.set()
        for w in team:
            w.join(10)


_tidying = threading.Lock()


def _tidy(folder: Path):
    """Keep the films of a few runs that failed, some of each way to fail."""
    with _tidying:
        films = {int(f.name) for f in (folder / "films").glob("[0-9]*")}
        seen, kept = {}, 0
        for r in rows(folder):
            if r["n"] not in films or not r["n"] or "refused" in r:
                continue
            why = tuple(w[2] for w in r["wrong"])
            seen[why] = seen.get(why, 0) + 1
            kept += 1
            if kept > FILMS and seen[why] > 2:
                shutil.rmtree(_film(folder, r["n"]), ignore_errors=True)
                kept -= 1


def _forget_old(root):
    for f in every(root)[SETS:]:
        shutil.rmtree(f, ignore_errors=True)


def every(root) -> list[Path]:
    """The folder of each set of runs, the newest first."""
    found = [(f.stat().st_mtime, f.parent) for f in home(root).glob("*/aim.json") if (f.parent / "set.json").exists()]
    return [f for _, f in sorted(found, reverse=True)]


@functools.lru_cache(20000)
def _row(path: str, stamp: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def row(folder, n: int) -> dict | None:
    f = Path(folder) / "rows" / f"{n:05d}.json"
    try:
        return _row(str(f), f.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


def rows(folder) -> list[dict]:
    return [r for f in sorted((Path(folder) / "rows").glob("[0-9]*.json")) if f.stem.isdigit() and (r := row(folder, int(f.stem)))]


# ---- what they say together

def likely(good: int, of: int) -> tuple[float, float]:
    """Between what the true share lies, 19 times out of 20 (Wilson's interval)."""
    if not of:
        return 0.0, 1.0
    z, p = 1.96, good / of
    middle, half = (p + z * z / 2 / of) / (1 + z * z / of), z / (1 + z * z / of) * math.sqrt(p * (1 - p) / of + z * z / 4 / of / of)
    return max(middle - half, 0.0) if good else 0.0, min(middle + half, 1.0) if good < of else 1.0


def standing(folder) -> dict:
    """What the runs of a set say: how often it works, what goes wrong first, which values decide it, and how far each number that a goal is about spreads."""
    s, all_ = _set(str(folder)), rows(folder)
    drawn_, got = next((r for r in all_ if r["n"] == 0), None), [r for r in all_ if r["n"] and "refused" not in r]
    lost = [r for r in all_ if r["n"] and "refused" in r]
    good = sum(r["ok"] for r in got)
    always = _always(got)
    fails = {r["n"]: [w for w in r["wrong"] if w[2] not in always] for r in got}
    bad = [r for r in got if fails[r["n"]]]
    try:
        aim = json.loads((Path(folder) / "aim.json").read_text(encoding="utf-8"))["count"]
    except (OSError, ValueError, KeyError):
        aim = len(got)
    ways = {}
    for r in bad:
        t, text, why = fails[r["n"]][0]
        ways.setdefault(why, []).append((t, r["n"], text))
    first = []
    for why, them in sorted(ways.items(), key=lambda x: -len(x[1])):
        times = sorted(t for t, *_ in them)
        shown = next((x for x in them if _film(folder, x[1]).is_dir()), them[0])
        first.append({"what": why, "text": shown[2], "count": len(them), "at": times[len(times) // 2], "run": shown[1], "runs": [n for _, n, _ in them]})
    return {"set": s, "folder": str(folder), "drawn": drawn_, "done": len(got), "aim": aim, "good": good, "likely": likely(good, len(got)), "first": first,
            "always": [next(w[1] for w in got[0]["wrong"] if w[2] == k) for k in always], "apart": len(got) - len(bad), "lost": lost,
            "decides": _decides(s, got, np.array([not fails[r["n"]] for r in got], bool)), "numbers": _numbers(s, got, drawn_), "films": sorted(int(f.name) for f in (Path(folder) / "films").glob("[0-9]*"))}


def _varied(s: dict, got: list[dict]) -> list[tuple[dict, np.ndarray]]:
    out = []
    for u in s["vary"]:
        if u["low"] < u["high"]:
            out.append((u, np.array([r["values"].get(u["key"], np.nan) for r in got])))
    return out


def _always(got: list[dict]) -> list[str]:
    """What goes wrong in every run. It says something about the design, and would hide all else that varies."""
    if len(got) < 3:
        return []
    kinds = [{w[2] for w in r["wrong"]} for r in got]
    return [w[2] for w in got[0]["wrong"] if all(w[2] in k for k in kinds)]


def _decides(s: dict, got: list[dict], ok) -> list[dict]:
    """The values that differ between the runs that work and those that fail by more than chance explains, counting that many were looked at."""
    from scipy.stats import mannwhitneyu
    if min(ok.sum(), (~ok).sum()) < 3:
        return []
    out, vary = [], _varied(s, got)
    for u, x in vary:
        middle = (u["low"] + u["high"]) / 2
        for how, y in (("", x), ("ends", np.abs(x - middle))):
            p = mannwhitneyu(y[ok], y[~ok]).pvalue * 2 * len(vary)
            if p < .05:
                out.append({"key": u["key"], "label": u["label"], "p": float(p), "how": how, "text": _thirds(u, x, ok, how)})
    best = {}
    for d in sorted(out, key=lambda d: d["p"]):
        best.setdefault(d["key"], d)
    return list(best.values())[:5]


def _thirds(u: dict, x, ok, how: str) -> str:
    a, b = np.quantile(x, (1 / 3, 2 / 3))
    fails = lambda mine: f"{int((mine & ~ok).sum())} of {int(mine.sum())}"
    a_, b_ = (between_words(u["unit"], v, v).removeprefix("always ") for v in (a, b))
    if how:
        return f"{u['label']}: fails in {fails((x <= a) | (x >= b))} runs below {a_} or above {b_}, and in {fails((x > a) & (x < b))} between"
    return f"{u['label']}: fails in {fails(x <= a)} runs below {a_}, and in {fails(x >= b)} above {b_}"


def _numbers(s: dict, got: list[dict], drawn_: dict | None) -> list[dict]:
    """Each number that the goals read: as drawn, in 9 of 10 runs, at worst, and what moves it most."""
    from scipy.stats import spearmanr
    out, vary = [], _varied(s, got)
    for name in dict.fromkeys(k for r in got for k in r.get("found", {})):
        have = [i for i, r in enumerate(got) if name in r.get("found", {}) and r["found"][name][0] is not None and math.isfinite(r["found"][name][0])]
        if len(have) < 3:
            continue
        y, unit = np.array([got[i]["found"][name][0] for i in have]), got[have[0]]["found"][name][1]
        by = []
        if len(have) >= 10 and np.ptp(y) > 0:
            for u, x in vary:
                r, p = spearmanr(x[have], y)
                if p * len(vary) < .05:
                    by.append((abs(float(r)), u["label"], "more" if r > 0 else "less"))
        now = (drawn_ or {}).get("found", {}).get(name)
        out.append({"name": name, "unit": unit, "drawn": now[0] if now else None, "nine": [float(v) for v in np.percentile(y, (5, 95))], "ends": [float(y.min()), float(y.max())], "by": sorted(by, reverse=True)[:3]})
    return out


def percent(v: float) -> str:
    return f"{math.floor(v * 100 + .5)}%"


def headline(r: dict) -> str:
    n, good, (low, high) = r["done"], r["good"], r["likely"]
    if not n:
        return "No run is done yet"
    if good == n:
        return f"It works in all {n} runs" if n > 1 else "It works in the one run so far"
    return f"It works in {good} of {n} runs ({percent(good / n)})" if good else f"It works in none of the {n} runs" if n > 1 else "It fails in the one run so far"


def doubt(r: dict) -> str:
    """How sure the share is with this many runs, apart from what goes wrong in all of them."""
    if not r["done"]:
        return ""
    good = r["apart"] if r["always"] else r["good"]
    low, high = likely(good, r["done"])
    if good == r["done"]:
        return f"With this many runs, it could still fail up to {percent(1 - low)} of the time"
    if not good:
        return f"With this many runs, it could still work up to {percent(high)} of the time"
    return f"With this many runs, the true share lies between {percent(low)} and {percent(high)}"


def moment(t: float, seconds: float | None = None) -> str:
    return "at the end" if seconds is not None and t >= seconds - 1e-6 else f"{fmt(t, 's')} in"


def words(r: dict, old: bool = False) -> list[str]:
    s, out = r["set"], []
    sure = f" {doubt(r)}." if r["done"] else ""
    out.append(headline(r) + "." + sure * (not r["always"]))
    if r["always"]:
        out += ["In every run:", *(f"  {t.rstrip('.')}" for t in r["always"]), f"Apart from that, it works in {r['apart']} of {r['done']} ({percent(r['apart'] / r['done'])}).{sure}"]
    if old:
        out.append("The design or the ranges have changed since then, so run it again before you rely on this.")
    if r["done"] < r["aim"]:
        out.append(f"{r['done']} of {r['aim']} runs are done.")
    if d := r["drawn"]:
        out.append("As drawn, with every value at its usual, it works." if d["ok"] else f"Even as drawn it fails: {d['wrong'][0][1].rstrip('.')}.")
    if r["first"]:
        out.append("What else goes wrong first:" if r["always"] else "What goes wrong first:")
        out += [f"  in {w['count']} run{'s' * (w['count'] > 1)}, typically {fmt(w['at'], 's')} in: {w['text'].rstrip('.')} (run {w['run']})" for w in r["first"][:8]]
        if len(r["first"]) > 8:
            out.append(f"  and {len(r['first']) - 8} other ways")
        out += ["What decides it:", *(f"  {d['text']}" for d in r["decides"])] if r["decides"] else ["No single value explains the failures" + (" yet. More runs may show one." if r["done"] < 100 else ".")]
    for x in r["numbers"]:
        say = lambda v: runs.say(v, x["unit"])
        out.append(spread(x) + ("" if x["ends"][0] == x["ends"][1] else f", {say(x['ends'][0])} to {say(x['ends'][1])} in all") + (f", {say(x['drawn'])} as drawn" if x["drawn"] is not None else "") +
                   (f". It follows the {in_words([n for _, n, _ in x['by']])} most" if x["by"] else "") + ".")
    if r["lost"]:
        out.append(f"{len(r['lost'])} run{'s' * (len(r['lost']) > 1)} couldn't be worked out and don't count: {r['lost'][0]['refused']}")
    if not s["want"]:
        out.append("No goal is about this movement, so a run only fails when something breaks, tips, falls or goes over a limit. Say what it has to do with a goal.")
    return out


def spread(x: dict) -> str:
    """How far a number goes in most runs."""
    a, b = (runs.say(v, x["unit"]) for v in x["nine"])
    return f"{x['name'][:1].upper() + x['name'][1:]}: " + (f"{a} in every run" if x["ends"][0] == x["ends"][1] else f"{a} to {b} in 9 of 10 runs")


def varies(s: dict) -> list[str]:
    """What differs from run to run, in lines."""
    out = [f"{u['key']}, {u['label']}: {between_words(u['unit'], u['low'], u['high'])}. {u['why'][:1].upper() + u['why'][1:]}{' (you set this)' if u['own'] else ''}." for u in s["vary"] if not u["many"]]
    for why, them in together(s["vary"]).items():
        names = [u["key"] for u in them]
        out.append(f"{', '.join(names[:12]) + f' and {len(names) - 12} more' if len(names) > 12 else in_words(names)}, each by itself: {share(them[0])}. {why[:1].upper() + why[1:]}.")
    return out


def together(vary: list[dict]) -> dict[str, list[dict]]:
    """Those of which there are many alike, by why they vary."""
    out = {}
    for u in vary:
        if u["many"]:
            out.setdefault(u["why"], []).append(u)
    return out


def share(u: dict) -> str:
    """A range as a share of the usual."""
    a, b = (u[k] / u["usual"] * 100 - 100 for k in ("low", "high"))
    return f"±{b:.3g}%" if abs(a + b) < 1e-6 else f"{a:+.3g}% to {b:+.3g}%"


def about(r: dict, n: int, most: int | None = None) -> list[str]:
    """One run: what it was given, no more values than most, and what came of it."""
    x = next((x for x in [r["drawn"], *rows(r["folder"])] if x and x["n"] == n), None)
    if x is None:
        raise CommandError(f"there is no run {n}; there are {r['done']}, and 0 is the design as drawn")
    if "refused" in x:
        return [f"Run {n} couldn't be worked out: {x['refused']}"]
    by = {u["key"]: u for u in r["set"]["vary"]}
    far = lambda k: abs(x["values"][k] - (by[k]["low"] + by[k]["high"]) / 2) / max(by[k]["high"] - by[k]["low"], 1e-12)
    given = [f"{by[k]['label']} {between_words(by[k]['unit'], x['values'][k], x['values'][k]).removeprefix('always ')}" for k in sorted(x["values"], key=far, reverse=True) if not by[k]["many"]]
    return [f"Run {n} works." if x["ok"] else f"Run {n} fails:", *(f"  {moment(t, x['seconds'])}: {text}" for t, text, _ in x["wrong"]), f"Its values, the most unusual first: {'; '.join(given[:most])}{f'; and {len(given) - most} more' if most and len(given) > most else ''}." if given else "Every value is at its usual."]


def film(r: dict, n: int, make: bool = False) -> Path | None:
    """Where the film of a run is, if it is kept. make: work it out again if not."""
    where = _film(r["folder"], n)
    if not where.is_dir() and make:
        one(r["folder"], n, keep=True)
    return where if where.is_dir() else None


def films(folder, which: list[int], processes: int | None = None, python: str | None = None):
    """Simulate these runs again, a few at a time, and keep their films."""
    _share_out(Path(folder), which, lambda n, fine: None, processes, python, "keep")


def show(root, data: dict, r: dict, n: int, make: bool = False) -> bool:
    """Put a run on the graphs and in the 3D view, as if the design had just been simulated. False if its film is gone or the design has changed."""
    if r["set"]["print"] != motion.fingerprint(data) or (where := film(r, n, make)) is None:
        return False
    runs.show(root, where, data)
    return True


def main():
    folder = sys.argv[1]
    for line in sys.stdin:
        n, again = int(line.split()[0]), "again" in line
        try:
            _read_again(folder, n) if again else one(folder, n, keep="keep" in line)
        except Exception as e:
            traceback.print_exc()
            if not again and "keep" not in line:
                runs._write(Path(folder) / "rows" / f"{n:05d}.json", json.dumps({"n": n, "values": {}, "refused": f"something in Colosseum went wrong: {e}", "died": True}).encode())
        print(f"done {n}", flush=True)


if __name__ == "__main__":
    main()
