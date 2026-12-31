"""A second opinion on a movement: MuJoCo does what Atlas did with the exported files, and Atlas says how far apart the two are and what makes the difference."""
from __future__ import annotations

import copy
import functools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import jobs, robot, runs, training
from .doc import CommandError, Design
from .episodes import Commands, movement
from .elec.circuit import Circuit
from .elec.library import in_words
from .mech import wired
from .mech.motion import _turn, solid_of

FOLDER, NAME, CHOSEN = "second", "check", "mujoco_python.txt"
OFF = 1e-3              # m or rad that the start may differ
BOUNCES = .3            # m/s from which a hit can throw something back
SAME = .2               # what changes the gap by less than this share of it doesn't explain it
HOW_TO = "MuJoCo isn't in any Python that Colosseum knows. Install it with: pip install mujoco. Then give the path of that python.exe once"


# ---- a Python with MuJoCo

def _chosen() -> Path:
    return Path(os.environ.get("ATLAS_HOME") or Path.home() / "Documents" / "Atlas") / ".atlas" / CHOSEN


@functools.lru_cache(32)
def _has(exe: str) -> bool:
    try:
        return subprocess.run([exe, "-I", "-c", "import mujoco, numpy"], capture_output=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def python(given: str = "") -> str:
    """A Python that has MuJoCo. One that is given is remembered."""
    if given := str(given or "").strip().strip('"'):
        exe = Path(given) / "python.exe" if Path(given).is_dir() else Path(given)
        if not exe.is_file():
            raise CommandError(f"there is no {exe}")
        _has.cache_clear()
        if not _has(str(exe)):
            raise CommandError(f"{exe} has no MuJoCo, or isn't Python. Install it there with: \"{exe}\" -m pip install mujoco")
        _chosen().parent.mkdir(parents=True, exist_ok=True)
        _chosen().write_text(str(exe), encoding="utf-8")
        return str(exe)
    try:
        kept = _chosen().read_text(encoding="utf-8").strip()
    except OSError:
        kept = ""
    for exe in (os.environ.get("ATLAS_MUJOCO_PYTHON"), kept, shutil.which("python"), shutil.which("python3"), sys.executable):
        if exe and "WindowsApps" not in exe and Path(exe).is_file() and _has(exe):
            return exe
    raise CommandError(HOW_TO)


# ---- what to do there

def undriven(data: dict, drive: dict) -> Design:
    """The design as it was simulated, less the motors that a plan took the place of."""
    data = copy.deepcopy(data)
    for j in drive:
        for ref in [r for x, r, _ in wired.links(data) if x == j and wired.kind_of(Circuit(data).devices.get(r)) in ("MOTOR", "SERVO")]:
            data["assembly"]["joints"][j]["wired"].pop(ref)
    return Design.from_data(data)


class _Moves:
    """What moved each joint in Atlas, as something that MuJoCo can do too."""

    def __init__(self, read: runs.Reader, until: float):
        self.read, self.ask, self.data, self.followed = read, read.facts["ask"], read.more["data"], []
        self.at = np.array(read.more["at"], float)
        self.told, self.steps, self.drive = Commands(read), np.arange(0, until + .001, .001), self.ask.get("drive") or {}
        self.powered = bool(self.told.wired)

    def design(self) -> Design:
        return undriven(self.data, self.drive)

    def of(self, a) -> tuple[str, dict | str] | None:
        """How to move an axis: with its actuator, or by holding it to a path."""
        size, plan = (.001 if a.slides else math.radians(1)), self.drive.get(a.joint)
        motor = a.motor[1] if a.motor and not a.follows else None
        if a.joint in (self.ask.get("jam") or {}) or isinstance(plan, dict):
            return self._as_atlas(a, size)
        if plan == "loose":
            return (motor, "off") if motor else None
        if plan:
            t, y = np.array(plan, float).T
            if a.most is None:
                return a.name, {"hold": True, "t": t.tolist(), "to": (y * size).tolist()}
            return a.name, {"most": a.most, "off": motor, "t": t.tolist(), "to": (y * size).tolist()}
        if motor is None:
            return None
        if a.motor[0] == "ideal":
            return a.name, {"most": a.most, "off": motor, "t": [0.0], "to": [a.rest]}
        if not self.powered:
            return motor, "off"
        if a.motor[0] == "servo":
            goal = self.told.goal(motor, a.joint, self.steps)
            return self._as_atlas(a, size) if goal is None else (motor, {"t": self.steps.tolist(), "to": (goal * size).tolist()})
        return motor, {"t": (self.steps + .0005).tolist(), "volts": self.told.volts(motor, self.steps).tolist()}

    def _as_atlas(self, a, size: float):
        self.followed.append(a.joint)
        return a.name, {"hold": True, "t": self.at.tolist(), "to": (np.array(self.read.more["joints"][a.joint][1], float) * size).tolist()}


def _refuse(ask: dict):
    if (ask.get("drops") or 1) > 1 or ask.get("land", "as it is") != "as it is":
        raise CommandError("MuJoCo can only do one drop, as the design stands. Simulate that first")
    if any((ask.get("other") or {}).values()):
        raise CommandError("this run had other values than the design. Simulate the design itself first")


def job(root, n: int, folder: Path, tell) -> tuple[runs.Reader, robot.Robot, dict]:
    """Export the design of a run and write down what was done to it and where everything went."""
    was = runs.reader(root, n)
    _refuse(was.facts.get("ask") or {})
    read = movement(root, was, tell)
    ask, more = read.facts["ask"], read.more
    given = [c[0] for c in _breaks(read)]
    at = np.array(more["at"], float)
    until = min([float(at[-1]), *given])
    keep = at <= until + 1e-9
    if keep.sum() < 3:
        raise CommandError("something gives way right at the start, and nothing breaks in MuJoCo, so there is nothing to compare")
    moves = _Moves(read, until)
    r, _ = robot.export(moves.design(), folder, apart=True, free=ask.get("free") or [], held=False if ask.get("release") or ask.get("lift") else None, name=NAME)
    place, up = r.place, np.array([0, 0, r.lift])
    watch, of = {}, {c: k for k in r.links for c in k.members}
    for k in r.links:
        c = next((c for c in k.members if c in more["frames"]), None)
        if c is None:
            continue
        comp, rows = r.model.components[c], np.array([more["frames"][c][i] for i in np.flatnonzero(keep)], float)
        R, centre = _turn(rows[:, 3:]), solid_of(comp).centre
        P, B = robot._metres(comp.loc), robot._back(k.at) @ robot._metres(comp.loc)
        path = np.column_stack([rows[:, :3] / 1000 + R @ centre + up, R.reshape(-1, 9)])
        start = P[:3, :3] @ centre + P[:3, 3] + up + [0, 0, (ask.get("lift") or 0) / 1000]
        if np.linalg.norm(path[0, :3] - start) > OFF or np.abs(R[0] - P[:3, :3]).max() > OFF:
            raise CommandError(f"{c} doesn't start where the design has it, which the files can't do")
        watch[c] = {"body": k.name, "at": (B[:3, :3] @ centre + B[:3, 3]).tolist(), "turn": B[:3, :3].ravel().tolist(), "path": path.round(9).tolist()}
    things = _things(place, more, keep, up) if place else {}
    axes = {a.name: a for e in (*r.joints, *robot._closing(r)) for a in e.axes if a.name == training._plain_name(r, a)}
    commands = dict(c for a in axes.values() if (c := moves.of(a)))
    pushes = []
    for p in ask.get("push") or []:
        if p["on"] not in of:
            raise CommandError(f"{p['on']} is pushed, but it isn't joined to the robot")
        pushes.append({"on": of[p["on"]].name, "at": of[p["on"]].centre.tolist(), "force": p["force"], "from": p.get("from", 0), "to": p.get("to", until + 1)})
    throw = {}
    for c, v in (ask.get("throw") or {}).items():
        if c not in of or len(r.links) > 1:
            raise CommandError("MuJoCo can only throw a robot whose parts are all fixed together")
        v = {"speed": v} if isinstance(v, (list, tuple)) else v
        throw[of[c].name] = [v.get("speed", [0, 0, 0]), v.get("spin", [0, 0, 0])]
    todo = {"scene": f"../mjcf/{r.name}{'_in_room' if place else ''}.xml", "about": f"Run {read.facts['run']} of {read.more['data']['name']}, {runs.called(read.facts)}.", "loose": [k.name for k in (r.links[0], *r.beside) if k.name not in r.still], "lift": (ask.get("lift") or 0) / 1000,
            "times": at[keep].tolist(), "watch": {**watch, **things}, "joints": {n: {"slides": a.slides, "path": (np.array(more["joints"][a.joint][1], float)[keep] * (.001 if a.slides else math.radians(1))).tolist()} for n, a in axes.items() if a.joint in more["joints"]},
            "commands": commands, "push": pushes, "throw": throw, "rests": (place or r.plain).rests}
    train = folder / r.name / "train"
    (train / "atlas_run.json").write_text(json.dumps(todo), encoding="utf-8")
    shutil.copyfile(training.KIT / "replay.py", train / "replay.py")
    r.notes = _notes(read, r, moves, given, until, more, watch)
    if read is not was:
        r.notes.insert(0, f"Run {was.facts['run']} was from an older version of Colosseum, so it was simulated again and kept as run {read.facts['run']}.")
    return read, r, todo


def _breaks(read) -> list[tuple[float, str]]:
    """When something broke, bent or came loose, and what."""
    return sorted((e["t"], e.get("part", "")) for e in read.more.get("events") or [])


def _things(place, more: dict, keep, up) -> dict:
    """The things in the room that can be pushed, also those that didn't move."""
    out, n = {}, int(keep.sum())
    T = np.array(more["room"]["at"], float) if more.get("room") else None
    for k, body in place.bodies.items():
        x = place.room.loose(k)
        if rows := (more.get("room") or {}).get("things", {}).get(k):
            rows = np.array(rows, float)[keep]
            R, p = _turn(rows[:, 3:]), rows[:, :3] / 1000
        else:
            R, p = np.repeat(place.T[None, :3, :3], n, 0), np.repeat((place.T[:3, 3] - up)[None], n, 0)
        out[k] = {"body": body, "at": [0, 0, 0], "turn": x.axes.T.ravel().tolist(), "path": np.column_stack([p + R @ x.centre + up, R.reshape(-1, 9)]).round(9).tolist()}
    return out


def _notes(read, r, moves, given, until, more, watch) -> list[str]:
    out = []
    if given:
        out.append(f"Something gives way after {until:.3g} s in Colosseum. Nothing does in MuJoCo, so only the time before it is compared.")
    if moves.followed:
        out.append(f"{in_words(moves.followed)} {'moves' if len(moves.followed) == 1 else 'move'} in MuJoCo exactly as in Colosseum, because a formula or a jam decided that, or a servo that never got a pulse. So this checks what the rest does, not {'that joint' if len(moves.followed) == 1 else 'those joints'}.")
    fast = max((h[3] for h in more.get("hits") or [] if h[4] <= until), default=0)
    if fast > BOUNCES:
        out.append(f"Things hit each other at up to {fast:.2g} m/s. How much that bounces isn't in the MuJoCo file, so after a hit they go different ways.")
    if alone := sorted(set(more["frames"]) - {c for k in r.links for c in k.members} - set(watch)):
        out.append(f"{training._few(alone)} {'is' if len(alone) == 1 else 'are'} not in MuJoCo, because nothing joins {'it' if len(alone) == 1 else 'them'} to the robot.")
    return out + r.lost


# ---- doing it

def check(root, n: int = 0, exe: str = "", tell=None) -> dict:
    """Do a run again in MuJoCo and compare. Kept in the design's folder, with everything that is needed to do it by hand."""
    exe, folder, tell = python(exe), Path(root) / ".atlas" / FOLDER, tell or (lambda text: None)
    folder.mkdir(parents=True, exist_ok=True)
    read, r, todo = job(root, n, folder, tell)
    train = folder / r.name / "train"
    got = _replayed(exe, train, todo["times"][-1], tell)
    out = {"run": read.facts["run"], "called": runs.called(read.facts), "print": read.facts["print"], "time": time.time(), "seconds": todo["times"][-1], "version": got[""]["version"], "gaps": got[""]["gaps"], "tries": {k: got[k]["gaps"] for k in TRIES}, "warnings": got[""]["warnings"], "notes": r.notes, "base": next(iter(todo["watch"]), ""), "folder": str(folder / r.name)}
    runs._write(result(root), json.dumps(out).encode())
    return out


def _replayed(exe: str, train: Path, until: float, tell) -> dict[str, dict]:
    """The movement in MuJoCo, and again with each thing changed, a few at a time. As long as it takes."""
    begun, far, team = time.time(), dict.fromkeys(["", *TRIES], 0.0), []

    def one(change: str) -> dict:
        out = train / f"mujoco_run{'_' * bool(change)}{change}.json"
        p = subprocess.Popen([exe, "-I", str(train / "replay.py"), str(train / "atlas_run.json"), str(out), change], cwd=train, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        team.append(p)
        said = ""
        for line in p.stdout:
            if line.startswith("at "):
                far[change] = float(line[3:]) / until
                done = sum(far.values()) / len(far)
                tell(f"In MuJoCo, {done * 100:.0f}% done" + (f", about {jobs.long((time.time() - begun) * (1 - done) / done)} left" if done > .02 else ""))
            else:
                said = line.strip() or said
        if p.wait():
            raise CommandError(f"MuJoCo couldn't do it: {said or 'it said nothing'}")
        return json.loads(out.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max(1, min(len(far), (os.cpu_count() or 4) // 3))) as pool:
        work = {k: pool.submit(one, k) for k in far}
        try:
            for w in as_completed(work.values()):
                w.result()
            return {k: w.result() for k, w in work.items()}
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            for p in team:
                p.kill()
            raise


def result(root) -> Path:
    return Path(root) / ".atlas" / FOLDER / "result.json"


def last(root) -> dict | None:
    try:
        return json.loads(result(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---- saying it

def headline(r: dict) -> str:
    g = _worst(r)
    if g is None:
        return "Nothing moves in it, so there is nothing to compare"
    return f"{g['name']} ends {_say(g['end'], g['unit'])} apart after {_say(g['went'], g['unit'])}{_share(g)}"


def _worst(r: dict) -> dict | None:
    """The part that ended furthest apart, or the joint if no part moved."""
    parts = [g for g in r["gaps"] if not g.get("joint") and (g["went"] > .5 or g["end"] > .5)]
    joints = [g for g in r["gaps"] if g.get("joint") and (g["went"] > .05 or g["end"] > .05)]
    return max(parts or joints, key=lambda g: g["end"], default=None)


def _midway(r: dict) -> dict | None:
    """The part that was furthest apart on the way, if the end hides that, as when everything comes back to where it began."""
    g = _worst(r)
    far = max((x for x in r["gaps"] if not x.get("joint")), key=lambda x: x["most"], default=None)
    return far if g and far and far["most"] > max(1, 2 * g["end"] if g["unit"] == far["unit"] else 1) else None


def _say(v: float, unit: str) -> str:
    return f"{v:.3g}{'°' if unit == '°' else ' ' + unit}"


def _share(g: dict) -> str:
    return f", {g['end'] / g['went'] * 100:.2g}%" if g["went"] > 1 else ""


def words(r: dict) -> list[str]:
    out = [f"MuJoCo {r['version']} against run {r['run']} in Colosseum, {r['called']}. {headline(r)}."]
    if g := _midway(r):
        more = sum(x["most"] > g["most"] / 2 for x in r["gaps"] if x["unit"] == g["unit"] and not x.get("joint")) - 1
        out.append(f"On the way they are further apart: {g['name']} by {_say(g['most'], g['unit'])}, {g['at']:.2g} s in" + (f", and {more} more by over half of that" if more > 0 else "") + ".")
    for g in sorted(r["gaps"], key=lambda g: (bool(g.get("joint")), -g["end"]))[:12]:
        out.append(f"  {g['name']}: {_say(g['net'], g['unit'])} from where it started in Colosseum and {_say(g['net_there'], g['unit'])} in MuJoCo. They end {_say(g['end'], g['unit'])} apart{_share(g)}, and are at most {_say(g['most'], g['unit'])} apart, {g['at']:.2g} s in." + (f" Turned {g['turned']:.2g}° apart." if g.get("turned", 0) > .05 else ""))
    if len(r["gaps"]) > 12:
        out.append(f"  and {len(r['gaps']) - 12} more")
    out += why(r)
    if r["warnings"]:
        out.append(f"MuJoCo warned about {in_words(r['warnings'])}, so don't rely on this.")
    return [*out, *r["notes"], "Neither is reality. Where both agree, a mistake in one of them is less likely. What they both get from the design, such as weights and grip, can still be wrong."]


TRIES = {"rests": "with the harder grip that things have until they slip, all the time", "hard": "with harder contacts, which sink in less", "steps": "with steps half as long"}


def why(r: dict) -> list[str]:
    """What makes the difference, by trying it: MuJoCo did it again with one thing changed at a time."""
    if (g := _worst(r)) is None:
        return []
    way = "most" if (far := _midway(r)) else "end"
    g = far or g
    out, small = [], g[way] < (.5 if g["unit"] == "mm" else .1)
    for k, said in TRIES.items():
        now = next((x[way] for x in r["tries"].get(k, []) if x["name"] == g["name"]), None)
        if now is not None and not small and abs(now - g[way]) > SAME * g[way]:
            out.append(f"  {said}: {_say(now, g['unit'])} apart{' at most' * bool(far)} instead of {_say(g[way], g['unit'])}")
    if out:
        return ["What moves them closer or further apart, tried one at a time in MuJoCo:", *out]
    return [] if small else ["The grip until things slip, how hard contacts are and shorter steps in MuJoCo change little about that. What is left is how each works out contacts, joints and motors."]
