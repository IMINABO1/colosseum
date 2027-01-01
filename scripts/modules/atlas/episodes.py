"""Simulated movements as a LeRobot dataset, version 3.0: what the joints and things did and what the motors were told, frame by frame. For training a policy, or for reading in any program that knows the format.

What is observed in a frame rests on nothing that came after it, because a robot can't know that either. The action of a frame is what the motors were told from then until the next one."""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np

from . import parquet, robot, runs, trials
from .doc import CommandError, Design, real
from .elec.library import in_words
from .export import publish
from .mech import wired
from .mech.motion import _quat, _turn, simulate
from .mech.motion import save as keep
from .mech.room import Room
from .mech.surroundings import surroundings
from .training import guessed

VERSION = "v3.0"
MARK = "atlas.json"     # says that a folder is one of these, so that it can be written anew
QUARTERS = (.01, .1, .5, .9, .99)
CHUNK = "chunk-000/file-000.parquet"
FILES = (f"data/{CHUNK}", f"meta/episodes/{CHUNK}", "meta/tasks.parquet", "meta/info.json", "meta/stats.json", f"meta/{MARK}")
ALIKE = 1e-5            # rad, m, V and so on that two movements may differ by and still be the same one
SAMPLED = 100           # pictures that the statistics of an episode's colours are taken from
AT_ONCE = 8         # tries whose films are on the disk together


class Commands:
    """What a run told each motor, from each frame to the next."""

    def __init__(self, read: runs.Reader):
        self.read, self.ask, self.data = read, read.facts["ask"], read.more["data"]
        self.drive, self.unled, self.pulsed = self.ask.get("drive") or {}, {}, set()
        self.wired = {j: (ref, wired.kind_of(read.ckt.devices.get(ref))) for j, ref, _ in wired.links(self.data) if j not in self.drive and wired.kind_of(read.ckt.devices.get(ref)) in ("MOTOR", "SERVO")} if self.ask.get("circuit", True) and read.more.get("signals") else {}

    def of(self, joint: str, slides: bool, times: np.ndarray) -> tuple[str, str, np.ndarray] | None:
        """What it was told, in what, and from each of these times on: a place to be in by the next one in m or rad, a speed, a torque or force, or volts. None if nothing drives it."""
        size, unit, plan = (.001 if slides else np.pi / 180), "m" if slides else "rad", self.drive.get(joint)
        if isinstance(plan, dict):
            way, sent = self.read.more["asked_for"][joint]
            since, asked = np.array(sent, float).T
            if way == "follow":
                return f"{joint}.target", unit, asked[np.maximum(np.searchsorted(since, _next(times) - 1e-6) - 1, 0)] * size
            return f"{joint}.{way}", {"speed": f"{unit}/s", "torque": "N m", "force": "N"}[way], _average(since, asked, times) * (size if way == "speed" else 1)
        if plan and plan != "loose":
            return f"{joint}.target", unit, np.interp(_next(times), *np.array(plan, float).T) * size
        ref, kind = self.wired.get(joint, (None, None))
        if kind == "MOTOR":
            return f"{joint}.volts", "V", self.volts(ref, times)
        if kind == "SERVO" and (goal := self.goal(ref, joint, times)) is not None:
            self.pulsed.add(joint)
            return f"{joint}.target", unit, goal * size
        return None

    def volts(self, ref: str, times: np.ndarray) -> np.ndarray:
        """The volts on a motor, on average from each time to the next, because a driver switches them fast."""
        plus, minus = next(m for m in self.read.ckt.devices[ref].model if m[0] == "MOTOR")[1:3]
        q = self.read.line(f"V({ref}.{plus}, {ref}.{minus})")
        ends = np.append(times, 2 * times[-1] - times[-2])
        sums = np.concatenate([[0], np.cumsum(np.diff(q.x) * (q.y[1:] + q.y[:-1]) / 2)])
        i, at = np.clip(np.searchsorted(q.x, ends, "right") - 1, 0, len(q.x) - 2), np.clip(ends, q.x[0], q.x[-1])
        ago, long = at - q.x[i], np.maximum(np.diff(q.x)[i], 1e-15)
        whole, took = np.diff(sums[i] + ago * (q.y[i] + (q.y[i + 1] - q.y[i]) * ago / long / 2)), np.diff(at)
        return np.where(took > 0, whole / np.maximum(took, 1e-15), q.y[-1])

    def goal(self, ref: str, joint: str, times: np.ndarray) -> np.ndarray | None:
        """Where a servo's pulses send it, in degrees or mm. Where it is, while it gets none, which is noted in unled. None if it never got any."""
        sent = (self.read.more.get("sent") or {}).get(ref) or []
        if all(goal is None for _, goal in sent):
            return None
        since, goals = np.array([t for t, _ in sent]), np.array([np.nan if g is None else g for _, g in sent])
        out = goals[np.maximum(np.searchsorted(since, times, "right") - 1, 0)]
        if n := int(np.isnan(out).sum()):
            self.unled[joint] = n
        return np.where(np.isnan(out), _felt(self.read, joint, times)[0], out)


def _next(times: np.ndarray) -> np.ndarray:
    return np.append(times[1:], 2 * times[-1] - times[-2])


def _average(since: np.ndarray, asked: np.ndarray, times: np.ndarray) -> np.ndarray:
    """What was asked for on average from each time to the next, where each value holds until another one comes."""
    ends = np.append(times, _next(times)[-1])
    sums = np.concatenate([[0], np.cumsum(np.diff(since) * asked[:-1])])
    i = np.maximum(np.searchsorted(since, ends + 1e-6) - 1, 0)
    return np.diff(sums[i] + (ends - since[i]) * asked[i]) / np.diff(ends)


# ---- what can be known at a moment

def _last(at: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The last moment that was kept, up to each time."""
    return np.maximum(np.searchsorted(at, times + 1e-6, "right") - 1, 0)


def _felt(read: runs.Reader, joint: str, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a joint is and how fast it goes, in degrees or mm: from the last moment that was kept, going on at the speed it had."""
    at, y, v = (np.array(x, float) for x in (read.more["at"], read.more["joints"][joint][1], read.more["speeds"][joint]))
    i = _last(at, times)
    return y[i] + v[i] * np.maximum(times - at[i], 0), v[i]


# ---- one run

def _base(read: runs.Reader) -> str | None:
    """The heaviest part that moves."""
    comps = read.model.components
    return max((c for c in read.more["frames"] if c in comps), key=lambda c: comps[c].mass, default=None)


def _placed(R: np.ndarray, p: np.ndarray, at: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Places over time as x y z in m and a quaternion w x y z, at other times: from the last moment that was kept, going on as it went since the one before."""
    from scipy.spatial.transform import Rotation
    turn, i = Rotation.from_matrix(R), _last(at, times)
    was = np.maximum(i - 1, 0)
    on = (np.maximum(times - at[i], 0) / np.where(i > was, at[i] - at[was], 1))[:, None]
    q = np.roll((turn[i] * Rotation.from_rotvec(on * (turn[was].inv() * turn[i]).as_rotvec())).as_quat(), 1, axis=1)
    q *= np.where(np.cumsum(np.concatenate([[q[0, 0] < 0], (q[1:] * q[:-1]).sum(1) < 0])) % 2, -1, 1)[:, None]
    return np.column_stack([p[i] + on * (p[i] - p[was]), q])


def _loose(read: runs.Reader, world: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """What can be pushed in the scanned room: how each has turned since the scan and where the middle of its weight is, in mm. world: from the design's axes to the ones wanted."""
    room, out = read.more.get("room"), {}
    if room:
        scan, n = Room.of(read.more["data"]), len(read.more["at"])
        for k in sorted(k for k, x in scan.things.items() if x.moves):
            rows = np.array(room["things"][k], float) if k in room["things"] else np.tile([*np.array(room["at"])[:3, 3], *_quat(np.array(room["at"])[:3, :3])], (n, 1))
            R = world[:3, :3] @ _turn(rows[:, 3:])
            out[k] = R, rows[:, :3] @ world[:3, :3].T + world[:3, 3] + R @ scan.loose(k).centre * 1000
    return out


def times_of(read: runs.Reader, fps: int) -> np.ndarray:
    """The moments of the frames: until the end, or until something gives way."""
    at = np.array(read.more["at"], float)
    broke = min((e["t"] for e in read.more.get("events") or []), default=np.inf)
    return np.arange(int(min(at[-1], broke) * fps + 1e-6) + 1) / fps


def axes_of(read: runs.Reader) -> np.ndarray:
    """From the design's axes to the ones that places are given in, in mm: the scanned room's, or the design's own."""
    room = read.more.get("room")
    return np.linalg.inv(np.array(room["at"], float)) if room else np.eye(4)


def movement(root, read: runs.Reader, tell, needs=("events",)) -> runs.Reader:
    """The run, or the same again if it was kept before Atlas wrote down what it needs, such as when things break and where servos are sent."""
    if read.kind != "motion":
        raise CommandError(f"run {read.facts['run']} is {runs.called(read.facts)}, not a movement")
    if all(k in read.more for k in needs):
        return read
    data, ask, so = read.more["data"], {k: v for k, v in read.facts["ask"].items() if v is not None}, f"Run {read.facts['run']} is from an older version of Colosseum, so it is simulated again"
    tell(so)
    result = simulate(data, Design.from_data(data).params, tell=lambda text: tell(f"{so}: {text}"), **{"show": read.facts.get("show"), **ask})
    return runs.reader(root, keep(root, data, result, ask))


def episode(read: runs.Reader, fps: int) -> dict:
    """A run as rows for each frame: {feature: (names, values)}, how long it is, and what to know about it."""
    if (read.facts["ask"].get("drops") or 1) > 1:
        raise CommandError(f"run {read.facts['run']} is a series of drops, which nothing drives")
    if "speeds" not in read.more:
        raise CommandError(f"run {read.facts['run']} is from an older version of Colosseum, which didn't write down how fast the joints went. Simulate it again")
    more, at = read.more, np.array(read.more["at"], float)
    broke = min((e["t"] for e in more.get("events") or []), default=np.inf)
    times = times_of(read, fps)
    if len(times) < 3:
        raise CommandError(f"run {read.facts['run']} is only {len(times)} frames long before " + ("something gives way" if broke < at[-1] else "it ends"))
    joints = {k: unit == "mm" for k, (unit, _) in more["joints"].items()}
    felt = {j: [x * (.001 if slides else np.pi / 180) for x in _felt(read, j, times)] for j, slides in joints.items()}
    state = [(f"{j}.{what}", y[k]) for k, what in enumerate(("pos", "vel")) for j, y in felt.items()]
    told = Commands(read)
    action = [x for j, slides in joints.items() if (x := told.of(j, slides, times))]
    if not action:
        raise CommandError(f"nothing drives a joint in run {read.facts['run']}, so there is no action to learn from")
    world, seen, base = axes_of(read), [], _base(read)
    seven = lambda name, *placed: zip([f"{name}.{k}" for k in ("x", "y", "z", "qw", "qx", "qy", "qz")], _placed(*placed, times).T)
    if base:
        T = world @ read._pose(base)
        keep = ~np.isnan(T).any((1, 2))
        seen += seven(base, T[keep, :3, :3], T[keep, :3, 3] / 1000, at[keep])
    for k, (R, p) in _loose(read, world).items():
        seen += seven(k, R, p / 1000, at)
    out = {"observation.state": state, "action": [(name, y) for name, _, y in action]} | ({"observation.environment_state": seen} if seen else {})
    means = {**{f"{j}.pos": "m" if slides else "rad" for j, slides in joints.items()}, **{name: f"{unit} by a servo's pulses" if name.rpartition(".")[0] in told.pulsed else unit for name, unit, _ in action},
             "places": f"the axes of the scanned room {more['data']['room']['scan'].removeprefix('room:')}" if more.get("room") else "the design's own axes"}
    return {"rows": {k: ([n for n, _ in v], np.array([y for _, y in v], np.float32).T) for k, v in out.items()}, "frames": len(times), "units": {name: unit for name, unit, _ in action}, "means": means, "broke": float(broke) if broke < at[-1] else None, "unled": told.unled}


def frames(e: dict, fps: int) -> list[dict]:
    """What was seen in each frame of an episode, by name."""
    seen = [(names, x.tolist()) for k, (names, x) in e["rows"].items() if k != "action"]
    return [{"t": k / fps, **{n: v for names, x in seen for n, v in zip(names, x[k])}} for k in range(e["frames"])]


# ---- all of them

def _origin(folder: Path) -> tuple[str, str] | None:
    """What a dataset says it was held out from: the name of that one, and the mark that both got when they were saved. None if it is one of its own."""
    try:
        about = json.loads((folder / "meta" / MARK).read_text(encoding="utf-8"))
        if "held_out_from" in about:
            return about["held_out_from"], about["saved"]
        old = re.search(r"Held out from ([\w-]+), for testing", about["about"])       # from before there was a mark
        return (old[1], "") if old else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _belongs(beside: Path, folder: Path) -> bool:
    """Whether a dataset was held out from the one in this folder, and not from another that had its name."""
    name, saved = _origin(beside) or ("", "")
    if saved:
        try:
            return json.loads((folder / "meta" / MARK).read_text(encoding="utf-8")).get("saved") == saved
        except (OSError, ValueError, AttributeError):
            return False
    return name.lower() == folder.name.lower()


def _twins(got: list[dict], cut: int) -> list[tuple[int, int]]:
    """Episodes before the cut that are the same movement as one after it, or a part of it, or the other way round: (before, after)."""
    early = lambda e: np.concatenate([x[1] for _, x in e["rows"].values()])
    after, out = np.array([early(e) for e in got[cut:]]), []
    close = lambda x, y: np.isclose(x, y, rtol=ALIKE, atol=ALIKE)
    for i, e in enumerate(got[:cut]):
        for j in np.nonzero(close(after, early(e)).all(1))[0] + cut:
            n = min(e["frames"], got[j]["frames"])
            last = n - (e["frames"] != got[j]["frames"])      # what was told at the end of the shorter one is told until a frame that it doesn't have
            if all(close(x[:m], got[j]["rows"][k][1][:m]).all() for k, (_, x) in e["rows"].items() for m in [last if k == "action" else n]):
                out.append((i, int(j)))
    return out


def _stats(x: np.ndarray) -> dict[str, list]:
    x = np.asarray(x, float).reshape(len(x), -1)
    out = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0)}
    out |= {f"q{round(q * 100):02d}": np.quantile(x, q, axis=0) for q in QUARTERS}
    return {**{k: v.tolist() for k, v in out.items()}, "count": [len(x)]}


def _colours(pictures: list[bytes]) -> dict[str, list]:
    """The same of red, green and blue, from 0 to 1, over some of the pictures."""
    from .practice import unpng
    some = np.stack([unpng(pictures[i]) for i in np.unique(np.linspace(0, len(pictures) - 1, SAMPLED).round().astype(int))])
    return {**_stats(some.reshape(-1, 3) / 255), "count": [len(pictures)]}


def save(root, design, name: str = "", runs_: list[int] = (), tries: int = 0, task: str = "", fps: int = 30, tell=None, held_out: int = 0, cameras: dict | None = None, world: bool = False, python: str = "", worked=None) -> dict:
    """Writes the dataset into the design's export folder. runs_: kept simulations by number, or the last one. tries: so many runs of the last Will it work? set instead, each with other values.
    held_out: so many of the last of them go into a dataset of their own next to it, NAME_held_out, for testing what was learned from the others. cameras: as practice.cameras takes them. world: also the robot in MuJoCo, NAME_world, where a policy can be tried. python: one that has MuJoCo, for both.
    worked: says of the frames of an episode whether it did the task, in the form that kit/tryout.py gives them to the one that judges a policy. An episode works only if this says so too, so that nothing is learned from what would fail the test."""
    from . import practice, second
    fps, tell = int(real(fps, "fps", least=1, most=240)), tell or (lambda text: None)
    tries = int(real(tries, "tries", least=0, most=trials.MOST))
    held_out = int(real(held_out, "held_out", least=0, most=trials.MOST))
    if tries and runs_:
        raise CommandError("give runs, or how many tries of the last set, not both")
    label = re.sub(r"[^A-Za-z0-9_-]+", "_", name or f"{design.data['name']}_moves").strip("_") or "moves"
    root = Path(root).resolve()
    folder = root / "export" / f"dataset_{label}"
    beside, place = (folder.with_name(folder.name + end) for end in ("_held_out", "_world"))
    there = lambda f: f.exists() and any(f.iterdir())
    if there(folder) and not (folder / "meta" / MARK).exists():
        raise CommandError(f"{folder} is there already and isn't a dataset of Colosseum. Give another name")
    if of := _origin(folder):
        raise CommandError(f"{folder} holds what was held out from {of[0]}, for testing what is learned there. Give another name")
    ours = there(beside) and _belongs(beside, folder)
    if held_out and there(beside) and not ours:
        raise CommandError(f"what is held out would go to {beside}, which is there already and wasn't held out from {folder.name}. Give another name")
    if world and there(place) and not (place / robot.MANIFEST).exists():
        raise CommandError(f"the robot in MuJoCo would go to {place}, which is there already and is something else. Give another name")
    cams = practice.cameras(cameras, design.data)
    exe = second.python(python) if cams else ""
    work = root / ".atlas"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="dataset-", ignore_cleanup_errors=True) as t:
        new = Path(t, "new")
        new.mkdir()
        got, skipped, about, stage = [], [], [], None
        for n, read, extra, usual in _sources(root, runs_, tries, skipped, tell):
            e = episode(read, fps)
            if got and any(e["rows"].get(k, [None])[0] != v[0] for k, v in got[0]["rows"].items()):
                raise CommandError(f"run {n} has other joints, motors or things than run {about[0]['run']}, and a dataset needs the same in every episode")
            now, first = e["means"], (got or [e])[0]["means"]
            if other := [f"{k} in {now[k]} instead of {x}" for k, x in first.items() if now[k] != x]:
                raise CommandError(f"run {n} can't be in one dataset with run {about[0]['run']}, because the same numbers would mean something else: it has {in_words(other[:3])}. Save them as two datasets")
            if worked and not worked(frames(e, fps)):
                extra = {**extra, "works": False, "wrong": extra.get("wrong") or "it doesn't do the task"}
            elif worked:
                extra = {"works": True, **extra}
            if stage is None and (cams or world):
                stage = practice.make(*usual, new, place.name, fps, e["rows"], (e["frames"] - 1) / fps, cams)
            if cams:
                tell(f"Pictures of {'try' if tries else 'run'} {n}")
                e["pictures"] = {f"observation.images.{k}": [practice.png(x) for x in v] for k, v in practice.pictures(stage[0], new / place.name / "train", stage[1], read, times_of(read, fps), exe).items()}
            got.append(e)
            about.append({"run": n, "design": read.facts["tree"], "movement": runs.called(read.facts), **extra, **({"cut_at_s": round(e["broke"], 4)} if e["broke"] else {}), **({"no_command_frames": e["unled"]} if e["unled"] else {})})
        if not got:
            raise CommandError("there is no run to save" + (f": {skipped[0]}" if skipped else ""))
        if held_out >= len(got):
            raise CommandError(f"there {'is only 1 episode' if len(got) == 1 else f'are only {len(got)} episodes'}, so {held_out} can't be held out. At least one has to be left to learn from")
        cut = len(got) - held_out
        if held_out and (same := dict(_twins(got, cut))):
            if not tries:
                i, j = next(iter(same.items()))
                raise CommandError(f"run {about[j]['run']} is the same movement as run {about[i]['run']}, or a part of it, so holding it out would test nothing. Leave one of them out")
            if len(same) == cut:
                raise CommandError("every try to learn from came out the same as one that is held out, so holding them out would test nothing. Let something vary that changes the movement")
            skipped += [f"try {about[i]['run']} came out the same as try {about[j]['run']}, which is held out, so it was left out" for i, j in same.items()]
            got, about = ([x for i, x in enumerate(some) if i not in same] for some in (got, about))
            cut -= len(same)
        task, room, saved = task.strip() or about[0]["movement"], practice.calibrations(cams), uuid.uuid4().hex
        say = lambda f, part, more, **mark: _write(new / f.name, got[part], about[part], task, fps, design.data, cams, room, more, {"saved": saved, **mark})
        names, gone = [f"{folder.name}/{x}" for x in FILES], []
        if held_out:
            say(beside, slice(cut, None), f"Held out from {folder.name}, for testing what was learned there. Don't train with it.", held_out_from=folder.name)
            names += [f"{beside.name}/{x}" for x in FILES]
        elif ours:
            gone = [f"{beside.name}/{x}" for x in FILES if (beside / x).is_file()]      # of an earlier time, and it may hold what is learned from now
        info = say(folder, slice(0, cut), f"{held_out} more episodes, held out for testing, are in {beside.name}." if held_out else "")
        if world:
            stage[1]["seconds"] = max((e["frames"] - 1) / fps for e in got)
            practice.write(stage[0], new, stage[1])
            made = [p.relative_to(new / place.name).as_posix() for p in (new / place.name).rglob("*") if p.is_file()]
            names += [f"{place.name}/{x}" for x in made]
            gone += [f"{place.name}/{x}" for x in robot.stale(place, made)]
        publish(new, Path(t, "before"), names, folder.parent, gone)
    if ours and not held_out:
        for f in sorted((p for p in beside.rglob("*") if p.is_dir()), reverse=True):
            _drop(f)
        _drop(beside)
    return {"folder": str(folder), "episodes": cut, "frames": info["total_frames"], "fps": fps, "task": task, "features": {k: v["names"] for k, v in info["features"].items() if v["names"]}, "units": got[0]["units"],
            "success": sum(a["works"] for a in about) if all("works" in a for a in about) else None, "cut": [a["run"] for a in about if "cut_at_s" in a], "unled": sorted({j for e in got for j in e["unled"]}), "skipped": skipped,
            "held_out": held_out, "beside": str(beside) if held_out else "", "cameras": cams, "world": str(place) if world else "", "lost": stage[0].notes if world else []}


def _drop(folder: Path):
    """Remove a folder if nothing is left in it."""
    if not any(folder.iterdir()):
        folder.rmdir()


def _sources(root, runs_, tries: int, skipped: list[str], tell):
    """Each run: its number, how to read it, what to say about it, and the movement and the design as it stands, without the values of a try."""
    if not tries:
        for n in dict.fromkeys(runs_ or [0]):
            read = movement(root, runs.reader(root, int(n)), tell, ("events", "speeds"))
            yield read.facts["run"], read, {}, (read.facts["ask"], read.more["data"])
        return
    sets = trials.every(root)
    if not sets:
        raise CommandError("no movement has been tried many times yet. Use the Will it work? panel or atlas_trials first")
    r = trials.standing(sets[0])
    rows = [x for x in trials.rows(sets[0]) if x["n"]][:tries]
    if len(rows) < tries:
        skipped.append(f"only {len(rows)} of the {tries} tries are done")
    s = trials._set(str(r["folder"]))
    whole = lambda x: trials._film(r["folder"], x["n"]).is_dir() and "speeds" in runs.Reader(trials._film(r["folder"], x["n"]), 1).more
    made = set()
    for i, x in enumerate(rows):
        tell(f"Try {i + 1} of {len(rows)}")
        if not i % AT_ONCE and (gone := [y["n"] for y in rows[i:i + AT_ONCE] if "refused" not in y and not whole(y)]):
            made |= {n for n in gone if not trials._film(r["folder"], n).is_dir()}
            trials.films(r["folder"], gone)
        if "refused" in x:
            skipped.append(f"try {x['n']} couldn't be worked out: {x['refused']}")
            continue
        where = trials.film(r, x["n"], make=True)
        yield x["n"], runs.Reader(where, 1), {"works": x["ok"], "values": x["values"], **({} if x["ok"] else {"wrong": x["wrong"][0][1]})}, (s["ask"], s["data"])
        if x["n"] in made:
            shutil.rmtree(where, ignore_errors=True)


def _write(folder: Path, got: list[dict], about: list[dict], task: str, fps: int, data: dict, cams: dict, seen_by: dict, more: str, mark: dict) -> dict:
    lengths = np.array([e["frames"] for e in got])
    ends = np.cumsum(lengths)
    total, starts = int(ends[-1]), ends - lengths
    each = np.concatenate([np.arange(n) for n in lengths])
    columns, features = {}, {}
    for k, (names, _) in got[0]["rows"].items():
        columns[k] = ("float32[]", np.concatenate([e["rows"][k][1] for e in got]))
        features[k] = {"dtype": "float32", "shape": [len(names)], "names": names}
    for k, c in cams.items():
        k = f"observation.images.{k}"
        columns[k] = ("picture", [x for e in got for x in e["pictures"][k]])
        features[k] = {"dtype": "image", "shape": [c["size"][1], c["size"][0], 3], "names": ["height", "width", "channels"]}
    single = lambda k, dtype, values: (columns.__setitem__(k, (dtype, values)), features.__setitem__(k, {"dtype": dtype, "shape": [1], "names": None}))
    last = np.zeros(total, bool)
    last[ends - 1] = True
    single("next.done", "bool", last)
    if all("works" in a for a in about):
        ok = np.zeros(total, bool)
        ok[ends - 1] = [a["works"] for a in about]
        single("next.success", "bool", ok)
    single("timestamp", "float32", (each / fps).astype(np.float32))
    single("frame_index", "int64", each)
    single("episode_index", "int64", np.repeat(np.arange(len(got)), lengths))
    single("index", "int64", np.arange(total))
    single("task_index", "int64", np.zeros(total, int))
    for part in ("data/chunk-000", "meta/episodes/chunk-000"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    parquet.write(folder / "data" / CHUNK, columns)
    rows = {"episode_index": ("int64", np.arange(len(got))), "tasks": ("string[]", [[task]] * len(got)), "length": ("int64", lengths), "data/chunk_index": ("int64", np.zeros(len(got), int)), "data/file_index": ("int64", np.zeros(len(got), int)),
            "dataset_from_index": ("int64", starts), "dataset_to_index": ("int64", ends), "meta/episodes/chunk_index": ("int64", np.zeros(len(got), int)), "meta/episodes/file_index": ("int64", np.zeros(len(got), int))}
    stats = {}
    for k, (kind, values) in columns.items():
        if kind == "picture":
            per, stats[k] = [_colours(values[a:b]) for a, b in zip(starts, ends)], {s: v if s == "count" else [[[x]] for x in v] for s, v in _colours(values).items()}
        else:
            per, stats[k] = [_stats(values[a:b]) for a, b in zip(starts, ends)], _stats(values)
        for s in per[0]:
            rows[f"stats/{k}/{s}"] = ("int64[]" if s == "count" else "float64[]", [p[s] for p in per])
    parquet.write(folder / "meta" / "episodes" / CHUNK, rows)
    index = {"index_columns": ["task"], "column_indexes": [], "columns": [{"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64", "metadata": None}, {"name": "task", "field_name": "task", "pandas_type": "unicode", "numpy_type": "object", "metadata": None}], "creator": {"library": "atlas", "version": "1"}, "pandas_version": "2.0.0"}
    parquet.write(folder / "meta" / "tasks.parquet", {"task_index": ("int64", [0]), "task": ("string", [task])}, {"pandas": json.dumps(index)})
    info = {"codebase_version": VERSION, "robot_type": data["name"], "total_episodes": len(got), "total_frames": total, "total_tasks": 1, "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 200, "fps": fps, "splits": {"train": f"0:{len(got)}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": None, "features": features}
    text = lambda name, value: (folder / "meta" / name).write_text(json.dumps(value, indent=1), encoding="utf-8")
    text("info.json", info)
    text("stats.json", stats)
    text(MARK, {"about": "Simulated by Colosseum, not measured on a real robot." + f" {more}" * bool(more), **mark, "observations": "Each frame rests only on what had happened by then. A speed is the simulation's own at the last moment that the run kept.",
                "actions": "What the motors were told from each frame to the next. target: the place to be in by the next frame, except of a servo, where it is what its pulses said at the frame. speed, torque, force and volts: the average until the next frame. volts are what is across the motor, so while the circuit has it switched off they are what the turning motor makes itself. no_command_frames counts the frames in which a servo got no pulses; there its target is where it was.",
                "units": "pos in rad or m, vel in rad/s or m/s, x y z in m, quaternions w x y z. " + "; ".join(f"{k} in {u}" for k, u in got[0]["units"].items()),
                "places": "In the scanned room's axes. A part's x y z is its origin's, and a thing's is the middle of its weight. A thing's quaternion is how it has turned since the scan." if data.get("room") else "In the design's axes.", "guesses": _guesses(data),
                **({"cameras": seen_by, "pictures": "Drawn by MuJoCo with every part where Colosseum had it at the frame, from the past only as the rest. No blur, noise, delay or lens errors, and what a try changed about the room's size or its surfaces can't be seen. A camera's axes are to the right, down and the way it looks; rotation has them as columns, in the axes of what it is on."} if cams else {}), "episodes": about})
    return info


def _guesses(data: dict) -> list[str]:
    room = Room.of(data) if data.get("room") else None
    return guessed(room, surroundings(data)) if room else []


def words(r: dict) -> list[str]:
    f = r["features"]
    seen = f.get("observation.environment_state", [])
    out = [f"{r['episodes']} episode{'s' * (r['episodes'] != 1)}, {r['frames']} frames at {r['fps']} a second, in {r['folder']}. The task is \"{r['task']}\".",
           f"The robot feels {_list(f['observation.state'])}.", *([f"It is also told {_list(seen)}."] if seen else []), f"Its actions are {in_words([f'{k} in {u}' for k, u in r['units'].items()])}."]
    if any(k.endswith(".target") for k in r["units"]):
        out.append("A target is where a joint was told to be by the next frame, or what a servo's pulses said.")
    if r["unled"]:
        out.append(f"{in_words(r['unled'])} got no pulses in some frames. There the target is where it was, which is no command: meta/atlas.json counts those frames.")
    if r["success"] is not None:
        out.append(f"Of all {r['episodes'] + r['held_out']}, {r['success']} did what they should." if r["held_out"] else f"{r['success']} of them did what they should.")
    if r["cut"]:
        out.append(f"{'Run' if len(r['cut']) == 1 else 'Runs'} {in_words([str(n) for n in r['cut'][:8]])} stop where something gives way.")
    out += [x[:1].upper() + x[1:] + "." for x in r["skipped"][:5]]
    if r["held_out"]:
        out.append(f"{r['held_out']} more episode{'s' * (r['held_out'] != 1)}, held out for testing, {'are' if r['held_out'] != 1 else 'is'} in {r['beside']}. Don't train with {'them' if r['held_out'] != 1 else 'it'}.")
    if r["world"]:
        out.append(f"{r['world']} has the robot in MuJoCo with the same observations and actions: train/world.py runs it, and train/tryout.py lets a policy drive it in the cases that were held out.")
    one = len(r["cameras"]) == 1
    out.append(f"The camera{'s' * (not one)} {_list(list(r['cameras']))} {'is' if one else 'are'} in it, with where {'it sits' if one else 'they sit'} and what a pixel means in meta/atlas.json. The pictures are drawn, so they are cleaner than a real camera's." if r["cameras"] else "There are no camera pictures in it, so it suits policies that work from positions, such as ACT with an environment state.")
    return [*out, "It is simulated, not measured: meta/atlas.json says so, with every guess and the values of each episode."]


def _list(names: list[str]) -> str:
    return in_words(names if len(names) <= 8 else [*names[:7], f"{len(names) - 7} more"])
