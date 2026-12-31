"""Simulated movements as a LeRobot dataset, version 3.0: what the joints and things did and what the motors were told, frame by frame. For training a policy, or for reading in any program that knows the format."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from . import parquet, runs, trials
from .doc import CommandError, Design, real
from .elec.library import in_words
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


class Commands:
    """What a run told each motor."""

    def __init__(self, read: runs.Reader):
        self.read, self.ask, self.data = read, read.facts["ask"], read.more["data"]
        self.drive = self.ask.get("drive") or {}
        self.wired = {j: (ref, wired.kind_of(read.ckt.devices.get(ref))) for j, ref, _ in wired.links(self.data) if j not in self.drive and wired.kind_of(read.ckt.devices.get(ref)) in ("MOTOR", "SERVO")} if self.ask.get("circuit", True) and read.more.get("signals") else {}

    def of(self, joint: str, slides: bool, times: np.ndarray) -> tuple[str, str, np.ndarray] | None:
        """What it was told, in what, and at these times: a place in m or rad, or volts. None if nothing drives it."""
        size, unit, plan = (.001 if slides else np.pi / 180), "m" if slides else "rad", self.drive.get(joint)
        if isinstance(plan, dict):
            return f"{joint}.reached", unit, self.reached(joint, times) * size
        if plan and plan != "loose":
            return f"{joint}.target", unit, np.interp(times, *np.array(plan, float).T) * size
        ref, kind = self.wired.get(joint, (None, None))
        if kind == "MOTOR":
            return f"{joint}.volts", "V", self.volts(ref, times)
        if kind == "SERVO" and (goal := self.goal(ref, joint, times)) is not None:
            return f"{joint}.target", unit, goal * size
        return None

    def reached(self, joint, times):
        return np.interp(times, self.read.more["at"], self.read.more["joints"][joint][1])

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
        """Where a servo's pulses send it, in degrees or mm. Where it is, while it gets none. None if it never got any."""
        sent = (self.read.more.get("sent") or {}).get(ref) or []
        if all(goal is None for _, goal in sent):
            return None
        since, goals = np.array([t for t, _ in sent]), np.array([np.nan if g is None else g for _, g in sent])
        out = goals[np.maximum(np.searchsorted(since, times, "right") - 1, 0)]
        return np.where(np.isnan(out), self.reached(joint, times), out)


# ---- one run

def _base(read: runs.Reader) -> str | None:
    """The heaviest part that moves."""
    comps = read.model.components
    return max((c for c in read.more["frames"] if c in comps), key=lambda c: comps[c].mass, default=None)


def _placed(R: np.ndarray, p: np.ndarray, at: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Places over time as x y z in m and a quaternion w x y z, at other times."""
    from scipy.spatial.transform import Rotation, Slerp
    q = np.roll(Slerp(at, Rotation.from_matrix(R))(times).as_quat(), 1, axis=1)
    q *= np.where(np.cumsum(np.concatenate([[q[0, 0] < 0], (q[1:] * q[:-1]).sum(1) < 0])) % 2, -1, 1)[:, None]
    return np.column_stack([np.array([np.interp(times, at, p[:, k]) for k in range(3)]).T, q])


def movement(root, read: runs.Reader, tell) -> runs.Reader:
    """The run, or the same again if it was kept before Atlas wrote down when things break and where servos are sent."""
    if read.kind != "motion":
        raise CommandError(f"run {read.facts['run']} is {runs.called(read.facts)}, not a movement")
    if "events" in read.more:
        return read
    data, ask, so = read.more["data"], {k: v for k, v in read.facts["ask"].items() if v is not None}, f"Run {read.facts['run']} is from an older version of Colosseum, so it is simulated again"
    tell(so)
    result = simulate(data, Design.from_data(data).params, tell=lambda text: tell(f"{so}: {text}"), **{"show": read.facts.get("show"), **ask})
    return runs.reader(root, keep(root, data, result, ask))


def episode(read: runs.Reader, fps: int) -> dict:
    """A run as rows for each frame: {feature: (names, values)}, how long it is, and what to know about it."""
    if (read.facts["ask"].get("drops") or 1) > 1:
        raise CommandError(f"run {read.facts['run']} is a series of drops, which nothing drives")
    more, at = read.more, np.array(read.more["at"], float)
    broke = min((e["t"] for e in more.get("events") or []), default=np.inf)
    times = np.arange(int(min(at[-1], broke) * fps + 1e-6) + 1) / fps
    if len(times) < 3:
        raise CommandError(f"run {read.facts['run']} is only {len(times)} frames long before " + ("something gives way" if broke < at[-1] else "it ends"))
    joints = {k: (unit == "mm", np.array(y, float)) for k, (unit, y) in more["joints"].items()}
    size = lambda slides: .001 if slides else np.pi / 180
    where = {j: np.interp(times, at, y) * size(slides) for j, (slides, y) in joints.items()}
    state = [(f"{j}.pos", y) for j, y in where.items()] + [(f"{j}.vel", np.gradient(y, times)) for j, y in where.items()]
    told = Commands(read)
    action = [x for j, (slides, _) in joints.items() if (x := told.of(j, slides, times))]
    if not action:
        raise CommandError(f"nothing drives a joint in run {read.facts['run']}, so there is no action to learn from")
    world, room = np.eye(4), more.get("room")
    if room:
        world = np.linalg.inv(np.array(room["at"], float))
    seen, base = [], _base(read)
    if base:
        T = world @ read._pose(base)
        keep = ~np.isnan(T).any((1, 2))
        seen += zip([f"{base}.{k}" for k in ("x", "y", "z", "qw", "qx", "qy", "qz")], _placed(T[keep, :3, :3], T[keep, :3, 3] / 1000, at[keep], times).T)
    if room:
        scan = Room.of(more["data"])
        for k in sorted(k for k, x in scan.things.items() if x.moves):
            rows = np.array(room["things"][k], float) if k in room["things"] else np.tile([*np.array(room["at"])[:3, 3], *_quat(np.array(room["at"])[:3, :3])], (len(at), 1))
            T = np.tile(np.eye(4), (len(at), 1, 1))
            T[:, :3, :3], T[:, :3, 3] = _turn(rows[:, 3:]), rows[:, :3]
            T = world @ T
            T[:, :3, 3] += T[:, :3, :3] @ scan.loose(k).centre * 1000
            seen += zip([f"{k}.{x}" for x in ("x", "y", "z", "qw", "qx", "qy", "qz")], _placed(T[:, :3, :3], T[:, :3, 3] / 1000, at, times).T)
    out = {"observation.state": state, "action": [(name, y) for name, _, y in action]} | ({"observation.environment_state": seen} if seen else {})
    return {"rows": {k: ([n for n, _ in v], np.array([y for _, y in v], np.float32).T) for k, v in out.items()}, "frames": len(times), "units": {name: unit for name, unit, _ in action}, "broke": float(broke) if broke < at[-1] else None}


# ---- all of them

def _stats(x: np.ndarray) -> dict[str, list]:
    x = np.asarray(x, float).reshape(len(x), -1)
    out = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0)}
    out |= {f"q{round(q * 100):02d}": np.quantile(x, q, axis=0) for q in QUARTERS}
    return {**{k: v.tolist() for k, v in out.items()}, "count": [len(x)]}


def save(root, design, name: str = "", runs_: list[int] = (), tries: int = 0, task: str = "", fps: int = 30, tell=None) -> dict:
    """Writes the dataset into the design's export folder. runs_: kept simulations by number, or the last one. tries: so many runs of the last Will it work? set instead, each with other values."""
    fps = int(real(fps, "fps", least=1, most=240))
    tries = int(real(tries, "tries", least=0, most=trials.MOST))
    if tries and runs_:
        raise CommandError("give runs, or how many tries of the last set, not both")
    label = re.sub(r"[^A-Za-z0-9_-]+", "_", name or f"{design.data['name']}_moves").strip("_") or "moves"
    folder = Path(root) / "export" / f"dataset_{label}"
    if folder.exists() and any(folder.iterdir()) and not (folder / "meta" / MARK).exists():
        raise CommandError(f"{folder} is there already and isn't a dataset of Colosseum. Give another name")
    got, skipped, about, set_ = [], [], [], None
    for n, read, extra in _sources(root, runs_, tries, skipped, tell or (lambda text: None)):
        e = episode(read, fps)
        if got and any(e["rows"].get(k, [None])[0] != v[0] for k, v in got[0]["rows"].items()):
            raise CommandError(f"run {n} has other joints, motors or things than run {about[0]['run']}, and a dataset needs the same in every episode")
        got.append(e)
        about.append({"run": n, "design": read.facts["tree"], "movement": runs.called(read.facts), **extra, **({"cut_at_s": round(e["broke"], 4)} if e["broke"] else {})})
    if not got:
        raise CommandError("there is no run to save" + (f": {skipped[0]}" if skipped else ""))
    task = task.strip() or about[0]["movement"]
    info = _write(folder, got, about, task, fps, design.data)
    return {"folder": str(folder), "episodes": len(got), "frames": info["total_frames"], "fps": fps, "task": task, "features": {k: v["names"] for k, v in info["features"].items() if v["names"]}, "units": got[0]["units"],
            "success": sum(a["works"] for a in about) if all("works" in a for a in about) else None, "cut": [a["run"] for a in about if "cut_at_s" in a], "skipped": skipped}


def _sources(root, runs_, tries: int, skipped: list[str], tell):
    if not tries:
        for n in dict.fromkeys(runs_ or [0]):
            read = movement(root, runs.reader(root, int(n)), tell)
            yield read.facts["run"], read, {}
        return
    sets = trials.every(root)
    if not sets:
        raise CommandError("no movement has been tried many times yet. Use the Will it work? panel or atlas_trials first")
    r = trials.standing(sets[0])
    rows = [x for x in trials.rows(sets[0]) if x["n"]][:tries]
    if len(rows) < tries:
        skipped.append(f"only {len(rows)} of the {tries} tries are done")
    for i, x in enumerate(rows):
        tell(f"Try {i + 1} of {len(rows)}")
        if "refused" in x:
            skipped.append(f"try {x['n']} couldn't be worked out: {x['refused']}")
            continue
        made = not trials._film(r["folder"], x["n"]).is_dir()
        where = trials.film(r, x["n"], make=True)
        yield x["n"], runs.Reader(where, 1), {"works": x["ok"], "values": x["values"], **({} if x["ok"] else {"wrong": x["wrong"][0][1]})}
        if made:
            shutil.rmtree(where, ignore_errors=True)


def _write(folder: Path, got: list[dict], about: list[dict], task: str, fps: int, data: dict) -> dict:
    lengths = np.array([e["frames"] for e in got])
    ends = np.cumsum(lengths)
    total, starts = int(ends[-1]), ends - lengths
    each = np.concatenate([np.arange(n) for n in lengths])
    columns, features = {}, {}
    for k, (names, _) in got[0]["rows"].items():
        columns[k] = ("float32[]", np.concatenate([e["rows"][k][1] for e in got]))
        features[k] = {"dtype": "float32", "shape": [len(names)], "names": names}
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
    for k, (_, values) in columns.items():
        per = [_stats(values[a:b]) for a, b in zip(starts, ends)]
        for s in per[0]:
            rows[f"stats/{k}/{s}"] = ("int64[]" if s == "count" else "float64[]", [p[s] for p in per])
    parquet.write(folder / "meta" / "episodes" / CHUNK, rows)
    index = {"index_columns": ["task"], "column_indexes": [], "columns": [{"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64", "metadata": None}, {"name": "task", "field_name": "task", "pandas_type": "unicode", "numpy_type": "object", "metadata": None}], "creator": {"library": "atlas", "version": "1"}, "pandas_version": "2.0.0"}
    parquet.write(folder / "meta" / "tasks.parquet", {"task_index": ("int64", [0]), "task": ("string", [task])}, {"pandas": json.dumps(index)})
    info = {"codebase_version": VERSION, "robot_type": data["name"], "total_episodes": len(got), "total_frames": total, "total_tasks": 1, "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 200, "fps": fps, "splits": {"train": f"0:{len(got)}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": None, "features": features}
    text = lambda name, value: (folder / "meta" / name).write_text(json.dumps(value, indent=1), encoding="utf-8")
    text("info.json", info)
    text("stats.json", {k: _stats(v) for k, (_, v) in columns.items()})
    text(MARK, {"about": "Simulated by Colosseum, not measured on a real robot.", "units": "pos in rad or m, vel in rad/s or m/s, x y z in m, quaternions w x y z. " + "; ".join(f"{k} in {u}" for k, u in got[0]["units"].items()),
                "places": "In the scanned room's axes. A part's x y z is its origin's, and a thing's is the middle of its weight. A thing's quaternion is how it has turned since the scan." if data.get("room") else "In the design's axes.", "guesses": _guesses(data), "episodes": about})
    return info


def _guesses(data: dict) -> list[str]:
    room = Room.of(data) if data.get("room") else None
    return guessed(room, surroundings(data)) if room else []


def words(r: dict) -> list[str]:
    f = r["features"]
    seen = f.get("observation.environment_state", [])
    out = [f"{r['episodes']} episode{'s' * (r['episodes'] != 1)}, {r['frames']} frames at {r['fps']} a second, in {r['folder']}. The task is \"{r['task']}\".",
           f"The robot feels {_list(f['observation.state'])}.", *([f"It is also told {_list(seen)}."] if seen else []), f"Its actions are {in_words([f'{k} in {u}' for k, u in r['units'].items()])}."]
    if any(k.endswith(".reached") for k in r["units"]):
        out.append("A joint that a formula moves has the place it reached as its action, because the formula itself has none.")
    if r["success"] is not None:
        out.append(f"{r['success']} of them did what they should.")
    if r["cut"]:
        out.append(f"{'Run' if len(r['cut']) == 1 else 'Runs'} {in_words([str(n) for n in r['cut'][:8]])} stop where something gives way.")
    out += [x[:1].upper() + x[1:] + "." for x in r["skipped"][:5]]
    return [*out, "There are no camera pictures in it, so it suits policies that work from positions, such as ACT with an environment state. It is simulated, not measured: meta/atlas.json says so, with every guess and the values of each episode."]


def _list(names: list[str]) -> str:
    return in_words(names if len(names) <= 8 else [*names[:7], f"{len(names) - 7} more"])
