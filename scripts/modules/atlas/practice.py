"""A place to try a policy that learned from a dataset: the robot in MuJoCo with the same observations and actions, and what cameras on it or in its room see."""
from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np

from . import episodes, robot, runs, second, training
from .doc import CommandError, real
from .mech.motion import _turn

KIT = ("vary.py", "replay.py", "world.py", "pictures.py", "learn.py", "tryout.py")
LARGEST = 1280      # pixels along a side of a picture
CAMERA = {"on": "", "at": [0, 0, 0], "looks": [1, 0, 0], "up": [0, 0, 1], "fov": 60, "size": [128, 96]}


def cameras(given: dict, data: dict) -> dict[str, dict]:
    """{"front": {"on": "base", "at": [80, 0, 40], "looks": [1, 0, 0]}}, checked and whole. on: a part it is fixed to, whose axes at (mm), looks and up are in; without one it stands still, in the room's axes. fov: degrees from top to bottom."""
    out = {}
    for name, c in (given or {}).items():
        if not re.fullmatch(r"[a-z0-9_]+", name):
            raise CommandError(f"a camera's name has only small letters, digits and _, not {name!r}")
        if not isinstance(c, dict) or (odd := set(c) - set(CAMERA)):
            raise CommandError(f"camera {name} takes {', '.join(CAMERA)}" + (f", not {', '.join(sorted(odd))}" if isinstance(c, dict) else ""))
        c = {**CAMERA, **c}
        if c["on"] and c["on"] not in data["assembly"]["components"]:
            raise CommandError(f"camera {name} is on {c['on']!r}, which isn't a component")
        three = {k: np.array([real(x, f"{k} of camera {name}") for x in c[k]], float) for k in ("at", "looks", "up")}
        if any(len(v) != 3 for v in three.values()) or np.linalg.norm(np.cross(three["looks"], three["up"])) < 1e-6 * np.linalg.norm(three["looks"]) * max(np.linalg.norm(three["up"]), 1e-9):
            raise CommandError(f"camera {name} needs three numbers each for at, looks and up, and up can't be the way it looks")
        size = [int(real(x, f"size of camera {name}", least=16, most=LARGEST)) for x in c["size"]]
        if len(size) != 2:
            raise CommandError(f"the size of camera {name} is its width and height in pixels")
        out[name] = {"on": c["on"], **{k: v.tolist() for k, v in three.items()}, "fov": real(c["fov"], f"fov of camera {name}", least=5, most=150), "size": size}
    return out


def _sees(c: dict) -> np.ndarray:
    """A camera's own axes as computer vision has them, as columns: to the right, down, and the way it looks."""
    looks = np.array(c["looks"]) / np.linalg.norm(c["looks"])
    right = np.cross(looks, c["up"])
    right /= np.linalg.norm(right)
    return np.column_stack([right, np.cross(looks, right), looks])


def calibration(c: dict) -> dict:
    """What a camera's picture means: a point p in its axes is seen at K p / p[2], in pixels from the top left corner of the picture."""
    wide, high = c["size"]
    f = high / 2 / math.tan(math.radians(c["fov"]) / 2)
    return {"width": wide, "height": high, "K": [[f, 0, wide / 2], [0, f, high / 2], [0, 0, 1]], "distortion": "none", "on": c["on"] or "the room", "position_m": (np.array(c["at"]) / 1000).tolist(), "rotation": _sees(c).tolist()}


def calibrations(cams: dict) -> dict:
    return {k: calibration(c) for k, c in cams.items()}


# ---- the world

def make(ask: dict, data: dict, folder: Path, name: str, fps: int, rows: dict, seconds: float, cams: dict) -> tuple[robot.Robot, dict]:
    """Exports the robot of a movement into folder/name with all that a policy needs to drive it. ask and data: the movement and the design as it stands. rows: what episodes.episode made of a run of it."""
    if any((ask.get("under") or {}).values()) or ask.get("jam") or ask.get("push") or ask.get("throw"):
        raise CommandError("a policy can't be tried in a movement with other circumstances, a jam, a push or a throw. Make the dataset without the world to try it in")
    drive = ask.get("drive") or {}
    r, _ = robot.export(second.undriven(data, drive), folder, apart=True, free=ask.get("free") or [], held=False if ask.get("release") or ask.get("lift") else None, name=name)
    place, of = r.place, {c: k for k in r.links for c in k.members}
    out = {"scene": f"../mjcf/{r.name}{'_in_room' if place else ''}.xml", "fps": fps, "seconds": seconds, "lift": (ask.get("lift") or 0) / 1000, "loose": [k.name for k in (r.links[0], *r.beside) if k.name not in r.still],
           "features": {k: names for k, (names, _) in rows.items()}, "frame": np.linalg.inv(_to_mujoco(r)).tolist(), "joints": {}, "places": {}, "actions": [], "still": {}, "off": [], "cameras": {}}
    axes = {a.joint: a for e in (*r.joints, *robot._closing(r)) for a in e.axes if a.name == training._plain_name(r, a)}
    out["joints"] = {j: axes[j].name for j in (n.removesuffix(".pos") for n in rows["observation.state"][0] if n.endswith(".pos"))}
    told = dict(n.rpartition(".")[::2] for n in rows["action"][0])
    for j, a in axes.items():
        if a.follows or a.motor is None and j not in told:
            continue
        kind, motor = a.motor[:2] if a.motor else (None, None)
        by_circuit = kind in ("motor", "servo")
        if j in told and by_circuit:
            continue
        if motor:
            out["off"].append(motor)
        if j not in told and kind == "ideal" and drive.get(j) != "loose":
            out["still"][a.name] = {"joint": j, "most": a.most, "to": [a.rest], "off": motor}
    for n in rows["action"][0]:
        j, _, way = n.rpartition(".")
        a = axes[j]
        own = a.motor[1] if a.motor and a.motor[0] in ("motor", "servo") else None
        out["actions"].append({"joint": j, "name": a.name, "way": way, "actuator": own, "most": a.most, "hold": a.most is None})
    for n in rows.get("observation.environment_state", [[]])[0]:
        if n.endswith(".qw"):
            k = n.removesuffix(".qw")
            if k in of:
                B = robot._back(of[k].at) @ robot._metres(r.model.components[k].loc)
                out["places"][k] = {"body": of[k].name, "at": B[:3, 3].tolist(), "turn": B[:3, :3].ravel().tolist()}
            else:
                out["places"][k] = {"body": place.bodies[k], "at": [0, 0, 0], "turn": place.room.loose(k).axes.T.ravel().tolist()}
    for k, c in cams.items():
        k_on = of.get(c["on"])
        if c["on"] and k_on is None:
            raise CommandError(f"camera {k} is on {c['on']}, which isn't in MuJoCo, because nothing joins it to the robot")
        on, T = (k_on.name, robot._back(k_on.at) @ robot._metres(r.model.components[c["on"]].loc)) if k_on else ("world", _to_mujoco(r))
        S = _sees(c)
        out["cameras"][k] = {"body": on, "pos": (T[:3, :3] @ (np.array(c["at"]) / 1000) + T[:3, 3]).tolist(), "quat": robot._quat(T[:3, :3] @ S @ np.diag([1, -1, -1])), "fov": c["fov"], "size": c["size"]}
    for file in KIT:
        shutil.copyfile(training.KIT / file, folder / r.name / "train" / file)
    write(r, folder, out)
    return r, out


def write(r, folder: Path, about: dict):
    (folder / r.name / "train" / "world.json").write_text(json.dumps(about, indent=1), encoding="utf-8")


def _to_mujoco(r) -> np.ndarray:
    """From the axes that a dataset gives places in to those of the MuJoCo file, in m."""
    return r.place.T if r.place else robot._move(p=[0, 0, r.lift])


# ---- pictures

def bodies(r, read: runs.Reader, times: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Where every link and thing was in a run at these times, in the axes of the MuJoCo file: x y z in m and the matrix. From the past only, as all that is observed."""
    M, world, at = _to_mujoco(r), episodes.axes_of(read), np.array(read.more["at"], float)
    names, out = [], []

    def put(name, R, p, own):
        """own: the body's axes in those of what R and p are about."""
        q = episodes._placed(R, p / 1000, at[:len(R)], times)
        R, p = _turn(np.roll(q[:, 3:], -1, axis=1)), q[:, :3]
        R, p = R @ own[:3, :3], p + R @ own[:3, 3]
        names.append(name)
        out.append(np.column_stack([p @ M[:3, :3].T + M[:3, 3], (M[:3, :3] @ R).reshape(-1, 9)]))
    for k in r.links:
        c = next((c for c in k.members if c in read.more["frames"]), None)
        c = c or k.members[0]
        T = world @ read._pose(c)
        T = T[~np.isnan(T).any((1, 2))]
        put(k.name, T[:, :3, :3], T[:, :3, 3], robot._back(robot._metres(r.model.components[c].loc)) @ k.at)
    if r.place:
        for k, (R, p) in episodes._loose(read, world).items():
            put(r.place.bodies[k], R, p, robot._move(r.place.room.loose(k).axes))
    return names, np.stack(out, 1)


def pictures(r, train: Path, about: dict, read: runs.Reader, times: np.ndarray, exe: str) -> dict[str, np.ndarray]:
    """What each camera saw at these times, as height x width x 3 bytes a frame."""
    names, poses = bodies(r, read, times)
    with tempfile.TemporaryDirectory() as t:
        np.savez(Path(t) / "job.npz", poses=poses, about=json.dumps({"scene": about["scene"], "cameras": about["cameras"], "bodies": names}))
        p = subprocess.run([exe, "-E", "-s", "-B", str(train / "pictures.py"), str(Path(t) / "job.npz"), str(Path(t) / "out.npz")], cwd=t, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if p.returncode:
            raise CommandError(f"MuJoCo couldn't draw the pictures: {(p.stderr.strip().splitlines() or ['it said nothing'])[-1]}")
        with np.load(Path(t) / "out.npz") as got:
            return {k: got[k] for k in got.files}


def png(picture: np.ndarray) -> bytes:
    high, wide = picture.shape[:2]
    part = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    rows = np.concatenate([np.zeros((high, 1), np.uint8), picture.reshape(high, -1)], 1).tobytes()
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", wide, high, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows, 6)) + part(b"IEND", b"")


def unpng(data: bytes) -> np.ndarray:
    """A picture that png() wrote."""
    wide, high = struct.unpack(">II", data[16:24])
    long, = struct.unpack(">I", data[33:37])
    return np.frombuffer(zlib.decompress(data[41:41 + long]), np.uint8).reshape(high, 1 + 3 * wide)[:, 1:].reshape(high, wide, 3)
