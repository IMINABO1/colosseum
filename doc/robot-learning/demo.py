"""From a simulated robot to a policy that is tried where it never learned: the rover's program, its movements as a LeRobot dataset, a small policy, and that policy at the wheel in another simulator.

    python demo.py FOLDER [--episodes 48] [--held-out 12] [--python PYTHON]

The rover drives to a wall and stops there by its sonar, each time from somewhere else and with other values for what nobody knows exactly. Colosseum simulates its circuit and the program in its Arduino. A small network learns volts for the motors
from where the rover is and how fast its wheels turn. Then it drives the rover in MuJoCo, in the cases that were held out, next to two things that should do worse: the volts of one episode by heart, and none at all.
PYTHON has mujoco, numpy and pyarrow. Ends with 0 only if the policy does better than both. No real robot is in this, and the wall and the friction are the simulators' own.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "closed-loop-robot"), str(HERE.parents[1] / "scripts" / "modules")]

import demo as lane  # noqa: E402  (first, because it finds atlas and numpy)
import rover  # noqa: E402
import task  # noqa: E402

from atlas import episodes, second, trials  # noqa: E402

FPS = 20
ASK = {**lane.ASK, "seconds": 2.6, "inputs": {"A1.serial": [[.001, "g"]]}}
RANGES = {"start(x)": ([-200, 200], "it has to stop at the wall from anywhere"), "start(y)": ([-60, 60], "the same"), "size(room)": ([100, 100], "the lane is a drawing, not a scan")}
CAMERA = {"front": {"on": "base", "at": [80, 0, 40], "looks": [1, 0, -.15], "fov": 70, "size": [96, 72]}}


def made(root: Path):
    d = lane.made(root)
    d.apply([{"do": "edit_code", "ref": "A1", "file": "main.ino", "old": f"NEAR = {lane.LATE},", "new": f"NEAR = {rover.STOP_US},"},
             *({"do": "set_range", "what": k, "between": between, "why": why} for k, (between, why) in RANGES.items())])
    return d


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--episodes", type=int, default=48)
    p.add_argument("--held-out", type=int, default=12)
    p.add_argument("--python", default="")
    a = p.parse_args()
    root, began = a.folder.resolve(), time.time()
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} isn't empty. Give a new folder")
    root.mkdir(parents=True, exist_ok=True)
    exe, d = second.python(a.python), made(root)
    trials.run(root, d, ASK, a.episodes, ["hits() == 0", "end('speed(base)') < 0.02"], only_goals=True)
    print(f"1. {a.episodes} drives simulated with the circuit and the program, {time.time() - began:.0f} s", flush=True)
    r = episodes.save(root, d, "stop_at_the_wall", tries=a.episodes, held_out=a.held_out, task="Drive to the wall and stop before it", fps=FPS, cameras=CAMERA, world=True, python=exe, worked=task.worked)
    print("2. " + " ".join(episodes.words(r)), flush=True)
    done = subprocess.run([exe, "-B", str(HERE / "try_it.py"), r["world"], r["folder"], str(root / "result.json")], stdout=subprocess.PIPE, text=True, encoding="utf-8")
    print(done.stdout, end="")
    print(f"Done in {time.time() - began:.0f} s. The numbers are in {root / 'result.json'}")
    return done.returncode


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
