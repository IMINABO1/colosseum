"""The rover from its design to a release, in the simulation, without the window and without a robot.

    python demo.py FOLDER       makes everything in that folder, which must be new or empty. Ends with 0 only if all of it came out as it should

Its first program switches the motors off too late, so it misses its goal and can't be released. One number in the program is changed, which makes the old result count for nothing. It is simulated again,
meets every goal, and is released. The release is then checked again from nothing but its own files. No real robot has driven yet, and the release says so.
"""
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts" / "modules")]

import rover  # noqa: E402  (first, because atlas finds numpy)
import numpy as np  # noqa: E402

from atlas import goals, release, runs, toolchain  # noqa: E402
from atlas.doc import CommandError, Design  # noqa: E402
from atlas.importers import scan  # noqa: E402
from atlas.mech import motion, moves, room  # noqa: E402

LATE = 1000                 # us of echo, 17 cm. rover.STOP_US, 39 cm, is what it takes
LANE = 1.6, 1.2, .5         # m: how far to the wall, how wide, how high the wall is
STARTS = 400                # mm from the end of the lane to the middle of the plate
NOSE = 80                   # mm from there to the front of the plate, where the sonar is
FREE = LANE[0] * 1000 - STARTS - NOSE
ASK = {"seconds": 3.0, "release": True, "damage": False, "inputs": {"A1.serial": [[.1, "g"]]}}
TRAVEL = "end('x(base)') - start('x(base)')"
GOALS = {
    "clear": (f"{FREE} - ({TRAVEL}) >= 200", "It stops with at least 200 mm left to the wall"),
    "moves": (f"{TRAVEL} >= 500", "It really drives: a robot that stays where it is would be clear of the wall as well"),
    "still": ("end('speed(base)') < 0.02", "It has come to rest"),
    "untouched": ("hits() == 0", "It touches nothing"),
    "straight": ("abs(end('y(base)') - start('y(base)')) <= 100", "It goes no more than 100 mm to the side"),
    "waits": ("highest('V(A1.D9)', 0, 0.09) < 1", "The motors stay off until it is told to go"),
    "off": ("end('V(A1.D9)') < 1", "The motors are off in the end"),
    "start": ("highest('I(RS1)') < 3", "The motors take less than 3 A as they start"),
}
LINES = {"travel mm": "went(base)", "speed m/s": "speed(base)", "motor pin V": "V(A1.D9)", "motor current A": "I(RS1)", "battery V": "V(BT1.+)"}


def lane(folder: Path) -> Path:
    """A floor with a wall at its end, as a file from a scanning app: corners every 5 cm, in metres, Z up."""
    far, wide, high = LANE
    corners, faces = [], []
    for at, a, b in (((0, 0, 0), (far, 0, 0), (0, wide, 0)), ((far, 0, 0), (0, wide, 0), (0, 0, high))):
        n, m = (round(max(x) / .05) for x in (a, b))
        first = len(corners) + 1
        corners += [np.add(at, np.multiply(a, i / n) + np.multiply(b, j / m)) for i in range(n + 1) for j in range(m + 1)]
        for i in range(n):
            for j in range(m):
                p = first + i * (m + 1) + j
                faces += [(p, p + m + 1, p + m + 2), (p, p + m + 2, p + 1)]
    f = folder / "lane.obj"
    f.write_text("".join([*(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in corners), *(f"f {a} {b} {c}\n" for a, b, c in faces)]), encoding="ascii")
    return f


def made(root: Path) -> Design:
    """The rover in its lane, with the program that reacts too late."""
    d = Design(root)
    d.apply(rover.commands(near=LATE))
    with tempfile.TemporaryDirectory() as t:
        spec, triangles, _ = room.survey(scan.read(lane(Path(t))), "lane.obj", unit="m", up="z")
    d.apply([{"do": "store_room", "room": spec, "triangles": triangles}, {"do": "place_in_room", "at": [STARTS, LANE[1] * 500], "turn": 0}])
    moves.keep(root, moves.make(d.data, "Drive to the wall", [], ASK))
    return d


def measured(d: Design, n: int) -> dict:
    """What a simulation showed, in numbers."""
    r = runs.reader(d.root, n)
    x = r.line("x(base)").y
    return {"run": n, "travel_mm": round(float(x[-1] - x[0]), 1), "left_to_the_wall_mm": round(float(FREE - x[-1] + x[0]), 1), "top_speed_m_s": round(float(r.line("speed(base)").highest()[0]), 3),
            "hardest_hit_m_s": round(r.hits()[0], 3), "program_said": [f"{s} at {t:.2f} s" for t, s in r.more["told"]["A1"] if s.startswith("off:")],
            "goals": {g["id"]: g["state"] for g in goals.standing(d)}}


def lines(d: Design, n: int, to: Path):
    r = runs.reader(d.root, n)
    got = {k: r.line(q) for k, q in LINES.items()}
    t = np.linspace(0, ASK["seconds"], 601)
    with open(to, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time s", *got])
        w.writerows([f"{x:.4g}" for x in row] for row in zip(t, *(np.interp(t, y.x, y.y) for y in got.values())))


def tell(title: str, got: dict):
    bad = [k for k, s in got["goals"].items() if s != "met"]
    print(f"{title}: {got['travel_mm']:.0f} mm, {got['left_to_the_wall_mm']:.0f} mm left to the wall, {len(got['goals']) - len(bad)} of {len(got['goals'])} goals met" + (f", missed: {', '.join(bad)}" if bad else ""), flush=True)


def expect(ok: bool, what: str):
    if not ok:
        raise SystemExit(f"FAIL {what}")


def main(root: Path) -> int:
    began = time.time()
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} isn't empty. Give a new folder")
    root.mkdir(parents=True, exist_ok=True)
    d = made(root)
    first = motion.save(root, d.data, motion.simulate(d.data, d.params, **ASK), ASK)
    d.apply([{"do": "add_goal", "id": k, "expect": e, "why": why} for k, (e, why) in GOALS.items()])
    late = measured(d, first)
    tell("1. The program that reacts too late", late)
    expect(late["goals"]["clear"] == "missed", "the late program should have come too close to the wall")
    try:
        release.make(d, "too-late", "Must be refused", "demo.py")
        expect(False, "a rover that misses its goal was released")
    except CommandError as e:
        print(f"2. Releasing it is refused: {e}")
    d.apply({"do": "edit_code", "ref": "A1", "file": "main.ino", "old": f"NEAR = {LATE},", "new": f"NEAR = {rover.STOP_US},"})
    expect({g["state"] for g in goals.standing(d)} == {"old"}, "results of the old program still count for the new one")
    print("3. The program now switches off at 39 cm, so none of the old results count")
    second = goals.again(d)[-1]
    good = measured(d, second)
    tell("4. The corrected program", good)
    expect(set(good["goals"].values()) == {"met"}, "the corrected program should meet every goal")
    to = release.make(d, "A", "Stops at least 200 mm before the wall in simulation", "demo.py")
    a = release.about(to)
    wrong = release.verify(to) or release.judged_again(to)
    expect(not wrong, f"the release doesn't hold: {wrong}")
    accepted = [r["what"] for r in a["rows"] if r["state"] == release.WAIVED]
    expect(not accepted, f"something was accepted instead of solved: {accepted}")
    print(f"5. Release A: {len(a['rows'])} checks hold, none of them accepted by hand, and all come out the same from its files alone")
    for w in a["warnings"]:
        print(f"   Still open: {w['what']}. {w['said']}")
    lines(d, first, root / "too-late.csv")
    lines(d, second, root / "corrected.csv")
    (root / "result.json").write_text(json.dumps({"too_late": late, "corrected": good, "checks": len(a["rows"]), "warnings": a["warnings"], "firmware": a["firmware"], "seconds": round(time.time() - began),
                                                  "tools": {toolchain.shown(k): x["version"] for k, x in a["tools"].items() if x["version"]}}, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"Done in {time.time() - began:.0f} s. The numbers are in {root / 'result.json'}, the graphs in the .csv files, the release in {to}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(Path(sys.argv[1]).resolve()))
