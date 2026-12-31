"""Slow work that goes on by itself, so that the assistant and the chat aren't held up. It outlives both."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .doc import CommandError, locked

KEEP = 30
SLOW = ("atlas_simulate", "atlas_motion", "atlas_trials", "atlas_faults", "atlas_frequency", "atlas_analyse", "atlas_goals", "atlas_tests", "atlas_designs", "atlas_place", "atlas_stress", "atlas_measured", "atlas_reality", "atlas_robot", "atlas_second_opinion", "atlas_dataset", "atlas_harness", "atlas_kicad", "atlas_fpga", "atlas_silicon", "atlas_release")


def _folder(root) -> Path:
    return Path(root) / ".atlas" / "jobs"


def _write(f: Path, value: dict, patience: float = 1.0):
    """Put it in place at once. Windows refuses while another program has the file open, so this tries for that many seconds."""
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, default=str), encoding="utf-8")
    end = time.monotonic() + patience
    while True:
        try:
            return os.replace(tmp, f)
        except PermissionError:
            if time.monotonic() >= end:
                break
            time.sleep(.02)
    raise CommandError(f"{f.name} is locked by another program")


def _read(f: Path) -> dict | None:
    for _ in range(5):
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except PermissionError:     # Windows locks it for a moment while it is being replaced
            time.sleep(.01)
        except (OSError, ValueError):
            return None


def every(root) -> list[dict]:
    """Each job, the oldest first. One whose program is gone without an answer has stopped."""
    out = []
    for f in sorted(_folder(root).glob("[0-9]*.json")):
        if (j := _read(f)) is None:
            continue
        if j["state"] == "working" and not _alive(j) and (_read(f) or j)["state"] == "working" and time.time() - j["begun"] > 20:
            j["state"], j["said"] = "stopped", "It ended without an answer."
        if j["state"] == "working":
            try:
                j["doing"] = f.with_suffix(".doing").read_text(encoding="utf-8")
            except OSError:
                pass
        out.append(j)
    return out


def _alive(j: dict) -> bool:
    import psutil
    try:
        return bool(j.get("pid")) and abs(psutil.Process(j["pid"]).create_time() - j["born"]) < 2
    except psutil.Error:
        return False


def start(root, tool: str, args: dict, then: str = "", thread: str = "", draft: str = "", python: str | None = None, hand=False) -> int:
    """Run one of the slow tools in a program of its own. then: what the assistant means to do with the answer, which also wakes it. hand: the person asked for it, with any tool, and its pictures are kept."""
    if tool not in SLOW and not hand:
        raise CommandError(f"{tool} can't run in the background; {', '.join(SLOW)} can")
    folder = _folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder / "lock"):
        n = max((int(f.stem) for f in folder.glob("[0-9]*.json") if f.stem.isdigit()), default=0) + 1
        _write(folder / f"{n:05d}.json", {"id": n, "tool": tool, "args": args, "then": then, "thread": thread, "draft": draft, "state": "working", "begun": time.time(), "said": "", "told": not then, "hand": hand})
        for old in sorted(folder.glob("[0-9]*.json"))[:-KEEP]:
            if (_read(old) or {}).get("state") != "working":
                for f in (old, old.with_suffix(".doing"), *folder.glob(f"{old.stem}_*.png")):
                    f.unlink(missing_ok=True)
    env = {**os.environ, "ATLAS_PROJECT": str(root), "ATLAS_DRAFT": draft, "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8", **({"ATLAS_AGENT": "you"} if hand else {})}
    # The one in between ends at once, so that nothing that closes this program's children finds the real one.
    go = "import subprocess, sys; subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, creationflags=FLAGS)"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    exe = python or sys.executable
    for extra in (getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0), 0):      # some programs don't let their children out
        try:
            subprocess.run([exe, "-c", go.replace("FLAGS", str(flags | extra)), exe, "-m", "atlas.jobs", str(root), str(n)], env=env, creationflags=flags, check=True, timeout=60, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            continue
        end = time.time() + 60
        while time.time() < end and not (_read(folder / f"{n:05d}.json") or {}).get("pid"):      # until then the design mustn't change
            time.sleep(.05)
        return n
    _write(folder / f"{n:05d}.json", {**_read(folder / f"{n:05d}.json"), "state": "failed", "said": "It couldn't be started."})
    raise CommandError("the work couldn't be started in the background; run the tool itself")


_told: dict = {"file": None, "at": 0.0}


def doing(text: str):
    """How far this program's job is, for whoever waits for it. Nothing where there is no job."""
    if _told["file"] and time.time() - _told["at"] > 1:
        _told["at"] = time.time()
        try:
            _told["file"].write_text(text, encoding="utf-8")
        except OSError:
            pass


def stop(root, n: int) -> str:
    import psutil
    j = next((j for j in every(root) if j["id"] == n), None)
    if j is None:
        raise CommandError(f"there is no job {n}")
    if j["state"] != "working":
        return f"Job {n} has already {'finished' if j['state'] == 'done' else 'ended'}."
    if _alive(j):
        p = psutil.Process(j["pid"])
        for q in [p, *p.children(recursive=True)]:       # itself first, so that it starts nothing in place of what it loses
            try:
                q.kill()
            except psutil.Error:
                pass
    f = _folder(root) / f"{n:05d}.json"
    _write(f, {**_read(f), "state": "stopped", "said": "Stopped.", "ended": time.time()})
    return f"Job {n} is stopped."


def news(root, thread: str = "") -> list[dict]:
    """The jobs of this chat that have ended and whose answer it hasn't had yet."""
    return [j for j in every(root) if j["state"] != "working" and not j["told"] and j["thread"] in ("", thread)]


def told(root, n: int):
    f = _folder(root) / f"{n:05d}.json"
    if (j := _read(f)) and not j["told"]:
        _write(f, {**j, "told": True})


def words(j: dict) -> str:
    """What the assistant is woken with."""
    return f"[Background work, not a message from the person] {line(j)}.\n{j['said'][:12000]}\n\nWhat you meant to do with it: {j['then']}"


TITLES = {"atlas_simulate": "the circuit's simulation", "atlas_motion": "the movement's simulation", "atlas_faults": "the fault tests", "atlas_trials": "the runs with varied values", "atlas_tests": "the code tests", "atlas_frequency": "the frequency test", "atlas_analyse": "the circuit's analysis",
          "atlas_place": "placing the parts", "atlas_stress": "the strength calculation", "atlas_harness": "laying the wires",
          "atlas_measured": "fitting the simulation to the measurement", "atlas_reality": "comparing the real robot with the runs", "atlas_robot": "writing the robot's files", "atlas_second_opinion": "the same movement in MuJoCo", "atlas_dataset": "saving the dataset",
          "atlas_kicad": "KiCad's work on the board", "atlas_fpga": "building the chip for its FPGA", "atlas_silicon": "laying the chip out"}


def title(j: dict) -> str:
    what = TITLES.get(j["tool"], j["tool"].removeprefix("atlas_").replace("_", " "))
    return what[0].upper() + what[1:]


def lasted(j: dict) -> str:
    return long((j.get("ended") or time.time()) - j["begun"])


def long(took: float) -> str:
    m = round(took / 60)
    return f"{took:.0f} s" if took < 120 else f"{m} min" if m < 120 else f"{m // 60} h {m % 60} min"


def line(j: dict) -> str:
    much = lasted(j)
    args = json.dumps(j["args"], ensure_ascii=False)
    return f"Job {j['id']}, {j['tool'].removeprefix('atlas_')} {args[:160]}{'…' * (len(args) > 160)}" + (f" in the scratch copy {j['draft']}" if j.get("draft") else "") + (" asked for by the person" if j.get("hand") else "") + ": " + \
        {"working": f"still working, for {much} so far" + (f" ({j['doing']})" if j.get("doing") else ""), "done": f"finished after {much}", "failed": f"failed after {much}", "stopped": "stopped"}[j["state"]]


def _keep(f: Path, images) -> list[str]:
    out = []
    for i, image in enumerate(images):
        out.append(str(f.with_name(f"{f.stem}_{i}.png")))
        Path(out[-1]).write_bytes(image.data or Path(image.path).read_bytes())
    return out


def main(root: str, n: int):
    """Work out one job. Once its program has said who it is, it has read the design, so later changes don't matter to it."""
    import psutil
    f, me = _folder(root) / f"{n:05d}.json", psutil.Process()
    from . import takeover
    from .agent import server
    server.IN_JOB = True
    d = takeover.patient(server.design())
    server.design = lambda: d
    j = {**_read(f), "pid": me.pid, "born": me.create_time()}
    _write(f, j)
    _told["file"] = f.with_suffix(".doing")
    try:
        out = getattr(server, j["tool"])(**j["args"])
        out = out if isinstance(out, (list, tuple)) else [out]
        end = {"state": "done", "said": "\n".join(x for x in out if isinstance(x, str)), "pictures": _keep(f, [x for x in out if not isinstance(x, str)]) if j.get("hand") else []}
    except Exception as e:
        if not isinstance(e, ValueError) and type(e).__name__ != "ToolError":
            traceback.print_exc()
        end = {"state": "failed", "said": str(e) or type(e).__name__}
    try:
        _told["file"].unlink(missing_ok=True)
    except OSError:     # Windows, while a form reads it. Nobody looks at it once the job has ended
        pass
    if (_read(f) or j)["state"] == "working":
        _write(f, {**j, **end, "ended": time.time()})


if __name__ == "__main__":
    from atlas import jobs      # the one that the tools know, or doing() would find no job
    jobs.main(sys.argv[1], int(sys.argv[2]))
