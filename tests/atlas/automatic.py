"""Runs every test on each new commit of a branch by itself, when nobody is at the computer. Nothing starts by itself until a person says "on".

    python tests/atlas/automatic.py status          what came of the last commits
    python tests/atlas/automatic.py now             test the newest commit now, whoever is at the computer
    python tests/atlas/automatic.py on              ask Windows to look every half hour; "off" ends that
    python tests/atlas/automatic.py due             what Windows starts: test the newest commit if it is new and nobody is here

The commit is tested in a folder of its own, so unfinished work isn't tested, and can go on. Results are kept in build/automatic-tests."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=Path(__file__).parent, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8").stdout.strip() or Path(__file__).resolve().parents[2] / ".git").parent
KEPT = ROOT / "build" / "automatic-tests"
TASK = "Colosseum tests"
TAKES = ("scripts/modules/atlas", "tests/atlas", "intern/atlas_mcu", "build_files/utils", "doc/closed-loop-robot", "ATLAS.md", "atlas_deps")
AWAY = 600              # s without a key or the mouse before nobody counts as here
SPARE = 5e9             # bytes that have to be free
MOST = 30               # results that are kept
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def git(*args, **k) -> str:
    p = subprocess.run(["git", *args], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", creationflags=HIDDEN, **k)
    if p.returncode:
        raise SystemExit(f"git {args[0]}: {p.stderr.strip()}")
    return p.stdout.strip()


def away() -> float:
    """How long nobody has touched the keyboard or the mouse, in s."""
    class Last(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("at", ctypes.c_uint)]
    last = Last(ctypes.sizeof(Last))
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last))
    return ((ctypes.windll.kernel32.GetTickCount() - last.at) & 0xFFFFFFFF) / 1000


def on_battery() -> bool:
    now = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(now)
    return now[0] == 0


def not_now() -> str:
    """Why this is no time to begin."""
    if away() < AWAY:
        return "somebody is at the computer"
    if on_battery():
        return "the computer runs on its battery"
    return ""


def results() -> list[dict]:
    """The newest first."""
    out = [json.loads(f.read_text(encoding="utf-8")) for f in KEPT.glob("*/result.json")]
    return sorted(out, key=lambda r: -r["began"])


def only_one():
    """A lock that ends with this program. None if another one has it."""
    import msvcrt
    KEPT.mkdir(parents=True, exist_ok=True)
    f = open(KEPT / "lock", "a+b")
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        f.close()
        return None
    return f


def failed(said: list[str]) -> list[str]:
    return [m[1] for line in said if (m := re.match(r" {5}(test_\w+|import): ", line))]


def test(commit: str, only: list[str], at_once: int) -> dict:
    """Test a commit in a folder that has nothing else in it, and keep what came of it."""
    began, to = time.time(), KEPT / commit[:12]
    to.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="atlas-tests-", ignore_cleanup_errors=True) as t:
        there = [p for p in TAKES if git("ls-tree", "--name-only", commit, "--", p)]
        git("archive", "--format=zip", f"--output={Path(t, 'all.zip')}", commit, "--", *there)
        shutil.unpack_archive(Path(t, "all.zip"), Path(t, "it"))
        (Path(t, "it") / "build" / "lib").mkdir(parents=True)
        for f in (ROOT / "build" / "lib").glob("atlas_*.dll"):
            shutil.copy(f, Path(t, "it", "build", "lib"))
        deps = ROOT / "atlas_deps"
        env = {**os.environ, "ATLAS_DEPS": str(deps / "site"), "ATLAS_YOSYS": str(deps / "yosys"), "ATLAS_NGSPICE": str(deps / "ngspice" / "bin" / "ngspice_con.exe"),
               "ATLAS_ESP32_ROM": str(deps / "esp-rom-elfs" / "esp32_rev300_rom.elf"), "PYTHONIOENCODING": "utf-8"}
        if (cli := deps / "arduino-cli" / "arduino-cli.exe").is_file():
            env.setdefault("ATLAS_ARDUINO_CLI", str(cli))

        def run(names: list[str], at_once: int, log: Path, report: Path) -> tuple[int, list[str]]:
            with open(log, "w", encoding="utf-8") as out:
                code = subprocess.run([sys.executable, str(Path(t, "it", "tests", "atlas", "run_all.py")), *names, "--at-once", str(at_once), "--report", str(report)],
                                      stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env, creationflags=HIDDEN | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)).returncode
            return code, log.read_text(encoding="utf-8").strip().splitlines()
        again = to / "again.txt", to / "again.xml"
        for f in again:
            f.unlink(missing_ok=True)
        code, said = run(only, at_once, to / "log.txt", to / "results.xml")
        wrong, shaky = failed(said), []
        # Tests that talk to a board in real time can fail only because the computer was busy.
        if code and (files := [m[1] for line in said if (m := re.match(r"FAIL (\w+):", line))]):
            code, once_more = run(files, 1, *again)
            still = failed(once_more)
            wrong, shaky = still, [k for k in wrong if k not in still]
    out = {"commit": commit, "title": git("log", "-1", "--format=%s", commit), "began": began, "seconds": round(time.time() - began), "passed": code == 0, "only": only, "said": said[-1] if said else "the tests said nothing",
           "wrong": wrong, "shaky": shaky}
    (to / "result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in results()[MOST:]:
        shutil.rmtree(KEPT / r["commit"][:12], ignore_errors=True)
    return out


def tell(r: dict):
    """A notice at the edge of the screen."""
    words = f"{r['title'][:80]}: {len(r['wrong']) or 'the'} tests failed. {KEPT / r['commit'][:12] / 'log.txt'}"
    script = ("Add-Type -AssemblyName System.Windows.Forms; $n = New-Object System.Windows.Forms.NotifyIcon; $n.Icon = [System.Drawing.SystemIcons]::Warning; $n.Visible = $true; "
              "$n.ShowBalloonTip(20000, 'Colosseum tests failed', $env:ATLAS_SAYS, 'Warning'); Start-Sleep 20; $n.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env={**os.environ, "ATLAS_SAYS": words}, stdin=subprocess.DEVNULL, capture_output=True, creationflags=HIDDEN)


def newest(branch: str, only: list[str], at_once: int, due: bool) -> int:
    commit = git("rev-parse", "--verify", f"refs/heads/{branch}")
    if due and any(r["commit"] == commit and not r["only"] for r in results()):
        return 0
    if due and (why := not_now()):
        print(f"Not now: {why}.")
        return 0
    lock = only_one()
    if lock is None:
        print("Tests are already running.")
        return 0 if due else 1
    with lock:
        if (free := shutil.disk_usage(tempfile.gettempdir()).free) < SPARE:
            print(f"Only {free / 1e9:.1f} GB are free, so nothing was tested.")
            return 1
        r = test(commit, only, at_once)
    print(line(r))
    if due and not r["passed"]:
        tell(r)
    return int(not r["passed"])


def line(r: dict) -> str:
    when = time.strftime("%d %b %H:%M", time.localtime(r["began"]))
    return f"{'ok  ' if r['passed'] else 'FAIL'} {r['commit'][:8]} {when}  {r['title'][:70]}\n     {r['said']}" + (f" Only files with {', '.join(r['only'])}." if r["only"] else "") + (f"\n     Failed: {', '.join(r['wrong'][:8])}" if r["wrong"] else "") + (f"\n     Passed only when run again by themselves: {', '.join(r['shaky'][:8])}" if r.get("shaky") else "")


def task(branch: str) -> list[str]:
    """How Windows is asked to look every half hour. conhost keeps the window away."""
    run = f'conhost.exe --headless "{sys.executable}" "{ROOT / "tests" / "atlas" / "automatic.py"}" due --branch {branch}'
    return ["schtasks", "/Create", "/F", "/TN", TASK, "/SC", "MINUTE", "/MO", "30", "/TR", run]


def ask_windows(args: list[str]) -> int:
    p = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", creationflags=HIDDEN)
    print((p.stdout or p.stderr).strip())
    return p.returncode


def main() -> int:
    p = argparse.ArgumentParser(description="Runs every test on each new commit by itself.")
    p.add_argument("do", choices=("status", "now", "due", "on", "off"))
    p.add_argument("--branch", default="atlas")
    p.add_argument("--only", nargs="*", default=[], help="parts of file names, as in run_all.py")
    p.add_argument("--at-once", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.do == "on":
        if not (ROOT / "tests" / "atlas" / "automatic.py").is_file():
            print(f"{ROOT} isn't on a commit that has this program yet, and Windows would start it there.")
            return 1
        return ask_windows(task(a.branch))
    if a.do == "off":
        return ask_windows(["schtasks", "/Delete", "/F", "/TN", TASK])
    if a.do == "status":
        print("\n".join(line(r) for r in results()[:10]) or "Nothing was tested yet.")
        return 0
    return newest(a.branch, a.only, a.at_once, a.do == "due")


if __name__ == "__main__":
    sys.exit(main())
