"""Specialist programs that check or finish what Atlas designs, such as KiCad, nextpnr and OpenROAD: where they are, how they are run, and a record of every answer.

A record says what went in, which program and version looked at it, what it said, and what came out. It passes only if the program ran to its end,
gave every file and number that was asked of it, and found nothing. Once the design changes, its answer is stale.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .doc import CommandError, locked

FOLDER = "outside"
KEEP = 12                       # records of each kind about the same thing
PASS, FAIL, BLOCKED, UNMEASURED, STALE = "pass", "fail", "blocked", "unmeasured", "stale"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HOME = ".atlas-tools"           # in the home folder of Linux


@dataclass
class Tool:
    name: str
    start: list[str]            # what comes before its arguments
    linux: bool = False         # it runs in WSL, so it needs its paths written another way
    env: dict[str, str] = field(default_factory=dict)
    version: str = ""
    at: str = ""                # where it is, if start doesn't end with that

    def path(self, p) -> str:
        return linux(p) if self.linux else str(p)


def linux(p) -> str:
    """A Windows path as WSL sees it."""
    p = Path(p).resolve()
    if not p.drive:
        return p.as_posix()
    if not re.fullmatch(r"[A-Za-z]:", p.drive):
        raise CommandError(f"{p} is on a network drive, which the Linux programs can't reach. Keep the design on a drive of this computer")
    return str(PurePosixPath("/mnt", p.drive[0].lower(), *p.parts[1:]))


def deps(name: str) -> Path | None:
    """A folder of atlas_deps, if it is there."""
    return next((q for p in Path(__file__).resolve().parents if (q := p / "atlas_deps" / name).is_dir()), None)


def in_linux(command: str, seconds: float = 60) -> str | None:
    """What a line of shell says in WSL, or nothing if there is no WSL or it fails. Only for text written here, never for a name from a design."""
    exe = shutil.which("wsl")
    if exe is None:
        return None
    try:
        got = subprocess.run([exe, "--exec", "bash", "-c", command], capture_output=True, timeout=seconds, stdin=subprocess.DEVNULL, creationflags=HIDDEN)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return got.stdout.decode("utf-8", "replace").strip() if got.returncode == 0 else None


def digest(value) -> str:
    """Tells whether what an answer rests on is still the same."""
    raw = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def _folder(root) -> Path:
    return Path(root) / ".atlas" / FOLDER


class Work:
    """One job for programs from outside, in a folder of its own that is kept with its record."""

    def __init__(self, root, kind: str, about: str, basis: str, design: dict | None = None, settings: dict | None = None):
        home = _folder(root)
        home.mkdir(parents=True, exist_ok=True)
        with locked(home / "lock"):
            n = max((int(m[1]) for f in home.iterdir() if (m := re.match(r"(\d+)-", f.name))), default=0) + 1
            self.folder = home / f"{n:05d}-{kind}"
            self.folder.mkdir()
        self.root, self.begun, self.needed, self.ended = root, time.time(), [], False
        self.record = {"id": n, "kind": kind, "about": about, "basis": basis, "design": {k: design[k] for k in ("name", "rev")} if design else {}, "settings": settings or {},
                       "tools": [], "commands": [], "inputs": {}, "files": {}, "metrics": {}, "findings": [], "notes": [], "begun": self.begun, "verdict": BLOCKED, "why": "It didn't finish."}
        self._write()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, _):
        if not self.ended:
            self.end(BLOCKED, str(error) if isinstance(error, CommandError) else f"It stopped with {kind.__name__}: {error}" if kind else "It ended without an answer.")
        return False

    def _write(self):
        tmp = self.folder / "record.tmp"
        tmp.write_text(json.dumps(self.record, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.folder / "record.json")

    def put(self, name: str, content: str | bytes) -> Path:
        """A file that goes in."""
        raw = content if isinstance(content, bytes) else content.encode("utf-8")
        p = self.folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        self.record["inputs"][name] = digest(raw)
        return p

    def run(self, tool: Tool, args: list, seconds: float = 600, fine=(0,)) -> str:
        """Run a program in this job's folder and give what it said. An exit code that isn't in fine ends the job."""
        if tool.name not in (t["name"] for t in self.record["tools"]):
            self.record["tools"].append({"name": tool.name, "version": tool.version, "at": tool.at or tool.start[-1]})
        args = [tool.path(a) if isinstance(a, Path) else str(a) for a in args]
        self.record["commands"].append([tool.name, *args])
        self._write()
        # Linux keeps the time too, so that the program ends even if Windows can't stop it.
        line = [shutil.which("wsl") or "wsl", "--cd", str(self.folder), "--exec", "timeout", "-k", "10", str(int(seconds)), "env", *(f"{k}={v}" for k, v in tool.env.items()), *tool.start, *args] if tool.linux else [*tool.start, *args]
        with (self.folder / "log.txt").open("ab") as log:
            log.write(f"\n$ {tool.name} {' '.join(args)}\n".encode())
            log.flush()
            at = log.tell()
            try:
                code = subprocess.run(line, cwd=self.folder, env=None if tool.linux else {**os.environ, **tool.env}, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=seconds + 30 * tool.linux, creationflags=HIDDEN).returncode
            except subprocess.TimeoutExpired:
                code = 124
            except OSError as e:
                raise CommandError(f"{tool.name} couldn't be started: {e}") from None
        said = (self.folder / "log.txt").read_bytes()[at:].decode("utf-8", "replace")
        if code == 124 and 124 not in fine:
            raise CommandError(f"{tool.name} was stopped after {seconds / 60:.0f} minutes without an answer")
        if code not in fine:
            raise CommandError(f"{tool.name} stopped with an error: {_last(said)}")
        return said

    def read(self, name: str) -> str:
        """A file that had to come out."""
        p = self.folder / name
        if not p.is_file() or not p.stat().st_size:
            raise CommandError(f"{name} should have been made and wasn't, so there is no answer")
        return p.read_text(encoding="utf-8", errors="replace")

    def out(self, *names: str):
        """Files that belong to the answer. One that is missing or empty means that there is no answer."""
        for name in names:
            p = self.folder / name
            if not p.is_file() or not p.stat().st_size:
                raise CommandError(f"{name} should have been made and wasn't, so there is no answer")
            self.record["files"][name] = {"sha256": digest(p.read_bytes()), "bytes": p.stat().st_size}

    def measure(self, **values):
        """Numbers the answer needs. None is one that the program didn't give."""
        self.record["metrics"] |= values
        self.needed += values

    def find(self, message: str, severity: str = "error", **where):
        self.record["findings"].append({"message": message, "severity": severity, **{k: v for k, v in where.items() if v not in (None, "", [], {})}})

    def note(self, text: str):
        self.record["notes"].append(text)

    def end(self, verdict: str = "", why: str = "") -> dict:
        """Close the record. Without a verdict it is worked out: an error fails, a number that is missing leaves it unmeasured."""
        r = self.record
        wrong, missing = [f for f in r["findings"] if f["severity"] == "error"], [k for k in self.needed if r["metrics"].get(k) is None]
        if not verdict:
            verdict = FAIL if wrong else UNMEASURED if missing or not r["commands"] else PASS
            why = why or (f"{len(wrong)} error{'s' * (len(wrong) != 1)}, such as: {wrong[0]['message']}" if wrong else f"No answer for {', '.join(missing)}." if missing else "" if r["commands"] else "Nothing was run.")
        r |= {"verdict": verdict, "why": why, "took": round(time.time() - self.begun, 2)}
        self.ended = True
        self._write()
        for old in [x for x in every(self.root) if (x["kind"], x["about"]) == (r["kind"], r["about"])][:-KEEP]:
            shutil.rmtree(_folder(self.root) / f"{old['id']:05d}-{old['kind']}", ignore_errors=True)
        return r


def _last(said: str) -> str:
    lines = [x.strip() for x in said.splitlines() if x.strip()]
    return next((x for x in lines if re.search(r"\berror\b", x, re.I)), lines[-1] if lines else "it said nothing")[:400]


def every(root) -> list[dict]:
    """The records that are kept, the oldest first."""
    out = []
    for f in sorted(_folder(root).glob("*/record.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def latest(root, kind: str, about: str) -> dict | None:
    return next((r for r in reversed(every(root)) if (r["kind"], r["about"]) == (kind, about)), None)


def folder_of(root, r: dict) -> Path:
    return _folder(root) / f"{r['id']:05d}-{r['kind']}"


def state(root, r: dict | None, basis: str) -> tuple[str, str]:
    """What a record is worth now: its verdict, or stale if the design or one of its files has changed since."""
    if r is None:
        return UNMEASURED, "It hasn't been run."
    if r["basis"] != basis:
        return STALE, "The design has changed since."
    for name, f in r["files"].items():
        try:
            if digest((folder_of(root, r) / name).read_bytes()) == f["sha256"]:
                continue
        except OSError:
            pass
        return STALE, f"{name} isn't the file it made any more."
    return r["verdict"], r["why"]


def words(r: dict, most: int = 12) -> str:
    tools = ", ".join(f"{t['name']} {t['version']}".strip() for t in r["tools"]) or "nothing"
    out = [f"Record {r['id']}, {r['kind']} of {r['about']}: {r['verdict'].upper()}.{' ' + r['why'] if r['why'] else ''} Ran {tools} in {r.get('took', 0):.0f} s on revision {r['design'].get('rev', '?')}."]
    if r["metrics"]:
        out.append(", ".join(f"{k} {'not given' if v is None else f'{v:g}' if isinstance(v, float) else v}" for k, v in r["metrics"].items()))
    out += [f"- {f['severity']}: {f['message']}" for f in r["findings"][:most]]
    if len(r["findings"]) > most:
        out.append(f"- and {len(r['findings']) - most} more in its record.json")
    return "\n".join([*out, *r["notes"]])
