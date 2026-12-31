"""Whether a program of the design may run on this computer. Only the person can say so, in Atlas's own window, for the exact text that they saw. A changed program is asked about again.
A simulation that needs a program leaves a question in a folder of this computer and waits, and any open Atlas shows it."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from . import jobs
from .doc import CommandError

SEEN, WAIT = 8, 900         # s until an open Atlas has shown the question, and until the person has answered
YES, WITHOUT, NO = "yes", "without", "no"
_ENV = re.compile(r"""\b(?:os\.)?(?:environ(?:\s*\[\s*|\s*\.\s*(?:get|pop|setdefault)\s*\(\s*)|getenv\s*\(\s*)["'](\w+)["']""")


def _home() -> Path:
    return Path(os.environ.get("ATLAS_HOME") or Path.home() / "Documents" / "Atlas") / ".atlas" / "allowed_programs"


def key(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()


def settings(files: dict[str, str]) -> list[str]:
    """What a program looks up in the settings of the computer by name, such as the key of an AI service."""
    return list(dict.fromkeys(m[1] for text in files.values() for m in _ENV.finditer(text)))


def allowed(files: dict[str, str]) -> list[str] | None:
    """The settings that this program may have, or None if it may not run."""
    got = jobs._read(_home() / f"{key(files)}.json")
    return got["passed"] if got and got.get("may") else None


def allow(files: dict[str, str], passed=()):
    """For Atlas's own window, when the person says yes there."""
    _write(_home() / f"{key(files)}.json", {"may": True, "passed": list(passed), "at": time.time()})


def _write(f: Path, value: dict):
    f.parent.mkdir(parents=True, exist_ok=True)
    jobs._write(f, value)


class NotAllowed(CommandError):
    """The person hasn't allowed a program to run."""


class _Waiting:
    """Stop ends what runs, and this too."""
    stopped = False

    def kill(self):
        pass


def ask(ref: str, title: str, design: str, files: dict[str, str], without=False) -> str:
    """Ask the person, and wait. Returns YES, or WITHOUT if they can choose that. Refuses if they say no, or if nobody is there."""
    if "bpy" in sys.modules and threading.current_thread() is threading.main_thread() and not sys.modules["bpy"].app.background:
        raise NotAllowed(f"the program of {ref} hasn't been allowed to run on this computer yet. Press Simulate, and Colosseum asks you")
    import psutil
    from .elec.spice import RUNNING
    at, me, answer = time.time_ns(), _Waiting(), {}
    f = _home() / "asking" / f"{at}.json"
    has = [k for k in settings(files) if k in os.environ]
    _write(f, {"at": at, "pid": os.getpid(), "born": psutil.Process().create_time(), "ref": ref, "title": title, "design": design, "files": files, "settings": has, "without": without})
    RUNNING.add(me)
    began = time.time()
    try:
        while True:
            answer = jobs._read(f.with_suffix(".answer")) or answer
            if answer.get("say") in (YES, WITHOUT):
                return answer["say"]
            if answer.get("say") == NO:
                raise NotAllowed(f"the program of {ref} may not run on this computer: the person said no. Nothing was simulated")
            if allowed(files) is not None:
                return YES
            if me.stopped:
                raise NotAllowed("Stopped. The last result is still here.")
            if not answer and time.time() - began > SEEN:
                raise NotAllowed(f"the program of {ref} runs on this computer itself when it is simulated, so the person has to look at it and allow it first, once for each version of it. Open Colosseum and simulate again: it asks there. Nobody else can allow it")
            if time.time() - began > WAIT:
                raise NotAllowed(f"nobody has answered whether the program of {ref} may run on this computer. Simulate again when they are there")
            time.sleep(.1)
    finally:
        RUNNING.discard(me)
        for old in (f, f.with_suffix(".answer")):
            old.unlink(missing_ok=True)


# ---- the side of the window that asks

def asking() -> dict | None:
    """The oldest question that still waits."""
    try:
        names = sorted(n for n in os.listdir(_home() / "asking") if n.endswith(".json"))
    except OSError:
        return None
    for n in names:
        q = jobs._read(_home() / "asking" / n)
        if q and not jobs._alive(q):        # it was stopped while it waited
            (_home() / "asking" / n).unlink(missing_ok=True)
        elif q and (jobs._read(_home() / "asking" / f"{q['at']}.answer") or {}).get("say") not in (YES, WITHOUT, NO):
            return q
    return None


def seen(q: dict):
    _write(_home() / "asking" / f"{q['at']}.answer", {"say": "seen"})


def say(q: dict, what: str, passed=()):
    """What the person answers. passed: the settings that the program gets."""
    if what == YES:
        allow(q["files"], passed)
    _write(_home() / "asking" / f"{q['at']}.answer", {"say": what})


def text(q: dict) -> str:
    """The whole program, with a line above each file if there are several."""
    files = q["files"]
    return "\n".join(f"{f'# ---- {name}\n\n' if len(files) > 1 else ''}{body}" for name, body in files.items())


def question(q: dict) -> str:
    more = f" It asks for {', '.join(q['settings'])} from the settings of this computer." if q["settings"] else ""
    return f"The program of {q['ref']} ({q['title']}) in {q['design']} runs on this computer itself while it is simulated, so it can do what any program here can: read files, change them and use the internet. Read it first.{more}"
