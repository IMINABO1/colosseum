"""Works out a movement in a process of its own. Sharing one with the app's window makes both several times slower."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from .. import bound
from ..doc import CommandError, Design
from . import motion


def start(python: str) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2]), "PYTHONIOENCODING": "utf-8"}
    return bound.to_me(subprocess.Popen([python, "-m", "atlas.mech.aside"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, encoding="utf-8", errors="replace",
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))


def run(process: subprocess.Popen, root, data: dict, tell, **ask) -> bool:
    """Wait for it, passing on how far it is. False if someone stopped it."""
    said, done = [], False
    try:
        with process.stdin as f:
            json.dump({"root": str(root), "data": data, "ask": ask}, f)
    except OSError:
        pass        # it has already ended, and what it printed says why
    for line in process.stdout:
        try:
            told = json.loads(line)
            what, text = told["atlas"], told["text"]
        except (ValueError, KeyError, TypeError):
            said = [*said, line.rstrip()][-30:]
            continue
        if what == "wrong":
            raise CommandError(text)
        if what == "tell":
            tell(text)
        done = done or what == "done"
    if process.wait() and not done and not getattr(process, "stopped", False):
        print("\n".join(said))
        raise CommandError("the simulation stopped by itself. " + (said[-1] if said else ""))
    return done


def _say(what: str, text=""):
    print(json.dumps({"atlas": what, "text": text}), flush=True)


def main():
    job = json.load(sys.stdin)
    d = Design.from_data(job["data"])
    try:
        motion.save(job["root"], d.data, motion.simulate(d.data, d.params, tell=lambda text: _say("tell", text), **job["ask"]), job["ask"])
    except CommandError as e:
        return _say("wrong", str(e))
    except Exception as e:
        traceback.print_exc()
        return _say("wrong", f"The simulation stopped: {e}")
    _say("done")


if __name__ == "__main__":
    main()
