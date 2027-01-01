"""Checks parts and movement in a process of its own, kept between checks. Sharing one with the app's window makes the window stall for seconds."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from . import alerts, bound
from .doc import Design
from .mech.apart import boxes_of
from .rules import Context, Finding, Report, check


class Checker:
    def __init__(self):
        self.process: subprocess.Popen | None = None

    def run(self, python: str, data: dict, apart, root=None, watch=False) -> Report:
        """The report. apart is told early how the design comes apart, as mech.apart.exploded takes it, since the checks take longer.
        watch: this is the design as it is now, so remember what was found, to tell later which change brought something new."""
        for last in (False, True):
            if self.process is None or self.process.poll() is not None:
                self.process = _start(python)
            try:
                return self._ask({"data": data, "root": str(root) if root else None, "watch": watch}, apart)
            except (OSError, ValueError):
                self.stop()
                if last:
                    raise

    def _ask(self, job, apart) -> Report:
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        while line := self.process.stdout.readline():
            told = json.loads(line)
            if "apart" in told:
                apart(told["apart"])
            else:
                return Report([Finding(**f) for f in told["findings"]], told["device_state"], told["ran"], told["met"])
        raise ValueError("the checks stopped by themselves")

    def stop(self):
        if self.process:
            self.process.kill()
            self.process = None


def _start(python: str) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8"}
    return bound.to_me(subprocess.Popen([python, "-m", "atlas.checker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))


def answers(data: dict, root=None, watch=False):
    design = Design.from_data(data)
    design.root = Path(root) if root else None
    ctx, apart = Context(design), {"boxes": {}, "steps": []}
    try:
        ctx.model.order = ctx.model.removal_order()
        apart = {"boxes": boxes_of(ctx.model), "steps": ctx.model.order}
    except Exception:
        traceback.print_exc()
    yield {"apart": apart}
    report = check(design, ("mech", "chip", "code", "sim"), ctx)
    if root and watch:
        try:
            alerts.date(design.root, data, report.findings, "mech")
        except Exception:       # not knowing since when is no reason to hide what is wrong
            traceback.print_exc()
    yield asdict(report)


def main():
    # What libraries print must not get in between the answers.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    try:
        for line in sys.stdin:
            for a in answers(**json.loads(line)):
                print(json.dumps(a, default=lambda v: v.item() if hasattr(v, "item") else list(v)), file=out, flush=True)
    except OSError:
        os._exit(0)     # the app has gone


if __name__ == "__main__":
    main()
