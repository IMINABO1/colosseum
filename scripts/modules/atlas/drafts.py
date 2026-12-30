"""Scratch copies of a design, to try something in without touching the real one."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import time
from pathlib import Path

from . import runs
from .doc import CommandError, Design, check_id

NOW, ABOUT = "now.json", "about.json"
FOLDERS = ("runs",)                     # what a copy starts with besides the design itself
FILES = ("moves.json",)


def _folder(root) -> Path:
    return Path(root) / ".atlas" / "drafts"


def _read(f: Path, default):
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def current(root) -> str:
    """The copy that is being worked in, or nothing."""
    # Work in the background stays in the copy it was started in, or out of any.
    name = os.environ["ATLAS_DRAFT"] if "ATLAS_DRAFT" in os.environ else _read(_folder(root) / NOW, "")
    return name if name and (_folder(root) / name / ABOUT).is_file() else ""


def place(root) -> Path:
    """Where the work goes: the copy's folder, or the design's own."""
    return _folder(root) / name if (name := current(root)) else Path(root)


def use(root, name: str = ""):
    if name:
        _known(root, name)
    _folder(root).mkdir(parents=True, exist_ok=True)
    (_folder(root) / NOW).write_text(json.dumps(name), encoding="utf-8")


def _known(root, name: str) -> dict:
    about = _read(_folder(root) / str(name) / ABOUT, None) if re.fullmatch(r"[A-Za-z_][\w\-+]*", str(name)) else None
    if about is None:
        raise CommandError(f"there is no scratch copy {name!r}; there is {', '.join(every(root)) or 'none'}")
    return about


def every(root) -> dict[str, dict]:
    return {f.parent.name: _read(f, {}) for f in sorted(_folder(root).glob(f"*/{ABOUT}"), key=lambda f: f.stat().st_mtime)}


def start(root, name: str, why: str = "") -> Path:
    """Copy the design as it is now, and work in the copy from here on."""
    name = check_id(name)
    to = _folder(root) / name
    if to.exists():
        raise CommandError(f"there is a scratch copy {name!r} already; use it, or drop it first")
    real = Design(root)
    (to / ".atlas").mkdir(parents=True)
    for folder in FOLDERS:
        for f in (Path(root) / ".atlas" / folder).glob("*"):
            if f.is_file() and f.name != "lock":
                (to / ".atlas" / folder).mkdir(exist_ok=True)
                _same(f, to / ".atlas" / folder / f.name)
    for name_ in FILES:
        if (f := Path(root) / ".atlas" / name_).is_file():
            shutil.copy2(f, to / ".atlas" / name_)
    _kicad_along(real.data, root, to)
    copied = Design(to)
    copied.replace(lambda _: copy.deepcopy(real.data), "assistant", f"Copied from version {real.log()[1]}")
    (to / ABOUT).write_text(json.dumps({"why": why, "from": real.log()[1], "time": time.time(), "base": real.data, "runs": [r["run"] for r in runs.every(root)]}), encoding="utf-8")
    use(root, name)
    return to


def _kicad_along(data: dict, here, there):
    """The KiCad files of a layout that stays in KiCad."""
    if own := data["pcb"].get("kicad"):
        a, b = (Path(x, own["file"]).parent for x in (here, there))
        if a.is_dir() and not b.exists():
            shutil.copytree(a, b)


def _same(f: Path, to: Path):
    try:
        os.link(f, to)          # kept runs are never written again, only replaced
    except OSError:
        shutil.copy2(f, to)


def drop(root, name: str):
    from . import jobs
    _known(root, name)
    if busy := [j["id"] for j in jobs.every(root) if j["state"] == "working" and j.get("draft") == name]:
        raise CommandError(f"job {busy[0]} still works in it; stop it first, or wait for it")
    if current(root) == name:
        use(root)
    shutil.rmtree(_folder(root) / name)


# ---- bringing it back

NOTHING = object()


def merged(base, mine, theirs, path: str = "", clash: list | None = None):
    """Both changes together. Where both changed the same thing, theirs stays and the place goes in clash."""
    if _eq(mine, base) or _eq(mine, theirs):
        return theirs
    if _eq(theirs, base):
        return mine
    if all(isinstance(x, dict) for x in (mine, theirs)) and (isinstance(base, dict) or base is NOTHING):
        b, out = base if isinstance(base, dict) else {}, {}
        for k in [*theirs, *(k for k in mine if k not in theirs)]:
            v = merged(b.get(k, NOTHING), mine.get(k, NOTHING), theirs.get(k, NOTHING), f"{path} {k}".strip(), clash)
            if v is not NOTHING:
                out[k] = v
        return out
    clash.append(path)
    return theirs


def _eq(a, b) -> bool:
    return a is b or a is not NOTHING and b is not NOTHING and a == b


def changes(root, name: str) -> list[str]:
    """What is different in the copy from the design it was made of."""
    about = _known(root, name)
    return runs.changes(about["base"], Design(_folder(root) / name).data)


def bring(root, name: str, author: str, note: str = "") -> tuple[list[str], list[str]]:
    """Make the copy's changes in the real design, as one change. Returns what changed, and where the real one had changed the same thing, which stays."""
    about, clash, said = _known(root, name), [], changes(root, name)
    mine, real = Design(_folder(root) / name).data, Design(root)
    bare = lambda d: {k: v for k, v in d.items() if k != "rev"}

    def change(now):
        clash.clear()
        return {**merged(bare(about["base"]), bare(mine), bare(now), "", clash), "rev": now["rev"]}

    _kicad_along(mine, _folder(root) / name, root)
    real.replace(change, author, note or f"From the scratch copy {name}" + (f": {about['why']}" if about["why"] else ""))
    _runs_back(root, name, about["runs"])
    use(root)
    return said, clash


def _runs_back(root, name: str, had: list[int]):
    """Its simulations count for the real design too, so that goals don't have to be simulated again."""
    here = _folder(root) / name
    fresh = [r for r in runs.every(here) if r["run"] not in had]
    for r in fresh:
        runs.adopt(root, here, r["run"])
