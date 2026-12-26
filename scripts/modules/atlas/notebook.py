"""What was tried, decided and found out about a design, so that a new chat doesn't start from nothing."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .doc import CommandError, locked

FILE = "notes.json"
KINDS = {"tried": "what was tried and how it went", "decided": "a choice and why", "learned": "a fact that wasn't known", "wants": "what the person wants or doesn't", "open": "what still has to be done or found out"}
MOST, LONGEST = 400, 600


def _path(root) -> Path:
    return Path(root) / ".atlas" / FILE


def every(root) -> list[dict]:
    try:
        got = json.loads(_path(root).read_text(encoding="utf-8"))
        return got if isinstance(got, list) else []
    except (OSError, ValueError):
        return []


def _write(root, notes: list[dict]):
    f = _path(root)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(notes, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)


def add(root, kind: str, text: str, about=(), run: int = 0, version: int = 0) -> int:
    """Keep a note. Returns its number."""
    text = " ".join(str(text).split())
    if kind not in KINDS:
        raise CommandError(f"kind is one of {', '.join(f'{k} ({v})' for k, v in KINDS.items())}")
    if not text or len(text) > LONGEST:
        raise CommandError(f"a note is one to {LONGEST} letters; say the result and the numbers, not the story")
    _path(root).parent.mkdir(parents=True, exist_ok=True)
    with locked(_path(root).with_suffix(".lock")):
        notes = every(root)
        if same := next((n for n in notes if n["kind"] == kind and n["text"] == text), None):
            return same["id"]
        n = max((x["id"] for x in notes), default=0) + 1
        _write(root, [*notes, {"id": n, "time": time.time(), "kind": kind, "text": text, "about": [str(a) for a in about], **({"run": run} if run else {}), **({"version": version} if version else {})}][-MOST:])
    return n


def remove(root, *ids: int):
    with locked(_path(root).with_suffix(".lock")):
        notes = every(root)
        if missing := set(ids) - {n["id"] for n in notes}:
            raise CommandError(f"there is no note {', '.join(map(str, sorted(missing)))}")
        _write(root, [n for n in notes if n["id"] not in ids])


def line(n: dict) -> str:
    where = [*([f"run {n['run']}"] if n.get("run") else []), *([f"version {n['version']}"] if n.get("version") else []), *n["about"][:6]]
    return f"{n['id']}. {time.strftime('%d %b %Y', time.localtime(n['time']))}, {n['kind']}: {n['text']}" + (f" ({', '.join(where)})" if where else "")


def digest(root, most: int = 25) -> str:
    """For the start of a new chat: everything that is wanted, decided or open, and the last things tried and learned."""
    notes = every(root)
    if not notes:
        return ""
    lasting = [n for n in notes if n["kind"] in ("wants", "decided", "open")][-most:]
    rest = [n for n in notes if n not in lasting][-max(most - len(lasting), 8):]
    shown = sorted([*lasting, *rest], key=lambda n: n["id"])
    more = len(notes) - len(shown)
    return "\n".join(["Notes from earlier chats about this design:", *map(line, shown), *([f"There are {more} older ones; atlas_notes searches them."] if more else [])])
