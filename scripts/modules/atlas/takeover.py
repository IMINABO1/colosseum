"""Taking over from the assistant. While it is paused only the person changes the design, and when it carries on it is told what they did."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .doc import EMPTY, FILE, CommandError, Paused, _filled, locked

FLAG, BEFORE = "paused.json", "paused_design.json"
MOST, LONG = 60, 240


def _at(root, name: str) -> Path:
    return Path(root) / ".atlas" / name


def paused(root) -> bool:
    return _at(root, FLAG).exists()


def begin(root, **about):
    """From here on nothing the assistant does reaches the design. about: which chat and which assistant."""
    f = _at(root, FLAG)
    f.parent.mkdir(parents=True, exist_ok=True)
    _at(root, BEFORE).unlink(missing_ok=True)
    f.write_text(json.dumps({**about, "time": time.time()}), encoding="utf-8")


def about(root) -> dict:
    try:
        return json.loads(_at(root, FLAG).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def keep(root) -> bool:
    """Keep the design as the assistant left it, to tell later what the person changed. False while a change that began before the pause is still being written."""
    to, design = _at(root, BEFORE), Path(root) / FILE
    if to.exists():
        return True
    try:
        with locked(_at(root, "lock"), .05):
            tmp = to.with_suffix(".tmp")
            tmp.write_text(design.read_text(encoding="utf-8") if design.exists() else json.dumps(EMPTY), encoding="utf-8")
            os.replace(tmp, to)
    except (OSError, CommandError):
        return False
    return True


def before(root) -> dict | None:
    try:
        return _filled(json.loads(_at(root, BEFORE).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def end(root):
    for name in (FLAG, BEFORE):
        for _ in range(50):
            try:
                _at(root, name).unlink(missing_ok=True)
                break
            except PermissionError:     # Windows refuses while the other side is reading it
                time.sleep(.02)


def patient(design):
    """Make work in the background keep its answer until the person is done, where a tool in the chat would be refused."""
    apply = design.apply

    def wait(*a, **k):
        while True:
            while paused(design.root):
                time.sleep(.5)
            try:
                return apply(*a, **k)
            except Paused:
                pass
    design.apply = wait
    return design


def changes(a, b, path="") -> list[str]:
    """What is different, down to the number that changed. Steps, constraints and the like are matched by their id and not by their place."""
    ids = lambda v: isinstance(v, list) and v and all(isinstance(x, dict) and "id" in x for x in v)
    if (ids(a) or a == []) and (ids(b) or b == []) and (a or b):
        a, b = ({x["id"]: x for x in v} for v in (a, b))
        if a == b:
            return [f"{path}: now in the order {', '.join(b)}"]
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in dict.fromkeys([*a, *b]):
            at = f"{path}.{k}" if path else str(k)
            if at == "rev" or a.get(k) == b.get(k) and (k in a) == (k in b):
                continue
            if at == "solids":
                out.append("solids: imported shapes changed")
            elif at == "room.scan":
                out.append("room.scan: another scan")
            elif k not in b:
                out.append(f"{at}: removed")
            elif k not in a:
                out.append(f"{at}: added {_short(b[k])}")
            else:
                out += changes(a[k], b[k], at)
        return out
    return [f"{path}: {_short(a)} → {_short(b)}"]


def _short(v) -> str:
    text = f"{v:.12g}" if isinstance(v, float) else json.dumps(v, ensure_ascii=False)
    return text if len(text) <= LONG else text[:LONG] + "…"


def names(a: dict, b: dict) -> list[str]:
    from .script import differs
    return differs(a, b)


def told(lines: list[str]) -> str:
    if not lines:
        return ""
    more = [f"and {len(lines) - MOST} more; read the design with atlas_get"] if len(lines) > MOST else []
    return "They changed the design themselves:\n" + "\n".join(f"- {line}" for line in [*lines[:MOST], *more]) + \
        "\nThat is how they want it. Build on it and don't put it back. If it stands in the way of what they asked for, say so instead of changing it."


def carry_on(lines: list[str], task: str = "") -> str:
    """What the assistant is started again with. task: what it was doing, for one that doesn't know."""
    return "\n".join(x for x in (
        "[They paused you partway and now press Carry on.]", told(lines) or "They didn't change the design meanwhile.",
        f"What they had asked for: {task}" if task else "",
        "Go on with the task from where you were, not from the start. A step that was refused or cut off by the pause wasn't done." + (" Read again what you rely on first." if lines else "")) if x)

