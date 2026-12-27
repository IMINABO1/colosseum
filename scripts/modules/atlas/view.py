"""What the person has on screen, and which parts are hidden. Kept beside the design, never in it."""
from __future__ import annotations

import fnmatch
import json
import math
import os
import time
from pathlib import Path

from .doc import CommandError

HIDDEN, SCREEN, LOOK, LOOKED, HELD = "hidden.json", "screen.json", "look.json", "looked.json", "held.json"
VIEWS = ("model", "schematic", "wiring", "board")


def _read(root, name, default):
    try:
        return json.loads((Path(root) / ".atlas" / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(root, name, value):
    f = Path(root) / ".atlas" / name
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    for attempt in range(20):
        try:
            return os.replace(tmp, f)
        except PermissionError:     # Windows refuses while the other side is reading it
            time.sleep(.02)
    raise CommandError(f"{f.name} is locked by another program")


def stamp(root, name=HIDDEN) -> int:
    f = Path(root) / ".atlas" / name
    return f.stat().st_mtime_ns if f.exists() else 0


def hidden(root, data) -> list[str]:
    saved = _read(root, HIDDEN, [])
    return [c for c in data["assembly"]["components"] if c in saved]


def groups(data) -> dict[str, list[str]]:
    """The components put together under a name, in the order they are listed."""
    return data["assembly"].get("groups", {})


def pick(data, patterns) -> list[str]:
    """Components by name, by pattern, or by the name of their group."""
    comps, out = list(data["assembly"]["components"]), []
    for p in patterns:
        hit = [p] if p in comps else groups(data).get(p) or fnmatch.filter(comps, str(p))
        if not hit:
            raise CommandError(f"there is no component or group {p!r} (have: {', '.join([*groups(data), *comps][:40]) or 'none yet'})")
        out += hit
    return list(dict.fromkeys(out))


def whole_groups(data, ids) -> tuple[list[str], list[str]]:
    """The groups that are among these components with all their members, and the components left over."""
    whole = [g for g, cs in groups(data).items() if set(cs) <= set(ids)]
    inside = {c for g in whole for c in groups(data)[g]}
    return whole, [c for c in ids if c not in inside]


def change(root, data, hide=(), show=(), only=()) -> list[str]:
    """Hide or show components by name, group or pattern, and return the ones hidden now. only: hide everything else."""
    comps, match = list(data["assembly"]["components"]), lambda patterns: set(pick(data, patterns))
    now = set(comps) - match(only) if only else set(hidden(root, data))
    now = (now | match(hide)) - match(show)
    _write(root, HIDDEN, sorted(now))
    return [c for c in comps if c in now]


def name(data, tag: str) -> str:
    """A selected thing in words: what it is, its name, and enough to tell it apart."""
    kind, _, key = tag.partition(":")
    c = data["circuit"]
    if kind == "component" and key in data["assembly"]["components"]:
        part = data["assembly"]["components"][key]["part"]
        its = next((f", in the group {g}" for g, cs in groups(data).items() if key in cs), "")
        return f"component {key} ({data['parts'][part].get('title', part)}{its})"
    if kind == "thing" and key in (things := (data.get("room") or {}).get("things", {})):
        return f"{key}, a thing in the scanned room{f' of {kg:g} kg' if (kg := things[key].get('mass_kg')) else ''}"
    if kind == "symbol" and key in c["symbols"]:
        return f"symbol {key} ({c['symbols'][key]['type']})"
    if kind == "wire" and key in c["wires"]:
        return f"wire {key} ({c['wires'][key]['from']} to {c['wires'][key]['to']})"
    if kind == "label" and key in c["labels"]:
        return f"label {key} (net {c['labels'][key]['net']})"
    return f"{'board part' if kind == 'part' else kind} {key}"


def home(data, ref: str) -> str | None:
    """The component that carries a circuit part in the model: this design's board, or the bought board the symbol stands for."""
    kinds = {k: data["parts"][c["part"]].get("library") for k, c in data["assembly"]["components"].items()}
    own = data["circuit"]["symbols"][ref]["type"].lower()
    return next((k for k, lib in kinds.items() if lib == own), None) or \
        (next((k for k, lib in kinds.items() if lib == "pcb"), None) if ref in data["pcb"].get("placement", {}) else None)


def find(data, what: str, view: str, fragments=None) -> str:
    """The tag of something named in plain words, or a refusal if that view doesn't show it. fragments: the ids of the pieces of broken parts, by name."""
    if view not in VIEWS:
        raise CommandError(f"view must be one of {', '.join(VIEWS)}")
    c = data["circuit"]
    if view == "model":
        if what in data["assembly"]["components"]:
            return f"component:{what}"
        if what in (data.get("room") or {}).get("things", {}):
            return f"thing:{what}"
        if what in (fragments or {}):
            return f"fragment:{fragments[what]}"
        if what in c["symbols"]:
            if home(data, what):
                return f"symbol:{what}"
            raise CommandError(f"{what} isn't in the model, because it isn't on a board that is in the assembly. Show it in the schematic instead.")
    elif what in c["symbols"]:
        if view == "board" and what not in data["pcb"].get("placement", {}):
            raise CommandError(f"{what} isn't on the board. Show it in the schematic instead.")
        return f"symbol:{what}"
    elif what in c["wires"] and view != "board":
        return f"wire:{what}"
    raise CommandError(f"there is no {what!r} in the {view}")


def look(root, tags: list[str], view: str, wait=6.0, **more) -> str | None:
    """Ask the open app to take the person to something, or for a picture. Returns what it did, or None if no app answered."""
    at = time.time_ns()
    _write(root, LOOK, {"at": at, "tags": tags, "view": view, **more})
    while time.time_ns() - at < wait * 1e9:
        time.sleep(.1)
        done = _read(root, LOOKED, {})
        if done.get("at") == at:
            return done["did"]
    return None


def wanted(root) -> dict:
    return _read(root, LOOK, {})


def answer(root, at: int, did: str):
    _write(root, LOOKED, {"at": at, "did": did})


def describe(data, tab: str, selected: list[str], pick: dict | None = None, hidden=(), panels=(), fragments=None, playing="") -> str:
    """fragments: what each selected piece of a broken part is, by its tag. playing: the moment of the simulation on screen."""
    rows = [f"On the person's screen: the {tab} tab" + (f", showing the {' and the '.join(panels)}." if panels else ".")]
    if playing:
        rows.append(playing)
    if selected:
        whole = whole_groups(data, [t[10:] for t in selected if t.startswith("component:")])[0]
        inside = {f"component:{c}" for g in whole for c in groups(data)[g]}
        rest = [t for t in selected if t not in inside]
        words = [f"the whole group {g} ({len(groups(data)[g])} components)" for g in whole] + [(fragments or {}).get(t) or name(data, t) for t in rest[:40]]
        more = f"; and {len(rest) - 40} more" if len(rest) > 40 else ""
        rows.append('Selected, so this is what "this", "it" or "those" means: ' + "; ".join(words) + more + ".")
    else:
        rows.append("Nothing is selected.")
    if pick and f"component:{pick['component']}" in selected:
        at = ", ".join(f"{v:.1f}" for v in pick["point"])
        rows.append(f"They clicked the {'flat' if pick['flat'] else 'curved'} face {json.dumps(pick['select'])} of {pick['component']}, at [{at}] in the part's own coordinates." + (f" That spot is on {pick['on']}, so they probably mean {pick['on']}." if pick.get("on") else ""))
    if hidden:
        whole, rest = whole_groups(data, hidden)
        rows.append(f"Hidden from view: {', '.join([*(f'the group {g}' for g in whole), *rest])}.")
    return " ".join(rows)


def hold(root, on: bool):
    """Keep the assistant from changing the design, while the person only wants to sketch."""
    if held(root) != on:
        _write(root, HELD, on)


def held(root) -> bool:
    return _read(root, HELD, False)


def save_screen(root, text: str):
    _write(root, SCREEN, text)


def screen(root) -> str:
    return _read(root, SCREEN, "The design isn't open in the app.")


NEAR, FAR = .1, 20000.0     # mm that a 3D view sees, until it is so wide that the ground would be cut off


def reach(distance: float, near: float, far: float) -> tuple[float, float] | None:
    """How near and far a 3D view this wide should see, if that isn't what it sees now. Limits that the person set by hand, so not a doubling of ours, stay.
    Both grow together, or surfaces close to each other would flicker."""
    now, want = far / FAR, 2.0 ** max(math.ceil(math.log2(max(distance, 1e-6) * 40 / FAR)), 0)
    ours = now > .999 and abs(math.log2(now) - round(math.log2(now))) < 1e-3 and math.isclose(near, NEAR * now, rel_tol=1e-3)
    return (NEAR * want, FAR * want) if ours and not math.isclose(want, now, rel_tol=1e-3) else None
