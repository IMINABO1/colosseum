"""The movements a design is made for, each with a name and the few things worth adjusting, kept so the person can run them again."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from ..doc import CommandError

FILE = "moves.json"
PLAIN = {"seconds": None, "show": [], "release": False, "lift": 0, "drive": {}, "push": [], "throw": {}, "damage": True, "drops": 1, "land": "as it is", "free": [], "circuit": True, "inputs": {}, "under": {}}
OTHER = {"push": "N", "throw": "m/s", "lift": "mm", "time": "s"}


def load(root) -> dict[str, dict]:
    try:
        got = json.loads((Path(root) / ".atlas" / FILE).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def make(data: dict, name: str, controls: list[dict], ask: dict) -> dict:
    """A movement to keep. Refuses what couldn't work, before anything is simulated."""
    name = " ".join(name.split())
    if not 0 < len(name) <= 40:
        raise CommandError("name is what the movement does, in up to 40 letters, such as \"Raise the bridge\"")
    if len(controls) > 5:
        raise CommandError("give at most 5 controls, the ones worth adjusting")
    ask = {k: ask[k] for k in PLAIN if k in ask}
    return {"name": name, "ask": ask, "controls": [_control(c, ask, data["assembly"]["joints"]) for c in controls]}


def keep(root, move: dict):
    """Keep a movement in place of an earlier one with its name. The last one kept comes first."""
    _write(root, {move["name"]: move, **{k: m for k, m in load(root).items() if k != move["name"]}})


def forget(root, name: str):
    _write(root, {k: m for k, m in load(root).items() if k != name})


def usable(data: dict, move: dict) -> bool:
    """Whether everything it moves is still in the design."""
    ask, a = move["ask"], data["assembly"]
    return all(j in a["joints"] for j in [*(ask.get("drive") or {}), *(ask.get("free") or [])]) and all(c in a["components"] for c in [*(p.get("on") for p in ask.get("push") or []), *(ask.get("throw") or {}), *((ask.get("under") or {}).get("load") or {})])


def adjusted(move: dict, values: list[float]) -> dict:
    """What to simulate, with the controls at these values."""
    ask = json.loads(json.dumps(move["ask"]))
    for c, value in zip(move["controls"], values):
        f = value / c["value"]
        if c["of"] == "lift":
            ask["lift"] = value
        elif c["of"] == "push":
            for p in ask["push"]:
                p["force"] = [v * f for v in p["force"]]
        elif c["of"] == "throw":
            for t in ask["throw"].values():
                if "speed" in t:
                    t["speed"] = [v * f for v in t["speed"]]
        elif c["of"] == "time":
            ask["drive"] = {j: plan if not isinstance(plan, list) else [[t * f, v] for t, v in plan] for j, plan in ask["drive"].items()}
            if ask.get("seconds"):
                ask["seconds"] = min(ask["seconds"] * f, 60)
        else:
            for j in c["of"]:
                start = ask["drive"][j][0][1]
                ask["drive"][j] = [[t, start + (v - start) * f] for t, v in ask["drive"][j]]
    return ask


def same(a: dict, b: dict) -> bool:
    """Whether these ask for the same simulation, whichever defaults they leave out."""
    return _full(a) == _full(b)


def _full(ask: dict) -> dict:
    return json.loads(json.dumps(PLAIN | {k: v for k, v in ask.items() if v is not None}), parse_float=lambda v: round(float(v), 6))


def _control(c: dict, ask: dict, joints: dict) -> dict:
    label, of = str(c.get("label", "")).strip(), c.get("of")
    if not label or len(label) > 30:
        raise CommandError("each control needs a label of up to 30 letters, such as \"How far it opens\"")
    drive = {j: sorted(p) for j, p in (ask.get("drive") or {}).items() if isinstance(p, (list, tuple))}
    if isinstance(of, str) and of in OTHER:
        now = {"lift": lambda: ask.get("lift") or 0, "push": lambda: max((math.hypot(*p["force"]) for p in ask.get("push") or []), default=0),
               "throw": lambda: max((math.hypot(*t["speed"]) for t in (ask.get("throw") or {}).values() if "speed" in t), default=0),
               "time": lambda: max((p[-1][0] for p in drive.values()), default=0)}[of]()
        unit, room = OTHER[of], 4.0
    else:
        of = [of] if isinstance(of, str) else [str(j) for j in of or drive]
        if missing := [j for j in of if j not in drive]:
            raise CommandError(f"control {label!r} adjusts {', '.join(missing)}, which drive doesn't move. of is joints in drive, or one of {', '.join(OTHER)}")
        now = max((abs(v - drive[j][0][1]) for j in of for _, v in drive[j]), default=0)
        unit, room = "mm" if of and joints[of[0]]["type"] in ("slider", "cylindrical") else "°", _room(of, drive, joints)
    if not now:
        raise CommandError(f"there is nothing for control {label!r} to adjust in this movement")
    most = c.get("most")
    if most is not None and (not isinstance(most, (int, float)) or not math.isfinite(most) or most < now * .999):
        raise CommandError(f"most for {label!r} is the end of its slider, at least the {now:g} {unit} it has now")
    top = now * room
    if isinstance(of, list) and most:
        top = min(most, top)
    return {"label": label, "of": of, "unit": unit, "value": now, "least": now / 10 if of == "time" else 0.0, "most": top if isinstance(of, list) else most or top}


def _room(of, drive, joints) -> float:
    """How many times further these joints could go before one of them reaches its limit."""
    out = 2.0
    for j in of:
        start, lim = drive[j][0][1], joints[j].get("limits")
        for _, v in drive[j] if lim else ():
            if isinstance(lim[0], (int, float)) and isinstance(lim[1], (int, float)) and abs(v - start) > 1e-9:
                end = lim[1] if v > start else lim[0]
                out = min(out, max((end - start) / (v - start), 1.0))
    return out


def _write(root, moves: dict):
    folder = Path(root) / ".atlas"
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{FILE}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(moves, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, folder / FILE)
