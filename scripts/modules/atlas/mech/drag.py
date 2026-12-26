"""What it means to drag a part that joints hold: a hinge turns, a slide moves, and a fixed part gets a new place of its own."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..doc import fresh_id
from .model import Model, _mat
from .rules import _limits


def dragged(m: Model, to: dict[str, np.ndarray]) -> tuple[list[dict], list[str]]:
    """The commands that take parts as near as their joints allow to where they were dragged, as 3×4 matrices, and what to tell the person."""
    cmds, said, done = [], [], set()
    for cid, there in to.items():
        chain = _chain(m, cid)
        if any(k in to for k, _ in chain[1:]):      # it goes along with one that was dragged too
            continue
        here = _mat(m.components[cid].loc)
        turn = there[:, :3] @ here[:, :3].T
        move = np.column_stack([turn, there[:, 3] - turn @ here[:, 3]])
        k, j = next(((k, j) for k, j in chain if j is None or j.type not in ("rigid", "fastener")), chain[-1])
        if (j.id if j else cid) in done:
            continue
        if j or k == cid:
            done.add(j.id if j else k)
        if j is None:
            if k != cid:
                cmd, why = _apart(m, chain[0][1], cid, move, k)
                said.append(why)
                cmds += [cmd] if cmd else []
                continue
            old = _mat(m.components[k].loc)
            at = move[:, :3] @ old[:, 3] + move[:, 3]
            cmds.append({"do": "move_component", "id": k, "at": [round(float(v), 2) for v in at], "rot": turns(move[:, :3] @ old[:, :3])})
        elif j.type not in ("revolute", "slider", "cylindrical"):
            said.append(f"{cid} is held by {j.id}, and dragging can't change that kind of joint. Change the joint, or delete it, to move it.")
        elif isinstance(j.data.get("value"), str):
            said.append(f"{j.id} gets its place from a formula, so it can't be dragged. Change the formula instead.")
        else:
            v, why = _along(m, j, cid, move)
            if why:
                said.append(why)
            if v is not None:
                cmds.append({"do": "set_joint", "id": j.id, "changes": {"value": v}})
    return cmds, said


def _apart(m: Model, j, cid: str, move: np.ndarray, root: str) -> tuple[dict | None, str]:
    """The command that takes a part off the place where a fixed joint holds it, and what hangs from it along, and what to say."""
    other = next(e[0] for e in j.ends if e[0] != cid)
    if j.type == "fastener":
        return None, f"{cid} is screwed into {other} by {j.id}. Drag {other}, or delete {j.id} to move the screw by itself."
    if any(isinstance(v, str) for k in ("shift", "tilt") for v in j.data.get(k) or ()):
        return None, f"{j.id} gets its place from a formula, so it can't be dragged. Change the formula instead."
    full = lambda a: np.vstack([a, [0, 0, 0, 1]])
    A, B = ((full(move) if c == cid else np.eye(4)) @ full(_mat(m.components[c].world(n))) for c, n in j.ends)
    plain = full(_mat(m.transform(replace(j, data={k: v for k, v in j.data.items() if k not in ("shift", "tilt")}))))
    off = np.linalg.inv(A) @ B @ np.linalg.inv(plain)
    shift, tilt = [round(float(v), 2) + 0.0 for v in off[:3, 3]], [v + 0.0 for v in turns(off[:3, :3])]
    back = math.hypot(*shift) < .05 and max(map(abs, tilt)) < .05
    cmd = {"do": "set_joint", "id": j.id, "changes": {"shift": None if back or not any(shift) else shift, "tilt": None if back or not any(tilt) else tilt}}
    return cmd, f"{cid} is back in its place on {other}." if back else f"Moved {cid} off its place on {other}. To move everything together, drag {root}. Ctrl Z takes it back."


SHAPES = {"Cube": "block", "Cylinder": "cylinder", "Cone": "cone", "Sphere": "ball", "Icosphere": "ball"}     # what Blender calls it


def drawn(data: dict, shape: str, size: list[float], place: np.ndarray) -> list[dict]:
    """The commands that make a part of a shape somebody drew: how wide it is along its own axes, and the middle of its lowest side as a 3×4 matrix."""
    name, (x, y, z) = SHAPES[shape], (max(round(float(v), 1), .1) for v in size)
    d, up = min(x, y), place[:, 3]
    if name == "block":
        steps = [{"id": "body", "type": "box", "size": [x, y, z]}]
    elif name == "cylinder":
        steps = [{"id": "body", "type": "cylinder", "d": d, "h": z}]
    elif name == "cone":
        steps = [{"id": "side", "type": "sketch", "plane": "XZ", "shapes": [{"polygon": [[0, 0], [round(d / 2, 3), 0], [0, z]]}]}, {"id": "body", "type": "revolve", "sketch": "side", "axis": "Y"}]
    else:
        d = min(d, z)
        up = up + place[:, 2] * size[2] / 2
        steps = [{"id": "half", "type": "sketch", "plane": "XZ", "points": {"m": [0, 0], "low": [0, round(-d / 2, 3)], "top": [0, round(d / 2, 3)]}, "curves": {"round": {"arc": ["m", "low", "top"]}, "straight": {"line": ["top", "low"]}},
                  "constraints": [{"type": "fix", "of": ["m"]}, {"type": "vertical", "of": ["m", "low"]}, {"type": "vertical", "of": ["m", "top"]}, {"type": "diameter", "of": ["round"], "value": d}]},
                 {"id": "body", "type": "revolve", "sketch": "half", "axis": "Y"}]
    comps = data["assembly"]["components"]
    part = name if name not in data["parts"] and name not in comps else fresh_id({*data["parts"], *comps}, name + "_")
    turned = [v + 0.0 for v in turns(place[:, :3])]
    return [{"do": "add_part", "name": part, "title": part.replace("_", " ").capitalize(), "features": steps},
            {"do": "add_component", "part": part, "ground": not any(c.get("ground") for c in comps.values()), "at": [round(float(v), 2) + 0.0 for v in up], **({"rot": turned} if any(turned) else {})}]


def _chain(m: Model, cid: str) -> list[tuple[str, object]]:
    """From a part to what it finally hangs from, each with the joint that holds it."""
    out, seen = [], set()
    while cid and cid not in seen:
        seen.add(cid)
        j = m.joints.get(m.components[cid].via)
        out.append((cid, j))
        cid = next((e[0] for e in j.ends[:2] if e[0] != cid), None) if j else None
    return out


def _along(m: Model, j, cid: str, move: np.ndarray) -> tuple[float | None, str]:
    """The joint value that comes nearest to a drag, and what to say about it."""
    place, axis = m.motion(j, m.moved_by(j))
    one, along = place(j.value + 1), axis[:, 2]
    middle = np.array(m.components[cid].centre)
    if j.type == "revolute":
        way = np.sign(_about(one[:, :3], along))
        if np.abs(move[:, :3] - np.eye(3)).max() > 1e-6:
            step = _about(move[:, :3], along)
        else:
            a, b = (p - axis[:, 3] - along * ((p - axis[:, 3]) @ along) for p in (middle, middle + move[:, 3]))
            if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-3:
                return None, f"{cid} turns on {j.id}. Use Rotate to turn it."
            step = math.degrees(math.atan2(np.cross(a, b) @ along, a @ b))
        unit, digits = "°", 1
    else:
        way = np.sign(one[:, 3] @ along)
        step = float((move[:, :3] @ middle + move[:, 3] - middle) @ along)
        unit, digits = " mm", 2
    v = j.value + float(way) * step
    lim = _limits(m, j)
    if lim and not lim[0] <= v <= lim[1]:
        v = min(max(v, lim[0]), lim[1])
        return round(v, 6), f"{j.id} stops at {v:g}{unit}."
    v = round(v, digits)
    if v == round(j.value, digits):
        return None, f"{j.id} only lets {cid} {'turn' if unit == '°' else 'slide'} one way, and it wasn't dragged that way."
    return v, ""


def _about(turn: np.ndarray, along: np.ndarray) -> float:
    """How far a rotation goes about an axis, in degrees."""
    side = np.cross(along, [1, 0, 0] if abs(along[0]) < .9 else [0, 1, 0])
    side /= np.linalg.norm(side)
    to = turn @ side
    return math.degrees(math.atan2(np.cross(side, to) @ along, side @ to))


def turns(r: np.ndarray) -> list[float]:
    """Angles in the order the design file uses (turn about x, then the new y, then the new z)."""
    b = math.asin(max(-1, min(1, r[0][2])))
    if abs(math.cos(b)) > 1e-6:
        a, c = math.atan2(-r[1][2], r[2][2]), math.atan2(-r[0][1], r[0][0])
    else:
        a, c = math.atan2(r[2][1], r[1][1]), 0.0
    return [round(math.degrees(v), 3) for v in (a, b, c)]
