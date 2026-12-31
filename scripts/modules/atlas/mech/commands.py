from __future__ import annotations

from ..doc import CommandError, Design, check_id, command, fresh_id, get, numbers, real
from ..expr import ExprError, number
from ..view import groups, pick
from . import gdt, gears, loads, push, scale, stack, surroundings  # noqa: F401

JOINTS = ("rigid", "revolute", "slider", "cylindrical", "planar", "ball")
from .meshed import links

JOINT_FIELDS = ("type", "a", "b", "offset", "angle", "flush", "value", "limits", "torque_nm", "force_n", "friction", "rest_friction", "holds_n", "geared", "shift", "tilt")
FASTENER_FIELDS = ("type", "screw", "through", "into", "load_n")


def _material(name) -> str:
    from .model import MATERIALS, material_name
    if known := material_name(name):
        return known
    raise CommandError(f"unknown material {name!r}; use {', '.join(MATERIALS)}")


def _color(c) -> list[float]:
    return [real(v, "color (three numbers from 0 to 1)", least=0, most=1) for v in numbers(c, 3, "color")]


def _length(d, v, what) -> float:
    """Checks a number or "=expression" and returns its value."""
    try:
        return real(number(v, d.params), what)
    except CommandError:
        raise
    except (ExprError, TypeError, ValueError) as e:
        raise CommandError(f"{what}: {e}") from None


def _three(d, v, what):
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise CommandError(f"{what} must be three numbers [x, y, z], not {v!r}")
    for x in v:
        _length(d, x, what)
    return list(v)


def _check_joint(d, j, model=None):
    fields = FASTENER_FIELDS if j.get("type") == "fastener" else JOINT_FIELDS
    if j.get("type") not in (*JOINTS, "fastener"):
        raise CommandError(f"joint type must be one of {', '.join(JOINTS)}, not {j.get('type')!r}")
    if extra := [k for k in j if k not in fields]:
        raise CommandError(f"a {j['type']} joint has no {', '.join(extra)}; it has {', '.join(fields)}")
    if missing := [k for k in (("screw", "through") if j["type"] == "fastener" else ("a", "b")) if not j.get(k)]:
        raise CommandError(f"a {j['type']} joint needs {' and '.join(missing)}")
    if "through" in j and (not isinstance(j["through"], (list, tuple)) or not all(isinstance(t, str) for t in j["through"])):
        raise CommandError(f"through must be a list of holes like [\"lid.h.1\"], not {j['through']!r}")
    for k in ("offset", "angle", "value"):
        if k in j:
            _length(d, j[k], k)
    for k in ("shift", "tilt"):
        if k in j:
            if j["type"] != "rigid":
                raise CommandError(f"only a rigid joint can have a {k}; set {k} to null first")
            j[k] = _three(d, j[k], k)
    if "flush" in j and not isinstance(j["flush"], bool):
        raise CommandError(f"flush must be true or false, not {j['flush']!r}")
    if "limits" in j:
        lo, hi = numbers(j["limits"], 2, "limits")
        if lo > hi:
            raise CommandError(f"limits go from low to high; got {lo:g} to {hi:g}")
        j["limits"] = [lo, hi]
    for k in ("torque_nm", "force_n", "friction", "rest_friction", "load_n", "holds_n"):
        if k in j:
            j[k] = real(j[k], k, least=0)
    _check_ends(d, [j[k] for k in ("a", "b", "screw", "into") if j.get(k)] + list(j.get("through", [])), model)


def _try_part(d: Design, name: str):
    """Refuse a change that breaks the part, so the design on disk always builds."""
    from .model import part_built
    from .part import FeatureError
    try:
        part_built(d.data, d.params, name)
    except FeatureError as e:
        raise CommandError(f"part {name}: {e}") from None


@command
def add_part(d: Design, name: str, material: str = "PETG", features: list | None = None, title: str = "", color: list | None = None, process: str = "3D print"):
    """Create a part you design yourself. features: a list like [{"id":"body","type":"box","size":["=w",40,10]}, ...].
    Feature types and their fields are in atlas_guide("features"). Names for faces: >Z is the outermost face looking up."""
    if check_id(name) in d.data["parts"]:
        raise CommandError(f"part {name!r} already exists")
    d.data["parts"][name] = {"title": title or name.replace("_", " "), "material": _material(material), "process": process, "features": []}
    if color:
        d.data["parts"][name]["color"] = _color(color)
    for f in features or []:
        _add(d, name, f)
    _try_part(d, name)


def _add(d, part, feature, after=None):
    from .part import FEATURES
    p = get(d.data["parts"], part, "part")
    if "library" in p:
        raise CommandError(f"{part} is a bought part and can't be edited")
    f = dict(feature)
    if f.get("type") not in FEATURES:
        raise CommandError(f"unknown feature type {f.get('type')!r}; use {', '.join(FEATURES)}")
    ids = {x["id"] for x in p["features"]}
    f = {"id": check_id(f.get("id") or fresh_id(ids, f["type"] + "_")), **{k: v for k, v in f.items() if k != "id"}}
    if f["id"] in ids:
        raise CommandError(f"{part} already has a feature {f['id']!r}")
    if after is not None and after not in ids:
        raise CommandError(f"{part} has no feature {after!r} to add after; it has {', '.join(sorted(ids))}")
    at = len(p["features"]) if after is None else [x["id"] for x in p["features"]].index(after) + 1
    p["features"].insert(at, f)
    return f["id"]


@command
def add_feature(d: Design, part: str, feature: dict, after: str | None = None):
    """Add one step to a part's history, e.g. {"type":"hole","face":">Z","at":[[10,5]],"size":"M3","kind":"clearance"}."""
    fid = _add(d, part, feature, after)
    _try_part(d, part)
    return fid


@command
def edit_feature(d: Design, part: str, id: str, changes: dict):
    """Change fields of a feature, e.g. {"r": 3}. A value of null removes the field."""
    p = get(d.data["parts"], part, "part")
    f = next((x for x in p.get("features", []) if x["id"] == id), None)
    if f is None:
        raise CommandError(f"{part} has no feature {id!r}")
    from .part import FEATURES
    new = changes.get("id", id)
    if new != id and check_id(new) in {x["id"] for x in p["features"]}:
        raise CommandError(f"{part} already has a feature {new!r}")
    if changes.get("type", f["type"]) not in FEATURES:
        raise CommandError(f"unknown feature type {changes['type']!r}; use {', '.join(FEATURES)}")
    for k, v in changes.items():
        if v is None:
            f.pop(k, None)
        else:
            f[k] = v
    _try_part(d, part)


@command
def delete_feature(d: Design, part: str, id: str):
    """Remove a feature. Refused if later features depend on it."""
    p = get(d.data["parts"], part, "part")
    keep = [x for x in p.get("features", []) if x["id"] != id]
    if len(keep) == len(p.get("features", [])):
        raise CommandError(f"{part} has no feature {id!r}")
    p["features"] = keep
    _try_part(d, part)
    _forget_solids(d)


@command
def set_part(d: Design, name: str, material: str | None = None, color: list | None = None, title: str | None = None, params: dict | None = None, process: str | None = None):
    """Change a part's material, colour ([r,g,b] 0–1), title, a bought part's size, or the process it is made with: 3D print, laser cut, CNC, bought. The process sets how exact its sizes are."""
    p = get(d.data["parts"], name, "part")
    for k, v in (("material", material and _material(material)), ("color", color and _color(color)), ("title", title), ("process", process)):
        if v is not None:
            p[k] = v
    if params:
        p.setdefault("params", {}).update(params)
        _try_part(d, name)


@command
def add_bought_part(d: Design, name: str, library: str, params: dict | None = None, title: str = ""):
    """Add a standard part: screw, nut, washer, standoff, cable_gland, gland_nut, arduino_uno, or "pcb" for this design's own board.
    params e.g. {"size": "M3", "length": 10}."""
    from .hardware import LIBRARY
    if library != "pcb" and library not in LIBRARY:
        raise CommandError(f"unknown bought part {library!r}; use {', '.join([*LIBRARY, 'pcb'])}")
    if check_id(name) in d.data["parts"]:
        raise CommandError(f"part {name!r} already exists")
    d.data["parts"][name] = {"title": title or name.replace("_", " "), "library": library, "params": params or {}}
    _try_part(d, name)


@command
def delete_part(d: Design, name: str):
    """Delete a part that no component uses."""
    get(d.data["parts"], name, "part")
    users = [k for k, c in d.data["assembly"]["components"].items() if c["part"] == name]
    if users:
        raise CommandError(f"{name} is used by {', '.join(users)}; delete those first")
    del d.data["parts"][name]
    _forget_solids(d)


def _forget_solids(d: Design):
    """Drop the solids of imported parts, and the scan of a room, that are gone. Undo and the versions still have them."""
    if "solids" in d.data:
        used = {f.get("solid") for p in d.data["parts"].values() for f in p.get("features", [])} | {(d.data.get("room") or {}).get("scan")}
        d.data["solids"] = {k: v for k, v in d.data["solids"].items() if k in used}
        if not d.data["solids"]:
            del d.data["solids"]


@command
def add_step(d: Design, file: str, parts: dict, components: dict, joints: dict, solids: dict, group: str = ""):
    """Add what was read from a STEP file. Never write this yourself: atlas_import reads the file and sends it."""
    from .model import Model
    asm = d.data["assembly"]
    for new, have, what in ((parts, d.data["parts"], "part"), (components, asm["components"], "component"), (joints, asm["joints"], "joint")):
        for k in new:
            if check_id(k) in have:
                raise CommandError(f"{what} {k!r} already exists; the design changed while {file} was being read. Import it again.")
    for p in parts.values():
        p["material"] = _material(p.get("material", "steel"))
    d.data.setdefault("solids", {}).update(solids)
    d.data["parts"].update(parts)
    asm["components"].update(components)
    asm["joints"].update(joints)
    m = Model.of(d)
    if wrong := [f"part {k}: {e}" for k, e in m.part_errors.items() if k in parts] + [f"{k}: {e}" for k, e in m.joint_errors.items() if k in joints]:
        raise CommandError(f"{file} can't be used. {wrong[0]}")
    if group:
        asm.setdefault("groups", {})[_group_name(asm, group)] = list(components)
    return list(components)


@command
def add_component(d: Design, part: str, id: str | None = None, ground: bool = False, at: list | None = None, rot: list | None = None):
    """Put an instance of a part in the assembly. Ground exactly one component; place the others with add_joint, not with at."""
    get(d.data["parts"], part, "part")
    comps = d.data["assembly"]["components"]
    cid = check_id(id) if id else (part if part not in comps else fresh_id(comps, part + "_"))
    if cid in comps:
        raise CommandError(f"component {cid!r} already exists")
    c = {"part": part}
    if ground:
        c["ground"] = True
    if at is not None:
        c["at"] = _three(d, at, "at")
    if rot is not None:
        c["rot"] = _three(d, rot, "rot")
    comps[cid] = c
    return cid


@command
def move_component(d: Design, id: str, at: list | None = None, rot: list | None = None, ground: bool | None = None):
    """Place a component that no joint holds, or ground it."""
    c = get(d.data["assembly"]["components"], id, "component")
    held = [k for k, j in d.data["assembly"]["joints"].items() if id in _members(j)]
    if (at or rot) and held and not c.get("ground"):
        raise CommandError(f"{id} is held by {', '.join(held)}; change the joint instead")
    for k, v in (("at", at), ("rot", rot)):
        if v is not None:
            c[k] = _three(d, v, k)
    if ground is not None:
        c["ground"] = ground


def _members(j) -> set[str]:
    refs = [j[k] for k in ("a", "b", "screw", "into") if j.get(k)] + list(j.get("through", []))
    return {r.partition(".")[0] for r in refs}


@command
def delete_component(d: Design, id: str):
    """Remove a component and its joints."""
    asm = d.data["assembly"]
    get(asm["components"], id, "component")
    del asm["components"][id]
    for k in [k for k, j in asm["joints"].items() if id in _members(j)]:
        del asm["joints"][k]
    for j in asm["joints"].values():
        if j.get("geared") and j["geared"] not in asm["joints"]:
            del j["geared"]
    _leave(asm, [id])
    from .. import harness
    harness.gone(d.data, id)


def _leave(asm, ids):
    """Take components out of whatever groups they are in. A group nobody is in is gone."""
    left = {name: [c for c in cs if c not in ids] for name, cs in asm.get("groups", {}).items()}
    asm["groups"] = {name: cs for name, cs in left.items() if cs}
    if not asm["groups"]:
        del asm["groups"]


def _group_name(asm, name) -> str:
    name = " ".join(name.split()) if isinstance(name, str) else ""
    if not name or len(name) > 60:
        raise CommandError("a group needs a name, of 60 letters at most")
    if name in asm["components"]:
        raise CommandError(f"{name!r} is already the name of a component; give the group another one")
    return name


@command
def group(d: Design, name: str, members: list):
    """Put components together under a name in the Assembly list, such as "Microbot 1". members: names, or patterns such as "*_2", in the order to list them.
    They leave any group they were in; a group that exists gets them at its end. Only the list changes: nothing moves and no joint is made."""
    asm = d.data["assembly"]
    name, ids = _group_name(asm, name), pick(d.data, [members] if isinstance(members, str) else members)
    if not ids:
        raise CommandError("say which components go in the group")
    order = [*groups(d.data), name]
    _leave(asm, ids)
    left = groups(d.data)
    now = {**left, name: left.get(name, []) + ids}
    asm["groups"] = {k: now[k] for k in dict.fromkeys(order) if k in now}
    return name


@command
def ungroup(d: Design, name: str, members: list | None = None):
    """Break up a group, or only take some members out of it. The components themselves stay."""
    ids = get(groups(d.data), name, "group")
    out = ids if members is None else pick(d.data, members)
    if strangers := [c for c in out if c not in ids]:
        raise CommandError(f"{strangers[0]} isn't in {name}")
    _leave(d.data["assembly"], out)


@command
def rename_group(d: Design, name: str, to: str):
    """Give a group another name."""
    asm = d.data["assembly"]
    get(groups(d.data), name, "group")
    to = _group_name(asm, to)
    if to != name and to in asm["groups"]:
        raise CommandError(f"there is already a group {to!r}")
    asm["groups"] = {to if k == name else k: v for k, v in asm["groups"].items()}


@command
def arrange_groups(d: Design, order: list):
    """Put the groups in this order in the Assembly list. Ones you leave out come after, in the order they had."""
    have = groups(d.data)
    first = {k: get(have, k, "group") for k in order}
    if have:
        d.data["assembly"]["groups"] = {**first, **{k: v for k, v in have.items() if k not in first}}


def _check_ends(d, refs, model=None):
    from .model import Model
    m = model or Model.of(d)
    for r in refs:
        comp, dot, con = r.partition(".")
        if comp in d.data["assembly"]["components"] and comp not in m.components:
            raise CommandError(f"{comp} doesn't build: {m.part_errors.get(d.data['assembly']['components'][comp]['part'])}")
        c = get(m.components, comp, "component")
        if not dot:
            raise CommandError(f"{r!r}: write component.connector")
        c.connector(con)


@command
def add_joint(d: Design, a: str, b: str, type: str = "rigid", id: str | None = None, offset: float | str = 0, angle: float | str = 0,
              flush: bool = False, value: float = 0, limits: list | None = None, torque_nm: float | None = None, force_n: float | None = None, friction: float | None = None, holds_n: float | None = None,
              shift: list | None = None, tilt: list | None = None, rest_friction: float | None = None):
    """Join two connectors, e.g. a="base.rim", b="lid.under". They face each other and their centres meet.
    type: rigid, revolute, slider, cylindrical, planar or ball. offset is a gap along the axis, angle a twist.
    flush: point the same way instead of facing. value: current position; limits [min, max] are swept for collisions.
    torque_nm: what the motor on a revolute joint can deliver; force_n the same for a slider. friction: what it takes to keep the joint moving, in N·m, or N for a slider; rest_friction: what it takes to get it moving, when that is more.
    holds_n: the force in N that pulls a rigid joint apart, for a snap fit, glue or pins in a socket. Without it the joint never lets go when something hits it.
    shift [x, y, z] in mm and tilt [x, y, z] in degrees: a rigid joint only, how far b sits from where the connectors meet, along the axes of a. Dragging a part by hand sets them."""
    if type not in JOINTS:
        raise CommandError(f"joint type must be one of {', '.join(JOINTS)}; use add_fastener for screws")
    joints = d.data["assembly"]["joints"]
    jid = check_id(id) if id else fresh_id(joints, "joint_")
    if jid in joints:
        raise CommandError(f"joint {jid!r} already exists")
    j = {"type": type, "a": a, "b": b}
    for k, v, dv in (("offset", offset, 0), ("angle", angle, 0), ("flush", flush, False), ("value", value, 0), ("limits", limits, None), ("torque_nm", torque_nm, None), ("force_n", force_n, None), ("friction", friction, None), ("rest_friction", rest_friction, None), ("holds_n", holds_n, None), ("shift", shift, None), ("tilt", tilt, None)):
        if v != dv:
            j[k] = v
    _check_joint(d, j)
    joints[jid] = j
    return jid


@command
def add_fastener(d: Design, screw: str, through: list, into: str | None = None, id: str | None = None, load_n: float | None = None):
    """Drive a screw component through clearance holes and into a thread. The screw is placed under the first hole's face.
    e.g. screw="screw_1.seat", through=["lid.h.1"], into="base.post.1". load_n: pull on this screw, checked against its strength."""
    if "." not in screw:
        screw += ".seat"
    joints = d.data["assembly"]["joints"]
    jid = check_id(id) if id else fresh_id(joints, "bolt_")
    if jid in joints:
        raise CommandError(f"joint {jid!r} already exists")
    j = {"type": "fastener", "screw": screw, "through": through, **({"into": into} if into else {}), **({"load_n": load_n} if load_n else {})}
    _check_joint(d, j)
    joints[jid] = j
    return jid


@command
def set_joint(d: Design, id: str, changes: dict):
    """Change a joint's fields, e.g. {"value": 45} to pose it or {"limits": [0, 90]}. null removes a field."""
    j = get(d.data["assembly"]["joints"], id, "joint")
    if "geared" in changes:
        raise CommandError("use gear_joints and ungear_joint for that")
    follow = {}
    if changes.get("value") is not None and "value" in changes and links(d.data["assembly"]["joints"]):
        from .model import Model
        m = Model.of(d)
        if id in m.joints:
            follow = {k: v for k, v in m.spread({id: _length(d, changes["value"], "value")}).items() if k != id}
    for k, v in changes.items():
        if v is None:
            j.pop(k, None)
        else:
            j[k] = v
    _check_joint(d, j)
    for k, v in follow.items():
        d.data["assembly"]["joints"][k]["value"] = round(v, 9)


@command
def delete_joint(d: Design, id: str):
    """Remove a joint or fastener."""
    joints = d.data["assembly"]["joints"]
    get(joints, id, "joint")
    del joints[id]
    for j in joints.values():
        if j.get("geared") == id:
            del j["geared"]


LENGTHS = (4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 30, 35, 40, 45, 50)


@command
def add_screw(d: Design, hole: str, size: str | None = None, length: float | None = None):
    """Screw parts together at a hole, e.g. hole="lid.h.1" (the side the head sits on). Finds every hole lined up behind it,
    needs a threaded one to end in, and picks the size and length that grip properly. Adds the screw part, component and joint."""
    from .model import Model
    from .part import THREADS
    _check_ends(d, [hole])
    m = Model.of(d)
    cid, _, con = hole.partition(".")
    top = m.components[cid]
    if not top.placed:
        raise CommandError(f"{cid} isn't placed yet; join it first")
    first = top.connector(con)
    if first.kind != "hole" or first.thread and not first.d:
        raise CommandError(f"{hole} isn't a hole")
    axis = top.world(con)
    line = []
    for c in m.components.values():
        if c.id == cid or not c.placed:
            continue
        for name, k in c.built.connectors.items():
            if k.kind != "hole" or not k.d:
                continue
            rel = axis.inverse() * c.world(name)
            p = rel.position
            tilt = abs((rel * _unit_z()).position.Z - p.Z)
            facing = (rel * _unit_z()).position.Z - p.Z
            if tilt > .9999 and facing > 0 and (p.X ** 2 + p.Y ** 2) ** .5 < .6 and p.Z < .01:
                line.append((-p.Z, f"{c.id}.{name}", k))
    line.sort(key=lambda t: t[0])
    end = next((i for i, (_, _, k) in enumerate(line) if k.thread and abs(k.d - THREADS[k.thread][0]) < .01), None)
    if end is None:
        raise CommandError(f"nothing threaded lines up behind {hole}; tap a hole there (kind tapped, or a boss with hole M3)")
    depth, into, thread = line[end]
    depth -= first.seat
    size = size or thread.thread
    if size != thread.thread:
        raise CommandError(f"{into} is threaded {thread.thread}, not {size}")
    if first.d < float(size[1:]):
        raise CommandError(f"{hole} is Ø{first.d:g}, too small for {size}; make it a clearance hole")
    dia = float(size[1:])
    if length is None:
        fits = [L for L in LENGTHS if depth + dia <= L <= depth + (thread.depth or 1e9)]
        if not fits:
            raise CommandError(f"no standard {size} screw fits: it must reach {depth + dia:.1f} mm and stop before {depth + thread.depth:.1f} mm. Deepen the thread.")
        length = next((L for L in fits if L >= depth + 1.5 * dia), fits[-1])
    name = f"screw_{size.replace('.', '_')}x{length:g}".replace(".", "_")
    if name not in d.data["parts"]:
        d.data["parts"][name] = {"title": f"Screw {size} × {length:g}", "library": "screw", "params": {"size": size, "length": length}}
    comps = d.data["assembly"]["components"]
    sid = fresh_id(comps, "screw_")
    comps[sid] = {"part": name}
    return add_fastener(d, f"{sid}.seat", [hole, *[r for _, r, _ in line[:end]]], into)


def _unit_z():
    from build123d import Pos
    return Pos(0, 0, 1)
