"""The robot in its scanned room for other simulators: what goes round it in MuJoCo and in Isaac, and between what everything may lie that nobody knows exactly."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .elec.circuit import Circuit
from .elec.library import in_words, props_of
from .elec.solve import _val
from .mech import wired
from .mech.coupled import SOFT
from .mech.model import material, material_name
from .mech.motion import _meet, _surfaces, _tilt, ends_of, foot, in_room, solid_of
from .mech.room import Room
from .mech.surroundings import surroundings

KIT = Path(__file__).parent / "kit"         # programs that go along as they are, and need only MuJoCo and NumPy
CLASSES = 29                                # kinds of surface on the robot that each get their own grip; MuJoCo has 32 bits for it
SKIN = 1e-4                                 # m, how thick the room's triangles are in MuJoCo
SMALLEST = 1e-10                            # m2; smaller triangles are errors to MuJoCo
SLIDES = .002                               # m a slide's servo is off when it pushes with all it has


class Place:
    """What is round the robot in MuJoCo, and how each of its surfaces grips it.

    MuJoCo gives a surface one friction, while in Atlas it belongs to two surfaces together. So whatever the robot can touch is there once
    for each kind of surface the robot has, with the friction for just those two, and only that kind meets it."""

    def __init__(self, r, room: Room | None, T: np.ndarray | None):
        """T: from the room's axes to the design's, in m."""
        self.r, self.room, self.around, self.files, self.grips, self.rests, self.bodies = r, room, surroundings(r.data), {}, {}, {}, {}
        self.kinds, self.faces = _surfaces(r.model, r.data)
        self.floor = self.kinds[self.faces["the floor"]]
        mine = list(dict.fromkeys(self.faces[c] for k in r.links for c in k.members))
        self.bit = {k: min(i, CLASSES) for i, k in enumerate(mine)}
        self.robot, self.loose = (1 << (max(self.bit.values()) + 1)) - 1, 1 << (CLASSES + 1)
        self.T = None if T is None else np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, r.lift], [0, 0, 0, 1]]) @ T

    def _made(self, kind: int) -> str:
        return f"grip({self.kinds[kind][0]})"

    def meets(self, c: str, name: str) -> dict:
        """What one of a component's convex pieces touches, for its geom."""
        k = self.faces[c]
        self._note(name, self.kinds[k], self.floor, [self._made(k), "grip(floor)"])
        return {"contype": str(1 << self.bit[k]), "conaffinity": str(self.robot)}

    def stands(self, c: str, name: str) -> list[tuple[float, dict]]:
        """The same for a component that nothing moves and other things stand on: once for each kind of surface that can touch it, with the grip for just those two."""
        mine, out = self.faces[c], []
        for which, bit, k in self._copies():
            out.append((self._note(f"{name}_{which}", self.kinds[k], self.kinds[mine], [self._made(k), *([self._made(mine)] if k != mine else [])]), {"name": f"{name}_{which}", "contype": "0", "conaffinity": str(bit), "priority": "2"}))
        return out

    def _note(self, name: str, a, b, by: list[str]) -> float:
        """Remembers what the friction in the file comes from. rests: what it is until they slip."""
        slides, _, self.rests[name] = _meet(a, b, self.around)
        self.grips[name] = [slides, by]
        return slides

    def _copies(self) -> list[tuple[str, int, int]]:
        """For each kind of surface on the robot: a name for it, its bit and its number."""
        out, seen = [], set()
        for k, bit in self.bit.items():
            if bit not in seen:
                seen.add(bit)
                out.append((f"for_{bit + 1}", 1 << bit, k))
        return out

    def fill(self, asset, world):
        from .robot import _el, _quat
        around, room = self.around, self.room
        if not around.floor:
            return
        tilt = _tilt(around.floor_tilt)
        if room is None or not room.drops.any():
            down = room.stands / tilt[2, 2] if room else 0.0
            _el(world, "geom", name="floor", type="plane", size="0 0 0.05", pos=[0, 0, -down], quat=_quat(tilt), contype="0", conaffinity=str(self.robot | self.loose), rgba="0.55 0.5 0.45 1",
                friction=[around.grip(around.floor_material, around.floor_material), .005, .0001])
        if room is None:
            return
        v, f, tag = room.fixed()
        v = v @ self.T[:3, :3].T + self.T[:3, 3]
        surfaces, keys, names, taken = room.surfaces(), self._keys(), room.names(), {*self.r.model.components, *(k.name for k in self.r.links)}
        moving = [k for k, x in room.things.items() if x.moves]
        for t in np.unique(tag):
            mine = f[tag == t]
            mine = mine[np.linalg.norm(np.cross(v[mine[:, 1]] - v[mine[:, 0]], v[mine[:, 2]] - v[mine[:, 0]]), axis=1) / 2 > SMALLEST]
            if not len(mine):
                continue
            name = self._name(names[t], taken)
            used, mine = np.unique(mine, return_inverse=True)
            self.files[f"{name}.obj"] = _obj(v[used], mine.reshape(-1, 3))
            shade = [*(np.average(room.colour[_rows(room, t)], axis=0) / 255), 1]
            surface = surfaces[t] or self.floor
            _el(asset, "mesh", name=name, file=f"{name}.obj", inertia="shell")
            _el(world, "geom", name=f"{name}_look", type="mesh", mesh=name, contype="0", conaffinity="0", group="2", rgba=shade)       # distance sensors see this, and not what is touched
            for which, bit, k in self._copies() + [("for_things", self.loose, None)] * bool(moving):
                grip = 1.0 if k is None else self._note(f"flex:{name}_{which}", self.kinds[k], surface, [self._made(k), *([keys[t]] if keys[t] else [])])
                x = _el(world, "flexcomp", name=f"{name}_{which}", type="mesh", file=f"{name}.obj", dim="2", rigid="true", radius=SKIN, rgba=shade, group="3")
                _el(x, "contact", contype="0", conaffinity=str(bit), priority="0" if k is None else "2", friction=[grip, .005, .0001], selfcollide="none")
        for k in moving:
            self._thing(asset, world, k, surfaces[names.index(k)], taken)

    def _keys(self) -> list[str]:
        """The range that the grip of each of the room's names follows, or nothing."""
        return ["grip(floor)", "grip(walls)", "grip(walls)", "", *(f"grip({k})" for k in self.room.things)]

    def _name(self, name: str, taken: set) -> str:
        from .robot import _plain
        return _plain(f"room_{name.removeprefix('the ')}", taken)

    def _thing(self, asset, world, k: str, surface, taken: set):
        """Something in the room that can be pushed: the boxes that Atlas has for it, and how it looks."""
        from .robot import _el, _quat
        room, x = self.room, self.room.loose(k)
        name = self.bodies[k] = self._name(k, taken)
        R, p = self.T[:3, :3] @ x.axes, self.T[:3, :3] @ x.centre + self.T[:3, 3]
        b = _el(world, "body", name=name, pos=p, quat=_quat(R))
        _el(b, "freejoint", name=f"{name}_free")
        _el(b, "inertial", pos="0 0 0", mass=x.mass, diaginertia=x.inertia)
        own = room.v[room.f[room.things[k].rows]].reshape(-1, 3)
        self.files[f"{name}.obj"] = _obj((own - x.centre) @ x.axes, np.arange(len(own)).reshape(-1, 3))
        _el(asset, "mesh", name=name, file=f"{name}.obj", inertia="shell")
        _el(b, "geom", name=f"{name}_look", type="mesh", mesh=name, contype="0", conaffinity="0", group="2", rgba=[*(np.average(room.colour[room.things[k].rows], axis=0) / 255), 1])
        for n, box in enumerate(x.boxes):
            q = (box - x.centre) @ x.axes
            middle, sides = q.mean(0), np.array([q[4] - q[0], q[2] - q[0], q[1] - q[0]])
            long = np.linalg.norm(sides, axis=1)
            A = (sides / long[:, None]).T
            A[:, 2] = np.cross(A[:, 0], A[:, 1])
            at = dict(type="box", pos=middle, quat=_quat(A), size=long / 2, group="3")
            on_floor = self._note(f"{name}_{n + 1}", surface, self.floor, [f"grip({k})", "grip(floor)"])
            _el(b, "geom", name=f"{name}_{n + 1}", contype=str(self.loose), conaffinity=str(self.loose), priority="1", friction=[on_floor, .005, .0001], **at)
            for which, bit, mine in self._copies():
                grip = self._note(f"{name}_{n + 1}_{which}", self.kinds[mine], surface, [self._made(mine), f"grip({k})"])
                _el(b, "geom", name=f"{name}_{n + 1}_{which}", contype="0", conaffinity=str(bit), priority="2", friction=[grip, .005, .0001], **at)

    def words(self) -> str:
        things = self.room.things.values()
        free = [x.id for x in things if x.moves]
        return f"With it goes the scanned room {self.room.spec['file']}: {len(self.room.f):,} triangles, {len(things)} thing{'s' * (len(things) != 1)}" + (f", of which {_few(free)} can be pushed." if free else ". None can be pushed.")

    def isaac_grips(self) -> tuple[dict[int, tuple], dict[str, tuple[tuple, list[str]]]]:
        """What Isaac multiplies to get the friction at rest, the one while sliding and the bounce of two surfaces: for each of the room's names, and for each kind of surface on the robot with the parts that have it.
        Those of materials multiply exactly. A friction that was set for one surface is exact between the robot and the floor, and between what it stands on and the room."""
        feet, meet = self.kinds[self.faces[_feet(self.r)]], lambda a, b: np.array(_meet(a, b, self.around))[[2, 0, 1]]
        own = np.sqrt(np.maximum(meet(feet, feet), 1e-9))
        room = {t: meet(feet, s or self.floor) / own for t, s in enumerate(self.room.surfaces())}
        parts, taken = {}, set()
        for k in self.bit:
            name = f"Grip_{_safe(self.kinds[k][0])}"
            while name in taken:
                name += "_"
            taken.add(name)
            parts[name] = tuple(meet(self.kinds[k], self.floor) / np.maximum(room[0], 1e-9)), [c for x in self.r.links for c in x.members if self.faces[c] == k]
        return {t: tuple(v) for t, v in room.items()}, parts

    def isaac_note(self) -> str:
        parts = "; ".join(f"/Room/Robot/{name} to {_few(on)}" for name, (_, on) in self.isaac_grips()[1].items())
        return f"Isaac doesn't take grip from a URDF, so bind these physics materials to the robot's parts there: {parts}. PhysX multiplies them with the room's, which gives each two surfaces the grip they have in Colosseum."

    def notes(self) -> list[str]:
        """What the room loses on the way, and what in it was guessed."""
        if (room := self.room) is None:
            return []
        out = ["Isaac and MuJoCo let nothing break, bend or come loose, as Colosseum does."]
        things = [k for k, x in room.things.items() if x.moves]
        if stiff := [k for k, x in room.things.items() if not x.moves and not x.spec.get("mass_kg") and x.spec.get("moves") is not False]:
            out.append(f"{_few(stiff)} can't be pushed there either, because nobody said what {'they weigh' if len(stiff) > 1 else 'it weighs'}.")
        if things:
            out.append("Where things in the room touch each other or a wall, MuJoCo gives them the grip they have on the floor.")
        if len(self.bit) > CLASSES + 1:
            out.append(f"The robot has {len(self.bit)} kinds of surface. MuJoCo gets the grip of the first {CLASSES + 1} on the room exactly, and the rest share the last one's.")
        if guesses := guessed(room, self.around):
            out.append(f"Guesses that nobody has checked yet: {', '.join(guesses[:10])}{f' and {len(guesses) - 10} more' if len(guesses) > 10 else ''}.")
        return out


def _few(names: list[str]) -> str:
    return in_words(names if len(names) < 6 else [*names[:4], f"{len(names) - 4} more"])


def _rows(room: Room, t: int) -> np.ndarray:
    """The triangles that one of the room's names stands for."""
    if t > 3:
        return list(room.things.values())[t - 4].rows
    return np.flatnonzero(room.label == t)


def _obj(v: np.ndarray, f: np.ndarray) -> str:
    return "\n".join(["# Colosseum, in metres", *(f"v {x:.7g} {y:.7g} {z:.7g}" for x, y, z in v.tolist()), *(f"f {a} {b} {c}" for a, b, c in (f + 1).tolist())]) + "\n"


def guessed(room: Room, around) -> list[str]:
    """What about the room is a guess, in words."""
    words = {"mass_kg": "weight", "material": "material", "friction": "grip", "rest_friction": "grip", "bounce": "bounce"}
    out = [f"the {words[g]} of {k}" for k, x in room.things.items() for g in x.spec.get("guess", ())]
    out += ["what the floor is made of"] * (bool(room.spec["floor"].get("guess")) and room.spec["floor"].get("material") == around.floor_material)
    out += ["what the walls are made of"] * (bool(room.spec["walls"].get("guess")) or not room.spec["walls"].get("material"))
    return list(dict.fromkeys(out))


def around(r) -> tuple[Room, np.ndarray] | None:
    """The scanned room as it lies round the robot, if there is one and it has a floor to stand on."""
    return in_room(r.model, r.data)


# ---- what nobody knows exactly

def ranges(design, r, places: dict[str, Place]) -> dict:
    """Between what each value may lie, as the Will it work? panel has it, and what of the MuJoCo files each one changes, for kit/vary.py. places: by the name of the file."""
    from .trials import unknowns
    data, plain = r.data, {a.joint: a for a in r.axes if a.name == _plain_name(r, a)}
    mats = {m for k in r.links for c in k.members for m in [_made_of(r, c)]}
    out = []
    inside = next((p for p in places.values() if p.room), None)
    room = inside and inside.room
    for u in unknowns(design, {}):
        why = _left_out(u.key, r, plain, mats, room)
        out.append({"key": u.key, "label": u.label, "unit": u.unit, "usual": u.usual, "low": u.low, "high": u.high, "why": u.why, "from": "you" if u.own else "a guess" if "guess" in u.why or "nobody knows" in u.why else "typical, not measured",
                    **({"left_out": why} if why else {})})
    from .robot import SHARE, _closing
    taken = [e.child.name for e in _closing(r)]
    base = r.links[0]
    links = {k.name: _weights(r, k, 1 - SHARE * taken.count(k.name)) for k in r.links}
    return {"about": f"{r.title}, by Colosseum. Each run of a training takes a value from every range, all in it as likely. In % they are a share of the usual. vary.py does it in MuJoCo.",
            "ranges": out,
            "robot": {"base": base.name, "held": r.held, "links": links},
            "things": {k: {"body": inside.bodies[k], "kg": x.spec["mass_kg"]} for k, x in room.things.items() if x.moves} if room else {},
            "joints": {a.joint: _joint(r, a) for a in plain.values()},
            "place": _standing(r, room),
            "files": {name: {"grips": p.grips} for name, p in places.items()},
            **({"isaac": _isaac_terms(r, inside, {x["key"]: x for x in out}, links, plain)} if inside else {})}


def _isaac_terms(r, place: Place, by: dict[str, dict], links: dict, joints: dict) -> dict:
    """The same ranges for Isaac Lab, as the functions of isaaclab.envs.mdp that change such a value and what they take, for an environment's events."""
    out, share = [], lambda key, end: by[key][end] / 100 if key in by else 1.0
    add = lambda func, asset, keys, **params: any(k in by for k in keys) and out.append({"func": func, "asset": asset, "ranges": [k for k in keys if k in by], "params": params})
    room, parts = place.isaac_grips()

    def grips(asset, value, key):
        rests, slides, _ = value
        add("randomize_rigid_body_material", asset, [key], static_friction_range=[rests * share(key, "low"), rests * share(key, "high")], dynamic_friction_range=[slides * share(key, "low"), slides * share(key, "high")], restitution_range=[value[2]] * 2, num_buckets=64, make_consistent=True)
    for name, (value, on) in parts.items():
        grips({"robot": [k.name for k in r.links if set(on) & set(k.members)]}, value, f"grip({place.kinds[place.faces[on[0]]][0]})")
    for name, made in links.items():
        kg = {k: sum(x[0] for x in rows) for k, rows in made.items()}
        ends = [sum(m * share(f"weight({k})", end) for k, m in kg.items()) / sum(kg.values()) for end in ("low", "high")]
        add("randomize_rigid_body_mass", {"robot": [name]}, [f"weight({k})" for k in kg], mass_distribution_params=ends, operation="scale", recompute_inertia=True)
    for t, k in enumerate(place.room.names()):
        if t > 3 and place.room.things[k].moves:
            grips({"room": [k]}, room[t], f"grip({k})")
            if x := by.get(f"weight({k})"):
                add("randomize_rigid_body_mass", {"room": [k]}, [x["key"]], mass_distribution_params=[x["low"], x["high"]], operation="abs", recompute_inertia=True)
    for joint, a in joints.items():
        if (x := by.get(f"{joint}.friction")) and "left_out" not in x:
            add("randomize_joint_parameters", {"robot": [a.name]}, [x["key"]], friction_distribution_params=[x["low"], x["high"]], operation="abs")
    start = {name: [by[key][end] * size for end in ("low", "high")] for name, key, size in (("x", "start(x)", .001), ("y", "start(y)", .001), ("yaw", "start(turn)", math.pi / 180)) if key in by}
    if start and not r.held:
        add("reset_root_state_uniform", "robot", ["start(x)", "start(y)", "start(turn)"], pose_range=start, velocity_range={})
    lean = {k: np.radians([by[f"lean({k})"][end] for end in ("low", "high")]) for k in "xy" if f"lean({k})" in by}
    if lean:
        g, none = place.around.gravity, np.zeros(2)
        sides = [np.sort(g * np.sin(lean.get("y", none))), np.sort(-g * np.sin(lean.get("x", none)))]
        add("randomize_physics_scene_gravity", None, ["lean(x)", "lean(y)"], gravity_distribution_params=[[float(s[i]) for s in sides] + [0.0] for i in (0, 1)], operation="add")
    done = {k for x in out for k in x["ranges"]}
    return {"events": out, "left_out": [k for k in by if k not in done]}


def untaken(about: dict) -> list[str]:
    """What varies in Atlas's own runs and can't in MuJoCo, by why."""
    by = {}
    for x in about["ranges"]:
        if "left_out" in x:
            by.setdefault(x["left_out"], []).append(x["key"])
    out = [f"{_few(keys)} {'has a range that isn' if len(keys) == 1 else 'have ranges that aren'}'t used for training in MuJoCo, because {why}." for why, keys in by.items()]
    if only := [k for k in about.get("isaac", {}).get("left_out", []) if k not in sum(by.values(), [])]:
        out.append(f"{_few(only)} {'varies' if len(only) == 1 else 'vary'} in MuJoCo only, because the ranges for Isaac Lab have no way to change {'that' if len(only) == 1 else 'those'} yet.")
    return out


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")


def _plain_name(r, a) -> str:
    """The name of the axis that the design's value of a joint is about."""
    e = next(e for e in (*r.joints, *r.loops) if a in e.axes)
    return e.id


def _made_of(r, c: str) -> str:
    m = r.model.components[c].material
    return material_name(m) or m


def _left_out(key: str, r, joints, mats, room) -> str:
    """Why vary.py can't change this, or nothing."""
    m = re.fullmatch(r"(grip|weight|strength|start|lean|size)\((.+)\)", key)
    if m and m[1] == "strength":
        return "nothing breaks in MuJoCo"
    if m and m[1] == "size":
        return "the room's shape is fixed in the files"
    if m and m[1] in ("weight", "grip") and m[2] not in mats and m[2] not in ("floor", "walls") and not (room and m[2] in room.things):
        return "it isn't in what was exported"
    if m:
        return ""
    joint, _, what = key.partition(".")
    if joint in joints:
        a = joints[joint]
        if a.follows and what != "friction":
            return f"{joint} follows {a.follows[0].joint}"
        if what in ("torque_nm", "force_n", "friction") or a.motor and what.startswith(f"{a.motor[1]}.") and a.motor[0] in ("motor", "servo"):
            return ""
        return "it isn't in the files"
    if joint in r.data["circuit"]["symbols"]:
        return "the circuit isn't in the files"
    if joint in r.data["params"]:
        return "the shapes are fixed in the files"
    return "it isn't in the files"


def _weights(r, link, keep: float) -> dict:
    """What a link is made of: for each material its mass, centre and inertia about it, in the link's axes. keep: the share that is in the link itself."""
    from .robot import _back, _metres
    out = {}
    for c in link.members:
        comp, s = r.model.components[c], solid_of(r.model.components[c])
        T, kg = _back(link.at) @ _metres(comp.loc), s.volume * material(comp.material)[0] * 1000
        out.setdefault(_made_of(r, c), []).append([kg * keep, *(T[:3, :3] @ s.centre + T[:3, 3]).tolist(), *(T[:3, :3] @ (s.inertia * kg * keep / s.volume) @ T[:3, :3].T).ravel().tolist()])
    return out


def _joint(r, a) -> dict:
    from .robot import _loose
    out = {"name": a.name, "slides": a.slides, "friction": a.friction}
    if not a.motor or a.follows:
        return out
    kind, ref, n = a.motor
    out |= {"motor": kind, "actuator": ref, "loose": _loose(a), "play": a.play}
    if kind == "motor":
        ckt = Circuit(r.data)
        volts, ohm, idle = (float(_val(x, props_of(ckt.devices[ref], ckt.symbols[ref]))) for x in next(m for m in ckt.devices[ref].model if m[0] == "MOTOR")[3:6])
        s = next(s for j, k, s in wired.links(r.data) if k == ref)
        return out | {"volts": volts, "ohm": ohm, "idle": idle, "way": n["way"], "settings": {k: v for k, v in s.items() if k in ("rpm", "mm_s", "stall_nm", "stall_n", "spin_up")}}
    return out | {"most": a.most, "fast": a.fast, "soft": SLIDES if a.slides else SOFT}


def _standing(r, room: Room | None) -> dict:
    """Where the robot stands, for starting it a little further on: the middle of its foot, the way up from the floor, and the room's own axes."""
    e = surroundings(r.data)
    tilt = _tilt(e.floor_tilt)
    at = foot(ends_of(r.model), tilt) + [0, 0, r.lift]
    axes = room.matrix(foot(ends_of(r.model), tilt), tilt)[:3, :3] if room else tilt
    base = r.links[0].at
    from .robot import _quat
    return {"foot": at.tolist(), "axes": axes.tolist(), "tilt": list(e.floor_tilt), "gravity": e.gravity, "robot": [*(base[:3, 3] + [0, 0, r.lift]).tolist(), *_quat(base[:3, :3])]}


# ---- Isaac

def usda(r, place: Place) -> str:
    """The room as USD, for Isaac Sim and Isaac Lab, in the robot's own axes: what stays put as triangles, and what can be pushed as bodies made of boxes. The robot goes in from its URDF."""
    room, e = place.room, place.around
    shares, parts = place.isaac_grips()
    out = ['#usda 1.0', '(', f'    doc = "{_quote(room.spec["file"])} round {_quote(r.title)}, written by Colosseum. Metres and kilograms, Z up. {_quote(place.isaac_note())}"', '    defaultPrim = "Room"', '    metersPerUnit = 1', '    kilogramsPerUnit = 1', '    upAxis = "Z"', ')', '',
           'def Xform "Room"', '{']
    names, taken = room.names(), {"Robot", "Grips"}
    put = lambda deep, *lines: out.extend("    " * deep + line for line in lines)
    paints = {}

    def grips(t: int) -> str:
        name = f"Grip_{_safe(names[t])}"
        paints[name] = shares[t]
        return name

    def mesh(deep, name, v, f, rgb, more=()):
        put(deep, f'def Mesh "{name}"' + " (" * bool(more))
        if more:
            put(deep, '    prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"]', ')')
        low, high = v.min(0), v.max(0)
        put(deep, '{', f'    float3[] extent = [{_three(low)}, {_three(high)}]', f'    int[] faceVertexCounts = [{", ".join(["3"] * len(f))}]', f'    int[] faceVertexIndices = [{", ".join(map(str, f.ravel().tolist()))}]',
            f'    point3f[] points = [{", ".join(_three(p) for p in v)}]', f'    color3f[] primvars:displayColor = [{_three(rgb)}]', '    uniform token subdivisionScheme = "none"', *(f'    {x}' for x in more), '}')

    v, f, tag = room.fixed()
    v = v @ place.T[:3, :3].T + place.T[:3, 3]
    for t in np.unique(tag):
        used, mine = np.unique(f[tag == t], return_inverse=True)
        mesh(1, _name(names[t], taken), v[used], mine.reshape(-1, 3), np.average(room.colour[_rows(room, t)], axis=0) / 255,
             ('uniform token physics:approximation = "none"', f'rel material:binding:physics = </Room/Grips/{grips(t)}>'))
    if not room.drops.any():
        tilt = _tilt(e.floor_tilt)
        put(1, 'def Plane "floor" (', '    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]', ')', '{', '    uniform token axis = "Z"', '    double width = 50', '    double length = 50', f'    color3f[] primvars:displayColor = [{_three([.55, .5, .45])}]',
            f'    rel material:binding:physics = </Room/Grips/{grips(0)}>', *(f'    {x}' for x in _pose(tilt, [0, 0, -room.stands / tilt[2, 2]])), '}')
    for k, x in room.things.items():
        if x.moves:
            _pushed(room.loose(k), room, k, place.T, _name(k, taken), grips(names.index(k)), put, mesh)
    for scope, these in (("Grips", paints), ("Robot", {name: x for name, (x, _) in parts.items()})):
        put(1, f'def Scope "{scope}"', '{')
        for name, (rests, slides, bounce) in these.items():
            put(2, f'def Material "{name}" (', '    prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]', ')', '{', f'    float physics:staticFriction = {rests:.6g}', f'    float physics:dynamicFriction = {slides:.6g}', f'    float physics:restitution = {bounce:.6g}',
                '    uniform token physxMaterial:frictionCombineMode = "multiply"', '    uniform token physxMaterial:restitutionCombineMode = "multiply"', '}')
        put(1, '}')
    return "\n".join([*out, "}"]) + "\n"


def _feet(r) -> str:
    """The component that the robot stands on."""
    from .robot import _metres
    up = _tilt(surroundings(r.data).floor_tilt)[:, 2]
    low = lambda c: float(((solid_of(r.model.components[c]).points @ (T := _metres(r.model.components[c].loc))[:3, :3].T + T[:3, 3]) @ up).min())
    return min((c for k in r.links for c in k.members), key=low)


def _name(name: str, taken: set) -> str:
    from .robot import _plain
    name = _plain(name.removeprefix("the "), taken)
    return name if not name[0].isdigit() else f"_{name}"


def _quote(text: str) -> str:
    return text.replace("\\", "/").replace('"', "'").replace("\n", " ")


def _three(v) -> str:
    return f"({', '.join(f'{x:.7g}' for x in v)})"


def _pose(R: np.ndarray, p) -> list[str]:
    from .robot import _quat
    return [f"quatd xformOp:orient = ({', '.join(f'{x:.10g}' for x in _quat(R))})", f"double3 xformOp:translate = {_three(p)}", 'uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]']


def _pushed(x, room: Room, k: str, T: np.ndarray, name: str, grip: str, put, mesh):
    put(1, f'def Xform "{name}" (', '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]', ')', '{', f'    float physics:mass = {x.mass:.7g}', '    point3f physics:centerOfMass = (0, 0, 0)', f'    float3 physics:diagonalInertia = {_three(x.inertia)}',
        '    quatf physics:principalAxes = (1, 0, 0, 0)', *(f'    {line}' for line in _pose(T[:3, :3] @ x.axes, T[:3, :3] @ x.centre + T[:3, 3])))
    rows = room.things[k].rows
    used, f = np.unique(room.f[rows], return_inverse=True)
    mesh(2, "look", (room.v[used] - x.centre) @ x.axes, f.reshape(-1, 3), np.average(room.colour[rows], axis=0) / 255)
    for n, box in enumerate(x.boxes):
        q = (box - x.centre) @ x.axes
        sides = np.array([q[4] - q[0], q[2] - q[0], q[1] - q[0]])
        long = np.linalg.norm(sides, axis=1)
        A = (sides / long[:, None]).T
        A[:, 2] = np.cross(A[:, 0], A[:, 1])
        pose = _pose(A, q.mean(0))
        put(2, f'def Cube "hit_{n + 1}" (', '    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]', ')', '{', '    double size = 1', '    float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]', '    uniform token purpose = "guide"', f'    rel material:binding:physics = </Room/Grips/{grip}>',
            f'    {pose[0]}', f'    float3 xformOp:scale = {_three(long)}', f'    {pose[1]}', '    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]', '}')
    put(1, '}')
