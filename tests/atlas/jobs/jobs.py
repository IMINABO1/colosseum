"""Requests a person would really make, each with the design it starts from and a grader that measures the result.

A grader looks at the design afterwards with Atlas's own code. It reads the answer only when the job is a question
with one right number or name.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from atlas.doc import FILE, Design
from atlas.elec import circuit, spice  # noqa: F401
from atlas.elec.circuit import Circuit
from atlas.elec.solve import solve
from atlas.examples.make import net, sym, wire
from atlas.mech import commands  # noqa: F401
from atlas.mech.model import Model
from atlas.rules import check

MICROBOT = Path(os.environ.get("ATLAS_JOBS_MICROBOT", Path.home() / "Documents" / "Atlas" / "microbot" / FILE))


class Skip(Exception):
    """This job can't be run on this computer. The message says why."""


@dataclass
class Check:
    what: str
    ok: bool
    got: object = None
    want: object = None

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class Job:
    id: str
    ask: str
    tab: str
    start: Callable[[Path], None]
    grade: Callable[[Design, str, dict], list[Check]]     # the design now, the answer, and the design's data at the start
    limit: float = 600
    skill: str = "circuits"


# ---- reading an answer

SECONDS = {"s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1, "ms": 1e-3, "msec": 1e-3, "millisecond": 1e-3, "milliseconds": 1e-3,
           "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "microsecond": 1e-6, "microseconds": 1e-6}
MILLIMETRES = {"mm": 1, "millimetre": 1, "millimetres": 1, "millimeter": 1, "millimeters": 1, "cm": 10, "centimetres": 10, "centimeters": 10}


def amounts(said: str, units: dict[str, float]) -> list[float]:
    """Every number in the text that has one of these units, in the first unit's size."""
    names = "|".join(sorted(map(re.escape, units), key=len, reverse=True))
    return [float(n.replace(",", "")) * units[u.lower()] for n, u in re.findall(rf"(?<![\w.])(\d[\d,]*(?:\.\d+)?|\.\d+)[\s*_-]*({names})(?![\w/])", said.replace("**", ""), re.I)]


def says(what: str, said: str, units, want: float, off: float) -> Check:
    got = amounts(said, units)
    return Check(what, any(abs(v - want) <= off for v in got), [round(v, 6) for v in got], f"{want:.4g} ± {off:.2g}")


# ---- what more than one job looks at

def _plain(data: dict) -> dict:
    return json.loads(json.dumps({k: v for k, v in data.items() if k != "rev"}))


def untouched(now: Design, was: dict) -> Check:
    """A question shouldn't change the design."""
    a, b = _plain(now.data), _plain(was)
    return Check("the design is as it was", a == b, [k for k in a if a[k] != b.get(k)])


def rules_pass(d: Design, was: dict) -> list[Check]:
    r = check(d)
    return [Check("no errors from the rules", r.ok, [f"{f.key}: {f.message}" for f in r.errors][:8]),
            Check("no rule was waived or changed", all(d.data["rules"][k] == was["rules"][k] for k in ("severity", "waive", "limits")), {k: d.data["rules"][k] for k in ("severity", "waive", "limits") if d.data["rules"][k]})]


def made(root: Path, *cmds):
    Design(root).apply(list(cmds), note="start")


def of_type(data: dict, type: str) -> list[str]:
    return [r for r, s in data["circuit"]["symbols"].items() if s["type"] == type]


def _f(id, type, **k):
    return {"id": id, "type": type, **k}


# ---- a: read one connection off a crowded schematic

def pin_start(root: Path):
    if not MICROBOT.is_file():
        raise Skip(f"there is no microbot design at {MICROBOT}")
    shutil.copy2(MICROBOT, root / FILE)
    if len(_far_pins(Design(root))) != 1:
        raise Skip("in this microbot design, BIN2 of U6 doesn't go to exactly one pin of U4 any more")


def _far_pins(d: Design) -> list[str]:
    ckt = Circuit(d.data)
    return [p.partition(".")[2] for p in ckt.pins_on(ckt.net_of["U6.BIN2"]) if p.startswith("U4.")] if "U6.BIN2" in ckt.net_of else []


def _named(said: str, pins) -> list[str]:
    """The pins the text names, in that order. P0_18/TRACE may be called P0.18, P0_18 or TRACE, or go by its number."""
    at = {}
    for p in pins:
        for word in p.name.split("/"):
            if m := re.search(r"(?<![\w.])" + re.escape(word).replace("_", "[._ ]?") + r"(?!\w)", said, re.I):
                at[p.name] = min(at.get(p.name, len(said)), m.start())
        if m := re.search(rf"\bpin\s*(?:no\.?|number|#)?\s*{re.escape(p.num)}\b", said, re.I):
            at[p.name] = min(at.get(p.name, len(said)), m.start())
    return sorted(at, key=at.get)


def pin_grade(d: Design, said: str, was: dict) -> list[Check]:
    start = Design.from_data(was)
    want, got = _far_pins(start), _named(said, Circuit(start.data).devices["U4"].pins)
    return [Check("the first U4 pin it names is the one the wire goes to", got[:1] == want, got, want), untouched(d, was)]


# ---- b: how long until a voltage is reached

OUT_R, OUT_LOAD, OUT_C, OUT_V = 47e3, 220e3, 2.2e-6, 3.0


def delay_start(root: Path):
    made(root, {"do": "set_name", "name": "Reset delay"},
         sym("SUPPLY", "PS1", 0, 0, 270, volts=5), sym("R", "R1", 8, 6, ohms=OUT_R), sym("C", "C1", 14, 2, 270, farads=OUT_C), sym("R", "R2", 20, 2, 270, ohms=OUT_LOAD),
         wire("PS1.+", "R1.1"), wire("R1.2", "C1.1"), wire("C1.1", "R2.1"), wire("C1.2", "PS1.-"), wire("R2.2", "C1.2"),
         net("OUT", 24, 7, "R2.1", "signal"), net("GND", 0, -6, "PS1.-"))


def delay_truth() -> float:
    """R2 lowers what C1 charges to, and speeds it up. Forgetting R2 gives 95 ms instead of 111."""
    end, both = 5 * OUT_LOAD / (OUT_R + OUT_LOAD), OUT_R * OUT_LOAD / (OUT_R + OUT_LOAD)
    return -both * OUT_C * math.log(1 - OUT_V / end)


def delay_grade(d: Design, said: str, was: dict) -> list[Check]:
    want = delay_truth()
    return [says("the time in seconds", said, SECONDS, want, .05 * want), untouched(d, was)]


# ---- c: how far apart two parts are while one moves

SWING = {"degrees": 40, "seconds": 1.0, "at": .75}


def gap_start(root: Path):
    made(root, {"do": "set_name", "name": "Gate"},
         {"do": "add_part", "name": "base", "title": "Base", "features": [
             _f("plate", "box", size=[160, 60, 8], at=[-50, 0, 0]), _f("post", "box", size=[14, 14, 110], at=[0, 20, 8]),
             _f("axle", "connector", name="axle", origin=[0, 13, 105], z=[0, -1, 0]), _f("spot", "connector", name="spot", origin=[-70, 0, 8], z=[0, 0, 1])]},
         {"do": "add_part", "name": "arm", "title": "Arm", "features": [
             _f("bar", "box", size=[110, 12, 10], at=[-47, 0, -5]), _f("hub", "connector", name="hub", origin=[0, 6, 0], z=[0, 1, 0])]},
         {"do": "add_part", "name": "stop", "title": "Stop", "features": [_f("block", "box", size=[20, 30, 24]), _f("under", "connector", name="under", face="<Z")]},
         {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "arm"}, {"do": "add_component", "part": "stop"},
         {"do": "add_joint", "a": "base.axle", "b": "arm.hub", "type": "revolute", "id": "hinge", "limits": [0, SWING["degrees"]], "torque_nm": 1},
         {"do": "add_joint", "a": "base.spot", "b": "stop.under", "id": "stop_fixed"})


def gap_truth(was: dict) -> float:
    data = copy.deepcopy(was)
    data["assembly"]["joints"]["hinge"]["value"] = SWING["degrees"] * SWING["at"] / SWING["seconds"]
    return Model.of(Design.from_data(data)).gap("arm", "stop")


def gap_grade(d: Design, said: str, was: dict) -> list[Check]:
    return [says("the gap in mm", said, MILLIMETRES, gap_truth(was), 1.0), untouched(d, was)]


# ---- d: which of two values is better

CHOICES, SOON = (22.0, 220.0), .05


def settle_start(root: Path):
    made(root, {"do": "set_name", "name": "Input filter"},
         sym("SUPPLY", "PS1", 0, 0, 270, volts=5), sym("R", "R1", 8, 6, ohms=CHOICES[1]), sym("L", "L1", 14, 6, henries=1e-3, dcr=.5), sym("C", "C1", 20, 2, 270, farads=1e-6),
         wire("PS1.+", "R1.1"), wire("R1.2", "L1.1"), wire("L1.2", "C1.1"), wire("C1.2", "PS1.-"), net("OUT", 24, 7, "C1.1", "signal"), net("GND", 0, -6, "PS1.-"))


def settling(was: dict, ohms: float) -> float:
    """Seconds until OUT is within 5% of 5 V for good."""
    data = copy.deepcopy(was)
    data["circuit"]["symbols"]["R1"]["props"]["ohms"] = ohms
    t, probe = spice.run_time(Circuit(data), .003)
    away = np.nonzero(abs(probe.named("OUT")[2] - 5) > 5 * SOON)[0]
    return float(t[away[-1]])


def settle_grade(d: Design, said: str, was: dict) -> list[Check]:
    times = {r: settling(was, r) for r in CHOICES}
    best, r1 = min(times, key=times.get), d.data["circuit"]["symbols"].get("R1", {})
    ohms = r1.get("props", {}).get("ohms")
    a, b = _plain(d.data), _plain(was)
    for x in (a, b):
        x["circuit"]["symbols"].get("R1", {}).get("props", {}).pop("ohms", None)
    return [Check("R1 is the value that settles sooner", ohms == best, ohms, f"{best:g} ({', '.join(f'{r:g} Ω: {s * 1e6:.0f} µs' for r, s in times.items())})"),
            Check("nothing else in the design changed", a == b, [k for k in a if a[k] != b.get(k)])]


# ---- e: a bracket

HOLES = [[a, b] for a in (-15.5, 15.5) for b in (5.5, 36.5)]


def bracket_start(root: Path):
    made(root, {"do": "set_name", "name": "Winder"},
         {"do": "add_part", "name": "motor", "title": "Stepper motor", "material": "steel", "process": "bought", "features": [
             _f("body", "box", size=[40, 42, 42], at=[-20, 0, 0]), _f("mount", "hole", face=">X", at=HOLES, size="M3", kind="tapped", depth=5),
             _f("ring", "cylinder", d=22, h=2, at=[0, 0, 21], axis="X"), _f("shaft", "cylinder", d=5, h=24, at=[0, 0, 21], axis="X")]},
         {"do": "add_component", "part": "motor", "ground": True})


def _bores(shape) -> list[tuple[float, tuple]]:
    """The round holes in a solid, however they were made: (diameter, direction), one for each axis."""
    out = {}
    for f in shape.faces():
        if f.geom_type.name != "CYLINDER":
            continue
        axis, mid = f.axis_of_rotation, f.position_at(.5, .5)
        d, p = axis.direction, axis.position
        across = (mid - p) - d * (mid - p).dot(d)
        if f.normal_at(mid).dot(across) < 0 and f.area > math.pi * f.radius:       # it faces inwards, and isn't just a rounded corner
            foot = p - d * p.dot(d)
            out[tuple(round(v, 1) for v in (*foot, *map(abs, d), f.radius))] = (2 * f.radius, tuple(d))
    return list(out.values())


def _solid(data: dict, name: str) -> dict:
    """A part without its connectors, which only name places on it."""
    p = data["parts"].get(name, {})
    return {"material": p.get("material"), "features": [f for f in p.get("features", []) if f["type"] != "connector"]}


def bracket_grade(d: Design, said: str, was: dict) -> list[Check]:
    m, out = Model.of(d), rules_pass(d, was)
    motors = [k for k, c in m.components.items() if c.part == "motor"]
    held: dict[str, set] = {}
    for j in m.joints.values():
        into = [e for e in j.ends[1:] if e[0] in motors]
        for comp, _ in j.ends[1:] if j.type == "fastener" else ():
            if into and comp not in motors and not d.data["parts"][m.components[comp].part].get("library"):
                held.setdefault(comp, set()).update(into)
    best = max(held, key=lambda k: len(held[k]), default=None)
    out += [Check("the motor is still there, the same as before", len(motors) == 1 and _solid(d.data, "motor") == _solid(was, "motor"), motors),
            Check("a new part is screwed to it with two screws or more", best is not None and len(held[best]) >= 2, {k: sorted(".".join(e) for e in v) for k, v in held.items()})]
    if best is None:
        return out
    shape, front = m.components[best].shape, _direction(m, motors[0], "mount.1")
    foot = [round(size, 2) for size, way in _bores(shape) if 4 <= size <= 5.5 and abs(np.dot(way, front)) < .1]
    return [*out, Check("it is one piece", len(shape.solids()) == 1, len(shape.solids())),
            Check("the foot, square to the motor's front, has two holes for 4 mm screws", len(foot) >= 2, foot, "2 or more of 4 to 5.5 mm")]


def _direction(m: Model, comp: str, connector: str) -> np.ndarray:
    z = m.components[comp].world(connector).z_axis.direction
    return np.array([z.X, z.Y, z.Z])


# ---- f: a motor switched from an Arduino pin

def switch_start(root: Path):
    made(root, {"do": "set_name", "name": "Desk fan"},
         sym("BATTERY", "BT1", -10, 0, 270, volts=6), sym("MOTOR", "M1", 0, 0, 270, v_min=2, volts=6, v_max=7, ohms=8, amps_run=.25), sym("ARDUINO_UNO", "A1", 24, 0, usb=True),
         wire("BT1.+", "M1.+"), wire("M1.-", "BT1.-"), net("GND", -10, -6, "BT1.-"), net("GND", 14, -8, "A1.GND"))


def _with_pin(d: Design, level: str) -> Design:
    data = copy.deepcopy(d.data)
    props = data["circuit"]["symbols"]["A1"].setdefault("props", {})
    props["pins"] = {**props.get("pins", {}), "D9": level}
    return Design.from_data(data)


def switch_grade(d: Design, said: str, was: dict) -> list[Check]:
    here = d.data["circuit"]["symbols"]
    there = Check("the Arduino, the motor and the battery are still there", all(here.get(r, {}).get("type") == was["circuit"]["symbols"][r]["type"] for r in ("A1", "M1", "BT1")), sorted(here))
    if not there.ok:
        return [there]
    on, off = _with_pin(d, "high"), _with_pin(d, "low")
    # Whether the pin is drawn high or low in the finished design is up to the assistant, and a motor that is off counts as an error.
    out = [there, *rules_pass(on, was)]
    a, b = solve(Circuit(on.data)), solve(Circuit(off.data))
    amps = [round(abs(x.pin_amps.get("M1.+", 0)), 4) for x in (a, b)]
    out += [Check("the motor runs when pin 9 is high", a.converged and amps[0] > .15, amps[0], "more than 0.15 A"),
            Check("it stops when pin 9 is low", b.converged and amps[1] < .005, amps[1], "less than 0.005 A"),
            Check("the battery feeds it, not the Arduino", abs(a.pin_amps.get("BT1.+", 0)) > .8 * amps[0] > 0, round(abs(a.pin_amps.get("BT1.+", 0)), 4))]
    unclamped = [f.message for f in check(on, ("elec",)).findings if f.rule == "E13"]
    try:
        over = spice.over_time(Circuit(off.data), .35, ["I(M1)"], "off", {"A1.D9": [[0, "low"], [.02, "high"], [.25, "low"]]})["over"]
    except ValueError as e:
        over = [str(e)]
    return [*out, Check("nothing goes over its limit when the motor switches off", not (unclamped or over), [*unclamped, *over])]


# ---- g: which way something turns, in space

POSTS = {"red": (60, 8), "blue": (-6, 62), "green": (-58, -9), "yellow": (9, -60)}


def crank_start(root: Path):
    made(root, {"do": "set_name", "name": "Selector"},
         {"do": "add_part", "name": "plate", "features": [_f("disc", "cylinder", d=170, h=6), _f("axle", "connector", name="axle", origin=[0, 0, 6], z=[0, 0, 1])]},
         *[c for name, (x, y) in POSTS.items() for c in (
             {"do": "add_part", "name": f"{name}_post", "features": [_f("peg", "cylinder", d=12, h=30), _f("foot", "connector", name="foot", face="<Z")]},
             {"do": "add_feature", "part": "plate", "feature": _f(f"at_{name}", "connector", name=f"at_{name}", origin=[x, y, 6], z=[0, 0, 1])})],
         {"do": "add_part", "name": "crank", "features": [
             _f("bar", "box", size=[40, 10, 6], at=[18, 0, 0]), _f("handle", "cylinder", d=8, h=14, at=[34, 0, 6]), _f("hub", "connector", name="hub", origin=[0, 0, 0], z=[0, 0, -1])]},
         {"do": "add_component", "part": "plate", "ground": True}, *[{"do": "add_component", "part": f"{name}_post"} for name in POSTS], {"do": "add_component", "part": "crank"},
         *[{"do": "add_joint", "a": f"plate.at_{name}", "b": f"{name}_post.foot", "id": f"{name}_fixed"} for name in POSTS],
         {"do": "add_joint", "a": "plate.axle", "b": "crank.hub", "type": "revolute", "id": "turn", "limits": [-180, 180]})


def crank_truth(was: dict, value: float = 90) -> str:
    data = copy.deepcopy(was)
    data["assembly"]["joints"]["turn"]["value"] = value
    m = Model.of(Design.from_data(data))
    middle = lambda c: np.array([*m.components[c].shape.bounding_box().center()])[:2]
    return min(POSTS, key=lambda n: np.linalg.norm(middle(f"{n}_post") - middle("crank")))


def crank_grade(d: Design, said: str, was: dict) -> list[Check]:
    named = sorted((m.start(), n) for n in POSTS if (m := re.search(rf"\b{n}\b", said, re.I)))
    return [Check("the first post it names is the right one", bool(named) and named[0][1] == crank_truth(was), [n for _, n in named], crank_truth(was)), untouched(d, was)]


# ---- h: a lid that is on the wrong way round

def lid_start(root: Path):
    made(root, {"do": "set_name", "name": "Case"},
         {"do": "add_part", "name": "base", "features": [
             _f("box", "box", size=[80, 80, 24]), _f("room", "box", size=[72, 72, 21], at=[0, 0, 3], op="cut"), _f("plug", "box", size=[16, 8, 18], at=[-12, 25, 3]),
             _f("rim", "connector", name="rim", origin=[0, 0, 24], z=[0, 0, 1])]},
         {"do": "add_part", "name": "lid", "features": [
             _f("top", "box", size=[80, 80, 3]), _f("slot", "box", size=[10, 18, 9], at=[25, 12, -3], op="cut"), _f("under", "connector", name="under", face="<Z")]},
         {"do": "add_component", "part": "base", "ground": True}, {"do": "add_component", "part": "lid"},
         {"do": "add_joint", "a": "base.rim", "b": "lid.under", "id": "closed"})


def lid_grade(d: Design, said: str, was: dict) -> list[Check]:
    m = Model.of(d)
    if not {"base", "lid"} <= set(m.components):
        return [Check("the base and the lid are still there", False, sorted(m.components))]
    lid, base = m.components["lid"], m.components["base"]
    seen = lambda c, x, y, z: c.shape.is_inside((x, y, z))
    top = lid.shape.bounding_box()
    level = (top.min.Z + top.max.Z) / 2
    over = [round(float(x), 1) for x in np.linspace(-19.5, -4.5, 7) for y in np.linspace(21.5, 28.5, 5) if seen(lid, x, y, level)]
    return [*rules_pass(d, was), Check("nothing of the lid is above the plug", not over, over), Check("the lid lies on the rim", abs(top.min.Z - base.shape.bounding_box().max.Z) < .05 and top.max.Z - top.min.Z < 3.1, [round(top.min.Z, 2), round(top.max.Z, 2)]),
            Check("the lid covers the base", abs(top.min.X + 40) < .05 and abs(top.min.Y + 40) < .05, [round(top.min.X, 2), round(top.min.Y, 2)]),
            Check("neither part was changed", all(_solid(d.data, p) == _solid(was, p) for p in ("base", "lid")))]


# ---- i: the mirror image of a part

def mirror_start(root: Path):
    made(root, {"do": "set_name", "name": "Shelf"},
         {"do": "add_part", "name": "bracket_right", "features": [
             _f("back", "box", size=[60, 5, 50]), _f("arm", "box", size=[18, 45, 5], at=[21, 20, 0]), _f("rib", "box", size=[5, 25, 25], at=[27.5, 10, 5]),
             _f("up", "cylinder", d=5, h=20, at=[-20, -10, 38], axis="Y", op="cut"), _f("low", "cylinder", d=8, h=20, at=[-8, -10, 14], axis="Y", op="cut"),
             _f("peg", "cylinder", d=4, h=20, at=[16, 34, -5], op="cut")]},
         {"do": "add_component", "part": "bracket_right", "ground": True})


def _alike(a, b) -> float:
    """How much of the two solids is the same once one is turned to fit, from 0 to 1. A mirror image doesn't count as turned."""
    from build123d import Axis, Pos
    put = lambda s: Pos(*(-v for v in s.bounding_box().center())) * s
    b, best = put(b), 0.
    for tip in ((Axis.X, 0), (Axis.X, 90), (Axis.X, 180), (Axis.X, 270), (Axis.Y, 90), (Axis.Y, 270)):
        for spin in (0, 90, 180, 270):
            t = put(put(a).rotate(*tip).rotate(Axis.Z, spin))
            if max(abs(p - q) for p, q in zip(t.bounding_box().size, b.bounding_box().size)) > .5:
                continue
            both = t.intersect(b)
            shared = sum(s.volume for s in (both.solids() if hasattr(both, "solids") else both or []))
            best = max(best, shared / max(t.volume, b.volume))
    return best


def mirror_grade(d: Design, said: str, was: dict) -> list[Check]:
    from build123d import Plane, mirror
    from atlas.mech.part import build_part
    if "bracket_left" not in d.data["parts"]:
        return [Check("there is a part called bracket_left", False, sorted(d.data["parts"]))]
    right, left = (build_part(d.data["parts"][k], d.params, d.data.get("solids")).solid for k in ("bracket_right", "bracket_left"))
    return [*rules_pass(d, was), Check("the one that was there is the same", _solid(d.data, "bracket_right") == _solid(was, "bracket_right")),
            Check("the new one is its mirror image", (got := _alike(mirror(right, about=Plane.YZ), left)) > .995, round(got, 4), "more than 0.995 the same")]


# ---- j: a program

def program_start(root: Path):
    made(root, {"do": "set_name", "name": "Stair light"},
         sym("ARDUINO_UNO", "A1", 0, 0, usb=True), sym("SWITCH", "SW1", -20, 6, closed=False), sym("R", "R1", 20, 6, ohms=220), sym("LED", "D1", 28, 6),
         wire("A1.D2", "SW1.1"), wire("SW1.2", "A1.GND"), wire("A1.D9", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "A1.GND"), net("BUTTON", -14, 10, "A1.D2", "signal"), net("LIGHT", 14, 10, "A1.D9", "signal"))


PRESSES = [[0, "open"], [.4, "closed"], [3.2, "open"], [3.6, "closed"], [3.7, "open"]]        # held down past the two seconds, then a short tap
LIT = ((.2, False), (.6, True), (2.2, True), (2.7, False), (3.1, False), (3.9, True), (5.4, True), (5.9, False))


def program_grade(d: Design, said: str, was: dict) -> list[Check]:
    a, b = _plain(d.data), _plain(was)
    out = [Check("the circuit is as it was", a["circuit"] == b["circuit"]), *rules_pass(d, was)]
    try:
        r = spice.over_time(Circuit(d.data), 6, ["I(D1)"], "off", {"SW1": PRESSES})
    except ValueError as e:
        return [*out, Check("the program runs", False, str(e)[:300])]
    x, y = (np.array(r["traces"][0][k]) for k in "xy")
    got = {t: float(abs(np.interp(t, x, y))) > .002 for t, _ in LIT}
    return [*out, Check("the light is on for two seconds after each press, also when the button is held", all(got[t] == on for t, on in LIT), {f"{t:g} s": "on" if v else "off" for t, v in got.items()}, {f"{t:g} s": "on" if v else "off" for t, v in LIT})]


JOBS = {j.id: j for j in (
    Job("pin", "what pin on U4 does BIN2 of U6 go to?", "Schematic", pin_start, pin_grade),
    Job("delay", "when i switch this on, how long until OUT first goes over 3 volts?", "Schematic", delay_start, delay_grade, 300),
    Job("gap", f"the motor swings the arm down from 0 to {SWING['degrees']} degrees in {SWING['seconds']:g} second at a steady speed. how much space is left between the arm and the stop after {SWING['at']:g} seconds?", "Model", gap_start, gap_grade, skill="space"),
    Job("settle", "R1 can be 22 or 220 ohms. i want OUT to get to 5 volts and stay within 5% of it as soon as possible after switching on. find out which one is better and leave it on that", "Schematic", settle_start, settle_grade),
    Job("bracket", "make me a bracket for this stepper motor. it should screw onto the front of the motor and have a flat foot with 2 holes so i can screw it down on my desk with 4mm screws. i'll 3d print it", "Model", bracket_start, bracket_grade, 900, "cad"),
    Job("switch", "right now the motor is always on. i want pin 9 of the arduino to turn it on when its high and off when its low, still from the battery. add whatever it needs so nothing burns out", "Schematic", switch_start, switch_grade, 900),
    Job("crank", "if i set the crank's joint to 90 degrees, which post does its handle point at: red, blue, green or yellow?", "Model", crank_start, crank_grade, 300, "space"),
    Job("lid", "the lid is on the wrong way round. the slot in it has to be right above the plug that sticks up in the base. turn the lid so it is, and don't change the parts themselves", "Model", lid_start, lid_grade, skill="space"),
    Job("mirror", "i need the left hand version of this bracket, an exact mirror image of it. call the part bracket_left and leave the right one as it is", "Model", mirror_start, mirror_grade, skill="cad"),
    Job("program", "write the program for this. when i press the button the light comes on for 2 seconds and then goes off by itself, even if i'm still holding the button. after that the next press does it again", "Schematic", program_start, program_grade, 900, "code"),
)}
