"""What ties the assembly to the circuit: the motor that turns a joint, the switch or encoder that a joint moves, and the sensors that a component carries."""
from __future__ import annotations

import math

from ..doc import CommandError, Design, command, get, numbers, real
from ..elec.circuit import Circuit

TURNS, SLIDES = ("revolute", "planar"), ("slider", "cylindrical")
SENSORS = {"MPU6050": "a motion sensor", "SONAR": "a distance sensor", "SWITCH": "a switch that something presses"}

# What each kind of part needs to know about its joint: {setting: (what it is, smallest, what it is if not given)}. None means it has to be given.
SETTINGS = {
    "MOTOR": {"rpm": ("the joint's speed with nothing to turn", 0, None), "stall_nm": ("the torque on the joint when it can't turn", 0, "guess"), "mm_s": ("the slide's speed with nothing to push", 0, None),
              "stall_n": ("the force on the slide when it can't move", 0, "guess"), "spin_up": ("seconds it takes to reach 63% of its speed by itself", 0, .05), "play": ("how far the joint can move by itself, from the play in its gears", 0, 0.), "reverse": ("true to swap its direction", None, False)},
    "SERVO": {"at_1ms": ("the joint's position for a 1 ms pulse", None, None), "at_2ms": ("its position for a 2 ms pulse", None, None), "s_per_60": ("seconds for 60 degrees, or for 60 mm", 0, .1), "stall_nm": ("its torque", 0, .17),
              "stall_n": ("its force", 0, 10.), "stall_amps": ("amps it draws when it can't move", 0, .7), "play": ("how far the joint can move by itself while it holds still", 0, 0.)},
    "SWITCH": {"closes_above": ("the position beyond which it closes", None, "one"), "closes_below": ("the position below which it closes", None, "one")},
    "POT": {"from": ("the joint's position at the wiper's end 1", None, None), "to": ("its position at end 3", None, None)},
    "ENCODER": {"per_turn": ("pulses on A for each turn of the joint", 0, None), "per_mm": ("pulses on A for each mm", 0, None), "reverse": ("true to swap its direction", None, False)},
}


def kind_of(dev) -> str | None:
    """How a part can be tied to a joint."""
    if dev is None:
        return None
    if dev.type in ("SERVO", "ENCODER"):
        return dev.type
    kinds = [m[0] for m in dev.model]
    return "MOTOR" if "MOTOR" in kinds else "SWITCH" if kinds == ["SW"] else "POT" if kinds == ["POT"] else None


def links(data: dict) -> list[tuple[str, str, dict]]:
    """(joint, part of the circuit, settings) for each pair that is tied."""
    return [(jid, ref, s) for jid, j in data["assembly"]["joints"].items() for ref, s in j.get("wired", {}).items()]


def carried(data: dict) -> list[tuple[str, str, dict]]:
    """(component, sensor, where on it) for each sensor that rides on a component."""
    return [(cid, ref, s) for cid, c in data["assembly"]["components"].items() for ref, s in c.get("carries", {}).items()]


def _settled(kind: str, slides: bool, given: dict) -> dict:
    know, out = SETTINGS[kind], {}
    if strange := [k for k in given if k not in know]:
        raise CommandError(f"there is no setting {', '.join(strange)}; there is {', '.join(f'{k} ({v[0]})' for k, v in know.items())}")
    for k, v in given.items():
        about, least, _ = know[k]
        out[k] = bool(v) if k == "reverse" else real(v, k, least=0) if k == "play" else real(v, k, over=least)
    other = {"MOTOR": ("rpm", "stall_nm") if slides else ("mm_s", "stall_n"), "SERVO": ("stall_nm",) if slides else ("stall_n",), "ENCODER": ("per_turn",) if slides else ("per_mm",)}.get(kind, ())
    if wrong := [k for k in other if k in out]:
        raise CommandError(f"{', '.join(wrong)} is for a joint that {'turns' if slides else 'slides'}")
    if missing := [k for k, (_, _, usual) in know.items() if usual is None and k not in out and k not in other]:
        raise CommandError(f"it needs {' and '.join(f'{k}, {know[k][0]}' for k in missing)}. Look it up in the datasheet, and say so if you had to guess")
    if kind == "SWITCH" and len(out) != 1:
        raise CommandError("give closes_above or closes_below, the joint's position where it switches")
    if kind in ("SERVO", "POT") and len({*(out[k] for k in (("at_1ms", "at_2ms") if kind == "SERVO" else ("from", "to")))}) == 1:
        raise CommandError("the two positions must differ")
    return out


@command
def wire_joint(d: Design, joint: str, part: str, settings: dict):
    """Tie a joint to a part of the circuit, so that atlas_motion runs both together: the current turns the motor, the load on the motor pulls on the supply, and the joint moves the switch or sensor.
    Positions are the joint's, in degrees, or mm for a slide. settings, by the kind of part:
    a motor: {"rpm": 200, "stall_nm": 0.08}, the joint's speed with no load at the motor's rated volts and its torque when stuck, both after the gearbox; for a slide {"mm_s": 20, "stall_n": 40}. "reverse": true swaps its direction, "spin_up": 0.05 is how slowly it gets going. "play": 2 is how far the joint can move by itself, from the play in the gearbox; measure it, or leave it out for none.
    SERVO: {"at_1ms": 0, "at_2ms": 90, "s_per_60": 0.1, "stall_nm": 0.17, "stall_amps": 0.7}, and "play" too. SWITCH, as an end stop: {"closes_above": 88} or {"closes_below": 2}. POT: {"from": 0, "to": 270}.
    ENCODER: {"per_turn": 360} pulses for each turn of the joint, or {"per_mm": 10}. A joint can have several. A plan in atlas_motion's drive for that joint takes the motor's place."""
    j = get(d.data["assembly"]["joints"], joint, "joint")
    if j["type"] not in TURNS + SLIDES:
        raise CommandError(f"{joint} is {j['type']}, and only revolute, planar, slider and cylindrical joints can be tied to a part")
    get(d.data["circuit"]["symbols"], part, "symbol")
    dev = Circuit(d.data).devices[part]
    kind = kind_of(dev)
    if kind is None:
        raise CommandError(f"{part} is a {dev.title if dev else 'part without a device'}; a joint can be tied to a motor, a SERVO, a SWITCH, a POT or an ENCODER")
    if not isinstance(settings, dict):
        raise CommandError('settings looks like {"rpm": 200, "stall_nm": 0.08}')
    new = _settled(kind, j["type"] in SLIDES, settings)
    if kind == "MOTOR":
        _motor_numbers(dev, d.data["circuit"]["symbols"][part], new)
    if other := next((o for o, r, _ in links(d.data) if r == part and o != joint), None):
        raise CommandError(f"{part} is already tied to {other}; release it first with unwire_joint")
    if kind in ("MOTOR", "SERVO") and (other := next((r for o, r, _ in links(d.data) if o == joint and r != part and kind_of(Circuit(d.data).devices[r]) in ("MOTOR", "SERVO")), None)):
        raise CommandError(f"{joint} is already turned by {other}")
    j.setdefault("wired", {})[part] = new


@command
def unwire_joint(d: Design, joint: str, part: str):
    """Take a part of the circuit off a joint again."""
    j = get(d.data["assembly"]["joints"], joint, "joint")
    get(j.get("wired", {}), part, f"part tied to {joint} called")
    del j["wired"][part]
    if not j["wired"]:
        del j["wired"]


@command
def mount_sensor(d: Design, part: str, component: str, at: list = [0, 0, 0], facing: list = [0, 0, 1], up: list | None = None):
    """Put a sensor of the circuit on a component, so that it senses what happens to it in atlas_motion. at is where, in mm from the component's origin, and facing is a direction, both along the component's own axes.
    An MPU6050 feels how the component speeds up and turns: facing is where its Z axis points, up where its Y axis does. A SONAR measures the distance to whatever is in front of it. A SWITCH closes while the component touches something, as a bumper does."""
    get(d.data["circuit"]["symbols"], part, "symbol")
    comps = d.data["assembly"]["components"]
    c = get(comps, component, "component")
    kind = d.data["circuit"]["symbols"][part]["type"]
    if kind not in SENSORS and kind_of(Circuit(d.data).devices[part]) != "SWITCH":
        raise CommandError(f"{part} is a {kind}; what can be mounted is {', '.join(f'{k}, {v}' for k, v in SENSORS.items())}")
    if any(r == part for _, r, _ in links(d.data)):
        raise CommandError(f"{part} is tied to a joint; release it first with unwire_joint")
    z = _unit(numbers(facing, 3, "facing"), "facing")
    y = numbers(up, 3, "up") if up is not None else [0, 1, 0] if abs(z[1]) < .9 else [0, 0, 1]
    along = sum(a * b for a, b in zip(y, z))
    y = _unit([a - along * b for a, b in zip(y, z)], "up")
    unmount(d.data, part)
    c.setdefault("carries", {})[part] = {"at": numbers(at, 3, "at"), "facing": z, "up": y}


@command
def unmount_sensor(d: Design, part: str):
    """Take a sensor off the component it is on."""
    if not unmount(d.data, part):
        raise CommandError(f"{part} isn't mounted on anything")


def _unit(v, what) -> list[float]:
    size = math.hypot(*v)
    if size < 1e-6:
        raise CommandError(f"{what} can't be zero" + (" or point the same way as facing" if what == "up" else ""))
    return [round(x / size, 9) for x in v]


def unmount(data: dict, part: str) -> bool:
    found = False
    for c in data["assembly"]["components"].values():
        if part in c.get("carries", {}):
            del c["carries"][part]
            found = True
            if not c["carries"]:
                del c["carries"]
    return found


def renamed(data: dict, ref: str, to: str):
    for table, key in ((data["assembly"]["joints"], "wired"), (data["assembly"]["components"], "carries")):
        for x in table.values():
            if ref in x.get(key, {}):
                x[key] = {to if k == ref else k: v for k, v in x[key].items()}


def deleted(data: dict, ref: str):
    unmount(data, ref)
    for j in data["assembly"]["joints"].values():
        if j.get("wired", {}).pop(ref, None) is not None and not j["wired"]:
            del j["wired"]


# ---- what a motor's numbers mean

def _motor_numbers(dev, symbol, s: dict) -> dict:
    """The motor as the joint feels it, in V, A, and the joint's own rad and N m or m and N.
    push: what an amp gives, and the volts for each unit of speed. lost: the share of the push that its gears lose. rubs: what it takes to turn it. rotor: the inertia of its rotor through the gearbox. most: what it would give when stuck if no gear lost anything."""
    from ..elec.library import props_of
    from ..elec.solve import _val
    pr = props_of(dev, symbol)
    volts, ohm, idle = (float(_val(x, pr)) for x in next(m for m in dev.model if m[0] == "MOTOR")[3:6])
    fast = s["rpm"] * math.pi / 30 if "rpm" in s else s["mm_s"] / 1000
    stall = volts / ohm
    if idle >= stall:
        raise CommandError(f"{dev.title} would draw as much running free as when stuck; check its ohms and amps_run")
    k = (volts - idle * ohm) / fast
    most = k * (stall - idle)
    given = s.get("stall_nm", s.get("stall_n"))
    if given is not None and given > most * 1.02:
        raise CommandError(f"that motor can't be that strong: {volts:g} V and {stall:.3g} A when stuck, at {'%g rpm' % s['rpm'] if 'rpm' in s else '%g mm/s' % s['mm_s']} free, make at most {most:.3g} {'N m' if 'rpm' in s else 'N'} without any losses. Check the numbers")
    share = min(given / most, 1.) if given is not None else GEARS
    return {"push": k, "lost": 1 - share, "rubs": k * share * idle, "rotor": s.get("spin_up", .05) * share * k * k / ohm, "ohm": ohm, "most": most, "guessed": given is None}


GEARS = .7      # what a small gearbox passes on, when the datasheet's stall torque isn't given


def motor(ckt: Circuit, ref: str, settings: dict) -> dict:
    return _motor_numbers(ckt.devices[ref], ckt.symbols[ref], settings)
