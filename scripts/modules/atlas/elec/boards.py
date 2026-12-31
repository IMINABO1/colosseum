"""Board packs: one JSON file per microcontroller board, with its pins, what each pin can do, and its limits.

Packs that come with Atlas are in atlas/boards. Yours go in Documents/Atlas/boards, or the folder ATLAS_BOARDS names.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..doc import CommandError, check_id

FORMAT = 1
BUILT_IN = Path(__file__).resolve().parents[1] / "boards"
JOBS = ("input", "pullup", "output", "pwm", "analog", "dac", "interrupt", "sda", "scl", "mosi", "miso", "sck", "ss", "rx", "tx")
JOB_OF = {"input": "input", "pullup": "pullup", "high": "output", "low": "output", "pwm": "pwm"}
MUST_SAY = {"arduino": "define", "python": "model"}
CALLED = {"input": "input", "pullup": "a pull-up", "output": "output", "pwm": "PWM"}
FOR_RULES = {"io_amps_total", "pin_over", "logic_low", "logic_high", "boot_pull"}
PROBLEMS: dict[str, str] = {}
_MADE: set[str] = set()


def yours() -> Path:
    return Path(os.environ.get("ATLAS_BOARDS") or Path.home() / "Documents" / "Atlas" / "boards")


def install():
    """Add every pack to the library. A pack of yours that can't be used is left out, and PROBLEMS says why."""
    from .library import DEVICES, KNOWN_PROPS
    PROBLEMS.clear()
    for folder in (BUILT_IN, yours()):
        for path in sorted(folder.glob("*.json")):
            try:
                dev = read(json.loads(path.read_text(encoding="utf-8")))
                if dev.type in DEVICES:
                    raise CommandError(f"there is already a part called {dev.type}")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                if folder == BUILT_IN:
                    raise
                PROBLEMS[path.name] = f"it has no {e}" if isinstance(e, KeyError) else str(e)
                continue
            DEVICES[dev.type] = dev
            KNOWN_PROPS.update(dev.props)


def read(pack: dict):
    """The library device a pack describes, or a refusal that says what is wrong with it."""
    from .library import Device, box, check_spec
    if pack["format"] != FORMAT:
        raise CommandError(f"it uses pack format {pack['format']!r}, but this Colosseum reads format {FORMAT}")
    if (needs := MUST_SAY.get(pack["code"]["language"])) is None:
        raise CommandError(f"code language can be {' or '.join(MUST_SAY)}, not {pack['code']['language']!r}")
    pack["code"][needs]
    limits = {k: v["value"] for k, v in pack["limits"].items()}
    in_model = json.dumps(pack["model"])
    fixed = {k: v for k, v in limits.items() if f'"${k}"' in in_model}
    props = {**pack["props"], **{k: v for k, v in limits.items() if k not in fixed and k not in FOR_RULES}}
    model = [tuple(_fill(m, fixed)) for m in pack["model"]]
    pins = [p for p in pack["pins"] if "gap" not in p]
    for p in pins:
        if unknown := set(p.get("can", ())) - set(JOBS):
            raise CommandError(f"pin {p['name']} can't have the job {', '.join(sorted(unknown))}; jobs are {', '.join(JOBS)}")
        if (boot := p.get("boot")) and not (boot["pull"] in ("up", "down") and boot["needs"] in ("high", "low") and boot["else"]):
            raise CommandError(f"pin {p['name']}: boot needs pull up or down, needs high or low, and else")
        if (when := p.get("reserved_when")) and not isinstance(props.get(when), bool):
            raise CommandError(f"pin {p['name']}: reserved_when must name a property that is true or false")
    if any("boot" in p for p in pins) and not {"logic_low", "logic_high", "boot_pull"} <= set(limits):
        raise CommandError("boot pins need the limits logic_low, logic_high and boot_pull")
    footprint = pack.get("footprint")
    if isinstance(footprint, dict):
        footprint = _own_footprint(footprint, pack["picture"]["size"], pins)
    check_spec({"pins": pins, "props": dict(props), "model": model, "footprint": footprint}, check_id(pack["type"]))
    sides = {s: [None if "gap" in p else (p["name"], p["num"], p["type"]) for p in pack["pins"] if p.get("gap", p.get("side")) == s] for s in ("left", "right", "top", "bottom")}
    drawn, art = box(**sides, width=pack.get("width"))
    more = {p["name"]: p for p in pins}
    for q in drawn:
        p = more[q.name]
        q.can, q.code, q.note = tuple(p.get("can", ())), p.get("code", ""), p.get("note", "")
        q.boot, q.reserved, q.reserved_when = p.get("boot"), p.get("reserved", ""), p.get("reserved_when", "")
        q.optional, q.takes_power = p.get("optional", False), p.get("takes_power", False)
        q.drive_max, q.pull_min = p.get("drive_max", 0), p.get("pull_min", 0)
    picture = {**pack["picture"], "size": tuple(pack["picture"]["size"]), "pins": {p["name"]: tuple(p["at"]) for p in pins}}
    return Device(pack["type"], pack["title"], check_id(pack["ref"]), drawn, art, props, pack.get("units", {}), model, footprint, picture,
                  pack.get("source", ""), "Module", None, {**pack["code"], "limits": limits})


def check_code(code, pins):
    """Refuse what a design says about a board of the Arduino tools if a program couldn't be compiled with it."""
    from .programs import CHIPS, FQBN
    if not isinstance(code, dict) or code.get("language") != "arduino" or not FQBN.fullmatch(str(code.get("fqbn", ""))) or not re.fullmatch(r"[A-Za-z_]\w*", str(code.get("define", ""))) or not isinstance(code.get("menu", ""), str):
        raise CommandError("board must say language arduino, the fqbn it is compiled for and what is defined for it then")
    if (chip := code.get("chip", "")) and not code["fqbn"].startswith(CHIPS.get(chip, "?")):
        raise CommandError(f"{code['fqbn']} can't have the chip {chip}")
    for p in pins:
        if not re.fullmatch(r"\w*", str(p.get("code", ""))) or not set(p.get("can", ())) <= set(JOBS):
            raise CommandError(f"pin {p['name']}: code must be a number or a name, and can only hold {', '.join(JOBS)}")


def _own_footprint(spec: dict, size, pins) -> str:
    """Sockets on your circuit board for the pins of this board, seen from above. The board sits on top of yours, or underneath it like a Raspberry Pi under a HAT."""
    from . import footprints as f
    if (name := check_id(spec["name"])) in f.FIXED and name not in _MADE:
        raise CommandError(f"there is already a footprint called {name}")
    (w, h), d = size, float(spec["pad"])
    xs, ys = ([p["at"][k] for p in pins] for k in (0, 1))
    if under := spec.get("under", False):
        w, h = max(xs) - min(xs) + 2.54, max(ys) - min(ys) + 2.54
    mx, my = ((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2) if under else (w / 2, h / 2)
    pads = [f.Pad(p["num"], round(p["at"][0] - mx, 3), round(p["at"][1] - my, 3), d, d, "round", float(spec["drill"])) for p in pins]
    tall = 8.5 + 2.5  # a female header, then the plastic on the pins of the board above
    body = [("box", 0, 0, tall, w, h, 1.6, f.GREEN), *(("box", q.x, q.y, 0, 2.5, 2.54, tall, f.BLACK) for q in pads), *(("box", q.x, q.y, -3.0, .64, .64, 3.0, f.GOLD) for q in pads)]
    dot = (pads[0].x, pads[0].y - 2) if under else (pads[0].x + (2 if pads[0].x < 0 else -2), pads[0].y)
    if under:
        body = [("box", 0, 0, -1.6 - 8.5, w, h, 8.5, f.BLACK), *(("box", q.x, q.y, -1.6, .64, .64, 2.6, f.GOLD) for q in pads)]
    x, y = max(w / 2, *(abs(q.x) + 1.25 for q in pads)), max(h / 2, *(abs(q.y) + 1.27 for q in pads))
    f.FIXED[name] = lambda: f.Footprint(name, pads, (-x, -y - (1.2 if under else 0), x, y), [f._rect(w, h), ("circle", *dot, .35)], body)
    f._made.pop(name, None)
    _MADE.add(name)
    return name


def _fill(x, values: dict):
    if isinstance(x, list):
        return [_fill(y, values) for y in x]
    if isinstance(x, dict):
        return {k: _fill(y, values) for k, y in x.items()}
    return values.get(x[1:], x) if isinstance(x, str) and x.startswith("$") else x


def taken(pin, props: dict) -> bool:
    return bool(pin.reserved) and (not pin.reserved_when or props[pin.reserved_when])


def able(dev, job: str, props: dict | None = None) -> list[str]:
    return [p.name for p in dev.pins if job in p.can and not taken(p, props or dev.props)]


def one_of(names: list[str]) -> str:
    if len(names) > 8:
        names = [*names[:6], f"{len(names) - 6} other pins"]
    return " or ".join([", ".join(names[:-1])] * (len(names) > 1) + names[-1:])
