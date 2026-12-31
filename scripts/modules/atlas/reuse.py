"""Designs to use again: Atlas's own, yours, and the datasheet limits of parts you have used before."""
from __future__ import annotations

import copy
import fnmatch
import inspect
import json
import math
import os
import re
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .doc import COMMANDS, EMPTY, RESERVED, CommandError, Design, check_id, command, fresh_id, get, locked, real
from .elec import board, spice  # noqa: F401
from .elec import arrange as _arrange  # noqa: F401
from .elec.circuit import Circuit, _kind_of, _net_name, _snap, connect, set_behaviour
from .elec.library import DEVICES, USAGE, custom, device, fmt, parse_value, props_of, read_props
from .expr import ExprError, evaluate, names_used, number
from .mech import commands as _mech
from .mech import wired  # noqa: F401
from .view import groups, pick

FORMAT = 1
BUILT_IN = Path(__file__).with_name("designs")
KINDS = ("structure", "mechanism", "circuit", "design")
MECH = {"add_part", "add_step", "add_feature", "add_bought_part", "add_component", "add_joint", "add_fastener", "add_screw", "set_part", "set_physics", "group"}
ELEC = {"define_device", "design_chip", "add_symbol", "connect", "branch", "add_label", "add_junction", "set_wire", "mark_unused", "set_footprint", "set_spice_model", "set_limits", "set_props", "arrange"}
BOTH = {"wire_joint", "mount_sensor", "set_camera"}
BENCH = {"set_joint", "set_surroundings"}     # also for trying an entry, where they change nothing in the design it goes into
LIMITS = "limits.json"
PROBLEMS: dict[str, str] = {}
E24 = (1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1)


def yours() -> Path:
    return Path(os.environ.get("ATLAS_LIBRARY") or Path.home() / "Documents" / "Atlas" / "library")


def _series(values):
    def nearest(v):
        if v <= 0:
            raise ExprError(f"no standard value is near {v:g}")
        ten = 10.0 ** math.floor(math.log10(v))
        return float(f"{min((x * ten * k for x in values for k in (1, 10)), key=lambda x: abs(math.log(x / v))):.3g}")
    return nearest


ROUND = {"e24": _series(E24), "e12": _series(E24[::2]), "e6": _series(E24[::4])}


# ---- entries

@dataclass
class Entry:
    """One design to use again. params are what you can choose, let is worked out from them, ends are what is left to connect."""
    name: str
    title: str
    kind: str
    does: list[str]
    commands: list[dict]
    about: str = ""
    avoid: str = ""
    params: dict[str, dict] = field(default_factory=dict)
    let: dict[str, str] = field(default_factory=dict)
    needs: list[dict] = field(default_factory=list)
    ends: dict[str, str] = field(default_factory=dict)
    bench: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    tried: list[dict] = field(default_factory=list)
    source: list[dict] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)
    rules: list[str] | None = None
    own: bool = False


def read(raw: dict, name: str, own: bool = False) -> Entry:
    """An entry from a file, or a refusal that says what is wrong with it."""
    if not isinstance(raw, dict):
        raise CommandError("it must be one JSON object")
    raw = dict(raw)
    if (version := raw.pop("format", None)) != FORMAT:
        raise CommandError(f"it uses format {version!r}, but this Colosseum reads format {FORMAT}")
    if missing := [k for k in ("name", "title", "kind", "does", "commands") if not raw.get(k)]:
        raise CommandError(f"it has no {', '.join(missing)}")
    if unknown := set(raw) - set(Entry.__dataclass_fields__) | raw.keys() & {"own"}:
        raise CommandError(f"it has {', '.join(sorted(unknown))}, which an entry can't have")
    for k, kind in {"params": dict, "let": dict, "ends": dict, "does": list, "commands": list, "needs": list, "bench": list, "checks": list, "tried": list, "source": list, "left_out": list, "title": str, "about": str, "avoid": str}.items():
        if k in raw and not isinstance(raw[k], kind):
            raise CommandError(f"{k} must be {'a list' if kind is list else 'text' if kind is str else 'names with values'}")
    e = Entry(**raw, own=own)
    if check_id(e.name) != name:
        raise CommandError(f"it is called {e.name}, so its file must be {e.name}.json")
    if e.kind not in KINDS:
        raise CommandError(f"kind must be one of {', '.join(KINDS)}, not {e.kind!r}")
    for c in e.commands:
        _allowed(c, MECH | ELEC | BOTH)
    for c in [*e.bench, *(x for k in e.checks for x in k.get("with", []))]:
        _allowed(c, MECH | ELEC | BOTH | BENCH)
    for k, p in e.params.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or k in RESERVED or not isinstance(p, dict) or "value" not in p:
            raise CommandError(f"the setting {k!r} needs a plain name and a value")
        _in_range(e, k, p["value"])
    return e


def entries() -> dict[str, Entry]:
    """Every entry, Atlas's own first. One of yours that can't be used is left out, and PROBLEMS says why."""
    out = {}
    PROBLEMS.clear()
    for folder in (BUILT_IN, yours()):
        for path in sorted(folder.glob("*.json")):
            if folder != BUILT_IN and path.name == LIMITS:
                continue
            try:
                if path.stem in out:
                    raise CommandError(f"Colosseum already has an entry called {path.stem}; rename yours")
                out[path.stem] = _load(str(path), path.stat().st_mtime_ns, folder != BUILT_IN)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
                if folder == BUILT_IN:
                    raise CommandError(f"{path.name}: {e}") from e
                PROBLEMS[path.name] = str(e)
    return out


@lru_cache(512)
def _load(path: str, changed: int, own: bool) -> Entry:
    return read(json.loads(Path(path).read_text(encoding="utf-8")), Path(path).stem, own)


def entry(name: str) -> Entry:
    have = entries()
    if name not in have:
        if f"{name}.json" in PROBLEMS:
            raise CommandError(f"{name} can't be used: {PROBLEMS[f'{name}.json']}")
        near = find(name)[:5]
        raise CommandError(f"there is no design {name!r}. " + (f"Close: {', '.join(e.name for e in near)}" if near else f"There are {', '.join(have)}"))
    return have[name]


SMALL = {"a", "an", "the", "to", "of", "for", "with", "from", "in", "on", "into", "and", "or", "my", "it", "is", "so", "that", "by", "at", "i", "need", "want", "something", "some", "v", "mm", "down"}
SAME = {"fasten": "hold", "mount": "hold", "attach": "hold", "fix": "hold", "bracket": "hold", "support": "hold", "keep": "hold", "convert": "turn", "chang": "turn", "transform": "turn", "rotary": "rotat", "spin": "rotat", "linear": "slid", "translat": "slid",
        "straight": "slid", "regulat": "step", "lower": "step", "reduc": "step", "box": "enclosur", "case": "enclosur", "housing": "enclosur", "hous": "enclosur", "switch": "switch", "button": "button", "key": "button", "arduino": "microcontroller", "uno": "microcontroller", "gpio": "microcontroller",
        "mcu": "microcontroller", "esp32": "microcontroller", "board": "board", "pcb": "board", "filter": "filter", "smooth": "filter", "nois": "filter", "bounc": "debounc", "amplif": "amplif", "boost": "amplif", "polarity": "revers", "backward": "revers", "wrong": "revers"}


def _words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+[0-9]*|\d+(?:\.\d+)?", text.lower().replace("-", " ").replace("_", " ")):
        if w in SMALL or w[0].isdigit():
            continue
        root = re.sub(r"(ations?|ation|ating|ates?|ings?|ion|ers?|ed|es|s|e)$", "", w) if len(w) > 4 else w.rstrip("s") if len(w) > 3 else w
        out.append(SAME.get(w) or SAME.get(root) or root)
    return out


def find(search: str = "", kind: str = "") -> list[Entry]:
    """Entries for a job in plain words, the best first. Without words, all of them."""
    if kind and kind not in KINDS:
        raise CommandError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    pool = [e for e in entries().values() if not kind or e.kind == kind]
    asked = list(dict.fromkeys(_words(search)))
    if not search.strip():
        return pool
    texts = {e.name: [(3.0, set(_words(j))) for j in e.does] + [(2.5, set(_words(f"{e.name} {e.title}"))), (.8, set(_words(e.about)))] for e in pool}
    seen = {w: sum(any(w in t for _, t in ts) for ts in texts.values()) for w in asked}
    rare = {w: math.log(1 + len(pool) / n) for w, n in seen.items() if n}
    if not rare:
        return []
    scores = {}
    for e in pool:
        best = {w: max((weight for weight, t in texts[e.name] if w in t), default=0) for w in rare}
        line = max((sum(rare[w] for w in rare if w in t) / (1 + .1 * len(t)) for weight, t in texts[e.name] if weight > 1), default=0)
        scores[e.name] = sum(best[w] * rare[w] for w in rare) + 2 * line
    top = max(scores.values(), default=0)
    return sorted((e for e in pool if scores[e.name] > .35 * top), key=lambda e: -scores[e.name])


# ---- values

def _in_range(e: Entry, k: str, v):
    p = e.params[k]
    if "choices" in p:
        if v not in p["choices"]:
            raise CommandError(f"{k} can be {', '.join(p['choices'])}, not {v!r}")
        return v
    x = real(v, k)
    lo, hi, unit = p.get("least"), p.get("most"), f" {p['unit']}" if p.get("unit") else ""
    if lo is not None and x < lo or hi is not None and x > hi:
        raise CommandError(f"{k} can be " + (f"{lo:g} to {hi:g}" if lo is not None and hi is not None else f"{lo:g} or more" if hi is None else f"{hi:g} or less") + f"{unit}, not {x:g}")
    return x


def _settle(e: Entry, given: dict | None, host: dict | None = None) -> tuple[dict, dict]:
    """The value of every setting, and every number that follows from them. A value can use the design's own dimensions, as "=board_w + 4"."""
    given = given or {}
    if not isinstance(given, dict):
        raise CommandError(f"values looks like {json.dumps({k: p['value'] for k, p in list(e.params.items())[:2]})}")
    if unknown := [k for k in given if k not in e.params]:
        raise CommandError(f"{e.name} has no setting {', '.join(unknown)}; it has {', '.join(e.params) or 'none'}")
    chosen = {}
    for k, p in e.params.items():
        v = given.get(k, p["value"])
        if "choices" not in p and isinstance(v, str):
            v = number(v, host or {}) if v.startswith("=") else _typed(k, v)
        chosen[k] = _in_range(e, k, v)
    names = {k: v for k, v in chosen.items() if not isinstance(v, str)}
    for k, p in e.params.items():
        if isinstance(p.get("choices"), dict):
            names |= p["choices"][chosen[k]]
    waiting = dict(e.let)
    while waiting:
        ready = {k: t for k, t in waiting.items() if not names_used(t.lstrip("=")) & (waiting.keys() - names.keys())}
        if not ready:
            raise CommandError(f"{', '.join(waiting)} depend on each other")
        for k, t in ready.items():
            names[k] = float(evaluate(t.lstrip("="), names, ROUND))
            del waiting[k]
    for n in e.needs:
        if not evaluate(n["expect"], names, ROUND):
            raise CommandError(f"{e.name} can't be made like that: {n['else']}")
    return chosen, names


def _typed(k: str, v: str) -> float:
    try:
        return parse_value(v)
    except ValueError:
        raise CommandError(f"{k} must be a number such as 4.7, or \"4k7\", not {v!r}") from None


def _fill(x, chosen: dict, names: dict, work_out: bool):
    """Put the settings into a command: "{size}" is replaced by a choice, and "=..." by its number if work_out."""
    if isinstance(x, dict):
        return {k: _fill(v, chosen, names, work_out) for k, v in x.items()}
    if isinstance(x, list):
        return [_fill(v, chosen, names, work_out) for v in x]
    if not isinstance(x, str):
        return x
    x = re.sub(r"\{(\w+)\}", lambda m: str(chosen[m[1]]) if m[1] in chosen else m[0], x)
    if work_out and x.startswith("="):
        return float(f"{evaluate(x[1:], names, ROUND):.6g}")
    return x


FOLLOWS = {"features", "feature", "params", "at", "rot", "offset", "angle"}     # what a design can hold as an expression; anything else needs its number


def _filled(c: dict, chosen: dict, names: dict) -> dict:
    return {k: _fill(v, chosen, names, c["do"] in ELEC or k not in FOLLOWS) for k, v in c.items()}


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, (dict, list, tuple)):
        for y in x.values() if isinstance(x, dict) else x:
            yield from _strings(y)


def _reads(x) -> set[str]:
    return {n for t in _strings(x) if t.startswith("=") for n in names_used(t[1:])} - RESERVED


# ---- building one

def _allowed(c, which: set):
    if not isinstance(c, dict) or c.get("do") not in which:
        raise CommandError(f"an entry can't use the command {c.get('do') if isinstance(c, dict) else c!r}")


def _run(d: Design, e: Entry, commands: list[dict], chosen: dict, names: dict):
    for i, c in enumerate(commands):
        d._one(_filled(c, chosen, names), i)


def fragment(e: Entry, values: dict | None = None, host: dict | None = None) -> tuple[dict, dict, dict]:
    """The entry on its own as a design's data, its settings, and the numbers that follow from them."""
    chosen, names = _settle(e, values, host)
    data = _built(json.dumps([e.commands, e.let, e.title, e.name]), json.dumps([chosen, names]))
    return copy.deepcopy(data), chosen, names


def _dimensions(e: Entry, commands: list[dict], chosen: dict, names: dict) -> dict:
    """The settings that the parts are drawn with, and what those follow from. The circuit gets plain numbers."""
    used, ahead = set(), _reads([_filled(c, chosen, names) for c in commands if c["do"] not in ELEC])
    while ahead:
        used |= ahead
        ahead = _reads([e.let[k] for k in ahead if k in e.let]) - used
    if strangers := used - names.keys():
        raise CommandError(f"{e.name} uses {', '.join(sorted(strangers))}, which it has no value for")
    return {k: e.let.get(k, v) for k, v in names.items() if k in used}


@lru_cache(128)
def _built(what: str, how: str) -> dict:
    commands, let, title, name = json.loads(what)
    chosen, names = json.loads(how)
    e, d = Entry(name, title, "design", [], commands, let=let), Design.from_data(EMPTY)
    d.data["name"] = title
    d.data["params"] = _dimensions(e, commands, chosen, names)
    _run(d, e, commands, chosen, names)
    if d.data["parts"]:
        from .mech.model import Model
        m = Model.of(d)
        if m.part_errors or m.joint_errors:
            raise CommandError("; ".join(f"{k}: {v}" for k, v in {**m.part_errors, **m.joint_errors}.items()))
    return d.data


# ---- checking what it claims

def verify(name: str | Entry, values: dict | None = None) -> list[dict]:
    """Do every check of an entry again, with the values you'd use: {"says", "ok", "measured"} for each. Takes seconds to minutes."""
    from .rules import Context, check
    e = entry(name) if isinstance(name, str) else name
    data, chosen, names = fragment(e, values)
    out = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        d = Design.from_data(data)
        d.data["params"] |= _dimensions(e, [*e.bench, *(x for c in e.checks for x in c.get("with", []))], chosen, names)
        _run(d, e, e.bench, chosen, names)
        report = check(d, ("elec", "mech", "chip"))
        wrong = [f"{f.rule} {f.message}" for f in report.findings if not f.waived]
        out.append({"says": "Colosseum's rules find nothing wrong with it" + (", connected as on the test bench" if e.bench else ""), "ok": not wrong, "measured": "; ".join(wrong) or f"{sum(report.ran.values())} rules, no findings"})
        for n, c in enumerate(e.checks):
            t = Design.from_data(d.data)
            _run(t, e, c.get("with", []), chosen, names)
            t.root = Path(folder) / str(n)
            t.root.mkdir()
            ok, said = _check(t, _fill({k: v for k, v in c.items() if k not in ("with", "says")}, chosen, names, True), names, Context(t))
            out.append({"says": _said(c["says"], chosen, names), "ok": bool(ok), "measured": said})
    return out


def _said(text: str, chosen: dict, names: dict) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: f"{v:.4g}" if isinstance(v := {**names, **chosen}.get(m[1], m[0]), float) else str(v), text)


def _check(d: Design, c: dict, names: dict, ctx) -> tuple[bool | None, str]:
    from . import goals
    how = next((k for k in ("simulate", "frequency", "move", "load") if k in c), "")
    if how in ("simulate", "frequency"):
        ckt = Circuit(d.data)
        n = spice.save(d.root, d.data, spice.over_time(ckt, **c[how]) if how == "simulate" else spice.over_frequency(ckt, **c[how]))
        return goals.judge(d.root, n, c["expect"], names)
    if how == "move":
        from .mech import motion
        n = motion.save(d.root, d.data, motion.simulate(d.data, d.params, **c[how]), c[how])
        return goals.judge(d.root, n, c["expect"], names)
    said = []

    def noted(what, unit, value):
        said.append(f"{what} is {fmt(value, unit, 4) if unit in 'VAW' else f'{value:.4g} {unit}'.strip()}")
        return value

    from .rules import _probe
    amps = lambda x: ctx.dc.wire_amps.get(x, ctx.dc.pin_amps.get(x)) if x in ctx.dc.wire_amps or x in ctx.dc.pin_amps else max(abs(i) for p, i in ctx.dc.pin_amps.items() if p.startswith(x + "."))
    calls = {"V": lambda a, b=None: noted(f"V({a}{f', {b}' if b else ''})", "V", ctx.dc.volts[_probe(ctx, a)] - (ctx.dc.volts[_probe(ctx, b)] if b else 0)),
             "I": lambda x: noted(f"I({x})", "A", abs(amps(x))), "P": lambda r: noted(f"P({r})", "W", ctx.dc.power[r]),
             "mass": lambda p="*": noted("the mass", "g", sum(m.mass for m in ctx.model.components.values() if fnmatch.fnmatchcase(m.id, p))),
             "gap": lambda a, b: noted(f"the gap from {a} to {b}", "mm", ctx.model.gap(a, b)),
             "size": lambda axis, p="*": noted(f"the size along {axis}", "mm", ctx.model.size(p)["xyz".index(axis)])}
    if how == "load":
        from .advise import press
        from .mech.model import Model
        m = Model.of(d).components[c[how]["on"]]
        got = press(m.mesh, m.material, c[how]["held"], c[how]["push"], bricks=c[how].get("bricks", 6000))
        for k, what, unit in (("bends", "the furthest it bends", "mm"), ("gives", "how far it gives way under the load", "mm"), ("stress", "the highest stress", "MPa"), ("margin", "strength over stress", "")):
            calls[k] = lambda k=k, what=what, unit=unit: noted(what, unit, got[k])
    ok = evaluate(c["expect"], names, {**calls, **ROUND})
    return ok, "; ".join(dict.fromkeys(said)) or ", ".join(f"{k} = {names[k]:.4g}" for k in sorted(names_used(c["expect"]) & names.keys()))


# ---- putting one into a design

@command
def add_junction(d: Design, at: list, id: str | None = None, to: list | None = None):
    """Put a wiring dot on the schematic and wire it to these pins, labels or dots, e.g. to=["R1.2", "C1.1", "U1.IN"]."""
    c = d.data["circuit"]
    jid = check_id(id) if id else fresh_id(c["junctions"], "J_")
    if jid in c["labels"] or jid in c["junctions"]:
        raise CommandError(f"{jid} already exists; leave id out for a new one")
    c["junctions"][jid] = {"at": _snap(at)}
    for end in to or []:
        connect(d, jid, end)
    return jid


def _prefix(data: dict, wanted: str) -> str:
    """The name to put before everything, with a number if it is already used."""
    asm, c = data["assembly"], data["circuit"]
    taken = [*data["params"], *data["parts"], *asm["components"], *asm["joints"], *groups(data), *c["symbols"], *c["devices"], *(x["net"] for x in c["labels"].values())]
    free = lambda p: not any(t == p or t.startswith(p + "_") for t in taken)
    if wanted and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", wanted):
        raise CommandError(f"prefix {wanted!r} must be letters, digits and _, starting with a letter")
    if free(wanted):
        return wanted
    return next(p for n in range(2, 10 ** 6) if free(p := f"{wanted}{n}"))


def _corners(data: dict) -> tuple[float, float, float, float] | None:
    ckt = Circuit(data)
    boxes = [ckt.body_box(r) for r in ckt.symbols if ckt.devices[r]] + [(*x["at"], *x["at"]) for x in [*data["circuit"]["labels"].values(), *data["circuit"]["junctions"].values()]]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)) if boxes else None


def _solid_box(data: dict):
    from .expr import resolve_params
    from .mech.model import Model
    boxes = [c.shape.bounding_box() for c in Model(data, resolve_params(data["params"])).components.values() if c.placed]
    return ([min(getattr(b.min, a) for b in boxes) for a in "XYZ"], [max(getattr(b.max, a) for b in boxes) for a in "XYZ"]) if boxes else None


def _beside(host: dict, new: dict) -> list[float]:
    """Where a new piece stands next to what is already there, on the same floor."""
    a, b = _solid_box(host), _solid_box(new)
    return [0.0, 0.0, 0.0] if not a or not b else [round(a[1][0] - b[0][0] + 10, 1), 0.0, round(a[0][2] - b[0][2], 3)]


def _next_to(host: dict, new: dict) -> list[int]:
    a, b = _corners(host), _corners(new)
    return [0, 0] if not a or not b else [math.ceil(a[2] - b[0] + 8), round(a[3] - b[3])]


def insertion(design: Design, name: str, prefix: str = "", values: dict | None = None, at: list | None = None, rot: list | None = None, place: list | None = None,
              nets: dict | None = None, join: dict | None = None) -> dict:
    """The insert_design command with its places worked out. Builds the entry first, because that can take longer than a design may be locked."""
    data, _, _ = fragment(entry(name), values, design.params)
    if data["assembly"]["components"] and at is None and not join:
        at = _beside(design.data, data)
    if data["circuit"]["symbols"] and place is None:
        place = _next_to(design.data, data)
    asked = {"prefix": prefix, "values": values, "at": at, "rot": rot, "place": place, "nets": nets, "join": join}
    return {"do": "insert_design", "name": name, **{k: v for k, v in asked.items() if v}}


@command
def insert_design(d: Design, name: str, prefix: str = "", values: dict | None = None, at: list | None = None, rot: list | None = None, place: list | None = None,
                  nets: dict | None = None, join: dict | None = None):
    """Put a design from the library (atlas_designs) into this one. Everything in it gets the prefix, so it can be inserted several times.
    values: its settings, e.g. {"wall": 3}, or "=board_w + 4" to follow a dimension of this design. at and rot: where it goes in the assembly, in mm and degrees; place: where on the schematic. Left out, it goes beside what is there.
    nets: what its open nets connect to, a net or a pin: {"IN": "+12V", "SIGNAL": "A1.D9"}. Grounds are joined by themselves.
    join: fix it to something here by two connectors instead of at: {"base.mount": "frame.top"}."""
    e = entry(name)
    new, chosen, names = fragment(e, values, d.params)
    out = _merge(d, e, new, _prefix(d.data, prefix or e.name), values or {}, at, rot, place, nets or {}, join or {})
    out["to_connect"] = {k: _said(what, chosen, names) for k, what in out["to_connect"].items()}
    return out


def _merge(d: Design, e: Entry, new: dict, prefix: str, values: dict, at, rot, place, nets: dict, join: dict) -> dict:
    data, asm, c = d.data, d.data["assembly"], d.data["circuit"]
    pre = lambda k: f"{prefix}_{k}"
    if rot is not None and at is None and not join:
        at = [0, 0, 0]
    params = {k: pre(k) for k in new["params"]}
    parts = {k: k if "library" in p and not _reads(p) and data["parts"].get(k, p) == p else pre(k) for k, p in new["parts"].items()}
    comps = {k: pre(k) for k in new["assembly"]["components"]}
    swap = lambda x: _rename(x, params)
    end = lambda x: comps[x.partition(".")[0]] + "." + x.partition(".")[2]

    data["params"] |= {params[k]: swap(values[k]) if isinstance(values.get(k), str) and values[k].startswith("=") else swap(v) for k, v in new["params"].items()}
    if e.let:
        data["params"] |= {params[k]: _rename(new["params"][k], params) for k in e.let if k in params}
    data["parts"] |= {parts[k]: swap(p) for k, p in new["parts"].items()}
    if new.get("solids"):
        data["solids"] = data.get("solids", {}) | copy.deepcopy(new["solids"])
    ours = lambda x, key: {key: {pre(r): s for r, s in x[key].items()}} if key in x else {}
    sees = lambda p: {"cameras": [{**s, "board": pre(s["board"])} for s in p["cameras"]]} if "cameras" in p else {}
    placed = {comps[k]: swap(p) | {"part": parts[p["part"]]} | ours(p, "carries") | sees(p) for k, p in new["assembly"]["components"].items()}
    asm["components"] |= placed
    for k, j in new["assembly"]["joints"].items():
        asm["joints"][pre(k)] = swap(j) | {x: end(j[x]) for x in ("a", "b", "screw", "into") if j.get(x)} | ({"through": [end(t) for t in j["through"]]} if "through" in j else {}) | ours(j, "wired")
    if new["assembly"].get("groups"):
        asm["groups"] = groups(data) | {pre(g): [comps[m] for m in ms] for g, ms in new["assembly"]["groups"].items()}
    elif len(comps) > 1:
        asm["groups"] = groups(data) | {prefix: list(comps.values())}
    grounded = [k for k, p in placed.items() if p.get("ground")]
    if join:
        _hang(d, e, new, comps, grounded, join, pre("mount"))
    elif placed:
        _move(d, placed, _beside({**data, "assembly": {**asm, "components": {k: v for k, v in asm["components"].items() if k not in placed}}}, new) if at is None else at, rot)

    left = _merge_circuit(d, e, new, prefix, place, nets) if new["circuit"]["symbols"] or new["circuit"]["devices"] else {}
    if nets and not new["circuit"]["symbols"]:
        raise CommandError(f"{e.name} has no circuit, so nets doesn't apply")
    ends = {(end(k) if k.partition(".")[0] in comps else left[k]): what for k, what in e.ends.items() if (k.partition(".")[0] in comps and k not in join) or k in left}
    return {"prefix": prefix, **({"components": list(placed)} if placed else {}), **({"symbols": [pre(k) for k in new["circuit"]["symbols"]]} if new["circuit"]["symbols"] else {}),
            **({"dimensions": [params[k] for k in new["params"] if k in e.params]} if any(k in e.params for k in params) else {}), "to_connect": ends}


def _rename(x, names: dict):
    """The same, with the names in its expressions changed."""
    if isinstance(x, dict):
        return {k: _rename(v, names) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rename(v, names) for v in x]
    if isinstance(x, str) and x.startswith("="):
        return re.sub(r"(?<![\w.])[A-Za-z_]\w*", lambda m: names.get(m[0], m[0]), x)
    return copy.deepcopy(x)


def _move(d: Design, placed: dict, at, rot):
    from build123d import Location
    p = d.params
    shift = Location(tuple(number(v, p) for v in _triple(at, "at")), tuple(number(v, p) for v in _triple(rot, "rot")) if rot is not None else (0, 0, 0))
    for c in placed.values():
        if not c.get("ground"):
            continue
        its = [c.get(k, [0, 0, 0]) for k in ("at", "rot")]
        if not any(number(v, p) for v in its[0] + its[1]):
            c["at"] = list(at)
            if rot is not None:
                c["rot"] = list(rot)
        elif rot is None:
            c["at"] = [f"{a if str(a).startswith('=') else f'={a}'} + ({str(b).lstrip('=')})" if isinstance(a, str) or isinstance(b, str) else round(a + b, 6) for a, b in zip(its[0], at)]
        else:
            now = shift * Location(tuple(number(v, p) for v in its[0]), tuple(number(v, p) for v in its[1]))
            c["at"], c["rot"] = [round(v, 6) for v in now.position], [round(v, 6) for v in now.orientation]
        if not any(isinstance(v, str) or v for v in c["at"]):
            del c["at"]


def _triple(v, what):
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise CommandError(f"{what} must be three numbers [x, y, z], not {v!r}")
    return v


def _hang(d: Design, e: Entry, new: dict, comps: dict, grounded: list[str], join: dict, id_: str):
    if len(join) != 1:
        raise CommandError('join looks like {"base.mount": "frame.top"}: one connector of the inserted design, and one here')
    (mine, theirs), = join.items()
    who, _, con = mine.partition(".")
    if who not in comps:
        raise CommandError(f"{e.name} has no component {who!r}; it has {', '.join(comps)}")
    if len(grounded) != 1:
        raise CommandError(f"{e.name} is in {len(grounded)} separate pieces, so it can't hang on one joint; place it with at")
    d.data["assembly"]["components"][grounded[0]].pop("ground")
    for k in ("at", "rot"):
        d.data["assembly"]["components"][grounded[0]].pop(k, None)
    _mech.add_joint(d, theirs, f"{comps[who]}.{con}", "rigid", id_)


def _merge_circuit(d: Design, e: Entry, new: dict, prefix: str, place, nets: dict) -> dict[str, str]:
    """Adds the circuit and returns the new name of each net that is left to connect."""
    c, his = d.data["circuit"], new["circuit"]
    dx, dy = _snap(place) if place is not None else _next_to(d.data, new)
    on = lambda at: [at[0] + dx, at[1] + dy]
    kinds = {x["net"]: x["kind"] for x in his["labels"].values()}
    if unknown := [n for n in nets if n not in kinds]:
        raise CommandError(f"{e.name} has no open net {', '.join(unknown)}; it has {', '.join(kinds) or 'none'}")
    host, called, pins = Circuit(d.data), {}, {}
    for net, kind in kinds.items():
        to = nets.get(net)
        if to is not None and (ref := str(to).partition("."))[1] and ref[0] in c["symbols"]:
            dev = host.devices[ref[0]]
            if dev is None or dev.pin(ref[2]) is None:
                raise CommandError(f"{ref[0]} has no pin {ref[2]!r}" + (f"; its pins are {', '.join(p.name for p in dev.pins)}" if dev else ""))
            names = host.names[host.net_of[f"{ref[0]}.{dev.pin(ref[2]).name}"]]
            called[net] = names[0] if names else f"{prefix}_{net}"
            if not names:
                pins[net] = f"{ref[0]}.{dev.pin(ref[2]).name}"
        elif to is not None and re.fullmatch(r"[A-Za-z]\w*\.\S+", str(to)) and not any(x["net"] == to for x in c["labels"].values()):
            raise CommandError(f"there is no part {str(to).partition('.')[0]} here, so {net} can't go to {to}")
        else:
            called[net] = _net_name(to) if to is not None else net if kind == "ground" else f"{prefix}_{net}"
    types = {}
    for t, spec in his["devices"].items():
        types[t] = t if c["devices"].get(t, spec) == spec else f"{prefix}_{t}"
        c["devices"][types[t]] = copy.deepcopy(spec)
    refs = {r: f"{prefix}_{r}" for r in his["symbols"]}
    for r, s in his["symbols"].items():
        c["symbols"][refs[r]] = {**copy.deepcopy(s), "type": types.get(s["type"], s["type"]), "at": on(s["at"])}
    names = {}
    for k, x in his["junctions"].items():
        names[k] = fresh_id(c["junctions"], "J_")
        c["junctions"][names[k]] = {**x, "at": on(x["at"])}
    first = {}
    for k, x in his["labels"].items():
        names[k], net = fresh_id(c["labels"], "L_"), called[x["net"]]
        c["labels"][names[k]] = {**x, "net": net, "kind": _kind_of(net) if x["net"] in nets and x["kind"] == _kind_of(x["net"]) else x["kind"], "at": on(x["at"])}
        first.setdefault(x["net"], names[k])
    end = lambda x: names[x] if x in names else f"{refs[x.partition('.')[0]]}.{x.partition('.')[2]}"
    for w in his["wires"].values():
        c["wires"][fresh_id(c["wires"], "W")] = {**copy.deepcopy(w), "from": end(w["from"]), "to": end(w["to"]), **({"via": [on(p) for p in w["via"]]} if w.get("via") else {})}
    for net, pin in pins.items():
        connect(d, pin, first[net])
    return {n: called[n] for n in kinds if n not in nets and kinds[n] != "ground"}


# ---- keeping your own

def save(design: Design, name: str, does: list[str] | str, take: list[str] | None = None, title: str = "", about: str = "", avoid: str = "", params: dict | None = None,
         checks: list[dict] | None = None, bench: list[dict] | None = None, source: list[dict] | None = None, replace: bool = False) -> tuple[Entry, Path]:
    """Keep some of a design, or all of it, as an entry of yours. take: components, groups, parts and symbols, by name or pattern.
    params says which dimensions can be chosen and how far: {"wall": [1.2, 5]}, or {"r_led": {"of": "R1.ohms", "least": 100, "what": "..."}} for a value in the circuit."""
    if check_id(name) == Path(LIMITS).stem or (BUILT_IN / f"{name}.json").exists():
        raise CommandError(f"{name} is already used by Colosseum; pick another name")
    path = yours() / f"{name}.json"
    if path.exists() and not replace:
        raise CommandError(f"you already have a design called {name}; pick another name, or replace it")
    does = [does] if isinstance(does, str) else list(does or [])
    if not does or not all(isinstance(x, str) and x.strip() for x in does):
        raise CommandError('does says what it is for, in words you would search with, such as ["hold a motor"]')
    data = design.data
    comps, refs, parts = _taken(data, take)
    notes: list[str] = []
    mech, open_mech, used = _mech_commands(design, comps, parts, notes) if comps or parts else ([], {}, set())
    elec, open_elec = _elec_commands(data, refs, notes) if refs else ([], {})
    both = _ties(data, comps, refs, {c["id"] for c in mech if c["do"] == "add_joint"}, notes)
    raw = {k: v for k, v in data["params"].items() if k in used}
    settings = {k: {"value": real(v, k)} for k, v in raw.items() if not isinstance(v, str)}
    let = {k: "=" + v.lstrip("=") for k, v in raw.items() if isinstance(v, str)}
    _offer(settings, elec, params or {})
    if any(data["pcb"].get(k) for k in ("placement", "tracks", "vias", "pours")) and refs:
        notes.append("where its parts are on the board, and the tracks")
    if refs and set(refs) & {*data["wiring"]["modules"], *data.get("code", {})}:
        notes.append("the wiring picture and the programs of its boards")
    if data["rules"]["asserts"] or data["rules"].get("goals") or data["rules"].get("tests"):
        notes.append("your own rules, goals and code tests")
    moving = any(c["do"] == "add_joint" and c["type"] != "rigid" for c in mech)
    raw = {"format": FORMAT, "name": name, "title": title or name.replace("_", " ").capitalize(), "kind": "design" if refs and (comps or parts) else "circuit" if refs else "mechanism" if moving else "structure",
           "does": does, "about": about, "avoid": avoid, "params": settings, "let": let, "commands": mech + elec + both, "ends": open_mech | open_elec, "bench": bench or [], "checks": checks or [], "source": source or [], "left_out": notes}
    raw = json.loads(json.dumps({k: v for k, v in raw.items() if v not in ("", [], {})}))
    e = read(raw, name, own=True)
    _same_again(design, e, comps, refs)
    results = verify(e)
    if failed := [f"{r['says']}: {r['measured']}" for r in results[1:] if not r["ok"]]:
        raise CommandError(f"it isn't saved, because a check fails. {'; '.join(failed)}")
    raw["rules"] = [] if results[0]["ok"] else results[0]["measured"].split("; ")
    _store(path, raw)
    return read(raw, name, own=True), path


def _ties(data: dict, comps: list[str], refs: list[str], joints: set[str], notes: list[str]) -> list[dict]:
    """What joins the assembly to the circuit: motors on joints, and sensors and cameras on components."""
    out, lost = [], []
    for k, j in data["assembly"]["joints"].items():
        for ref, s in j.get("wired", {}).items():
            if k in joints and ref in refs:
                out.append({"do": "wire_joint", "joint": k, "part": ref, "settings": s})
            elif k in joints or ref in refs:
                lost.append(f"{ref} on {k}")
    for k, c in data["assembly"]["components"].items():
        for ref, s in c.get("carries", {}).items():
            if k in comps and ref in refs:
                out.append({"do": "mount_sensor", "part": ref, "component": k, **s})
            elif k in comps or ref in refs:
                lost.append(f"{ref} on {k}")
        for s in c.get("cameras", ()):
            if k in comps and s["board"] in refs:
                out.append({"do": "set_camera", "component": k, **s})
            elif k in comps or s["board"] in refs:
                lost.append(f"camera {s['number']} of {s['board']} on {k}")
    if lost:
        notes.append(f"{', '.join(lost)}, because only one of the two is kept")
    return out


def _store(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    for attempt in range(20):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            time.sleep(.02)
    raise CommandError(f"{path.name} is locked by another program")


def _taken(data: dict, take) -> tuple[list[str], list[str], list[str]]:
    """The components, symbols and lone parts that are meant."""
    have, symbols = data["assembly"]["components"], data["circuit"]["symbols"]
    if not take:
        comps, refs, parts = list(have), list(symbols), [p for p in data["parts"] if p not in {c["part"] for c in have.values()}]
    else:
        comps, refs, parts = [], [], []
        for t in [take] if isinstance(take, str) else take:
            c = pick(data, [t]) if t in groups(data) or fnmatch.filter(have, str(t)) else []
            r = fnmatch.filter(symbols, str(t))
            p = [t] if not c and t in data["parts"] else []
            if not c + r + p:
                raise CommandError(f"there is no component, group, symbol or part {t!r}")
            comps, refs, parts = comps + c, refs + r, parts + p
    for j in data["assembly"]["joints"].values():
        if j["type"] == "fastener" and {x.partition(".")[0] for x in [*j["through"], *([j["into"]] if j.get("into") else [])]} <= set(comps):
            comps.append(j["screw"].partition(".")[0])
    comps = [c for c in have if c in comps]
    if any(data["parts"][have[c]["part"]].get("library") == "pcb" for c in comps):
        raise CommandError("the design's own board can't be kept for reuse yet; leave it out of take")
    if not comps + refs + parts:
        raise CommandError("there is nothing to keep yet")
    return comps, list(dict.fromkeys(refs)), list(dict.fromkeys(parts))


def _mech_commands(design: Design, comps: list[str], parts: list[str], notes: list[str]):
    from .mech.model import Model
    data, m = design.data, Model.of(design)
    asm, inside = data["assembly"], set(comps)
    if broken := [p for p in {*parts, *(asm["components"][c]["part"] for c in comps)} if p in m.part_errors]:
        raise CommandError(f"part {broken[0]} doesn't build: {m.part_errors[broken[0]]}")
    ends_of = lambda j: [j[k] for k in ("a", "b", "screw", "into") if j.get(k)] + list(j.get("through", []))
    kept, ends, cluster = {}, {}, {c: c for c in comps}

    def root(x):
        while cluster[x] != x:
            x = cluster[x]
        return x

    for jid, j in asm["joints"].items():
        its = ends_of(j)
        mine = [x for x in its if x.partition(".")[0] in inside]
        if len(mine) == len(its):
            kept[jid] = j
            for x in its[1:]:
                cluster[root(x.partition(".")[0])] = root(its[0].partition(".")[0])
        elif mine:
            others = ", ".join(x for x in its if x not in mine)
            what = "screwed" if j["type"] == "fastener" else "fixed" if j["type"] == "rigid" else f"joined ({j['type']})"
            ends |= {x: f"was {what} to {others}" for x in mine}
    grounds = [c for c in comps if asm["components"][c].get("ground")]
    for r in {root(c) for c in comps} - {root(c) for c in grounds}:
        grounds.append(next((c for c in comps if root(c) == r and any(x.partition(".")[0] == c for x in ends)), next(c for c in comps if root(c) == r)))
    origin = m.components[next(c for c in comps if c in grounds)].loc.position if comps else None
    out = []
    names = list(dict.fromkeys([*parts, *(asm["components"][c]["part"] for c in comps)]))
    for p in names:
        spec = data["parts"][p]
        if solids := {f["solid"] for f in spec.get("features", []) if f.get("type") == "step"}:
            out.append({"do": "add_step", "file": "the library", "parts": {p: spec}, "components": {}, "joints": {}, "solids": {k: v for k, v in data.get("solids", {}).items() if k in solids}})
        elif "library" in spec:
            out.append({"do": "add_bought_part", "name": p, "library": spec["library"], "params": spec.get("params", {}), "title": spec.get("title", "")})
            if extra := {k: spec[k] for k in ("material", "color") if k in spec}:
                out.append({"do": "set_part", "name": p, **extra})
        else:
            out.append({"do": "add_part", "name": p, **{k: spec[k] for k in ("material", "title", "color", "process", "features") if k in spec}})
    for c in comps:
        spec, new = asm["components"][c], {"do": "add_component", "part": asm["components"][c]["part"], "id": c}
        if c in grounds:
            loc = m.components[c].loc
            at, rot = [round(a - b, 6) + 0.0 for a, b in zip(loc.position, origin)], [round(v, 6) + 0.0 for v in loc.orientation]
            new |= {"ground": True, **({"at": at} if any(at) else {}), **({"rot": rot} if any(rot) else {})}
            if len(grounds) > 1 and _reads([spec.get("at"), spec.get("rot")]):
                notes.append(f"how the place of {c} follows from {', '.join(sorted(_reads([spec.get('at'), spec.get('rot')])))}; it is fixed now")
        out.append(new)
        if spec.get("physics"):
            out.append({"do": "set_physics", "id": c, **spec["physics"]})
    for jid, j in kept.items():
        do = "add_fastener" if j["type"] == "fastener" else "add_joint"
        takes = inspect.signature(COMMANDS[do]).parameters
        out.append({"do": do, "id": jid, **{k: v for k, v in j.items() if k in takes and (do, k) != ("add_fastener", "type")}})
        if lost := [k for k in j if k not in takes and k not in ("type", "wired")]:
            notes.append(f"{', '.join(lost)} of the joint {jid}")
    out += [{"do": "group", "name": g, "members": ms} for g, cs in groups(data).items() if (ms := [c for c in cs if c in inside])]
    used, ahead = set(), _reads(out)
    while ahead:
        used |= ahead
        ahead = _reads([v if str(v).startswith("=") else f"={v}" for k in ahead if isinstance(v := data["params"].get(k), str)]) - used
    if lost := used - data["params"].keys():
        raise CommandError(f"it uses {', '.join(sorted(lost))}, which the design has no value for")
    return out, ends, used


def _elec_commands(data: dict, refs: list[str], notes: list[str]):
    c, ckt, inside = data["circuit"], Circuit(data), set(refs)
    out, ends = [], {}
    for t in dict.fromkeys(c["symbols"][r]["type"] for r in refs):
        spec = c["devices"].get(t)
        if spec is None:
            if t not in DEVICES:
                raise CommandError(f"the library has no {t} any more")
        elif spec.get("chip"):
            out.append({"do": "design_chip", "name": t, "verilog": spec["chip"]["verilog"], "test": spec["chip"]["test"], "top": spec["chip"].get("top", ""), "volts": round(spec["props"]["v_max"] / 1.1, 4), "amps": spec["props"]["amps"]})
        else:
            out.append({"do": "define_device", "type": t, **{k: spec[k] for k in ("title", "pins", "ref", "props", "units", "model", "footprint", "source", "origin", "drawn", "assumed", "board") if spec.get(k)}})
    spots = [p for r in refs for p in (c["symbols"][r]["at"],)]
    x0, y0 = min(p[0] for p in spots), min(p[1] for p in spots)
    on = lambda at: [at[0] - x0, at[1] - y0]
    redrawn = {r for r in refs if c["symbols"][r].get("drawn")}
    if redrawn:
        notes.append(f"the imported drawing of {', '.join(sorted(redrawn))}; Colosseum draws it itself")
    for r in refs:
        s = c["symbols"][r]
        out.append({"do": "add_symbol", "type": s["type"], "ref": r, "at": on(s["at"]), "rot": s.get("rot", 0), "mirror": s.get("mirror", False), "props": s.get("props", {})})
        if s.get("footprint"):
            out.append({"do": "set_footprint", "ref": r, "footprint": s["footprint"]})
        if s.get("spice"):
            out.append({"do": "set_spice_model", "ref": r, "model": s["spice"]["text"], "pins": s["spice"]["pins"]})
        out += [{"do": "set_limits", "ref": r, "props": {k: x["value"]}, "source": x["source"]} for k, x in s.get("sources", {}).items() if s["props"].get(k) == x["value"]]
        out += [{"do": "mark_unused", "pin": f"{r}.{p}"} for p in s.get("unused", [])]

    # what still hangs together once the other parts are gone
    near = defaultdict(set)
    for w in c["wires"].values():
        near[w["from"]].add(w["to"])
        near[w["to"]].add(w["from"])
    outside = lambda p: p not in c["labels"] and p not in c["junctions"] and p.partition(".")[0] not in inside
    piece: dict[str, int] = {}
    pins = [p for r in refs if ckt.devices[r] for p in (f"{r}.{q.name}" for q in ckt.devices[r].pins)]
    for n, start in enumerate(pins):
        ahead = [start]
        while ahead:
            if (p := ahead.pop()) not in piece and not outside(p):
                piece[p] = n
                ahead += near[p]
    nets = defaultdict(lambda: defaultdict(list))
    for p in pins:
        nets[ckt.net_of[p]][piece[p]].append(p)
    out += [{"do": "add_label", "id": k, "net": x["net"], "kind": x["kind"], "at": on(x["at"]), **({"rot": x["rot"]} if "rot" in x else {})} for k, x in c["labels"].items() if k in piece]
    out += [{"do": "add_junction", "id": k, "at": on(x["at"])} for k, x in c["junctions"].items() if k in piece]
    for w in c["wires"].values():
        if w["from"] in piece and w["to"] in piece:
            straight = w.get("via") and not {w["from"].partition(".")[0], w["to"].partition(".")[0]} & redrawn
            out.append({"do": "connect", "a": w["from"], "b": w["to"], **({"via": [on(p) for p in w["via"]]} if straight else {}), **{k: w[k] for k in ("awg", "color") if w.get(k) is not None}})
    extra = 0
    for net, pieces in nets.items():
        others = [p for p in ckt.pins_on(net) if outside(p)]
        names = ckt.names[net]
        if len(pieces) == 1 and not others and not names:
            continue
        called = names[0] if names else re.sub(r"\W+", "_", f"{pins_ if (pins_ := sorted(p for ps in pieces.values() for p in ps)[0]) else ''}")
        for ps in pieces.values():
            if any(k in piece and piece[k] == piece[ps[0]] and x["net"] in names for k, x in c["labels"].items()):
                continue
            (x, y), way = ckt.pin_pos(ps[0])
            extra += 1
            out.append({"do": "add_label", "id": f"end_{extra}", "net": called, "at": [x + 2 * way[0] - x0, y + 2 * way[1] - y0], "to": ps[0]})
        if _kind_of(called) != "ground" and not any(x["kind"] == "ground" for k, x in c["labels"].items() if x["net"] == called):
            ends[called] = f"went to {', '.join(others[:4])}" + (f" and {len(others) - 4} more" if len(others) > 4 else "") if others else "a net with this name, to connect to if you need it"
    return out, ends


def _offer(settings: dict, elec: list[dict], params: dict):
    """Say what may be chosen in a saved design, and how far."""
    for k, how in params.items():
        how = {"least": how[0], "most": how[1]} if isinstance(how, (list, tuple)) and len(how) == 2 else how
        if not isinstance(how, dict) or (extra := set(how) - {"least", "most", "unit", "what", "of", "value"}):
            raise CommandError(f'{k}: write a range [1, 5], or {{"least": 1, "most": 5, "unit": "mm", "what": "..."}}')
        how = dict(how)
        if of := how.pop("of", None):
            ref, _, prop = str(of).partition(".")
            c = next((c for c in elec if c["do"] == "add_symbol" and c["ref"] == ref), None)
            if c is None or k in settings:
                raise CommandError(f"{k}: {ref} isn't a symbol that is kept" if c is None else f"{k} is already a dimension; pick another name")
            dev = DEVICES.get(c["type"]) or next(_custom(x) for x in elec if x["do"] == "define_device" and x["type"] == c["type"])
            v = {**dev.props, **c["props"]}.get(prop)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise CommandError(f"{of} isn't a number that can be chosen")
            c["props"] = {**c["props"], prop: f"={k}"}
            settings[k] = {"value": v}
        if k not in settings:
            raise CommandError(f"{k} isn't a dimension that what you keep uses" + (f"; it uses {', '.join(settings)}" if settings else ""))
        settings[k] |= {x: real(v, f"{k}'s {x}") if x in ("least", "most", "value") else str(v) for x, v in how.items()}


def _custom(c: dict):
    return custom({k: v for k, v in c.items() if k not in ("do", "type")}, c["type"])


def _same_again(design: Design, e: Entry, comps: list[str], refs: list[str]):
    """Refuse to keep something that wouldn't come back the same: every part in its place, every pin on the same net, also after it is renamed."""
    from .mech.model import Model
    new, _, _ = fragment(e)
    host = Design.from_data(EMPTY)
    _merge(host, e, copy.deepcopy(new), "x", {}, [0, 0, 0], None, [0, 0], {}, {})
    if comps:
        was, now = Model.of(design), Model.of(host)
        first = next(c["id"] for c in e.commands if c["do"] == "add_component" and c.get("ground"))
        shift = [a - b for a, b in zip(was.components[first].loc.position, now.components[f"x_{first}"].loc.position)]
        for c in comps:
            a, b = was.components[c], now.components.get(f"x_{c}")
            if b is None:
                raise CommandError(f"{c} can't be kept: {now.part_errors}")
            off = max(abs(p - q - s) for p, q, s in zip(a.centre, b.centre, shift))
            if off > .01 or abs(a.mass - b.mass) > 1e-3 * a.mass + 1e-6:
                raise CommandError(f"{c} would come back {off:.2f} mm out of place, because what holds it isn't kept; take that too")
    if refs:
        a, b = Circuit(design.data), Circuit(host.data)
        pins = [f"{r}.{p.name}" for r in refs if a.devices[r] for p in a.devices[r].pins]
        both = defaultdict(set)
        for p in pins:
            both[a.net_of[p]].add(b.net_of[f"x_{p}"])
        if wrong := [n for n, x in both.items() if len(x) > 1]:
            raise CommandError(f"the net {wrong[0]} would come apart")
        if len({x for s in both.values() for x in s}) != len(both):
            raise CommandError("two nets would be joined")


# ---- limits from datasheets

@command
def set_limits(d: Design, ref: str, props: dict, source: str):
    """Set a part's values from its datasheet and keep where they come from, e.g. {"v_ds_max": 55, "part": "IRLZ44N"}, source "https://…pdf, page 2". Then atlas_limits can remember them for other designs."""
    if not isinstance(source, str) or len(source.strip()) < 4:
        raise CommandError("source must say where the values come from: a link to the datasheet, or its name and page")
    c = d.data["circuit"]
    s = get(c["symbols"], ref, "symbol")
    new = read_props(device(c, s["type"]), s["props"], props)
    s["props"].update(new)
    s["sources"] = s.get("sources", {}) | {k: {"value": s["props"][k], "source": source.strip()} for k in new if k not in USAGE}


def _remembered() -> dict[str, dict]:
    path = yours() / LIMITS
    if not path.exists():
        return {}
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        if kept["format"] != FORMAT:
            raise ValueError(f"it uses format {kept['format']!r}")
        return {k: v for k, v in kept["parts"].items() if isinstance(v["props"], dict)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise CommandError(f"{path} can't be read: {e}. Repair it or move it away") from None


def _key(part: str) -> str:
    return re.sub(r"\s+", "", part).upper()


def _part(c: dict, ref: str) -> str:
    """The manufacturer's part number of a symbol, or nothing if it is a part in general."""
    s, dev = c["symbols"][ref], device(c, c["symbols"][ref]["type"])
    if dev is None:
        return ""
    part = str(s["props"].get("part") or props_of(dev, s).get("part") or "").strip()
    if s["type"] in c["devices"]:
        return part or s["type"]
    if part == dev.title and re.search(r"\d", s["type"]):
        part = dev.props["part"]        # an IRLZ44N with other limits is still one, but a plain NMOS with other limits is some other part
    return "" if part == dev.title or not re.search(r"\d", part) else part


def remember(design: Design, ref: str, source: str = "", props: list[str] | None = None, replace: bool = False) -> list[str]:
    """Keep a part's limits in your library, under its part number, for the next design that uses it. Only values that say where they come from are kept."""
    c = design.data["circuit"]
    s = get(c["symbols"], ref, "symbol")
    part = _part(c, ref)
    if not part:
        raise CommandError(f"{ref} has no part number, so there is nothing to remember it by. Set it first, with set_props {{\"part\": \"...\"}}" if "part" in device(c, s["type"]).props else f"{ref} is a {s['type']}, which has no part number in Colosseum, so there is nothing to remember it by")
    spec, notes, new = c["devices"].get(s["type"]), [], {}
    if spec:
        where = source.strip() or spec.get("source", "")
        new = {k: {"value": v, "source": where} for k, v in spec["props"].items() if k not in USAGE - {"amps"} and k not in spec.get("assumed", {})} if where else {}
        if spec.get("assumed"):
            notes.append(f"{', '.join(spec['assumed'])} left out: Colosseum assumed {'it' if len(spec['assumed']) == 1 else 'them'}")
    unsaid = []
    for k, v in s["props"].items():
        if k in USAGE or not spec and device(c, s["type"]).props.get(k) == v and k not in s.get("sources", {}):
            continue
        said = s.get("sources", {}).get(k)
        if where := source.strip() or (said["source"] if said and said["value"] == v else ""):
            new[k] = {"value": v, "source": where}
        elif k not in new or new[k]["value"] != v:
            unsaid.append(k)
            new.pop(k, None)
    if props:
        if lost := [k for k in props if k not in new and k not in unsaid]:
            raise CommandError(f"{ref} has no value of its own for {', '.join(lost)}; it has {', '.join([*new, *unsaid]) or 'none'}")
        new, unsaid = {k: v for k, v in new.items() if k in props}, [k for k in unsaid if k in props]
    if unsaid:
        notes.append(f"{', '.join(unsaid)} left out: nothing says where {'it comes' if len(unsaid) == 1 else 'they come'} from. Give the datasheet as source")
    if not new and not (spec and spec["model"] and spec.get("source")):
        raise CommandError(f"there is nothing to remember about {ref}" + (f": {'; '.join(notes)}" if notes else "; it has only the library's own values"))
    folder = yours()
    with locked(folder / ".limits.lock"):
        have = _remembered()
        old = have.get(_key(part), {"props": {}})
        if (differ := [f"{k} was {old['props'][k]['value']} ({old['props'][k]['source']}) and is now {v['value']}" for k, v in new.items() if k in old["props"] and old["props"][k]["value"] != v["value"]]) and not replace:
            raise CommandError(f"{part} is already remembered with other values: {'; '.join(differ)}. Use replace if the new ones are right")
        row = {"part": part, "type": s["type"], "props": old["props"] | new, "when": time.strftime("%Y-%m-%d")}
        if spec and spec["model"] and spec.get("source") and not spec.get("assumed"):
            row["device"] = {k: spec[k] for k in ("title", "pins", "props", "units", "model", "source") if spec.get(k)}
        elif "device" in old:
            row["device"] = old["device"]
        _store(folder / LIMITS, {"format": FORMAT, "parts": have | {_key(part): row}})
    return [f"Remembered for {part}: " + ", ".join(f"{k} = {v['value']} ({v['source']})" for k, v in new.items()) + (", and how it behaves" if "device" in row else ""), *notes]


def forget(part: str) -> str:
    """Drop what is remembered about a part."""
    with locked(yours() / ".limits.lock"):
        have = _remembered()
        if _key(part) not in have:
            raise CommandError(f"nothing is remembered about {part!r}" + (f"; there is {', '.join(v['part'] for v in have.values())}" if have else ""))
        gone = have.pop(_key(part))
        _store(yours() / LIMITS, {"format": FORMAT, "parts": have})
    return f"Forgot {gone['part']}"


def _offered(c: dict, ref: str, have: dict) -> dict | None:
    """What is remembered about a symbol's part and isn't in this design yet, and what is set to something else here."""
    kept = have.get(_key(_part(c, ref))) if _part(c, ref) else None
    if not kept:
        return None
    s, spec = c["symbols"][ref], c["devices"].get(c["symbols"][ref]["type"])
    dev = device(c, s["type"])
    here = {**dev.props, **s["props"]}
    open_ = set((spec or {}).get("assumed", {}))
    new, differ = {}, {}
    for k, v in kept["props"].items():
        if k not in here and not (spec and "device" in kept):
            continue
        if here.get(k) == v["value"] and k not in open_:
            continue
        mine = k in s["props"] or spec and k in here and k not in open_
        (differ if mine else new)[k] = v
    behaves = bool(spec and "device" in kept and not spec["model"])
    return {"ref": ref, "part": kept["part"], "new": new, "differ": differ, "here": {k: here[k] for k in differ}, "behaves": behaves} if new or differ or behaves else None


def offers(design: Design) -> list[dict]:
    """The parts of a design that have remembered limits which it doesn't use."""
    have = _remembered()
    return [o for ref in design.data["circuit"]["symbols"] if have and (o := _offered(design.data["circuit"], ref, have))]


def offer_words(design: Design) -> list[str]:
    out = []
    for o in offers(design):
        say = lambda rows: ", ".join(f"{k} = {v['value']} ({v['source']})" for k, v in rows.items())
        if o["new"] or o["behaves"]:
            out.append(f"{o['ref']} is a {o['part']}, and your library remembers {say(o['new'])}{' and ' if o['new'] and o['behaves'] else ''}{'how it behaves' if o['behaves'] else ''}. Use it with use_remembered_limits.")
        if o["differ"]:
            out.append(f"{o['ref']} is a {o['part']}. Here " + ", ".join(f"{k} is {o['here'][k]}" for k in o["differ"]) + f", but your library remembers {say(o['differ'])}. Check which is right.")
    return out


@command
def use_remembered_limits(d: Design, ref: str, props: list | None = None):
    """Give a part the datasheet limits your library remembers for its part number, with their source. props: only these. A value that was already set here is left as it is; the answer names it."""
    c = d.data["circuit"]
    s = get(c["symbols"], ref, "symbol")
    o = _offered(c, ref, _remembered())
    if o is None:
        raise CommandError(f"nothing more is remembered about {ref}" + (f" ({_part(c, ref)})" if _part(c, ref) else ", which has no part number"))
    new = {k: v for k, v in o["new"].items() if props is None or k in props}
    if props and (lost := [k for k in props if k not in new]):
        raise CommandError(f"{', '.join(lost)}: " + ("already set here; change it with set_limits if the remembered value is right" if set(lost) <= set(o["differ"]) else f"not remembered for {o['part']}"))
    if not new and not o["behaves"]:
        raise CommandError(f"{ref} has its own values for {', '.join(o['differ'])}, so nothing is changed. Use set_limits if the remembered ones are right")
    spec = c["devices"].get(s["type"])
    if spec:
        kept = _remembered()[_key(o["part"])]
        its = kept.get("device") if o["behaves"] else None
        values = {**({k: v for k, v in its["props"].items() if k not in spec["props"] or k in spec.get("assumed", {})} if its else {}), **{k: v["value"] for k, v in new.items()}}
        set_behaviour(d, s["type"], values, its["model"] if its else spec["model"], its.get("units") if its else None, "; ".join(dict.fromkeys(v["source"] for v in new.values())) or its["source"])
    else:
        for k, v in new.items():
            set_limits(d, ref, {k: v["value"]}, v["source"])
    return {"set": {k: f"{v['value']} ({v['source']})" for k, v in new.items()}, **({"behaviour": "from the library"} if o["behaves"] else {}), **({"left_alone": {k: f"{o['here'][k]} here, {v['value']} remembered" for k, v in o["differ"].items()}} if o["differ"] else {})}


# ---- in words

def line(e: Entry) -> str:
    return f"{e.name} ({e.kind}{', yours' if e.own else ''}): {e.title}. For: {'; '.join(e.does[:4])}"


def in_words(e: Entry) -> str:
    chosen, names = _settle(e, None)
    out = [f"{e.name}: {e.title} ({e.kind}{', yours' if e.own else ''})", f"For: {'; '.join(e.does)}."]
    if e.about:
        out.append(e.about)
    if e.avoid:
        out.append(f"Not for: {e.avoid}")
    if e.params:
        out.append("Settings:")
        for k, p in e.params.items():
            unit = f" {p['unit']}" if p.get("unit") else ""
            span = f"one of {', '.join(p['choices'])}" if "choices" in p else f"{p['least']:g} to {p['most']:g}{unit}" if "least" in p and "most" in p else f"at least {p['least']:g}{unit}" if "least" in p else f"at most {p['most']:g}{unit}" if "most" in p else "any value"
            v = p["value"]
            out.append(f"- {k} = {v if isinstance(v, str) else f'{v:g}'}{unit} ({span})" + (f": {p['what']}" if p.get("what") else ""))
    if e.ends:
        out += ["To connect:", *(f"- {k}: {_said(what, chosen, names)}" for k, what in e.ends.items())]
    if e.checks:
        out += ["Checked, and checked again on your values with verify:", *(f"- {_said(c['says'], chosen, names)} ({how(c)})" for c in e.checks)]
    if e.tried:
        out.append("Also checked with " + "; ".join(", ".join(f"{k} = {v}" for k, v in t.items()) for t in e.tried) + ", and with each setting at its least and most where the others allow it.")
    if e.rules is not None:
        out.append("When it was saved, Colosseum's rules found nothing wrong with it on its own." if not e.rules else "When it was saved, on its own, Colosseum's rules found: " + " ".join(e.rules))
    if e.left_out:
        out.append(f"Not kept: {'; '.join(e.left_out)}.")
    if e.source:
        out += ["Sources:", *(f"- {s['for']}: {s['where']}" + (f", {s['url']}" if s.get("url") else "") for s in e.source)]
    return "\n".join(out)


def how(c: dict) -> str:
    return {"simulate": "simulated over time", "frequency": "simulated over frequency", "move": "simulated in motion", "load": "stress worked out by finite elements"}.get(next((k for k in ("simulate", "frequency", "move", "load") if k in c), ""), "worked out")
