"""The drawing board: rough sketches the person and the assistant make together before anything is designed.

They are kept beside the design in .atlas/sketch.json, never in it. Each option is a page with plain shapes on it,
measured from its bottom left corner. Any number of a shape can be a formula of the page's sliders. Changes are commands, as in the design, with an undo of their own.
"""
from __future__ import annotations

import copy
import inspect
import json
import keyword
import math
import re
import time
from pathlib import Path

from . import view
from .doc import CommandError, check_id, fresh_id, get, locked, real
from .expr import FUNCS, names_used, number

FILE = "sketch.json"
YOU = "you"
WIDE, TALL = 160, 100
KINDS = ("pen", "line", "arrow", "box", "circle", "poly", "text")
COLORS = ("ink", "grey", "blue", "green", "amber", "red", "purple")
FIELDS = ("kind", "pts", "r", "sides", "turn", "text", "high", "color", "from", "to", "about", "shift", "scale")
MOST_SHAPES, MOST_POINTS, MOST_OPTIONS, MOST_TEXT = 600, 400, 12, 400
MOST_SLIDERS, MOST_FORMULA = 6, 200
UNDO_KEEP = 100
EMPTY = {"rev": 0, "by": YOU, "options": {"A": {"title": "Option A", "note": "", "checked": "", "mm": None, "sliders": {}}}, "shapes": {}, "choices": []}


# ---- shapes

def _ring(c, r, sides, turn=0.0):
    return [(c[0] + r * math.cos(math.radians(turn + 360 * i / sides)), c[1] + r * math.sin(math.radians(turn + 360 * i / sides))) for i in range(sides)]


def lines_of(text: str, width: float, high: float) -> list[str]:
    """Text broken to fit a width. Letters are about .72 of their height wide."""
    import textwrap
    n = max(int(width / (.72 * high)), 4)
    return [row for part in text.split("\n") for row in (textwrap.wrap(part, n) or [""])]


def outline(s: dict) -> list[tuple]:
    """The points around a shape, or along a line."""
    pts = [tuple(p) for p in s["pts"]]
    if s["kind"] == "box":
        (x0, y0), (x1, y1) = pts
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if s["kind"] == "circle":
        return _ring(pts[0], s["r"], s.get("sides") or 36, s.get("turn", 0))
    if s["kind"] == "text":
        (x, y), high = pts[0], s["high"]
        rows = lines_of(s["text"], WIDE - x, high)
        w, h = max(map(len, rows)) * .72 * high, len(rows) * 1.7 * high
        return [(x, y - h), (x + w, y - h), (x + w, y), (x, y)]
    return pts


def bounds(s: dict) -> tuple[float, float, float, float]:
    pts = outline(s)
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def middle(s: dict) -> tuple[float, float]:
    x0, y0, x1, y1 = bounds(s)
    return (x0 + x1) / 2, (y0 + y1) / 2


def _edge(s: dict, toward) -> tuple[float, float]:
    """Where a line from the middle of a shape to a point leaves the shape."""
    c = middle(s)
    dx, dy = toward[0] - c[0], toward[1] - c[1]
    if s["kind"] in ("pen", "line", "text"):
        x0, y0, x1, y1 = bounds(s)
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    else:
        ring = outline(s)
    out = 0.0
    for a, b in zip(ring, ring[1:] + ring[:1]):
        ex, ey = b[0] - a[0], b[1] - a[1]
        det = ex * dy - ey * dx
        if abs(det) > 1e-9:
            t = (ex * (a[1] - c[1]) - ey * (a[0] - c[0])) / det
            u = (dx * (a[1] - c[1]) - dy * (a[0] - c[0])) / det
            if 0 <= u <= 1 and t > out:
                out = t
    return c[0] + dx * min(out, 1), c[1] + dy * min(out, 1)


# ---- sliders

IN_WORDS = re.compile(r"\{([^{}]+)\}")


def sliders(data: dict, option: str) -> dict:
    return data["options"][option].get("sliders", {})


def values(data: dict, option: str) -> dict[str, float]:
    return {k: v["value"] for k, v in sliders(data, option).items()}


def step(slider: dict) -> float:
    return 10 ** math.floor(math.log10((slider["most"] - slider["least"]) / 50))


def _formulas(s: dict) -> list[str]:
    numbers = [s.get("r"), s.get("turn"), s.get("scale"), *s.get("shift", ()), *s.get("about", ()), *(v for p in s["pts"] for v in p)]
    return [v for v in numbers if isinstance(v, str)]


def uses(s: dict, names) -> set[str]:
    """The sliders that change a shape."""
    return {n for f in [*_formulas(s), *IN_WORDS.findall(s.get("text", ""))] for n in names_used(f)} & set(names)


def _said(text: str, now: dict) -> str:
    """Words with each {formula} of sliders worked out. Other braces are left as they are."""
    return IN_WORDS.sub(lambda m: f"{round(number(m[1], now), 1):g}" if names_used(m[1]) & set(now) else m[0], text)


def solved(s: dict, now: dict) -> dict:
    """A shape in plain numbers, with the sliders at these values."""
    if not any(k in s for k in ("turn", "shift", "scale")) and not uses(s, now):
        return s
    n = lambda v: number(v, now)
    out = {k: v for k, v in s.items() if k not in ("turn", "about", "shift", "scale")}
    out["text"], out["pts"] = _said(s.get("text", ""), now), [[n(x), n(y)] for x, y in s["pts"]]
    turn, scale, shift = n(s.get("turn", 0)), n(s.get("scale", 1)), [n(v) for v in s.get("shift", (0, 0))]
    if scale < 0:
        raise ValueError(f"scale would be {scale:g}, and it can't be below 0")
    if s["kind"] == "box":
        (x0, y0), (x1, y1) = out["pts"]
        out["pts"] = [[min(x0, x1), min(y0, y1)], [max(x0, x1), max(y0, y1)]]
    if s["kind"] == "circle":
        if (r := n(s["r"])) < 0:
            raise ValueError(f"r would be {r:g}, and it can't be below 0")
        out["r"], out["turn"] = max(r * scale, .01), turn
    about = [n(v) for v in s["about"]] if "about" in s else middle(out)
    if s["kind"] == "box" and turn % 360:
        out["kind"], out["pts"] = "poly", outline(out)
    c, d = scale * math.cos(math.radians(turn)), scale * math.sin(math.radians(turn))
    out["pts"] = [[about[0] + shift[0] + c * (x - about[0]) - d * (y - about[1]), about[1] + shift[1] + d * (x - about[0]) + c * (y - about[1])] for x, y in out["pts"]]
    return out


def shown(data: dict, at: dict | None = None, option: str = "") -> dict:
    """The board in plain numbers, as it is drawn. at: other values for sliders, on one page or on all of them."""
    options = {}
    for k, o in data["options"].items():
        mine = {n: {**v, "value": min(max(at[n], v["least"]), v["most"]) if at and n in at and option in ("", k) else v["value"]} for n, v in o.get("sliders", {}).items()}
        options[k] = {**o, "sliders": mine}
    out = {**data, "options": options}
    now = {k: values(out, k) for k in options}
    out["shapes"] = {k: solved(s, now[s["option"]]) for k, s in data["shapes"].items()}
    for k, s in out["shapes"].items():
        if s.get("from") or s.get("to"):
            pts = list(s["pts"])
            for end, i in (("from", 0), ("to", -1)):
                if s.get(end):
                    pts[i] = list(middle(out["shapes"][s[end]]))
            out["shapes"][k] = {**s, "pts": pts}
    return out


def _value(v, what: str, now: dict):
    """A number, or a formula that is kept because sliders change it."""
    if not isinstance(v, str):
        return round(real(v, what), 2)
    if len(v) > MOST_FORMULA:
        raise CommandError(f"{what}: a formula can have {MOST_FORMULA} letters at most")
    v = v.strip().removeprefix("=")
    try:
        x = number(v, now)
    except ValueError as e:
        raise CommandError(f"{what}: {e}" + (f". The sliders on this page are: {', '.join(now) or 'none yet'}" if "unknown name" in str(e) else "")) from None
    return v if names_used(v) & set(now) else round(x, 2)


def _fits(data: dict, s: dict):
    """Refuse a shape that breaks or leaves the page anywhere along its sliders."""
    have, now = sliders(data, s["option"]), values(data, s["option"])
    spots = [("", now)]
    for k in sorted(uses(s, now)):
        low, high = have[k]["least"], have[k]["most"]
        spots += [(f"with {k} at {v:g}, ", {**now, k: v}) for v in (low + (high - low) * i / 8 for i in range(9))]
    for where, spot in spots:
        try:
            _on_page(solved(s, spot))
        except ValueError as e:
            raise CommandError(f"{where}{e}") from None


def _plus(v, by: float):
    """A number or a formula, and some more."""
    if not isinstance(v, str):
        return round(v + by, 2)
    if m := re.fullmatch(r"\((.*)\)\+\((-?[\d.]+)\)", v):
        v, by = m[1], by + float(m[2])
    return f"({v})+({round(by, 2):g})" if round(by, 2) else v


def _without(s: dict, name: str, value: float, now: dict):
    """Leave a shape as it stands, no longer following a slider."""
    left = {k: v for k, v in now.items() if k != name}
    swap = lambda f: re.sub(rf"\b{name}\b", f"({value!r})", f)

    def fix(v):
        if not isinstance(v, str) or name not in names_used(v):
            return v
        return f if names_used(f := swap(v)) & set(left) else round(number(f, left), 4)
    for k in ("r", "turn", "scale"):
        if k in s:
            s[k] = fix(s[k])
    for k in ("shift", "about"):
        if k in s:
            s[k] = [fix(v) for v in s[k]]
    s["pts"] = [[fix(x), fix(y)] for x, y in s["pts"]]
    s["text"] = IN_WORDS.sub(lambda m: m[0] if name not in names_used(m[1]) else "{" + f + "}" if names_used(f := swap(m[1])) & set(left) else f"{round(number(f, left), 1):g}", s["text"])


# ---- lines and names

def path(data: dict, s: dict) -> list[tuple]:
    """The points of a line or arrow. An end tied to a shape stops at its edge."""
    pts = [tuple(p) for p in s["pts"]]
    a, b = (data["shapes"].get(s.get(k)) for k in ("from", "to"))
    if a:
        pts[0] = middle(a)
    if b:
        pts[-1] = middle(b)
    first, last = pts[1], pts[-2]
    if a:
        pts[0] = _edge(a, first)
    if b:
        pts[-1] = _edge(b, last)
    return pts


def label(data: dict, key: str) -> str:
    s = data["shapes"][key]
    words = " ".join(s.get("text", "").split())
    return f'{s["kind"]} "{words[:40]}"' if words else f"{s['kind']} {key}"


def simpler(pts, near=.25) -> list[tuple]:
    """A freehand line without the points that don't change its shape."""
    if len(pts) < 3:
        return list(pts)
    a, b = pts[0], pts[-1]
    long = math.dist(a, b)

    def off(p):
        if long < 1e-9:
            return math.dist(a, p)
        return abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1])) / long
    i = max(range(1, len(pts) - 1), key=lambda i: off(pts[i]))
    if off(pts[i]) <= near:
        return [a, b]
    return simpler(pts[:i + 1], near)[:-1] + simpler(pts[i:], near)


def _on_page(s: dict):
    x0, y0, x1, y1 = bounds(s)
    if x0 < -.01 or y0 < -.01 or x1 > WIDE + .01 or y1 > TALL + .01:
        raise CommandError(f"it reaches from ({x0:.0f}, {y0:.0f}) to ({x1:.0f}, {y1:.0f}), off the page, which goes from (0, 0) to ({WIDE}, {TALL})")


def _clean(data: dict, option: str, raw: dict) -> dict:
    """A shape with every value checked, or a refusal that says what to give instead."""
    if unknown := set(raw) - set(FIELDS):
        raise CommandError(f"a shape has no {', '.join(sorted(unknown))}; it takes {', '.join(FIELDS)}")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise CommandError(f"kind must be one of {', '.join(KINDS)}; got {kind!r}")
    s = {"kind": kind, "color": raw.get("color") or "ink"}
    if s["color"] not in COLORS:
        raise CommandError(f"color must be one of {', '.join(COLORS)}")
    text = raw.get("text") or ""
    if not isinstance(text, str) or len(text) > MOST_TEXT:
        raise CommandError(f"text must be words, {MOST_TEXT} letters at most")
    if kind == "text" and not text.strip():
        raise CommandError("text needs some words")
    s["text"], s["high"] = text.strip(), real(raw.get("high") or 4, "high", least=1.5, most=20)
    ties = {k: raw[k] for k in ("from", "to") if raw.get(k)}
    if ties and kind not in ("line", "arrow"):
        raise CommandError("only a line or an arrow has from and to")
    for k, other in ties.items():
        o = get(data["shapes"], other, "shape")
        if o["option"] != option or o["kind"] in ("line", "arrow"):
            raise CommandError(f"{k} must be a shape on the same page that isn't a line; {other} is {'a line' if o['option'] == option else 'on another page'}")
    pts = raw.get("pts") or []
    if not isinstance(pts, (list, tuple)) or not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in pts):
        raise CommandError("pts must be a list of [x, y] points")
    now = values(data, option)
    pts = [[_value(v, "a point", now) for v in p] for p in pts]
    plain = not any(isinstance(v, str) for p in pts for v in p)
    if kind in ("line", "arrow"):
        ends = [middle(solved(data["shapes"][ties[k]], now)) if k in ties else None for k in ("from", "to")]
        if len(ties) == 2 and len(pts) < 2:
            pts = [[round(v, 2) for v in e] for e in ends]
        elif len(ties) == 1 and len(pts) == 1:
            tied = [round(v, 2) for v in ends[0] or ends[1]]
            pts = [tied, *pts] if ends[0] else [*pts, tied]
        s.update(ties)
    need = {"box": (2, 2, "its two opposite corners"), "circle": (1, 1, "its middle"), "text": (1, 1, "its top left corner"), "poly": (3, MOST_POINTS, "its corners"),
            "pen": (2, MOST_POINTS, "the points along it")}.get(kind, (2, MOST_POINTS, "its ends, or give from and to"))
    if not need[0] <= len(pts) <= need[1]:
        raise CommandError(f"a {kind} needs pts with {need[2]}; got {len(pts)}")
    if kind == "box" and plain:
        (x0, y0), (x1, y1) = pts
        pts = [[min(x0, x1), min(y0, y1)], [max(x0, x1), max(y0, y1)]]
        if pts[0][0] == pts[1][0] or pts[0][1] == pts[1][1]:
            raise CommandError("a box needs a width and a height")
    if kind == "circle":
        s["r"] = _value(raw.get("r"), "r", now)
        if not isinstance(s["r"], str):
            real(s["r"], "r", over=0)
        if raw.get("sides"):
            s["sides"] = int(real(raw["sides"], "sides", least=3, most=36))
    for k, still in (("turn", 0), ("scale", 1)):
        if raw.get(k) is not None and (v := _value(raw[k], k, now)) != still:
            if kind == "text":
                raise CommandError(f"words can't have {k}")
            s[k] = v
    for k in ("shift", "about"):
        if raw.get(k) is not None:
            if not isinstance(raw[k], (list, tuple)) or len(raw[k]) != 2:
                raise CommandError(f"{k} must be [x, y]")
            s[k] = [_value(v, k, now) for v in raw[k]]
    if s.get("shift") == [0, 0]:
        del s["shift"]
    if ties and any(k in s for k in ("turn", "scale", "shift")):
        raise CommandError("a tied line follows its shapes, so it can't have turn, scale or shift of its own")
    s["pts"], s["option"] = pts, option
    _fits(data, s)
    return s


# ---- commands

def _mine(data: dict, author: str, ids, theirs: bool):
    """The assistant leaves what the person drew alone, unless they asked for a change."""
    ids = [ids] if isinstance(ids, str) else list(ids)
    for k in ids:
        s = get(data["shapes"], k, "shape")
        if author != YOU and s["by"] == YOU and not theirs:
            raise CommandError(f"the person drew {k}. Draw beside it, or give theirs=true if they asked you to change it")
    return ids


def add_option(data, author, title: str = "", note: str = ""):
    """Add a page for another idea. Returns its letter."""
    if len(data["options"]) >= MOST_OPTIONS:
        raise CommandError(f"there is room for {MOST_OPTIONS} options; delete one first")
    key = next(chr(65 + i) for i in range(26) if chr(65 + i) not in data["options"])
    data["options"][key] = {**copy.deepcopy(EMPTY["options"]["A"]), "title": f"Option {key}"}
    edit_option(data, author, key, title or None, note)
    return key


def edit_option(data, author, option: str, title: str | None = None, note: str | None = None, checked: str | None = None, mm: float | None = None):
    """Name a page, and put a line or two under it. checked: how you know that what it shows would really work, or "" if it is only drawn; drawing on the page clears it.
    mm: how many millimetres one unit is, if the sketch is to scale; 0 if it isn't."""
    o = get(data["options"], option, "option")
    for k, v, most in (("title", title, 60), ("note", note, 240), ("checked", checked, 120)):
        if v is not None:
            if not isinstance(v, str) or len(v) > most:
                raise CommandError(f"{k} must be words, {most} letters at most")
            o[k] = " ".join(v.split()) or (f"Option {option}" if k == "title" else "")
    if mm is not None:
        o["mm"] = real(mm, "mm", least=0) or None


def delete_option(data, author, option: str, theirs: bool = False):
    """Delete a page and everything on it."""
    get(data["options"], option, "option")
    _mine(data, author, [k for k, s in data["shapes"].items() if s["option"] == option], theirs)
    del data["options"][option]
    data["shapes"] = {k: s for k, s in data["shapes"].items() if s["option"] != option}
    if not data["options"]:
        data["options"] = copy.deepcopy(EMPTY["options"])


def draw(data, author, option: str, shapes: list):
    """Draw shapes on a page, in order, later ones on top. Returns their ids. Give one an id of your own, such as "motor", to tie arrows to it."""
    get(data["options"], option, "option")
    made = []
    for raw in shapes:
        raw = dict(raw)
        key = raw.pop("id", None)
        key = check_id(key) if key else fresh_id(data["shapes"], "s")
        if key in data["shapes"]:
            raise CommandError(f"there already is a shape {key!r}")
        if len(data["shapes"]) >= MOST_SHAPES:
            raise CommandError(f"the board is full: it holds {MOST_SHAPES} shapes")
        try:
            data["shapes"][key] = {**_clean(data, option, raw), "by": author}
        except CommandError as e:
            raise CommandError(f"shape {len(made) + 1} ({key}): {e}") from None
        made.append(key)
    return made


def edit_shape(data, author, id: str, theirs: bool = False, **fields):
    """Change some fields of a shape, such as its text, color or pts."""
    _mine(data, author, id, theirs)
    old = data["shapes"][id]
    data["shapes"][id] = {**_clean(data, old["option"], {**{k: v for k, v in old.items() if k in FIELDS}, **fields}), "by": old["by"]}
    _follow(data)


def move_shapes(data, author, ids: list, by: list, option: str | None = None, theirs: bool = False):
    """Move shapes by [dx, dy], or to another page."""
    ids = _mine(data, author, ids, theirs)
    dx, dy = (real(v, "by") for v in by)
    if option is not None:
        get(data["options"], option, "option")
    goes = lambda k: option if option and k in ids else data["shapes"][k]["option"]
    now = shown(data)
    for k, s in data["shapes"].items():
        if any(s.get(end) and goes(s[end]) != goes(k) for end in ("from", "to")):
            s["pts"] = [[round(v, 2) for v in p] for p in path(now, now["shapes"][k])]
            s.pop("from", None), s.pop("to", None)
    for k in ids:
        s = data["shapes"][k]
        s["pts"] = [[_plus(x, dx), _plus(y, dy)] for x, y in s["pts"]]
        if "about" in s:
            s["about"] = [_plus(s["about"][0], dx), _plus(s["about"][1], dy)]
        if goes(k) != s["option"]:
            here, there = sliders(data, s["option"]), data["options"][goes(k)].setdefault("sliders", {})
            for name in uses(s, here):
                there.setdefault(name, dict(here[name]))
            if len(there) > MOST_SLIDERS:
                raise CommandError(f"it brings its sliders along, and option {goes(k)} has room for {MOST_SLIDERS}")
        s["option"] = goes(k)
    _follow(data)
    for k in ids:
        try:
            _fits(data, data["shapes"][k])
        except CommandError as e:
            raise CommandError(f"{k}: {e}") from None


def _follow(data):
    """Bring the tied ends of lines to where their shapes are now."""
    now = shown(data)["shapes"]
    for k, s in data["shapes"].items():
        for end, i in (("from", 0), ("to", -1)):
            if s.get(end):
                s["pts"][i] = [round(v, 2) for v in now[k]["pts"][i]]


def delete_shapes(data, author, ids: list, theirs: bool = False):
    """Delete shapes, and the lines tied to them."""
    ids = set(_mine(data, author, ids, theirs))
    tied = {k for k, s in data["shapes"].items() if ids & {s.get("from"), s.get("to")}}
    _mine(data, author, tied - ids, theirs)
    data["shapes"] = {k: s for k, s in data["shapes"].items() if k not in ids | tied}


def add_slider(data, author, option: str, name: str, least: float, most: float, value: float | None = None, unit: str = "", theirs: bool = False):
    """Put a slider under a page, or change the one with that name. Formulas on the page use its name, such as "60+20*cos(fold)"; {fold} in a shape's text shows its value."""
    o = get(data["options"], option, "option")
    have = o.setdefault("sliders", {})
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,19}", name or "") or keyword.iskeyword(name) or name in FUNCS or name == "pi":
        raise CommandError(f"{name!r} can't be a slider's name; use small letters, digits and _, 20 at most, and no word that formulas already have")
    old = have.get(name)
    if old and author != YOU and old["by"] == YOU and not theirs:
        raise CommandError(f"the person made the slider {name}. Give theirs=true if they asked you to change it")
    if not old and len(have) >= MOST_SLIDERS:
        raise CommandError(f"a page has room for {MOST_SLIDERS} sliders")
    if not isinstance(unit, str) or len(unit) > 6:
        raise CommandError("unit must be 6 letters at most")
    least = real(least, "least")
    most = real(most, "most", over=least)
    if value is None:
        value = min(max(old["value"] if old else 0, least), most)
    have[name] = {"least": least, "most": most, "value": real(value, "value", least=least, most=most), "unit": unit.strip(), "by": old["by"] if old else author}
    for k, s in _on(data, option).items():
        if name in uses(s, have):
            try:
                _fits(data, s)
            except CommandError as e:
                raise CommandError(f"{k}: {e}") from None


def set_slider(data, author, option: str, name: str, value: float):
    """Move a slider."""
    s = get(sliders(data, get(data["options"], option, "option") and option), name, "slider")
    s["value"] = round(real(value, "value", least=s["least"], most=s["most"]), 6)


def delete_slider(data, author, option: str, name: str, theirs: bool = False):
    """Delete a slider. What it moved stays as it is now."""
    get(data["options"], option, "option")
    s, now = get(sliders(data, option), name, "slider"), values(data, option)
    if author != YOU and s["by"] == YOU and not theirs:
        raise CommandError(f"the person made the slider {name}. Give theirs=true if they asked you to delete it")
    for shape in _on(data, option).values():
        _without(shape, name, s["value"], now)
    del data["options"][option]["sliders"][name]


def drive(data, author, option: str, name: str, ids: list, does: str = "turn", about: str = "middle", theirs: bool = False):
    """Let a slider move shapes together, which stay as drawn at its value now. does: turn, in degrees counterclockwise; across or up, in units of the page; size, in proportion to its value.
    about: what stays in place when they turn or grow: their middle, left, right, top or bottom."""
    now = values(data, option) if get(data["options"], option, "option") else {}
    value = get(sliders(data, option), name, "slider")["value"]
    if does not in ("turn", "across", "up", "size"):
        raise CommandError("does must be turn, across, up or size")
    here = shown(data)["shapes"]
    all_ = {k: data["shapes"][k] for k in _mine(data, author, ids, theirs)}
    if any(s["option"] != option for s in all_.values()):
        raise CommandError(f"the slider is on option {option}, and moves only what is on that page")
    turns = does in ("turn", "size")
    moved = {k: s for k, s in all_.items() if not (s.get("from") or s.get("to") or turns and s["kind"] == "text")}
    if not moved:
        raise CommandError("words can't turn or grow, and tied lines follow their shapes. Choose another shape")
    if does == "size" and value <= 0:
        raise CommandError(f"{name} has to be above 0 now for size, because the shapes are drawn at that size")
    boxes = [bounds(here[k]) for k in moved]
    x0, y0, x1, y1 = (f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max)))
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    spots = {"middle": (x, y), "left": (x0, y), "right": (x1, y), "top": (x, y1), "bottom": (x, y0)}
    if about not in spots:
        raise CommandError(f"about must be one of {', '.join(spots)}")
    for k, s in moved.items():
        if not uses(s, now) and any(f in s for f in ("turn", "scale", "shift")):
            flat = here[k]
            if s["kind"] == "circle" and s.get("turn"):
                flat = {**{f: v for f, v in flat.items() if f not in ("r", "sides", "turn")}, "kind": "poly", "pts": outline(flat)}
            for f in ("r", "sides", "turn", "about", "shift", "scale"):
                s.pop(f, None)
            s.update({**flat, "text": s["text"], "pts": [[round(v, 2) for v in p] for p in flat["pts"]]})
        if turns:
            if any(f in s for f in ("turn", "scale")):
                raise CommandError(f"{k} already turns or grows with a slider; delete that slider first")
            by = [number(v, now) for v in s.get("shift", (0, 0))]
            s["about"] = [round(spots[about][i] - by[i], 2) for i in (0, 1)]
            s.update({"turn": _plus(name, -value)} if does == "turn" else {"scale": f"{name}/{value:g}"})
        else:
            shift, i = list(s.get("shift", (0, 0))), 0 if does == "across" else 1
            more = _plus(name, -value)
            shift[i] = f"{shift[i]}+{more}" if shift[i] else more
            s["shift"] = shift
        try:
            _fits(data, s)
        except CommandError as e:
            raise CommandError(f"{label(data, k)}: {e}") from None


def choose(data, author, option: str, why: str = ""):
    """Settle on an option, and keep why. Only the person can."""
    o = get(data["options"], option, "option")
    if author != YOU:
        raise CommandError("only the person chooses, by pressing Build this")
    if not any(s["option"] == option for s in data["shapes"].values()):
        raise CommandError(f"{o['title']} is still empty")
    set_at = values(data, option)
    data["choices"].append({"option": option, "title": o["title"], **({"sliders": set_at} if set_at else {}), "why": " ".join(why.split())[:300], "time": round(time.time()),
                            "instead_of": [p["title"] for k, p in data["options"].items() if k != option and any(s["option"] == k for s in data["shapes"].values())]})


DOES = {f.__name__: f for f in (add_option, edit_option, delete_option, draw, edit_shape, move_shapes, delete_shapes, add_slider, set_slider, delete_slider, drive, choose)}


def commands() -> str:
    """What the assistant can do here, in words."""
    rows = []
    for name, fn in DOES.items():
        if fn is not choose:
            args = [re.sub(r"'(\w[^']*)'", r"\1", str(p)) for p in list(inspect.signature(fn).parameters.values())[2:]]
            rows.append(f"{name}({', '.join(args)}): {' '.join(inspect.cleandoc(fn.__doc__).split())}")
    return "\n".join(rows)


# ---- the file

class Pad:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.path = self.root / ".atlas" / FILE
        self.past = self.root / ".atlas" / "sketch-undo"
        self.data, self.mtime = copy.deepcopy(EMPTY), 0
        self.reload()

    def reload(self) -> bool:
        m = view.stamp(self.root, FILE)
        if m == self.mtime:
            return False
        self.data, self.mtime = {**copy.deepcopy(EMPTY), **view._read(self.root, FILE, {})}, m
        return True

    def _lock(self):
        return locked(self.root / ".atlas" / "sketch.lock")

    def _write(self):
        view._write(self.root, FILE, self.data)
        self.mtime = view.stamp(self.root, FILE)

    def apply(self, cmds: list[dict], author: str = YOU) -> list:
        """Run commands in order. If any fails, nothing changes."""
        with self._lock():
            self.reload()
            before, data, out = self.data, copy.deepcopy(self.data), []
            for i, c in enumerate(cmds):
                c = dict(c)
                name = c.pop("do", None)
                if name not in DOES:
                    raise CommandError(f"command {i + 1}: there is no {name!r}; use {', '.join(k for k in DOES if k != 'choose')}")
                try:
                    out.append(DOES[name](data, author, **c))
                except CommandError as e:
                    raise CommandError(f"command {i + 1} ({name}): {e}") from None
                except (TypeError, KeyError, ValueError, AttributeError) as e:
                    raise CommandError(f"command {i + 1} ({name}) can't use these arguments: {e}") from None
            if data == before:
                return out
            for k, o in data["options"].items():
                was = before["options"].get(k)
                if was and o["checked"] and o["checked"] == was["checked"] and _drawing(data, k) != _drawing(before, k):
                    o["checked"] = ""
            self.past.mkdir(parents=True, exist_ok=True)
            data["rev"], data["by"] = before["rev"] + 1, author
            (self.past / f"{data['rev']:06d}.json").write_text(json.dumps(before, ensure_ascii=False), encoding="utf-8")
            for f in self.past.glob("*.redo"):
                f.unlink()
            for old in sorted(self.past.glob("*.json"))[:-UNDO_KEEP]:
                old.unlink()
            self.data = data
            self._write()
        return out

    def undo(self, redo=False) -> bool:
        """Take back the last change to the board, whoever made it, or bring it back again."""
        have, other = ("*.redo", ".json") if redo else ("*.json", ".redo")
        with self._lock():
            self.reload()
            steps = sorted(self.past.glob(have))
            if not steps:
                return False
            step = steps[0 if redo else -1]
            now, self.data = self.data, json.loads(step.read_text(encoding="utf-8"))
            step.with_suffix(other).write_text(json.dumps(now, ensure_ascii=False), encoding="utf-8")
            step.unlink()
            self.data["rev"], self.data["by"] = now["rev"], YOU
            self._write()
        return True

    def drawn(self) -> list[str]:
        """The options with something on them."""
        return [k for k in self.data["options"] if _on(self.data, k)]


def _on(data: dict, option: str) -> dict:
    return {k: s for k, s in data["shapes"].items() if s["option"] == option}


def _drawing(data: dict, option: str):
    """What a check was about: the shapes and how far the sliders go, not where they stand."""
    return _on(data, option), {k: (v["least"], v["most"]) for k, v in sliders(data, option).items()}


def facts(data: dict) -> dict:
    """The board for the assistant. Freehand lines are given by the room they take, because it sees them in the picture."""
    now = shown(data)["shapes"]

    def short(k, s):
        out = {k: v for k, v in s.items() if k not in ("option", "by") and v not in ("", None) and (k, v) not in (("color", "ink"), ("high", 4))}
        if s["kind"] == "pen":
            del out["pts"]
            out["inside"] = [round(v, 1) for v in bounds(now[k])]
        elif s.get("from") or s.get("to"):
            out["pts"] = [[round(v, 2) for v in p] for p in now[k]["pts"]]
        return {**out, "by": "the person" if s["by"] == YOU else "you"}
    return {"page": [WIDE, TALL], "options": {k: {**{a: b for a, b in o.items() if b}, "shapes": {i: short(i, s) for i, s in _on(data, k).items()}} for k, o in data["options"].items()},
            **({"chosen": data["choices"][-3:]} if data["choices"] else {})}
