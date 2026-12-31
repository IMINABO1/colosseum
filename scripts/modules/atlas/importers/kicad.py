"""KiCad 6 and later: symbols from libraries and schematics, and footprints. Both are nested lists in plain text."""
from __future__ import annotations

import math
import os
import re
from functools import lru_cache
from pathlib import Path

from ..doc import CommandError

APP = "KiCad"
TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([()])|([^\s()"]+)')
TYPES = {"input": "input", "output": "output", "bidirectional": "bidirectional", "tri_state": "bidirectional", "passive": "passive", "free": "passive", "unspecified": "passive",
         "power_in": "power_in", "power_out": "power_out", "open_collector": "open_collector", "open_emitter": "passive", "no_connect": "no_connect"}
# KiCad turns a pin toward its symbol. Pins above and below go on the right, first and last, where long names have room.
SIDES = {0: ("left", 0), 180: ("right", 0), 270: ("right", -1), 90: ("right", 1)}
GROUND = re.compile(r"[A-Z]{0,2}GND[A-Z0-9_]*|VSS[A-Z0-9_]*|0V", re.I)
CLOSE = .02
SIGNS = {"slash": "/", "backslash": "\\", "space": "_", "colon": ":", "lt": "<", "gt": ">", "dblquote": '"', "brace": "{", "return": "_", "tab": "_"}


def tree(text: str) -> list:
    root, stack = [], []
    here = root
    for quoted, bracket, word in TOKEN.findall(text):
        if bracket == "(":
            new = []
            here.append(new)
            stack.append(here)
            here = new
        elif bracket == ")":
            if not stack:
                raise CommandError("the file is damaged: it closes a bracket it never opened")
            here = stack.pop()
        else:
            here.append(word or re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m[1], m[1]), quoted))
    if stack or not root or not isinstance(root[0], list):
        raise CommandError("the file is damaged or cut short")
    return root[0]


def kids(node, name):
    return [x for x in node if isinstance(x, list) and x and x[0] == name]


def kid(node, name):
    return next(iter(kids(node, name)), None)


def nums(node, name, default=()):
    k = kid(node, name)
    return [float(x) for x in k[1:] if isinstance(x, str) and re.fullmatch(r"[-+]?\d*\.?\d+(e[-+]?\d+)?", x)] if k else list(default)


def _open(path: Path) -> list:
    try:
        # KiCad 9 can forget the bracket before a teardrop's filter_ratio.
        return tree(path.read_text(encoding="utf-8").replace(")filter_ratio", ")(filter_ratio"))
    except (OSError, UnicodeDecodeError) as e:
        raise CommandError(f"{path.name} can't be read: {e}") from None


def _symbols(path: Path) -> dict[str, list]:
    files = sorted(path.glob("*.kicad_sym")) if path.is_dir() else [path]
    return _read(tuple((str(f), f.stat().st_mtime_ns) for f in files))


@lru_cache(maxsize=4)
def _read(files) -> dict[str, list]:
    out = {}
    for name, _ in files:
        root = _open(Path(name))
        holder = root if root[0] == "kicad_symbol_lib" else kid(root, "lib_symbols")
        if holder is None:
            raise CommandError(f"{Path(name).name} isn't a KiCad symbol library or schematic")
        out |= {s[1]: s for s in kids(holder, "symbol")}
    return out


def _family(path: Path, symbol: list) -> list[list]:
    """The symbol, then the one it is based on, and so on. KiCad 10 keeps each in its own file, side by side."""
    line, seen = [symbol], {symbol[1]}
    while base := kid(line[-1], "extends"):
        name = base[1]
        beside = path.parent / f"{name}.kicad_sym"
        parent = _symbols(path).get(name) or (_symbols(beside).get(name) if path.is_file() and beside.exists() else None)
        if parent is None:
            raise CommandError(f"{line[-1][1]} is based on {name}, which isn't in {path.name} or beside it")
        if name in seen:
            raise CommandError(f"{symbol[1]} is based on itself")
        seen.add(name)
        line.append(parent)
    return line


def _about(family) -> dict[str, str]:
    return {p[1]: p[2] for s in reversed(family) for p in kids(s, "property") if len(p) > 2 and isinstance(p[2], str)}


def look(path: Path) -> dict[str, str]:
    out = {}
    for name, s in _symbols(path).items():
        if kid(s, "power"):
            continue
        about = _about([s])
        out[name] = " - ".join(x for x in (about.get("Description") or about.get("ki_description", ""), about.get("Footprint", "")) if x)
    return out


def part(path: Path, name: str) -> tuple[dict, list[str]]:
    return described(name, _family(path, _symbols(path)[name]))


def description(family: list[list]) -> str:
    about = _about(family)
    return about.get("Description", "") or about.get("ki_description", "")


def described(name: str, family: list[list]) -> tuple[dict, list[str]]:
    about, body = _about(family), family[-1]
    pins = {}
    units = set()
    for unit in kids(body, "symbol"):
        m = re.search(r"_(\d+)_(\d+)$", unit[1])
        if not m or int(m[2]) > 1:  # style 2 is the same gates drawn another way
            continue
        units.add(int(m[1]))
        for p in kids(unit, "pin"):
            x, y, turn = (*nums(p, "at"), 0, 0, 0)[:3]
            text, (side, rank) = _pin_name(kid(p, "name")[1]), SIDES.get(int(turn) % 360, ("left", 0))
            kind = TYPES.get(p[1], "passive")
            if kind in ("power_in", "passive") and GROUND.fullmatch(text):
                kind = "ground"
            for num in _numbers(kid(p, "number")[1]):
                pins.setdefault(num, ((rank, int(m[1]), x if rank else -y), {"name": text, "num": num, "type": kind, "side": side}))
    if not pins:
        raise CommandError(f"{name} has no pins, so it isn't a part that can be wired")
    ref = re.sub(r"[^A-Za-z_]", "", about.get("Reference", "")) or "U"
    sheet = about.get("Datasheet", "")
    notes = [f"KiCad draws it in {len(units - {0})} pieces; Colosseum draws it as one."] if len(units - {0}) > 1 else []
    return {"title": about.get("Value") or name.rpartition(":")[2], "ref": ref, "pins": [p for _, p in sorted(pins.values(), key=lambda x: x[0])],
            "footprint": about.get("Footprint", ""), "datasheet": sheet if sheet.startswith("http") else ""}, notes


def _pin_name(text: str) -> str:
    text = re.sub(r"\{(\w+)\}", lambda m: SIGNS.get(m[1], m[0]), text)
    text = re.sub(r"~\{([^}]*)\}", r"~\1", text)
    return "" if text == "~" else re.sub(r"[_^]\{([^}]*)\}", r"\1", text)


def _numbers(text: str) -> list[str]:
    """KiCad 10 can put several numbers on one pin: [1,3-5]."""
    if not re.fullmatch(r"\[[^\]]+\]", text):
        return [text]
    out = []
    for bit in text[1:-1].split(","):
        m = re.fullmatch(r"\s*([A-Za-z]*)(\d+)-\1(\d+)\s*", bit)
        out += [f"{m[1]}{k}" for k in range(int(m[2]), int(m[3]) + 1)] if m else [bit.strip()]
    return out


def _libraries() -> list[Path]:
    named = [Path(v) for k, v in os.environ.items() if re.fullmatch(r"KICAD\d*_FOOTPRINT_DIR|KISYSMOD", k)]
    installed = sorted(Path(os.environ.get("PROGRAMFILES", "C:/Program Files")).glob("KiCad/*/share/kicad/footprints"), reverse=True)
    return [*named, *installed, Path("/usr/share/kicad/footprints"), Path("/Applications/KiCad/KiCad.app/Contents/SharedSupport/footprints")]


def find_footprint(path: Path, name: str, pins: set[str]) -> Path | None:
    """The footprint a symbol names, looked for beside the symbol's file and then where KiCad is installed."""
    lib, _, own = name.rpartition(":")
    folder = path.parent.parent if path.parent.suffix == ".kicad_symdir" else path.parent
    if own:
        near = [folder, folder.parent, folder / "footprints", folder.parent / "footprints"]
        spots = [folder / f"{own}.kicad_mod", *(root / f"{lib}.pretty" / f"{own}.kicad_mod" for root in [*near, *_libraries()] if lib)]
        if hit := next((s for s in spots if s.is_file()), None):
            return hit
    alone = [*folder.glob("*.kicad_mod"), *folder.glob("*.pretty/*.kicad_mod")]
    if len(alone) == 1:
        try:
            if pins <= {p[0] for p in footprint(alone[0])[0]["pads"]}:
                return alone[0]
        except CommandError:
            pass
    return None


class Lost(str):
    """A note about something of the original that the design doesn't have. kind: a word for what it is."""

    def __new__(cls, kind: str, text: str):
        out = super().__new__(cls, text)
        out.kind = kind
        return out


def footprint(path: Path) -> tuple[dict, list[str]]:
    root = _open(path)
    if root[0] not in ("footprint", "module"):
        raise CommandError(f"{path.name} isn't a KiCad footprint")
    lib = path.parent.stem + ":" if path.parent.suffix == ".pretty" else "KiCad:"
    return footprint_in(root, lib + path.stem)


def footprint_in(root: list, name: str, rot: float = 0) -> tuple[dict, list[str]]:
    """rot: how far the footprint is turned on its board, because a board file adds that to every pad's own angle."""
    pads, notes = [], []
    on_top = {p[1] for p in kids(root, "pad") if {"F.Cu", "*.Cu"} & set(kid(p, "layers") or [])}
    for p in kids(root, "pad"):
        num, kind, shape = p[1:4]
        layers = kid(p, "layers") or []
        copper = {x for x in layers[1:] if x.endswith(".Cu")}
        if not copper and kind != "np_thru_hole":
            continue  # an opening in the solder paste or mask
        what = f"pad {num}" if num else "a pad"
        x, y, turn = (*nums(p, "at"), 0, 0)[:3]
        turn -= rot
        w, h = nums(p, "size")
        if kind != "np_thru_hole" and not {"F.Cu", "*.Cu"} & copper:
            if num in on_top:
                continue  # the far side of a heat pad, joined to the near side by its own holes
            raise CommandError(f"{what} is on the underside of the board, which Colosseum footprints can't do")
        drill = kid(p, "drill")
        holes = nums(p, "drill")
        if drill and "oval" in drill and len(holes) > 1 and holes[0] != holes[1]:
            raise CommandError(f"{what} has a slot, and Colosseum can only drill round holes")
        if drill and any(nums(drill, "offset")):
            raise CommandError(f"{what} has its hole off centre, which Colosseum footprints can't do")
        if kind == "np_thru_hole" and not holes:
            continue
        if kind == "np_thru_hole":
            pads.append(["", round(x, 4), round(-y, 4), holes[0], holes[0], "hole", holes[0]])
            continue
        if shape == "custom" and (primitives := kid(p, "primitives")):
            w, h, dx, dy = _reach(primitives, w, h)
            if dx or dy:
                raise CommandError(f"{what} has an uneven shape of its own, which Colosseum footprints can't do")
            notes.append(f"Pad {num} has a shape of its own; Colosseum uses the rectangle around it.")
        if turn % 90 and not (shape == "circle" or shape == "oval" and w == h):
            raise CommandError(f"{what} is turned {turn:g} degrees, and Colosseum can only turn pads by 90")
        if round(turn) % 180 == 90:
            w, h = h, w
        pads.append([num, round(x, 4), round(-y, 4), w, h, "round" if shape in ("circle", "oval") else "rect", holes[0] if holes else 0.0])
        if shape == "roundrect" and (part := nums(p, "roundrect_rratio")):
            pads[-1].append(round(part[0] * min(w, h), 4))
    if not pads:
        raise CommandError(f"{name.rpartition(':')[2]} has no pads")
    silk = _lines(root, "F.SilkS")
    court = _bounds([q for line in _lines(root, "F.CrtYd") for q in line]) or _bounds([(p[1] + a * p[3] / 2, p[2] + b * p[4] / 2) for p in pads for a in (-1, 1) for b in (-1, 1)], .25)
    body = _bounds([q for line in _lines(root, "F.Fab") for q in line]) or court
    edges = max(loops_of(_lines(root, "F.CrtYd"))[0], key=len, default=[])
    return {**({"court_shape": edges} if len(edges) > 4 else {}), "name": name, "pads": pads, "court": court, "silk": silk, "body": body}, notes


def arc_points(a, m, b, step=15.0) -> list[tuple[float, float]]:
    """Points along the arc through three points, at most `step` degrees apart."""
    (ax, ay), (mx, my), (bx, by) = a, m, b
    k = 2 * (ax * (my - by) + mx * (by - ay) + bx * (ay - my))
    if abs(k) < 1e-9:
        return [tuple(a), tuple(b)]
    A, M, B = ax * ax + ay * ay, mx * mx + my * my, bx * bx + by * by
    x, y = (A * (my - by) + M * (by - ay) + B * (ay - my)) / k, (A * (bx - mx) + M * (ax - bx) + B * (mx - ax)) / k
    r, t0 = math.hypot(ax - x, ay - y), math.atan2(ay - y, ax - x)
    turn = lambda px, py: (math.atan2(py - y, px - x) - t0) % math.tau
    sweep = turn(bx, by)
    if turn(mx, my) > sweep:
        sweep -= math.tau
    n = max(2, math.ceil(abs(math.degrees(sweep)) / step))
    return [tuple(a), *((x + r * math.cos(t0 + sweep * i / n), y + r * math.sin(t0 + sweep * i / n)) for i in range(1, n)), tuple(b)]


def loops_of(lines) -> tuple[list, int]:
    """Closed shapes made of lines that meet end to end, and how many lines are left over."""
    left, out, lost = [list(x) for x in lines], [], 0
    while left:
        path = left.pop()
        while math.dist(path[0], path[-1]) > CLOSE:
            for k, other in enumerate(left):
                if math.dist(path[-1], other[-1]) <= CLOSE:
                    other = other[::-1]
                if math.dist(path[-1], other[0]) <= CLOSE:
                    path += other[1:]
                    del left[k]
                    break
            else:
                lost += 1
                path = []
                break
        if len(path) > 3:
            out.append(path[:-1])
    return out, lost


def _bounds(pts, more=0.0):
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [round(v, 4) for v in (min(xs) - more, min(ys) - more, max(xs) + more, max(ys) + more)]


def _reach(primitives, w, h):
    pts = [(s * w / 2, t * h / 2) for s in (-1, 1) for t in (-1, 1)]
    for shape in primitives[1:]:
        if not isinstance(shape, list):
            continue
        half = (nums(shape, "width") or [0])[0] / 2
        if shape[0] == "gr_circle":
            (cx, cy), end = nums(shape, "center"), nums(shape, "end")
            r = math.dist((cx, cy), end) + half
            pts += [(cx - r, cy - r), (cx + r, cy + r)]
            continue
        ends = [nums(shape, k) for k in ("start", "mid", "end") if kid(shape, k)] + [[float(v) for v in xy[1:3]] for xy in kids(kid(shape, "pts") or [], "xy")]
        pts += [(x + s * half, y + s * half) for x, y in ends for s in (-1, 1)]
    x0, y0, x1, y1 = _bounds(pts)
    return x1 - x0, y1 - y0, round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3)


def _lines(root, layer) -> list[list]:
    """What is drawn on a layer, as lists of points with y up."""
    out = []
    for kind in ("fp_line", "fp_rect", "fp_circle", "fp_arc", "fp_poly"):
        for s in kids(root, kind):
            if (kid(s, "layer") or ["", ""])[1] != layer:
                continue
            at = {k: nums(s, k) for k in ("start", "mid", "end", "center")}
            if kind == "fp_line":
                pts = [at["start"], at["end"]]
            elif kind == "fp_rect":
                (a, b), (c, d) = at["start"], at["end"]
                pts = [(a, b), (c, b), (c, d), (a, d), (a, b)]
            elif kind == "fp_circle":
                (x, y), r = at["center"], math.dist(at["center"], at["end"])
                pts = [(x + r * math.cos(k * math.pi / 12), y + r * math.sin(k * math.pi / 12)) for k in range(25)]
            elif kind == "fp_arc":
                pts = arc_points(at["start"], at["mid"], at["end"]) if at["mid"] else [at["start"], at["end"]]
            else:
                pts = [[float(v) for v in xy[1:3]] for xy in kids(kid(s, "pts") or [], "xy")]
                pts += pts[:1]
            out.append([(round(x, 4), round(-y, 4)) for x, y in pts])
    return out
