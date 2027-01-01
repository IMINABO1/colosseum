"""The inspection plan of a part: every size and tolerance on its drawing with a number, its limits and a tool that can tell, and what measured pieces say about them."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .doc import CommandError, get
from .draw import sheet
from .draw.sheet import say
from .mech import gdt, stack
from .mech.stack import DEGREES

SURE = 4                # a tool may be wrong by a quarter of what the size may be off by
PIECES = 3              # columns in an empty list
NUDGE = .05             # mm a size is changed by to see what it moves on the drawing
SHARE = .1              # of what moves a gap, from which a size matters to it
RADII = ((3, .2), (6, .5), (math.inf, 1.0))     # external radii in ISO 2768-1:1989, the same for f and m
YES, NO = {"ok", "yes", "y", "pass", "passes", "go", "good", "1", "true"}, {"no", "n", "fail", "fails", "bad", "nogo", "no go", "no-go", "0", "false"}


def _num(v: float) -> str:
    return f"{v + 0.0:.3f}".rstrip("0").rstrip(".") if abs(v) >= .001 or not v else f"{v:.1g}"


def _long(base: float, per: float):
    """How wrong a tool may be at a length: a fixed part and one that grows, both in mm and per metre."""
    return lambda v: base + per * v / 1000


# What each kind of size can be measured with, the simplest first: name, what it may be wrong by, the smallest and the largest size it reaches. Usual figures for tools in good order, not a promise for yours.
CALIPER, MICROMETER, CMM = ("caliper", _long(.02, .05), 0, 300), ("micrometer", _long(.004, .02), 0, 300), ("coordinate measuring machine", _long(.003, .004), 0, math.inf)
TOOLS = {
    "length": (CALIPER, ("tape measure", lambda v: .5 + v / 5000, 300, math.inf), MICROMETER, CMM),
    "place": (("caliper, from the edge of the hole and adding its radius", _long(.04, .05), 0, 300), ("tape measure", lambda v: .5 + v / 5000, 300, math.inf), ("height gauge on a surface plate, over a pin in the hole", _long(.02, .05), 0, 600), CMM),
    "hole": (("caliper, inner jaws", _long(.03, .05), 3, 300), ("pin gauges", lambda v: .005, .2, 20), ("bore gauge", lambda v: .008, 6, 300), CMM),
    "depth": (("caliper, depth rod", _long(.03, .05), 0, 300), ("depth micrometer", _long(.006, .02), 0, 300), CMM),
    "corner": (("radius gauge", lambda v: max(.05, .01 * v), .4, 50), ("optical comparator", lambda v: .01, 0, 200), CMM),
    "angle": (("bevel protractor", lambda v: .1, 0, 360), ("coordinate measuring machine", lambda v: .02, 0, 360))}
INDICATOR = "dial indicator", .005
SHAPES = {  # kind: the tool, what it may be wrong by, and how to go about it
    "flatness": (*INDICATOR, "Level the face on three jacks on a surface plate and sweep it. The result is the highest reading minus the lowest."),
    "straightness": (*INDICATOR, "Turn it in V-blocks and read both sides at several places along it. The result is twice the farthest its middle line strays."),
    "roundness": (*INDICATOR, "Turn it in a V-block or on a rotary table, one section at a time. The result is half the largest movement of the needle."),
    "cylindricity": ("coordinate measuring machine", .004, "Touch it at three sections or more. The result is the gap between two cylinders on one axis that hold all points."),
    "perpendicularity": (*INDICATOR, "Clamp {first} to an angle plate and sweep along what is measured. The result is the highest reading minus the lowest."),
    "parallelism": (*INDICATOR, "Rest {first} on a surface plate and sweep. The result is the highest reading minus the lowest."),
    "angularity": (*INDICATOR, "Rest {first} on a sine bar set to the angle, and sweep. The result is the highest reading minus the lowest."),
    "position": ("height gauge on a surface plate, over a pin in the hole", .03, "Measure how far the middle is off its boxed place, from {all}. The result is twice the distance it is off: 2 × √(x² + y²)."),
    "profile": ("coordinate measuring machine", .004, "Compare points all over it with the STEP file, set up on {all}. The result is twice the farthest it is off."),
    "line_profile": ("optical comparator", .01, "Compare each section with the drawn line, set up on {all}. The result is twice the farthest it is off."),
    "runout": (*INDICATOR, "Turn it round {all} and read one section at a time. The result is the largest movement of the needle."),
    "total_runout": (*INDICATOR, "Turn it round {all} while the indicator moves along it. The result is its whole movement.")}


@dataclass
class Row:
    """One thing to check. low and high are None where a gauge only says yes or no."""
    no: str
    what: str
    says: str
    nominal: float | None
    low: float | None
    high: float | None
    unit: str = "mm"
    kind: str = "length"
    places: list[str] = field(default_factory=lambda: [""])        # where each of them is; a row of a result for each
    sheet: int = 0          # 0 if it isn't written on the drawing
    tool: str = ""
    error: float = 0.0
    how: str = ""
    why: str = ""           # set if a gap or a tolerance of its own hangs on it, and it is checked on every piece
    sure: bool = True
    at: list = field(default_factory=list, repr=False)      # the holes or pins it is of
    size_of: str = ""       # of a position that may be off by more at some sizes: "most" or "least"
    read: object = field(default=None, repr=False)          # what it is on another solid

    @property
    def often(self) -> str:
        return "every piece" if self.why else "first piece"

    @property
    def limits(self) -> str:
        if self.low is None and self.high is None:
            return "gauge"
        return f"at most {_num(self.high)}" if self.low is None else f"{_num(self.low)} to {_num(self.high)}"

    def keys(self) -> list[str]:
        return [self.no] if len(self.places) == 1 else [f"{self.no} ({i})" for i in range(1, len(self.places) + 1)]


@dataclass
class Plan:
    part: str
    rows: list[Row]
    lacks: list[str]
    pages: list = field(repr=False)
    paper: str = "A4"
    projection: str = "first"

    @property
    def mark(self) -> str:
        """Changes when anything that is checked changes, and with nothing else."""
        return "P" + hashlib.sha256(json.dumps([_facts(r) for r in self.rows]).encode()).hexdigest()[:10]

    def row(self, key: str) -> tuple[Row, int] | None:
        return next(((r, i) for r in self.rows for i, k in enumerate(r.keys()) if k == key), None)


def _facts(r: Row) -> list:
    r3 = lambda v: None if v is None else round(v, 4)
    return [r.no, r.what, r3(r.nominal), r3(r.low), r3(r.high), r.places, r.size_of]


# ---- what is on the drawing

def plan(design, part: str, paper: str = "A4", projection: str = "first") -> Plan:
    spec, built = gdt.built_of(design, part)
    pages = sheet.sheets(design, part, paper, projection)
    usual, bb = _usual(design, part, spec), built.solid.bounding_box()
    box = tuple(bb.min), tuple(bb.max)
    rows, spots = [], []
    for n, page in enumerate(pages, 1):
        for q in page.said:
            if q.kind == "shape" and any(r.read is q.what[0] for r in rows):
                continue
            no = str(len(spots) + 1)
            made = _rows(q, usual, box)
            for r, letter in zip(made, "abcdefgh"):
                r.no, r.sheet = no + (letter if len(made) > 1 else ""), n if q.box else 0
            rows += made
            spots.append((page, q.box, no))
    lacks = [x for p in pages for x in p.lacks]
    _own(design, part, spec, built, rows, lacks)
    for r in rows:
        if r.kind in TOOLS:
            _choose(r)
    if odd := sum(f.geom_type.name not in ("PLANE", "CYLINDER", "CONE") for f in built.solid.faces()):
        lacks.append(f"{odd} curved face{'s have' if odd > 1 else ' has'} no size on the drawing. Compare {'them' if odd > 1 else 'it'} with the STEP file if the shape matters.")
    lacks += [f"The teeth of {f['id']} aren't checked. Measure them over pins, or let it run against its partner." for f in spec.get("features", []) if f["type"] == "gear" and not f.get("off")]
    for page, box, no in spots:
        if box and not _balloon(page, box, no):
            lacks.append(f"Number {no} found no room on the drawing. The list says what it is.")
    return Plan(part, rows, lacks, [p.d for p in pages], paper, projection)


def _usual(design, part, spec):
    """What a size may be off by where nothing is said of it."""
    said = stack.tolerances(design.data).get(part)
    name, fn = stack.grade(spec.get("process", "3D print"))

    def of(v: float, kind: str = "length") -> tuple[float, float]:
        if kind == "angle":
            return DEGREES, DEGREES
        if said:
            return tuple(said)
        t = next(t for most, t in RADII if v <= most) if kind == "corner" and name.startswith("ISO") else fn(abs(v))
        return t, t
    return of


SIDES = ("left", "right"), ("front", "back"), ("bottom", "top")


def _where(hs, lo) -> list[str]:
    """How to find each of some holes or pins: how far its middle is from two sides of the part, and its height too where that is needed to tell them apart."""
    def said(h, every):
        gone = None if every else next((i for i, x in enumerate(tuple(h.out)) if abs(x) > 1 - 1e-6), None)
        return ", ".join(f"{say(x - lo[i])} from the {SIDES[i][0]}" for i, x in enumerate(tuple(h.at)) if i != gone)
    if len(hs) < 2:
        return [""]
    short = [said(h, False) for h in hs]
    return [x if short.count(x) == 1 else said(h, True) for x, h in zip(short, hs)]


def _rows(q, usual, box) -> list[Row]:
    def row(what, v, kind="length", places=("",), at=(), read=None, unit="mm", sign="") -> Row:
        plus, minus = usual(v, kind)
        return Row("", what, f"{sign}{say(v)}{'°' if unit == '°' else ''}", v, v - minus, v + plus, unit, kind, list(places), at=list(at), read=read)
    lo, hi = box
    if q.kind == "overall":
        ax, round_, size = q.what
        return [row("diameter over all" if round_ else f"{('length', 'depth', 'height')[ax]} over all", size, sign="Ø" if round_ else "", read=("overall", ax))]
    if q.kind == "place":
        ax, a, b, some = q.what
        hs = [h for _, h in some]
        kinds = {k for k, _ in some}
        thing = " or ".join(sorted(kinds)) if some else "face"
        near = next((SIDES[ax][i] for i, x in enumerate((lo[ax], hi[ax])) if abs(x - a) < 1e-3), "")
        return [row(f"{thing}, from the {near}" if near else f"{thing}, from its datum at {'XYZ'[ax]} {say(a)}", abs(b - a), "place" if hs else "length", _where(hs, lo), hs, ("place", ax, a, b))]
    if q.kind == "corner":
        words, many = q.what
        v = float(words[1:])
        return [row("rounded corners" if words[0] == "R" else "round shape", v, "corner" if words[0] == "R" else "length", [f"corner {i}" for i in range(1, many + 1)] if many > 1 else [""], sign=words[0], read=("corner", v) if words[0] == "R" else None)]
    if q.kind == "shape":
        c = q.what[0]
        k, on = gdt.KINDS[c.kind], c.target.rounds
        tool, error, how = SHAPES[c.kind]
        if on and c.kind in ("perpendicularity", "parallelism", "angularity"):
            how = how.replace("sweep along what is measured", "sweep along a pin that fits the hole, or the pin itself").replace("and sweep.", "and read a pin that fits the hole at both ends of its depth.")
        named = [f"datum {x}" for x in c.datums]
        how = how.format(first=named[0] if named else "it", all=", then ".join(named) if named else "itself")
        r = Row("", f"{k.title.lower()} ({c.id})", c.words, None, None, c.mm, "mm", c.kind, _where(on, lo), at=list(on), size_of=c.at_size, why="geometric tolerance", read=c)
        r.tool, r.error, r.how = tool, error, how
        if c.mm / 2 < SURE * error and tool != CMM[0]:
            r.tool, r.error, r.how = CMM[0], .004, f"Too close for a {tool.partition(' on ')[0]}. Touch it at many points" + (f", set up on {', then '.join(named)}" if named else "") + ", and let the machine work out the result."
            r.sure = c.mm / 2 >= SURE * r.error
        return [r]
    hs, h = q.what[0], q.what[0][0]
    places = _where(hs, lo)
    some = lambda what, v, kind, name, **k: row(what, v, kind, places, hs, ("round", name), **k)
    if q.kind == "pin":
        return [some("diameter of the pin", h.d, "length", "d", sign="Ø")]
    thread, out = q.what[1], []
    if thread:
        out.append(Row("", f"thread {thread}", thread, None, None, None, "", "thread", places, tool=f"{thread} thread gauge", how="The go end screws in by hand all the way; the no-go end stops within two turns.", at=hs))
    else:
        out.append(some("diameter of the hole", h.d, "hole", "d", sign="Ø"))
    if not h.through:
        out.append(some("depth of the hole", h.depth, "depth", "depth"))
    if h.bore:
        out += [some("diameter of the counterbore", h.bore[0], "hole", "bore0", sign="Ø"), some("depth of the counterbore", h.bore[1], "depth", "bore1")]
    if h.sink:
        out += [some("diameter of the countersink", h.sink[0], "hole", "sink0", sign="Ø"), some("angle of the countersink", h.sink[1], "angle", "sink1", unit="°")]
    return out


def _choose(r: Row):
    """The simplest tool that can tell whether the size is right, or the best there is."""
    if r.nominal is None:
        return
    half = (r.high - r.low) / 2
    size = abs(r.nominal)
    fit = [(name, err(size)) for name, err, least, most in TOOLS[r.kind] if least <= size <= most]
    r.tool, r.error = next(((n, e) for n, e in fit if half >= SURE * e - 1e-9), min(fit, key=lambda t: t[1]))
    r.sure = half >= SURE * r.error - 1e-9


# ---- sizes with a tolerance of their own, and those a gap hangs on

def _own(design, part, spec, built, rows, lacks):
    """Give the numbers on the drawing the tolerances that were said for the sizes behind them. What the drawing doesn't give as a number of its own gets a row at the end."""
    want: dict[tuple, list] = {}
    features = {f["id"]: f for f in spec.get("features", []) if not f.get("off")}
    for fid, path, raw, value, angle in stack.given(design, part):
        if gdt.freedom(design.data, design.params, part, fid, path) is None and (value or ".".join([part, fid, *path]) in stack.tolerances(design.data)):
            want[fid, path] = [value, *stack._tolerance(design, part, fid, path, raw, value, angle), angle, ["its own tolerance"]]
    for id, a, share in _in_fits(design, part, lacks):
        fid, _, rest = a.partition(".")
        path = tuple(rest.split("."))
        if fid not in features or not rest:
            rows.append(_extra(rows, a, share.size, share.plus, share.minus, share.unit == "°", f"the gap {id}"))
        elif gdt.freedom(design.data, design.params, part, fid, path) is not None:
            for r in rows:
                if r.kind == "position" and r.read.target.rounds and gdt.asked(spec)["tolerances"][r.read.id]["of"] in (fid, f"{fid}.{int(path[1]) + 1 if len(path) > 2 else 1}"):
                    r.why += f", the gap {id}"
        else:
            want.setdefault((fid, path), [share.size, share.plus, share.minus, share.unit == "°", []])[4].append(f"the gap {id}")
    for (fid, path), (value, plus, minus, angle, why) in want.items():
        hit = [r for r in rows if r.nominal is not None and abs(r.nominal - abs(value)) < 6e-3 and (r.unit == "°") == angle and isinstance(r.read, tuple)]
        moved = _nudged(design, spec, features[fid], path, value, angle) if hit else None
        hit = [r for r in hit if moved and abs(abs((_read(r, moved[0]) or 0) - (_read(r, built.solid) or 0)) - moved[1]) < .02 * moved[1]]
        for r in hit:
            low, high = (value - minus, value + plus) if value > 0 else (-value - plus, -value + minus)      # a face drawn below or left of where the design starts
            if "its own tolerance" in why or "its own tolerance" not in r.why:
                fresh = "tolerance" not in r.why
                r.low, r.high = (low, high) if fresh else (max(r.low, low), min(r.high, high))
            r.why = ", ".join(dict.fromkeys(filter(None, [*r.why.split(", "), *why])))
        if not hit:
            rows.append(_extra(rows, _called(fid, path), value, plus, minus, angle, ", ".join(why)))


def _called(fid: str, path) -> str:
    if path[0] != "at":
        return ".".join([fid, *path])
    which = f" {int(path[1]) + 1}" if len(path) > 2 else ""
    return f"{fid}: place{which} along its {('first', 'second', 'third')[int(path[-1])]} direction, from where the design counts"


def _extra(rows, name, value, plus, minus, angle, why) -> Row:
    no = str(max((int(re.match(r"\d+", r.no)[0]) for r in rows), default=0) + 1)
    return Row(no, name, _num(value) + ("°" if angle else ""), value, value - minus, value + plus, "°" if angle else "mm", "angle" if angle else "length", why=why)


def _in_fits(design, part, lacks):
    """The sizes of a part that a gap somebody watches hangs on: the gap, the size, and its share."""
    from .mech.model import Model
    m = None
    for id, q in design.data["rules"].get("fits", {}).items():
        try:
            m = m or Model.of(design)
            got = stack.measure(m, q["a"], q["b"], q.get("along", ""))
        except ValueError as e:
            lacks.append(f"The gap {id} can't be worked out, so this plan doesn't say which sizes matter to it: {e}.")
            continue
        total = sum(s.spread for s in got.shares) or 1
        for s in got.shares:
            comp, colon, what = s.what.partition(": ")
            if colon and not s.play and s.spread >= SHARE * total and m.components[comp].part == part:
                yield id, what, s


def _nudged(design, spec, f, path, value, angle):
    """The part with one of its sizes a little different, and by how much."""
    from .mech.part import FeatureError, build_part
    for d in (NUDGE, -NUDGE):
        try:
            more = [stack._set(x, path, value + d) if x is f else x for x in spec["features"]]
            return build_part({**spec, "features": more}, design.params, design.data.get("solids")).solid, NUDGE
        except FeatureError:
            continue
    return None


def _read(r: Row, solid) -> float | None:
    """The size of a row on another solid that is almost the same."""
    from .mech.step_in import rounds
    kind, *a = r.read
    bb = solid.bounding_box()
    if kind == "overall":
        return tuple(bb.size)[a[0]]
    holes, pins = rounds(solid)
    if kind == "corner":
        got = [f.geom_adaptor().Cylinder().Radius() for f in solid.faces() if f.geom_type.name == "CYLINDER"]
        return min(got, key=lambda v: abs(v - a[0]), default=None)

    def same(h):
        near = [x for x in [*holes, *pins] if np.array(tuple(x.out)) @ tuple(h.out) > 1 - 1e-6]
        return min(near, key=lambda x: np.linalg.norm(np.subtract(tuple(x.at), tuple(h.at))) + abs(x.d - h.d), default=None)
    if kind == "round":
        if (h := same(r.at[0])) is None:
            return None
        return {"d": h.d, "depth": h.depth, "bore0": (h.bore or (None,))[0], "bore1": (h.bore or (0, None))[1], "sink0": (h.sink or (None,))[0], "sink1": (h.sink or (0, None))[1]}[a[0]]
    ax, start, end = a
    levels = [tuple(bb.min)[ax], tuple(bb.max)[ax], *(tuple(f.center())[ax] for f in solid.faces() if f.geom_type.name == "PLANE" and abs(tuple(f.normal_at())[ax]) > 1 - 1e-5)]
    middle = [tuple(h.at)[ax] for h in [*holes, *pins] if abs(tuple(h.out)[ax]) < 1e-6]
    near = lambda v, some: min(some, key=lambda x: abs(x - v), default=v)
    first = near(start, levels) if abs(near(start, levels) - start) < 2 * NUDGE else near(start, middle)
    last = tuple(same(r.at[0]).at)[ax] if r.at and same(r.at[0]) else near(end, levels)
    return abs(last - first)


# ---- the numbers on the drawing

def _balloon(s, box, no: str):
    """A number in a circle at an end of the words it belongs to, or farther off with a line to them."""
    r, size = (1.65, 1.6) if len(no) < 3 else (2.0, 1.5)
    x0, y0, x1, y1 = box
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    right, left, up, down = ((1, 0), (x1, my)), ((-1, 0), (x0, my)), ((0, 1), (mx, y1)), ((0, -1), (mx, y0))
    ends, flanks = ((right, left), (up, down)) if x1 - x0 >= y1 - y0 else ((up, down), (right, left))
    W, H = s.d.extent[2:]
    low = sheet.EDGE + sheet.STRIP + 1

    def fits(far, way, to, margin=sheet.EDGE + 1) -> bool:
        x, y = to[0] + way[0] * (far + r), to[1] + way[1] * (far + r)
        mine = x - r - .08, y - r - .08, x + r + .08, y + r + .08
        if mine[0] < margin or mine[2] > W - margin or mine[1] < low or mine[3] > H - margin:
            return False
        if any(mine[0] < q[2] and q[0] < mine[2] and mine[1] < q[3] and q[1] < mine[3] for q in s.boxes) or any(sheet._crosses(*l, mine) for l in s.lines):
            return False
        n = math.hypot(*way)
        edge = x - way[0] / n * r, y - way[1] / n * r
        led = far > .7
        if led and any(q != box and sheet._crosses(edge, to, q) for q in s.boxes):
            return False
        if led:
            s.line([edge, to], .13, BLUE)
        s.d.circle(x, y, r, (1, 1, 1, 1), BLUE, .2)
        s.text(x, y, no, size, "c", color=BLUE)
        s.boxes.append(mine)
        return True
    corners = [((a, b), (x1 if a > 0 else x0, y1 if b > 0 else y0)) for a in (1, -1) for b in (1, -1)]
    if any(fits(.7, *e) for e in ends) or any(fits(.7, *e, PRINTED) for e in ends):        # over the frame, where a row of sizes reaches up to it
        return True
    return any(fits(far, *e) for far in (2, 3.5, 5, 7, 10, 14) for e in (*ends, *flanks, *corners))


BLUE = (.05, .25, .7, 1)
PRINTED = 5.0           # mm at the edge of the paper that some printers leave white


# ---- files

COLUMNS = ["number", "what", "where", "drawing says", "from", "to", "unit", "measure with", "check"]


def table(p: Plan) -> str:
    """The list to fill in, as CSV: a line for each thing to measure and a column for each piece."""
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\r\n")
    w.writerow([*COLUMNS, *(f"piece {i}" for i in range(1, PIECES + 1))])
    show = lambda v: "" if v is None else _num(v)
    for r in p.rows:
        for key, at in zip(r.keys(), r.places):
            w.writerow([key, r.what, at, r.says, show(r.low), show(r.high), r.unit or "ok or not ok", r.tool, r.often, *[""] * PIECES])
    w.writerow(["plan", p.mark, f"{p.paper} {p.projection}", "", "", "", "", "", "", *[""] * PIECES])
    return f.getvalue()


def pages(design, p: Plan) -> list:
    """The drawing with its numbers, then the list to print and fill in by hand."""
    from .harness_files import _Pages
    name = design.data["parts"][p.part].get("title") or p.part
    out = _Pages(f"{design.data['name']}: inspection of {name}")
    every = sum(bool(r.why) for r in p.rows)
    out.heading("What to check", f"Change {design.data['rev']} of the design, plan {p.mark}. The numbers are the blue ones on the drawing. Check all {len(p.rows)} on the first piece" + (f", and the {every} marked every piece on each one after it, because a gap or a tolerance of its own hangs on them." if every else ". No size has a tolerance of its own.")
                + f" Tools are the simplest that are usually exact enough: wrong by no more than 1/{SURE} of what the size may be off by. Clean the part, take off burrs, and let it and the tools reach the same temperature, 20 °C for close ones.")
    rows, grows = [], [r for r in p.rows if r.size_of and not all(_threaded(p, h) for h in r.at)]
    for r in p.rows:
        first = {"sheet": r.sheet or "none", "says": r.says, "limits": r.limits + (" + bonus" if any(r is g for g in grows) else ""), "tool": r.tool + ("" if r.sure else ", which can't quite tell"), "often": r.often}
        for i, (key, at) in enumerate(zip(r.keys(), r.places)):
            what = "" if i else r.what + (f" ({r.why})" if r.why else "")
            rows.append({**(dict.fromkeys(first, "") if i else first), "no": key, "what": ": ".join(filter(None, [what, at])), "got": ""})
    out.table(rows, [("no", "No.", 15), ("sheet", "Sheet", 10), ("what", "What", 72), ("says", "Drawing says", 34), ("limits", "Must be", 34), ("tool", "Measure with", 50), ("often", "Check", 21), ("got", "Measured", 38)])
    if ways := {r.what: r.how for r in p.rows if r.how}:
        out.heading("How to measure these")
        out.table([{"what": k, "how": v} for k, v in ways.items()], [("what", "What", 50), ("how", "How", 210)])
    if grows:
        out.heading("Bonus", "A position with (M) or (L) may be off by more: by as much as the hole or pin is away from its tightest size for (M), or its loosest for (L). Write down the size as well and Colosseum adds it. Threaded holes get none.")
    if p.lacks:
        out.heading("Not in this plan")
        out.table([{"what": x} for x in p.lacks], [("what", "What the drawing doesn't give", 260)])
    for i, d in enumerate(out.pages, 1):
        d.text(285, 9, f"{i} / {len(out.pages)}", 2.1, sheet.GREY, "r")
    return [*p.pages, *out.pages]


def save(design, part: str, folder: Path, paper: str = "A4", projection: str = "first", base: str = "") -> tuple[Plan, list[Path]]:
    p, base = plan(design, part, paper, projection), base or part
    out = [Path(folder) / f"{base}-inspection.pdf", Path(folder) / f"{base}-inspection.csv"]
    text = (table(p)).encode("utf-8-sig")
    out[1].write_bytes(keep(design, out[1], text) if out[1].is_file() else text)
    out[0].write_bytes(sheet.to_pdf(pages(design, p), f"{design.data['name']}: inspection of {part}"))
    return p, out


def matters(design, part: str) -> bool:
    """Whether anything was said about how exact a part has to be, so that an export writes its plan."""
    data = design.data
    comps = {k for k, c in data["assembly"]["components"].items() if c["part"] == part}
    ends = lambda q: {stack.split(q[k])[0] for k in "ab"}
    return bool(gdt.asked(data["parts"][part]).get("tolerances")) or part in stack.tolerances(data) or next(stack.given(design, part), None) is not None or any(ends(q) & comps for q in data["rules"].get("fits", {}).values())


def plans(design, folder: Path) -> list[Path]:
    """The plans of an export: of the parts in the assembly that somebody said more about than how they are made."""
    out, taken = [], set()
    for part in dict.fromkeys(c["part"] for c in design.data["assembly"]["components"].values()):
        spec = design.data["parts"][part]
        if "library" in spec or spec.get("process") == "bought" or not matters(design, part):
            continue
        base = part
        while base.lower() in taken:
            base += "_part"
        taken.add(base.lower())
        try:
            out += save(design, part, folder, base=base)[1]
        except CommandError:
            continue
    return out


def filled(file: Path) -> bool:
    try:
        _, got, _, _, beyond = _table(file)
        return bool(beyond) or any(any(v.values()) for v in got.values())
    except (OSError, ValueError):
        return False


def keep(design, old: Path, new: bytes) -> bytes:
    """What to write where a list was: itself if somebody filled it in and it is of the same plan. A filled one of another plan is put aside first."""
    if not filled(old):
        return new
    if _table(old)[0].get("plan", {}).get("what") == list(csv.reader(io.StringIO(new.decode("utf-8-sig"))))[-1][1]:
        return old.read_bytes()
    if design.root is not None:
        to = design.root / "inspected" / f"{old.stem} until {time.strftime('%Y-%m-%d %H.%M.%S')}.csv"
        to.parent.mkdir(exist_ok=True)
        to.write_bytes(old.read_bytes())
    return new


# ---- what was measured

def _table(path: Path) -> tuple[dict, dict, list[str], list[str], list[str]]:
    """A filled list: what it says of each number, what was written for each, by piece, the pieces, what is in it twice, and what stands to the right of the last column. Of a number or piece that is there twice, everything that was written is kept."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8-sig") if not raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-16")
    first = text.splitlines()[0] if text.strip() else ""
    mark = max(",;\t", key=first.count)
    lines = [r for r in csv.reader(io.StringIO(text), delimiter=mark) if any(map(str.strip, r))]
    head = [h.strip().lower() for h in lines[0]] if lines else []
    if "number" not in head:
        raise CommandError(f"{Path(path).name} has no column called number; fill in the list that came with the plan")
    pieces = {i: lines[0][i].strip() or f"column {i + 1}" for i, h in enumerate(head) if h not in COLUMNS}
    names = [pieces.get(i, h) for i, h in enumerate(head)]
    twice, known, got, beyond = [f"the column {x!r}" for x in dict.fromkeys(names) if names.count(x) > 1], {}, {}, []
    for r in lines[1:]:
        r = [*map(str.strip, r), *[""] * (len(head) - len(r))]
        key = r[head.index("number")]
        if key and key in known:
            twice.append(f"number {key}")
        beyond += [f"{x!r} in the row of {key or 'no number'}" for x in r[len(head):] if x]
        known.setdefault(key, {c: r[head.index(c)] for c in COLUMNS if c in head})
        cells = got.setdefault(key, {})
        for i, name in pieces.items():
            cells[name] = " / ".join(filter(None, [cells.get(name, ""), r[i]]))
    return known, got, list(dict.fromkeys(pieces.values())), list(dict.fromkeys(twice)), beyond


@dataclass
class Verdict:
    piece: str
    out: list[str] = field(default_factory=list)
    close: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)        # of those that are checked on every piece
    unread: list[str] = field(default_factory=list)
    others: int = 0         # not measured, and only asked for on the first piece
    good: int = 0

    @property
    def state(self) -> str:
        return "fails" if self.out else "not finished" if self.missing or self.unread or not self.good else "too close to call" if self.close else "passes"


def _value(text: str, unit: str | None = None) -> float | bool | None:
    """The number or the yes or no that was written. None if it is neither, or names another unit than this one."""
    t = text.strip().lower()
    its = _unit(t)
    if unit is not None and its not in ("", unit):
        return None
    t = t.removesuffix(its).strip().replace("−", "-")
    if t.count(",") == 1 and "." not in t:
        t = t.replace(",", ".")
    try:
        v = float(t)
        return v if math.isfinite(v) else None
    except ValueError:
        return True if t in YES else False if t in NO else None


def _unit(text: str) -> str:
    return next((u for u in ("mm", "°") if text.strip().lower().endswith(u)), "")


def judge(p: Plan, got: dict[str, dict[str, str]], pieces: list[str], stale=frozenset()) -> list[Verdict]:
    """What the values say about each piece. stale: numbers whose limits changed since, which don't count."""
    out = []
    for n, piece in enumerate(pieces):
        if not any(v.get(piece) for k, v in got.items() if p.row(k)):
            continue
        v = Verdict(piece)
        for r in p.rows:
            for i, key in enumerate(r.keys()):
                text = got.get(key, {}).get(piece, "")
                name = f"{key} {r.what}" + (f" {r.places[i]}" if r.places[i] else "")
                if not text or key in stale:
                    if r.why or not n:
                        v.missing.append(name)
                    else:
                        v.others += 1
                    continue
                x = _value(text, r.unit)
                if x is None and r.unit and _unit(text) not in ("", r.unit):
                    v.unread.append(f"{name}: {text!r} is in {_unit(text)}, but this is measured in {r.unit}")
                elif x is None or isinstance(x, bool) != (r.low is None and r.high is None):
                    v.unread.append(f"{name}: {text!r} isn't {'ok or not ok' if r.high is None else 'a measured number'}")
                elif isinstance(x, bool):
                    v.good += x
                    if not x:
                        v.out.append(f"{name}: the gauge says no")
                else:
                    _weigh(p, r, i, x, got, piece, stale, v, name)
        out.append(v)
    return out


def _weigh(p, r, i, x, got, piece, stale, v, name):
    high, note = r.high, ""
    if r.low is None and x < 0:
        v.unread.append(f"{name}: {x:g} can't be below 0")
        return
    if r.size_of:
        more = _bonus(p, r, i, got, piece, stale)
        if more is None and x > high:
            v.missing.append(f"{name}: {x:g} is over {_num(high)}, but may be right if the hole is large enough; measure its diameter too")
            return
        high += more or 0
        note = f" with {more:.3f} for its size" if more else ""
    wrong = [f"{x:g} is under {_num(r.low)}"] if r.low is not None and x < r.low - 1e-9 else [f"{x:g} is over {_num(high)}{note}"] if x > high + 1e-9 else []
    if wrong:
        v.out.append(f"{name}: {wrong[0]}" + (". That is far off: was it written down right?" if r.nominal and abs(x - r.nominal) > max(5 * (r.high - r.low), .2 * r.nominal) else ""))
        return
    v.good += 1
    if (r.low is not None and x - r.low < r.error) or high - x < r.error:
        v.close.append(f"{name}: {x:g} is right, but nearer to its limit than a {r.tool.partition(',')[0]} can usually tell ({r.error:.2g} mm)" if r.unit != "°" else f"{name}: {x:g}° is right, but nearer to its limit than the tool can usually tell")


def _threaded(p, h) -> bool:
    """Whether a hole has a thread. Its size is hard to measure, so it gives no bonus, which is the safe side."""
    return any(q.kind == "thread" and any(x is h for x in q.at) for q in p.rows)


def _bonus(p, r, i, got, piece, stale) -> float | None:
    """How much more a hole or pin may be off because of its own size. None if that wasn't measured."""
    h = r.at[i]
    if _threaded(p, h):
        return 0.0
    for q in p.rows:
        if q.nominal is None or not isinstance(q.read, tuple) or q.read[0] not in ("round", "overall") or q.read[0] == "round" and q.read[1] != "d":
            continue
        for j, x in enumerate(q.at):
            if x is not h:
                continue
            size = _value(got.get(q.keys()[j], {}).get(piece, ""), q.unit) if q.keys()[j] not in stale else None
            if size is None or isinstance(size, bool):
                return None
            hole = q.kind == "hole"
            tight = q.low if hole else q.high
            loose = q.high if hole else q.low
            return max(0.0, abs(size - (tight if r.size_of == "most" else loose))) if q.low <= size <= q.high else 0.0
    return None


def results(design, part: str, file) -> tuple[Plan, list[Verdict], list[str]]:
    """Judge a filled list by the plan as it is now, and keep it with the design."""
    get(design.data["parts"], part, "part")
    path = Path(file) if Path(file).is_absolute() or design.root is None else design.root / file
    if not path.is_file():
        raise CommandError(f"there is no file {path}")
    if path.suffix.lower() not in (".csv", ".txt", ".tsv"):
        raise CommandError("save the filled list as CSV")
    try:
        known, got, pieces, twice, beyond = _table(path)
    except UnicodeDecodeError:
        raise CommandError(f"{path.name} isn't text; save the filled list as CSV UTF-8") from None
    if twice:
        raise CommandError(f"{path.name} has {', '.join(twice[:6])}{f' and {len(twice) - 6} more' if len(twice) > 6 else ''} more than once, so nobody can tell which measurement counts. Keep one row for each number and one column for each piece. What was measured again goes in a column of its own, such as \"piece 1 again\", and is judged too")
    if beyond:
        raise CommandError(f"{path.name} has {', '.join(beyond[:6])}{f' and {len(beyond) - 6} more' if len(beyond) > 6 else ''}, to the right of the last column with a name, so nobody can tell which piece it is of. Give that column a name in the first row. If a number was split at its decimal comma, write it with a point")
    paper, _, projection = known.get("plan", {}).get("where", "").partition(" ")
    p = plan(design, part, *((paper, projection) if paper in sheet.PAPER and projection in ("first", "third") else ()))
    units = {k: r.unit or "ok or not ok" for r in p.rows for k in r.keys()}
    other = [f"{k} in {known[k]['unit']!r} instead of {u!r}" for k, u in units.items() if k in known and known[k].get("unit", "").lower() not in ("", u)]
    if other and known.get("plan", {}).get("what") == p.mark:
        raise CommandError(f"{path.name} says it has {', '.join(other[:6])}{f' and {len(other) - 6} more' if len(other) > 6 else ''}. Measure in the units of the plan, and leave its column of units as it was")
    notes, stale = [], set()
    if known.get("plan", {}).get("what") != p.mark:
        now = {r[0]: dict(zip(COLUMNS, r)) for r in list(csv.reader(io.StringIO(table(p))))[1:]}
        alike = lambda a, b: a == b or _value(a) is not None and (_value(a), _unit(a)) == (_value(b), _unit(b))
        same = lambda k: known[k].get("unit", "").lower() in ("", units[k]) and all(alike(now[k][c], known[k].get(c, "")) for c in ("what", "where", "drawing says", "from", "to"))
        stale = {k for k in units if k in known and not same(k)}
        gone = [k for k in known if k not in now and k != "plan"]
        if stale or gone:
            notes.append(f"The part or its tolerances changed since this list was made. {len(stale) + len(gone)} numbers mean something else now and don't count: {', '.join(sorted(stale | set(gone), key=_order)[:12])}. Measure them again with a new list.")
    elif strange := [k or "a row without a number" for k, v in got.items() if any(v.values()) and k != "plan" and not p.row(k)]:
        raise CommandError(f"{path.name} has measurements for {', '.join(strange[:6])}, which the plan doesn't have. Correct the numbers in its first column")
    if not any(any(v.values()) for k, v in got.items() if k != "plan"):
        raise CommandError(f"nothing is filled in yet in {path.name}: write what you measured in the columns of the pieces")
    verdicts = judge(p, got, pieces, stale)
    if design.root is not None:
        reading = {"plan": p.mark, "rev": design.data["rev"], "file": path.name, "read": time.strftime("%Y-%m-%d %H:%M"), "says": {v.piece: v.state for v in verdicts}, "values": {k: v for k, v in got.items() if k != "plan" and any(v.values())}}
        before = [x for x in _readings(design, part) if x["values"] != reading["values"] or x["plan"] != reading["plan"]]
        (design.root / "inspected").mkdir(exist_ok=True)
        _record(design, part).write_text(json.dumps([*before, reading], indent=1), encoding="utf-8")
    return p, verdicts, notes


def _record(design, part: str) -> Path:
    return design.root / "inspected" / f"{part}.json"


def _readings(design, part: str) -> list[dict]:
    """Every filled list that was read, the last one last."""
    try:
        return json.loads(_record(design, part).read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def _order(k: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", k)]


def last(design, part: str, p: Plan) -> str:
    """What the last filled list said, and whether it still counts."""
    if not (r := _readings(design, part)):
        return ""
    r = r[-1]
    return f"Last measured ({r['file']}, read {r['read']}): {', '.join(f'{k} {v}' for k, v in r['says'].items())}." + ("" if r["plan"] == p.mark else " The part or its tolerances changed since, so that says nothing sure about it as it is now.")


def words(p: Plan) -> list[str]:
    return [f"{r.no} {r.what}: {r.says}, must be {r.limits}{' ' + r.unit if r.high is not None else ''}" + (f", {len(r.places)} places" if len(r.places) > 1 else "") + f"; {r.tool}; {r.often}" + (f" ({r.why})" if r.why else "") + ("" if r.sure else "; this tool can't quite tell") for r in p.rows]


def told(v: Verdict) -> list[str]:
    rows = [f"{v.piece}: {v.state}, {v.good} right"]
    for name, some in (("Wrong", v.out), ("Close to a limit", v.close), ("Can't be read", v.unread), ("Not measured", v.missing)):
        rows += [f"  {name}: {x}" for x in some[:12]] + ([f"  and {len(some) - 12} more"] if len(some) > 12 else [])
    if v.others:
        rows.append(f"  {v.others} sizes that are only asked for on the first piece weren't measured.")
    return rows
