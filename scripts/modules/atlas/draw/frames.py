"""Geometric tolerances on a drawing: their frames and signs, the letters of datums, and what each of them points at."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..expr import number
from ..mech import gdt
from . import sheet

TALL, THIN = 4.8, .25
ALONG = (.5, .3, .7, .15, .85)


@dataclass
class Control:
    """One geometric tolerance, and the holes and pins that still wait for it to be written beside them."""
    id: str
    kind: str
    target: gdt.Target
    mm: float
    datums: list[str]
    at_size: str = ""
    left: list = field(default_factory=list)
    done: bool = False

    tall = TALL

    @property
    def size(self) -> str:
        return ("Ø" if gdt.KINDS[self.kind].zone and self.target.kind == "round" else "") + sheet.say3(self.mm)

    @property
    def _cells(self) -> list[float]:
        return [6.0, sheet.wide(self.size) + 2 + (4.2 if self.at_size else 0), *(max(TALL, sheet.wide(x) + 2) for x in self.datums)]

    @property
    def wide(self) -> float:
        return sum(self._cells)

    def draw(self, s, x: float, top: float):
        y, low = top - TALL / 2, top - TALL
        s.boxes.append((x, low, x + self.wide, top))
        s.said.append(sheet.Said("shape", (self,), s.boxes[-1]))
        s.line([(x, low), (x + self.wide, low), (x + self.wide, top), (x, top), (x, low)], THIN)
        at = x
        for i, w in enumerate(self._cells):
            if i:
                s.line([(at, low), (at, top)], THIN)
            if i == 0:
                sign(s, self.kind, at + w / 2, y)
            elif i == 1:
                s.text(at + 1, y, self.size)
                if self.at_size:
                    s.d.circle(at + w - 2.6, y, 1.75, None, sheet.INK, THIN)
                    s.text(at + w - 2.6, y, gdt.AT_SIZE[self.at_size], 1.8, "c")
            else:
                s.text(at + w / 2, y, self.datums[i - 2], ax="c")
            at += w

    @property
    def words(self) -> str:
        size = {"most": " at the tightest size", "least": " at the loosest size"}.get(self.at_size, "")
        return f"{gdt.KINDS[self.kind].title.lower()} {self.size}{size}" + (f" to {', '.join(self.datums)}" if self.datums else "")


@dataclass
class Letter:
    """The boxed letter of a datum. Under the frame or the size of a hole it hangs on its triangle."""
    letter: str
    hangs: bool = False
    done: bool = False

    @property
    def tall(self) -> float:
        return TALL + 2.2 * self.hangs

    @property
    def wide(self) -> float:
        return TALL

    def draw(self, s, x: float, top: float):
        if self.hangs:
            s.d.poly([(x + 1.1, top), (x + 3.7, top), (x + 2.4, top - 2.2)], sheet.INK)
            top -= 2.2
        s.boxes.append((x, top - TALL, x + TALL, top))
        s.line([(x, top - TALL), (x + TALL, top - TALL), (x + TALL, top), (x, top), (x, top - TALL)], THIN)
        s.text(x + TALL / 2, top - TALL / 2, self.letter, ax="c")


@dataclass
class Words:
    """The rest of a text that is too long for one line."""
    text: str
    tall = 3.9

    @property
    def wide(self) -> float:
        return sheet.wide(self.text)

    def draw(self, s, x: float, top: float):
        s.text(x, top - self.tall / 2, self.text)


def sign(s, kind: str, x: float, y: float):
    """The sign of a geometric tolerance, 3.4 mm wide."""
    line = lambda *pts: s.line([(x + a, y + b) for a, b in pts], THIN, keep=False)
    ring = lambda r: s.d.circle(x, y, r, None, sheet.INK, THIN)

    def arrow(a, b):
        line(a, b)
        s.arrow((x + b[0], y + b[1]), (b[0] - a[0], b[1] - a[1]), 1.5)
    if kind == "straightness":
        line((-1.7, 0), (1.7, 0))
    elif kind == "flatness":
        line((-1.8, -1), (.8, -1), (1.8, 1), (-.8, 1), (-1.8, -1))
    elif kind == "roundness":
        ring(1.4)
    elif kind == "cylindricity":
        ring(1)
        for side in (-1, 1):
            line((side * .87 - .85, -side * .5 - 1.47), (side * .87 + .85, -side * .5 + 1.47))
    elif kind in ("line_profile", "profile"):
        line(*((1.6 * math.cos(a), 1.6 * math.sin(a) - .8) for a in (math.pi * i / 16 for i in range(17))), *([(1.6, -.8)] if kind == "profile" else []))
    elif kind == "angularity":
        line((1.7, -1.1), (-1.7, -1.1), (1.4, 1.2))
    elif kind == "perpendicularity":
        line((-1.6, -1.3), (1.6, -1.3))
        line((0, -1.3), (0, 1.5))
    elif kind == "parallelism":
        line((-1.4, -1.4), (0, 1.4))
        line((0, -1.4), (1.4, 1.4))
    elif kind == "position":
        ring(1.05)
        line((-1.8, 0), (1.8, 0))
        line((0, -1.8), (0, 1.8))
    elif kind == "runout":
        arrow((-1.1, -1.4), (1.1, 1.4))
    else:
        line((-1.9, -1.4), (.1, -1.4))
        arrow((-1.9, -1.4), (-.2, 1.4))
        arrow((.1, -1.4), (1.8, 1.4))


@dataclass
class Asked:
    """What a part's drawing has to show beyond its sizes."""
    datums: dict[str, gdt.Target] = field(default_factory=dict)
    controls: list[Control] = field(default_factory=list)
    letters: dict[str, Letter] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    base: dict[int, float] = field(default_factory=dict)       # where the row of positions along X, Y and Z counts from
    given: set = field(default_factory=set)         # positions that are written: axis, mm
    turned: set = field(default_factory=set)        # axes the part is round about all over

    def of(self, h) -> list[Control]:
        """What belongs under the size of a hole or pin."""
        return [c for c in self.controls if any(h is r for r in c.left)]

    def letter(self, hs) -> list[Letter]:
        """The datums that are one of these holes or pins and still have to be shown."""
        return [self.letters[k] for k, t in self.datums.items() if not self.letters[k].done and any(h is r for h in hs for r in t.rounds)]

    def wrote(self, rows, hs):
        for r in rows:
            if isinstance(r, Letter):
                r.done = True
            else:
                r.left = [x for x in r.left if not any(x is h for h in hs)]
                r.done = not r.left

    def places(self, side: int) -> list[Control]:
        """The positions of holes that are seen as circles along this axis."""
        return [c for c in self.controls if c.kind == "position" and abs(abs(c.target.way[side]) - 1) < 1e-4]

    def origin(self, c: Control, ax: int) -> float | None:
        """Where along an axis the place of these holes is measured from."""
        for k in c.datums:
            t = self.datums[k]
            way = abs(float(t.way[ax]))
            if way > 1 - 1e-6 and not t.rounds or way < 1e-6 and t.rounds and np.linalg.norm(np.cross(t.way, c.target.way)) < 1e-6:
                return float(t.spot[ax])
        return None

    def missing(self) -> list[str]:
        out = [f"Datum {k}: {_place(self.datums[k])}." for k, x in self.letters.items() if not x.done]
        return out + [f"{c.id}: {c.words}, {_place(c.target)}." for c in self.controls if not c.done]


def _place(t: gdt.Target) -> str:
    if t.rounds:
        many, d = len(t.rounds), sheet.say(t.rounds[0].d)
        return (f"of the {many} holes or pins of Ø{d}, the first" if many > 1 else f"of the axis of Ø{d}") + f" at {', '.join(map(sheet.say, t.spot))}"
    at = next((f"{'<>'[w > 0]}{'XYZ'[i]}" for i, w in enumerate(t.way) if abs(abs(w) - 1) < 1e-6), "")
    return "of the face " + (f"looking to {at} " if at else "") + f"at {', '.join(map(sheet.say, t.spot))}"


def read(built, spec: dict, params: dict) -> Asked:
    out, want = Asked(), gdt.asked(spec)
    unread = (ValueError, KeyError, TypeError, IndexError)
    for k, of in want.get("datums", {}).items():
        try:
            out.datums[k] = gdt.resolve(built, spec, params, of)
            out.letters[k] = Letter(k)
        except unread as e:
            out.notes.append(f"Datum {k} can't be drawn: {e}.")
    for k, c in want.get("tolerances", {}).items():
        try:
            t = gdt.resolve(built, spec, params, c["of"])
            if why := gdt.wrong(c["kind"], t, [out.datums[x] for x in c.get("datums", ())]):
                raise ValueError(why)
            out.controls.append(Control(k, c["kind"], t, number(c["mm"], params), c.get("datums", []), c.get("at_size", ""), list(t.rounds)))
        except unread as e:
            out.notes.append(f"{gdt.KINDS[c['kind']].title} {k} can't be drawn: {e if not isinstance(e, KeyError) else f'datum {e.args[0]} is gone'}.")
    return out


def edge_on(v, face) -> list[tuple[tuple, tuple]]:
    """Places in a view where a face is seen as a line and nothing hides it, with the way it looks there, both in the view's own directions."""
    r, u, out = (np.array(x, float) for x in sheet.VIEWS[v.name])
    spots = []
    if face.is_planar:
        n = np.array(tuple(face.normal_at()))
        if abs(n @ out) > 1e-4:
            return []
        way = np.array([n @ r, n @ u])
        run = np.array([-way[1], way[0]])
        pts = [v.flat(tuple(p)) for e in face.outer_wire().edges() for p in e.positions([0, .25, .5, .75, 1])]
        ends = sorted(float(run @ p) for p in pts)
        level = float(way @ pts[0])
        spots = [(tuple(way * level + run * (ends[0] + f * (ends[-1] - ends[0]))), tuple(way)) for f in ALONG]
    else:
        for a in (.5, 0, .25, .75):
            for b in (.5, .25, .75):
                p = face.position_at(a, b)
                n = np.array(tuple(face.normal_at(p)))
                if abs(n @ out) < 1e-3:
                    spots.append((v.flat(tuple(p)), (float(n @ r), float(n @ u))))
    return [(p, way) for p, way in spots if any(_near(p, a, b) for row in v.seen for a, b in zip(row, row[1:]))]


def _near(p, a, b, off=.02) -> bool:
    if not (min(a[0], b[0]) - off <= p[0] <= max(a[0], b[0]) + off and min(a[1], b[1]) - off <= p[1] <= max(a[1], b[1]) + off):
        return False
    d = np.subtract(b, a)
    n = float(np.hypot(*d))
    return n < 1e-9 or abs(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / n < off


def on_pins(s, views, rooms, pins, asked: Asked, known) -> list:
    """Write what is asked of pins beside their outline, where it shows which stretch of a shaft is meant. Gives back the pins whose size that says. known: whether a pin's size is written elsewhere."""
    groups: dict = {}
    for h in pins:
        if rows := [*asked.of(h), *asked.letter([h])]:
            groups.setdefault((round(h.d, 2), known(h), *map(id, rows)), (rows, []))[1].append(h)
    told = []
    for (d, twice, *_), (rows, hs) in groups.items():
        text = (f"{len(hs)}× " if len(hs) > 1 else "") + (f"(Ø{sheet.say(d)})" if twice else f"Ø{sheet.say(d)}")
        before = len(s.boxes)
        for r in rows:
            r.hangs = isinstance(r, Letter)
        if any(sheet._call_out(s, v.on(p), 0, text, room, rows, way) for v, room in zip(views, rooms) for h in hs for p, way in _outline(v, h)):
            asked.wrote(rows, hs)
            told += hs
            if not twice:
                s.said.append(sheet.Said("pin", (hs,), s.boxes[before]))
    return told


def _outline(v, h) -> list[tuple[tuple, tuple]]:
    """Places on the two lines that a pin is seen as from the side, with the way out of it."""
    at, out = np.array(tuple(h.at)), np.array(tuple(h.out))
    side = np.cross(out, sheet.VIEWS[v.name][2])
    if np.linalg.norm(side) < 1 - 1e-6:
        return []
    spots = [(v.flat(at - out * h.depth * f + w * h.d / 2), v.flat(w)) for f in ALONG for w in (side, -side)]
    return [(p, way) for p, way in spots if any(_near(p, a, b) for row in v.seen for a, b in zip(row, row[1:]))]


def on_faces(s, views, rooms, asked: Asked):
    """Write the datums and tolerances of faces where a view shows the face as a line."""
    rows = [(self, asked.datums[k].face, True) for k, self in asked.letters.items()] + [(c, c.target.face, False) for c in asked.controls]
    for row, face, datum in rows:
        if row.done or face is None:
            continue
        row.done = any(sheet._call_out(s, v.on(p), 0, "", room, (row,), way, datum) for v, room in zip(views, rooms) for p, way in edge_on(v, face))
