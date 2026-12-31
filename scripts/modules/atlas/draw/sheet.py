"""Drawings of parts to print or send to a workshop: front, top and side, a picture in perspective, and sizes read from the solid itself."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..doc import CommandError, get
from .display import Drawing

PAPER = {"A4": (297.0, 210.0), "A3": (420.0, 297.0)}
SCALES = (50, 20, 10, 5, 2, 1, 1 / 2, 1 / 5, 1 / 10, 1 / 20, 1 / 50, 1 / 100, 1 / 200)
EDGE, STRIP, BLOCK = 10.0, 36.0, 112.0          # paper round the frame, the band along the bottom, and the title block in it
LEFT, BELOW, ABOVE, RIGHT = 15.0, 13.0, 17.0, 19.0      # room round a view for its sizes
TEXT = 2.4                                      # height of the capitals
INK, GREY = (0, 0, 0, 1), (.35, .35, .35, 1)
THICK, THIN = .5, .18
ONE_AXIS = "How well the round shapes share one axis isn't on the drawing. Give them a runout if that matters."
MANY = 100              # lines in a picture before they are drawn finer
S = math.sqrt
VIEWS = {  # right, up, towards the eye
    "front": ((1, 0, 0), (0, 0, 1), (0, -1, 0)), "top": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "right": ((0, 1, 0), (0, 0, 1), (1, 0, 0)), "left": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    "back": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), "below": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "iso": ((1 / S(2), 1 / S(2), 0), (-1 / S(6), 1 / S(6), 2 / S(6)), (1 / S(3), -1 / S(3), 1 / S(3)))}
HELVETICA = dict(zip(map(chr, range(32, 127)), (278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, *[556] * 10, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611,
                                                778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278,
                                                556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584))) | {"Ø": 778, "×": 584, "±": 584, "°": 400}


def wide(text: str, size: float = TEXT) -> float:
    return sum(HELVETICA.get(c, 600) for c in text) / 1000 * size * 1.35 * 1.06


def say(v: float) -> str:
    return f"{round(v, 2) + 0.0:.2f}".rstrip("0").rstrip(".")


def say3(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".") if v >= .001 else f"{v:.1g}"


@dataclass
class View:
    name: str
    seen: list          # lines as points, in the part's mm
    behind: list
    box: tuple
    at: tuple = (0.0, 0.0)      # where the part's origin is on the paper
    k: float = 1.0

    def on(self, p) -> tuple[float, float]:
        return self.at[0] + p[0] * self.k, self.at[1] + p[1] * self.k

    def flat(self, p) -> tuple[float, float]:
        """A place in the part as this view sees it, in the part's mm."""
        r, u, _ = VIEWS[self.name]
        return float(np.dot(p, r)), float(np.dot(p, u))

    @property
    def frame(self) -> tuple:
        return (*self.on(self.box[:2]), *self.on(self.box[2:]))


def look(solid, name: str) -> View:
    """What is seen from one side: lines in sight and lines behind something."""
    from build123d import Compound
    from nanocct.BRepLib import BRepLib
    from nanocct.gp import gp_Ax2, gp_Dir, gp_Pnt
    from nanocct.HLRAlgo import HLRAlgo_Projector
    from nanocct.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    right, _, out = VIEWS[name]
    whole = solid.bounding_box().diagonal
    hlr = HLRBRep_Algo()
    hlr.Add(solid.wrapped)
    hlr.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*out), gp_Dir(*right))))
    hlr.Update()
    hlr.Hide()
    got = HLRBRep_HLRToShape(hlr)

    def lines(*groups):
        rows = []
        for g in groups:
            if g is None or g.IsNull():
                continue
            BRepLib.BuildCurves3d_s(g)
            for e in Compound(g).edges():
                if e.length < 1e-4:
                    continue
                n = 1 if e.geom_type.name == "LINE" else min(96, 6 + math.ceil(200 * e.length / whole))
                pts = [(p.X, p.Y) for p in e.positions([i / n for i in range(n + 1)])]
                (ax, ay), (bx, by) = pts[0], pts[-1]
                if n > 1 and (run := math.hypot(bx - ax, by - ay)) > 1e-6 and max(abs((bx - ax) * (y - ay) - (by - ay) * (x - ax)) for x, y in pts) / run < 1e-5:
                    pts = [pts[0], pts[-1]]
                rows.append(pts)
        return rows
    seen = lines(got.VCompound(), got.OutLineVCompound(), *([got.Rg1LineVCompound()] if name == "iso" else []))
    behind = [] if name == "iso" else lines(got.HCompound(), got.OutLineHCompound())
    seen, behind = _once(seen, behind)
    xs, ys = zip(*(p for row in seen for p in row))
    return View(name, seen, behind, (min(xs), min(ys), max(xs), max(ys)))


def _once(seen, behind):
    """Each line once, however many edges lie on it, and none behind a line that is in sight."""
    def straight(rows):
        out: dict = {}
        for a, b in rows:
            a, b = np.array(a), np.array(b)
            d = (b - a) / np.linalg.norm(b - a)
            if d[0] < -1e-9 or abs(d[0]) <= 1e-9 and d[1] < 0:
                d = -d
            key = round(math.atan2(d[1], d[0]), 4) + 0.0, round(float(d[0] * a[1] - d[1] * a[0]), 3) + 0.0
            out.setdefault(key, (d, []))[1].append(tuple(sorted((float(a @ d), float(b @ d)))))
        return out

    def joined(spans):
        out = []
        for a, b in sorted(spans):
            if out and a <= out[-1][1] + 1e-3:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out
    name = lambda row: frozenset((round(row[i][0], 2), round(row[i][1], 2)) for i in (0, len(row) // 4, len(row) // 2, 3 * len(row) // 4, -1))
    put = lambda key, d, a, b: [tuple(d * s + np.array([-d[1], d[0]]) * key[1]) for s in (a, b)]
    front, back = straight(r for r in seen if len(r) == 2), straight(r for r in behind if len(r) == 2)
    bent = {name(r): r for r in seen if len(r) > 2}
    out = [put(k, d, *span) for k, (d, spans) in front.items() for span in joined(spans)] + list(bent.values())
    hid = [r for n, r in {name(r): r for r in behind if len(r) > 2}.items() if n not in bent]
    for k, (d, spans) in back.items():
        cover = joined(front[k][1]) if k in front else []
        for a, b in joined(spans):
            for c0, c1 in cover:
                if c1 <= a or c0 >= b:
                    continue
                if c0 - a > 1e-3:
                    hid.append(put(k, d, a, c0))
                a = max(a, c1)
            if b - a > 1e-3:
                hid.append(put(k, d, a, b))
    return out, hid


@dataclass
class Said:
    """Something a drawing asks of a part, for the inspection plan to number. what depends on the kind:
    overall: axis, round, mm. place: axis, from, to, holes and pins there with their kinds. hole: holes, thread. pin: pins. corner: words, how many. shape: a frames.Control."""
    kind: str
    what: tuple
    box: tuple | None = None        # round its words on the paper, None if they are in the notes


@dataclass
class _Sheet:
    d: Drawing
    said: list[Said] = field(default_factory=list)
    lacks: list[str] = field(default_factory=list)      # the notes about sizes it doesn't give
    boxes: list = field(default_factory=list)
    lines: list = field(default_factory=list)       # pieces of line text must keep off

    def line(self, pts, w=THIN, color=INK, dash=(), keep=True):
        for run in _dashes(pts, dash) if dash else [pts]:
            self.d.line(run, color, w)
        if keep:
            self.lines += list(zip(pts, pts[1:]))

    def text(self, x, y, s, size=TEXT, ax="l", rot=0, bold=False, color=INK):
        self.d.text(x, y, s, size, color, ax, "c", rot, bold)
        w = wide(s, size)
        x0 = x - w * {"l": 0, "c": .5, "r": 1}[ax]
        self.boxes.append((x - size * .7, y - (x - x0), x + size * .7, y - (x - x0) + w) if rot else (x0, y - size * .7, x0 + w, y + size * .7))

    def arrow(self, tip, way, size=2.4):
        n = math.hypot(*way)
        x, y = way[0] / n, way[1] / n
        self.d.poly([tip, (tip[0] - size * x - size * .17 * y, tip[1] - size * y + size * .17 * x), (tip[0] - size * x + size * .17 * y, tip[1] - size * y - size * .17 * x)], INK)

    def size(self, a, b, off, text, vertical=False, taken=()):
        """A size between two points, its line this far from them. taken: the stretches of a level line where its words can't stand."""
        i = 1 if vertical else 0
        at = (min(a[0], b[0]) if vertical else min(a[1], b[1])) - off
        ends = [(at, p[1]) if vertical else (p[0], at) for p in (a, b)]
        for p, q in zip((a, b), ends):
            over = 1.5
            self.line([(p[0] - 1, p[1]), (q[0] - over, q[1])] if vertical else [(p[0], p[1] - 1), (q[0], q[1] - over)])
        lo, hi = sorted(ends, key=lambda p: p[i])
        way = (0, 1) if vertical else (1, 0)
        w, room = wide(text), hi[i] - lo[i]
        mid = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
        if room > 7:
            self.line([lo, hi])
            self.arrow(hi, way)
            self.arrow(lo, (-way[0], -way[1]))
        else:
            self.line([tuple(p - 5 * w_ for p, w_ in zip(lo, way)), tuple(p + 5 * w_ for p, w_ in zip(hi, way))])
            self.arrow(lo, way)
            self.arrow(hi, (-way[0], -way[1]))
        if room > w + 1 and any(x0 < mid[0] + w / 2 and mid[0] - w / 2 < x1 for x0, x1 in taken):
            clear = [x for t in taken for x in (t[0] - w / 2, t[1] + w / 2) if lo[0] + 3 < x - w / 2 and x + w / 2 < hi[0] - 3 and not any(x0 < x + w / 2 - .01 and x - w / 2 + .01 < x1 for x0, x1 in taken)]
            x = min(clear, key=lambda x: abs(x - mid[0]), default=lo[0] - 3 - w / 2)
            if not clear:
                self.line([(x - w / 2, lo[1]), lo])
            self.text(x, lo[1] + 2.2, text, ax="c")
        elif vertical:
            self.text(mid[0] - 2.2, mid[1], text, ax="c", rot=90)
        elif room > w + 1:
            self.text(mid[0], mid[1] + 2.2, text, ax="c")
        else:       # beside a narrow one, because under it is the name of the view
            x = hi[0] + (6 if room <= 7 else 2)
            self.line([hi, (x + w, hi[1])])
            self.text(x, hi[1] + 2.2, text)


def _dashes(pts, pattern):
    """Cut a line into dashes. Long ones start and end with a dash."""
    p = [np.array(q, float) for q in pts]
    long = [float(np.linalg.norm(b - a)) for a, b in zip(p, p[1:])]
    total, unit = sum(long), sum(pattern)
    if total <= pattern[0] * 1.5:
        return [pts]
    k = total / (max(1, round((total - pattern[0]) / unit)) * unit + pattern[0])
    out, run, left, on, i = [], [p[0]], pattern[0] * k, True, 0
    for a, b, n in zip(p, p[1:], long):
        done = 0.0
        while n - done > left:
            done += left
            q = a + (b - a) * done / n
            if on:
                out.append([*map(tuple, run), tuple(q)])
            on, run, i = not on, [q], (i + 1) % len(pattern)
            left = pattern[i] * k
        left -= n - done
        run.append(b)
    if on and len(run) > 1:
        out.append(list(map(tuple, run)))
    return out


def _crosses(a, b, box) -> bool:
    """Whether a line goes through a box."""
    t0, t1 = 0.0, 1.0
    for i in (0, 1):
        d = b[i] - a[i]
        if abs(d) < 1e-12:
            if not box[i] < a[i] < box[i + 2]:
                return False
            continue
        lo, hi = sorted(((box[i] - a[i]) / d, (box[i + 2] - a[i]) / d))
        t0, t1 = max(t0, lo), min(t1, hi)
        if t0 >= t1:
            return False
    return True


def _meet(p, q, a, b) -> bool:
    side = lambda u, v, w: (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    return side(p, q, a) * side(p, q, b) < 0 and side(a, b, p) * side(a, b, q) < 0


def _call_out(s: _Sheet, target, r, text, room, rows=(), way=None, datum=False) -> bool:
    """Write something beside a thing, with a line to its edge, where nothing is in the way. rows: frames and letters to go under the text.
    way: the way a face looks, so that the line comes from outside it. datum: the line ends in the triangle of a datum, square to the face."""
    w, best, gap = max([wide(text), *(q.wide for q in rows)]), None, .6 if rows else 0
    high = TEXT * .8 if text else rows[0].tall / 2
    low = sum(q.tall for q in rows) - (0 if text else high) + (TEXT * .8 + .3 if text else 0)
    if way is None:
        turns = [math.radians(15 * k + 7.5) for k in range(24)]
    else:
        turns = [math.atan2(way[1], way[0]) + math.radians(t) for t in ((0,) if datum else (0, 15, -15, 30, -30, 45, -45, 60, -60))]
    for far in (7, 11, 16, 22, 30, 40, 52):
        for a, side in ((a, side) for a in turns for side in ((1, -1) if abs(math.cos(a)) < .05 else (1 if math.cos(a) >= 0 else -1,))):
            c, n = math.cos(a), math.sin(a)
            knee = target[0] + (r + far) * c, target[1] + (r + far) * n
            end = knee[0] + side * 2, knee[1]
            box = (end[0] + (.6 if text else .1), end[1] - low, end[0] + w + 1, end[1] + high) if side > 0 else (end[0] - w - 1, end[1] - low, end[0] - (.6 if text else .1), end[1] + high)
            if box[0] < room[0] or box[1] < room[1] or box[2] > room[2] or box[3] > room[3]:
                continue
            tip = target[0] + r * c, target[1] + r * n
            clear = box[0] - gap, box[1] - gap, box[2] + gap, box[3] + gap
            if any(box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3] for q in s.boxes) or any(_crosses(*g, clear) for g in s.lines):
                continue
            if any(_crosses(tip, knee, (q[0] - .8, q[1] - .8, q[2] + .8, q[3] + .8)) for q in s.boxes):
                continue
            cost = far + 4 * sum(_meet(tip, knee, *g) or _meet(knee, end, *g) for g in s.lines)
            if best is None or cost < best[0]:
                best = cost, tip, knee, end, side
        if best and best[0] <= far + 4:
            break
    if best is None:
        return False
    _, tip, knee, end, side = best
    s.line([tip, knee, end])
    if datum:
        n = math.dist(knee, tip)
        x, y = (knee[0] - tip[0]) / n, (knee[1] - tip[1]) / n
        pts = [(tip[0] - 1.4 * y, tip[1] + 1.4 * x), (tip[0] + 1.4 * y, tip[1] - 1.4 * x), (tip[0] + 2.4 * x, tip[1] + 2.4 * y)]
        s.d.poly(pts, INK)
        s.boxes.append((*map(min, zip(*pts)), *map(max, zip(*pts))))
    else:
        s.arrow(tip, (tip[0] - knee[0], tip[1] - knee[1]))
    if text:
        s.text(end[0] + .8 * side, end[1], text, ax="l" if side > 0 else "r")
    top = end[1] - TEXT * .8 - .3 if text else end[1] + high
    for q in rows:
        q.draw(s, end[0] + (.8 if text else 0) if side > 0 else end[0] - (.8 if text else 0) - q.wide, top)
        top -= q.tall
    return True


def _broken(text: str) -> tuple[str, str]:
    """A text in two lines, parted near its middle after a comma or before a bracket."""
    spots = [m.end() for m in re.finditer(r", | (?=\()", text)]
    at = min(spots, key=lambda i: abs(i - len(text) / 2), default=len(text))
    return text[:at].rstrip(), text[at:]


def _spread(want: list[float], gap: float, lo: float, hi: float) -> list[float] | None:
    """Places in a row as near as can be to where they are wanted, no closer than gap. None if they don't fit."""
    if (len(want) - 1) * gap > hi - lo:
        return None
    out = list(want)
    for _ in range(200):
        moved = False
        for i in range(1, len(out)):
            if (lack := gap - (out[i] - out[i - 1])) > 1e-6:
                out[i - 1] -= lack / 2
                out[i] += lack / 2
                moved = True
        if not moved:
            break
    out[0] = max(out[0], lo)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    out[-1] = min(out[-1], hi)
    for i in range(len(out) - 2, -1, -1):
        out[i] = min(out[i], out[i + 1] - gap)
    return out


def _places(s: _Sheet, v: View, marks: dict[float, float], across: bool, text_of, exact=()) -> dict[float, tuple] | None:
    """A row of positions, each counted from the view's lower left corner or from a datum. Gives back where the words of each stand, or None if they don't fit. marks: each place, and where its line starts. exact: those in a box, which a geometric tolerance says how exact they are."""
    x0, y0, x1, y1 = v.frame
    i = 0 if across else 1
    keys = sorted(marks)
    want = [v.on((m, m))[i] for m in keys]
    row = _spread(want, TEXT * 1.55, v.frame[i] - 6, v.frame[i + 2] + 8)
    if row is None:
        return None
    edge, put = y1 if across else x1, {}
    for m, w, at in zip(keys, want, row):
        start = v.on((marks[m], marks[m]))[1 - i]
        pts = [(w, start), (w, edge + 3), (at, edge + 6), (at, edge + 7)] if across else [(start, w), (edge + 3, w), (edge + 6, at), (edge + 7, at)]
        s.line(pts, color=GREY)
        t = text_of(m)
        s.text(*((at, edge + 7.8) if across else (edge + 7.8, at)), t, rot=90 if across else 0)
        put[m] = s.boxes[-1]
        if m in exact:
            a, b, c, d = at - 1.75, edge + 7.1, at + 1.75, edge + 8.5 + wide(t)
            s.line([(a, b), (c, b), (c, d), (a, d), (a, b)] if across else [(b, a), (b, c), (d, c), (d, a), (b, a)], .2)
    return put


def _hole_words(h, thread: str, many: int, other: bool) -> str:
    from ..mech.part import THREADS
    head = f"{many}× " if many > 1 else ""
    if thread:
        what = f"{thread} × {THREADS[thread][3]:g}" + (" through" if h.through else f", {say(h.depth)} deep") + f" (drill Ø{say(h.d)})"
    else:
        what = f"Ø{say(h.d)}" + (" through" if h.through else f", {say(h.depth)} deep")
    if h.bore:
        what += f", counterbore Ø{say(h.bore[0])} × {say(h.bore[1])}"
    if h.sink:
        what += f", countersink Ø{say(h.sink[0])} × {say(h.sink[1])}°"
    return head + what + (" from behind" if other else "")


def _facing(z) -> str | None:
    """The view a round thing is seen as a circle in."""
    return next((name for name, i in (("side", 0), ("front", 1), ("top", 2)) if abs(abs(tuple(z)[i]) - 1) < 1e-4), None)


def _threads(built) -> list:
    """The tapped holes. One that a screw only goes through also says which screw, but is wider than its thread."""
    from ..mech.model import _mat
    return [(_mat(c.loc), c.thread, c.d) for c in built.connectors.values() if c.thread and c.kind == "hole" and (c.d is None or c.d < float(c.thread[1:]))]


def _thread_at(threads, h) -> str:
    p, z = np.array(tuple(h.at)), np.array(tuple(h.out))
    return next((t for m, t, d in threads if abs(abs(m[:, 2] @ z) - 1) < 1e-4 and np.linalg.norm(np.cross(m[:, 3] - p, z)) < .05 and (d is None or abs(d - h.d) < .3) and abs((m[:, 3] - p) @ z) < h.depth + .1), "")


def _corners(solid) -> dict[str, dict[str, list]]:
    """Rounded corners that are seen as arcs: for each view, their size and the middle of each arc. Many arcs round one axis, as on a gear, are one diameter."""
    from nanocct.BRepAdaptor import BRepAdaptor_Surface
    out: dict = {}
    for f in solid.faces():
        if f.geom_type.name != "CYLINDER":
            continue
        g = BRepAdaptor_Surface(f.wrapped)
        turn = abs(g.LastUParameter() - g.FirstUParameter())
        axis = g.Cylinder().Axis().Direction()
        side = _facing((axis.X(), axis.Y(), axis.Z()))
        if side and turn < 1.05 * math.pi / 2 + .02:
            at = g.Cylinder().Axis().Location()
            i = {"side": 0, "front": 1, "top": 2}[side]
            centre = tuple(round(v, 2) for j, v in enumerate((at.X(), at.Y(), at.Z())) if j != i)
            out.setdefault((side, round(g.Cylinder().Radius(), 2)), {}).setdefault(centre, []).append(tuple(f.position_at(.5, .5)))
    said: dict = {}
    for (side, r), by_centre in out.items():
        for mids in by_centre.values():
            if len(mids) > 4:
                said.setdefault(side, {})[f"Ø{say(2 * r)}"] = mids[:1]
            else:
                said.setdefault(side, {}).setdefault(f"R{say(r)}", []).extend(mids)
    return said


def _levels(solid) -> list[dict[float, float]]:
    """Where the flat faces square to X, Y and Z are, with their areas."""
    out = [{}, {}, {}]
    for f in solid.faces():
        if f.geom_type.name != "PLANE":
            continue
        n = tuple(f.normal_at())
        for i in range(3):
            if abs(abs(n[i]) - 1) < 1e-5:
                k = round(tuple(f.center())[i], 2) + 0.0
                out[i][k] = out[i].get(k, 0) + f.area
    return out


def draw(design, part: str, paper: str = "A4", projection: str = "first") -> list[Drawing]:
    """The drawing of a part, in mm on the paper: a sheet with its views, then its sections. projection: first (as in Europe) or third (as in America) angle; the sheet says which."""
    return [s.d for s in sheets(design, part, paper, projection)]


def sheets(design, part: str, paper: str = "A4", projection: str = "first") -> list[_Sheet]:
    """As draw, with what each sheet says of the part."""
    from . import frames, section
    from ..mech.model import material, part_built
    from ..mech.part import FeatureError
    from ..mech.step_in import rounds
    spec = get(design.data["parts"], part, "part")
    if paper not in PAPER:
        raise CommandError(f"paper must be {' or '.join(PAPER)}, not {paper!r}")
    if projection not in ("first", "third"):
        raise CommandError(f"projection must be first or third, not {projection!r}")
    try:
        built = part_built(design.data, design.params, part)
    except FeatureError as e:
        raise CommandError(f"part {part}: {e}") from None
    solid = built.solid
    if not solid.solids():
        raise CommandError(f"{part} has no solid yet")
    third, (W, H) = projection == "third", PAPER[paper]
    side = "right" if third else "left"
    views = {n: look(solid, n) for n in ("front", "top", side, "iso")}
    front, top, end, iso = views.values()
    k = _scale(front, top, end, W, H)
    s = _Sheet(Drawing(unit=TEXT, extent=(0, 0, W, H)))
    cells = _lay_out(front, top, end, iso, k, W, H, third)
    for v in views.values():
        crowded = _crowded(v)
        for row in () if crowded else v.behind:
            s.line([v.on(p) for p in row], .25, dash=(1.8, .9))
        for row in v.seen:
            s.line([v.on(p) for p in row], THIN if crowded else .3 if v is iso and len(v.seen) > MANY else .35 if v is iso else THICK)
    holes, pins = rounds(solid)
    asked, threads, outside = frames.read(built, spec, design.params), _threads(built), {"front": front, "top": top, "side": end}
    cuts, lost = section.wanted(built, spec, design.params, list(outside.values()), holes, third)
    notes = _dimension(s, outside, cells, solid, holes, pins, threads, asked, cuts)
    more, uncut = section.pages(solid, cuts, holes, pins, threads, asked, W, H)
    notes += [*asked.notes, *asked.missing(), *lost, *uncut]
    if many := [v.name for v in views.values() if v.behind and _crowded(v)]:
        notes.append(f"Hidden lines are left out of the {' and '.join(many)} view{'s' * (len(many) > 1)}, where there are too many to read.")
    for name, v in (("Front", front), ("Top", top), (side.capitalize(), end), ("Isometric, not to scale", iso)):
        x0, y0, x1, _ = cells[v.name]
        s.text((x0 + x1) / 2, y0 + 1.8, name, 1.9, "c", color=GREY)
    if asked.controls:
        rules = "ASME Y14.5" if third else "ISO 1101 and ISO 5459"
        notes.insert(0, f"Geometric tolerances: {rules}." + (" Sizes in a box are exact." if any(c.kind == "position" for c in asked.controls) else ""))
    of = 1 + len(more)
    _strip(s, design, part, spec, built, k, paper, projection, W, notes, material, (1, of))
    for i, (page, scale) in enumerate(more, 2):
        _strip(page, design, part, spec, built, scale, paper, projection, W, ["Sizes in brackets are also on sheet 1."], material, (i, of))
    s.lacks += [*asked.notes, *lost, *uncut]
    drawn = [q.what[0] for page in (s, *(p for p, _ in more)) for q in page.said if q.kind == "shape"]
    s.said += [Said("shape", (c,)) for c in asked.controls if not any(c is q for q in drawn)]
    return [s, *(page for page, _ in more)]


def _outer(some) -> list[tuple]:
    """Holes and pins with their kind, without the pins round a hole, whose place is the same."""
    return [(kind, h) for kind, h, p in some if kind == "hole" or not any(k == "hole" and math.dist(p, q) < 1e-3 for k, _, q in some)]


def _crowded(v: View) -> bool:
    """Whether many of the lines side by side would run into each other on the paper, as on the side of a gear."""
    rows: dict = {}
    for a, b in (row for row in [*v.seen, *v.behind] if len(row) == 2):
        turn = math.atan2(b[1] - a[1], b[0] - a[0]) % math.pi
        rows.setdefault(round(turn, 2) % 3.14, set()).add(round((a[1] * math.cos(turn) - a[0] * math.sin(turn)) * v.k, 2))
    return any(sum(b - a < 1 for a, b in zip(at, at[1:])) > 12 for at in map(sorted, rows.values()))


def _scale(front, top, end, W, H) -> float:
    size = lambda v: (v.box[2] - v.box[0], v.box[3] - v.box[1])
    (fw, fh), (_, th), (ew, _) = size(front), size(top), size(end)
    room_w, room_h = W - 2 * EDGE - 2 * (LEFT + RIGHT), H - 2 * EDGE - STRIP - 2 * (BELOW + ABOVE)
    return next((k for k in SCALES if (fw + max(ew, .35 * fw)) * k <= room_w and (fh + th) * k <= room_h), SCALES[-1])


def _lay_out(front, top, end, iso, k, W, H, third) -> dict[str, tuple]:
    size = lambda v: (v.box[2] - v.box[0], v.box[3] - v.box[1])
    (fw, fh), (_, th), (ew, _) = ((a * k, b * k) for a, b in map(size, (front, top, end)))
    x0, x3, y0, y3 = EDGE, W - EDGE, EDGE + STRIP, H - EDGE
    spare_w, spare_h = x3 - x0 - fw - ew - 2 * (LEFT + RIGHT), y3 - y0 - fh - th - 2 * (BELOW + ABOVE)
    x1 = x0 + fw + LEFT + RIGHT + spare_w / 2
    low = (fh if third else th) + BELOW + ABOVE + spare_h / 2
    y1 = y0 + low
    rows = ((y0, y1), (y1, y3)) if third else ((y1, y3), (y0, y1))
    cells = {"front": (x0, *_y(rows[0], 0), x1, rows[0][1]), "top": (x0, rows[1][0], x1, rows[1][1]), end.name: (x1, rows[0][0], x3, rows[0][1]), "iso": (x1, rows[1][0], x3, rows[1][1])}
    put = lambda v, cx, cy: setattr(v, "at", (cx - (v.box[0] + v.box[2]) / 2 * v.k, cy - (v.box[1] + v.box[3]) / 2 * v.k))
    for v in (front, top, end, iso):
        v.k = k
        a, b, c, d = cells[v.name]
        if v is iso:
            w, h = size(iso)
            v.k = min((c - a - 12) / w, (d - b - 14) / h, k)
            put(v, (a + c) / 2, (b + d) / 2 + 1)
        else:
            put(v, (a + LEFT + c - RIGHT) / 2, (b + BELOW + d - ABOVE) / 2)
    return cells


def _y(row, i):
    return (row[i],)


def _dimension(s: _Sheet, views, cells, solid, holes, pins, threads, asked, cuts) -> list[str]:
    from . import frames, section
    notes, bb = [], solid.bounding_box()
    front, top, side = views["front"], views["top"], views["side"]
    lo, hi = tuple(bb.min), tuple(bb.max)
    axis = {"side": 0, "front": 1, "top": 2}
    turned = {i for h in pins if (f := _facing(h.out)) for i in [axis[f]] if all(abs(h.d - (hi[j] - lo[j])) < 1e-3 for j in range(3) if j != i)}       # round all over, seen along this axis
    sign = lambda i: "Ø" if turned - {i} else ""
    asked.turned = turned
    tell = lambda kind, *what, box=None: s.said.append(Said(kind, what, box))
    overall = lambda i: (0 if turned - {i} and any(q.kind == "overall" and q.what[1] for q in s.said) else tell("overall", i, bool(turned - {i}), float(hi[i] - lo[i]), box=s.boxes[-1]))

    def lacks(note):
        notes.append(note)
        s.lacks.append(note)
    x0, y0, x1, y1 = front.frame
    s.size((x0, y0), (x1, y0), 7, sign(0) + say(hi[0] - lo[0]), taken=[section.taken(front, cut) for cut in cuts if cut.axis == 0])
    overall(0)
    s.size((x0, y0), (x0, y1), 7, sign(2) + say(hi[2] - lo[2]), vertical=True)
    overall(2)
    x0, y0, x1, y1 = top.frame
    s.size((x0, y0), (x0, y1), 7, sign(1) + say(hi[1] - lo[1]), vertical=True)
    overall(1)
    levels = _levels(solid)
    where: dict[str, list] = {n: [] for n in views}
    slanted = 0
    for kind, rs in (("hole", holes), ("pin", pins)):
        for h in rs:
            if (f := _facing(h.out)) is None:
                slanted += 1
                continue
            if kind == "pin" and axis[f] in turned and all(abs(h.d - (hi[j] - lo[j])) < 1e-3 for j in range(3) if j != axis[f]):
                continue
            where[f].append((kind, h, _thread_at(threads, h) if kind == "hole" else ""))
    for n, v in views.items():
        spots = {}
        for _, h, _ in where[n]:
            p = v.flat(tuple(h.at))
            spots[round(p[0], 3), round(p[1], 3)] = max(spots.get((round(p[0], 3), round(p[1], 3)), 0), h.d / 2)
        for (px, py), r in spots.items():
            (cx, cy), long = v.on((px, py)), r * v.k + 1.5
            for a, b in (((cx - long, cy), (cx + long, cy)), ((cx, cy - long), (cx, cy + long))):
                s.line([a, b], color=GREY, dash=(4, .8, .8, .8) if long > 5 else ())
        for i in (0, 1):
            marks = {}
            for (px, py), r in spots.items():
                m, o = ((px, py), (py, px))[i]
                marks[m] = max(marks.get(m, -math.inf), o + r + 1.5 / v.k)
            ax = int(np.argmax(np.abs(VIEWS[v.name][i])))
            way = VIEWS[v.name][i][ax]
            flats = {} if n == "side" or n == "top" and i == 0 else {k * way: a for k, a in levels[ax].items() if lo[ax] + .02 < k < hi[ax] - .02 and a > .5}
            base, far, exact = v.box[i], v.box[3 - i], set()
            placed = asked.places(axis[n])
            if (origin := next((o for c in placed if (o := asked.origin(c, ax)) is not None), None)) is not None:
                base = origin * way
            for c in placed:
                if (o := asked.origin(c, ax)) is None or abs(o * way - base) < 1e-3:
                    exact |= {round(v.flat(tuple(h.at))[i], 3) for h in c.target.rounds}
                    if o is None and i == 0:
                        notes.append(f"{c.id}: its frame is about the places of the holes to each other. How far they are from the edge follows the usual tolerance.")
                else:
                    notes.append(f"{c.id}: its place along {'XYZ'[ax]} counts from its datum, not from where this row counts.")
            exact.discard(round(base, 3))
            at = lambda m: _outer([(kind, h, v.flat(tuple(h.at))) for kind, h, _ in where[n] if abs(v.flat(tuple(h.at))[i] - m) < 1e-3])
            if spots and not exact and all(abs(m - (v.box[i] + v.box[i + 2]) / 2) < 1e-3 for m in marks) and not flats:
                if turned - {ax}:
                    s.lacks += [t for t in [ONE_AXIS] if len(where[n]) > 1 and t not in s.lacks]
                else:
                    for m in marks:        # in the middle, which the centre lines show
                        tell("place", ax, base * way, m * way, at(m))
                continue
            flats = sorted((k for k in flats if all(abs(k - m) > .02 for m in marks)), key=lambda k: -flats[k])
            if not marks and not flats:
                continue
            for most in dict.fromkeys((len(flats), 12, 6, 3, 0)):
                own = next((m for m in marks if abs(m - base) < 1e-3), base)
                some = {**{k: far + 1 / v.k for k in flats[:most] if abs(k - base) > .02}, **marks, own: marks.get(own, far + 1 / v.k)}
                if len(some) > 1 and (put := _places(s, v, some, i == 0, lambda m: say(abs(m - base)), exact)):
                    for m in sorted(put, key=lambda m: abs(m - base)):
                        if abs(m - base) > 1e-3 and m not in exact:
                            tell("place", ax, base * way, m * way, at(m), box=put[m])
                    asked.given |= {(ax, round(m * way, 2) + 0.0) for m in some}
                    if n != "side":
                        asked.base[ax] = base * way
                    if most < len(flats):
                        lacks(f"{n.capitalize()}: {len(flats) - most} smaller steps have no size here.")
                    break
            else:
                lacks(f"{n.capitalize()}: the holes are too close together to write each position; take them from the DXF or STEP file.")
    for cut in cuts:
        section.mark(s, views, cut)
    rounded = _corners(solid)
    rooms = {n: (a + 1, b + 4, c - 1, d - 1) for n, v in views.items() for a, b, c, d in [cells[v.name]]}
    frames.on_faces(s, views.values(), rooms.values(), asked)
    told = frames.on_pins(s, views.values(), rooms.values(), pins, asked, lambda h: (f := _facing(h.out)) is None or not any(h is q for _, q, _ in where[f]))
    for n, v in views.items():
        room = rooms[n]
        facing = VIEWS[v.name][2][axis[n]]
        kinds: dict[tuple, list] = {}
        for kind, h, thread in where[n]:
            other = tuple(h.out)[axis[n]] * facing < 0
            text = lambda many, h=h, thread=thread, other=other: _hole_words(h, thread, many, other and not h.through)
            kinds.setdefault((kind, text(1) if kind == "hole" else f"Ø{say(h.d)}", tuple(q.id for q in asked.of(h))), []).append((h, text))
        for (kind, words, _), hs in sorted(kinds.items(), key=lambda t: -len(t[0][2])):
            if all(any(h is q for q in told) for h, _ in hs):
                continue
            rows, letters = asked.of(hs[0][0]), asked.letter([h for h, _ in hs])
            if len(hs) == 1:
                rows, letters = [*rows, *letters], []
            for q in rows:
                q.hangs = isinstance(q, frames.Letter)
            spots = len({tuple(round(x, 2) for x in v.flat(tuple(h.at))) for h, _ in hs})
            said = hs[0][1](len(hs)) if kind == "hole" else (f"{spots}× " if spots > 1 else "") + words
            first, rest = _broken(said)
            order = sorted(hs, key=lambda q: -sum(v.flat(tuple(q[0].at))))
            put = lambda text, under, some=order: any(_call_out(s, v.on(v.flat(tuple(h.at))), max((h.bore or h.sink or (h.d,))[0], h.d) / 2 * v.k, text, room, under) for h, _ in some)
            before = len(s.boxes)
            if put(said, rows) or rest and put(first, [frames.Words(rest), *rows]):
                asked.wrote(rows, [h for h, _ in hs])
            elif not (rows and put(said, ())):
                notes.append(f"{n.capitalize()}: {said}")
            of = [h for h, _ in hs]
            tell(*(("hole", of, _thread_at(threads, of[0])) if kind == "hole" else ("pin", of)), box=s.boxes[before] if len(s.boxes) > before else None)
            for q in letters:
                q.hangs = True
                q.done = put(f"(Ø{say(hs[0][0].d)})", (q,), [t for t in hs if any(t[0] is r for r in asked.datums[q.letter].rounds)])
        shown = 0
        for size, mids in sorted(rounded.get(n, {}).items(), key=lambda t: -len(t[1])):
            here = {(round(p[0], 1), round(p[1], 1)): p for p in (v.flat(m) for m in mids)}
            said = (f"{len(here)}× " if len(here) > 1 else "") + size
            before, shown = len(s.boxes), shown + 1
            if shown > 4 or not any(_call_out(s, v.on(p), 0, said, room) for p in list(here.values())[:8]):
                notes.append(f"{n.capitalize()}: {said}")
            tell("corner", size, len(here), box=s.boxes[before] if len(s.boxes) > before else None)
    if slanted:
        lacks(f"{slanted} round shape{'s are' if slanted > 1 else ' is'} at an angle and {'have' if slanted > 1 else 'has'} no size here.")
    return notes


def _strip(s: _Sheet, design, part, spec, built, k, paper, projection, W, notes, material, page):
    from ..mech import stack
    s.d.rect(EDGE, EDGE, W - 2 * EDGE, PAPER[paper][1] - 2 * EDGE, None, INK, .5)
    s.d.line([(EDGE, EDGE + STRIP), (W - EDGE, EDGE + STRIP)], INK, .35)
    x, y, top = W - EDGE - BLOCK, EDGE, EDGE + STRIP
    s.d.line([(x, y), (x, top)], INK, .35)
    for h in (9, 18, 27):
        s.d.line([(x, y + h), (W - EDGE, y + h)], INK, THIN)
    mat, process = spec.get("material", ""), spec.get("process", "")
    if "library" in spec:
        from ..mech.hardware import LIBRARY
        mat, process = mat or LIBRARY.get(spec["library"], (0, 0, "FR4"))[2], "bought"
    grams = built.solid.volume * material(mat or "PETG")[0] / 1000
    size = f"{1 / k:g}" if k < 1 else f"{k:g}"
    cell = [(27, 0, BLOCK, "Part", spec.get("title") or part, 3.2), (18, 0, 62, "Material", mat or "PETG", TEXT), (18, 62, 50, "Made by", process or "3D print", TEXT),
            (9, 0, 40, "Design", design.data["name"], TEXT), (9, 40, 22, "Change", str(design.data["rev"]), TEXT), (9, 62, 50, "Weight", f"{grams:.3g} g" if grams < 1000 else f"{grams / 1000:.3g} kg", TEXT),
            (0, 0, 30, "Scale", f"1:{size}" if k < 1 else f"{size}:1", TEXT), (0, 30, 16, "Paper", paper, TEXT), (0, 46, 16, "Unit", "mm", TEXT), (0, 62, 50, "Projection", f"{projection} angle", TEXT)]
    for h, at, w, name, value, tall in cell:
        if at:
            s.d.line([(x + at, y + h), (x + at, y + h + 9)], INK, THIN)
        s.text(x + at + 1.5, y + h + 7, name, 1.5, color=GREY)
        while wide(value, tall) > w - 3 - (20 if name == "Projection" else 0) and tall > 1.6:
            tall -= .1
        s.text(x + at + 1.5, y + h + 3, _short(value, tall, w - 3), tall, bold=name == "Part")
    _symbol(s, W - EDGE - 11, y + 4.5, projection)
    if page[1] > 1:
        s.text(W - EDGE - 1.5, y + 34, f"Sheet {page[0]} of {page[1]}", 1.5, "r", color=GREY)
    exact, said = stack.grade(process or "3D print")[0], stack.tolerances(design.data)
    pm = lambda t: f"±{t[0]:g}" if t[0] == t[1] else f"+{t[0]:g}/-{t[1]:g}"
    general = f"{pm(said[part])} mm" if part in said else exact
    lines = [f"Tolerance where none is given: {general}; angles ±{stack.DEGREES:g}°."]
    lines += [f"{key.partition('.')[2]}: {pm(t)}" for key, t in said.items() if key.startswith(part + ".")]
    for fid, path, raw, value, angle in stack.given(design, part):      # those a dimension brings, which has no name in the workshop
        name = ".".join([part, fid, *path])
        if value and not any(name == k or name.startswith(k + ".") for k in said):
            lines.append(f"{name.partition('.')[2]}, {say(value)}: {pm(stack._tolerance(design, part, fid, path, raw, value, angle))}")
    if any(c.thread for c in built.connectors.values()):
        lines.append("Threads: ISO metric, coarse.")
    for f in spec.get("features", []):
        if f["type"] == "gear" and not f.get("off"):
            from ..expr import number
            read = lambda key, d: number(f.get(key, d), design.params)
            extra = "".join(f", {word} {read(key, 0):g}{unit}" for key, word, unit in (("helix", "helix", "°"), ("shift", "profile shift", ""), ("backlash", "backlash", " mm")) if read(key, 0))
            lines.append(f"{f['id']}: involute {f.get('kind', 'spur')} gear, module {read('module', 1):g}, {read('teeth', 0):g} teeth, pressure angle {read('angle', 20):g}°{extra}.")
    if any(f["type"] == "step" for f in spec.get("features", [])):
        lines.append("Shape from " + next(f.get("file", "a STEP file") for f in spec["features"] if f["type"] == "step") + ".")
    room = x - EDGE - 5
    rows = [r for text in [*lines, *notes] for r in _wrapped(text, room)]
    s.text(EDGE + 2.5, top - 3.2, "Notes", 1.9, color=GREY)
    step = min(4.4, (STRIP - 8) / max(len(rows), 1))
    tall = min(2.1, step * .52)
    keep = rows if tall >= 1.3 else rows[:11]
    for i, r in enumerate(keep):
        s.text(EDGE + 2.5, top - 7.6 - i * max(step, 2.5), r if len(keep) == len(rows) or i < 10 else f"and {len(rows) - 10} more lines", max(tall, 1.3))


def _wrapped(text, room, size=2.1) -> list[str]:
    out = [""]
    for w in text.split():
        if out[-1] and wide(f"{out[-1]} {w}", size) > room:
            out.append(w)
        else:
            out[-1] = f"{out[-1]} {w}".strip()
    return out


def _short(text, size, room) -> str:
    if wide(text, size) <= room:
        return text
    while text and wide(text + "...", size) > room:
        text = text[:-1]
    return text.rstrip() + "..."


def _symbol(s: _Sheet, x, y, projection):
    """The cut-off cone that says how the views are turned over."""
    cone, rings = (x - 5, x + 5) if projection == "first" else (x + 5, x - 5)
    s.d.poly([(cone - 3.5, y - 1.3), (cone + 3.5, y - 2.6), (cone + 3.5, y + 2.6), (cone - 3.5, y + 1.3)], None, INK, .25)
    for r in (1.3, 2.6):
        s.d.circle(rings, y, r, None, INK, .25)
    s.d.line([(x - 9.5, y), (x + 9.5, y)], GREY, .12)


def to_svg(d: Drawing) -> str:
    from xml.sax.saxutils import escape
    _, _, W, H = d.extent
    ink = lambda c: "#" + "".join(f"{round(max(0, min(1, v)) * 255):02x}" for v in c[:3])
    pts = lambda o: " ".join(f"{x:.3f},{H - y:.3f}" for x, y in o.pts)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}mm" height="{H:g}mm" viewBox="0 0 {W:g} {H:g}">', f'<rect width="{W:g}" height="{H:g}" fill="#ffffff"/>']
    for o in d.ops:
        paint = f'fill="{ink(o.color) if o.color else "none"}"' + (f' stroke="{ink(o.edge)}" stroke-width="{o.w:g}"' if o.edge else "")
        if o.kind == "line":
            out.append(f'<polyline points="{pts(o)}" fill="none" stroke="{ink(o.color)}" stroke-width="{o.w:g}" stroke-linecap="round" stroke-linejoin="round"/>')
        elif o.kind == "poly":
            out.append(f'<polygon points="{pts(o)}" {paint}/>')
        elif o.kind == "circle":
            out.append(f'<circle cx="{o.pts[0][0]:.3f}" cy="{H - o.pts[0][1]:.3f}" r="{o.r:.3f}" {paint}/>')
        else:
            x, y = o.pts[0]
            turn = f' transform="rotate({-o.rot:g} {x:.3f} {H - y:.3f})"' if o.rot else ""
            anchor = {"l": "start", "c": "middle", "r": "end"}[o.ax]
            out.append(f'<text x="{x:.3f}" y="{H - y:.3f}" dy="{o.size * .5:.3f}" font-family="Helvetica, Arial, sans-serif" font-size="{o.size * 1.35:.3f}" text-anchor="{anchor}" fill="{ink(o.color)}"'
                       f'{" font-weight=" + chr(34) + "bold" + chr(34) if o.bold else ""}{turn}>{escape(o.text)}</text>')
    return "\n".join([*out, "</svg>", ""])


def to_pdf(drawings: list[Drawing], title: str) -> bytes:
    from ..etch import Page, _pdf
    pages = []
    for d in drawings:
        p = Page(*d.extent[2:])
        for o in d.ops:
            tone = o.color or o.edge
            p.ops.append("{:.3f} {:.3f} {:.3f} rg {:.3f} {:.3f} {:.3f} RG".format(*tone[:3], *(o.edge or tone)[:3]))
            if o.kind == "line":
                p.line(o.pts, o.w)
            elif o.kind == "poly" and o.color:
                p.poly(o.pts)
            elif o.kind == "poly":
                p.line([*o.pts, o.pts[0]], o.w)
            elif o.kind == "circle":
                p.ring(*o.pts[0], 2 * o.r, o.w)
            else:
                size = o.size * 1.35
                back = wide(o.text, o.size) / 1.06 * {"l": 0, "c": .5, "r": 1}[o.ax]
                a = math.radians(o.rot)
                c, n = math.cos(a), math.sin(a)
                x, y = o.pts[0][0] - back * c + o.size * .5 * n, o.pts[0][1] - back * n - o.size * .5 * c
                t = o.text.encode("cp1252", "replace").decode("cp1252").replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
                p.ops.append(f"BT /F1 {size:.3f} Tf {c:.6f} {n:.6f} {-n:.6f} {c:.6f} {x:.4f} {y:.4f} Tm ({t}) Tj ET")
        pages.append(p)
    return _pdf(pages, title)


def save(design, part: str, path, paper: str = "A4", projection: str = "first") -> Path:
    """Write the drawing of a part as .pdf, .svg or .png. A PDF holds all its sheets; the others get a file for each, the second one NAME-2."""
    path = Path(path)
    if path.suffix.lower() not in (".pdf", ".svg", ".png"):
        raise CommandError(f"a drawing can be a .pdf, .svg or .png, not {path.suffix or path.name!r}; use dxf for a flat part to cut")
    pages = draw(design, part, paper, projection)
    if path.suffix.lower() == ".pdf":
        path.write_bytes(to_pdf(pages, f"{design.data['name']}: {part}"))
        return path
    from .display import render_png
    for i, d in enumerate(pages, 1):
        to = path if i == 1 else path.with_stem(f"{path.stem}-{i}")
        if path.suffix.lower() == ".svg":
            to.write_text(to_svg(d), encoding="utf-8")
        else:
            render_png(d, to, width=2400, margin=0, flow_time=None)
    return path


def flat(solid):
    """The outline of a part that is the same all the way through its thinnest side, and how thick it is. None if it isn't flat."""
    if len(solid.solids()) != 1:
        return None
    from build123d import Plane
    f = max((f for f in solid.faces() if f.geom_type.name == "PLANE"), key=lambda f: (round(f.area, 3), *(round(v, 6) for v in f.normal_at())), default=None)
    if f is None:
        return None
    z = f.normal_at()
    x = next(a for a in map(np.array, ((1., 0, 0), (0, 1., 0))) if abs(a @ np.array(tuple(z))) < .9)
    plane = Plane(origin=f.center(), x_dir=tuple(x - np.array(tuple(z)) * (x @ np.array(tuple(z)))), z_dir=z)
    size = plane.to_local_coords(solid).bounding_box().size
    thick = size.Z
    if abs(solid.volume - f.area * thick) > 1e-5 * solid.volume or thick > min(size.X, size.Y) + 1e-6:
        return None
    return plane.to_local_coords(f), solid.volume / f.area


def dxf(design, part: str, path) -> float:
    """Write the outline of a flat part at full size, for a laser, water jet or router. Returns how thick the part is."""
    from build123d import ExportDXF, Pos, Unit
    from ..mech.model import part_built
    get(design.data["parts"], part, "part")
    got = flat(part_built(design.data, design.params, part).solid)
    if got is None:
        raise CommandError(f"{part} isn't flat: its outline must be the same all the way through its thinnest side, with no pockets, countersinks or fillets on top. Use the drawing or the STEP file.")
    face, thick = got
    low = face.bounding_box().min
    out = ExportDXF(unit=Unit.MM)
    out.add_layer("CUT")
    out.add_shape((Pos(-low.X, -low.Y, -low.Z) * face).edges(), layer="CUT")
    out.write(str(path))
    return thick


def drawings(design, folder: Path, paper: str = "A4", projection: str = "first") -> list[Path]:
    """A drawing of every part in the assembly that isn't bought, and an outline to cut for each flat one."""
    out, taken = [], set()
    for name in dict.fromkeys(c["part"] for c in design.data["assembly"]["components"].values()):
        spec = design.data["parts"][name]
        if "library" in spec or spec.get("process") == "bought":
            continue
        base = name
        while base.lower() in taken:
            base += "_part"
        taken.add(base.lower())
        try:
            out.append(save(design, name, folder / f"{base}-drawing.pdf", paper, projection))
            dxf(design, name, folder / f"{base}.dxf")
            out.append(folder / f"{base}.dxf")
        except CommandError:
            continue
    return out
