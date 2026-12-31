"""Sections: a part cut open on its drawing, with the cut hatched, on a sheet of their own after the views from outside."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..mech import gdt
from . import frames, sheet

SEEN = {"Y": ("front", "back"), "Z": ("top", "below")}
EACH = 4                # sections on one sheet
WORTH = .05             # of a part's surface, that a curved hollow must have before it is worth a cut


@dataclass
class Cut:
    letter: str
    axis: int
    at: float
    name: str           # the way it is seen: one of sheet.VIEWS

    @property
    def out(self) -> np.ndarray:
        return np.array(sheet.VIEWS[self.name][2], float)


def seen(across: str, flip: bool, third: bool) -> str:
    return (SEEN.get(across) or (("right", "left") if third else ("left", "right")))[bool(flip)]


def wanted(built, spec, params, views, holes, third: bool) -> tuple[list[Cut], list[str]]:
    """The sections a drawing gets: those asked for, or one if something inside shows in none of the views."""
    rows, notes, out = gdt.asked(spec).get("sections"), [], []
    if rows is None:
        if (got := _best(built.solid, views, holes, "YXZ", True)) and (letter := gdt.free_letter(spec)):
            out.append(Cut(letter, got[0], got[1], seen("XYZ"[got[0]], False, third)))
        return out, notes
    for k, row in rows.items():
        try:
            at = gdt.place(built, spec, params, row)
        except (ValueError, KeyError, TypeError) as e:
            notes.append(f"Section {k} can't be drawn: {e}.")
            continue
        i = "XYZ".index(row["across"])
        out.append(Cut(k, i, _best(built.solid, views, holes, row["across"], False)[1] if at is None else at, seen(row["across"], row.get("flip", False), third)))
    return out, notes


def _best(solid, views, holes, axes: str, need: bool) -> tuple[int, float] | None:
    """The axis and place of the cut that shows most of what can't be seen from outside. need: None if there is nothing like that."""
    bb = solid.bounding_box()
    lo, hi = np.array(tuple(bb.min)), np.array(tuple(bb.max))
    hidden = _hidden(solid, views, holes)
    across = lambda h: min(b - a for a, b, w in zip(lo, hi, tuple(h.out)) if abs(w) < .5)
    if need and not hidden and not any(h.bore or h.sink or not h.through and h.d > .5 * across(h) for h in holes):
        return None
    levels, best = sheet._levels(solid), None
    for order, axis in enumerate("XYZ".index(a) for a in axes):
        middle = (lo[axis] + hi[axis]) / 2
        spots = {round(float(c), 4) for c in (middle, *(tuple(h.at)[axis] for h in holes), *((a[axis] + b[axis]) / 2 for a, b, _ in hidden)) if lo[axis] + .05 < c < hi[axis] - .05}
        for c in sorted(spots, key=lambda c: (abs(c - middle), c)):
            score = sum(3 for a, b, way in hidden if a[axis] + 1e-3 < c < b[axis] - 1e-3 and (way is None or abs(way[axis]) < .5))
            score += sum(.5 if h.through and not h.bore and not h.sink else 2 for h in holes if abs(tuple(h.out)[axis]) < 1e-3 and abs(tuple(h.at)[axis] - c) < .01)
            score -= sum(abs(c - k) < .05 for k in levels[axis]) + .1 * order
            if best is None or score > best[0] + 1e-6:
                best = score, axis, c
    return best and best[1:]


def _hidden(solid, views, holes) -> list[tuple]:
    """Faces inside that no view shows: the corners of the box round each, and the way it looks if it is flat."""
    out, total = [], solid.area
    for body in solid.solids():
        for shell in body.shells():
            bb = shell.bounding_box()
            if len(body.shells()) > 1 and bb.diagonal < body.bounding_box().diagonal - 1e-3:
                out.append((tuple(bb.min), tuple(bb.max), None))
    for f in solid.faces():
        kind = f.geom_type.name
        if kind == "CYLINDER" or f.area < (.005 if kind == "PLANE" else WORTH) * total:
            continue
        way = tuple(f.normal_at()) if kind == "PLANE" else None
        if way and (max(map(abs, way)) < 1 - 1e-6 or any(_ends(f, h) for h in holes)):
            continue
        if not any(frames.edge_on(v, f) for v in views):
            bb = f.bounding_box()
            out.append((tuple(bb.min), tuple(bb.max), way))
    return out


def _ends(face, h) -> bool:
    """Whether a flat face is the bottom or a step of a hole, which the words beside the hole tell."""
    off, out = np.array(tuple(face.center())) - tuple(h.at), np.array(tuple(h.out))
    size = face.bounding_box().diagonal / math.sqrt(2)
    return np.linalg.norm(np.cross(off, out)) < .01 and off @ out < .01 and size < max(h.d, (h.bore or (0,))[0], (h.sink or (0,))[0]) + .02


def taken(v, cut: Cut) -> tuple[float, float]:
    """From where to where the arrow and the letter of a cut that runs up and down a view stand."""
    r = np.array(sheet.VIEWS[v.name][0], float)
    at, eye = v.on((cut.at * r[cut.axis], 0))[0], cut.out @ r
    return at + min(-1.5, eye * 9.5), at + max(1.5, eye * 9.5)


def mark(s, views, cut: Cut):
    """The line on another view that says where a section is cut, with arrows that point the way it is seen."""
    v = views["front" if cut.axis != 1 else "top"]
    r, u, _ = (np.array(x, float) for x in sheet.VIEWS[v.name])
    eye = np.array([cut.out @ r, cut.out @ u])
    i = int(abs(eye[1]) > .5)       # the cut runs along this axis of the paper: 0 up and down, 1 across
    at = v.on((cut.at * (r[cut.axis] + u[cut.axis]),) * 2)[i]
    lo, hi = v.frame[1 - i], v.frame[3 - i]
    put = lambda along: np.array([at, along]) if i == 0 else np.array([along, at])
    s.line([put(lo - 2), put(hi + 2)], dash=(7, 1.2, .8, 1.2))
    for edge, way in ((lo, -1), (hi, 1)):
        far, tail = next(((f, t) for t in (5, 7, 9, 12, 15) for f in (5.5, 4.5, 6.5, 8, 10, 12, 14, 3.5) if _free(s, put(edge + way * f), eye, t, put(edge + way * 2))), (5.5, 5))
        end = put(edge + way * far)
        s.line([put(edge + way * 2), end], .5)
        s.line([end + eye * tail, end], .25)
        s.arrow(tuple(end), tuple(-eye), 2.8)
        s.text(*(end + eye * (tail + 2.3)), cut.letter, 3, "c", bold=True)


def _free(s, end, eye, tail, start) -> bool:
    x, y = end + eye * (tail + 2.3)
    letter = x - 1.6, y - 2, x + 1.6, y + 2
    if any(letter[0] < q[2] and q[0] < letter[2] and letter[1] < q[3] and q[1] < letter[3] for q in s.boxes) or any(sheet._crosses(*g, letter) for g in s.lines):
        return False
    return not any(sheet._crosses(a, b, (q[0] - .6, q[1] - .6, q[2] + .6, q[3] + .6)) for a, b in ((start, end), (end, end + eye * tail)) for q in s.boxes)


def halves(solid, cut: Cut):
    """What is left behind the cut, and the faces the cut makes."""
    from build123d import Compound, Keep, Plane, Vector
    out = cut.out
    plane = Plane(origin=Vector(*(np.abs(out) * cut.at)), z_dir=Vector(*out))
    level = float(np.abs(out) * cut.at @ out)

    def side(keep):
        got = solid.split(plane, keep=keep)
        return Compound(list(got)) if isinstance(got, list) else got        # a list when the cut leaves several pieces

    def lying(body, way):
        return [f for f in (body.faces() if body else []) if f.is_planar and np.array(tuple(f.normal_at())) @ out * way > 1 - 1e-6 and abs(np.array(tuple(f.center())) @ out - level) < 1e-4]
    rest = side(Keep.BOTTOM)
    faces = lying(rest, 1)
    if any(abs(k - cut.at) < 1e-3 for k in sheet._levels(solid)[cut.axis]):      # a face of the part lies in the cut, and only what goes on in front of it was cut
        front = lying(side(Keep.TOP), -1)
        faces = [f for a in faces for b in front if (got := a & b) for f in got.faces() if f.area > 1e-4]
    if not faces:
        raise ValueError("the cut goes through nothing")
    return rest, faces


def outline(v, face, inside: bool = False) -> list[tuple]:
    """The edges of a cut face as short straight pieces, in the view's own directions. inside: those with material on both sides instead, such as where a post just touches a wall."""
    rows = []
    for e in face.edges():
        if (e.wrapped.Orientation().name in ("TopAbs_INTERNAL", "TopAbs_EXTERNAL")) != inside:
            continue
        n = 1 if e.geom_type.name == "LINE" else 48
        pts = [v.flat(tuple(p)) for p in e.positions([i / n for i in range(n + 1)])]
        rows += zip(pts, pts[1:])
    return rows


def _off(p, a, b) -> float:
    """How far a point is from a straight piece."""
    p, a, d = np.array(p), np.array(a), np.subtract(b, a)
    return float(np.linalg.norm(p - a - d * np.clip((p - a) @ d / max(d @ d, 1e-12), 0, 1)))


def hatch(rows, gap: float) -> list[tuple]:
    """Lines at 45° inside an outline, this far apart."""
    c = math.sqrt(.5)
    turned = [[((x + y) * c, (y - x) * c) for x, y in row] for row in rows]
    ys = [p[1] for row in turned for p in row]
    out = []
    for k in range(math.floor(min(ys) / gap), math.ceil(max(ys) / gap) + 1):
        y = (k + .4142) * gap
        xs = sorted(a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) for a, b in turned if (a[1] > y) != (b[1] > y))
        out += [(((x0 - y) * c, (x0 + y) * c), ((x1 - y) * c, (x1 + y) * c)) for x0, x1 in zip(xs[::2], xs[1::2]) if x1 - x0 > .05]
    return out


def pages(solid, cuts: list[Cut], holes, pins, threads, asked, W, H) -> tuple[list[tuple], list[str]]:
    """The sheets with the sections, each with its scale, and what has to be said about those that couldn't be drawn."""
    ready, notes, out = [], [], []
    for cut in cuts:
        try:
            rest, faces = halves(solid, cut)
            v = sheet.look(rest, cut.name)
        except Exception as e:      # the CAD kernel raises many kinds
            notes.append(f"Section {cut.letter} can't be drawn: {e if isinstance(e, ValueError) else 'the CAD kernel could not cut the part there'}.")
            continue
        v.behind = []
        ready.append((cut, v, faces))
    for group in (ready[i:i + EACH] for i in range(0, len(ready), EACH)):
        across, down = 1 if len(group) == 1 else 2, 1 + (len(group) > 2)
        w, h = (W - 2 * sheet.EDGE) / across, (H - 2 * sheet.EDGE - sheet.STRIP) / down
        fits = lambda k: all((v.box[2] - v.box[0]) * k <= w - sheet.LEFT - sheet.RIGHT - 16 and (v.box[3] - v.box[1]) * k <= h - sheet.BELOW - sheet.ABOVE - 6 for _, v, _ in group)
        k = next(filter(fits, sheet.SCALES), sheet.SCALES[-1])
        s = sheet._Sheet(sheet.Drawing(unit=sheet.TEXT, extent=(0, 0, W, H)))
        rooms, views = [], []
        for n, (cut, v, faces) in enumerate(group):
            x, y = sheet.EDGE + w * (n % across), H - sheet.EDGE - h * (n // across + 1)
            v.k = k
            v.at = (x + (w + sheet.LEFT - sheet.RIGHT) / 2 - (v.box[0] + v.box[2]) / 2 * k, y + (h + sheet.BELOW + 5 - sheet.ABOVE) / 2 - (v.box[1] + v.box[3]) / 2 * k)
            s.text(x + w / 2, y + 3.4, f"{cut.letter}-{cut.letter}", 3.4, "c", bold=True)
            _draw(s, cut, v, faces, holes, pins, threads)
            rooms.append((x + 1, y + 7, x + w - 1, y + h - 1))
            views.append(v)
        for (cut, v, faces) in group:
            _sizes(s, cut, v, faces, solid, holes, pins, asked)
        frames.on_faces(s, views, rooms, asked)
        out.append((s, k))
    return out, notes


def _draw(s, cut, v, faces, holes, pins, threads):
    seams = [piece for f in faces for piece in outline(v, f, inside=True)]
    for row in v.seen:
        if not any(all(_off(p, a, b) < 1e-3 for p in row) for a, b in seams):
            s.line([v.on(p) for p in row], sheet.THICK)
    rows = [outline(v, f) for f in faces]
    around = sum(math.dist(a, b) for row in rows for a, b in row)
    gap = max(1.0, min(3.0, 1.2 * sum(f.area for f in faces) / around * v.k))       # closer together where walls are thin
    for row in rows:
        for a, b in hatch([[v.on(p) for p in piece] for piece in row], gap):
            s.line([a, b], .13)
    for h in [*holes, *pins]:
        at, back, out = (np.array(tuple(p)) for p in (h.at, h.back, h.out))
        if abs(out[cut.axis]) > 1e-3 or abs(at[cut.axis] - cut.at) > .01:
            continue
        s.line([v.on(v.flat(p)) for p in (at + out * 2 / v.k, back - out * 2 / v.k)], color=sheet.GREY, dash=(4, .8, .8, .8))
        if name := sheet._thread_at(threads, h):
            side = np.cross(out, cut.out) * float(name[1:]) / 2
            for q in (side, -side):
                s.line([v.on(v.flat(p + q)) for p in (at, back)], .18)


def _sizes(s, cut, v, faces, solid, holes, pins, asked):
    """How thick walls and floors are where they are cut. Sizes that the first sheet gives as well are in brackets."""
    bb = solid.bounding_box()
    lo, hi = tuple(bb.min), tuple(bb.max)
    x0, y0, x1, y1 = v.frame
    straight = [(a, b) for f in faces for e in f.edges() if e.geom_type.name == "LINE" for a, b in [(v.flat(tuple(e.position_at(0))), v.flat(tuple(e.position_at(1))))]]
    for i in (0, 1):
        way = np.array(sheet.VIEWS[v.name][i], float)
        ax = int(np.argmax(np.abs(way)))
        s.size((x0, y0), (x1, y0) if i == 0 else (x0, y1), 7, f"({'Ø' if asked.turned - {ax} else ''}{sheet.say(hi[ax] - lo[ax])})", vertical=i == 1)
        of_holes = {round(q, 2) for h in [*holes, *pins] for q in _round_places(h, v, i, way, h in pins)}
        found = {round(a[i], 3) for a, b in straight if abs(a[i] - b[i]) < 1e-4 and abs(a[1 - i] - b[1 - i]) > .05}
        base = asked.base.get(ax, lo[ax]) * way[ax]
        inner = {m for m in found if v.box[i] + .02 < m < v.box[i + 2] - .02 and round(m, 2) not in of_holes and abs(m - base) > .02}
        if not inner:
            continue
        far = v.box[3 - i] + 1 / v.k
        for most in (len(inner), 12, 6):
            keep = sorted(inner)[:most]
            text = lambda m: "0" if abs(m - base) < 1e-3 else f"({sheet.say(abs(m - base))})" if (ax, round(m * way[ax], 2) + 0.0) in asked.given else sheet.say(abs(m - base))
            if put := sheet._places(s, v, {**{m: far for m in keep}, base: far}, i == 0, text):
                s.said += [sheet.Said("place", (ax, base * way[ax], m * way[ax], []), put[m]) for m in keep if not text(m).startswith("(")]
                break


def _round_places(h, v, i, way, pin: bool) -> list[float]:
    """Where the walls and the bottom of a hole or pin are, which the words beside it tell."""
    c, out = v.flat(tuple(h.at))[i], float(np.array(tuple(h.out)) @ way)
    if abs(out) > 1 - 1e-6:
        return [] if pin else [v.flat(tuple(h.back))[i], *([c - out * h.bore[1]] if h.bore else []), *([c - out * h.seat] if h.seat else [])]
    return [c + side * d / 2 for side in (-1, 1) for d in (h.d, *((h.bore or ())[:1]), *((h.sink or ())[:1]))]
