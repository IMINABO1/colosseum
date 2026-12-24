"""The board as a PDF to print at actual size and etch at home: one page of copper for each side, then the holes."""
from __future__ import annotations

import itertools
import math
import textwrap
from collections import defaultdict
from pathlib import Path

import numpy as np

from .elec.board import LAYERS, _boxes, distance

MM = 72 / 25.4
SHORT, LONG, EDGE = 210.0, 279.4, 12.0   # as narrow as A4 and as short as US Letter, so either paper holds it
AROUND = 9.0                             # room outside the board for the corner marks and the side's name
CENTRE = .5                              # bare spot in a pad that keeps the drill bit from wandering


class Page:
    """One page of drawing in millimetres, y up."""

    def __init__(self, w: float, h: float):
        self.w, self.h, self.ops = w, h, [f"{MM:.6f} 0 0 {MM:.6f} 0 0 cm 1 J 1 j"]

    def grey(self, v):
        self.ops.append(f"{v:g} g {v:g} G")

    def poly(self, pts):
        self.ops.append(" ".join(f"{x:.4f} {y:.4f} {'l' if k else 'm'}" for k, (x, y) in enumerate(pts)) + " h f")

    def line(self, pts, w):
        self.ops.append(f"{w:.4f} w " + " ".join(f"{x:.4f} {y:.4f} {'l' if k else 'm'}" for k, (x, y) in enumerate(pts)) + " S")

    def dot(self, x, y, d):
        r, k = d / 2, d / 2 * .5522847
        arcs = [(x + r, y + k, x + k, y + r, x, y + r), (x - k, y + r, x - r, y + k, x - r, y), (x - r, y - k, x - k, y - r, x, y - r), (x + k, y - r, x + r, y - k, x + r, y)]
        self.ops.append(f"{x + r:.4f} {y:.4f} m " + " ".join(" ".join(f"{v:.4f}" for v in a) + " c" for a in arcs) + " f")

    def ring(self, x, y, d, w):
        self.line([(x + d / 2 * math.cos(k * math.pi / 24), y + d / 2 * math.sin(k * math.pi / 24)) for k in range(49)], w)

    def text(self, x, y, s, size=3.2, mirror=False):
        s = s.replace("Ω", "ohm").encode("cp1252", "replace").decode("cp1252")
        s = s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        self.ops.append(f"BT /F1 {size:g} Tf {-1 if mirror else 1} 0 0 1 {x:.4f} {y:.4f} Tm ({s}) Tj ET")


def _pdf(pages: list[Page], title: str) -> bytes:
    kids = " ".join(f"{4 + 2 * k} 0 R" for k in range(len(pages)))
    title = title.encode("ascii", "replace").decode().replace("\\", "").replace("(", "").replace(")", "")
    objs = [b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
            f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    for k, p in enumerate(pages):
        body = "\n".join(p.ops).encode("cp1252")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {p.w * MM:.4f} {p.h * MM:.4f}] /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * k} 0 R >>".encode())
        objs.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(body), body))
    objs.append(f"<< /Title ({title}) /Producer (Atlas) >>".encode())
    out, at = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for n, o in enumerate(objs, 1):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (n, o)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at)
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, len(objs), xref)
    return bytes(out)


def _paper(b) -> tuple[float, float]:
    x0, y0, x1, y1 = b.bounds
    w, h = x1 - x0 + 2 * (AROUND + EDGE), y1 - y0 + 2 * (AROUND + EDGE) + 32
    if w <= SHORT and h <= LONG:
        return SHORT, LONG
    if w <= LONG and h <= SHORT:
        return LONG, SHORT
    return max(w, SHORT), max(h, LONG)


def sides(b) -> list[str]:
    """The layers that need etching. Pads alone on a side join nothing."""
    out = [s for s in LAYERS if s in b.pours or any(s in i.layers and (i.kind == "track" or i.kind == "pad" and not i.drill) for i in b.items)]
    return out or ["bottom"]


def solder_on_top(b) -> list[str]:
    """Leads that join copper on both sides. A home-made hole has no metal in it, so the solder has to do it."""
    top = [i for i in b.items if i.layers == ("top",)]
    out = set()
    for p in b.items:
        if p.kind != "pad" or not p.drill or not p.net:
            continue
        joined = any(t.net == p.net and _boxes(p.box, t.box, .01) and distance(p, t) <= .001 for t in top)
        if not joined and "top" in b.pours and b.pours["top"][0] == p.net:
            s, near = b.near(p, .05)
            joined = bool((b.pours["top"][1][s] & near).any())
        if joined:
            out.add(p.id)
    return sorted(out)


def finest(b) -> tuple[float | None, float | None]:
    """The thinnest track and the smallest gap between different nets, up to 1 mm."""
    track = min((2 * i.r for i in b.items if i.kind == "track"), default=None)
    gap = None
    for x, y in itertools.combinations(b.items, 2):
        if (x.net is None or x.net != y.net) and x.id != y.id and set(x.layers) & set(y.layers) and _boxes(x.box, y.box, 1.0 if gap is None else gap):
            d = distance(x, y)
            gap = d if d < (1.0 if gap is None else gap) else gap
    return track, gap


def _fill(b, side: str):
    """The poured copper without its loose islands: small ones lift off in the acid and land across two pins."""
    net, mask, pieces = b.pours[side]
    joined = set()
    for i in b.items:
        if i.net == net and side in i.layers:
            s, near = b.near(i, .05)
            joined.update(np.unique(pieces[s][near]).tolist())
    return mask & np.isin(pieces, list(joined - {0}))


def _marks(b):
    """Crosses outside the corners, for lining up the two sides."""
    x0, y0, x1, y1 = b.bounds
    return [(x, y) for x in (x0 - 5, x1 + 5) for y in (y0 - 5, y1 + 5)]


def _copper(b, side: str, name: str) -> Page:
    from .draw.board2d import _runs
    p = Page(*_paper(b))
    x0, y0, x1, y1 = b.bounds
    # The print is turned over onto the copper, so the top is drawn mirrored and the bottom as seen through the board.
    f, cx, cy = -1 if side == "top" else 1, p.w / 2, (p.h - 32) / 2 + 10
    at = lambda x, y: (cx + f * (x - (x0 + x1) / 2), cy + y - (y0 + y1) / 2)
    p.grey(0)
    if side in b.pours:
        g, lap = b.rules["grid"], .01
        for i0, i1, j0, j1 in _runs(_fill(b, side)):
            xa, xb, ya, yb = x0 + (i0 - .5) * g - lap, x0 + (i1 + .5) * g + lap, y0 + (j0 - .5) * g - lap, y0 + (j1 + .5) * g + lap
            p.poly([at(xa, ya), at(xb, ya), at(xb, yb), at(xa, yb)])
    copper = [i for i in b.items if side in i.layers]
    for i in copper:
        if len(i.pts) == 1:
            p.dot(*at(*i.pts[0]), 2 * i.r)
        elif len(i.pts) == 2:
            p.line([at(*q) for q in i.pts], 2 * i.r)
        else:
            p.poly([at(*q) for q in i.outline()])
    p.line([at(*q) for q in [*b.outline, b.outline[0]]], .2)
    for h in b.holes:
        x, y = at(*h["at"])
        p.ring(x, y, max(h["d"] - .4, .3), .2)
        p.line([(x - .6, y), (x + .6, y)], .2)
        p.line([(x, y - .6), (x, y + .6)], .2)
    for m in _marks(b):
        x, y = at(*m)
        p.line([(x - 2, y), (x + 2, y)], .2)
        p.line([(x, y - 2), (x, y + 2)], .2)
    word = side.upper()
    x, y = at((x0 + x1) / 2, y1 + 4)
    p.text(x + 5, y, word, 3.5, mirror=True)
    p.grey(1)
    for i in copper:
        if i.drill:
            p.dot(*at(*i.center), min(CENTRE, i.drill * .7))
    p.grey(0)
    top = p.h - EDGE - 3
    p.text(EDGE, top, f"{name}: {side} copper", 4.5)
    p.text(EDGE, top - 6, "Print at 100% (actual size). Lay the printed side against the copper; don't mirror it again.")
    p.text(EDGE, top - 11, f"\"{word}\" reads backwards here and the right way round once it's on the copper.")
    p.line([(EDGE, EDGE), (EDGE + 50, EDGE)], .2)
    for x in (EDGE, EDGE + 50):
        p.line([(x, EDGE - 1.5), (x, EDGE + 1.5)], .2)
    p.text(EDGE + 53, EDGE - 1, f"This line must measure 50 mm. The board is {x1 - x0:g} x {y1 - y0:g} mm.")
    return p


def _holes(b, name: str, used: list[str]) -> list[Page]:
    p = Page(*_paper(b))
    x0, y0, x1, y1 = b.bounds
    top = p.h - EDGE - 3
    p.text(EDGE, top, f"{name}: holes, seen from the top", 4.5)
    p.text(EDGE, top - 6, "For looking at, not for etching. The letter by each hole is its drill in the table.")
    drills = defaultdict(set)
    for i in b.items:
        if i.drill:
            drills[round(i.drill, 2)].add((i.center, i.kind))
    for h in b.holes:
        drills[round(h["d"], 2)].add((tuple(h["at"]), "mount"))
    cx, y_top = p.w / 2, top - 14
    at = lambda x, y: (cx + x - (x0 + x1) / 2, y_top + y - y1)
    p.line([at(*q) for q in [*b.outline, b.outline[0]]], .2)
    rows = []
    for k, d in enumerate(sorted(drills)):
        letter = chr(65 + k % 26) + (str(k // 26) if k > 25 else "")
        kinds = [kind for _, kind in drills[d]]
        what = [f"{kinds.count(q)} {t}" for q, t in (("pad", "for leads"), ("hole", "for holding a part, with no copper"), ("via", "joining the two sides"), ("mount", "for mounting screws")) if q in kinds]
        rows.append(f"{letter}   {d:g} mm   {len(kinds)} holes: {', '.join(what)}")
        for (x, y), kind in drills[d]:
            q = at(x, y)
            p.ring(*q, d, .15)
            if kind == "via":
                p.dot(*q, d * .5)
            p.text(q[0] + d / 2 + .15, q[1] + .1, letter, 1.6)
    vias = [i for i in b.items if i.kind == "via"]
    notes = []
    if len(used) == 2:
        notes.append("Two sides: etch one, drill the corner crosses or two pads right through, and line the second side up on those holes.")
        if vias:
            notes.append(f"Joining holes (filled above), {len(vias)}: put a bare wire through each and solder it on both sides.")
        if both := solder_on_top(b):
            notes.append(f"Solder these leads on the top as well, because the bare hole joins nothing: {', '.join(both)}. Leave a part standing off the board if its body covers them.")
    else:
        notes.append(f"Only the {used[0]} has copper to etch.")
    track, gap = finest(b)
    fine = [f"thinnest track {track:.2f} mm"] * (track is not None) + [f"smallest gap {gap:.2f} mm"] * (gap is not None)
    if fine:
        s = f"Finest copper: {', '.join(fine)}."
        if (track or 1) < .4 or (gap or 1) < .295:
            s += " That is hard to etch at home. Ask the assistant to set this board up for home etching and route it again."
        notes.append(s)
    pages, y = [p], at(0, y0)[1] - 8
    for s in [*rows, "", *(w for n in notes for w in [*textwrap.wrap(n, 98), ""])]:
        if y < EDGE:
            pages.append(Page(p.w, p.h))
            y = p.h - EDGE - 3
        if s:
            pages[-1].text(EDGE, y, s)
        y -= 5 if s else 2
    return pages


def sheet(b, name: str, path: Path) -> Path:
    used = sides(b)
    path.write_bytes(_pdf([*(_copper(b, s, name) for s in used), *_holes(b, name, used)], name))
    return path
