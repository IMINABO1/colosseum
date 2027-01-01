"""The circuit board as a layout: copper by layer, pads, silkscreen, unrouted links and rule marks."""
from __future__ import annotations

import math

from .display import Drawing, Flow, fade, mix, rgb
from .marks import RED, badge

TOP, BOTTOM, HOLE, EDGE, SILK, PAD, VIA = map(rgb, ("#c8342f", "#3f66d6", "#0c0f14", "#d8c84a", "#d9dcc9", "#c9a227", "#b9bcc4"))
COLOR = {"top": TOP, "bottom": BOTTOM, **dict(zip(("in1", "in2", "in3", "in4"), map(rgb, ("#3f9e5a", "#a35bd0", "#2fa7ad", "#cf7a30"))))}
UNDER = rgb("#8f9fcf")
LABELS = 5


def draw(board, report=None, layers=None, selected=(), title="", refs=True) -> Drawing:
    """layers: the copper to show, all of it if left out. Parts underneath are drawn as if the board were clear, and only when the bottom is shown."""
    d = Drawing(bg=rgb("#0b0e13"), grid=rgb("#171c24"), unit=2.0)
    if not board.exists:
        for y, line in ((1.6, "No board yet."), (-1.6, "Press + Board above, or ask for one.")):
            d.text(0, y, line, 2.0, rgb("#8b94a3"), "c")
        d.extent = (-20, -8, 20, 8)
        return d
    layers = [z for z in board.layers if layers is None or z in layers]
    d.poly(board.outline, rgb("#10151d"), None)
    bx0, by0, bx1, by1 = board.bounds
    d.extent = (bx0 - 6, by0 - 6, bx1 + 4, by1 + 5)
    x0, y0, _, _ = board.bounds
    g = board.rules["grid"]
    for layer in reversed(layers):
        if layer in board.pours:
            for i0, i1, j0, j1 in _runs(board.pours[layer][1]):
                d.poly([(x0 + (i0 - .5) * g, y0 + (j0 - .5) * g), (x0 + (i1 + .5) * g, y0 + (j0 - .5) * g), (x0 + (i1 + .5) * g, y0 + (j1 + .5) * g), (x0 + (i0 - .5) * g, y0 + (j1 + .5) * g)],
                       mix(rgb("#10151d"), COLOR[layer], .38))
    under = [it for it in board.items if it.layers == ("bottom",) and it.kind == "pad"] if "bottom" in layers else []
    for layer in reversed(layers):
        if layer != "bottom":
            _pads(d, under)
            under = []
        for it in board.items:
            if it.kind == "track" and layer in it.layers:
                sel = f"track:{it.id}" in selected or f"net:{it.net}" in selected
                d.line(it.pts, mix(COLOR[layer], (1, 1, 1), .45) if sel else fade(COLOR[layer], .92), 2 * it.r)
                d.hit(f"track:{it.id}", "line", it.pts, 2)
    _pads(d, under)
    _pads(d, [it for it in board.items if it.kind != "track" and set(layers) & set(it.layers) and (it.layers != ("bottom",) or it.kind != "pad")])
    for h in board.holes:
        d.circle(*h["at"], h["d"] / 2, HOLE, EDGE, .12)
    shown = [r for r in board.parts if board.side(r) == "bottom" and "bottom" in layers] + [r for r in board.parts if board.side(r) == "top"]
    names = []
    for ref in shown:
        fp, sel = board.parts[ref], f"part:{ref}" in selected
        c = rgb("#ffffff") if sel else SILK if board.side(ref) == "top" else UNDER
        for s in fp.silk:
            if s[0] == "line":
                d.line([board.world(ref, *p) for p in s[1]], c, .13)
            else:
                d.circle(*board.world(ref, s[1], s[2]), s[3], None, c, .13)
        if fp.court == (0, 0, 0, 0):
            continue
        cx0, cy0, cx1, cy1 = board.court(ref)
        if sel:
            d.rect(cx0, cy0, cx1 - cx0, cy1 - cy0, fade(rgb("#2f7cf6"), .2), rgb("#6aa2ff"), .1)
        d.hit(f"part:{ref}", "box", [(cx0, cy0), (cx1, cy1)], 1)
        if refs:
            names.append((sel, (cx0 + cx1) / 2, cy1 + .25, ref, c))
    for _, x, y, ref, c in sorted(names, key=lambda n: not n[0]):       # where they are in each other's way, the first one stays
        d.text(x, y, ref, 1.0, c, "c", "b", name=True)
    d.line([*board.outline, board.outline[0]], EDGE, .15)
    for _, a, b in board.missing():
        d.line([a.center, b.center], fade(rgb("#ffffff"), .75), .06)
    if report:
        _marks(d, board, [f for f in report.findings if f.domain == "board" and f.where.get("point") and not f.waived and f.rule != "P03"])
    c = rgb("#8b94a3")
    _dim(d, (bx0, by0 - 3.5), (bx1, by0 - 3.5), f"{bx1 - bx0:.2f}", c)
    _dim(d, (bx0 - 3.5, by0), (bx0 - 3.5, by1), f"{by1 - by0:.2f}", c)
    if title:
        d.text(bx0, by1 + 2.2, title, 1.4, rgb("#e6e9ee"), "l", "b", bold=True)
    return d


def _pads(d, items):
    for it in items:
        if it.kind == "hole":
            d.circle(*it.center, it.r, HOLE, EDGE, .12)
            continue
        c = VIA if it.kind == "via" else PAD if it.drill else COLOR[it.layers[0]]
        if len(it.pts) == 1:
            d.circle(*it.pts[0], it.r, c)
        else:
            d.poly(it.outline(), c)
        cx, cy = it.center
        if it.drill:
            d.circle(cx, cy, it.drill / 2, HOLE)
        b = it.box
        if it.kind == "pad":
            d.hit(f"pad:{it.id}", "box", [b[:2], b[2:]], 3)
            name, w = it.id.split(".")[-1], b[2] - b[0]
            size = min(.55, w / max(len(name), 1.6) * .95, (b[3] - b[1]) * .42)
            if size > .2:
                d.text(cx, cy, name, size, (1, 1, 1, .95), "c")
        else:
            d.hit(f"track:{it.id}", "point", [it.center], 3)


def _marks(d, board, findings):
    """A ring at every place, and one label for each finding, where no other label is. After a few the rings say enough."""
    size, taken, white = .8, [], (1, 1, 1, 1)
    bx0, by0, bx1, _ = board.bounds
    under = by0 - 6.3
    for k, f in enumerate(findings):
        at = f.where.get("points") or [f.where["point"]]
        d.pulse = True
        for it in board.items:
            if it.id in f.where.get("tracks", ()):
                d.line(it.pts, RED, 2 * it.r)
        for x, y in at:
            d.circle(x, y, .45, None, white if len(at) > 1 else RED, .09)
        d.pulse = False
        if k >= LABELS:
            continue
        text = f.title + (f" in {n} place{'s' * (n != 1)}" if (n := f.where.get("places")) else "")
        if len(at) > 1:     # it would cover the very places it is about
            badge(d, (bx0 + bx1) / 2, under, text, RED, size)
            under -= size * 2.3
            continue
        x, y = at[0]
        half, y0 = len(text) * size * .3 + size, y
        y += 2.2
        while any(abs(x - a) < half + h and abs(y - b) < size * 2.2 for a, b, h in taken):
            y += size * 2.3
        taken.append((x, y, half))
        d.line([(x, y0 + .45), (x, y - size)], RED, .1)
        badge(d, x, y, text, RED, size)


def _dim(d, a, b, text, c):
    d.line([a, b], c, .08)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for p, s in ((a, 1), (b, -1)):
        d.line([(p[0] + s * math.cos(ang + t) * 1.1, p[1] + s * math.sin(ang + t) * 1.1) for t in (.3,)] + [p] + [(p[0] + s * math.cos(ang - .3) * 1.1, p[1] + s * math.sin(ang - .3) * 1.1)], c, .08)
    v = abs(math.sin(ang)) > .5
    d.text((a[0] + b[0]) / 2 - (1.0 if v else 0), (a[1] + b[1]) / 2 - (0 if v else 1.0), text, 1.0, c, "c", "c", rot=90 if v else 0)


def _runs(mask):
    """Cover a mask with rectangles: runs along y, merged while neighbouring columns match."""
    import numpy as np
    out, open_ = [], {}
    for i in range(mask.shape[0] + 1):
        runs = set()
        if i < mask.shape[0]:
            e = np.flatnonzero(np.diff(np.concatenate([[0], mask[i].astype(np.int8), [0]])))
            runs = {(int(a), int(b) - 1) for a, b in zip(e[::2], e[1::2])}
        for r in list(open_):
            if r not in runs:
                out.append((open_.pop(r), i - 1, *r))
        for r in runs:
            open_.setdefault(r, i)
    return out
