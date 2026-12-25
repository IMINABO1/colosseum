"""The drawing board as a drawing: a page for each option, two to a row, with what is on it."""
from __future__ import annotations

import math

from ..pad import TALL, WIDE, bounds, lines_of, outline, path, shown, sliders
from .display import Drawing, fade, mix, rgb, soften

COLORS = {"ink": rgb("#1f2937"), "grey": rgb("#7b8494"), "blue": rgb("#2563c9"), "green": rgb("#16835a"), "amber": rgb("#b86e00"), "red": rgb("#c8322b"), "purple": rgb("#6d4bc4")}
DESK, PAPER, EDGE = rgb("#e9ebef"), rgb("#ffffff"), rgb("#c3c8d1")
INK, SOFT, PICK = rgb("#1f2937"), rgb("#6b7280"), rgb("#2f7cf6")
ACROSS, STEP_X, STEP_Y = 2, WIDE + 14, TALL + 34
LINE = .6
ROW, TRACK = 8, (26, 56)        # sliders are two to a row under their page; where the track is, from the left of a slider


def places(data: dict) -> dict[str, tuple[float, float]]:
    """The bottom left corner of each option's page."""
    out, y, keys = {}, 0, list(data["options"])
    for i in range(0, len(keys), ACROSS):
        for j, k in enumerate(keys[i:i + ACROSS]):
            out[k] = j * STEP_X, y
        y -= STEP_Y + max(under(data, k) for k in keys[i:i + ACROSS])
    return out


def under(data: dict, option: str) -> float:
    """The room a page's sliders take below it."""
    return math.ceil(len(sliders(data, option)) / 2) * ROW


def track(data: dict, option: str, name: str) -> tuple[float, float, float]:
    """Where a slider's knob goes: from x, to x, and its height."""
    x, y = places(data)[option]
    i = list(sliders(data, option)).index(name)
    x += i % 2 * 84
    return x + TRACK[0], x + TRACK[1], y - 5 - i // 2 * ROW


def _slider(d: Drawing, data: dict, option: str, name: str, picked: bool):
    s, (a, b, y) = sliders(data, option)[name], track(data, option, name)
    left, at = a - TRACK[0], a + (b - a) * (s["value"] - s["least"]) / (s["most"] - s["least"])
    if picked:
        d.rect(left - 1, y - ROW / 2 + .4, 78, ROW - .8, fade(PICK, .12), PICK, .35)
    d.text(left, y, _cut(name.replace("_", " "), TRACK[0] - 2, 3), 3, INK)
    d.line([(a, y), (b, y)], EDGE, .8)
    d.line([(a, y), (at, y)], PICK, .8)
    d.circle(at, y, 1.7, PAPER, PICK, .6)
    d.text(b + 3.5, y, f"{round(s['value'], 3):g}{' ' if s['unit'][:1].isalpha() else ''}{s['unit']}", 3, INK)
    d.hit(f"slider:{option}.{name}", "box", [(left - 1, y - ROW / 2), (left + 77, y + ROW / 2)])


def page_at(data: dict, x: float, y: float) -> str | None:
    return next((k for k, (px, py) in places(data).items() if px <= x <= px + WIDE and py <= y <= py + TALL), None)


def arrow_head(tip, before, size=3.2):
    long = math.dist(tip, before) or 1
    ux, uy = (tip[0] - before[0]) / long, (tip[1] - before[1]) / long
    back = tip[0] - ux * size, tip[1] - uy * size
    return [tip, (back[0] - uy * size * .42, back[1] + ux * size * .42), (back[0] + uy * size * .42, back[1] - ux * size * .42)]


def _words(d: Drawing, rows, x, y, high, color, ax="c"):
    """Rows of text around a middle height."""
    for i, row in enumerate(rows):
        d.text(x, y + ((len(rows) - 1) / 2 - i) * 1.7 * high, row, high, color, ax)


def _shape(d: Drawing, data: dict, key: str, s: dict, at, picked: bool):
    move = lambda pts: [(x + at[0], y + at[1]) for x, y in pts]
    color, tag, kind = COLORS[s["color"]], f"sketch:{key}", s["kind"]
    if kind in ("pen", "line", "arrow"):
        pts = move(path(data, s) if kind != "pen" else s["pts"])
        line = soften(pts, 1.5) if kind == "pen" else pts
        if picked:
            d.line(line, fade(PICK, .3), LINE * 4)
        if kind == "arrow":
            head = arrow_head(pts[-1], pts[-2])
            stop = (head[1][0] + head[2][0]) / 2, (head[1][1] + head[2][1]) / 2
            d.line([*pts[:-1], stop], color, LINE)
            d.poly(head, color)
        else:
            d.line(line, color, LINE)
        d.hit(tag, "line", pts, 1)
        if s["text"]:
            a, b = pts[(len(pts) - 1) // 2], pts[(len(pts) - 1) // 2 + 1]
            x, y, high = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(s["high"], 3.4)
            rows = lines_of(s["text"], 48, high)
            w, h = max(map(len, rows)) * .72 * high + 2, len(rows) * 1.7 * high + .6
            d.rect(x - w / 2, y - h / 2, w, h, fade(PAPER, .92))
            _words(d, rows, x, y, high, color)
        return
    ring = move(outline(s))
    x0, y0, x1, y1 = bounds(s)
    x0, y0, x1, y1 = x0 + at[0], y0 + at[1], x1 + at[0], y1 + at[1]
    if kind == "text":
        if picked:
            d.rect(x0 - 1, y0 - 1, x1 - x0 + 2, y1 - y0 + 2, fade(PICK, .12), PICK, .35)
        _words(d, lines_of(s["text"], WIDE - s["pts"][0][0], s["high"]), x0, (y0 + y1) / 2, s["high"], color, "l")
    else:
        if picked:
            d.line([*ring, ring[0]], fade(PICK, .35), LINE * 5)
        d.poly(ring, mix(PAPER, color, .13), color, LINE)
        if s["text"]:
            round_ = kind == "circle"
            wide, tall, high = (x1 - x0) * (.8 if round_ else .92), (y1 - y0) * (.75 if round_ else .92), s["high"]
            while high > 1.6 and (len(rows := lines_of(s["text"], wide, high)) * 1.7 * high > tall or max(map(len, rows)) * .72 * high > wide):
                high *= .9
            _words(d, lines_of(s["text"], wide, high), (x0 + x1) / 2, (y0 + y1) / 2, high, COLORS["ink"] if s["color"] == "ink" else mix(color, INK, .35))
    d.hit(tag, "box", [(x0, y0), (x1, y1)])


def _cut(text: str, wide: float, high: float) -> str:
    n = max(int(wide / (.72 * high)), 4)
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def _scale(d: Drawing, x, y, mm):
    if not mm:
        return d.text(x + 3, y + 2.6, "Not to scale", 2.4, SOFT)
    most = 40 * mm
    power = 10 ** math.floor(math.log10(most))
    size = next(m * power for m in (5, 2, 1) if m * power <= most)
    wide = size / mm
    d.line([(x + 3, y + 4), (x + 3, y + 2.6), (x + 3 + wide, y + 2.6), (x + 3 + wide, y + 4)], SOFT, .35)
    d.text(x + 5 + wide, y + 3.2, f"{size:g} mm", 2.4, SOFT)


def draw(data: dict, selected=(), only: str = "", sliders_at: dict | None = None, on: str = "") -> Drawing:
    """sliders_at: other values for the sliders, on one page or on all of them."""
    data = shown(data, sliders_at, on)
    d = Drawing(bg=DESK, unit=1.0)
    chosen = data["choices"][-1] if data["choices"] else {}
    at = places(data)
    for k, o in data["options"].items():
        if only and k != only:
            continue
        x, y = at[k]
        mine = {i: s for i, s in data["shapes"].items() if s["option"] == k}
        won = chosen.get("option") == k
        d.rect(x, y, WIDE, TALL, PAPER, PICK if f"option:{k}" in selected else EDGE, .9 if f"option:{k}" in selected else .35)
        name = _cut(f"{k}   {o['title']}", WIDE * .6, 4.4)
        d.text(x, y + TALL + 5.4, name, 4.4, INK, bold=True)
        d.hit(f"option:{k}", "box", [(x - 1, y + TALL + 1.5), (x + len(name) * .72 * 4.4 + 2, y + TALL + 9.5)])
        if mine:
            text, color = (f"Checked: {o['checked']}", COLORS["green"]) if o["checked"] else ("Only drawn, not checked", COLORS["amber"])
            d.text(x + WIDE, y + TALL + 4, _cut(text, WIDE * .38, 2.7), 2.7, color, "r")
            _scale(d, x, y, o["mm"])
        if won:
            d.text(x + WIDE, y + TALL + 9, _cut("Chosen" + (f": {chosen['why']}" if chosen["why"] else ""), WIDE * .5, 2.7), 2.7, PICK, "r")
        for i, row in enumerate(lines_of(o["note"], WIDE, 3.2)[:3] if o["note"] else ()):
            d.text(x, y - 5 - under(data, k) - i * 5.4, row, 3.2, SOFT)
        for name in sliders(data, k):
            _slider(d, data, k, name, f"slider:{k}.{name}" in selected)
        for i, s in mine.items():
            _shape(d, data, i, s, (x, y), f"sketch:{i}" in selected)
    if not data["shapes"] and not only:
        x, y = at[next(iter(at))]
        d.text(x + WIDE / 2, y + TALL / 2 + 4, "Draw your idea here, or ask the assistant to sketch it", 4, SOFT, "c")
        d.text(x + WIDE / 2, y + TALL / 2 - 5, "Nothing in your design changes until you press Build this", 3, SOFT, "c")
    seen = [(x, y, y - under(data, k)) for k, (x, y) in at.items() if not only or k == only]
    d.extent = min(p[0] for p in seen) - 3, min(p[2] for p in seen) - 20, max(p[0] for p in seen) + WIDE + 3, max(p[1] for p in seen) + TALL + 13
    return d
