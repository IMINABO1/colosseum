"""A simulation as graphs, one strip for each signal, like the channels of an oscilloscope."""
from __future__ import annotations

import bisect
import itertools
import math

from ..elec.library import fmt
from .display import Drawing, fade, rgb

BG, PANEL, GRID, INK, DIM, WARN = map(rgb, ("#0b0e13", "#10151d", "#222a35", "#e6e9ee", "#8b94a3", "#ff8a80"))
COLORS = [rgb(c) for c in ("#ffd166", "#4cc9f0", "#80ed99", "#f78cb6", "#b39dff", "#ffab5e", "#7ad7c4", "#d7dde6")]
LEFT, SIDE = 14.0, 34.0        # room for the scale, and beside a strip for its name and numbers


def _ticks(lo, hi, about=4):
    raw = (hi - lo) / about
    p = 10 ** math.floor(math.log10(raw))
    step = next(m * p for m in (1, 2, 2.5, 5, 10) if m * p >= raw * .999)
    k = math.ceil(lo / step - 1e-9)
    out = []
    while k * step <= hi + step * 1e-6:
        out.append(0.0 if k == 0 else k * step)
        k += 1
    return out


def axis(result: dict) -> tuple[bool, float, float, str]:
    """Is the bottom scale logarithmic, where it starts and ends, and its unit."""
    if result["kind"] == "time":
        return False, 0.0, result["seconds"], "s"
    if result["kind"] == "frequency":
        return True, result["low"], result["high"], "Hz"
    x = result.get("x") or {"log": False, "low": 0.0, "high": 1.0, "unit": ""}
    return x["log"], x["low"], x["high"], x["unit"]


def _title(result, title) -> str:
    if result["kind"] == "frequency":
        return f"{title}: response to {result['source']}"
    if result["kind"] == "time":
        return f"{title}: {fmt(result['seconds'], 's')} from {'switch-on' if result['start'] == 'off' else 'steady running'}"
    return f"{title}: {result['title']}"


def _levels(d, tr, X, y, tall, c):
    """A digital signal: high or low for one bit, a box with its value for several, and a red band while it is unknown."""
    lo, hi, mid, slant = y + tall * .14, y + tall * .86, y + tall / 2, .45
    runs = []
    for a, b, v in zip(tr["x"], tr["x"][1:], tr["y"]):
        if runs and runs[-1][2] == v:
            runs[-1][1] = b
        else:
            runs.append([a, b, v])
    last = None
    for a, b, v in runs:
        xa, xb = X(a), X(b)
        if v is None:
            d.rect(xa, lo, xb - xa, hi - lo, fade(WARN, .16), fade(WARN, .7), .12)
            if xb - xa > 11:
                d.text((xa + xb) / 2, mid, "unknown", min(tall * .32, 1.9), WARN, "c", "c")
        elif tr["bits"] == 1:
            at = hi if v else lo
            d.line([*([(xa, last)] if last is not None and last != at else []), (xa, at), (xb, at)], c, .26)
            last = at
            continue
        else:
            s = min(slant, (xb - xa) / 2)
            d.line([(xa, mid), (xa + s, hi), (xb - s, hi), (xb, mid), (xb - s, lo), (xa + s, lo), (xa, mid)], c, .2)
            text = str(v) if tr["bits"] <= 8 else f"{v:X}"
            size = min(tall * .36, 2.0)
            if xb - xa > len(text) * size * .62 + 1.2:
                d.text((xa + xb) / 2, mid, text, size, INK, "c", "c")
        last = None


def _table(d, rows, x, y) -> tuple[float, float]:
    """Draws rows with their top left at x, y. Returns the right edge and the bottom."""
    wide = [max(len(r[i]) for r in rows) * 1.25 + 3 for i in range(len(rows[0]))]
    for k, row in enumerate(rows):
        at = x
        for w, cell in zip(wide, row):
            d.text(at, y - 1.6, cell, 1.9, DIM if k == 0 else INK, "l", "c", bold=k == 0)
            at += w
        y -= 3
        if k == 0:
            d.line([(x, y + .1), (x + sum(wide) - 3, y + .1)], GRID, .1)
    return x + sum(wide) - 3, y


def draw(result: dict | None, title="", old=False, pane: tuple[float, float] | None = None) -> Drawing:
    """pane: width and height to fill. Without it the picture is as tall as it needs to be, with each name above its strip."""
    d = Drawing(bg=BG, unit=2.0)
    if pane and result and result["kind"] in ("motion", "chip"):
        result = {**result, "over": [], "notes": [], "table": None}     # the panel beside it says these
    what = "design" if result and result["kind"] == "motion" else "circuit"
    WIDE, TALL, GAP, HEAD = 150.0, 24.0, 7.0, 14.0
    foot = 7 + 3.4 * len(result["over"]) + 3 * len(result["notes"]) if result else 0
    table, traces = result.get("table") if result else None, result["traces"] if result else []
    beside = sum(max(len(r[i]) for r in table) * 1.25 + 3 for i in range(len(table[0]))) + 4 if table and traces and pane else 0.0
    if pane and pane[0] - LEFT - SIDE - beside < 60:
        beside = 0.0
    if pane:
        count = max(len(result["traces"]) if result else 0, 1)
        few = result and result["kind"] == "chip"
        WIDE, GAP, HEAD = max(pane[0] - LEFT - SIDE - beside, 40.0), 1.5, 8.0 if old else 5.5
        TALL = max((pane[1] - HEAD - foot + GAP) / count - GAP, 4.5)
        TALL = min(TALL, 9.0) if few else TALL
    if table and not traces:
        right, y = _table(d, table, 0, 0)
        y -= 2
        for s, c in [*((s, WARN) for s in result["over"]), *((s, INK if result["kind"] == "truth" and " = " in s else DIM) for s in result["notes"])]:
            d.text(0, y, s, 2.1 if c == INK else 1.9, c, "l", "c", bold=c != DIM)
            y -= 3.2
        d.text(0, HEAD - 3.7, _title(result, title), 2.5, INK, "l", "b", bold=True)
        if old:
            d.text(0, 1.4, f"The {what} has changed since this was worked out.", 2.0, WARN, "l", "b")
        d.extent = (-LEFT, min(y, HEAD - pane[1]), max(right + 4, pane[0] - LEFT), HEAD) if pane else (-6, y, max(right + 4, 90), HEAD)
        return d
    if not result or not traces:
        d.extent = (0, -20, WIDE, 20)
        d.text(WIDE / 2, 0, "Nothing changes in this circuit over time." if result else "Nothing simulated yet. Press Simulate.", 3, DIM, "c")
        return d
    freq = result["kind"] == "frequency"
    log, x0, x1, x_unit = axis(result)
    if log:
        x0, x1 = math.log10(x0), math.log10(x1)
    X = lambda v: ((math.log10(v) if log else v) - x0) / (x1 - x0) * WIDE
    marks = [(10.0 ** k, True) for k in range(math.ceil(x0 - 1e-9), math.floor(x1 + 1e-9) + 1)] if log else [(t, True) for t in _ticks(x0, x1, 8)]
    if log:
        marks += [(m * 10.0 ** k, False) for k in range(math.floor(x0), math.ceil(x1)) for m in range(2, 10) if x0 < math.log10(m * 10.0 ** k) < x1]
    y, strips = 0.0, []        # each strip's bottom, height and lowest and highest value, for reading values off it
    for n, tr in enumerate(result["traces"]):
        c, y = COLORS[n % len(COLORS)], y - TALL
        bits = tr.get("bits")
        lo, hi = (0, 1) if bits else (min(tr["y"]), max(tr["y"]))
        room = max((hi - lo) * .08, abs(hi) * 1e-3, 1e-9)
        if hi - lo < 1e-6 * max(abs(hi), 1e-3):
            room = max(abs(hi) * .5, 1e-3)
        lo, hi = lo - room, hi + room
        Y = lambda v: y + (v - lo) / (hi - lo) * TALL
        d.rect(0, y, WIDE, TALL, PANEL, GRID, .1)
        strips.append((y, TALL, lo, hi, WIDE))
        for v, big in marks:
            d.line([(X(v), y), (X(v), y + TALL)], GRID if big else fade(GRID, .5), .08)
        for v in () if bits else _ticks(lo, hi, min(max(TALL / 5, 2), 4)):
            d.line([(0, Y(v)), (WIDE, Y(v))], GRID, .08)
            d.text(-1, Y(v), f"{v:.4g} {tr['unit']}" if tr["unit"].startswith("dB") else fmt(v, tr["unit"]), 1.7, DIM, "r")
        if "phase" in tr:
            a, b = min(tr["phase"]), max(tr["phase"])
            d.line([(X(q), y + ((p - a) / (b - a) if b - a > 1e-3 else .5) * TALL * .9 + TALL * .05) for q, p in zip(tr["x"], tr["phase"])], fade(INK, .35), .14)
        for t in result.get("marks", ()):
            d.line([(X(t), y), (X(t), y + TALL)], WARN, .22)
        if bits:
            _levels(d, tr, X, y, TALL, c)
        else:
            d.line([(X(a), Y(b)) for a, b in zip(tr["x"], tr["y"])], c, .28)
        if "about" in tr:
            about = [s for s in tr["about"] if s]
        elif freq:
            cut = [f"{w} {fmt(tr[k], 'Hz')}" for k, w in (("low_cut_hz", "−3 dB at"), ("high_cut_hz", "−3 dB at")) if k in tr]
            for k in ("low_cut_hz", "high_cut_hz"):
                if k in tr:
                    d.line([(X(tr[k]), y), (X(tr[k]), y + TALL)], fade(INK, .6), .12)
            about = [f"peak {round(tr['peak_db'], 1) + 0.0:.1f} dB", *cut, f"grey: phase, {round(max(tr['phase'])) + 0}° to {round(min(tr['phase'])) + 0}°"]
        else:
            u = tr["unit"]
            about = [f"{fmt(tr['min'], u)} to {fmt(tr['max'], u)}", f"average {fmt(tr['mean'], u)}", *([f"{fmt(tr['hz'], 'Hz')}, high {tr['duty'] * 100:.0f}%"] if "hz" in tr else [])]
        if pane:
            d.text(WIDE + 2, y + TALL - 1.5, tr["name"], 2.3, c, "l", "c", bold=True)
            for i, s in enumerate(about[:int((TALL - 2.7) // 2.5)]):
                d.text(WIDE + 2, y + TALL - 4.2 - 2.5 * i, s, 1.9, DIM)
        else:
            d.text(0, y + TALL + 1.1, tr["name"], 2.2, c, "l", "b", bold=True)
            d.text(WIDE, y + TALL + 1.1, "   ".join(about), 1.9, DIM, "r", "b")
        y -= GAP
    y += GAP
    for v, big in marks:
        if big:
            d.text(X(v), y - 1.6, fmt(v, x_unit, 4) if v else f"0 {x_unit}", 1.7, DIM, "c", "t")
    y -= 7
    for s in result["over"]:
        d.text(0, y, s, 2.0, WARN, "l", "c", bold=True)
        y -= 3.4
    for s in result["notes"]:
        d.text(0, y, s, 1.8, DIM)
        y -= 3
    if table and beside:
        _table(d, table, WIDE + SIDE, 0)
    elif table:
        y = _table(d, table, 0, y)[1] - 2
    d.strips = strips
    d.text(0, HEAD - (3.7 if pane else 4.5), _title(result, title), 2.5 if pane else 2.8, INK, "l", "b", bold=True)
    if old:
        d.text(0, 1.4 if pane else 6.6, f"The {what} has changed since this was simulated.", 2.0, WARN, "l", "b")
    d.extent = (-LEFT, y, WIDE + SIDE + beside, HEAD) if pane else (-16, y, WIDE + 4, HEAD)
    return d


def cursor(result: dict, drawing: Drawing, x: float) -> tuple[Drawing, str] | None:
    """A line through every strip at x, and what each signal is there."""
    if not result or not (strips := getattr(drawing, "strips", None)):
        return None
    log, x0, x1, unit = axis(result)
    wide = strips[0][4]
    if not 0 <= x <= wide:
        return None
    at = 10 ** (math.log10(x0) + x / wide * math.log10(x1 / x0)) if log else x0 + x / wide * (x1 - x0)
    d, said = Drawing(unit=2.0), []
    d.line([(x, strips[-1][0]), (x, strips[0][0] + strips[0][1])], fade(INK, .5), .12)
    for tr, (y, tall, lo, hi, _), c in zip(result["traces"], strips, itertools.cycle(COLORS)):
        if tr["x"][0] <= at <= tr["x"][-1] + .01 * (x1 - x0):
            k = min(max(bisect.bisect_right(tr["x"], at), 1), len(tr["x"]) - 1)
            (xa, xb), (ya, yb) = tr["x"][k - 1:k + 1], tr["y"][k - 1:k + 1]
            if bits := tr.get("bits"):
                said.append(f"{tr['name'].partition(' ')[0]} {'unknown' if ya is None else ya if bits < 5 else f'{ya} (0x{ya:X})'}")
                continue
            v = ya + (yb - ya) * min((at - xa) / (xb - xa), 1) if xb > xa else yb
            d.circle(x, y + (v - lo) / (hi - lo) * tall, .7, None, c, .25)
            said.append(f"{tr['name']} {v:.1f} {tr['unit']}" if tr["unit"].startswith("dB") else f"{tr['name']} {fmt(v, tr['unit'])}")
    return d, "    ".join([fmt(at, unit, 4), *said])
