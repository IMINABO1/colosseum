"""A simulation as graphs, one strip for each signal, like the channels of an oscilloscope."""
from __future__ import annotations

import bisect
import itertools
import math
from dataclasses import dataclass

from ..elec.library import fmt
from .display import Drawing, fade, rgb

BG, PANEL, GRID, INK, DIM, WARN = map(rgb, ("#0b0e13", "#10151d", "#222a35", "#e6e9ee", "#8b94a3", "#ff8a80"))
COLORS = [rgb(c) for c in ("#ffd166", "#4cc9f0", "#80ed99", "#f78cb6", "#b39dff", "#ffab5e", "#7ad7c4", "#d7dde6")]
CLOSEST = 1e-4                # the smallest part of a simulation that fills the graph
HEAD_IN_PANE, GAP_IN_PANE, LOWEST = 5.5, 1.5, 4.5      # over the strips, between them, and how low one can get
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


def _digits(v, step) -> int:
    """How many digits tell v from the value one step away."""
    return max(4, math.floor(math.log10(abs(v) or step)) - math.floor(math.log10(step)) + 2)


@dataclass(frozen=True)
class Axis:
    """The bottom scale: all of it, the part on screen, and how wide that is drawn. A logarithmic one is kept as powers of ten."""
    log: bool
    unit: str
    low: float
    high: float
    lo: float
    hi: float
    wide: float

    @classmethod
    def of(cls, result: dict, wide: float, span: tuple[float, float] | None = None) -> Axis:
        log, low, high, unit = axis(result)
        if log:
            low, high = math.log10(low), math.log10(high)
        return cls(log, unit, low, high, *(span or (low, high)), wide)

    @property
    def whole(self) -> bool:
        return self.lo <= self.low and self.hi >= self.high

    def along(self, v: float) -> float:
        return math.log10(v) if self.log else v

    def x(self, v: float) -> float:
        return (self.along(v) - self.lo) / (self.hi - self.lo) * self.wide

    def value(self, x: float) -> float:
        at = self.lo + x / self.wide * (self.hi - self.lo)
        return 10 ** at if self.log else at

    def shows(self, v: float) -> bool:
        return self.lo <= self.along(v) <= self.hi

    def zoomed(self, x: float, f: float) -> tuple[float, float] | None:
        """The part to show f times closer, with what is at x staying there. None is all of it."""
        size, share = self.hi - self.lo, min(max(x / self.wide, 0), 1)
        new = max(size / f, (self.high - self.low) * CLOSEST)
        return self._kept(self.lo + share * (size - new), new)

    def moved(self, dx: float) -> tuple[float, float] | None:
        size = self.hi - self.lo
        return self._kept(self.lo + dx / self.wide * size, size)

    def _kept(self, lo, size):
        if size >= (self.high - self.low) * (1 - 1e-9):
            return None
        lo = min(max(lo, self.low), self.high - size)
        return lo, lo + size

    def words(self, v: float) -> str:
        """A value, exact enough to tell apart two that are next to each other on screen."""
        step = (self.value(self.wide) - self.value(0)) / 100
        return fmt(v, self.unit, _digits(v, step))

    def marks(self) -> list[tuple[float, bool]]:
        """The values to draw a line at, and whether each is a main one, with its number written under it."""
        if not self.log:
            return [(t, True) for t in _ticks(self.lo, self.hi, 8)]
        tens = [10.0 ** k for k in range(math.ceil(self.lo - 1e-9), math.floor(self.hi + 1e-9) + 1)]
        if len(tens) < 2:
            return [(t, True) for t in _ticks(10 ** self.lo, 10 ** self.hi, 8)]
        return [(v, True) for v in tens] + [(m * 10.0 ** k, False) for k in range(math.floor(self.lo), math.ceil(self.hi)) for m in range(2, 10) if self.lo < math.log10(m * 10.0 ** k) < self.hi]

    def line(self, xs, ys) -> list[tuple[float, float]]:
        """The points on screen, as (x, value), cut off exactly at both edges."""
        first, last = (10 ** self.lo, 10 ** self.hi) if self.log else (self.lo, self.hi)
        a, b = max(bisect.bisect_left(xs, first) - 1, 0), bisect.bisect_right(xs, last) + 1
        pts = [(self.x(v), y) for v, y in zip(xs[a:b], ys[a:b])]
        if self.whole:
            return pts
        for edge, end, near in ((0.0, 0, 1), (self.wide, -1, -2)):
            if pts and (pts[end][0] < edge if end == 0 else pts[end][0] > edge):
                if len(pts) < 2:
                    return []
                (xa, ya), (xb, yb) = pts[end], pts[near]
                pts[end] = edge, ya + (yb - ya) * (edge - xa) / (xb - xa)
        return pts


def _title(result, title) -> str:
    if result["kind"] == "frequency":
        return f"{title}: response to {result['source']}"
    if result["kind"] == "time":
        return f"{title}: {fmt(result['seconds'], 's')} from {'switch-on' if result['start'] == 'off' else 'steady running'}"
    return f"{title}: {result['title']}"


def _levels(d, tr, ax: Axis, y, tall, c):
    """A digital signal: high or low for one bit, a box with its value for several, and a red band while it is unknown."""
    lo, hi, mid, slant = y + tall * .14, y + tall * .86, y + tall / 2, .45
    runs = []
    for a, b, v in zip(tr["x"], tr["x"][1:], tr["y"]):
        if runs and runs[-1][2] == v:
            runs[-1][1] = b
        else:
            runs.append([a, b, v])
    path, busy = [], []         # the line of a single bit, and changes too close together to tell apart

    def flush():
        d.line(path, c, .26)
        if busy:
            d.rect(busy[0], lo, busy[1] - busy[0], hi - lo, fade(c, .35), c, .12)
        path.clear()
        busy.clear()
    for a, b, v in runs:
        xa, xb = max(ax.x(a), 0.0), min(ax.x(b), ax.wide)
        if xa >= xb:
            continue
        if v is None:
            flush()
            d.rect(xa, lo, xb - xa, hi - lo, fade(WARN, .16), fade(WARN, .7), .12)
            if xb - xa > 11:
                d.text((xa + xb) / 2, mid, "unknown", min(tall * .32, 1.9), WARN, "c", "c")
        elif tr["bits"] == 1:
            path += [(xa, hi if v else lo), (xb, hi if v else lo)]
        elif xb - xa < .5:
            busy[:] = [busy[0] if busy else xa, xb]
        else:
            flush()
            s = min(slant, (xb - xa) / 2)
            d.line([(xa, mid), (xa + s, hi), (xb - s, hi), (xb, mid), (xb - s, lo), (xa + s, lo), (xa, mid)], c, .2)
            text = str(v) if tr["bits"] <= 8 else f"{v:X}"
            size = min(tall * .36, 2.0)
            if xb - xa > len(text) * size * .62 + 1.2:
                d.text((xa + xb) / 2, mid, text, size, INK, "c", "c")
    flush()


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


def _foot(result, pane) -> float:
    """Room under the strips for the numbers and what there is to say."""
    said = 3.4 * len(result["over"]) + 3 * len(result["notes"])
    return 7 + said if said or not pane else 4


def _in_pane(result):
    """Without what the panel beside it says already."""
    return {**result, "over": [], "notes": [], "table": None} if result and result["kind"] in ("motion", "chip") else result


def least(result: dict | None) -> float:
    """The height a pane needs to show every strip at once."""
    result = _in_pane(result)
    return HEAD_IN_PANE + _foot(result, True) + len(result["traces"]) * (LOWEST + GAP_IN_PANE) - GAP_IN_PANE if result else 0.0


def draw(result: dict | None, title="", old=False, pane: tuple[float, float] | None = None, span: tuple[float, float] | None = None) -> Drawing:
    """pane: width and height to fill. Without it the picture is as tall as it needs to be, with each name above its strip.
    span: the part of the bottom scale to show, as Axis.zoomed and Axis.moved give it."""
    d = Drawing(bg=BG, unit=2.0)
    if pane:
        result = _in_pane(result)
    what = "design" if result and result["kind"] == "motion" else "circuit"
    WIDE, TALL, GAP, HEAD = 150.0, 24.0, 7.0, 14.0
    foot = _foot(result, pane) if result else 0
    table, traces = result.get("table") if result else None, result["traces"] if result else []
    beside = sum(max(len(r[i]) for r in table) * 1.25 + 3 for i in range(len(table[0]))) + 4 if table and traces and pane else 0.0
    if pane and pane[0] - LEFT - SIDE - beside < 60:
        beside = 0.0
    if pane:
        count = max(len(result["traces"]) if result else 0, 1)
        few = result and result["kind"] == "chip"
        WIDE, GAP, HEAD = max(pane[0] - LEFT - SIDE - beside, 40.0), GAP_IN_PANE, 8.0 if old else HEAD_IN_PANE
        TALL = max((pane[1] - HEAD - foot + GAP) / count - GAP, LOWEST)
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
    ax = Axis.of(result, WIDE, span)
    X, marks = ax.x, ax.marks()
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
        strips.append((y, TALL, lo, hi))
        for v, big in marks:
            d.line([(X(v), y), (X(v), y + TALL)], GRID if big else fade(GRID, .5), .08)
        for v in () if bits else _ticks(lo, hi, min(max(TALL / 5, 2), 4)):
            d.line([(0, Y(v)), (WIDE, Y(v))], GRID, .08)
            d.text(-1, Y(v), f"{v:.4g} {tr['unit']}" if tr["unit"].startswith("dB") else fmt(v, tr["unit"]), 1.7, DIM, "r")
        if "phase" in tr:
            a, b = min(tr["phase"]), max(tr["phase"])
            d.line([(q, y + ((p - a) / (b - a) if b - a > 1e-3 else .5) * TALL * .9 + TALL * .05) for q, p in ax.line(tr["x"], tr["phase"])], fade(INK, .35), .14)
        for t in filter(ax.shows, result.get("marks", ())):
            d.line([(X(t), y), (X(t), y + TALL)], WARN, .22)
        if bits:
            _levels(d, tr, ax, y, TALL, c)
        else:
            d.line([(a, Y(b)) for a, b in ax.line(tr["x"], tr["y"])], c, .28)
        if "about" in tr:
            about = [s for s in tr["about"] if s]
        elif freq:
            cut = [f"{w} {fmt(tr[k], 'Hz')}" for k, w in (("low_cut_hz", "−3 dB at"), ("high_cut_hz", "−3 dB at")) if k in tr]
            for k in ("low_cut_hz", "high_cut_hz"):
                if k in tr and ax.shows(tr[k]):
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
    main = [v for v, big in marks if big]
    step = min((b - a for a, b in zip(main, main[1:])), default=ax.value(WIDE) - ax.value(0))
    d.scale = [(X(v), fmt(v, ax.unit, _digits(v, step)) if v else f"0 {ax.unit}") for v in main]
    for x, text in d.scale:
        d.text(x, y - 1.6, text, 1.7, DIM, "c", "t")
    y -= 4 if foot == 4 else 7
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
    d.strips, d.axis = strips, ax
    d.text(0, HEAD - (3.7 if pane else 4.5), _title(result, title), 2.5 if pane else 2.8, INK, "l", "b", bold=True)
    if old:
        d.text(0, 1.4 if pane else 6.6, f"The {what} has changed since this was simulated.", 2.0, WARN, "l", "b")
    d.extent = (-LEFT, y, WIDE + SIDE + beside, HEAD) if pane else (-16, y, WIDE + 4, HEAD)
    return d


def cursor(result: dict, drawing: Drawing, at: float) -> tuple[Drawing, str] | None:
    """A line through every strip at a value on the bottom scale, if that is on screen, and what each signal is there."""
    ax = getattr(drawing, "axis", None)
    if not result or ax is None:
        return None
    strips, x, shown = drawing.strips, ax.x(at), ax.shows(at)
    d, said = Drawing(unit=2.0), []
    if shown:
        d.line([(x, strips[-1][0]), (x, strips[0][0] + strips[0][1])], fade(INK, .5), .12)
    for tr, (y, tall, lo, hi), c in zip(result["traces"], strips, itertools.cycle(COLORS)):
        if tr["x"][0] <= at <= tr["x"][-1] + .01 * (ax.value(ax.wide) - ax.value(0)):
            k = min(max(bisect.bisect_right(tr["x"], at), 1), len(tr["x"]) - 1)
            (xa, xb), (ya, yb) = tr["x"][k - 1:k + 1], tr["y"][k - 1:k + 1]
            if bits := tr.get("bits"):
                said.append(f"{tr['name'].partition(' ')[0]} {'unknown' if ya is None else ya if bits < 5 else f'{ya} (0x{ya:X})'}")
                continue
            v = ya + (yb - ya) * min((at - xa) / (xb - xa), 1) if xb > xa else yb
            if shown:
                d.circle(x, y + (v - lo) / (hi - lo) * tall, .7, None, c, .25)
            said.append(f"{tr['name']} {v:.1f} {tr['unit']}" if tr["unit"].startswith("dB") else f"{tr['name']} {fmt(v, tr['unit'])}")
    return d, "    ".join([ax.words(at), *said])
