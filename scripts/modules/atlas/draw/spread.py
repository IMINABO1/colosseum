"""What was really measured over the spread of what was predicted, a strip for each."""
from __future__ import annotations

import numpy as np

from ..runs import say
from .display import Drawing, fade, rgb
from .scope import BG, DIM, GRID, INK, PANEL, WARN, _ticks

RUNS, REAL = rgb("#4cc9f0"), rgb("#ffd166")
WIDE, TALL, LOW, GAP = 150.0, 38.0, 16.0, 12.0
SAID = {"inside": "inside", "edge": "at the edge", "outside": "outside", "few": "too few runs to say"}


def draw(results, title: str = "") -> Drawing:
    """results: what reality.compare found, each judged."""
    d, y = Drawing(bg=BG, unit=2.0), 0.0
    d.text(0, 13, f"{title}: real and predicted".lstrip(": "), 2.8, INK, "l", "b", bold=True)
    x = 0.0
    for text, c in (("each run", fade(RUNS, .7)), ("as drawn", INK), ("really measured", REAL)):
        d.line([(x, 9.5), (x + 5, 9.5)], c, .6)
        d.text(x + 6.5, 9.5, text, 1.9, DIM)
        x += 32
    for s in results:
        tall = LOW if len(s.real) == 1 else TALL
        y -= tall
        d.rect(0, y, WIDE, tall, PANEL, GRID, .1)
        d.text(0, y + tall + 1.1, s.name, 2.2, INK, "l", "b", bold=True)
        d.text(WIDE, y + tall + 1.1, SAID[s.inside], 2.2, WARN if s.inside == "outside" else REAL, "r", "b", bold=True)
        (_number if len(s.real) == 1 else _path if len(s.parts) == 2 else _line)(d, s, y, tall)
        y -= GAP
    d.extent = (-16, y + GAP - 7, WIDE + 6, 18)
    return d


def _scale(lo: float, hi: float, a: float, size: float, room=.06):
    more = max((hi - lo) * room, abs(hi) * 1e-3, 1e-9)
    lo, hi = lo - more, hi + more
    return lo, hi, lambda v: a + (v - lo) / (hi - lo) * size


def _across(d, lo, hi, X, y, tall, unit):
    for v in _ticks(lo, hi, 7):
        d.line([(X(v), y), (X(v), y + tall)], GRID, .08)
        d.text(X(v), y - 1.4, say(v, unit) if v else f"0 {unit}", 1.7, DIM, "c", "t")


def _up(d, lo, hi, Y, unit):
    for v in _ticks(lo, hi, 4):
        d.line([(0, Y(v)), (WIDE, Y(v))], GRID, .08)
        d.text(-1, Y(v), say(v, unit) if v else f"0 {unit}", 1.7, DIM, "r")


def _number(d, s, y, tall):
    v, off = float(s.real[0]), float(s.error[0])
    lo, hi, X = _scale(min(s.runs.min(), v - off, s.drawn[0]), max(s.runs.max(), v + off, s.drawn[0]), 0, WIDE)
    _across(d, lo, hi, X, y, tall, s.unit)
    d.rect(X(s.low[0]), y, max(X(s.high[0]) - X(s.low[0]), .1), tall, fade(RUNS, .1))
    order = np.argsort(s.runs[:, 0])
    for i, k in enumerate(order):
        d.circle(X(s.runs[k, 0]), y + tall * (.2 + .12 * (i % 6)), .55, fade(RUNS, .75))
    d.line([(X(s.drawn[0]), y), (X(s.drawn[0]), y + tall)], INK, .3)
    d.rect(X(v - off), y, max(X(v + off) - X(v - off), .1), tall, fade(REAL, .25))
    d.line([(X(v), y), (X(v), y + tall)], REAL, .6)


def _line(d, s, y, tall):
    all_ = (s.low, s.high, s.real, s.drawn)
    lo, hi, Y = _scale(min(map(np.min, all_)), max(map(np.max, all_)), y, tall)
    a, b, X = _scale(s.t[0], s.t[-1], 0, WIDE, 0)
    _across(d, a, b, X, y, tall, "s")
    _up(d, lo, hi, Y, s.unit)
    line = lambda v: [(X(t), Y(q)) for t, q in zip(s.t, v)]
    d.poly([*line(s.low), *reversed(line(s.high))], fade(RUNS, .13))
    for row in s.runs:
        d.line(line(row), fade(RUNS, .22), .1)
    d.line(line(s.drawn), INK, .3)
    d.line(line(s.real), REAL, .6)


def _path(d, s, y, tall):
    """Seen from above."""
    halves = lambda v: np.split(np.asarray(v), 2)
    every = [halves(v) for v in (*s.runs, s.drawn, s.real)]
    a, b, X = _scale(min(p[0].min() for p in every), max(p[0].max() for p in every), 0, WIDE)
    lo, hi, Y = _scale(min(p[1].min() for p in every), max(p[1].max() for p in every), y, tall)
    _across(d, a, b, X, y, tall, s.unit)
    _up(d, lo, hi, Y, s.unit)
    for p, c, w in zip(every, [*[fade(RUNS, .3)] * len(s.runs), INK, REAL], [*[.12] * len(s.runs), .3, .6]):
        d.line([(X(u), Y(v)) for u, v in zip(*p)], c, w)
