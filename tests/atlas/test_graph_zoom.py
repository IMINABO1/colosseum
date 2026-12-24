"""Zooming the graphs: the time under the mouse stays put, the frame around them keeps its size, and nothing is drawn outside it."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "modules"))
from atlas.draw import scope  # noqa: E402

PANE = (190, 45)
TIMES = [i / 100 for i in range(1501)]
FALL = {"kind": "motion", "title": "how it moves", "x": {"log": False, "low": 0.0, "high": 15.0, "unit": "s"}, "over": [], "notes": [], "table": None,
        "traces": [{"name": "z(base)", "unit": "m", "x": TIMES, "y": [abs(math.sin(t)) for t in TIMES], "about": []}]}
BODE = {**FALL, "kind": "sweep", "x": {"log": True, "low": 1.0, "high": 1e6, "unit": "Hz"},
        "traces": [{"name": "out", "unit": "V", "x": [10 ** (i / 100) for i in range(601)], "y": [i / 600 for i in range(601)], "about": []}]}
CHIP = {**FALL, "kind": "chip", "marks": [2.0, 9.0], "traces": [{"name": "q", "unit": "", "bits": 4, "x": [0.0, 3.0, 6.0, 15.0], "y": [None, 5, 6, 6], "about": []}]}


def near(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(abs(a), abs(b), 1), (a, b)


def draw(result, span=None):
    return scope.draw(result, "x", pane=PANE, span=span)


def test_what_is_under_the_mouse_stays_there():
    for result in (FALL, BODE):
        d = draw(result)
        for share in (.1, .5, .93):
            x = d.axis.wide * share
            closer = draw(result, d.axis.zoomed(x, 4)).axis
            near(closer.value(x), d.axis.value(x))
            near(closer.hi - closer.lo, (d.axis.hi - d.axis.lo) / 4)
            assert closer.zoomed(x, 1 / 4) is None, "zooming back out as far shows all of it again"


def test_only_the_time_changes_not_the_picture():
    a = draw(FALL)
    b = draw(FALL, a.axis.zoomed(60, 50))
    assert a.box() == b.box() and a.strips == b.strips
    text = lambda d: [(o.text, o.pts, o.size) for o in d.ops if o.kind == "text" and (o.text, o.pts) not in [(t, [(x, o.pts[0][1])]) for x, t in d.scale]]
    assert text(a) == text(b)


def test_zoom_and_pan_stay_inside_the_simulation():
    ax = draw(FALL).axis
    assert ax.zoomed(50, .5) is None and ax.moved(30) is None
    ax = draw(FALL, ax.zoomed(0, 10)).axis
    assert ax.moved(-500) == (0.0, ax.hi - ax.lo)
    near(ax.moved(1e6)[1], 15)
    lo, hi = ax.zoomed(20, 1e12)
    near(hi - lo, 15 * scope.CLOSEST)


def test_nothing_is_drawn_outside_the_strips():
    for result, spans in ((FALL, ((3.001, 3.004), (0, 1), (14.5, 15))), (BODE, ((2.2, 2.3), (0, 3))), (CHIP, ((2.5, 4), (3.2, 3.3), (8, 15)))):
        for span in spans:
            d = draw(result, span)
            lines = [o for o in d.ops if o.kind in ("line", "poly")]
            assert all(-1e-6 <= p[0] <= d.axis.wide + 1e-6 for o in lines for p in o.pts), span
            (y, tall, *_) = d.strips[0]
            curve = [o for o in lines if o.color == scope.COLORS[0] or o.color[:3] == scope.WARN[:3] and o.edge]
            assert curve and all(y - 1e-6 <= p[1] <= y + tall + 1e-6 for o in curve for p in o.pts), span
            near(min(p[0] for o in curve for p in o.pts), 0, 1e-6)
            near(max(p[0] for o in curve for p in o.pts), d.axis.wide, 1e-6)


def test_the_numbers_under_the_graph_are_all_different():
    for result, at in ((FALL, 11.77), (BODE, 5.2)):
        for size in (6, 1, .1, .01, .002):
            if size < 15 * scope.CLOSEST:
                continue
            words = [t for _, t in draw(result, (at - size / 2, at + size / 2) if result is FALL else (max(at - size / 2, 0), min(at + size / 2, 6))).scale]
            assert len(words) > 1 and len(set(words)) == len(words), (size, words)


def test_reading_values_off_a_zoomed_graph():
    d = draw(FALL, (3, 4))
    line, said = scope.cursor(FALL, d, 3.5)
    near(line.ops[0].pts[0][0], d.axis.wide / 2)
    assert said.startswith("3.5 s") and "z(base) 351 mm" in said, said
    hidden, said = scope.cursor(FALL, d, 9.0)
    assert not hidden.ops and "z(base) 412 mm" in said, said


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
