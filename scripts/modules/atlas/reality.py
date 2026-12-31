"""Real versus predicted: whether what really happened lies inside what Will it work? predicted, which unknown values explain it if not, and the ranges that agree with it."""
from __future__ import annotations

import datetime
import itertools
import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import goals, measured, runs, trials
from .doc import CommandError, locked, real
from .elec.library import in_words
from .mech import motion, moves
from .runs import Line, say

FILE = "real.json"
CHANCE = .05            # how often something that is just as predicted may be called outside
SURE = 39               # with fewer runs, that happens more often: a new one lies beyond all n others 2 times in n + 1
ENOUGH = 20             # fewer runs don't show which values matter
POINTS = 60             # moments at which a line is compared
CROWD = 2000            # sets of values that stand for all that agree
TAKES = {"end": "at the end", "change": "from start to end", "highest": "at its highest", "lowest": "at its lowest", "average": "on average"}
WORDS = {"went": "how far {} got from its start", "x": "the x of {}", "y": "the y of {}", "z": "the height of {}", "speed": "the speed of {}", "heading": "the direction of {}", "tilt": "how far {} leans", "spin": "how fast {} turns",
         "charge": "the charge in {}", "V": "the voltage of {}", "I": "the current of {}", "path": "the path of {}"}
EXACT = {"mm": 5, "m/s": .05, "°": 2, "V": .02, "A": .02, "%": 5, "rad/s": .5}      # what a person can measure at home, about
HOW = {"weight": "weigh it", "grip": "pull it along with a kitchen or luggage scale and divide the pull by the weight", "lean": "lay a spirit level on the floor", "charge": "measure the battery's voltage at rest", "volts": "measure the battery's voltage",
       "r_internal": "measure the battery's voltage at rest and while it drives", "rpm": "count the turns of the wheel while it hangs free", "stall_nm": "let it lift a known weight on an arm", "friction": "pull it with a small scale until it moves", "play": "turn it to and fro by hand and measure the angle",
       "start": "mark where it starts with tape", "size": "measure a door or wall in the scan", "temperature": "read a thermometer", "strength": "break a test piece"}


# ---- what the person gave

def _write(root, table: dict):
    (Path(root) / ".atlas").mkdir(parents=True, exist_ok=True)
    runs._write(Path(root) / ".atlas" / FILE, json.dumps(table, ensure_ascii=False).encode())


def given(root) -> dict[str, dict]:
    """What was really measured, by name, in the order it was given."""
    try:
        got = json.loads((Path(root) / ".atlas" / FILE).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def forget(root, name: str):
    with locked(Path(root) / ".atlas" / "real.lock"):
        table = given(root)
        if name not in table:
            raise CommandError(f"there is no {name!r} among what was measured" + (f"; there is {', '.join(table)}" if table else ""))
        del table[name]
        _write(root, table)


def amount(text, unit: str, what: str) -> float:
    """A number as a person writes it, such as 81.2 cm, in Atlas's own unit."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return real(text, what)
    m = re.fullmatch(rf"\s*({measured.NUMBER})\s*(.*?)\s*", str(text))
    if not m:
        raise CommandError(f"{what} is a number such as 812 or 81.2 cm, not {text!r}")
    v = float(m[1].replace(",", "."))
    if m[2]:
        got = measured.unit_of(m[2], what)
        if got is None or got[0] != unit:
            raise CommandError(f"{what} is in {m[2]}, and it has to be in {unit or 'plain numbers'}")
        v = v * got[1] + (got[2] if what == "value" else 0)
    return v


def expression(what: str, take: str | float = "end") -> str:
    """What was measured as one number, written as in a goal."""
    if goals.call_names(what) & set(goals.CALLS):
        return what
    q = json.dumps(what)
    if take in ("change", "") or take is None:
        return f"end({q}) - start({q})"
    if take in TAKES:
        return f"{take}({q})"
    try:
        return f"at({float(take):g}, {q})"
    except (TypeError, ValueError):
        raise CommandError(f"take is {', '.join(TAKES)} or a moment in seconds, not {take!r}") from None


def _path_of(what: str) -> str:
    m = re.fullmatch(r"path\s*\(\s*(.+?)\s*\)", what)
    return m[1] if m else ""


def reads(r: dict) -> list[str]:
    """The quantities that a result needs of every run."""
    if r.get("recording"):
        return [f"x({p})", f"y({p})"] if (p := _path_of(r["what"])) else [r["what"]]
    return goals.quantities(expression(r["what"], r.get("take", "end")))


def give(root, design, what: str, value=None, error=None, take: str | float = "end", recording: str = "", columns=(), align: str | float = "best", scale: float = 1, offset: float = 0, movement: str = "", name: str = "") -> str:
    """Keep one thing that was measured on the real robot, for the movement that was tried many times. Returns the name it got."""
    if not what:
        raise CommandError("say what was measured, such as went(base) for how far it got, or path(base), speed(base) or I(BT1)")
    if (value is None or value == "") == (not recording):
        raise CommandError("give either value, a number measured by hand, or recording, the name of a loaded measurement")
    folder = of_movement(root, design, trials.asked(root, movement) if movement else None)
    s = trials._set(str(folder))
    what = re.sub(r"\s*([(),])\s*", r"\1", what.strip()) if not goals.call_names(what) & {*goals.CALLS, "told"} else what.strip()
    r = {"what": what, "ask": s["ask"], "movement": movement or s["movement"], "print": s["print"], "given": datetime.date.today().isoformat()}
    if recording:
        if goals.call_names(what) & set(goals.CALLS):
            raise CommandError("a recording is laid over a whole line, such as went(base) or path(base). Give a single number with value")
        if align not in ("best", "as it is"):
            align = real(align, "align, the seconds to move it,")
        r |= {"recording": recording, "columns": list(columns), "align": align, "scale": real(scale, "scale"), "offset": real(offset, "offset")}
    else:
        r["take"] = take
    first = trials.lines(folder, 0)
    if set(reads(r)) - set(first):
        trials.reread(folder, reads(r))
        first = trials.lines(folder, 0)
    if wrong := [q for k in reads(r) if isinstance(q := first[k], str)]:
        raise CommandError(wrong[0])
    if recording:
        unit = first[reads(r)[0]].unit
        _recorded(root, r, unit)
    else:
        _, unit = goals.value(_Kept(first), expression(r["what"], take), design.params)
        r["value"] = amount(value, unit, "value")
        if error in (None, ""):
            raise CommandError("say how exact it is with error, such as 5 mm for a tape measure, because no measurement is exact")
    if error not in (None, ""):
        r["error"] = amount(error, unit, "error")
        if r["error"] < 0:
            raise CommandError("error is how far it can be off either way, so it can't be below 0")
    r["unit"] = unit
    with locked(Path(root) / ".atlas" / "real.lock"):
        table, k = given(root), 2
        base = name = name.strip() or recording or re.sub(r"[^\w ]+", " ", r["what"]).strip()
        while name in table:
            name, k = f"{base} {k}", k + 1
        _write(root, {**table, name: r})
    return name


def of_movement(root, design, ask: dict | None = None) -> Path:
    """The newest set of runs of a movement, or of any. Refuses one of another design."""
    sets = trials.every(root)
    if ask is not None:
        sets = [f for f in sets if moves.same(trials._set(str(f))["ask"], ask)]
    if not sets:
        raise CommandError("this movement hasn't been tried many times yet. Do that first with Will it work?, because there is nothing predicted to compare with" if ask is not None else "nothing has been tried many times yet, so there is nothing predicted to compare with. Use Will it work? first")
    if trials._set(str(sets[0]))["print"] != motion.fingerprint(design.data):
        raise CommandError("the design has changed since these runs, so they don't predict what it does now. Run them again first")
    return sets[0]


class _Kept:
    """The kept lines of a run, to read a goal's wording from."""
    facts = {"kind": "motion"}

    def __init__(self, lines: dict):
        self.lines = lines

    def line(self, q: str) -> Line:
        got = self.lines.get(q, f"{q} wasn't kept")
        if isinstance(got, str):
            raise CommandError(got)
        return got

    def hits(self, *_):
        raise CommandError("how hard it hits something can't be compared with a measurement here")


# ---- the same thing in every run and in reality

@dataclass
class Seen:
    """One thing measured, beside the same thing in every run: a number, or a line at the same moments."""
    name: str
    given: dict
    unit: str
    runs: np.ndarray                # a row for each run
    real: np.ndarray
    drawn: np.ndarray
    error: np.ndarray               # how far the instrument can be off, the same way all along
    noise: np.ndarray               # and what differs from moment to moment
    t: np.ndarray | None = None     # when, for a line; a path has it twice
    parts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    inside: str = "inside"          # inside, edge, outside, or few when there are too few runs to say
    low: np.ndarray | None = None
    high: np.ndarray | None = None
    which: list[int] = field(default_factory=list)      # the number of each run
    odd: list[int] = field(default_factory=list)        # the rows of runs that go quite another way than all the others
    strange: bool = False           # its shape is like none of the runs, whatever their values
    said: list[str] = field(default_factory=list)


def _recorded(root, r: dict, unit: str) -> list[Line]:
    sheet = measured.read(root, r["recording"])
    if sheet.holds:
        raise CommandError("a logic analyser's levels can't be compared with a spread of runs; measure the voltage or the movement")
    names = r["columns"]
    if _path_of(r["what"]) and not names:
        names = [next((c.name for c in sheet.columns if re.fullmatch(rf"{k}(\W.*|_.*|pos.*)?", c.name, re.I)), "") for k in "xy"]
    if _path_of(r["what"]) and (len(names) != 2 or not all(names)):
        raise CommandError(f"a path needs two columns, x and y; {r['recording']} has {', '.join(c.name for c in sheet.columns)}. Name the two with columns")
    if len(names) > 1 and not _path_of(r["what"]):
        raise CommandError("name one column, or use path(part) for an x and a y")
    out = []
    for name in names or [""]:
        q = sheet.line(name)
        if q.unit is None:
            raise CommandError(f"the file doesn't say what {q.name} is in. Load it again with its unit, if you know it is {unit or 'a plain number'}")
        if q.unit != unit:
            raise CommandError(f"{q.name} is in {q.unit or 'plain numbers'} and {r['what']} in {unit or 'plain numbers'}, so they can't be compared")
        out.append(Line(q.name, q.unit, q.x, q.y * r["scale"] + r["offset"]))
    if len(out) == 2:
        x = np.intersect1d(out[0].x, out[1].x)
        if len(x) < 5:
            raise CommandError("the x and the y of the path were hardly ever measured at the same moment")
        out = [Line(q.name, q.unit, x, np.interp(x, q.x, q.y)) for q in out]
    return out


def _means(q: Line, edges: np.ndarray) -> np.ndarray:
    """The mean of a line between each two edges. Before it starts and after it ends it stays as it was."""
    x = np.unique(np.concatenate([q.x, edges]))
    y = np.interp(x, q.x, q.y)
    total = np.concatenate([[0], np.cumsum(np.diff(x) * (y[1:] + y[:-1]) / 2)])
    return np.diff(np.interp(edges, x, total)) / np.diff(edges)


def _way(x: Line, y: Line) -> Line:
    """How far a path has got from where it began, to line two of them up in time without knowing which way they face."""
    few = max(1, min(len(x.y) // 50, 10))
    return Line("way", x.unit, x.x, np.hypot(x.y - x.y[:few].mean(), y.y - y.y[:few].mean()))


def _own_axes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A path as how far along and how far aside, seen from its beginning towards its farthest point. So it doesn't matter where the camera's zero is or how it was turned."""
    p = np.stack([x - x[0], y - y[0]])
    far = p[:, np.argmax(np.hypot(*p))]
    size = float(np.hypot(*far))
    a = far / size if size else np.array([1.0, 0.0])
    return np.concatenate([a @ p, a[0] * p[1] - a[1] * p[0]])


def seen(root, design, folder, name: str, r: dict, numbers: list[int]) -> Seen:
    kept = {n: trials.lines(folder, n) for n in [0, *numbers]}
    if not r.get("recording"):
        text = expression(r["what"], r["take"])
        all_ = {n: goals.value(_Kept(kept[n]), text, design.params)[0] for n in kept}
        good = [n for n in numbers if math.isfinite(all_[n])]
        if len(good) < 3:
            raise CommandError("too few of the runs ever get there to compare with")
        out = Seen(name, r, r["unit"], np.array([[all_[n]] for n in good]), np.array([r["value"]]), np.array([all_[0]]), np.array([r["error"]]), np.zeros(1), parts=[""], which=good)
        if len(good) < len(numbers):
            out.notes.append(f"In {len(numbers) - len(good)} of the {len(numbers)} runs it never gets there; they aren't counted.")
        if r["unit"] == "A" and (out.runs * out.real < 0).all():
            out.runs, out.drawn = -out.runs, -out.drawn
            out.notes.append("Colosseum counts a current out of a battery as less than 0. Here its sign is turned, as you measured it.")
        return out
    q = reads(r)
    real_, sims = _recorded(root, r, r["unit"]), {n: [_Kept(kept[n]).line(k) for k in q] for n in kept}
    path = len(q) == 2
    lead, leads = (_way(*real_), {n: _way(*v) for n, v in sims.items()}) if path else (real_[0], {n: v[0] for n, v in sims.items()})
    if r["align"] == "best":
        shift = {n: measured.lag(v, lead)[0] for n, v in leads.items()}
    else:
        shift = dict.fromkeys(sims, 0.0 if r["align"] == "as it is" else float(r["align"]))
    middle = float(np.median(list(shift.values())))
    ends = [v.x[-1] - shift[n] for n, v in leads.items()]
    begin = max(lead.x[0], min(v.x[0] for v in leads.values()) - middle)
    end = min(lead.x[-1], float(np.percentile(ends, 10)) if r["ask"].get("seconds") else math.inf)       # one without a time went on until it lay still
    inside = (lead.x >= begin) & (lead.x <= end)
    if inside.sum() < 5:
        raise CommandError("the recording and the runs hardly overlap in time. Is it of this movement?")
    t = lead.x[inside]
    if len(t) > 2 * POINTS:
        edges = np.linspace(t[0], t[-1], POINTS + 1)
        at, each = (edges[1:] + edges[:-1]) / 2, len(t) / POINTS
        sample = lambda line, by: _means(Line("", "", line.x - by, line.y), edges)
    else:
        at, each = t, 1.0
        sample = lambda line, by: np.interp(at, line.x - by, line.y)
    shape = (lambda x, y: _own_axes(x, y)) if path else lambda y: y
    row = lambda lines, by: shape(*(sample(line, by) for line in lines))
    noise = max(max(3 * n / math.sqrt(each), step / 2) for step, n in (measured.grain(line.y[inside]) for line in real_))
    k = len(at) * len(q)
    out = Seen(name, r, r["unit"], np.array([row(sims[n], shift[n]) for n in numbers]), row(real_, 0.0), row(sims[0], shift[0]), np.full(k, r.get("error", 0.0)), np.full(k, noise), np.tile(at, len(q)) + middle, ["along", "aside"] if path else [""], which=numbers)
    left = 1 - (t[-1] - t[0]) / max(np.ptp(lead.x), 1e-12)
    if left > .05:
        out.notes.append(f"{left * 100:.0f} % of {name} lies before or after the simulated time and wasn't compared.")
    if r["align"] == "best":
        out.notes.append("Every run was moved in time to where it fits the recording best, so a delay doesn't show.")
    if path:
        out.notes.append("The path is seen from its own beginning towards its farthest point, so which way it set off isn't compared.")
    if "error" not in r:
        out.notes.append("Only the recording's own noise and steps were counted. Give error too if the instrument can be off as a whole.")
    return out


# ---- inside or outside

def judge(s: Seen):
    """Whether the real result lies within the spread. For a line that is all that the runs do, and as much more as it takes for 19 of 20 runs to stay inside what the others do, all along."""
    s.odd = _odd(s.runs, len(s.parts))
    rows, slack = np.delete(s.runs, s.odd, 0), s.error + s.noise
    n = len(rows)
    if len(s.real) == 1:
        s.low, s.high = rows.min(0), rows.max(0)
        rank = min((rows[:, 0] < s.real[0] + slack[0]).mean(), (rows[:, 0] > s.real[0] - slack[0]).mean())
        near = rank < .05 or min(s.real[0] - s.low[0], s.high[0] - s.real[0]) < slack[0] < .25 * np.ptp(rows)
    else:
        parts, half = len(s.parts), len(s.real) // len(s.parts)
        beyond = np.sort([_beyond(rows[i], np.delete(rows, i, 0), parts) for i in range(n)], 0)
        more = np.repeat(beyond[min(math.ceil((1 - CHANCE / parts) * (n + 1)), n) - 1], half) * _width(rows, parts)
        s.low, s.high = rows.min(0) - more, rows.max(0) + more
        near = (np.maximum(rows.min(0) - s.real, s.real - rows.max(0)) > slack).any()
        s.strange = _odd_shape(s, rows, slack)
    over = np.maximum(np.maximum(s.low - s.real, s.real - s.high) - slack, 0)
    if (over <= .03 * (s.high - s.low)).all():
        s.inside = "edge" if near or over.max() > 0 else "inside"
    elif n >= SURE or (over > s.high - s.low).any():
        s.inside = "outside"
    else:
        s.inside = "few"
    s.said = _told(s, over)


def _width(rows: np.ndarray, parts: int) -> np.ndarray:
    """How far apart the runs are at each moment. Where they come together it is half of what it is at most, or a hair would count as far outside."""
    wide = np.ptp(rows, axis=0).reshape(parts, -1)
    return np.maximum(wide, np.maximum(.5 * wide.max(1, keepdims=True), 1e-9)).ravel()


def _beyond(row, others, parts: int) -> np.ndarray:
    """How far a line comes out of the others at most, as a share of their width, for each of its parts."""
    out = np.maximum(np.maximum(others.min(0) - row, row - others.max(0)), 0) / _width(others, parts)
    return out.reshape(parts, -1).max(1)


def _odd(runs_: np.ndarray, parts: int) -> list[int]:
    """The few runs that lie further from all the others than those are apart. One such run would make everything between it and the rest look predicted."""
    out = []
    while len(out) < len(runs_) // 20:
        left = [i for i in range(len(runs_)) if i not in out]
        far = [_beyond(runs_[i], runs_[[k for k in left if k != i]], parts).max() for i in left]
        if max(far) <= 1:
            break
        out.append(left[int(np.argmax(far))])
    return sorted(out)


def _odd_shape(s: Seen, every: np.ndarray, slack) -> bool:
    """Whether the real line does something that no mix of the runs does."""
    n = len(every)
    if n < ENOUGH:
        return False

    def left(rows, line):
        middle = rows.mean(0)
        ways = _ways(rows - middle)
        off = line - middle
        return np.abs(off - (off @ ways.T) @ ways)
    alike = np.argsort(((every - s.real) ** 2).sum(1))[:max(n // 4, 10)]        # runs that go quite another way are harder or easier to tell from the rest
    usual = max(left(np.delete(every, i, 0), every[i]).max() for i in alike)
    return bool((left(every, s.real) - 2 * slack).max() > 2 * usual)


def _ways(off: np.ndarray) -> np.ndarray:
    """The few directions in which rows differ most, that together hold nearly all of it. Not from numpy's svd, which now and then gives up on lines like these."""
    size, mix = np.linalg.eigh(off @ off.T)
    size, mix = np.maximum(size[::-1], 0), mix[:, ::-1]
    if size[0] <= 0:
        return np.zeros((0, off.shape[1]))
    many = min(int(np.searchsorted(np.cumsum(size) / size.sum(), .998)) + 1, 5, int((size > 1e-12 * size[0]).sum()))
    return (mix[:, :many].T @ off) / np.sqrt(size[:many, None])


def called(r: dict) -> str:
    """What was measured, in words."""
    what = r["what"]
    m = re.fullmatch(r"(\w+)\s*\(\s*([^()]+?)\s*\)", what)
    text = WORDS[m[1]].format(m[2]) if m and m[1] in WORDS else what
    if r.get("recording") or goals.call_names(what) & set(goals.CALLS):
        return text
    take = r["take"]
    return f"{text} {TAKES.get(take) or f'at {float(take):g} s'}"


def _told(s: Seen, over: np.ndarray) -> list[str]:
    rows = np.delete(s.runs, s.odd, 0)
    say_, n, r = (lambda v: say(float(v), s.unit)), len(rows), s.given
    few = f"With only {n} runs, a robot that is just as described would lie outside them about {'once' if (k := (n + 1) / 2) < 1.5 else 'one time'} in {k:.0f}, so this says little. Do more runs."
    out = []
    if len(s.real) == 1:
        v, (a,), (b,) = s.real[0], s.low, s.high
        above, below = int((rows[:, 0] > v).sum()), int((rows[:, 0] < v).sum())
        head = f"{_first(called(r))} was {say_(v)}, give or take {say_(s.error[0])}. The {'other ' * bool(s.odd)}{n} runs go from {say_(a)} to {say_(b)}"
        if s.inside in ("outside", "few"):
            side = "more" if v > b else "less"
            out.append(f"{head}. It is {say_(v - b if v > b else a - v)} {side} than any of them, {say_(over[0])} beyond what the measurement can be off.")
        else:
            out.append(f"{head}. It is {'at the edge of' if s.inside == 'edge' else 'inside'} that: {below} run{'s' * (below != 1)} came out lower and {above} higher.")
        wide, middle = b - a, float(np.median(rows))
        share = wide / abs(middle) if a * b > 0 else math.inf
        out.append(f"That spread is {say_(wide)} wide" + (f", {share * 100:.0f} % of its middle" if math.isfinite(share) else ", on both sides of 0") + (". So wide a prediction is easily right, so inside says little" if share > .5 and s.inside in ("inside", "edge") else "") + ".")
    else:
        half = len(s.real) // len(s.parts)
        where = lambda i: f"at {say(float(s.t[i]), 's')}" + {"along": ", in the direction it went", "aside": ", to the side"}.get(s.parts[i // half], "")
        i = int(np.argmax(over))
        if s.inside in ("outside", "few"):
            first = int(np.argmax(over.reshape(len(s.parts), half).max(0) > 0))
            out.append(f"{_first(called(r))} leaves the band that 19 of 20 runs stay in. It does so {np.mean(over.reshape(len(s.parts), half).max(0) > 0) * 100:.0f} % of the time, first at {say(float(s.t[first]), 's')}, and by {say_(over[i])} at most, {where(i)}, after counting what the measurement can be off.")
        else:
            out.append(f"{_first(called(r))} stays inside the band that 19 of 20 of the {n} runs stay in{', but near its edge' if s.inside == 'edge' else ''}.")
        k = int(np.argmax(s.high - s.low))
        size = float(np.abs(np.median(rows, 0)).max())
        share = float(s.high[k] - s.low[k]) / size if size else math.inf
        out.append(f"That band rests on {n} runs and is up to {say_(s.high[k] - s.low[k])} wide, {where(k)}" + (". So wide a prediction is easily right, so inside says little" if share > .5 and s.inside in ("inside", "edge") else "") + ".")
        if s.strange:
            out.append("Its shape is like none of the runs, whatever their values.")
    if s.odd:
        same = [i for i in s.odd if (np.abs(s.runs[i] - s.real) <= s.error + s.noise + .1 * _width(rows, len(s.parts))).all()]
        numbers = in_words([str(s.which[i]) for i in s.odd])
        s.notes.append(f"Run{'s' * (len(s.odd) > 1)} {numbers} {'go' if len(s.odd) > 1 else 'goes'} quite another way than all the others and {'are' if len(s.odd) > 1 else 'is'} left out. Play {'them' if len(s.odd) > 1 else 'it'} to see whether that can be true.")
        if same:
            out.append(f"The real one did what run {s.which[same[0]]} does, which goes quite another way than all the others.")
    if s.inside == "few":
        out.append(few)
    elif s.inside == "outside" and len(s.real) == 1:
        out.append(f"By chance alone, a robot that is just as described would lie outside {n} runs about one time in {(n + 1) / 2:.0f}.")
    return out


def _first(text: str) -> str:
    return text[:1].upper() + text[1:]


# ---- a stand-in for the simulation, learnt from the runs that were done

class StandIn:
    """What one number of a run will be for any values, learnt from the runs. off is the most it was wrong on runs it hadn't seen, and off_near(v) on those that came out near v.
    It learns in two ways, from the few values that matter and from a little of each, and takes the one that was wrong least."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        tried = []
        for learn in (_learn, _learn_all):
            wrong = np.zeros(len(y))
            for part in range(FOLDS):
                mine = np.arange(len(y)) % FOLDS == part
                terms, by = learn(X[~mine], y[~mine])
                wrong[mine] = y[mine] - _columns(X[mine], terms) @ by
            tried.append((float((wrong ** 2).mean()), learn, wrong))
        _, learn, wrong = min(tried, key=lambda x: x[0])
        self.terms, self.by = learn(X, y)
        self.y, self.wrong = y, np.abs(wrong)
        self.off = 1.1 * float(self.wrong.max())
        self.knows = 1 - float((wrong ** 2).mean() / max(y.var(), 1e-300))
        self.uses = sorted({i for term in self.terms for i in term})

    def off_near(self, v: float) -> float:
        return 1.1 * float(self.wrong[np.argsort(np.abs(self.y - v))[:max(len(self.y) // 2, ENOUGH)]].max())

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return _columns(X, self.terms) @ self.by


FOLDS = 10


def _columns(X, terms) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), *(X[:, list(term)].prod(1) for term in terms)])


def _learn(X, y) -> tuple[list[tuple], np.ndarray]:
    """Adds the term that explains most of what is left, as long as it does so better than the best of as many that mean nothing."""
    from scipy.stats import f as chance
    n, d = X.shape
    terms, basis, left = [], np.full((n, 1), 1 / math.sqrt(n)), y - y.mean()
    whole = float(left @ left)
    while len(terms) < n // 4 and left @ left > 1e-10 * whole:
        used = sorted({i for term in terms for i in term})
        more = [c for c in dict.fromkeys([*((i,) for i in range(d)), *((i, i) for i in range(d)), *itertools.combinations(used, 2), *((i, i, i) for i in used)]) if c not in terms]
        if not more:
            break
        C = _columns(X, more)[:, 1:]
        size = np.linalg.norm(C, axis=0)
        C = C - basis @ (basis.T @ C)
        C = C - basis @ (basis.T @ C)
        own = np.linalg.norm(C, axis=0)
        gain = np.where(own > 1e-6 * np.maximum(size, 1e-12), (C.T @ left) ** 2 / np.maximum(own, 1e-300) ** 2, 0)
        i, room = int(np.argmax(gain)), n - len(terms) - 2
        rest = max(float(left @ left - gain[i]), 1e-300)
        if chance.sf(gain[i] / (rest / room), 1, room) * len(more) > .05:
            break
        q = C[:, i] / own[i]
        terms.append(more[i])
        basis, left = np.column_stack([basis, q]), left - q * (q @ left)
    return terms, np.linalg.lstsq(_columns(X, terms), y, rcond=None)[0]


def _learn_all(X, y) -> tuple[list[tuple], np.ndarray]:
    """A straight line in every value, each held back so that together they don't follow chance."""
    middle = X.mean(0)
    A = X - middle
    by = np.linalg.solve(A.T @ A + 3 * np.eye(X.shape[1]), A.T @ (y - y.mean()))
    return [(i,) for i in range(X.shape[1])], np.concatenate([[y.mean() - middle @ by], by])


def each_time(key: str) -> bool:
    """Whether a value is another one each time the robot is driven, so that what one drive says about it doesn't hold for the next."""
    return key.startswith("start(") or key.endswith((".charge", ".volts"))


@dataclass
class Told:
    """One number that a measurement fixes, with its stand-in and how far off the two together may be."""
    of: int                 # which result
    model: StandIn
    real: float
    allow: float


def _numbers(k: int, s: Seen, X: np.ndarray) -> list[Told]:
    """The few numbers that hold nearly all in which the runs differ."""
    if len(s.real) == 1:
        model, v = StandIn(X, s.runs[:, 0]), float(s.real[0])
        return [Told(k, model, v, float(s.error[0]) + model.off_near(v))]
    middle = s.runs.mean(0)
    out = []
    for way in _ways(s.runs - middle):
        model, v = StandIn(X, (s.runs - middle) @ way), float((s.real - middle) @ way)
        out.append(Told(k, model, v, model.off_near(v) + float(s.error @ np.abs(way) + np.linalg.norm(s.noise * way))))
    return out


def _miss(told: list[Told], X: np.ndarray, where=None) -> np.ndarray:
    """How far values miss what was measured, at worst. Up to 1 they agree with all of it."""
    return np.max([np.abs(t.model(X if where is None else X[:, where[t.of]]) - t.real) / max(t.allow, 1e-300) for t in told], 0)


def agreeing(told: list[Told], d: int, own: list[int], rng) -> np.ndarray | None:
    """Sets of values, each as likely as another, that agree with every measurement, or None if there are none. Each result has values of its own for what differs from drive to drive.
    It closes in: from all values to those that miss by less and less, each time with small steps from the ones that are left."""
    results = sorted({t.of for t in told})
    where, wide = {}, d
    for k in results:
        where[k] = np.arange(d)
        if k != results[0]:
            where[k][own] = np.arange(wide, wide + len(own))
            wide += len(own)
    X = rng.uniform(-1, 1, (CROWD, wide))
    miss = _miss(told, X, where)
    stuck, level = 0, math.inf
    while level > 1:
        new = max(float(np.quantile(miss, .4)), 1.0)
        stuck = stuck + 1 if new > .99 * level else 0
        if stuck > 8:
            return None
        level = min(new, level)
        keep = np.flatnonzero(miss <= level)
        pick = rng.choice(keep, CROWD)
        X, miss = X[pick], miss[pick]
        X, miss = _shuffle(told, X, miss, where, level, rng, 8 if level > 1 else 60)
    return X[:, :d]


def _shuffle(told, X, miss, where, level, rng, times):
    n, wide = X.shape
    for i in range(times):
        a, b = X[rng.integers(n, size=n)], X[rng.integers(n, size=n)]
        some = rng.random((n, wide)) < rng.choice([.15, .5, 1])
        new = X + np.where(some, (a - b) * rng.choice([.3, .7, 1]) + rng.normal(0, 1e-3, X.shape), 0)
        lucky = i % 3 == 2          # one value anywhere, so that those that don't matter stay spread out
        if lucky:
            j = rng.integers(wide, size=n)
            new = X.copy()
            new[np.arange(n), j] = rng.uniform(-1, 1, n)
        ok = (np.abs(new) <= 1).all(1)
        off = np.full(n, np.inf)
        if ok.any():
            off[ok] = _miss(told, new[ok], where)
        ok &= off <= level
        X, miss = np.where(ok[:, None], new, X), np.where(ok, off, miss)
    return X, miss


# ---- what explains it

def causes(told: list[Told], vary: list[dict], usual: np.ndarray, most: float = 1.0) -> list[dict]:
    """The fewest values that have to be other than usual to come out as measured, every choice of them, the least unusual first. most: how far to look, where 1 is the end of its range."""
    if float(_miss(told, usual[None])[0]) <= 1:
        return []
    weigh = np.zeros(len(vary))
    for t in told:
        for i in t.model.uses:
            ends = np.repeat(usual[None], 2, 0)
            ends[:, i] = -1, 1
            weigh[i] += abs(float(np.diff(t.model(ends))[0])) / max(t.allow, 1e-300)
    big = [int(i) for i in np.argsort(-weigh) if weigh[i] > .2][:8]
    for many, grid in ((1, 801), (2, 81), (3, 27)) if most == 1 else ((1, 801),):
        out = []
        for them in itertools.combinations(big, many):
            axes = [np.linspace(-most, most, grid)] * many
            spots = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], 1)
            X = np.repeat(usual[None], len(spots), 0)
            X[:, them] = spots
            miss = _miss(told, X)
            fine = miss <= 1
            if not fine.any():
                continue
            away = np.abs(spots - usual[list(them)]).sum(1)
            i = int(np.argmin(np.where(fine, miss + .1 * away, np.inf)))
            out.append({"which": list(them), "at": X[i], "from": spots[fine].min(0), "to": spots[fine].max(0), "away": float(away[i])})
        if out:
            return sorted(out, key=lambda c: c["away"])
    return []


def _value(u: dict, x: float) -> float:
    return (u["low"] + u["high"]) / 2 + x * (u["high"] - u["low"]) / 2


def _show(u: dict, x: float) -> str:
    return trials.between_words(u["unit"], *(2 * [float(f"{_value(u, x):.3g}")])).removeprefix("always ")


def _in_words(c: dict, vary: list[dict], usual: np.ndarray) -> str:
    return in_words([f"{_other(vary[i], c['at'][i] > usual[i])} (about {_show(vary[i], c['at'][i])}, where {_show(vary[i], usual[i])} is usual)" for i in c["which"]])


def _other(u: dict, more: bool) -> str:
    """What is other than usual. Only of some things can one say that there is more or less."""
    if u["key"].startswith(("lean(", "start(")) or u["key"] == "temperature" or u["label"] == u["key"]:
        return f"another {u['label']}" if u["label"] == "temperature" or u["label"] == u["key"] else {"l": "a floor that leans about ", "s": "another start in "}[u["key"][0]] + u["key"][:-1].partition("(")[2]
    return f"{'more' if more else 'less'} {u['label']}"


def tell_apart(found: list[dict], X: np.ndarray, lines: list[dict], results: list[Seen], params: dict) -> str:
    """The one thing whose outcome differs most between the explanations, out of what every run kept."""
    known = {expression(s.given["what"], s.given["take"]) for s in results if not s.given.get("recording")}
    known |= {q for s in results if s.given.get("recording") for q in reads(s.given)}
    points, best = np.array([c["at"] for c in found[:4]]), (0, 0.0, None)
    for q in lines[0]:
        kind = q.partition("(")[0]
        if kind not in ("went", "speed", "heading", "V", "I", "charge") or q in known or isinstance(lines[0][q], str):
            continue
        for take in ("end", "change", "highest", "average"):
            if (text := expression(q, take)) in known or take == "end" and kind == "heading" or take == "change" and kind in ("went", "speed"):
                continue
            y = np.array([goals.value(_Kept(row), text, params)[0] for row in lines])
            if not np.isfinite(y).all() or np.ptp(y) < 1e-12:
                continue
            model = StandIn(X, y)
            if model.knows < .5:
                continue
            got, sure = model(points), model.off + EXACT.get(lines[0][q].unit, 0)
            gaps = [abs(a - b) / sure for a, b in itertools.combinations(got, 2)]
            score = sum(g > 1.5 for g in gaps), min(sum(gaps), 1e6)
            if score[0] and score > best[:2]:
                best = *score, ({"what": q, "take": take}, lines[0][q].unit, got)
    return best[2]


def _by_itself(key: str) -> str:
    m = re.match(r"(\w+)\s*\(", key)
    return HOW.get(m[1] if m else key.rpartition(".")[2], "measure it by itself")


# ---- all together

def compare(root, design, make: bool = False, processes: int | None = None, python: str | None = None) -> dict:
    """Everything that was measured of the movement tried last, beside its runs. The design stays as it is. make: simulate runs again of which something needed wasn't kept."""
    table = given(root)
    folder = of_movement(root, design)
    s = trials._set(str(folder))
    mine = {k: r for k, r in table.items() if moves.same(r["ask"], s["ask"])}
    out = {"folder": str(folder), "set": s, "results": [], "wrong": {}, "other": {k: r.get("movement") or "another movement" for k, r in table.items() if k not in mine}, "unread": 0,
           "changed": [k for k, r in mine.items() if r["print"] != s["print"]], "explains": [], "narrow": [], "apart": "", "mark": s["mark"]}
    if not mine:
        return out
    need = list(dict.fromkeys(q for r in mine.values() for q in reads(r)))
    if left := trials.unread(folder, need):
        if not make:
            return {**out, "unread": len(left)}
        trials.reread(folder, need, processes, python)
    rows = [r for r in trials.rows(folder) if r["n"] and "refused" not in r]
    if len(rows) < 3:
        raise CommandError("too few runs are done to compare with")
    for name, r in mine.items():
        try:
            got = seen(root, design, folder, name, r, [x["n"] for x in rows])
            judge(got)
            if got.inside == "outside" and len(got.parts) == 2:
                half = len(got.real) // 2
                other = replace(got, real=got.real * np.repeat([1, -1], half), notes=[], said=[])
                judge(other)
                if other.inside in ("inside", "edge") and not other.strange:
                    got.said.append("Seen in a mirror it would fit. Many cameras count y downwards: if yours does, turn the sign of y round in the file and load it again.")
            out["results"].append(got)
        except CommandError as e:
            out["wrong"][name] = str(e)
    out["runs"] = len(rows)
    _explain(out, rows, design.params)
    _as_now(out, trials.ranges(design.data))
    return out


def _as_now(out: dict, now: dict[str, dict]):
    """Only what is narrower than the ranges are now, because they may have been narrowed since the runs."""
    narrow, done = [], []
    for x in out["narrow"]:
        a, b = now[x["key"]]["between"] if x["key"] in now else x["was"]
        low, high = max(a, x["to"][0]), min(b, x["to"][1])
        if low > high:
            out["explains"].append(f"The {x['label']} is kept between {trials.between_words(x['unit'], a, b)} now, and what was measured asks for {trials.between_words(x['unit'], *x['to'])}. One of the two is wrong.")
        elif [low, high] == [a, b]:
            done.append(x["label"])
        else:
            narrow.append({**x, "was": [a, b], "to": [low, high]})
    if done:
        out["explains"].append(f"The {'range' if len(done) == 1 else 'ranges'} of {in_words(done)} already {'agrees' if len(done) == 1 else 'agree'} with it. Run them again to see what is predicted now.")
    out["narrow"] = narrow


def _explain(out: dict, rows: list[dict], params: dict):
    every = len(rows)
    results = [r for r in out["results"] if len(r.runs) == every and not r.strange]
    part = [r.name for r in out["results"] if len(r.runs) < every]
    vary = [u for u in out["set"]["vary"] if u["low"] < u["high"]]
    off = [r for r in out["results"] if r.inside in ("edge", "outside", "few")]
    say_ = out["explains"].append
    if odd := [r.name for r in out["results"] if r.strange]:
        say_(f"No value explains the shape of {in_words(odd)}, so the model itself is missing something, or {'it is' if len(odd) == 1 else 'they are'} of another movement. No range is narrowed with {'it' if len(odd) == 1 else 'them'}.")
    if part:
        say_(f"Some runs never get to where {in_words(part)} could be read, so no range is narrowed with {'it' if len(part) == 1 else 'them'}.")
    if not results:
        return
    if len(rows) < ENOUGH:
        say_(f"{len(rows)} runs are too few to see which values matter. Do at least {ENOUGH}, and better 50.")
        return
    odd = sorted({i for r in results for i in r.odd})
    rows = [x for i, x in enumerate(rows) if i not in odd]
    results = [replace(r, runs=np.delete(r.runs, odd, 0)) for r in results]
    middle = np.array([(u["low"] + u["high"]) / 2 for u in vary])
    half = np.array([(u["high"] - u["low"]) / 2 for u in vary])
    X = (np.array([[r["values"][u["key"]] for u in vary] for r in rows]) - middle) / half
    usual = np.clip((np.array([u["usual"] for u in vary]) - middle) / half, -1, 1)
    told = [t for k, r in enumerate(results) for t in _numbers(k, r, X)]
    known = [t for t in told if t.model.knows > .5]
    blind = [r.name for k, r in enumerate(results) if not any(t.of == k for t in known)]
    if blind:
        say_(f"The runs don't show which values decide {in_words(blind)}, so {'it' if len(blind) == 1 else 'they'} can't be explained or used to narrow a range yet. More runs may show it.")
    known = [t for t in told if results[t.of].name not in blind]
    if not known:
        return
    off = [r for r in off if not r.strange and r.name not in blind]
    own = [i for i, u in enumerate(vary) if each_time(u["key"])]
    rng = np.random.default_rng(7)
    crowd = agreeing(known, len(vary), own, rng)
    if crowd is None:
        if not off:
            say_("It lies inside, and yet no values inside the ranges give just this. So no range is narrowed with it.")
            return
        _nothing(out, known, results, vary, usual, own, rng)
        return
    if off and not _why(out, off, known, results, vary, usual, crowd, X, rows, params):
        return
    _narrower(out, known, results, vary, crowd)


def _nothing(out, known, results, vary, usual, own, rng):
    say_, ks = out["explains"].append, sorted({t.of for t in known})
    alone = len(ks) > 1 and all(agreeing([t for t in known if t.of == k], len(vary), own, rng) is not None for k in ks)
    if alone:
        say_(f"Each of these can be explained by itself, but no values inside the ranges explain {in_words([results[k].name for k in ks])} together. Measure one of them again. If it stays so, the model itself is missing something.")
        return
    say_("Nothing inside the ranges explains this. So the model itself is missing something, a range is wrong, or this is another movement. No range is narrowed, because that would only force a fit.")
    if wide := [c for c in causes(known, vary, usual, 2.5) if _value(vary[c["which"][0]], c["at"][c["which"][0]]) > 0 or vary[c["which"][0]]["low"] < 0]:
        say_("If it is a range that is wrong, this would do it: " + "; or ".join(f"{_in_words(c, vary, usual)}, and its range is {trials.between_words(vary[c['which'][0]]['unit'], vary[c['which'][0]]['low'], vary[c['which'][0]]['high'])}" for c in wide[:3]) +
             ". That lies beyond what was tried, so it is a guess: measure it, or widen the range and run again.")


def _why(out, off, known, results, vary, usual, crowd, X, rows, params) -> bool:
    """Say which values explain it. Whether a few do."""
    say_ = out["explains"].append
    found = causes(known, vary, usual)
    out["causes"] = [{"keys": [vary[i]["key"] for i in c["which"]], "values": [_value(vary[i], c["at"][i]) for i in c["which"]]} for c in found]
    names = in_words([r.name for r in off])
    if not found and float(_miss(known, usual[None])[0]) <= 1:
        say_(f"{names}: with every value at its usual it already fits, as closely as these runs can tell.")
        return True
    if not found:
        moved = np.abs(crowd.mean(0))
        big = [int(i) for i in np.argsort(-moved) if moved[i] > .25][:5]
        say_(f"{names}: no one, two or three values explain it, only many at once" + (f", above all {in_words([_other(vary[i], crowd[:, i].mean() > 0) for i in big])}" if big else "") + ". That is unlikely, so look for what the model is missing. No range is narrowed, because that would only force a fit.")
        return False
    say_(f"What best explains {names}: {_in_words(found[0], vary, usual)}.")
    close = [c for c in found[1:] if c["away"] < found[0]["away"] + .6]
    if not close:
        return True
    say_(f"{len(close)} other explanation{'s fit' if len(close) > 1 else ' fits'} about as well: " + "; or ".join(_in_words(c, vary, usual) for c in close[:4]) + ("; and more" if len(close) > 4 else "") + ". This measurement can't tell them apart.")
    lines = [trials.lines(out["folder"], r["n"]) for r in rows]
    if best := tell_apart([found[0], *close], X, lines, results, params):
        r, unit, got = best
        got = [0.0 if abs(v) < EXACT.get(unit, 0) / 2 else v for v in got]
        say_(f"To tell them apart, measure {called(r)}: " + in_words([f"about {say(float(f'{v:.2g}') if abs(v) < 1e4 else float(v), unit)} with {_short(c, vary, usual)}" for v, c in zip(got, [found[0], *close[:3]])]) + ".")
        out["apart"] = expression(r["what"], r["take"])
    else:
        key = vary[next((i for i in found[0]["which"] if not all(i in c["which"] for c in close)), found[0]["which"][0])]
        say_(f"Nothing else about this movement tells them apart. Measure {'whether the' if key['key'].startswith('lean(') else 'the'} {key['label']} by itself: {_by_itself(key['key'])}.")
        out["apart"] = key["key"]
    return True


def _short(c, vary, usual) -> str:
    return in_words([_other(vary[i], c["at"][i] > usual[i]) for i in c["which"]])


def _narrower(out, known, results, vary, crowd):
    """The ranges that agree with every measurement, for the values that this says something about."""
    used = {i for t in known for i in t.model.uses}
    names = [results[k].name for k in sorted({t.of for t in known})]
    for i in sorted(used):
        u = vary[i]
        if each_time(u["key"]):
            continue
        a, b = crowd[:, i].min(), crowd[:, i].max()
        room = .03 * (b - a) + .01
        a, b = max(a - room, -1), min(b + room, 1)
        if b - a > 2 * .85:
            continue
        low, high = (u["low"] if a == -1 else _neat(_value(u, a), -1, u), u["high"] if b == 1 else _neat(_value(u, b), 1, u))
        why = f"agrees with what was measured on {datetime.date.today():%d %B %Y}: {', '.join(names)}"
        out["narrow"].append({"key": u["key"], "label": u["label"], "unit": u["unit"], "was": [u["low"], u["high"]], "to": [low, high], "why": why + (f". Before that, {u['why']}" if u["own"] and "agrees with" not in u["why"] else "")})
    used_before = sorted({n for u in vary if u["own"] and "agrees with what was measured" in u["why"] for n in names if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", u["why"])})
    if used_before:
        out["explains"].append(f"The ranges were already narrowed with {in_words(used_before)}, so that {'it agrees' if len(used_before) == 1 else 'they agree'} now proves nothing. Only a new measurement tests the prediction.")


def _neat(v: float, way: int, u: dict) -> float:
    """Rounded away from the middle, to a hundredth of the range."""
    step = 10 ** math.floor(math.log10((u["high"] - u["low"]) / 100))
    return min(max(float(f"{(math.floor if way < 0 else math.ceil)(v / step) * step:.10g}"), u["low"]), u["high"])


def commands(r: dict) -> list[dict]:
    """What narrows the ranges, to be applied together so that one undo takes it all back."""
    return [{"do": "set_range", "what": x["key"], "between": x["to"], "why": x["why"]} for x in r["narrow"]]


def changes(r: dict) -> list[str]:
    return [f"{_first(x['label'])}: {trials.between_words(x['unit'], *x['to'])}, where it was {trials.between_words(x['unit'], *x['was'])}" for x in r["narrow"]]


VERDICT = {"inside": "inside", "edge": "at the edge", "outside": "OUTSIDE", "few": "beyond every run, but there are too few runs"}


def words(r: dict) -> list[str]:
    out = [t for s in r["results"] for t in (f"{s.name}: {VERDICT[s.inside]}.", *(f"  {t}" for t in s.said))] + about(r)
    if r["narrow"]:
        out += ["These ranges agree with what was measured. Nothing has been changed yet:", *(f"  {t}" for t in changes(r))]
    return out or ["Nothing real has been given yet for this movement. Give a number that was measured, or a recording."]


def about(r: dict) -> list[str]:
    """What there is to say about all results together."""
    out = list(r["explains"])
    if any(s.inside in ("inside", "edge") for s in r["results"]):
        out.append("Inside isn't proof: it only means that the measurement doesn't contradict the prediction.")
    out += [f"{k} can't be compared: {why}" for k, why in r["wrong"].items()]
    out += [f"{k} is of {m}, and these runs are of {r['set']['movement'] or 'another movement'}, so it isn't compared." for k, m in r["other"].items()]
    out += dict.fromkeys(t for s in r["results"] for t in s.notes)
    if r["changed"]:
        out.append(f"The design has changed since {in_words(r['changed'])} {'was' if len(r['changed']) == 1 else 'were'} measured. It counts only if the real robot is as the design is now.")
    if r["unread"]:
        out.append(f"{r['unread']} runs have to be done again to read this from them.")
    return out

