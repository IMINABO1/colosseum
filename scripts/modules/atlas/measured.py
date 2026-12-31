"""Real measurements from files: reading them, keeping them beside the design, laying them over a simulation, and finding the values that make the simulation match."""
from __future__ import annotations

import copy
import csv
import datetime
import hashlib
import io
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import runs
from .doc import CommandError, Design, locked, real
from .elec.library import in_words, parse_value, props_of
from .runs import Line, say

FOLDER = "measured"
MOST_BYTES = 400_000_000
MOST_DRAWN = 20000          # points of a line that go in a picture
ENOUGH = 4000               # points that a fit looks at
G = 9.80665


# ---- units

def _table() -> dict[str, tuple[str, float, float]]:
    out = {}
    for u in ("V", "A", "W", "Ω", "Hz", "s", "F", "H", "Pa", "N", "T", "N m"):
        for p, k in (("", 1), ("p", 1e-12), ("n", 1e-9), ("u", 1e-6), ("m", 1e-3), ("k", 1e3), ("M", 1e6), ("G", 1e9)):
            out[p + u.replace(" ", "")] = (u, k, 0.0)
    more = {"mm": {"nm": 1e-6, "um": 1e-3, "mm": 1, "cm": 10, "m": 1e3, "km": 1e6, "in": 25.4, "inch": 25.4, "ft": 304.8, "metre": 1e3, "meter": 1e3, "millimetre": 1, "millimeter": 1, "centimetre": 10, "centimeter": 10},
            "m/s": {"m/s": 1, "mm/s": 1e-3, "cm/s": .01, "km/h": 1 / 3.6, "kph": 1 / 3.6, "mph": .44704, "ft/s": .3048, "ms-1": 1},
            "m/s²": {"m/s2": 1, "ms-2": 1, "m/s/s": 1, "mm/s2": 1e-3, "cm/s2": .01, "g-force": G, "gee": G},
            "°": {"deg": 1, "degree": 1, "°": 1, "rad": 180 / math.pi, "radian": 180 / math.pi, "rev": 360, "turn": 360, "mrad": .18 / math.pi},
            "rad/s": {"rad/s": 1, "deg/s": math.pi / 180, "°/s": math.pi / 180, "dps": math.pi / 180, "rpm": math.pi / 30, "r/min": math.pi / 30, "rev/min": math.pi / 30, "rps": 2 * math.pi, "rev/s": 2 * math.pi},
            "°C": {"°C": 1, "degC": 1, "celsius": 1}, "N m": {"Ncm": .01, "N-m": 1, "kgcm": .01 * G, "kgfcm": .01 * G}, "N": {"gf": G / 1000, "kgf": G, "newton": 1}, "g": {"kg": 1000, "mg": 1e-3, "gram": 1},
            "Pa": {"hPa": 100, "bar": 1e5, "mbar": 100, "pascal": 1, "psi": 6894.757}, "T": {"gauss": 1e-4, "tesla": 1}, "%": {"%": 1, "percent": 1}, "dB": {"dB": 1}, "Ω": {"ohm": 1, "kohm": 1e3, "Mohm": 1e6},
            "s": {"sec": 1, "second": 1, "millisecond": 1e-3, "msec": 1e-3, "microsecond": 1e-6, "usec": 1e-6, "nanosecond": 1e-9, "min": 60, "minute": 60, "h": 3600, "hour": 3600},
            "V": {"volt": 1, "millivolt": 1e-3, "microvolt": 1e-6}, "A": {"amp": 1, "ampere": 1, "milliamp": 1e-3, "milliampere": 1e-3, "microamp": 1e-6}, "W": {"watt": 1, "milliwatt": 1e-3}, "Hz": {"hertz": 1},
            "": {k: 1 for k in ("bit", "raw", "adu", "lsb", "count", "counts", "adc", "logic", "digital", "unitless", "none", "-", "")}}
    for u, words in more.items():
        out |= {w: (u, k, 0.0) for w, k in words.items()}
    out |= {"°F": ("°C", 5 / 9, -160 / 9), "degF": ("°C", 5 / 9, -160 / 9), "fahrenheit": ("°C", 5 / 9, -160 / 9), "K": ("°C", 1, -273.15), "kelvin": ("°C", 1, -273.15)}
    return out


UNITS = _table()
_LOWER = {}
for _k in UNITS:                        # "MV" could be either of two, so only what is one thing in small letters is found that way
    _LOWER.setdefault(_k.lower(), set()).add(UNITS[_k])
TAILS = {"ns", "us", "µs", "ms", "sec", "secs", "seconds", "uv", "mv", "ua", "ma", "mw", "khz", "hz", "deg", "degrees", "rad", "rpm", "dps", "mm", "cm", "volts", "amps", "percent", "ohms"}      # what a name such as speed_rpm can end in
ACCEL = re.compile(r"acc|grav|g.?force|^a_?[xyz]$", re.I)
WARM = re.compile(r"temp|therm", re.I)
WEIGHT = re.compile(r"mass|weigh|load|scale", re.I)


def unit_of(text: str, name: str = "") -> tuple[str, float, float] | None:
    """What a unit is in Atlas's own: (unit, times, plus). name: what it measures, because g and C are short for several."""
    t = str(text).strip().strip("[](){}\"'").replace("μ", "u").replace("µ", "u").replace("²", "2").replace("Ω", "Ω").replace("º", "°").replace("⁻¹", "-1")
    t = re.sub(r"[\s·⋅*^_]", "", t)
    if t in ("g", "G", "mg") and ACCEL.search(name):
        return "m/s²", G / (1000 if t == "mg" else 1), 0.0
    if t == "g":
        return ("g", 1.0, 0.0) if WEIGHT.search(name) else None
    if t in ("C", "F", "c", "f") and WARM.search(name):
        return UNITS["°C" if t in "Cc" else "°F"]
    if t in UNITS:
        return UNITS[t]
    for w in (t.lower(), t.lower().removesuffix("s")):
        if len(got := _LOWER.get(w, ())) == 1:
            return next(iter(got))
    return None


def _named(cell: str) -> tuple[str, str]:
    """A heading as its name and its unit, if it has one."""
    cell = cell.strip().strip('"').strip()
    if m := re.fullmatch(r"(.*?)\s*[(\[]([^()\[\]]*)[)\]]\s*(.*)", cell):
        name = f"{m[1]} {m[3]}".strip()
        if m[2].strip() and (unit_of(m[2], name) or m[2].strip() in ("g", "G", "C", "F")):
            return name, m[2].strip()
    if m := re.fullmatch(r"(.*\w)\s*[,/]\s*([^\s,/]+(?:/\S+)?)", cell):
        if unit_of(m[2], m[1]):
            return m[1], m[2]
    if m := re.fullmatch(r"(.*[^\W_])[_\s]+([A-Za-zµ°%]+)", cell):
        if m[2].lower() in TAILS or m[2] == "s" and re.search(r"time|^t$", m[1], re.I) or WARM.search(m[1]) and m[2] in ("C", "F", "c", "f"):
            return m[1], m[2]
    return cell, ""


# ---- what a file holds

@dataclass
class Column:
    name: str
    unit: str | None            # Atlas's own, "" for a plain number or a level, None when nobody said
    y: np.ndarray


@dataclass
class Sheet:
    """A file's measurements, in Atlas's own units, against time in s."""
    x: np.ndarray
    columns: list[Column]
    holds: bool = False         # each value stays until the next, as a logic analyser writes it
    notes: list[str] = field(default_factory=list)
    name: str = ""
    source: str = ""
    taken: str = ""             # the file's own date
    loaded: str = ""
    print: str = ""
    settings: dict = field(default_factory=dict)

    def line(self, name: str = "") -> Line:
        """One column. The only one when it isn't named."""
        if not name and len(self.columns) == 1:
            c = self.columns[0]
        else:
            low = name.strip().lower()
            found = [c for c in self.columns if c.name == name.strip()] or [c for c in self.columns if low and c.name.lower() == low] or [c for c in self.columns if low and low in c.name.lower()]
            if len(found) != 1:
                raise CommandError(f"{'say which column to use' if not name else f'{name!r} is ' + ('no column' if not found else 'more than one column')} of {self.name or 'this file'}; there is {', '.join(c.name for c in self.columns)}")
            c = found[0]
        good = ~np.isnan(c.y)
        if good.sum() < 2:
            raise CommandError(f"{c.name} has no numbers to read")
        return Line(c.name, c.unit, self.x[good], c.y[good])


NUMBER = r"[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+]?\d+)?"
CLOCK = re.compile(r"(?:(\d{4})-(\d\d)-(\d\d)[T ]|\d{1,2}[./]\d{1,2}[./]\d{2,4} )?(\d{1,2}):(\d\d):(\d\d(?:[.,]\d+)?)(?:Z|[-+]\d\d:?\d\d)?")
MISSING = {"", "nan", "-", "--", "---", "n/a", "na", "null", "none", "ol", "inf", "-inf", "+inf", "infinity"}
PAIR = re.compile(rf"([A-Za-zµ°%][\w .()/°%µ²^-]*?)\s*[:=]\s*({NUMBER})(?:\s*([A-Za-zµ°Ω%][A-Za-zµ°Ω%/²^]*2?)(?!\w*\s*[:=]))?")
STAMP = re.compile(r"\s*(\d{1,2}:\d\d:\d\d[.,]\d+)\s*->\s?")
IS_TIME = re.compile(r"time|^t$|elapsed|zeit|temps|tiempo|tempo|tijd|^x-axis$|seconds?$|millis|micros", re.I)


def _value(cell: str, comma: bool) -> float | None:
    """A cell as a number: not a number when it is empty, None when it is something else."""
    c = cell.strip().strip('"').strip()
    if c.lower() in MISSING:
        return math.nan
    if "_" in c:
        return None
    if comma:
        if "." in c:
            if not re.fullmatch(r"[-+]?\d{1,3}(\.\d{3})+(,\d+)?", c):
                return None
            c = c.replace(".", "")
        c = c.replace(",", ".")
    try:
        return float(c)
    except ValueError:
        return None


def _clock(cell: str) -> float | None:
    m = CLOCK.fullmatch(cell.strip().strip('"'))
    if not m:
        return None
    day = datetime.date(int(m[1]), int(m[2]), int(m[3])).toordinal() if m[1] else 0
    return (day - 719163) * 86400.0 * bool(m[1]) + int(m[4]) * 3600 + int(m[5]) * 60 + float(m[6].replace(",", "."))


def _with_unit(cell: str, comma: bool) -> tuple[float, str] | None:
    m = re.fullmatch(rf"({NUMBER})\s*([^\d\s.,][^\d]*2?)", cell.strip().strip('"').strip())
    v = _value(m[1], comma) if m else None
    return (v, m[2]) if m and v is not None and (unit_of(m[2]) or m[2] in ("g", "G")) else None


def _split(line: str, sep: str) -> list[str]:
    if sep == " ":
        return line.split()
    if '"' in line:
        return next(csv.reader([line], delimiter=sep), [])
    return line.split(sep)


def _is_data(cells: list[str], comma: bool) -> bool:
    some = False
    for c in cells:
        v = _value(c, comma)
        if v is None and _clock(c) is None and _with_unit(c, comma) is None:
            return False
        some = some or bool(c.strip().strip('"'))
    return some


def decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw[:4] == b"PK\x03\x04" or raw[:4] == b"\xd0\xcf\x11\xe0":
        raise CommandError("this is a spreadsheet or a packed file, not a table of text; save it as CSV first")
    if b"\0" in raw[:4096]:
        raise CommandError("this isn't a table of text. Export the measurement as CSV from the instrument or its program")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


@dataclass
class _Raw:
    """A file split up, before anyone has said what is what."""
    names: list[str]
    units: list[str]
    rows: list[list[str]]
    comma: bool
    about: dict[str, list[str]]
    notes: list[str]
    start: float | None = None      # for files with the time of the first row and the step, and no time of their own
    step: float | None = None
    stamps: list[str] | None = None
    said: dict[int, str] = field(default_factory=dict)      # what the units in the cells themselves were


def _logged(lines: list[str]) -> _Raw | None:
    """Lines such as "t: 0.1 speed: 12", as a program prints them."""
    stamps = [STAMP.match(s) for s in lines]
    bare = [s[m.end():] if m else s for s, m in zip(lines, stamps)]
    sample = [s for s in bare if s.strip()][:400]
    comma = any(re.search(r"[:=]\s*[-+]?\d+,\d", s) for s in sample) and not any(re.search(r"[:=]\s*[-+]?\d+\.\d", s) for s in sample)
    found = lambda s: PAIR.findall(s if comma else re.sub(r",(?=\s*[^\d\s])|,\s+", " ; ", s))
    labels = Counter(tuple(p[0].strip() for p in found(s)) for s in sample)
    labels.pop((), None)
    if not labels or (top := labels.most_common(1)[0])[1] < max(3, .5 * len(sample)):
        return None
    names, rows, kept, units, other = list(top[0]), [], [], [""] * len(top[0]), 0
    for s, m in zip(bare, stamps):
        got = found(s)
        if tuple(p[0].strip() for p in got) != top[0]:
            other += bool(s.strip())
            continue
        rows.append([p[1] for p in got])
        kept.append(m[1] if m else "")
        units = [u or (p[2] if unit_of(p[2], n) or p[2] == "g" else "") for u, p, n in zip(units, got, names)]
    split = [_named(n) for n in names]
    notes = [f"{other} other line{'s' * (other > 1)} {'was' if other == 1 else 'were'} left out."] if other else []
    return _Raw([n for n, _ in split], [u or v for u, (_, v) in zip(units, split)], rows, comma, {}, notes, stamps=kept if all(kept) else None)


def _dialect(lines: list[str], separator: str, decimal: str) -> tuple[str, bool]:
    """What stands between the cells, and whether decimals have a comma: the pair with which most lines in a row are numbers."""
    best, at = (0, 0), (",", False)
    seps = {"tab": "\t", "\\t": "\t", "space": " ", "comma": ",", "semicolon": ";"}
    for sep in [seps.get(separator, separator)] if separator else ["\t", ";", ",", "|", " "]:
        for comma in [decimal == ","] if decimal else [False, True]:
            if sep == "," and comma:
                continue
            run = most = wide = 0
            for s in lines:
                cells = _split(s, sep)
                good = _is_data(cells, comma)
                run = run + 1 if good else 0
                if run > most:
                    most, wide = run, sum(bool(c.strip()) for c in cells)
            if most and (most > 1.2 * best[0] or most > .8 * best[0] and wide > best[1]):
                best, at = (most, wide), (sep, comma)
    if best[0] < 2:
        cells = [c.strip() for s in lines for c in re.split(r"[;\t|]", s)]
        dot, comma = (next((c for c in cells if re.fullmatch(rf"[-+]?\d+{k}\d+", c)), "") for k in (r"\.", ","))
        if dot and comma:
            raise CommandError(f"some numbers have a dot and others a comma, such as {dot} and {comma}. Save the file with one kind of decimal")
        raise CommandError("there is no table of numbers in this file that Colosseum can find. It should have a row for each moment, with the numbers separated by commas, semicolons, tabs or spaces")
    return at


def _split_up(text: str, separator: str = "", decimal: str = "") -> _Raw:
    lines = [s.rstrip("\r") for s in text.split("\n")]
    if not separator and (got := _logged(lines)):
        return got
    stamps = [STAMP.match(s) for s in lines]
    marked = sum(map(bool, stamps)) > .5 * sum(bool(s.strip()) for s in lines)
    if marked:
        lines = [s[m.end():] if m else "" for s, m in zip(lines, stamps)]
    remarks = [s.lstrip("#;%/ ").strip() for s in lines[:200] if s[:1] in ("#", ";", "%") or s[:2] == "//"]
    where = [i for i, s in enumerate(lines) if s.strip() and not (s[:1] in ("#", ";", "%") or s[:2] == "//")]
    if where and re.match(r'"?record length"?\s*,', lines[where[0]], re.I) and _is_data(_split(lines[where[0]], ",")[3:5], False):
        return _tektronix([_split(lines[i], ",") for i in where])
    if len(where) < 2:
        raise CommandError("there are no measurements in this file")
    looked = [lines[i] for i in where[:400]] + ([lines[i] for i in where[-200:]] if len(where) > 400 else [])
    sep, comma = _dialect(looked, separator, decimal)
    if sep in ";\t| " and not decimal:
        _commas(looked, sep, comma)
    ahead = lambda k: [len(c) if _is_data(c := _split(lines[i], sep), comma) else 0 for i in where[k:k + 10]]
    first = next((k for k in range(len(where)) if (n := ahead(k))[0] and sum(q == n[0] for q in n) >= .5 * len(n)), None)      # where numbers go on, not a number in the lines above them
    if first is None:
        raise CommandError("most lines between the numbers in this file are something else, so Colosseum can't find the table; leave only the table in it")
    head = [_split(lines[i], sep) if sep != " " else re.split(r"\s{2,}|\t", lines[i].strip()) for i in where[:first]]
    rows, kept, odd = [], [], 0
    for i in where[first:]:
        cells = _split(lines[i], sep)
        if _is_data(cells, comma):
            rows.append(cells)
            kept.append(stamps[i][1] if marked else "")
        else:
            odd += 1
    wide = Counter(len(r) for r in rows).most_common(1)[0][0]
    short = sum(len(r) != wide for r in rows)
    rows, kept = [r for r in rows if len(r) == wide], [k for r, k in zip(rows, kept) if len(r) == wide]
    notes = [f"{odd + short} line{'s' * (odd + short > 1)} didn't fit the table and {'was' if odd + short == 1 else 'were'} left out."] if odd + short else []
    if sep == " " and head and len(head[-1]) != wide and len(words := " ".join(head[-1]).split()) == wide:
        head[-1] = words
    out = _Raw([""] * wide, [""] * wide, rows, comma, {}, notes, stamps=kept if marked else None)
    _headings(out, head, remarks, wide)
    return out


def _commas(lines: list[str], sep: str, comma: bool):
    """Refuses what could be read in two ways."""
    cells = [c.strip().strip('"') for s in lines for c in _split(s, sep)]
    cells = [c for c in cells if re.fullmatch(NUMBER, c)]
    dots, commas = [c for c in cells if "." in c], [c for c in cells if "," in c]
    mark, own = (",", commas) if comma else (".", dots)
    if comma and commas and not dots and all(re.fullmatch(r"[-+]?[1-9]\d{0,2},\d{3}", c) for c in commas):
        raise CommandError(f"{commas[0]} could be a decimal or a thousand. Say decimal=\",\" if the comma is a decimal one, or save the file without separators for thousands")
    if dots and commas and own:
        raise CommandError(f"some numbers have a dot and others a comma, such as {dots[0]} and {commas[0]}. Say which one is the decimal, with decimal=\"{mark}\"")


def _tektronix(rows: list[list[str]]) -> _Raw:
    """Older Tektronix scopes write what was set in the first columns, beside the first rows of the time and the voltage."""
    about = {r[0].strip().strip('"').lower(): [c.strip() for c in r[1:3]] for r in rows if r and r[0].strip().strip('"')}
    of = lambda k: next((c for c in about.get(k, []) if c), "")
    wide = min(sum(_value(c, False) is not None and bool(c.strip()) for c in r[3:]) for r in rows[:5])
    scale = _value(of("yzero"), False), of("vertical units")
    return _Raw(["time", *[of("source") or "CH1" if k == 0 else f"column {k + 2}" for k in range(wide - 1)]], [of("horizontal units") or "s", *[scale[1]] * (wide - 1)], [r[3:3 + wide] for r in rows if len(r) >= 3 + wide], False, about, [])


def _headings(out: _Raw, head: list[list[str]], remarks: list[str], wide: int):
    """Names and units from the lines over the table."""
    clean = [[c.strip().strip('"').strip() for c in r] for r in head]
    out.about = {r[0].rstrip(":").lower(): r[1:] for r in clean if len(r) > 1 and r[0]}
    said = " ".join([*remarks, *(" ".join(r) for r in clean)])
    if m := re.search(rf"samplerate\s*:\s*({NUMBER})\s*([kMG]?)Hz", said, re.I):
        out.start, out.step = 0.0, 1 / (float(m[1]) * {"": 1, "k": 1e3, "M": 1e6, "G": 1e9}[m[2]])
    if (a := re.search(rf"\bt0\s*=\s*({NUMBER})", said)) and (b := re.search(rf"\btInc\s*=\s*({NUMBER})", said, re.I)):
        out.start, out.step = float(a[1]), float(b[1])
        clean = [[c for c in r if not re.match(r"(t0|tInc)\s*=", c, re.I)] for r in clean]
    top = next((r for r in reversed(clean) if any(c.lower() == "increment" for c in r)), None)
    if top:                     # Rigol: the time of the first row and the step stand beside the units
        i, below = [c.lower() for c in top].index("increment"), clean[clean.index(top) + 1:]
        got = [_value(r[i], False) for r in below if len(r) > i]
        if got and got[0]:
            out.start, out.step = _value(below[0][i - 1], False) or 0.0, got[0]
            clean = [r[:i - 1] if r is top else ["raw", *r[1:i - 1]] for r in clean]
            out.names[0] = "row"
    filled = [r for r in clean if len([c for c in r if c]) >= min(2, wide) and len(r) <= wide + 1 or wide == 1 and len(r) == 1 and len(r[0]) < 40]
    filled = [r + [""] * (wide - len(r)) for r in filled[-3:]]
    if not filled:
        names = next((re.split(r"\s*,\s*", s.split(":", 1)[1].strip()) for s in remarks if re.match(r"channels", s, re.I) and ":" in s), [])
        out.names = [names[i] if len(names) == wide else out.names[i] for i in range(wide)]
        return
    last = filled[-1]
    is_units = len(filled) > 1 and all(unit_of(c, n) is not None or c == "g" for c, n in zip(last[:wide], filled[-2]) if c) and sum(bool(c) for c in filled[-2]) >= sum(bool(c) for c in last[:wide]) - 1
    names = filled[-2] if is_units else last
    if len({c for c in names if c}) == 1 and names[0].lower() in ("logic", "analog") and wide > 1:
        channels = next((re.split(r"\s*,\s*", s.split(":", 1)[1].strip()) for s in remarks if re.match(r"channels", s, re.I)), [])
        names = channels if len(channels) == wide else names
    pairs = [_named(c) for c in names[:wide]]
    vertical, across = out.about.get("vertical units", []), next(iter(out.about.get("horizontal units", [])), "")
    for k, (n, u) in enumerate(pairs):
        n = f"channel {n}" if re.fullmatch(r"\d+", n) else n
        out.names[k] = out.names[k] or n
        out.units[k] = u or (last[k] if is_units else "") or (across if IS_TIME.search(n) else vertical[k - 1] if 0 < k <= len(vertical) else "")


def _numbers(raw: _Raw, k: int) -> tuple[np.ndarray, bool]:
    """A column's numbers, and whether it holds times of the day."""
    cells = [r[k] for r in raw.rows]
    first = next((c for c in cells if c.strip().strip('"')), "")
    if re.fullmatch(r"\s*\"?\d{16,}\"?\s*", first):               # nanoseconds since 1970, too long for a float
        ints = [int(c.strip().strip('"')) if c.strip().strip('"').isdigit() else None for c in cells]
        return np.array([math.nan if i is None else float(i - ints[0]) for i in ints]), False
    if _value(first, raw.comma) is None and _clock(first) is not None:
        t = np.array([math.nan if (v := _clock(c)) is None else v for c in cells])
        jump = np.diff(t, prepend=t[:1])
        return t + 86400 * np.cumsum(jump < -43200), True
    if _value(first, raw.comma) is None and (got := _with_unit(first, raw.comma)):
        name, out = raw.names[k], []
        one = unit_of(got[1], name)
        if one is None:
            raise CommandError(_what_g(name or f"column {k + 1}"))
        for c in cells:
            v = _with_unit(c, raw.comma)
            u = unit_of(v[1], name) if v else None
            out.append(v[0] * u[1] + u[2] if u and u[0] == one[0] else math.nan)
        raw.said[k] = one[0]
        return np.array(out), False
    return np.array([math.nan if (v := _value(c, raw.comma)) is None else v for c in cells]), False


def _what_g(name: str) -> str:
    return f"the g of {name} can be grams or times gravity. Say which with units={{\"{name}\": \"gram\"}} or {{\"{name}\": \"g-force\"}}"


def parse(text: str, time: str | int | None = None, every: float | None = None, units: dict | None = None, separator: str = "", decimal: str = "") -> Sheet:
    """A table or a log as measurements against time. time: the column that holds it, by name or number from 1. every: the seconds from one row to the next, for a file without times.
    units: {"CH1": "mV", "t": "ms"} where the file doesn't say or is wrong. separator and decimal: only for files that can be read in two ways."""
    if decimal not in ("", ".", ","):
        raise CommandError("decimal is \".\" or \",\"")
    raw = _split_up(text, separator, decimal)
    wide, notes = len(raw.names), raw.notes
    names, taken = [], set()
    for k, n in enumerate(raw.names):
        n = n or f"column {k + 1}"
        while n.lower() in taken:
            n += " again"
        taken.add(n.lower())
        names.append(n)
    raw.names, units = names, {str(k).strip().lower(): str(v) for k, v in (units or {}).items()}
    if strange := [k for k in units if k not in taken and k != "time"]:
        raise CommandError(f"there is no column {', '.join(strange)}; there is {', '.join(names)}")
    data = [_numbers(raw, k) for k in range(wide)]
    if every is not None:
        raw.start, raw.step = 0.0, real(every, "every", over=0)
    given = lambda k: units.get(names[k].lower(), units.get("time", "") if k == t else "")
    t = _which_time(raw, data, time, every)
    if t is None and raw.stamps and raw.step is None:
        s = np.array([_clock(c) for c in raw.stamps])
        x, how = s + 86400 * np.cumsum(np.diff(s, prepend=s[:1]) < -43200), "The times are those the serial monitor put before each line, so they are when it was read, not when it was measured."
        notes.append(how)
        x = x - x[0]
    elif t is None:
        row = data[0][0] if names[0] == "row" else np.arange(len(raw.rows), dtype=float)
        x = raw.start + raw.step * row
    else:
        x = data[t][0] * _time_unit(names[t], given(t) or raw.units[t], data[t], raw.rows[0][t], notes)
        if data[t][1] or abs(x[0]) > 1e8:
            x = x - x[0]
    skip = {t} | ({0} if t is None and names[0] == "row" else set())
    skip |= {k for k in range(wide) if k not in skip and data[k][1]}
    columns = []
    for k in range(wide):
        y = data[k][0]
        if k in skip or np.isnan(y).all():
            continue
        if IS_TIME.search(names[k]) and t is not None and abs(np.nan_to_num(y)).max() > 1e8:       # another clock
            continue
        want = raw.said.get(k) or given(k) or raw.units[k]
        found = unit_of(want, names[k]) if want else None
        if k in raw.said:
            found = (raw.said[k], 1.0, 0.0)
        elif want and found is None:
            if want in ("g", "G"):
                raise CommandError(_what_g(names[k]))
            if given(k):
                raise CommandError(f"{want!r} isn't a unit Colosseum knows; use one such as V, mA, ms, mm, m/s, deg, rpm, g-force or °C, or \"none\"")
            notes.append(f"{names[k]} is in {want}, which Colosseum doesn't know, so it is kept as it is.")
        columns.append(Column(names[k], found[0] if found else None, y * found[1] + found[2] if found else y))
    if not columns:
        raise CommandError("the file has times and nothing that was measured")
    bits = all(np.isin(c.y[~np.isnan(c.y)], (0, 1)).all() for c in columns)
    x, keep = _rising(x, bits, notes)
    for c in columns:
        c.y = c.y[keep]
        c.unit = "" if bits and c.unit is None else c.unit
    if len(x) < 2:
        raise CommandError("the file has fewer than two rows of numbers")
    return Sheet(x, columns, bits, notes, settings={k: v for k, v in (("time", time), ("every", every), ("units", units), ("separator", separator), ("decimal", decimal)) if v})


def _which_time(raw: _Raw, data, time, every) -> int | None:
    names, show = raw.names, lambda k: f"{raw.names[k]} ({', '.join(r[k].strip() for r in raw.rows[:3])}…)"
    if time not in (None, ""):
        k = int(time) - 1 if str(time).isdigit() else next((i for i, n in enumerate(names) if n.lower() == str(time).strip().lower()), -1)
        if not 0 <= k < len(names):
            raise CommandError(f"there is no column {time}; there is {', '.join(names)}")
        return k
    if raw.step is not None:
        return None
    clocks = [k for k, (_, clock) in enumerate(data) if clock]
    likely = [k for k, n in enumerate(names) if k in clocks or IS_TIME.search(n) and "°" not in raw.units[k] or (u := unit_of(raw.units[k])) and u[0] == "s"]
    named = likely
    likely = [k for k in likely if (d := np.diff(data[k][0][~np.isnan(data[k][0])])).size and (d >= 0).mean() > .9 and d.max() > 0]
    if len(likely) > 1:         # an elapsed time says more than a date, and a unit more than none
        rank = lambda k: (not re.search("elapsed", names[k], re.I), k in clocks, abs(data[k][0][0]) > 1e8, not raw.units[k], k)
        likely = sorted(likely, key=rank)
    if likely or len(named) == 1 and not raw.stamps:
        return (likely or named)[0]
    if raw.stamps:
        return None
    up = [k for k, (y, _) in enumerate(data) if len(y) > 2 and (np.diff(y) > 0).all()]
    raise CommandError(f"nothing says which column is the time. {'It could be ' + in_words([show(k) for k in up[:3]]) + '. ' if up else ''}Say time=\"{names[up[0]] if up else names[0]}\", or every=0.001 if there is none and the rows are 0.001 s apart")


def _time_unit(name: str, said: str, column, first: str, notes: list[str]) -> float:
    y, clock = column
    if clock:
        return 1.0
    digits = len(first.strip().strip('"').split(".")[0].lstrip("-+"))
    if u := unit_of(said) if said else None:
        if u[0] != "s":
            raise CommandError(f"{name} is in {said}, which isn't a time. Say which column is, with time=")
        if not (digits >= 16 and u[1] == 1):
            return u[1]
    if digits >= 10 and not said or digits >= 16:           # counted since 1970
        return {10: 1.0, 13: 1e-3, 16: 1e-6, 19: 1e-9}.get(digits) or _ask_time(name, y)
    if re.search(r"second", name, re.I):
        return 1.0
    for word, k in (("milli", 1e-3), ("micro", 1e-6)):
        if word in name.lower():
            return k
    if (np.nan_to_num(y) % 1 != 0).any():
        notes.append(f"The file doesn't say what {name} is in; it is taken as seconds. Give units={{\"{name}\": \"ms\"}} if it isn't.")
        return 1.0
    return _ask_time(name, y)


def _ask_time(name: str, y):
    raise CommandError(f"the file doesn't say what {name} is in ({', '.join(f'{v:.10g}' for v in y[:3])}…). Say units={{\"{name}\": \"ms\"}}, or \"us\" or \"s\"")


def _rising(x: np.ndarray, holds: bool, notes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Rows with a time that goes up. Returns the times and which rows they are."""
    keep = np.flatnonzero(~np.isnan(x))
    x = x[keep]
    back = np.flatnonzero(np.diff(x) < 0) + 1
    if len(back):
        parts = np.split(np.arange(len(x)), back)
        best = max(parts, key=len)
        if len(best) < .5 * len(x):
            raise CommandError(f"the time goes back {len(back)} times, so this isn't one measurement. Say which column is the time with time=, or keep one of the measurements in the file")
        notes.append(f"The time starts again {len(back)} time{'s' * (len(back) > 1)}, as when a board restarts. Only the longest part, of {len(best)} rows, is used.")
        x, keep = x[best], keep[best]
    same = np.flatnonzero(np.diff(x) == 0)
    if len(same) and not holds:
        first = np.flatnonzero(np.diff(x, prepend=x[0] - 1) > 0)
        if len(first) > 1:
            at, step = x[first], np.median(np.diff(x[first]))
            x = np.interp(np.arange(len(x)), [*first, len(x)], [*at, at[-1] + step])
            notes.append(f"{len(same)} rows have the same time as the one before, because the clock is too coarse. They are spread out evenly.")
    return x, keep


# ---- how well it was measured

def grain(y: np.ndarray) -> tuple[float, float]:
    """The step between values it can show, and its noise as RMS. Both are worked out from the values alone."""
    y = np.asarray(y, float)
    y = y[~np.isnan(y)]
    levels = np.unique(y)
    step = float(np.percentile(np.diff(levels), 10)) if 1 < len(levels) < .5 * len(y) else 0.0
    # What a smooth line does cancels out in high differences, and noise doesn't.
    noise = [1.4826 * float(np.median(np.abs(np.diff(y, k)))) / math.sqrt(math.comb(2 * k, k)) for k in (2, 4, 6) if len(y) > 4 * k]
    return step, min(noise, default=0.0)


def _held(line: Line, t) -> np.ndarray:
    return line.y[np.clip(np.searchsorted(line.x, t, "right") - 1, 0, len(line.y) - 1)]


def _levels(line: Line, level: float) -> Line:
    """A voltage as a logic analyser sees it."""
    over, turns = bool(line.y[0] >= level), line.crossings(level)
    return Line(line.name, "", [line.x[0], *(t for t, _ in turns), line.x[-1]], [over, *(up for _, up in turns), turns[-1][1] if turns else over])


# ---- laying one over the other

def lag(sim: Line, meas: Line, holds: bool = False) -> tuple[float, list[float]]:
    """How far to move the measurement in time so that it fits best, and the other shifts that fit about as well, as a repeating signal has.
    For every shift it takes the mean square difference where both are, against how much both vary there, and at least half of the shorter one has to be laid over the other."""
    span = max(np.ptp(sim.x), np.ptp(meas.x))
    step = max(min(float(np.median(np.diff(meas.x))) if not holds else span / 2 ** 16, float(np.ptp(sim.x)) / 1000), (np.ptp(sim.x) + np.ptp(meas.x)) / 2 ** 19)
    value = _held if holds else lambda q, t: np.interp(t, q.x, q.y)
    s, m = (value(q, np.arange(q.x[0], q.x[-1] + step * 1e-6, step)) for q in (sim, meas))
    middle = s.mean()
    s, m = s - middle, m - middle
    from scipy.signal import fftconvolve
    n, w = len(s), len(m)
    k = np.arange(-(w - 1), n)
    lo, hi = np.maximum(0, -k), np.minimum(w, n - k)            # the rows of the measurement that lie over the simulation
    sums = lambda v: np.concatenate([[0], np.cumsum(v)])
    part = lambda c, a, b: c[b] - c[a]
    count = hi - lo
    ss, mm = part(sums(s * s), lo + k, hi + k), part(sums(m * m), lo, hi)
    vary = ss - part(sums(s), lo + k, hi + k) ** 2 / count + mm - part(sums(m), lo, hi) ** 2 / count
    off = np.maximum(ss + mm - 2 * fftconvolve(s, m[::-1]), 0)
    good = (count >= max(.5 * min(n, w), 3)) & (vary > .1 * count * (s.var() + m.var()))
    if not good.any():
        raise CommandError("neither line changes enough to see how they fit in time. Say align=\"as it is\" or how many seconds to move the measurement")
    score = np.where(good, off / np.where(good, vary, 1), np.inf)
    best = float(score.min())
    padded = np.concatenate([[np.inf], score, [np.inf]])
    dips = np.flatnonzero((score <= padded[:-2]) & (score <= padded[2:]) & (score <= 1.15 * best + .01))
    begin = lambda i: sim.x[0] - meas.x[0] + k[i] * step
    rows = sorted(dips, key=lambda i: (abs(begin(i)) > 1e-3 * span, score[i] if len(dips) < 3 else abs(begin(i))))
    top = min((i for i in rows if score[i] <= 1.05 * best + .003), key=lambda i: abs(begin(i))) if len(rows) > 1 else int(np.argmin(score))
    others = []
    for i in dips:
        if all(abs(k[i] - k[j]) * step > .02 * min(np.ptp(sim.x), np.ptp(meas.x)) for j in [top, *others]):
            others.append(i)
    return _closer(sim, meas, begin(top), step, holds), sorted(float(begin(i)) for i in others)


def _closer(sim: Line, meas: Line, shift: float, step: float, holds: bool) -> float:
    if holds:
        a, b = _edges(sim), _edges(Line("", "", meas.x + shift, meas.y))
        near = [min((t - q for t, up in a if up == way), key=abs, default=math.inf) for q, way in b]
        near = [d for d in near if abs(d) <= 3 * step + 1e-3 * np.ptp(sim.x)]
        return float(shift + np.median(near)) if near else float(shift)
    from scipy.optimize import minimize_scalar

    def off(d):
        t = meas.x + d
        inside = (t >= sim.x[0]) & (t <= sim.x[-1])
        return float(np.mean((np.interp(t[inside], sim.x, sim.y) - meas.y[inside]) ** 2)) if inside.any() else math.inf
    got = minimize_scalar(off, bounds=(shift - 2 * step, shift + 2 * step), method="bounded", options={"xatol": step * 1e-5})
    return float(got.x) if got.fun <= off(shift) else float(shift)


def _edges(line: Line) -> list[tuple[float, bool]]:
    i = np.flatnonzero(np.diff(line.y)) + 1
    return [(float(line.x[j]), bool(line.y[j] > line.y[j - 1])) for j in i]


def _smooth(y: np.ndarray, noise: float) -> np.ndarray:
    """A running mean over just enough points to bring the noise to a five hundredth of the swing, and never over much of the line."""
    swing = np.ptp(y)
    n = int(min((noise / (.002 * swing)) ** 2, len(y) / 200)) if swing > 0 else 0
    if n < 2:
        return y
    n += 1 - n % 2
    return np.convolve(np.pad(y, n // 2, "edge"), np.ones(n) / n, "valid")


def crossing(line: Line, level: float, rising: bool | None = True) -> float:
    """When a line passes a level, not misled by noise: it has to get clear of the level on both sides."""
    y = _smooth(line.y, grain(line.y)[1])
    clear = min(max(4 * grain(y)[1], .02 * np.ptp(y)), .4 * max(min(level - y.min(), y.max() - level), 0))
    turns = [(t, up) for t, up in _passes(line.x, y, level, clear) if rising is None or up == rising]
    if not turns:
        raise CommandError(f"{line.name} never goes {'' if rising is None else 'up ' if rising else 'down '}through {say(level, line.unit or '')}; it goes from {say(float(line.y.min()), line.unit or '')} to {say(float(line.y.max()), line.unit or '')}")
    return turns[0][0]


def _passes(x, y, level: float, clear: float) -> list[tuple[float, bool]]:
    side = np.where(y >= level + clear, 1, np.where(y <= level - clear, -1, 0))
    at = np.flatnonzero(side)
    out = []
    for a, b in zip(at[:-1], at[1:]):
        if side[a] != side[b]:
            up = side[b] > 0
            between = np.flatnonzero((y[a:b] < level) & (y[a + 1:b + 1] >= level) if up else (y[a:b] > level) & (y[a + 1:b + 1] <= level)) + a
            i = int(between[len(between) // 2])
            out.append((float(x[i] + (level - y[i]) / (y[i + 1] - y[i]) * (x[i + 1] - x[i])), bool(up)))
    return out


def shape(x, y, noise: float = 0.0) -> dict[str, float]:
    """What people say of a line: where it ends up (steady), how long it takes from 10 to 90 % of the way (rise), how far it goes past (overshoot) and how often it repeats (hz). Only what it has."""
    out, y, swing = {}, _smooth(np.asarray(y, float), noise), float(np.ptp(y))
    if len(y) < 20 or swing <= 6 * noise:
        return {"steady": float(np.mean(y))} if len(y) else {}
    span = x[-1] - x[0]
    late, before = x >= x[-1] - .1 * span, (x >= x[-1] - .2 * span) & (x < x[-1] - .1 * span)
    settled = np.ptp(y[late]) < .05 * swing + 4 * noise and abs(y[late].mean() - y[before].mean()) < .02 * swing + noise if late.sum() > 2 and before.sum() > 2 else False
    first = float(y[0])
    level, clear = (y.max() + y.min()) / 2, max(.1 * swing, 3 * noise)
    if settled:
        steady = out["steady"] = float(y[late].mean())
        rise = steady - first
        if abs(rise) > max(.2 * swing, 6 * noise):
            way = (y - first) / rise
            a, b = (next((t for t, up in _passes(x, way, q, min(3 * grain(way)[1], .05)) if up), None) for q in (.1, .9))
            if a is not None and b is not None and b > a:
                out["rise"] = float(b - a)
            out["overshoot"] = float(max(way.max() - 1, 0))
            level, clear = steady, max(.02 * swing, 3 * noise)
    ups = [t for t, up in _passes(x, y, level, clear) if up]
    if len(ups) >= 4 or "rise" in out and len(ups) >= 3:
        gaps = np.diff(ups[1:] if "rise" in out and len(ups) > 3 else ups)
        if gaps.std() < .1 * gaps.mean():
            out["hz"] = float(1 / gaps.mean())
    return out


@dataclass
class Match:
    """A measurement laid over a simulation. x is the simulation's time, and gap is measured less simulated."""
    x: np.ndarray
    sim: np.ndarray
    meas: np.ndarray
    unit: str
    shift: float
    how: str
    rms: float
    worst: tuple[float, float]              # the largest difference, and when
    step: float
    noise: float
    within: float                           # the share of the time that they differ by no more than the measurement can show
    parts: float | None                     # when they first part for longer than noise does
    shapes: dict[str, tuple[float, float]]  # simulated and measured
    holds: bool = False
    notes: list[str] = field(default_factory=list)
    names: tuple[str, str] = ("simulated", "measured")

    @property
    def gap(self) -> np.ndarray:
        return self.meas - self.sim

    @property
    def band(self) -> float:
        """The smallest difference that means something."""
        return max(3 * self.noise, self.step)


def lay(sim: Line, meas: Line, align: str | float = "best", level: float | None = None, rising: bool | None = True, offset: float = 0.0, scale: float = 1.0, holds: bool = False) -> Match:
    """Lays a measurement over a simulated line, and says how they differ. align: "best" moves it in time to where it fits best, "as it is" doesn't, a number moves it by that many seconds, and "level" moves the moment it first passes level onto the simulation's.
    offset and scale: what the measurement is known to be out by; it is multiplied by scale, and then offset is added."""
    if meas.unit is None:
        raise CommandError(f"the file doesn't say what {meas.name} is in, and {sim.name} is in {sim.unit or 'plain numbers'}. Say units={{\"{meas.name}\": \"{sim.unit or 'none'}\"}} when loading it, if that is right")
    if holds and sim.unit == "V":
        if level is None:
            raise CommandError(f"{meas.name} is only high or low. Give the level in V at which the analyser called it high, such as level=1.5")
        sim, level = _levels(sim, level), None
    elif sim.unit != meas.unit:
        raise CommandError(f"{sim.name} is in {sim.unit or 'plain numbers'} and {meas.name} in {meas.unit or 'plain numbers'}, so they can't be compared")
    if scale != 1 or offset:
        meas = Line(meas.name, meas.unit, meas.x, meas.y * scale + offset)
    others = []
    if align == "level" or level is not None and align == "best":
        if level is None:
            raise CommandError("give the level that both pass, such as level=2.5")
        shift, how = crossing(sim, level, rising) - crossing(meas, level, rising), f"so that both first pass {say(level, sim.unit)} together"
    elif align == "best":
        (shift, others), how = lag(sim, meas, holds), "where it fits best"
    elif align in ("as it is", "none"):
        shift, how = 0.0, ""
    else:
        shift, how = real(align, "align, the seconds to move it,"), "as you asked"
    t = meas.x + shift
    inside = (t >= sim.x[0] - 1e-12) & (t <= sim.x[-1] + 1e-12)
    if inside.sum() < 2:
        raise CommandError(f"they don't overlap: the simulation goes from {say(float(sim.x[0]), 's')} to {say(float(sim.x[-1]), 's')}, and the measurement from {say(float(t[0]), 's')} to {say(float(t[-1]), 's')}")
    if holds:
        ends = [max(sim.x[0], t[0]), min(sim.x[-1], t[-1])]
        cuts = np.unique([*ends, *(q for q in (*sim.x, *t) if ends[0] < q < ends[1])])
        x, weigh = (cuts[1:] + cuts[:-1]) / 2, np.diff(cuts)
        a, b = _held(sim, x), _held(Line("", "", t, meas.y), x)
        step = noise = 0.0
    else:
        x, b = t[inside], meas.y[inside]
        a, (step, noise) = np.interp(x, sim.x, sim.y), grain(b)
        weigh = np.gradient(x)
    gap, total = b - a, weigh.sum()
    k = int(np.argmax(np.abs(gap)))
    band = max(3 * noise, step, 1e-12 * float(np.abs(b).max()))
    m = Match(x, a, b, sim.unit, float(shift), how, float(math.sqrt((gap ** 2 * weigh).sum() / total)), (float(gap[k]), float(x[k])), step, noise, float(weigh[np.abs(gap) <= band].sum() / total), _parting(x, gap, band if not holds else .5, holds), {}, holds, names=(sim.name, meas.name))
    if holds:
        _compare_edges(m, sim, Line("", "", t, meas.y))
    else:
        s, q = shape(x, a), shape(x, b, noise)
        m.shapes = {key: (s[key], q[key]) for key in ("steady", "rise", "overshoot", "hz") if key in s and key in q}
        for key, text in (("hz", "repeats"), ("steady", "settles")):
            if (key in s) != (key in q):
                m.notes.append(f"Only the {'simulation' if key in s else 'measurement'} {text}.")
        _hint(m)
    if others:
        near = min(others, key=lambda v: abs(v - shift))
        m.notes.append(f"Moving it another {say(abs(near - shift), 's')} fits about as well, because the signal repeats. Give level or align if you know better.")
    left = float((~inside).sum() / len(inside))
    if left > .01:
        m.notes.append(f"{left * 100:.0f} % of the measurement lies outside the simulated time and wasn't compared.")
    return m


def _parting(x, gap, band: float, holds: bool) -> float | None:
    if holds:
        i = np.flatnonzero(np.abs(gap) > band)
        return float(x[i[0]]) if len(i) else None
    from scipy.ndimage import median_filter
    wide = min(9, len(gap) // 2 * 2 - 1)
    calm = median_filter(gap, wide, mode="nearest") if wide >= 3 else gap
    i = np.flatnonzero(np.abs(calm) > band)
    return float(x[i[0]]) if len(i) else None


def _compare_edges(m: Match, sim: Line, meas: Line):
    lo, hi = max(sim.x[0], meas.x[0]), min(sim.x[-1], meas.x[-1])
    a, b = ([(t, up) for t, up in _edges(q) if lo < t <= hi] for q in (sim, meas))
    m.notes.append(f"There are {len(a)} simulated and {len(b)} measured changes in the time they share.")
    if a and b and len(a) == len(b) and all(p[1] == q[1] for p, q in zip(a, b)):
        off = np.array([q[0] - p[0] for p, q in zip(a, b)])
        k = int(np.argmax(np.abs(off)))
        m.notes.append(f"A change comes {say(float(np.abs(off).mean()), 's')} away from the simulated one on average, and at most {say(float(abs(off[k])), 's')}, at {say(a[k][0], 's')}.")
    ups = [[t for t, up in e if up] for e in (a, b)]
    if all(len(u) > 2 for u in ups):
        m.shapes["hz"] = tuple(float((len(u) - 1) / (u[-1] - u[0])) for u in ups)


def _hint(m: Match):
    """Says so if a wrong scale or zero of the instrument would explain most of the difference. Nothing is corrected."""
    if m.rms <= 2 * max(m.noise, m.step / math.sqrt(12)) or np.ptp(m.sim) == 0:
        return
    k, c = np.polyfit(m.sim, m.meas, 1)
    left = float(np.sqrt(np.mean((m.meas - k * m.sim - c) ** 2)))
    if left < .4 * m.rms and k > 0:
        m.notes.append(f"Most of the difference would go if the instrument read {k:.3g} times too much and {say(float(c), m.unit)} too high (left over: {say(left, m.unit)} RMS). That can be its probe setting or its zero. If you know it is, give scale={1 / k:.4g} and offset={-c / k:.4g}.")


SAID = {"steady": "ends up at", "rise": "takes from 10 to 90 %", "overshoot": "goes past it by", "hz": "repeats at"}


def words(m: Match) -> list[str]:
    """How they differ, in plain sentences, the most important first."""
    u, s = m.unit, lambda v: say(float(v), m.unit)
    floor = max(m.noise, m.step / math.sqrt(12))
    moved = f"The measurement was moved {say(abs(m.shift), 's')} {'later' if m.shift > 0 else 'earlier'}, {m.how}." if abs(m.shift) > 0 else "The measurement wasn't moved in time."
    if m.holds:
        out = [f"They are at the same level {m.within * 100:.4g} % of the time."]
    elif m.within > .99:
        out = [f"They agree to within what the measurement can show, which is {s(m.band)}: {_why(m)}."]
    else:
        left = math.sqrt(max(m.rms ** 2 - floor ** 2, 0))
        out = [f"{m.within * 100:.0f} % of the time they agree to within what the measurement can show, which is {s(m.band)}: {_why(m)}. The other {s(left)} RMS is a real difference: in the design's values, in the model, or in how it was measured. An instrument's own error of scale isn't counted; look it up in its datasheet."]
    if not m.holds:
        out.append(f"The difference is {s(m.rms)} RMS" + (f", {m.rms / swing * 100:.2g} % of the swing" if (swing := np.ptp(m.sim)) > 0 else "") + f", and at most {s(abs(m.worst[0]))}, at {say(m.worst[1], 's')}, where the measurement is {'higher' if m.worst[0] > 0 else 'lower'}.")
    if m.parts is not None and m.within <= .99:
        out.append(f"They first part at {say(m.parts if abs(m.parts) > 1e-9 * np.ptp(m.x) else 0.0, 's')}.")
    for key, (a, b) in m.shapes.items():
        if key == "overshoot" and max(a, b) < .02:
            continue
        show = {"steady": s, "rise": lambda v: say(v, "s"), "overshoot": lambda v: f"{v * 100:.3g} %", "hz": lambda v: say(v, "Hz")}[key]
        off = "" if key == "overshoot" or not a else f", {abs(b / a - 1) * 100:.2g} % {'more' if b > a else 'less'}"
        out.append(f"It {SAID[key]} {show(a)} in the simulation and {show(b)} in the measurement{off}.")
    return [*out, moved, *m.notes]


def _why(m: Match) -> str:
    said = [f"steps of {say(m.step, m.unit)}"] * (m.step > 0) + [f"noise of {say(m.noise, m.unit)} RMS"] * (m.noise > 0)
    return " and ".join(said) or "it has no noise to speak of"


def _thin(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fewer points, with every peak still there."""
    if len(x) <= MOST_DRAWN:
        return x, y
    edges = np.linspace(0, len(x), MOST_DRAWN // 2 + 1).astype(int)
    keep = sorted({int(a + f(y[a:b])) for a, b in zip(edges[:-1], edges[1:]) if b > a for f in (np.argmin, np.argmax)} | {0, len(x) - 1})
    return x[keep], y[keep]


def graph(m: Match, title: str = "") -> dict:
    """Both lines and the difference, as a result that draw.scope draws, on the simulation's time."""
    k, unit, traces = 1000 if m.unit == "mm" else 1, "m" if m.unit == "mm" else m.unit, []
    for name, y in ((f"{m.names[0]}, simulated", m.sim), (f"{m.names[1]}, measured", m.meas), ("measured less simulated", m.gap)):
        x, y = _thin(m.x, y / k)
        if m.holds:
            half = np.diff(x, append=x[-1]) / 2
            x, y = np.repeat(x, 2), np.repeat(y, 2)
            x[1::2] += half
            x[2::2] = x[1:-1:2]
        traces.append({"name": name, "unit": unit, "x": x.tolist(), "y": y.tolist(), "min": float(y.min()), "max": float(y.max()), "mean": Line("", "", x, y).average()})
    low, high = float(m.x[0]), float(m.x[-1])
    return {"kind": "read", "title": title or "simulated and measured", "x": {"log": False, "low": low, "high": high if high > low else low + 1e-9, "unit": "s"}, "traces": traces, "over": [], "notes": [], "table": None}


# ---- keeping it beside the design

def _folder(root) -> Path:
    return Path(root) / ".atlas" / FOLDER


def _check(name: str) -> str:
    if not re.fullmatch(r"[\w][\w .-]{0,79}", name or "") or name.endswith((".", " ")):
        raise CommandError(f"{name!r} can't name a measurement; use letters, digits, spaces, - and _")
    return name


def load(root, file: str | Path, name: str = "", **how) -> Sheet:
    """Read a file and keep what is in it beside the design, so that the file itself isn't needed any more. how: as for parse."""
    path = Path(file).expanduser()
    try:
        about = path.stat()
        if about.st_size > MOST_BYTES:
            raise CommandError(f"{path.name} is {about.st_size / 1e6:.0f} MB, and Colosseum reads up to {MOST_BYTES / 1e6:.0f}; export a shorter stretch")
        raw = path.read_bytes()
    except OSError as e:
        raise CommandError(f"{path} can't be read: {e.strerror or e}") from None
    sheet = parse(decode(raw), **how)
    sheet.source, sheet.print = path.name, hashlib.sha256(raw).hexdigest()[:16]
    sheet.taken, sheet.loaded = (datetime.datetime.fromtimestamp(t).isoformat(" ", "seconds") for t in (about.st_mtime, datetime.datetime.now().timestamp()))
    return keep(root, sheet, name)


def keep(root, sheet: Sheet, name: str = "") -> Sheet:
    """Keep measurements under a name. Without one it is the file's, with a number if another file has that already."""
    folder = _folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder / "lock"):
        base = _check(name) if name else re.sub(r"[^\w-]+", "_", Path(sheet.source).stem).strip("_")[:60] or "measurement"
        sheet.name, k = base, 2
        while not name and (old := facts(root, sheet.name)) and old["print"] != sheet.print:
            sheet.name, k = f"{base}_{k}", k + 1
        about = {k: getattr(sheet, k) for k in ("name", "source", "taken", "loaded", "print", "settings", "notes", "holds")} | {"columns": [[c.name, c.unit] for c in sheet.columns], "rows": len(sheet.x), "from": float(sheet.x[0]), "to": float(sheet.x[-1])}
        body = io.BytesIO()
        np.savez_compressed(body, facts=np.frombuffer(json.dumps(about).encode(), np.uint8), x=sheet.x, **{f"y{i}": c.y for i, c in enumerate(sheet.columns)})
        tmp = folder / f"{sheet.name}.{os.getpid()}.tmp"
        tmp.write_bytes(body.getvalue())
        os.replace(tmp, folder / f"{sheet.name}.npz")
    return sheet


def _opened(path: Path):
    return np.load(path, allow_pickle=False)


def facts(root, name: str) -> dict | None:
    try:
        with _opened(_folder(root) / f"{name}.npz") as z:
            return json.loads(bytes(z["facts"]))
    except (OSError, ValueError, KeyError):
        return None


def every(root) -> list[dict]:
    """What is known about each kept measurement, the newest last."""
    return sorted((f for p in _folder(root).glob("*.npz") if (f := facts(root, p.stem))), key=lambda f: f["loaded"])


def read(root, name: str = "") -> Sheet:
    """A kept measurement, or the only one."""
    known = [f["name"] for f in every(root)]
    if not known:
        raise CommandError("no measurement has been loaded yet; give the file")
    name = name or (known[0] if len(known) == 1 else "")
    if name not in known:
        raise CommandError(f"{f'there is no measurement {name!r}' if name else 'say which measurement'}; there is {', '.join(known)}")
    with _opened(_folder(root) / f"{name}.npz") as z:
        f = json.loads(bytes(z["facts"]))
        return Sheet(z["x"], [Column(n, u, z[f"y{i}"]) for i, (n, u) in enumerate(f["columns"])], **{k: f[k] for k in ("holds", "notes", "name", "source", "taken", "loaded", "print", "settings")})


def about(sheet: Sheet) -> list[str]:
    """What a file turned out to hold, so that a wrong guess shows."""
    gaps = np.diff(sheet.x)
    even = np.ptp(gaps) < .05 * np.median(gaps)
    out = [f"{sheet.name or 'The file'}: {len(sheet.x)} rows from {say(float(sheet.x[0]), 's')} to {say(float(sheet.x[-1]), 's')}, " + (f"every {say(float(np.median(gaps)), 's')}" if even else "at the moments something changed" if sheet.holds else f"{say(float(gaps.min()), 's')} to {say(float(gaps.max()), 's')} apart") + (f", from {sheet.source} of {sheet.taken}" if sheet.source else "") + "."]
    for c in sheet.columns[:12]:
        y = c.y[~np.isnan(c.y)]
        step, noise = grain(y)
        said = f"{c.name}: " + (f"high {np.mean(y) * 100:.3g} % of the rows, {int(np.count_nonzero(np.diff(y)))} changes" if sheet.holds else f"{say(float(y.min()), c.unit or '')} to {say(float(y.max()), c.unit or '')}" + (f", steps of {say(step, c.unit or '')}" if step else "") + (f", noise {say(noise, c.unit or '')} RMS" if noise else ""))
        out.append(said + (". The file doesn't say its unit" if c.unit is None else ""))
    return [*out, *([f"and {len(sheet.columns) - 12} more columns"] if len(sheet.columns) > 12 else []), *sheet.notes]


# ---- finding the values that make a simulation match

@dataclass
class Fitted:
    values: dict[str, float]
    sure: dict[str, tuple[float, float]]    # where each one is with 95 % certainty, if the simulation is right about everything else
    start: dict[str, float]
    match: Match
    before: float                           # RMS difference with the values it had
    tries: int
    notes: list[str]
    commands: list[dict] = field(default_factory=list)


class _Enough(Exception):
    pass


def fit(model, meas: Line, what: dict, align: str | float = "best", holds: bool = False, tries: int = 200, tell=None) -> Fitted:
    """Finds the values that make model(values) come out as measured. model takes {"R1.ohms": 1000.0} and returns a Line; the design isn't touched.
    what: {"R1.ohms": [500, 2000]} for where to look, or [500, 2000, 1000] with where it is now. Values above 0 are searched by their ratio.
    It tries values spread over the whole range first, then closes in by least squares that a few wild points can't pull away, and by a simplex search if the simulation is too rough for that. tell: called with (how many tries, the values, RMS)."""
    if meas.unit is None:
        raise CommandError(f"the file doesn't say what {meas.name} is in; load it again with units={{\"{meas.name}\": \"V\"}} or what it is")
    if holds:
        raise CommandError("a logic analyser's levels can't be fitted; use a measurement of the voltage, or the times between the changes")
    names, lo, hi, now = _ranges(what)
    logs = lo > 0
    put, take = lambda v: np.where(logs, np.log(np.where(logs, v, 1)), (v - lo) / (hi - lo)), lambda u: np.where(logs, np.exp(u), lo + u * (hi - lo))
    low, high = put(lo), put(hi)
    thin = max(1, math.ceil(len(meas.x) / ENOUGH))
    step, noise = grain(meas.y)
    seen, count, best, loose = {}, [0], [math.inf, None], [math.inf]
    look = Line(meas.name, meas.unit, meas.x[::thin], meas.y[::thin])
    scale = max(noise, step / math.sqrt(12), 1e-4 * float(np.ptp(meas.y)), 1e-300)
    failed = []

    def off(u) -> np.ndarray:
        """The differences, in units of the measurement's noise. Where the simulation doesn't reach there is none."""
        u = np.clip(u, low, high)
        key = tuple(np.round(u, 9))
        if key not in seen:
            if count[0] >= tries:
                raise _Enough
            count[0] += 1
            v = take(u)
            try:
                sim = model(dict(zip(names, map(float, v))))
                if sim.unit != meas.unit:
                    raise CommandError(f"{sim.name} is in {sim.unit or 'plain numbers'} and {meas.name} in {meas.unit or 'plain numbers'}, so they can't be compared")
                shift = lag(sim, look)[0] if align == "best" else 0.0 if align in ("as it is", "none") else real(align, "align, the seconds to move it,")
                t = look.x + shift
                inside = (t >= sim.x[0]) & (t <= sim.x[-1])
                if inside.sum() < 5:
                    raise CommandError("the simulation and the measurement don't overlap in time")
                r = np.where(inside, (np.interp(t, sim.x, sim.y) - look.y) / scale, 0) * math.sqrt(len(t) / inside.sum())
                r = np.where(np.isfinite(r), r, 0)
            except CommandError as e:
                failed.append(str(e))
                r = np.full(len(look.x), float(np.ptp(meas.y)) / scale * 3)
            seen[key] = r
            best[:] = min(best, [cost(r), u.copy()], key=lambda b: b[0])
            if tell:
                tell(count[0], dict(zip(names, map(float, v))), float(np.sqrt(np.mean(r ** 2))) * scale)
        return seen[key]

    def cost(r) -> float:
        """The mean square, in which points further off than loose count less."""
        c = loose[0]
        return float(np.mean(r ** 2 if c == math.inf else 2 * c * c * (np.sqrt(1 + (r / c) ** 2) - 1)))

    def slopes(u) -> np.ndarray:
        cols = []
        for i in range(len(u)):
            h = np.zeros(len(u))
            h[i] = .01 if logs[i] else .005
            a, b = np.minimum(u + h, high), np.maximum(u - h, low)
            cols.append((off(a) - off(b)) / (a[i] - b[i]))
        return np.column_stack(cols)

    from scipy.optimize import least_squares, minimize
    from scipy.stats import qmc
    start = float(np.sqrt(np.mean(off(put(now)) ** 2))) * scale
    if failed:
        raise CommandError(f"the simulation doesn't work with the values it has now: {failed[0]}")
    enough, ends = False, []
    try:
        spots = np.linspace(low, high, 17) if len(names) == 1 else low + (high - low) * qmc.Halton(len(names), seed=1).random(8 * len(names))
        found = [cost(off(u)) for u in spots]
        if len(names) == 1:         # every dip between its neighbours, because a line that sticks or repeats can have several
            around = [math.inf, *found, math.inf]
            order = [i for i in np.argsort(found) if found[i] <= min(around[i], around[i + 2])]
        else:
            order = np.argsort(found)
        for u in (best[1], *(spots[i] for i in order[:3]), None):
            if u is None:           # once more from the best, now that wild points can be told from the rest
                u = best[1]
                loose[0] = max(3.0, 4.5 * float(np.median(np.abs(off(u)))))
                best[:] = min(([cost(r), np.array(k)] for k, r in seen.items()), key=lambda b: b[0])
            got = least_squares(off, np.clip(u, low + 1e-9 * (high - low), high - 1e-9 * (high - low)), slopes, bounds=(low, high), loss="soft_l1", f_scale=min(loose[0], max(3.0, 4.5 * float(np.median(np.abs(off(u)))))), xtol=1e-7, ftol=1e-9, gtol=1e-9, max_nfev=40)
            ends.append(got.x)
        if best[0] > 2:             # noise alone would leave about 1
            u = best[1]
            minimize(lambda v: cost(off(v)), u, method="Nelder-Mead", bounds=list(zip(low, high)), options={"maxfev": 40 * len(names), "xatol": 1e-5, "fatol": 1e-6 * best[0], "initial_simplex": np.vstack([u, *(np.clip(u + np.eye(len(u))[i] * .05 * (high - low)[i] * (-1 if u[i] > (low[i] + high[i]) / 2 else 1), low, high) for i in range(len(u)))])})
    except _Enough:
        enough = True
    u, tries = best[1], tries + 2 * len(names) + 5      # the last ones say how sure it is
    notes = [f"It stopped after {count[0]} simulations, before it had settled. Give it more tries or a narrower range."] if enough else []
    values = dict(zip(names, map(float, take(u))))
    sure = _sureness(names, u, off(u), slopes(u), logs, low, high, take, values, notes)
    rivals = [e for e in ends if np.abs(e - u).max() > .05 * (high - low).max() and cost(off(e)) < 1.5 * best[0] + 1]
    if rivals:
        notes.append(f"Quite other values fit nearly as well: {', '.join(f'{k} {v:.4g}' for k, v in zip(names, take(rivals[0])))}. Measure something else as well to tell which is right.")
    if len(failed) > .2 * count[0]:
        notes.append(f"{len(failed)} of {count[0]} simulations didn't work, such as: {failed[-1]}")
    match = lay(model(values), meas, align if align != "level" else "best")
    if match.rms > 3 * max(noise, step / math.sqrt(12)):
        notes.append(f"With the best values {say(match.rms, meas.unit)} RMS is still left, more than the measurement's noise. Something else differs too, so these values may be making up for it.")
    if align == "best":
        notes.append("The measurement was moved in time for each try, so a value that only delays the signal can't show.")
    return Fitted(values, sure, dict(zip(names, map(float, now))), match, start, count[0], notes)


def _ranges(what: dict):
    if not isinstance(what, dict) or not what:
        raise CommandError("say which values to look for and between what, such as {\"R1.ohms\": [500, 2000]}")
    if len(what) > 6:
        raise CommandError("look for at most 6 values at once; one measurement can't tell more apart")
    rows = []
    for k, v in what.items():
        if not isinstance(v, (list, tuple)) or len(v) not in (2, 3):
            raise CommandError(f"give {k} the lowest and highest value to try, such as [500, 2000]")
        a, b = real(v[0], f"the lowest {k}"), real(v[1], f"the highest {k}")
        if a >= b:
            raise CommandError(f"the lowest {k} must be below the highest")
        now = real(v[2], f"{k} now") if len(v) == 3 else math.sqrt(a * b) if a > 0 else (a + b) / 2
        rows.append((a, b, min(max(now, a), b)))
    lo, hi, now = np.array(rows, float).T
    return list(what), lo, hi, now


def _sureness(names, u, r, J, logs, low, high, take, values, notes) -> dict[str, tuple[float, float]]:
    """How far each value can be off, from how much the line changes with it. What the measurement can't tell apart is said in words."""
    n = len(r)
    # Differences that go on for many points in a row aren't as many separate facts as there are points.
    alike = min(max(float(np.corrcoef(r[:-1], r[1:])[0, 1]) if np.std(r) > 0 else 0.0, 0.0), .999)
    each = max(float(np.mean(r ** 2)), 1.0) * (1 + alike) / (1 - alike) if n > 3 else 1.0
    _, size, ways = np.linalg.svd(J / math.sqrt(each), full_matrices=False)
    size = np.maximum(size, 1e-12)
    spread = np.sqrt(((ways / size[:, None]) ** 2).sum(0))
    for s, way in zip(size, ways):
        if 2 / s < .5:              # known to within half as much again
            continue
        big = [i for i in np.argsort(-np.abs(way)) if abs(way[i]) > .3 * np.abs(way).max()]
        if len(big) == 1:
            notes.append(f"{names[big[0]]} hardly shows in this measurement, so its value here means nothing.")
        elif len(big) == 2 and logs[big].all() and abs(abs(way[big[0]] / way[big[1]]) - 1) < .25:
            a, b = sorted(big)
            product = way[a] * way[b] < 0
            v = values[names[a]] * values[names[b]] if product else values[names[a]] / values[names[b]]
            notes.append(f"Only {names[a]} {'times' if product else 'divided by'} {names[b]} can be told from this, and it is {v:.4g}. Measure one of them, or fix it.")
        else:
            notes.append(f"{in_words([names[i] for i in sorted(big)])} can make up for each other, so only a mix of them can be told from this. Fix one of them, or measure something else as well.")
    out = {}
    for i, name in enumerate(names):
        at = [np.array(u), np.array(u)]
        at[0][i], at[1][i] = u[i] - 1.96 * spread[i], u[i] + 1.96 * spread[i]
        with np.errstate(over="ignore"):
            out[name] = float(take(at[0])[i]), float(take(at[1])[i])
        if min(u[i] - low[i], high[i] - u[i]) < 1e-3 * (high[i] - low[i]):
            notes.append(f"{name} ended at the edge of where it was allowed to be. Give it more room, if it could be further.")
    return out


def _target(design, name: str) -> tuple[float | None, object]:
    """What a name such as R1.ohms or elbow.friction stands for: its value now, and a function that makes the command to change it."""
    data = design.data
    if m := re.fullmatch(r"(rest_)?friction\s*\(\s*([^,]+?)\s*,\s*([^)]+?)\s*\)", name):
        from .mech.surroundings import _material
        from .mech.surroundings import surroundings
        around, a, b = surroundings(data), _material(m[2]), _material(m[3])
        slides, rest = around.grip(a, b), around.rest(a, b)
        if m[1]:
            return rest, lambda v: {"do": "set_friction", "a": a, "b": b, "value": min(slides, v), "rest": v}
        return slides, lambda v: {"do": "set_friction", "a": a, "b": b, "value": v, "rest": v * rest / slides if slides else v}
    if name in data["params"]:
        return design.params[name], lambda v: {"do": "set_param", "name": name, "value": v}
    of, _, key = name.rpartition(".")
    joint, _, part = of.rpartition(".")
    joints, symbols, comps = data["assembly"]["joints"], data["circuit"]["symbols"], data["assembly"]["components"]
    number = lambda v: None if v is None else parse_value(v)
    try:
        if joint in joints and part in joints[joint].get("wired", {}):
            now = joints[joint]["wired"][part]
            return number(now.get(key)), lambda v: {"do": "wire_joint", "joint": joint, "part": part, "settings": {**now, key: v}}
        if of in symbols:
            from .elec.circuit import Circuit
            props = props_of(Circuit(data).devices[of], symbols[of])
            if key not in props:
                raise CommandError(f"{of} has no value {key!r}; it has {', '.join(props)}")
            return number(props[key]), lambda v: {"do": "set_props", "ref": of, "props": {key: v}}
        if of in joints:
            return number(joints[of].get(key)), lambda v: {"do": "set_joint", "id": of, "changes": {key: v}}
        if of in comps and key in ("friction", "rest_friction", "bounce", "drag"):
            return comps[of].get("physics", {}).get(key), lambda v: {"do": "set_physics", "id": of, key: v}
    except CommandError:
        raise
    except ValueError:
        raise CommandError(f"{name} isn't a number now, so it can't be fitted") from None
    raise CommandError(f"{name!r} isn't a value Colosseum can change; use a part's (R1.ohms), a joint's (elbow.friction), a motor's on its joint (elbow.M1.stall_nm), a component's friction, rest_friction, bounce or drag (lid.friction), friction(steel, nylon), rest_friction(steel, nylon), or a named dimension")


def _again(data: dict, params: dict, kind: str, ask: dict) -> runs.Reader:
    """A simulation in memory, to read from as from a kept one."""
    if kind == "motion":
        from .mech import motion
        result = motion.simulate(data, params, **ask)
    else:
        from .elec import spice
        from .elec.circuit import Circuit
        result = spice.over_time(Circuit(data), ask["seconds"], None, ask.get("start", "off"), ask.get("drive"))
    r = object.__new__(runs.Reader)
    r.root, r.kind, r.lines = Path(), kind, {}
    r.facts = {"traces": [], "table": None, **result, "run": 0, "name": ""}
    r.__dict__["more"] = {"data": data, **{k: result[k] for k in ("at", "frames", "joints", "signals", "told", "pieces", "floor", "hits") if k in result}}
    return r


def fit_design(design, meas: Line, line: str, what: dict, run: int = 0, align: str | float = "best", holds: bool = False, tries: int = 120, tell=None) -> Fitted:
    """Finds values of the design that make a kept simulation come out as measured, by running it again and again on copies. The design stays as it is; commands in the answer would change it.
    line: what was measured, as atlas_read names it, such as "OUT" or "elbow". what: {"R1.ohms": [500, 2000], "elbow.friction": [0, 0.1]}. run: the simulation to repeat, 0 for the last one."""
    asked = runs.pick(design.root, run)
    if asked["kind"] not in ("time", "motion"):
        raise CommandError(f"run {asked['run']} is {runs.called(asked)}, which doesn't go over time; simulate what you measured with atlas_simulate or atlas_motion first")
    _ranges(what)
    targets = {k: _target(design, k) for k in what}
    ranges = {k: [*v[:2], targets[k][0]] if len(v) == 2 and targets[k][0] is not None else v for k, v in what.items()}
    data = copy.deepcopy(design.data)

    def model(values: dict[str, float]) -> Line:
        d = Design.from_data(copy.deepcopy(data))
        for i, (k, v) in enumerate(values.items()):
            d._one(targets[k][1](v), i)
        return _again(d.data, d.params, asked["kind"], {k: v for k, v in asked["ask"].items()}).line(line)
    out = fit(model, meas, ranges, align, holds, tries, tell)
    out.commands = [targets[k][1](_round(v, out.sure[k])) for k, v in out.values.items()]
    return out


def _round(v: float, sure: tuple[float, float]) -> float:
    """No more digits than are known, and two to spare."""
    wide = (sure[1] - sure[0]) / 2
    digits = 4 if not (math.isfinite(wide) and wide > 0 and v) else min(max(int(math.ceil(math.log10(abs(v) / wide))) + 2, 3), 8)
    return float(f"{v:.{digits}g}")


def fit_words(f: Fitted, unit: str = "") -> list[str]:
    n = lambda v: f"{v:.4g}"
    out = [f"{k}: {n(v)}, where it was {n(f.start[k])}. With 95 % certainty between {n(f.sure[k][0])} and {n(f.sure[k][1])}, if the simulation is right about everything else." for k, v in f.values.items()]
    s = lambda v: say(v, f.match.unit)
    out.append(f"The difference went from {s(f.before)} to {s(f.match.rms)} RMS, in {f.tries} simulations. The design hasn't been changed.")
    return [*out, *f.notes, *(["To take the values over: " + json.dumps(f.commands, ensure_ascii=False)] if f.commands else [])]
