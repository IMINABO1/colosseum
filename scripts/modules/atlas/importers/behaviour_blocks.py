"""Pieces that parts of KiCad's library are put together from. A name with a star, such as *gate, is a point inside the part."""
from __future__ import annotations

import re

from .behaviour import Leg, Part


def names(legs: list[Leg]) -> list[str]:
    return [p.name for p in legs]


def like(part: Part, pattern: str) -> list[Leg]:
    """The legs whose KiCad name is this, in capitals and without the marks for a bar or a subscript."""
    return [p for p in part.legs if re.fullmatch(pattern, bare(p.raw))]


def bare(raw: str) -> str:
    return re.sub(r"[~{}_\s]", "", raw).upper().replace("\u2013", "-").replace("\u2212", "-")


def load(plus: str, minus: str) -> tuple:
    return "LOAD", plus, minus, "$amps", "$v_min", "$v_max", "$v_abs_max"


def supply(lo: float, hi: float, top: float, amps: float) -> dict:
    return {"v_min": lo, "v_max": hi, "v_abs_max": top, "amps": amps}


def across(ip: str, im: str, op: str, om: str, gain: float, ohms: float, k: str, loss=1.0) -> list[tuple]:
    """A supply carried over to op and om on another side at gain times its voltage, through ohms. It takes from the first side the power it gives, times loss."""
    a, ohms = f"*{k}a", float(f"{ohms:.3g}")
    return [("CTRL", ip, im, a, om, round(gain, 6), {"how": "VCVS"}), ("R", a, op, ohms), ("CTRL", a, op, im, ip, round(gain * loss / ohms, 6), {"how": "VCCS"})]


def converter(ip: str, im: str, hot: str, cold: str, volts: float, amps: float, v_min: float, k: str, own="$volts", most="$amps_max") -> list[tuple]:
    """Steady volts on another side. Below v_min it goes on working, and only its load element's limit says it shouldn't."""
    return [*across(ip, im, f"*{k}", cold, volts / v_min, .02 * volts / amps, k), ("REG", f"*{k}", hot, cold, own, NEVER, most, {"iq": 0.0, "eff": "$efficiency"})]


def contact(on: str, off: str, a: str, b: str, ohms, k: str) -> list[tuple]:
    """Joins a and b, whichever way current flows, while on is well above off (from .6 V, fully at 1.2 V)."""
    g, m, x = f"*{k}g", f"*{k}m", f"*{k}x"
    return [("CTRL", on, off, g, m, 1.0, {"how": "VCVS"}), ("NMOS", g, a, m, .6, 1.2, 1e-3), ("NMOS", g, x, m, .6, 1.2, 1e-3), ("R", x, b, ohms)]


def switch(on: str, off: str, top: str, low: str, ohms, k: str) -> list[tuple]:
    """Joins top to low while on is well above off. As in a MOSFET, current can always flow back from low to top through its diode."""
    return [("CTRL", on, off, f"*{k}g", low, 1.0, {"how": "VCVS"}), ("NMOS", f"*{k}g", top, low, .6, 1.2, ohms)]


def spoken(part: Part) -> str:
    """The description with 3V3 as 3.3V, one kind of dash and one kind of space."""
    text = re.sub(r"(?<![\w.])(\d{1,2})V(\d{1,2})(?![\d.])", r"\1.\2V", re.sub(r"[\u2010-\u2015\u2212\uff5e]", "-", part.about))
    return re.sub(r"[\s\u2009]+", " ", re.sub(r"(\d)-(m?A)\b", r"\1\2", text))


def number(text: str | None) -> float | None:
    return abs(float(text.replace(",", "."))) if text else None


NEVER = -1000.0        # as a regulator's dropout: it gives its volts from any input
SPAN = r"(\d+(?:\.\d+)?)\s*V?(?:DC)?\s*(?:-|to|\.\.\.?|~)\s*(\d+(?:\.\d+)?)\s*V?(?:DC)?\b"


def span(text: str, *around: str) -> tuple[float, float] | None:
    """The least and most volts, from the first of these patterns to be found. @ stands for the two numbers."""
    for pattern in around:
        if m := re.search(pattern.replace("@", SPAN), text, re.I):
            lo, hi = float(m[1]), float(m[2])
            if 0 < lo < hi:
                return lo, hi
    return None


def current(text: str, *before: str) -> float | None:
    """Amps, from the first of these patterns to be found. @ stands for a number with A or mA."""
    for pattern in before or ("@",):
        if m := re.search(pattern.replace("@", r"(\d+(?:\.\d+)?)\s*(m|u|\u00b5|\u03bc)?A(?:mps?)?\b"), text):
            return round(float(m[1]) * {"m": 1e-3, None: 1.0}.get(m[2], 1e-6), 9)
    return None
