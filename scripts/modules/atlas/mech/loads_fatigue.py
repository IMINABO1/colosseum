"""How many times a load can come back before something cracks: stress against cycles for each material, counting cycles, adding up damage."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..doc import CommandError
from .model import material_name

FINISH = .85        # what a machined surface leaves of a polished sample's strength; a typical value
MOST = 1e9          # cycles beyond which nothing here was tested
_SITE = "University of Waterloo fatigue data"
# Metals: a, B and the tensile strength of the samples, all MPa: half the stress range of polished samples bent equally both ways is a / sqrt(cycles) + B, on average.
# All but aluminium were fitted to the tests in the source, and those of titanium and brass then scaled down to the strength of the usual grade.
METALS = {
    "aluminium 6061": (14479, 96.5, 290, "Yahr, Fatigue Design Curves for 6061-T6 Aluminum, Oak Ridge National Laboratory, OSTI 10157028"),
    "steel": (29300, 241, 475, f"fitted to tests of A36 steel, {_SITE}"),
    "steel A2": (35370, 212.5, 617, f"fitted to Nachtigall's tests of annealed 304L, {_SITE}"),
    "titanium": (26700, 327, 950, f"fitted to tests of Ti-6Al-4V (Smith and others, NASA D-1574), {_SITE}, scaled to 950 MPa, a typical strength"),
    "brass": (39900, 118, 400, f"fitted to tests of hard C260 brass, {_SITE}, scaled to 400 MPa, a typical strength")}
# The rest: the highest stress they bear for so many cycles, as a share of their strength, and how steeply life falls as stress grows (life goes with stress to the power -k).
_PLA = "Ezeh and Susmel 2018, doi 10.1016/j.prostr.2018.06.007, which 95 of 100 solid printed PLA samples outlive"
_WAITING = "the share is from doi 10.3390/polym18020302 (printed samples); the slope and the number of cycles are typical values"
OTHERS = {
    "PLA": (.10, 2e6, 5.5, _PLA), "PETG": (.10, 2e6, 5.5, f"typical value: PLA's curve ({_PLA})"), "ABS": (.10, 2e6, 5.5, f"typical value: PLA's curve ({_PLA}); tests of printed ABS scatter widely"),
    "nylon": (.17, 2e6, 5.5, _WAITING), "polycarbonate": (.07, 2e6, 5.5, _WAITING), "acrylic": (.15, 2e6, 8, "typical value"), "FR4": (.25, 2e6, 10, "typical value"), "plywood": (.25, 2e6, 12, "typical value")}


@dataclass(frozen=True)
class Tired:
    """How a material tires. strong: its tensile strength; yields: where it gives, both MPa."""
    name: str
    strong: float
    yields: float
    metal: bool
    a: float
    b: float
    k: float
    source: str

    def level(self, swing, middle):
        """The stress that counts: a swing equally both ways that does the same harm. Pulling harder on average does more harm (Goodman), and pressing is taken to help nothing."""
        swing, middle = np.asarray(swing, float), np.maximum(middle, 0)
        if not self.metal:          # these were tested by their highest stress, which already has the average in it
            return swing + middle
        middle = np.minimum(middle, np.maximum(self.yields - swing, 0))         # once it has given, no more than this stays
        return swing / np.maximum(1 - middle / self.strong, 1e-6)

    def cycles(self, level):
        """How many cycles it lasts on average; inf where the tests show no end."""
        level = np.asarray(level, float)
        with np.errstate(divide="ignore", over="ignore"):
            if self.metal:
                s = level / FINISH
                n = np.where(s > self.b, (self.a / np.maximum(s - self.b, 1e-12)) ** 2, np.inf)
            else:
                n = self.b * (self.a / np.maximum(level, 1e-12)) ** self.k
        n = np.where(level >= self.strong, 0.0, n)
        return np.where(n > MOST, np.inf, n)

    def surely(self, level):
        """The same with the margin usual for design: twice the stress or a twentieth of the cycles, whichever is worse. The plastics' curves are already low ones for PLA, so there it is only the cycles' tenth."""
        if self.metal:
            return np.minimum(self.cycles(2 * np.asarray(level)), self.cycles(level) / 20)
        return self.cycles(level) / 10


def tired(name: str, yields: float, across: float = 1.0) -> Tired:
    """yields: at the temperature it is used at. across: how much of its strength is left across the layers of a print."""
    known = material_name(name)
    if known in METALS:
        a, b, strong, source = METALS[known]
        return Tired(known, max(strong, yields), yields, True, a, b, 2, source)
    if known in OTHERS:
        share, n, k, source = OTHERS[known]
        strong = yields * across
        return Tired(known, strong, strong, False, share * strong, n, k, source)
    raise CommandError(f"there are no fatigue figures for {name}; they are known for {', '.join([*METALS, *OTHERS])}")


# ---- counting

def rainflow(values) -> list[tuple[float, float, float]]:
    """The cycles in a load that goes up and down anyhow, as (range, middle, 1 or 0.5), by the rainflow count of ASTM E1049."""
    v = np.asarray(values, float)
    if not np.isfinite(v).all():
        raise CommandError("the load has gaps in it, so its cycles can't be counted")
    v = v[np.concatenate([[True], np.diff(v) != 0])]
    if len(v) < 2:
        return []
    turn = np.concatenate([[True], np.diff(v[:-1]) * np.diff(v[1:]) < 0, [True]])
    out, left = [], []
    for x in v[turn].tolist():
        left.append(x)
        while len(left) >= 3:
            new, old = abs(left[-1] - left[-2]), abs(left[-2] - left[-3])
            if new < old:
                break
            middle = (left[-2] + left[-3]) / 2
            if len(left) == 3:          # the old range has the very first point in it
                out.append((old, middle, .5))
                left.pop(0)
            else:
                out.append((old, middle, 1.0))
                del left[-3:-1]
    return out + [(abs(b - a), (a + b) / 2, .5) for a, b in zip(left, left[1:])]


def gathered(cycles: list[tuple[float, float, float]], steps: int = 48) -> list[dict]:
    """Rainflow cycles as load blocks. When there are very many, near ones are put together under the largest range among them."""
    c = np.array(cycles, float).reshape(-1, 3)
    if not len(c):
        return []
    if len(c) > 400:
        wide, low, high = c[:, 0].max() / steps, c[:, 1].min(), max(np.ptp(c[:, 1]), 1e-12)
        key = np.ceil(c[:, 0] / wide - 1e-9) * 1000 + np.round((c[:, 1] - low) / high * steps)
        _, back = np.unique(key, return_inverse=True)
        n = back.max() + 1
        top, total = np.zeros(n), np.bincount(back, c[:, 2])
        np.maximum.at(top, back, c[:, 0])
        c = np.stack([top, np.bincount(back, c[:, 1] * c[:, 2]) / total, total], 1)
    else:
        one, back = np.unique(np.round(c[:, :2], 12), axis=0, return_inverse=True)
        c = np.column_stack([one, np.bincount(back.reshape(-1), c[:, 2])])
    return [{"cycles": float(n), "from": float(m - r / 2), "to": float(m + r / 2)} for r, m, n in c]


def shaken(level_per_g: float, t: Tired, steady: float, rate: float, seconds: float, sure=False) -> float:
    """Damage from random shaking whose stress has this RMS: each swing at its own height, spread as Rayleigh has it. Counts high for shaking with many frequencies in it."""
    x = np.linspace(0, 8, 1601)
    mid = (x[1:] + x[:-1]) / 2
    share = np.exp(-x[:-1] ** 2 / 2) - np.exp(-x[1:] ** 2 / 2)
    n = (t.surely if sure else t.cycles)(t.level(mid * level_per_g, steady))
    if (n[share > 1e-9] == 0).any():        # a swing this rare still comes at some time
        first = share[n == 0].sum() * rate * seconds
        if first >= 1:
            return math.inf
    with np.errstate(divide="ignore"):
        return float((share * np.where(n > 0, 1 / np.maximum(n, 1e-300), 0)).sum() * rate * seconds)
