"""How a battery's voltage and resistance follow the charge that is left in it."""
from __future__ import annotations

from dataclasses import dataclass

from .library import fmt

# At rest, for each cell, when it is empty, 10 % full and so on up to full; and how many times its resistance when full it then has inside.
# Li-ion: circuits-diy.com's table of LiPo cells after 30 minutes of rest. Lead: the usual chart of flooded 12 V batteries, 12.73 V full and 12.10 V half full.
# Alkaline: Energizer's handbook gives 1.6 V fresh and 0.9 V empty. What lies between, the others, and the resistances are typical and differ from maker to maker.
CURVES = {
    "li-ion": (3.7, (3.27, 3.69, 3.73, 3.77, 3.80, 3.84, 3.87, 3.95, 4.02, 4.11, 4.20), (3, 1.8, 1.3, 1.1, 1.05, 1, 1, 1, 1, 1, 1)),
    "lifepo4": (3.2, (2.5, 3.0, 3.2, 3.22, 3.25, 3.26, 3.27, 3.30, 3.32, 3.35, 3.40), (3, 1.8, 1.3, 1.1, 1.05, 1, 1, 1, 1, 1, 1)),
    "nimh": (1.2, (1.0, 1.2, 1.25, 1.27, 1.28, 1.29, 1.30, 1.31, 1.32, 1.34, 1.40), (4, 2, 1.4, 1.2, 1.1, 1.05, 1, 1, 1, 1, 1)),
    "lead-acid": (2.1, tuple(v / 6 for v in (10.5, 11.51, 11.66, 11.81, 11.96, 12.10, 12.24, 12.37, 12.50, 12.62, 12.73)), (5, 2.5, 1.9, 1.6, 1.4, 1.3, 1.2, 1.1, 1.05, 1, 1)),
    "alkaline": (1.5, (.90, 1.17, 1.25, 1.30, 1.34, 1.38, 1.41, 1.44, 1.48, 1.53, 1.60), (6, 3.5, 2.6, 2.2, 1.9, 1.7, 1.5, 1.35, 1.2, 1.1, 1)),
    "lithium coin": (3.0, (2.0, 2.70, 2.88, 2.94, 2.97, 2.98, 2.99, 3.0, 3.01, 3.03, 3.20), (8, 4, 2.5, 1.9, 1.6, 1.4, 1.3, 1.2, 1.1, 1.05, 1)),
}
STEADY = "steady"
KINDS = (*CURVES, STEADY)
RUINED = ("li-ion", "lifepo4", "lead-acid")     # emptying these all the way harms them for good
GONE = 3.           # % of its charge past empty where nothing is left of the voltage
COULOMBS = 3.6      # in a mAh


@dataclass(frozen=True)
class Pack:
    volts: float
    ohms: float
    mah: float
    kind: str
    charge: float       # % left

    @property
    def cells(self) -> float:
        n = self.volts / CURVES[self.kind][0]
        return max(round(n), 1) if abs(n - round(n)) < .08 * n else n

    def _curves(self) -> list[tuple[float, float, float]]:
        """Charge left in %, the volts at rest and the ohms inside."""
        if self.kind == STEADY:
            return [(-GONE, 0.0, self.ohms), (0.0, self.volts, self.ohms), (100.0, self.volts, self.ohms)]
        _, volts, times = CURVES[self.kind]
        return [(-GONE, 0.0, self.ohms * times[0]), *((10.0 * i, v * self.cells, self.ohms * t) for i, (v, t) in enumerate(zip(volts, times)))]

    def at(self, left: float) -> tuple[float, float]:
        """Volts at rest and ohms inside with this much charge left."""
        rows = self._curves()
        left = min(max(left, rows[0][0]), rows[-1][0])
        for (a, va, ra), (b, vb, rb) in zip(rows, rows[1:]):
            if left <= b:
                s = (left - a) / (b - a)
                return va + (vb - va) * s, ra + (rb - ra) * s

    def used(self) -> list[tuple[float, float, float]]:
        """Coulombs given since now, the volts at rest and the ohms inside, for as long as it lasts and back to full."""
        return [((self.charge - left) / 100 * self.mah * COULOMBS, v, r) for left, v, r in reversed(self._curves())]

    def left(self, coulombs):
        """What is left in % after giving this much."""
        return self.charge - coulombs / COULOMBS / self.mah * 100


def pack(props: dict) -> Pack | None:
    """The battery that these values describe, or None if it isn't one that runs down."""
    if not props.get("capacity_mah") or props.get("chemistry") not in KINDS:
        return None
    return Pack(float(props["volts"]), float(props.get("r_internal", 0)), float(props["capacity_mah"]), props["chemistry"], float(props.get("charge", 100)))


def packs(ckt) -> dict[str, Pack]:
    from .library import props_of
    return {ref: p for ref, dev in ckt.devices.items() if dev and dev.model and dev.model[0][0] == "V" and (p := pack(props_of(dev, ckt.symbols[ref])))}


def lasting(hours: float) -> str:
    if hours * 60 < 59.5:
        return f"{hours * 60:.2g} minutes" if hours * 60 >= .95 else f"{hours * 3600:.2g} seconds"
    return f"{hours:.3g} hours" if hours < 72 else f"{hours / 24:.3g} days" if hours < 24 * 730 else f"{hours / 24 / 365:.2g} years"


def story(ref: str, p: Pack, seconds, coulombs) -> tuple[list[str], list[str]]:
    """What a run did to a battery: what went too far, and what is good to know."""
    over, notes = [], []
    left = p.left(coulombs)
    if (left <= 0).any() and p.charge > 0:
        over.append(f"{ref} is empty after {fmt(float(seconds[(left <= 0).argmax()]), 's')}." + (" Emptying it like this harms it for good; real packs should be cut off before." if p.kind in RUINED else ""))
    gave, took = float(coulombs[-1]) / COULOMBS, float(seconds[-1] - seconds[0])
    if gave > 0 and left[-1] > 0 and (took >= .5 or p.charge - left[-1] >= .1):
        notes.append(f"{ref} gave {gave:.3g} mAh of its {p.mah:g}, and has {left[-1]:.4g} % left. Going on like this, it would last another {lasting(float(left[-1]) / 100 * p.mah / gave * took / 3600)}.")
    return over, notes
