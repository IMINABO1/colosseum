"""How stiff, strong and tough each material is at a given temperature, for working out what a hit does to it."""
from __future__ import annotations

from dataclasses import dataclass

from .model import MATERIALS, material_name

ROOM = 20.0
# Young's modulus in MPa and Poisson's ratio at 20 °C; how much it stretches past its yield point before it tears; the energy
# a crack takes in kJ/m²; and where it goes soft, in °C, if it does. PETG's stiffness is Prusament's datasheet and ABS's
# toughness is from tests of printed samples. The rest are usual figures for the material, not looked up for one maker's.
TABLE = {
    "PETG": (1500, .38, .03, 2.5, 80), "PLA": (2300, .35, .01, 2.0, 60), "ABS": (1900, .37, .04, 2.0, 105), "nylon": (1700, .39, .30, 6.0, 180),
    "polycarbonate": (2300, .37, .50, 8.0, 147), "acrylic": (3000, .37, .01, .5, 105), "aluminium 6061": (68900, .33, .10, 25.0, None), "steel": (200000, .29, .20, 100.0, None),
    "steel A2": (193000, .30, .30, 150.0, None), "titanium": (114000, .34, .10, 50.0, None), "brass": (100000, .35, .15, 60.0, None), "plywood": (9000, .30, .005, 3.0, None),
    "FR4": (22000, .15, .002, 3.0, 130), "rubber": (5, .45, 2.0, 10.0, None)}
# How much each grows with heat, in millionths per °C: usual figures.
GROWS = {"PETG": 60, "PLA": 68, "ABS": 90, "nylon": 80, "polycarbonate": 68, "acrylic": 70, "aluminium 6061": 23.6, "steel": 12, "steel A2": 17, "titanium": 8.6, "brass": 19, "plywood": 8, "FR4": 14, "rubber": 200}
OTHER = (2000, .37, .02, 2.0, None)


@dataclass(frozen=True)
class Matter:
    """N, mm and MPa. tears: kJ/m², the same number in N/mm."""
    name: str
    modulus: float
    nu: float
    yields: float
    stretch: float
    tears: float
    soft: bool

    def breaks(self, worn=0.0):
        """The stress a part that stayed elastic would show when the real one has stretched as far as it can: both soak up the same energy."""
        left = (self.stretch - worn).clip(0) if hasattr(worn, "clip") else max(self.stretch - worn, 0)
        return (self.yields ** 2 + 2 * self.modulus * self.yields * left) ** .5


def matter(name: str, celsius: float = ROOM) -> Matter:
    """A plastic gets brittle in the cold, and loses its strength as it nears the point where it goes soft."""
    known = material_name(name)
    if known is None:
        from .surroundings import SURFACES
        if name in SURFACES:
            *_, E, strong = SURFACES[name]
            return Matter(name, E, .3, strong, .02, 2.0, False)
    E, nu, stretch, tears, soft = TABLE.get(known, OTHER)
    strong = MATERIALS[known][1] if known else 40.0
    if soft is not None:
        left = max((soft - celsius) / (soft - ROOM), 0)
        # Cold plastic can take a little more before it yields, but it tears sooner, so none of that is counted. Glass holds FR4 up.
        strength = min(max(left ** (.25 if known == "FR4" else .7), .02), 1)
        stiff = min(1 - .003 * (celsius - ROOM), 1.2) * (1 if left > .15 else max(left / .15, .02))
        give = min(max(1 + .02 * (celsius - ROOM), .15), 4)
        return Matter(known, E * stiff, nu, strong * strength, stretch * give, tears * min(max(1 + .015 * (celsius - ROOM), .25), 3), celsius >= soft)
    strength, give = 1.0, 1.0
    if known == "aluminium 6061":
        strength = max(1 - max(celsius - 100, 0) / 220, .1)
    elif known in ("steel", "steel A2", "titanium", "brass"):
        strength = max(1 - max(celsius - 200, 0) / 700, .1)
    if known == "steel" and celsius < 0:
        give = max(1 + celsius / 50, .1)       # plain carbon steel turns brittle in the cold; stainless doesn't
    return Matter(known or str(name), E, nu, strong * strength, stretch * give, tears * give, False)
