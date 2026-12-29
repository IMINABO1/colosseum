"""Where the design is: gravity, the air or water round it, the Earth's magnetic field, the floor, and how surfaces grip.

Everything here can be changed for a design. What isn't set is an ordinary room on Earth.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np

from ..doc import CommandError, Design, command, get, numbers, real

G = 9.80665
PLACES = {  # m/s², what is round it, the strength of its magnetic field at the equator in µT
    "earth": (G, "air", 31.0), "moon": (1.62, "vacuum", 0.0), "mars": (3.72, "mars air", 0.0), "space": (0.0, "vacuum", 0.0)}
MEDIA = {  # density kg/m³, viscosity Pa·s
    "air": (1.204, 1.81e-5), "vacuum": (0.0, 0.0), "water": (998.2, 1.002e-3), "seawater": (1025.0, 1.08e-3), "engine oil": (880.0, .2), "mars air": (.02, 1.3e-5)}
# How hard a dry surface grips once it slides, and how much of its speed it keeps when it bounces. Two materials use the
# geometric mean of theirs. The metals, acrylic, nylon, wood and rubber fit published tables; PLA, PETG and ABS come from
# tests of printed samples. Polycarbonate, FR4 and every bounce are estimates.
# Last, how many times harder it grips until it slips: from the same tables for metals, wood and rubber, and from tests of
# printed PLA, PETG and ABS on steel (6 to 18%). Nylon, polycarbonate, acrylic, titanium and FR4 are estimates.
GRIP = {"PETG": (.30, .4, 1.12), "PLA": (.30, .4, 1.12), "ABS": (.40, .4, 1.12), "nylon": (.25, .5, 1.1), "polycarbonate": (.35, .5, 1.15), "acrylic": (.50, .45, 1.15), "aluminium 6061": (.45, .4, 1.3),
        "steel": (.45, .5, 1.3), "steel A2": (.45, .5, 1.3), "titanium": (.38, .5, 1.2), "brass": (.44, .4, 1.15), "plywood": (.35, .4, 1.4), "FR4": (.30, .4, 1.15), "rubber": (.80, .7, 1.25)}
OTHER = (.35, .4, 1.15)
# What floors, walls and furniture are made of besides those, the same way: usual figures for dry, clean surfaces, not measured ones.
# Then how stiff it is and how much it takes before it gives, in MPa, for how hard a hit on it is.
SURFACES = {"wooden floor": (.35, .4, 1.4, 10000, 45), "laminate": (.28, .4, 1.3, 3000, 60), "tiles": (.45, .5, 1.2, 60000, 200), "vinyl": (.50, .35, 1.2, 50, 10), "concrete": (.60, .4, 1.25, 30000, 30), "carpet": (.55, .1, 1.3, 1, 1),
            "plaster": (.50, .4, 1.2, 4000, 8), "glass": (.40, .5, 1.3, 70000, 500), "fabric": (.45, .1, 1.3, 1, 1), "leather": (.45, .3, 1.3, 20, 10), "cardboard": (.40, .2, 1.3, 100, 3), "paper": (.35, .2, 1.3, 500, 5)}
GRIP |= {k: v[:3] for k, v in SURFACES.items()}
DEFAULT = {"place": "earth", "latitude": 45.0, "wind": [0.0, 0.0, 0.0], "floor": True, "floor_material": "plywood", "floor_tilt": [0.0, 0.0], "friction": {}, "temperature": 20.0}


@dataclass
class Surroundings:
    """SI units, except wind and magnetic: +Y is north, +Z is up."""
    gravity: float
    medium: str
    density: float
    viscosity: float
    wind: list[float]
    magnetic_ut: list[float]
    floor: bool
    floor_material: str
    floor_tilt: list[float]
    pairs: dict[str, float | list[float]]     # the friction while two materials slide, or that and the friction at rest
    temperature: float = 20.0

    def grip(self, a: str, b: str) -> float:
        known = self.pairs.get(_pair(a, b))
        return math.sqrt(GRIP.get(a, OTHER)[0] * GRIP.get(b, OTHER)[0]) if known is None else known[0] if isinstance(known, list) else known

    def rest(self, a: str, b: str, slides: float | None = None) -> float:
        """The friction until they slip. slides: what one part has of its own while it slides."""
        known = self.pairs.get(_pair(a, b))
        if slides is None and isinstance(known, list):
            return max(known)
        return (self.grip(a, b) if slides is None else slides) * math.sqrt(GRIP.get(a, OTHER)[2] * GRIP.get(b, OTHER)[2])

    def words(self) -> str:
        wind = math.hypot(*self.wind)
        parts = [f"{self.temperature:g} °C", f"gravity {self.gravity:.3g} m/s²", f"{self.medium} ({self.density:.4g} kg/m³, {self.viscosity:.3g} Pa·s)" if self.density or self.viscosity else "no air"]
        if wind:
            parts.append(f"wind {wind:.3g} m/s")
        return ", ".join([*parts, f"magnetic field {math.hypot(*self.magnetic_ut):.3g} µT"])


def _pair(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def surroundings(data: dict) -> Surroundings:
    s = {**DEFAULT, **data.get("surroundings", {})}
    g, medium, field = PLACES[s["place"]]
    medium = s.get("medium", medium)
    rho, mu = fluid(medium, s["temperature"])
    lat = math.radians(s["latitude"])
    # The Earth as a bar magnet, which is within about a third of the real field at any place.
    magnetic = [0.0, field * math.cos(lat), -2 * field * math.sin(lat)]
    return Surroundings(s.get("gravity", g), medium, s.get("density", rho), s.get("viscosity", mu), s["wind"], s.get("magnetic_ut", magnetic),
                        s["floor"], s["floor_material"], s["floor_tilt"], s["friction"], s["temperature"])


def fluid(medium: str, celsius: float) -> tuple[float, float]:
    """Density and viscosity at a temperature. The table's are at 20 °C; the oil's and seawater's thickness follow the usual curve for oil and water."""
    rho, mu = MEDIA[medium]
    if celsius == 20 or not rho:
        return rho, mu
    kelvin = celsius + 273.15
    if "air" in medium:
        return rho * 293.15 / kelvin, mu * (kelvin / 293.15) ** 1.5 * (293.15 + 111) / (kelvin + 111)
    if medium == "engine oil":
        return rho * (1 - 7e-4 * (celsius - 20)), mu * 10 ** (1780 * (1 / kelvin - 1 / 293.15))
    warm = min(max(celsius, 0), 100)
    curve = lambda c: 10 ** (247.8 / (c + 133.15))
    return rho * (1 - 4e-6 * ((warm - 4) ** 2 - 16 ** 2)), mu * curve(warm) / curve(20)


def fingerprint(data: dict) -> str:
    """Changes whenever something that could change how the assembly moves does."""
    core = {k: data.get(k) for k in ("params", "parts", "assembly", "surroundings", *(["room"] if data.get("room") else []))}
    core["assembly"] = {k: v for k, v in core["assembly"].items() if k != "groups"}
    if any(j.get("wired") for j in core["assembly"]["joints"].values()) or any(c.get("carries") or c.get("cameras") for c in core["assembly"]["components"].values()):
        core.update(circuit=data["circuit"], code=data.get("code"))
    if any(p.get("library") == "pcb" for p in data["parts"].values()):
        core["pcb"] = data["pcb"]
    return hashlib.sha1(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _choice(value, table, what) -> str:
    key = " ".join(str(value).lower().split())
    if key not in table:
        raise CommandError(f"{what} must be one of {', '.join(table)}, not {value!r}")
    return key


def _material(name) -> str:
    """A material, or one of the surfaces that only rooms have."""
    from .room import _surface
    return _surface(name)


@command
def set_surroundings(d: Design, place: str | None = None, gravity: float | None = None, medium: str | None = None, density: float | None = None, viscosity: float | None = None,
                     wind: list | None = None, latitude: float | None = None, magnetic_ut: list | None = None, floor: bool | None = None, floor_material: str | None = None,
                     floor_tilt: list | None = None, temperature: float | None = None, reset: bool = False):
    """Say where the design is, for simulating how it moves. Only what you give changes; reset goes back to an ordinary room on Earth first.
    place: earth, moon, mars or space, which sets gravity, air and magnetic field together. gravity in m/s². medium: air, vacuum, water, seawater, engine oil or mars air; density (kg/m³) and viscosity (Pa·s) change it.
    wind: [x, y, z] in m/s, or the current in water. latitude in degrees sets the Earth's magnetic field, or give it as magnetic_ut [east, north, up] in microtesla; +Y is north.
    floor: is there one. floor_tilt: degrees it leans about x and y. temperature in °C: it changes how strong and brittle the materials are, and the air or water."""
    s = {} if reset else dict(d.data.get("surroundings", {}))
    if place is not None:
        s["place"] = _choice(place, PLACES, "place")
        for k in ("gravity", "medium", "density", "viscosity", "magnetic_ut"):
            s.pop(k, None)
    if medium is not None:
        s["medium"] = _choice(medium, MEDIA, "medium")
        s.pop("density", None)
        s.pop("viscosity", None)
    for k, v, top in (("gravity", gravity, 1000), ("density", density, 25000), ("viscosity", viscosity, 1000)):
        if v is not None:
            s[k] = real(v, k, least=0, most=top)
    if temperature is not None:
        s["temperature"] = real(temperature, "temperature", least=-200, most=600)
    if latitude is not None:
        s["latitude"] = real(latitude, "latitude", least=-90, most=90)
        s.pop("magnetic_ut", None)
    for k, v, count in (("wind", wind, 3), ("magnetic_ut", magnetic_ut, 3), ("floor_tilt", floor_tilt, 2)):
        if v is not None:
            s[k] = numbers(v, count, k)
    if max(map(abs, s.get("floor_tilt", [0]))) > 80:
        raise CommandError("the floor can't lean more than 80 degrees")
    if floor is not None:
        if not isinstance(floor, bool):
            raise CommandError(f"floor must be true or false, not {floor!r}")
        s["floor"] = floor
    if floor_material is not None:
        s["floor_material"] = _material(floor_material)
    d.data["surroundings"] = s
    return surroundings(d.data).words()


def edits(data: dict, wanted: dict) -> dict:
    """What set_surroundings must be given to end up with these values, leaving out what a new place or fluid brings by itself."""
    d, out = Design.from_data({**data, "surroundings": dict(data["surroundings"])}), {}
    for k in ("place", "medium", *[k for k in wanted if k not in ("place", "medium")]):
        now = {**DEFAULT, **d.data["surroundings"], **vars(surroundings(d.data))}[k]
        same = np.allclose(now, wanted[k], rtol=1e-5, atol=1e-12) if not isinstance(now, (str, bool)) else now == wanted[k]
        if not same:
            out[k] = wanted[k]
            set_surroundings(d, **{k: wanted[k]})
    return out


@command
def set_friction(d: Design, a: str, b: str, value: float | None, rest: float | None = None):
    """The coefficient of friction between two materials while they slide, such as steel and nylon: 0 is slippery, 1 grips hard. Change it for wet, oiled or rough surfaces. None goes back to the typical dry value.
    rest: the friction until they slip, which is more. Left out, it is as many times more as is typical for these materials when dry, 1.1 for plastics to 1.4 for wood; the same as value for oiled ones or PTFE."""
    key = _pair(_material(a), _material(b))
    pairs = dict(d.data.setdefault("surroundings", {}).get("friction", {}))
    if value is None:
        pairs.pop(key, None)
    else:
        slides = real(value, "friction", least=0, most=5)
        pairs[key] = slides if rest is None else [slides, max(real(rest, "rest", least=0, most=5), slides)]
    d.data["surroundings"]["friction"] = pairs


PHYSICS = {"friction": (0, 5), "rest_friction": (0, 5), "bounce": (0, 1), "drag": (0, 5)}


@command
def set_physics(d: Design, id: str, friction: float | None = None, bounce: float | None = None, drag: float | None = None, magnet: list | None = None, reset: bool = False, rest_friction: float | None = None):
    """How one component behaves when it moves, instead of what its material and shape suggest. Only what you give changes; reset forgets the rest.
    friction: its grip on anything while it slides. rest_friction: its grip until it slips; left out, it is as much more as is typical for the materials. bounce: 0 to 1, how much speed it keeps when it hits something. drag: drag coefficient, about 0.47 for a ball, 1.05 for a cube, 0.05 for a streamlined body.
    magnet: its strength and direction [x, y, z] in A·m², in the part's own axes. A 10 x 3 mm N42 disc is about 0.24."""
    c = get(d.data["assembly"]["components"], id, "component")
    p = {} if reset else dict(c.get("physics", {}))
    for k, v in (("friction", friction), ("rest_friction", rest_friction), ("bounce", bounce), ("drag", drag)):
        if v is not None:
            p[k] = real(v, k, least=PHYSICS[k][0], most=PHYSICS[k][1])
    if magnet is not None:
        p["magnet"] = numbers(magnet, 3, "magnet")
    if p:
        c["physics"] = p
    else:
        c.pop("physics", None)
