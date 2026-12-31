"""Which material and which shape suit an aim such as "light and strong", with the numbers they are ranked by. The indices are from Ashby, Materials Selection in Mechanical Design."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .doc import CommandError, real
from .mech.matter import ROOM, TABLE, matter
from .mech.model import MATERIALS
from .mech.surroundings import GRIP

# Rough shop prices for small amounts, in US dollars a kilogram: filament for what is printed, sheet or bar for the rest. Estimates that vary a lot, so only big differences mean anything.
PRICE = {"PETG": 20, "PLA": 20, "ABS": 20, "nylon": 40, "polycarbonate": 35, "acrylic": 9, "aluminium 6061": 9, "steel": 3, "steel A2": 8, "titanium": 60, "brass": 13, "plywood": 3, "FR4": 25, "rubber": 7}
MADE = {"3D print": ("PETG", "PLA", "ABS", "nylon", "polycarbonate"), "laser cut": ("plywood", "acrylic"),
        "machined": ("aluminium 6061", "steel", "steel A2", "titanium", "brass", "nylon", "polycarbonate", "acrylic", "plywood", "FR4")}
LOADS = {  # what it is, then the powers of stiffness and strength in the index for the lightest part
    "bend": ("a beam that bends", 1 / 2, 2 / 3), "panel": ("a flat panel that bends", 1 / 3, 1 / 2), "pull": ("a tie that is pulled", 1, 1),
    "column": ("a column that is pressed", 1 / 2, 1), "twist": ("a shaft that is twisted", 1 / 2, 2 / 3)}
SAYS_LOAD = (("twist", r"twist|torsion|torque|shaft|axle"), ("panel", r"panel|plate|sheet|shelf|lid\b|floor"), ("column", r"column|\blegs?\b|\bposts?\b|compress|strut|squash|buckl"),
             ("pull", r"\bpull|tension|\bties?\b|hang|cable|rope"), ("bend", r"beam|bend|\barms?\b|cantilever|span|bridge"))
OPPOSITE = {"heavy": "light", "slippery": "grippy", "expensive": "cheap", "bendy": "stiff", "brittle": "tough", "weak": "strong"}
SAYS = (("grippy", r"grip|non-?slip|anti-?slip|high friction|sticky"), ("slippery", r"slip|slid(e|ing)|low[- ]friction|bearing|bushing|smooth"), ("light", r"light|low[- ]mass|low[- ]weight"),
        ("heavy", r"heav|dense|ballast|counterweight|flywheel"), ("stiff", r"stiff|rigid"), ("strong", r"strong|strength|sturdy|robust"), ("tough", r"tough|impact|shock|\bdrop|unbreakable|crash"),
        ("cheap", r"cheap|low[- ]cost|budget|affordable|inexpensive"), ("spinning", r"\bspin|flywheel|rotor"), ("fast", r"fast|quick|speed|agile"), ("springy", r"spring|flexib|bendy|snap|living hinge|elastic"),
        ("clear", r"clear|transparent|see[- ]through"))
PROCESS = (("3D print", r"3-?d[- ]?print|\bprint"), ("laser cut", r"laser"), ("machined", r"machin|\bcnc\b|\bmill|lathe"))
NO_FIGURES = (("how it conducts electricity", r"conduct|insulat"), ("water and weather", r"waterproof|outdoor|weather|\buv\b|sunlight|corro|rust|salt"), ("food or skin contact", r"food|skin|medical"),
              ("chemicals", r"chemical|solvent|acid|\boil\b|fuel"), ("sound and shaking", r"quiet|damp|vibrat"), ("wear", r"\bwear|abras"), ("fatigue", r"fatigue|cycles"), ("looks", r"pretty|beautiful|look"))
SHEET = ("plywood", "acrylic", "FR4")
KEEPS = .4      # of its strength, for a material to count as standing the heat


@dataclass(frozen=True)
class Stuff:
    """A material at one temperature. density g/cm³, modulus GPa, strength MPa, price $/kg."""
    name: str
    density: float
    modulus: float
    strength: float
    toughness: float
    stretch: float
    friction: float
    price: float
    soft: float | None

    @property
    def shear(self) -> float:
        return self.modulus / (2 * (1 + TABLE[self.name][1]))


def stuff(name: str, celsius: float = ROOM) -> Stuff:
    m = matter(name, celsius)
    return Stuff(name, MATERIALS[name][0], m.modulus / 1000, m.yields, m.tears, m.stretch, GRIP[name][0], PRICE[name], TABLE[name][4])


def read(aim: str) -> dict:
    """What an aim in plain words asks for: properties, load, temperature, process, and what there are no figures for."""
    text = " ".join(str(aim).lower().replace("°", " °").split())
    wants, out = [], {"load": "", "made": "", "celsius": None}
    if m := re.search(r"(-?\d+(?:\.\d+)?) ?(?:°|deg(?:rees)?)? ?([cf])\b", text):
        out["celsius"] = float(m[1]) if m[2] == "c" else (float(m[1]) - 32) / 1.8
        text = text.replace(m[0], " ")
    elif re.search(r"heat|hot\b|high temperature", text):
        out["celsius"], out["guessed"] = 100.0, True
    for word, other in OPPOSITE.items():
        text = re.sub(rf"\b(?:not|isn't|never|no) (?:too |very |so )?{word}\w*", other, text)
    for name, pattern in SAYS:
        if re.search(pattern, text):
            wants.append(name)
            text = re.sub(pattern, " ", text) if name == "grippy" else text
    out["load"] = next((k for k, p in SAYS_LOAD if re.search(p, text)), "")
    out["made"] = next((k for k, p in PROCESS if re.search(p, text)), "")
    return {**out, "wants": wants, "unknown": [what for what, p in NO_FIGURES if re.search(p, text)]}


def _power(p: float) -> str:
    return "" if p == 1 else {1 / 2: "^(1/2)", 1 / 3: "^(1/3)", 2 / 3: "^(2/3)"}[p]


def _indices(wants: list[str], load: str) -> list[tuple[str, str, callable]]:
    """What to rank by: a formula, what it means, and its value. Bigger is better for every one."""
    _, stiff, strong = LOADS[load]
    E = "G" if load == "twist" else "E"
    modulus = lambda s: s.shear if load == "twist" else s.modulus
    out, per = [], []        # per: what to have little of
    if "light" in wants:
        per.append(("ρ", "weight", lambda s: s.density))
    if "cheap" in wants:
        per.append(("(ρ·price)", "money", lambda s: s.density * s.price))
    if "heavy" in wants or not per:
        per = [("", "", lambda s: 1.0), *per]
    for word, name, p, value in (("stiff", E, stiff, modulus), ("strong", "σ", strong, lambda s: s.strength)):
        if word in wants:
            for under, what, cost in per:
                q = p if under else 1
                out.append((f"{name}{_power(q)}{'/' + under if under else ''}", f"{'stiffness' if word == 'stiff' else 'strength'}{' for its ' + what if what else ' in the same size'}",
                            lambda s, q=q, value=value, cost=cost: value(s) ** q / cost(s)))
    if not {"stiff", "strong"} & set(wants):
        out += [(f"1/{under}", f"little {what} for its size", lambda s, cost=cost: 1 / cost(s)) for under, what, cost in per if under]
    if "heavy" in wants:
        out.append(("ρ", "weight in the same size" + (", so air and friction slow it less" if "fast" in wants else ""), lambda s: s.density))
    elif "fast" in wants:
        out.append(("(E/ρ)^(1/2)", "how quickly it can move without shaking", lambda s: (s.modulus / s.density) ** .5))
    if "spinning" in wants:
        out.append(("(σ/ρ)^(1/2)", "rim speed in km/s before a spinning ring bursts", lambda s: (s.strength / s.density / 1000) ** .5))
    if "tough" in wants:
        out.append(("Gc", "energy in kJ/m² that a crack takes", lambda s: s.toughness))
    if "springy" in wants:
        out.append(("σ/E", "how far it bends and still springs back, in %", lambda s: s.strength / s.modulus / 10))
    if "slippery" in wants:
        out.append(("1/μ", "how little it grips", lambda s: 1 / s.friction))
    if "grippy" in wants:
        out.append(("μ", "how hard it grips", lambda s: s.friction))
    return out


def materials(aim: str, load: str = "", temperature: float | None = None, made: str = "", most: int = 5) -> dict:
    """Atlas's materials ranked for an aim. Each is scored against the best one for every index, and the scores are multiplied together evenly (their geometric mean)."""
    asked = read(aim)
    load, made = load or asked["load"], made or asked["made"]
    if load and load not in LOADS:
        raise CommandError(f"load must be one of {', '.join(LOADS)}, not {load!r}")
    if made and made not in MADE:
        raise CommandError(f"made must be one of {', '.join(MADE)}, not {made!r}")
    celsius = asked["celsius"] if temperature is None else real(temperature, "temperature", least=-200, most=600)
    wants = asked["wants"]
    if not wants:
        if celsius is None and not made:
            raise CommandError(f"say what it should be: {', '.join(k for k, _ in SAYS)}, a temperature such as 100 °C, or 3D-printed"
                               + (f". Colosseum has no figures for {' or '.join(asked['unknown'])}" if asked["unknown"] else ""))
        wants = ["light", "strong"]
    elif load and set(wants) <= {"light", "cheap"}:
        wants = [*wants, "stiff", "strong"]
    left_out, pool = {}, []
    for name in MATERIALS:
        s, warm = stuff(name), stuff(name, ROOM if celsius is None else celsius)
        kept = warm.strength / s.strength
        if made and name not in MADE[made]:
            continue
        if "clear" in wants and MATERIALS[name][3] != "clear":
            left_out[name] = "isn't clear"
        elif s.soft is not None and celsius is not None and celsius >= s.soft - 5:
            left_out[name] = f"goes soft at about {s.soft:g} °C"
        elif kept < KEEPS:
            left_out[name] = f"keeps only {kept:.0%} of its strength at {celsius:g} °C"
        else:
            pool.append(warm)
    if not pool:
        raise CommandError(f"none of Colosseum's materials does all of that: {'; '.join(f'{k} {v}' for k, v in left_out.items())}")
    index = _indices([w for w in wants if w != "clear"] or ["light", "strong"], load or "bend")
    values = {s.name: [f(s) for _, _, f in index] for s in pool}
    best = [max(v[i] for v in values.values()) for i in range(len(index))]
    rows = sorted(({"material": s.name, "score": math.prod(v / b for v, b in zip(values[s.name], best)) ** (1 / len(index)), "values": values[s.name], "stuff": s} for s in pool), key=lambda r: -r["score"])
    for r in rows:
        r["but"] = _but(r["stuff"], rows, wants, made)
    return {"aim": aim, "wants": wants, "assumed": [] if asked["wants"] else ["light and strong"], "load": load or "bend", "load_given": bool(load), "celsius": celsius, "guessed": asked.get("guessed", False) and temperature is None,
            "made": made, "index": [(f, what) for f, what, _ in index], "rows": rows[:most], "left_out": left_out, "unknown": asked["unknown"]}


def _but(s: Stuff, rows, wants, made) -> list[str]:
    """The catches of a material beside the others in the list."""
    others = [r["stuff"] for r in rows]
    light, cheap = min(o.density for o in others), min(o.price * o.density for o in others)
    out = []
    if s.density > 2.5 * light and "heavy" not in wants:
        out.append(f"{s.density / light:.1f} times as heavy as the lightest here in the same size")
    if s.price * s.density > (3 if "cheap" in wants else 20) * cheap:
        out.append(f"costs about {s.price * s.density / cheap:.0f} times as much as the cheapest here in the same size")
    if s.toughness < 1 or s.stretch <= .015:
        out.append("brittle: it cracks rather than bends when hit")
    if s.soft is not None and s.soft <= 80:
        out.append(f"goes soft at about {s.soft:g} °C, so not for a hot car or near a hot motor")
    if s.modulus < 3 and "stiff" in wants:
        out.append("needs thick or ribbed shapes to be stiff")
    if s.friction >= .5 and "slippery" in wants:
        out.append("grips more than most")
    if s.name in MADE["3D print"] and made in ("", "3D print"):
        out.append("a print is weaker between its layers than these numbers say")
    if s.name in SHEET and made in ("", "machined"):
        out.append("sold as flat sheet, so thick shapes are glued up")
    if s.name == "nylon":
        out.append("soaks up water from the air and gets softer and a little larger")
    if s.name == "steel":
        out.append("rusts unless it is painted or oiled")
    return out


# ---- shapes

def _slender(name: str) -> tuple[float, float, float]:
    """How thin a wall may be, as width over thickness, before it buckles locally instead of yielding: a tube's diameter, a wall held along both edges, and a wall with one free edge.
    Plate buckling with k = 4 and k = 0.43; a tube with half of the classical value, because real ones are never perfectly round."""
    s = stuff(name)
    plate = lambda k: math.sqrt(k * math.pi ** 2 / (12 * (1 - TABLE[name][1] ** 2)) * s.modulus * 1000 / s.strength)
    return .6 * s.modulus * 1000 / s.strength, plate(4), plate(.43)


@dataclass
class Shape:
    """A cross-section and how it compares with a solid one that weighs the same: times as stiff and as strong when bent, and as stiff when twisted."""
    name: str
    size: str
    stiff: float
    strong: float
    twist: float
    note: str
    numbers: dict


def shapes(load: str = "bend", material: str = "PETG", area: float = 100.0, span: float = 200.0, wall: float = 1.2) -> list[Shape]:
    """Shapes for a load, best first. area: mm² of material across the part, so its mass is area × length × density. For a panel it is the thickness of the solid plate in mm, times 10 mm.
    wall: the thinnest wall it can be made with, in mm."""
    from .mech.model import material_name
    if load not in LOADS:
        raise CommandError(f"load must be one of {', '.join(LOADS)}, not {load!r}")
    if (name := material_name(material)) is None:
        raise CommandError(f"unknown material {material!r}; use {', '.join(MATERIALS)}")
    A, L, t0 = real(area, "area", over=0), real(span, "span", over=0), real(wall, "wall", over=0)
    round_, held, free = _slender(name)
    if load == "pull":
        return []
    if load == "panel":
        out = _panels(A / 10, t0, held, free)
    else:
        out = _beams(A, L, t0, round_, held, free, stuff(name))
    if name in SHEET:
        out = [s for s in out if s.name != "round tube"]
    better = [s for s in out if gain(s, load) > 1.05]
    return sorted(better, key=lambda s: -gain(s, load))


def gain(s: Shape, load: str) -> float:
    """The number that counts for a load. A column buckles the way it is weakest."""
    return s.twist if load == "twist" else min(s.stiff, s.numbers.get("weak", math.inf)) if load == "column" else s.stiff


def _beams(A, L, wall, round_, held, free, s) -> list[Shape]:
    I0, Z0, J0 = A ** 2 / 12, A ** 1.5 / 6, .1406 * A ** 2       # a solid square bar
    out = []
    t = max(wall, math.sqrt(A / (math.pi * (round_ - 1))) if round_ > 1 else math.inf)
    D = A / (math.pi * t) + t
    if D > 2.2 * t:
        I = math.pi * (D ** 4 - (D - 2 * t) ** 4) / 64
        out.append(Shape("round tube", f"Ø{D:.1f} mm, {t:.1f} mm wall", I / I0, I / (D / 2) / Z0, 2 * I / J0, "Equally good in every direction, and the best for twisting.", {"D": D, "t": t, "I": I}))
    t = max(wall, math.sqrt(A / (4 * (held + 1))))
    B = A / (4 * t) + t
    if B > 2.2 * t:
        I = (B ** 4 - (B - 2 * t) ** 4) / 12
        out.append(Shape("square tube", f"{B:.1f} × {B:.1f} mm, {t:.1f} mm wall", I / I0, I / (B / 2) / Z0, t * (B - t) ** 3 / J0, "Easier to screw things to than a round one.", {"B": B, "t": t, "I": I}))
    # flanges half as wide as it is high, so both the web and the flanges set how thin it can be
    t = max(wall, math.sqrt(A / (2 * (held + 1))), math.sqrt(A / (2 * (4 * free + 1))))
    h = A / (2 * t) + t
    if h > 4 * t:
        w = h / 2
        I, weak = (w * h ** 3 - (w - t) * (h - 2 * t) ** 3) / 12, (2 * t * w ** 3 + (h - 2 * t) * t ** 3) / 12
        out.append(Shape("I-beam", f"{h:.1f} mm high, {w:.1f} mm wide, {t:.1f} mm thick", I / I0, I / (h / 2) / Z0, (2 * w + h - 2 * t) * t ** 3 / 3 / J0,
                         f"Only upright: sideways it is {weak / I0:.1f} times as stiff as the solid bar, and it twists easily. Print it lying down.", {"h": h, "w": w, "t": t, "I": I, "weak": weak / I0}))
    # two thirds of the material in the chords; the rest is in the diagonals, which only carry it from one to the other
    chord = A / 3
    high = min(L / 8, math.pi * math.sqrt(chord / 12) * math.sqrt(s.modulus * 1000 / s.strength))
    if chord ** .5 >= wall and high > 3 * chord ** .5:
        out.append(Shape("truss", f"{high:.1f} mm high, chords of {chord ** .5:.1f} × {chord ** .5:.1f} mm", chord * high ** 2 / 2 / I0, chord * high / Z0, 0,
                         "For long spans loaded where the bars meet. The joints and the give of the diagonals take off a part of this. The truss_beam design is one.", {"h": high, "chord": chord, "I": chord * high ** 2 / 2, "weak": 2 * chord ** 2 / 12 / I0}))
    return out


def _panels(T, wall, held, free) -> list[Shape]:
    I0, Z0 = T ** 3 / 12, T ** 2 / 6         # for each mm of width
    out = []
    apart, reach = min(held, 15), min(free, 10)       # rib spacing and height, in thicknesses
    t = max(wall, T / (1 + reach / apart))
    if T > 1.2 * t:
        gap, high = apart * t, (T - t) * apart
        rib = T - t
        mid = (t * t / 2 + rib * (t + high / 2)) / T
        I = t ** 3 / 12 + t * (mid - t / 2) ** 2 + rib * high ** 2 / 12 + rib * (t + high / 2 - mid) ** 2
        out.append(Shape("plate with ribs", f"{t:.1f} mm skin, ribs {high:.1f} mm high and {t:.1f} mm thick every {gap:.1f} mm", I / I0, I / max(mid, t + high - mid) / Z0, 1.0,
                         "Stiff along the ribs only; cross them if it bends both ways. Prints without supports. The ribbed_plate design is one.", {"skin": t, "rib": high, "gap": gap, "I": I}))
    t, share = max(wall, T / 4), .15
    if T > 2.3 * t:
        core = (T - 2 * t) / share
        I = t * (core + t) ** 2 / 2 + t ** 3 / 6 + share ** 2 * core ** 3 / 12      # a foam's stiffness goes with the square of its density
        out.append(Shape("sandwich", f"two {t:.1f} mm skins, {core:.1f} mm apart, on a core that is {share:.0%} solid", I / I0, I / (core / 2 + t) / Z0, I / I0,
                         "Stiff both ways. In a print this is solid skins over 15 % infill. A sharp load can dent the skin, so spread it.", {"skin": t, "core": core, "I": I}))
    return out


# ---- both, in words

def advise(aim: str, load: str = "", temperature: float | None = None, made: str = "", area: float = 100.0, span: float = 200.0, wall: float = 0) -> dict:
    """Materials, and shapes for the best of them. wall 0 means 1.2 mm for a print and 1 mm for anything else."""
    got = materials(aim, load, temperature, made)
    first = got["rows"][0]["material"]
    wants = set(got["wants"])
    if wants & {"stiff", "strong", "light"} and "heavy" not in wants:
        wall = wall or (1.2 if first in MADE["3D print"] else 1.0)
        got["shapes"] = shapes(got["load"], first, area, span, wall)
        got["solid"] = f"a solid plate {area / 10:g} mm thick" if got["load"] == "panel" else f"a solid square bar of {area:g} mm² ({area ** .5:.1f} × {area ** .5:.1f} mm)"
        got["span"] = span
    return got


def in_words(got: dict) -> str:
    where = f" at {got['celsius']:g} °C" if got["celsius"] is not None else ""
    out = [f"For {got['aim']!r}, as {LOADS[got['load']][0]}{where}{', ' + {'3D print': '3D-printed'}.get(got['made'], got['made']) if got['made'] else ''}:"]
    if not got["load_given"] and {"stiff", "strong"} & set(got["wants"]):
        out.append(f"Nothing said how it is loaded, so bending is assumed. load can be {', '.join(LOADS)}.")
    if got["guessed"]:
        out.append("No temperature was given, so 100 °C is assumed.")
    if got["assumed"]:
        out.append("Beyond that nothing was asked, so they are ranked as light and strong.")
    out.append("Ranked by " + " and ".join(f"{f} ({what})" for f, what in got["index"]) + ". E in GPa, σ in MPa, ρ in g/cm³.")
    for n, r in enumerate(got["rows"], 1):
        s = r["stuff"]
        out.append(f"{n}. {r['material']}: score {r['score']:.2f}; " + ", ".join(f"{f} = {v:.3g}" for (f, _), v in zip(got["index"], r["values"]))
                   + f". E {s.modulus:.3g}, σ {s.strength:.0f}, ρ {s.density:g}, friction {s.friction:g}, about ${s.price:g}/kg." + (f" But {'; '.join(r['but'])}." if r["but"] else ""))
    if got["left_out"]:
        out.append("Left out: " + "; ".join(f"{k} {v}" for k, v in got["left_out"].items()) + ".")
    if got["unknown"]:
        out.append(f"Colosseum has no figures for {' or '.join(got['unknown'])}, so check that yourself.")
    if "shapes" in got:
        if got["load"] == "pull":
            out.append("Shape: for a straight pull only the amount of material counts, so a solid bar is as good as any shape.")
        elif got["shapes"]:
            out.append(f"Shapes in {got['rows'][0]['material']}, against {got['solid']} of the same weight" + (f", over {got['span']:g} mm" if any(x.name == "truss" for x in got["shapes"]) else "") + ":")
            does = {"twist": lambda x: f"{x.twist:.1f} times as stiff when twisted", "column": lambda x: f"takes {gain(x, 'column'):.1f} times the load before it buckles"}
            bent = lambda x: f"{x.stiff:.1f} times as stiff and {x.strong:.1f} times as strong when bent"
            out += [f"- {x.name}, {x.size}: {does.get(got['load'], bent)(x)}. {x.note}" for x in got["shapes"]]
        else:
            out.append("No hollow or ribbed shape beats a solid one here: the walls would be thinner than it can be made.")
    out.append("The prices are rough guesses and strengths are typical figures. Simulate the real shape before you rely on it.")
    return "\n".join(out)


# ---- a part under a steady load

def press(solid, material: str, held: list[dict], push: list[dict], celsius: float = ROOM, bricks: int = 6000) -> dict:
    """How far a part bends in mm (at most, and on average where it is pushed) and the stress in MPa under a steady load, by finite elements.
    held: boxes [[x0, y0, z0], [x1, y1, z1]] where the part can't move, as {"box": ..., "only": "z"} if it is only stopped along some axes. push: {"box": ..., "force": [x, y, z] in N} spread over that box.
    Where it is held or pushed the stress in the grid means nothing, so it is read outside those boxes."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    from .mech.stress import Grid, _brick, _order, von_mises
    m, grid = matter(material, celsius), Grid(solid, bricks)
    inside = lambda box, slack=1e-6: ((grid.nodes >= np.min(box, 0) - slack) & (grid.nodes <= np.max(box, 0) + slack)).all(1)
    kinds, which = np.unique(np.round(grid.size, 3), axis=0, return_inverse=True)
    made, which = [_brick(tuple(k), m.nu) for k in kinds], which.reshape(-1)
    order, n = _order(grid.nodes), 3 * len(grid.nodes)
    at = np.empty(n, int)
    at[(order[:, None] * 3 + np.arange(3)).reshape(-1)] = np.arange(n)
    dof = (grid.of[:, :, None] * 3 + np.arange(3)).reshape(-1, 24)
    values = np.stack([k[0] for k in made])[which] * (m.modulus * grid.full)[:, None, None]
    K = sparse.csc_matrix((values.ravel(), (np.repeat(at[dof], 24, 1).ravel(), np.tile(at[dof], (1, 24)).ravel())), (n, n))
    fixed, load, near, under = np.zeros(n, bool), np.zeros(n), np.zeros(len(grid.nodes), bool), []
    for h in held:
        nodes = inside(h["box"])
        if not nodes.any():
            raise CommandError(f"there is no material to hold in the box {h['box']}")
        near |= nodes
        for a in h.get("only", "xyz"):
            fixed[np.flatnonzero(nodes) * 3 + "xyz".index(a)] = True
    weight = np.bincount(grid.of.ravel(), np.repeat(grid.volume / 8, 8), len(grid.nodes))
    for p in push:
        nodes = np.flatnonzero(inside(p["box"]))
        if not len(nodes):
            raise CommandError(f"there is no material to push on in the box {p['box']}")
        near[nodes] = True
        under.append((nodes, weight[nodes] / weight[nodes].sum(), np.array(p["force"], float)))
        for i, f in enumerate(p["force"]):
            load[nodes * 3 + i] += f * weight[nodes] / weight[nodes].sum()
    free = np.zeros(n, bool)
    free[at[~fixed]] = True
    x, inner = np.zeros(n), K[free][:, free]
    right = np.empty(n)
    right[at] = load
    x[free] = splu(inner + sparse.identity(inner.shape[0]) * inner.diagonal().mean() * 1e-12, permc_spec="NATURAL", diag_pivot_thresh=0, options={"SymmetricMode": True}).solve(right[free])
    u = x[at]
    if not np.isfinite(u).all() or np.abs(u).max() > 1e3 * np.ptp(grid.nodes, 0).max():
        raise CommandError("nothing stops the part from moving away; hold it in more places")
    s = np.einsum("nsij,nj->nsi", np.stack([k[1] for k in made])[which], u[dof]) * m.modulus
    xx, yy, zz, xy, yz, zx = np.moveaxis(s, -1, 0)
    mises = von_mises(np.stack([np.stack([xx, xy, zx], -1), np.stack([xy, yy, yz], -1), np.stack([zx, yz, zz], -1)], -2)).max(1)
    mises[near[grid.of].any(1) | (grid.full < .5)] = 0
    k, move = int(np.argmax(mises)), np.linalg.norm(u.reshape(-1, 3), axis=1)
    gives = sum(np.average(u.reshape(-1, 3)[nodes], axis=0, weights=w) @ f for nodes, w, f in under) / np.linalg.norm([f for _, _, f in under], axis=1).sum()
    return {"bends": float(move.max()), "gives": float(gives), "stress": float(mises[k]), "at": [float(v) for v in grid.middle[k]], "yields": m.yields, "margin": float(m.yields / max(mises[k], 1e-9))}
