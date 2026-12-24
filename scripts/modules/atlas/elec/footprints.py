"""Copper pads, outline and body of each package. Millimetres, y up, seen from the top."""
from __future__ import annotations

import copy
import itertools
import math
import re
from dataclasses import dataclass, field

BLACK, GREY, TAN, WHITE, GREEN, GOLD, SILVER = (.03, .03, .035), (.35, .36, .38), (.55, .42, .28), (.85, .85, .82), (.05, .35, .2), (.8, .62, .25), (.72, .74, .76)


@dataclass
class Pad:
    num: str
    x: float
    y: float
    w: float
    h: float
    shape: str = "rect"          # rect, round, or hole for one without copper
    drill: float = 0.0
    corner: float = 0.0          # radius of a rectangle's corners


@dataclass
class Footprint:
    name: str
    pads: list[Pad]
    court: tuple[float, float, float, float]
    silk: list = field(default_factory=list)
    body: list = field(default_factory=list)   # ("box", cx, cy, z, w, l, h, colour) or ("cyl", cx, cy, z, d, h, colour)
    court_shape: list = field(default_factory=list)     # its real outline, when that isn't a rectangle


def _rect(w, h, cx=0.0, cy=0.0):
    return ("line", [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2), (cx - w / 2, cy - h / 2)])


def _chip(name, L, W, pad_w, pad_h, pitch, height, color, ends=SILVER, diode=False):
    pads = [Pad("1", -pitch / 2, 0, pad_w, pad_h), Pad("2", pitch / 2, 0, pad_w, pad_h)]
    e = L * .22
    x = pitch / 2 + pad_w / 2 + .25
    y = max(W, pad_h) / 2 + .25
    silk = [("line", [(-.2 * L, W / 2 + .12), (.2 * L, W / 2 + .12)]), ("line", [(-.2 * L, -W / 2 - .12), (.2 * L, -W / 2 - .12)])]
    if diode:
        silk.append(("line", [(x, -W / 2), (x, W / 2)]))     # beside pad 2, the cathode, where the part has its band
    return Footprint(name, pads, (-x, -y, x, y), silk,
                     [("box", 0, 0, 0, L - 2 * e, W, height, color), ("box", -L / 2 + e / 2, 0, 0, e, W, height, ends), ("box", L / 2 - e / 2, 0, 0, e, W, height, ends)])


def _header(n):
    pads = [Pad(str(i + 1), 2.54 * i, 0, 1.7, 1.7, "rect" if i == 0 else "round", 1.0) for i in range(n)]
    w = 2.54 * n
    cx = 2.54 * (n - 1) / 2
    body = [("box", cx, 0, 0, w, 2.5, 2.5, BLACK)] + [("box", p.x, 0, -1.6 - 1.4, .64, .64, 12.0, GOLD) for p in pads]
    return Footprint(f"PinHeader_1x{n:02d}", pads, (-1.5, -1.5, w - 1.0, 1.5), [_rect(w, 2.54, cx)], body)


def _terminal(n):
    p = 5.08
    pads = [Pad(str(i + 1), p * i, 0, 2.6, 2.6, "rect" if i == 0 else "round", 1.3) for i in range(n)]
    cx, w = p * (n - 1) / 2, p * n
    body = [("box", cx, .2, 0, w, 10.0, 10.0, (.1, .32, .6))] + [("cyl", q.x, .8, 9.9, 3.6, .35, SILVER) for q in pads] + \
           [("box", q.x, -4.75, 2.0, 3.6, .25, 4.2, (.02, .02, .025)) for q in pads] + [("box", q.x, 0, -3.0, .9, .9, 3.0, SILVER) for q in pads]
    return Footprint(f"TerminalBlock_5.08_{n}", pads, (-p / 2 - .3, -5.1, p * n - p / 2 + .3, 5.5), [_rect(w, 10.2, cx, .2)], body)


def _sot(name, pins, w, l, pad, span, tab=None):
    pads = [Pad(num, x, y, *pad) for num, x, y in pins] + ([tab] if tab else [])
    x, y = max(abs(p.x) + p.w / 2 for p in pads) + .25, max(abs(p.y) + p.h / 2 for p in pads) + .25
    legs = [("box", (p.x + (w / 2 if p.x > 0 else -w / 2)) / 2, p.y, 0, abs(p.x) - w / 2 + .3, 3.0 if p.h > 3 else .7 if l > 5 else .4, .2, SILVER) for p in pads]
    return Footprint(name, pads, (-x, -y, x, y), [("line", [(-w / 2, l / 2 + .15), (w / 2, l / 2 + .15)]), ("line", [(-w / 2, -l / 2 - .15), (w / 2, -l / 2 - .15)]), ("circle", -abs(pads[0].x) - .9, pads[0].y, .15)],
                     [("box", 0, 0, .1, w, l, 1.1 if l < 5 else 1.6, BLACK), *legs])


def _dual(name, n, pitch, span, pad, drill=0.0, body=(5, 5, 1.5)):
    half = n // 2
    y0 = pitch * (half - 1) / 2
    sh = "round" if drill else "rect"
    pads = [Pad(str(i + 1), -span / 2, y0 - pitch * i, *pad, "rect" if i == 0 else sh, drill) for i in range(half)]
    pads += [Pad(str(half + i + 1), span / 2, -y0 + pitch * i, *pad, sh, drill) for i in range(half)]
    bw, bl, bh = body
    x, y = span / 2 + pad[0] / 2 + .25, max(bl / 2, y0 + pad[1] / 2) + .25
    z = .5 if drill else .15
    legs = [("box", (p.x + (bw / 2 if p.x > 0 else -bw / 2)) / 2, p.y, 0 if not drill else -3, max(span / 2 - bw / 2, .3) + .3, .45, .25 if not drill else 4.6, SILVER) for p in pads]
    return Footprint(name, pads, (-x, -y, x, y), [_rect(bw - .4, bl, 0, 0), ("circle", -bw / 2 + 1, y0, .35)], [("box", 0, 0, z, bw, bl, bh, BLACK), *legs])


def _uno_shield():
    pads, body, silk = [], [], []
    rows = {"J1": (27.94, 2.54, 8), "J3": (50.8, 2.54, 6), "J2": (18.796, 50.8, 10), "J4": (44.704, 50.8, 8)}
    for j, (x0, y, n) in rows.items():
        for i in range(n):
            num = i + 1 if j in ("J1", "J3") else n - i
            pads.append(Pad(f"{j}.{num}", x0 + 2.54 * i, y, 1.6, 1.6, "round", 1.0))
            body.append(("box", x0 + 2.54 * i, y, -1.6 - 2.5 - 5.9, .64, .64, 5.9 + 2.5 + 1.6 + 1.0, GOLD))
        cx = x0 + 2.54 * (n - 1) / 2
        body.append(("box", cx, y, -1.6 - 2.5, 2.54 * n, 2.5, 2.5, BLACK))
        silk.append(_rect(2.54 * n, 2.54, cx, y))
    return Footprint("Arduino_Uno_Shield", pads, (0, 0, 0, 0), silk, body)


def _radial(name, d, pitch, h, color):
    pads = [Pad("1", -pitch / 2, 0, 1.6, 1.6, "rect", .8), Pad("2", pitch / 2, 0, 1.6, 1.6, "round", .8)]
    r = d / 2 + .25
    return Footprint(name, pads, (-r, -r, r, r), [("circle", 0, 0, d / 2)], [("cyl", 0, 0, .2, d, h, color)])


def _crystal():
    pads = [Pad("1", -2.44, 0, 1.6, 1.6, "rect", .8), Pad("2", 2.44, 0, 1.6, 1.6, "round", .8)]
    body = [("box", 0, 0, .2, 6.4, 4.65, 3.5, SILVER)] + [("cyl", x, 0, .2, 4.65, 3.5, SILVER) for x in (-3.2, 3.2)] + [("box", p.x, 0, -3.0, .45, .45, 3.2, SILVER) for p in pads]
    return Footprint("Crystal_HC49", pads, (-5.8, -2.6, 5.8, 2.6), [_rect(11.3, 4.9)], body)


def _slide_switch():
    """C&K OS102011MS2Q, SPDT, slider pointing up. Pad 2 is the common; 1 and 3 are the throws."""
    pads = [Pad(str(i + 1), 2.0 * i - 2.0, 0, 1.5, 2.5, "rect" if i == 0 else "round", .8) for i in range(3)]
    pads += [Pad(f"M{i + 1}", x, 0, 2.2, 3.5, "round", 1.5) for i, x in enumerate((-4.1, 4.1))]
    body = [("box", 0, 0, 0, 8.6, 4.3, 4.7, SILVER), ("box", -1.0, 0, 4.7, 2.0, 2.0, 4.0, BLACK)] + [("box", p.x, 0, -3.0, .6, .5, 3.0, SILVER) for p in pads]
    return Footprint("SW_Slide_SPDT", pads, (-5.45, -2.4, 5.45, 2.4), [_rect(8.82, 4.52)], body)


def _led_5mm():
    pads = [Pad("1", -1.27, 0, 1.8, 1.8, "rect", .9), Pad("2", 1.27, 0, 1.8, 1.8, "round", .9)]
    return Footprint("LED_5mm", pads, (-3.25, -3.25, 3.25, 3.25), [("circle", 0, 0, 2.9), ("line", [(2.5, -1.45), (2.5, 1.45)])],
                     [("cyl", 0, 0, 0, 5.8, 1.0, WHITE), ("cyl", 0, 0, 1.0, 5.0, 7.6, WHITE), *[("box", p.x, 0, -3.0, .5, .5, 3.0, SILVER) for p in pads]])


def _axial(name, pitch, length, d, pad, drill, color):
    """A diode lying down with its legs bent. The band marks pad 2, the cathode."""
    pads = [Pad("1", -pitch / 2, 0, pad, pad, "rect", drill), Pad("2", pitch / 2, 0, pad, pad, "round", drill)]
    x, y, band = pitch / 2 + pad / 2 + .25, max(d, pad) / 2 + .25, length / 2 - length * .15
    lead, up = drill * .7, d / 2
    body = [("box", 0, 0, 0, length, d, d, color), ("box", band, 0, 0, length * .1, d + .04, d + .02, SILVER if color == BLACK else BLACK)]
    for p in pads:
        side = 1 if p.x > 0 else -1
        body += [("box", (p.x + side * length / 2) / 2, 0, up - lead / 2, pitch / 2 - length / 2 + lead, lead, lead, SILVER), ("box", p.x, 0, -3.0, lead, lead, 3.0 + up, SILVER)]
    return Footprint(name, pads, (-x, -y, x, y), [_rect(length, d), ("line", [(band, -d / 2), (band, d / 2)]), ("line", [(band - .2, -d / 2), (band - .2, d / 2)])], body)


def _to92():
    """Legs spread to 2.54 mm, which hand soldering and home etching can manage. The flat side faces down the page."""
    pads = [Pad(str(i + 1), 2.54 * (i - 1), 0, 1.5, 1.5, "round" if i else "rect", .8) for i in range(3)]
    arc = [(2.48 * math.cos(math.radians(a)), 2.48 * math.sin(math.radians(a))) for a in range(-45, 226, 15)]
    body = [("cyl", 0, .45, 3.0, 4.4, 4.6, BLACK), ("box", 0, -.9, 3.0, 4.4, 1.7, 4.6, BLACK)] + [("box", p.x, 0, -3.0, .5, .45, 6.0 if p.x == 0 else 4.6, SILVER) for p in pads]
    body += [("box", side * 1.9, 0, 1.6, 1.78, .45, 1.6, SILVER) for side in (-1, 1)]
    return Footprint("TO-92_Wide", pads, (-3.55, -2.05, 3.55, 2.75), [("line", [arc[-1], *arc])], body)


def _to220():
    """Standing up, with its metal tab towards the top of the page."""
    pads = [Pad(str(i + 1), 2.54 * (i - 1), 0, 1.9, 2.0, "round" if i else "rect", 1.1) for i in range(3)]
    body = [("box", 0, .3, 4.0, 10.0, 3.1, 9.2, BLACK), ("box", 0, 2.5, 4.0, 10.0, 1.3, 15.5, SILVER)] + [("box", p.x, 0, -3.0, .8, .5, 7.1, SILVER) for p in pads]
    return Footprint("TO-220", pads, (-5.25, -1.5, 5.25, 3.4), [_rect(10.0, 4.4, 0, .95), ("line", [(-5.0, 1.85), (5.0, 1.85)])], body)


def _seven_segment():
    """A single 14.2 mm (0.56 inch) digit, upright, seen from the front. Pins 3 and 8 are both the common one, so both pads are called 3."""
    pads = [Pad("3" if n in (3, 8) else str(n), 2.54 * ((n - 3) if n < 6 else (8 - n)), -7.62 if n < 6 else 7.62, 1.5, 2.5, "rect" if n == 1 else "round", .8) for n in range(1, 11)]
    body = [("box", 0, 0, 0, 12.6, 19.0, 8.0, BLACK)] + [("box", x, y, 8.0, w, h, .05, WHITE) for x, y, w, h in
            ((0, 7.1, 5, 1.2), (3.3, 3.5, 1.2, 5.5), (3.3, -3.5, 1.2, 5.5), (0, -7.1, 5, 1.2), (-3.3, -3.5, 1.2, 5.5), (-3.3, 3.5, 1.2, 5.5), (0, 0, 5, 1.2), (5.2, -7.1, 1.2, 1.2))]
    body += [("box", p.x, p.y, -3.0, .5, .5, 3.0, SILVER) for p in pads]
    return Footprint("7SEG_0.56in", pads, (-6.55, -9.75, 6.55, 9.75), [_rect(12.6, 19.0)], body)


FIXED = {
    "TO-92_Wide": _to92, "TO-220": _to220, "7SEG_0.56in": _seven_segment,
    "DO-35_7.62": lambda: _axial("DO-35_7.62", 7.62, 4.0, 2.0, 1.6, .8, (.75, .35, .12)), "DO-41_10.16": lambda: _axial("DO-41_10.16", 10.16, 5.2, 2.7, 2.2, 1.1, BLACK),
    "DO-201_15.24": lambda: _axial("DO-201_15.24", 15.24, 9.5, 5.2, 3.2, 1.6, BLACK),
    "SW_Slide_SPDT": _slide_switch, "LED_5mm": _led_5mm,
    "R_0805": lambda: _chip("R_0805", 2.0, 1.25, 1.0, 1.4, 1.9, .5, BLACK), "C_0805": lambda: _chip("C_0805", 2.0, 1.25, 1.0, 1.4, 1.9, .9, TAN),
    "LED_0805": lambda: _chip("LED_0805", 2.0, 1.25, 1.0, 1.4, 1.9, .8, (.55, .85, .6), diode=True), "Fuse_1206": lambda: _chip("Fuse_1206", 3.2, 1.6, 1.15, 1.8, 3.0, .8, WHITE),
    "L_1210": lambda: _chip("L_1210", 3.2, 2.5, 1.2, 2.7, 3.0, 2.2, GREY), "D_SMA": lambda: _chip("D_SMA", 4.3, 2.6, 2.0, 1.8, 4.0, 2.2, BLACK, diode=True),
    "R_2512": lambda: _chip("R_2512", 6.3, 3.2, 1.4, 3.4, 6.0, .6, BLACK),
    "SOT-23": lambda: _sot("SOT-23", [("1", -.95, .95), ("2", -.95, -.95), ("3", .95, 0)], 1.3, 2.9, (.9, .8), 2.0),
    "SOT-23-5": lambda: _sot("SOT-23-5", [("1", -1.15, .95), ("2", -1.15, 0), ("3", -1.15, -.95), ("4", 1.15, -.95), ("5", 1.15, .95)], 1.6, 2.9, (1.06, .65), 2.6),
    "SOT-223": lambda: _sot("SOT-223", [("1", -3.15, 2.3), ("2", -3.15, 0), ("3", -3.15, -2.3)], 3.5, 6.5, (2.0, 1.5), 6.3, Pad("2", 3.15, 0, 2.0, 3.8)),
    "SOIC-8": lambda: _dual("SOIC-8", 8, 1.27, 5.4, (1.55, .6), 0, (3.9, 4.9, 1.4)),
    "DIP-28_7.62": lambda: _dual("DIP-28_7.62", 28, 2.54, 7.62, (1.6, 1.6), .8, (6.6, 35.0, 3.4)),
    "CP_Radial_5.0_2.0": lambda: _radial("CP_Radial_5.0_2.0", 5.0, 2.0, 11.0, (.08, .1, .2)), "Crystal_HC49": _crystal,
    "Arduino_Uno_Shield": _uno_shield,
    "SW_Tactile_6x6": lambda: Footprint("SW_Tactile_6x6", [Pad("1", -3.25, 2.25, 1.8, 1.8, "rect", 1.1), Pad("1", 3.25, 2.25, 1.8, 1.8, "round", 1.1),
                                                                   Pad("2", -3.25, -2.25, 1.8, 1.8, "round", 1.1), Pad("2", 3.25, -2.25, 1.8, 1.8, "round", 1.1)], (-4.5, -3.5, 4.5, 3.5),
                                        [_rect(6, 6)], [("box", 0, 0, 0, 6, 6, 3.5, BLACK), ("cyl", 0, 0, 3.5, 3.5, 1.5, GREY)]),
    "Pot_3362P": lambda: Footprint("Pot_3362P", [Pad("1", -2.54, 0, 1.6, 1.6, "rect", .8), Pad("2", 0, 2.54, 1.6, 1.6, "round", .8), Pad("3", 2.54, 0, 1.6, 1.6, "round", .8)],
                                   (-3.8, -3.8, 3.8, 3.8), [_rect(7, 7)], [("box", 0, 0, .3, 6.6, 7, 4.8, (.1, .3, .65)), ("cyl", 0, 0, 5.1, 3, .5, WHITE)]),
}
PATTERNS = ("PinHeader_1x04 (any count)", "TerminalBlock_5.08_2 (any count)", "DIP-14_7.62 (4 to 28 pins)", "DIP-40_15.24 (24 to 64 pins)")
_made: dict[str, Footprint] = {}
_brought: dict[str, dict] = {}


def footprint(name: str | None) -> Footprint | None:
    if not name:
        return None
    if name not in _made:
        if name in FIXED:
            _made[name] = FIXED[name]()
        elif m := re.fullmatch(r"PinHeader_1x(\d+)", name):
            _made[name] = _header(int(m.group(1)))
        elif m := re.fullmatch(r"TerminalBlock_5\.08_(\d+)", name):
            _made[name] = _terminal(int(m.group(1)))
        elif m := re.fullmatch(r"DIP-(\d+)_7\.62", name):
            n = int(m.group(1))
            if n % 2 or not 4 <= n <= 28:
                return None
            _made[name] = _dual(name, n, 2.54, 7.62, (1.6, 1.6), .8, (6.6, n / 2 * 2.54 - .3, 3.4))
        elif m := re.fullmatch(r"DIP-(\d+)_15\.24", name):
            n = int(m.group(1))
            if n % 2 or not 24 <= n <= 64:
                return None
            _made[name] = _dual(name, n, 2.54, 15.24, (1.6, 1.6), .8, (13.8, n / 2 * 2.54 - .3, 3.8))
        else:
            return None
    return _made[name]


def _touch(p, q) -> bool:
    dx, dy = abs(p[0] - q[0]), abs(p[1] - q[1])
    if all(x[4] != "rect" and x[2] == x[3] for x in (p, q)):
        return math.hypot(dx, dy) < (p[2] + q[2]) / 2 - 1e-3
    return dx < (p[2] + q[2]) / 2 - 1e-3 and dy < (p[3] + q[3]) / 2 - 1e-3


def spec_problem(spec) -> str:
    """What is wrong with a footprint a design brings along, or nothing."""
    try:
        name, pads = spec["name"], spec["pads"]
        if not isinstance(name, str) or not name.strip() or name in FIXED and name not in _brought:
            return f"a footprint can't be called {name!r}"
        for num, x, y, w, h, shape, drill, *corner in pads:
            if len(corner) > 1 or not all(0 <= v <= min(w, h) / 2 + 1e-6 for v in corner):
                return f"pad {num} has corners that can't be used"
            if not isinstance(num, str) or shape not in ("rect", "round", "hole") or not all(math.isfinite(v) for v in (x, y, w, h, drill)) or w <= 0 or h <= 0 or drill < 0:
                return f"pad {num} has a size, place or shape that can't be used"
        if not any(p[5] != "hole" for p in pads):
            return "it has no pads"
        for (a, *p), (b, *q) in itertools.combinations(pads, 2):
            if a != b and _touch(p, q):
                return f"pads {a or 'without a number'} and {b or 'without a number'} would touch"
        if len(spec["court"]) != 4 or len(spec["body"]) != 4 or not all(math.isfinite(v) for v in (*spec["court"], *spec["body"], spec["height"], *(v for line in spec["silk"] for q in line for v in q))) or spec["height"] <= 0:
            return "its outline or height can't be used"
    except (KeyError, TypeError, ValueError) as e:
        return f"it isn't a footprint: {e}"
    return ""


def bring(spec: dict) -> str:
    """Make a footprint a design brings along usable by name."""
    name = spec["name"]
    if _brought.get(name) != spec:
        x0, y0, x1, y1 = spec["body"]
        body = [("box", (x0 + x1) / 2, (y0 + y1) / 2, 0, x1 - x0, y1 - y0, spec["height"], BLACK)]
        FIXED[name] = lambda: Footprint(name, [Pad(*p) for p in spec["pads"]], tuple(spec["court"]), [("line", [tuple(q) for q in line]) for line in spec["silk"]], body, spec.get("court_shape", []))
        _made.pop(name, None)
        _brought[name] = copy.deepcopy(spec)
    return name
