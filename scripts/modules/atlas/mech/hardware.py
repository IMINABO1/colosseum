"""Bought parts with standard dimensions. Each returns a solid plus the connectors it mounts by."""
from __future__ import annotations

import math

from .part import THREADS, Built, Connector, frame
from build123d import (Align, Axis, Box, Cylinder, Part, Pos, RegularPolygon, Rot, chamfer, extrude, fillet)  # noqa: E402

UP = (Align.CENTER, Align.CENTER, Align.MIN)
DOWN = (Align.CENTER, Align.CENTER, Align.MAX)
CORNER = (Align.MIN, Align.MIN, Align.MIN)

SOCKET_HEAD = {"M2": (3.8, 2.0, 1.5), "M2.5": (4.5, 2.5, 2.0), "M3": (5.5, 3.0, 2.5), "M4": (7.0, 4.0, 3.0), "M5": (8.5, 5.0, 4.0),
               "M6": (10.0, 6.0, 5.0), "M8": (13.0, 8.0, 6.0)}
NUT = {"M2": (4.0, 1.6), "M2.5": (5.0, 2.0), "M3": (5.5, 2.4), "M4": (7.0, 3.2), "M5": (8.0, 4.7), "M6": (10.0, 5.2), "M8": (13.0, 6.8)}
WASHER = {"M2": (5.0, .3), "M2.5": (6.0, .5), "M3": (7.0, .5), "M4": (9.0, .8), "M5": (10.0, 1.0), "M6": (12.0, 1.6), "M8": (16.0, 1.6)}
STEEL, BLACK, BRASS, ZINC = (.62, .65, .68), (.05, .055, .06), (.78, .6, .27), (.72, .74, .76)


def major(size: str) -> float:
    if size not in THREADS:
        raise ValueError(f"unknown thread {size!r}; use {', '.join(THREADS)}")
    return float(size[1:])


def screw(size="M3", length=8.0) -> Built:
    """ISO 4762 socket head cap screw. `seat` is the underside of the head; `tip` the end of the thread."""
    d, (dk, k, s) = major(size), SOCKET_HEAD[size]
    length = float(length)
    head = chamfer(Cylinder(dk / 2, k, align=UP).edges().group_by(Axis.Z)[-1], d * .06)
    head = Part() + head - Pos(0, 0, k * .45) * extrude(RegularPolygon(s / math.sqrt(3), 6), k)
    shank = Cylinder(d / 2, length, align=DOWN)
    shank = Part() + chamfer(shank.edges().group_by(Axis.Z)[0], min(d * .12, length * .2))
    solid = head + shank
    con = {"seat": Connector("seat", frame((0, 0, 0), (0, 0, -1)), "shaft", d, size, length),
           "tip": Connector("tip", frame((0, 0, -length), (0, 0, -1)), "face", d)}
    return Built(solid, con)


def nut(size="M3") -> Built:
    """ISO 4032 hex nut. `bottom` and `top` are its bearing faces."""
    s, m = NUT[size]
    solid = Part() + extrude(RegularPolygon(s / math.sqrt(3), 6), m) - Cylinder(THREADS[size][0] / 2, m * 3)
    return Built(solid, {"bottom": Connector("bottom", frame((0, 0, 0), (0, 0, -1)), "hole", THREADS[size][0], size, m, True),
                         "top": Connector("top", frame((0, 0, m), (0, 0, 1)), "hole", THREADS[size][0], size, m, True)})


def washer(size="M3") -> Built:
    """ISO 7089 plain washer."""
    D, h = WASHER[size]
    d = major(size) + (.2 if major(size) < 5 else .3)
    solid = Part() + Cylinder(D / 2, h, align=UP) - Cylinder(d / 2, h * 3)
    return Built(solid, {"bottom": Connector("bottom", frame((0, 0, 0), (0, 0, -1)), "hole", d, None, h, True),
                         "top": Connector("top", frame((0, 0, h), (0, 0, 1)), "hole", d, None, h, True)})


def standoff(size="M3", length=10.0) -> Built:
    """Hex female-female standoff, tapped right through."""
    s, L = NUT[size][0], float(length)
    solid = Part() + extrude(RegularPolygon(s / math.sqrt(3), 6), L) - Cylinder(THREADS[size][0] / 2, L * 3)
    return Built(solid, {"bottom": Connector("bottom", frame((0, 0, 0), (0, 0, -1)), "hole", THREADS[size][0], size, L / 2),
                         "top": Connector("top", frame((0, 0, L), (0, 0, 1)), "hole", THREADS[size][0], size, L / 2)})


def cable_gland(size="PG7") -> Built:
    """Nylon cable gland. `seat` presses on the outside of the panel; `nut_seat` is where the locknut bears."""
    D, across, thread_len, body = {"PG7": (12.5, 15.0, 8.0, 14.0), "PG9": (15.2, 19.0, 8.0, 17.0)}[size]
    hexa = extrude(RegularPolygon(across / math.sqrt(3), 6), 5)
    dome = fillet((Pos(0, 0, 5) * Cylinder(across * .46, body, align=UP)).edges().group_by(Axis.Z)[-1], 3)
    solid = Part() + hexa + dome + Cylinder(D / 2, thread_len, align=DOWN)
    solid -= Cylinder(D * .27, 80)
    return Built(solid, {"seat": Connector("seat", frame((0, 0, 0), (0, 0, -1)), "shaft", D, None, thread_len),
                         "cable": Connector("cable", frame((0, 0, 5 + body), (0, 0, 1)), "hole", D * .54)})


def gland_nut(size="PG7") -> Built:
    """Locknut for a cable gland."""
    D, s = {"PG7": (12.5, 17.0), "PG9": (15.2, 21.0)}[size]
    solid = Part() + extrude(RegularPolygon(s / math.sqrt(3), 6), 4) - Cylinder(D / 2, 20)
    return Built(solid, {"bottom": Connector("bottom", frame((0, 0, 0), (0, 0, -1)), "hole", D, None, 4, True)})


UNO_OUTLINE = [(0, 0), (66.04, 0), (66.04, 1.4), (68.58, 3.94), (68.58, 36.7), (66.04, 39.24), (66.04, 51.8), (64.5, 53.34), (0, 53.34)]
UNO_HOLES = [(13.97, 2.54), (15.24, 50.8), (66.04, 7.62), (66.04, 35.56)]


def arduino_uno() -> Built:
    """Arduino Uno Rev3 with its connectors. Origin at the board corner by the power jack, underside at z = 0."""
    from build123d import Polygon
    t = 1.6
    pcb = extrude(Polygon(*UNO_OUTLINE, align=None), t)
    for x, y in UNO_HOLES:
        pcb -= Pos(x, y, 0) * Cylinder(1.6, 10)
    pcb = Part() + pcb
    looks, solid = [], pcb

    def put(shape, color, finish="plastic"):
        nonlocal solid
        looks.append((shape, color, finish))
        solid = solid + shape

    usb = Pos(-6.2, 32.0, t) * Box(16.2, 12.0, 10.9, align=CORNER) - Pos(-7, 33.4, t + 1.4) * Box(9, 9.2, 8, align=CORNER)
    put(Part() + usb, ZINC, "metal")
    jack = Pos(-1.8, 3.3, t) * Box(14.0, 9.0, 10.9, align=CORNER) - Pos(-1.8, 7.8, t + 6.2) * Rot(0, 90, 0) * Cylinder(3.1, 18)
    put(Part() + jack, BLACK)
    for x0, y, n in ((18.8, 50.8, 10), (44.7, 50.8, 8), (27.94, 2.54, 8), (50.8, 2.54, 6)):
        if y > 50 and n == 10:
            x0 = 18.796
        strip = Pos(x0 - 1.27, y - 1.27, t) * Box(2.54 * n, 2.54, 8.5, align=CORNER)
        for i in range(n):
            strip -= Pos(x0 + 2.54 * i, y, t + 8.5) * Box(1.0, 1.0, 6, align=(Align.CENTER, Align.CENTER, Align.MAX))
        put(Part() + strip, BLACK)
    chip = Pos(33.5, 11.7, t) * Box(35.5, 7.2, 3.4, align=CORNER)
    put(Part() + chip, (.035, .035, .04))
    put(Part() + Pos(18.5, 27.5, t) * Box(5, 5, .9, align=CORNER), (.035, .035, .04))
    put(Part() + Pos(5.0, 45.6, t) * Box(6.2, 6.2, 3.5, align=CORNER), ZINC, "metal")
    put(Part() + Pos(8.1, 48.7, t + 3.5) * Cylinder(1.7, 1.4, align=UP), (.75, .12, .1))
    for y in (16.5, 24.0):
        put(Part() + Pos(16.6, y, t) * Cylinder(3.1, 5.4, align=UP), ZINC, "metal")
    con = {}
    for i, (x, y) in enumerate(UNO_HOLES, 1):
        con[f"hole.{i}"] = Connector(f"hole.{i}", frame((x, y, t), (0, 0, 1)), "hole", 3.2, None, t, True)
        con[f"under.{i}"] = Connector(f"under.{i}", frame((x, y, 0), (0, 0, -1)), "hole", 3.2, None, t, True)
    con["usb"] = Connector("usb", frame((-6.2, 38.0, t + 5.4), (-1, 0, 0)), "face")
    con["power"] = Connector("power", frame((-1.8, 7.8, t + 6.2), (-1, 0, 0)), "face")
    con["shield"] = Connector("shield", frame((0, 0, t + 8.5), (0, 0, 1)), "face")
    looks.insert(0, (pcb, (.0, .27, .33), "pcb"))
    return Built(solid, con, looks=looks)


LIBRARY = {
    "screw": (screw, "ISO 4762 socket head cap screw: size M2–M8, length", "steel A2"),
    "nut": (nut, "ISO 4032 hex nut: size", "steel A2"),
    "washer": (washer, "ISO 7089 washer: size", "steel A2"),
    "standoff": (standoff, "hex threaded standoff: size, length", "brass"),
    "cable_gland": (cable_gland, "cable gland: size PG7 or PG9", "nylon"),
    "gland_nut": (gland_nut, "locknut for a cable gland: size", "nylon"),
    "arduino_uno": (arduino_uno, "Arduino Uno Rev3 board", "FR4"),
}
LOOK = {"screw": (BLACK, "metal"), "nut": (ZINC, "metal"), "washer": (ZINC, "metal"), "standoff": (BRASS, "metal"),
        "cable_gland": ((.09, .1, .11), "plastic"), "gland_nut": ((.09, .1, .11), "plastic"), "arduino_uno": ((.0, .27, .33), "pcb")}
