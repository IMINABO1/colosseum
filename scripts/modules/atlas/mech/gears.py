"""Involute gears as they are really cut: true involute flanks, and the root a standard rack cutter (ISO 53, profile A) leaves."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..doc import CommandError, Design, check_id, command, get, real

KINDS = ("spur", "internal", "rack")
FIELDS = "kind spur|internal|rack, module, teeth, width, bore, angle (pressure angle, 20), helix (degrees, + is right-handed), backlash (mm of play in a pair, half of it taken from each gear), shift (profile shift, in modules), short (mm taken off the tips), turn (degrees), at, axis X|Y|Z, op"
ADD, DED, ROOT = 1.0, 1.25, .38        # tooth above and below the pitch circle, and the cutter's tip radius, in modules


def inv(a: float) -> float:
    return math.tan(a) - a


@dataclass(frozen=True)
class Gear:
    """Sizes of one gear, seen square to its axis. Lengths in mm, angles in radians."""
    module: float
    teeth: int
    angle: float = 20.0
    helix: float = 0.0
    shift: float = 0.0
    backlash: float = 0.0
    internal: bool = False
    short: float = 0.0          # taken off the tips

    def __post_init__(self):
        if self.module <= 0:
            raise ValueError("module must be above 0")
        if not 5 <= self.angle <= 35:
            raise ValueError(f"the pressure angle must be from 5 to 35 degrees, usually 20; got {self.angle:g}")
        if abs(self.helix) > 60:
            raise ValueError(f"helix must be from -60 to 60 degrees; got {self.helix:g}")
        if self.backlash < 0:
            raise ValueError("backlash can't be below 0")
        if not 0 <= self.short < self.module:
            raise ValueError(f"short must be from 0 to the module, {self.module:g}; got {self.short:g}")

    @property
    def lean(self) -> float:
        return math.cos(math.radians(self.helix))

    @property
    def pressure(self) -> float:
        return math.atan(math.tan(math.radians(self.angle)) / self.lean)

    @property
    def pitch(self) -> float:
        return self.module * self.teeth / self.lean / 2

    @property
    def base(self) -> float:
        return self.pitch * math.cos(self.pressure)

    @property
    def tip(self) -> float:
        """Radius of the teeth's ends. In an internal gear they point inwards, and can't pass the base circle, where the involute stops."""
        if self.internal:
            return max(self.pitch - self.module * (ADD - self.shift), self.base * 1.0005) + self.short
        return self.pitch + self.module * (ADD + self.shift) - self.short

    @property
    def root(self) -> float:
        return self.pitch + self.module * (DED + self.shift) if self.internal else self.pitch - self.module * (DED - self.shift)

    @property
    def thick(self) -> float:
        """What the flanks enclose on the pitch circle: the tooth, or in an internal gear the space between two."""
        grow = 1 if self.internal else -1
        return self.module * (math.pi / 2 + 2 * self.shift * math.tan(math.radians(self.angle))) / self.lean + grow * self.backlash / 2

    def half(self, radius: float) -> float:
        """Half the angle the flanks enclose at a radius."""
        return self.thick / (2 * self.pitch) + inv(self.pressure) - inv(math.acos(min(self.base / radius, 1)))

    @property
    def undercut(self) -> bool:
        return not self.internal and self.pitch * math.sin(self.pressure) ** 2 < self._reach()

    def _cutter(self) -> tuple[float, float, float]:
        """The round corner of the cutter's tooth: where its centre is from the middle of the tooth and the pitch line, and its radius."""
        t, c = math.tan(self.pressure), math.cos(self.pressure)
        deep, wide = self.module * (DED - self.shift), math.pi * self.pitch / self.teeth - self.thick / 2
        most = (wide - deep * t) / (1 / c - t)
        if most <= 0:
            raise ValueError("the spaces between the teeth close up at this pressure angle and shift; use a smaller angle or less shift")
        r = min(ROOT * self.module, most * .999)
        return wide - (deep - r) * t - r / c, r - deep, r

    def _reach(self) -> float:
        _, y, r = self._cutter()
        return -y + r * math.sin(self.pressure)

    def _corner(self, s: float) -> tuple[float, float]:
        """What the cutter's corner has cut when the cutter has rolled by s: the radius, and the angle from the middle of the space."""
        x, y, r = self._cutter()
        far = math.hypot(x + s, y)
        px, py = (x + s) * (1 + r / far), y * (1 + r / far) + self.pitch
        return math.hypot(px, py), math.atan2(px, py) - s / self.pitch

    def start(self) -> tuple[float, float]:
        """Where the involute begins: its radius, and how far the cutter had rolled there."""
        x, y, _ = self._cutter()
        end = -y / math.tan(self.pressure) - x
        if not self.undercut:
            return self._corner(end)[0], end
        from scipy.optimize import brentq
        step = math.pi / self.teeth

        def off(s):
            radius, a = self._corner(s)
            return a - (step - self.half(max(radius, self.base)))
        s = [-x + (end + x) * i / 400 for i in range(401)]
        for a, b in zip(s, s[1:]):
            if self._corner(b)[0] > self.base and off(b) <= 0:
                cut = brentq(off, a, b, xtol=1e-12) if off(a) > 0 else b
                return self._corner(cut)[0], cut
        raise ValueError(f"{self.teeth} teeth are too few: the cutter takes the whole flank away. Use more teeth or a shift of about {max(.1, 1 - self.teeth * math.sin(self.pressure) ** 2 / 2):.1f}")


def outline(g: Gear) -> list:
    """The edges round all teeth. The first tooth, or in an internal gear the first space, points along X."""
    from build123d import Axis, Edge, Vector
    at = lambda r, a: Vector(r * math.cos(a), r * math.sin(a))
    arc = lambda r, a0, a1: Edge.make_three_point_arc(at(r, a0), at(r, (a0 + a1) / 2), at(r, a1))
    step = math.pi / g.teeth
    top, low = (g.root, g.tip) if g.internal else (g.tip, g.root)
    if low <= 0:
        raise ValueError(f"{g.teeth} teeth are too few for this shape")
    if g.half(top) <= 0:
        raise ValueError("the teeth come to a point before their full height; use less shift, a smaller pressure angle or more teeth")
    foot, rolled = (low, None) if g.internal else g.start()
    if foot >= top:
        raise ValueError(f"{g.teeth} teeth are too few: nothing of the flank is left")
    roll = lambda r: math.sqrt(max((r / g.base) ** 2 - 1, 0))
    t0, t1 = roll(foot), roll(top)
    rolls = [t0 + (t1 - t0) * i / 23 for i in range(24)]
    radii = [g.base * math.hypot(1, t) for t in rolls]
    radii[0], radii[-1] = max(foot, g.base), top
    flank = [at(r, -g.half(r)) for r in radii]
    side = [Edge.make_spline(flank, parameters=rolls)]      # as even in roll as the curve itself is, so it stays within a few nm of it
    edge = g.half(foot)
    if not g.internal:
        x = g._cutter()[0]
        root = [g._corner(-x + (rolled + x) * i / 15) for i in range(16)]
        root[-1] = (root[-1][0], step - edge)
        side.insert(0, Edge.make_spline([at(r, a - step) for r, a in root]))
        edge = step - root[0][1]
    side.append(arc(top, -g.half(top), 0))
    half = [*side, *(e.mirror(_xz()) for e in side)]
    if step - edge > 1e-9:
        half.append(arc(low, edge, 2 * step - edge))
    return [e.rotate(Axis.Z, math.degrees(2 * step * k)) if k else e for k in range(g.teeth) for e in half]


def _xz():
    from build123d import Plane
    return Plane.XZ


def solid(g: Gear, width: float, bore: float = 0.0, outer: float = 0.0):
    """The gear standing on XY. outer: the outside diameter of an internal gear."""
    from build123d import Align, Cylinder, Face, Part, Plane, Solid, Vector, Wire
    if width <= 0:
        raise ValueError("a gear needs a width above 0")
    teeth = Wire.combine(outline(g), 1e-5)
    if len(teeth) != 1 or not teeth[0].is_closed:
        raise ValueError("the teeth don't close; check the module and the number of teeth")
    teeth = teeth[0]
    if g.internal:
        outer = outer or 2 * (g.root + 2 * g.module)
        if outer / 2 <= g.root + .05 * g.module:
            raise ValueError(f"outer must be above Ø{2 * g.root:.2f}, where the teeth end; got {outer:g}")
    elif bore / 2 >= g.root:
        raise ValueError(f"the bore must be below Ø{2 * g.root:.2f}, where the teeth begin; got {bore:g}")
    if not g.helix:
        circle = lambda d: Wire.make_circle(d / 2)
        face = Face(circle(outer), [teeth]) if g.internal else Face(teeth, [circle(bore)] if bore else [])
        return Part() + Solid.extrude(face, Vector(0, 0, width))
    turn = math.degrees(width * math.tan(math.radians(abs(g.helix))) / g.pitch)
    body = Part() + Solid.extrude_linear_with_rotation(Face(teeth), (0, 0, 0), (0, 0, width), turn)
    if g.helix < 0:
        body = body.mirror(Plane.XZ)
    round_ = lambda d, h: Cylinder(d / 2, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    if g.internal:
        return Part() + round_(outer, width) - body
    return Part() + body - round_(bore, width) if bore else Part() + body


def rack(g: Gear, width: float, height: float = 0.0):
    """A straight rack standing on XY, its teeth pointing along Y and its pitch line on X. height: the bar under the teeth."""
    from build123d import Edge, Face, Part, Plane, Solid, Vector, Wire
    if width <= 0:
        raise ValueError("a rack needs a width above 0")
    m, a, pitch = g.module, g.pressure, math.pi * g.module / g.lean
    t, half = math.tan(a), g.thick / 2
    top, low, height = m * ADD, -m * DED, height or 2.5 * m
    r = min(ROOT * m, .999 * (pitch / 2 - half + low * t) / (1 / math.cos(a) - t))
    if r <= 0 or half - top * t <= 0:
        raise ValueError("the teeth don't fit at this pressure angle; use a smaller one")
    wide = half - (low + r) * t + r / math.cos(a)       # from a tooth's middle to the centre of the round corner at its foot
    y = low + r - r * math.sin(a)
    lead, pts, edges = math.tan(math.radians(g.helix)) * width, [], []
    start = -(g.teeth - 1) / 2 * pitch
    for k in range(g.teeth):
        c = start + k * pitch
        left = [(c - pitch / 2, low), (c - wide, low), (c - half + y * t, y), (c - half + top * t, top)]
        right = [(2 * c - x, y) for x, y in left[::-1]]
        mid = lambda s: (c + s * (wide - r * math.sin(math.pi / 4 - a / 2)), low + r - r * math.cos(math.pi / 4 - a / 2))
        P = [Vector(*p) for p in (*left, *right)]
        edges += [Edge.make_three_point_arc(P[1], Vector(*mid(-1)), P[2]), Edge.make_line(P[2], P[3]), Edge.make_line(P[3], P[4]), Edge.make_line(P[4], P[5]),
                  Edge.make_three_point_arc(P[5], Vector(*mid(1)), P[6])]
        pts.append((P[0], P[1], P[6], P[7]))
    flats = [(pts[0][0], pts[0][1]), *((a[2], b[1]) for a, b in zip(pts, pts[1:])), (pts[-1][2], pts[-1][3])]
    edges += [Edge.make_line(p, q) for p, q in flats if (q - p).length > 1e-6]
    p, q = Vector(start - pitch / 2, low), Vector(start + (g.teeth - .5) * pitch, low)
    under = Vector(0, -height, 0)
    edges += [Edge.make_line(p, p + under), Edge.make_line(p + under, q + under), Edge.make_line(q + under, q)]
    face = Face(Wire.combine(edges, 1e-5)[0])
    if face.normal_at().Z < 0:
        face = -face
    bar = Part() + Solid.extrude(face, Vector(-lead, 0, width))
    return bar


def from_feature(f: dict, n) -> tuple:
    """The solid of a gear feature, before it is put in place, with its sizes. n reads a number from the feature."""
    kind = f.get("kind", "spur")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    teeth, least = n("teeth"), 1 if kind == "rack" else 5
    if teeth != int(teeth) or not least <= teeth <= 1000:
        raise ValueError(f"teeth must be a whole number from {least} to 1000, not {teeth:g}")
    g = Gear(n("module"), int(teeth), n("angle", 20), n("helix", 0), n("shift", 0), n("backlash", 0), kind == "internal", n("short", 0))
    if n("bore", 0) < 0:
        raise ValueError("bore can't be below 0")
    if kind == "rack":
        return rack(g, n("width"), n("height", 0)), g
    return solid(g, n("width"), n("bore", 0), n("outer", 0)), g


def pair(module: float, teeth_a: int, teeth_b: int, angle: float = 20.0, helix: float = 0.0, shift_a: float = 0.0, shift_b: float = 0.0, internal: bool = False) -> dict:
    """How two gears that run together must be placed: centre distance in mm, ratio, how far to turn the second, how much to take off the tips of a ring, and what is wrong with the pair.
    The second is at +X of the first, or for internal=True it is the ring round the first, whose centre is then at +X of the ring's."""
    a, b = Gear(module, int(teeth_a), angle, helix, shift_a), Gear(module, int(teeth_b), angle, -helix, shift_b, internal=internal)
    if min(teeth_a, teeth_b) < 5:
        raise ValueError("a gear needs at least 5 teeth")
    if internal and teeth_b <= teeth_a:
        raise ValueError("the internal gear must have more teeth than the one inside it")
    sign = -1 if internal else 1
    want = inv(a.pressure) + 2 * (shift_b + sign * shift_a) / (teeth_b + sign * teeth_a) * math.tan(math.radians(angle))
    if want <= 0:
        raise ValueError("these shifts leave no way for the gears to mesh")
    w = a.pressure
    for _ in range(60):
        w -= (inv(w) - want) / math.tan(w) ** 2
    centre = abs(b.pitch - a.pitch if internal else a.pitch + b.pitch) * math.cos(a.pressure) / math.cos(w)
    along, reach = lambda g, r: math.sqrt(max(r ** 2 - g.base ** 2, 0)), centre * math.sin(w)
    low = along(a, a.start()[0])        # the line of contact, measured from where it touches the first gear's base circle
    if internal:
        need = math.hypot(b.base, reach + low) + .01 * module
        if b.tip < need:                # or the ring's tips would dig into the feet of the teeth inside it
            b = replace(b, short=need - b.tip)
        low, high = along(b, b.tip) - reach, along(a, a.tip)
    else:
        low, high = max(low, reach - along(b, b.tip)), min(along(a, a.tip), reach - along(b, b.start()[0]))
    contact = (high - low) / (math.pi * module / a.lean * math.cos(a.pressure))
    clear = (b.root - centre - a.tip, b.tip - centre - a.root) if internal else (centre - a.tip - b.root, centre - b.tip - a.root)
    notes = [f"{g.teeth} teeth are undercut, which weakens them; {_least(angle)} or more avoid it, or a shift of {1 - g.teeth * math.sin(g.pressure) ** 2 / 2:.2f}" for g in (a, b) if g.undercut and g.teeth < _least(angle)]
    if contact < 1.2:
        notes.append(f"only {contact:.2f} pairs of teeth touch on average; below 1.2 it runs rough")
    if min(clear) < .1 * module:
        notes.append(f"the tips have only {min(clear):.2f} mm to the roots of the other gear; use less shift")
    if internal and teeth_b - teeth_a < 10:
        notes.append(f"the ring has only {teeth_b - teeth_a} teeth more, so the tips of the two may hit; 10 or more is safe")
    return {"centre_distance": centre, "ratio": teeth_b / teeth_a, "turn": 0.0 if internal or teeth_b % 2 else 180 / teeth_b, "contact_ratio": contact, "clearance": min(clear), "short": b.short, "notes": notes}


def _least(angle: float) -> int:
    return math.ceil(2 / math.sin(math.radians(angle)) ** 2 - .15)


@command
def add_gears(d: Design, a: str, b: str, module: float, teeth: list, width: float, bores: list | None = None, angle: float = 20, helix: float = 0, backlash: float = 0.1,
              shifts: list | None = None, internal: bool = False, material: str = "nylon", process: str = "3D print"):
    """Make two parts that run together as gears, e.g. a="pinion", b="wheel", module=1, teeth=[16, 48], width=6, bores=[5, 8]. Says how far apart their axes go, the ratio, and how far
    to turn the second so the teeth mesh (its turn is already set). Each part is a gear feature called teeth, with connectors teeth.top and teeth.bottom on its axis.
    helix in degrees gives a helical pair of opposite hands. internal: b is a ring round a. backlash is the play between the teeth in mm; a 3D print needs 0.1 to 0.3."""
    from .commands import _material, _try_part
    if not isinstance(teeth, (list, tuple)) or len(teeth) != 2 or any(isinstance(t, bool) or t != int(t) for t in teeth):
        raise CommandError("teeth must be two whole numbers, such as [16, 48]")
    m, w, play = real(module, "module", over=0), real(width, "width", over=0), real(backlash, "backlash", least=0)
    bores, shifts = list(bores or [0, 0]), list(shifts or [0, 0])
    if len(bores) != 2 or len(shifts) != 2:
        raise CommandError("bores and shifts take two numbers, one for each gear")
    got = pair(m, *map(int, teeth), real(angle, "angle"), real(helix, "helix"), *(real(s, "shift") for s in shifts), internal)
    if a == b:
        raise CommandError("the two gears need different names")
    for name, z, bore, x, hand, ring in ((a, teeth[0], bores[0], shifts[0], 1, False), (b, teeth[1], bores[1], shifts[1], 1 if internal else -1, internal)):
        if check_id(name) in d.data["parts"]:
            raise CommandError(f"part {name!r} already exists")
        f = {"id": "teeth", "type": "gear", "kind": "internal" if ring else "spur", "module": m, "teeth": int(z), "width": w}
        more = {"outer" if ring else "bore": real(bore or 0, "bore", least=0), "angle": angle if angle != 20 else 0, "helix": hand * helix, "shift": x, "backlash": play, "turn": round(got["turn"], 9) if name == b else 0, "short": round(got["short"], 6) if ring else 0}
        d.data["parts"][name] = {"title": f"Gear, {int(z)} teeth", "material": _material(material), "process": process, "features": [{**f, **{k: v for k, v in more.items() if v}}]}
        _try_part(d, name)
    where = f"put the axis of {a} {got['centre_distance']:.4g} mm from the axis of {b}" if internal else f"put the axes {got['centre_distance']:.4g} mm apart along X"
    return "; ".join([f"{where}, {b} at +X" if not internal else f"{where}, at +X", f"{b} turns {1 / got['ratio']:.4g} times for each turn of {a}{'' if internal else ', the other way'}", f"contact ratio {got['contact_ratio']:.2f}", *got["notes"], "once each is on a revolute joint, gear_joints makes them turn each other"])
