"""The circuit board as a solid with its components, so the enclosure is checked against the real thing."""
from __future__ import annotations

from ..mech.part import Built, Connector, FeatureError, frame
from build123d import Align, Box, Compound, Cylinder, Part, Polygon, Pos, Rot, extrude  # noqa: E402

UP = (Align.CENTER, Align.CENTER, Align.MIN)
MASK = (.02, .16, .2)


def board_solid(data: dict) -> Built:
    from .board import Board
    from .circuit import Circuit
    b = Board(Circuit(data))
    if not b.exists:
        raise FeatureError("", "the design has no circuit board yet; make one with set_board")
    t = b.pcb.get("thickness", 1.6)
    slab = extrude(Polygon(*b.outline, align=None), t)
    drills = [(h["at"], h["d"]) for h in b.holes]
    for (x, y), d in drills:
        slab -= Pos(x, y, 0) * Cylinder(d / 2, t * 4)
    slab = Part() + slab
    looks = [(slab, MASK, "pcb")]
    bodies, places = [], {}
    for ref, fp in b.parts.items():
        p = b.placement[ref]
        under = b.side(ref) == "bottom"
        at = Pos(p["at"][0], p["at"][1], 0 if under else t) * Rot(0, 0, p.get("rot", 0)) * (Rot(0, 180, 0) if under else Rot(0, 0, 0))
        first = len(bodies)
        for s in fp.body:
            if s[0] == "box":
                _, x, y, z, w, l, h, color = s
                shape = Pos(x, y, z) * Box(w, l, h, align=UP)
            else:
                _, x, y, z, d, h, color = s
                shape = Pos(x, y, z) * Cylinder(d / 2, h, align=UP)
            shape = at * shape
            looks.append((shape, color, "metal" if color[0] > .6 and max(color) - min(color) > .02 or color == (.72, .74, .76) else "plastic"))
            bodies.append(shape)
        if boxes := [s.bounding_box() for s in bodies[first:]]:
            places[ref] = tuple(min(tuple(b.min)[i] for b in boxes) for i in range(3)), tuple(max(tuple(b.max)[i] for b in boxes) for i in range(3))
    solid = slab
    if bodies:
        solid = slab.fuse(*bodies)
        solid = solid if isinstance(solid, Part) else Part() + (Compound(children=list(solid)) if isinstance(solid, list) else solid)
    con = {}
    for i, ((x, y), d) in enumerate(drills, 1):
        con[f"hole.{i}"] = Connector(f"hole.{i}", frame((x, y, t), (0, 0, 1)), "hole", d, None, t, True)
        con[f"under.{i}"] = Connector(f"under.{i}", frame((x, y, 0), (0, 0, -1)), "hole", d, None, t, True)
    con["underside"] = Connector("underside", frame((0, 0, 0), (0, 0, -1)), "face")
    con["stack"] = Connector("stack", frame((0, 0, -2.5), (0, 0, -1)), "face")
    return Built(solid, con, looks=looks, places=places)
