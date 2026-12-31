"""What a drawing asks for beyond sizes: the faces and holes to measure from, how true shapes and places must be, and where to cut the part open."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..doc import CommandError, Design, check_id, command, get, real
from ..expr import ExprError, number
from ..rules import WARNING, found, rule

LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"        # without I, O and Q, which are read as numbers
SQUARE = 1e-3


@dataclass(frozen=True)
class Kind:
    title: str
    measured_from: str      # datums: "never", "may" or "must"
    on: tuple               # face (flat), surface (any other), round (a hole or pin)
    zone: bool = False      # round, for the axis of a hole or pin


KINDS = {
    "straightness": Kind("Straightness", "never", ("round",), True), "flatness": Kind("Flatness", "never", ("face",)), "roundness": Kind("Roundness", "never", ("round",)),
    "cylindricity": Kind("Cylindricity", "never", ("round",)), "line_profile": Kind("Profile of a line", "may", ("face", "surface")), "profile": Kind("Profile of a surface", "may", ("face", "surface")),
    "angularity": Kind("Angularity", "must", ("face", "round"), True), "perpendicularity": Kind("Perpendicularity", "must", ("face", "round"), True), "parallelism": Kind("Parallelism", "must", ("face", "round"), True),
    "position": Kind("Position", "may", ("round",), True), "runout": Kind("Runout", "must", ("face", "round")), "total_runout": Kind("Total runout", "must", ("face", "round"))}
ON = {"face": "a flat face", "surface": "a curved face", "round": "a hole or pin"}
AT_SIZE = {"most": "M", "least": "L"}


@dataclass
class Target:
    """What something on a drawing points at: one face, or round holes or pins that are made alike."""
    face: object = None
    rounds: tuple = ()

    @property
    def kind(self) -> str:
        return "round" if self.rounds else "face" if self.face.is_planar else "surface"

    @property
    def way(self) -> np.ndarray:
        """The way a face looks, or along the axis."""
        return np.array(tuple(self.rounds[0].out if self.rounds else self.face.normal_at()))

    @property
    def spot(self) -> np.ndarray:
        return np.array(tuple(self.rounds[0].at if self.rounds else self.face.center()))


def asked(spec: dict) -> dict:
    return spec.get("drawing", {})


def resolve(built, spec: dict, params: dict, of) -> Target:
    """The face or holes that something is said of. A ValueError says why there are none."""
    from .part import pick_face
    from .step_in import rounds
    every = [r for some in rounds(built.solid) for r in some]
    if isinstance(of, dict) or str(of)[:1] in ("<", ">"):
        face = pick_face(built.solid, of)
        if face.geom_type.name != "CYLINDER":
            return Target(face)
        wall = next((r for r in every if _wall(face, r)), None)
        return Target(rounds=(wall,)) if wall else Target(face)
    lines = _axes(built, spec, params, of)
    out = {id(r): r for p, z, d in lines for r in every if _along(p, z, d, r)}
    if not out:
        raise ValueError(f"{of} isn't round all the way, so it has no axis")
    return Target(rounds=tuple(out.values()))


def _wall(face, r) -> bool:
    """Whether a round face is the wall of this hole or pin."""
    off, out = np.array(tuple(r.at)) - tuple(face.position_at(.5, .5)), np.array(tuple(r.out))
    return abs(np.linalg.norm(np.cross(off, out)) - r.d / 2) < .01 and -.01 <= off @ out <= r.depth + .01


def _along(p, z, d, r) -> bool:
    off = np.array(tuple(r.at)) - p
    return abs(abs(z @ tuple(r.out)) - 1) < 1e-4 and np.linalg.norm(np.cross(off, z)) < .02 and (d is None or abs(d - r.d) < .3) and abs(off @ z) < r.depth + .1


def _axes(built, spec, params, of) -> list[tuple]:
    """Where the holes or pins of a step are, with the copies that patterns and mirrors make of them."""
    from build123d import Vertex

    from .model import _mat
    from .part import _copies
    name, _, one = str(of).partition(".")
    cons = [c for k, c in built.connectors.items() if (k == of if one else k == name or k.startswith(name + ".") and not k.endswith(".back")) and c.kind in ("hole", "shaft")]
    if not cons:
        have = sorted({k.partition(".")[0] for k, c in built.connectors.items() if c.kind in ("hole", "shaft")})
        raise ValueError(f"there is no hole or pin {of!r}" + (f"; there {'are' if len(have) > 1 else 'is'} {', '.join(have)}" if have else "") + ". Write a face as >Z, or give a point near it")
    lines = [(m[:, 3], m[:, 2], c.d) for c in cons for m in [_mat(c.loc)]]
    moved = lambda move, p: np.array(tuple(move(Vertex(*map(float, p))).center()))
    for f in () if one else spec.get("features", []):
        if f["type"] in ("pattern", "mirror") and not f.get("off") and name in (f["of"] if isinstance(f["of"], list) else [f["of"]]):
            lines += [(a, moved(move, p + z) - a, d) for move in _copies(f["type"], f, params) for p, z, d in lines[:len(cons)] for a in [moved(move, p)]]
    return lines


def letters(spec: dict) -> set[str]:
    return {*asked(spec).get("datums", {}), *(asked(spec).get("sections") or {})}


def free_letter(spec: dict) -> str:
    return next((x for x in LETTERS if x not in letters(spec)), "")


def fixed(target: Target, datums: list[Target]) -> int:
    """In how many directions across a hole its place is measured from something."""
    z, held = target.way, []
    for t in datums:
        if t.rounds and np.linalg.norm(np.cross(t.way, z)) < SQUARE:
            return 2
        way = np.cross(t.way, z) if t.rounds else t.way
        if abs(way @ z) < SQUARE and np.linalg.norm(way) > SQUARE:
            held.append(way)
    return int(np.linalg.matrix_rank(np.array(held), tol=.01)) if held else 0


def wrong(kind: str, target: Target, datums: list[Target]) -> str:
    """Why this can't be asked, or nothing."""
    k = KINDS[kind]
    if target.kind not in k.on:
        return f"{k.title.lower()} is asked of {' or '.join(ON[x] for x in k.on)}, not of {ON[target.kind]}" + ("; for a surface ask flatness" if kind == "straightness" else "")
    if kind == "position" and len(target.rounds) == 1 and fixed(target, datums) < 2:
        return "its datums don't say where it is in both directions; name the faces, or the hole, that its place is measured from with set_datum"
    if not datums:
        return ""
    first, way = datums[0], abs(float(target.way @ datums[0].way))
    if any(r is s for t in datums for r in t.rounds for s in target.rounds) and len(target.rounds) == 1 or any(t.face is not None and target.face is not None and t.face.is_same(target.face) for t in datums):
        return "it would be measured from itself"
    if kind in ("perpendicularity", "parallelism", "angularity"):
        across = (target.kind == "round") != (first.kind == "round")        # an axis is square to a face when both point the same way
        square, level = (way > 1 - 1e-6, way < 1e-6) if across else (way < 1e-6, way > 1 - 1e-6)
        if (is_ := "perpendicularity" if square else "parallelism" if level else "angularity") != kind:
            return f"as drawn it is {'square to' if square else 'parallel to' if level else 'at an angle to'} the first datum, so ask {is_} instead"
    if kind in ("runout", "total_runout"):
        if first.kind != "round":
            return "its first datum must be a hole or pin, the axis it turns about"
        off = np.linalg.norm(np.cross(target.spot - first.spot, first.way))
        if way < 1 - 1e-6 or target.kind == "round" and off > .01:
            return "it must be round about its datum's axis, or a face square to it"
    return ""


def built_of(d: Design, part: str):
    from .model import part_built
    from .part import FeatureError
    spec = get(d.data["parts"], part, "part")
    if "library" in spec:
        raise CommandError(f"{part} is a bought part, so it gets no drawing")
    try:
        return spec, part_built(d.data, d.params, part)
    except FeatureError as e:
        raise CommandError(f"part {part}: {e}") from None


def _found(spec, built, params, of, what) -> Target:
    try:
        return resolve(built, spec, params, of)
    except (ValueError, KeyError, TypeError, IndexError) as e:
        raise CommandError(f"{what}: {e}") from None


def _keep(spec: dict, table: str, id: str, value):
    """Put one row in, or take it away, and leave no empty tables behind. An empty table of sections means that none are wanted."""
    drawing = spec.setdefault("drawing", {})
    rows = drawing.setdefault(table, {})
    rows.pop(id, None) if value is None else rows.update({id: value})
    if not rows and table != "sections":
        del drawing[table]
    if not drawing:
        del spec["drawing"]


def _letter(spec, id, own: str) -> str:
    if len(str(id)) != 1 or str(id) not in LETTERS:
        raise CommandError(f"use one capital letter other than I, O and Q, not {id!r}")
    for table, what in (("datums", "datum"), ("sections", "section")):
        if table != own and id in (asked(spec).get(table) or {}):
            raise CommandError(f"{id} is already a {what} of this part; use {free_letter(spec)}")
    return id


@command
def set_datum(d: Design, part: str, id: str, of: str | dict | None):
    """Name a face or hole of a part that its drawing measures from: a datum, A, B, C and so on. add_geometric_tolerance refers to it.
    of: a face ">Z" or {"dir": ">Z", "near": [x, y, z]}, or the holes or pins of a step "holes", or one of them "holes.1". null takes the datum away."""
    spec, built = built_of(d, part)
    if of is None:
        get(asked(spec).get("datums", {}), id, "datum")
        if users := [k for k, c in asked(spec).get("tolerances", {}).items() if id in c.get("datums", ())]:
            raise CommandError(f"{', '.join(users)} {'are' if len(users) > 1 else 'is'} measured from {id}; change that first")
        return _keep(spec, "datums", id, None)
    _letter(spec, id, "datums")
    t = _found(spec, built, d.params, of, f"datum {id}")
    if t.kind == "surface":
        raise CommandError(f"datum {id} must be a flat face, a hole or a pin")
    if len(t.rounds) > 1 and (len({r.d for r in t.rounds}) > 1 or any(np.linalg.norm(np.cross(t.spot - tuple(r.at), t.way)) > .01 or abs(t.way @ tuple(r.out)) < 1 - 1e-6 for r in t.rounds)):
        raise CommandError(f"datum {id} must be one hole or pin, and {of} has {len(t.rounds)}; name one, such as {str(of).partition('.')[0]}.1")
    was = asked(spec).get("datums", {}).get(id)
    _keep(spec, "datums", id, of)
    for k, c in asked(spec).get("tolerances", {}).items():
        if id in c.get("datums", ()) and (why := _why_not(spec, built, d.params, c)):
            _keep(spec, "datums", id, was)
            raise CommandError(f"{k} is measured from {id}, and then {why}")


def _why_not(spec, built, params, c) -> str:
    datums = asked(spec).get("datums", {})
    try:
        return wrong(c["kind"], resolve(built, spec, params, c["of"]), [resolve(built, spec, params, datums[x]) for x in c.get("datums", ())])
    except (ValueError, KeyError, TypeError, IndexError) as e:
        return str(e)


@command
def add_geometric_tolerance(d: Design, part: str, id: str, kind: str, of: str | dict, mm: float | str, datums: list | None = None, at_size: str = ""):
    """Say how true a face or hole must be (GD&T), e.g. id="holes_place", kind="position", of="holes", mm=0.2, datums=["A", "B", "C"]. The part's drawing shows it in a frame beside what it is of.
    kind: flatness, line_profile and profile of faces; straightness, roundness, cylindricity and position of holes and pins; perpendicularity, parallelism, angularity, runout and total_runout of both, measured from a datum.
    of: a face ">Z" or {"dir": ">Z", "near": [x, y, z]}, or the holes or pins of a step "holes", with their copies in patterns, or one of them "holes.1".
    mm: how wide the zone is that it must stay in; round, so a diameter, for the axis of a hole or pin. datums: letters from set_datum, the most important first.
    at_size: "most" lets the zone grow as a hole gets larger or a pin smaller than its tightest size (the letter M in a circle), "least" the other way round (L).
    A position takes the place of the ± on where the holes are, also in atlas_stack and add_fit; the other kinds are only written on the drawing."""
    spec, built = built_of(d, part)
    if kind not in KINDS:
        raise CommandError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    k, have = KINDS[kind], asked(spec).get("datums", {})
    names = [datums] if isinstance(datums, str) else list(datums or [])
    try:
        real(number(mm, d.params), "mm", over=0)
    except (ExprError, TypeError, ValueError) as e:
        raise CommandError(str(e) if isinstance(e, CommandError) else f"mm: {e}") from None
    for x in names:
        get(have, x, "datum")
    if len(names) > 3 or len(set(names)) < len(names):
        raise CommandError("give up to three different datums")
    if names and k.measured_from == "never":
        raise CommandError(f"{k.title.lower()} is a matter of the shape itself, so it takes no datums")
    if not names and k.measured_from == "must":
        raise CommandError(f"{k.title.lower()} needs a datum to be measured from; name one with set_datum")
    t = _found(spec, built, d.params, of, id)
    if why := wrong(kind, t, [_found(spec, built, d.params, have[x], f"datum {x}") for x in names]):
        raise CommandError(f"{id}: {why}")
    if at_size and at_size not in AT_SIZE:
        raise CommandError(f"at_size must be most or least, not {at_size!r}")
    if at_size and not (k.zone and t.kind == "round"):
        raise CommandError("at_size is for the axis of a hole or pin")
    _keep(spec, "tolerances", check_id(id), {"kind": kind, "of": of, "mm": mm, **({"datums": names} if names else {}), **({"at_size": at_size} if at_size else {})})


@command
def remove_geometric_tolerance(d: Design, part: str, id: str):
    """Take a geometric tolerance off a part's drawing."""
    spec = get(d.data["parts"], part, "part")
    get(asked(spec).get("tolerances", {}), id, "geometric tolerance")
    _keep(spec, "tolerances", id, None)


@command
def add_section(d: Design, part: str, id: str = "", across: str = "Y", at: float | str | None = None, flip: bool = False):
    """Cut a part open on its drawing, to show its inside: section A-A, B-B and so on. Without any, a drawing gets one by itself when something inside can't be seen from outside.
    across: the axis the cut is square to; Y is seen from the front, X from the side, Z from the top. at: where on that axis, in the part's own mm, or a hole to cut through, such as "holes.1"; left out, where it shows most. flip: look the other way."""
    spec, built = built_of(d, part)
    if id:
        _letter(spec, id, "sections")
    elif not (id := free_letter(spec)):
        raise CommandError("all letters are taken")
    row = {"across": str(across).upper(), **({} if at is None else {"at": at}), **({"flip": True} if flip else {})}
    try:
        place(built, spec, d.params, row)
    except (ValueError, KeyError, TypeError) as e:
        raise CommandError(f"section {id}: {e}") from None
    _keep(spec, "sections", id, row)
    return id


@command
def remove_section(d: Design, part: str, id: str = "", automatic: bool = False):
    """Take a section off a part's drawing, or without id all of them, also the one it gets by itself. automatic: let the drawing choose again."""
    spec = get(d.data["parts"], part, "part")
    if automatic:
        asked(spec).pop("sections", None)
        if not asked(spec):
            spec.pop("drawing", None)
        return
    if id:
        get(asked(spec).get("sections", {}), id, "section")
        return _keep(spec, "sections", id, None)
    spec.setdefault("drawing", {})["sections"] = {}


def place(built, spec, params, row: dict) -> float | None:
    """Where on its axis a section cuts, or None to find the best place."""
    if row.get("across") not in ("X", "Y", "Z"):
        raise ValueError(f"across must be X, Y or Z, not {row.get('across')!r}")
    if not isinstance(row.get("flip", False), bool):
        raise ValueError("flip must be true or false")
    if row.get("at") is None:
        return None
    i, at = "XYZ".index(row["across"]), row["at"]
    if isinstance(at, str) and not at.startswith("="):
        r = resolve(built, spec, params, at)
        if r.kind != "round":
            raise ValueError("cut at a number, or through a hole")
        if abs(r.way[i]) > SQUARE:
            raise ValueError(f"{at} goes along {row['across']}, so a cut across that shows only its circle; cut across another axis")
        c = float(r.spot[i])
    else:
        c = real(number(at, params), "at")
    bb = built.solid.bounding_box()
    lo, hi = tuple(bb.min)[i], tuple(bb.max)[i]
    if not lo + .01 < c < hi - .01:
        raise ValueError(f"{c:g} is outside the part, which goes from {lo:g} to {hi:g} along {row['across']}")
    return c


def put_back(d: Design, part: str, drawing):
    """Check what a script says of a drawing by giving the commands for it."""
    tables = {"datums": lambda k, v: set_datum(d, part, k, v), "tolerances": lambda k, v: add_geometric_tolerance(d, part, k, **{"kind": "", "of": "", "mm": None, **v}), "sections": lambda k, v: add_section(d, part, k, **v)}
    if not isinstance(drawing, dict) or set(drawing) - set(tables) or not all(isinstance(t, dict) for t in drawing.values()):
        raise CommandError(f"drawing holds {', '.join(tables)}, each a table")
    spec = d.data["parts"][part]
    spec.pop("drawing", None)
    for table, put in tables.items():
        for k, v in drawing.get(table, {}).items():
            try:
                put(k, v)
            except TypeError:
                raise CommandError(f"{table} {k}: {v!r} can't be read") from None
    if drawing.get("sections") == {}:
        remove_section(d, part)


def freedom(data: dict, params: dict, part: str, fid: str, path) -> tuple[float, bool] | None:
    """How far a hole's place may be off in any direction because a position says so, and whether the size of the hole adds to that. None if no position is asked of it."""
    if not path or path[0] != "at":
        return None
    one = f"{fid}.{int(path[1]) + 1 if len(path) > 2 else 1}"
    for c in asked(data["parts"][part]).get("tolerances", {}).values():
        if c["kind"] == "position" and c["of"] in (fid, one):
            return number(c["mm"], params) / 2, bool(c.get("at_size"))
    return None


@rule("M15", "Drawing asks for what isn't there", "mech")
def drawable(ctx):
    """The datums, geometric tolerances and sections of a drawing must still fit the part after it was changed."""
    from .model import part_built
    from .part import FeatureError
    for name, spec in ctx.data["parts"].items():
        if not (want := asked(spec)):
            continue
        try:
            built = part_built(ctx.data, ctx.params, name)
        except FeatureError:
            continue
        for k, of in want.get("datums", {}).items():
            try:
                resolve(built, spec, ctx.params, of)
            except (ValueError, KeyError, TypeError, IndexError) as e:
                yield found(f"Datum {k} of {name}: {e}.", "Name another face or hole with set_datum.", parts=[name], features=[k])
        for k, c in want.get("tolerances", {}).items():
            if why := _why_not(spec, built, ctx.params, c):
                yield found(f"{KINDS[c['kind']].title} {k} of {name}: {why}.", "Change it with add_geometric_tolerance, or take it away with remove_geometric_tolerance.", parts=[name], features=[k])
        for k, row in (want.get("sections") or {}).items():
            try:
                place(built, spec, ctx.params, row)
            except (ValueError, KeyError, TypeError) as e:
                yield found(f"Section {k} of {name}: {e}.", "Change it with add_section, or take it away with remove_section.", severity=WARNING, parts=[name], features=[k])
