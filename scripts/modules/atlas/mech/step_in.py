"""Parts from STEP files. Every distinct solid becomes a part with its exact shape, and every place it has in the file a component."""
from __future__ import annotations

import base64
import contextlib
import functools
import hashlib
import io
import lzma
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..doc import CommandError
from .part import frame

from build123d import GeomType, Location, Part, Solid, Vector  # noqa: E402  (after part, which prepares its import)

MOST = 4_000_000       # letters of solids in one design: undo keeps 200 copies of it, so more would fill the disk
SAME = 1e-4            # mm that two solids may differ by and still be one part


def pack(solid) -> tuple[str, str]:
    """A solid as text for the design file, and the name it is kept under, which depends only on the shape."""
    from nanocct.BinTools import BinTools, BinTools_FormatVersion
    raw = BinTools.Write_s(solid.wrapped, False, False, BinTools_FormatVersion.BinTools_FormatVersion_CURRENT)
    return hashlib.sha1(raw).hexdigest()[:16], base64.b64encode(lzma.compress(raw)).decode()


@functools.lru_cache(maxsize=64)
def unpack(text: str) -> Part:
    from build123d import import_brep
    try:
        return Part() + import_brep(io.BytesIO(lzma.decompress(base64.b64decode(text, validate=True))), binary=True)
    except (ValueError, lzma.LZMAError, EOFError):
        raise ValueError("its solid is damaged; import the STEP file again") from None


@dataclass
class Round:
    """A round hole or pin. at is the middle of its open end, and out points away from the material there."""
    at: Vector
    out: Vector
    d: float
    depth: float
    through: bool
    bore: tuple[float, float] | None = None     # a wider start: diameter, depth
    sink: tuple[float, float] | None = None     # a countersink: diameter, full angle
    seat: float = 0.0

    @property
    def back(self) -> Vector:
        return self.at - self.out * self.depth


@functools.lru_cache(maxsize=16)
def rounds(solid) -> tuple[list[Round], list[Round]]:
    """Every round hole and every round pin of a solid, measured from its faces."""
    from nanocct.BRepAdaptor import BRepAdaptor_Surface
    from nanocct.BRepClass3d import BRepClass3d_SolidClassifier
    from nanocct.BRepTools import BRepTools
    from nanocct.gp import gp_Pnt
    from nanocct.TopAbs import TopAbs_Orientation, TopAbs_State
    lines: dict[tuple, dict] = {}
    for f in solid.faces():
        if f.geom_type not in (GeomType.CYLINDER, GeomType.CONE):
            continue
        g = BRepAdaptor_Surface(f.wrapped)
        cone = f.geom_type == GeomType.CONE
        shape = g.Cone() if cone else g.Cylinder()
        axis = shape.Axis()
        p, d = axis.Location(), axis.Direction()
        o, z = np.array([p.X(), p.Y(), p.Z()]), np.array([d.X(), d.Y(), d.Z()])
        way = 1 if z[np.flatnonzero(np.abs(z) > 1e-6)[0]] > 0 else -1
        u0, u1, v0, v1 = BRepTools.UVBounds_s(f.wrapped)
        if not all(map(math.isfinite, (u0, u1, v0, v1))):
            continue
        a = shape.SemiAngle() if cone else 0.0
        r0 = shape.RefRadius() if cone else shape.Radius()
        ends = sorted(((float(o @ z) + v * math.cos(a)) * way, r0 + v * math.sin(a)) for v in (v0, v1))
        foot = o - z * float(o @ z)
        inside = (f.wrapped.Orientation() == TopAbs_Orientation.TopAbs_REVERSED) == shape.Position().Direct()
        key = (*np.round(z * way, 4) + 0.0, *np.round(foot, 3) + 0.0, inside)
        line = lines.setdefault(key, {"foot": foot, "z": z * way, "inside": inside, "bits": {}})
        line["bits"].setdefault(tuple(round(x, 3) for e in ends for x in e), [ends, 0.0])[1] += u1 - u0
    holes, pins = [], []
    ask = [BRepClass3d_SolidClassifier(s.wrapped) for s in solid.solids()] if lines else []

    def filled(q) -> bool:
        for c in ask:
            c.Perform(gp_Pnt(*map(float, q)), 1e-6)
            if c.State() == TopAbs_State.TopAbs_IN:
                return True
        return False
    for line in lines.values():
        bits = _joined([e for e, turn in line["bits"].values() if turn > 1.95 * math.pi] + _halves(line["bits"]))
        (holes if line["inside"] else pins).extend(_chains(line, bits, filled))
    order = lambda h: (-round(h.out.Z, 3), -round(h.out.Y, 3), -round(h.out.X, 3), round(h.at.Z, 3), round(h.at.Y, 3), round(h.at.X, 3), h.d)
    return sorted(holes, key=order), sorted(pins, key=order)


def _halves(bits) -> list:
    """Cylinders that were cut lengthwise into faces with different ends, put together where all the way round is there."""
    rest = [(e, turn) for e, turn in bits.values() if turn <= 1.95 * math.pi and abs(e[0][1] - e[1][1]) < 1e-6]
    out = []
    for r in {round(e[0][1], 3) for e, _ in rest}:
        mine = [(e, turn) for e, turn in rest if round(e[0][1], 3) == r]
        cuts = sorted({s for e, _ in mine for s in (e[0][0], e[1][0])})
        out += [[(a, mine[0][0][0][1]), (b, mine[0][0][0][1])] for a, b in zip(cuts, cuts[1:])
                if b - a > 1e-6 and sum(turn for e, turn in mine if e[0][0] < (a + b) / 2 < e[1][0]) > 1.95 * math.pi]
    return out


def _joined(bits) -> list:
    out = []
    for e in sorted(bits):
        if out and abs(out[-1][1][0] - e[0][0]) < 1e-3 and abs(out[-1][0][1] - out[-1][1][1]) < 1e-6 and max(abs(out[-1][1][1] - r) for _, r in e) < 1e-6:
            out[-1] = [out[-1][0], e[1]]
        else:
            out.append(list(e))
    return out


def _chains(line, bits, filled):
    """Follow each stack of cylinders and cones on one axis from an open end inwards."""
    foot, z, inside = line["foot"], line["z"], line["inside"]
    stacks = []
    for b in bits:
        if inside and stacks and abs(stacks[-1][-1][1][0] - b[0][0]) < 1e-3:
            stacks[-1].append(b)
        else:
            stacks.append([b])
    side = np.cross(z, [1, 0, 0] if abs(z[0]) < .9 else [0, 1, 0])
    side /= np.linalg.norm(side)
    for st in stacks:
        tubes = [b for b in st if abs(b[0][1] - b[1][1]) < 1e-6]
        if not tubes:
            continue
        lo, hi = st[0][0], st[-1][1]
        # A pin may be hollow, so look just inside its edge; a hole is looked at on its axis.
        spot = lambda s, r: foot + z * s + (0 if inside else side * r * .98)
        free = [not filled(spot(lo[0] - .01, lo[1])), not filled(spot(hi[0] + .01, hi[1]))]
        if not any(free):
            continue
        if all(free):
            top = hi[1] > lo[1] + 1e-6 or abs(hi[1] - lo[1]) <= 1e-6 and float(z @ [.01, .1, 1]) > 0
        else:
            top = free[1]
        way, seq = (1, st[::-1]) if top else (-1, st)
        near, far = (lambda b: b[1] if top else b[0]), (lambda b: b[0] if top else b[1])
        main = min(tubes, key=lambda b: b[0][1])
        first, open_at = seq[0], near(seq[0])
        end = lo[0] if top else hi[0]
        if not all(free):
            end = far(main)[0]      # the depth of a drilled hole doesn't count the point of the drill
        r = Round(Vector(*(foot + z * open_at[0])), Vector(*(z * way)), 2 * main[0][1], abs(open_at[0] - end), all(free))
        if first is not main and inside:
            long = abs(first[1][0] - first[0][0])
            if first in tubes:
                r.bore, r.seat = (2 * first[0][1], long), long
            else:
                r.sink = (2 * open_at[1], round(math.degrees(2 * math.atan2(abs(first[1][1] - first[0][1]), long)), 3))
        yield r


def nearest_round(solid, point) -> tuple[Round, str]:
    """The round hole or pin closest to a point, and which of the two it is."""
    p = np.array([float(v) for v in point])
    holes, pins = rounds(solid)

    def off(h):
        a, b = np.array(tuple(h.at)), np.array(tuple(h.back))
        t = min(max(float((p - a) @ (b - a)) / max(float((b - a) @ (b - a)), 1e-12), 0), 1)
        return abs(np.linalg.norm(p - a - t * (b - a)) - (0 if h in holes else h.d / 2))
    found = [(off(h), i, h, kind) for kind, hs in (("hole", holes), ("shaft", pins)) for i, h in enumerate(hs)]
    if not found:
        raise ValueError("there is no round hole or pin in this part")
    return min(found, key=lambda t: t[:2])[2:]


@dataclass
class Found:
    """One solid of a file, and everywhere it is."""
    name: str
    solid: Solid
    color: list | None
    places: list[Location] = field(default_factory=list)


def _label(label) -> str:
    from nanocct.TCollection import TCollection_AsciiString
    from nanocct.TDataStd import TDataStd_Name
    if not label.IsAttribute(TDataStd_Name.GetID_s()):
        return ""
    return TCollection_AsciiString(label.FindAttribute(TDataStd_Name.GetID_s())[1].Get()).ToCString()


def read(file) -> tuple[list[Found], str]:
    """The solids in a STEP file, in mm whatever unit the file is in, and that unit."""
    from build123d import Compound
    from nanocct.BRep import BRep_Tool
    from nanocct.IFSelect import IFSelect_ReturnStatus
    from nanocct.Message import Message
    from nanocct.NCollection import NCollection_Sequence
    from nanocct.Quantity import Quantity_ColorRGBA
    from nanocct.STEPCAFControl import STEPCAFControl_Reader
    from nanocct.TCollection import TCollection_AsciiString, TCollection_ExtendedString
    from nanocct.TDF import TDF_Label
    from nanocct.TDocStd import TDocStd_Document
    from nanocct.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool
    path = Path(file)
    if not path.is_file():
        raise CommandError(f"there is no file {path}")
    if path.suffix.lower() not in (".step", ".stp"):
        raise CommandError(f"{path.name} isn't a STEP file; it must end in .step or .stp. In the other program, save it as STEP.")
    say = Message.DefaultMessenger_s()
    for printer in list(say.Printers()):    # it writes to stdout, where the agent's server talks to the agent
        say.RemovePrinter(printer)
    doc = TDocStd_Document(TCollection_ExtendedString("XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    if reader.ReadFile(str(path)) != IFSelect_ReturnStatus.IFSelect_RetDone or not reader.Transfer(doc):
        raise CommandError(f"{path.name} can't be read; it may be damaged or not a STEP file. Export it again.")
    lengths, angles, solids = (NCollection_Sequence[TCollection_AsciiString]() for _ in range(3))
    reader.ChangeReader().FileUnits(lengths, angles, solids)
    unit = next((u.ToCString().lower() for u in lengths), "millimetre")
    shapes, colors = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()), XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    kinds = (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen, XCAFDoc_ColorType.XCAFDoc_ColorCurv)

    def color_of(thing):
        c = Quantity_ColorRGBA()
        ask = colors.GetColor_s if isinstance(thing, TDF_Label) else colors.GetColor
        return [round(float(v), 4) for v in tuple(_rgb(c))] if any(ask(thing, k, c) for k in kinds) else None

    out: list[Found] = []

    def walk(label, at: Location, name: str, color):
        own = TDF_Label()
        if not (shapes.IsReference_s(label) and shapes.GetReferredShape_s(label, own)):
            own = label
        at = at * Location(shapes.GetLocation_s(label))
        color = color_of(label) or color_of(own) or color
        name = next((n for n in (_label(own), _label(label)) if _told(n)), name)
        if shapes.IsAssembly_s(own):
            inside = NCollection_Sequence[TDF_Label]()
            shapes.GetComponents_s(own, inside)
            for sub in list(inside):
                walk(sub, at, name, color)
            return
        shape = Compound([]) if shapes.GetShape_s(own).IsNull() else Compound.cast(shapes.GetShape_s(own))
        found = list(shape.solids()) or [Solid(s) for s in shape.shells() if BRep_Tool.IsClosed_s(s.wrapped)]
        for s in found:
            if (new := _keep(out, s, at, name)) is not None:
                new.color = color_of(s.wrapped) or color or next((c for f in sorted(s.faces(), key=lambda f: -f.area)[:20] if (c := color_of(f.wrapped))), None)

    free = NCollection_Sequence[TDF_Label]()
    shapes.GetFreeShapes(free)
    for label in list(free):
        walk(label, Location(), path.stem, None)
    if not out:
        raise CommandError(f"{path.name} holds no solid, only surfaces, lines or triangles. Export it again as a solid body.")
    return out, unit


def _rgb(c):
    from nanocct.Quantity import Quantity_TypeOfColor
    return c.GetRGB().Values(Quantity_TypeOfColor.Quantity_TOC_sRGB)


def _told(name: str) -> bool:
    """Whether a name was given by a person. The kernel makes up names for what has none."""
    return bool(re.search(r"[A-Za-z]", name)) and not re.match(r"=>|NAUO\d*$|(COMPOUND|SOLID|SHAPE|ASSEMBLY|Open CASCADE.*)$", name)


def _keep(out: list[Found], s: Solid, at: Location, name) -> Found | None:
    """Count a solid as one more place of a part there is already, or else as a new part, which is returned."""
    at = at * Location(s.wrapped.Location())
    own = Solid(s.wrapped.Located(type(s.wrapped.Location())()))
    for f in out:
        if f.solid.wrapped.IsPartner(own.wrapped) and f.solid.wrapped.Orientation() == own.wrapped.Orientation():
            f.places.append(at)
            return None
    for f in out:
        if (shift := _moved(f.solid, own)) is not None:
            f.places.append(at * Location(shift))
            return None
    out.append(Found(name, own, None, [at]))
    return out[-1]


@functools.lru_cache(maxsize=4096)
def _volume(s: Solid) -> float:
    return s.volume


@functools.lru_cache(maxsize=4096)
def _measured(s: Solid):
    pts = np.array([tuple(v) for v in s.vertices()] or [(0, 0, 0)], float)
    faces = np.array([[*tuple(f.center()), f.area] for f in s.faces()], float)
    return pts, faces, np.array(tuple(s.center()))


def _moved(a: Solid, b: Solid) -> tuple | None:
    """How far a has to shift to be b, if they are the same shape the same way up. Files from some programs repeat a screw as separate solids."""
    from scipy.spatial import cKDTree
    if abs(_volume(a) - _volume(b)) > 1e-6 * abs(_volume(a)):
        return None
    (pa, fa, ca), (pb, fb, cb) = _measured(a), _measured(b)
    if len(pa) != len(pb) or len(fa) != len(fb):
        return None
    shift = cb - ca
    for x, y, extra in ((pa, pb, ()), (fa, fb, (0,))):
        if cKDTree(x + np.array([*shift, *extra])).query(y)[0].max() > SAME:
            return None
    return tuple(float(v) for v in shift)


def _name(text: str, taken, other="part") -> str:
    base = re.sub(r"[^A-Za-z0-9_\-+]+", "_", text).strip("_") or other
    base = base if re.match(r"[A-Za-z_]", base) else f"p_{base}"
    name, n = base, 1
    while name in taken:
        n += 1
        name = f"{base}_{n}"
    return name


def bring(file, data: dict, name: str = "", only: list[str] | str = (), material: str = "steel") -> tuple[dict, list[str]]:
    """Reads a STEP file and returns the command that adds it to a design, and what to tell the person. Big files take a while, so do this before the design is locked.
    name: what to call the part, or the group if there are several. only: names of the parts to bring, as patterns; the rest is left out."""
    import fnmatch
    path, asked = Path(file), [only] if isinstance(only, str) and only else list(only)
    found, unit = read(path)
    if asked:
        have = [f.name for f in found]
        found = [f for f in found if any(fnmatch.fnmatchcase(f.name.lower(), p.lower()) for p in asked)]
        if not found:
            raise CommandError(f"nothing in {path.name} is called {', '.join(asked)}; it holds {', '.join(dict.fromkeys(have))}")
    single = len(found) == 1 and len(found[0].places) == 1
    parts, comps, joints, solids, notes, broken = {}, {}, {}, {}, [], []
    placed = []
    for f in found:
        solid, places = f.solid, f.places
        if single:
            solid, places = Solid(solid.moved(places[0]).wrapped), [Location()]
        if not solid.is_valid:
            solid = _mended(solid)
            if not solid.is_valid:
                broken.append(f.name)
        key, text = pack(solid)
        solids[key] = text
        pid = _name(name if single and name else f.name, {*data["parts"], *parts})
        size, volume = solid.bounding_box().size, solid.volume
        parts[pid] = {"title": (name if single and name else f.name)[:80], "material": material, "process": "bought", **({"color": f.color} if f.color else {}),
                      "features": [{"id": "solid", "type": "step", "solid": key, "file": path.name, "size": [round(v, 3) for v in size], "volume": round(volume, 3)},
                                   {"id": "hole", "type": "holes"}, {"id": "pin", "type": "holes", "of": "pins"}]}
        placed += [(pid, volume, at) for at in places]
    total = sum(map(len, solids.values())) + sum(len(v) for k, v in data.get("solids", {}).items() if k not in solids and not k.startswith("room:"))
    if total > MOST:
        by = sorted(parts, key=lambda p: -len(solids[parts[p]["features"][0]["solid"]]))
        big = ", ".join(f"{p} ({len(solids[parts[p]['features'][0]['solid']]) / 1e6:.1f} MB)" for p in by[:5])
        raise CommandError(f"{path.name} is too detailed: its solids would make the design {total / 1e6:.1f} MB, and {MOST / 1e6:g} MB is the most. The largest are {big}. "
                           "Bring only the parts you need with only=[...], or remove threads, logos and insides in the other program first.")
    base = max(range(len(placed)), key=lambda i: placed[i][1])
    free = not any(c.get("ground") for c in data["assembly"]["components"].values())
    ids = [""] * len(placed)
    for i in [base, *(i for i in range(len(placed)) if i != base)]:
        pid, _, at = placed[i]
        ids[i] = cid = _name(pid, {*data["assembly"]["components"], *comps})
        comps[cid] = {"part": pid}
        if i == base:
            if free:
                comps[cid]["ground"] = True
            home = at
            for k, v in (("at", at.position), ("rot", at.orientation)):
                if max(map(abs, tuple(v))) > 1e-9:
                    comps[cid][k] = [round(float(x), 9) + 0.0 for x in v]
            continue
        rel = home.inverse() * at
        m = rel.wrapped.Transformation()
        x, z = ([round(m.Value(r, c), 12) + 0.0 for r in (1, 2, 3)] for c in (1, 3))
        parts[placed[base][0]]["features"].append({"id": f"to_{cid}", "type": "connector", "name": f"to_{cid}", "origin": [round(float(v), 9) + 0.0 for v in rel.position], "z": z, "x": x})
        if not any(f["id"] == "origin" for f in parts[pid]["features"]):
            parts[pid]["features"].append({"id": "origin", "type": "connector", "name": "origin", "origin": [0, 0, 0], "z": [0, 0, 1], "x": [1, 0, 0]})
        joints[_name(f"{ids[base]}_{cid}", {*data["assembly"]["joints"], *joints})] = {"type": "rigid", "a": f"{ids[base]}.to_{cid}", "b": f"{cid}.origin", "flush": True}
    if unit not in ("millimetre", "millimeter", "mm"):
        notes.append(f"The file is in {unit}; the sizes were changed to mm.")
    if len(comps) > 1:
        notes.append(f"{len(comps)} components of {len(parts)} parts, all fixed to {ids[base]} where the file has them.")
    if not free:
        notes.append(f"{ids[base]} isn't joined to your design yet; join it where it belongs.")
    if broken:
        notes.append(f"The shape of {', '.join(broken[:8])} has faults in the file, so cuts in it may fail.")
    notes.append(f"Taken as {material}; set_part changes the material, and the weight with it.")
    group = _name_group(name or path.stem, data, comps) if len(comps) > 1 else ""
    return {"do": "add_step", "file": path.name, "parts": parts, "components": comps, "joints": joints, "solids": solids, "group": group}, notes


def _name_group(text, data, comps) -> str:
    text, taken = " ".join(text.split())[:50] or "Imported", {*data["assembly"].get("groups", {}), *data["assembly"]["components"], *comps}
    return next(n for i in range(1, 10_000) if (n := text if i == 1 else f"{text} {i}") not in taken)


def _mended(solid: Solid) -> Solid:
    from nanocct.ShapeFix import ShapeFix_Shape
    fix = ShapeFix_Shape(solid.wrapped)
    fix.Perform()
    got = Part(fix.Shape()).solids()
    return got[0] if len(got) == 1 and abs(got[0].volume - solid.volume) < 1e-3 * abs(solid.volume) else solid


def add(design, file, author: str = "you", name: str = "", only: list[str] | str = (), material: str = "steel") -> tuple[list[str], list[str]]:
    """Bring a STEP file into a design as one change. Returns the components it made and what to tell the person."""
    from .commands import _material
    from .model import part_built
    from .part import FeatureError
    design.reload()
    made, notes = bring(file, design.data, name, only, _material(material))
    whole = {**design.data, "parts": made["parts"], "solids": made["solids"]}
    for part in made["parts"]:
        with contextlib.suppress(FeatureError):     # built here, so that it is ready when the design is locked; add_step tells what is wrong
            part_built(whole, design.params, part)
    design.apply(made, author, f"import {made['file']}")
    return list(made["components"]), notes


def connect(rs: list[Round], prefix: str, kind: str, thread: str | None = None):
    """Connectors for round holes or pins: <prefix>.1 at the open end, and <prefix>.1.back at the other if it is open too."""
    from .part import THREADS, Connector
    for i, r in enumerate(rs, 1):
        d = r.d
        if thread:
            if thread not in THREADS:
                raise ValueError(f"unknown thread {thread!r}; use {', '.join(THREADS)}")
            tap, major = THREADS[thread][0], float(thread[1:])
            if not tap - .3 <= d <= major + .1:
                raise ValueError(f"a Ø{d:.2f} hole can't hold an {thread} thread, which is drilled Ø{tap:g}; choose others with d")
            d = tap
        yield Connector(f"{prefix}.{i}", frame(r.at, r.out), kind, d, thread, r.depth, r.through, r.seat)
        if r.through:
            yield Connector(f"{prefix}.{i}.back", frame(r.back, -r.out), kind, d, thread, r.depth, True)
