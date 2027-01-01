"""What a person can do with a form: every command and tool the assistant has, in plain words. Nothing here draws; ui/forms.py does."""
from __future__ import annotations

import ast
import inspect
import json
import re
from dataclasses import dataclass, field

from .doc import COMMANDS, CommandError

GONE = object()     # nothing was filled in


class Wrong(CommandError):
    """What was typed can't be used. The message starts with where it is."""


# ---- kinds of input. Each keeps what is typed as text, switches, lists and dicts: blank() makes it, read() turns it into a value, show() goes the other way.

class Kind:
    of = ""         # what to suggest, and what a selection can fill in

    def blank(self):
        return ""

    def fresh(self):
        """As blank, but ready to fill in, for an input that can't stay empty."""
        return self.blank()

    def read(self, typed):
        return typed.strip() or GONE

    def show(self, value):
        return str(value)

    def fits(self, value) -> bool:
        """Whether this input can hold the value without losing anything."""
        try:
            return _lean(self.read(self.show(value))) == _lean(value)
        except Exception:
            return False


def _lean(v):
    """Without the switches that are off, which are left out when a form is read, and with one name as good as a list of one."""
    if isinstance(v, dict):
        return {k: _lean(x) for k, x in v.items() if x is not False}
    if isinstance(v, (list, tuple)):
        return _lean(v[0]) if len(v) == 1 and isinstance(v[0], (str, dict)) else [_lean(x) for x in v]
    return v


@dataclass
class Words(Kind):
    of: str = ""
    long: bool = False      # many lines, pasted or taken from a file
    file: str = ""          # a file with one of these endings

    def read(self, typed):
        return (typed if self.long else typed.strip()) if typed.strip() else GONE


def _number(text: str, whole=False, sums=True):
    t = text.strip()
    if t.startswith("=") and sums:
        return t
    try:
        return int(t) if whole or re.fullmatch(r"[+-]?\d+", t) else float(t)
    except ValueError:
        raise Wrong(f"{text.strip()!r} is not a {'whole ' if whole else ''}number") from None


@dataclass
class Num(Kind):
    unit: str = ""
    whole: bool = False
    sums: bool = False      # can follow a dimension, such as =wall*2

    def read(self, typed):
        return _number(typed, self.whole, self.sums) if typed.strip() else GONE

    def show(self, value):
        return str(value)


@dataclass
class Switch(Kind):
    usual: bool = False

    def blank(self):
        return self.usual

    def read(self, typed):
        return typed

    def show(self, value):
        if not isinstance(value, bool):
            raise ValueError(value)
        return value


@dataclass
class Choice(Kind):
    options: dict           # what is kept: what it is called

    def fresh(self):
        return str(next(iter(self.options)))

    def read(self, typed):
        if not typed:
            return GONE
        return next(k for k in self.options if str(k) == typed)

    def show(self, value):
        if not any(k == value and type(k) is type(value) for k in self.options):
            raise ValueError(value)
        return str(value)


def Maybe(yes="Yes", no="No"):
    return Choice({True: yes, False: no})


@dataclass
class Vec(Kind):
    unit: str = "mm"
    names: tuple = ("X", "Y", "Z")
    free: bool = False      # a number can be left out, for a direction that is free
    sums: bool = False

    def blank(self):
        return [""] * len(self.names)

    def read(self, typed):
        if not any(t.strip() for t in typed):
            return GONE
        if not self.free and not all(t.strip() for t in typed):
            raise Wrong(f"fill in all of {', '.join(self.names)}")
        return [_number(t, sums=self.sums) if t.strip() else None for t in typed]

    def show(self, value):
        if len(value) != len(self.names):
            raise ValueError(value)
        return ["" if v is None else Num().show(v) for v in value]


@dataclass
class Value(Kind):
    """A number, true, false, or a word: whatever a table of values holds."""
    of: str = ""

    def read(self, typed):
        t = typed.strip()
        if not t:
            return GONE
        if t.lower() in ("true", "false"):
            return t.lower() == "true"
        try:
            return _literal(t)
        except (ValueError, SyntaxError):
            return t

    def show(self, value):
        if isinstance(value, bool):
            return str(value).lower()
        return value if isinstance(value, str) and self.read(value) == value else repr(value)


def _literal(text: str):
    return ast.literal_eval(re.sub(r"\b(true|false|null)\b(?=(?:[^\"']|\"[^\"]*\"|'[^']*')*$)", lambda m: {"true": "True", "false": "False", "null": "None"}[m[1]], text))


@dataclass
class Data(Kind):
    """Written out as in the script, for what no other input can hold."""

    def read(self, typed):
        if not typed.strip():
            return GONE
        try:
            return _literal(typed.strip())
        except (ValueError, SyntaxError):
            raise Wrong("this can't be read; check its brackets, commas and quotes") from None

    def show(self, value):
        return repr(value)


@dataclass
class Fixed(Kind):
    value: object

    def read(self, typed):
        return self.value

    def show(self, value):
        return ""


@dataclass
class Plan(Kind):
    """Times and values, such as 0: 0, 1: 90."""

    def read(self, typed):
        out = []
        for bit in filter(str.strip, typed.split(",")):
            t, colon, v = bit.partition(":")
            if not colon:
                raise Wrong(f"write each step as seconds: value, such as 1: 90, not {bit.strip()!r}")
            out.append([_number(t, sums=False), Value().read(v)])
        return out or GONE

    def show(self, value):
        return ", ".join(f"{Num().show(t)}: {Value().show(v)}" for t, v in value)


@dataclass
class List(Kind):
    """Names or numbers in one line, with commas."""
    item: Kind = field(default_factory=Value)

    def read(self, typed):
        out, depth, quote = [""], 0, ""
        for ch in typed:
            if quote:
                quote = "" if ch == quote else quote
            elif ch in "'\"":
                quote = ch
            depth += (ch in "[{(") - (ch in ")}]") if not quote else 0
            if ch == "," and not depth and not quote:
                out.append("")
            else:
                out[-1] += ch
        return [self.item.read(t) for t in out if t.strip()] or GONE

    def show(self, value):
        if isinstance(value, str):
            raise ValueError(value)
        return ", ".join(self.item.show(v) for v in value)


_THREE = r"\s*([^,]+),([^,]+),([^,]+)$"


@dataclass
class Place(Kind):
    """A connector lid.under, a side lid.>Z, one face "lid.>Z @ 1, 2, 3" or a spot "lid at 1, 2, 3"."""
    spots: bool = False
    of: str = "place"

    def read(self, typed):
        t = typed.strip()
        three = lambda m, n: [_number(x, sums=False) for x in m.groups()[n:]]
        if m := re.match(r"(.+?)\.([<>][XYZ])\s*@" + _THREE, t):
            return {"component": m[1], "face": {"dir": m[2], "near": three(m, 2)}}
        if m := re.match(r"(.+?)\s*@" + _THREE, t):
            return {"component": m[1], "face": {"near": three(m, 1)}}
        if self.spots and (m := re.match(r"(.+?) at" + _THREE, t)):
            return {"component": m[1], "at": three(m, 1)}
        return t or GONE

    def show(self, value):
        if isinstance(value, str):
            return value
        three = lambda v: ", ".join(Num().show(x) for x in v)
        if "face" in value:
            f = value["face"]
            return f"{value['component']}.{f}" if isinstance(f, str) else value["component"] + (f".{f['dir']}" if "dir" in f else "") + f" @ {three(f['near'])}"
        return f"{value['component']} at {three(value['at'])}"


@dataclass
class Face(Kind):
    """A face of one part: >Z, or ">Z @ 1, 2, 3" for the nearest one to a point."""
    of: str = "face"

    def read(self, typed):
        t = typed.strip()
        if m := re.match(r"([<>][XYZ])?\s*@" + _THREE, t):
            return {**({"dir": m[1]} if m[1] else {}), "near": [_number(x, sums=False) for x in m.groups()[1:]]}
        return t or GONE

    def show(self, value):
        return value if isinstance(value, str) else f"{value.get('dir', '')} @ {', '.join(Num().show(x) for x in value['near'])}".strip()


@dataclass
class Group(Kind):
    fields: dict

    def blank(self):
        return {k: f.kind.fresh() if f.need else f.kind.blank() for k, f in self.fields.items()}

    def read(self, typed):
        return _read(self.fields, typed) or GONE

    def show(self, value):
        if not isinstance(value, dict) or set(value) - set(self.fields):
            raise ValueError(value)
        return {k: f.kind.show(value[k]) if value.get(k) is not None else f.kind.blank() for k, f in self.fields.items()}


@dataclass
class Many(Kind):
    item: Kind

    @property
    def of(self):
        return self.item.of

    def blank(self):
        return []

    def fresh(self):
        return [self.item.fresh()]

    def read(self, typed):
        out = []
        for i, t in enumerate(typed):
            try:
                if (v := self.item.read(t)) is not GONE:
                    out.append(v)
            except Wrong as e:
                raise Wrong(f"number {i + 1}: {e}") from None
        return out or GONE

    def show(self, value):
        return [self.item.show(v) for v in ([value] if isinstance(value, (str, dict)) else value)]


@dataclass
class Table(Kind):
    key: Kind
    value: Kind
    heads: tuple = ("Name", "Value")

    def blank(self):
        return []

    def fresh(self):
        return [[self.key.fresh(), self.value.fresh()]]

    def read(self, typed):
        out = {}
        for k, v in typed:
            k = self.key.read(k)
            try:
                v = self.value.read(v)
            except Wrong as e:
                raise Wrong(f"{k}: {e}" if k is not GONE else str(e)) from None
            if k is GONE and (v is GONE or isinstance(self.value, (Either, Fixed))):
                continue
            if v is GONE and isinstance(self.value, Words):
                v = ""
            if k is GONE or v is GONE:
                raise Wrong(f"{self.heads[v is GONE].lower()} is missing" + (f" for {k}" if k is not GONE else ""))
            out[k] = v
        return out or GONE

    def show(self, value):
        return [[self.key.show(k), self.value.show(v)] for k, v in value.items()]


@dataclass
class Either(Kind):
    """One of several inputs, by what they are called. The last one takes anything, written out."""
    options: dict

    def __post_init__(self):
        self.options = {**self.options, "Written out": Data()}

    def blank(self):
        return {"which": "", "in": ""}

    def fresh(self):
        return self.chosen(next(iter(self.options)))

    def chosen(self, which: str) -> dict:
        return {"which": which, "in": self.options[which].fresh()} if which else self.blank()

    def read(self, typed):
        if not typed["which"]:
            return GONE
        return self.options[typed["which"]].read(typed["in"])

    def show(self, value):
        which = next(k for k, o in self.options.items() if o.fits(value))
        return {"which": which, "in": self.options[which].show(value)}


@dataclass
class Field:
    label: str
    kind: Kind
    hint: str = ""
    empty: object = GONE    # what leaving it empty means, where that is an answer of its own
    need: bool = False


@dataclass
class Form:
    name: str
    title: str
    menu: str
    help: str
    fields: dict[str, Field]
    on: tuple = ()          # what has to be selected for it to be offered there
    minor: bool = False     # there is a better way with the mouse, so it is only found by searching

    @property
    def tool(self) -> bool:
        return self.name.startswith("atlas_")


FORMS: dict[str, Form] = {}
MENUS = ("Parts", "Assembly", "Tolerances", "Movement", "Scanned room", "Strength", "Circuit", "Simulate the circuit", "Board", "Wires", "Programs and chips", "Rules and goals", "Library", "Notes and copies")


def form(menu, do, title, help, /, *on, minor=False, **fields):
    FORMS[do] = Form(do, title, menu, help, {k: v if isinstance(v, Field) else Field(*v) for k, v in fields.items()}, on, minor)


def _group(**fields):
    return Group({k: v if isinstance(v, Field) else Field(*v) for k, v in fields.items()})


# ---- inputs that several forms share

pick = lambda of, label="Name", hint="": (label, Words(of), hint)
picks = lambda of, label, hint="": (label, Many(Words(of)), hint)
XY, UV = ("X", "Y"), ("Across", "Up")
AT, TURN = Vec("mm", sums=True), Vec("°", sums=True)
WAY = Vec("", free=False)
MATERIAL, PROCESS = Words("material"), Words("process")
SURFACE = Words("surface")
COLOUR = Vec("0 to 1", ("Red", "Green", "Blue"))
OP = Choice({"add": "Add to the part", "cut": "Cut away", "intersect": "Keep only what overlaps"})
AXIS = Choice({"X": "X", "Y": "Y", "Z": "Z"})
PLANE = Either({"Through the middle": Choice({"XY": "XY, seen from the top", "XZ": "XZ, seen from the front", "YZ": "YZ, seen from the side"}), "On a face": Face(),
                "Beside a plane": _group(base=Field("Plane", Choice({"XY": "XY", "XZ": "XZ", "YZ": "YZ"}), need=True), offset=Field("Away from it", Num("mm", sums=True), need=True))})
SPOTS = Many(Vec("mm", UV, sums=True))
SHOW = Field("Show", Many(Words("signal")), "Up to 8: a net OUT, a pin U1.OUT, a part C1, V(a, b), I(R1), P(R1) or charge(BT1). Empty shows what changes most")
SHOW_MOVE = Field("Show", Many(Words("motion")), "Up to 8: a joint, x(lid), z(lid), speed(lid), tilt(lid), spin(lid), or I(M1) of a circuit that runs along. Empty shows what moves most")
WAVE = _group(wave=("Shape", Choice({"sine": "Sine", "square": "Square"})), hz=("Frequency", Num("Hz")), low=("Lowest", Num("V")), high=("Highest", Num("V")), duty=("On for", Num("0 to 1")))
DRIVE = Table(Words("signal"), Either({"Changes at times": Plan(), "A wave": WAVE}), ("What", "How"))
RULE = lambda what: Field("How often", Num("s"), f"Seconds between working out {what} again. 0.005 unless you say")
MOTOR = Either({"Goes to places at times": Plan(), "Loose, no power": Fixed("loose"), "Follows a formula": _group(follow=Field("Place", Words(), "Such as 30*sin(90*t), in degrees or mm", need=True), every=RULE("it")),
                "Speed by a formula": _group(speed=Field("Speed", Words(), "Degrees or mm a second", need=True), every=RULE("it")),
                "Torque by a formula": _group(torque=Field("Torque", Words(), "N·m", need=True), every=RULE("it")), "Force by a formula": _group(force=Field("Force", Words(), "N", need=True), every=RULE("it"))})
_R, _HEAD = ("Only a round spot of radius", Num("mm")), ("Only the ring under a screw's head", Switch())
_STEADY = ("Always there", Switch(), "For fatigue: this load doesn't come and go")
_ON = Field("On", Many(Place(True)), "A connector, a side such as lid.>Z, or a face you clicked", need=True)
SUPPORT = Either({"Held": _group(at=Field("Where", Many(Place(True)), need=True), hold=Field("How", Either({"In a usual way": Choice({"all": "Fixed", "slide": "Free to slide along the surface", "hinge": "Free to turn in its hole"}), "Along some directions": List(Choice({"x": "x", "y": "y", "z": "z"}))}), need=True), r=_R, head=_HEAD),
                  "Moved": _group(at=Field("Where", Many(Place(True)), need=True), move=Field("By", Vec("mm", free=True), "Empty for a direction that is free", need=True), r=_R, head=_HEAD)})
_FORCE = Either({"Along the assembly": Vec("N", sums=True), "Straight into the surface": Num("N", sums=True)})
LOAD = Either({"Force": _group(on=_ON, force=Field("Force", _FORCE, need=True), r=_R, head=_HEAD, steady=_STEADY),
               "Torque": _group(on=_ON, torque=Field("Torque", Either({"About the assembly's axes": Vec("N·m", sums=True), "About its own axis": Num("N·m", sums=True)}), need=True), r=_R, steady=_STEADY),
               "Pressure": _group(on=_ON, pressure=Field("Pressure", Num("MPa", sums=True), need=True), r=_R, steady=_STEADY), "Its own weight": _group(gravity=Field("Gravity", Fixed(True))),
               "Mass on it": _group(on=_ON, mass=Field("Mass", Num("kg", sums=True), need=True), r=_R, steady=_STEADY), "Acceleration": _group(acceleration=Field("Acceleration", Vec("m/s²", sums=True), need=True), steady=_STEADY),
               "Temperature": _group(temperature=Field("Warm to", Num("°C", sums=True), need=True), **{"from": ("From", Num("°C", sums=True), "20 unless you say")}, on=("Only these", Many(Words("component"))), steady=_STEADY)})
SWEEP = _group(g=Field("Strength", Num("g"), need=True), dir=("Along", Words(), "x, y or z"), **{"from": ("From", Num("Hz"))}, to=("To", Num("Hz")), damping=("Damping", Num(), "0.02 unless you say"), hours=("For", Num("hours"), "Also says how long it lasts"))
RANDOM = _group(psd=Field("Strength at each frequency", Many(Vec("", ("Hz", "g²/Hz"))), need=True), dir=("Along", Words(), "x, y or z"), damping=("Damping", Num()), hours=("For", Num("hours")))
BLOCKS = Many(_group(cycles=Field("Times", Num(), need=True), **{"from": ("From", Num("× the loads"))}, to=("To", Num("× the loads"))))
TRACE = Either({"One": _group(run=Field("Simulation", Num(whole=True), need=True), what=Field("What in it", Words("motion"), need=True), times=("Times", Num(), "Turns its value into a multiple of the loads")), "Several": Many(_group(run=Field("Simulation", Num(whole=True), need=True), what=Field("What in it", Words("motion"), need=True), times=("Times", Num())))})
KIND_OF_LOAD = Choice({"steady": "It just stands there", "vibration": "It vibrates", "fatigue": "It comes and goes many times"})
MESH = Choice({"quick": "Quick", "normal": "Normal", "fine": "Fine"})
LAYERS = Table(Words("component"), Words(), ("Part", "Built up along"))
_PINS = _group(name=Field("Name", Words(), need=True), num=("Number", Words()), type=Field("Kind", Choice({k: k.replace("_", " ").capitalize() for k in ("power_in", "power_out", "ground", "input", "output", "bidirectional", "passive", "open_collector", "analog", "no_connect")})), side=("Side", Choice({k: k.capitalize() for k in ("left", "right", "top", "bottom")})))
MODEL = Field("Behaviour", Many(List()), "One element in each row, such as LOAD, VCC, GND, $amps, $v_min, $v_max, $v_abs_max")
VALUES = lambda of="", label="Values", hint="": (label, Table(Words(of), Value()), hint)
WAYPOINTS = Many(Either({"A hole or clip": Words("connector"), "A point on a part": _group(component=Field("Part", Words("component"), need=True), at=Field("At", Vec("mm"), need=True)), "A point in the assembly": Vec("mm")}))


def _feature(**more):
    return _group(id=("Name", Words(), "Empty picks one"), **more)


_EDGES = Field("Edges", Either({"All of a kind": Words("edges"), "The ones near these points": _group(near=Field("Points", Many(Vec("mm")), need=True)), "The ones round a face": _group(face=Field("Face", Face(), need=True), parallel=("Only parallel to", AXIS))}), "all, |Z for the ones parallel to Z, or >Z for the ones round the top", need=True)
_ID = Field("Of", Many(Words("feature")), "Steps of this part", need=True)
_CURVES = {"shapes": ("Shapes", Many(Either({"Rectangle": _group(rect=Field("Size", Vec("mm", ("Width", "Height"), sums=True), need=True), r=("Corner radius", Num("mm", sums=True)), at=("Middle", Vec("mm", UV, sums=True)), rot=("Turn", Num("°", sums=True)), cut=("Cut it out", Switch())),
                                             "Circle": _group(circle=Field("Diameter", Num("mm", sums=True), need=True), at=("Middle", Vec("mm", UV, sums=True)), cut=("Cut it out", Switch())),
                                             "Slot": _group(slot=Field("Size", Vec("mm", ("Length", "Width"), sums=True), need=True), at=("Middle", Vec("mm", UV, sums=True)), rot=("Turn", Num("°", sums=True)), cut=("Cut it out", Switch())),
                                             "Outline": _group(polygon=Field("Corners", Many(Vec("mm", UV, sums=True)), need=True), at=("Middle", Vec("mm", UV, sums=True)), rot=("Turn", Num("°", sums=True)), cut=("Cut it out", Switch()))}))),
           "points": ("Points to measure from", Table(Words(), Vec("mm", UV, sums=True)), "Only for a sketch that is held by constraints"), "curves": ("Curves", Table(Words(), Data()), 'Such as {"line": ["a", "b"]}'), "constraints": ("Constraints", Many(Data()), 'Such as {"type": "distance", "of": ["a", "b"], "value": 20}')}
_LINEAR = _group(dir=Field("Direction", Vec("", sums=True), need=True), step=Field("Apart", Num("mm", sums=True), need=True), count=Field("How many", Num(sums=True), need=True))
_CIRCULAR = _group(axis=Field("About", AXIS, need=True), at=("Through", Vec("mm", sums=True)), count=Field("How many", Num(sums=True), need=True), angle=("Over", Num("°", sums=True)))
_HELIX = _group(d=Field("Diameter", Num("mm", sums=True), need=True), pitch=Field("Rise each turn", Num("mm", sums=True), need=True), h=Field("Height", Num("mm", sums=True), need=True), left=("Left-handed", Switch()))
_mm = lambda label, hint="", need=False: Field(label, Num("mm", sums=True), hint, need=need)
STEPS = {
    "box": ("Box", dict(size=Field("Size", Vec("mm", sums=True), need=True), at=("At", AT, "The middle of its underside"), r=_mm("Corner radius"), op=("Does", OP))),
    "cylinder": ("Cylinder", dict(d=_mm("Diameter", need=True), h=_mm("Height", need=True), at=("At", AT), axis=("Along", AXIS), op=("Does", OP))),
    "sketch": ("Sketch", dict(plane=Field("On", PLANE, need=True), **_CURVES)),
    "extrude": ("Extrude a sketch", dict(sketch=Field("Sketch", Words("sketch"), need=True), distance=_mm("How far", need=True), op=("Does", OP), both=("Both ways", Switch()), taper=("Taper", Num("°", sums=True)), reverse=("The other way", Switch()))),
    "revolve": ("Turn a sketch round an axis", dict(sketch=Field("Sketch", Words("sketch"), need=True), axis=("About the sketch's", Choice({"X": "X axis", "Y": "Y axis"})), angle=("How far", Num("°", sums=True)), op=("Does", OP))),
    "sweep": ("Carry a sketch along a path", dict(sketch=Field("Sketch", Words("sketch"), need=True), path=("Path", Many(Vec("mm", sums=True))), helix=("Or a helix", _HELIX), r=_mm("Radius of the bends"), smooth=("One smooth curve", Switch()), closed=("Joins up with its start", Switch()), up=("Keeps up", Vec("", sums=True)), at=("Helix starts at", AT), axis=("Helix along", AXIS), op=("Does", OP))),
    "loft": ("Skin over several sketches", dict(sketches=Field("Sketches, in order", Many(Words("sketch")), need=True), ruled=("Straight sides", Switch()), op=("Does", OP))),
    "gear": ("Gear", dict(kind=("Kind", Choice({"spur": "Teeth on the outside", "internal": "A ring with teeth inside", "rack": "Straight, as a rack"})), module=Field("Module", Num("mm", sums=True), "Gears that run together have the same", need=True), teeth=Field("Teeth", Num(sums=True), need=True), width=_mm("Width", need=True), bore=_mm("Bore"), at=("At", AT), axis=("Along", AXIS), angle=("Pressure angle", Num("°", sums=True)), helix=("Helix", Num("°", sums=True)),
                          backlash=_mm("Play between the teeth"), shift=("Profile shift", Num(sums=True)), turn=("Turned by", Num("°", sums=True)), short=_mm("Taken off the tips"), outer=_mm("Outside of a ring"), height=_mm("Bar under a rack's teeth"), op=("Does", OP))),
    "hole": ("Hole", dict(face=Field("Face", Face(), need=True), at=Field("Where on it", SPOTS, need=True), size=Field("Size", Value("thread"), "M3, or a diameter in mm", need=True), kind=("Kind", Choice({"simple": "Simple", "clearance": "A screw passes through", "tapped": "Threaded", "counterbore": "With a pocket for the head", "countersink": "With a cone for the head"})), depth=_mm("Depth", "Empty goes right through"))),
    "boss": ("Post for a screw", dict(face=Field("Face", Face(), need=True), at=Field("Where on it", SPOTS, need=True), d=_mm("Diameter", need=True), h=_mm("Height", need=True), hole=("Hole in it", Value("thread"), "M3 for a thread, or a diameter"), hole_depth=_mm("Depth of the hole"))),
    "fillet": ("Round edges", dict(edges=_EDGES, r=_mm("Radius", need=True))), "chamfer": ("Bevel edges", dict(edges=_EDGES, d=_mm("Size", need=True))),
    "shell": ("Hollow it out", dict(open=("Open at", Many(Face())), wall=_mm("Wall", need=True))),
    "pattern": ("Repeat steps", dict(of=_ID, linear=("In a row", _LINEAR), circular=("Round an axis", _CIRCULAR))), "mirror": ("Mirror steps", dict(of=_ID, plane=Field("Across", Choice({"XY": "XY", "XZ": "XZ", "YZ": "YZ"}), need=True))),
    "connector": ("Connector", dict(name=Field("Called", Words(), "Other parts join to it by this name", need=True), face=("On face", Face()), at=("Where on it", Vec("mm", UV, sums=True)), origin=("Or at a point", AT), z=("Looking along", Vec("", sums=True)), x=("Its X axis", Vec("", sums=True)), hole=("Or at the round hole near", AT), kind=("Kind", Choice({"face": "Face", "hole": "Hole", "shaft": "Shaft"})), d=_mm("Diameter"), thread=("Thread", Words("thread")))),
    "holes": ("Connectors at every round hole", dict(of=("At", Choice({"pins": "Round pins", "holes": "Round holes"})), d=_mm("Only this diameter"), thread=("They are tapped", Words("thread"))))}
STEP = Either({title: _feature(type=Field("Kind", Fixed(k)), **more) for k, (title, more) in STEPS.items()})
_ONE_JOINT = dict(offset=_mm("Gap along the axis"), angle=("Twist", Num("°", sums=True)), flush=("Point the same way", Switch(), "Instead of facing each other"), value=("Position now", Num("° or mm", sums=True)), limits=("Can go", Vec("° or mm", ("From", "To"), sums=True)),
                  torque_nm=("Motor torque", Num("N·m")), force_n=("Motor force", Num("N")), friction=("Friction", Num("N·m or N"), "What it takes to keep it moving"), rest_friction=("Friction at rest", Num("N·m or N"), "What it takes to get it moving, if that is more"), holds_n=("Comes apart at", Num("N"), "For a snap fit or glue. Empty never lets go"),
                  shift=("Moved off its place", AT, "For a fixed joint. Along the axes of the connector it starts from"), tilt=("Turned from its place", TURN, "For a fixed joint"))
JOINT = Choice({"rigid": "Fixed", "revolute": "Turns", "slider": "Slides", "cylindrical": "Turns and slides", "planar": "Slides on a plane", "ball": "Swivels"})
_change = lambda k, v: (v[0], Choice({True: "Yes", False: "No"}) if isinstance(v[1], Switch) else v[1], *v[2:]) if not isinstance(v, Field) else Field(v.label, v.kind, v.hint)
_NOW = "Only what you fill in changes"

# ---- parts

form("Parts", "add_part", "New part", "Start a part from its first steps. You can add more afterwards.", name=pick("", "Name", "Letters, digits and _"), title=("What it is", Words()), material=("Material", MATERIAL), process=("Made by", PROCESS), color=("Colour", COLOUR), features=("Steps", Many(STEP)))
form("Parts", "add_feature", "Add a step to a part", "Every kind of step there is. Holes, posts and rounded edges are quicker from the Face menu.", "component", part=pick("part", "Part"), feature=("Step", STEP), after=("After step", Words("feature"), "Empty puts it last"))
form("Parts", "edit_feature", "Change a step of a part", "Give the fields to change. Clicking the step in the Selected panel is quicker.", minor=True, part=pick("part", "Part"), id=("Step", Words("feature")), changes=VALUES("", "Changes"))
form("Parts", "move_face", "Move a face", "Changes the dimension that sets the face. The Drag a face button on the left does the same with the mouse.", "component", part=pick("part", "Part"), face=Field("Face", Face(), need=True), by=("By", Num("mm"), "Minus pushes it in"), to=("Or make its dimension", Value("thread"), "A size in mm, or M4 for a threaded hole"), way=("Which dimension", Num("", whole=True), "0 is the one that moves the least else. The answer lists the others"))
form("Parts", "scale_part", "Scale a part", "Changes its real dimensions. Round things stay round, and threads stay as they are.", "component", part=pick("part", "Part"), by=Field("Times as large", Vec("", ("X", "Y", "Z")), "The same three times keeps its shape", need=True))
form("Parts", "delete_feature", "Delete a step of a part", "Takes one step out of the part.", minor=True, part=pick("part", "Part"), id=("Step", Words("feature")))
form("Parts", "set_part", "Material, colour and process", _NOW + ". How it is made decides how exact it is.", "component", name=pick("part", "Part"), material=("Material", MATERIAL), process=("Made by", PROCESS), color=("Colour", COLOUR), title=("What it is", Words()), params=VALUES("", "Sizes of a bought part"))
form("Parts", "add_bought_part", "Add a standard part", "A screw, nut, washer, standoff, gland, Arduino Uno, or this design's own circuit board.", name=pick("", "Name"), library=("Which", Words("bought")), params=VALUES("", "Sizes", 'Such as size M3 and length 10'), title=("What it is", Words()))
form("Parts", "delete_part", "Delete a part", "Only a part that isn't in the assembly can go.", name=pick("part", "Part"))
form("Parts", "add_gears", "A pair of gears", "Makes two parts whose teeth fit, and says how far apart their axes go.", a=pick("", "First gear"), b=pick("", "Second gear"), module=("Module", Num("mm"), "The size of the teeth"), teeth=("Teeth", Vec("", ("First", "Second"))), width=("Width", Num("mm")), bores=("Bores", Vec("mm", ("First", "Second"))),
     angle=("Pressure angle", Num("°")), helix=("Helix", Num("°"), "0 is straight teeth"), backlash=("Play between the teeth", Num("mm"), "0.1 to 0.3 for a 3D print"), shifts=("Profile shifts", Vec("", ("First", "Second"))), internal=("The second is a ring round the first", Switch()), material=("Material", MATERIAL), process=("Made by", PROCESS))
form("Parts", "atlas_advise", "Which material suits it?", "Compares materials and cross-sections for what matters to you, with the numbers.", aim=("What matters", Words(), "Such as light and strong, stiff and cheap, or takes 100 °C"), load=("It is mostly", Choice({"bend": "A beam that bends", "panel": "A flat panel that bends", "pull": "Pulled", "column": "Pressed", "twist": "Twisted"})), temperature=("Has to take", Num("°C")),
     made=("Made by", Choice({"3D print": "3D print", "laser cut": "Laser cut", "machined": "Machined"})), area=("Material across it", Num("mm²")), span=("Span", Num("mm")), wall=("Thinnest wall", Num("mm")))
form("Parts", "add_section", "Cut a part open on its drawing", "Shows its inside, hatched where it is cut. A drawing without any gets one by itself when something inside can't be seen.", "component", part=pick("part", "Part"), id=("Letter", Words("section"), "Empty picks one"), across=("Seen from", Choice({"Y": "The front", "X": "The side", "Z": "The top"})), at=("Cut at", Value("cut"), "Millimetres in the part, or a hole to cut through. Empty is where it shows most"), flip=("Look the other way", Switch()))
form("Parts", "remove_section", "Take a section off a drawing", "Without a letter all of them go, also the one a drawing gets by itself.", "component", part=pick("part", "Part"), id=("Letter", Words("section")), automatic=("Let the drawing choose again", Switch()))
form("Parts", "atlas_drawing", "Workshop drawing", "Front, top, side and isometric views with sizes, sections and geometric tolerances, as a PDF in the export folder. A flat part also gets a DXF to cut.", "component", part=pick("part", "Part"), paper=("Paper", Choice({"A4": "A4", "A3": "A3"})), projection=("Projection", Choice({"first": "First angle", "third": "Third angle"})))
form("Parts", "atlas_inspection", "Check a made part", "A numbered drawing and a list of what to measure, with what, and between which limits, in the export folder. Fill in the list, choose it here, and it says whether each piece passes.", "component", part=pick("part", "Part"), file=("Filled list", Words(file=".csv;.txt;.tsv"), "Empty makes a new one"), paper=("Paper", Choice({"A4": "A4", "A3": "A3"})),
     projection=("Projection", Choice({"first": "First angle", "third": "Third angle"})))

# ---- assembly

form("Assembly", "set_param", "Set a dimension", "Type =name in any size to follow it. An empty value deletes the dimension.", minor=True, name=pick("dimension", "Name"), value=Field("Value", Num("mm", sums=True), empty=None))
form("Assembly", "add_component", "Put a part in the assembly", "Another one of a part you have. Join it to something afterwards.", "component", part=pick("part", "Part"), id=("Called", Words(), "Empty picks a name"), ground=("Held still", Switch(), "One part of the design should be"), at=("At", AT), rot=("Turned", TURN))
form("Assembly", "move_component", "Move a part to an exact place", "For a part that no joint holds.", "component", id=pick("component", "Part"), at=("To", AT), rot=("Turned", TURN), ground=("Held still", Maybe()))
form("Assembly", "delete_component", "Delete from the assembly", "Its joints go too.", minor=True, id=pick("component", "Part"))
form("Assembly", "add_joint", "Join two parts", "Their connectors face each other and meet in the middle. The Join button does this by clicking.", a=("From", Words("connector")), b=("To", Words("connector")), type=("Joint", JOINT), id=("Called", Words(), "Empty picks a name"), **_ONE_JOINT)
form("Assembly", "set_joint", "Change a joint", _NOW + ".", "joint", "component", id=pick("joint", "Joint"), changes=("Changes", _group(type=("Joint", JOINT), a=("From", Words("connector")), b=("To", Words("connector")), **{k: _change(k, v) for k, v in _ONE_JOINT.items()}, geared=("Follows", Data()), screw=("Screw", Words("connector")), through=("Through holes", Many(Words("connector"))), into=("Into", Words("connector")), load_n=("Pull on the screw", Num("N")))))
form("Assembly", "delete_joint", "Delete a joint or screw joint", "The parts stay where the other joints hold them.", "joint", "component", id=pick("joint", "Joint"))
form("Assembly", "add_screw", "Add a screw at a hole", "Finds the holes behind it, and picks a size and length that grip.", hole=("Hole", Words("connector"), "The side the head sits on"), size=("Size", Words("thread")), length=("Length", Num("mm")))
form("Assembly", "add_fastener", "Drive a screw you already have", "Through clearance holes and into a thread. Add a screw at a hole does all of this by itself.", screw=("Screw", Words("connector"), "Such as screw_1.seat"), through=picks("connector", "Through holes"), into=("Into", Words("connector")), id=("Called", Words()), load_n=("Pull on it", Num("N"), "Checked against its strength"))
form("Assembly", "gear_joints", "Let two joints run as gears", "Turning one turns the other, by the teeth of their gears.", "joint", a=pick("joint", "Joint"), b=pick("joint", "Turns with it"))
form("Assembly", "ungear_joint", "Take a joint out of its gears", "It moves by itself again.", "joint", id=pick("joint", "Joint"))
form("Assembly", "group", "Group parts", "Puts them under one name in the Assembly list. Nothing moves.", minor=True, name=pick("group", "Name"), members=picks("component", "Parts"))
form("Assembly", "ungroup", "Break up a group", "The parts stay. Give some of them to take only those out.", minor=True, name=pick("group", "Group"), members=picks("component", "Only these"))
form("Assembly", "rename_group", "Rename a group", "", minor=True, name=pick("group", "Group"), to=("New name", Words()))
form("Assembly", "arrange_groups", "Put the groups in order", "Ones you leave out come after.", minor=True, order=picks("group", "Order"))
form("Assembly", "set_name", "Name the design", "", name=("Name", Words()))
form("Assembly", "atlas_measure", "Measure size, mass and gap", "Give a second part to measure the gap between them.", "component", a=("Part", Words("component"), "* for everything, or a pattern such as arm_*"), b=("Gap to", Words("component")))
form("Assembly", "atlas_connectors", "List a part's connectors", "Where each is, which way it looks and its size.", "component", component=pick("component", "Part"))

# ---- tolerances

_GAP = "A connector lid.under, a side lid.<Z, or a face you clicked"
form("Tolerances", "set_tolerance", "How exact is it made?", "For one size, a whole part, or every size made from a dimension. Leave the numbers empty to go back to the usual.", "component", of=("Of", Words("tolerance"), "lid.plate.size.2, lid.plate, lid, =wall or joint_1"), plus=Field("Up to this much more", Num("mm or °"), empty=None), minus=("Up to this much less", Num("mm or °"), "Empty is the same as more"))
form("Tolerances", "add_fit", "Watch a gap", "Checked with the other rules, with every part between the two as inexact as it is made.", id=("Name", Words("fit")), a=("From", Place(), _GAP), b=("To", Place(), _GAP), least=("At least", Num("mm")), most=("At most", Num("mm")), along=("Along", AXIS, "Empty follows the way the first one looks"), judge=("Every part", Choice({"worst": "At its worst at once", "statistical": "As it usually turns out (99.7 %)"})), why=("Why", Words()))
form("Tolerances", "remove_fit", "Stop watching a gap", "", id=pick("fit", "Gap"))
_FACE_OR_HOLE = Face(of="drawn")
_LETTER = "One capital letter, but not I, O or Q"
form("Tolerances", "set_datum", "Name a face to measure from", "A datum: the drawing of the part measures its geometric tolerances from it. Leave the face empty to take it away.", "component", part=pick("part", "Part"), id=("Letter", Words("datum"), _LETTER), of=Field("Face, hole or pin", _FACE_OR_HOLE, ">Z, the face you clicked, or a hole such as holes.1", empty=None))
form("Tolerances", "add_geometric_tolerance", "How true must a shape or place be?", "Geometric tolerances (GD&T), shown in a frame on the part's drawing.", "component", part=pick("part", "Part"), id=("Name", Words("geometric")), kind=("What", Choice({"flatness": "Flat", "straightness": "Straight axis", "roundness": "Round", "cylindricity": "Round and straight all along", "perpendicularity": "Square to", "parallelism": "Parallel to", "angularity": "At its angle to", "position": "In its place", "profile": "Shape of a surface", "line_profile": "Shape of each line across a surface", "runout": "Runs true, at each place", "total_runout": "Runs true, all along"})),
     of=Field("Of", _FACE_OR_HOLE, ">Z, the face you clicked, or the holes of a step, such as holes", need=True), mm=Field("Within", Num("mm", sums=True), "How wide the zone is, or its diameter for the axis of a hole or pin", need=True), datums=picks("datum", "Measured from", "Datums, the most important first"), at_size=("May be off by more", Choice({"most": "When a hole is larger or a pin smaller (M)", "least": "When a hole is smaller or a pin larger (L)"}), "Only for the axis of a hole or pin"))
form("Tolerances", "remove_geometric_tolerance", "Take off a geometric tolerance", "", "component", part=pick("part", "Part"), id=pick("geometric", "Name"))
form("Tolerances", "atlas_stack", "How far can a gap drift?", "As drawn, at worst, and in 99.7 % of assemblies, with the sizes that move it most.", a=("From", Place(), _GAP), b=("To", Place(), _GAP), along=("Along", AXIS))

# ---- movement

form("Movement", "set_surroundings", "Surroundings", _NOW + ". The globe button shows what is set now.", place=("Place", Choice({"earth": "Earth", "moon": "Moon", "mars": "Mars", "space": "Space"})), temperature=("Temperature", Num("°C")), gravity=("Gravity", Num("m/s²")), medium=("Around it", Choice({k: k[0].upper() + k[1:] for k in ("air", "vacuum", "water", "seawater", "engine oil", "mars air")})), density=("Density", Num("kg/m³")), viscosity=("Viscosity", Num("Pa·s")),
     wind=("Wind or current", Vec("m/s")), latitude=("Latitude", Num("°")), magnetic_ut=("Magnetic field", Vec("µT", ("East", "North", "Up"))), floor=("There is a floor", Maybe()), floor_material=("Floor of", SURFACE), floor_tilt=("Floor leans", Vec("°", XY)), reset=("Start from an ordinary room", Switch()))
form("Movement", "set_friction", "Friction between two materials", "0 is slippery and 1 grips hard. Leave it empty for the usual dry value.", a=("Material", SURFACE), b=("On", SURFACE), value=Field("Sliding", Num(), empty=None), rest=("At rest", Num(), "Until it slips. Empty is as much more as is typical"))
form("Movement", "set_physics", "How one part behaves when it moves", _NOW + ".", "component", id=pick("component", "Part"), friction=("Grip", Num(), "While it slides"), rest_friction=("Grip at rest", Num(), "Until it slips. Empty is as much more as is typical"), bounce=("Bounce", Num(), "0 to 1"), drag=("Drag", Num(), "0.47 for a ball, 1.05 for a cube"), magnet=("Magnet", Vec("A·m²"), "Its strength and direction in the part's own axes"), reset=("Forget the rest", Switch()))
form("Movement", "wire_joint", "Tie a joint to a motor, servo or switch", "Then the movement and the circuit run together.", "joint", "symbol", joint=pick("joint", "Joint"), part=pick("symbol", "Part of the circuit"), settings=VALUES("wired", "Settings", "A motor takes rpm and stall_nm; a servo at_1ms, at_2ms; both take play; a switch closes_above; a pot from, to; an encoder per_turn"))
form("Movement", "unwire_joint", "Take a motor or switch off a joint", "", "joint", joint=pick("joint", "Joint"), part=pick("symbol", "Part of the circuit"))
form("Movement", "mount_sensor", "Put a sensor on a part", "It then feels, in the simulated movement, what happens to that part.", "component", "symbol", part=pick("symbol", "Sensor", "An MPU6050, a sonar or a switch"), component=pick("component", "On part"), at=("At", Vec("mm"), "From the part's own origin"), facing=("Faces", WAY), up=("Its Y axis", WAY))
form("Movement", "set_camera", "Give a board a camera", "The program of a Raspberry Pi or Jetson sees the simulated world through it. The angle, size and rate are in the camera's datasheet.", "component", "symbol", board=pick("symbol", "Board"), component=pick("component", "On part"), at=("Lens at", Vec("mm"), "From the part's own origin"), facing=("Looks along", WAY), up=("Up in the picture", WAY),
     angle=("Sees this wide", Num("°"), "From left to right"), size=("Picture", Vec("pixels", ("Wide", "High"))), fps=("Pictures a second", Num()), number=("Which camera", Num(whole=True), "0 is the first"))
form("Movement", "delete_camera", "Take a board's camera away", "", "symbol", board=pick("symbol", "Board"), number=("Which camera", Num(whole=True), "0 is the first"))
form("Movement", "unmount_sensor", "Take a sensor off its part", "", "symbol", part=pick("symbol", "Sensor"))
form("Movement", "atlas_motion", "Simulate movement, every setting", "Gravity, friction, motors, damage, and the circuit if it is tied to the joints. The Simulate button has the usual settings.", seconds=("How long", Num("s"), "Empty goes on until it comes to rest"), drive=("Motors", Table(Words("joint"), MOTOR, ("Joint", "What it does"))),
     push=("Pushes", Many(_group(on=Field("On", Words("component"), need=True), force=Field("Force", Vec("N"), need=True), **{"from": ("From", Num("s"))}, to=("To", Num("s"))))), throw=("Throws", Table(Words("component"), _group(speed=("Speed", Vec("m/s")), spin=("Spin", Vec("rad/s"))), ("Part", "How"))),
     lift=("Drop it from", Num("mm")), land=("Lands on", Choice({"as it is": "As it stands", "faces": "Every face", "edges": "Every edge", "corners": "Every corner", "all": "Every side there is"})), drops=("Drops in a row", Num(whole=True)), release=("Let go of what is held still", Switch()), free=picks("joint", "Joints that let go", "Rigid ones that only park something"), damage=("Can be damaged", Switch(True)),
     circuit=("Run the circuit along", Switch(True)), inputs=("Done to the circuit", DRIVE, "Such as SW1, changing at 0: open, 0.5: closed"), like=("Start from", Words("movement"), "One you kept. Then leave everything out but its new name, sliders, graphs and what is below"),
     under=("Only this time", _group(floor=("Floor of", SURFACE), battery=("Batteries at", Table(Words("symbol"), Num("% left"), ("Battery", "Charge"))), load=("Carries", Table(Words("component"), Num("g"), ("On top of", "Weight"))), loose=("Wire off", Many(Words("pin")), "Pins, such as US1.TRIG"))),
     show=SHOW_MOVE, name=("Keep it as", Words("movement"), "A name such as Raise the bridge puts it on the Simulation tab"),
     controls=("With sliders", Many(_group(label=Field("Called", Words(), need=True), of=Field("Changes", Either({"Joints": Many(Words("joint")), "Something else": Choice({"time": "How long it takes", "push": "How hard the push is", "throw": "How hard the throw is", "lift": "How high it drops from"})}), need=True), most=("Up to", Num())))))
form("Movement", "atlas_trials", "Will it work for real?", "Runs a movement many times, each with other values for what nobody knows exactly, and says how often it works and what goes wrong first. The Will it work? panel on the Simulation tab does it too.", movement=("Movement", Words("movement"), "One you kept. Empty is the last one simulated"),
     runs=("Runs in all", Num(whole=True), "50 unless you say; 0 only lists what varies"), expect=picks("", "It must", "Such as hits() == 0 to touch nothing in the room, or end('y(base)') > 900"), only_goals=("Only goals count", Switch(), "Otherwise breaking, tipping over and going over a limit count too"),
     run=("Look at run", Num(whole=True), "One that is done: what it was given, on the Simulation tab. 0 is as drawn"), settings=("Or another movement", Table(Words(), Value(), ("Setting", "Value")), "As in Simulate movement, every setting"))
form("Movement", "set_range", "How sure is a value?", "Between what something may lie that nobody knows exactly, for when a movement is tried many times. The design stays as it is.", what=("What", Words("unsure"), "Such as grip(floor), weight(crate), BT1.charge or start(x)"),
     between=("Between", Vec("", ("Least", "Most")), "Twice the same keeps it there. Empty goes back to the usual"), why=("How you know", Words()))
form("Movement", "atlas_reality", "Real versus predicted", "Whether what your real robot did lies inside what Will it work? predicted, and what explains it if not. Fill in one number or one recording at a time. Empty compares what you gave before.", what=("What you measured", Words("real"), "went is how far it got from its start, path is its way seen from above"),
     take=("Measured", Either({"As a whole": Choice({"end": "At the end", "change": "From start to end", "highest": "At its highest", "lowest": "At its lowest", "average": "On average"}), "At a moment": Num("s")})), value=("The number", Words(), "With its unit, such as 81.2 cm"), error=("Give or take", Words(), "How far it can be off, such as 5 mm for a tape measure"),
     recording=("Or a recording", Words("measurement", file=""), "One you loaded with Compare with a real measurement, or the path of a file"), columns=picks("", "Its columns", "Only if there are more. The x and the y for a path"), align=("Line it up", Either({"By itself": Choice({"best": "Where it fits best", "as it is": "Don't move it"}), "By seconds": Num("s")})),
     scale=("Multiply it by", Num()), offset=("Add to it", Num()), movement=("Movement", Words("movement"), "Empty is the last one tried many times"), name=("Call it", Words(), "Such as tape, first drive"), remove=("Forget", Words("result"), "One you gave before"))
form("Movement", "atlas_camera", "What would a camera see?", "From a lens fixed to a part, standing still or during a simulated movement.", "component", on=pick("component", "On part", "Or the name of a board that has its own camera"), at=("Lens at", Vec("mm")), facing=("Looks along", WAY), up=("Up in the picture", WAY), angle=("Sees this wide", Num("°"), "From the camera's datasheet"), moments=("At moments", List(Num()), "Up to 4 times in seconds, with commas"), run=("Of simulation", Num(whole=True), "0 is the last"), number=("Which camera", Num(whole=True), "Only for a board that has its own"))
form("Movement", "atlas_fragments", "List what broke off", "The pieces of the last movement simulation, with size and mass. Give new names to rename some.", rename=("New names", Table(Words("fragment"), Words(), ("Piece", "New name"))))
form("Movement", "atlas_robot", "Export for robot simulators", "Files for ROS 2, Gazebo, MuJoCo and Isaac, in the export folder. The scanned room and between what every value may vary go along.", what=picks("component", "Only these"), base=("The rest hangs from", Words("component")), held=("The base", Choice({True: "Stays still", False: "Can move"})), free=picks("joint", "Joints that let go"), geared=("Joints that follow another", Table(Words("joint"), List(), ("Joint", "Follows, times")), "Such as motor_spin, -0.25"),
     name=("Called", Words()), collision=("Shapes for touching", Choice({"pieces": "Pieces, exact", "rough": "Pieces, rough", "hull": "One hull", "none": "None"})), room=("The scanned room", Choice({True: "Goes along", False: "Is left out"}), "Goes along if there is one, unless you say"))
form("Movement", "atlas_second_opinion", "Check a movement in MuJoCo", "Does a simulated movement again in another simulator, and says how far apart they end and why. A design with hundreds of joints takes hours. MuJoCo has to be on this computer: pip install mujoco.", run=("Of simulation", Num(whole=True), "0 is the last"),
     python=("Python with MuJoCo", Words(file=".exe"), "Only once, if Colosseum doesn't find it by itself"))
form("Movement", "atlas_dataset", "Save movements as a dataset", "For training robots with LeRobot, in the export folder. It has positions, speeds and what was asked of the motors, and pictures if you put cameras in.", name=("Called", Words()), runs=("Simulations", List(Num(whole=True)), "Their numbers, with commas. Empty is the last one"),
     tries=("Or so many tries", Num(whole=True), "Of the last Will it work? runs, each with other values"), task=("What the robot does", Words(), "Such as Drive to the crate"), fps=("Moments a second", Num(whole=True)),
     held_out=("Held out", Num(whole=True), "So many of the last go into a dataset of their own, to test on what was never learned"),
     cameras=("Cameras", Table(Words(), _group(on=("On part", Words("component"), "Empty stands still in the room"), at=("Lens at", Vec("mm")), looks=("Looks along", Vec("")), up=("Up in the picture", Vec("")), fov=("Sees this high", Num("°")), size=("Pixels", Vec("", ("Width", "Height")))), ("Called", "Camera")), "Drawn by MuJoCo"),
     world=("A place to try a policy", Switch(), "The robot in MuJoCo with the same observations and actions"), python=("Python with MuJoCo", Words(file=".exe"), "Only once, if Colosseum doesn't find it by itself"))

# ---- scanned room

form("Scanned room", "atlas_room", "Bring in a scanned room", "A scan of a real place from a phone, for the design to move in. Without a file it shows the room that is there.", file=("Scan", Words(file=".glb;.gltf;.obj;.ply;.stl;.zip"), "A mesh from a scanning app, best as GLB"), unit=("Its unit", Choice({"m": "Metres", "cm": "Centimetres", "mm": "Millimetres", "ft": "Feet", "in": "Inches"}), "Only if the size comes out wrong"),
     up=("Up in the file", Choice({"y": "Y", "z": "Z", "x": "X", "-y": "Y, upside down", "-z": "Z, upside down", "-x": "X, upside down"}), "Only if it lies on its side"), smooth=("As flat as", Num("mm"), "What lies this close to the floor or a wall is taken for it"), look=("Close up of", Words("thing")))
form("Scanned room", "set_thing", "What a thing weighs and is made of", _NOW + ". A scan has only shape and colour. Once you say what a thing weighs, it can be pushed.", "thing", id=pick("room_part", "Thing"), name=("Call it", Words(), "Such as chair"), mass_kg=("Weight", Num("kg")), material=("Outside of", SURFACE), friction=("Grip", Num(), "While it slides. Empty is as its material"), rest_friction=("Grip at rest", Num(), "Until it slips"), bounce=("Bounce", Num(), "0 to 1"),
     moves=("Can be pushed", Maybe()), mass_between=("It could weigh", Vec("kg", ("Least", "Most"))), guess=("Only a guess", Switch()), why=("How you know", Words()))
form("Scanned room", "place_in_room", "Where the design stands", _NOW + ".", at=("At", Vec("mm", XY), "From the corner of the scan, along the walls"), turn=("Turned", Num("°"), "Counterclockwise from above"), on=("On", Words("on_thing"), "The floor, or a thing such as a table"), scale=("Size of the scan", Num("×"), "1.02 when 1020 mm in reality measures 1000 mm in it"))
form("Scanned room", "split_thing", "Cut a thing in two", "When the scan has run two together, such as a lamp and the table under it.", "thing", id=pick("thing", "Thing"), height=("At this height", Num("mm"), "Above the floor"))
form("Scanned room", "join_things", "Make one thing of several", "When the scan has one thing in pieces.", "thing", ids=picks("thing", "Things"), name=("Call it", Words()))
form("Scanned room", "remove_room", "Take the room away", "The design then stands on an ordinary floor again.")

# ---- strength

_STRENGTH = dict(on=picks("component", "Parts", "What touches counts as glued. What you leave out holds nothing"), supports=("Held", Many(SUPPORT)), loads=("Loads", Many(LOAD)))
form("Strength", "atlas_stress", "How strong is it?", "How far it bends, how near it is to breaking, how it vibrates or when it tires. It can take many minutes.", "component", case=("A load case you kept", Words("load_case"), "Uses that instead of what is below"), **_STRENGTH, kind=("What happens", KIND_OF_LOAD), mesh=("Detail", MESH), layers=("Printed layers", LAYERS, ">Z unless you say; none if it wasn't printed"), gap=("Touches within", Num("mm")),
     sweep=("Shaken at one frequency after another", SWEEP), random=("Shaken at random", RANDOM), modes=("Natural frequencies to find", Num(whole=True), "0 finds the usual number"), blocks=("Load cycles", BLOCKS), trace=("Cycles from a simulation", TRACE), show=("Picture of", Words("stress_view"), "stress, safety, deflection or mode 1"), angle=("Seen from", Words("angle")))
form("Strength", "add_load_case", "Keep a load case", "Asked again whenever the design changes, and listed with the checks when it isn't met.", "component", name=("Name", Words("load_case")), **_STRENGTH, needs=("It has to have", _group(safety=("Safety factor of at least", Num()), deflection=("Bends at most", Num("mm")), buckling=("Buckles at, at least", Num("× the loads")), frequency=("Lowest frequency at least", Num("Hz")), life=("Lasts at least", Num("times")))),
     kind=("What happens", KIND_OF_LOAD), why=("Why", Words()), options=("More", _group(mesh=("Detail", MESH), gap=("Touches within", Num("mm")), layers=("Printed layers", LAYERS), modes=("Natural frequencies", Num(whole=True)), sweep=("Shaken at one frequency after another", SWEEP), random=("Shaken at random", RANDOM), blocks=("Load cycles", BLOCKS), trace=("Cycles from a simulation", TRACE))))
form("Strength", "remove_load_case", "Delete a load case", "", name=pick("load_case", "Load case"))
form("Strength", "atlas_load_cases", "How do the load cases stand?", "Which are met, missed, out of date or not worked out yet.")

# ---- circuit

_GRID = Vec("squares", XY)
form("Circuit", "add_symbol", "Add a part to the circuit", "At an exact place. The Device button shows them with pictures.", minor=True, type=("Which", Words("device")), at=("At", _GRID), ref=("Called", Words()), props=VALUES("", "Values"), rot=("Turned", Num("°", whole=True)), mirror=("Mirrored", Switch()))
form("Circuit", "define_device", "New device from a datasheet", "For a part the library doesn't have. Importing it from KiCad is quicker if it is there.", type=("Short name", Words(), "Such as DRV8833"), title=("What it is", Words()), pins=("Pins", Many(_PINS)), ref=("Letter on the schematic", Words()), props=VALUES("limit", "Limits and values", "v_min, v_max and v_abs_max for a powered part"), units=("Units", Table(Words(), Words(), ("Value", "Unit"))), model=MODEL,
     footprint=("Package", Either({"By name": Words("footprint")})), source=("Datasheet link", Words()), origin=("Came from", Words()), drawn=("How it is drawn", Data()), assumed=("Assumed values", VALUES()[1]), board=("Programs for it", Data()))
form("Circuit", "set_behaviour", "Limits and behaviour of a kind of device", "For one this design has, such as an imported one. Its pins and package stay.", "symbol", type=("Which", Words("own_device")), props=VALUES("limit", "Limits and values", "From the datasheet"), model=Field(MODEL.label, MODEL.kind, MODEL.hint, empty=[]), units=("Units", Table(Words(), Words(), ("Value", "Unit"))), source=("Datasheet link", Words()))
form("Circuit", "set_props", "Set a part's values", "4k7, 100n and 10u work too. The Selected panel shows the usual ones.", "symbol", ref=pick("symbol", "Part"), props=VALUES("prop"))
form("Circuit", "set_limits", "Set values from the datasheet", "Keeps the page they come from, so your library can remember them.", "symbol", ref=pick("symbol", "Part"), props=VALUES("prop"), source=("Datasheet and page", Words(), "A link, and the page"))
form("Circuit", "atlas_limits", "Remembered datasheet limits", "What your library keeps by part number. Leave it all empty to see which parts here have some.", remember=("Keep the limits of", Words("symbol")), source=("From", Words(), "A link, and the page"), props=picks("prop", "Only these values"), replace=("The kept ones were wrong", Switch()), forget=("Forget a part number", Words()))
form("Circuit", "use_remembered_limits", "Use remembered limits", "Gives a part what your library knows about its part number.", "symbol", ref=pick("symbol", "Part"), props=picks("prop", "Only these values"))
form("Circuit", "set_spice_model", "Use the maker's SPICE model", "Paste the .model or .subckt text. Empty goes back to Colosseum's own.", "symbol", ref=pick("symbol", "Part"), model=("Model", Words(long=True)), pins=("Pins, in the model's order", Many(Words("pin_name")), "Only if the names differ"))
form("Circuit", "mark_unused", "Leave a pin unconnected on purpose", "The rules stop asking about it.", "symbol", pin=("Pin", Words("pin")), unused=("It is meant to be", Switch(True)))
form("Circuit", "move_symbol", "Move a part to an exact place", "Wires stay connected.", minor=True, ref=pick("symbol", "Part"), at=("To", _GRID), rot=("Turned", Num("°", whole=True)), mirror=("Mirrored", Maybe()))
form("Circuit", "rename_symbol", "Rename a part", "", minor=True, ref=pick("symbol", "Part"), to=("New name", Words()))
form("Circuit", "delete_symbol", "Delete a part from the circuit", "The wires on its pins go too.", minor=True, ref=pick("symbol", "Part"))
form("Circuit", "connect", "Connect two pins", "By name. The Wire button does this by clicking.", a=("From", Words("pin")), b=("To", Words("pin")), id=("Called", Words()), via=("Corners", Many(_GRID)), awg=("Gauge", Num("AWG", whole=True)), color=("Colour", Words("colour")))
form("Circuit", "branch", "Tee off a wire", "Puts a dot on it, and wires that to something.", "wire", wire=pick("wire", "Wire"), at=("At", _GRID), to=("To", Words("pin")))
form("Circuit", "add_junction", "Wiring dot", "One dot wired to several pins.", at=("At", _GRID), id=("Called", Words()), to=picks("pin", "Wired to"))
form("Circuit", "disconnect", "Delete wires", "", minor=True, wire=picks("wire", "Wires"))
form("Circuit", "add_label", "Name a net", "Everything with the same name is connected.", net=("Net", Words("net")), at=("At", _GRID), kind=("Kind", Choice({"ground": "Ground", "power": "Power", "signal": "Signal"})), rot=("Turned", Num("°", whole=True)), to=("Wired to", Words("pin")), id=("Called", Words()))
form("Circuit", "move_label", "Move a net name to an exact place", "", minor=True, id=pick("label", "Label"), at=("To", _GRID), rot=("Turned", Num("°", whole=True)))
form("Circuit", "set_label", "Change which net a label names", "", minor=True, id=pick("label", "Label"), net=("Net", Words("net")))
form("Circuit", "delete_label", "Delete a net name", "", minor=True, id=pick("label", "Label"))
form("Circuit", "arrange", "Tidy the schematic", "Moves and turns parts so that wires are short. No connection changes.", refs=picks("symbol", "Only these"))
form("Circuit", "atlas_solve", "Table of voltages and currents", "Everywhere in the circuit, with nothing moving.")

# ---- simulating the circuit

form("Simulate the circuit", "atlas_simulate", "Over time, every setting", "The Simulate button has the usual settings; here you can also change switches, pins and supplies during the run.", seconds=("How long", Num("s")), start=("Starts", Choice({"off": "Being switched on", "settled": "Already running"})), drive=("Changes during the run", DRIVE, "Such as SW1, changing at 0: open, 0.01: closed"), show=SHOW)
form("Simulate the circuit", "atlas_frequency", "How much of a signal gets through", "Filters and amplifiers, from a low to a high frequency.", source=("Signal from", Words("symbol")), low=("From", Num("Hz")), high=("To", Num("Hz")), show=SHOW)
form("Simulate the circuit", "atlas_analyse", "Sweeps, spread, noise and more, every setting", "The Simulate button has the usual ones. Here each takes all its options.", kind=("What", Choice({"life": "How long a battery lasts", "sweep": "Change one part or the temperature", "spread": "Real parts are never exact", "sensitivity": "Which parts matter most", "spectrum": "Harmonics and distortion", "noise": "Noise", "transfer": "Gain and resistance", "poles": "Ringing and stability", "truth": "Truth table"})),
     options=("Options", _group(show=SHOW, part=("Part to change", Words("symbol"), "R1, Q1.beta, PS1 or temperature"), low=("From", Num()), high=("To", Num()), points=("Steps", Num(whole=True)), values=("Or these values", List()), also=("And for each of", _group(part=Field("Part", Words("symbol"), need=True), values=Field("Values", List(), need=True))), tolerance=("Off by up to", Table(Words("symbol"), Num("0.05 is 5 %"), ("R, C or a part", "Share"))), runs=("Random builds", Num(whole=True)),
                                read=("Read its", Choice({k: k.replace("_", " ").capitalize() for k in ("min", "max", "mean", "rms", "end", "swing", "hz", "duty", "peak_db", "low_cut_hz", "high_cut_hz")})), seconds=("Run it for", Num("s")), start=("Starts", Choice({"off": "Being switched on", "settled": "Already running"})), drive=("Changes during the run", DRIVE), source=("Signal from", Words("symbol")), out=("Read at", Words("pin")), hz=("Main frequency", Num("Hz")), cycles=("Cycles", Num(whole=True)), wait=("Wait first", Num("s")),
                                ohms=("For a noise figure", Num("Ω")), battery=("Battery", Words("symbol")), amps=("Average current", Num("A"), "Empty takes what the circuit draws all the time"), inputs=("Inputs", Many(Words("pin"))))))
form("Simulate the circuit", "atlas_faults", "What if something breaks?", "Runs the same simulation again and again, each time with one thing broken. The design doesn't change.", seconds=("How long", Num("s")), movement=("The assembly too, not only the circuit", Switch()), kinds=("Try the usual", Many(Choice({"power": "Power that dips or drops out", "wires": "Wires that come loose", "motors": "Motors that seize"}))),
     broken=("Or only these", Many(Either({"Comes loose": _group(open=Field("What", Words("wire"), "A wire, a pin or a part", need=True), **(_when := {"from": ("From", Num("s")), "to": ("To", Num("s"))})), "Short circuit": _group(short=Field("Between", Many(Words("pin")), "One part, or two pins", need=True), **_when), "Supply dips": _group(dip=Field("Supply", Words("symbol"), need=True), volts=("To", Num("V")), **_when),
                                                "Weak supply": _group(weak=Field("Supply", Words("symbol"), need=True), ohms=("Resistance in it", Num("Ω")), **_when), "Stuck": _group(stuck=Field("Motor or joint", Words("symbol"), need=True), **_when)}))),
     expect=picks("", "Has to go on working", "Such as lowest('V(5V)') > 4.5"), settings=("Settings of the simulation", Table(Words(), Value(), ("Setting", "Value"))), most=("At most", Num("tries", whole=True)))
form("Simulate the circuit", "atlas_read", "Read exact numbers from a simulation", "Without running it again: the value at a moment, or between two, with a graph.", what=picks("motion", "What", "A net, V(a, b), I(R1), a joint, gap(a, b) or speed(lid)"), run=("Simulation", Num(whole=True), "Its number; 0 is the last"), compare=("Beside simulations", List(Num(whole=True)), "Their numbers, with commas"), at=("At moments", List(Num()), "Seconds, with commas"), between=("Only between", Vec("s", ("Start", "End"))), level=("When does it pass", Num()), of_faults=("One where something was broken", Switch()), of_test=("One of this code test", Words("code_test")), of_trial=("One of the runs with varied values", Num(whole=True), "Its number. Those that failed and 0, as drawn, are kept"))
form("Simulate the circuit", "atlas_runs", "List the simulations", "The numbers to use when you read or compare them.", wait=("Wait for one that is running", Num("s")))
form("Simulate the circuit", "atlas_measured", "Compare with a real measurement", "Lays a file from an oscilloscope, logger or phone over a simulation, and can look for the values that make them match.", file=("File", Words(file=".csv;.tsv;.txt;.log")), name=("Kept as", Words("measurement"), "Give only this to use one you loaded before"), compare=("Lay it over", Words("motion"), "Such as V(OUT) or a joint"), run=("Of simulation", Num(whole=True), "0 is the last"), column=("Column", Words()),
     align=("Line them up", Either({"By itself": Choice({"best": "Where they fit best", "as it is": "Don't move it"}), "By seconds": Num("s")})), level=("Or where both pass", Num()), rising=("Going up", Switch(True)), offset=("Add to the measurement", Num()), scale=("Multiply it by", Num()), fit=("Find these values", Table(Words(), Vec("", ("From", "To")), ("What", "Between")), "Such as R1.ohms or elbow.friction. It can take long"), tries=("At most", Num("tries", whole=True)),
     time=("Column with the time", Words()), every=("Or seconds between rows", Num("s")), units=("Units", Table(Words(), Words(), ("Column", "Unit"))), separator=("Between columns", Words()), decimal=("Decimal mark", Words()))

# ---- board

_LAYER = Words("layer")
form("Board", "set_board", "Board size, layers and rules", _NOW + ".", size=("Size", Vec("mm", ("Width", "Height"))), outline=("Or an outline", Either({"Its own shape": Many(Vec("mm", XY)), "A ready one": Choice({"arduino_uno": "Arduino Uno shield"})})), holes=("Holes", Many(_group(at=Field("At", Vec("mm", XY), need=True), d=Field("Diameter", Num("mm"), need=True)))), thickness=("Thickness", Num("mm")), layers=("Copper layers", Choice({2: "2", 4: "4", 6: "6"})),
     pours=Field("Filled with copper", Many(_group(net=Field("Net", Words("net"), need=True), layer=Field("Layer", _LAYER, need=True)))), rules=("Smallest sizes", _group(**{k: (v, Num("mm")) for k, v in (("clearance", "Gap between copper"), ("track", "Track"), ("min_track", "Thinnest track"), ("via", "Via"), ("via_drill", "Hole in a via"), ("annular", "Ring round a hole"), ("edge", "To the board's edge"), ("grid", "Grid"), ("pour_clearance", "Gap round filled copper"))})),
     made=("Made", Choice({"home": "Etched at home", "factory": "By a factory"})), assembled=("A factory solders it", Maybe()), stackup=("Layer thicknesses", Either({"The usual": Fixed("usual"), "My own": _group(copper=Field("Copper", List(Num()), "mm, from the top down", need=True), gaps=Field("Between them", List(Num()), "mm", need=True))})))
form("Board", "atlas_place", "Place the parts by itself", "Looks for places with short wires. Route the board again afterwards.", refs=picks("symbol", "Parts to move", "Empty moves those on the board; all takes every part that belongs there"), fixed=picks("symbol", "These stay"), edge=picks("symbol", "At the edge", "Or the word connectors"), both_sides=("Underneath too", Switch()), fresh=("Forget where they are now", Switch()), tries=("Tries", Num(whole=True)), seed=("Another try", Num(whole=True), "A different number gives a different answer"))
form("Board", "place_part", "Put a part at an exact place", "Its tracks have to be made again if it moves.", "symbol", ref=pick("symbol", "Part"), at=("At", Vec("mm", XY)), rot=("Turned", Num("°", whole=True)), side=("Side", Choice({"top": "Top", "bottom": "Bottom"})))
form("Board", "place_parts", "Put many parts at exact places", "One row for each.", parts=("Parts", Table(Words("symbol"), _group(at=Field("At", Vec("mm", XY), need=True), rot=("Turned", Num("°", whole=True)), side=("Side", Choice({"top": "Top", "bottom": "Bottom"}))), ("Part", "Where"))))
form("Board", "unplace_part", "Take a part off the board", "It stays in the circuit.", "symbol", ref=pick("symbol", "Part"))
form("Board", "set_footprint", "Choose another package", "", "symbol", ref=pick("symbol", "Part"), footprint=("Package", Words("footprint"), "Such as R_0805 or PinHeader_1x04"))
form("Board", "autoroute", "Route the board", "Widths follow the current each net carries, unless you give them.", widths=("Track widths", Table(Words("net"), Num("mm"), ("Net", "Width"))))
form("Board", "clear_tracks", "Remove tracks", "All of them, or those of one net.", net=("Only net", Words("net")))
form("Board", "add_track", "Track through exact points", "", minor=True, net=("Net", Words("net")), pts=("Points", Many(Vec("mm", XY))), layer=("Layer", _LAYER), w=("Width", Num("mm")), id=("Called", Words()))
form("Board", "add_via", "Via at an exact place", "Joins every copper layer.", net=("Net", Words("net")), at=("At", Vec("mm", XY)), layers=("Layers", Many(_LAYER), "Leave empty; a via always goes right through"))
form("Board", "delete_track", "Delete a track or via", "", minor=True, id=pick("track", "Track"))
form("Board", "set_sourcing", "Which part to buy", "Only what you read on the supplier's page. A price needs its currency, date and page.", "symbol", refs=picks("symbol", "Parts", "Several if they are the same"), mpn=("Maker's part number", Words()), manufacturer=("Maker", Words()), supplier=("Supplier", Words()), order_number=("Order number", Words(), "Such as C17414 at LCSC"), unit_price=("Price each", Num()), currency=("Currency", Words(), "USD"), price_date=("Read on", Words(), "2026-01-31"), price_source=("On page", Words()),
     fitted=("Goes on the board", Choice({True: "Yes", False: "No, bare pads"})), turn=("Turned in the factory's file", Num("°")), forget=("Clear what was there", Switch()))
form("Board", "set_fast_nets", "What fast signals need", "For USB, Ethernet, a memory bus and the like. The numbers are in the standard or the chip's datasheet.", name=pick("fast", "Called"), nets=picks("pin", "Single signals", "A net, or any pin on it"), pairs=("Pairs", Many(List(Words("pin"))), "The two of each, with a comma"), ohms=("Each single one", Num("Ω")), pair_ohms=("Each pair", Num("Ω"), "90 for USB"), tolerance=("May be off by", Num("%"), "10 unless you say"),
     skew=("Pair differs by", Num("mm"), "At most, between its two tracks"), match=("All differ by", Num("mm"), "At most, between the shortest and the longest"), longest=("Longest", Num("mm"), "No track may be longer"), loose=("Skip at ends", Num("mm"), "2 unless you say. This much at each end isn't judged"))
form("Board", "delete_fast_nets", "Forget what fast signals need", "", name=pick("fast", "Called"))
form("Board", "set_crosstalk", "What switches, and what is easily disturbed", "A signal that switches puts part of itself on the tracks beside it. Every net beside one with a swing and a rise time is checked.", nets=("Nets", Many(Words("pin")), "A net, or any pin on it"), swing=("Swings by", Num("V"), "Between low and high"), rise=("Rises in", Num("ns"), "The quickest rise or fall in the datasheet of the chip that drives it"), noise=("Can bear", Num("mV"), "A tenth of the swing unless you say"), matched=("Ends are matched", Switch(), "Both have a resistor of the track's impedance"))
form("Board", "delete_crosstalk", "Forget how a net switches", "", net=pick("switching", "Net"))
form("Board", "set_laminate", "What the board is made of", "The dielectric constant decides how wide a fast track has to be.", er=("Dielectric", Num(), "Its constant, from the factory's stack-up sheet, at about 1 GHz. 4.3 unless you say"), source=("Read in", Words()))
form("Board", "set_supply", "What a supply needs", "How much may be lost in the copper, and how steady it has to stay when a chip suddenly takes more.", net=("Supply", Words("pin"), "The net, or any pin on it"), drop=("May lose", Num("%"), "There and back"), source=("Fed by", Words("pin")), loads=("Takes at most", Table(Words("pin"), Num("A"), ("Pin", "Current")), "Empty takes the currents of the solved circuit"), ground=("Ground", Words("net"), "GND unless you say"), volts=("Voltage", Num("V"), "If the circuit doesn't tell"),
     ripple=("May move by", Num("%")), step=("Sudden extra", Num("A"), "What a chip suddenly takes more"), at=("At", Words("pin"), "The pin that takes it"), reacts=("Source reacts to", Num("kHz"), "50 unless you say. Above it, only the capacitors help"), upto=("Look up to", Num("MHz"), "20 unless you say"), caps=("Capacitors, from their datasheets", Table(Words("symbol"), _group(esr=("Resistance", Num("Ω")), esl=("Inductance", Num("H")), farads=("Left at this voltage", Num("F"))), ("Part", "Its values"))))
form("Board", "delete_supply", "Forget what a supply needs", "", net=pick("supply", "Supply"))
form("Board", "atlas_signals", "Measure fast tracks and supplies", "Lengths, delays, impedance, lost voltage, steadiness and crosstalk, for what you asked of them. Give ohms to hear how wide a track has to be.", ohms=("Width for", Num("Ω")), layer=("On", _LAYER), gap=("Gap in a pair", Num("mm"), "0 for a single track"))
form("Board", "atlas_kicad", "The board in KiCad", "KiCad checks the board as a second opinion, and makes the factory's files once its check passed. It has to be installed.", do=("Do", Choice({"check": "Check the board", "factory": "Make factory files", "write": "Write a project", "look": "Show last check"})))
form("Board", "layout_from_kicad", "Take a layout back from KiCad", "For a board that began here and was finished in KiCad. Nothing changes if something would be lost.", file=("Board file", Words(file=".kicad_pcb")), keep_in_kicad=("KiCad's file stays the real layout", Switch(), "For what can't be drawn here, such as eight layers or buried vias"))
form("Board", "detach_kicad", "Leave KiCad's layout", "The board drawn here is the real one again.")
form("Board", "approve_alternate", "Allow another part in its place", "For when the one to order isn't there. It ends when the part's value or package changes.", "symbol", refs=picks("symbol", "Parts", "Several if they are the same"), mpn=("Its maker's part number", Words()), manufacturer=("Maker", Words()), why=("What you compared", Words(), "Such as the value, rating and package in both datasheets"), remove=("Don't allow it any more", Switch()))
form("Board", "board_cost", "What do the parts cost?", "From the prices you gave. Changes nothing.", boards=("Boards", Num(whole=True)))

# ---- wires

_WIRE = "W4, BT1.+~J1.1, or a bundle"
form("Wires", "atlas_harness", "Lay the wires in the model", "Finds their way round the parts, and how long to cut them. Leave the wires empty to see how they stand.", route=picks("wire", "Wires to lay", "* for all, " + _WIRE), names=picks("component", "Look closely at"), angle=("Seen from", Words("angle")))
form("Wires", "place_wire_end", "Where does a wire end in the model?", "For a part that isn't on the circuit board, such as a motor or battery. Give only the pin to forget what was said.", "component", "symbol", end=("Part or pin", Words("pin"), "M1, or M1.+"), component=pick("component", "On part"), connector=("At connector", Words("own_connector")), at=("Or at", Vec("mm"), "In the part's own axes"), out=("Leaves towards", WAY), strip_mm=("Strip", Num("mm")), terminal=("End piece", Words(), "Such as ring M4"))
form("Wires", "set_wire_path", "Pass a wire through places", "In order, from its first pin to its second. No places lifts it.", "wire", wire=("Wire", Words("wire"), _WIRE), through=Field("Through", WAYPOINTS, empty=[]), exact=("Straight from one to the next", Switch()), length_mm=("Cut it to", Num("mm")))
form("Wires", "bundle_wires", "Tie wires together", "They run as one bundle with a branch to each pin. No wires unties it.", name=("Bundle", Words("bundle")), wires=Field("Wires", Many(Words("wire")), empty=[]), through=("Through", WAYPOINTS))
form("Wires", "clear_wire_path", "Forget how wires were laid", "Where their ends are is kept.", wires=picks("wire", "Wires", "* for all"))
form("Wires", "set_harness", "How wires are laid", _NOW + ". Lay the wires again afterwards.", board=("The circuit board is", Words("component"), "Only if it is there more than once"), slack_percent=("Extra length", Num("%")), slack_mm=("And", Num("mm")), clearance_mm=("Room to the parts", Num("mm")), bend=("Tightest bend", Num("× its width")), bend_moving=("Where a joint moves it", Num("× its width")), od=("Width over the insulation", Table(Words(), Num("mm"), ("Gauge", "Width"))))
form("Wires", "set_wire", "Gauge, colour and length of a wire", _NOW + ".", "wire", wire=pick("wire", "Wire"), awg=("Gauge", Num("AWG", whole=True)), color=("Colour", Words("colour")), length_mm=("Length", Num("mm"), "Used for the voltage it loses"), via=("Corners on the schematic", Many(_GRID)))
form("Wires", "place_module", "Move a part in the wiring picture", "", minor=True, ref=pick("symbol", "Part"), at=("To", Vec("mm", XY)), rot=("Turned", Num("°", whole=True)))

# ---- programs and chips

form("Programs and chips", "set_code", "Put a program on a board", "The Program button opens the whole program to edit. This takes files you already have.", "symbol", ref=pick("symbol", "Board"), files=("Files", Table(Words("code_file"), Words(long=True), ("File", "Text")), "Such as main.ino"))
form("Programs and chips", "edit_code", "Replace a piece of a program", "The old text has to be there exactly once.", minor=True, ref=pick("symbol", "Board"), file=("File", Words("code_file")), old=("Old text", Words(long=True)), new=("New text", Words(long=True)))
form("Programs and chips", "set_code_time", "Say how long a program thinks", "Python on a Raspberry Pi or Jetson works things out in no time in a simulation. Give the time of what is slow on the real board, such as asking an AI model.", "symbol", ref=pick("symbol", "Board"), function=("Function", Words(), "Its name in the program"), seconds=("Takes", Num("s"), "Each time it is called. 0 takes it off again"))
form("Programs and chips", "delete_code", "Delete a program", "All of it, or one file.", "symbol", ref=pick("symbol", "Board"), file=("Only file", Words("code_file")))
form("Programs and chips", "set_code_test", "Write a code test", "Steps on lines of their own, such as SW1 = closed, wait 50 ms, check A1.D9 = high. New test in the Code tests panel starts you off with an example.", name=("Name", Words("code_test")), test=("Test", Words(long=True)), why=("Why", Words()))
form("Programs and chips", "atlas_tests", "Run the code tests", "Your program, circuit and movement run together, and each test says what it found.", names=picks("code_test", "Only these"), run=("Run", Choice({"changed": "Those that haven't passed on this design", "all": "All of them", "none": "Nothing, only say how they stand"})))
form("Programs and chips", "delete_code_test", "Delete a code test", "", name=pick("code_test", "Test"))
form("Programs and chips", "set_drive", "Set up real drives", "A second Arduino Uno on the robot measures while it drives by itself. This writes its program from its wiring, so do it again when that changes.", robot=("Board that drives", Words("symbol")), gauge=("Board that measures", Words("symbol")), go=("Motors run while this is high", Words("pin"), "Such as A1.D9. Wire it to the board that measures"), base=pick("component", "Part whose way counts"), stop=("Letter that stops it", Words(), "s unless you say"), front=("Drives towards", Vec(""), "Along that part's own axes"), wheel_mm=("Wheel diameter", Num("mm"), "Measured on the real one. 0 takes it from the model"), track_mm=("Between the wheels' middles", Num("mm"), "0 takes it from the model"))
form("Programs and chips", "require_drives", "How many real drives are needed", "Five of each movement unless you say otherwise. One on another floor, with a weak battery, a load or a sensor's wire off can need fewer.", movement=("Movement", Words("movement")), times=("Drives that must pass", Num(whole=True), "0 if it isn't driven for real"))
form("Programs and chips", "remove_drive", "Forget real drives", "The program of the board that measures stays.", minor=True)
form("Programs and chips", "atlas_pins", "Write the pins file for the code", "Pin numbers from the schematic, for Arduino or Raspberry Pi, in the export folder.")
form("Programs and chips", "design_chip", "Chip from Verilog", "The Chip tab has room to write it. This takes text you already have.", name=pick("chip", "Chip"), verilog=("Verilog", Words(long=True)), top=("Main module", Words(), "Only if there are several"), test=("Test", Words(long=True)), volts=("Supply", Num("V"), "3.3 unless you say"), amps=("Draws", Num("A"), "0.001 unless you say"))
form("Programs and chips", "set_chip_test", "Change a chip's test", "", name=pick("chip", "Chip"), test=("Test", Words(long=True)))
form("Programs and chips", "set_fpga", "Which FPGA a chip goes into", "Take the pins from the board's own documents. A wrong one can damage the board.", name=pick("chip", "Chip"), part=Field("FPGA", Words(), "Its full name, such as iCE40UP5K-SG48 or LFE5U-25F-6BG256C. Empty takes it away", empty=""), pins=("Pins", Table(Words(), Words(), ("On the chip", "On the FPGA"))), mhz=("Clocks run at", Table(Words(), Num("MHz"), ("Clock", "Speed"))), io=("ECP5 pin type", Words(), "LVCMOS33 unless you say"), source=("Pins read in", Words()))
form("Programs and chips", "atlas_fpga", "Build a chip for its FPGA", "Places and routes it, says how fast it runs, and makes the bitstream if all is well.", name=pick("chip", "Chip"), build=("Build it now", Switch(True), "Off only says how the last one stands"))
form("Programs and chips", "set_silicon", "Lay a chip out as silicon", "In SkyWater's open 130 nm process. This says what you want; the next form does it.", name=pick("chip", "Chip"), mhz=("Clock runs at", Num("MHz"), "0 takes this away again"), density=("Filled with cells", Num("%"), "40 unless you say"), die=("Or this size", Vec("µm", ("Width", "Height")), "At least 80 each"))
form("Programs and chips", "atlas_silicon", "Make the silicon layout", "Takes minutes. It checks the factory's rules, the wiring and the speed, but it isn't the factory's sign-off.", name=pick("chip", "Chip"), build=("Do it now", Switch(True), "Off only says how the last one stands"))
form("Programs and chips", "delete_chip", "Delete a chip", "", name=pick("chip", "Chip"))

# ---- rules and goals

form("Rules and goals", "add_assert", "Add your own rule", "Checked with all the others, after every change.", id=("Name", Words("assert")), expect=("What has to hold", Words(), "Such as mass('*') < 500, gap('lid','uno') > 1, 4.75 <= V('U1.VCC') <= 5.25"), why=("Why", Words()))
form("Rules and goals", "remove_assert", "Delete a rule of yours", "", id=pick("assert", "Rule"))
form("Rules and goals", "set_rule", "Change a built-in rule", "Turn it off, make it stricter or change its limits.", rule=("Rule", Words("rule")), severity=("Counts as", Choice({"error": "Problem", "warning": "Warning", "off": "Off"})), limits=VALUES("rule_limit", "Limits"))
form("Rules and goals", "atlas_rules", "List every built-in rule", "With what each checks and its limits.")
form("Rules and goals", "waive", "Accept a finding", "Say why. An empty reason takes it back.", finding=("Finding", Words("finding")), reason=Field("Why", Words(), empty=""))
form("Rules and goals", "add_contact", "These are meant to touch", "Such as a hook and its catch, or a foot and the floor. They may then meet as things move, and what is hit behind them is still found.", id=("Name", Words("contact")), a=("This", Words("touches")), b=("And this", Words("touches")), why=("What the contact is for", Words()), parts=("Every one of these parts", Switch(), "Then both are names of parts, not of single components"), stop=("Also after moving", Switch(), "Such as a lid that swings onto its stop. Otherwise it counts only where they are against each other as they stand"))
form("Rules and goals", "remove_contact", "These aren't meant to touch", "", id=pick("contact", "Contact"))
form("Rules and goals", "add_goal", "Say what a simulation has to show", "Judged each time that simulation runs again.", id=("Name", Words("goal")), expect=("What has to hold", Words(), "Such as end('elbow') > 80 or highest('V(OUT)') < 5.25"), why=("Why", Words()), run=("Of simulation", Num(whole=True), "0 is the last"))
form("Rules and goals", "remove_goal", "Delete a goal", "", id=pick("goal", "Goal"))
form("Rules and goals", "set_release_needs", "Say what a release takes", "Besides every check. A release keeps what was asked when it was made.", approvals=("How many people approve", Num(whole=True)), independent=("Somebody else than its maker", Maybe()), bench=("Code tests on a real board too", Maybe()), accepted_days=("An accepted finding counts for", Num("days", whole=True), "0 is for as long as it gets no worse"), changes=("Every difference in an agreed change", Maybe()))
form("Rules and goals", "atlas_goals", "How do the goals stand?", "", simulate=("Run again what is out of date", Switch()))

# ---- library

form("Library", "atlas_designs", "Find a proven design", "Structures, mechanisms and circuits you can put in. Give a name to read all about one.", search=("What for", Words(), "Such as hold a motor, or step 12 V down to 5 V"), kind=("Kind", Choice({"structure": "Structure", "mechanism": "Mechanism", "circuit": "Circuit", "design": "Whole design"})), name=("Everything about", Words("design")), values=("Settings to try", VALUES()[1]), verify=("Check it again with these settings", Switch()))
form("Library", "insert_design", "Put a proven design in", "It goes beside what is there unless you say where.", name=pick("design", "Design"), prefix=("In front of every name", Words()), values=VALUES("", "Settings", "A number, or '=board_w + 4'"), at=("At", Vec("mm")), rot=("Turned", Vec("°")), place=("On the schematic at", _GRID), nets=("Its open nets connect to", Table(Words(), Words("pin"), ("Its net", "Here"))), join=("Or fix it by connectors", Table(Words(), Words("connector"), ("Its connector", "Here"))))
form("Library", "atlas_save_design", "Keep this in your library", "All of this design or a piece of it, for your next ones.", name=("Name", Words()), does=picks("", "What it is for", "Words you would search with"), take=picks("component", "Only these"), title=("Title", Words()), about=("About it", Words()), avoid=("Not for", Words()), params=("What can be set", Table(Words("dimension"), Either({"Between": Vec("", ("Least", "Most"))}), ("Setting", "How far"))),
     checks=("What has to hold", Many(_group(says=Field("In words", Words(), need=True), expect=Field("Rule", Words(), "Such as abs(V('OUT') - 5) < 0.1", need=True)))), source=("Where it comes from", Many(Data())), replace=("Replace the one with this name", Switch()))
form("Library", "atlas_import", "Import a part or STEP file", "From KiCad's library or files, or the solids of a STEP file from any CAD program.", file=("File", Words(file=".step;.stp;.kicad_sym;.kicad_sch")), part=("Part", Words(), "Library:Name, or which solids of a STEP file. Empty takes or lists all"), footprint=("Package", Words()), height=("Height", Num("mm")), search=("Search in the file", Words()))
form("Library", "import_design", "Fill this design from KiCad", "Only while it is empty. File, Import design makes a new one.", file=("File", Words(file=".kicad_pro;.kicad_sch;.kicad_pcb")), board=("The board too", Switch(True)))

# ---- notes and copies

form("Notes and copies", "atlas_notes", "Notes on this design", "The assistant starts every chat with them. Leave it all empty to read them.", add=("New note", Words()), kind=("It was", Choice({"tried": "Tried", "decided": "Decided", "learned": "Learned", "wants": "What I want", "open": "Still to do"})), about=picks("anything", "About"), run=("Shown by simulation", Num(whole=True)), search=("Search", Words()), remove=("Delete numbers", List(Num(whole=True)), "With commas"))
form("Notes and copies", "atlas_search", "Search everything", "The design, programs, datasheets in its folder, simulations, notes and chats.", search=("For", Words()), places=("Only in", Many(Choice({k: k.capitalize() for k in ("design", "code", "datasheets", "runs", "notes", "chats", "versions", "library")}))), most=("At most", Num(whole=True)), read=("Read a page", Words(), "Such as drv8833.pdf, page 5"))
form("Notes and copies", "atlas_draft", "Scratch copies", "The assistant can try things in a copy while your design stays as it is. Here you can compare a copy, bring it over or drop it.", action=("Do", Choice({"list": "List them", "start": "Start one", "use": "Let the assistant work in", "leave": "Let the assistant work here again", "compare": "Say what is different in", "bring": "Bring over", "drop": "Throw away"})), name=("Copy", Words("draft")), why=("Why", Words()))
form("Notes and copies", "dismiss_import_notes", "Hide the import notes", "", minor=True)

# ---- what has no form, because something else does it

BUTTONS = {     # tool: the button that does the same
    "atlas_get": "atlas.script", "atlas_library": "atlas.add_device", "atlas_import_design": "atlas.import_design", "atlas_check": "atlas.open_checks", "atlas_code": "atlas.program", "atlas_chip": "atlas.chip_run", "atlas_board": "atlas.board_upload", "atlas_drive": "atlas.drive_start", "atlas_jobs": "atlas.form_stop",
    "atlas_render": "atlas.frame", "atlas_sketch": "atlas.pad", "atlas_look": "atlas.look", "atlas_show": "atlas.hide", "atlas_undo": "atlas.undo", "atlas_history": "atlas.history", "atlas_restore": "atlas.version_restore", "atlas_name_version": "atlas.version_name", "atlas_release": "atlas.release_make", "atlas_change": "atlas.change_new",
    "atlas_apply": "atlas.form_run", "atlas_start": "atlas.form_run", "atlas_commands": "atlas.find", "atlas_guide": "atlas.find", "atlas_screen": "atlas.chat_picture"}
THROUGH = {     # a command that only carries what a tool worked out: that tool's form
    "store_harness": "atlas_harness", "add_step": "atlas_import", "store_room": "atlas_room"}
INSIDE = {"atlas_insert": "insert_design"}      # a tool that is a command with a check after it


# ---- filling in

def everything():
    """Load all that adds commands, so that none is missed."""
    from . import code_tests, drives, goals, harness, importers, release, reuse, rules, trials  # noqa: F401
    from .elec import arrange, board, chips, place, programs, sourcing, spice  # noqa: F401
    from .mech import commands, gears, loads, meshed, room, stack, surroundings, wired  # noqa: F401
    rules.all_rules()


def _defaults(f: Form) -> dict:
    fn = COMMANDS.get(f.name)
    return {k: p.default for k, p in inspect.signature(fn).parameters.items() if p.default is not p.empty} if fn else TOOL_DEFAULTS.get(f.name, {})


TOOL_DEFAULTS = {   # as in agent/server.py, which the window doesn't load; a test keeps them the same
    "atlas_advise": {"area": 100, "span": 200, "wall": 0}, "atlas_drawing": {"paper": "A4", "projection": "first"}, "atlas_inspection": {"paper": "A4", "projection": "first"}, "atlas_measure": {"a": "*"}, "atlas_motion": {"lift": 0, "damage": True, "drops": 1, "land": "as it is", "circuit": True}, "atlas_camera": {"angle": 60, "run": 0, "number": 0},
    "atlas_robot": {"collision": "pieces"}, "atlas_stress": {"kind": "steady", "mesh": "normal", "gap": .05, "modes": 0, "show": "stress", "angle": "iso"}, "atlas_simulate": {"start": "off"}, "atlas_frequency": {"low": 10, "high": 1e6}, "atlas_faults": {"kinds": ["power", "wires", "motors"], "most": 24},
    "atlas_read": {"run": 0}, "atlas_runs": {"wait": 0}, "atlas_measured": {"run": 0, "align": "best", "rising": True, "offset": 0, "scale": 1, "tries": 120}, "atlas_reality": {"take": "end", "align": "best", "scale": 1, "offset": 0}, "atlas_place": {"tries": 4, "seed": 0}, "atlas_harness": {"angle": "iso"}, "atlas_import": {"height": 0}, "atlas_room": {"smooth": 15},
    "atlas_notes": {"kind": "tried", "run": 0}, "atlas_search": {"most": 12}, "atlas_draft": {"action": "list"}, "atlas_tests": {"run": "changed"}, "atlas_trials": {"runs": 50}, "atlas_kicad": {"do": "check"}, "atlas_signals": {"ohms": 0, "layer": "top", "gap": 0}, "atlas_fpga": {"build": True}, "atlas_silicon": {"build": True}, "atlas_second_opinion": {"run": 0}, "atlas_dataset": {"tries": 0, "fps": 30, "held_out": 0}}
NEEDED = {"atlas_fpga": ("name",), "atlas_silicon": ("name",), "atlas_advise": ("aim",), "atlas_drawing": ("part",), "atlas_inspection": ("part",), "atlas_connectors": ("component",), "atlas_stack": ("a", "b"), "atlas_camera": ("on",), "atlas_simulate": ("seconds",), "atlas_frequency": ("source",), "atlas_analyse": ("kind",), "atlas_faults": ("seconds",), "atlas_read": ("what",), "atlas_save_design": ("name", "does"), "atlas_search": ("search",)}


def needed(f: Form) -> set[str]:
    """The inputs that can't stay empty."""
    if f.tool:
        return set(NEEDED.get(f.name, ()))
    return {k for k, p in list(inspect.signature(COMMANDS[f.name]).parameters.items())[1:] if p.default is p.empty and f.fields[k].empty is GONE}


def blank(f: Form) -> dict:
    usual = _defaults(f)
    return {k: x.kind.show(usual[k]) if usual.get(k) not in (None, "", [], {}) else x.kind.fresh() if k in needed(f) else x.kind.blank() for k, x in f.fields.items()}


def typed(f: Form, args: dict) -> dict:
    """The form filled in with what a command was given."""
    return {**blank(f), **{k: f.fields[k].kind.show(v) for k, v in args.items() if v is not None}}


def _read(fields: dict, state: dict, need=()) -> dict:
    out = {}
    for k, x in fields.items():
        if isinstance(x.kind, Group) and k not in need and not x.need and state[k] == x.kind.blank():
            continue
        try:
            v = x.kind.read(state[k])
        except Wrong as e:
            raise Wrong(f"{x.label}: {e}") from None
        if v is GONE and x.empty is not GONE:
            v = x.empty
        if v is GONE:
            if k in need or x.need:
                raise Wrong(f"{x.label}: fill this in")
            continue
        if isinstance(x.kind, Switch) and v == x.kind.usual:
            continue
        out[k] = v
    return out


def filled(f: Form, state: dict) -> dict:
    """What to give the command. Refuses what can't be read, and says where it is."""
    usual = _defaults(f)
    return {k: v for k, v in _read(f.fields, state, needed(f)).items() if k not in usual or usual[k] != v or isinstance(usual[k], bool) is not isinstance(v, bool)}


def find(words: str) -> list[Form]:
    """The forms that have all of these words, those with them in the title first."""
    want = words.lower().split()
    has = lambda text: all(w in text.lower() for w in want)
    return [f for f in FORMS.values() if has(f.title)] + [f for f in FORMS.values() if not has(f.title) and has(f"{f.title} {f.menu} {f.help} {f.name.replace('_', ' ')} {' '.join(x.label for x in f.fields.values())}")]


def plain(text: str, asked: Form | None = None) -> str:
    """An answer written for the assistant, with the names of its tools, and of the inputs of the form it answers, as they are called here."""
    if asked:
        text = re.sub(r"\((\w+)\)", lambda m: f'("{asked.fields[m[1]].label}")' if m[1] in asked.fields else m[0], text)
    def called(m):
        f = FORMS.get(INSIDE.get(m[1], THROUGH.get(m[1], m[1])))
        return f'"{f.title}"' if f else m[0]
    return re.sub(rf"\b({'|'.join(sorted((*(k for k in FORMS if '_' in k), *INSIDE, *THROUGH), key=len, reverse=True))})\b(?:\([^()\n]*\))?", called, text)


def readable(answer) -> str:
    """An answer as lines to read. Tools give data where the assistant needs it."""
    if isinstance(answer, str):
        try:
            data = json.loads(answer)
        except ValueError:
            return answer
        answer = data
    return "\n".join(_lines(answer))


def _lines(v, depth=0) -> list[str]:
    pad, one = "  " * depth, lambda x: "yes" if x is True else "no" if x is False else "none" if x is None else f"{x:g}" if isinstance(x, float) else str(x)
    flat = lambda x: not isinstance(x, (dict, list, tuple)) or isinstance(x, (list, tuple)) and all(not isinstance(y, (dict, list, tuple)) for y in x) and len(", ".join(map(one, x))) < 200
    said = lambda x: (", ".join(map(one, x)) or "none") if isinstance(x, (list, tuple)) else one(x)
    if isinstance(v, dict):
        return [line for k, x in v.items() for line in ([f"{pad}{str(k).replace('_', ' ')}: {said(x)}"] if flat(x) else [f"{pad}{str(k).replace('_', ' ')}:", *_lines(x, depth + 1)] if x else [])]
    if flat(v):
        return [pad + said(v)]
    return [line for x in v for line in ([pad + said(x)] if flat(x) else _joined(x, depth))]


def _joined(x, depth) -> list[str]:
    """A row of a list: its short values in one line, and the rest under it."""
    if not isinstance(x, dict):
        return _lines(x, depth + 1)
    short = {k: v for k, v in x.items() if not isinstance(v, (dict, list, tuple))}
    return ["  " * depth + ", ".join(line for line in _lines(short)), *_lines({k: v for k, v in x.items() if k not in short}, depth + 1)]


# ---- what to suggest while typing

def _surfaces() -> list[str]:
    from .mech.surroundings import SURFACES
    return list(SURFACES)


def _unsure(data: dict) -> list[str]:
    from .doc import Design
    from .trials import unknowns
    return [u.key for u in unknowns(Design.from_data(data), {})]


def suggest(of: str, data: dict, state: dict, more: dict) -> list[str]:
    """Names that fit an input. state is the form so far; more has what only the window knows, such as the connectors of the parts as they are built."""
    c, asm, rules_ = data["circuit"], data["assembly"], data["rules"]
    parts, comps, joints = data["parts"], asm["components"], asm["joints"]
    part = parts.get(state.get("part") or state.get("name") or "", {})
    steps = part.get("features", [])
    words = lambda *w: list(w)
    things = list((data.get("room") or {}).get("things", {}))
    charges = [f"charge({r})" for r, s in c["symbols"].items() if s["type"].startswith("BATTERY")]
    drawing = part.get("drawing", {})
    holed = [f["id"] for f in steps if f["type"] in ("hole", "holes", "boss", "cylinder")]
    here = {
        "datum": lambda: list(drawing.get("datums", {})), "geometric": lambda: list(drawing.get("tolerances", {})), "section": lambda: list(drawing.get("sections", {})), "cut": lambda: holed, "drawn": lambda: [*words(">Z", "<Z", ">X", "<X", ">Y", "<Y"), *holed],
        "part": lambda: list(parts), "component": lambda: [*asm.get("groups", {}), *comps], "group": lambda: list(asm.get("groups", {})), "joint": lambda: list(joints), "symbol": lambda: list(c["symbols"]), "wire": lambda: [*c["wires"], *data["wiring"].get("harness", {}).get("bundles", {}), "*"],
        "bundle": lambda: list(data["wiring"].get("harness", {}).get("bundles", {})), "label": lambda: list(c["labels"]), "track": lambda: [*data["pcb"].get("tracks", {}), *data["pcb"].get("vias", {})], "fast": lambda: list(data["pcb"].get("fast", {})), "supply": lambda: list(data["pcb"].get("supplies", {})), "switching": lambda: list(data["pcb"].get("crosstalk", {})), "dimension": lambda: list(data["params"]),
        "feature": lambda: [f["id"] for f in steps], "sketch": lambda: [f["id"] for f in steps if f["type"] == "sketch"], "tolerance": lambda: [*(f"={k}" for k in data["params"]), *parts, *(f"{k}.{f['id']}" for k, p in parts.items() for f in p.get("features", [])), *joints],
        "material": lambda: list(more.get("materials", ())), "surface": lambda: [*_surfaces(), *more.get("materials", ())], "thing": lambda: things, "room_part": lambda: [*things, "floor", "walls"], "on_thing": lambda: ["floor", *things], "unsure": lambda: _unsure(data), "process": lambda: words("3D print", "laser cut", "CNC", "machined", "bought", "ISO 2768-f", "ISO 2768-m"), "bought": lambda: words("screw", "nut", "washer", "standoff", "cable_gland", "gland_nut", "arduino_uno", "pcb"), "thread": lambda: words("M2", "M2.5", "M3", "M4", "M5", "M6", "M8"), "edges": lambda: words("all", "|X", "|Y", "|Z", ">Z", "<Z", ">X", "<X", ">Y", "<Y"),
        "face": lambda: words(">Z", "<Z", ">X", "<X", ">Y", "<Y"), "place": lambda: [*more.get("connectors", ()), *(f"{k}.{s}" for k in comps for s in (">Z", "<Z", ">X", "<X", ">Y", "<Y"))], "own_connector": lambda: [k.partition(".")[2] for k in more.get("connectors", ()) if k.partition(".")[0] == state.get("component")],
        "colour": lambda: words("red", "black", "yellow", "green", "blue", "white", "orange", "brown", "purple", "grey"), "layer": lambda: ["top", *(f"in{i}" for i in range(1, (data["pcb"].get("layers") or 2) - 1)), "bottom"], "angle": lambda: words("iso", "back", "top", "front", "side", "under"),
        "assert": lambda: [a["id"] for a in rules_["asserts"]] if isinstance(rules_.get("asserts"), list) else list(rules_.get("asserts", {})), "fit": lambda: list(rules_.get("fits", {})), "contact": lambda: list(rules_.get("contacts", {})), "touches": lambda: list(dict.fromkeys([*comps, *parts])), "goal": lambda: list(rules_.get("goals", {})), "code_test": lambda: list(rules_.get("tests", {})), "load_case": lambda: list(rules_.get("load_cases", {})),
        "own_device": lambda: list(c["devices"]), "chip": lambda: list(more.get("chips", ())), "limit": lambda: words("v_min", "v_max", "v_abs_max", "amps", "amps_max", "watts_max"), "code_file": lambda: [k for files in data.get("code", {}).values() if isinstance(files, dict) for k in files] or ["main.ino"],
        "stress_view": lambda: words("stress", "safety", "deflection", "mode 1"), "wired": lambda: words("rpm", "stall_nm", "mm_s", "stall_n", "reverse", "spin_up", "play", "at_1ms", "at_2ms", "s_per_60", "stall_amps", "closes_above", "closes_below", "from", "to", "per_turn", "per_mm"),
        "signal": lambda: [*more.get("nets", ()), *c["symbols"], *(f"I({r})" for r in c["symbols"]), *charges], "motion": lambda: [*joints, *(f"{q}({k})" for k in [*comps, *things] for q in ("speed", "z", "tilt")), *more.get("nets", ()), *(f"I({r})" for r in c["symbols"]), *charges], "real": lambda: [*(f"{q}({k})" for q in ("went", "path", "speed", "heading") for k in comps), *(f"{q}({r})" for q in ("V", "I") for r, s in c["symbols"].items() if s["type"].startswith("BATTERY")), *charges], "anything": lambda: [*comps, *c["symbols"], *joints]}
    if of == "prop":
        return more["props"](state.get("ref") or state.get("remember") or "") if "props" in more else []
    if of == "pin_name":
        ref = state.get("ref", "")
        return [p.partition(".")[2] for p in more.get("pin", ()) if p.partition(".")[0] == ref]
    if of == "rule_limit":
        return more["rule_limits"](state.get("rule", "")) if "rule_limits" in more else []
    if of == "pin":
        return [*more.get("pin", ()), *c["labels"], *c["junctions"], *more.get("nets", ())]
    return here[of]() if of in here else list(more.get(of, ()))
