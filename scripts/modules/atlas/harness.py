"""Wires through the 3D model: where their ends are, the way they take, how long to cut them, and what can go wrong with them."""
from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import harness_route as hr
from .doc import CommandError, Design, command, get, numbers, real
from .elec.circuit import Circuit
from .mech.model import Model, _mat
from .rules import WARNING, found, rule

SET = {"slack_percent": 5.0, "slack_mm": 5.0, "clearance_mm": .5, "bend": 3.0, "bend_moving": 10.0}
# UL1007 hook-up wire over its insulation, mm (Empire Wire's sheet). Gauges that aren't here are estimated from the copper.
OD = {26: 1.3, 24: 1.4, 22: 1.6, 20: 1.8, 18: 2.0, 16: 2.4, 14: 2.7, 12: 3.2, 10: 4.0}
GAUGE = 22              # when the design doesn't say
DERATE = ((3, 1.0), (6, .8), (9, .7), (20, .5), (30, .45), (40, .4))     # NEC table 310.15(C)(1): more than three wires with current tied together
UNREAL = ("SIGNAL", "CLOCK", "PATTERN", "ISOURCE", "VCVS", "VCCS", "CCVS", "CCCS", "TLINE")       # parts of a calculation that nobody wires up
MOVING = ("revolute", "slider", "cylindrical")
ENDS = {    # strip length in mm and what goes on the end; typical values, the person's own go first
    "terminal block": (6.0, "bare or ferrule"), "header": (2.5, "crimp socket, 2.54 mm"), "socket": (2.5, "jumper pin, 2.54 mm"), "hole": (3.0, "solder"), "pad": (2.0, "solder"), "part": (4.0, "solder")}
MESH = .05              # how far the triangles can be from the true surface


# ---- what the design keeps

def own(data: dict) -> dict:
    h = data["wiring"].get("harness", {})
    return {k: h.get(k, {}) for k in ("set", "ends", "wires", "bundles")}


def _open(data: dict) -> dict:
    h = data["wiring"].setdefault("harness", {})
    for k in ("set", "ends", "wires", "bundles"):
        h.setdefault(k, {})
    return h


def _close(data: dict):
    """Leave nothing empty behind."""
    h = data["wiring"].get("harness", {})
    for name in [n for n in h.get("bundles", {}) if not any(w.get("bundle") == n for w in h.get("wires", {}).values())]:
        del h["bundles"][name]
    for t in ("wires", "ends"):
        for k in [k for k, v in h.get(t, {}).items() if not set(v) - {"from"}]:
            del h[t][k]
    for k in [k for k, v in h.items() if not v]:
        del h[k]
    if not h:
        data["wiring"].pop("harness", None)


def key_of(a: str, b: str) -> str:
    return "~".join(sorted((a, b)))


def renamed(data: dict, ref: str, to: str):
    """Follow a symbol to its new name."""
    h = data["wiring"].get("harness")
    if not h:
        return

    def new(ep):
        r, dot, pin = ep.partition(".")
        return (to if r == ref else r) + dot + pin
    h["ends"] = {new(k): v for k, v in h.get("ends", {}).items()}
    h["wires"] = {key_of(*map(new, k.split("~"))): {**v, **({"from": new(v["from"])} if "from" in v else {})} for k, v in h.get("wires", {}).items()}
    _close(data)


def deleted(data: dict, ref: str):
    """Forget the wires and ends of a symbol that is gone."""
    h = data["wiring"].get("harness")
    if not h:
        return
    h["ends"] = {k: v for k, v in h.get("ends", {}).items() if k.partition(".")[0] != ref}
    h["wires"] = {k: v for k, v in h.get("wires", {}).items() if all(ep.partition(".")[0] != ref for ep in k.split("~"))}
    _close(data)


def gone(data: dict, component: str):
    """Forget the ways that pass a component that is gone. Their wires have to be routed again."""
    h = data["wiring"].get("harness")
    if not h:
        return
    if h.get("set", {}).get("board") == component:
        del h["set"]["board"]
    for e in h.get("ends", {}).values():
        if e.get("component") == component:
            for k in ("component", "connector", "at", "out"):
                e.pop(k, None)
    lost = lambda path: any(isinstance(p, list) and p[0] == component for p in path)
    for t in (h.get("bundles", {}), h.get("wires", {})):
        for w in t.values():
            if "through" in w and not (rest := [p for p in w["through"] if (p[0] if isinstance(p, list) else p.partition(".")[0]) != component]):
                del w["through"]
            elif "through" in w:
                w["through"] = rest
            if lost(w.get("path", ())):
                w.pop("path")
    for k, w in h.get("wires", {}).items():
        b = h.get("bundles", {}).get(w.get("bundle"), {})
        if "path" not in w or {"*", "-"} & {p for p in w["path"] if isinstance(p, str)} and "path" not in b:
            w.pop("path", None)
            if not w.get("fixed"):
                _unsaid(data, k, w)
            if b.get("auto"):
                del w["bundle"]
    _close(data)


def _unsaid(data: dict, key: str, w: dict):
    """Take back a length that came from here, and leave one that the person set."""
    cut, pins = w.pop("cut", None), set(key.split("~"))
    for s in data["circuit"]["wires"].values():
        if cut and s.get("length_mm") == cut and {s["from"], s["to"]} & pins:
            del s["length_mm"]


# ---- which wires there are

@dataclass
class Link:
    """One wire to cut: from pin a to pin b."""
    id: str
    a: str
    b: str
    net: str
    drawn: str | None = None    # the wire of the schematic that is this one and no other
    awg: float = GAUGE
    assumed: bool = True        # nobody gave the gauge
    color: str = ""

    @property
    def key(self) -> str:
        return key_of(self.a, self.b)

    def __str__(self):
        return f"{self.id} ({self.a} to {self.b})" if "~" not in self.id else f"the wire from {self.a} to {self.b}"


def loose(ckt: Circuit, board, data: dict) -> tuple[list[str], list[str]]:
    """The parts that are wired by hand, and the ones that belong on the board but aren't on it yet."""
    from .elec.place import belongs
    ends = {k.partition(".")[0] for k in own(data)["ends"]}
    waits = set(belongs(ckt)) if board.exists else set()
    hand, later = [], []
    for r, dev in ckt.devices.items():
        if dev is None or r in board.parts or dev.type in UNREAL:
            continue
        (later if r in waits and r not in ends else hand).append(r)
    return hand, later


def links(ckt: Circuit, board) -> list[Link]:
    """One wire for each connection off the board. The ones drawn from pin to pin are kept, then the ones that were routed before, and the rest go the nearest way."""
    from .draw.wiring import net_colors
    c, stored, colors = ckt.c, own(ckt.data)["wires"], net_colors(ckt)
    hand = set(loose(ckt, board, ckt.data)[0])
    out, used, load = [], set(), defaultdict(int)
    ref = lambda ep: ep.partition(".")[0]

    def landing(net, first=None):
        """The pad on the board where a wire of this net is meant to go."""
        pads = [p for p in ckt.pins_on(net) if ref(p) in board.parts]
        easy = [p for p in pads if not ckt.devices[ref(p)].model]
        if first in easy or (first and not easy):
            return first
        return min(easy or pads, key=lambda p: (load[p], p))

    for net, members in ckt.nets.items():
        pins = [m for m in members if "." in m and ref(m) in hand]
        fixed = {m for m in members if "." in m and ref(m) in board.parts}
        if not pins or len(pins) + bool(fixed) < 2:
            continue
        up = {p: p for p in pins} | ({"board": "board"} if fixed else {})

        def find(p):
            p = "board" if p in fixed else p
            while up[p] != p:
                p = up[p]
            return p

        def join(a, b, wid=None):
            if find(a) == find(b):
                return
            up[find(b)] = find(a)
            a, b = (landing(net, p) if p in fixed else p for p in (a, b))
            for p in (a, b):
                load[p] += 1
            if wid is None:
                wid = next((w for w in ckt.path(a, b) if w not in used and {c["wires"][w]["from"], c["wires"][w]["to"]} & (set(pins) & {a, b})), None)
            if wid:
                used.add(wid)
            w = c["wires"].get(wid, {})
            out.append(Link(wid or f"{a}~{b}", a, b, net, wid, w.get("awg") or GAUGE, not w.get("awg"), w.get("color") or colors.get(net, "grey")))

        known = fixed | set(pins)
        for wid in ckt.wires_on(net):
            a, b = c["wires"][wid]["from"], c["wires"][wid]["to"]
            if a in known and b in known:
                join(a, b, wid)
        for k in stored:
            a, _, b = k.partition("~")
            if a in known and b in known:
                join(a, b)
        if fixed:
            for p in pins:
                join(landing(net), p)
        spots = {p: ckt.pin_pos(p)[0] for p in pins}
        for _, a, b in sorted((math.dist(spots[a], spots[b]), a, b) for i, a in enumerate(pins) for b in pins[i + 1:]) if not fixed else ():
            join(a, b)
    return out


# ---- where the ends are

@dataclass
class Place:
    """Where a pin is, along the axes of the component it is on. out: the way a wire leaves it, or None if any will do."""
    cid: str
    at: np.ndarray
    out: np.ndarray | None
    kind: str = "part"


def _unit(v):
    size = float(np.linalg.norm(v))
    return np.asarray(v, float) / size if size > 1e-9 else None


def _spot(cid, con, kind="part") -> Place:
    M = _mat(con.loc)
    return Place(cid, M[:, 3], M[:, 2], kind)


def _named_like(c, pin: str):
    """The connector of a component that is meant for this pin, or for all its wires."""
    names = {n.lower(): x for n, x in c.built.connectors.items()}
    return next((names[n] for n in (pin.lower(), f"pin_{pin.lower()}", "wires", "wire", "cable", "leads") if n in names), None)


@dataclass
class Run:
    """A wire's way as it stands: its points, what each goes with, and for each leg how thick it is there and whether it is in the bundle."""
    link: Link
    V: np.ndarray
    cids: list
    half: np.ndarray
    trunk: np.ndarray
    bend: np.ndarray        # the bend that is wanted at each point, along the middle of the wire
    joints: list
    bundle: str | None
    stored: dict


class Harness:
    """The wires of a design and where they are in its model. Read-only."""

    def __init__(self, design: Design, model=None, ckt=None, board=None, dc=None, kept: dict | None = None, travel=None):
        from .elec.board import Board
        self.data, self.design = design.data, design
        self.ckt = ckt or Circuit(design.data)
        self.board = board or Board(self.ckt)
        self.kept = kept or own(design.data)
        self.set = {**SET, **self.kept["set"]}
        self.links = links(self.ckt, self.board)
        self._model, self._dc, self._places, self._runs, self._long = model, dc, {}, {}, {}
        if travel:
            self.travel = travel

    @cached_property
    def model(self):
        return self._model or Model.of(self.design)

    @cached_property
    def dc(self):
        from .elec.solve import solve
        return self._dc or solve(self.ckt)

    @cached_property
    def travel(self):
        return hr.Travel(self.model)

    def find(self, name: str) -> list[Link]:
        """Wires by their name, their two pins, their bundle, or a part they go to."""
        two = key_of(*name.split("~")) if name.count("~") == 1 else name
        hit = [l for l in self.links if l.id == name or l.key == two] or [l for l in self.links if self.kept["wires"].get(l.key, {}).get("bundle") == name] or \
              [l for l in self.links if name in (l.a, l.b) or name in (l.a.partition(".")[0], l.b.partition(".")[0])]
        if name == "*":
            return self.links
        if not hit:
            have = ", ".join(l.id for l in self.links[:40])
            raise CommandError(f"no wire off the board is called {name!r}. " + (f"There is {have}" if have else "Every connection of this circuit is on the board, or there are none yet"))
        return hit

    # -- ends

    def place(self, pin: str) -> Place | str:
        """Where a pin is, or what is missing, in words."""
        if pin not in self._places:
            self._places[pin] = self._place(pin)
        return self._places[pin]

    def _place(self, pin):
        ref, _, name = pin.partition(".")
        comps, tell = self.model.components, f"Say where it is with place_wire_end, for example end {pin!r}, component and connector, or component and at"
        for end in (pin, ref):
            e = self.kept["ends"].get(end, {})
            if "component" not in e:
                continue
            c = comps.get(e["component"])
            if c is None or c.built is None:
                return f"{end} is on {e['component']}, which isn't in the model any more. {tell}."
            if "at" in e:
                return Place(c.id, np.array(e["at"], float), _unit(e["out"]) if e.get("out") else None)
            con = c.built.connectors.get(e["connector"]) if "connector" in e else _named_like(c, name)
            if con is None:
                return f"{c.id} has no connector {e.get('connector') or 'for ' + pin}. {tell}."
            return _spot(c.id, con)
        if ref in self.board.parts:
            return self._pad(pin)
        dev = self.ckt.devices[ref]
        if dev and dev.type == "ARDUINO_UNO" and sum(1 for s in self.ckt.symbols.values() if s["type"] == "ARDUINO_UNO") == 1:
            unos = [c for c in comps.values() if self.data["parts"][c.part].get("library") == "arduino_uno"]
            if len(unos) == 1:
                from .elec.footprints import footprint
                num = next((p.num for p in dev.pins if p.name == name), None)
                if pad := next((p for p in footprint("Arduino_Uno_Shield").pads if p.num == num), None):
                    return Place(unos[0].id, np.array([pad.x, pad.y, 1.6 + 8.5]), np.array([0, 0, 1.0]), "socket")
        for c in comps.values():
            if s := self.data["assembly"]["components"][c.id].get("carries", {}).get(ref):
                return Place(c.id, np.array(s["at"], float), _unit(s["facing"]))
        same = next((c for c in comps.values() if c.id.lower() == ref.lower() and c.built), None)
        if same and (con := _named_like(same, name)):
            return _spot(same.id, con)
        return f"Colosseum doesn't know where {pin} is in the model. {tell}."

    def _pad(self, pin):
        ref = pin.partition(".")[0]
        boards = [c.id for c in self.model.components.values() if self.data["parts"][c.part].get("library") == "pcb"]
        cid = self.set.get("board") if self.set.get("board") in boards else boards[0] if len(boards) == 1 else None
        if cid is None:
            return f"the circuit board is in the model {len(boards)} times ({', '.join(boards[:6])}); say which one these wires go to with set_harness board" if boards else \
                f"{pin} is on the circuit board, and that isn't in the model. Add it with add_bought_part, library \"pcb\", and add_component."
        pad = next((i for i in self.board.items if i.id == pin and i.kind in ("pad", "hole")), None)
        if pad is None:
            return f"{pin} has no pad on the board; its footprint {self.board.footprint_name(ref)} has no such pin"
        fp, thick, under = self.board.parts[ref], self.data["pcb"].get("thickness", 1.6), self.board.side(ref) == "bottom"
        num = next(p.num for p in self.ckt.devices[ref].pins if p.name == pin.partition(".")[2])
        x, y = next((p.x, p.y) for p in fp.pads if p.num == num)
        up = -1.0 if under else 1.0

        def on(px, py, h, way=None, kind="pad"):
            q = np.array([*self.board.world(ref, px, py), (0 if under else thick) + up * h])
            if way is None:
                return Place(cid, q, np.array([0, 0, up]), kind)
            return Place(cid, q, _unit(np.array([*self.board.world(ref, px + way[0], py + way[1]), q[2]]) - q), kind)

        name = self.board.footprint_name(ref) or ""
        if name.startswith("TerminalBlock"):    # the wire goes in at the front, where the dark opening is drawn
            front = min((s for s in fp.body if s[0] == "box" and abs(s[1] - x) < 1 and s[3] > 0), key=lambda s: s[2])
            return on(x, front[2] - front[5] / 2 - .05, front[3] + front[6] / 2, (0, -1), "terminal block")
        top = max((s[3] + s[6] if s[0] == "box" else s[3] + s[5] for s in fp.body
                   if (abs(s[1] - x) <= s[4] / 2 + .01 and abs(s[2] - y) <= s[5] / 2 + .01 if s[0] == "box" else math.hypot(s[1] - x, s[2] - y) <= s[4] / 2 + .01)), default=0.0)
        return on(x, y, max(top, 0.0), None, "header" if name.startswith("PinHeader") else "hole" if pad.drill else "pad")

    def strip(self, pin: str) -> tuple[float, str]:
        """How much insulation to take off at a pin, and what goes on the end."""
        p = self.place(pin)
        mm, what = ENDS[p.kind if isinstance(p, Place) else "part"]
        for end in (pin.partition(".")[0], pin):
            e = self.kept["ends"].get(end, {})
            mm, what = e.get("strip", mm), e.get("terminal", what)
        return mm, what

    # -- sizes

    def od(self, l: Link) -> float:
        given = {float(k): v for k, v in self.set.get("od", {}).items()}
        return given.get(float(l.awg)) or OD.get(l.awg) or round(1.18 * .127 * 92 ** ((36 - l.awg) / 39) + .8, 2)

    def least(self, od: float, awg: float = GAUGE) -> float:
        """The tightest bend, measured on the inside. Thick wire takes twice as much."""
        return od * (self.set["bend"] if awg > 8 or "bend" in self.kept["set"] else 2 * self.set["bend"])

    def members(self, name: str) -> list[Link]:
        return [l for l in self.links if self.kept["wires"].get(l.key, {}).get("bundle") == name]

    # -- ways

    def run(self, l: Link) -> Run | None:
        """The way a wire takes now, wherever its parts have moved to. None if it has none."""
        if l.id not in self._runs:
            self._runs[l.id] = self._run(l)
        return self._runs[l.id]

    def _run(self, l):
        w = self.kept["wires"].get(l.key, {})
        if not w.get("path"):
            return None
        name, spots, inside = w.get("bundle"), [], []
        for p in w["path"]:
            if p in ("*", "-"):
                trunk = self.kept["bundles"].get(name, {}).get("path")
                if not trunk:
                    return None
                spots += trunk if p == "*" else trunk[::-1]
                inside += [True] * len(trunk)
            else:
                spots.append(p)
                inside.append(False)
        if w.get("from", l.a) != l.a:
            spots, inside = spots[::-1], inside[::-1]
        if any(p[0] not in self.travel.rest.index for p in spots):
            return None
        for i, pin in ((0, l.a), (-1, l.b)):
            if isinstance(at := self.place(pin), Place):
                spots[i] = [at.cid, *at.at]
        cids = [p[0] for p in spots]
        V = np.array([self.travel.rest.out_of(p[0], p[1:]) for p in spots])
        trunk = np.array([a and b for a, b in zip(inside, inside[1:])], bool)
        joints = []
        for a, b in zip(cids, cids[1:]):
            joints += [j for j in self.travel.between(a, b) or [] if j.id not in {x.id for x in joints}]
        mates = self.members(name) if trunk.any() else [l]
        thick = hr.bundle_d([self.od(x) for x in mates])
        tight = max(self.least(thick, min(x.awg for x in mates)), 0) + thick / 2
        alone = self.least(self.od(l), l.awg) + self.od(l) / 2
        most = self.set["bend_moving"] if any(j.type in MOVING for j in joints) else 0
        bend = np.array([max(tight if t else alone, most * (thick if t else self.od(l)) + (thick if t else self.od(l)) / 2 if most else 0) for t in inside])
        return Run(l, V, cids, np.where(trunk, thick, self.od(l)) / 2, trunk, bend, joints, name if trunk.any() else None, w)

    def longest(self, l: Link) -> tuple[float, dict]:
        """The length of a wire's way where its joints make it longest, and where that is."""
        if l.id not in self._long:
            r = self.run(l)
            self._long[l.id] = hr.length_over(self.travel, [j for j in r.joints if j.type in MOVING], r.V, r.cids, r.bend)
        return self._long[l.id]

    def should_be(self, l: Link) -> int:
        """The length to cut: the way at its longest, the slack, and what goes into the ends."""
        way = self.longest(l)[0]
        return math.ceil(way * (1 + self.set["slack_percent"] / 100) + self.set["slack_mm"] + self.strip(l.a)[0] + self.strip(l.b)[0] - 1e-6)

    def given(self, l: Link) -> float | None:
        """A length that the person set themselves."""
        w = self.kept["wires"].get(l.key, {})
        if w.get("fixed"):
            return w["cut"]
        mm = self.ckt.c["wires"][l.drawn].get("length_mm") if l.drawn else None
        return mm if mm and mm != w.get("cut") else None

    def cut(self, l: Link) -> float | None:
        return self.given(l) or self.kept["wires"].get(l.key, {}).get("cut")

    def ohm(self, l: Link) -> float | None:
        from .elec.solve import awg_ohm_per_m
        return awg_ohm_per_m(l.awg) * self.cut(l) / 1000 if self.cut(l) else None

    # -- currents

    @cached_property
    def trees(self) -> dict[str, dict]:
        """For each net, which wires meet at each place. The board is one place."""
        out: dict = defaultdict(lambda: defaultdict(list))
        for l in self.links:
            a, b = (("board" if p.partition(".")[0] in self.board.parts else p) for p in (l.a, l.b))
            out[l.net][a].append((b, l))
            out[l.net][b].append((a, l))
        return out

    @cached_property
    def amps(self) -> dict[str, float]:
        """The current from a to b in each wire: what everything beyond it takes in."""
        out = {}
        for l in self.links:
            tree = self.trees[l.net]
            start = "board" if l.b.partition(".")[0] in self.board.parts else l.b
            seen, todo = {start}, [start]
            while todo:
                for n, k in tree[todo.pop()]:
                    if k.id != l.id and n not in seen:
                        seen.add(n)
                        todo.append(n)
            pins = [p for s in seen for p in ([x for x in self.ckt.pins_on(l.net) if x.partition(".")[0] in self.board.parts] if s == "board" else [s])]
            out[l.id] = float(sum(self.dc.pin_amps.get(p, 0.0) for p in pins))
        return out

    def to_root(self, pin: str) -> list[Link]:
        """The wires from a pin off the board to the board, or to the pin that feeds its net."""
        net = self.ckt.net_of[pin]
        tree = self.trees.get(net, {})
        root = "board" if "board" in tree else max(tree, key=lambda p: (self.ckt.devices[p.partition(".")[0]].category == "Source", abs(self.dc.pin_amps.get(p, 0.0))), default=pin)
        way, todo = {pin: []}, [pin]
        for p in todo:
            for n, l in tree.get(p, ()):
                if n not in way:
                    way[n] = [*way[p], l]
                    todo.append(n)
        return way.get(root, [])

    @property
    def missing(self) -> dict[str, str]:
        """For each part with an end that has no place: what to do."""
        out = {}
        for l in self.links:
            for p in (l.a, l.b):
                if isinstance(why := self.place(p), str):
                    out.setdefault(p.partition(".")[0] if p.partition(".")[0] not in self.board.parts else "the board", why)
        return out


# ---- finding ways

def _bend(H: Harness, od: float, awg: float, moving=False) -> float:
    return max(H.least(od, awg), H.set["bend_moving"] * od if moving else 0) + od / 2


def _gate(H: Harness, spec, need, r) -> hr.Gate:
    """A place the person gave for a wire to pass."""
    space = H.travel.rest
    if isinstance(spec, list):
        if spec[0] not in space.index:
            raise hr.Blocked(f"{spec[0]} isn't in the model any more")
        return hr.Gate([space.out_of(spec[0], spec[1:])], spec[0], name=f"the point on {spec[0]}")
    cid, _, name = spec.partition(".")
    con = H.model.components[cid].built.connectors.get(name) if cid in space.index else None
    if con is None:
        raise hr.Blocked(f"there is no {spec} in the model any more")
    M = _mat(con.loc)
    at, z = space.out_of(cid, M[:, 3]), space.out_of(cid, M[:, 2], True)
    if con.kind == "hole" and con.d:
        ends = hr.through_hole(space, at, z, con.d, r, need)
        if ends is None:
            raise hr.Blocked(f"{spec} isn't an open hole with room for {2 * r:.2g} mm")
        return hr.Gate([*ends], cid, z, -z, name=spec)
    return hr.Gate([at + z * (hr.leave(space, at, z, need) or 0)], cid, name=spec)


def _end(H, pin, r, need, toward) -> hr.Gate:
    p, space = H.place(pin), H.travel.rest
    g = hr.end_gate(space, space.out_of(p.cid, p.at), None if p.out is None else space.out_of(p.cid, p.out, True), p.cid, r, need, toward, pin)
    if g is None:
        raise hr.Blocked(f"{pin} is shut in: a wire of {2 * r:.2g} mm can't get away from it. Give the way out with place_wire_end, or another place")
    return g


def _kept_points(H, L) -> list:
    return [[c, *(round(float(x), 3) for x in H.travel.rest.into(c, p))] for c, p in zip(L.cid, L.V)]


def _alone(H: Harness, l: Link) -> dict:
    od, room = H.od(l), H.set["clearance_mm"]
    r, w = od / 2, H.kept["wires"].get(l.key, {})
    pa, pb = (H.travel.rest.out_of(p.cid, p.at) for p in (H.place(l.a), H.place(l.b)))
    mid = [_gate(H, s, r + room, r) for s in w.get("through", ())]
    a, b = _end(H, l.a, r, r + room, mid[0].run[0] if mid else pb), _end(H, l.b, r, r + room, mid[-1].run[-1] if mid else pa)
    L, _ = hr.find(H.travel, [a, *mid, b.turned()], r, room, _bend(H, od, l.awg), _bend(H, od, l.awg, True))
    return {"from": l.a, "path": _kept_points(H, L)}


def _breakout(H, exits: list[hr.Gate], need, r, bend, toward) -> np.ndarray | None:
    """The place where the wires on one side come together."""
    space, P = H.travel.rest, np.array([g.run[-1] for g in exits])
    c = P.mean(0)
    spread = float(np.linalg.norm(P - c, axis=1).max())
    out = _unit(sum((g.after for g in exits if g.after is not None), np.zeros(3)))
    if out is not None:
        far = math.sqrt(4 * bend * spread)      # two bends of this radius move a wire that much sideways
        for share in (1, .8, .6, .45, .3):
            p = c + out * max(far * share, spread)
            Q, near = np.tile(p, (len(P), 1)), space.along([*P, p], need)
            if near.room(p[None], p[None], need)[0] >= need - 1e-6 and (near.room(P, Q, r + MESH) >= r).all():
                return p
        if (s := hr.leave(space, c + out * spread, out, need)) is not None:
            return c + out * (spread + s)
    got = hr.way_out(space, c, need, toward)
    return got and c + got[0] * got[1]


def _together(H: Harness, name: str, some: list[Link]) -> tuple[dict, dict]:
    """The way of a bundle, and of each of its wires to it and from it."""
    space, room = H.travel.rest, H.set["clearance_mm"]
    at = {p: space.out_of(H.place(p).cid, H.place(p).at) for l in some for p in (l.a, l.b)}
    a0, b0 = at[some[0].a], at[some[0].b]
    sides = {l.id: (l.a, l.b) if np.linalg.norm(at[l.a] - a0) + np.linalg.norm(at[l.b] - b0) <= np.linalg.norm(at[l.a] - b0) + np.linalg.norm(at[l.b] - a0) else (l.b, l.a) for l in some}
    thick = hr.bundle_d([H.od(l) for l in some])
    big, awg = thick / 2 + room, min(l.awg for l in some)
    through = H.kept["bundles"].get(name, {}).get("through", ())
    mid = [_gate(H, s, big, thick / 2) for s in through]
    centre = [np.mean([at[sides[l.id][k]] for l in some], 0) for k in (0, 1)]
    ends = [{l.id: _end(H, sides[l.id][k], H.od(l) / 2, H.od(l) / 2 + room, centre[1 - k]) for l in some} for k in (0, 1)]
    most = max(some, key=H.od)
    outs = [_breakout(H, list(ends[k].values()), big, H.od(most) / 2, _bend(H, H.od(most), awg), centre[1 - k]) for k in (0, 1)]
    if outs[0] is None or outs[1] is None:
        raise hr.Blocked(f"there is no room for all {len(some)} wires to come together")
    hosts = [H.place(sides[some[0].id][k]).cid for k in (0, 1)]
    T, _ = hr.find(H.travel, [hr.Gate([outs[0]], hosts[0], name=f"its end at {hosts[0]}"), *mid, hr.Gate([outs[1]], hosts[1], name=f"its end at {hosts[1]}")], thick / 2, room, _bend(H, thick, awg), _bend(H, thick, awg, True))
    wires = {}
    for l in some:
        legs = []
        for k in (0, 1):
            V, g = T.V if k == 0 else T.V[::-1], ends[k][l.id]
            if np.linalg.norm(g.run[-1] - V[0]) < 1e-3:
                legs.append([[g.cid, *(round(float(x), 3) for x in space.into(g.cid, g.run[0]))]])
                continue
            on = next((q - V[0] for q in V[1:] if np.linalg.norm(q - V[0]) > 1e-6), None)
            stop = hr.Gate([V[0]], hosts[k], None if on is None else -_unit(on), name="where the wires come together")
            L, _ = hr.find(H.travel, [g, stop], H.od(l) / 2, room, _bend(H, H.od(l), l.awg), _bend(H, H.od(l), l.awg, True))
            legs.append(_kept_points(H, L)[:-1])
        wires[l.key] = {"from": sides[l.id][0], "path": [*legs[0], "*", *legs[1][::-1]], "bundle": name}
    return {"path": _kept_points(H, T)}, wires


def _teams(H: Harness, chosen: list[Link]) -> tuple[dict[str, list[Link]], list[Link]]:
    """Wires that go together, and the ones that go alone. Ones between the same two components are tied without being asked, if the way is long enough to be worth it."""
    kept, teams, alone, pairs = H.kept, defaultdict(list), [], defaultdict(list)
    for l in chosen:
        w = kept["wires"].get(l.key, {})
        if w.get("bundle") and not kept["bundles"].get(w["bundle"], {}).get("auto"):
            teams[w["bundle"]].append(l)
        elif w.get("through"):
            alone.append(l)
        else:
            pairs[tuple(sorted((H.place(l.a).cid, H.place(l.b).cid)))].append(l)
    for (a, b), some in pairs.items():
        spots = [[H.travel.rest.out_of(H.place(p).cid, H.place(p).at) for p in sorted((l.a, l.b), key=lambda p: H.place(p).cid)] for l in some]
        P = np.array(spots)
        spread = max(float(np.linalg.norm(P[:, k] - P[:, k].mean(0), axis=1).max()) for k in (0, 1))
        if len(some) > 1 and a != b and np.linalg.norm(P[:, 0].mean(0) - P[:, 1].mean(0)) > 4 * spread:
            teams[f"{a}-{b}"] += some
        else:
            alone += some
    return {n: t for n, t in teams.items() if len(t) > 1}, alone + [t[0] for t in teams.values() if len(t) == 1]


def route(design: Design, wires=None, model=None) -> dict:
    """Find the way of these wires (names, pins, parts or bundles; all of them if None) and how long to cut them.
    Returns {"commands": the ones that store it, "notes": what couldn't be done and what to look at, "wires": [{id, from, to, way_mm, cut_mm, bundle}]}. It takes seconds, or many minutes across ten joints, and changes nothing."""
    H = Harness(design, model)
    if not H.links:
        raise CommandError("this circuit has no wires off the board: every part is on it, or nothing is connected yet")
    chosen = list({l.id: l for n in ([wires] if isinstance(wires, str) else wires or ["*"]) for l in H.find(n)}.values())
    names = {H.kept["wires"].get(l.key, {}).get("bundle") for l in chosen} - {None}
    chosen += [l for n in names for l in H.members(n) if l not in chosen]
    notes, ready = [], []
    for l in chosen:
        if any(isinstance(H.place(p), str) for p in (l.a, l.b)):
            continue
        if H.kept["wires"].get(l.key, {}).get("exact"):
            notes.append(f"{l} keeps the way that was given for it")
        ready.append(l)
    lost = {why for l in chosen for p in (l.a, l.b) if isinstance(why := H.place(p), str)}
    notes += sorted(lost)
    if later := loose(H.ckt, H.board, H.data)[1]:
        notes.append(f"these belong on the board but aren't on it yet, so their wires were left out: {', '.join(later[:12])}{f' and {len(later) - 12} more' if len(later) > 12 else ''}")
    kept = copy.deepcopy(H.kept)
    todo = [l for l in ready if not H.kept["wires"].get(l.key, {}).get("exact")]
    teams, alone = _teams(H, todo)
    auto = lambda n: not H.kept["bundles"].get(n) or H.kept["bundles"][n].get("auto")
    new_w, new_b = {}, {}
    for name, some in teams.items():
        try:
            trunk, each = _together(H, name, some)
        except hr.Blocked as e:
            notes.append(f"the bundle {name} can't be laid together: {e}. Its wires go one by one")
            alone += some
            continue
        new_b[name] = {**{k: v for k, v in H.kept["bundles"].get(name, {}).items() if k == "through"}, **trunk, **({"auto": True} if auto(name) else {})}
        new_w |= each
    for l in alone:
        try:
            new_w[l.key] = _alone(H, l)
        except hr.Blocked as e:
            notes.append(f"{l} has no way yet: {e}")
    for l in todo:
        if l.key in new_w:
            old = kept["wires"].get(l.key, {})
            was = old.get("bundle")
            new_w[l.key] = {**{k: old[k] for k in ("through",) if k in old}, **({"bundle": was} if was and not auto(was) else {}), **new_w[l.key]}
    kept["wires"] |= new_w
    kept["bundles"] |= new_b
    N = Harness(design, H.model, H.ckt, H.board, H._dc, kept, H.travel)
    N.given = H.given       # the circuit still has the length of the last way, which would look like the person's own beside a new one
    rows, send = [], {}
    for l in N.links:
        if l not in ready or not N.run(l):
            continue
        way, given = N.longest(l)[0], H.given(l)
        w = {**kept["wires"][l.key], "cut": given or N.should_be(l), **({"fixed": True} if given else {})}
        kept["wires"][l.key] = send[l.key] = w
        rows.append({"id": l.id, "from": l.a, "to": l.b, "way_mm": round(float(way), 1), "cut_mm": w["cut"], **({"bundle": w["bundle"]} if N.run(l).bundle else {})})
    for f in [*through_solids(N, send), *tight_bends(N, send), *too_short(N, send)]:
        notes.append(f.message)
    if plain := [l.id for l in chosen if l.assumed]:
        notes.append(f"no gauge is set for {', '.join(plain[:12])}{f' and {len(plain) - 12} more' if len(plain) > 12 else ''}, so {GAUGE} AWG was assumed; set it with set_wire awg")
    return {"commands": [{"do": "store_harness", "wires": send, "bundles": new_b}] if send else [], "notes": notes, "wires": rows}


# ---- commands

def _read(d: Design) -> Harness:
    return Harness(d)


@command
def place_wire_end(d: Design, end: str, component: str | None = None, connector: str | None = None, at: list | None = None, out: list | None = None, strip_mm: float | None = None, terminal: str | None = None):
    """Say where the pins of a part that isn't on the circuit board are in the 3D model, so that atlas_harness can lay its wires. end is a symbol ("M1") or one pin ("M1.+").
    component with connector: the wire ends at that connector. component with at, in mm along the component's own axes: at that point; out is the direction the wire leaves in, like [0, 0, 1].
    component alone: at its connectors named like the pins, or one named wires, cable or leads. strip_mm and terminal (what goes on the end, like "ring M4") replace the usual ones, also for a pin on the board.
    With only end, what was said before is forgotten."""
    ref, _, pin = end.partition(".")
    get(d.data["circuit"]["symbols"], ref, "symbol")
    if pin and Circuit(d.data).pin(end) is None:
        raise CommandError(f"{ref} has no pin {pin!r}")
    ends = _open(d.data)["ends"]
    if component is None and (connector or at or out):
        raise CommandError("say which component the connector or point is on")
    if component is None and strip_mm is None and terminal is None:
        if ends.pop(end, None) is None:
            raise CommandError(f"nothing was said about {end} yet; give component with connector or at")
        return _close(d.data)
    e = dict(ends.get(end, {}))
    if component is not None:
        get(d.data["assembly"]["components"], component, "component")
        c = Model.of(d).components.get(component)
        if c is None or c.built is None:
            raise CommandError(f"{component} can't be built, so nothing can be fixed to it yet")
        if connector is not None and at is not None:
            raise CommandError("give connector or at, not both")
        have = ", ".join(c.built.connectors) or "none"
        if connector is not None and connector not in c.built.connectors:
            raise CommandError(f"{component} has no connector {connector!r} (it has {have})")
        if connector is None and at is None:
            pins = [pin] if pin else [p.name for p in Circuit(d.data).devices[ref].pins]
            if lost := [p for p in pins if _named_like(c, p) is None]:
                raise CommandError(f"{component} has no connector for {', '.join(lost)} (it has {have}). Give connector, or at as a point in mm")
        if out is not None and (at is None or _unit(numbers(out, 3, "out")) is None):
            raise CommandError("out goes with at, and is a direction like [0, 0, 1]; a connector has its own")
        for k in ("connector", "at", "out"):
            e.pop(k, None)
        e |= {"component": component, **({"connector": connector} if connector else {}), **({"at": numbers(at, 3, "at")} if at is not None else {}), **({"out": numbers(out, 3, "out")} if out is not None else {})}
    if strip_mm is not None:
        e["strip"] = real(strip_mm, "strip_mm", least=0)
    if terminal is not None:
        e["terminal"] = str(terminal)
    ends[end] = e


@command
def set_harness(d: Design, board: str | None = None, slack_percent: float | None = None, slack_mm: float | None = None, clearance_mm: float | None = None, bend: float | None = None, bend_moving: float | None = None, od: dict | None = None):
    """How wires are laid. board: the component that is this design's circuit board, needed when it is in the assembly more than once.
    slack_percent (5) and slack_mm (5) are extra length on the way; clearance_mm (0.5) is the room between a wire and the solids; bend (3) is the tightest bend on its inside in wire diameters, and bend_moving (10) the same where a joint moves the wire.
    od: diameters over the insulation by gauge in mm, like {"22": 1.6}; without it they are those of UL1007 hook-up wire. Lay the wires again afterwards."""
    s = _open(d.data)["set"]
    if board is not None:
        c = get(d.data["assembly"]["components"], board, "component")
        if d.data["parts"][c["part"]].get("library") != "pcb":
            raise CommandError(f"{board} isn't this design's circuit board; that is a component of the bought part \"pcb\"")
        s["board"] = board
    for k, v in (("slack_percent", slack_percent), ("slack_mm", slack_mm), ("clearance_mm", clearance_mm), ("bend", bend), ("bend_moving", bend_moving)):
        if v is not None:
            s[k] = real(v, k, least=0)
    if od is not None:
        if not isinstance(od, dict):
            raise CommandError('od looks like {"22": 1.6}: gauge, then mm')
        for g, mm in od.items():
            s.setdefault("od", {})[f"{real(g, 'a gauge in od', least=0, most=40):g}"] = real(mm, "od", over=0)
    _close(d.data)


def _waypoints(d: Design, H: Harness, through) -> list:
    if not isinstance(through, list):
        raise CommandError('through is a list, like ["base.clip_1", {"component": "arm", "at": [0, 5, 2]}, [10, 0, 30]]')
    out, comps = [], H.model.components
    for p in through:
        if isinstance(p, str):
            cid, _, con = p.partition(".")
            c = get(d.data["assembly"]["components"], cid, "component") and comps[cid]
            if con not in c.built.connectors:
                raise CommandError(f"{cid} has no connector {con!r} (it has {', '.join(c.built.connectors) or 'none'})")
            out.append(p)
        elif isinstance(p, dict) and set(p) == {"component", "at"}:
            get(d.data["assembly"]["components"], p["component"], "component")
            out.append([p["component"], *numbers(p["at"], 3, "at")])
        else:
            q = numbers(p, 3, "a point in through")
            cid = H.travel.rest.closest(q)
            if cid is None:
                raise CommandError("there is nothing in the model to fix a point to yet")
            out.append([cid, *(round(float(x), 3) for x in H.travel.rest.into(cid, q))])
    return out


@command
def set_wire_path(d: Design, wire: str, through: list, exact: bool = False, length_mm: float | None = None):
    """Make a wire or a bundle pass certain places, in order from its first pin to its second: a hole or clip as "component.connector", a point on a part as {"component": "arm", "at": [x, y, z]} along its own axes, or [x, y, z] in the assembly, which then goes with the nearest part.
    wire is its name in the schematic, its two pins like "BT1.+~J1.1", or a bundle. atlas_harness finds the way between those places; exact true goes straight from one to the next instead, for a wire alone. An empty list lifts it.
    length_mm: cut it to this length, whatever the way."""
    H = _read(d)
    h = _open(d.data)
    got = _waypoints(d, H, through)
    if wire in h["bundles"]:
        if exact or length_mm is not None:
            raise CommandError("exact and length_mm are for one wire, not for a bundle")
        b = h["bundles"][wire]
        b.pop("path", None)
        b.pop("auto", None)
        b.pop("through", None)
        if got:
            b["through"] = got
        return
    some = H.find(wire)
    if len(some) > 1:
        raise CommandError(f"{wire} means {len(some)} wires: {', '.join(l.id for l in some)}. Name one, or tie them with bundle_wires")
    l = some[0]
    w = h["wires"].setdefault(l.key, {})
    for k in ("path", "exact", "through", "from", "bundle"):
        w.pop(k, None)
    if not w.get("fixed"):
        _unsaid(d.data, l.key, w)
    if got:
        w["through"] = got
    if length_mm is not None:
        w |= {"cut": real(length_mm, "length_mm", over=0), "fixed": True}
        if l.drawn:
            d.data["circuit"]["wires"][l.drawn]["length_mm"] = w["cut"]
    if exact:
        if lost := [p for q in (l.a, l.b) if isinstance(p := H.place(q), str)]:
            raise CommandError(lost[0])
        space, pts = H.travel.rest, []
        for s in got:
            if isinstance(s, list):
                pts.append(s)
            else:
                cid, _, con = s.partition(".")
                pts.append([cid, *(float(x) for x in _mat(H.model.components[cid].built.connectors[con].loc)[:, 3])])
        a, b = ([p.cid, *(float(x) for x in p.at)] for p in (H.place(l.a), H.place(l.b)))
        w |= {"from": l.a, "path": [[p[0], *(round(x, 3) for x in p[1:])] for p in (a, *pts, b)], "exact": True}
        if not w.get("fixed"):
            N = Harness(d, H.model, H.ckt, H.board, None, own(d.data), H.travel)
            _measured(d, l, w, N.should_be(l))
    _close(d.data)


def _measured(d, l: Link, w: dict, cut: float):
    w["cut"] = cut
    if l.drawn:
        d.data["circuit"]["wires"][l.drawn]["length_mm"] = cut


@command
def bundle_wires(d: Design, name: str, wires: list, through: list | None = None):
    """Tie wires together, so that atlas_harness lays them as one bundle with a branch to each pin: wires=["W1", "W7"], as in set_wire_path. through: places the bundle passes. An empty list of wires unties the bundle.
    Wires that go from one component to one other are bundled without this."""
    H = _read(d)
    h = _open(d.data)
    if not isinstance(wires, list) or not isinstance(name, str) or not name or "~" in name:
        raise CommandError('it looks like name "motors", wires ["W1", "W7"]')
    if any(l.id == name for l in H.links):
        raise CommandError(f"{name} is already the name of a wire")
    some = list({l.id: l for n in wires for l in H.find(n)}.values())
    if wires and len(some) < 2:
        raise CommandError("a bundle has at least two wires")
    for l in {l.id: l for l in [*some, *H.members(name)]}.values():
        w = h["wires"].setdefault(l.key, {})
        for k in ("path", "exact", "through", "bundle", "from"):
            w.pop(k, None)
        if not w.get("fixed"):
            _unsaid(d.data, l.key, w)
        if l in some:
            w["bundle"] = name
    h["bundles"][name] = {"through": _waypoints(d, H, through)} if through else {}
    _close(d.data)


@command
def clear_wire_path(d: Design, wires: str | list = "*"):
    """Forget the way of these wires and the lengths that came from it: names as in set_wire_path, or "*" for all. Where their ends are is kept."""
    H = _read(d)
    h = _open(d.data)
    for l in [l for n in ([wires] if isinstance(wires, str) else wires) for l in H.find(n)]:
        w = h["wires"].pop(l.key, {})
        if not w.get("fixed"):
            _unsaid(d.data, l.key, w)
    if wires == "*":
        h["wires"] = {}
    _close(d.data)


@command
def store_harness(d: Design, wires: dict, bundles: dict | None = None):
    """The ways and lengths that atlas_harness found. Don't write this yourself: atlas_harness sends it."""
    ckt = Circuit(d.data)
    from .elec.board import Board
    now = {l.key: l for l in links(ckt, Board(ckt))}
    comps, h = d.data["assembly"]["components"], _open(d.data)
    for table in (wires, bundles or {}):
        for k, w in table.items():
            for p in w.get("path", ()):
                if p not in ("*", "-") and not (isinstance(p, list) and len(p) == 4 and p[0] in comps):
                    raise CommandError(f"the way of {k} passes {p[0] if isinstance(p, list) and p else p}, which isn't in the assembly any more; lay the wires again")
    if lost := [k for k in wires if k not in now]:
        raise CommandError(f"{lost[0].replace('~', ' and ')} aren't joined by a wire any more; lay the wires again")
    h["bundles"] |= bundles or {}
    for k, w in wires.items():
        h["wires"][k] = {x: w[x] for x in ("from", "path", "through", "bundle", "cut", "fixed", "exact") if x in w}
        if not w.get("fixed"):
            _measured(d, now[k], h["wires"][k], w["cut"])
    h["wires"] = {k: w for k, w in h["wires"].items() if k in now}
    _close(d.data)


# ---- rules

def _of(ctx) -> Harness | None:
    """The wires of the design that is being checked, or None if nobody has begun with them."""
    if not ctx.data["wiring"].get("harness"):
        return None
    if not hasattr(ctx, "_harness"):
        ctx._harness = Harness(ctx.design, ctx.model, ctx.ckt, ctx.board)
    return ctx._harness


def _when(values: dict) -> str:
    return " when " + " and ".join(f"{k} is at {v:g}" for k, v in ((k, round(v, 1)) for k, v in values.items())) if values else ""


def _bent(H: Harness, r: Run, values: dict):
    space = H.travel.at(values)
    return space, *hr.rounded(hr.carried(space, H.travel.rest, r.V, r.cids), r.bend)


def _poses(H, r: Run) -> list[dict]:
    return H.travel.values([j for j in r.joints if j.type in MOVING], 9)


def through_solids(H: Harness, only=None):
    done = set()
    for l in H.links:
        if (only is not None and l.key not in only) or not (r := H.run(l)):
            continue
        worst: dict = {}
        for v in _poses(H, r):
            space, pts, legs, *_ = _bent(H, r, v)
            reach = r.half[legs] - MESH
            near = space.along(pts, float(reach.max()) + .1)
            i, j, dist = near.pairs(pts[:-1], pts[1:], np.maximum(reach, .01))
            ends = {0: space.index[r.cids[0]], len(r.V) - 2: space.index[r.cids[-1]]}
            for a, b, x in zip(i, j, dist):
                leg, who = int(legs[a]), int(near.owner[b])
                if ends.get(leg) == who:
                    continue
                deep, name = float(r.half[leg] - x), space.ids[who]
                if name not in worst or deep > worst[name][0] + 1e-6:
                    worst[name] = deep, v, bool(r.trunk[leg]), pts[a]
        _, pts, legs, *_ = _bent(H, r, {})
        for name, deep, j, v, k in H.travel.swept(pts, np.maximum(r.half[legs] - MESH, .01), r.cids, {x.id for x in r.joints}):
            if name not in worst:
                worst[name] = deep, {j: v}, bool(r.trunk[legs[k]]), pts[k]
        for trunk in (False, True):
            hit = sorted(((*w[:2], w[3], name) for name, w in worst.items() if w[2] == trunk), key=lambda h: (bool(h[1]), -h[0]))
            what = f"The bundle {r.bundle}" if trunk else f"{str(l)[0].upper()}{str(l)[1:]}"
            if not hit or what in done:
                continue
            done.add(what)
            deep, v, at, name = hit[0]
            more = f", and also into {', '.join(h[3] for h in hit[1:5])}{f' and {len(hit) - 5} more' if len(hit) > 5 else ''} there or elsewhere in the travel of its joints" if hit[1:] else ""
            yield found(f"{what} goes {deep:.2g} mm into {name} at [{', '.join(f'{x:.1f}' for x in at)}]{_when(v)}{more}.", "Lay it again with atlas_harness, or give it a hole or clip to pass with set_wire_path.",
                        measured=round(deep, 2), limit=0, unit="mm", wires=[l.id], items=[r.bundle if trunk else l.id], parts=[h[3] for h in hit[:3]])


def tight_bends(H: Harness, only=None):
    done = set()
    for l in H.links:
        if (only is not None and l.key not in only) or not (r := H.run(l)):
            continue
        rows = []
        for v in _poses(H, r):
            *_, rad, turn = _bent(H, r, v)
            rows.append((rad, turn, v))
        turns = np.array([t for _, t, _ in rows])
        moves = turns.max(0) - turns.min(0) > math.radians(5)
        worst = None
        for rad, turn, v in rows:
            for i in np.flatnonzero(turn > math.radians(15)):
                trunk = bool(r.trunk[max(i - 1, 0)] and r.trunk[min(i, len(r.trunk) - 1)])
                od = 2 * float(r.half[r.trunk][0]) if trunk else H.od(l)
                least = max(H.least(od, l.awg), H.set["bend_moving"] * od if moves[i] else 0)
                inside = float(rad[i]) - od / 2
                if inside < least * .97 and (worst is None or inside / least < worst[0]):
                    worst = inside / least, max(inside, 0.0), least, v, bool(moves[i]), trunk, r.V[i]
        if worst is None:
            continue
        _, inside, least, v, moving, trunk, at = worst
        what = f"The bundle {r.bundle}" if trunk else f"{str(l)[0].upper()}{str(l)[1:]}"
        if what in done:
            continue
        done.add(what)
        yield found(f"{what} bends to {inside:.3g} mm on the inside at [{', '.join(f'{x:.1f}' for x in at)}]{_when(v)}; {'where a joint moves it, it' if moving else 'it'} should be {least:.3g} mm or more.",
                    "Give it more room, let it pass somewhere else with set_wire_path, or use thinner wire." + (" Fine stranded wire made for moving can take less: set that with set_harness bend_moving." if moving else ""),
                    measured=round(inside, 2), limit=round(least, 2), unit="mm", wires=[l.id], items=[r.bundle if trunk else l.id])


def too_short(H: Harness, only=None):
    for l in H.links:
        if (only is not None and l.key not in only) or not (r := H.run(l)):
            continue
        name = f"{str(l)[0].upper()}{str(l)[1:]}"
        for j in r.joints:
            if j.type == "revolute" and not j.data.get("limits"):
                yield found(f"{name} crosses {j.id}, which can turn round and round and would wind it up.", "Set limits on the joint, or use a slip ring there.", WARNING, wires=[l.id], items=[l.id], joints=[j.id])
            elif j.type not in MOVING or not j.data.get("limits"):
                yield found(f"{name} crosses {j.id}, and how far that moves isn't known, so its length is only right for where it is now.", "Set limits on the joint, or cut the wire longer with set_wire_path length_mm.", WARNING, wires=[l.id], items=[l.id], joints=[j.id])
        cut = H.cut(l)
        if not cut:
            continue
        way, v = H.longest(l)
        has = cut - H.strip(l.a)[0] - H.strip(l.b)[0]
        if has < way - .05:
            yield found(f"{name} is cut to {cut:g} mm, which leaves {has:.4g} mm between its ends, but the way is {way:.4g} mm{_when(v)}.", f"Cut it to {H.should_be(l)} mm, or lay it again with atlas_harness.",
                        measured=round(has, 1), limit=round(way, 1), unit="mm", wires=[l.id], items=[l.id], joints=list(v))


@rule("W01", "Wire goes through a solid", "mech")
def _w01(ctx):
    """A wire or bundle that cuts into a part, where the joints are now or anywhere in their travel."""
    if H := _of(ctx):
        yield from through_solids(H)


@rule("W02", "Wire bent too tightly", "mech", WARNING)
def _w02(ctx):
    """Bends tighter than 3 wire diameters on the inside (6 for 8 AWG and thicker), or 10 where a joint moves the wire. NASA-STD-8739.4A table 7-1 has 3 and 6 as least and 10 as best."""
    if H := _of(ctx):
        yield from tight_bends(H)


@rule("W03", "Wire too short", "mech")
def _w03(ctx):
    """A wire whose cut length doesn't reach, with the joints anywhere in their travel, or that a joint without limits winds up."""
    if H := _of(ctx):
        yield from too_short(H)


@rule("W04", "Wire too thin for its length or bundle", "mech", WARNING, drop_percent=5.0)
def _w04(ctx):
    """Current above what a wire takes among others in a bundle (NEC table 310.15(C)(1)), and more than drop_percent of a part's voltage lost in the wires to it at their real length. A wire that is too thin by itself is E12."""
    from .elec.library import fmt
    from .elec.rules import ampacity_of
    from .elec.solve import awg_ohm_per_m
    if not (H := _of(ctx)):
        return
    limit = ctx.limit("W04", "drop_percent")
    for l in H.links:
        i, r = abs(H.amps[l.id]), H.run(l)
        n = sum(abs(H.amps[x.id]) > .1 for x in H.members(r.bundle)) if r and r.bundle else 1
        share = next((s for most, s in DERATE if n <= most), .35)
        top = ampacity_of(l.awg) * share
        if i > top and (l.assumed or i <= ampacity_of(l.awg)):
            why = f" with {n} wires in its bundle" if share < 1 else ""
            need = next((g for g in range(40, -1, -2) if ampacity_of(g) * share >= i), None)
            yield found(f"{str(l)[0].upper()}{str(l)[1:]} carries {fmt(i, 'A')}, and {l.awg:g} AWG{' (assumed, no gauge is set)' if l.assumed else ''} is good for {fmt(top, 'A')}{why}.",
                        f"Use {need} AWG or thicker{', or split the bundle' if share < 1 else ''}." if need is not None else "Split the current over several wires.", measured=round(i, 3), limit=round(top, 3), unit="A", wires=[l.id], items=[l.id])
    told = set()
    for ref in loose(H.ckt, H.board, H.data)[0]:
        pins = [p for p in (f"{ref}.{q.name}" for q in H.ckt.devices[ref].pins) if abs(H.dc.pin_amps.get(p, 0)) > 1e-6]
        most = max((abs(H.dc.pin_amps[p]) for p in pins), default=0)
        pins = [p for p in pins if abs(H.dc.pin_amps[p]) > .05 * most]
        way = list({l.id: l for p in pins for l in H.to_root(p)}.values())
        volts = [H.dc.volts[p] for p in pins if p in H.dc.volts]
        if len(volts) < 2 or not way or any(H.cut(l) is None for l in way) or frozenset(l.id for l in way) in told:
            continue
        told.add(frozenset(l.id for l in way))
        lost, have = sum(abs(H.amps[l.id]) * H.ohm(l) for l in way), max(volts) - min(volts)
        if have > .01 and 100 * lost / have > limit:
            allowed = sum(abs(H.amps[l.id]) * H.cut(l) / 1000 for l in way)
            need = next((g for g in range(40, -1, -2) if awg_ohm_per_m(g) * allowed <= have * limit / 100), None)
            yield found(f"The wires to {ref} ({', '.join(l.id for l in way)}) lose {fmt(lost, 'V')} of its {fmt(have, 'V')} at {fmt(most, 'A')} over {sum(H.cut(l) for l in way):g} mm of wire: {100 * lost / have:.3g}%.",
                        (f"Use {need} AWG or thicker for them, " if need is not None else "Use several wires side by side, ") + "or make them shorter. How much may be lost is set with set_rule W04 drop_percent; 5% is a common choice.",
                        measured=round(100 * lost / have, 2), limit=limit, unit="%", wires=[l.id for l in way], symbols=[ref])


@rule("W05", "Wire end without a place", "mech", WARNING)
def _w05(ctx):
    """Parts off the board whose pins have no place in the 3D model, once somebody has begun to lay wires. Those wires have no way and no length."""
    if H := _of(ctx):
        for ref, why in H.missing.items():
            yield found(f"{why[0].upper()}{why[1:].partition('. ')[0].rstrip('.')}.", why.partition(". ")[2] or "Say it with set_harness.", symbols=[ref])


# ---- how it looks

def _spots(H: Harness, name: str) -> dict[str, np.ndarray]:
    """The place of each wire in the cross-section of its bundle, chosen so that they cross as little as can be on their way in and out."""
    from scipy.optimize import linear_sum_assignment
    mates, space = [l for l in H.members(name) if H.run(l)], H.travel.rest
    line, *_ = hr.rounded([space.out_of(p[0], p[1:]) for p in H.kept["bundles"][name]["path"]], H.run(mates[0]).bend.max())
    _, U, W = hr.frames(line)
    lean = np.zeros((len(mates), 2))
    for i, l in enumerate(mates):
        V = H.run(l).V
        for p in (V[0], V[-1]):
            k = 0 if np.linalg.norm(p - line[0]) < np.linalg.norm(p - line[-1]) else -1
            v = np.array([(p - line[k]) @ U[k], (p - line[k]) @ W[k]])
            lean[i] += v / max(np.linalg.norm(v), 1e-9)
    all_, best = hr.packing(len(mates), max(H.od(l) for l in mates)), None
    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
        spots = all_ @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        cost = -lean @ spots.T
        rows, cols = linear_sum_assignment(cost)
        if best is None or cost[rows, cols].sum() < best[0] - 1e-9:
            best = cost[rows, cols].sum(), spots[cols]
    return {l.id: s for l, s in zip(mates, best[1])}


def tubes(design: Design, model=None, where: dict | None = None, sides=10) -> list[dict]:
    """Every wire that has a way, as triangles: [{"wire", "v", "f", "color"}], in mm in the assembly. where: the component poses to follow while something moves, as Model.posed gives them."""
    from .draw.display import rgb
    from .draw.wiring import WIRES
    H = Harness(design, model)
    space = hr.Space(H.model, where) if where else H.travel.rest
    out, spots = [], {}
    for l in H.links:
        if not (r := H.run(l)):
            continue
        V = hr.carried(space, H.travel.rest, r.V, r.cids)
        pts, legs, *_ = hr.rounded(V, r.bend)
        if r.bundle:
            if r.bundle not in spots:
                spots[r.bundle] = _spots(H, r.bundle)
            spot = spots[r.bundle][l.id]
            on = np.append(r.trunk[legs], False) | np.append(False, r.trunk[legs])
            middle = np.array([space.out_of(p[0], p[1:]) for p in H.kept["bundles"][r.bundle]["path"]])
            line, *_ = hr.rounded(middle, r.bend[np.flatnonzero(r.trunk)[0]])
            _, U, W = hr.frames(line)
            k = np.linalg.norm(pts[:, None] - line[None], axis=2).argmin(1)
            far = np.linalg.norm(pts - line[k], axis=1)
            share = np.where(on, 1.0, np.clip(1 - far / (6 * H.od(l)), 0, 1))
            share[[0, -1]] = 0
            pts = pts + share[:, None] * (U[k] * spot[0] + W[k] * spot[1])
        v, f = hr.tube(pts, H.od(l) / 2, sides)
        out.append({"wire": l.id, "v": v, "f": f, "color": rgb(WIRES.get(l.color, l.color if str(l.color).startswith("#") else "#8b919b"))[:3]})
    return out


def files(design: Design, folder) -> list:
    """Write the cut list, the connector table and the test sheet as CSV, and all of them with a drawing as harness.pdf. Returns the files, none if the design has no wires off the board or nobody has begun with them."""
    from .harness_files import files as write
    return write(design, folder)
