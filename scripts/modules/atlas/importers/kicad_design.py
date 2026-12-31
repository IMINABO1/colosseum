"""A whole KiCad project as an Atlas design: the same parts, drawn the same way, on the same nets."""
from __future__ import annotations

import copy
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..doc import EMPTY, CommandError
from .kicad import GROUND, Lost, _pin_name, arc_points, described, description, kid, kids, nums
from .kicad_sheets import Placed, Schematic, Sheet, _numbers, is_power, lib_pins, on_line

GRID = 12700        # one Atlas square is 1.27 mm of a KiCad sheet
GAP = 14
AWAY = {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}
OTHER_KINDS = re.compile("therm|ntc|ptc|varistor|photo|ldr|pot|trim|variable|network|shunt|fuse|ferrite|bead", re.I)
POLAR = re.compile("polar|^cp|electrolytic|elco|elko|tantal", re.I)
PLUS_MINUS = {"1": "+", "2": "-"}
COLORS = ("red", "green", "blue", "yellow", "white", "orange")


def project(file: Path) -> tuple[Path, Path | None]:
    """The top schematic and the board that go with any one of a project's files."""
    top = file.with_suffix(".kicad_sch")
    if file.suffix.lower() == ".kicad_sch" and not file.with_suffix(".kicad_pro").exists():
        above = [p.with_suffix(".kicad_sch") for p in file.parent.glob("*.kicad_pro")]
        if len(above) == 1 and above[0].is_file() and file in {s.file for s in Schematic(above[0]).sheets}:
            top = above[0]
    if not top.is_file():
        raise CommandError(f"there is no schematic called {top.name} beside {file.name}")
    board = top.with_suffix(".kicad_pcb")
    return top, board if board.is_file() else None


def read(file: Path, with_board=True) -> tuple[dict, list[str]]:
    top, board = project(file)
    made = Drawn(Schematic(top))
    data, notes = made.data, made.notes()
    if with_board:
        from .kicad_board import fetch_footprints, lay_out
        notes += lay_out(board, made) if board else ["There is no board file beside the schematic, so only the schematic came in.", *fetch_footprints(made)]
    return data, notes


class Drawn:
    def __init__(self, sch: Schematic):
        self.sch = sch
        self.data = copy.deepcopy(EMPTY)
        self.data["name"] = sch.sheets[0].file.stem
        self.c = self.data["circuit"]
        self.ids: dict[str, str] = {}               # KiCad's reference -> Atlas's
        self.pins: dict[str, dict[str, str]] = {}   # reference -> pin number -> Atlas's pin name
        self.about: dict[str, dict[str, str]] = {}
        self.known: set[str] = set()                # references of parts Atlas has itself
        self.unread: list[str] = []
        self.unfitted: list[str] = []
        self.guessed: Counter = Counter()
        self.kinds: dict[tuple, str] = {}
        self.nets = self._net_names()
        self._offsets()
        self._parts()
        self.roots: dict[str, tuple] = {}           # pin, label or junction -> its net in the file
        self._on = defaultdict(list)                # pin, label or junction -> its wires
        self._count = Counter()
        for s in sch.sheets:
            if s.id in self.shift:
                self._wires(s)
        self._join_up()
        self._check()

    # ---- names

    def _net_names(self) -> dict:
        """One name for every net that has any. Names that KiCad keeps apart by sheet get the sheet's name in front if they clash."""
        live = {self.sch.net("pin", s.ref, n) for sh in self.sch.sheets for s in sh.symbols if not is_power(s.lib) for n, _ in s.pins}
        found = defaultdict(list)
        for node in list(self.sch._up):
            if node[0] in ("all", "name") and (root := self.sch._find(node)) in live:
                sheet = self.sch.sheets[node[1]].name if node[0] == "name" else "/"
                text = re.sub(r"\s+", "_", _pin_name(node[-1]).strip())
                if text:
                    found[root].append((node[0] == "name", sheet.count("/"), len(text), text, sheet))
        out, taken = {}, set()
        for root, names in sorted(found.items(), key=lambda kv: min(kv[1])):
            _, _, _, text, sheet = min(names)
            name = text
            if name in taken:
                name = f"{sheet.strip('/')}/{text}".lstrip("/")
            k = 2
            while name in taken:
                name, k = f"{text}_{k}", k + 1
            taken.add(name)
            out[root] = name
        return out

    def _name(self, root) -> str:
        if root not in self.nets:
            k = 1
            taken = set(self.nets.values())
            while f"NET_{k}" in taken:
                k += 1
            self.nets[root] = f"NET_{k}"
        return self.nets[root]

    # ---- places

    def _offsets(self):
        """Lays the sheets out side by side, each shifted so that most of its pins fall on Atlas's grid."""
        self.shift, boxes = {}, {}
        for s in self.sch.sheets:
            pts = [at for y in s.symbols for _, at in y.pins] or [p for w in s.wires for p in w] or [lab[2] for lab in s.labels] + [d[1] for d in s.doors]
            if not pts:
                continue
            ox, oy = (Counter(p[k] % GRID for p in pts).most_common(1)[0][0] for k in (0, 1))
            every = pts + [p for w in s.wires for p in w] + [lab[2] for lab in s.labels]
            xs, ys = [p[0] for p in every], [p[1] for p in every]
            boxes[s.id] = (ox, oy, math.floor((min(xs) - ox) / GRID), math.floor((min(ys) - oy) / GRID), math.ceil((max(xs) - ox) / GRID), math.ceil((max(ys) - oy) / GRID))
        wide = max(max((b[4] - b[2] for b in boxes.values()), default=0), 1.5 * math.sqrt(sum((b[4] - b[2] + GAP) * (b[5] - b[3] + GAP) for b in boxes.values())))
        x = y = tall = 0
        for k, (ox, oy, x0, y0, x1, y1) in boxes.items():
            if x and x + x1 - x0 > wide:
                x, y, tall = 0, y - tall - GAP, 0
            self.shift[k] = (ox, oy, x - x0, y + y0)
            x, tall = x + x1 - x0 + GAP, max(tall, y1 - y0)

    def _new(self, prefix: str) -> str:
        self._count[prefix] += 1
        return f"{prefix}{self._count[prefix]}"

    def place(self, sheet: int, p) -> tuple[int, int]:
        ox, oy, dx, dy = self.shift[sheet]
        return math.floor((p[0] - ox) / GRID + .5) + dx, dy - math.floor((p[1] - oy) / GRID + .5)

    # ---- parts

    def _parts(self):
        pieces = defaultdict(list)
        for s in self.sch.sheets:
            for y in s.symbols:
                if y.pins and not is_power(y.lib) and not y.ref.startswith("#"):
                    pieces[y.ref].append((s, y))
        for ref, placed in pieces.items():
            y = placed[0][1]
            about = described(y.lib_name, [y.lib])[0]
            own = re.sub(r"[^A-Za-z0-9_\-+]+", "_", ref)
            own = own if own[:1].isalpha() or own[:1] == "_" else f"U_{own}"
            while own in self.c["symbols"]:
                own += "_"
            self.ids[ref], self.about[ref] = own, y.about
            many = len({int(m[1]) for u in kids(y.lib, "symbol") if (m := re.search(r"_(\d+)_\d+$", u[1]))} - {0}) > 1
            match = self._library_part(y, about)
            if match:
                type_, names, props = match
                self.known.add(ref)
            else:
                type_, names = self._own_part(y, about, many)
                value = _pin_name(y.about.get("Value", "")).strip()
                props = {"part": value} if value and value != self.c["devices"][type_]["props"]["part"] else {}
            self.pins[ref] = names
            sym = {"type": type_, "at": list(self.place(placed[0][0].id, y.at)), "rot": 0, "mirror": False, "props": props}
            if many:
                sym["drawn"] = self._pieces(placed, names)
            else:
                sym["rot"], sym["mirror"] = _way(y.turn)
                if match:
                    sym["drawn"] = _drawing(y.lib, y.unit, y.style, names)
            if not y.fitted:
                self.unfitted.append(own)
            self.c["symbols"][own] = sym

    def _own_part(self, y: Placed, about: dict, many: bool) -> tuple[str, dict]:
        from . import _type, behaviour, named
        title = y.lib_name.rpartition(":")[2]
        value = _pin_name(y.about.get("Value", "")).strip()
        own_name = value.upper() in ("", title.upper(), about["title"].upper())     # a 2N3904 drawing is often used for some other transistor
        key = (str(y.lib), y.style, own_name)
        pins = named(about["pins"])
        names = {p["num"]: p["name"] for p in pins}
        if key not in self.kinds:
            known = own_name and behaviour.of(y.lib_name, y.about.get("Description") or description([y.lib]), about["pins"], pins, behaviour.units_of(y.lib))
            if known:
                pins = [{**p, "type": known.types.get(p["name"], p["type"])} for p in pins]
            type_ = base = _type(title)
            k = 2
            while type_ in self.c["devices"]:
                type_, k = f"{base}_{k}", k + 1
            self.kinds[key] = type_
            self.c["devices"][type_] = {"title": title, "ref": about["ref"], "pins": pins, "props": {"part": title, **(known.props if known else {})},
                                        "units": known.units if known else {}, "model": known.model if known else [], **({"assumed": known.assumed} if known and known.assumed else {}), "footprint": None,
                                        "source": about["datasheet"], "origin": f"KiCad: {self.sch.sheets[0].file.name}, {title}",
                                        **({} if many else {"drawn": _drawing(y.lib, y.unit, y.style, names)})}
        return self.kinds[key], names

    def _library_part(self, y: Placed, about: dict):
        """One of Atlas's own parts, which it can simulate, if this is certainly the same thing."""
        from ..elec.library import DEVICES
        title, value = y.lib_name.rpartition(":")[2], _pin_name(y.about.get("Value", "")).strip()
        pins = {p["num"]: p["name"] for p in about["pins"]}
        kind = re.match(r"[A-Za-z]*", y.ref)[0]
        if len(pins) == 2 and title.upper().startswith("LED") and {x.upper() for x in pins.values()} == {"A", "K"}:
            color = next((c for c in COLORS if c in value.lower()), None)
            self.guessed["the forward voltage of {} LED{s} (2.1 V)"] += 1
            return "LED", {n: x.upper() for n, x in pins.items()}, {"color": color} if color else {}
        if kind in ("R", "C", "L") and set(pins) == {"1", "2"} and not OTHER_KINDS.search(f"{title} {value} {y.about.get('Description', '')}"):
            type_ = "CP" if kind == "C" and (POLAR.search(title) or "+" in pins.values()) else kind
            props = _value(type_, value)
            if props is None:
                self.unread.append(f"{y.ref} ({value or 'no value'})")
                return None
            if type_ == "R" and "watts" not in props:
                self.guessed["the power rating of {} resistor{s} (1/8 W)"] += 1
            if kind == "C" and "volts_max" not in props:
                self.guessed["the voltage rating of {} capacitor{s} (" + f"{DEVICES[type_].props['volts_max']:g} V)"] += 1
            if type_ == "CP" and pins["2"] == "+":
                return type_, {"2": "+", "1": "-"}, props
            return type_, PLUS_MINUS if type_ == "CP" else {"1": "1", "2": "2"}, props
        same = lambda t: re.sub(r"[^A-Z0-9]", "", t.upper())
        for type_, dev in DEVICES.items():
            if value and not dev.board and same(value) == same(str(dev.props.get("part") or type_)):
                theirs = {p.name.upper(): p.name for p in dev.pins}
                if sorted(theirs) == sorted(x.upper() for x in pins.values()):
                    return type_, {n: theirs[x.upper()] for n, x in pins.items()}, {}
        return None

    def _pieces(self, placed, names) -> dict:
        """A chip drawn in several places, seen from its first piece."""
        x0, y0 = self.place(placed[0][0].id, placed[0][1].at)
        out = {"pins": {}, "art": [], "pieces": []}
        for sheet, y in placed:
            x, z = self.place(sheet.id, y.at)
            one = _drawing(y.lib, y.unit, y.style, names, y.turn, (x - x0, z - y0))
            out["pins"] = {**one["pins"], **out["pins"]}
            out["art"] += one["art"]
            out["pieces"].append([*_box(one), _letter(y.unit)])
        if left := [n for n in names.values() if n not in out["pins"]]:
            bx0, by0 = min(p[0] for p in out["pieces"]), min(p[1] for p in out["pieces"]) - 5
            box = [bx0, by0 - len(left) - 1, bx0 + 6, by0]
            out["art"].append(["poly", [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], "body"])
            out["pieces"].append([*box, ""])
            out["pins"] |= {n: [bx0 - 1, by0 - 1 - k, "L", 1, True] for k, n in enumerate(left)}
        return out

    # ---- wires

    def _wires(self, s: Sheet):
        c = self.c
        here: dict[tuple, list[str]] = defaultdict(list)
        for y in s.symbols:
            if y.ref in self.ids and not is_power(y.lib):
                for n, at in y.pins:
                    ep = f"{self.ids[y.ref]}.{self.pins[y.ref][n]}"
                    root = self.sch.net("pin", y.ref, n)
                    if ep in self.roots:
                        here[at].append(self._label(s, at, root))
                    else:
                        here[at].append(ep)
                        self.roots[ep] = root
                        if at in s.crosses:
                            c["symbols"][self.ids[y.ref]].setdefault("unused", []).append(self.pins[y.ref][n])
            elif is_power(y.lib):
                for _, at in y.pins:
                    root = self.sch.net("wire", s.id, at)
                    if root in self.nets and y.about.get("Value") != "PWR_FLAG":
                        up = (y.turn[1], y.turn[3])
                        here[at].append(self._label(s, at, root, AWAY[up] - 90, power=True))
        for _, text, at, turn in s.labels:
            root = self.sch.net("wire", s.id, at)
            if self.sch.members(text) is None and root in self.nets:
                here[at].append(self._label(s, at, root, turn))
        for text, at, turn, _ in s.doors:
            root = self.sch.net("wire", s.id, at)
            if self.sch.members(text) is None and root in self.nets:
                here[at].append(self._label(s, at, root, turn + 180))
        self._trace(s, here)

    def _label(self, s, at, root, rot=0, power=False) -> str:
        return self._put_label(self.place(s.id, at), root, rot, power)

    def _put_label(self, at, root, rot, power=False) -> str:
        net = self._name(root)
        kind = "ground" if GROUND.fullmatch(net) or net.upper() in ("EARTH", "CHASSIS") else "power" if power else "signal"
        lid = self._new("L_")
        self.c["labels"][lid] = {"net": net, "kind": kind, "at": list(at), "rot": rot % 360 if power or kind == "signal" else 0}
        self.roots[lid] = root
        return lid

    def _trace(self, s: Sheet, here: dict):
        """Turns drawn line pieces into wires between pins, labels and junctions."""
        near = defaultdict(set)
        stops = s.joints | {lab[2] for lab in s.labels}
        for a, b in s.wires:
            on = sorted({a, b, *(p for p in stops if on_line(p, a, b))})
            for p, q in zip(on, on[1:]):
                near[p].add(q)
                near[q].add(p)
        loose = [p for p in near if len(near[p]) < 2 and p not in here]
        while loose:
            p = loose.pop()
            for q in near.pop(p, ()):
                near[q].discard(p)
                if len(near[q]) < 2 and q not in here:
                    loose.append(q)
        node = {}
        for p, there in here.items():
            node[p] = there[0]
            for other in there[1:]:
                self._wire(there[0], other, [])
        for p, around in near.items():
            if len(around) > 2 and p not in node:
                node[p] = self._new("J_")
                self.c["junctions"][node[p]] = {"at": list(self.place(s.id, p))}
                self.roots[node[p]] = self.sch.net("wire", s.id, p)
        done = set()
        for p in node:
            for q in sorted(near.get(p, ())):
                path = [p, q]
                while path[-1] not in node:
                    on = near[path[-1]] - {path[-2]}
                    path.append(next(iter(on)))
                if (path[-1], path[-2]) in done:
                    continue
                done.add((p, q))
                self._wire(node[p], node[path[-1]], [self.place(s.id, x) for x in path])

    def _wire(self, a, b, path):
        if a == b or any({w["from"], w["to"]} == {a, b} for w in self._on[a]):
            return
        from ..elec.circuit import simplify
        w = {"from": a, "to": b}
        if path := simplify(path):
            w["via"] = [list(p) for p in path[1:-1] or path[:1]]
        self.c["wires"][self._new("W")] = w
        self._on[a].append(w)
        self._on[b].append(w)

    def _join_up(self):
        """KiCad joins some nets out of sight, through buses, sheets and hidden pins. Here every separate piece of a net gets a label."""
        groups, seen = defaultdict(list), set()
        for start in self.roots:
            if start in seen:
                continue
            group, todo = [], [start]
            seen.add(start)
            while todo:
                at = todo.pop()
                group.append(at)
                for w in self._on[at]:
                    for end in (w["from"], w["to"]):
                        if end not in seen:
                            seen.add(end)
                            todo.append(end)
            if any("." in x for x in group):
                groups[self.roots[start]].append(group)
            else:
                self._forget(group)
        from ..elec.circuit import Circuit
        ckt = Circuit(self.data)
        for root, parts in groups.items():
            for group in parts if len(parts) > 1 else ():
                if any(x in self.c["labels"] for x in group):
                    continue
                pin = min((x for x in group if "." in x), key=lambda x: len(self._on[x]))
                (x, y), (dx, dy) = ckt.pin_pos(pin)
                self._wire(self._put_label((x + 2 * dx, y + 2 * dy), root, AWAY[dx, dy]), pin, [])

    def _forget(self, group):
        for x in group:
            self.c["labels"].pop(x, None)
            self.c["junctions"].pop(x, None)
        self.c["wires"] = {k: w for k, w in self.c["wires"].items() if w["from"] not in group}

    def _check(self):
        """The import is all or nothing: every pin must share a net with exactly the pins it does in KiCad."""
        from ..elec.circuit import Circuit
        ckt = Circuit(self.data)
        theirs, ours = defaultdict(set), defaultdict(set)
        for ep, root in self.roots.items():
            if "." in ep:
                theirs[root].add(ep)
                ours[ckt.net_of[ep]].add(ep)
        if wrong := {frozenset(x) for x in theirs.values()} ^ {frozenset(x) for x in ours.values()}:
            raise CommandError(f"the wiring at {', '.join(sorted(min(wrong, key=len))[:4])} couldn't be carried over exactly, so nothing was brought in")

    def notes(self) -> list[str]:
        c, sch = self.c, self.sch
        out = []
        kind = {k: c["devices"].get(s["type"]) for k, s in c["symbols"].items()}
        if own := [k for k, spec in kind.items() if spec and not spec["model"]]:
            out.append(f"Colosseum knows how {len(c['symbols']) - len(own)} of the {len(c['symbols'])} parts behave. The other {len(own)} are on the right nets, but KiCad files hold no limits, "
                       "so Colosseum can't check or simulate them until those are added from their datasheets.")
        if typical := [k for k, spec in kind.items() if spec and spec.get("assumed")]:
            out.append(f"KiCad doesn't say everything about {_few(sorted(typical))}, so Colosseum filled the gaps with typical values. The Checks tab lists them.")
        for text, n in self.guessed.items():
            out.append(f"The file doesn't give {text.format(n, s='' if n == 1 else 's')}; Colosseum assumed the value in brackets.")
        for kind, names, text in (("values", self.unread, "Colosseum couldn't read the value of {}, so it can't simulate them."),
                                  ("", [f"{k} (was {v})" for k, v in sch.renamed.items()], "Some parts had no number of their own and got one: {}."),
                                  ("not-fitted", self.unfitted, "KiCad marks {} as not fitted. Colosseum has no such mark, so they are in the design."),
                                  ("sheets", sch.missing, "These sheets weren't found and are left out: {}."),
                                  ("symbols", sch.unread, "These symbols aren't in the file and are left out: {}.")):
            if names:
                out.append(Lost(kind, text.format(_few(names))) if kind else text.format(_few(names)))
        return out


def _few(names: list[str], most=8) -> str:
    names = list(dict.fromkeys(names))
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _letter(unit: int) -> str:
    return chr(64 + unit) if 0 < unit < 27 else f"-{unit}"


def _way(turn) -> tuple[int, bool]:
    from ..elec.circuit import rotate
    for mirror in (False, True):
        for rot in (0, 90, 180, 270):
            (a, c), (b, d) = rotate(1, 0, rot, mirror), rotate(0, 1, rot, mirror)
            if (a, b, c, d) == tuple(turn):
                return rot, mirror
    raise CommandError("a symbol is turned in a way Colosseum can't draw")


def _drawing(lib, unit, style, names, turn=(1, 0, 0, 1), move=(0, 0)) -> dict:
    a, b, c, d = turn

    def T(x, y):
        x, y = x / 1.27, y / 1.27
        return [round(a * x + b * y + move[0], 3), round(c * x + d * y + move[1], 3)]

    pins, art = {}, []
    hide = kid(lib, "pin_names") or []
    quiet = "hide" in hide or (kid(hide, "hide") or ["", "no"])[1] == "yes"
    for p, _ in lib_pins(lib, unit, style):
        x, y, way = (*nums(p, "at"), 0)[:3]
        x, y = math.floor(x / 1.27 + .5), math.floor(y / 1.27 + .5)
        rad = math.radians(way)
        dx, dy = -round(math.cos(rad)), -round(math.sin(rad))
        out = {(-1, 0): "L", (1, 0): "R", (0, 1): "U", (0, -1): "D"}[round(a * dx + b * dy), round(c * dx + d * dy)]
        name = kid(p, "name")[1]
        for n in _numbers(kid(p, "number")[1]):
            pins.setdefault(names[n], [a * x + b * y + move[0], c * x + d * y + move[1], out, round((nums(p, "length") or [2.54])[0] / 1.27, 3), not quiet and name not in ("", "~")])
    for part in kids(lib, "symbol"):
        m = re.search(r"_(\d+)_(\d+)$", part[1])
        if not m or int(m[1]) not in (0, unit) or int(m[2]) not in (0, style):
            continue
        for s in part[2:]:
            if not isinstance(s, list) or s[0] not in ("polyline", "rectangle", "circle", "arc", "text", "bezier"):
                continue
            fill = (kid(kid(s, "fill") or [], "type") or ["", "none"])[1]
            fill = {"background": "body", "outline": "solid"}.get(fill)
            if s[0] == "text":
                x, y = nums(s, "at")[:2]
                size = (nums(kid(kid(s, "effects") or [], "font") or [], "size") or [1.27])[0]
                art.append(["text", *T(x, y), s[1], round(size / 1.27 * .8, 2)])
            elif s[0] == "circle":
                art.append(["circle", *T(*nums(s, "center")), round(nums(s, "radius")[0] / 1.27, 3), fill or ""])
            else:
                pts = _outline(s)
                art.append(["poly", [T(*q) for q in pts], fill] if fill and len(pts) > 2 else ["line", [T(*q) for q in pts], 1.1])
    return {"pins": pins, "art": art}


def _outline(s) -> list:
    if s[0] == "rectangle":
        (a, b), (c, d) = nums(s, "start"), nums(s, "end")
        return [(a, b), (c, b), (c, d), (a, d), (a, b)]
    if s[0] == "arc" and kid(s, "mid"):
        return arc_points(nums(s, "start"), nums(s, "mid"), nums(s, "end"))
    if s[0] == "arc":
        return [nums(s, "start"), nums(s, "end")]
    return [[float(v) for v in xy[1:3]] for xy in kids(kid(s, "pts") or [], "xy")]


def _box(one) -> list:
    pts = [p for a in one["art"] if a[0] in ("line", "poly") for p in a[1]]
    pts += [(a[1] + s * a[3], a[2] + s * a[3]) for a in one["art"] if a[0] == "circle" for s in (-1, 1)]
    pts = pts or [p[:2] for p in one["pins"].values()]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _value(type_: str, text: str) -> dict | None:
    """What a value such as 4k7, 100nF or 10uF/25V says, or None if it can't be read for certain."""
    from ..elec.library import parse_value
    key = {"R": "ohms", "C": "farads", "CP": "farads", "L": "henries"}[type_]
    words = [w for w in re.split(r"[\s/;_]+", re.sub(r"(\d),(\d)", r"\1.\2", text).replace("Ω", "").replace("ohms", "").replace("ohm", "")) if w]
    if len(words) > 1 and re.fullmatch(r"[pnuµμmkKMGR]?[FHR]?", words[1]):
        words[:2] = [words[0] + words[1]]
    clear = [w for w in words if re.fullmatch(r"\d+(\.\d+)?[kKMR]\d*" if type_ == "R" else r"\d+(\.\d+)?[pnuµμ][FH]", w, re.I if type_ != "R" else 0)]
    if words and not words[0][0].isdigit() and len(clear) == 1:
        words = clear + words
    first = re.sub(r"(?<=[kKM])R$", "", words[0].replace("μ", "u")) if words else ""
    if type_ != "R":
        first = re.sub(r"[UNP](?=[FH]?$)", lambda m: m[0].lower(), first)
        if not re.fullmatch(r"\d*\.?\d+[pnuµm]\d*[FH]?", first):
            return None
    try:
        value = float(f"{parse_value(first):.6g}")
    except ValueError:
        return None
    if not 0 <= value < 1e10 or type_ != "R" and not 0 < value < 10:
        return None
    out = {key: value}
    for w in words[1:]:
        if type_ in ("C", "CP") and (m := re.fullmatch(r"(\d+(?:\.\d+)?)[vV]", w)) and float(m[1]):
            out["volts_max"] = float(m[1])
        if type_ == "R" and (m := re.fullmatch(r"(\d*\.\d+|\d+)[wW]", w)) and float(m[1]):
            out["watts"] = float(m[1])
    if type_ == "R" and (m := re.search(r"\b1/(\d+)\s*[wW]", text)):
        out["watts"] = 1 / int(m[1])
    return out
