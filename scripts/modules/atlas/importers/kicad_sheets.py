"""A whole KiCad schematic: every sheet, what is drawn on it, and which pins that connects."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..doc import CommandError
from .kicad import _numbers, _open, kid, kids, nums

VECTOR = re.compile(r"(.*)\[(\d+)\.\.(\d+)\](.*)")
GROUP = re.compile(r"([^{}\s]*)(?<![~^_])\{(.+)\}")     # ~{X}, X_{Y} and X^{Y} only change how a name is drawn


@dataclass
class Placed:
    """One symbol on one sheet. A chip drawn in several pieces has one of these for each."""
    ref: str
    unit: int
    lib: list
    lib_name: str
    at: tuple[int, int]
    turn: tuple[int, int, int, int]     # x' = ax + by, y' = cx + dy, with y up
    about: dict[str, str]
    style: int = 1
    on_board: bool = True
    fitted: bool = True
    pins: list[tuple[str, tuple[int, int]]] = field(default_factory=list)


@dataclass
class Sheet:
    id: int
    path: str
    name: str
    file: Path
    wires: list = field(default_factory=list)
    buses: list = field(default_factory=list)
    entries: list = field(default_factory=list)
    joints: set = field(default_factory=set)
    crosses: set = field(default_factory=set)
    labels: list = field(default_factory=list)      # (kind, text, point, angle)
    doors: list = field(default_factory=list)       # (text, point, angle, the sheet it leads to)
    symbols: list[Placed] = field(default_factory=list)


def point(xy) -> tuple[int, int]:
    """KiCad's own steps of 0.1 um, so that points can be compared exactly."""
    return round(xy[0] * 1e4), round(xy[1] * 1e4)


def on_line(p, a, b) -> bool:
    if (b[0] - a[0]) * (p[1] - a[1]) != (b[1] - a[1]) * (p[0] - a[0]):
        return False
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def lib_pins(lib: list, unit: int, style: int = 1):
    """(pin, unit it is drawn in) for one piece of a symbol."""
    for part in kids(lib, "symbol"):
        m = re.search(r"_(\d+)_(\d+)$", part[1])
        if m and int(m[1]) in (0, unit) and int(m[2]) in (0, style):
            for p in kids(part, "pin"):
                yield p, int(m[1])


def hidden(pin: list) -> bool:
    k = kid(pin, "hide")
    return "hide" in pin or bool(k) and k[1:] != ["no"]


def is_power(lib: list) -> bool:
    return kid(lib, "power") is not None


class Schematic:
    def __init__(self, file: Path):
        self.sheets: list[Sheet] = []
        self.aliases: dict[str, list[str]] = {}
        self.missing: list[str] = []
        self.unread: list[str] = []         # symbols whose drawing isn't in the file
        self.renamed: dict[str, str] = {}   # references that were used twice or never numbered
        self._seen: set[tuple[str, int]] = set()
        self._trees: dict[Path, list] = {}
        self.root = self._tree(file)
        own = kid(self.root, "uuid")
        self.top = f"/{own[1]}" if own else ""
        # Until KiCad 7 a power symbol named its net by its pin, not its value.
        self.by_pin = (nums(self.root, "version") or [0])[0] < 20230121
        self.old_refs = {p[1]: (kid(p, "reference")[1], int(kid(p, "unit")[1])) for p in kids(kid(self.root, "symbol_instances") or [], "path")}
        self._walk(file, self.top, "/", ())
        self._connect()

    def _tree(self, file: Path) -> list:
        if file not in self._trees:
            t = _open(file)
            if t[0] != "kicad_sch":
                raise CommandError(f"{file.name} isn't a KiCad schematic")
            self._trees[file] = t
        return self._trees[file]

    def _walk(self, file: Path, path: str, name: str, above: tuple) -> int:
        if file in above:
            raise CommandError(f"the sheet {file.name} holds itself")
        root = self._tree(file)
        sheet = Sheet(len(self.sheets), path, name, file)
        self.sheets.append(sheet)
        for a in kids(root, "bus_alias"):
            self.aliases[a[1]] = [_plain(m) for m in kid(a, "members")[1:]]
        for kind, out in (("wire", sheet.wires), ("bus", sheet.buses)):
            for w in kids(root, kind):
                pts = [point([float(v) for v in xy[1:3]]) for xy in kids(kid(w, "pts"), "xy")]
                out += [(a, b) for a, b in zip(pts, pts[1:]) if a != b]
        for e in kids(root, "bus_entry"):
            (x, y), (w, h) = nums(e, "at")[:2], nums(e, "size")[:2]
            sheet.entries.append((point((x, y)), point((x + w, y + h))))
        sheet.joints = {point(nums(j, "at")) for j in kids(root, "junction")}
        sheet.crosses = {point(nums(j, "at")) for j in kids(root, "no_connect")}
        for kind in ("label", "global_label", "hierarchical_label"):
            for lab in kids(root, kind):
                x, y, turn = (*nums(lab, "at"), 0)[:3]
                sheet.labels.append((kind.partition("_")[0], _plain(lab[1]), point((x, y)), int(turn)))
        self._symbols(root, sheet)
        for s in kids(root, "sheet"):
            about = _about(s)
            title = about.get("Sheetname") or about.get("Sheet name") or "sheet"
            below = file.parent / (about.get("Sheetfile") or about.get("Sheet file") or "")
            if not below.is_file():
                self.missing.append(below.name or title)
                continue
            child = self._walk(below, f"{path}/{kid(s, 'uuid')[1]}", f"{name}{title}/", (*above, file))
            for p in kids(s, "pin"):
                x, y, turn = (*nums(p, "at"), 0)[:3]
                sheet.doors.append((_plain(p[1]), point((x, y)), int(turn), child))
        return sheet.id

    def _symbols(self, root, sheet):
        libs = {s[1]: s for s in kids(kid(root, "lib_symbols") or [], "symbol")}
        for s in kids(root, "symbol"):
            lib_name = (kid(s, "lib_name") or kid(s, "lib_id") or ["", ""])[1]
            lib = libs.get(lib_name)
            about = _about(s)
            if lib is None:
                self.unread.append(about.get("Reference") or lib_name)
                continue
            x, y, turn = (*nums(s, "at"), 0)[:3]
            ref, unit = self._ref(s, sheet, about.get("Reference", ""))
            if not ref.startswith("#"):
                ref = self._own_ref(ref, unit)
            style = kid(s, "body_style") or kid(s, "convert")
            a, b, c, d = {0: (1, 0, 0, 1), 90: (0, -1, 1, 0), 180: (-1, 0, 0, -1), 270: (0, 1, -1, 0)}[int(turn) % 360]
            flip = (kid(s, "mirror") or ["", ""])[1:]
            if "x" in flip:
                c, d = -c, -d
            if "y" in flip:
                a, b = -a, -b
            put = Placed(ref, unit, lib, lib_name, point((x, y)), (a, b, c, d), about, int(style[1]) if style else 1,
                         _yes(s, "on_board", True), not _yes(s, "dnp", False))
            for p, _ in lib_pins(lib, unit, put.style):
                px, py = nums(p, "at")[:2]
                at = point((x + a * px + b * py, y - c * px - d * py))
                put.pins += [(n, at) for n in _numbers(kid(p, "number")[1])]
            sheet.symbols.append(put)

    def _own_ref(self, ref, unit) -> str:
        """Two parts with one name would have their pins joined, so the second gets a name of its own."""
        own, k = ref.rstrip("?"), 2
        if ref != own or not own:
            own, k = f"{own or 'U'}_1", 2
        base = own.removesuffix("_1") if ref != own else own
        while (own, unit) in self._seen:
            own, k = f"{base}_{k}", k + 1
        self._seen.add((own, unit))
        if own != ref:
            self.renamed[own] = ref
        return own

    def _ref(self, s, sheet, ref) -> tuple[str, int]:
        unit = int((kid(s, "unit") or ["", "1"])[1])
        for project in kids(kid(s, "instances") or [], "project"):
            for p in kids(project, "path"):
                if p[1] == sheet.path:
                    return (kid(p, "reference") or ["", ref])[1], int((kid(p, "unit") or ["", unit])[1])
        return self.old_refs.get(f"{sheet.path[len(self.top):]}/{(kid(s, 'uuid') or ['', ''])[1]}", (ref, unit))

    # ---- which points, names and pins are one net

    def _find(self, a):
        up = self._up
        up.setdefault(a, a)
        while up[a] != a:
            up[a] = up[up[a]]
            a = up[a]
        return a

    def _join(self, a, b):
        a, b = self._find(a), self._find(b)
        if a != b:
            self._up[b] = a

    def _connect(self):
        self._up: dict = {}
        for s in self.sheets:
            for kind, lines in (("wire", s.wires), ("bus", s.buses)):
                for a, b in lines:
                    self._join((kind, s.id, a), (kind, s.id, b))
                touching = s.joints | {lab[2] for lab in s.labels} | ({p for e in s.entries for p in e} if kind == "bus" else set())
                for p in touching:
                    for a, b in lines:
                        if on_line(p, a, b):
                            self._join((kind, s.id, a), (kind, s.id, p))
            for sym in s.symbols:
                if is_power(sym.lib):
                    if feeds := [kid(p, "name")[1] for p, _ in lib_pins(sym.lib, sym.unit, sym.style) if p[1] == "power_in"]:
                        name = _plain(feeds[0] if self.by_pin else sym.about.get("Value", ""))
                        local = "local" in kid(sym.lib, "power")
                        for _, at in sym.pins:
                            self._join(("wire", s.id, at), self._name(s.id, name) if local else ("all", name))
                    continue
                for p, _ in lib_pins(sym.lib, sym.unit, sym.style):
                    if p[1] == "power_in" and hidden(p):
                        for n in _numbers(kid(p, "number")[1]):
                            self._join(("pin", sym.ref, n), ("all", _plain(kid(p, "name")[1])))
                for n, at in sym.pins:
                    self._join(("wire", s.id, at), ("pin", sym.ref, n))
        self._names()

    @staticmethod
    def _name(sheet, name):
        return "name", sheet, name

    def _names(self):
        buses = defaultdict(list)
        for s in self.sheets:
            for kind, text, at, _ in s.labels:
                members = self.members(text)
                if members is None:
                    self._scope(kind, s.id, text, ("wire", s.id, at))
                else:
                    for _, m in members:
                        self._scope(kind, s.id, m)
                    top = ("all",) if kind == "global" else ("name", s.id)
                    buses[self._find(("bus", s.id, at))].append({k: (*top, m) for k, m in members})
            for text, at, _, child in s.doors:
                members = self.members(text)
                if members is None:
                    self._join(("wire", s.id, at), ("door", child, text))
                else:
                    buses[self._find(("bus", s.id, at))].append({k: ("door", child, m) for k, m in members})
        for names in buses.values():
            for one, two in zip(names, names[1:]):
                for k in one.keys() & two.keys():
                    self._join(one[k], two[k])
        for s in self.sheets:
            for ends in s.entries:
                for on, off in (ends, ends[::-1]):
                    named = {node[-1]: node for one in buses.get(self._find(("bus", s.id, on)), ()) for node in one.values()}
                    for _, text, at, _ in s.labels:
                        if text in named and self._find(("wire", s.id, at)) == self._find(("wire", s.id, off)):
                            self._join(named[text], ("wire", s.id, at))

    def _scope(self, kind, sheet, text, at=None):
        name = ("all", text) if kind == "global" else self._name(sheet, text)
        self._find(name)
        if at:
            self._join(at, name)
        if kind == "hierarchical":
            self._join(name, ("door", sheet, text))

    def members(self, text: str) -> list | None:
        """The nets in a bus, each with what matches it to a bus of another name, or None if this names one net."""
        if (m := GROUP.fullmatch(text)) and "${" not in text:
            before = f"{m[1]}." if m[1] else ""
            out = []
            for word in re.split(r"[\s,]+", m[2].strip()):
                for one in self.aliases.get(word, [word]):
                    v = _vector(one)
                    out += [(n, before + n) for n in (v or [one])]
            return out
        v = _vector(text)
        return None if v is None else list(enumerate(v))

    def net(self, *node):
        return self._find(node)


def _vector(text):
    m = VECTOR.fullmatch(text)
    if not m:
        return None
    lo, hi = sorted((int(m[2]), int(m[3])))
    return [f"{m[1]}{k}{m[4]}" for k in range(lo, min(hi, lo + 4095) + 1)]


def _plain(text: str) -> str:
    return text.replace("{slash}", "/").replace("{space}", " ").replace("{backslash}", "\\")


def _about(s) -> dict[str, str]:
    return {p[1]: p[2] for p in kids(s, "property") if len(p) > 2 and isinstance(p[2], str)}


def _yes(s, name, usual) -> bool:
    k = kid(s, name)
    return usual if k is None else k[1:] != ["no"]
