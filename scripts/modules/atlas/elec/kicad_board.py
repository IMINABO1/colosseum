"""The board in KiCad and back: a KiCad project with the same copper, rules and fast interfaces, KiCad's own check of it, and a layout that KiCad finished.

Everything written has an id made from its name in Atlas, so what KiCad says about a track comes back to that track. A layout that Atlas can't hold,
with buried vias or eight layers, stays in KiCad's file: the design keeps the file, checks it against the circuit, and its Gerbers come from KiCad.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import uuid
from collections import defaultdict
from pathlib import Path

from .. import outside
from ..doc import CommandError, Design, command
from ..importers.kicad import _open, arc_points, kid, kids, nums
from ..rules import WARNING, Context, found, rule
from .board import Board, layer_names, stackup
from .circuit import Circuit
from .library import in_words, value_text

KIND, FACTORY = "kicad-check", "kicad-factory-files"
SPACE = uuid.UUID("5f0c7c0e-6a0b-4b52-9d0a-6f1d0a7c0b11")
AT = 50.0                   # where the board's corner is on KiCad's sheet
NEAR = .002                 # mm that a thing may have moved by rounding
NOT_ASKED = ("lib_footprint_issues", "lib_footprint_mismatch", "footprint_symbol_mismatch", "silk_overlap", "silk_over_copper", "silk_edge_clearance", "text_height", "text_thickness", "missing_courtyard", "track_dangling", "via_dangling")
SECONDS = 600
WRITTEN = ".atlas-written.json"     # what Atlas put in a project folder, to tell it from what was done in KiCad
JUDGED_BY_KICAD = ("P01", "P02", "P03", "P04", "P05", "P06", "P08", "P10", "P11", "P12", "P14", "P15", "P16", "P17", "P19", "P20")      # rules that would look at Atlas's sketch when the layout is KiCad's file


# ---- finding it

def tool() -> outside.Tool:
    """KiCad's command line program: the one that was named, one installed in Windows, or one in WSL."""
    given = os.environ.get("ATLAS_KICAD_CLI")
    here = [given] if given else [shutil.which("kicad-cli"), *sorted(map(str, Path(os.environ.get("PROGRAMFILES", "C:/Program Files")).glob("KiCad/*/bin/kicad-cli.exe")), reverse=True),
                                  *map(str, Path(os.environ.get("LOCALAPPDATA", "C:/")).glob("Programs/KiCad/*/bin/kicad-cli.exe"))]
    import subprocess
    for exe in here:
        if exe and Path(exe).is_file():
            try:
                got = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=60, creationflags=outside.HIDDEN)
            except (OSError, subprocess.TimeoutExpired):
                continue
            return _new_enough(outside.Tool("KiCad", [exe], version=got.stdout.strip()))
    for start in (f"$HOME/{outside.HOME}/kicad/AppRun kicad-cli", "kicad-cli"):
        said = outside.in_linux(f'set -- {start}; "$@" version && command -v "$1"')
        if said and len(said.splitlines()) >= 2:
            version, exe = said.splitlines()[-2:]
            return _new_enough(outside.Tool("KiCad", [exe, *start.split()[1:]], linux=True, version=version.strip()))
    raise CommandError("KiCad isn't installed, and its check needs it. Install KiCad 9 or later, or say where kicad-cli is with ATLAS_KICAD_CLI")


def _new_enough(t: outside.Tool) -> outside.Tool:
    if int((re.match(r"\d+", t.version) or ["0"])[0]) < 9:
        raise CommandError(f"KiCad {t.version or 'of an unknown version'} is too old; Colosseum needs 9 or later")
    return t


# ---- writing a project

def _id(*what) -> str:
    return str(uuid.uuid5(SPACE, "/".join(map(str, what))))


def _q(text) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def _f(v) -> str:
    return f"{round(v, 4) + 0:.4f}".rstrip("0").rstrip(".")


def copper(layer: str, layers) -> str:
    return "F.Cu" if layer == "top" else "B.Cu" if layer == "bottom" else f"In{layers.index(layer)}.Cu"


class Writer:
    def __init__(self, board: Board):
        self.b, (self.x0, _, _, self.y1) = board, board.bounds
        self.nets = {n: k for k, n in enumerate(sorted({i.net for i in board.items if i.net} | {z["net"] for z in board.pcb.get("pours", [])}), 1)}
        self.names: dict[str, dict] = {}        # what each id in the file is in Atlas

    def at(self, x, y) -> tuple[float, float]:
        return AT + x - self.x0, AT + self.y1 - y

    def xy(self, p) -> str:
        return " ".join(map(_f, self.at(*p)))

    def id(self, kind: str, name: str, *more, **where) -> str:
        u = _id(kind, name, *more)
        self.names[u] = where
        return f'(uuid "{u}")'

    def net(self, name) -> str:
        return f"(net {self.nets[name]} {_q(name)})" if name else ""

    def _footprint(self, ref: str) -> str:
        b, fp = self.b, self.b.parts[ref]
        side, spot = "F" if b.side(ref) == "top" else "B", b.placement[ref]
        turn = (spot.get("rot", 0) + 180 * (side == "B")) % 360
        cos, sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        ox, oy = self.at(*spot["at"])

        def own(x, y) -> str:
            """A point of the footprint in KiCad's own coordinates for it."""
            px, py = self.at(*b.world(ref, x, y))
            dx, dy = px - ox, py - oy
            return f"{_f(dx * cos - dy * sin)} {_f(dx * sin + dy * cos)}"

        dev, sym = b.ckt.devices[ref], b.ckt.symbols[ref]
        by_num = {p.num: p.name for p in dev.pins}
        out = [f'(footprint {_q("Atlas:" + re.sub(r"[^\w.+-]", "_", fp.name))} (layer "{side}.Cu") {self.id("part", ref, symbols=[ref])} (at {_f(ox)} {_f(oy)} {turn})',
               f'(property "Reference" {_q(ref)} (at 0 0 {turn}) (layer "{side}.Fab") {self.id("reference", ref, symbols=[ref])} (effects (font (size 0.8 0.8) (thickness 0.12)){" (justify mirror)" * (side == "B")}))',
               f'(property "Value" {_q(value_text(dev, sym) or dev.title)} (at 0 0 {turn}) (layer "{side}.Fab") (hide yes) {self.id("value", ref, symbols=[ref])} (effects (font (size 0.8 0.8) (thickness 0.12)){" (justify mirror)" * (side == "B")}))',
               f"(attr {'through_hole' if any(p.drill and p.shape != 'hole' for p in fp.pads) else 'smd'})"]
        for k, s in enumerate(fp.silk):
            if s[0] == "line":
                out += [f'(fp_line (start {own(*p)}) (end {own(*q)}) (stroke (width 0.15) (type solid)) (layer "{side}.SilkS") {self.id("silk", ref, k, j, symbols=[ref])})' for j, (p, q) in enumerate(zip(s[1], s[1][1:]))]
            else:
                out.append(f'(fp_circle (center {own(s[1], s[2])}) (end {own(s[1] + s[3], s[2])}) (stroke (width 0.15) (type solid)) (fill no) (layer "{side}.SilkS") {self.id("silk", ref, k, symbols=[ref])})')
        if fp.court != (0, 0, 0, 0):
            x0, y0, x1, y1 = fp.court
            edge = fp.court_shape or [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            out += [f'(fp_line (start {own(*p)}) (end {own(*q)}) (stroke (width 0.05) (type solid)) (layer "{side}.CrtYd") {self.id("court", ref, k, symbols=[ref])})' for k, (p, q) in enumerate(zip(edge, [*edge[1:], edge[0]]))]
        for k, p in enumerate(fp.pads):
            name = by_num.get(p.num)
            pin = f"{ref}.{name or p.num}"
            if p.shape == "hole":
                out.append(f'(pad "" np_thru_hole circle (at {own(p.x, p.y)} {turn}) (size {_f(p.drill)} {_f(p.drill)}) (drill {_f(p.drill)}) (layers "*.Cu" "*.Mask") {self.id("pad", ref, k, items=[pin])})')
                continue
            net = b.ckt.net_of.get(pin) if name else None
            shape = "rect" if p.shape == "rect" and not p.corner else f"roundrect" if p.shape == "rect" else "circle" if p.w == p.h else "oval"
            ratio = f"(roundrect_rratio {_f(p.corner / min(p.w, p.h))})" if shape == "roundrect" else ""
            kind, drill, on = ("thru_hole", f"(drill {_f(p.drill)})", '"*.Cu" "*.Mask"') if p.drill else ("smd", "", f'"{side}.Cu" "{side}.Mask" "{side}.Paste"')
            out.append(f'(pad {_q(p.num)} {kind} {shape} (at {own(p.x, p.y)} {turn}) (size {_f(p.w)} {_f(p.h)}) {drill} (layers {on}) {ratio} {self.net(net)} {self.id("pad", ref, k, items=[pin])})')
        return "\n  ".join(out) + "\n)"

    def text(self) -> str:
        b, r = self.b, self.b.rules
        s, names = stackup(b.pcb), [copper(z, b.layers) for z in b.layers]
        er = b.pcb.get("laminate", {}).get("er", 4.3)
        number = lambda k: 0 if k == 0 else 2 if k == len(names) - 1 else 2 * k + 2      # as KiCad 9 numbers them
        rows = [f'({number(k)} "{n}" signal)' for k, n in enumerate(names)]
        rows += [f'({k} "{n}" user)' for k, n in ((1, "F.Mask"), (3, "B.Mask"), (5, "F.SilkS"), (7, "B.SilkS"), (13, "F.Paste"), (15, "B.Paste"), (25, "Edge.Cuts"), (29, "B.CrtYd"), (31, "F.CrtYd"), (33, "B.Fab"), (35, "F.Fab"))]
        build = []
        for k, n in enumerate(names):
            build.append(f'(layer "{n}" (type "copper") (thickness {_f(s["copper"][k])}))')
            if k < len(s["gaps"]):
                build.append(f'(layer "dielectric {k + 1}" (type "{"core" if len(names) == 2 or k % 2 else "prepreg"}") (thickness {_f(s["gaps"][k])}) (material "FR4") (epsilon_r {_f(er)}) (loss_tangent 0.02))')
        out = ['(kicad_pcb (version 20241229) (generator "atlas") (generator_version "9.0")', f'(general (thickness {_f(b.pcb.get("thickness", 1.6))}) (legacy_teardrops no))', '(paper "A3")', f'(layers {" ".join(rows)})',
               f'(setup (stackup {" ".join(build)} (copper_finish "None") (dielectric_constraints no)) (pad_to_mask_clearance 0.05) (allow_soldermask_bridges_in_footprints yes))', '(net 0 "")', *(f"(net {k} {_q(n)})" for n, k in self.nets.items())]
        out += [self._footprint(ref) for ref in b.parts]
        for k, h in enumerate(b.holes):
            x, y = map(_f, self.at(*h["at"]))
            out.append(f'(footprint "Atlas:Hole" (layer "F.Cu") {self.id("hole", k, items=[f"hole {k + 1}"])} (at {x} {y}) (property "Reference" "H{k + 1}" (at 0 0) (layer "F.Fab") (hide yes) {self.id("holename", k)} (effects (font (size 0.8 0.8) (thickness 0.12)))) (attr exclude_from_pos_files exclude_from_bom)'
                       f' (pad "" np_thru_hole circle (at 0 0) (size {_f(h["d"])} {_f(h["d"])}) (drill {_f(h["d"])}) (layers "*.Cu" "*.Mask") {self.id("holepad", k, items=[f"hole {k + 1}"])}))')
        out += [f'(gr_line (start {self.xy(p)}) (end {self.xy(q)}) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts") {self.id("edge", k, items=["the edge"])})' for k, (p, q) in enumerate(zip(b.outline, [*b.outline[1:], b.outline[0]]))]
        for tid, t in b.pcb.get("tracks", {}).items():
            out += [f'(segment (start {self.xy(p)}) (end {self.xy(q)}) (width {_f(t["w"])}) (layer "{copper(t["layer"], b.layers)}") (net {self.nets[t["net"]]}) {self.id("track", tid, k, items=[tid], nets=[t["net"]])})' for k, (p, q) in enumerate(zip(t["pts"], t["pts"][1:]))]
        out += [f'(via (at {self.xy(v["at"])}) (size {_f(r["via"])}) (drill {_f(r["via_drill"])}) (layers "F.Cu" "B.Cu") (net {self.nets[v["net"]]}) {self.id("via", vid, items=[vid], nets=[v["net"]])})' for vid, v in b.pcb.get("vias", {}).items()]
        for z in b.pcb.get("pours", []):
            out.append(f'(zone (net {self.nets[z["net"]]}) (net_name {_q(z["net"])}) (layer "{copper(z["layer"], b.layers)}") {self.id("pour", z["layer"], items=[f"the {z['layer']} pour"], nets=[z["net"]])} (hatch edge 0.5) (connect_pads yes (clearance {_f(max(r["pour_clearance"], r["clearance"]))}))'
                       f' (min_thickness {_f(max(r["grid"], .1))}) (filled_areas_thickness no) (fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3)) (polygon (pts {" ".join(f"(xy {self.xy(p)})" for p in b.outline)})))')
        return "\n".join(out) + "\n)\n"

    def project(self, name: str) -> str:
        """The project file: the rules this board was drawn to, and a net class for each fast interface."""
        r, fast = self.b.rules, self.b.pcb.get("fast", {})
        usual = {"name": "Default", "clearance": r["clearance"], "track_width": r["track"], "via_diameter": r["via"], "via_drill": r["via_drill"], "microvia_diameter": .3, "microvia_drill": .1, "diff_pair_width": r["track"], "diff_pair_gap": r["clearance"], "diff_pair_via_gap": .25,
                 "bus_width": 12, "wire_width": 6, "line_style": 0, "pcb_color": "rgba(0, 0, 0, 0.000)", "schematic_color": "rgba(0, 0, 0, 0.000)", "priority": 2147483647}
        classes = [usual, *({**usual, "name": k, "priority": n} for n, k in enumerate(fast))]
        from .signals import members
        return json.dumps({"board": {"design_settings": {"rules": {"min_clearance": r["clearance"], "min_copper_edge_clearance": r["edge"], "min_track_width": r["min_track"], "min_via_annular_width": r["annular"], "min_via_diameter": min(r["via"], .5), "min_through_hole_diameter": min(r["via_drill"], .3),
                                                                 "min_hole_clearance": min(r["clearance"], .25), "min_hole_to_hole": .25, "solder_mask_to_copper_clearance": 0.0, "min_connection": 0.0},
                                                       "rule_severities": {k: "ignore" for k in NOT_ASKED}}},
                           "meta": {"filename": f"{name}.kicad_pro", "version": 3},
                           "net_settings": {"classes": classes, "meta": {"version": 4}, "netclass_assignments": {n: [k] for k, g in fast.items() for n in members(g)}, "netclass_patterns": []}}, indent=1)

    def wishes(self) -> str:
        """KiCad's custom rules: what the fast interfaces need, and room round holes without copper."""
        out = ["(version 1)", f'(rule "room round holes" (constraint hole_clearance (min {_f(self.b.rules["edge"])}mm)) (condition "A.Pad_Type == \'NPTH, mechanical\'"))']
        for name, g in self.b.pcb.get("fast", {}).items():
            on = f'(condition "A.hasNetclass(\'{name}\')")'
            if "longest" in g:
                out.append(f'(rule "{name} length" (constraint length (max {_f(g["longest"])}mm)) {on})')
        return "\n".join(out) + "\n"


def basis(data: dict) -> str:
    """What KiCad's answer rests on: the board, and which pin is on which net."""
    ckt = Circuit(data)
    return outside.digest({"pcb": data["pcb"], "nets": ckt.net_of, "parts": {r: [s["type"], s.get("footprint")] for r, s in ckt.symbols.items()}, "file": _file_digest(data)})


def _file_digest(data) -> str:
    return data["pcb"].get("kicad", {}).get("sha256", "")


def write(design, folder: Path) -> tuple[list[Path], Writer]:
    b = Board(Circuit(design.data))
    if not b.exists:
        raise CommandError("there is no board to give to KiCad; make one with set_board")
    w = Writer(b)
    out = []
    for end, text in ((".kicad_pcb", w.text()), (".kicad_pro", w.project("board")), (".kicad_dru", w.wishes())):
        out.append(folder / f"board{end}")
        out[-1].write_text(text, encoding="utf-8", newline="\n")
    return out, w


def project(design) -> tuple[Path, str]:
    """The board as a KiCad project beside the design, for a person to work on, and a word about it. One that was changed since it was written is left as it is."""
    if own := design.data["pcb"].get("kicad"):
        return design.root / own["file"], "The layout is in KiCad's own file already, so nothing was written."
    n, said = 1, ""
    while _touched(folder := design.root / "kicad" / f"board{f'-{n}' * (n > 1)}"):
        n, said = n + 1, f"The one in {folder.name} was changed since Colosseum wrote it, so it was left alone. "
    folder.mkdir(parents=True, exist_ok=True)
    files, _ = write(design, folder)
    (folder / WRITTEN).write_text(json.dumps({f.name: outside.digest(f.read_bytes()) for f in files}), encoding="utf-8")
    return files[0], said


def _touched(folder: Path) -> bool:
    if not folder.exists():
        return False
    try:
        was = json.loads((folder / WRITTEN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return any(folder.iterdir())
    return any((folder / k).is_file() and outside.digest((folder / k).read_bytes()) != v for k, v in was.items())


# ---- KiCad's check

def check(design) -> dict:
    """Let KiCad fill the pours again and check the board with its own geometry. The record says what it found, in Atlas's names."""
    b = Board(Circuit(design.data))
    if not b.exists:
        raise CommandError("there is no board to check")
    own = design.data["pcb"].get("kicad")
    with outside.Work(design.root, KIND, "board", basis(design.data), design.data, {"not asked": list(NOT_ASKED)} if not own else {"layout": own["file"]}) as job:
        exe = tool()
        names = {}
        if own:
            _take_along(design, own, job)
            for text in differences(design):
                job.find(text)
        else:
            w = Writer(b)
            for end, text in ((".kicad_pcb", w.text()), (".kicad_pro", w.project("board")), (".kicad_dru", w.wishes())):
                job.put(f"board{end}", text)
            names = w.names
        job.run(exe, ["pcb", "drc", "--format", "json", "--severity-all", "--units", "mm", "--refill-zones", "--save-board", "--output", "check.json", "board.kicad_pcb"], SECONDS)
        job.out("check.json", "board.kicad_pcb")
        got = json.loads(job.read("check.json"))
        if not isinstance(got.get("violations"), list) or not isinstance(got.get("unconnected_items"), list):
            raise CommandError("KiCad's answer has no list of problems, so it can't be relied on")
        place = lambda p: [round(p["x"] - AT + w.x0, 2), round(w.y1 + AT - p["y"], 2)] if not own else [round(p["x"], 2), round(p["y"], 2)]
        for v in (*got["violations"], *got["unconnected_items"]):
            items = v.get("items", [])
            where = defaultdict(list)
            for i in items:
                for k, x in names.get(i.get("uuid"), {}).items():
                    where[k] += [y for y in x if y not in where[k]]
            texts = [i.get("description", "") for i in items]
            who = in_words(list(dict.fromkeys((*where["items"], *where["symbols"])))) or "; ".join(texts[:2])
            job.find(f"{v.get('description', v.get('type', 'a problem'))}: {who}.", "note" if v.get("excluded") else v.get("severity", "error"), type=v.get("type"), point=place(items[0]["pos"]) if items and items[0].get("pos") else None, **where)
        job.measure(errors=sum(f["severity"] == "error" for f in job.record["findings"]), warnings=sum(f["severity"] == "warning" for f in job.record["findings"]), unconnected=len(got["unconnected_items"]))
        if not own:
            job.note(f"KiCad wasn't asked about: {', '.join(x.replace('_', ' ') for x in NOT_ASKED)}. The parts come without a schematic, so it didn't compare the two; Colosseum's own rules do.")
        return job.end()


def factory_files(design) -> dict:
    """Gerbers, drill files, placement and a netlist made by KiCad from the layout, after its check passed for exactly this design."""
    done = outside.latest(design.root, KIND, "board")
    now, why = outside.state(design.root, done, basis(design.data))
    if now != outside.PASS:
        raise CommandError(f"KiCad's check of this board is {now}, so no files were made. {why} Run it again and fix what it finds")
    with outside.Work(design.root, FACTORY, "board", basis(design.data), design.data, {"check": done["id"]}) as job:
        exe = tool()
        checked = outside.folder_of(design.root, done)
        for f in ("board.kicad_pcb", "board.kicad_pro", "board.kicad_dru"):
            if (checked / f).is_file():
                job.put(f, (checked / f).read_bytes())
        root = _open(job.folder / "board.kicad_pcb")
        layers = [x[1] for x in kid(root, "layers")[1:] if isinstance(x, list) and x[1].endswith(".Cu")]
        (job.folder / "gerbers").mkdir()
        job.run(exe, ["pcb", "export", "gerbers", "--output", "gerbers/", "--layers", ",".join([*layers, "F.Mask", "B.Mask", "F.Paste", "B.Paste", "F.Silkscreen", "B.Silkscreen", "Edge.Cuts"]), "board.kicad_pcb"], SECONDS)
        job.run(exe, ["pcb", "export", "drill", "--output", "gerbers/", "--format", "excellon", "--excellon-separate-th", "--generate-map", "--map-format", "gerberx2", "board.kicad_pcb"], SECONDS)
        job.run(exe, ["pcb", "export", "ipcd356", "--output", "netlist.d356", "board.kicad_pcb"], SECONDS)
        job.run(exe, ["pcb", "export", "pos", "--output", "placement.csv", "--format", "csv", "--units", "mm", "board.kicad_pcb"], SECONDS)
        made = sorted(f.relative_to(job.folder).as_posix() for f in (job.folder / "gerbers").iterdir())
        plots = [f for f in made if re.search(r"\.g(tl|bl|\d+|p\d+|br)$", f, re.I)]
        if len(plots) < len(layers) + 1 or not any(f.lower().endswith(".drl") for f in made):
            raise CommandError(f"KiCad made {len(plots)} plots for {len(layers)} copper layers and an edge, so the set isn't whole")
        job.out(*made, "netlist.d356", "placement.csv")
        job.measure(copper_layers=len(layers), files=len(made))
        return job.end()


# ---- a layout from KiCad

def _nets_of(root) -> dict[str, dict[str, str]]:
    """The net of every pad: reference, pad, net."""
    out = defaultdict(dict)
    for f in kids(root, "footprint"):
        ref = _ref(f)
        for p in kids(f, "pad"):
            if p[1] and (n := kid(p, "net")) and n[-1]:
                out[ref][p[1]] = n[-1]
    return out


def _ref(f) -> str:
    return next((p[2] for p in kids(f, "property") if p[1] == "Reference"), "")


def _parity(data: dict, root) -> list[str]:
    """Where the pads of a KiCad board are joined in another way than the circuit."""
    ckt, theirs, out = Circuit(data), _nets_of(root), []
    b = Board(ckt)
    pads = {ref: {p.num for p in b.parts[ref].pads if p.shape != "hole"} for ref in b.parts}
    here = {_ref(f) for f in kids(root, "footprint")}
    if lost := [r for r in b.parts if r not in here]:
        out.append(f"{in_words(lost)} {'is' if len(lost) == 1 else 'are'} on the board in Colosseum and not in KiCad's.")
    if extra := sorted(r for r in here if r and r not in ckt.symbols and any(theirs.get(r, {}).values())):
        out.append(f"{in_words(extra)} {'is' if len(extra) == 1 else 'are'} in KiCad's board and not in the circuit.")
    mine, other = defaultdict(set), defaultdict(set)
    for ref in here & set(ckt.symbols):
        dev = ckt.devices[ref]
        for p in dev.pins:
            net = ckt.net_of.get(f"{ref}.{p.name}")
            if net and p.num in theirs.get(ref, {}):
                mine[net].add(theirs[ref][p.num])
                other[theirs[ref][p.num]].add(net)
            elif net and len(ckt.pins_on(net)) > 1 and p.num in pads.get(ref, {p.num}):
                out.append(f"{ref}.{p.name} is on {net} in the circuit and on nothing in KiCad's board.")
    out += [f"{net} is {len(v)} nets in KiCad's board: {in_words(sorted(v))}." for net, v in mine.items() if len(v) > 1]
    out += [f"KiCad's net {net} joins {in_words(sorted(v))}, which are apart in the circuit." for net, v in other.items() if len(v) > 1]
    return out


def _what_is_lost(b: Board, root) -> list[str]:
    """What this KiCad board has that a board in Atlas can't hold."""
    out = []
    layers = [x[1] for x in kid(root, "layers")[1:] if isinstance(x, list) and x[1].endswith(".Cu")]
    if len(layers) != len(b.layers):
        out.append(f"it has {len(layers)} copper layers, not {len(b.layers)}")
    vias = kids(root, "via")
    if n := sum(bool({"blind", "buried", "micro"} & {x for x in v if isinstance(x, str)}) or not {"F.Cu", "B.Cu"} <= set(kid(v, "layers") or ()) for v in vias):
        out.append(f"{n} via{'s' * (n != 1)} join{'s' * (n == 1)} only some layers")
    if n := sum(abs(nums(v, "size")[0] - b.rules["via"]) > NEAR or abs((nums(v, "drill") or [0])[0] - b.rules["via_drill"]) > NEAR for v in vias):
        out.append(f"{n} via{'s have' if n != 1 else ' has'} another size than the {b.rules['via']:g} mm of this board")
    if turned := [_ref(f) for f in kids(root, "footprint") if (*nums(f, "at"), 0)[2] % 90 > .01 and (*nums(f, "at"), 0)[2] % 90 < 89.99]:
        out.append(f"{in_words(turned)} {'is' if len(turned) == 1 else 'are'} turned by an odd angle")
    pours = {(z["layer"]): z["net"] for z in b.pcb.get("pours", [])}
    zones = [z for z in kids(root, "zone")]
    if n := sum(kid(z, "keepout") is not None for z in zones):
        out.append(f"{n} keep-out area{'s' * (n != 1)}")
    whole = _area([tuple(p) for p in b.outline])
    for z in zones:
        if kid(z, "keepout"):
            continue
        size = max((_area([tuple(float(v) for v in xy[1:3]) for xy in kids(kid(p, "pts") or [], "xy")]) for p in kids(z, "polygon")), default=0)
        on = [n for n in b.layers if copper(n, b.layers) in ((kid(z, "layer") or kid(z, "layers") or [])[1:])]
        if size < .9 * whole or len(on) != 1 or on[0] not in pours:
            out.append("a copper area that doesn't fill a whole layer, or on a layer that has none in Colosseum")
            break
    if n := sum(str(s[0]).startswith("gr_") and (kid(s, "layer") or ["", ""])[1].endswith(".Cu") for s in root if isinstance(s, list) and s):
        out.append(f"{n} drawing{'s' * (n != 1)} in copper")
    return out


def _area(pts) -> float:
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, [*pts[1:], pts[0]]))) / 2 if pts else 0


@command
def layout_from_kicad(d: Design, file: str, keep_in_kicad: bool = False):
    """Take over the layout of a .kicad_pcb that began as this board (atlas_kicad writes it): where the parts are, the tracks and the vias. Nothing is taken over if anything would be lost or joined in another way than the circuit.
    keep_in_kicad: for a layout that Colosseum can't hold, such as one with more layers or buried vias. The design keeps KiCad's file, its factory files come from KiCad, and the board in Colosseum is only a sketch of it. detach_kicad ends that."""
    path = Path(file)
    if path.suffix != ".kicad_pcb" or not path.is_file():
        raise CommandError(f"{file} isn't a KiCad board (.kicad_pcb)")
    root = _open(path)
    if root[0] != "kicad_pcb":
        raise CommandError(f"{path.name} isn't a KiCad board")
    b = Board(Circuit(d.data))
    if not b.exists:
        raise CommandError("there is no board in this design to compare it with; import the whole KiCad project instead")
    if wrong := _parity(d.data, root):
        raise CommandError(f"KiCad's board isn't wired like the circuit, so nothing was taken over: {' '.join(wrong[:4])}")
    if keep_in_kicad:
        if d.root is None:
            raise CommandError("only a design in a folder can keep KiCad's file")
        raw = path.read_bytes()
        sha = outside.digest(raw)
        to = d.root / "kicad" / sha[:12]
        to.mkdir(parents=True, exist_ok=True)
        (to / "board.kicad_pcb").write_bytes(raw)
        for end in (".kicad_pro", ".kicad_dru"):
            if path.with_suffix(end).is_file():
                shutil.copyfile(path.with_suffix(end), to / f"board{end}")
        rest = {f.name: outside.digest(f.read_bytes()) for f in to.iterdir()}
        d.data["pcb"]["kicad"] = {"file": f"kicad/{sha[:12]}/board.kicad_pcb", "sha256": outside.digest(rest), "layers": sum(isinstance(x, list) and x[1].endswith(".Cu") for x in kid(root, "layers")[1:])}
        return f"The layout stays in KiCad's file, {d.data['pcb']['kicad']['layers']} copper layers."
    if lost := _what_is_lost(b, root):
        raise CommandError(f"Colosseum can't hold this layout without losing something: {'; '.join(lost)}. Nothing was taken over. With keep_in_kicad=true the design keeps KiCad's file as the real layout")
    _take_over(d, b, root)


def _take_over(d: Design, b: Board, root):
    pcb = d.data["pcb"]
    edges = [s for s in root if isinstance(s, list) and str(s[0]).startswith("gr_") and (kid(s, "layer") or ["", ""])[1] == "Edge.Cuts"]
    pts = [nums(s, k)[:2] for s in edges for k in ("start", "end") if kid(s, k)]
    if any(s[0] != "gr_line" for s in edges) or not pts:
        raise CommandError("the board's edge was redrawn in KiCad; set it in Colosseum first")
    want = {tuple(round(v, 2) for v in Writer(b).at(*p)) for p in b.outline}
    if {tuple(round(v, 2) for v in p) for p in pts} != want:
        raise CommandError("the board's edge or its place on the sheet changed in KiCad; set the outline in Colosseum and write the KiCad project again")
    x0, y1 = b.bounds[0], b.bounds[3]
    back = lambda p: [round(p[0] - AT + x0, 4) + 0, round(y1 + AT - p[1], 4) + 0]
    names = {n[-1]: n[-1] for n in kids(root, "net")} | {n: n for f in _nets_of(root).values() for n in f.values()}
    by_number = {n[1]: n[2] for n in kids(root, "net") if len(n) > 2}
    ckt = b.ckt
    mine = {}
    for ref, pads in _nets_of(root).items():
        for p in ckt.devices[ref].pins if ref in ckt.symbols else ():
            if p.num in pads:
                mine[pads[p.num]] = ckt.net_of[f"{ref}.{p.name}"]

    def net(item) -> str:
        n = kid(item, "net")
        name = by_number.get(n[1], names.get(n[1], n[-1])) if n else ""
        if name not in mine:
            raise CommandError(f"a track in KiCad is on {name or 'no net'}, which reaches no part of the circuit; give it a net or delete it there")
        return mine[name]

    for f in kids(root, "footprint"):
        if (ref := _ref(f)) in b.placement:
            x, y, turn = (*nums(f, "at"), 0)[:3]
            under = (kid(f, "layer") or ["", ""])[1] == "B.Cu"
            pcb["placement"][ref] = {**{k: v for k, v in b.placement[ref].items() if k not in ("at", "rot", "side")}, "at": back((x, y)), "rot": round(turn + 180 * under) % 360, **({"side": "bottom"} if under else {})}
    side = {copper(z, b.layers): z for z in b.layers}
    old = {_id("track", t, k): t for t, x in pcb.get("tracks", {}).items() for k in range(len(x["pts"]))}
    pieces, from_kicad = defaultdict(list), []
    for s in (*kids(root, "segment"), *kids(root, "arc")):
        a, c = nums(s, "start"), nums(s, "end")
        path = arc_points(a, nums(s, "mid"), c, 5) if s[0] == "arc" else [a, c]
        one = {"net": net(s), "layer": side[kid(s, "layer")[1]], "w": nums(s, "width")[0], "pts": [back(p) for p in path]}
        was = old.get((kid(s, "uuid") or ["", ""])[1])
        (pieces[was] if was else from_kicad).append(one)
    tracks = {}
    for tid, parts in pieces.items():
        whole = _chain(parts)
        if whole is None:
            from_kicad += parts
        else:
            tracks[tid] = whole
    k = max((int(m[1]) for t in (*pcb.get("tracks", {}), *tracks) if (m := re.fullmatch(r"T(\d+)", t))), default=0)
    for n, one in enumerate(from_kicad, k + 1):
        tracks[f"T{n}"] = one
    pcb["tracks"] = tracks
    known = {_id("via", v): v for v in pcb.get("vias", {})}
    vias, fresh = {}, []
    for v in kids(root, "via"):
        one = {"net": net(v), "at": back(nums(v, "at"))}
        was = known.get((kid(v, "uuid") or ["", ""])[1])
        if was:
            vias[was] = one
        else:
            fresh.append(one)
    k = max((int(m[1]) for t in (*known.values(), *vias) if (m := re.fullmatch(r"V(\d+)", t))), default=0)
    vias |= {f"V{n}": one for n, one in enumerate(fresh, k + 1)}
    pcb["vias"] = vias


def _chain(parts: list[dict]) -> dict | None:
    """Pieces of one track, in order, as one track again, if they still are one."""
    if len({(p["net"], p["layer"], p["w"]) for p in parts}) > 1:
        return None
    pts = list(parts[0]["pts"])
    left = parts[1:]
    while left:
        for p in left:
            q = p["pts"]
            if math.dist(pts[-1], q[0]) < NEAR:
                pts += q[1:]
            elif math.dist(pts[0], q[-1]) < NEAR:
                pts = [*q[:-1], *pts]
            else:
                continue
            left.remove(p)
            break
        else:
            return None
    return {**parts[0], "pts": pts}


@command
def detach_kicad(d: Design):
    """The board in Colosseum is the real layout again, and no longer the KiCad file."""
    if not d.data["pcb"].pop("kicad", None):
        raise CommandError("this design has no KiCad layout")


def _own_files(root, own: dict) -> dict[str, bytes] | None:
    """The KiCad files this design keeps, or None if they aren't the ones it took over."""
    try:
        files = {f.name: f.read_bytes() for f in (root / own["file"]).parent.iterdir()}
    except OSError:
        return None
    return files if outside.digest({k: outside.digest(v) for k, v in files.items()}) == own["sha256"] else None


def _changed(own: dict) -> str:
    return f"{own['file']} was changed or removed after the design took it over"


def _take_along(design, own: dict, job):
    files = _own_files(design.root, own)
    if files is None:
        raise CommandError(f"{_changed(own)}. Take it over again with layout_from_kicad")
    for name, raw in files.items():
        job.put(name, raw)


def differences(design) -> list[str]:
    """Where the KiCad file this design keeps is wired in another way than its circuit is now."""
    return _parity(design.data, _open(design.root / design.data["pcb"]["kicad"]["file"]))


def for_making(design, folder: Path, draft: bool = False) -> list[Path]:
    """What goes to the factory when the layout is KiCad's file: that file, and what KiCad made of it after its check. A draft of a layout that didn't pass has no factory files."""
    own, out = design.data["pcb"]["kicad"], []
    files = _own_files(design.root, own)
    if files is None:
        raise CommandError(f"{_changed(own)}. Take it over again with layout_from_kicad")
    for name, raw in files.items():
        out.append(folder / "kicad" / name)
        out[-1].parent.mkdir(parents=True, exist_ok=True)
        out[-1].write_bytes(raw)
    now = basis(design.data)
    state, why = outside.state(design.root, outside.latest(design.root, KIND, "board"), now)
    if state != outside.PASS:
        if not draft:
            raise CommandError(f"KiCad's check of this board is {state}. {why} Run it again and fix what it finds")
        return out
    r = outside.latest(design.root, FACTORY, "board")
    if outside.state(design.root, r, now)[0] != outside.PASS:
        r = factory_files(design)
    if r["verdict"] != outside.PASS:
        raise CommandError(f"KiCad's factory files are {r['verdict']}. {r['why']}")
    for name in r["files"]:
        out.append(folder / name)
        out[-1].parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(outside.folder_of(design.root, r) / name, out[-1])
    return out


@rule("P13", "The layout is in KiCad", "board")
def in_kicad(ctx):
    """When KiCad's file is the real layout, only KiCad can check it, and its check has to be of the design as it is now."""
    own = ctx.data["pcb"].get("kicad")
    if not own or ctx.design.root is None:
        return
    if _own_files(ctx.design.root, own) is None:
        yield found(f"{_changed(own)}, so no check of it counts.", "Take it over again with layout_from_kicad.", title="KiCad's file was changed", kind="changed", items=["layout"])
        return
    r = outside.latest(ctx.design.root, KIND, "board")
    now, why = outside.state(ctx.design.root, r, basis(ctx.data))
    if now == outside.FAIL:
        for f in r["findings"]:
            if f["severity"] in ("error", "warning"):
                yield found(f"KiCad: {f['message']}", "Fix it in KiCad and take the layout over again.", severity=WARNING if f["severity"] == "warning" else "", items=f.get("items", []), symbols=f.get("symbols", []), kind=f.get("type", ""))
    elif now != outside.PASS:
        yield found(f"The real layout is KiCad's file, and KiCad's check of it is {now}. {why}", "Run KiCad's check.", title="KiCad's check is missing", kind=now, items=["layout"])
    unseen = ["whether its tracks and vias carry their current", *["the impedance of its fast tracks"] * bool(ctx.data["pcb"].get("fast")), *["the crosstalk between its tracks"] * bool(ctx.data["pcb"].get("fast") or ctx.data["pcb"].get("crosstalk")), *["what its supplies lose"] * bool(ctx.data["pcb"].get("supplies"))]
    yield found(f"KiCad doesn't check {in_words(unseen)}, and Colosseum can't see this layout.", "Work that out for KiCad's layout by hand, or give Colosseum a layout that it can hold.", severity=WARNING, title="Not checked in KiCad's layout", kind="unseen", items=["layout"])
