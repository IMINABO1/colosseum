"""Files for the outside world: STEP and STL for parts, Gerber, drill and an etching sheet for the board, what an assembly house needs, a parts list, pins for the code."""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path

from .doc import CommandError
from .rules import NOT_AS_MEANT, Context, check


def step(design, folder: Path) -> list[Path]:
    from build123d import Compound, export_step, export_stl
    from .mech.model import Model
    m = Model.of(design)
    out = []
    shapes = []
    for c in m.components.values():
        s = c.shape
        s.label = c.id
        shapes.append(s)
    if shapes:
        p = folder / "assembly.step"
        export_step(Compound(children=shapes), str(p))
        out.append(p)
    done, taken = set(), {"assembly", "board", "parts"}
    for c in m.components.values():
        if c.part in done or "library" in design.data["parts"][c.part]:
            continue
        done.add(c.part)
        name = c.part
        while name.lower() in taken:
            name += "_part"
        taken.add(name.lower())
        for ext, fn in (("step", export_step), ("stl", export_stl)):
            p = folder / f"{name}.{ext}"
            fn(c.built.solid, str(p))
            out.append(p)
    return out


def _g(v):
    return str(int(round(v * 1e6)))


def gerber(design, folder: Path) -> list[Path]:
    """RS-274X layers, 4.6 mm format, and Excellon drill files. A board with inner layers also gets a job file, which tells the factory its stack-up."""
    from .draw.board2d import _runs
    from .elec.board import LAYERS
    b = Context(design).board
    if not b.exists:
        return []
    out, funcs, count = [], {}, len(b.layers)

    def write(name, func, body):
        funcs[f"board{name}"] = func
        head = ["G04 Colosseum*", f"%TF.FileFunction,{func}*%", "%FSLAX46Y46*%", "%MOMM*%", "%LPD*%"]
        p = folder / f"board{name}"
        p.write_text("\n".join([*head, *body, "M02*"]) + "\n", encoding="ascii")
        out.append(p)

    def region(pts):
        return ["G36*", f"X{_g(pts[0][0])}Y{_g(pts[0][1])}D02*", "G01*", *[f"X{_g(x)}Y{_g(y)}D01*" for x, y in [*pts[1:], pts[0]]], "G37*"]

    def layer(items, grow=0.0, pours=(), lines=()):
        aps, body = {}, []

        def ap(d):
            d = round(d, 4)
            aps.setdefault(d, 10 + len(aps))
            return f"D{aps[d]}*"

        for z in pours:
            _, mask, _ = z
            x0, y0, _, _ = b.bounds
            g = b.rules["grid"]
            for i0, i1, j0, j1 in _runs(mask):
                xa, xb, ya, yb = x0 + (i0 - .5) * g, x0 + (i1 + .5) * g, y0 + (j0 - .5) * g, y0 + (j1 + .5) * g
                body += region([(xa, ya), (xb, ya), (xb, yb), (xa, yb)])
        for it in items:
            if len(it.pts) == 1:
                body += [ap(2 * (it.r + grow)), f"X{_g(it.pts[0][0])}Y{_g(it.pts[0][1])}D03*"]
            elif len(it.pts) == 2:
                body += [ap(2 * (it.r + grow)), f"X{_g(it.pts[0][0])}Y{_g(it.pts[0][1])}D02*", "G01*", f"X{_g(it.pts[1][0])}Y{_g(it.pts[1][1])}D01*"]
            else:
                body += region(it.outline(grow))
        for pts, w in lines:
            body += [ap(w), f"X{_g(pts[0][0])}Y{_g(pts[0][1])}D02*", "G01*", *[f"X{_g(x)}Y{_g(y)}D01*" for x, y in pts[1:]]]
        return [f"%ADD{n}C,{d:.4f}*%" for d, n in aps.items()] + body

    pads = lambda side: [i for i in b.items if i.kind in ("pad", "hole") and side in i.layers]
    inner = [(z, f"-In{k}_Cu.g{k + 1}", f"Copper,L{k + 1},Inr") for k, z in enumerate(b.layers) if z not in LAYERS]
    for side, name, n in (("top", "-F_Cu.gtl", "Copper,L1,Top"), *inner, ("bottom", "-B_Cu.gbl", f"Copper,L{count},Bot")):
        write(name, n, layer([i for i in b.items if side in i.layers and i.kind != "hole"], pours=[b.pours[side]] if side in b.pours else ()))
    write("-F_Mask.gts", "Soldermask,Top", layer(pads("top"), .05))
    write("-B_Mask.gbs", "Soldermask,Bot", layer(pads("bottom"), .05))
    write("-F_Paste.gtp", "Paste,Top", layer([i for i in pads("top") if not i.drill]))
    ring = lambda x, y, r: [(x + r * math.cos(k * math.pi / 24), y + r * math.sin(k * math.pi / 24)) for k in range(49)]
    silk = lambda side: [([b.world(r, *p) for p in (s[1] if s[0] == "line" else ring(*s[1:4]))], .15) for r, fp in b.parts.items() if b.side(r) == side for s in fp.silk]
    write("-F_Silkscreen.gto", "Legend,Top", layer((), lines=silk("top")))
    if any(b.side(r) == "bottom" for r in b.parts):
        write("-B_Paste.gbp", "Paste,Bot", layer([i for i in pads("bottom") if not i.drill]))
        write("-B_Silkscreen.gbo", "Legend,Bot", layer((), lines=silk("bottom")))
    write("-Edge_Cuts.gm1", "Profile,NP", layer((), lines=[([*b.outline, b.outline[0]], .1)]))
    bare = [(round(h["d"], 3), tuple(h["at"])) for h in b.holes]

    def drill(name, holes, func=""):
        drills: dict[float, set] = {}
        for d, at in holes:
            drills.setdefault(d, set()).add(at)
        lines = ["M48", *([f"; #@! TF.FileFunction,{func}"] if func else []), "METRIC,TZ", *[f"T{n}C{d:.3f}" for n, d in enumerate(sorted(drills), 1)], "%", "G90", "G05"]
        for n, d in enumerate(sorted(drills), 1):
            lines += [f"T{n}", *[f"X{x:.3f}Y{y:.3f}" for x, y in sorted(drills[d])]]
        p = folder / f"board{name}"
        p.write_text("\n".join([*lines, "M30"]) + "\n", encoding="ascii")
        funcs[p.name] = func
        out.append(p)

    if count == 2:
        drill(".drl", [*((round(i.drill, 3), i.center) for i in b.items if i.drill), *bare])
        return out
    drill("-PTH.drl", [(round(i.drill, 3), i.center) for i in b.items if i.drill and i.kind != "hole"], f"Plated,1,{count},PTH")
    if bare := [*((round(i.drill, 3), i.center) for i in b.items if i.kind == "hole"), *bare]:
        drill("-NPTH.drl", bare, f"NonPlated,1,{count},NPTH")
    p = folder / "board.gbrjob"
    p.write_text(json.dumps(_job(b, design.data["name"], funcs), indent=1), encoding="utf-8")
    return [*out, p]


def _job(b, name: str, funcs: dict[str, str]) -> dict:
    """The Gerber job file: the size, the layers in order and how thick each is."""
    import uuid
    from .elec.board import stackup
    stack, (x0, y0, x1, y1) = stackup(b.pcb), b.bounds
    cu = ["F.Cu", *(f"In{k}.Cu" for k in range(1, len(b.layers) - 1)), "B.Cu"]
    layers = []
    for k, t in enumerate(stack["copper"]):
        layers.append({"Type": "Copper", "Thickness": t, "Name": cu[k]})
        if k < len(stack["gaps"]):
            layers.append({"Type": "Dielectric", "Thickness": stack["gaps"][k], "Material": "FR4", "Name": f"{cu[k]}/{cu[k + 1]}"})
    return {"Header": {"GenerationSoftware": {"Vendor": "Colosseum", "Application": "Colosseum", "Version": "1"}},
            "GeneralSpecs": {"ProjectId": {"Name": name, "GUID": str(uuid.uuid5(uuid.NAMESPACE_URL, name)), "Revision": "1"}, "Size": {"X": round(x1 - x0, 3), "Y": round(y1 - y0, 3)},
                             "LayerNumber": len(b.layers), "BoardThickness": round(b.pcb.get("thickness", 1.6), 3)},
            "DesignRules": [{"Layers": w, "PadToPad": b.rules["clearance"], "PadToTrack": b.rules["clearance"], "TrackToTrack": b.rules["clearance"], "MinLineWidth": b.rules["min_track"]} for w in ("Outer", "Inner")],
            "FilesAttributes": [{"Path": k, "FileFunction": f, "FilePolarity": "Negative" if f.startswith("Soldermask") else "Positive"} for k, f in funcs.items() if not k.endswith(".drl")],
            "MaterialStackup": layers}


def _plain(text: str) -> str:
    return text.replace("Ω", "ohm").replace("µ", "u").encode("ascii", "replace").decode()


def assembly_files(design, folder: Path) -> list[Path]:
    """For a board the factory solders the parts on: where each part goes, and what to order. Written only when the design asks for it.

    The place of a part is the middle of its pads, in the same coordinates as the Gerbers. Its rotation is counter-clockwise, and underneath it is as seen from below."""
    from .elec.sourcing import JLC, lines
    b = Context(design).board
    if not b.exists or not b.pcb.get("assembled"):
        return []
    rows, spots = lines(b), []
    for ref in sorted((r for row in rows for r in row["refs"]), key=_by_number):
        pads, under = [p for p in b.parts[ref].pads if p.shape != "hole"], b.side(ref) == "bottom"
        xs, ys = [p.x + s * p.w / 2 for p in pads for s in (-1, 1)], [p.y + s * p.h / 2 for p in pads for s in (-1, 1)]
        x, y = b.world(ref, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        rot = b.placement[ref].get("rot", 0)
        turn = b.ckt.symbols[ref].get("sourcing", {}).get("turn", 0)
        spots.append([ref, f"{x:.4f}", f"{y:.4f}", "Bottom" if under else "Top", f"{((-rot if under else rot) + turn) % 360:g}"])
    sellers = {row["supplier"].lower() for row in rows if row.get("supplier")}
    head = ["Comment", "Designator", "Footprint", "JLCPCB Part #" if sellers and sellers <= JLC else "Supplier Part Number", "Quantity", "Manufacturer Part Number", "Manufacturer", "Supplier", "Unit Price", "Currency", "Price Read", "Price Source"]
    keys = ("mpn", "manufacturer", "supplier", "unit_price", "currency", "price_date", "price_source")
    bom = [[_plain(row["value"]), ",".join(sorted(row["refs"], key=_by_number)), row["footprint"], row.get("order_number", ""), len(row["refs"]), *(row.get(k, "") for k in keys)]
           for row in sorted(rows, key=lambda row: min(map(_by_number, row["refs"])))]
    if any("instead" in row for row in rows):
        other = {min(row["refs"], key=_by_number): " or ".join(f"{x['manufacturer']} {x['mpn']}".strip() for x in row.get("instead", [])) for row in rows}
        head, bom = [*head, "Approved Alternates"], [[*line, other[line[1].partition(",")[0]]] for line in bom]
    out = []
    for name, table in (("board-cpl.csv", [["Designator", "Mid X", "Mid Y", "Layer", "Rotation"], *spots]), ("board-bom.csv", [head, *bom])):
        out.append(folder / name)
        with out[-1].open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows(table)
    return out


def board_files(design, folder: Path, draft: bool = False) -> list[Path]:
    """All that a factory needs for the board. If the layout is KiCad's file, KiCad's own files, because the board in Atlas is only a sketch of it."""
    if not design.data["pcb"].get("kicad"):
        return [*gerber(design, folder), *etching_sheet(design, folder), *assembly_files(design, folder)]
    from .elec.kicad_board import for_making
    return [*for_making(design, folder, draft), *(p for p in assembly_files(design, folder) if p.name != "board-cpl.csv")]


def _by_number(ref: str) -> tuple:
    letters = ref.rstrip("0123456789")
    return letters, int(ref[len(letters):] or 0)


def etching_sheet(design, folder: Path) -> list[Path]:
    from .etch import sheet
    b = Context(design).board
    return [sheet(b, design.data["name"], folder / "board-etch.pdf")] if b.exists and len(b.layers) == 2 else []


def _ratings(dev, sym) -> str:
    """Every value that makes this part different from another of its kind, e.g. "100 nF, volts_max 16"."""
    from .elec.library import props_of, value_text
    p, main = props_of(dev, sym), value_text(dev, sym)
    rest = [f"{k} {v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k} {v}" for k, v in sorted(p.items())
            if k != dev.value_prop and not isinstance(v, (dict, list, bool)) and v not in (None, "", dev.title) and str(v) != main]
    return ", ".join([main] * (main not in ("", dev.title)) + rest)


def parts_list(design, folder: Path) -> list[Path]:
    from .elec.circuit import Circuit
    from .expr import number
    ckt, rows = Circuit(design.data), {}
    for ref, s in ckt.symbols.items():
        dev = ckt.devices[ref]
        if dev:
            rows.setdefault((dev.title, _ratings(dev, s), s.get("footprint") or dev.footprint or "", dev.source), []).append(ref)
    p = folder / "parts.csv"
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Qty", "Reference", "Part", "Value", "Footprint", "Datasheet"])
        for (title, val, fp, src), refs in rows.items():
            w.writerow([len(refs), " ".join(refs), title, val, fp, src])
        hw: dict[tuple, int] = {}
        for c in design.data["assembly"]["components"].values():
            s = design.data["parts"][c["part"]]
            size = " ".join(f"{number(v, design.params):g}" if not isinstance(v, str) or v.startswith("=") else v for v in s.get("params", {}).values())
            key = (s.get("title", c["part"]), size or s.get("material", ""))
            hw[key] = hw.get(key, 0) + 1
        for (title, size), n in hw.items():
            w.writerow([n, "", title, size, "", ""])
    return [p]


def pins_files(design, folder: Path) -> list[Path]:
    from .elec.circuit import Circuit
    from .elec.firmware import file_name, pins_file, programmed
    ckt, out = Circuit(design.data), []
    for ref in programmed(ckt):
        p = folder / file_name(ckt, ref)
        p.write_text(pins_file(ckt, ref), encoding="ascii", newline="\n")
        out.append(p)
    return out


def programs(design, folder: Path) -> list[Path]:
    """Each board's program with its pins file, in a folder that the Arduino IDE opens as it is."""
    from .elec import programs
    from .elec.circuit import Circuit
    from .elec.firmware import board_of, pins_file
    ckt, out = Circuit(design.data), []
    for ref, files in programs.of(design.data).items():
        board, own = board_of(ckt.devices[ref]), folder / f"{ref}-program"
        own.mkdir(exist_ok=True)
        main = programs.main_of(files)
        for name, text in {**files, "pins.py" if board["language"] == "python" else "pins.h": pins_file(ckt, ref)}.items():
            out.append(own / (f"{own.name}.ino" if name == main else name))
            out[-1].write_text(text, encoding="utf-8", newline="\n")
    return out


def chip_files(design, folder: Path) -> list[Path]:
    """Each chip's Verilog, its test, and what every pin should be at each clock of it. Also what was built of it, if that passed for the chip as it is now."""
    from .elec.chips import chips, expected
    out = []
    for name, c in chips(design.data).items():
        for end, text in ((".v", c["verilog"]), ("-test.txt", c["test"])):
            out.append(folder / f"{name}{end}")
            out[-1].write_text(text, encoding="utf-8")
        out.append(folder / f"{name}-expected.csv")
        with out[-1].open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(expected(design.data, name))
        out += _built(design, name, c, folder)
    return out


def _built(design, name: str, c: dict, folder: Path) -> list[Path]:
    from . import outside
    from .elec import fpga, silicon
    out = []
    for key, of, files in (("fpga", fpga, {"chip.bin": ".bin", "chip.bit": ".bit"}), ("silicon", silicon, {"layout.gds": ".gds", "netlist.v": "-netlist.v"})):
        r = outside.latest(design.root, of.KIND, name) if key in c and design.root else None
        if r and outside.state(design.root, r, of.basis(design.data, name))[0] == outside.PASS:
            for had, end in files.items():
                if had in r["files"]:
                    out.append(folder / f"{name}{end}")
                    shutil.copyfile(outside.folder_of(design.root, r) / had, out[-1])
    return out


def drawings(design, folder: Path) -> list[Path]:
    from .draw.sheet import drawings
    return drawings(design, folder)


def inspections(design, folder: Path) -> list[Path]:
    from .inspection import plans
    return plans(design, folder)


def robots(design, folder: Path) -> list[Path]:
    """The packages for robot simulators that were asked for before, brought up to date."""
    from . import robot
    return robot.again(design, folder)


def _fit_to_make(design):
    """Refuse a board that is known to be wrong, or to lack something that nobody accepted. A release stops at the same."""
    ctx = Context(design)
    if not ctx.board.exists:
        return
    report = check(design, ("elec", "board"), ctx)
    if stops := [*report.errors, *(f for f in report.warnings if f.rule in NOT_AS_MEANT)]:
        many = Counter(f.title for f in stops)
        what = "; ".join(f"{title} ({n} times)" if n > 1 else title for title, n in list(many.items())[:4]) + (f"; and {len(many) - 4} more" if len(many) > 4 else "")
        raise CommandError(f"the board isn't ready to be made: {what}. Fix or accept what Checks lists, or export a draft")


def publish(staged: Path, before: Path, names: list[str], folder: Path, gone=()):
    """Move finished files into place, and the ones that are gone out of it, all of them or none."""
    done = []
    try:
        for name in [*gone, *names]:
            to, was = folder / name, before / name
            to.parent.mkdir(parents=True, exist_ok=True)
            if to.exists():
                was.parent.mkdir(parents=True, exist_ok=True)
                os.replace(to, was)
            done.append((to, was))
            if name not in gone:
                os.replace(staged / name, to)
    except OSError as e:
        for to, was in reversed(done):
            to.unlink(missing_ok=True)
            if was.exists():
                os.replace(was, to)
        raise CommandError(f"{name} couldn't be written ({e.strerror}), so the files of the last export were left as they were. Close it in other programs and export again") from None


def written(design, folder: Path, draft: bool = False) -> list[Path]:
    """Every file it takes to make the design, written into an empty folder."""
    from . import harness
    return [p for make in (step, partial(board_files, draft=draft), parts_list, harness.files, pins_files, programs, chip_files, drawings, inspections) for p in make(design, folder)]


def everything(design, draft: bool = False) -> list[Path]:
    """Writes every file, and removes the ones an earlier export wrote that this design no longer has. If one can't be made, the last export stays whole.
    A board with open errors is only written as a draft, which goes into a folder of its own."""
    if not draft:
        _fit_to_make(design)
    from . import inspection
    folder, work = design.root / ("export-draft" if draft else "export"), design.root / ".atlas"
    folder.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True)
    packages = robots(design, folder)
    with tempfile.TemporaryDirectory(dir=work, prefix="export-", ignore_cleanup_errors=True) as t:
        new, before = Path(t, "new"), Path(t, "before")
        new.mkdir()
        made = written(design, new, draft)
        names = [p.relative_to(new).as_posix() for p in made]
        for name in names:
            if name.endswith("-inspection.csv") and (folder / name).is_file():
                (new / name).write_bytes(inspection.keep(design, folder / name, (new / name).read_bytes()))
        publish(new, before, names, folder)
    out = [*(folder / name for name in names), *packages]
    kept = folder / ".atlas_export.json"
    try:
        before = json.loads(kept.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = {}
    name_of = lambda p: p.relative_to(folder).as_posix()
    now = {name_of(p) for p in out}
    for name, stamp in before.items():
        old = folder / name
        if name not in now and ".." not in Path(name).parts and not Path(name).is_absolute() and old.is_file() and old.stat().st_mtime_ns == stamp and not (name.endswith("-inspection.csv") and inspection.filled(old)):
            old.unlink()
            if old.parent != folder and not any(old.parent.iterdir()):
                old.parent.rmdir()
    kept.write_text(json.dumps({name_of(p): p.stat().st_mtime_ns for p in out}), encoding="utf-8")
    return out
