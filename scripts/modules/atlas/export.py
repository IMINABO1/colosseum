"""Files for the outside world: STEP and STL for parts, Gerber, drill and an etching sheet for the board, a parts list, pins for the code."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .rules import Context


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
    """RS-274X layers, 4.6 mm format, and an Excellon drill file."""
    from .draw.board2d import _runs
    b = Context(design).board
    if not b.exists:
        return []
    out = []

    def write(name, func, body):
        head = ["G04 Atlas*", f"%TF.FileFunction,{func}*%", "%FSLAX46Y46*%", "%MOMM*%", "%LPD*%"]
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
    for side, name, n in (("top", "-F_Cu.gtl", "Copper,L1,Top"), ("bottom", "-B_Cu.gbl", "Copper,L2,Bot")):
        write(name, n, layer([i for i in b.items if side in i.layers and i.kind != "hole"], pours=[b.pours[side]] if side in b.pours else ()))
    write("-F_Mask.gts", "Soldermask,Top", layer(pads("top"), .05))
    write("-B_Mask.gbs", "Soldermask,Bot", layer(pads("bottom"), .05))
    write("-F_Paste.gtp", "Paste,Top", layer([i for i in pads("top") if not i.drill]))
    ring = lambda x, y, r: [(x + r * math.cos(k * math.pi / 24), y + r * math.sin(k * math.pi / 24)) for k in range(49)]
    silk = [([b.world(r, *p) for p in (s[1] if s[0] == "line" else ring(*s[1:4]))], .15) for r, fp in b.parts.items() for s in fp.silk]
    write("-F_Silkscreen.gto", "Legend,Top", layer((), lines=silk))
    write("-Edge_Cuts.gm1", "Profile,NP", layer((), lines=[([*b.outline, b.outline[0]], .1)]))
    drills: dict[float, set] = {}
    for i in b.items:
        if i.drill:
            drills.setdefault(round(i.drill, 3), set()).add(i.center)
    for h in b.holes:
        drills.setdefault(round(h["d"], 3), set()).add(tuple(h["at"]))
    lines = ["M48", "METRIC,TZ", *[f"T{n}C{d:.3f}" for n, d in enumerate(sorted(drills), 1)], "%", "G90", "G05"]
    for n, d in enumerate(sorted(drills), 1):
        lines += [f"T{n}", *[f"X{x:.3f}Y{y:.3f}" for x, y in sorted(drills[d])]]
    p = folder / "board.drl"
    p.write_text("\n".join([*lines, "M30"]) + "\n", encoding="ascii")
    return [*out, p]


def etching_sheet(design, folder: Path) -> list[Path]:
    from .etch import sheet
    b = Context(design).board
    return [sheet(b, design.data["name"], folder / "board-etch.pdf")] if b.exists else []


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


def chip_files(design, folder: Path) -> list[Path]:
    """Each chip's Verilog, its test, and what every pin should be at each clock of it."""
    from .elec.chips import chips, expected
    out = []
    for name, c in chips(design.data).items():
        for end, text in ((".v", c["verilog"]), ("-test.txt", c["test"])):
            out.append(folder / f"{name}{end}")
            out[-1].write_text(text, encoding="utf-8")
        out.append(folder / f"{name}-expected.csv")
        with out[-1].open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(expected(design.data, name))
    return out


def everything(design) -> list[Path]:
    """Writes every file, and removes the ones an earlier export wrote that this design no longer has."""
    folder = design.root / "export"
    folder.mkdir(exist_ok=True)
    out = [*step(design, folder), *gerber(design, folder), *etching_sheet(design, folder), *parts_list(design, folder), *pins_files(design, folder), *chip_files(design, folder)]
    kept = folder / ".atlas_export.json"
    try:
        before = json.loads(kept.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = {}
    now = {p.name for p in out}
    for name, stamp in before.items():
        old = folder / name
        if name not in now and Path(name).name == name and old.is_file() and old.stat().st_mtime_ns == stamp:
            old.unlink()
    kept.write_text(json.dumps({p.name: p.stat().st_mtime_ns for p in out}), encoding="utf-8")
    return out
