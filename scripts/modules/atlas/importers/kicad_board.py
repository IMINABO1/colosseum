"""A KiCad board, laid out in an imported design: outline, parts, copper and the rules it was drawn to."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ..doc import CommandError
from ..elec.board import COUNTS, OUTER_CU
from .kicad import Lost, _open, arc_points, find_footprint, footprint, footprint_in, kid, kids, loops_of, nums
from .kicad_design import _few
from .shelf import footprint_file

FLIPPED = {"F": "B", "B": "F"}


def lay_out(file: Path, made) -> list[str]:
    root = _open(file)
    if root[0] != "kicad_pcb":
        raise CommandError(f"{file.name} isn't a KiCad board")
    return Layout(root, file, made).notes


def fetch_footprints(made) -> list[str]:
    """Without a board, the footprints come from the libraries the symbols name: the project's own, an installed KiCad's or Atlas's copy."""
    lost = []
    for ref, own in made.ids.items():
        name = made.about[ref].get("Footprint", "")
        found = find_footprint(made.sch.sheets[0].file, name, set()) or footprint_file(name) if name else None
        try:
            if found is None:
                raise CommandError("not found")
            spec, _ = footprint(found)
            _give(made, ref, {**spec, "name": name})
        except CommandError:
            lost.append(own)
    return [Lost("footprints", f"No footprint was found for {_few(lost)}, so they can't go on a board yet.")] if lost else []


def _give(made, ref: str, spec: dict):
    """Hands a part its footprint, with the pads numbered the way Atlas numbers that part's pins."""
    from ..elec.circuit import Circuit
    from ..elec.footprints import spec_problem
    from . import DRAWN_TALL
    own = made.ids[ref]
    if ref in made.known:
        dev = Circuit(made.data).devices[own]
        new = {num: dev.pin(name).num for num, name in made.pins[ref].items()}
        if any(k != v for k, v in new.items()):
            spec = {**spec, "name": f"{spec['name']}-{dev.type}", "pads": [[new.get(p[0], f"x{p[0]}" if p[0] else ""), *p[1:]] for p in spec["pads"]]}
    spec = {**spec, "height": DRAWN_TALL}
    if why := spec_problem(spec):
        raise CommandError(why)
    table = made.data["pcb"].setdefault("footprints", {})
    base, k = spec["name"], 2
    while table.get(spec["name"], spec) != spec:
        spec, k = {**spec, "name": f"{base}_{k}"}, k + 1
    table[spec["name"]] = spec
    made.c["symbols"][own]["footprint"] = spec["name"]


class Layout:
    def __init__(self, root: list, file: Path, made):
        self.root, self.made, self.pcb = root, made, made.data["pcb"]
        self.notes: list[str] = []
        self.pcb |= {"placement": {}, "tracks": {}, "vias": {}, "holes": [], "pours": []}
        copper = [layer[1] for layer in kid(root, "layers")[1:] if isinstance(layer, list) and layer[1].endswith(".Cu")]
        self.inner = sorted((c for c in copper if c not in ("F.Cu", "B.Cu")), key=lambda c: int("".join(filter(str.isdigit, c)) or 0))
        self.fits = len(self.inner) + 2 in COUNTS
        self.sides = {"F.Cu": "top", **({c: f"in{k}" for k, c in enumerate(self.inner, 1)} if self.fits else {}), "B.Cu": "bottom"}
        if self.inner and self.fits:
            self.pcb["layers"] = len(self.inner) + 2
        self._outline()
        self._stackup()
        self._parts()
        self._rules(file.with_suffix(".kicad_pro"))
        self._copper()
        self._pours()

    def _lost(self, kind: str, text: str):
        self.notes.append(Lost(kind, text))

    def at(self, x, y) -> list[float]:
        return [round(x - self.x0, 4), round(self.y1 - y, 4)]

    # ---- the board itself

    def _outline(self):
        lines, rounds = [], []
        for s in self.root:
            if not isinstance(s, list) or not str(s[0]).startswith("gr_") or (kid(s, "layer") or ["", ""])[1] != "Edge.Cuts":
                continue
            if s[0] == "gr_circle":
                rounds.append((nums(s, "center"), math.dist(nums(s, "center"), nums(s, "end"))))
            elif s[0] == "gr_line":
                lines.append([tuple(nums(s, "start")), tuple(nums(s, "end"))])
            elif s[0] == "gr_rect":
                (a, b), (c, d) = nums(s, "start"), nums(s, "end")
                lines.append([(a, b), (c, b), (c, d), (a, d), (a, b)])
            elif s[0] == "gr_arc" and kid(s, "mid"):
                lines.append(arc_points(nums(s, "start"), nums(s, "mid"), nums(s, "end")))
            elif s[0] == "gr_poly":
                pts = [tuple(float(v) for v in xy[1:3]) for xy in kids(kid(s, "pts") or [], "xy")]
                lines.append([*pts, pts[0]])
        loops, open_ends = loops_of(lines)
        loops += [_circle(c, r) for c, r in rounds]
        loops.sort(key=lambda p: -abs(_area(p)))
        if not loops:
            pts = [nums(f, "at")[:2] for f in self._footprints()] or [[0, 0]]
            x0, y0, x1, y1 = min(p[0] for p in pts) - 10, min(p[1] for p in pts) - 10, max(p[0] for p in pts) + 10, max(p[1] for p in pts) + 10
            loops = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
            self._lost("edge", "The board's edge isn't a closed shape in KiCad, so Colosseum drew a rectangle around the parts. Set the real size with Board.")
        elif open_ends:
            self._lost("edge", "Some lines on the board's edge don't join up and were left out.")
        edge = loops[0]
        self.x0, self.y1 = min(p[0] for p in edge), max(p[1] for p in edge)
        self.pcb["outline"] = [self.at(*p) for p in edge]
        self.area = abs(_area(edge))
        inner = [(c, r) for c, r in rounds if _circle(c, r) != edge]
        self.pcb["holes"] += [{"at": self.at(*c), "d": round(2 * r, 3)} for c, r in inner]
        if len(loops) - 1 > len(inner):
            self._lost("cut-outs", "The board has cut-outs that aren't round holes. Colosseum boards can't have those, so they were left out.")
        if drawn := sum(str(s[0]).startswith("gr_") and (kid(s, "layer") or ["", ""])[1].endswith(".Cu") for s in self.root if isinstance(s, list) and s):
            self._lost("copper-drawings", f"{drawn} drawing{'s' if drawn > 1 else ''} in copper {'were' if drawn > 1 else 'was'} left out, such as an antenna or lettering.")
        if thick := nums(kid(self.root, "general") or [], "thickness"):
            self.pcb["thickness"] = thick[0]

    def _stackup(self):
        layers = kids(kid(kid(self.root, "setup") or [], "stackup") or [], "layer")
        thick = [(la[1] in self.sides, sum(float(t[1]) for t in kids(la, "thickness"))) for la in layers if la[1] in self.sides or la[1].startswith("dielectric")]
        copper, gaps = [t for is_copper, t in thick if is_copper], []
        for is_copper, t in thick:
            if is_copper:
                gaps.append(0.0)
            elif gaps:
                gaps[-1] += t
        if len(copper) == len(self.sides) and all(copper) and all(gaps[:-1]) and self.fits and (self.inner or set(copper) != {OUTER_CU}):
            self.pcb["stackup"] = {"copper": copper, "gaps": [round(g, 4) for g in gaps[:-1]]}

    def _footprints(self):
        return kids(self.root, "footprint") or kids(self.root, "module")

    # ---- parts

    def _parts(self):
        self.net_at: dict[str, Counter] = defaultdict(Counter)
        from ..elec.circuit import Circuit
        ckt = Circuit(self.made.data)
        turned, extra, bad, reshaped = [], [], defaultdict(list), []
        placed = set()
        for f in self._footprints():
            ref = next((p[2] for p in kids(f, "property") if p[1] == "Reference"), None) or next((t[2] for t in kids(f, "fp_text") if t[1] == "reference"), "")
            pads, (x, y, rot) = kids(f, "pad"), (*nums(f, "at"), 0)[:3]
            own, names = self.made.ids.get(ref), self.made.pins.get(ref, {})
            for p in pads:
                if own and p[1] in names and kid(p, "net"):
                    self.net_at[kid(p, "net")[1]][ckt.net_of[f"{own}.{names[p[1]]}"]] += 1
            bare = pads and all(p[2] == "np_thru_hole" for p in pads)
            slotted = [p for p in pads if len(set(nums(p, "drill")[:2])) > 1]
            if own is None or own in placed or bare:
                if bare or pads and all(p[2] == "thru_hole" and not kid(p, "net") for p in pads):
                    placed.add(own)
                    if slotted:
                        bad["it is a slot, and Colosseum can only drill round holes"].append(ref or f[1])
                    for p in (p for p in pads if p not in slotted and nums(p, "drill")):
                        px, py = nums(p, "at")[:2]
                        a = math.radians(rot)
                        self.pcb["holes"].append({"at": self.at(x + px * math.cos(a) + py * math.sin(a), y - px * math.sin(a) + py * math.cos(a)), "d": max(nums(p, "drill"))})
                elif pads:
                    extra.append(ref or f[1])
                continue
            placed.add(own)
            under = (kid(f, "layer") or ["", ""])[1] == "B.Cu"
            if rot % 90:
                turned.append(own)
            else:
                try:
                    spec, own_shapes = footprint_in(_turned_over(f, rot) if under else f, f[1] if ":" in f[1] else f"KiCad:{f[1]}", rot)
                    _give(self.made, ref, spec)
                    reshaped += [own] * bool(own_shapes)
                    self.pcb["placement"][own] = {"at": self.at(x, y), "rot": int(rot + 180 * under) % 360, **({"side": "bottom"} if under else {})}
                except CommandError as e:
                    bad[str(e)].append(own)
        off = [k for k in self.made.ids.values() if k not in placed]
        for kind, names, text in (("turned", turned, "{} {are} turned by an angle that isn't a multiple of 90 degrees, so {they} left off the board."),
                                  ("extra", extra, "{} {are} on the board but not in the schematic, so {they} left out."),
                                  ("pads", reshaped, "{} {are} drawn with pads of a special shape, and Colosseum uses the rectangle around each."),
                                  ("", off, "{} {are} in the schematic but not on KiCad's board.")):
            if names:
                one = len(names) == 1
                said = text.format(_few(names), are="is" if one else "are", they="it was" if one else "they were")
                self.notes.append(Lost(kind, said) if kind else said)
        for why, names in bad.items():
            self._lost("parts", f"{_few(names)}: left off the board because {why}.")
        if self.pcb["placement"]:
            from . import DRAWN_TALL
            self.notes.append(f"KiCad footprints don't say how tall parts are, so every part is a {DRAWN_TALL:g} mm tall block in 3D. Look up the real heights before you design a case.")
        self.off = len(turned) + sum(map(len, bad.values()))

    # ---- copper

    def _rules(self, file: Path):
        try:
            pro = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pro = {}
        classes = [c for c in pro.get("net_settings", {}).get("classes", []) if isinstance(c, dict)]
        checks = pro.get("board", {}).get("design_settings", {}).get("rule_severities", {})
        if checks.get("courtyards_overlap") in ("ignore", "warning"):
            self.made.data["rules"]["severity"]["P06"] = "warning"
            self.notes.append("This project tells KiCad not to mind parts that overlap, so Colosseum shows those as warnings, not errors.")
        least = pro.get("board", {}).get("design_settings", {}).get("rules", {})
        usual = next((c for c in classes if c.get("name") == "Default"), {})
        out = {"clearance": min((c["clearance"] for c in classes if c.get("clearance")), default=None), "track": usual.get("track_width"),
               "edge": least.get("min_copper_edge_clearance"), "min_track": least.get("min_track_width"), "annular": least.get("min_via_annular_width")}
        widths = [nums(s, "width")[0] for s in kids(self.root, "segment")]
        if widths:
            out["min_track"] = min([w for w in (out["min_track"], min(widths)) if w])
        vias = Counter((nums(v, "size")[0], nums(v, "drill")[0]) for v in kids(self.root, "via") if nums(v, "drill"))
        if not self.fits:
            if (usual.get("via_drill") or 0) < (usual.get("via_diameter") or 0):
                out["via"], out["via_drill"] = usual["via_diameter"], usual["via_drill"]
        elif vias:
            out["via"], out["via_drill"] = min(vias)
            if len(vias) > 1:
                self._lost("via-sizes", f"KiCad's board has {len(vias)} sizes of via. Colosseum uses one, so they are all {out['via']:g} mm with a {out['via_drill']:g} mm hole now.")
        if len({(c.get("clearance"), c.get("track_width"), c.get("diff_pair_width"), c.get("diff_pair_gap")) for c in classes}) > 1 or _own_rules(file.with_suffix(".kicad_dru")):
            self._lost("rules", "KiCad keeps rules of their own for some nets, such as wider tracks or larger gaps. Colosseum has one set for the whole board, so those rules were left out.")
        gaps = [nums(kid(z, "connect_pads") or [], "clearance") for z in kids(self.root, "zone")]
        out["pour_clearance"] = min((g[0] for g in gaps if g), default=None)
        self.pcb["rules"] = {k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and (v > 0 or k in ("edge", "annular"))}

    def _net(self, item) -> str | None:
        n = kid(item, "net")
        found = self.net_at.get(n[1]) if n else None
        return found.most_common(1)[0][0] if found else None

    def _copper(self):
        if mixed := [c for c in self.net_at.values() if len(c) > 1]:
            self._lost("nets", f"KiCad's board and schematic don't agree on {len(mixed)} net{'s' if len(mixed) > 1 else ''}, such as {_few(list(mixed[0]), 3)}. Colosseum follows the schematic, so check those tracks.")
        lines = [*kids(self.root, "segment"), *kids(self.root, "arc")]
        if not self.fits:
            self._lost("layers", f"KiCad's board has {len(self.inner) + 2} copper layers and Colosseum boards have {', '.join(map(str, COUNTS[:-1]))} or {COUNTS[-1]}, so its tracks were left out. Autoroute can try it on fewer layers.")
            return
        runs, lost = defaultdict(list), 0
        for s in lines:
            net, layer = self._net(s), self.sides.get((kid(s, "layer") or ["", ""])[1])
            if net is None or layer is None:
                lost += 1
                continue
            a, b = nums(s, "start"), nums(s, "end")
            pts = arc_points(a, nums(s, "mid"), b, 5) if s[0] == "arc" else [a, b]
            runs[net, layer, nums(s, "width")[0]].append([tuple(self.at(*p)) for p in pts])
        for (net, layer, w), pieces in runs.items():
            for path in _chains(pieces):
                self.pcb["tracks"][f"T{len(self.pcb['tracks']) + 1}"] = {"net": net, "layer": layer, "w": w, "pts": [list(p) for p in path]}
        vias = kids(self.root, "via")
        through = [v for v in vias if not {"blind", "buried", "micro"} & {x for x in v if isinstance(x, str)} and {"F.Cu", "B.Cu"} <= {*(kid(v, "layers") or ("F.Cu", "B.Cu"))}]
        if part_way := len(vias) - len(through):
            self._lost("vias", f"{part_way} via{'s' if part_way > 1 else ''} on KiCad's board {'join' if part_way > 1 else 'joins'} only some of the layers (blind or buried). Colosseum vias go through the whole board, so {'they were' if part_way > 1 else 'it was'} left out, and the nets there need routing again.")
        for v in through:
            if net := self._net(v):
                self.pcb["vias"][f"V{len(self.pcb['vias']) + 1}"] = {"net": net, "at": self.at(*nums(v, "at")[:2])}
            else:
                lost += 1
        if lost:
            self._lost("tracks", f"{lost} piece{'s' if lost > 1 else ''} of track that reach no part in the schematic {'were' if lost > 1 else 'was'} left out.")

    def _pours(self):
        best, small, kept_free = {}, 0, 0
        for z in kids(self.root, "zone"):
            if kid(z, "keepout"):
                kept_free += 1
                continue
            if kid(kid(z, "attr") or [], "teardrop"):
                continue
            net = self._net(z)
            named = (kid(z, "layer") or kid(z, "layers") or [""])[1:]
            on = [side for name, side in self.sides.items() if name in named or "F&B.Cu" in named or "*.Cu" in named]
            size = max((abs(_area([tuple(float(v) for v in xy[1:3]) for xy in kids(kid(p, "pts") or [], "xy")])) for p in kids(z, "polygon")), default=0)
            for side in on:
                if net is None or size < self.area / 2 or size <= best.get(side, (0,))[0]:
                    small += 1
                    continue
                small += side in best
                best[side] = (size, net)
        self.pcb["pours"] = [{"net": net, "layer": side} for side, (_, net) in best.items()]
        if small:
            self._lost("areas", f"{small} smaller copper area{'s were' if small > 1 else ' was'} left out, because a Colosseum pour fills a whole side.")
        if kept_free:
            self._lost("keep-outs", f"{kept_free} keep-out area{'s were' if kept_free > 1 else ' was'} left out, so nothing keeps copper away from there.")


def _own_rules(file: Path) -> bool:
    try:
        return "(rule" in file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def _turned_over(f, rot: float):
    """A footprint KiCad put on the underside, as it is in the library: KiCad keeps it turned over top to bottom, with the layers swapped."""
    def back(x):
        if isinstance(x, str):
            return x
        if x and x[0] in ("layer", "layers"):
            return [f"{FLIPPED[y[0]]}{y[1:]}" if y[:2] in ("F.", "B.") else y for y in x]
        if x and x[0] in ("at", "start", "mid", "end", "center", "xy") and len(x) > 2:
            return [x[0], x[1], str(-float(x[2])), *([str(2 * rot - float(x[3])), *x[4:]] if len(x) > 3 and x[0] == "at" and x[3] != "unlocked" else x[3:])]
        return [back(y) for y in x]
    return [f[0], f[1], *(back(x) for x in f[2:])]


def _area(pts) -> float:
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, [*pts[1:], pts[0]])) / 2 if pts else 0


def _circle(c, r) -> list:
    return [(c[0] + r * math.cos(k * math.pi / 24), c[1] + r * math.sin(k * math.pi / 24)) for k in range(48)]


def _chains(pieces) -> list[list]:
    """Joins track pieces that meet end to end, where nothing else does."""
    ends = Counter(p for path in pieces for p in (path[0], path[-1]))
    at = defaultdict(list)
    for k, path in enumerate(pieces):
        at[path[0]].append(k)
        at[path[-1]].append(k)
    used, out = set(), []
    for k, path in enumerate(pieces):
        if k in used:
            continue
        used.add(k)
        path = list(path)
        for _ in range(2):
            while ends[path[-1]] == 2 and (more := [j for j in at[path[-1]] if j not in used]):
                used.add(more[0])
                other = pieces[more[0]]
                path += other[1:] if other[0] == path[-1] else other[-2::-1]
            path.reverse()
        flat = [path[0]]
        for a, b in zip(path[1:], path[2:]):
            p = flat[-1]
            if abs((a[0] - p[0]) * (b[1] - p[1]) - (a[1] - p[1]) * (b[0] - p[0])) > 1e-6 or (a[0] - p[0]) * (b[0] - a[0]) + (a[1] - p[1]) * (b[1] - a[1]) < 0:
                flat.append(a)
        if path[-1] != flat[-1]:
            flat.append(path[-1])
        if len(flat) > 1:
            out.append(flat)
    return out
