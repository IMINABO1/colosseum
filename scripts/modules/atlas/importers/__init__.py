"""Bringing parts and whole designs in from other apps. Each app has a reader that turns its files into Atlas's own data."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..doc import CommandError, Design, command
from ..elec.library import in_words
from ..rules import WARNING, digest, found, rule
from . import kicad, kicad_design, shelf

READERS = {".kicad_sym": kicad, ".kicad_symdir": kicad, ".kicad_sch": kicad}
DESIGNS = {".kicad_pro": kicad_design, ".kicad_sch": kicad_design, ".kicad_pcb": kicad_design}
THROUGH_KICAD = {".pcbdoc": "Altium", ".prjpcb": "Altium", ".brd": "Eagle or Allegro", ".cpa": "CADSTAR", ".schlib": "Altium", ".schdoc": "Altium", ".intlib": "Altium", ".lbr": "Eagle", ".sch": "Eagle or old KiCad", ".lib": "KiCad 5", ".csa": "CADSTAR", ".asc": "PADS"}
DRAWN_TALL = 2.0
SAME_PADS = ("SOT-23", "SOT-23-5")  # not D_SMA: KiCad's pad 1 is the cathode, Atlas's is the anode


def look(file) -> dict[str, str]:
    """The parts in a file, each with a line about it."""
    path, reader = _reader(file)
    return reader.look(path)


def bring(file, part: str = "", footprint: str = "", height: float = 0) -> tuple[dict, list[str]]:
    """The define_device command that adds this part to a design, and what its maker should know about it."""
    path, reader = _reader(file)
    names = reader.look(path)
    if not part and len(names) == 1:
        part = next(iter(names))
    if part not in names:
        near = [n for n in names if part.lower() in n.lower()]
        raise CommandError((f"{path.name} has no part called {part!r}. " if part else f"{path.name} has {len(names)} parts; name one. ") + f"It has {', '.join((near or list(names))[:12])}")
    found, notes = reader.part(path, part)
    return finish(reader, path, part, found, f"{reader.APP}: {path.name}, {part}", notes, footprint, height)


def finish(reader, path, part, found, origin, notes, footprint="", height=0.0, drawn=None, known=None) -> tuple[dict, list[str]]:
    """The command that defines a part a reader has described. known: what behaviour.py says it does."""
    pins = named(found["pins"])
    if known:
        pins = [{**p, "type": known.types.get(p["name"], p["type"])} for p in pins]
    spec, why = _footprint(reader, path, found, footprint, height)
    notes += why
    if not known and not any(p["type"] in ("power_in", "power_out") for p in pins) and len(pins) > 3:
        notes.append("None of its pins is marked as a supply, so check them against the datasheet.")
    if not known:
        notes.append(f"{reader.APP} files hold no electrical limits, so Colosseum can't check this part until its limits and behaviour are added from the datasheet.")
    elif known.assumed:
        notes.append(f"It simulates, but Colosseum assumed {in_words(known.assumed.values())}. Check that against the datasheet.")
    return {"do": "define_device", "type": _type(part), "title": found["title"], "pins": pins, "ref": found["ref"], "props": {"part": part, **(known.props if known else {})}, "footprint": spec,
            "source": found["datasheet"], "origin": origin, **({"drawn": drawn} if drawn else {}), **({"units": known.units, "model": known.model, "assumed": known.assumed} if known else {})}, notes


def whole(file, board=True) -> tuple[dict, list[str]]:
    """Everything in another app's project as a new design's data, and what the person should know about it."""
    path, end = _there(file)
    if end in DESIGNS:
        data, notes = DESIGNS[end].read(path, board)
        return json.loads(json.dumps(data)), notes
    if end in THROUGH_KICAD:
        raise CommandError(f"Colosseum can't read {THROUGH_KICAD[end]} files itself. Open {path.name} in KiCad, which is free, save it there, and import the .kicad_pro it makes")
    raise CommandError(f"Colosseum can import designs from {', '.join(DESIGNS)} files, not {end or 'a folder'}")


@command
def import_design(d: Design, file: str, board: bool = True):
    """Fill an empty design with a whole KiCad project: parts, values, wiring and the board. file is any of its .kicad_pro, .kicad_sch or .kicad_pcb.
    board=False leaves the board out. Every pin ends up on the same net as in KiCad, or nothing is brought in. Returns what to tell the person."""
    if d.data["circuit"]["symbols"] or d.data["pcb"].get("outline"):
        raise CommandError("this design already has a circuit or a board. Start a new design and import into that")
    data, notes = whole(file, board)
    if d.data["name"] == "Untitled":
        d.data["name"] = data["name"]
    for k in ("circuit", "pcb"):
        d.data[k] = data[k]
    d.data["rules"]["severity"] |= data["rules"]["severity"]
    if data["pcb"].get("outline") and "board" not in d.data["parts"] | d.data["assembly"]["components"]:
        from ..mech.commands import add_bought_part, add_component
        add_bought_part(d, "board", "pcb", title=f"{data['name']} board")
        add_component(d, "board", id="board", ground=True)
    d.data["imported"] = {"from": Path(file).name, "notes": [str(n) for n in notes], "lost": [[n.kind, str(n)] for n in notes if isinstance(n, kicad.Lost)]}
    return notes


@command
def dismiss_import_notes(d: Design):
    """Hide what an import said about itself, once the person has read it. What was left out stays a finding until it is accepted."""
    if came := d.data.get("imported"):
        came["notes"] = []
        if not came.get("lost", True):
            del d.data["imported"]


SCHEMATIC = ("values", "not-fitted", "sheets", "symbols")       # the other kinds of loss are the board's


def _left_out(ctx, circuit: bool):
    came = ctx.data.get("imported") or {}
    for kind, text in came.get("lost", ()):
        if (kind in SCHEMATIC) == circuit:
            yield found(text, f"Compare it with {came['from']}. Put it right here, then accept this and say how, or accept why it doesn't matter.", items=[kind], bound=digest(text))


@rule("E24", "Left out of the circuit's import", "elec", WARNING)
def lost_circuit(ctx):
    """Something of the original circuit isn't in the design, and no other rule can know. A release waits until somebody accepts it."""
    yield from _left_out(ctx, True)


@rule("P17", "Left out of the board's import", "board", WARNING)
def lost_board(ctx):
    """Something of the original board isn't in the design, and no other rule can know. A release waits until somebody accepts it."""
    if not ctx.board.exists:
        return
    yield from _left_out(ctx, False)
    if (came := ctx.data.get("imported")) and "lost" not in came:
        yield found(f"This board was imported from {came['from']} before Colosseum kept apart what an import leaves out, so something may be missing.", "Compare it with the original and accept this, or import it again.", title="Import from before", items=["import"])


def _there(file) -> tuple[Path, str]:
    path = Path(str(file).strip().strip('"')).expanduser()
    if not path.exists():
        raise CommandError(f"there is no file at {path}")
    return path, path.suffix.lower()


def _reader(file):
    path, end = _there(file)
    if end in READERS:
        return path, READERS[end]
    if end == ".kicad_mod":
        raise CommandError(f"{path.name} is a footprint. Import the part's symbol, a .kicad_sym file, and give this as its footprint")
    if end in THROUGH_KICAD:
        raise CommandError(f"Colosseum can't read {THROUGH_KICAD[end]} files itself. Open {path.name} in KiCad, which is free, save it there, and import the .kicad_sym or .kicad_sch it makes")
    raise CommandError(f"Colosseum can import parts from {', '.join(READERS)} files, not {end or 'a folder like this'}")


def _type(part: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_\-+]+", "_", part).strip("_") or "PART"
    from ..elec.library import DEVICES
    name = name if name[0].isalpha() else f"P_{name}"
    return f"{name}_IMPORTED" if name in DEVICES else name


def named(pins: list[dict]) -> list[dict]:
    """Every pin with a name of its own. Atlas wires pins by name, and a chip often has several called GND."""
    clean = [re.sub(r"[\s.]+", "_", p["name"].strip()) or p["num"] for p in pins]
    used, out = set(), []
    for p, name in zip(pins, clean):
        if name in used or clean.count(name) > 1 and name in {q["num"] for q in pins}:
            name = f"{name}_{p['num']}"
        while name in used:
            name += "_"
        used.add(name)
        out.append({**p, "name": name})
    return out


def _footprint(reader, path, found, wanted, height):
    from ..elec.footprints import footprint, spec_problem
    pins = {p["num"] for p in found["pins"] if p["type"] != "no_connect"}
    ask = "Import it again with a footprint to put it on a board."
    file = shelf.footprint_file(wanted.strip()) or Path(wanted.strip().strip('"')).expanduser() if wanted else reader.find_footprint(path, found["footprint"], pins)
    if wanted and not file.exists():
        raise CommandError(f"there is no footprint file at {file}")
    if file is None:
        own = found["footprint"].rpartition(":")[2]
        if own in SAME_PADS and pins <= {p.num for p in footprint(own).pads}:
            return own, [f"It uses Colosseum's own {own} footprint."]
        file = shelf.footprint_file(found["footprint"])
    if file is None:
        named = f"The footprint it names, {found['footprint']}, wasn't found." if found["footprint"] else "It doesn't name a footprint."
        return None, [f"{named} {ask}"]
    try:
        spec, notes = reader.footprint(file)
    except CommandError as e:
        if wanted:
            raise
        return None, [f"Its footprint was left out: {e}."]
    if missing := sorted(pins - {p[0] for p in spec["pads"]}):
        text = f"{file.name} has no pad for pin {', '.join(missing[:8])}"
        if wanted:
            raise CommandError(text)
        return None, [f"Its footprint was left out: {text}."]
    spec["height"] = height or DRAWN_TALL
    if why := spec_problem(spec):
        if wanted:
            raise CommandError(f"{file.name}: {why}")
        return None, [f"Its footprint was left out: {why}."]
    if not height:
        notes.append(f"The file doesn't say how tall the part is, so Colosseum draws it {DRAWN_TALL:g} mm tall. Import it again with its height if it has to fit in a case.")
    return spec, notes
