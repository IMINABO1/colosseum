"""KiCad's own libraries, kept inside Atlas as the zip files KiCad publishes, with an index to search them by."""
from __future__ import annotations

import fnmatch
import gzip
import json
import re
import zipfile
from functools import lru_cache
from pathlib import Path

from ..doc import CommandError
from . import behaviour, kicad
from .kicad import kid, kids

HOME = Path(__file__).resolve().parents[1] / "libraries" / "kicad"
INDEX = HOME / "index.json.gz"
SKIP = {"Simulation_SPICE"}     # sources for KiCad's own simulator, which do nothing in Atlas


@lru_cache(maxsize=2)
def _files(what: str) -> tuple[zipfile.ZipFile | None, dict[str, str]]:
    """The zip and, for each "library:name", the file in it."""
    try:
        z = zipfile.ZipFile(HOME / f"{what}.zip")
    except OSError:
        return None, {}
    found = (re.fullmatch(r"[^/]+/([^/]+)\.(?:kicad_symdir|pretty)/([^/]+)\.kicad_(?:sym|mod)", n) for n in z.namelist())
    return z, {f"{m[1]}:{m[2]}": m[0] for m in found if m}


def footprint_file(name: str) -> zipfile.Path | None:
    z, files = _files("footprints")
    return zipfile.Path(z, files[name]) if name in files else None


@lru_cache(maxsize=1)
def index() -> dict[str, dict]:
    """Every part that can be taken: its title, what it is, words to find it by, how many pins, whether it can go on a board, the footprint it names, and whether it simulates."""
    try:
        rows = json.loads(gzip.decompress(INDEX.read_bytes()))
    except (OSError, ValueError):
        return {}
    return {r[0]: dict(zip(("title", "about", "words", "pins", "board", "package", "simulates"), r[1:])) for r in rows}


def search(query: str) -> list[str]:
    """Parts that match every word, the closest names first."""
    words = query.lower().split()
    if not words:
        return []
    hits = []
    for id_, r in index().items():
        name = id_.partition(":")[2].lower()
        if all(w in name or w in f"{id_} {r['title']} {r['about']} {r['words']}".lower() for w in words):
            hits.append((name != words[0], not name.startswith(words[0]), sum(w not in name for w in words), len(name), id_))
    return [h[-1] for h in sorted(hits)]


def _symbol(id_: str) -> list:
    z, files = _files("symbols")
    if id_ not in files:
        raise CommandError(f"KiCad's library has no part {id_!r}")
    root, name = kicad.tree(z.read(files[id_]).decode("utf-8")), id_.partition(":")[2]
    found = kids(root, "symbol")
    return next((s for s in found if s[1] == name), found[0])


def _family(id_: str) -> list[list]:
    line = [_symbol(id_)]
    while base := kid(line[-1], "extends"):
        line.append(_symbol(f"{id_.partition(':')[0]}:{base[1]}"))
        if len(line) > 9:
            raise CommandError(f"{id_} is based on itself")
    return line


def bring(id_: str, footprint: str = "", height: float = 0) -> tuple[dict, list[str]]:
    """The define_device command for one part of the library, and what its user should know about it."""
    from . import finish, named
    family = _family(id_)
    found, notes = kicad.described(id_.partition(":")[2], family)
    if not found["footprint"] and not footprint and (some := suggested(family, {p["num"] for p in found["pins"] if p["type"] != "no_connect"})):
        notes.append(f"KiCad suggests these footprints for it: {', '.join(some)}.")
    return finish(kicad, HOME / "library", id_.partition(":")[2], found, f"{ORIGIN}{id_}", notes, footprint, height, _picture(family[-1], found),
                  behaviour.of(id_, kicad.description(family), found["pins"], named(found["pins"]), behaviour.units_of(family[-1])))


def suggested(family, pins: set[str], most=4) -> list[str]:
    """The plainest footprints that fit the patterns a symbol gives and have a pad for each pin."""
    out, files = [], _files("footprints")[1]
    for pattern in kicad._about(family).get("ki_fp_filters", "").split():
        key = pattern if ":" in pattern else f"*:{pattern}"
        for name in sorted(fnmatch.filter(files, key), key=lambda n: (len(n), n))[:12]:
            pads = {p[1] for p in kids(kicad._open(footprint_file(name)), "pad") if p[1]}
            if name not in out and pins <= pads and len(pads) <= len(pins) + 1:
                out.append(name)
                break
    return out[:most]


ORIGIN = "KiCad library: "


def take(data: dict, id_: str, footprint: str = "", height: float = 0) -> tuple[list[dict], str, list[str]]:
    """(commands, device type, notes) that make a part ready to place. A part the design already has is used as it is, with the limits it was given."""
    devices = data["circuit"]["devices"]
    own = next((t for t, spec in devices.items() if spec.get("origin") == f"{ORIGIN}{id_}"), None)
    if own and not footprint and not height:
        return [], own, []
    made, notes = bring(id_, footprint, height)
    if own:
        kept = devices[own]
        return [{**made, "type": own, **{k: kept[k] for k in ("props", "units", "model", "source", "assumed") if k in kept}}], own, notes
    base, k = made["type"], 2
    while made["type"] in devices:
        made["type"], k = f"{base}_{k}", k + 1
    return [made], made["type"], notes


def _picture(body: list, found: dict) -> dict | None:
    """KiCad's drawing of the part, unless it has several pieces, or pins that are hidden or on top of each other and so couldn't be wired."""
    from . import named
    from .kicad_design import _drawing
    from .kicad_sheets import hidden
    units = {int(m[1]) for u in kids(body, "symbol") if (m := re.search(r"_(\d+)_\d+$", u[1]))} - {0}
    if len(units) > 1 or any(hidden(p) for u in kids(body, "symbol") for p in kids(u, "pin")):
        return None
    out = _drawing(body, 1, 1, {p["num"]: p["name"] for p in named(found["pins"])})
    spots = {tuple(p[:2]) for p in out["pins"].values()}
    return out if len(spots) == len(out["pins"]) == len(found["pins"]) else None


def _row(id_: str):
    from ..elec.circuit import check_spec
    try:
        family = _family(id_)
        if any(kid(s, "power") for s in family):
            return id_, None, ""
        made, _ = bring(id_)
        check_spec({"title": made["title"], "ref": made["ref"], "pins": made["pins"], "props": made["props"], "units": {}, "model": made.get("model", []), "footprint": made["footprint"], "source": made["source"],
                    **({"drawn": made["drawn"]} if made.get("drawn") else {})}, made["type"])
    except Exception as e:
        return id_, None, f"{type(e).__name__}: {e}"
    about = kicad._about(family)
    return id_, [id_, made["title"], kicad.description(family), about.get("ki_keywords", ""), len(made["pins"]), bool(made["footprint"]), about.get("Footprint", ""), bool(made.get("model"))], ""


def make_index():
    """Takes every part once, and lists the ones that work."""
    from concurrent.futures import ProcessPoolExecutor
    ids = sorted(i for i in _files("symbols")[1] if i.partition(":")[0] not in SKIP)
    rows, wrong = [], []
    with ProcessPoolExecutor(6) as pool:
        for id_, row, why in pool.map(_row, ids, chunksize=100):
            if row:
                rows.append(row)
            elif why:
                wrong.append((id_, why))
    INDEX.write_bytes(gzip.compress(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), mtime=0))
    index.cache_clear()
    return rows, wrong


if __name__ == "__main__":
    from atlas.importers.shelf import make_index as go
    made_, wrong_ = go()
    print(f"{len(made_)} parts, {sum(r[5] for r in made_)} with a footprint, {sum(r[7] for r in made_)} that simulate; {len(wrong_)} left out")
    for w in wrong_:
        print(*w)
