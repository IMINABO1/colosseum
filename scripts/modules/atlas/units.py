"""The things that were really built, each by its serial number: which release it was built from, which parts and boards are in it, which program is on it, and how it did in its tests.

units/SERIAL.json in the design's folder holds one. What happened to a unit is only ever added to."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import changes, code_tests, release
from .doc import CommandError, locked
from .release import BLOCKED, FAIL, GOOD, MADE_OF, PASS, STALE, UNMEASURED, WORDS
from .versions import _write

FOLDER = "units"


def _file(root, serial: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][\w.\-]{0,60}", str(serial)) or str(serial).endswith("."):
        raise CommandError(f"{serial!r} can't be a serial number here; use letters, digits, dots and dashes")
    return Path(root) / FOLDER / f"{serial}.json"


def of(root, serial: str) -> dict:
    try:
        return json.loads(_file(root, serial).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CommandError(f"there is no unit {serial}; there is {', '.join(every(root)) or 'none yet'}") from None
    except (OSError, ValueError):
        raise CommandError(f"what is known of unit {serial} can't be read") from None


def every(root) -> list[str]:
    return sorted(f.stem for f in (Path(root) / FOLDER).glob("*.json"))


def _put(root, unit: dict):
    _write(_file(root, unit["serial"]), json.dumps(unit, indent=1, ensure_ascii=False).encode())


def _add(root, serial: str, kind: str, by: str, **what) -> dict:
    with locked(Path(root) / FOLDER / "lock"):
        unit = of(root, serial)
        unit["events"].append({"what": kind, "when": time.time(), "by": by, **what})
        _put(root, unit)
    return unit


def _name(by: str) -> str:
    if not by.strip():
        raise CommandError("say who did this")
    return " ".join(by.split())


def build(root, serial: str, name: str, by: str, note: str = "", parts: dict[str, dict] | None = None) -> dict:
    """Write down that a unit was built from an approved release. parts: only the places where something else went in than the first choice, as {"R1": {"mpn": ..., "lot": ...}}."""
    had, by, f = release.pick(root, name), _name(by), _file(root, serial)
    if (state := next(r["state"] for r in release.standing(root) if r["name"] == name)) != "approved":
        raise CommandError(f"release {name} is {state}, and units are built only from an approved one")
    if wrong := release.verify(had):
        raise CommandError(f"release {name} isn't what was released any more: {wrong[0]}")
    a = release.about(had)
    rows = [{"what": "part", "ref": ref, **_part(a, ref, **x)} for ref, x in (parts or {}).items()]
    with locked(Path(root) / FOLDER / "lock"):
        if f.exists():
            raise CommandError(f"there is a unit {serial} already")
        now = time.time()
        unit = {"serial": str(serial), "release": name, "digest": release.digest(had), "events": [{"what": "built", "when": now, "by": by, "note": note.strip()}, *({**r, "when": now, "by": by} for r in rows)]}
        _put(root, unit)
    return unit


def bring(root, serial: str, name: str, by: str, note: str = "") -> dict:
    """Write down that a unit was brought up to a later approved release: from now on it has to be what that one says."""
    had, by, unit = release.pick(root, name), _name(by), of(root, serial)
    if unit["release"] == name:
        raise CommandError(f"unit {serial} is release {name} already")
    if (state := next(r["state"] for r in release.standing(root) if r["name"] == name)) != "approved":
        raise CommandError(f"release {name} is {state}, and units are brought up only to an approved one")
    if wrong := release.verify(had):
        raise CommandError(f"release {name} isn't what was released any more: {wrong[0]}")
    if bad := next((x for x in changes.after(root, unit["release"]) if x["built"] == "scrap"), None):
        raise CommandError(f"change {bad['number']} says that units built before release {bad['release']} must not be used any more")
    was, now = release.about(release.pick(root, unit["release"]))["parts"], release.about(had)["parts"]
    event = {"what": "brought", "when": time.time(), "by": by, "note": note.strip(), "from": unit["release"], "to": name, "places": sorted(ref for ref in {*was, *now} if was.get(ref) != now.get(ref))}
    with locked(Path(root) / FOLDER / "lock"):
        unit = of(root, serial)
        if unit["release"] != event["from"]:
            raise CommandError(f"somebody else changed unit {serial} just now; try again")
        unit["events"].append(event)
        unit.update(release=name, digest=release.digest(had))
        _put(root, unit)
    return unit


def _fitted(unit: dict) -> dict[str, dict]:
    """What was said to be in each place. Where a later release wants another part, what was there before counts no more."""
    out = {}
    for e in unit["events"]:
        if e["what"] == "part":
            out[e["ref"]] = e
        elif e["what"] == "brought":
            out = {ref: x for ref, x in out.items() if ref not in e["places"]}
    return out


def _part(a: dict, ref: str, mpn: str = "", manufacturer: str = "", lot: str = "", why: str = "") -> dict:
    if ref not in a["parts"]:
        raise CommandError(f"release {a['name']} has no part {ref}")
    if not (mpn.strip() or lot.strip()):
        raise CommandError(f"give the maker's part number or the lot of what is in {ref}")
    return {"mpn": mpn.strip(), "manufacturer": manufacturer.strip(), "lot": lot.strip(), "why": why.strip()}


def fit(root, serial: str, ref: str, by: str, **part) -> dict:
    """Write down what is really soldered in a place, when it was built or after a repair."""
    a = release.about(release.pick(root, of(root, serial)["release"]))
    return _add(root, serial, "part", _name(by), ref=ref, **_part(a, ref, **part))


def pair(root, serial: str, ref: str, plug, by: str) -> dict:
    """Say which real board is in a unit, so that what is put on it and tested on it counts for that unit."""
    unit, by = of(root, serial), _name(by)
    a = release.about(release.pick(root, unit["release"]))
    if ref not in a["firmware"]:
        raise CommandError(f"release {a['name']} has no program for {ref}" + (f"; it has one for {', '.join(a['firmware'])}" if a["firmware"] else ""))
    if not plug.serial:
        raise CommandError(f"{plug.called} has no number of its own on USB, so it can't be told from another one like it. Many copies of the Uno and the Nano are like that")
    if (other := holds(root, plug.key)) and other != (serial, ref):
        raise CommandError(f"that board is already {other[1]} of unit {other[0]}")
    return _add(root, serial, "board", by, ref=ref, key=plug.key, real=plug.vid != "0000")


def _boards(unit: dict) -> dict[str, dict]:
    return {e["ref"]: e for e in unit["events"] if e["what"] == "board"}


def holds(root, key: str) -> tuple[str, str] | None:
    """The unit that a real board is in, and as what."""
    for serial in every(root):
        try:
            unit = of(root, serial)
        except CommandError:
            continue
        for ref, e in _boards(unit).items():
            if e["key"] == key:
                return serial, ref
    return None


def happened(root, plug, kind: str, ref: str, **what):
    """Something was put on a real board or tested on it. If the board is in a unit, that becomes part of what is known of the unit."""
    if (it := holds(root, plug.key)) and it[1] == ref:
        _add(root, it[0], kind, "Atlas", ref=ref, real=plug.vid != "0000", **what)


# ---- how one stands

def standing(root, serial: str) -> dict:
    """Whether a unit is what its release says, and has shown it. Each row has what, state and said, as in a review."""
    unit, rows = of(root, serial), []

    def row(what: str, state: str, said: str):
        rows.append({"what": what, "state": state, "said": said})

    try:
        had = release.pick(root, unit["release"])
        a, state = release.about(had), next(r["state"] for r in release.standing(root) if r["name"] == unit["release"])
    except CommandError as e:
        row(f"Built from release {unit['release']}", BLOCKED, str(e))
        return {"serial": unit["serial"], "release": unit["release"], "ok": False, "rows": rows, "events": unit["events"]}
    wrong = ["it isn't the release that this unit was built from"] if release.digest(had) != unit["digest"] else release.verify(had)
    good = not wrong and state in ("approved", "superseded")
    row(f"Built from release {unit['release']}", PASS if good else FAIL, wrong[0] if wrong else state)
    for x in changes.after(root, unit["release"]) if not wrong else []:
        if x["built"] in ("rework", "scrap"):
            row(f"Change {x['number']}: {x['title']}", FAIL, f"it came with release {x['release']}. {changes.BUILT[x['built']]}")
    for ref, e in _fitted(unit).items():
        want = a["parts"][ref]
        may = {x.casefold() for x in (want.get("mpn", ""), *(o["mpn"] for o in want.get("instead", []))) if x}
        what, lot = f"{ref} is {f'{e['manufacturer']} {e['mpn']}'.strip() or 'as ordered'}", f"lot {e['lot']}" if e["lot"] else ""
        if not e["mpn"] or e["mpn"].casefold() in may:
            row(what, PASS, ", ".join(x for x in (lot, "" if not e["mpn"] or e["mpn"].casefold() == want.get("mpn", "").casefold() else "an approved alternate") if x))
        else:
            row(what, FAIL, f"that part isn't approved there; {want.get('mpn') or 'no part number'} was released" + (f", or {', '.join(o['mpn'] for o in want['instead'])}" if want.get("instead") else ""))
    boards = _boards(unit)
    for ref, x in a["firmware"].items():
        _program(unit, ref, x, boards.get(ref), row)
    for r in a["rows"]:
        if r["id"].startswith("code_test:"):
            _test(unit, r, row)
    return {"serial": unit["serial"], "release": unit["release"], "ok": all(r["state"] in GOOD for r in rows), "rows": rows, "events": unit["events"]}


def _program(unit: dict, ref: str, x: dict, board: dict | None, row):
    what = f"{ref} has the released program"
    if x["for"] in ("", "python"):
        return row(what, UNMEASURED, "Atlas can't put a program on this kind of board, so it doesn't know what is on it")
    if board is None:
        return row(what, UNMEASURED, f"it hasn't been said which real board is {ref}")
    put = _last(unit, "programmed", ref, board)
    if put is None:
        return row(what, UNMEASURED, "nothing has been put on it since it is in this unit")
    if not put["real"]:
        return row(what, UNMEASURED, "it was put on a stand-in, which isn't a real board")
    row(what, PASS if put["sha256"] == x["sha256"] else FAIL, f"put on it {time.strftime('%Y-%m-%d %H:%M', time.localtime(put['when']))}" if put["sha256"] == x["sha256"] else "another program was put on it")


def _last(unit: dict, kind: str, ref: str, board: dict, **like) -> dict | None:
    """The last time that something was done to the board that is in the unit now."""
    begun = next(i for i, e in enumerate(unit["events"]) if e is board)
    return next((e for e in reversed(unit["events"][begun:]) if e["what"] == kind and e["ref"] == ref and all(e.get(k) == v for k, v in like.items())), None)


def _test(unit: dict, r: dict, row):
    name = r["id"].partition(":")[2]
    what, got = f"Code test {name} on this unit", None
    for ref, board in _boards(unit).items():
        if e := _last(unit, "tested", ref, board, name=name):
            put = _last(unit, "programmed", ref, board)
            got = e, put is None or put["when"] <= e["when"]
    if got is None:
        return row(what, UNMEASURED, "it hasn't run on it")
    e, after = got
    if not e["real"]:
        row(what, UNMEASURED, "it ran on a stand-in, which isn't a real board")
    elif e["mark"] != r["mark"]:
        row(what, STALE, "it ran with another design or test than the released one")
    elif not after:
        row(what, STALE, "a program was put on the board since")
    else:
        row(what, MADE_OF["on_board"][e["came"]], e["said"])


def in_words(got: dict) -> list[str]:
    left = [r for r in got["rows"] if r["state"] not in GOOD]
    out = [f"Unit {got['serial']}, built from release {got['release']}: " + ("it is what was released, and every test passed on it." if got["ok"] else f"{len(left)} of {len(got['rows'])} things are open.")]
    return out + [f"{WORDS[r['state']]}  {r['what']}" + (f": {r['said']}" if r["said"] else "") + "." for r in got["rows"]]


def tested(root, plug, ref: str, name: str, got: dict):
    came = code_tests.outcome(got)
    made = [r for r in got["rows"] if r[1] is not None]
    said = got["wrong"] or "; ".join(f"line {k}: {s}" for k, ok, s in got["rows"] if not ok) or f"{len(made)} checks passed"
    happened(root, plug, "tested", ref, name=name, came=came, mark=got["mark"], record=got["record"], said=said)
