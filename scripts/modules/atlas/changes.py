"""Changes: what is to be different in the next release, why, and what that means for units already built. Somebody agrees to each one, and what a design has that no change speaks for shows up.

changes/NUMBER.json in the design's folder holds one, as what happened to it. That is only ever added to; how it stands is worked out from it, from the design and from the releases."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import release
from .doc import CommandError, Design, locked
from .toolchain import sha
from .versions import _write

FOLDER, KEPT, SEP = "changes", "changes.json", " > "
PROPOSED, AGREED, DECLINED = "proposed", "agreed", "declined"
BUILT = {"keep": "Units already built stay as they are", "rework": "Units already built have to be brought up to it", "scrap": "Units already built must not be used any more"}
DEEP = {"assembly": 3, "circuit": 3, "wiring": 3, "rules": 3, "pcb": 3}      # how far down the name of a thing is; elsewhere 2


# ---- what is different from the release before

def _plain(data: dict) -> dict:
    """A design as far as a release differs by it. What a release takes is left out, because each release says that itself."""
    out = {k: v for k, v in data.items() if k not in ("rev", "groups")}
    out["rules"] = {k: v for k, v in data["rules"].items() if k != "release"}
    if out.get("solids"):
        out["solids"] = {k: _mark(v) for k, v in out["solids"].items()}
    return out


def _mark(v) -> str:
    return "" if v is None else sha(json.dumps(v, sort_keys=True, ensure_ascii=False).encode())[:16]


def _differ(a, b, path=()) -> dict[str, dict]:
    if all(x is None or x == {} or x == [] for x in (a, b)):
        return {}
    if isinstance(a, dict) and isinstance(b, dict):
        return {key: x for k in dict.fromkeys([*a, *b]) if a.get(k) != b.get(k) for key, x in _differ(a.get(k), b.get(k), (*path, str(k))).items()}
    short = lambda v: t if len(t := json.dumps(v, ensure_ascii=False)) < 60 else t[:60] + "…"
    how = f"new, {short(b)}" if a is None else "gone" if b is None else f"{short(a)} became {short(b)}"
    return {SEP.join(path): {"was": _mark(a), "now": _mark(b), "text": f"{' '.join(path)}: {how}"}}


def thing(key: str) -> str:
    """What a difference is about, such as one part of the circuit, for all that differs in it."""
    path = key.split(SEP)
    return SEP.join(path[:DEEP.get(path[0], 2)])


def basis(design: Design) -> dict | None:
    """All that decides how the changes stand besides the design: the approved release it is compared with, and the changes that are in no release yet. A package has it with it."""
    if design.root is None:
        return None
    if (f := design.root / ".atlas" / KEPT).is_file():
        return json.loads(f.read_text(encoding="utf-8"))
    from . import units
    had, done = next((r["folder"] for r in release.standing(design.root) if r["state"] == "approved"), None), released(design.root)
    return {"since": {"name": had.name, "digest": release.digest(had)} if had else None, "base": _plain(release.design_of(had).data) if had else None,
            "changes": [of(design.root, n) for n in every(design.root) if n not in done], "built": units.every(design.root)}


def differences(design: Design, b: dict) -> dict[str, dict]:
    """Every single thing that is different from the release before."""
    return _differ(b["base"], _plain(design.data)) if b["since"] else {}


# ---- one change

def _file(root, n: int) -> Path:
    return Path(root) / FOLDER / f"{int(n)}.json"


def every(root) -> list[int]:
    return sorted(int(f.stem) for f in (Path(root) / FOLDER).glob("*.json") if f.stem.isdigit())


def _events(root, n: int) -> list[dict]:
    try:
        return json.loads(_file(root, n).read_text(encoding="utf-8"))["events"]
    except FileNotFoundError:
        raise CommandError(f"there is no change {n}; there is {', '.join(map(str, every(root))) or 'none yet'}") from None
    except (OSError, ValueError, KeyError):
        raise CommandError(f"change {n} can't be read") from None


def of(root, n: int) -> dict:
    """What a change says now, and what was decided about it. A decision holds only until the change says something else."""
    events, out = _events(root, n), {"number": int(n), "title": "", "why": "", "built": "", "items": {}, "state": PROPOSED, "decided": None, "before": None}
    for e in events:
        if e["what"] in (AGREED, DECLINED):
            out.update(state=e["what"], decided={k: e[k] for k in ("by", "when", "note")}, before=None)
            continue
        out |= {k: e[k] for k in ("title", "why", "built", "items") if k in e}
        if out["state"] == AGREED:
            out.update(before=out["decided"])
        out.update(state=PROPOSED, decided=None)
    return {**out, "by": events[0]["by"], "when": events[0]["when"]}


def mark(it: dict) -> str:
    """Stands for all that a change says."""
    return _mark([it[k] for k in ("title", "why", "built", "items")])


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def _who(by: str) -> str:
    if not _clean(by):
        raise CommandError("say who does this")
    return _clean(by)


def _built(built: str) -> str:
    if built not in ("", *BUILT):
        raise CommandError(f"built is {', '.join(BUILT)} or empty: what happens to units already built")
    return built


def _add(root, n: int, by: str, check=None, **event) -> dict:
    """Add to what happened to a change. check: gets how it is, and can refuse."""
    with locked(Path(root) / FOLDER / "lock"):
        events, it = _events(root, n), of(root, n)
        if name := released(root).get(int(n)):
            raise CommandError(f"change {n} is in release {name}, so it stays as it is. Propose a new one")
        if name := released(root, ("waiting",)).get(int(n)):
            raise CommandError(f"change {n} is in release {name}, which waits for approval. Turn that down first")
        if check:
            check(it)
        _put(root, n, [*events, {**event, "by": by, "when": time.time()}])
    return of(root, n)


def _put(root, n: int, events: list[dict]):
    _write(_file(root, n), json.dumps({"number": int(n), "events": events}, indent=1, ensure_ascii=False).encode())


def propose(root, title: str, why: str, by: str, built: str = "") -> int:
    """Write down that something should change. Returns its number."""
    title, why, by = _clean(title), why.strip(), _who(by)
    if not title or not why:
        raise CommandError("a change needs a title, and why it is needed")
    with locked(Path(root) / FOLDER / "lock"):
        n = max(every(root), default=0) + 1
        _put(root, n, [{"what": PROPOSED, "title": title, "why": why, "built": _built(built), "by": by, "when": time.time()}])
    return n


def say(root, n: int, by: str, title: str = "", why: str = "", built: str = "") -> dict:
    """Change what a change says. What stays empty stays as it is."""
    new = {k: v for k, v in (("title", _clean(title)), ("why", why.strip()), ("built", _built(built))) if v}
    if not new:
        raise CommandError("say what is different about it")
    return _add(root, n, _who(by), what="said", **new)


def _named(key: str, names) -> bool:
    path = key.split(SEP)
    return any(key == x or key.startswith(x + SEP) or x in path for x in names)


def put(design: Design, n: int, by: str, names=(), out=False) -> dict:
    """Put what is different in the design under a change, each thing as it is now: everything that no change speaks for, or only what is named, such as R1. What is under it already is brought up to date. out: take what is named out again."""
    root, names, by = design.root, [_clean(x) for x in names if _clean(x)], _who(by)
    b = basis(design)
    if b["since"] is None:
        raise CommandError("no release is approved yet, so there is nothing to be different from. The first one needs no changes")
    now, it = differences(design, b), of(root, n)
    if out:
        items = {k: x for k, x in it["items"].items() if not _named(k, names)}
        if not names or items == it["items"]:
            raise CommandError("name what to take out; under it is " + (", ".join(dict.fromkeys(map(thing, it["items"]))) or "nothing"))
    else:
        if lost := [x for x in names if not any(_named(k, [x]) for k in now)]:
            raise CommandError(f"{', '.join(lost)} isn't different from release {b['since']['name']}")
        others = {k: other["number"] for other in b["changes"] if other["number"] != int(n) and other["state"] != DECLINED for k, x in other["items"].items() if k in now and _same(x, now[k])}
        if names and (taken := next((k for k in now if k in others and _named(k, names)), None)):
            raise CommandError(f"{now[taken]['text'].partition(':')[0]} is under change {others[taken]} already; take it out there first")
        items = {k: x for k, x in now.items() if k in it["items"] or k not in others and (not names or _named(k, names))}
    if items == it["items"]:
        return it

    def check(is_now):
        if mark(is_now) != mark(it):
            raise CommandError(f"somebody else changed change {n} just now; try again")
    return _add(root, n, by, check, what="put", items=items)


def _same(x: dict, y: dict) -> bool:
    return (x["was"], x["now"]) == (y["was"], y["now"])


def decide(root, n: int, what: str, by: str, note: str = "", seen: str = "") -> dict:
    """Write down that somebody agreed to a change or declined it. Only for the window, where the person does it: the assistant can't. seen: the mark of what they read, so that nobody agrees to something else."""
    by = _who(by)
    if what not in (AGREED, DECLINED):
        raise CommandError("a change is agreed to or declined")
    if what == DECLINED and not note.strip():
        raise CommandError("say why, for whoever reads it later")

    def check(it):
        if seen and mark(it) != seen:
            raise CommandError(f"change {n} says something else by now; read it again")
    return _add(root, n, by, check, what=what, note=note.strip())


# ---- how they stand

def released(root, states=("approved", "superseded")) -> dict[int, str]:
    """The changes that went out, each with the first release it was in. When a release is taken back, its changes are open again."""
    out = {}
    for r in release.standing(root):
        if r["state"] in states:
            for x in release.about(r["folder"]).get("change_orders", []):
                out.setdefault(x["number"], r["name"])
    return out


def standing(design: Design, b: dict) -> dict:
    """The changes that are in no release yet, each with what isn't in the design any more as it says, and what is different that none of them speaks for."""
    now, held, rows = differences(design, b), set(), []
    for it in b["changes"]:
        good = {k for k, x in it["items"].items() if k in now and _same(x, now[k])}
        rows.append({**it, "good": sorted(good), "off": [f"{x['text'].partition(':')[0]} {'was changed again' if k in now else 'is as it was before'}" for k, x in it["items"].items() if k not in good]})
        if it["state"] != DECLINED:
            held |= good
    return {"since": b["since"], "rows": rows, "left": {k: x["text"] for k, x in now.items() if k not in held}, "differs": len(now)}


def going(got: dict) -> list[dict]:
    """The changes that a release made now would have in it."""
    return [r for r in got["rows"] if r["items"] and r["state"] != DECLINED]


def _few(texts: list[str], most: int = 4) -> str:
    return "; ".join(texts[:most]) + (f"; and {len(texts) - most} more" if len(texts) > most else "")


def judged(design: Design, b: dict | None, want: bool) -> tuple[list[dict], list[dict]]:
    """How the changes stand, as checks of a release if it takes them, or else only as warnings where something is wrong."""
    if b is None or b["since"] is None:
        return [], []
    got, since, checks = standing(design, b), b["since"]["name"], []
    left = list(got["left"].values())
    if want:
        checks.append(("change:all", f"Everything different from release {since} belongs to a change", not left, f"{len(left)} of {got['differs']} don't: {_few(left)}" if left else f"{got['differs']} differences" if got["differs"] else "Nothing is different"))
    for r in going(got):
        wrong = []
        if r["state"] != AGREED:
            wrong.append("It says something else since it was agreed to" if r["before"] else "Nobody has agreed to it yet")
        if r["off"]:
            wrong.append(f"It isn't in the design as it says: {_few(r['off'])}")
        if b["built"] and not r["built"]:
            wrong.append("It doesn't say what happens to units already built")
        checks.append((f"change:{r['number']}", f"Change {r['number']}: {r['title']}", not wrong, ". ".join(wrong) or f"agreed to by {r['decided']['by']}"))
    for r in got["rows"]:
        if r["state"] == DECLINED and r["good"]:
            checks.append((f"change:{r['number']}", f"Change {r['number']}: {r['title']}", False, f"It was declined, but is still in the design: {_few([r['items'][k]['text'] for k in r['good']])}"))
    if not want:
        return [], [{"id": id, "what": what, "said": said} for id, what, good, said in checks if not good]
    return [release._row(id, what, release.PASS if good else release.FAIL, said) for id, what, good, said in checks], []


def packed(design: Design, b: dict | None) -> list[dict]:
    """The changes that go out with a release, as it keeps them."""
    if b is None or b["since"] is None:
        return []
    return [{**{k: r[k] for k in ("number", "title", "why", "built", "by", "when", "state", "decided")}, "items": [x["text"] for x in r["items"].values()]} for r in going(standing(design, b))]


def after(root, name: str) -> list[dict]:
    """The changes that came in approved releases after this one, each with the release it is in."""
    rows, out = release.standing(root), {}
    begun = next((i for i, r in enumerate(rows) if r["name"] == name), len(rows))
    here = {x["number"] for r in rows[:begun + 1] if r["name"] == name and r["state"] != "damaged" for x in release.about(r["folder"]).get("change_orders", [])}
    for r in rows[begun + 1:]:
        if r["state"] in ("approved", "superseded"):
            for x in release.about(r["folder"]).get("change_orders", []):
                if x["number"] not in here:
                    out.setdefault(x["number"], {**x, "release": r["name"]})
    return list(out.values())


def told(it: dict, done: str = "") -> str:
    """How a change stands, in a line."""
    how = f"in release {done}" if done else f"agreed to by {it['decided']['by']}" if it["state"] == AGREED else f"declined by {it['decided']['by']}: {it['decided']['note']}" if it["state"] == DECLINED else "has to be agreed to again, because it says something else now" if it["before"] else "waits for somebody to agree"
    return f"Change {it['number']}, {it['title']}: {how}. {it['why']}"


def in_words(design: Design) -> list[str]:
    """Every change, and what is different that belongs to none."""
    b, done = basis(design), released(design.root)
    got, out = standing(design, b), []
    rows = {r["number"]: r for r in got["rows"]}
    for n in every(design.root):
        it = rows.get(n) or of(design.root, n)
        out.append(told(it, done.get(n, "")))
        out += [f"  {x['text']}" for x in it["items"].values()] + [f"  NOT AS IT SAYS: {x}" for x in it.get("off", [])]
        if it["built"]:
            out.append(f"  {BUILT[it['built']]}.")
    if got["since"] is None:
        return [*out, "No release is approved yet, so nothing counts as different."]
    left = list(got["left"].values())
    return [*out, f"{len(left)} of {got['differs']} differences from release {got['since']['name']} belong to no change" + (":" if left else "."), *(f"  {x}" for x in left[:60]), *([f"  and {len(left) - 60} more"] if len(left) > 60 else [])]
