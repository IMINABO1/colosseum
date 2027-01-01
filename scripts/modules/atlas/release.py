"""Releases: one version of the design, checked as a whole and packed with all it takes to make it and to see later why it was let go. A release never changes; only what people decide about it is added.

A package is releases/NAME in the design's folder:
    release.json    what was released, how every check stood, with which tools, and a hash of each file
    release.md      the same, to read
    design/         the version itself
    making/         what goes to the workshop, the board house and the boards
    firmware/       each compiled program, as it goes into the chip
    evidence/       the simulations, tests and load cases that the checks rest on
    decisions.json  who approved it, turned it down or took it back
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from . import code_tests, goals, outside, runs, toolchain
from .doc import FILE, SOLIDS, CommandError, Design, OldVersion, command
from .mech import contacts
from .rules import DOMAINS, END, ERROR, OFF, UNBUILT, UNSEEN, WARNING, _covers, all_rules, check, stem
from .versions import Versions, _text, _write

FOLDER, ABOUT, SHEET, DECISIONS = "releases", "release.json", "release.md", "decisions.json"
PASS, WAIVED, FAIL, STALE, UNMEASURED, BLOCKED = "pass", "waived", "fail", "stale", "unmeasured", "blocked"
WORDS = {PASS: "holds", WAIVED: "accepted", FAIL: "FAILS", STALE: "OUT OF DATE", UNMEASURED: "NOT CHECKED", BLOCKED: "CAN'T BE CHECKED"}
GOOD = (PASS, WAIVED)
NEEDS = {"approvals": 1, "independent": False, "bench": False, "accepted_days": 0, "changes": False}
AREAS = {"elec": "circuit", "board": "board", "mech": "parts and assembly", "chip": "chips", "code": "programs"}
MADE_OF = {"goal": {"met": PASS, "missed": FAIL, "old": STALE, "unrun": UNMEASURED, "unclear": BLOCKED}, "code_test": {"passed": PASS, "failed": FAIL, "old": STALE, "unrun": UNMEASURED, "wrong": BLOCKED},
           "on_board": {"passed": PASS, "failed": FAIL, "old": STALE, "partial": UNMEASURED, "unsure": UNMEASURED}}


@command
def set_release_needs(d: Design, approvals: int | None = None, independent: bool | None = None, bench: bool | None = None, accepted_days: int | None = None, changes: bool | None = None):
    """What a release of this design takes besides every check. Only when the person asks.
    approvals: how many different people have to approve it. independent: whoever made the release doesn't count as one of them. bench: every code test must also have passed on a real board. accepted_days: how long an accepted problem counts before somebody has to accept it again, 0 for as long as nothing about it changes. changes: everything that is different from the approved release before must belong to a change that somebody agreed to."""
    new = {**needs(d.data)}
    for k, v, least, most in (("approvals", approvals, 1, 9), ("accepted_days", accepted_days, 0, 3650)):
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int) or not least <= v <= most:
                raise CommandError(f"{k} must be a whole number from {least} to {most}")
            new[k] = v
    for k, v in (("independent", independent), ("bench", bench), ("changes", changes)):
        if v is not None:
            if not isinstance(v, bool):
                raise CommandError(f"{k} must be true or false")
            new[k] = v
    d.data["rules"]["release"] = new
    if new == NEEDS:
        del d.data["rules"]["release"]


def needs(data: dict) -> dict:
    return {**NEEDS, **data["rules"].get("release", {})}


# ---- how a version stands

def frozen(design: Design, number: int = 0) -> OldVersion:
    """A version of the design, which can't change while it is looked at. 0 is the one it is at now."""
    log, now = design.log()
    if not (number or now):
        raise CommandError("the design is still empty")
    return OldVersion(design, design.version(number or now))


def refresh(design: Design):
    """Simulate and test again whatever the design has changed under."""
    from .mech import loads
    goals.again(design)
    if code_tests.of(design.data):
        code_tests.run(design.root, design.data, which="changed")
    for row in loads.standing(design):
        if row["state"] in ("old", "unrun"):
            loads.work_out_case(design, row["name"])


def _row(id: str, what: str, state: str, said: str = "", **more) -> dict:
    return {"id": id, "what": what, "state": state, "said": said[:1].upper() + said[1:], **more}


def _needed(ctx) -> list[str]:
    """The kinds of rules that this design can't do without."""
    data = ctx.data
    there = {"elec": data["circuit"]["symbols"], "board": ctx.board.exists, "mech": data["assembly"]["components"], "chip": any("chip" in x for x in data["circuit"]["devices"].values()), "code": data.get("code")}
    return [k for k, v in there.items() if v]


def _finding(report, key: str):
    """The finding with this key, whatever value it has now."""
    return next((f for f in report.findings if stem(f.key) == stem(key)), None)


def _acceptance(data: dict, f) -> dict:
    """What a finding is accepted with: the reason, and the key it was accepted under, which can hold a slightly different value."""
    value = lambda key: m[1] if (m := END.search(key)) else ""
    return {"reason": f.waived, "key": next(k for k in data["rules"]["waive"] if stem(k) == stem(f.key) and _covers(value(k), f.bound))}


def _accepted_by(design, keys: list[str]) -> dict[str, dict]:
    """Who accepted each problem, when, and in which version: the first of the versions up to now that all say the same about it."""
    log, table, out = design.versions.log(), design.data["rules"]["waive"], {}
    last, left, seen = getattr(design, "shown", None), {k for k in keys if k in table}, {}
    for v in reversed(log[:last.number] if last else log):
        if not left:
            break
        if v.tree not in seen:
            seen[v.tree] = json.loads(design.versions.files(v)[FILE])["rules"]["waive"]
        left = {k for k in left if seen[v.tree].get(k) == table[k]}
        out |= {k: {"by": v.author, "when": v.time, "version": v.number} for k in left}
    return out


def review(design: Design, since: dict | None = None, made: dict | None = None) -> dict:
    """Every check of the design as it is, each with how it stands and what that rests on. It is ready when none is left open.
    What was never checked, or was checked on an earlier version, is as open as what fails. since: what changes.basis gave, if it was already asked.
    made: the release that the design came out of, which knows who accepted what and when. It is judged as of the moment it was made."""
    from . import changes
    from .rules import Context
    data, rules, ctx = design.data, all_rules(), Context(design)
    report = check(design, ctx=ctx)
    rows, warnings = [], []
    want = needs(data)

    def judged(key: str, what: str, state: str, said: str, finding=None, **more):
        """One that has a finding of its own when it isn't met, which can be accepted. What can still be simulated can't be accepted unchecked."""
        f = None if state in GOOD else finding or _finding(report, key)
        if f and f.waived:
            said, state, more = f"{WORDS[state]}. {said}", WAIVED, {**more, "accepted": _acceptance(data, f)}
        elif f:
            more["finding"] = f.key
            if f.accepted_before:
                said += f" It was accepted before, but not for what it is now: {f.accepted_before}"
        elif state not in GOOD and (f := _finding(report, key.replace(":", "-unchecked:", 1))) and f.waived:
            said += " Leaving it unchecked was accepted, but a release needs it checked"
        rows.append(_row(stem(key), what, state, said, **more))

    for k in _needed(ctx):
        n = report.ran.get(k, 0)
        rows.append(_row(f"rules:{k}", f"The rules for the {AREAS[k]} ran", PASS if n else UNMEASURED, f"{n} rules" if n else "Every one of them is switched off"))
    for f in report.findings:
        if f.rule in ("goal", "code_test", "assert") or f.rule == "L01" and f.title != "Load case in doubt":
            continue
        unseen = f.rule in UNSEEN
        if f.severity == WARNING and not unseen and f.rule not in UNBUILT:
            warnings.append({"id": f.key, "what": f.title, "said": f.message, **({"accepted": _acceptance(data, f)} if f.waived else {})})
            continue
        judged(f.key, f.title, UNMEASURED if unseen else BLOCKED if f.title == "Rule could not run" else FAIL, f.message)
    for id, a in data["rules"]["asserts"].items():
        f = _finding(report, f"assert:{id}")
        judged(f"assert:{id}", f"Your rule {id}: {a['expect']}", PASS if f is None else BLOCKED if "can't be checked" in f.message else FAIL, f.message if f else a.get("why", ""))
    if goals.of(data):
        for g in goals.standing(design):
            judged(f"goal:{g['id']}", f"Goal {g['id']}: {g['expect']}", MADE_OF["goal"][g["state"]], goals.in_words(g).partition(": ")[2], run=g["run"])
    _tests(design, ctx, want, judged)
    _loads(design, report, judged)
    _programs(ctx, rows)
    _outside(design, rows, warnings)
    _drives(design, rows, warnings)
    _overruns(design, rows, warnings)
    for all_, more in zip((rows, warnings), changes.judged(design, since or changes.basis(design), want["changes"])):
        all_ += more
    _still_accepted(design, want, rows, warnings, made)
    v = getattr(design, "shown", None)
    off = [{"rule": id, "title": rules[id].title, "was": rules[id].severity, "now": level} for id, level in data["rules"]["severity"].items() if id in rules and _weaker(level, rules[id].severity)]
    limits = [{"rule": id, "title": rules[id].title, "limit": k, "was": rules[id].limits.get(k), "now": x} for id, kept in data["rules"]["limits"].items() if id in rules for k, x in kept.items() if rules[id].limits.get(k) != x]
    aims = sum(r["id"].partition(":")[0] in ("goal", "code_test", "assert") for r in rows)
    remarks = [] if aims else ["Nothing in the design says what it has to do: it has no goals, code tests or rules of its own. So this only shows that nothing known is wrong with it."]
    remarks += contacts.in_words(data, report.met)
    return {"version": v.number if v else 0, "ready": bool(rows) and all(r["state"] in GOOD for r in rows), "rows": rows, "warnings": warnings, "off": off, "limits": limits, "remarks": remarks, "needs": want}


def by_hand(row: dict) -> bool:
    """Whether no simulation or test can answer it, so that somebody has to put it right or accept it."""
    return row["id"].partition(":")[0] in (*UNSEEN, *UNBUILT)


def _still_accepted(design, want: dict, rows: list, warnings: list, made: dict | None):
    """Add who accepted what, and open again what was accepted too long ago."""
    mine, now = [r for r in [*rows, *warnings] if "accepted" in r], made["when"] if made else time.time()
    if made:
        table = design.data["rules"]["waive"]
        known = {k: x for k, x in _recorded(made).items() if table.get(k) == x["reason"]}
    else:
        known = _accepted_by(design, [r["accepted"]["key"] for r in mine]) if design.root is not None else {}
    for r in mine:
        r["accepted"] |= known.get(r["accepted"]["key"], {})
        if not want["accepted_days"] or r.get("state") != WAIVED:
            continue
        if "when" not in r["accepted"]:
            r["state"], r["said"] = STALE, f"Nobody knows when it was accepted, and that counts for only {want['accepted_days']} days. {r['said']}"
        elif now > _until(r["accepted"], want):
            r["state"], r["said"] = STALE, f"It was accepted more than {want['accepted_days']} days ago, because: {r['accepted']['reason']}. {r['said']}"


def _recorded(made: dict) -> dict[str, dict]:
    return {r["accepted"]["key"]: r["accepted"] for r in [*made["rows"], *made["warnings"]] if "accepted" in r}


def _until(accepted: dict, want: dict) -> float:
    return accepted["when"] + want["accepted_days"] * 86400


def _weaker(now: str, was: str) -> bool:
    order = (OFF, WARNING, ERROR)
    return order.index(now) < order.index(was)


def _tests(design, ctx, want: dict, judged):
    for t in code_tests.standing(design.root, design.data, ctx.ckt) if code_tests.of(design.data) else []:
        mark = "" if t["state"] == "wrong" else code_tests.mark(design.root, design.data, t["name"], code_tests.parse(code_tests.of(design.data)[t["name"]]["test"], design.data, ctx.ckt))
        judged(f"code_test:{t['name']}", f"Code test {t['name']}, simulated", MADE_OF["code_test"][t["state"]], code_tests.simulated(t).partition(": ")[2], run=t["run"], mark=mark)
        b = t.get("board")
        if b is None and not want["bench"]:
            continue
        state = UNMEASURED if b is None or not b["real"] else MADE_OF["on_board"][b["state"]]
        said = "It hasn't run on a real board" if b is None else code_tests.on_board(t)
        if state == FAIL or want["bench"]:
            judged(f"code_test_board:{t['name']}", f"Code test {t['name']}, on a real board", state, said)


def _loads(design, report, judged):
    from .mech import loads
    if design.root is None or not loads.of(design.data):
        return
    states = {"met": PASS, "missed": FAIL, "old": STALE, "unrun": UNMEASURED}
    for row in loads.standing(design):
        open_ = [f for f in report.findings if f.title == "Load case not met" and row["name"] in f.where.get("items", ())]
        worst = next((f for f in open_ if not f.waived), open_[0] if open_ else None)
        judged(f"load:{row['name']}", f"Load case {row['name']}", states[row["state"]], loads.in_words(row).partition(": ")[2], finding=worst)


def _programs(ctx, rows: list):
    from .elec import programs
    for ref in programs.of(ctx.data):
        what = f"The program of {ref} compiles"
        try:
            b = programs.build(ctx.ckt, ref)
        except CommandError as e:
            rows.append(_row(f"program:{ref}", what, BLOCKED, str(e)))
            continue
        body = b.program or json.dumps(sorted({**b.files, "pins.py": b.pins}.items())).encode()
        rows.append(_row(f"program:{ref}", what, PASS if b.ok else FAIL, programs.in_words(b), **({"sha256": toolchain.sha(body), "for": b.fqbn or "python"} if b.ok else {})))


def _answers(design) -> list[tuple[str, dict, str, str]]:
    """The last answer of each program from outside that was asked about the design: what about, its record, and what it is worth now."""
    from .elec import fpga, kicad_board, silicon
    from .elec.chips import chips
    if design.root is None:
        return []
    asked = [(of, name, f"{name} {made}") for name, c in chips(design.data).items() for key, of, made in (("fpga", fpga, "is built for its FPGA"), ("silicon", silicon, "is laid out as silicon")) if key in c]
    out = [(what, r, *outside.state(design.root, r, of.basis(design.data, name))) for of, name, what in asked if (r := outside.latest(design.root, of.KIND, name))]
    for kind, what in ((kicad_board.KIND, "KiCad's check of the board"), (kicad_board.FACTORY, "KiCad's factory files")):
        if r := outside.latest(design.root, kind, "board"):
            out.append((what, r, *outside.state(design.root, r, kicad_board.basis(design.data))))
    return out


def _outside(design, rows: list, warnings: list):
    """What programs from outside found in order. What they didn't is for the rules C01, C02 and P13, except for a second opinion of KiCad that nothing rests on."""
    from .elec import kicad_board
    for what, r, state, why in _answers(design):
        id = f"outside:{r['kind']}:{r['about']}"
        if r["kind"] == kicad_board.FACTORY:
            continue
        if state == PASS:
            rows.append(_row(id, what, PASS, f"Found in order by {', '.join(f'{t['name']} {t['version']}' for t in r['tools'])}, in record {r['id']}"))
        elif r["kind"] == kicad_board.KIND and not design.data["pcb"].get("kicad"):
            warnings.append({"id": id, "what": what, "said": f"It {WORDS[state].lower()}. {why}" if state == FAIL else f"It is {state}. {why}"})


def _drives(design, rows: list, warnings: list):
    """What the real robot has shown. A goal that it missed is a problem of its own, and too few drives are only told."""
    from . import drives
    if design.root is None or not drives.of(design.data):
        return
    got, what = drives.standing(design), "The real robot does what was promised"
    if got["state"] == "proven":
        rows.append(_row("drives:proven", what, PASS, got["said"]))
    elif got["state"] != "failed":
        warnings.append({"id": "drives:proven", "what": f"Not proven: {what[0].lower()}{what[1:]}", "said": got["said"]})


def _overruns(design, rows: list, warnings: list):
    """What went too far in the simulations that the checks rest on. A goal can be met while a part is overloaded, and its words don't say so."""
    for n in sorted({r["run"] for r in rows if r.get("run") and r["state"] != STALE}):
        r = runs.facts(design.root, n)
        for k, said in enumerate(r["over"] or [] if r else []):
            warnings.append({"id": f"over:{n}:{k}", "what": f"Too far in run {n}, {runs.called(r)}", "said": said})


def open_ones(got: dict) -> list[dict]:
    return [r for r in got["rows"] if r["state"] not in GOOD]


def in_words(got: dict, most: int = 30) -> list[str]:
    left = open_ones(got)
    out = [f"Version {got['version']} is ready to be released: all {len(got['rows'])} checks hold or are accepted." if got["ready"] else f"Version {got['version']} isn't ready: {len(left)} of {len(got['rows'])} checks are open."]
    out += [f"{WORDS[r['state']]}  {r['what']}. {r['said']}" for r in left[:most]] + ([f"and {len(left) - most} more"] if len(left) > most else [])
    if n := sum(r["state"] == WAIVED for r in got["rows"]):
        out.append(f"{n} accepted, each with its reason.")
    if n := sum("accepted" not in w for w in got["warnings"]):
        out.append(f"{n} warning{'s' * (n != 1)}, which don't stop a release.")
    out += [f"Rule {r['rule']} ({r['title']}) is {'switched off' if r['now'] == OFF else 'only a warning'} here." for r in got["off"]]
    return out + got["remarks"]


# ---- making one

def folder(root) -> Path:
    return Path(root) / FOLDER


def make(design: Design, name: str, why: str, by: str, number: int = 0) -> Path:
    """Release a version. Everything is checked again on just that version, the files are made in a folder nobody sees, and the release appears whole or not at all."""
    from . import changes
    from .elec.circuit import Circuit
    if not re.fullmatch(r"[A-Za-z0-9][\w.\-]{0,40}", name or "") or name.endswith("."):
        raise CommandError(f"{name!r} can't name a release; use letters, digits, dots and dashes, such as A or 1.2")
    if not why.strip() or not by.strip():
        raise CommandError("a release needs a reason and the name of whoever makes it")
    to = folder(design.root) / name
    if to.exists():
        raise CommandError(f"there is a release {name} already, and a release never changes. Pick another name")
    old = frozen(design, number)
    since = changes.basis(old)
    got = review(old, since)
    if not got["ready"]:
        left = open_ones(got)
        few = "; ".join(f"{r['what']}: {WORDS[r['state']].lower()}" for r in left[:5])
        raise CommandError(f"version {got['version']} can't be released, because {len(left)} of {len(got['rows'])} checks are open: {few}" + (f"; and {len(left) - 5} more" if len(left) > 5 else ""))
    work = design.root / ".atlas"
    with tempfile.TemporaryDirectory(dir=work, prefix="release-", ignore_cleanup_errors=True) as t:
        new = Path(t, name)
        for sub in ("design", "making", "firmware", "evidence"):
            (new / sub).mkdir(parents=True)
        for file, text in old.versions.files(old.shown).items():
            (new / "design" / file).write_bytes(text.encode())
        from .export import written
        written(old, new / "making")
        ckt = Circuit(old.data)
        about = {"format": 1, "name": name, "why": why.strip(), "by": by.strip(), "when": time.time(), "design": {"name": old.data["name"], "version": old.shown.number, "id": old.shown.id, "tree": old.shown.tree},
                 "needs": got["needs"], "firmware": _firmware(ckt, new / "firmware"), "parts": _parts(ckt, old), "tools": _tools(old), "tools_needed": sorted(toolchain.needed(old.data)), "change_orders": changes.packed(old, since),
                 **{k: got[k] for k in ("rows", "warnings", "off", "limits", "remarks")}}
        _evidence(old, got, new / "evidence")
        if since["since"]:
            (new / "evidence" / changes.KEPT).write_text(json.dumps(since, ensure_ascii=False), encoding="utf-8", newline="\n")
        about |= _since(design, old, got)
        for r in got["rows"]:
            ref = r["id"].partition(":")[2]
            if r["id"].startswith("program:") and about["firmware"][ref]["sha256"] != r["sha256"]:
                raise CommandError(f"the program of {ref} compiled to something else the second time, so what was checked isn't what would be released. Try again")
        (new / SHEET).write_text(sheet(about), encoding="utf-8", newline="\n")
        about["files"] = _hashes(new)
        (new / ABOUT).write_text(json.dumps(about, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        if wrong := verify(new):
            raise CommandError(f"the release came out damaged, so it was thrown away: {wrong[0]}")
        to.parent.mkdir(exist_ok=True)
        _move(new, to)
    if not old.shown.name:
        design.rename(old.shown.number, f"Release {name}")
    return to


def _move(new: Path, to: Path):
    for k in range(50):
        try:
            return new.rename(to)
        except PermissionError:     # a virus scanner can still be reading what was just written
            time.sleep(.1)
        except OSError:
            break
    raise CommandError(f"{to} couldn't be written" + ("; there is a release with that name already" if to.exists() else ""))


def _hashes(new: Path) -> dict[str, dict]:
    return {f.relative_to(new).as_posix(): {"sha256": toolchain.sha(body := f.read_bytes()), "bytes": len(body)} for f in sorted(new.rglob("*")) if f.is_file() and f.relative_to(new).as_posix() not in (ABOUT, DECISIONS)}


def _firmware(ckt, to: Path) -> dict[str, dict]:
    from .elec import programs
    out = {}
    for ref in programs.of(ckt.data):
        b = programs.build(ckt, ref)
        if b.program:
            (to / f"{ref}.bin").write_bytes(b.program)
            (to / f"{ref}.elf").write_bytes(b.elf)
            out[ref] = {"for": b.fqbn, "file": f"firmware/{ref}.bin", "bytes": len(b.program), "sha256": toolchain.sha(b.program), "pins": toolchain.sha(programs.pins_of(ckt, ref).encode())}
        else:
            text = json.dumps(sorted({**b.files, "pins.py": b.pins}.items()))
            (to / f"{ref}.json").write_text(text, encoding="utf-8", newline="\n")
            out[ref] = {"for": "python", "file": f"firmware/{ref}.json", "bytes": len(text.encode()), "sha256": toolchain.sha(text.encode()), "pins": toolchain.sha(b.pins.encode())}
    return out


def _parts(ckt, design) -> dict[str, dict]:
    """Which real part goes in each place, and what may go there instead."""
    from .elec.library import value_text
    from .elec.sourcing import instead, kept
    out = {}
    for ref, s in ckt.symbols.items():
        if (dev := ckt.devices[ref]) is None:
            continue
        its = kept(ckt, ref)
        if its.get("fitted") is False:
            continue
        out[ref] = {"part": dev.title, "value": value_text(dev, s), **{k: its[k] for k in ("mpn", "manufacturer") if k in its}, **({"instead": other} if (other := instead(ckt, ref)) else {})}
    return out


def _tools(old) -> dict[str, dict]:
    """What there is on this computer, and the programs from outside whose answers count here, in the versions that gave them."""
    out = toolchain.found()
    for _, r, state, _ in _answers(old):
        if state not in (PASS, FAIL):
            continue
        for t in [*r["tools"], *([{"name": f"{r['settings']['process']} process", "version": r["settings"]["process files"]}] if "process files" in r["settings"] else [])]:
            same = out.get(t["name"], {}).get("version") in (None, "", t["version"])
            out[t["name"] if same else f"{t['name']} for {r['kind']}"] = {"version": t["version"]}
    return out


def _evidence(old, got: dict, to: Path):
    """What the checks rest on, laid out as in .atlas, so that they can be judged again from it alone."""
    from . import drives
    from .mech import loads, moves
    here = old.root / ".atlas"

    def bring(f: Path, need=True):
        if not f.is_file():
            if need:
                raise CommandError(f"{f.name}, which a check rests on, is gone, so what it showed has to be done again")
            return
        at = to / f.relative_to(here)
        at.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, at)

    def run(root: Path, n: int):
        for end in ("json", "more.gz"):
            bring(root / ".atlas" / runs.FOLDER / f"{n:05d}.{end}")

    bring(here / moves.FILE, need=False)
    for r in got["rows"]:
        kind, _, name = r["id"].partition(":")
        if kind == "goal" and r["run"]:
            run(old.root, r["run"])
        elif kind == "code_test":
            home = code_tests.home(old.root, name)
            for f in ("result.json", "board.json"):
                bring(home / f, need=False)
            if r["run"]:
                run(home, r["run"])
    for name in loads.of(old.data):
        bring(loads._file(old.root, name), need=False)
    for _, r, _, _ in _answers(old):
        home = outside.folder_of(old.root, r)
        bring(home / "record.json")
        for name in ("log.txt", *r["inputs"], *r["files"]):
            bring(home / name, need=False)
    if drives.of(old.data):
        for n in (x["n"] for x in drives.standing(old)["rows"] if not x["old"]):
            for end in ("json", "txt", "design"):
                bring(drives._file(old.root, n, end))
    if own := old.data["pcb"].get("kicad"):
        layout = Path(own["file"]).parent
        shutil.copytree(old.root / layout, to.parent / layout)


# ---- from one release to the next

def _since(design, old, got: dict) -> dict:
    """What is different from the release before, and which checks there were then that there aren't now."""
    had = before(design.root)
    if had is None:
        return {"before": None, "changes": [], "versions": [], "gone": [], "new": [r["id"] for r in got["rows"]]}
    was, first = about(had), 0
    log, _ = design.log()
    first = next((v.number for v in log if v.id == was["design"]["id"]), 0)
    aims = lambda rows: {r["id"]: r["what"] for r in rows if r["id"].partition(":")[0] in ("goal", "code_test", "assert", "load", "rules", "program", "code_test_board", "outside", "drives")}
    a, b = aims(was["rows"]), aims(got["rows"])
    return {"before": {"name": was["name"], "digest": digest(had)}, "changes": runs.changes(_filled(had), {k: v for k, v in old.data.items() if k != "rev"}),
            "versions": [{"number": v.number, "by": v.author, "when": v.time, "note": v.title} for v in log if first < v.number <= old.shown.number] if first else [],
            "gone": [what for id, what in a.items() if id not in b], "new": [id for id in b if id not in a]}


def _filled(had: Path) -> dict:
    return {k: v for k, v in design_of(had).data.items() if k != "rev"}


def design_of(had: Path) -> Design:
    read = lambda f: json.loads((had / "design" / f).read_text(encoding="utf-8"))
    return Design.from_data({**read(FILE), **({"solids": read(SOLIDS)} if (had / "design" / SOLIDS).is_file() else {})})


def before(root) -> Path | None:
    """The release that a new one follows: the last approved one, or else the last that wasn't turned down."""
    rows = standing(root)
    return next((r["folder"] for r in reversed(rows) if r["state"] == "approved"), next((r["folder"] for r in reversed(rows) if r["state"] == "waiting"), None))


def compared(root, a: str, b: str) -> list[str]:
    """What changed from one release to another, in words."""
    x, y = pick(root, a), pick(root, b)
    p, q = about(x), about(y)
    said = runs.changes(_filled(x), _filled(y)) or ["The design is the same."]
    firm = [f"The program of {r}: {'new' if r not in p['firmware'] else 'gone' if r not in q['firmware'] else 'a different one'}" for r in sorted({*p["firmware"], *q["firmware"]}) if p["firmware"].get(r, {}).get("sha256") != q["firmware"].get(r, {}).get("sha256")]
    tools = [f"{toolchain.shown(k)}: {p['tools'].get(k, {}).get('version') or 'none'} became {q['tools'].get(k, {}).get('version') or 'none'}" for k in sorted({*p["tools"], *q["tools"]}) if p["tools"].get(k) != q["tools"].get(k)]
    was, now = ({r["id"]: r["state"] for r in z["rows"]} for z in (p, q))
    checks = [f"{id}: {WORDS.get(was.get(id), 'not there')} became {WORDS.get(now.get(id), 'not there')}" for id in dict.fromkeys([*was, *now]) if was.get(id) != now.get(id)]
    return [*said, *firm, *tools, *checks]


# ---- reading one, and whether it is still what it was

def about(had: Path) -> dict:
    try:
        return json.loads((Path(had) / ABOUT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise CommandError(f"{Path(had).name} isn't a release: it has no {ABOUT} that can be read") from None


def digest(had: Path) -> str:
    """What stands for the whole release: it covers every file, because the hashes of them are in it."""
    return toolchain.sha((Path(had) / ABOUT).read_bytes())


def pick(root, name: str) -> Path:
    if (folder(root) / str(name) / ABOUT).is_file() and Path(str(name)).name == name:
        return folder(root) / name
    raise CommandError(f"there is no release {name!r}; there is {', '.join(r['name'] for r in standing(root)) or 'none yet'}")


def verify(had: Path) -> list[str]:
    """What is wrong with a package, looking at nothing but the package. An empty list if every file is as it was released."""
    had = Path(had)
    a, wrong = about(had), []
    if a.get("format") != 1:
        return ["it was made by another version of Colosseum, which this one can't read"]
    now = _hashes(had)
    wrong += [f"{f} is missing" for f in a["files"] if f not in now]
    wrong += [f"{f} was changed" for f, x in a["files"].items() if f in now and now[f] != x]
    wrong += [f"{f} was added" for f in now if f not in a["files"]]
    try:
        texts = {f.name: f.read_bytes().decode() for f in (had / "design").iterdir()}
        if Versions(had).tree(texts) != a["design"]["tree"]:
            wrong.append(f"the design in it isn't version {a['design']['version']}")
    except (OSError, UnicodeDecodeError):
        wrong.append("the design in it can't be read")
    return wrong + _decisions_wrong(had)


def judged_again(had: Path) -> list[str]:
    """Check the design in a package again with this Atlas, from the evidence in it, as of the moment it was released. Returns what comes out otherwise than it says. Needs nothing from the computer it was made on.
    What ran out since then is no fault of the release: ran_out tells that."""
    a, was = about(had), {}
    with tempfile.TemporaryDirectory(prefix="atlas_release_", ignore_cleanup_errors=True) as t:
        shutil.copytree(Path(had) / "evidence", Path(t, ".atlas"))
        if (Path(had) / "kicad").is_dir():
            shutil.copytree(Path(had) / "kicad", Path(t, "kicad"))
        for f in (Path(had) / "design").iterdir():
            if f.name == FILE:
                body = json.loads(f.read_text(encoding="utf-8"))
                if (s := f.with_name(SOLIDS)).is_file():
                    body["solids"] = json.loads(s.read_text(encoding="utf-8"))
                Path(t, FILE).write_text(json.dumps({**body, "rev": 1}), encoding="utf-8")
        got = review(Design(t), made=a)
    was, now = ({r["id"]: r for r in rows} for rows in (a["rows"], got["rows"]))
    out = []
    for id in dict.fromkeys([*was, *now]):
        x, y = was.get(id), now.get(id)
        if x is None or y is None or x["state"] != y["state"]:
            out.append(f"{(y or x)['what']}: {WORDS[x['state']] if x else 'not there'} in the release, {WORDS[y['state']] if y else 'not there'} now")
        elif x.get("sha256") != y.get("sha256"):
            out.append(f"{x['what']}, but to something else here")
    return out


def ran_out(had: Path) -> list[str]:
    """What was accepted for only so long when it was released, and would have to be accepted again today."""
    a, day = about(had), lambda t: time.strftime("%d %b %Y", time.localtime(t))
    rows = [r for r in a["rows"] if r["state"] == WAIVED and "when" in r["accepted"]] if a["needs"]["accepted_days"] else []
    return [f"{r['what']} was accepted on {day(r['accepted']['when'])} for {a['needs']['accepted_days']} days, which ended on {day(_until(r['accepted'], a['needs']))}. A new release needs it accepted again." for r in rows if time.time() > _until(r["accepted"], a["needs"])]


# ---- what people decide about it

def decisions(had: Path) -> list[dict]:
    f = Path(had) / DECISIONS
    try:
        return json.loads(_text(f)) if f.exists() else []
    except (OSError, ValueError):
        raise CommandError(f"the decisions about {Path(had).name} can't be read") from None


def _link(row: dict) -> str:
    return toolchain.sha(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())


def _decisions_wrong(had: Path) -> list[str]:
    try:
        rows = decisions(had)
        last, now = "", digest(had)
        for r in rows:
            if r["after"] != last or r["release"] != now:
                return ["what was decided about it doesn't belong to what is in it now"]
            last = _link(r)
    except (CommandError, KeyError, TypeError):
        return ["what was decided about it can't be read"]
    return []


def decide(had: Path, what: str, by: str, note: str = "", role: str = "") -> str:
    """Write down that somebody approved a release, turned it down or took it back. Only for the window, where the person does it: the assistant can't. The name is what was typed, and nothing proves it.
    Returns how the release stands then."""
    had, by = Path(had), " ".join(by.split())
    if what not in ("approved", "rejected", "withdrawn"):
        raise CommandError("a release is approved, rejected or withdrawn")
    if not by:
        raise CommandError("say who decides this")
    if what != "approved" and not note.strip():
        raise CommandError("say why, for whoever reads it later")
    if wrong := verify(had):
        raise CommandError(f"{had.name} isn't what was released any more: {wrong[0]}")
    a, rows = about(had), decisions(had)
    if any(r["what"] == "withdrawn" for r in rows):
        raise CommandError(f"{had.name} was taken back, and that is final. Make a new release")
    if what == "approved" and a["needs"]["independent"] and _same(by, a["by"]):
        raise CommandError(f"{by} made this release, so somebody else has to approve it")
    rows.append({"what": what, "by": by, "role": role.strip(), "note": note.strip(), "when": time.time(), "release": digest(had), "after": _link(rows[-1]) if rows else ""})
    _write(had / DECISIONS, json.dumps(rows, indent=1, ensure_ascii=False).encode())
    return state(had)


def _same(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def state(had: Path) -> str:
    """waiting, approved, rejected, withdrawn, or damaged when the decisions don't belong to it."""
    if _decisions_wrong(had):
        return "damaged"
    rows, last = decisions(had), {}
    for r in rows:
        last[" ".join(r["by"].split()).casefold()] = r["what"]
    if any(r["what"] == "withdrawn" for r in rows):
        return "withdrawn"
    if "rejected" in last.values():
        return "rejected"
    return "approved" if sum(v == "approved" for v in last.values()) >= about(had)["needs"]["approvals"] else "waiting"


def standing(root) -> list[dict]:
    """Every release, the oldest first, and how it stands. An approved one that a later approved one replaces is superseded."""
    out = []
    for f in folder(root).glob(f"*/{ABOUT}"):
        try:
            a = about(f.parent)
            out.append({"name": f.parent.name, "folder": f.parent, "when": a["when"], "by": a["by"], "why": a["why"], "version": a["design"]["version"], "tree": a["design"]["tree"], "needs": a["needs"], "state": state(f.parent), "decisions": decisions(f.parent)})
        except (CommandError, KeyError, TypeError):
            out.append({"name": f.parent.name, "folder": f.parent, "when": 0, "by": "", "why": "", "version": 0, "tree": "", "needs": NEEDS, "state": "damaged", "decisions": []})
    out.sort(key=lambda r: r["when"])
    good = [r for r in out if r["state"] == "approved"]
    for r in good[:-1]:
        r["state"] = "superseded"
    return out


def told(row: dict) -> str:
    """How a release stands, in a line."""
    yes = [r["by"] for r in row["decisions"] if r["what"] == "approved"]
    left = row["needs"]["approvals"] - len({y.casefold() for y in yes})
    how = {"waiting": f"waiting for {left} approval{'s' * (left != 1)}", "approved": f"approved by {', '.join(yes)}", "superseded": "replaced by a later one", "damaged": "DAMAGED: it isn't what was released"}.get(row["state"], row["state"])
    if row["state"] in ("rejected", "withdrawn"):
        r = next(r for r in reversed(row["decisions"]) if r["what"] == row["state"])
        how = f"{'turned down' if row['state'] == 'rejected' else 'taken back'} by {r['by']}: {r['note']}"
    return f"{row['name']}: version {row['version']}, {how}. {row['why']}"


# ---- the sheet

def sheet(a: dict) -> str:
    """The release to read: what somebody has to know to approve it."""
    clean = lambda s: " ".join(str(s).split()).replace("|", "\\|")
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(a["when"]))
    count = {s: sum(r["state"] == s for r in a["rows"]) for s in (PASS, WAIVED)}
    out = [f"# {clean(a['design']['name'])}, release {a['name']}", "", f"{clean(a['why'])}", "", f"Version {a['design']['version']}, made by {clean(a['by'])} on {when}. {count[PASS]} checks hold and {count[WAIVED]} are accepted. It takes {a['needs']['approvals']} approval{'s' * (a['needs']['approvals'] != 1)}"
           + (", not counting whoever made it." if a["needs"]["independent"] else "."), ""]
    out += [f"**{x}**\n" for x in a["remarks"]]

    def table(title: str, head: tuple, rows: list):
        if rows:
            out.extend([f"## {title}", "", f"| {' | '.join(head)} |", f"|{'---|' * len(head)}", *(f"| {' | '.join(map(clean, r))} |" for r in rows), ""])

    reason = lambda r: r["accepted"]["reason"]
    who = lambda x: f"{x['by']}, {time.strftime('%Y-%m-%d', time.gmtime(x['when']))}, version {x['version']}" if "by" in x else ""
    table("Accepted problems", ("What", "Found", "Why it is accepted", "By"), [(r["what"], r["said"], reason(r), who(r["accepted"])) for r in a["rows"] if r["state"] == WAIVED])
    table("Warnings", ("What", "Found", "Accepted because"), [(r["what"], r["said"], reason(r) if "accepted" in r else "") for r in a["warnings"]])
    table("Rules that are weaker than usual", ("Rule", "Usually", "Here"), [*((f"{r['rule']} {r['title']}", r["was"], r["now"]) for r in a["off"]), *((f"{r['rule']} {r['title']}, {r['limit']}", r["was"], r["now"]) for r in a["limits"])])
    from .changes import AGREED, BUILT
    table("Changes in it", ("Change", "Why", "What it touches", "Units already built", "Agreed to by"), [(f"{x['number']}: {x['title']}", x["why"], "; ".join(x["items"][:8]) + (f"; and {len(x['items']) - 8} more" if len(x["items"]) > 8 else ""), BUILT.get(x["built"], "not said"),
                                                                                                         x["decided"]["by"] if x["state"] == AGREED else "nobody") for x in a.get("change_orders", [])])
    if a["before"]:
        out += [f"## Since release {a['before']['name']}", ""]
        out += [f"- No longer checked: {clean(x)}" for x in a["gone"]]
        out += [f"- {clean(x)}" for x in a["changes"][:60]] + ([f"- and {len(a['changes']) - 60} more, in {ABOUT}"] if len(a["changes"]) > 60 else []) + ["" if a["changes"] or a["gone"] else "The design is the same.\n"]
        table("Versions in between", ("Version", "By", "What"), [(v["number"], v["by"], v["note"]) for v in a["versions"]])
    table("Checks", ("What", "How it stands", "Found"), [(r["what"], WORDS[r["state"]], r["said"]) for r in a["rows"]])
    table("Programs", ("Board", "For", "Bytes", "SHA-256"), [(ref, x["for"], x["bytes"], x["sha256"]) for ref, x in a["firmware"].items()])
    table("Parts", ("Place", "Part", "Value", "To order", "Or instead"), [(ref, x["part"], x["value"], x.get("mpn", ""), ", ".join(o["mpn"] for o in x.get("instead", []))) for ref, x in a["parts"].items()])
    table("Made and checked with", ("Tool", "Version"), [(toolchain.shown(k), x["version"]) for k, x in a["tools"].items() if x["version"]])
    return "\n".join(out).rstrip() + "\n"


# ---- without the window, such as in automated testing

def main(args=None) -> int:
    p = argparse.ArgumentParser(prog="python -m atlas.release", description="Check, make and verify releases of a design. It ends with 0 only if all is well.")
    todo = p.add_subparsers(dest="do", required=True)
    for name, text in (("review", "how every check of the design stands"), ("make", "release the design as it is now"), ("list", "the releases of a design")):
        q = todo.add_parser(name, help=text)
        q.add_argument("design", help="the design's folder")
        q.add_argument("--json", action="store_true")
        if name != "list":
            q.add_argument("--run", action="store_true", help="first simulate and test again whatever is out of date")
            q.add_argument("--number", type=int, default=0, help="an older version instead of the design as it is now")
        if name == "make":
            for k in ("name", "why", "by"):
                q.add_argument(f"--{k}", required=True)
    q = todo.add_parser("verify", help="whether a package is what was released")
    q.add_argument("package")
    q.add_argument("--again", action="store_true", help="also check the design in it again, from the evidence in it")
    a = p.parse_args(args)
    for out in (sys.stdout, sys.stderr):
        if hasattr(out, "reconfigure"):
            out.reconfigure(encoding="utf-8")
    try:
        if a.do == "verify":
            wrong = verify(Path(a.package)) or (judged_again(Path(a.package)) if a.again else [])
            print("\n".join([*wrong, *ran_out(Path(a.package))] if wrong else ["Every file is as it was released" + (", and every check comes out the same." if a.again else "."), *ran_out(Path(a.package))]))
            return int(bool(wrong))
        if not (Path(a.design) / FILE).is_file():
            raise CommandError(f"there is no design in {a.design}")
        d = Design(a.design)
        if a.do == "list":
            rows = standing(d.root)
            print(json.dumps([{**r, "folder": str(r["folder"])} for r in rows], ensure_ascii=False) if a.json else "\n".join(map(told, rows)) or "There are no releases yet.")
            return int(any(r["state"] == "damaged" for r in rows))
        if a.run:
            refresh(d)
        if a.do == "make":
            to = make(d, a.name, a.why, a.by, a.number)
            print(json.dumps({"folder": str(to), "digest": digest(to)}) if a.json else f"Released as {to}")
            return 0
        got = review(frozen(d, a.number))
        print(json.dumps(got, ensure_ascii=False) if a.json else "\n".join(in_words(got)))
        return int(not got["ready"])
    except CommandError as e:
        print(f"Not done: {e}.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
