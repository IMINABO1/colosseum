"""The design file. People (in Blender) and agents (over MCP) change it only through commands.

One JSON file holds the parts, assembly, circuit and board. Every applied batch of commands is atomic,
can be undone by anyone, and is kept for good as a version with its author. .atlas/history is only for undoing.
"""
from __future__ import annotations

import copy
import inspect
import json
import math
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from .expr import ExprError, call_names, names_used, number, resolve_params
from .versions import Version, Versions

FILE = "design.atlas.json"
SOLIDS = "solids.json"
UNDO_KEEP = 200

EMPTY = {
    "name": "Untitled", "rev": 0, "params": {}, "parts": {},
    "assembly": {"components": {}, "joints": {}},
    "circuit": {"symbols": {}, "labels": {}, "junctions": {}, "wires": {}, "devices": {}},
    "surroundings": {},
    "wiring": {"modules": {}, "routes": {}},
    "pcb": {},
    "rules": {"severity": {}, "waive": {}, "asserts": {}, "limits": {}},
}


class CommandError(ValueError):
    """The command can't be applied. The message says why and what to do instead."""


PAUSED = "They paused you to change something themselves, so nothing was done. Stop here and take no other step: they say when you carry on."


class Paused(CommandError):
    """The person has taken over, so only they change the design."""


COMMANDS: dict[str, Callable] = {}


def command(fn):
    COMMANDS[fn.__name__] = fn
    return fn


def describe_commands() -> list[dict]:
    out = []
    for name, fn in COMMANDS.items():
        sig = inspect.signature(fn)
        args = []
        for p in list(sig.parameters.values())[1:]:
            t = p.annotation if isinstance(p.annotation, str) else getattr(p.annotation, "__name__", "")
            args.append(f"{p.name}: {t}" + ("" if p.default is p.empty else f" = {p.default!r}"))
        out.append({"do": name, "args": args, "help": inspect.cleandoc(fn.__doc__ or ""),
                    "domain": fn.__module__.split(".")[1]})
    return out


def fresh_id(taken, prefix: str) -> str:
    nums = [int(m.group(1)) for k in taken if (m := re.fullmatch(re.escape(prefix) + r"(\d+)", k))]
    return f"{prefix}{max(nums, default=0) + 1}"


def check_id(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\-+]*", name or ""):
        raise CommandError(f"{name!r} is not a valid name; use letters, digits, _ or -")
    return name


def real(v, what: str, least: float | None = None, over: float | None = None, most: float | None = None) -> float:
    """A finite number inside its range, or a refusal that says what was wrong."""
    try:
        if isinstance(v, bool):
            raise ValueError
        x = float(v)
    except (TypeError, ValueError):
        raise CommandError(f"{what} must be a number, not {v!r}") from None
    if not math.isfinite(x):
        raise CommandError(f"{what} must be a finite number")
    if least is not None and x < least:
        raise CommandError(f"{what} can't be below {least:g}; got {x:g}")
    if over is not None and x <= over:
        raise CommandError(f"{what} must be more than {over:g}; got {x:g}")
    if most is not None and x > most:
        raise CommandError(f"{what} can't be above {most:g}; got {x:g}")
    return x


def numbers(v, count: int, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != count:
        raise CommandError(f"{what} must be {count} numbers, not {v!r}")
    return [real(x, what) for x in v]


def quarter_turn(rot) -> int:
    deg = real(rot, "rot")
    if deg % 90:
        raise CommandError(f"rot must be a multiple of 90 degrees; got {deg:g}")
    return int(deg) % 360


def get(table: dict, key: str, what: str):
    if key not in table:
        near = ", ".join(list(table)[:12]) or "none yet"
        raise CommandError(f"there is no {what} {key!r} (have: {near})")
    return table[key]


def stamp(path: Path):
    """Changes each time the file is written. Its time alone can stay the same when two programs write right after each other."""
    try:
        s = path.stat()
    except FileNotFoundError:
        return 0
    return s.st_mtime_ns, s.st_ino


@contextmanager
def locked(lock: Path, timeout=10.0):
    """Keep other programs out of a file while it is read, changed and written."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):
            try:
                if time.time() - lock.stat().st_mtime > 30:
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.time() - t0 > timeout:
                raise CommandError("the design is being edited by someone else; try again")
            time.sleep(0.02)
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


class Design:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.path = self.root / FILE
        self.hist = self.root / ".atlas" / "history"
        self.versions = Versions(self.root / ".atlas" / "versions")
        self.unkept = ""                # why the last change isn't in the versions, if it isn't
        self.data: dict = copy.deepcopy(EMPTY)
        self.mtime = 0
        if self.path.exists():
            self.reload()

    @classmethod
    def from_data(cls, data: dict) -> "Design":
        d = cls.__new__(cls)
        d.root = d.path = d.hist = d.versions = None
        d.mtime = 0
        d.data = _filled(data)
        return d

    def reload(self) -> bool:
        m = stamp(self.path)
        if m == self.mtime:
            return False
        self.data = _filled(json.loads(self.path.read_text(encoding="utf-8")))
        self.mtime = m
        return True

    @property
    def params(self) -> dict[str, float]:
        return resolve_params(self.data["params"])

    def _lock(self):
        return locked(self.root / ".atlas" / "lock")

    def _write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(_text(self.data), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(tmp, self.path)
                break
            except PermissionError:
                time.sleep(0.02)
        else:
            raise CommandError(f"{self.path.name} is locked by another program")
        self.mtime = stamp(self.path)

    def apply(self, commands: list[dict] | dict, author: str = "you", note: str = "") -> list:
        """Run commands in order. If any fails, nothing changes, not even for someone still holding the old data."""
        commands = [commands] if isinstance(commands, dict) else list(commands)
        with self._lock():
            self.reload()
            before, self.data = self.data, copy.deepcopy(self.data)
            results = []
            try:
                for i, c in enumerate(commands):
                    results.append(self._one(dict(c), i))
                resolve_params(self.data["params"])
            except Exception as e:
                self.data = before
                if isinstance(e, ValueError):
                    raise CommandError(str(e)) from None
                raise
            if self.data == before:
                return results
            self._save(before, author, note or ", ".join(dict.fromkeys(c.get("do", "?") for c in commands)))
        return results

    def _save(self, before: dict, author: str, note: str):
        if author != "you" and (self.root / ".atlas" / "paused.json").exists():
            self.data = before
            raise Paused(PAUSED)
        entry = {"rev": before["rev"] + 1, "author": author, "time": time.time(), "note": note, "before": before}
        if before.get("solids") and before["solids"] == self.data.get("solids"):     # imported solids are big and seldom change
            entry |= {"before": {k: v for k, v in before.items() if k != "solids"}, "same_solids": True}
        self.data["rev"], self.unkept = entry["rev"], ""
        try:
            log, tree = self._kept(before), self._tree(before)
            start = next((v.id for v in reversed(log) if v.tree == tree), None)
            self.versions.save(_files(self.data), author, note, entry["time"], start)
        except (OSError, ValueError) as e:      # losing a version is no reason to refuse the change
            self.unkept = str(e)
        self.hist.mkdir(parents=True, exist_ok=True)
        (self.hist / f"{self.data['rev']:06d}.json").write_text(json.dumps(entry), encoding="utf-8")
        for f in self.hist.glob("*.redo"):
            f.unlink()
        for old in sorted(self.hist.glob("*.json"))[:-UNDO_KEEP]:
            old.unlink()
        self._write()

    def _tree(self, data: dict) -> str:
        return self.versions.tree(_files(data))

    def _kept(self, now: dict) -> list[Version]:
        """Every version, after making sure that the design as it is now is one of them. Needs the lock."""
        if not self.versions.tip():
            self._keep_undone(now)
        log, tree = self.versions.log(), self._tree(now)
        if now["rev"] == 0 and _files(now) == _files(EMPTY) or any(v.tree == tree for v in log):
            return log
        self.versions.save(_files(now), "you", "Changed outside Colosseum" if log else "As it was before")
        return self.versions.log()

    def _keep_undone(self, now: dict):
        """Designs from before there were versions have only the steps of undo. Each says how the design was before it."""
        steps = [json.loads(f.read_text(encoding="utf-8")) for f in sorted([*self.hist.glob("*.json"), *self.hist.glob("*.redo")], key=lambda f: f.stem)]
        if steps and steps[0]["before"]["rev"]:
            self.versions.save(_files(steps[0]["before"]), "you", "As it was before", steps[0]["time"])
        for e, after in zip(steps, [*(e["before"] for e in steps[1:]), steps[-1].get("after", now) if steps else now]):
            self.versions.save(_files(after), e["author"], e["note"], e["time"])

    def log(self) -> tuple[list[Version], int]:
        """Every version, the oldest first, and the number of the one the design is at now."""
        log, tree = self.versions.log(), self._tree(self.data)
        if self.path.exists() and not any(v.tree == tree for v in log):
            with self._lock():
                self.reload()
                log, tree = self._kept(self.data), self._tree(self.data)
        return log, next((v.number for v in reversed(log) if v.tree == tree), 0)

    def version(self, number: int) -> Version:
        log = self.log()[0]
        if not 1 <= number <= len(log):
            raise CommandError(f"there is no version {number}" + (f"; they go from 1 to {len(log)}" if log else ""))
        return log[number - 1]

    def at(self, v: Version) -> dict:
        files = self.versions.files(v)
        return _filled({**json.loads(files[FILE]), **({"solids": json.loads(files[SOLIDS])} if SOLIDS in files else {})})

    def restore(self, number: int, author: str = "you") -> str | None:
        """Make the design what it was in a version. That is a new change, so every later version stays and undo works."""
        v = self.version(number)
        old = self.at(v)
        with self._lock():
            self.reload()
            before = self.data
            if v.tree == self._tree(before):
                return None
            self.data = old
            self._save(before, author, f"Back to version {number}: {v.title}")
        return v.title

    def replace(self, change, author: str, note: str) -> bool:
        """Change the whole design at once: change gets what it is now and gives what it should be."""
        with self._lock():
            self.reload()
            before = self.data
            self.data = _filled({**change(copy.deepcopy(before)), "rev": before["rev"]})
            try:
                resolve_params(self.data["params"])
            except ValueError as e:
                self.data = before
                raise CommandError(str(e)) from None
            if self.data == before:
                return False
            self._save(before, author, note)
        return True

    def rename(self, number: int, name: str):
        """Name a version, so it is easy to find. An empty name takes it away."""
        v = self.version(number)
        with self._lock():
            self.versions.rename(v, name)

    def _one(self, c: dict, i: int):
        name = c.pop("do", None)
        fn = COMMANDS.get(name)
        if fn is None:
            raise CommandError(f"command {i + 1}: unknown command {name!r}; call atlas_commands for the list")
        try:
            inspect.signature(fn).bind(self, **c)
        except TypeError as e:
            raise CommandError(f"command {i + 1} ({name}): {e}") from None
        from .elec.follow import Follower
        follower = Follower(self.data, name, c)
        try:
            out = fn(self, **c)
            follower.update(self.data)
            return out
        except ValueError as e:
            raise CommandError(f"command {i + 1} ({name}): {e}") from None
        except (TypeError, KeyError, IndexError, AttributeError, OverflowError, ZeroDivisionError) as e:
            args = ", ".join(f"{k}={v!r}"[:80] for k, v in c.items())
            raise CommandError(f"command {i + 1} ({name}) can't use these arguments ({args}): {type(e).__name__}: {e}. "
                               f"It takes {inspect.signature(fn).replace(parameters=list(inspect.signature(fn).parameters.values())[1:])}") from e

    def history(self, limit=30) -> list[dict]:
        out = []
        for f in sorted(self.hist.glob("*.json"), reverse=True)[:limit] if self.hist else []:
            e = json.loads(f.read_text(encoding="utf-8"))
            out.append({k: e[k] for k in ("rev", "author", "time", "note")})
        return out

    def steps(self) -> list[int]:
        """The changes that undo can take back, by the revision each made."""
        return sorted(int(f.stem) for f in self.hist.glob("*.json")) if self.hist else []

    def when(self, redo: bool) -> float | None:
        """When the change that undo or redo would touch was made."""
        steps = sorted(self.hist.glob("*.redo" if redo else "*.json")) if self.hist else []
        return json.loads(steps[0 if redo else -1].read_text(encoding="utf-8"))["time"] if steps else None

    def undo(self) -> str | None:
        with self._lock():
            self.reload()
            entries = sorted(self.hist.glob("*.json"))
            if not entries:
                return None
            e = json.loads(entries[-1].read_text(encoding="utf-8"))
            now = copy.deepcopy(self.data)
            self.data = _filled({**e["before"], **({"solids": now["solids"]} if e.get("same_solids") else {})})
            self.data["rev"] = now["rev"]
            entries[-1].with_suffix(".redo").write_text(json.dumps({**e, "after": now}), encoding="utf-8")
            entries[-1].unlink()
            self._write()
            return f"{e['note']} (by {e['author']})"

    def redo(self) -> str | None:
        with self._lock():
            self.reload()
            entries = sorted(self.hist.glob("*.redo"))
            if not entries:
                return None
            e = json.loads(entries[0].read_text(encoding="utf-8"))
            after = e.pop("after")
            entries[0].with_suffix(".json").write_text(json.dumps(e), encoding="utf-8")
            entries[0].unlink()
            self.data = _filled(after)
            self._write()
            return e["note"]


class OldVersion(Design):
    """An earlier version, to look at. It has the design's folder but can't be changed."""

    def __init__(self, now: Design, version: Version):
        self.root, self.path, self.hist, self.versions = now.root, now.path, now.hist, now.versions
        self.mtime, self.unkept, self.shown = 0, "", version
        self.data = {**now.at(version), "rev": now.data["rev"]}

    def reload(self) -> bool:
        return False

    def _refuse(self, *_, **__):
        raise CommandError(f"This is version {self.shown.number}, to look at only. To change it, restore it first.")

    apply = undo = redo = restore = _refuse


def _text(data: dict) -> str:
    text = json.dumps(data, indent=1, ensure_ascii=False)
    return re.sub(r"\[\s+((?:[-\d.eE]+|\"[^\"\n]*\")(?:,\s+(?:[-\d.eE]+|\"[^\"\n]*\"))*)\s+\]",
                  lambda m: "[" + re.sub(r",\s+", ", ", m.group(1)) + "]", text)


def _files(data: dict) -> dict[str, str]:
    """What a version holds. The revision counts changes and isn't part of the design."""
    solids = {SOLIDS: _text(data["solids"])} if data.get("solids") else {}
    return {FILE: _text({k: v for k, v in data.items() if k not in ("rev", "solids")}), **solids}


def _filled(data: dict) -> dict:
    out = copy.deepcopy(EMPTY)
    for k, v in copy.deepcopy(data).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


@command
def set_name(d: Design, name: str):
    """Name the design."""
    if not isinstance(name, str) or not name.strip():
        raise CommandError("the name must be some text")
    d.data["name"] = name.strip()


@command
def set_param(d: Design, name: str, value: float | str | None):
    """Set a named dimension, e.g. wall = 2.4 or "=board_w + 2*gap". Use it in any feature as "=wall". None deletes it."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name or "") or name in RESERVED:
        raise CommandError(f"{name!r} can't name a dimension; use letters, digits and _, and not {', '.join(sorted(RESERVED))}")
    params = d.data["params"]
    if value is None:
        if name not in params:
            raise CommandError(f"there is no dimension {name!r}")
        if users := _param_users(d.data, name):
            raise CommandError(f"{name} is used by {', '.join(users[:6])}; change those first")
        del params[name]
        return
    was = copy.deepcopy(d.data)
    params[name] = value if isinstance(value, str) else real(value, name)
    resolve_params(params)
    if _param_users(d.data, name):
        _refuse_if_broken(d, was)


RESERVED = {"pi", "min", "max", "abs", "sqrt", "sin", "cos", "tan", "round", "and", "or", "not", "if", "in", "is", "for", "from", "lambda"}


def _param_users(data: dict, name: str) -> list[str]:
    """What mentions a dimension, as "part lid" or "joint_1"."""
    def texts(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, (dict, list)):
            for y in x.values() if isinstance(x, dict) else x:
                yield from texts(y)

    asm = data["assembly"]
    places = {**{k: v for k, v in data["params"].items() if k != name}, **{f"part {k}": v for k, v in data["parts"].items()},
              **asm["components"], **asm["joints"], **{f"your rule {k}": "=" + a["expect"] for k, a in data["rules"]["asserts"].items()}}
    return [k for k, v in places.items() if any(t.startswith("=") and name in names_used(t[1:]) for t in texts(v))]


def _refuse_if_broken(d: "Design", was: dict):
    """A new dimension must leave every part that built before still building."""
    if not d.data["parts"]:
        return
    from .mech.model import part_built
    from .mech.part import FeatureError
    for part in d.data["parts"]:
        try:
            part_built(d.data, d.params, part)
        except FeatureError as e:
            try:
                part_built(was, resolve_params(was["params"]), part)
            except FeatureError:
                continue
            raise CommandError(f"that would break part {part}: {e}") from None


@command
def add_assert(d: Design, id: str, expect: str, why: str = ""):
    """Add your own rule, checked with the built-in ones. Examples:
    "4.75 <= V('U1.VCC') <= 5.25", "I('F1') < 0.5", "P('R1') < 0.125", "mass('*') < 500", "gap('lid','uno') > 1"."""
    from .rules import ASSERT_CALLS
    unknown = call_names(expect) - set(ASSERT_CALLS) - RESERVED
    if unknown:
        raise CommandError(f"there is no {', '.join(sorted(unknown))}(); use {', '.join(ASSERT_CALLS)}")
    d.data["rules"]["asserts"][check_id(id)] = {"expect": expect, "why": why}


@command
def remove_assert(d: Design, id: str):
    """Delete one of your own rules."""
    get(d.data["rules"]["asserts"], id, "assert")
    del d.data["rules"]["asserts"][id]


@command
def waive(d: Design, finding: str, reason: str):
    """Accept one finding (use its whole key from the check results) and record why. It holds until the finding gets worse. An empty reason removes the waiver."""
    if reason.strip():
        d.data["rules"]["waive"][finding] = reason
    else:
        from .rules import stem
        table = d.data["rules"]["waive"]
        for key in [k for k in table if k == finding or k != stem(k) and stem(k) == stem(finding)]:
            del table[key]


@command
def set_rule(d: Design, rule: str, severity: str | None = None, limits: dict | None = None):
    """Change a rule's severity ("error", "warning", "off") or its numeric limits."""
    from .rules import all_rules
    known = get(all_rules(), rule, "rule")
    for k, v in (limits or {}).items():
        if k not in known.limits:
            raise CommandError(f"{rule} has no limit {k!r}; it has {', '.join(known.limits) or 'none'}")
        limits = {**limits, k: real(v, k, least=0)}
    if severity is not None:
        if severity not in ("error", "warning", "off"):
            raise CommandError("severity must be error, warning or off")
        d.data["rules"]["severity"][rule] = severity
    if limits:
        d.data["rules"]["limits"].setdefault(rule, {}).update(limits)
