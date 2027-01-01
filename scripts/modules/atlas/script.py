"""The design as text to read, change and save. It is written like Python, but it is only ever read, never run.

written() makes the text, read() turns text back into a design's data, and save() puts what was changed into the design
after the checks every command makes. What changed in the design meanwhile is kept, unless both changed the same thing.
"""
from __future__ import annotations

import ast
import copy
import io
import json
import keyword
import math
import re
import tokenize
from dataclasses import dataclass, field

from .doc import EMPTY, RESERVED, CommandError, Design, check_id, fresh_id, get, numbers, quarter_turn, real, resolve_params
from .expr import FUNCS

WIDE = 112
HIDDEN = ("rev", "solids", "code", "imported", "room")      # imported solids are huge, and programs and a scanned room have a place of their own
HEAD = ("#: Change anything here and press Ctrl S. Names without quotes are dimensions, sizes are in mm.",
        "#: A mistake is shown and nothing is saved. Ctrl Z in the model takes a saved change back.")
SECTIONS = {"dimensions": ("params",), "components": ("assembly", "components"), "joints": ("assembly", "joints"), "groups": ("assembly", "groups"),
            "symbols": ("circuit", "symbols"), "labels": ("circuit", "labels"), "junctions": ("circuit", "junctions"), "wires": ("circuit", "wires"),
            "devices": ("circuit", "devices"), "board": ("pcb",)}
FEATURES, JOINTS = "features", ("assembly", "joints")
# what a row is called, the fields it gives without naming them, and what is left out because it is the usual
ROWS = {("assembly", "components"): ("place", ("part",), {}), ("circuit", "symbols"): ("symbol", ("type",), {"rot": 0, "mirror": False, "props": {}}),
        ("circuit", "labels"): ("label", ("net",), {}), ("circuit", "junctions"): ("junction", ("at",), {}), ("circuit", "wires"): ("wire", ("from", "to"), {}),
        ("circuit", "devices"): ("device", ("title",), {}), ("pcb", "tracks"): ("track", ("net",), {}), ("pcb", "vias"): ("via", ("net",), {}),
        ("pcb", "placement"): ("spot", ("at",), {}), ("wiring", "modules"): ("spot", ("at",), {}), ("rules", "asserts"): ("expect", ("expect",), {}), ("rules", "ranges"): ("range", ("between",), {})}
NEW = {("assembly", "joints"): "joint_", ("circuit", "wires"): "W", ("circuit", "labels"): "L_", ("circuit", "junctions"): "J_", ("pcb", "tracks"): "T", ("pcb", "vias"): "V"}
KINDS = {("assembly", "components"): "component", ("assembly", "joints"): "joint", ("params",): "dimension", ("parts",): "part"}


class ScriptError(CommandError):
    """Why the text can't be saved, and the line that is to blame."""

    def __init__(self, said: str, line: int = 0):
        super().__init__(said)
        self.line = line


# ---- writing

def _word(name) -> bool:
    return isinstance(name, str) and name.isidentifier() and name.isascii() and not keyword.iskeyword(name)


class _Writer:
    def __init__(self, data: dict):
        self.data, self.lines, self.plain = data, [], {}
        self.names = {*data["params"], "pi"}
        self.comments = data.get("comments", {})

    def text(self, s: str) -> str:
        if s not in self.plain:
            self.plain[s] = self._text(s)
        return self.plain[s]

    def _text(self, s: str) -> str:
        if s.startswith("="):
            try:
                node = ast.parse(s[1:], mode="eval").body
                if _Reader(s[1:], self.names).value(node) == s:
                    return s[1:]
            except (SyntaxError, ValueError):
                pass
        if s.count("\n") > 1 and not re.search(r'\\|"""|"$|[^\n\t\x20-\uffff]', s):
            return f'"""{s}"""'
        return json.dumps(s, ensure_ascii=False)

    def flat(self, v) -> str:
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(map(self.flat, v)) + "]"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{json.dumps(k, ensure_ascii=False)}: {self.flat(x)}" for k, x in v.items()) + "}"
        return str(int(v)) if isinstance(v, float) and v.is_integer() and abs(v) < 1e15 else repr(v)

    def value(self, v, before: int, inside: int) -> str:
        """A value on one line if it fits after what is before it, else with its items on lines of their own."""
        one = self.flat(v)
        if before + len(one) <= WIDE or not isinstance(v, (list, tuple, dict)) or not v:
            return one
        pad = " " * (inside + 4)
        if isinstance(v, dict):
            items = [f"{(k := json.dumps(key, ensure_ascii=False))}: {self.value(x, inside + len(k) + 6, inside + 4)}" for key, x in v.items()]
        else:
            items = [self.value(x, inside + 4, inside + 4) for x in v]
        rows = [""]
        for it in items:
            if rows[-1] and (len(rows[-1]) + len(it) + inside + 6 > WIDE or isinstance(v, dict) or "\n" in it):
                rows.append("")
            rows[-1] += (" " if rows[-1] else "") + it + ","
        a, b = "{}" if isinstance(v, dict) else "[]"
        return f"{a}\n" + "\n".join(pad + r for r in rows) + "\n" + " " * inside + b

    def call(self, word: str, row: dict, first=(), usual=None, indent=4, before=0) -> str | None:
        """word(first, name=value), or None if the row has something that can't be written that way."""
        first = [k for k in first if k in row]
        rest = {k: v for k, v in row.items() if k not in first and not (usual and k in usual and v == usual[k])}
        if not all(map(_word, rest)):
            return None
        args = [("", row[k]) for k in first] + [(f"{k}=", v) for k, v in rest.items()]
        one = f"{word}({', '.join(k + self.flat(v) for k, v in args)})"
        if before + len(one) <= WIDE:
            return one
        pad, rows = " " * (indent + 4), [""]
        for k, v in args:
            it = k + self.value(v, indent + 4 + len(k), indent + 4)
            if rows[-1] and (len(rows[-1]) + len(it) + indent + 6 > WIDE or "\n" in it or "\n" in rows[-1]):
                rows.append("")
            rows[-1] += (" " if rows[-1] else "") + it + ","
        return f"{word}(\n" + "\n".join(pad + r for r in rows)[:-1] + ")"

    def remarks(self, path, indent: int):
        self.lines += [" " * indent + c for c in self.comments.get("/".join(path), [])]

    def row(self, path, key: str, value, word="item", first=(), usual=None):
        self.remarks((*path, key), 4)
        head = f"    {key} = " if _word(key) else f"    set({json.dumps(key, ensure_ascii=False)}, "
        end = "" if _word(key) else ")"
        said = self.call(word, value, first, usual, 4, len(head)) if isinstance(value, dict) and (value or path in ROWS) else None
        self.lines.append(head + (said or self.value(value, len(head), 4)) + end)

    def section(self, name: str, path, rows: dict):
        self.lines.append("")
        self.remarks(path, 0)
        self.lines.append(f"with {name}:")
        word, first, usual = ROWS.get(path, ("item", (), {}))
        for k, v in rows.items():
            if path == JOINTS and isinstance(v, dict):
                kind = v.get("type")
                known = _word(kind) and kind not in ("joint", "set")
                self.row(path, k, {a: b for a, b in v.items() if a != "type"} if known else v, kind if known else "joint", ("screw",) if kind == "fastener" else ("a", "b"))
            else:
                self.row(path, k, v, word, first, usual)

    def part(self, name: str, p: dict):
        path = ("parts", name)
        steps = p.get(FEATURES)
        head = {"name": name, **{k: v for k, v in p.items() if k != FEATURES or not v}}
        self.lines.append("")
        self.remarks(path, 0)
        said = self.call("part", head, ("name",), None, 0, 6)
        if not steps:
            self.lines.append(said)
            return
        self.lines.append(f"with {said}:")
        for f in steps:
            self.row((*path, FEATURES), f["id"], {k: v for k, v in f.items() if k not in ("id", "type")}, f["type"])
            if not {*f} - {"id", "type"}:
                self.lines[-1] = self.lines[-1].replace("{}", f"{f['type']}()")

    def tables(self, name: str, path, table: dict):
        """A table, then the tables in it."""
        def inner(k, v):
            return isinstance(v, dict) and v and ((*path, k) in ROWS or path not in ROWS and all(isinstance(x, (dict, list)) for x in v.values()) or path in ((x,) for x in ("rules", "wiring", "surroundings")))
        plain = {k: v for k, v in table.items() if v != {} and not inner(k, v)}
        if plain:
            self.section(name, path, plain)
        for k, v in table.items():
            if inner(k, v) and _word(k):
                self.tables(f"{name}.{k}", (*path, k), v)
            elif inner(k, v):
                raise CommandError(f"{'.'.join(path)} has a table called {k!r}, which can't be written as a script")


def shown(data: dict, part: str | None = None) -> dict:
    """What a script of this design, or of one part of it, is about."""
    if part is None:
        return {k: v for k, v in data.items() if k not in HIDDEN}
    of = f"parts/{part}"
    notes = {k: v for k, v in data.get("comments", {}).items() if k == of or k.startswith((of + "/", "params"))}
    return {"params": data["params"], "parts": {part: get(data["parts"], part, "part")}, **({"comments": notes} if notes else {})}


def written(data: dict, part: str | None = None) -> str:
    data = shown(data, part)
    w = _Writer(data)
    w.lines += HEAD
    if "name" in data:
        w.remarks(("name",), 0)
        w.lines += ["", f"name = {json.dumps(data['name'], ensure_ascii=False)}"]
    if data["params"]:
        w.section("dimensions", ("params",), data["params"])
    for name, p in data["parts"].items():
        w.part(name, p)
    named = {path: name for name, path in SECTIONS.items()}
    for top, table in data.items():
        if top in ("name", "params", "parts", "comments"):
            continue
        if not isinstance(table, dict):
            raise CommandError(f"the design has {top!r}, which can't be written as a script")
        if top in ("assembly", "circuit"):
            for k, v in table.items():
                if v:
                    w.section(named.get((top, k), f"{top}.{k}"), (top, k), v)
        else:
            w.tables(named.get((top,), top), (top,), table)
    if end := w.comments.get("end"):
        w.lines += ["", *end]
    return "\n".join(w.lines) + "\n"


# ---- reading

class _Reader:
    """Turns parsed values into data. Whatever isn't a plain value must be a sum of dimensions, and is kept as it was written."""

    def __init__(self, text: str, names):
        self.rows, self.names = [r.encode() for r in text.split("\n")], names

    def source(self, n) -> str:
        a, b = n.lineno - 1, n.end_lineno - 1
        if a == b:
            return self.rows[a][n.col_offset:n.end_col_offset].decode()
        return " ".join(r.decode().strip() for r in [self.rows[a][n.col_offset:], *self.rows[a + 1:b], self.rows[b][:n.end_col_offset]])

    def value(self, n):
        if isinstance(n, ast.Constant):
            v = n.value
            if v is None or isinstance(v, (str, bool, int)) or isinstance(v, float) and math.isfinite(v):
                return v
            raise ScriptError(f"{self.source(n)} isn't a number or text", n.lineno)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant) and type(n.operand.value) in (int, float) and math.isfinite(n.operand.value):
            return -n.operand.value
        if isinstance(n, (ast.List, ast.Tuple)):
            return [self.value(x) for x in n.elts]
        if isinstance(n, ast.Dict):
            out = {}
            for k, v in zip(n.keys, n.values):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                    raise ScriptError("a name in { } has to be in quotes, such as {\"ohms\": 220}", (k or v).lineno)
                out[k.value] = self.value(v)
            return out
        called = {id(x.func) for x in ast.walk(n) if isinstance(x, ast.Call)}
        for x in ast.walk(n):
            if isinstance(x, ast.Name):
                if id(x) in called and x.id not in FUNCS:
                    raise ScriptError(f"there is no {x.id}() to work a size out with; use {', '.join(FUNCS)}", x.lineno)
                if id(x) not in called and x.id not in self.names:
                    fixed = {"true": "True", "false": "False", "null": "None", "none": "None"}.get(x.id)
                    raise ScriptError(f"write {fixed}, not {x.id}" if fixed else f"there is no dimension {x.id}. If it is a word and not a size, put it in quotes: \"{x.id}\"", x.lineno)
            elif not isinstance(x, (ast.BinOp, ast.UnaryOp, ast.Call, ast.Constant, ast.Compare, ast.operator, ast.unaryop, ast.cmpop, ast.expr_context)):
                raise ScriptError(f"{self.source(n)!r} isn't a value Colosseum can use here", n.lineno)
        return "=" + self.source(n)


@dataclass
class Read:
    data: dict
    lines: dict = field(default_factory=dict)       # where each thing is, by its place in the design

    def line(self, path) -> int:
        """The line of this place, or of the nearest thing around it."""
        for k in range(len(path), 0, -1):
            if tuple(path[:k]) in self.lines:
                return self.lines[tuple(path[:k])]
        return 0


def _path(n) -> tuple[str, ...] | None:
    """The table a section is about: joints, or board.tracks."""
    names = []
    while isinstance(n, ast.Attribute):
        names.insert(0, n.attr)
        n = n.value
    if not isinstance(n, ast.Name):
        return None
    return (*SECTIONS.get(n.id, (n.id,)), *names)


class _Script:
    def __init__(self, text: str):
        self.text, self.out, self.spans = text, Read({}), []
        try:
            tree = ast.parse(text)
        except SyntaxError as e:
            raise ScriptError(f"this can't be read: {e.msg}", e.lineno or 0) from None
        except ValueError as e:
            raise ScriptError(f"this can't be read: {e}") from None
        withs = [s for s in tree.body if isinstance(s, ast.With)]
        dims = {t.id for w in withs if _path(w.items[0].context_expr) == ("params",) for s in w.body if isinstance(s, ast.Assign) for t in s.targets if isinstance(t, ast.Name)}
        self.values = _Reader(text, dims | {"pi"})
        for s in tree.body:
            self.top(s)
        self._comments()

    def top(self, s):
        if isinstance(s, ast.Pass):
            return
        if isinstance(s, ast.Assign) and self.target(s) == "name":
            self.put((), "name", self.values.value(s.value), s, s.end_lineno)
        elif isinstance(s, ast.Expr) and self.is_call(s.value, "part"):
            self.part(s.value, [], s, s.end_lineno)
        elif isinstance(s, ast.With) and len(s.items) == 1 and s.items[0].optional_vars is None:
            what = s.items[0].context_expr
            if self.is_call(what, "part"):
                self.part(what, s.body, s, what.end_lineno)
            elif path := _path(what):
                if path[0] in HIDDEN or path[0] not in EMPTY or path in (("parts",), ("assembly",), ("circuit",)):
                    raise ScriptError(f"there is no section {self.values.source(what)}; use {', '.join(SECTIONS)}, wiring, surroundings or rules, or with part(\"name\"):", s.lineno)
                self.mark(path, s, what.end_lineno)
                self.section(path, s.body)
            else:
                raise ScriptError("a section looks like with joints: or with part(\"lid\"):", s.lineno)
        else:
            raise ScriptError("only sections go here, such as with joints: or with part(\"lid\"):", s.lineno)

    @staticmethod
    def is_call(n, name: str) -> bool:
        return isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name

    def target(self, s) -> str:
        if len(s.targets) != 1 or not isinstance(s.targets[0], ast.Name):
            raise ScriptError("give one name and what it is, such as wall = 2.4. A name with other signs in it goes in set(\"the name\", ...)", s.lineno)
        return s.targets[0].id

    def table(self, path) -> dict:
        at = self.out.data
        for k in path:
            at = at.setdefault(k, {})
        return at

    def mark(self, path, s, end: int):
        self.out.lines.setdefault(path, s.lineno)
        self.spans.append((s.lineno, end, path))

    def put(self, path, key: str, value, s, end: int):
        table = self.table(path)
        if key in table:
            raise ScriptError(f"{key} is here twice; the other one is on line {self.out.lines[(*path, key)]}", s.lineno)
        table[key] = value
        self.mark((*path, key), s, end)

    def args(self, call, first: tuple) -> dict:
        if len(call.args) > len(first):
            raise ScriptError(f"{call.func.id}() takes {'only ' + ' and '.join(first) + ' without a name' if first else 'every value with its name, such as size=[10, 20, 5]'}", call.lineno)
        out = {k: self.values.value(v) for k, v in zip(first, call.args)}
        for k in call.keywords:
            if k.arg is None or k.arg in out:
                raise ScriptError(f"{k.arg} is given twice" if k.arg else "** can't be used here", k.value.lineno)
            out[k.arg] = self.values.value(k.value)
        return out

    def rows(self, body):
        """Each line of a section as its name, or None if it has none, and what it is."""
        for s in body:
            if isinstance(s, ast.Pass):
                continue
            if isinstance(s, ast.Assign):
                yield s, self.target(s), s.value
            elif isinstance(s, ast.Expr) and self.is_call(s.value, "set"):
                c = s.value
                if len(c.args) != 2 or c.keywords or not (isinstance(c.args[0], ast.Constant) and isinstance(c.args[0].value, str)):
                    raise ScriptError("set() takes a name in quotes and what it is, such as set(\"Left arm\", [\"arm\", \"hand\"])", s.lineno)
                yield s, c.args[0].value, c.args[1]
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name):
                yield s, None, s.value
            else:
                raise ScriptError("a line here looks like name = value", s.lineno)

    def section(self, path, body):
        word, first, usual = ROWS.get(path, ("item", (), {}))
        rows = list(self.rows(body))
        given = {key for _, key, _ in rows}
        for s, key, v in rows:
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id not in FUNCS:
                name = v.func.id
                if path == JOINTS:
                    row = self.args(v, ("screw",) if name == "fastener" else ("a", "b"))
                    row = row if name == "joint" else {"type": name, **row}
                elif name == word:
                    row = self.args(v, first)
                    for k, x in usual.items():
                        row.setdefault(k, copy.deepcopy(x))
                else:
                    raise ScriptError(f"there is no {name}() here; use {word}()", s.lineno)
            else:
                row = self.values.value(v)
            if key is None:
                have = {*self.table(path), *given} - {None}
                key = row["part"] if path == SECTIONS["components"] and isinstance(row.get("part"), str) and row["part"] not in have else fresh_id(have, NEW.get(path, f"{word}_"))
            self.put(path, key, row, s, s.end_lineno)

    def part(self, call, body, s, end: int):
        p = self.args(call, ("name",))
        name = p.pop("name", None)
        if not isinstance(name, str):
            raise ScriptError("a part needs its name first, such as part(\"lid\", material=\"PETG\")", s.lineno)
        if "library" not in p:
            p.setdefault(FEATURES, [])
        elif body:
            raise ScriptError(f"{name} is a bought part, so it has no steps", s.lineno)
        self.put(("parts",), name, p, s, end)
        path, ids, rows = ("parts", name, FEATURES), {}, list(self.rows(body))
        given = {key for _, key, _ in rows} - {None}
        for r, key, v in rows:
            if not (isinstance(v, ast.Call) and isinstance(v.func, ast.Name)):
                raise ScriptError("a step of a part looks like body = box(size=[40, 30, 5])", r.lineno)
            key = key or fresh_id({*ids, *given}, v.func.id + "_")
            if key in ids:
                raise ScriptError(f"{name} has two steps called {key}; the other one is on line {ids[key]}", r.lineno)
            ids[key] = r.lineno
            p[FEATURES].append({"id": key, "type": v.func.id, **self.args(v, ())})
            self.mark((*path, key), r, r.end_lineno)

    def _comments(self):
        """Comments stay with the line they are on, or the next one."""
        found: dict[str, list[str]] = {}
        spans = sorted(self.spans)
        for t in tokenize.generate_tokens(io.StringIO(self.text).readline):
            if t.type != tokenize.COMMENT or t.string.startswith("#:"):
                continue
            line = t.start[0]
            on = [p for a, b, p in spans if a <= line <= b] or [p for a, _, p in spans if a > line][:1]
            found.setdefault("/".join(on[-1]) if on else "end", []).append(t.string)
        if found:
            self.out.data["comments"] = found


def read(text: str) -> Read:
    return _Script(text).out


# ---- putting it into the design

GONE = object()


def _same(a, b) -> bool:
    return a is b or a is not GONE and b is not GONE and json.dumps(a) == json.dumps(b)


def _whole(x, path):
    """A row of the design with the usual values that reading fills in, to compare it with one that was read."""
    if path[:-1] in ROWS and isinstance(x, dict):
        return {**ROWS[path[:-1]][2], **x}
    return {FEATURES: [], **x} if path[:-1] == ("parts",) and isinstance(x, dict) and "library" not in x else x


def _even(a: dict, b: dict):
    """A section that is left out of one text is an empty one if the other has it."""
    for top in {*a, *b}:
        if not isinstance(EMPTY.get(top), dict):
            continue
        for x in (a, b):
            table = x.setdefault(top, {})
            for k in EMPTY[top]:
                table.setdefault(k, {})


def merged(base, mine, now, path=()):
    """What the design is now, with what differs between base and mine done to it."""
    if mine is GONE and base is not GONE and (path in ROWS or path in SECTIONS.values()):
        mine = {}
    if base is GONE and now == {}:
        base = {}       # an empty table isn't written, so the text can't say that it is there
    if _same(mine, base):
        return now
    if _whole(now, path) == base:
        return mine
    if isinstance(mine, dict) and isinstance(now, dict) and isinstance(base, dict):
        keys = list(dict.fromkeys([*mine, *now] if list(mine) != list(base) else [*now, *mine]))
        out = {k: merged(base.get(k, GONE), mine.get(k, GONE), now.get(k, GONE), (*path, k)) for k in keys}
        return {k: v for k, v in out.items() if v is not GONE}
    if mine is GONE and now is GONE or mine is not GONE and now is not GONE and mine == now:
        return now
    if base is GONE:
        raise _At(path, f"the design already has a {KINDS.get(path[:-1], 'line')} called {path[-1]}; use another name")
    raise _At(path, f"{_called(path)} was {'deleted' if now is GONE else 'changed'} in the design while you were editing it here. Copy what you need, then press Go back to see how it is now")


class _At(CommandError):
    def __init__(self, path, said: str):
        super().__init__(said)
        self.path = path


def _called(path) -> str:
    return path[1] if path[0] == "parts" and len(path) > 1 else path[2] if path[0] in ("assembly", "circuit", "pcb", "wiring", "rules") and len(path) > 2 else path[-1]


def differs(old: dict, new: dict) -> list[str]:
    """The names of what is different, for the History."""
    out = []
    for top in dict.fromkeys([*new, *old]):
        a, b = old.get(top, {}), new.get(top, {})
        if top in ("rev", "comments") or a == b:
            continue
        if top == "name" or not isinstance(b, dict):
            out.append(top)
            continue
        for k in dict.fromkeys([*b, *a]):
            x, y = a.get(k, {}), b.get(k, {})
            if x == y:
                continue
            deeper = top not in ("params", "parts") and isinstance(x, dict) and isinstance(y, dict)
            out += [i for i in dict.fromkeys([*y, *x]) if x.get(i) != y.get(i)] if deeper else [k]
    return list(dict.fromkeys(out))


def save(design: Design, text: str, base: str, author: str = "you") -> bool:
    """Put into the design what was changed in the text since base, the text it began as. False if nothing was."""
    script, was = read(text), read(base)
    if _same(script.data, was.data):
        return False
    _even(script.data, was.data)

    def change(now: dict) -> dict:
        try:
            out = merged(was.data, script.data, now)
            for top, table in EMPTY.items():
                out.setdefault(top, copy.deepcopy(table))
            return checked(now, out, design.root)
        except _At as e:
            raise ScriptError(str(e), script.line(e.path)) from None

    design.reload()
    new = change(copy.deepcopy(design.data))        # the slow work, before the design is locked for others
    said = differs(design.data, new)
    return design.replace(change, author, "Script: " + (", ".join(said[:4]) + (f" and {len(said) - 4} more" if len(said) > 4 else "") if said else "comments"))


# ---- checking

class _Check:
    def __init__(self, old: dict, new: dict, root):
        self.old, self.d = old, Design.from_data(new)
        self.d.root = root

    def at(self, path, fn, *args, **kw):
        """Do one check. Whatever is wrong is said about this place."""
        try:
            return fn(*args, **kw)
        except _At:
            raise
        except ValueError as e:
            raise _At(path, f"{_called(path)}: {e}") from None
        except (TypeError, KeyError, IndexError, AttributeError, OverflowError, ZeroDivisionError) as e:
            raise _At(path, f"{_called(path)} can't be used like this: {type(e).__name__}: {e}") from None

    def table(self, path, data=None) -> dict:
        at = self.d.data if data is None else data
        for k in path:
            at = at.get(k, {})
        return at

    def changed(self, *path) -> list[str]:
        """Rows that are new or different."""
        old, new = self.table(path, self.old), self.table(path)
        if not isinstance(new, dict):
            raise _At(path, f"{'.'.join(path)} must be a section")
        return [k for k, v in new.items() if k not in old or v != old[k]]

    def fields(self, path, known, row: dict):
        if not isinstance(row, dict):
            raise _At(path, f"{_called(path)} must have fields, not be just {row!r}")
        seen = self.table(path[:-1], self.old).get(path[-1])
        seen = seen if isinstance(seen, dict) else {}
        if extra := [k for k in row if k not in known and k not in seen]:
            raise _At(path, f"{_called(path)} has no {', '.join(extra)}; it has {', '.join(known)}")

    def replay(self, path, key: str, command, *args, **kw):
        """Take a row out and have its own command make it again, so the script can't get past a check the command makes."""
        table = self.table(path)
        order, row = list(table), table.pop(key)
        self.at((*path, key), command, self.d, *args, **kw)
        table = self.table(path)
        if key not in table:
            table[key] = row
        for k in order:
            table[k] = table.pop(k)

    def run(self) -> dict:
        d = self.d
        if extra := [k for k in d.data if k not in EMPTY and k not in self.old and k != "comments"]:
            raise _At((extra[0],), f"a design has no {extra[0]}")
        if not isinstance(d.data["name"], str) or not d.data["name"].strip():
            raise _At(("name",), "the name must be some text")
        self.dimensions()
        self.parts()
        self.circuit()
        self.board()
        self.assembly()
        self.settings()
        return d.data

    def dimensions(self):
        for k in self.changed("params"):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or k in RESERVED:
                raise _At(("params", k), f"{k!r} can't name a dimension; use letters, digits and _, and not {', '.join(sorted(RESERVED))}")
            v = self.d.data["params"][k]
            if not isinstance(v, str):
                self.at(("params", k), real, v, k)
        try:
            self.params = resolve_params(self.d.data["params"])
        except ValueError as e:
            stuck = str(e).partition(" ")[2].partition(":")[0].split(", ")
            raise _At(("params", next((k for k in stuck if k in self.changed("params")), stuck[0])), str(e)) from None

    def parts(self):
        from .mech import commands as C
        from .mech import gdt
        from .mech.model import part_built
        from .mech.part import FEATURES as STEPS
        from .mech.part import FeatureError
        parts = self.d.data["parts"]
        for name in self.changed("parts"):
            path, p = ("parts", name), parts[name]
            self.at(path, check_id, name)
            self.fields(path, ("title", "library", "params") if "library" in p else ("title", "material", "process", "color", "drawing", "features"), p)
            if "library" not in p:
                p["material"] = self.at(path, C._material, p.get("material", "PETG"))
                p.setdefault("title", name.replace("_", " "))
                p.setdefault("process", "3D print")
            if "color" in p:
                p["color"] = self.at(path, C._color, p["color"])
            old = {f["id"]: f for f in self.old["parts"].get(name, {}).get(FEATURES, [])}
            for f in p.get(FEATURES, []):
                here = (*path, FEATURES, f["id"])
                if f == old.get(f["id"]):
                    continue
                self.at(here, check_id, f["id"])
                if f["type"] not in STEPS:
                    raise _At(here, f"there is no step {f['type']}(); use {', '.join(STEPS)}")
                words = {"id", "type", "op", "off", *re.findall(r"\w+", STEPS[f["type"]]), *old.get(f["id"], ())}
                if extra := [k for k in f if k not in words]:
                    raise _At(here, f"{f['type']}() has no {', '.join(extra)}. It takes: {STEPS[f['type']]}")
        was = None
        for name in parts:
            if parts[name].get("library") == "pcb":
                continue
            try:
                part_built(self.d.data, self.params, name)
            except FeatureError as e:
                if name in self.old["parts"] and parts[name] == self.old["parts"][name]:
                    was = was or resolve_params(self.old["params"])
                    try:
                        part_built(self.old, was, name)
                    except FeatureError:
                        continue
                raise _At(("parts", name, FEATURES, getattr(e, "feature", "")), f"part {name}: {e}") from None
        for name in self.changed("parts"):
            if "drawing" in parts[name] and parts[name]["drawing"] != self.old["parts"].get(name, {}).get("drawing"):
                self.at(("parts", name), gdt.put_back, self.d, name, parts[name]["drawing"])
        C._forget_solids(self.d)

    def circuit(self):
        from .elec import circuit as E
        from .elec.follow import Follower
        from .elec.library import check_spec, device, read_props
        d, c, old = self.d, self.d.data["circuit"], self.old["circuit"]
        if c == old:
            return
        for k in self.changed("circuit", "devices"):
            path = ("circuit", "devices", k)
            self.fields(path, ("title", "ref", "pins", "props", "units", "model", "footprint", "source", "origin", "drawn", "assumed", "category", "chip", "board"), c["devices"][k])
            for f, v in (("ref", "U"), ("props", {}), ("units", {}), ("model", []), ("footprint", None), ("source", "")):
                c["devices"][k].setdefault(f, v)
            self.at(path, check_spec, c["devices"][k], k)
        for ref, s in c["symbols"].items():
            if device(c, s.get("type")) is None:
                raise _At(("circuit", "symbols", ref), f"{ref}: there is no device {s.get('type')!r}")
        for ref in self.changed("circuit", "symbols"):
            path, s = ("circuit", "symbols", ref), c["symbols"][ref]
            self.at(path, check_id, ref)
            self.fields(path, ("type", "at", "rot", "mirror", "props", "unused", "footprint", "sourcing", "sources", "drawn"), s)
            s["at"], s["rot"], s["mirror"] = self.at(path, E._snap, s.get("at")), self.at(path, quarter_turn, s["rot"]), bool(s["mirror"])
            dev = device(c, s["type"])
            s["props"] = self.at(path, read_props, dev, {}, s["props"])
            if bad := [n for n in s.get("unused", []) if dev.pin(n) is None]:
                raise _At(path, f"{ref} ({dev.title}) has no pin {bad[0]!r}")
            if s.get("footprint") and s["footprint"] != old["symbols"].get(ref, {}).get("footprint"):
                from .elec.board import set_footprint
                self.at(path, set_footprint, d, ref, s["footprint"])
        for k in self.changed("circuit", "labels"):
            path, x = ("circuit", "labels", k), c["labels"][k]
            self.at(path, check_id, k)
            self.fields(path, ("net", "kind", "at", "rot"), x)
            x["net"] = self.at(path, E._net_name, x.get("net"))
            x.setdefault("kind", E._kind_of(x["net"]))
            if x["kind"] not in E.LABEL_KINDS:
                raise _At(path, f"kind must be one of {', '.join(E.LABEL_KINDS)}")
            x["at"] = self.at(path, E._snap, x.get("at"))
            if "rot" in x:
                x["rot"] = self.at(path, quarter_turn, x["rot"])
        for k in self.changed("circuit", "junctions"):
            path = ("circuit", "junctions", k)
            self.at(path, check_id, k)
            if k in c["labels"]:
                raise _At(path, f"{k} is a label already")
            c["junctions"][k]["at"] = self.at(path, E._snap, c["junctions"][k].get("at"))
        changed, joined = set(self.changed("circuit", "wires")), {}
        for k, w in c["wires"].items():
            path = ("circuit", "wires", k)
            if k in changed:
                self.at(path, check_id, k)
                self.fields(path, ("from", "to", "via", "awg", "color", "length_mm"), w)
                if not (isinstance(w.get("from"), str) and isinstance(w.get("to"), str)):
                    raise _At(path, f"{k}: a wire needs its two ends, such as wire(\"U1.VCC\", \"C1.1\")")
                for f, fn in (("via", lambda v: [E._snap(p) for p in v]), ("awg", E._gauge), ("length_mm", lambda v: real(v, "length_mm", least=0))):
                    if f in w:
                        w[f] = self.at(path, fn, w[f])
            for end in ("from", "to"):
                w[end] = self.at(path, E._endpoint, d, w[end])
            ends = frozenset((w["from"], w["to"]))
            if k in changed and len(ends) < 2:
                raise _At(path, f"{k}: a wire needs two different ends")
            if k in changed and ends in joined:
                raise _At(path, f"{k} joins the same two points as {joined[ends]}")
            joined[ends] = k
        self._gone_symbols()
        self.at(("circuit", "wires"), Follower(self.old, "script", {}).update, d.data)

    def _gone_symbols(self):
        """What belonged to a symbol goes with it, or with its new name if only that is different."""
        from . import harness
        from .elec import programs
        from .mech import wired
        data = self.d.data
        old, new = self.old["circuit"]["symbols"], data["circuit"]["symbols"]
        added = [r for r in new if r not in old]
        for ref in [r for r in old if r not in new]:
            to = next((r for r in added if (new[r]["type"], new[r]["at"]) == (old[ref]["type"], old[ref]["at"])), None)
            for table in (data["wiring"]["modules"], data["pcb"].get("placement", {})):
                if ref in table:
                    spot = table.pop(ref)
                    if to:
                        table.setdefault(to, spot)
            for m in (programs, wired, harness):
                m.renamed(data, ref, to) if to else m.deleted(data, ref)

    def board(self):
        from .elec import board as B
        from .elec.circuit import Circuit
        d, p, old = self.d, self.d.data["pcb"], self.old["pcb"]
        if p == old:
            return
        known = ("outline", "holes", "thickness", "layers", "stackup", "rules", "pours", "assembled", "stack", "placement", "tracks", "vias")
        if extra := [k for k in p if k not in known and k not in old]:
            raise _At(("pcb", extra[0]), f"a board has no {extra[0]}; it has {', '.join(known)}")
        for k, v in (("placement", {}), ("tracks", {}), ("vias", {})) if p else ():
            p.setdefault(k, v)
        now = lambda k: p.get(k) != old.get(k)
        if now("layers") and p.get("layers", 2) not in B.COUNTS:
            raise _At(("pcb", "layers"), f"a board can have 2, 4 or 6 copper layers, not {p['layers']!r}")
        if now("rules") and p.get("rules"):
            rules, p["rules"] = p["rules"], {}
            self.at(("pcb", "rules"), B.set_board, d, rules=rules)
        for k in ("outline", "holes", "pours", "assembled"):
            if now(k) and k in p:
                self.at(("pcb", k), B.set_board, d, **{k: p[k]})
        if any(map(now, ("thickness", "stackup", "layers"))):
            self.at(("pcb", "thickness"), B._set_stackup, p, p.get("thickness"), p.get("stackup"))
        for ref in self.changed("pcb", "placement"):
            self.fields(("pcb", "placement", ref), ("at", "rot", "side"), p["placement"][ref])
            self.replay(("pcb", "placement"), ref, B.put_parts, {ref: p["placement"][ref]})
        names = B.layer_names(p)
        for k, t in p.get("tracks", {}).items():
            if t.get("layer") not in names:
                raise _At(("pcb", "tracks", k), f"{k} is on {t.get('layer')}, and this board has {', '.join(names)}")
        for k in self.changed("pcb", "tracks"):
            self.fields(("pcb", "tracks", k), ("net", "layer", "w", "pts"), t := p["tracks"][k])
            self.replay(("pcb", "tracks"), k, B.add_track, t.get("net"), t.get("pts", []), t["layer"], t.get("w"), k)
        nets = Circuit(d.data) if self.changed("pcb", "vias") else None
        for k in self.changed("pcb", "vias"):
            path, v = ("pcb", "vias", k), p["vias"][k]
            self.fields(path, ("net", "at"), v)
            v["net"], v["at"] = nets.net_of.get(v.get("net"), v.get("net")), self.at(path, numbers, v.get("at"), 2, "at")
            if v["net"] not in nets.nets:
                raise _At(path, f"{k}: there is no net {v['net']!r}")
        self.at(("pcb",), lambda: B.Board(Circuit(d.data)))

    def assembly(self):
        from . import harness
        from .mech import commands as C
        from .mech.model import Model
        d, asm, old = self.d, self.d.data["assembly"], self.old["assembly"]
        comps, joints = asm["components"], asm["joints"]
        for k in self.changed("assembly", "components"):
            path, c = ("assembly", "components", k), comps[k]
            self.at(path, check_id, k)
            self.fields(path, ("part", "ground", "at", "rot", "physics", "carries", "cameras"), c)
            for f in ("at", "rot"):
                if f in c:
                    c[f] = self.at(path, C._three, d, c[f], f)
            if not isinstance(c.get("ground", False), bool):
                raise _At(path, f"{k}: ground must be True or False")
        for k, c in comps.items():
            if c.get("part") not in d.data["parts"]:
                raise _At(("assembly", "components", k), f"{k} is made from the part {c.get('part')!r}, which isn't there")
        gone = [k for k in old["components"] if k not in comps]
        if not asm.get("groups", True):
            del asm["groups"]
        if gone:
            for k in gone:
                harness.gone(d.data, k)
            if "groups" in asm:
                C._leave(asm, gone)
        for g in self.changed("assembly", "groups"):
            path, ids = ("assembly", "groups", g), asm["groups"][g]
            self.at(path, C._group_name, asm, g)
            if not isinstance(ids, list) or not ids:
                raise _At(path, f"{g} must be a list of components")
            if lost := [i for i in ids if i not in comps]:
                raise _At(path, f"{g} has {lost[0]!r} in it, which isn't a component")
            if twice := [i for i in ids for h, other in asm["groups"].items() if h != g and i in other]:
                raise _At(path, f"{twice[0]} is in two groups; it can only be in one")
        for j in joints.values():
            if isinstance(j, dict) and j.get("geared") and j["geared"] not in joints:
                del j["geared"]
        if d.data["parts"] == self.old["parts"] and d.data["params"] == self.old["params"] and comps == old["components"] and joints == old["joints"]:
            return
        m = self.at(("assembly", "components"), Model.of, d)
        for k in self.changed("assembly", "joints"):
            path, j = ("assembly", "joints", k), joints[k]
            self.at(path, check_id, k)
            if not isinstance(j, dict):
                raise _At(path, f"{k} must be a joint, such as rigid(\"base.top\", \"lid.under\")")
            tied = {f: j.pop(f) for f in ("wired",) if f in j}
            self.at(path, C._check_joint, d, j, m)
            j |= tied
        if m.joint_errors:
            before = Model.of(Design.from_data(self.old)).joint_errors
            for k, e in m.joint_errors.items():
                if k not in before:
                    raise _At(("assembly", "joints", k), f"{k}: {e}")

    def settings(self):
        from .code_tests import set_code_test
        from .doc import add_assert, set_rule
        from .elec.circuit import place_module
        from .harness import Harness, set_harness
        from .mech import contacts, loads, stack, surroundings
        from .trials import set_range
        d = self.d
        rules, now, old = d.data["rules"], d.data["surroundings"], self.old["surroundings"]
        known = ("severity", "waive", "asserts", "limits", "tolerances", "fits", "contacts", "load_cases", "goals", "tests", "ranges")
        if extra := [k for k in rules if k not in known and k not in self.old["rules"]]:
            raise _At(("rules", extra[0]), f"rules has no {extra[0]}; it has {', '.join(known)}")
        for k in self.changed("rules", "asserts"):
            self.replay(("rules", "asserts"), k, add_assert, k, **{"expect": None, **rules["asserts"][k]})
        for k in self.changed("rules", "waive"):
            if not isinstance(rules["waive"][k], str) or not rules["waive"][k].strip():
                raise _At(("rules", "waive", k), f"{k}: say in quotes why it is accepted")
        for k in self.changed("rules", "severity"):
            self.replay(("rules", "severity"), k, set_rule, k, severity=rules["severity"][k])
        for k in self.changed("rules", "limits"):
            self.replay(("rules", "limits"), k, set_rule, k, limits=rules["limits"][k])
        for k in self.changed("rules", "tolerances"):
            self.replay(("rules", "tolerances"), k, stack.set_tolerance, k, *numbers(rules["tolerances"][k], 2, k))
        for k in self.changed("rules", "fits"):
            self.replay(("rules", "fits"), k, stack.add_fit, k, **rules["fits"][k])
        for k in self.changed("rules", "contacts"):
            self.replay(("rules", "contacts"), k, contacts.add_contact, k, **rules["contacts"][k])
        for k in self.changed("rules", loads.CASES):
            self.replay(("rules", loads.CASES), k, loads.add_load_case, k, **rules[loads.CASES][k])
        for k in self.changed("rules", "goals"):
            was = self.old["rules"].get("goals", {}).get(k)
            if was is None or {f: v for f, v in was.items() if f not in ("expect", "why")} != {f: v for f, v in rules["goals"][k].items() if f not in ("expect", "why")}:
                raise _At(("rules", "goals", k), f"{k}: a new goal starts from a simulation. Here you can change what an existing one expects, or delete it")
        for k in self.changed("rules", "tests"):
            t = rules["tests"][k]
            self.replay(("rules", "tests"), k, set_code_test, k, **({"test": None, **t} if isinstance(t, dict) else {"test": t}))
        for k in self.changed("rules", "ranges"):
            self.replay(("rules", "ranges"), k, set_range, k, **{"between": None, **rules["ranges"][k]})
        if now != old:
            pairs = now.get("friction", {})
            self.at(("surroundings",), surroundings.set_surroundings, d, reset=True, **{k: v for k, v in now.items() if k != "friction"})
            if pairs:
                d.data["surroundings"]["friction"] = {k: self.at(("surroundings", "friction", k), _grips, v, k) for k, v in pairs.items()}
        for ref in self.changed("wiring", "modules"):
            self.replay(("wiring", "modules"), ref, place_module, ref, **d.data["wiring"]["modules"][ref])
        if (h := d.data["wiring"].get("harness")) and h != self.old["wiring"].get("harness"):
            if h.get("set") != self.old["wiring"].get("harness", {}).get("set") and (s := h.get("set")):
                h["set"] = {}
                self.at(("wiring", "harness", "set"), set_harness, d, **s)
            self.at(("wiring", "harness"), Harness, d)


def _grips(v, what):
    """The friction between two materials: while they slide, or that and at rest."""
    if isinstance(v, list):
        return [real(x, what, least=0, most=5) for x in numbers(v, 2, what)]
    return real(v, what, least=0, most=5)


def checked(old: dict, new: dict, root=None) -> dict:
    """The new design in the form its commands would have left it, or a refusal that says what is wrong and where."""
    return _Check(old, new, root).run()


# ---- things to put in

STEPS = {
    "box": 'box(size=[20, 20, 5], at=[0, 0, 0])', "cylinder": 'cylinder(d=10, h=5, at=[0, 0, 0])',
    "extrude": 'outline = sketch(plane="XY", shapes=[{"rect": [30, 20]}])\nextrude(sketch="outline", distance=5)',
    "revolve": 'profile = sketch(plane="XZ", shapes=[{"rect": [4, 10], "at": [8, 5]}])\nrevolve(sketch="profile", axis="Y", angle=360)',
    "sweep": 'bar = sketch(plane="XY", shapes=[{"circle": 4}])\nsweep(sketch="bar", path=[[0, 0, 0], [0, 0, 20], [20, 0, 20]], r=5)',
    "loft": 'low = sketch(plane="XY", shapes=[{"rect": [20, 20]}])\nhigh = sketch(plane={"base": "XY", "offset": 15}, shapes=[{"circle": 10}])\nloft(sketches=["low", "high"])',
    "gear": 'gear(module=1, teeth=20, width=6, bore=3)',
    "hole": 'hole(face=">Z", at=[[0, 0]], size="M3", kind="clearance")', "boss": 'boss(face=">Z", at=[[0, 0]], d=7, h=6, hole="M3")',
    "fillet": 'fillet(edges=">Z", r=0.5)', "chamfer": 'chamfer(edges=">Z", d=0.5)', "shell": 'shell(open=">Z", wall=1)',
    "pattern": 'pattern(of="NAME", linear={"dir": [1, 0, 0], "step": 10, "count": 2})', "mirror": 'mirror(of="NAME", plane="YZ")',
    "connector": 'connector(name="top", face=">Z", at=[0, 0])', "holes": "holes()"}
LINES = {
    "Dimension": ("dimensions", 'size = 10'), "Component": ("components", 'place("PART")'), "Rigid joint": ("joints", 'rigid("base.top", "lid.under")'),
    "Hinge": ("joints", 'revolute("base.pin", "arm.eye", limits=[-90, 90])'), "Slide": ("joints", 'slider("rail.start", "sled.under", limits=[0, 50])'),
    "Screw": ("joints", 'fastener("screw_1.seat", through=["lid.h.1"], into="base.post.1")'), "Group": ("groups", 'set("Left arm", ["arm", "hand"])'),
    "Symbol": ("symbols", 'R1 = symbol("R", at=[0, 0], props={"ohms": 1000})'), "Wire": ("wires", 'wire("R1.1", "R2.1")'), "Net label": ("labels", 'label("GND", at=[0, 0])'),
    "Tolerance": ("rules.tolerances", 'set("=wall", [0.2, 0.2])'), "Fit": ("rules.fits", 'lid_clears = item(a="base.rim", b="lid.under", least=0.1)'),
    "Meant contact": ("rules.contacts", 'latch = item(a="hook", b="catch", why="the hook holds the lid")'),
    "Code test": ("rules.tests", 'button = item(test="""\nSW1 = closed\nwait 50 ms\ncheck A1.D9 = high\n""")'),
    "Own rule": ("rules.asserts", 'light = expect("mass(\'*\') < 500", why="to be carried")'),
    "Load case": ("rules.load_cases", 'push = item(on=["lid"], supports=[{"at": "lid.under", "hold": "all"}], loads=[{"on": "lid.>Z", "force": [0, 0, -10]}], needs={"safety": 2}, kind="steady")')}
PART = 'with part("NAME", material="PETG", process="3D print"):\n    body = box(size=[20, 20, 5])'


def insert(text: str, line: int, what: str) -> tuple[str, int]:
    """The text with a step, a line or a new part put in where it belongs, and the line it is on. A step goes after the one the cursor is on."""
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise ScriptError(f"put line {e.lineno} right first: {e.msg}", e.lineno or 0) from None
    rows, taken = text.rstrip().split("\n"), {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    parts = [s for s in tree.body if isinstance(s, (ast.With, ast.Expr)) and _Script.is_call(c := s.items[0].context_expr if isinstance(s, ast.With) else s.value, "part") and c.args]
    named = {(s.items[0].context_expr if isinstance(s, ast.With) else s.value).args[0].value: s for s in parts}

    def put(at: int, new: list[str]) -> tuple[str, int]:
        return "\n".join([*rows[:at], *new, *rows[at:]]) + "\n", at + 1 + next(i for i, r in enumerate(new) if r.strip() and not r.startswith("with "))

    if what == "Part":
        new = [""] + PART.replace("NAME", fresh_id(named, "part_")).split("\n")
        return put(parts[-1].end_lineno if parts else len(rows), new)
    if what in STEPS:
        bodies = [s for s in parts if isinstance(s, ast.With)]
        inside = next((s for s in bodies if s.lineno <= line <= s.end_lineno), bodies[0] if len(bodies) == 1 else None)
        if inside is None:
            raise ScriptError("put the cursor in the part this step is for", line)
        after = next((s for s in inside.body if s.lineno <= line <= s.end_lineno), inside.body[-1])
        said = STEPS[what]
        for name in re.findall(r"^(\w+) = ", said, re.M):
            said = re.sub(rf"\b{name}\b(?= = |\")", name if name not in taken else fresh_id(taken, name + "_"), said)
        if isinstance(after, ast.Assign):
            said = said.replace("NAME", after.targets[0].id)
        return put(after.end_lineno, ["    " + r for r in said.split("\n")])
    section, said = LINES[what]
    said = said.replace("PART", next(iter(named), "PART"))
    if m := re.match(r"(\w+) = ", said):
        head = m[1].rstrip("0123456789")
        said = said if m[1] not in taken else f"{fresh_id(taken, head + ('' if head != m[1] else '_'))} = {said[m.end():]}"
    have = next((s for s in tree.body if isinstance(s, ast.With) and ast.unparse(s.items[0].context_expr) == section), None)
    return put(have.end_lineno, ["    " + said]) if have else put(len(rows), ["", f"with {section}:", "    " + said])
