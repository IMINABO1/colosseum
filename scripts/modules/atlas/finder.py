"""One search over everything known about a design: the design itself, its programs, datasheets, simulations, notes, chats and versions."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import code_tests, goals, notebook, pdf_text, runs
from .doc import CommandError, Design

PLACES = ("design", "code", "datasheets", "runs", "notes", "chats", "versions", "library")
PAPERS = (".pdf", ".txt", ".md", ".csv")
BIG = 40_000_000


@dataclass
class Piece:
    place: str
    title: str
    text: str


def _said(v) -> str:
    """A value of the design as words, without its brackets."""
    if isinstance(v, dict):
        return ", ".join(f"{k} {_said(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return " ".join(map(_said, v))
    return f"{v:g}" if isinstance(v, float) else str(v)


def _design(d: Design):
    from .elec.circuit import Circuit
    data = d.data
    ckt = Circuit(data)
    for k, v in data["params"].items():
        yield Piece("design", f"dimension {k}", f"{k} = {_said(v)}")
    for k, p in data["parts"].items():
        yield Piece("design", f"part {k}", _said({a: b for a, b in p.items() if a != "features"}) + "\n" + "\n".join(_said(f) for f in p.get("features", [])))
    for k, c in data["assembly"]["components"].items():
        yield Piece("design", f"component {k}", _said({a: b for a, b in c.items() if a not in ("at", "rot")}))
    for k, j in data["assembly"]["joints"].items():
        yield Piece("design", f"joint {k}", _said(j))
    for k, s in data["circuit"]["symbols"].items():
        dev = ckt.devices.get(k)
        pins = ", ".join(f"{p.name} to {net}" for p in dev.pins if (net := ckt.net_of.get(f"{k}.{p.name}"))) if dev else ""
        yield Piece("design", f"symbol {k}", f"{s['type']} {dev.title if dev else ''}, {_said({**(dev.props if dev else {}), **s['props']})}\n{pins}\n{_said(s.get('sourcing', {}))}")
    for k, members in ckt.nets.items():
        if not k.startswith("unconnected"):
            yield Piece("design", f"net {k}", f"{k}: {', '.join(members)}")
    for k, g in goals.of(data).items():
        yield Piece("design", f"goal {k}", f"{g['expect']} {g.get('why', '')}")
    for table in ("rules", "waivers", "surroundings"):
        if data.get(table):
            yield Piece("design", table, _said(data[table]))


def _code(d: Design):
    from .elec import programs
    for ref, files in programs.of(d.data).items():
        for name, text in files.items():
            rows = text.splitlines()
            for a in range(0, len(rows), 25):
                yield Piece("code", f"{name} of {ref}, line {a + 1}", "\n".join(rows[a:a + 30]))
    for name, t in code_tests.of(d.data).items():
        yield Piece("code", f"code test {name}", f"{t.get('why', '')}\n{t['test']}")


def papers(root) -> list[Path]:
    """Datasheets and notes that lie beside the design, or were given in the chat."""
    root = Path(root)
    found = [*root.glob("*"), *(root / "datasheets").rglob("*"), *(root / ".atlas" / "attached").glob("*")]
    return [f for f in dict.fromkeys(found) if f.suffix.lower() in PAPERS and f.is_file() and f.stat().st_size < BIG]


def words_of(root, f: Path) -> list[str]:
    """A paper's pages. What was read once is kept, because a long datasheet takes some seconds."""
    if f.suffix.lower() != ".pdf":
        text = f.read_text(encoding="utf-8", errors="replace")
        return [text[a:a + 3000] for a in range(0, min(len(text), 600_000), 3000)]
    s = f.stat()
    kept = Path(root) / ".atlas" / "text" / (hashlib.sha1(f"{f.name} {s.st_size} {s.st_mtime_ns}".encode()).hexdigest() + ".json")
    try:
        return json.loads(kept.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    got = pdf_text.pages(f)
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    return got


def _papers(root, trouble: list[str]):
    for f in papers(root):
        try:
            got = words_of(root, f)
        except (CommandError, OSError, RecursionError) as e:
            trouble.append(f"{f.name}: {e}")
            continue
        if f.suffix.lower() == ".pdf" and not any(got):
            trouble.append(f"{f.name} holds only pictures, so its words can't be searched")
        for n, text in enumerate(got):
            yield Piece("datasheets", f"{f.name}, {'page' if f.suffix.lower() == '.pdf' else 'part'} {n + 1}", text)


def _runs(root):
    for r in runs.every(root):
        body = [runs.called(r), _said(r["ask"]), *r["over"], *r["notes"], ", ".join(t["name"] for t in r["traces"] or [])]
        yield Piece("runs", f"run {r['run']}", "\n".join(body))


def _notes(root):
    for n in notebook.every(root):
        yield Piece("notes", f"note {n['id']}", notebook.line(n))


def _chats(root):
    folder = Path(root) / ".atlas"
    for f in [folder / "chat.json", *sorted((folder / "chats").glob("*.json"))]:
        try:
            got = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        when = time.strftime("%d %b %Y", time.localtime(f.stat().st_mtime))
        for k, it in enumerate(got.get("items", [])):
            if it.get("role") in ("you", "assistant") and it.get("text"):
                yield Piece("chats", f"{'this chat' if f.name == 'chat.json' else 'a chat'} of {when}, message {k + 1}, {'the person' if it['role'] == 'you' else 'the assistant'}", it["text"])


def _versions(d: Design):
    for v in d.log()[0]:
        yield Piece("versions", f"version {v.number}", f"{v.title} {v.author} {time.strftime('%d %b %Y', time.localtime(v.time))}")


def _library():
    from . import reuse
    for e in reuse.entries().values():
        yield Piece("library", f"design {e.name}", reuse.line(e))
    for part, kept in reuse._remembered().items():
        yield Piece("library", f"limits of {part}", _said(kept))


def _tokens(text: str) -> list[str]:
    """Words and numbers, with names taken apart as well: MOTOR_PIN is also motor and pin, 3.3V also 3.3."""
    out = []
    text = text.translate(pdf_text.PLAIN)
    for w in re.findall(r"[A-Za-z_]\w*|\d+(?:\.\d+)?[A-Za-zµΩ°%]*", text):
        low = w.lower()
        out.append(low)
        bits = [b.lower() for b in re.findall(r"\d+(?:\.\d+)?|[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[µΩ°]\w*", w)]
        out += bits if len(bits) > 1 else []
    return [t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t for t in out]


def find(design: Design, home, search: str, places=(), most: int = 15) -> tuple[list[tuple[Piece, float]], list[str]]:
    """The pieces that fit best, and what couldn't be searched. home: the design's own folder, which holds the papers, notes and chats also while a scratch copy is worked in."""
    if bad := set(places) - set(PLACES):
        raise CommandError(f"there is no place {', '.join(sorted(bad))}; places are {', '.join(PLACES)}")
    want = list(dict.fromkeys(_tokens(search)))
    if not want:
        raise CommandError("say what to look for")
    trouble: list[str] = []
    make = {"design": lambda: _design(design), "code": lambda: _code(design), "datasheets": lambda: _papers(home, trouble), "runs": lambda: _runs(design.root), "notes": lambda: _notes(home),
            "chats": lambda: _chats(home), "versions": lambda: _versions(design), "library": _library}
    all_ = [p for place in places or PLACES for p in make[place]()]
    bags = [Counter(_tokens(f"{p.title} {p.title} {p.text}")) for p in all_]
    size = [sum(b.values()) for b in bags]
    usual = sum(size) / max(len(size), 1) or 1
    score = [0.0] * len(all_)
    for w in want:
        exact = [b[w] for b in bags]
        # Part of a word counts for less than the whole of it.
        hits = [n or (.4 * sum(v for t, v in b.items() if len(w) > 2 and w in t)) for n, b in zip(exact, bags)]
        rare = math.log(1 + (len(all_) - sum(h > 0 for h in hits) + .5) / (sum(h > 0 for h in hits) + .5))
        for k, h in enumerate(hits):
            if h:
                score[k] += rare * h * 2.2 / (h + 1.2 * (.4 + .6 * size[k] / usual))
    phrase = " ".join(search.lower().split())
    for k, p in enumerate(all_):
        if score[k] and len(want) > 1 and phrase in " ".join(f"{p.title} {p.text}".lower().split()):
            score[k] *= 1.5
    best = sorted((k for k in range(len(all_)) if score[k] > 0), key=lambda k: -score[k])[:most]
    return [(all_[k], score[k]) for k in best], trouble


def snippet(p: Piece, search: str, room: int = 260) -> str:
    """The part of it that has most of the words."""
    want, rows = set(_tokens(search)), [" ".join(r.split()) for r in p.text.splitlines()]
    rows = [r for r in rows if r] or [""]
    worth = [len(want & set(_tokens(r))) for r in rows]
    at = max(range(len(rows)), key=lambda k: worth[k])
    out, k = rows[at], at + 1
    if len(out) > room:
        first = min((m.start() for w in want for m in re.finditer(re.escape(w), out.lower())), default=0)
        a = max(first - room // 3, 0)
        return ("…" if a else "") + out[a:a + room] + ("…" if a + room < len(out) else "")
    while k < len(rows) and len(out) + len(rows[k]) < room:
        out, k = f"{out} / {rows[k]}", k + 1
    return out
