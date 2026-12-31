"""Every version of a design, kept as a git repository in .atlas/versions.

Atlas writes git's own format itself, so git doesn't have to be installed and saving takes milliseconds. It never touches
a repository the design's folder may be part of. Any git program can read it: git --git-dir=.atlas/versions log"""
from __future__ import annotations

import hashlib
import os
import re
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

HEAD = "refs/heads/main"
CONFIG = "[core]\n\trepositoryformatversion = 0\n\tfilemode = false\n\tbare = true\n[gc]\n\tauto = 0\n"      # Atlas reads loose objects only


@dataclass(frozen=True)
class Version:
    number: int
    id: str
    tree: str           # the same for two versions that hold the same design
    start: str          # the version it was made from, which after an undo isn't the one before it
    author: str
    time: float
    note: str
    name: str = ""

    @property
    def title(self) -> str:
        return self.name or self.note


class Versions:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._log: list[Version] = []       # without names, which can change

    def tip(self) -> str | None:
        try:
            tip = (self.folder / HEAD).read_text().strip()
        except FileNotFoundError:
            return None
        if not re.fullmatch("[0-9a-f]{40}", tip):
            raise OSError(f"{self.folder / HEAD} is damaged")
        return tip

    def tree(self, files: dict[str, str]) -> str:
        """The id a version with these files has, without keeping it."""
        return _id("tree", _tree({k: _id("blob", v.encode()) for k, v in files.items()}))

    def save(self, files: dict[str, str], author: str, note: str, when: float | None = None, start: str | None = None) -> str:
        """Keep a version. start: the version it was made from, if that isn't the last one."""
        self._begin()
        tip, at = self.tip(), int(time.time() if when is None else when)
        who = re.sub(r"[<>\r\n]", "", author).strip() or "someone"
        tree = self._put("tree", _tree({k: self._put("blob", v.encode()) for k, v in files.items()}))
        parents = [p for p in dict.fromkeys((start or tip, tip)) if p]
        head = [f"tree {tree}", *(f"parent {p}" for p in parents), f"author {who} <> {at} +0000", f"committer {who} <> {at} +0000", "", note.replace("\0", "").strip() or "change", ""]
        new = self._put("commit", "\n".join(head).encode())
        self._point(HEAD, new)
        return new

    def log(self) -> list[Version]:
        """Every version, the oldest first."""
        tip, new, known = self.tip(), [], {v.id: i for i, v in enumerate(self._log)}
        while tip and tip not in known:
            head, _, note = self._get(tip, "commit").decode().partition("\n\n")
            rows = [line.split(" ", 1) for line in head.split("\n")]
            parents = [v for k, v in rows if k == "parent"]
            who, at = re.fullmatch(r"(.*) <.*> (\d+) \S+", next(v for k, v in rows if k == "author")).groups()
            new.append((tip, rows[0][1], parents[0] if parents else "", who, float(at), note.strip()))
            tip = parents[-1] if parents else None
        kept = self._log[:known[tip] + 1] if tip else []
        self._log = kept + [Version(len(kept) + i, *v) for i, v in enumerate(reversed(new), 1)]
        names = self._names()
        return [Version(v.number, v.id, v.tree, v.start, v.author, v.time, v.note, names[v.number]) if v.number in names else v for v in self._log]

    def files(self, version: Version) -> dict[str, str]:
        rows, out = self._get(version.tree, "tree"), {}
        while rows:
            head, _, rest = rows.partition(b"\0")
            out[head.split(b" ", 1)[1].decode()] = self._get(rest[:20].hex(), "blob").decode()
            rows = rest[20:]
        return out

    def rename(self, version: Version, name: str):
        """Give a version a name, as a git tag. An empty name takes it away."""
        tag, name = f"refs/tags/v{version.number}", " ".join(name.split())
        if not name:
            (self.folder / tag).unlink(missing_ok=True)
            return
        self._point(tag, self._put("tag", f"object {version.id}\ntype commit\ntag v{version.number}\ntagger you <> {int(time.time())} +0000\n\n{name}\n".encode()))

    def _names(self) -> dict[int, str]:
        out = {}
        for f in (self.folder / "refs" / "tags").glob("v*"):
            if f.name[1:].isdigit():
                out[int(f.name[1:])] = self._get(f.read_text().strip(), "tag").decode().partition("\n\n")[2].strip()
        return out

    def _begin(self):
        if (self.folder / "HEAD").exists():
            return
        for sub in ("objects", "refs/heads", "refs/tags"):
            (self.folder / sub).mkdir(parents=True, exist_ok=True)
        (self.folder / "config").write_text(CONFIG, newline="\n")
        (self.folder / "HEAD").write_text(f"ref: {HEAD}\n", newline="\n")

    def _put(self, kind: str, body: bytes) -> str:
        key = _id(kind, body)
        at = self.folder / "objects" / key[:2] / key[2:]
        if not at.exists():
            at.parent.mkdir(exist_ok=True)
            _write(at, zlib.compress(_framed(kind, body)))
        return key

    def _get(self, key: str, kind: str) -> bytes:
        try:
            body = zlib.decompress((self.folder / "objects" / key[:2] / key[2:]).read_bytes())
        except zlib.error:
            body = b""
        head, _, body = body.partition(b"\0")
        if head != f"{kind} {len(body)}".encode():
            raise OSError(f"version file {key[:10]} is damaged")
        return body

    def _point(self, ref: str, key: str):
        _write(self.folder / ref, f"{key}\n".encode())


def _framed(kind: str, body: bytes) -> bytes:
    return f"{kind} {len(body)}\0".encode() + body


def _id(kind: str, body: bytes) -> str:
    return hashlib.sha1(_framed(kind, body)).hexdigest()


def _tree(blobs: dict[str, str]) -> bytes:
    return b"".join(f"100644 {name}\0".encode() + bytes.fromhex(blobs[name]) for name in sorted(blobs))


def _write(at: Path, body: bytes):
    """All of it or nothing, even if the power goes."""
    tmp = at.with_name(f"{at.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):
        try:
            return os.replace(tmp, at)
        except PermissionError:     # Windows refuses while someone is reading it
            time.sleep(.02)
    raise OSError(f"{at.name} is locked by another program")


def _text(at: Path) -> str:
    """What is in a file that another window may be writing."""
    for attempt in range(50):
        try:
            return at.read_text(encoding="utf-8")
        except PermissionError:     # Windows locks it for a moment while it is being replaced
            time.sleep(.02)
    raise OSError(f"{at.name} is locked by another program")
