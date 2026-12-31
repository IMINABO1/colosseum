# SPDX-License-Identifier: GPL-2.0-or-later
"""Makes a copy of Colosseum that can be a repository of its own: Blender as one first commit, then every commit of Colosseum. The repository here is only read.

    python build_files/utils/make_public_copy.py FOLDER.git [--branch atlas]

The copy leaves out tests/files, which are 793 MB that only Blender's own tests use, and holds the other files of Git LFS as ordinary ones, so nobody who gets it uses up an allowance for LFS.
The same commits here always give the same commits there, so a later copy can be pushed on top of an earlier one."""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEFT_OUT = b"tests/files/"
LFS = b"filter=lfs diff=lfs merge=lfs -text"
MOST = 50e6         # bytes in one file, from where GitHub warns. It refuses 100 MB
FIRST = """Blender {version}, which Colosseum is built from

Everything in this commit was written by the Blender authors; see AUTHORS and the notices in the files.
It is commit {base} of https://projects.blender.org/blender/blender, without its test files (tests/files).
"""


def git(*args, at=ROOT) -> str:
    p = subprocess.run(["git", *args], cwd=at, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise SystemExit(f"git {args[0]}: {p.stderr.strip()}")
    return p.stdout.strip()


def stored(pointer: bytes, path: bytes) -> bytes:
    """The file that a placeholder of Git LFS stands for."""
    name = re.search(rb"sha256:(\w+)", pointer)[1].decode()
    f = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")) / "lfs" / "objects" / name[:2] / name[2:4] / name
    if not f.is_file():
        raise SystemExit(f"{path.decode()} is only a placeholder here. Run git lfs fetch --all first")
    return f.read_bytes()


def copy(branch: str, to: Path):
    if to.exists():
        raise SystemExit(f"{to} is already there")
    commits = git("rev-list", "--reverse", "--topo-order", branch).split()
    base = commits[0]
    if git("rev-list", "--max-parents=0", branch).split() != [base]:
        raise SystemExit("this works only where Blender's history was left out, as with git clone --depth")
    version = git("describe", "--tags", "--exact-match", base).removeprefix("v")
    who, when = git("log", "-1", "--format=%an <%ae>", branch), git("log", "-1", "--format=%cd", "--date=raw", base)
    git("init", "-q", "--bare", "-b", "main", str(to))
    out = subprocess.Popen(["git", "fast-export", "--reencode=yes", f"refs/heads/{branch}"], cwd=ROOT, stdout=subprocess.PIPE)
    into = subprocess.Popen(["git", "fast-import", "--quiet"], cwd=to, stdin=subprocess.PIPE)
    read, write, pointers, first = out.stdout, into.stdin.write, {}, True
    body = lambda line: read.read(int(line.split()[1]))

    def put(data: bytes):
        if len(data) > MOST:
            raise SystemExit(f"a file has {len(data) / 1e6:.0f} MB, which is too much for GitHub")
        write(b"data %d\n" % len(data) + data + b"\n")

    while line := read.readline():
        if line == b"blob\n":
            mark, data = read.readline(), body(read.readline())
            read.readline()
            if data.startswith(b"version https://git-lfs"):
                pointers[mark.split()[1]] = data
                continue
            write(line + mark)
            put(data.replace(LFS, b"-text") if data.count(LFS) > 9 else data)
        elif line.startswith((b"commit ", b"reset ")):
            write(line.split()[0] + b" refs/heads/main\n")
        elif first and line.startswith((b"author ", b"committer ")):
            write(line.split()[0] + f" {who} {when}\n".encode())
        elif line.startswith(b"data "):
            data = body(line)
            if first:
                data, first = FIRST.format(version=version, base=base).encode(), False
            write(b"data %d\n" % len(data) + data)
        elif line.startswith((b"M ", b"D ")):
            path = line.split(b" ", 3)[3] if line[:1] == b"M" else line[2:]
            if path.lstrip(b'"').startswith(LEFT_OUT):
                continue
            mark = line.split(b" ")[2] if line[:1] == b"M" else b""
            if mark in pointers:
                write(line.replace(b" " + mark + b" ", b" inline ", 1))
                put(stored(pointers[mark], path.strip()))
            else:
                write(line)
        else:
            write(line)
    into.stdin.close()
    if into.wait() or out.wait():
        raise SystemExit("git couldn't make the copy")
    if git("rev-list", "--count", "main", at=to) != str(len(commits)):
        raise SystemExit("some commits are missing in the copy")
    said = git("log", "--format=%B", "main", at=to)
    if found := re.findall(r"(?im)^co-authored-by:.*", said):
        raise SystemExit(f"{len(found)} commits have a co-author line")
    git("repack", "-adq", at=to)
    size = re.search(r"size-pack: (.*)", git("count-objects", "-vH", at=to))[1]
    print(f"{to}: {len(commits)} commits, {size} to upload\nWritten by: {', '.join(sorted(set(git('log', '--format=%an <%ae>, committed by %cn <%ce>', 'main', at=to).splitlines())))}")


def main() -> int:
    p = argparse.ArgumentParser(description="Makes a copy of Colosseum that can be a repository of its own.")
    p.add_argument("to", type=Path)
    p.add_argument("--branch", default="atlas")
    a = p.parse_args()
    copy(a.branch, a.to.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
