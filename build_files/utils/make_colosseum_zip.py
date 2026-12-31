# SPDX-License-Identifier: GPL-2.0-or-later
"""Packs the built app into a .zip that other people can use, with its licences and the place where its exact source is.

    python build_files/utils/make_colosseum_zip.py --source URL [--to FOLDER] [--app build/bin]

URL is where everybody can get the source, such as https://github.com/NAME/REPOSITORY. The commit is added to it, and has to be there before the .zip is given to anyone: the GPL asks for that.

It packs only an app that was built from the commit that is checked out here, with nothing changed since. The Python packages, Yosys, ngspice and the Arduino tools aren't in it: setup_colosseum.bat in the
.zip gets them from their makers, in the versions of atlas_deps. So nothing is handed on that isn't ours to give, such as the Claude program inside claude-agent-sdk."""
import argparse
import hashlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OURS = "scripts/modules/atlas/", "scripts/startup/bl_app_templates_system/Atlas/"
ONLY_FOR_BUILDING = {"datatoc.exe", "makesdna.exe", "makesrna.exe", "msgfmt.exe", "shader_tool.exe"}
NOT_OURS = {"readme.html", "oculus.json", "blender_oculus.cmd"}     # these are about Blender as Blender gives it out
DEPS = "setup.py", "site.lock", "yosys.lock", "requirements.txt", "yosys-requirements.txt"
LFS = b"version https://git-lfs"
SETUP = '''@echo off
rem Gets what Colosseum needs beside itself, in fixed versions. Usage: setup_colosseum.bat [--look] [--yes]
"%~dp05.2\\python\\bin\\python.exe" "%~dp0atlas_deps\\setup.py" %*
if "%~1"=="" pause
'''
ABOUT = '''Colosseum
=========

An app for designing real hardware: parts, circuit, board and the programs on it. It is an early test version for Windows 10 and 11, 64 bit. Don't rely on it alone for anything that can hurt somebody.

1. Unpack this .zip to a folder of your own, not to Program Files.
2. Start setup_colosseum.bat once. It says what it gets and how much that is, and asks first.
3. Start blender-launcher.exe. The files keep Blender's names, because Colosseum is built on Blender.

Windows may warn that it doesn't know who made this, because the programs aren't signed.


Licence and source
------------------

Colosseum is a changed version of Blender {blender}. It isn't made or supported by the Blender Foundation. It is free software under the GNU General Public License, version 3 or later, without any warranty:
see COPYING.txt and the folder license. KiCad's part libraries in it are under CC-BY-SA 4.0 with an exception: see {kicad}.

The whole source of exactly this version, with all that builds it:

    {source}
    commit {commit}

ATLAS.md there says how to build it. Blender's ready-made libraries, which it is built with, are commit {libs} of
https://projects.blender.org/blender/lib-windows_x64, and build_files/build_environment in the source says how each of them is made and where its own source is.
'''


class Refused(SystemExit):
    pass


def git(*args) -> str:
    p = subprocess.run(["git", *args], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise Refused(f"git {args[0]}: {p.stderr.strip()}")
    return p.stdout.strip()


def same(a: bytes, b: bytes) -> bool:
    return a == b or b"\0" not in a and a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n")


def built_from(app: Path) -> str:
    said = subprocess.run([str(app / "blender.exe"), "--version"], stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=60).stdout
    return m[1] if (m := re.search(r"build hash: (\w+)", said)) else ""


def wanted(f: Path, app: Path) -> bool:
    at = f.relative_to(app)
    return not (f.suffix in (".pdb", ".exp", ".blend1") or "__pycache__" in at.parts or len(at.parts) == 1 and (f.suffix == ".lib" or f.name in ONLY_FOR_BUILDING | NOT_OURS))


def differs(app: Path) -> list[str]:
    """Scripts in the app that aren't in the source, or not the same there, and those of Colosseum that the app lacks."""
    source = set(git("ls-files", "scripts").splitlines())
    there = {f.relative_to(app / "5.2").as_posix(): f for f in (app / "5.2" / "scripts").rglob("*") if f.is_file() and wanted(f, app) and f.suffix not in (".dll", ".pyd")}     # those are compiled
    lacks = {f for f in source - set(there) if f.startswith(OURS)}
    return sorted(lacks | {k for k, f in there.items() if k not in source or not same((ROOT / k).read_bytes(), f.read_bytes())})


def pack(app: Path, to: Path, source: str) -> Path:
    if not re.fullmatch(r"https://[\w.\-]+/\S+", source):
        raise Refused("--source has to be a https:// address where everybody can get the source")
    if not (app / "blender.exe").is_file():
        raise Refused(f"There is no built app in {app}. build_atlas.bat makes it")
    if changed := git("status", "--porcelain", "--untracked-files=no"):
        raise Refused(f"The source here has changes that aren't committed, so nobody could get exactly this version:\n{changed[:800]}")
    commit = git("rev-parse", "HEAD")
    if not (made := built_from(app)) or not commit.startswith(made):
        raise Refused(f"The app was built from commit {made or 'unknown'}, but {commit[:12]} is checked out here. Build it again")
    if other := differs(app):
        raise Refused(f"{len(other)} of the app's scripts aren't as they are in the source, such as {', '.join(other[:3])}. Build it again")
    files = sorted(f for f in app.rglob("*") if f.is_file() and wanted(f, app))
    if stubs := [f for f in files if f.stat().st_size < 200 and f.read_bytes().startswith(LFS)]:
        raise Refused(f"{len(stubs)} files are only placeholders of Git LFS, such as {stubs[0]}. Run git lfs pull and build it again")
    name = f"colosseum-{commit[:8]}-windows-x64"
    about = ABOUT.format(blender="5.2", kicad="5.2/scripts/modules/atlas/libraries/kicad/LICENSE.md", source=source.rstrip("/"), commit=commit, libs=git("rev-parse", "HEAD:lib/windows_x64"))
    to.mkdir(parents=True, exist_ok=True)
    out = to / f"{name}.zip"
    part = out.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(f, f"{name}/{f.relative_to(app).as_posix()}")
        for f in DEPS:
            z.write(ROOT / "atlas_deps" / f, f"{name}/atlas_deps/{f}")
        z.write(ROOT / "release" / "license" / "spdx" / "GPL-3.0-or-later.txt", f"{name}/COPYING.txt")
        z.writestr(f"{name}/README.txt", about.replace("\n", "\r\n"))
        z.writestr(f"{name}/setup_colosseum.bat", SETUP.replace("\n", "\r\n"))
    part.replace(out)
    with open(out, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    out.with_suffix(".zip.sha256").write_text(f"{digest}  {out.name}\n", encoding="ascii", newline="\n")
    if str(Path.home()).encode() in (app / "blender.exe").read_bytes():
        print(f"blender.exe says where it was built, so it holds the name of your Windows account: {Path.home()}. The one that GitHub builds doesn't.")
    print(f"{out}, {out.stat().st_size / 1e6:.0f} MB, sha256 {digest}\nBefore anyone gets it, commit {commit} has to be at {source}, and has to stay there as long as this is given out.")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Packs the built app into a .zip for other people.")
    p.add_argument("--source", required=True)
    p.add_argument("--app", type=Path, default=ROOT / "build" / "bin")
    p.add_argument("--to", type=Path, default=ROOT / "build" / "packages")
    a = p.parse_args()
    pack(a.app.resolve(), a.to.resolve(), a.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
