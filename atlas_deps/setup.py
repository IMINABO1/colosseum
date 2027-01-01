"""Gets everything Colosseum needs beside itself, always in the same versions, and tries each tool once. setup_atlas.bat starts it with Blender's own Python.

    setup_atlas.bat              say what is missing, ask, and get it
    setup_atlas.bat --look       only say what is missing; ends with 1 if something is
    setup_atlas.bat --yes        don't ask

Without the app, any Python 3.13 will do, and what the app would bring is compiled here or downloaded:

    py -3.13 atlas_deps/setup.py --headless     only what checking and simulating a design needs
    py -3.13 atlas_deps/setup.py --tests        that, and everything else that the tests use

Whatever doesn't have the hash that is written down here is thrown away. A new version takes the place of the old one only once it is complete."""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPARE = 2e9             # bytes that have to stay free
AVR = "1.8.8"
SERVO = "1.3.0"
TAR = Path(os.environ.get("SystemRoot", "C:/Windows"), "System32/tar.exe")


class Failed(Exception):
    pass


def sha(f: Path) -> str:
    with open(f, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def call(args, **k) -> str:
    p = subprocess.run([str(a) for a in args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", **k)
    if p.returncode:
        raise Failed("\n".join(p.stdout.strip().splitlines()[-6:]) or f"{Path(args[0]).name} ended with {p.returncode}")
    return p.stdout


def cmake() -> str | None:
    return next((str(f) for at in ("atlas_deps/headless/cmake/data/bin", "build_tools_venv/Lib/site-packages/cmake/data/bin") if (f := HERE.parent / at / "cmake.exe").is_file()), None) or shutil.which("cmake")


def unpack(packed: Path, to: Path, parts: list[str]):
    """With the tar that Windows brings, which also opens .7z. The one of Windows 10 and Server 2022 can't read how ngspice is packed; CMake can."""
    p = subprocess.run([str(TAR), "-xf", str(packed), "-C", str(to), *parts], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if "LZMA codec is unsupported" in p.stdout:
        if (other := cmake()) is None:
            raise Failed("the tar of this Windows can't open it. Install CMake (https://cmake.org/download/) and try again")
        call([other, "-E", "tar", "xf", packed, "--", *parts], cwd=to)
        if gone := [x for x in parts if not (to / x).exists()]:
            raise Failed(f"{', '.join(gone)}: not found in it")
        return
    # It ends with 1 over any name in the archive that it can't read, also in a part nobody asked for: some of ngspice's examples have one.
    wrong = [line for line in p.stdout.splitlines() if "empty or unreadable filename" not in line and "Error exit delayed" not in line]
    if p.returncode and (wrong or p.returncode != 1):
        raise Failed("\n".join(wrong[-6:]) or f"tar ended with {p.returncode}")


def put(new: Path, to: Path):
    """The new folder in the place of the old one, which comes back if that doesn't work."""
    old = to.with_name(f".old-{to.name}")
    shutil.rmtree(old, ignore_errors=True)
    try:
        if to.exists():
            to.rename(old)
    except OSError:
        raise Failed(f"{to} is in use. Close Colosseum and try again") from None
    try:
        new.rename(to)
    except OSError as e:
        if old.exists():
            old.rename(to)
        raise Failed(f"{to} couldn't be made: {e}") from None
    shutil.rmtree(old, ignore_errors=True)


@dataclass
class Packages:
    """Python packages, each with its version and hash in a .lock file."""
    name: str
    folder: str
    down: float
    disk: float
    source: str = "pypi.org"
    pip: list = field(default_factory=list)
    base: Path = HERE

    def wanted(self) -> dict[str, str]:
        text = (self.base / f"{self.folder}.lock").read_text(encoding="utf-8")
        return {n.lower().replace("_", "-"): v for n, v in re.findall(r"^([\w.\-]+)==(\S+)", text, re.M)}

    def missing(self) -> str:
        have = {(d.metadata["Name"] or "").lower().replace("_", "-"): d.version for d in metadata.distributions(path=[str(self.base / self.folder)])}
        if not have:
            return "not here"
        wrong = [f"{n} {have.get(n, 'is missing')}{f' instead of {v}' if n in have else ''}" for n, v in self.wanted().items() if have.get(n) != v]
        return f"{', '.join(wrong[:3])}{f' and {len(wrong) - 3} more' if len(wrong) > 3 else ''}" if wrong else ""

    def get(self):
        with tempfile.TemporaryDirectory(dir=self.base, prefix=".new-", ignore_cleanup_errors=True) as t:
            new = Path(t, self.folder)
            call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-deps", "--only-binary", ":all:", "--require-hashes", "--target", new, "-r", self.base / f"{self.folder}.lock", *self.pip])
            put(new, self.base / self.folder)


@dataclass
class Archive:
    """One packed file from its maker, and its hash. proof: a file in it and that file's own hash, which shows later whether it is still the right one."""
    name: str
    folder: str
    down: float
    disk: float
    url: str
    packed: str
    proof: tuple[str, str]
    top: str = ""           # the folder in the archive that holds it all
    parts: tuple = ()       # what to take of that folder, if not everything
    base: Path = HERE

    @property
    def source(self) -> str:
        return self.url.split("/")[2]

    def missing(self) -> str:
        f = self.base / self.folder / self.proof[0]
        return "not here" if not f.is_file() else "" if sha(f) == self.proof[1] else "another version is here"

    def get(self):
        with tempfile.TemporaryDirectory(dir=self.base, prefix=".new-", ignore_cleanup_errors=True) as t:
            packed, new = Path(t, "packed"), Path(t, "open")
            new.mkdir()
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, headers={"User-Agent": "atlas-setup"}), timeout=60) as r, open(packed, "wb") as f:
                    shutil.copyfileobj(r, f)
            except OSError as e:
                raise Failed(f"it couldn't be downloaded from {self.source}: {e}") from None
            if sha(packed) != self.packed:
                raise Failed(f"what came from {self.source} isn't the file that was expected, so it was thrown away")
            unpack(packed, new, [f"{self.top}/{p}" for p in self.parts])
            new = new / self.top
            put(new, self.base / self.folder)


@dataclass
class ArduinoTools(Archive):
    """arduino-cli, unless the Arduino IDE is there, which has one of its own."""

    def missing(self) -> str:
        from atlas.elec import programs
        found = programs.compiler()
        return super().missing() if found is None or self.base in found.parents else ""


@dataclass
class ArduinoBoards:
    """The compiler for the Uno and the Nano, which the Arduino tools keep in their own folder, and the Servo library, which only the Arduino IDE brings."""
    name: str = "Arduino AVR Boards"
    down: float = 73e6
    disk: float = 350e6
    source: str = "arduino.cc"

    def missing(self) -> str:
        from atlas.elec import kits, programs
        if not kits.here(kits.KITS["arduino:avr"]):
            return "not here"
        spots = [programs._data(), Path.home() / "Documents" / "Arduino"]
        return "" if any((p / "libraries" / "Servo").is_dir() for p in spots) else "the Servo library is missing"

    def get(self):
        from atlas.elec import kits, programs
        cli = programs.compiler()
        if not kits.here(kits.KITS["arduino:avr"]):
            call([cli, "core", "update-index", "--no-color"])
            call([cli, "core", "install", f"arduino:avr@{AVR}", "--skip-post-install", "--no-color"])
            programs._data.cache_clear()
        if self.missing():
            # Into the folder where the IDE keeps the libraries that it brings.
            env = {**os.environ, "ARDUINO_DIRECTORIES_USER": str(programs._data())}
            call([cli, "lib", "update-index", "--no-color"], env=env)
            call([cli, "lib", "install", f"Servo@{SERVO}", "--no-color"], env=env)


@dataclass
class Engines:
    """The physics and the chip model, which the app brings with it. They need a C++ compiler and nothing else of Blender."""
    name: str = "Physics and chip model"
    down: float = 0
    disk: float = 30e6
    source: str = "nowhere: they are compiled here in about a minute"
    root: Path = HERE.parent

    def missing(self) -> str:
        made = [self.root / "build" / "lib" / f for f in ENGINES]
        if not all(f.is_file() for f in made):
            return "not here"
        from_ = [f for name in ("atlas_mcu", "atlas_physics") for f in (self.root / "intern" / name).iterdir()]
        return "older than their source" if max(f.stat().st_mtime for f in from_) > min(f.stat().st_mtime for f in made) else ""

    def get(self):
        tool = cmake()
        if tool is None:
            raise Failed("CMake is missing, which comes with the Python packages")
        at = self.root / "build" / "headless"
        try:
            call([tool, "-S", self.root / "build_files" / "colosseum_headless", "-B", at])
        except Failed as e:
            raise Failed(f"{e}\nIf there is no C++ compiler yet, install the Build Tools for Visual Studio with \"Desktop development with C++\": https://visualstudio.microsoft.com/downloads/") from None
        call([tool, "--build", at, "--config", "Release", "--parallel", str(os.cpu_count() or 4)])
        for f in ENGINES:       # one that came out the same isn't written again
            os.utime(self.root / "build" / "lib" / f)


ENGINES = ("atlas_mcu.dll", "atlas_physics.dll")
ALL = [Packages("Python packages", "site", 384e6, 854e6),
       Packages("Yosys and nextpnr, for chips", "yosys", 131e6, 765e6),
       Archive("ngspice, for circuits", "ngspice", 14e6, 28e6, "https://downloads.sourceforge.net/project/ngspice/ng-spice-rework/47/ngspice-47_64.7z",
               "59225971bd68cdd1199443649aa4615a9e6d684933f205ab49006a3942518f5a", ("bin/ngspice_con.exe", "22d5cae2bd32b2e39157a8d27bf457122f68285b72a9ebefdf41551b628233ab"), "Spice64", ("bin", "lib", "share", "docs")),
       Archive("Start-up code of the ESP32", "esp-rom-elfs", 5e6, 8e6, "https://github.com/espressif/esp-rom-elfs/releases/download/20260528/esp-rom-elfs-20260528.tar.gz",
               "caa463d3cbef2430a5a35847c1d9f2f152403b17a802050927ff60c8da54fe46", ("esp32_rev300_rom.elf", "920b70635440517866aab2230964a570d2cf2b676658d93c52fbac108c1cca31")),
       ArduinoTools("Arduino tools", "arduino-cli", 20e6, 50e6, "https://github.com/arduino/arduino-cli/releases/download/v1.6.0/arduino-cli_1.6.0_Windows_64bit.zip",
                    "2769b9b282ce597db9679d8ec14d726d57004ca4205ef4d7a795bf36b6cdc9d8", ("arduino-cli.exe", "dcdb8823469d2590fbc9690d704efeebb458077ee249dbaae10556140be1f4c2")),
       ArduinoBoards()]


HEADLESS = [Packages("Python packages", "headless", 264e6, 630e6), Engines(), *(x for x in ALL if x.name.startswith(("ngspice", "Arduino")))]
TESTS = [*HEADLESS, *(x for x in ALL if x not in HEADLESS)]
TRIED = ("build123d", "ngspice", "avr compiler", "chip model", "physics")


def built(root: Path) -> list[str]:
    """What Colosseum itself still lacks. This script can't make that. A downloaded app has it all."""
    if (root / "blender.exe").is_file():
        return []
    return [f"{name} ({f})" for name, f in (("the app", "build/bin/blender.exe"), ("the chip model", "build/lib/atlas_mcu.dll"), ("the physics", "build/lib/atlas_physics.dll")) if not (root / f).is_file()]


def run(todo: list, yes: bool, look: bool, ask=input) -> int:
    """Get what is missing. 0 if everything is here in the end."""
    left = [(x, why) for x in todo if (why := x.missing())]
    for x in todo:
        why = next((w for y, w in left if y is x), "")
        print(f"{'get ' if why else 'ok  '} {x.name}" + (f": {why}. {size(x.down)} from {x.source}, {size(x.disk)} on the disk" if why else ""), flush=True)
    if not left or look:
        return int(bool(left))
    need, free = sum(x.disk for x, _ in left), shutil.disk_usage(HERE).free
    if free < need + SPARE:
        print(f"This needs about {size(need)}, and {size(SPARE)} has to stay free, but only {size(free)} is free. Make room first.")
        return 1
    if not yes and ask(f"Download {size(sum(x.down for x, _ in left))} and use {size(need)} of the {size(free)} that are free? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing was changed.")
        return 1
    bad = 0
    for x, _ in left:
        print(f"     {x.name}…", flush=True)
        try:
            x.get()
            if why := x.missing():
                raise Failed(f"it was put there, but {why}")
        except Failed as e:
            bad = 1
            print(f"FAIL {x.name}: {e}", flush=True)
    return bad


def main() -> int:
    p = argparse.ArgumentParser(description="Gets what Colosseum needs beside itself, in fixed versions.")
    p.add_argument("--look", action="store_true", help="only say what is missing")
    p.add_argument("--yes", action="store_true", help="don't ask")
    without = p.add_mutually_exclusive_group()
    without.add_argument("--headless", action="store_true", help="only what checking and simulating a design without the app needs")
    without.add_argument("--tests", action="store_true", help="everything that the tests need without the app")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.platform != "win32" or sys.version_info[:2] != (3, 13):
        print("This is for Windows and Python 3.13, which also comes with Blender 5.2. Start it with setup_atlas.bat, or without the app with py -3.13.")
        return 1
    root = HERE.parent
    modules = next((m for m in (root / "5.2" / "scripts" / "modules", root / "scripts" / "modules") if (m / "atlas").is_dir()))
    sys.path.insert(0, str(modules))
    alone = a.headless or a.tests
    if lacks := [] if alone else built(root):
        print(f"FAIL Colosseum isn't built here yet: {', '.join(lacks)}. See Setting up in ATLAS.md.")
    bad = run(HEADLESS if a.headless else TESTS if a.tests else ALL, a.yes, a.look)
    if bad or lacks:
        return 1
    env = {**os.environ, "PYTHONPATH": str(modules), "PYTHONIOENCODING": "utf-8"}
    print("Trying each tool once:", flush=True)
    return subprocess.run([sys.executable, "-m", "atlas.toolchain", *(TRIED if a.headless else ())], env=env, stdin=subprocess.DEVNULL).returncode


if __name__ == "__main__":
    sys.exit(main())
