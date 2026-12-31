"""The programs of the boards and microcontrollers in the design: kept in it, and compiled for the board they are for. A simulation runs those of the smaller chips on a copy of the chip, and the Python of a Raspberry Pi or Jetson on this computer itself, once the person has allowed that."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..doc import CommandError, Design, command, get, real
from .circuit import Circuit
from .firmware import board_of, pins_file

MOST = 400_000          # characters in one file
RUNS = {"arduino:avr:uno": "ATmega328P", "arduino:avr:nano": "ATmega328P", "esp32:esp32:esp32": "ESP32"}        # what can be run in a simulation, by what it is compiled for
FQBN = re.compile(r"[\w.-]+:[\w.-]+:[\w.-]+(?::[\w.-]+=[\w.-]+(?:,[\w.-]+=[\w.-]+)*)?")      # what the Arduino tools call a board
CHIPS = {"ATmega328P": "arduino:avr:", "ESP32": "esp32:esp32:"}        # the chips there are models of, and how what is compiled for them begins
PYTHON = ("Raspberry Pi", "Jetson Orin Nano")      # and which computers, by their model
ABLE = "an Arduino Uno or Nano, a bare ATmega328P, an ESP32-DevKitC, another board with one of those chips, a Raspberry Pi 5 or a Jetson Orin Nano"
WAIT = 1800             # s; the first program for an ESP32 also compiles all that comes with the board, once


def _pins_name(board: dict) -> str:
    return "pins.py" if board["language"] == "python" else "pins.h"


def of(data: dict) -> dict[str, dict]:
    """The files of each part that has a program: {ref: {file: text}}."""
    return {ref: c["files"] for ref, c in data.get("code", {}).items()}


# ---- changing them

def _ends(board: dict) -> tuple[str, ...]:
    return (".py",) if board["language"] == "python" else (".ino", ".h", ".hpp", ".cpp", ".c")


def _checked(d: Design, ref: str, file: str, text: str, ckt: Circuit) -> str:
    board = board_of(ckt.devices[ref])
    if not re.fullmatch(r"[A-Za-z_]\w{0,60}\.\w{1,3}", file) or not file.endswith(_ends(board)):
        raise CommandError(f"{file!r} can't be the name of a file of {ref}; use letters and digits, ending in {', '.join(_ends(board))}")
    if file == _pins_name(board):
        raise CommandError(f"Colosseum writes {file} itself, from the schematic. Include it, and use the names in it")
    if not isinstance(text, str) or len(text) > MOST:
        raise CommandError(f"{file} must be text of up to {MOST:,} characters")
    return text.replace("\r\n", "\n")


def _board(d: Design, ref: str) -> Circuit:
    get(d.data["circuit"]["symbols"], ref, "symbol")
    ckt = Circuit(d.data)
    if ckt.devices[ref] is None or board_of(ckt.devices[ref]) is None:
        raise CommandError(f"{ref} doesn't run a program; that takes a board such as ARDUINO_UNO, ARDUINO_NANO or ESP32_DEVKITC, or an ATMEGA328P")
    return ckt


@command
def set_code(d: Design, ref: str, files: dict):
    """Write the program of a board or microcontroller, such as {"main.ino": "..."}. It stays with the design and its history. The files given are added or replaced; the others stay.
    An Arduino or ESP32 takes .ino, .h, .cpp and .c, a Raspberry Pi or Jetson .py. #include "pins.h" gives a name to every wired pin, from the schematic; atlas_code shows it.
    atlas_check compiles it, and atlas_simulate and atlas_motion run it with the circuit when the board is an Arduino Uno or Nano, a bare ATmega328P, an ESP32-DevKitC, another board with one of those chips, a Raspberry Pi 5 or a Jetson Orin Nano.
    A Raspberry Pi or Jetson starts with main.py. In a simulation it reaches its pins with gpiozero, lgpio, RPi.GPIO, Jetson.GPIO, smbus2, spidev or pyserial and its cameras (set_camera) with picamera2 or cv2.VideoCapture, as on the real board, and time.sleep and time.time go by simulated time. It runs on the person's own computer, so Colosseum asks them first, and again after each change: get it right before you simulate."""
    ckt = _board(d, ref)
    if not isinstance(files, dict) or not files:
        raise CommandError('files looks like {"main.ino": "void setup() {}\\nvoid loop() {}\\n"}')
    new = {str(name): _checked(d, ref, str(name), text, ckt) for name, text in files.items()}
    d.data.setdefault("code", {}).setdefault(ref, {"files": {}})["files"].update(new)
    return f"{ref} has {', '.join(d.data['code'][ref]['files'])}"


@command
def edit_code(d: Design, ref: str, file: str, old: str, new: str):
    """Replace a piece of a program's file. old must be in it exactly once."""
    files = get(d.data.get("code", {}), ref, "program for")["files"]
    text = get(files, file, "file")
    if (n := text.count(old)) != 1 or not old:
        raise CommandError(f"old is in {file} {n} times; give a piece that is in it once" if n else f"old isn't in {file}; read it again with atlas_code")
    files[file] = _checked(d, ref, file, text.replace(old, new), _board(d, ref))


@command
def set_code_time(d: Design, ref: str, function: str, seconds: float):
    """Say how long a function in the Python program of a Raspberry Pi or Jetson takes on the real board, such as one that asks an AI model what to do. Simulations then let that much time pass in each call; everything else that the program works out takes none. 0 takes it off again.
    function is its name, or Class.name. Measure it on the board if you can, and say so if it is a guess."""
    board = board_of(_board(d, ref).devices[ref])
    kept = get(d.data.get("code", {}), ref, "program for")
    if board["language"] != "python":
        raise CommandError(f"{ref} runs its program on a copy of its own chip, which already takes its real time")
    seconds = real(seconds, "seconds", least=0, most=3600)
    if seconds and function not in (there := _functions(kept["files"])):
        raise CommandError(f"there is no function {function!r} in the program of {ref}; there is {', '.join(there) or 'none'}")
    takes = {**kept.get("takes", {}), function: seconds}
    kept["takes"] = {k: v for k, v in takes.items() if v}
    if not kept["takes"]:
        del kept["takes"]


def _functions(files: dict) -> list[str]:
    out = []

    def walk(node, inside):
        for x in ast.iter_child_nodes(node):
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(inside + x.name)
            walk(x, f"{inside}{x.name}." if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else inside)
    for text in files.values():
        try:
            walk(ast.parse(text), "")
        except (SyntaxError, ValueError):
            continue
    return list(dict.fromkeys(out))


@command
def delete_code(d: Design, ref: str, file: str = ""):
    """Remove the program of a board, or only one file of it."""
    table = d.data.get("code", {})
    files = get(table, ref, "program for")["files"]
    if file:
        get(files, file, "file")
        del files[file]
    if not file or not files:
        del table[ref]
    if not table:
        del d.data["code"]


def renamed(data: dict, ref: str, to: str):
    from .. import code_tests, drives
    code_tests.renamed(data, ref, to)
    drives.renamed(data, ref, to)
    if ref in data.get("code", {}):
        data["code"][to] = data["code"].pop(ref)


def deleted(data: dict, ref: str):
    if data.get("code", {}).pop(ref, None) is not None and not data["code"]:
        del data["code"]


# ---- compiling

class CantCompile(CommandError):
    """The compiler, or what it needs for this board, isn't on this computer."""


@dataclass
class Mistake:
    file: str
    line: int
    text: str


@dataclass
class Build:
    ref: str
    fqbn: str
    program: bytes = b""
    mistakes: list[Mistake] = field(default_factory=list)
    flash: tuple[int, int] = (0, 0)     # bytes used and there
    memory: tuple[int, int] = (0, 0)
    elf: bytes = b""
    main: str = "main.ino"
    files: dict[str, str] = field(default_factory=dict)     # for Python, from here on
    pins: str = ""
    takes: dict[str, float] = field(default_factory=dict)   # how long its functions take, as the person said
    python: str = ""                                        # what runs it here
    asks_for: list[str] = field(default_factory=list)       # settings of the computer that it looks up, and those it may have
    passed: list[str] = field(default_factory=list)
    made: Path | None = None        # the files that the Arduino tools put on a board, if they do that for it

    @property
    def ok(self) -> bool:
        return bool(self.program or self.files) and not self.mistakes

    def floor(self) -> int:
        """Where the memory begins that no variable of the program uses."""
        known = _symbols(self.elf)
        return max(known.get(k, 0) for k in ("__heap_start", "_end", "__bss_end")) - 0x800000 if known else 0x100

    def spot(self, *at: int) -> str:
        """The place in the program that an address belongs to, as file:line, if the tools can tell. Of several, the first that is in one of the program's own files."""
        where = "esp32/tools/esp-x32/*/bin/xtensa-esp32-elf-addr2line*" if self.fqbn.startswith("esp32:") else "arduino/tools/avr-gcc/*/bin/avr-addr2line*"
        tool = next(iter(sorted((_data() / "packages").glob(where))), None) if _data() else None
        if tool is None or not self.elf:
            return ""
        with tempfile.TemporaryDirectory(prefix="atlas_code_") as t:
            Path(t, "p.elf").write_bytes(self.elf)
            said = [ln.split(" ")[0].replace("\\", "/") for ln in _call([str(tool), "-e", "p.elf", *map(hex, at)], cwd=t).stdout.splitlines()]
        own = [ln for ln in said if "/program/" in ln] or said[:1]
        file, _, line = (own or [""])[0].rpartition("/")[2].partition(":")
        return f"{self.main if file == 'program.ino' else file}:{line}" if line.isdigit() and line != "0" else ""


def _symbols(elf: bytes) -> dict[str, int]:
    if elf[:5] != b"\x7fELF\x01":
        return {}
    at, size, count = struct.unpack_from("<I", elf, 32)[0], *struct.unpack_from("<HH", elf, 46)
    heads = [struct.unpack_from("<10I", elf, at + i * size) for i in range(count)]
    out = {}
    for h in heads:
        if h[1] == 2:
            names = heads[h[6]][4]
            for k in range(h[4], h[4] + h[5], h[9]):
                name, value = struct.unpack_from("<II", elf, k)
                if name:
                    out[elf[names + name:elf.index(b"\0", names + name)].decode("latin-1")] = value
    return out


def from_hex(text: str) -> bytes:
    """The program in an Intel HEX file."""
    out, base = bytearray(), 0
    for ln in text.split():
        row = bytes.fromhex(ln[1:])
        if sum(row) & 255:
            raise CommandError("the compiled program is damaged; compile it again")
        n, at, kind = row[0], row[1] << 8 | row[2], row[3]
        if kind == 0:
            at += base
            out.extend(b"\xff" * (at + n - len(out)))
            out[at:at + n] = row[4:4 + n]
        elif kind in (2, 4):
            base = int.from_bytes(row[4:6], "big") << (4 if kind == 2 else 16)
    return bytes(out)


def chip_of(board: dict | None) -> str:
    """The chip of a board that there is a model of, or nothing."""
    return RUNS.get((board or {}).get("fqbn"), "") or (board or {}).get("chip", "")


def compiler() -> Path | None:
    """arduino-cli, which also comes with the Arduino IDE."""
    inside = "Arduino IDE/resources/app/lib/backend/resources/arduino-cli.exe"
    spots = [os.environ.get("ATLAS_ARDUINO_CLI"), shutil.which("arduino-cli"), *(Path(p) / inside for p in (Path(os.environ.get("LOCALAPPDATA", "")) / "Programs", os.environ.get("ProgramFiles", "")) if str(p)),
             "/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli", *(p / "atlas_deps" / "arduino-cli" / "arduino-cli.exe" for p in Path(__file__).resolve().parents)]
    return next((Path(p) for p in spots if p and Path(p).is_file()), None)


@lru_cache(1)
def _data() -> Path | None:
    spots = [os.environ.get("ARDUINO_DIRECTORIES_DATA"), Path(os.environ.get("LOCALAPPDATA", "")) / "Arduino15", Path.home() / ".arduino15", Path.home() / "Library/Arduino15"]
    return next((Path(p) for p in spots if p and Path(p).is_dir()), None)


def _call(args, cwd=None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=WAIT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise CommandError(f"compiling took more than {WAIT // 60} minutes") from None


def pins_of(ckt: Circuit, ref: str) -> str:
    """The pins file that a program is compiled with."""
    return ckt.data["code"][ref].get("pins") or pins_file(ckt, ref)


def build(ckt: Circuit, ref: str) -> Build:
    """Compile the program of a part. The same program is only compiled once on a computer."""
    files = get(of(ckt.data), ref, "program for")
    board = board_of(ckt.devices[ref])
    pins = _pins_name(board), pins_of(ckt, ref)
    if board["language"] == "python":
        from . import pi
        mistakes = [m for name, text in files.items() for m in _python(name, text)]
        if (main := pi.main_of(files)) is None:
            mistakes.append(Mistake("main.py", 0, "this file isn't there, and it is where the program starts"))
        return Build(ref, "", mistakes=mistakes, main=main or "main.py", files=dict(files), pins=pins[1], takes=ckt.data["code"][ref].get("takes", {}))
    exe = compiler()
    if exe is None:
        raise CantCompile("programs are compiled with arduino-cli, which isn't on this computer. Install the Arduino IDE from arduino.cc, open it once, and check again")
    key = hashlib.sha1(json.dumps([2, sorted(files.items()), pins, board["fqbn"], str(exe), exe.stat().st_mtime_ns, _installed()]).encode()).hexdigest()
    kept = Path(tempfile.gettempdir()) / "atlas_code" / key
    if not (kept / "done.json").is_file():
        _compile(exe, files, pins, board["fqbn"], kept)
    facts = json.loads((kept / "done.json").read_text(encoding="utf-8"))
    out = Build(ref, board["fqbn"], b"", [Mistake(*m) for m in facts["mistakes"]], tuple(facts["flash"]), tuple(facts["memory"]), main=main_of(files) or "main.ino")
    if not out.mistakes:
        out.program, out.elf, out.made = (kept / "program.bin").read_bytes(), (kept / "program.elf").read_bytes(), kept / "made"
    return out


def _installed() -> list[str]:
    """The boards and libraries on this computer, whose versions change what comes out."""
    if _data() is None:
        return []
    folders = [*_data().glob("packages/*/hardware/*/*"), *_data().glob("libraries/*"), *(Path.home() / "Documents/Arduino/libraries").glob("*")]
    return sorted(f"{p}:{p.stat().st_mtime_ns}" for p in folders)


def _python(name: str, text: str) -> list[Mistake]:
    try:
        ast.parse(text, name)
        return []
    except (SyntaxError, ValueError) as e:
        return [Mistake(name, getattr(e, "lineno", None) or 1, getattr(e, "msg", str(e)))]


def main_of(files: dict) -> str | None:
    """The sketch that the others belong to."""
    return "main.ino" if "main.ino" in files else next((f for f in files if f.endswith(".ino")), None)


def _compile(exe: Path, files: dict, pins: tuple[str, str], fqbn: str, kept: Path):
    if (main := main_of(files)) is None:
        raise CommandError("there is no .ino file, which is where the program starts")
    with _workshop(fqbn) as t:
        sketch, out, made = Path(t, "program"), Path(t, "out"), Path(t, "made")
        for old in (sketch, made):
            if old.exists():
                shutil.rmtree(old)
        sketch.mkdir()
        for name, text in {**files, pins[0]: pins[1]}.items():
            (sketch / ("program.ino" if name == main else name)).write_text(text, encoding="utf-8", newline="\n")
        own = _data() / "libraries" if _data() else None
        for _ in range(3):
            r = _call([str(exe), "compile", "--fqbn", fqbn, "--json", "--no-color", *(["--libraries", str(own)] if own and own.is_dir() else []), "--build-path", str(out), "--output-dir", str(made), str(sketch)])
            try:
                said = json.loads(r.stdout)
            except ValueError:
                raise CommandError(f"arduino-cli couldn't compile it. It said: {(r.stderr or r.stdout).strip()[:300]}") from None
            result = said.get("builder_result") or {}
            # Two compilers at once can trip over the pieces they share. Then it fails without a word about the program, and that must not be kept as its fault.
            if r.returncode == 0 or result.get("diagnostics") or said.get("compiler_err"):
                break
        mistakes = [] if r.returncode == 0 else _mistakes(said, result, main, sketch)
        sizes = {s["name"]: (s["size"], s["max_size"]) for s in result.get("executable_sections_size") or []}
        kept.mkdir(parents=True, exist_ok=True)
        if not mistakes:
            _put(kept / "program.bin", _image(out))
            _put(kept / "program.elf", (out / "program.ino.elf").read_bytes())
            (kept / "made").mkdir(exist_ok=True)
            for f in made.iterdir():
                if f.is_file() and f.suffix not in (".elf", ".map"):
                    _put(kept / "made" / f.name, f.read_bytes())
        _put(kept / "done.json", json.dumps({"mistakes": [[m.file, m.line, m.text] for m in mistakes], "flash": sizes.get("text", (0, 0)), "memory": sizes.get("data", (0, 0))}).encode())


@contextmanager
def _workshop(fqbn: str):
    """A folder to compile in. For an ESP32 it is used again, because what the compiler makes of the board's own code stays there, and that is most of the work."""
    if fqbn.startswith("esp32:"):
        for k in range(4):
            folder = Path(tempfile.gettempdir()) / "atlas_code" / f"{fqbn.replace(':', '_')}_{k}"
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "in_use", "a+b") as f:
                if _taken(f):
                    continue
                yield str(folder)
                return
    with tempfile.TemporaryDirectory(prefix="atlas_code_", ignore_cleanup_errors=True) as t:
        yield t


def _taken(f) -> bool:
    """Whether another program has this file. If not, it is ours until it is closed."""
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True


def _image(out: Path) -> bytes:
    """What goes into the chip. An ESP32's has its start-up program and its table of contents in front."""
    if (whole := out / "program.ino.merged.bin").is_file():
        return whole.read_bytes().rstrip(b"\xff")
    if (hex_ := out / "program.ino.hex").is_file():
        return from_hex(hex_.read_text())
    return next((f.read_bytes() for end in ("bin", "uf2", "elf") if (f := out / f"program.ino.{end}").is_file()), b"")


def _put(path: Path, body: bytes):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(body)
    for _ in range(100):
        try:
            return os.replace(tmp, path)
        except PermissionError:     # Windows refuses while another program that compiled the same reads it
            time.sleep(.02)
    raise CommandError(f"{path.name} is locked by another program")


def _mistakes(said: dict, result: dict, main: str, sketch: Path) -> list[Mistake]:
    why, errors = str(said.get("error") or ""), said.get("compiler_err") or ""
    if re.search(r"platform not installed|not found: platform|unknown package|platform .* (is )?not (found|installed)", why, re.I):
        from . import kits
        raise CantCompile(f"this computer has no compiler for this kind of board yet. {kits.HOW}")
    own = lambda f: main if Path(f).name == "program.ino" else Path(f).name
    out = [Mistake(own(d["file"]), int(d.get("line") or 1), d["message"].strip().splitlines()[0]) for d in result.get("diagnostics") or [] if d.get("severity") in ("ERROR", "FATAL")]
    if not out:
        out = [Mistake(own(m[1]), int(m[2]), m[3]) for m in re.finditer(r"^(.+?):(\d+):(?:\d+:)? (?:fatal )?error: (.+)$", errors, re.M)]
    if not out:
        lost = re.findall(r"undefined reference to `(.+?)'", errors)
        text = f"{', '.join(dict.fromkeys(lost))} is used but never written" if lost else (errors.strip().splitlines() or [why or "it didn't compile"])[-1]
        out = [Mistake(main, 0, text)]
    return list({(m.file, m.line, m.text): m for m in out}.values())


def in_words(b: Build) -> str:
    if b.mistakes:
        return "; ".join(f"{m.file}{f' line {m.line}' if m.line else ''}: {m.text}" for m in b.mistakes[:6])
    if not b.fqbn:
        return "reads as Python; what it does shows when it is simulated"
    return f"compiles, and takes {b.flash[0]:,} of {b.flash[1]:,} bytes for the program and {b.memory[0]:,} of {b.memory[1]:,} for variables"


# ---- running

def told(result: dict, most: int = 14) -> list[str]:
    """The last lines that each program printed, for whoever ran it."""
    out = []
    for ref, lines in (result.get("told") or {}).items():
        out.append(f"{ref} printed {len(lines)} line{'s' * (len(lines) != 1)}" + (f", the last {most}:" if len(lines) > most else ":"))
        out += [f"  {t:.4f} s  {text[:160]}" for t, text in lines[-most:]]
    return out


def runnable(ckt: Circuit) -> dict[str, dict]:
    """The boards whose program a simulation can run."""
    from . import support
    return {ref: files for ref, files in of(ckt.data).items() if ref in ckt.devices and support.runs(board_of(ckt.devices[ref]))}


def unrunnable(ckt: Circuit) -> list[str]:
    can = runnable(ckt)
    return [ref for ref in of(ckt.data) if (ref not in can or ref in ckt.left_out) and ckt.devices.get(ref)]


def loaded(ckt: Circuit, without=False) -> dict[str, Build]:
    """The programs a simulation runs, ready to go. Refuses if one doesn't compile, or may not run on this computer.
    without: the person can also choose to go on without such a program."""
    out = {}
    for ref in runnable(ckt):
        out[ref] = b = build(ckt, ref)
        if b.mistakes:
            raise CommandError(f"the program of {ref} doesn't {'compile' if b.fqbn else 'run'}. {in_words(b)}")
        if b.files and not _permitted(ckt, ref, b, without):
            ckt.left_out.add(ref)
            del out[ref]
    return out


def _permitted(ckt: Circuit, ref: str, b: Build, without: bool) -> bool:
    from .. import consent
    from . import pi
    b.python = pi.python_for(ref, b.files)
    if (passed := consent.allowed(b.files)) is None:
        said = consent.ask(ref, ckt.devices[ref].title, ckt.data.get("name", "this design"), b.files, without)
        if said == consent.WITHOUT:
            return False
        passed = consent.allowed(b.files) or []
    b.asks_for, b.passed = [k for k in consent.settings(b.files) if k in os.environ], passed
    return True
