"""The programs and packages that Atlas's answers come from: which are on this computer, which version each is, and whether they work."""
from __future__ import annotations

import functools
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

PACKAGES = ("build123d", "numpy", "scipy", "manifold3d", "mcp", "pillow")
BLINK = "void setup() { pinMode(13, OUTPUT); }\nvoid loop() { digitalWrite(13, HIGH); }\n"


def sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


@functools.lru_cache(64)
def _file(path: str, stamp: int) -> str:
    return sha(Path(path).read_bytes())


def _of(path: Path) -> str:
    return _file(str(path), path.stat().st_mtime_ns)


def source() -> str:
    """One mark for all of Atlas's own code. It is the same on two computers only if they run the same Atlas."""
    here = Path(__file__).resolve().parent
    rows = [f"{f.relative_to(here).as_posix()} {sha(f.read_bytes().replace(b'\r\n', b'\n'))}" for f in sorted(here.rglob("*.py"))]
    return sha("\n".join(rows).encode())


def _native(file: str) -> Path | None:
    here = Path(__file__).resolve()
    return next((p for q in here.parents for p in (q / file, q / "build" / "lib" / file) if p.is_file()), None)


def _said(args: list[str]) -> str:
    try:
        return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


@functools.lru_cache(8)
def _ngspice(path: str, stamp: int) -> str:
    return next((w for w in _said([path, "--version"]).split() if w.startswith("ngspice-")), "").removeprefix("ngspice-")


@functools.lru_cache(8)
def _arduino(path: str, stamp: int) -> str:
    try:
        return json.loads(_said([path, "version", "--json"]))["VersionString"]
    except (ValueError, KeyError):
        return ""


def _package(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ""


def found() -> dict[str, dict]:
    """What there is on this computer, as {name: {version, sha256}}. A version is empty if the thing isn't there."""
    from .elec import esp, mcu, programs, spice, verilog
    from .mech import engine
    out = {"Atlas": {"version": source()[:12], "sha256": source()}, "Python": {"version": platform.python_version()}, "system": {"version": platform.platform()}}
    out |= {name: {"version": _package(name)} for name in PACKAGES}
    for name, path, version in (("ngspice", spice.ngspice(), _ngspice), ("arduino-cli", programs.compiler(), _arduino)):
        out[name] = {"version": version(str(path), path.stat().st_mtime_ns) or "unknown", "sha256": _of(path)} if path else {"version": ""}
    home = verilog.tool()
    for name, folder in (("Yosys", "yowasp_yosys"), ("nextpnr-ice40", "yowasp_nextpnr_ice40"), ("nextpnr-ecp5", "yowasp_nextpnr_ecp5")):
        out[name] = {"version": next((f.name.split("-")[1].removesuffix(".dist") for f in home.glob(f"{folder}-*.dist-info")), "unknown" if name == "Yosys" else "") if home else ""}
    for name, file in (("chip model", mcu.FILE), ("physics", engine.FILE)):
        path = _native(file)
        out[name] = {"version": _of(path)[:12], "sha256": _of(path)} if path else {"version": ""}
    here = [*data.glob("packages/*/hardware/*/*")] if (data := programs._data()) else []
    for kind in sorted({"avr", "esp32", *(f.parent.name for f in here)}):
        out[f"{kind} compiler"] = {"version": ", ".join(sorted(f.name for f in here if f.parent.name == kind))}
    rom = esp.rom_file()
    out["ESP32 start-up code"] = {"version": _of(rom)[:12], "sha256": _of(rom)} if rom else {"version": ""}
    return out


def needed(data: dict) -> set[str]:
    """What a design can't be checked or made without."""
    from .elec import fpga
    from .elec.circuit import Circuit
    from .elec.firmware import board_of
    from .elec.programs import chip_of, of
    out = {"build123d", "numpy"}
    if data["circuit"]["symbols"]:
        out.add("ngspice")
    for c in (d["chip"] for d in data["circuit"]["devices"].values() if "chip" in d):
        out |= {"Yosys", *([f"nextpnr-{fpga.part_of(c['fpga']['part'])['family']}"] if "fpga" in c else []), *(["LibreLane"] if "silicon" in c else [])}
    if data["pcb"].get("kicad"):
        out.add("KiCad")
    ckt = Circuit(data) if of(data) else None
    for ref in of(data):
        board = board_of(ckt.devices.get(ref)) or {}
        fqbn, chip = board.get("fqbn", ""), chip_of(board)
        if fqbn:
            out |= {"arduino-cli", f"{fqbn.split(':')[1]} compiler"}
        if chip == "ATmega328P":
            out.add("chip model")
        if chip == "ESP32":
            out.add("ESP32 start-up code")
    if data["assembly"]["joints"]:
        out.add("physics")
    return out


# ---- whether they work

def _solids():
    from build123d import Box, export_step, import_step
    with tempfile.TemporaryDirectory() as t:
        export_step(Box(10, 20, 30), str(Path(t, "a.step")))
        got = import_step(str(Path(t, "a.step"))).volume
    return abs(got - 6000) < .01, f"a 10 × 20 × 30 mm block came back from a STEP file with {got:.0f} mm³"


def _circuit():
    from .doc import EMPTY, Design
    from .elec import spice
    from .elec.circuit import Circuit
    d = Design.from_data(EMPTY)
    sym = lambda type, ref, **props: {"do": "add_symbol", "type": type, "ref": ref, "at": [0, 0], "props": props}
    for i, c in enumerate((sym("SUPPLY", "PS1", volts=5), sym("R", "R1", ohms=1000), sym("C", "C1", farads=1e-6), *({"do": "connect", "a": a, "b": b} for a, b in (("PS1.+", "R1.1"), ("R1.2", "C1.1"), ("C1.2", "PS1.-"))))):
        d._one(c, i)
    line = spice.over_time(Circuit(d.data), .001, ["C1"])["traces"][0]
    return abs(line["end"] - 3.1606) < .03, f"a capacitor charged to {line['end']:.3f} V after one time constant; 3.161 V is right"


def _chip():
    from .elec import verilog
    b = verilog.build("module inv(input wire a, output wire q); assign q = ~a; endmodule", "")
    return bool(b.gates), "an inverter became gates"


def _program():
    from .elec import programs
    with tempfile.TemporaryDirectory() as t:
        kept = Path(t, "kept")
        programs._compile(programs.compiler(), {"main.ino": BLINK}, ("pins.h", ""), "arduino:avr:uno", kept)
        size = (kept / "program.bin").stat().st_size if (kept / "program.bin").is_file() else 0
    return size > 100, f"a blinking light compiled to {size} bytes for an Arduino Uno"


def _model():
    from .elec import mcu
    mcu._library()
    return True, "it loads"


def _physics():
    from .mech import engine
    engine._library()
    return True, "it loads"


TRIES = {"build123d": _solids, "ngspice": _circuit, "Yosys": _chip, "avr compiler": _program, "chip model": _model, "physics": _physics}


def tried(only=()) -> list[dict]:
    """Use each tool once on something whose answer is known, or only those with these names. Rows of name, ok and said."""
    have, out = found(), []
    for name, use in TRIES.items():
        if only and name not in only:
            continue
        if not have[name]["version"] or name == "avr compiler" and not have["arduino-cli"]["version"]:
            out.append({"name": name, "ok": False, "said": "it isn't on this computer"})
            continue
        try:
            ok, said = use()
        except Exception as e:
            ok, said = False, f"{type(e).__name__}: {e}"
        out.append({"name": name, "ok": bool(ok), "said": f"version {have[name]['version']}, {said}"})
    free = shutil.disk_usage(tempfile.gettempdir()).free
    return [*out, {"name": "room", "ok": free > 2e9, "said": f"{free / 1e9:.0f} GB free on the disk where Colosseum works"}]


def shown(name: str) -> str:
    """A tool as people read it. Releases keep the app under its first name, so that old and new ones can be compared."""
    return "Colosseum" if name == "Atlas" else name


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if unknown := [x for x in sys.argv[1:] if x not in TRIES]:
        print(f"There is no {', '.join(unknown)} to try; there is {', '.join(TRIES)}.")
        return 1
    rows = tried(sys.argv[1:])
    for r in rows:
        print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['name']}: {r['said']}")
    return int(not all(r["ok"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
