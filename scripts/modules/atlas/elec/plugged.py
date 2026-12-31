"""Real boards: which are there, the line to one, and putting a program on it with the Arduino tools' own uploader. Those on USB are here, those on the network in remote.py."""
from __future__ import annotations

import ctypes as C
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

from ..doc import CommandError
from . import kits, packages, programs


@dataclass(frozen=True)
class Way:
    """How a program gets onto a kind of board: straight with its uploader, or with the Arduino tools, which know that for every board."""
    name: str               # with its article
    tool: str               # avrdude, esptool or arduino-cli, or ssh for a computer
    chip: str
    speeds: tuple[int, ...]     # baud its loader may speak at, the likeliest first
    esp: bool = False       # whether RTS restarts it, as on Espressif's boards
    native: bool = False    # whether the chip is the USB device itself, so that nothing restarts it from here


LOADS = {"arduino:avr:uno": Way("an Arduino Uno", "avrdude", "atmega328p", (115200,)), "arduino:avr:nano": Way("an Arduino Nano", "avrdude", "atmega328p", (115200, 57600)),
         "esp32:esp32:esp32": Way("an ESP32-DevKitC", "esptool", "esp32", (460800, 115200), esp=True)}      # those that Atlas knows without looking at their package, by what a program is compiled for
SPEEDS = (300, 1200, 2400, 4800, 9600, 19200, 38400, 57600, 74880, 115200, 230400, 250000, 500000, 1000000, 2000000)
MAKERS = {"2341": "Arduino", "2A03": "Arduino", "1A86": "a CH340 USB chip, as many copies of the Uno have", "0403": "an FTDI USB chip", "10C4": "a CP210x USB chip", "303A": "an Espressif USB chip", "2E8A": "a Raspberry Pi USB chip"}
LATE = .02              # s that a byte can take from the board's pin to this computer: USB serial chips hold them back for up to 16 ms
LEAVES = .081           # s from the bootloader's goodbye to the first instruction: its 16 ms watchdog, and the chip's 65 ms start
PROMPT = .06            # s in which the bootloader's answer to its goodbye is here, unless this computer is busy
ALONE = 1.4             # s from a reset to the first instruction when nobody talks to the bootloader
OLD = 57600             # baud of the bootloader of older Nanos and many copies. It can't be told to go
OLD_ALONE = 1.45        # s from a reset to the first instruction with that one, as it takes on the model of the chip
ESP_OFF = .1            # s that an ESP32's start can be off: its own start-up code runs first, and how long that takes on a real one hasn't been measured


class Gone(CommandError):
    """The board isn't there any more."""


@dataclass(frozen=True)
class Plug:
    port: str
    fqbn: str = ""          # the kind of board, if its USB chip says so
    title: str = ""
    vid: str = ""
    serial: str = ""
    also: tuple = ()        # the other kinds of board with the same USB numbers

    @property
    def key(self) -> str:
        """The same for one board on any port, as far as that can be known."""
        return f"{self.vid}:{self.serial}" if self.serial else self.port

    @property
    def far(self) -> bool:
        """Whether it is a computer on the network."""
        return self.port.startswith("ssh:")

    @property
    def called(self) -> str:
        return f"{self.title or 'the board'} {'at' if self.far else 'on'} {self.port.removeprefix('ssh:')}"

    def words(self) -> str:
        if self.far:
            return self.called[:1].upper() + self.called[1:]
        if self.title:
            return f"{self.title} on {self.port}"
        via = MAKERS.get(self.vid)
        return f"A board on {self.port}" + (f" with {via}" if via and via != "Arduino" else " from Arduino" if via else "") + ". Which board it is can't be told from here"


# ---- which are there

def _stand_in() -> list[Plug]:
    """Tests put the address of what behaves like a board in a file, a line for each."""
    f = os.environ.get("ATLAS_STAND_IN")
    try:
        rows = [x.split(" ", 1) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()] if f else []
    except OSError:
        return []
    kind = lambda title: m[0] if (m := programs.FQBN.search(title)) else next((fqbn for fqbn, way in LOADS.items() if way.name in title), "arduino:avr:uno")
    return [Plug(port, kind("".join(title)), title[0] if title else "Stand-in for an Arduino Uno", "0000", f"stand-in {i}" if i else "stand-in") for i, (port, *title) in enumerate(rows)]


def ports() -> list[str]:
    """The serial ports there are now, and the boards that were connected over the network. Quick, to notice a change."""
    from . import remote
    return [*_ports(), *(r["port"] for r in remote.boards())]


def _ports() -> list[str]:
    if sys.platform != "win32":
        return [*sorted(str(p) for pat in ("ttyACM*", "ttyUSB*", "cu.usb*") for p in Path("/dev").glob(pat)), *(p.port for p in _stand_in())]
    import winreg
    out = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as k:
            out = [winreg.EnumValue(k, i)[1] for i in range(winreg.QueryInfoKey(k)[1])]
    except OSError:
        pass        # the key is only there while a port is
    return [*sorted(out), *(p.port for p in _stand_in())]


def _said(args, wait=30, **env) -> str:
    try:
        return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=wait, env={**os.environ, **env}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def read_list(said: str) -> list[Plug]:
    """The boards on USB in what arduino-cli lists."""
    try:
        rows = json.loads(said).get("detected_ports") or []
    except (ValueError, AttributeError):
        raise CommandError("the Arduino tools didn't say which boards are plugged in. Try again") from None
    out = []
    for r in rows:
        port, facts, known = r.get("port") or {}, (r.get("port") or {}).get("properties") or {}, r.get("matching_boards") or [{}]
        if port.get("protocol") == "serial" and facts.get("vid"):
            fqbn = known[0].get("fqbn", "")
            sure = not fqbn.endswith("_family")      # only that it is one of Espressif's chips
            out.append(Plug(port["address"], fqbn if sure else "", known[0].get("name", "") if sure else "", facts["vid"].upper().removeprefix("0X"), facts.get("serialNumber", ""), tuple(k.get("fqbn", "") for k in known[1:]) if sure else ()))
    return out


def found() -> list[Plug]:
    """The boards that are plugged in by USB, and those on the network that were connected before."""
    from . import remote
    far = remote.found()
    try:
        return [*_on_usb(), *far]
    except programs.CantCompile:
        if far:
            return far
        raise


def _on_usb() -> list[Plug]:
    if (exe := programs.compiler()) is None:
        raise programs.CantCompile("boards are found and programmed with the Arduino tools, which aren't on this computer. Install the Arduino IDE from arduino.cc and open it once")
    mine = _stand_in()
    if not [p for p in _ports() if p not in {m.port for m in mine}]:
        return mine
    # Without the setting it asks Arduino's website about a board it doesn't know.
    return [*read_list(_said([str(exe), "board", "list", "--json"], ARDUINO_NETWORK_CLOUD_API_SKIP_BOARD_DETECTION_CALLS="true")), *mine]


def helpless() -> list[str]:
    """USB chips of boards that are plugged in, but that Windows has no working driver for."""
    if sys.platform != "win32":
        return []
    said = _said(["powershell", "-NoProfile", "-NonInteractive", "-Command", "Get-CimInstance Win32_PnPEntity -Filter 'ConfigManagerErrorCode<>0' | ForEach-Object { $_.DeviceID }"])
    ids = [m[1].upper() for m in re.finditer(r"VID_([0-9A-F]{4})", said, re.I)]
    return list(dict.fromkeys(MAKERS[v] for v in ids if v in MAKERS))


def none_there() -> str:
    lame = helpless()
    if lame:
        return f"Something with {lame[0].replace('Arduino', 'an Arduino USB chip')} is plugged in, but Windows has no working driver for it, so it can't be used yet"
    return "No board is plugged in by USB. If one is, its cable may only carry power: try another cable"


FAR = "No Raspberry Pi or Jetson is connected over the network, or the ones that were can't be reached now. Check that the board is on and in the same network. A new one is connected with the button in the Real board panel"


def suits(board: dict | None, plug: Plug) -> bool:
    """Whether a board is reached in the way that the programs of the design's board get there."""
    return board is None or plug.far == (board["language"] == "python")


def at(port: str = "", board: dict | None = None) -> Plug:
    """The board on a port, or the only one there is. board: the one in the design that it is for."""
    from . import remote
    have = remote.found() if port.startswith("ssh:") else [p for p in found() if port or suits(board, p)]
    if not have:
        raise CommandError(FAR if port.startswith("ssh:") or board and board["language"] == "python" else none_there())
    if port:
        if got := next((p for p in have if p.port.lower().removeprefix("ssh:") == port.lower().removeprefix("ssh:")), None):
            return got
        raise CommandError(f"there is no board on {port}; there is {', '.join(p.called for p in have)}")
    if len(have) > 1:
        raise CommandError(f"several boards are {'connected' if have[0].far else 'plugged in'}: {', '.join(p.called for p in have)}. Say which port")
    return have[0]


# ---- the line

class Line:
    """The line to a board. Opening it leaves the program running; restart() and begin() start it again."""
    heard = 0.0         # when what read() gave last left the board, by time.perf_counter, if the line knows that
    far = False

    def news(self) -> list[tuple[str, float]]:
        """What the line itself has to tell, and when that was."""
        return []

    def __new__(cls, port: str, speed: int = 9600, way: Way | None = None, boot: int = 0):
        if port.startswith("ssh:"):
            from .remote import _Remote
            return super().__new__(_Remote)
        return super().__new__(cls if cls is not Line else _Socket if port.startswith("net:") else _Windows)

    def __init__(self, port: str, speed: int = 9600, way: Way | None = None, boot: int = 0):
        """way: which kind of board it is, an Uno if nothing is known. boot: the baud its loader was found to speak at."""
        self.port, self.baud, self.rest = port, speed, b""
        way = way or LOADS["arduino:avr:uno"]
        self.esp, self.native, self.chip, self.talks, self.boot = way.esp, way.native, way.chip, way.tool == "avrdude", boot
        self._open()

    def read(self, wait: float = 0.0) -> bytes:
        """What has come in, waiting this long for something."""
        if self.rest:
            got, self.rest = self.rest, b""
            return got
        return self._read(wait)

    def begin(self) -> tuple[float, float]:
        """Restart the board and have its program start at a known moment. Returns that moment, by time.perf_counter, and how far off it can be."""
        if self.esp:
            self.rest = b""
            return self.restart(), ESP_OFF
        if not self.talks:
            self.rest = b""
            return self.restart() + ALONE, 1.0      # how long its loader waits isn't known
        if self.boot == OLD:
            self.rest = b""
            return self.restart() + OLD_ALONE, .3
        speed = self.baud
        for _ in range(3):
            self.speed(115200)
            self.restart()
            self.rest, at = b"", time.perf_counter()
            if not any(self._ask(b"0 ", wait) for wait in (.8, .3)):
                break
            asked = time.perf_counter()
            left = self._ask(b"Q ", .3)
            at = time.perf_counter()
            self.speed(speed)
            if not left:
                break
            # An answer this late means that the computer was busy, and the program may have spoken before its speed was set.
            if at - asked < PROMPT:
                return at + LEAVES, .015
        else:
            return at + LEAVES, .015 + at - asked
        self.speed(speed)
        return max(at + ALONE, time.perf_counter()), .5

    def _ask(self, what: bytes, wait: float) -> bool:
        """Say something to the bootloader. Whether it answered; what came after the answer is kept for read."""
        self.write(what)
        got, end = b"", time.perf_counter() + wait
        while (left := end - time.perf_counter()) > 0:
            got += self._read(min(left, .02))
            if b"\x14\x10" in got:
                self.rest = got.partition(b"\x14\x10")[2]
                return True
        return False


class _Socket(Line):
    """To a stand-in for a board. A connection to its port restarts it, one to the port after it doesn't."""

    def _open(self, resets=False):
        _, host, port = self.port.split(":")
        end = time.time() + 2
        while True:
            try:
                self.s = socket.create_connection((host, int(port) + (not resets)), 2)
                self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return
            except OSError:
                if time.time() > end:
                    raise Gone(f"nothing answers on {self.port}") from None
                time.sleep(.05)

    def restart(self) -> float:
        self.close()
        time.sleep(.05)
        self._open(True)
        return time.perf_counter()

    def speed(self, baud: int):
        self.baud = baud

    def _read(self, wait=0.0) -> bytes:
        self.s.settimeout(max(wait, .001))
        try:
            if got := self.s.recv(4096):
                return got
        except TimeoutError:
            return b""
        except OSError:
            pass
        raise Gone("the board was unplugged")

    def write(self, data: bytes):
        try:
            self.s.sendall(data)
        except OSError:
            raise Gone("the board was unplugged") from None

    def close(self):
        self.s.close()


class _DCB(C.Structure):
    _fields_ = [("size", C.c_uint32), ("baud", C.c_uint32), ("flags", C.c_uint32), ("_r", C.c_uint16), ("xon", C.c_uint16), ("xoff", C.c_uint16), ("bits", C.c_uint8), ("parity", C.c_uint8), ("stop", C.c_uint8),
                ("chars", C.c_char * 5), ("_r2", C.c_uint16)]


class _Windows(Line):
    BINARY, DTR, RTS = 1, 1 << 4, 1 << 12
    SETRTS, CLRRTS, SETDTR, CLRDTR = 3, 4, 5, 6

    def _open(self):
        if sys.platform != "win32":
            raise CommandError("Colosseum can only talk to a board from Windows so far")
        self.k = k = C.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.restype, k.CreateFileW.argtypes = C.c_void_p, (C.c_wchar_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p)
        for name in ("ReadFile", "WriteFile"):
            getattr(k, name).argtypes = (C.c_void_p, C.c_void_p, C.c_uint32, C.POINTER(C.c_uint32), C.c_void_p)
        for name, args in (("SetCommState", (C.c_void_p, C.c_void_p)), ("SetCommTimeouts", (C.c_void_p, C.c_void_p)), ("EscapeCommFunction", (C.c_void_p, C.c_uint32)), ("PurgeComm", (C.c_void_p, C.c_uint32)), ("CloseHandle", (C.c_void_p,))):
            getattr(k, name).argtypes = args
        self.dtr = self.native      # such a board says nothing until somebody seems to listen
        self.h = k.CreateFileW(rf"\\.\{self.port}", 0xC0000000, 0, None, 3, 0, None)
        if self.h == C.c_void_p(-1).value:
            self.h = None
            why = C.get_last_error()
            if why == 5:
                raise CommandError(f"another program is using {self.port}. Close it, such as the Serial Monitor of the Arduino IDE")
            raise Gone(f"there is no board on {self.port} any more") if why == 2 else CommandError(f"{self.port} can't be opened: {C.FormatError(why).strip()}")
        try:
            self._wait = None
            self.speed(self.baud)
        except CommandError:
            self.close()
            raise

    def _lost(self):
        raise Gone("the board was unplugged")

    def speed(self, baud: int):
        self.baud = baud
        on = self.DTR | self.RTS if self.dtr else 0     # the reset of an Uno is wired to DTR, so that changing it restarts the board
        dcb = _DCB(size=C.sizeof(_DCB), baud=baud, flags=self.BINARY | on, bits=8)
        if not self.k.SetCommState(self.h, C.byref(dcb)):
            if C.get_last_error() == 87:
                raise CommandError(f"the board's USB chip can't do {baud} baud")
            self._lost()

    def restart(self) -> float:
        """Restart the board. Returns the moment its reset was let go."""
        for what in (self.CLRDTR, self.CLRRTS):
            self.k.EscapeCommFunction(self.h, what)
        if self.esp:
            # On an ESP32 board, RTS alone holds the chip in reset, and DTR alone would have it wait for new code.
            time.sleep(.02)
            if not self.k.EscapeCommFunction(self.h, self.SETRTS):
                self._lost()
            time.sleep(.1)
            self.k.PurgeComm(self.h, 8)
            if not self.k.EscapeCommFunction(self.h, self.CLRRTS):
                self._lost()
            return time.perf_counter()
        time.sleep(.25)
        for what in (self.SETDTR, self.SETRTS):
            if not self.k.EscapeCommFunction(self.h, what):
                self._lost()
        self.dtr = True
        time.sleep(.02)
        self.k.PurgeComm(self.h, 8)     # what the program said before
        return time.perf_counter()

    def _read(self, wait=0.0) -> bytes:
        ms = max(round(wait * 1000), 1)
        if ms != self._wait:        # come back with whatever is there, or after this long with nothing
            if not self.k.SetCommTimeouts(self.h, (C.c_uint32 * 5)(0xFFFFFFFF, 0xFFFFFFFF, ms, 0, 2000)):
                self._lost()
            self._wait = ms
        out, n = C.create_string_buffer(4096), C.c_uint32()
        if not self.k.ReadFile(self.h, out, 4096, C.byref(n), None):
            self._lost()
        return out.raw[:n.value]

    def write(self, data: bytes):
        n = C.c_uint32()
        if not self.k.WriteFile(self.h, data, len(data), C.byref(n), None):
            self._lost()
        if n.value < len(data):
            raise CommandError("the board isn't taking what is sent to it")

    def close(self):
        if self.h:
            self.k.CloseHandle(self.h)
            self.h = None


# ---- putting a program on it

def to_hex(program: bytes) -> str:
    out = []
    for a in range(0, len(program), 16):
        row = bytes([len(program[a:a + 16]), a >> 8 & 255, a & 255, 0]) + program[a:a + 16]
        out.append(f":{row.hex().upper()}{-sum(row) & 255:02X}\n")
    return "".join(out) + ":00000001FF\n"


def _uploader(way: Way) -> Path:
    where = {"avrdude": "packages/arduino/tools/avrdude/*/bin/avrdude*", "esptool": "packages/esp32/tools/esptool_py/*/esptool*"}[way.tool]
    base = programs._data()
    exe = next((p for p in sorted(base.glob(where), reverse=True) if p.stem == way.tool and p.is_file()), None) if base else None
    if exe is None:
        raise programs.CantCompile(f"what puts programs on {way.name} isn't on this computer yet. {kits.HOW}")
    return exe


def way(fqbn: str) -> Way:
    """How programs get onto a kind of board. Its package says it."""
    if fqbn in LOADS:
        return LOADS[fqbn]
    try:
        f = packages.facts(fqbn)
    except CommandError:
        return Way("the board it is compiled for", "arduino-cli", "", ())
    name = f"{'an' if f.name[0] in 'AEIOU' else 'a'} {f.name}"
    if f.mcu == "esp32" and fqbn.startswith("esp32:"):
        return replace(LOADS["esp32:esp32:esp32"], name=name)
    if f.mcu == "atmega328p" and f.props.get("upload.protocol") == "arduino":
        return Way(name, "avrdude", "atmega328p", tuple(dict.fromkeys((int(f.props.get("upload.speed", 115200)), 115200, OLD))))
    return Way(name, "arduino-cli", f.mcu, (), f.mcu.startswith("esp32"), f.native)


def way_of(board: dict, title: str) -> Way:
    """The same for a board of the design, which can also be a computer."""
    if board["language"] == "python":
        return Way(f"{'an' if title[0] in 'AEIOU' else 'a'} {title}", "ssh", "", ())
    return way(board["fqbn"])


def meant(board: dict, title: str, plug: Plug):
    """Refuse a board that the program of this one in the design isn't for."""
    if not suits(board, plug):
        raise CommandError(f"the program is for {way_of(board, title).name}, and {plug.called} isn't one")
    if plug.far:
        from . import remote
        remote.fits(title, plug)
    else:
        fits(board["fqbn"], plug)


def fits(fqbn: str | None, plug: Plug):
    """Refuse a board that this compiled program isn't for."""
    if not fqbn:
        raise CommandError(f"Colosseum can put programs on {ABLE} so far")
    base = ":".join(fqbn.split(":")[:3])
    if plug.fqbn and base not in (plug.fqbn, *plug.also) and not _alike(fqbn, plug.fqbn):
        raise CommandError(f"the program is for {way(fqbn).name}, and {plug.called} isn't one")


def _alike(a: str, b: str) -> bool:
    """Whether two boards of Espressif's kind have the same chip, so that one takes the other's programs."""
    try:
        return all(x.startswith("esp32:") for x in (a, b)) and packages.facts(a).mcu == packages.facts(b).mcu
    except CommandError:
        return False


ABLE = "a board that is programmed with the Arduino tools, a Raspberry Pi or a Jetson"


def back(port: str, wait: float = 8):
    """Wait until a port is there, because a board that is its own USB device leaves it while its program starts."""
    end = time.time() + wait
    while port not in ports() and time.time() < end:
        time.sleep(.1)


def upload(b: programs.Build, plug: Plug) -> tuple[int, str]:
    """Replace the program on a board, and compare what is on it then with what was sent. Returns the speed that its loader spoke at, if that is known, and the port that the board is on then."""
    fits(b.fqbn, plug)
    way_ = way(b.fqbn)
    if way_.tool == "arduino-cli":
        return 0, _with_the_tools(b, plug, way_)
    return _straight(b, plug, way_), plug.port


def _with_the_tools(b: programs.Build, plug: Plug, way: Way) -> str:
    """Have the Arduino tools do it in the way that the board's package says. Returns the port it is on then."""
    if (exe := programs.compiler()) is None or not b.made or not b.made.is_dir():
        raise programs.CantCompile("the Arduino tools, which put programs on this kind of board, aren't on this computer")
    port = plug.port
    if port.startswith("net:") and way.esp:
        _, host, number = port.split(":")
        port = f"socket://{host}:{int(number) + 2}"
    try:
        r = subprocess.run([str(exe), "upload", "--fqbn", b.fqbn, "--port", port, "--input-dir", str(b.made), "--verify", "--json", "--no-color"], stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=300,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise CommandError("the board didn't take the program within 5 minutes. Unplug it, plug it in again and try once more") from None
    try:
        got = json.loads(r.stdout)
    except ValueError:
        got = {}
    if r.returncode == 0:
        return plug.port if port != plug.port else ((got.get("updated_upload_port") or {}).get("address") or plug.port)
    said = got.get("output") or {}
    raise CommandError(_why("\n".join(filter(None, (said.get("stdout"), said.get("stderr")))) or str(got.get("error") or r.stderr), plug, way))


def _straight(b: programs.Build, plug: Plug, way: Way) -> int:
    exe, said = _uploader(way), ""
    with tempfile.TemporaryDirectory(prefix="atlas_code_", ignore_cleanup_errors=True) as t:
        for speed in way.speeds:
            args = _avrdude(Path(t), exe, way, b.program, plug.port, speed) if way.tool == "avrdude" else _esptool(Path(t), exe, way, b.program, plug.port, speed)
            try:
                r = subprocess.run(args, cwd=t, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired:
                raise CommandError("the board didn't take the program within 3 minutes. Unplug it, plug it in again and try once more") from None
            said = " ".join((r.stderr + "\n" + r.stdout).split()) if way.tool == "esptool" else r.stderr + r.stdout
            if r.returncode == 0 and ("verified" in said if way.tool == "avrdude" else said.count("Hash of data verified") == len(pieces(b.program))):
                return speed
            if not _deaf(said):
                break
    raise CommandError(_why(said, plug, way))


def _avrdude(t: Path, exe: Path, way: Way, program: bytes, port: str, speed: int) -> list[str]:
    (t / "p.hex").write_text(to_hex(program), encoding="ascii")
    return [str(exe), "-C", str(exe.parents[1] / "etc" / "avrdude.conf"), "-p", way.chip, "-c", "arduino", "-P", port, "-b", str(speed), "-D", "-U", "flash:w:p.hex:i", "-x", "attempts=4"]


def _esptool(t: Path, exe: Path, way: Way, program: bytes, port: str, speed: int) -> list[str]:
    if port.startswith("net:"):
        _, host, number = port.split(":")
        port = f"socket://{host}:{int(number) + 2}"
    put = []
    for at, body in pieces(program):
        (t / f"{at:x}.bin").write_bytes(body)
        put += [hex(at), f"{at:x}.bin"]
    return [str(exe), "--chip", way.chip, "--port", port, "--baud", str(speed), "--before", "default-reset", "--after", "hard-reset", "write-flash", "-z", "--flash-mode", "keep", "--flash-freq", "keep", "--flash-size", "keep", *put]


def pieces(image: bytes) -> list[tuple[int, bytes]]:
    """The parts of an ESP32's memory that a program replaces, each with its address. The part where programs keep settings is left as it is, as the Arduino IDE does."""
    table, spared = 0x8000, []
    for at in range(table, table + 0xC00, 32):
        magic, kind, sub, start, size = struct.unpack_from("<HBBII", image.ljust(table + 0xC00, b"\xff"), at)
        if magic != 0x50AA:
            break
        if (kind, sub) == (1, 2):
            spared.append((start, start + size))
    out, at = [], 0x1000        # what is before this isn't used
    for start, end in [*sorted(spared), (len(image), len(image))]:
        if start > at:
            out.append((at, image[at:start]))
        at = end
    return out


def _deaf(said: str) -> bool:
    """Whether the board didn't answer the uploader at all, or not in a way that it could read."""
    low = said.lower()
    return any(w in low for w in ("not in sync", "not responding", "unable to open programmer", "failed to connect", "no serial data", "invalid head of packet", "unable to verify flash chip", "chip stopped responding", "getsync", "timeout communicating", "no device found", "no upload port"))


def _why(said: str, plug: Plug, way: Way) -> str:
    low, kept = said.lower(), "It probably keeps the program it had"
    if "access is denied" in low or "permission denied" in low or "permissionerror" in low or "busy" in low and "doesn't exist" not in low:
        return f"another program is using {plug.port}. Close it, such as the Serial Monitor of the Arduino IDE. The board keeps the program it had"
    if "signature" in low and ("expected" in low or "double check" in low):
        return f"the chip on this board isn't {'an ATmega328P' if way.chip == 'atmega328p' else 'the one of the program'}, so it isn't {way.name}. It keeps the program it had"
    if m := re.search(r"this chip is (.+?), not ", said, re.I):
        return f"the chip on this board is an {m[1]}, so it isn't {way.name}. It keeps the program it had"
    if "mismatch" in low or "verification error" in low or "does not match" in low:
        return "the board didn't keep the program as it was sent, so what is on it now may not work. Try again"
    if "wrong boot mode" in low or "download mode" in low:
        return f"{plug.called} didn't get ready for a new program by itself. Hold its BOOT button, try again, and let go when the upload has begun. {kept}"
    if (not _deaf(said) or "cannot find the file" in low) and ("can't open device" in low or "cannot open port" in low or "unable to open port" in low or "could not open" in low or "filenotfounderror" in low):
        return f"there is no board on {plug.port} any more"
    if _deaf(said) and way.tool == "arduino-cli" and not way.esp:
        return f"{plug.called} doesn't answer the uploader. Check that it is {way.name}, take off what is wired to its serial pins, and try again. Some boards wait for a program when their reset button is pressed twice quickly. {kept}"
    if _deaf(said) and way.esp:
        return (f"{plug.called} doesn't answer the uploader. Check that it is {way.name}, take off what is wired to its pins TX, RX and those it reads as it starts, such as IO0, and try again. If that doesn't help, hold its BOOT button until the upload has begun. "
                f"{kept}")
    if _deaf(said):
        return f"{plug.called} doesn't answer the uploader. Take off what is wired to its pins 0 and 1, which the upload needs, check that it is {way.name}, and try again. {kept}"
    rows = [ln for ln in said.splitlines() if ln.strip()]
    return f"the program couldn't be put on the board. The uploader said: {' '.join(rows[-3:])[-300:]}"


# ---- what its program says about itself

def _bare(text: str) -> str:
    """Without comments. Quotes are kept whole."""
    return re.sub(r'("(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\')|//[^\n]*|/\*.*?\*/', lambda m: m[1] or " ", text, flags=re.S)


def speed_of(files: dict) -> int | None:
    """The speed in Serial.begin."""
    text = "\n".join(_bare(t) for t in files.values())
    if m := re.search(r"\bSerial\s*\.\s*begin\s*\(\s*(\w+)", text):
        for _ in range(4):
            if re.fullmatch(r"\d+[uUlL]*", m[1]):
                return int(re.match(r"\d+", m[1])[0])
            if (m := re.search(rf"(?:#define\s+{re.escape(m[1])}\s+|\b{re.escape(m[1])}\s*=\s*)\(?\s*(\w+)", text)) is None:
                break
    return None


def greetings(files: dict) -> list[str]:
    """What the program prints only as it starts, so that seeing it again means that it started again."""
    text = "\n".join(_bare(t) for t in files.values())
    if (m := re.search(r"\bvoid\s+setup\s*\([^)]*\)\s*\{", text)) is None:
        return []
    deep, end = 1, m.end()
    for q in re.finditer(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|[{}]', text[m.end():]):
        deep += {"{": 1, "}": -1}.get(q[0], 0)
        if not deep:
            end = m.end() + q.start()
            break
    setup, rest = text[m.end():end], text[:m.start()] + text[end:]
    setup = re.split(r"\b(?:for|while|do)\b", setup)[0]     # what is said in a loop can come more than once
    others, out = [_words(q) for q in re.findall(r'"(?:[^"\\\n]|\\.)*"', rest)], []
    for q in re.findall(r'\bSerial\s*\.\s*print(?:ln|f)?\s*\(\s*(?:F\s*\(\s*)?("(?:[^"\\\n]|\\.)*")', setup):
        said = re.split(r"[%\r\n]", _words(q))[0].strip()
        if len(said) >= 3 and not any(said in o for o in others):
            out.append(said)
    return out


def _words(quoted: str) -> str:
    try:
        return json.loads(quoted)
    except ValueError:
        return quoted[1:-1]
