"""Real boards on USB: which are plugged in, the serial line to one, and putting a program on it with the Arduino tools' own uploader."""
from __future__ import annotations

import ctypes as C
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ..doc import CommandError
from . import programs

CHIPS = {"arduino:avr:uno": ("atmega328p", "arduino", 115200, b"\x1e\x95\x0f")}      # what can be programmed: its chip and signature, and how the uploader speaks to it
SPEEDS = (300, 1200, 2400, 4800, 9600, 19200, 38400, 57600, 74880, 115200, 230400, 250000, 500000, 1000000, 2000000)
MAKERS = {"2341": "Arduino", "2A03": "Arduino", "1A86": "a CH340 USB chip, as many copies of the Uno have", "0403": "an FTDI USB chip", "10C4": "a CP210x USB chip", "303A": "an Espressif USB chip", "2E8A": "a Raspberry Pi USB chip"}
LATE = .02              # s that a byte can take from the board's pin to this computer: USB serial chips hold them back for up to 16 ms
LEAVES = .081           # s from the bootloader's goodbye to the first instruction: its 16 ms watchdog, and the chip's 65 ms start
PROMPT = .06            # s in which the bootloader's answer to its goodbye is here, unless this computer is busy
ALONE = 1.4             # s from a reset to the first instruction when nobody talks to the bootloader


class Gone(CommandError):
    """The board isn't there any more."""


@dataclass(frozen=True)
class Plug:
    port: str
    fqbn: str = ""          # the kind of board, if its USB chip says so
    title: str = ""
    vid: str = ""
    serial: str = ""

    @property
    def key(self) -> str:
        """The same for one board on any port, as far as that can be known."""
        return f"{self.vid}:{self.serial}" if self.serial else self.port

    @property
    def called(self) -> str:
        return f"{self.title or 'the board'} on {self.port}"

    def words(self) -> str:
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
    return [Plug(port, "arduino:avr:uno", title[0] if title else "Stand-in for an Arduino Uno", "0000", f"stand-in {i}" if i else "stand-in") for i, (port, *title) in enumerate(rows)]


def ports() -> list[str]:
    """The serial ports there are now. Quick, to notice a change."""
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
            out.append(Plug(port["address"], known[0].get("fqbn", ""), known[0].get("name", ""), facts["vid"].upper().removeprefix("0X"), facts.get("serialNumber", "")))
    return out


def found() -> list[Plug]:
    """The boards that are plugged in by USB."""
    if (exe := programs.compiler()) is None:
        raise programs.CantCompile("boards are found and programmed with the Arduino tools, which aren't on this computer. Install the Arduino IDE from arduino.cc and open it once")
    mine = _stand_in()
    if not [p for p in ports() if p not in {m.port for m in mine}]:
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


def at(port: str = "") -> Plug:
    """The board on a port, or the only one there is."""
    have = found()
    if not have:
        raise CommandError(none_there())
    if port:
        if got := next((p for p in have if p.port.lower() == port.lower()), None):
            return got
        raise CommandError(f"there is no board on {port}; there is {', '.join(p.called for p in have)}")
    if len(have) > 1:
        raise CommandError(f"several boards are plugged in: {', '.join(p.called for p in have)}. Say which port")
    return have[0]


# ---- the line

class Line:
    """The serial line to a board. Opening it leaves the program running; restart() and begin() start it again."""

    def __new__(cls, port: str, speed: int = 9600):
        return super().__new__(cls if cls is not Line else _Socket if port.startswith("net:") else _Windows)

    def __init__(self, port: str, speed: int = 9600):
        self.port, self.baud, self.rest = port, speed, b""
        self._open()

    def read(self, wait: float = 0.0) -> bytes:
        """What has come in, waiting this long for something."""
        if self.rest:
            got, self.rest = self.rest, b""
            return got
        return self._read(wait)

    def begin(self) -> tuple[float, float]:
        """Restart the board and have its program start at a known moment. Returns that moment, by time.perf_counter, and how far off it can be."""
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

    def restart(self):
        self.close()
        time.sleep(.05)
        self._open(True)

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
            raise CommandError("Atlas can only talk to a board from Windows so far")
        self.k = k = C.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.restype, k.CreateFileW.argtypes = C.c_void_p, (C.c_wchar_p, C.c_uint32, C.c_uint32, C.c_void_p, C.c_uint32, C.c_uint32, C.c_void_p)
        for name in ("ReadFile", "WriteFile"):
            getattr(k, name).argtypes = (C.c_void_p, C.c_void_p, C.c_uint32, C.POINTER(C.c_uint32), C.c_void_p)
        for name, args in (("SetCommState", (C.c_void_p, C.c_void_p)), ("SetCommTimeouts", (C.c_void_p, C.c_void_p)), ("EscapeCommFunction", (C.c_void_p, C.c_uint32)), ("PurgeComm", (C.c_void_p, C.c_uint32)), ("CloseHandle", (C.c_void_p,))):
            getattr(k, name).argtypes = args
        self.dtr = False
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

    def restart(self):
        for what in (self.CLRDTR, self.CLRRTS):
            self.k.EscapeCommFunction(self.h, what)
        time.sleep(.25)
        for what in (self.SETDTR, self.SETRTS):
            if not self.k.EscapeCommFunction(self.h, what):
                self._lost()
        self.dtr = True
        time.sleep(.02)
        self.k.PurgeComm(self.h, 8)     # what the program said before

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


def _uploader() -> tuple[Path, Path]:
    base = programs._data()
    exe = next(iter(sorted((base / "packages/arduino/tools/avrdude").glob("*/bin/avrdude*"), reverse=True)), None) if base else None
    if exe is None:
        raise programs.CantCompile("this computer has nothing to put programs on an Arduino with yet. Add Arduino AVR Boards in the Arduino IDE's Boards Manager, and try again")
    return exe, exe.parents[1] / "etc" / "avrdude.conf"


def fits(fqbn: str, plug: Plug):
    """Refuse a board that this program isn't for."""
    if fqbn not in CHIPS:
        raise CommandError("Atlas can only put programs on an Arduino Uno so far")
    if plug.fqbn and plug.fqbn != fqbn:
        raise CommandError(f"the program is for an Arduino Uno, and {plug.called} isn't one")


def upload(b: programs.Build, plug: Plug):
    """Replace the program on a board, and read it back to be sure."""
    fits(b.fqbn, plug)
    chip, protocol, speed, _ = CHIPS[b.fqbn]
    exe, conf = _uploader()
    with tempfile.TemporaryDirectory(prefix="atlas_code_", ignore_cleanup_errors=True) as t:
        Path(t, "p.hex").write_text(to_hex(b.program), encoding="ascii")
        try:
            r = subprocess.run([str(exe), "-C", str(conf), "-p", chip, "-c", protocol, "-P", plug.port, "-b", str(speed), "-D", "-U", "flash:w:p.hex:i", "-x", "attempts=4"], cwd=t, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=180,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            raise CommandError("the board didn't take the program within 3 minutes. Unplug it, plug it in again and try once more") from None
    if r.returncode or "verified" not in r.stderr + r.stdout:
        raise CommandError(_why(r.stderr + r.stdout, plug))


def _why(said: str, plug: Plug) -> str:
    low = said.lower()
    if "access is denied" in low or "permission denied" in low or "busy" in low:
        return f"another program is using {plug.port}. Close it, such as the Serial Monitor of the Arduino IDE. The board keeps the program it had"
    if "signature" in low and ("expected" in low or "double check" in low):
        return "the chip on this board isn't an ATmega328P, so it isn't an Arduino Uno. It keeps the program it had"
    if "mismatch" in low or "verification error" in low:
        return "the board didn't keep the program as it was sent, so what is on it now may not work. Try again"
    if "not in sync" in low or "not responding" in low or "unable to open programmer" in low or "attempt" in low:
        return (f"{plug.called} doesn't answer the uploader. Take off what is wired to its pins 0 and 1, which the upload needs, check that it is an Uno, and try again. "
                "It probably keeps the program it had")
    if "can't open device" in low or "cannot open port" in low or "unable to open port" in low:
        return f"there is no board on {plug.port} any more"
    rows = [ln for ln in said.splitlines() if ln.strip()]
    return f"the program couldn't be put on the board. The uploader said: {' '.join(rows[-3:])[:300]}"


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
