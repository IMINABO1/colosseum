"""A Raspberry Pi or Jetson in a simulation. Its Python program runs as an ordinary program in a process of its own, and its pins, its clock and its cameras are those of the simulation.
What the program works out by itself takes no time here, so it is always at the circuit's own moment and never has to go back, as the smaller chips do."""
from __future__ import annotations

import ast
import json
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

from ..doc import CommandError
from ..onboard.uncovered import uncovered
from .library import DEVICES, fmt, in_words
from .live import HIGH_ABOVE, LOW_BELOW, Board
from .spice import RUNNING

HERE = Path(__file__).resolve().parents[1] / "onboard"
PATIENCE = 300          # s of the computer's own time that a program may think before it counts as stuck
MOST_SAID = 2_000_000   # characters that are kept of what a program prints
CHOSEN = "program_python.txt"
OWN = {f.partition(".")[0] for f in os.listdir(HERE / "lib")}
PIP = {"cv2": "opencv-python", "PIL": "pillow", "yaml": "pyyaml", "sklearn": "scikit-learn", "skimage": "scikit-image", "dotenv": "python-dotenv", "usb": "pyusb"}
I2C = {"Raspberry Pi": {"1": ("GP2", "GP3")}, "Jetson Orin Nano": {"7": ("I2C1_SDA", "I2C1_SCL"), "1": ("I2C0_SDA", "I2C0_SCL")}}         # which pins each /dev/i2c-N is on
WIRED, BY_USB = ("/dev/serial0", "/dev/ttyAMA0", "/dev/ttyS0", "/dev/ttyTHS1"), ("/dev/ttyACM0", "/dev/ttyUSB0")
NO_ANSWER = 121         # Linux's number for an I2C part that doesn't answer


# ---- what a program needs

def main_of(files: dict) -> str | None:
    python = [f for f in files if f.endswith(".py")]
    return "main.py" if "main.py" in files else python[0] if len(python) == 1 else None


def imports(files: dict) -> tuple[list[str], list[str]]:
    """The modules that a program imports and doesn't bring itself: those it can't do without, and those it tries."""
    must, tries = {}, {}

    def walk(node, tried):
        for x in ast.iter_child_nodes(node):
            for name in [a.name for a in x.names] if isinstance(x, ast.Import) else [x.module] if isinstance(x, ast.ImportFrom) and not x.level else []:
                (tries if tried else must).setdefault(name.partition(".")[0])
            if isinstance(x, ast.Try):
                for part in x.body:
                    walk(ast.Module([part], []), True)
                for part in (*x.handlers, *x.orelse, *x.finalbody):
                    walk(ast.Module([part], []), tried)
            else:
                walk(x, tried)
    for text in files.values():
        walk(ast.parse(text), False)
    others = lambda table: [m for m in table if f"{m}.py" not in files and m != "pins"]
    return others(must), [m for m in others(tries) if m not in must]


def _opencv(files: dict) -> bool:
    """Whether a program needs more of OpenCV than Atlas's own few functions."""
    known = {t.id if isinstance(t, ast.Name) else "" for x in ast.parse((HERE / "fallback/cv2.py").read_text(encoding="utf-8")).body if isinstance(x, ast.Assign) for t0 in x.targets for t in getattr(t0, "elts", [t0])}
    known |= {x.name for x in ast.parse((HERE / "fallback/cv2.py").read_text(encoding="utf-8")).body if isinstance(x, (ast.FunctionDef, ast.ClassDef))}
    trees = [ast.parse(t) for t in files.values()]
    called = {a.asname or a.name for t in trees for x in ast.walk(t) if isinstance(x, ast.Import) for a in x.names if a.name == "cv2"}
    used = {x.attr for t in trees for x in ast.walk(t) if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id in called}
    used |= {a.name for t in trees for x in ast.walk(t) if isinstance(x, ast.ImportFrom) and x.module == "cv2" for a in x.names}
    return bool(used - known)


def packages(files: dict) -> list[str]:
    """What has to be installed for a program, besides Python itself and what Atlas stands in for."""
    must = imports(files)[0]
    out = [m for m in must if m not in sys.stdlib_module_names and m not in OWN and not uncovered(m) and (m != "cv2" or _opencv(files))]
    if {"picamera2", "cv2"} & {*must, *imports(files)[1]} and "numpy" not in out:
        out.append("numpy")
    if any("capture_image" in t for t in files.values()) and "PIL" not in out:
        out.append("PIL")
    return out


@lru_cache(64)
def _lacks(exe: str, modules: tuple[str, ...]) -> tuple[str, ...] | None:
    """Which of these modules a Python doesn't have. None if it doesn't run at all."""
    look = "import importlib.util as u, json, sys; print(json.dumps([m for m in sys.argv[1:] if u.find_spec(m) is None]))"
    try:
        r = subprocess.run([exe, "-c", look, *modules], capture_output=True, text=True, timeout=60, cwd=tempfile.gettempdir(), env=_plain_env(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return tuple(json.loads(r.stdout))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def home() -> Path:
    return Path(os.environ.get("ATLAS_HOME") or Path.home() / "Documents" / "Atlas") / ".atlas"


def pythons() -> list[str]:
    """The Pythons that a program can run in, the person's choice first."""
    from ..agent.providers import python_exe
    try:
        chosen = (home() / CHOSEN).read_text(encoding="utf-8").strip()
    except OSError:
        chosen = ""
    spots = [os.environ.get("ATLAS_PROGRAM_PYTHON"), chosen, python_exe(), shutil.which("python"), shutil.which("python3")]
    return list(dict.fromkeys(p for p in spots if p and "WindowsApps" not in p and Path(p).is_file()))


def choose(exe: str) -> str:
    """Remember the Python that programs run in, or go back to finding one with "". """
    if not exe:
        (home() / CHOSEN).unlink(missing_ok=True)
        return ""
    path = Path(exe) / "python.exe" if Path(exe).is_dir() else Path(exe)
    if not path.is_file() or _lacks(str(path), ()) is None:
        raise CommandError(f"{path} isn't Python")
    home().mkdir(parents=True, exist_ok=True)
    (home() / CHOSEN).write_text(str(path), encoding="utf-8")
    return str(path)


def python_for(ref: str, files: dict) -> str:
    """A Python that has everything a program needs. Says what is missing if there is none, and installs nothing."""
    for m in imports(files)[0]:
        if what := uncovered(m):
            raise CommandError(f"the program of {ref} uses {m}, for {what}. Atlas has no stand-in for that, so it can't be simulated. gpiozero, lgpio, RPi.GPIO, Jetson.GPIO, smbus2, spidev, pyserial, picamera2 and OpenCV can")
    need, have = tuple(packages(files)), pythons()
    if not have:
        raise CommandError("there is no Python on this computer that Atlas can use for the programs of a Raspberry Pi or Jetson")
    lacks = {}
    for exe in have:
        if (gone := _lacks(exe, need)) is not None:
            if not gone:
                return exe
            lacks[exe] = gone
    if not lacks:
        raise CommandError(f"none of the Pythons on this computer runs: {', '.join(have)}")
    own = [exe for exe in lacks if exe != sys.executable and "blender" not in exe.lower() and f"{os.sep}5." not in exe]
    best = min(own or lacks, key=lambda exe: len(lacks[exe]))
    gone = lacks[best]
    raise CommandError(f"the program of {ref} needs {in_words(gone)}, which {'is' if len(gone) == 1 else 'are'} not on this computer. Atlas installs nothing by itself. If you want {'it' if len(gone) == 1 else 'them'}, run: \"{best}\" -m pip install {' '.join(PIP.get(m, m) for m in gone)}")


# ---- the process

KEPT = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATH", "PATHEXT", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG")


def _plain_env() -> dict[str, str]:
    """What a program may know of the app's own settings. Keys and passwords aren't in it."""
    return {k: v for k, v in os.environ.items() if k.upper() in KEPT}


def _bound(process):
    """Have Windows end the program, and all it started, when Atlas itself ends or lets go of this."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", wintypes.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD), ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("more", ctypes.c_size_t * 4)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype, k.CreateJobObjectW.argtypes = wintypes.HANDLE, [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes, k.CloseHandle.argtypes = [wintypes.HANDLE, wintypes.HANDLE], [wintypes.HANDLE]
    job, limits = k.CreateJobObjectW(None, None), Extended()
    limits.basic.flags = 0x2000        # end them all when the last hold on the job is gone
    k.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    k.AssignProcessToJobObject(job, int(process._handle))
    return lambda: k.CloseHandle(job)


class Gone(Exception):
    """The program's process has ended by itself."""


class Process:
    def __init__(self, exe: str, files: dict[str, str], facts: dict, passed: list[str]):
        self.folder = tempfile.TemporaryDirectory(prefix="atlas_program_", ignore_cleanup_errors=True)
        there = Path(self.folder.name).resolve()
        self.place = f"{there}{os.sep}"
        for name, text in files.items():
            (there / name).write_text(text, encoding="utf-8", newline="\n")
        self.errors = open(there / "errors.txt", "wb+")
        env = {**_plain_env(), **{k: os.environ[k] for k in passed if k in os.environ}, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        self.process = subprocess.Popen([exe, "-u", str(HERE / "run.py")], cwd=there, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
                                        **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}))
        self.free = _bound(self.process)
        RUNNING.add(self.process)
        self.heard, self.spot = queue.SimpleQueue(), ""
        threading.Thread(target=self._listen, daemon=True).start()
        self.say({**facts, "files": str(there)})

    def _listen(self):
        pipe = self.process.stdout
        try:
            while len(head := pipe.read(8)) == 8:
                a, b = struct.unpack("<II", head)
                self.heard.put((json.loads(pipe.read(a)), pipe.read(b) if b else b""))
        except (OSError, ValueError):
            pass
        self.heard.put(None)

    def say(self, what: dict, blob=b""):
        text = json.dumps(what).encode()
        try:
            self.process.stdin.write(struct.pack("<II", len(text), len(blob)) + text + blob)
            self.process.stdin.flush()
        except OSError:
            pass        # it has ended, which the next hear() tells

    def hear(self) -> tuple[dict, bytes] | None:
        """The next thing it says. None if it has been thinking for too long."""
        until = time.monotonic() + float(os.environ.get("ATLAS_PROGRAM_PATIENCE") or PATIENCE)
        while True:
            try:
                got = self.heard.get(timeout=max(until - time.monotonic(), .01))
            except queue.Empty:
                return None
            if got is None:
                if getattr(self.process, "stopped", False):
                    raise CommandError("Stopped. The last result is still here.")
                raise Gone(self._last_words())
            if got[0]["op"] != "busy":
                return got
            self.spot = got[0]["spot"]

    def plain(self, text: str) -> str:
        """What it said, without the folders on this computer that mean nothing to the person."""
        return re.sub(rf" \({re.escape(str(HERE))}[^)]*\)", "", text.replace(self.place, ""))

    def _last_words(self) -> str:
        self.process.wait()
        self.errors.flush()
        self.errors.seek(0)
        said = [ln for ln in self.errors.read().decode("utf-8", "replace").splitlines() if ln.strip()]
        return said[-1].strip() if said else f"Python ended with code {self.process.returncode}"

    def close(self):
        RUNNING.discard(self.process)
        if self.free:
            self.free()
        elif os.name != "nt":
            import signal
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except OSError:
                pass
        self.process.kill()
        self.process.wait()
        for f in (self.process.stdin, self.process.stdout, self.errors):
            try:
                f.close()
            except OSError:
                pass
        self.folder.cleanup()


# ---- the board

class Pulses:
    """A pin that goes up and down by itself. A new share of the time begins with the next pulse, as in the real one."""

    def __init__(self, hz: float, duty: float, cycles: int, t: float):
        self.hz, self.duty, self.left, self.base, self.high = hz, duty, cycles or math.inf, t, duty > 0

    def next(self) -> float:
        return self.base + self.duty / self.hz if self.high and self.duty < 1 else self.base + 1 / self.hz

    def step(self):
        """What it does at its next moment. True when it has given all its pulses."""
        if self.high and self.duty < 1:
            self.high = False
            return self.left <= 1
        self.base += 1 / self.hz
        self.left -= 1
        self.high = self.duty > 0 and self.left > 0
        return self.left <= 0


class Slaves:
    """The registers of the parts on the I2C pins, reached as those parts reach the memory of the other chips."""

    def __init__(self):
        self.registers_of, self.at = {}, {}

    def fill(self, address: int, first: int, data: bytes):
        for i, b in enumerate(data):
            self.registers_of[address][first + i & 255] = b

    def registers(self, address: int, first: int, count: int) -> bytes:
        return bytes(self.registers_of[address][first + i & 255] for i in range(count))


class PiBoard(Board):
    BROWN_OUT, BROWN_BACK, RESET = 3.0, 3.1, ""         # V on its 3.3 V rail
    PULL_UP = range(0, 9)       # the pins of a Raspberry Pi that are pulled up until a program says otherwise. The rest are pulled down

    def __init__(self, net, ref, build, buses=()):
        dev = net.ckt.devices[ref]
        self.jetson = dev.board["model"] != "Raspberry Pi"
        self.PIN = {"ohms": (4e3, 4e3, 1e9), "sinks": True} if self.jetson else {"ohms": (40., 40., 50e3), "sinks": True}        # a Jetson's pins go through a TXB0108, which only gives a few uA
        super().__init__(net, ref, build, buses)
        net.add("R", self.vcc, self.gnd, "3300")        # its own chips, which empty the 3.3 V rail as the supply goes. The 0.8 A it runs on is drawn from 5 V
        self.dev, self.ckt = dev, net.ckt
        self.eyes, self.peers = None, []         # what sees through its cameras, and the other boards that run a program
        self.program: Process | None = None
        self.asks: tuple[dict, bytes] | None = None
        self.mode = {bit: ("in", "none" if self.jetson else "up" if bit in self.PULL_UP else "down") for bit in self.bits}
        self.pulses: dict[int, Pulses] = {}
        self.high: dict[int, int] = {}
        self.watched, self.edges, self.typed = set(), [], ""
        self.ports: dict[str, list] = {}         # {port: [the board at the other end, how much of what it said has been passed on]}
        self.slaves, self.lacking, self.remarks = Slaves(), {}, []
        self.over = self.ended = False
        self.stuck, self.cut, self.kept_said, self.reopened = [], [], 0, []
        for b in self.buses.values():
            self.slaves.registers_of[b.address], self.slaves.at[b.address] = bytearray(256), 0
            if b.begin:
                b.begin(self.slaves)

    @staticmethod
    def codes(dev, pins) -> dict[str, int]:
        return {p: int(dev.pin(p).code) for p in pins}

    # ---- with the circuit

    def run(self, until: float) -> float:
        if self.program is None:
            return until
        at = [until, *(p.next() for p in self.pulses.values())]
        if self.asks and (due := self.asks[0].get("at")) is not None:
            at.append(due)
        if self.ports:
            at.append(self.now + 1e-3)
        return min(at)

    now = 0.0

    def marks(self):
        on = self.program is not None
        out = {f"{self.ref}:vcc": ("<", self.BROWN_OUT)} if on else {f"{self.ref}:vcc": (">", self.BROWN_BACK)} if not self.over and self.volts < self.BROWN_BACK else {}
        if on:
            out.update({name: ("<", LOW_BELOW) if self.levels >> bit & 1 else (">", HIGH_ABOVE) for bit, name in self.bits.items() if bit in self.watched})
        return out

    def meet(self, t, seen, pipe):
        self.now, self.volts = t, seen[f"{self.ref}:vcc"]
        mail, self.mail = self.mail, b""
        before, _ = self.levels, self._levels(seen, self.volts)
        if self.program is None:
            if mail:
                self.missed.append(t)
            if not self.over and self.volts > self.BROWN_BACK:
                self._start()
                self._work(t, pipe)
                self._pins(pipe)
            return
        if self.volts < self.BROWN_OUT:
            self.cut.append((t, f"its supply fell to {fmt(self.volts, 'V')}"))
            self._end(gone=True)
            self._pins(pipe)
            return
        self.typed += mail.decode("utf-8", "replace")
        self.edges += [(t, bit, self.levels >> bit & 1) for bit in self.watched if (self.levels ^ before) >> bit & 1]
        for bit in [b for b, p in self.pulses.items() if p.next() <= t + 1e-10]:
            if self.pulses[bit].step():
                del self.pulses[bit]
                self.high[bit] = 0
        self._work(t, pipe)
        self._pins(pipe)

    def _start(self):
        b, model = self.build, self.dev.board["model"]
        pins = lambda dev: [p for p in dev.pins]
        facts = {"now": self.now, "main": b.main, "imports": [m for x in imports(b.files) for m in x], "model": self.dev.title, "jetson": self.jetson, "takes": b.takes, "i2c": list(I2C[model]),
                 "pins": {p.code: list(p.can) for p in pins(self.dev) if p.code}, "positions": {str(1 + 2 * i if i < 20 else 2 * i - 38): int(p.code) for i, p in enumerate(DEVICES["RASPBERRY_PI_5"].pins) if p.code},      # the odd side of the header is listed first
                 "cameras": {n: {k: s[k] for k in ("size", "fps")} for n, (_, s) in cameras(self.ckt.data, self.ref).items()}, "ports": [["/dev/ttyACM0", self.ckt.devices[p.ref].title] for p in self.peers[:1]]}
        self.program, self.starts = Process(b.python, {**b.files, "pins.py": b.pins}, facts, b.passed), self.starts + 1
        self._listen_to_it()

    def _end(self, gone=False):
        """The program is over. gone: and nothing holds its pins any more."""
        self.over, self.ended, self.asks = True, not gone, None
        if gone:
            self.mode = dict.fromkeys(self.mode, ("off", "none"))
        self.close()

    def close(self):
        if self.program:
            self.program.close()
            self.program = None

    def _listen_to_it(self):
        """Take in what it says until it asks for something, which it then waits for."""
        self.asks = None
        while self.asks is None:
            try:
                got = self.program.hear()
            except Gone as e:
                self.crashes.append((self.now, str(e)))
                return self._end()
            if got is None:
                self.stuck.append((self.now, self.program.spot))
                return self._end()
            what, op = got[0], got[0]["op"]
            if op == "say":
                for t, text in what["said"]:
                    text = self.program.plain(text)
                    self.kept_said += len(text)
                    if self.kept_said <= MOST_SAID:
                        self.said += [(t, b) for b in text.encode()]
            elif op == "lacks":
                self.lacking.setdefault(what["what"], what["why"])
            elif op == "remark":
                self.remarks += [what["text"]] * (what["text"] not in self.remarks)
            else:
                self.asks = got

    def _work(self, t, pipe):
        """Answer what the program asks for, as long as it is for now."""
        while self.program and self.asks:
            for port, link in self.ports.items():
                link[2] += self._from(link)
            what, blob = self.asks
            due, op = what.get("at"), what["op"]
            if op == "end":
                if due > t + 1e-10:
                    return
                if what["why"]:
                    self.crashes.append((t, f"{self.program.plain(what['why'])}{f', at {what['spot']}' if what['spot'] else ''}"))
                return self._end()
            news = op == "wait" and (self.edges or self.typed or any(x[2] for x in self.ports.values()))
            if not news and (due is None or due > t + 1e-10):
                return
            out, back = {"now": max(t, due) if due is not None and not news else t}, b""
            if op != "wait":
                try:
                    got = getattr(self, f"_do_{op}")(what, blob, t, pipe)
                    if isinstance(got, bytes):
                        back = got
                    else:
                        out["value"] = got
                except Refused as e:
                    out.update(errno=e.args[0], error=e.args[1])
                except CommandError as e:
                    out["error"] = str(e)
            if self.edges:
                out["edges"], self.edges = self.edges, []
            if self.typed:
                out["typed"], self.typed = self.typed, ""
            if heard := {port: x[2].hex() for port, x in self.ports.items() if x[2]}:
                out["heard"] = heard
                for x in self.ports.values():
                    x[2] = b""
            self.program.say(out, back)
            self._listen_to_it()

    # ---- what a program can ask for

    def _do_pin(self, what, blob, t, pipe):
        bit, mode = what["pin"], what["mode"]
        if mode == "pwm":
            old, new = self.pulses.get(bit), Pulses(what["hz"], what["duty"], what["cycles"], t)
            if old and old.hz == new.hz and not what["cycles"]:
                old.duty, old.left = new.duty, math.inf
            else:
                self.pulses[bit] = new
        else:
            self.pulses.pop(bit, None)
            self.high[bit] = what.get("level", 0)
        self.mode[bit] = ("in", what["pull"]) if mode == "in" else ("out", "none")

    def _do_read(self, what, blob, t, pipe):
        return self.levels >> what["pin"] & 1

    def _do_watch(self, what, blob, t, pipe):
        (self.watched.add if what["on"] else self.watched.discard)(what["pin"])

    def _do_i2c(self, what, blob, t, pipe):
        address, sent, chips = what["address"], bytes.fromhex(what["sent"]), self.slaves
        b = self.buses.get(address)
        if b is None or b.pins != I2C[self.dev.board["model"]][str(what["bus"])]:
            self.unheard = 0x80 | address
            raise Refused(NO_ANSWER, "Remote I/O error")
        if sent:
            chips.at[address] = sent[0]
            if not b.plain:
                chips.fill(address, sent[0], sent[1:])
        if not what["want"]:
            return ""
        if b.fill:
            b.fill(chips, t)
        got = chips.registers(address, chips.at[address], what["want"])
        chips.at[address] = chips.at[address] + what["want"] & 255
        return got.hex()

    def _do_open(self, what, blob, t, pipe):
        port = what["port"]
        if port not in WIRED + BY_USB:
            raise Refused(2, "No such file or directory")
        if len(self.peers) != 1:
            self.lacking.setdefault(f"the serial port {port}", "There is no other board with a program in this circuit that could be at its other end" if not self.peers else "There are several boards with a program in this circuit, and nothing says which is at its other end")
            raise Refused(2, "No such file or directory")
        peer = self.peers[0]
        if port in BY_USB:
            self.reopened += [(t, peer.ref)] * peer.port_opened(t, pipe)
        self.remarks += [f"{port} of {self.ref} is taken to go to {peer.ref}. Whether they are joined, and at the same speed, isn't checked."] * (port not in self.ports)
        peer.hear_out()
        self.ports[port] = [peer, len(peer.said), b""]

    def _do_shut(self, what, blob, t, pipe):
        self.ports.pop(what["port"], None)

    def _do_send(self, what, blob, t, pipe):
        self.ports[what["port"]][0].mail += bytes.fromhex(what["data"])

    @staticmethod
    def _from(link) -> bytes:
        peer, n, _ = link
        peer.hear_out()
        link[1] = len(peer.said)
        return bytes(b for _, b in peer.said[n:])

    def _do_picture(self, what, blob, t, pipe):
        on, spec = cameras(self.ckt.data, self.ref)[what["camera"]]
        want, most = what["size"], spec["size"]
        k = min(1.0, most[0] / want[0], most[1] / want[1])
        img = self.eyes.picture(on, spec, [max(1, round(x * k)) for x in want])
        if k < 1:
            import numpy as np
            rows, cols = ((np.arange(n) * have // n) for n, have in ((want[1], img.shape[0]), (want[0], img.shape[1])))
            img = img[rows][:, cols]
        return img.tobytes()

    def _do_encode(self, what, blob, t, pipe):
        import numpy as np
        from ..draw.camera import encoded
        w, h = what["size"]
        return encoded(np.frombuffer(blob, np.uint8).reshape(h, w, 3), what["kind"], what["quality"])

    # ---- its pins

    def _pins(self, pipe):
        powered = self.volts > self.BROWN_OUT
        for bit, name in self.bits.items():
            way, pull = self.mode[bit] if powered else ("off", "none")
            up = self.pulses[bit].high if bit in self.pulses else self.high.get(bit, 0)
            for sign, want in (("^", way == "out" and up), ("_", way == "out" and not up), ("~", way == "in" and pull == "up"), ("!", way == "in" and pull == "down")):
                pipe.set(f"{name}{sign}", float(bool(want)))

    # ---- what there is to say

    def tells(self) -> list[str]:
        ref = self.ref
        out = [f"The program of {ref} got stuck at {fmt(t, 's')}{f', near {spot}' if spot else ''}: it went on for {fmt(float(os.environ.get('ATLAS_PROGRAM_PATIENCE') or PATIENCE), 's')} of real time without using a pin, the clock or the camera. It was ended there, and its pins stayed as they were." for t, spot in self.stuck]
        out += [f"The program of {ref} was cut off at {fmt(t, 's')}, because {why}. A real one takes about half a minute to start again." for t, why in self.cut]
        out += [f"The program of {ref} uses {what}, which Atlas can't simulate." + f" {why}." * bool(why) for what, why in self.lacking.items()]
        out += [f"{other} started again at {fmt(t, 's')}, because {ref} opened its USB port. A real one does that too, and doesn't listen for {fmt(1.0, 's')} after it." for t, other in self.reopened[:3]]
        out += [r + "." * (not r.endswith(".")) for r in self.remarks]
        if self.kept_said > MOST_SAID:
            out.append(f"Only the first {MOST_SAID:,} characters that {ref} printed are kept.")
        if self.starts:
            took = self.build.takes
            out.append(f"The program of {ref} started as soon as it had power; a real {self.dev.title} first takes about half a minute to start up. " + (
                f"What it works out takes no time here, except {in_words([f'{k}, {fmt(v, "s")} each time' for k, v in took.items()])}." if took else "What it works out takes no time here. If it asks an AI model or does other slow work, say how long that takes with set_code_time."))
        if kept := [k for k in self.build.asks_for if k not in self.build.passed]:
            out.append(f"The program of {ref} asks for {in_words(kept)}, which it didn't get here.")
        return out


class Refused(Exception):
    """An error as Linux gives it: its number, and its words."""


def cameras(data: dict, ref: str) -> dict[str, tuple[str, dict]]:
    """The cameras of a board by number: {"0": (the component it is on, what is known of it)}."""
    return {str(s["number"]): (cid, s) for cid, c in data["assembly"]["components"].items() for s in c.get("cameras", ()) if s["board"] == ref}
