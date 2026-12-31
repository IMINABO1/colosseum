"""Real Raspberry Pi and Jetson boards on the network: connecting to one once, putting a program on it, and reading what that prints. All of it goes through the SSH program that Windows has, with a key of Atlas's own.

The password is typed in a window of that program. Atlas never sees it."""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .. import bound
from ..doc import CommandError
from . import pi, plugged, programs
from .library import in_words
from .plugged import Gone, Line, Plug

KEEPER = Path(__file__).resolve().parents[1] / "onboard" / "keeper.py"
LOADER = "python3 -u -c 'import sys; SOURCE = sys.stdin.buffer.read(int(sys.stdin.buffer.readline())); exec(SOURCE)'"
KEY, KNOWN = "atlas_boards", "atlas_known_hosts"
HOST, USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*"), re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
QUICK, SLOW = 2.0, 40.0     # s to wait for a board that may not be there, and for an answer of one that is
OFF = .05                   # s that the start of a program can be off: the clock of the board is only known through the network
TYPING = 600                # s for typing the password
WINDOW = {"creationflags": getattr(subprocess, "CREATE_NEW_CONSOLE", 0)}
APT = {"cv2": "python3-opencv", "PIL": "python3-pil", "serial": "python3-serial", "yaml": "python3-yaml", "RPi": "python3-rpi-lgpio", "smbus": "python3-smbus", "smbus2": "python3-smbus2", "usb": "python3-usb",
       **{m: f"python3-{m}" for m in ("gpiozero", "lgpio", "picamera2", "spidev", "numpy", "scipy", "requests", "flask", "pygame", "matplotlib", "pandas")}}      # what Raspberry Pi OS and Ubuntu call them


class Stranger(Gone):
    """The board and Atlas don't know each other yet."""


# ---- the boards that were connected

def _list() -> Path:
    return pi.home() / "network_boards.json"


def boards() -> list[dict]:
    try:
        return json.loads(_list().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _keep(rows: list[dict]):
    _list().parent.mkdir(parents=True, exist_ok=True)
    new = _list().with_suffix(".new")
    new.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    os.replace(new, _list())


def port_of(user: str, host: str, port: int = 22) -> str:
    return f"ssh:{user}@{host}" + (f":{port}" if port != 22 else "")


def split(port: str) -> tuple[str, str, int]:
    """The user, the address and the door number in what port_of gives."""
    m = re.fullmatch(rf"ssh:({USER.pattern})@({HOST.pattern})(?::(\d+))?", port)
    if m is None:
        raise CommandError(f"{port!r} isn't the address of a board on the network")
    return m[1], m[2], int(m[3] or 22)


def plug_of(row: dict) -> Plug:
    return Plug(row["port"], "", row.get("model") or "", "SSH" if row.get("model") else "0000", row.get("serial", ""))


def there(host: str, port: int = 22, wait: float = 5) -> str:
    """Why a board can't be reached, or nothing if it can. Finding out can take longer than wait, so that is done aside."""
    said = []

    def work():
        try:
            socket.create_connection((host, port), wait).close()
            said.append("")
        except socket.gaierror:
            said.append(f"nothing called {host} was found on the network. Check that the board is on and in the same network as this computer. Its number works too: hostname -I shows it on the board")
        except ConnectionRefusedError:
            said.append(f"{host} is there, but doesn't let anyone in over SSH. Switch that on at the board: on a Raspberry Pi in sudo raspi-config, under Interface Options, and on a Jetson by finishing its first setup")
        except OSError:
            said.append(f"{host} doesn't answer. Check that the board is on, has finished starting and is in the same network as this computer")
    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(wait + 3)
    return said[0] if said else f"{host} doesn't answer. Check that the board is on, has finished starting and is in the same network as this computer"


def found() -> list[Plug]:
    """The boards that were connected before and can be reached now."""
    rows, up = boards(), {}

    def look(row):
        _, host, port = split(row["port"])
        up[row["port"]] = not there(host, port, QUICK)
    ts = [threading.Thread(target=look, args=(row,), daemon=True) for row in rows]
    for t in ts:
        t.start()
    for t in ts:
        t.join(QUICK + 4)
    return [plug_of(row) for row in rows if up.get(row["port"])]


def forget(port: str):
    """Leave a board off the list, with the key by which it was known."""
    _, host, number = split(port)
    _keep([r for r in boards() if r["port"] != port])
    if (_ssh_folder() / KNOWN).is_file():
        subprocess.run([str(_tool("ssh-keygen")), "-R", host if number == 22 else f"[{host}]:{number}", "-f", str(_ssh_folder() / KNOWN)], stdin=subprocess.DEVNULL, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


# ---- SSH

def _ssh_folder() -> Path:
    return Path(os.environ.get("ATLAS_SSH") or Path.home() / ".ssh")


def _tool(name: str) -> Path:
    own = Path(os.environ.get("SYSTEMROOT", "C:/Windows")) / "System32/OpenSSH" / f"{name}.exe"
    exe = own if own.is_file() else shutil.which(name)
    if not exe:
        raise CommandError("boards on the network are reached with SSH, which this computer doesn't have. In Windows, add the optional feature OpenSSH Client")
    return Path(exe)


def _key() -> str:
    """The public half of Atlas's own key, which is made the first time."""
    f = _ssh_folder() / KEY
    if not f.is_file():
        f.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([str(_tool("ssh-keygen")), "-q", "-t", "ed25519", "-N", "", "-C", "atlas", "-f", str(f)], stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode or not f.is_file():
            raise CommandError(f"the key for boards on the network couldn't be made: {(r.stderr or r.stdout).strip()[-200:]}")
    return " ".join(f.with_name(f"{KEY}.pub").read_text(encoding="ascii").split()[:2])


def _call(user: str, host: str, port: int, command: str, typed=False) -> list[str]:
    """The SSH program with this to do. typed: the person may be asked for the password, and a board that is new here is taken on."""
    known = f'UserKnownHostsFile="{(_ssh_folder() / KNOWN).as_posix()}"'
    how = ["PreferredAuthentications=keyboard-interactive,password", "PubkeyAuthentication=no", "StrictHostKeyChecking=accept-new", "NumberOfPasswordPrompts=3"] if typed else ["BatchMode=yes", "PreferredAuthentications=publickey", "IdentitiesOnly=yes", "StrictHostKeyChecking=yes"]
    # The person's own settings for SSH are left out, so that it is the same on every computer.
    return [str(_tool("ssh")), "-F", "none", "-T", "-p", str(port), "-l", user, *([] if typed else ["-i", str(_ssh_folder() / KEY)]),
            *(x for o in (known, "UpdateHostKeys=no", "LogLevel=ERROR", "ConnectTimeout=8", "ServerAliveInterval=3", "ServerAliveCountMax=4", *how) for x in ("-o", o)), host, command]


def _why(said: str, host: str) -> str:
    low = said.lower()
    if "identification has changed" in low or "host key verification failed" in low or "host key is known" in low:
        return f"{host} doesn't have the key that it had when you connected it, so it may be another board. If you set it up anew, forget it here and connect it again"
    if "permission denied" in low:
        return f"{host} doesn't let Colosseum in any more. Connect it again"
    if "unprotected private key" in low or "bad permissions" in low:
        return f"other people on this computer can read the key {_ssh_folder() / KEY}, so SSH refuses it. Delete it and connect the board again"
    if "python3" in low and "not found" in low:
        return f"{host} has no Python, which Colosseum needs there. Install it on the board: sudo apt install python3"
    if any(w in low for w in ("resolve", "refused", "timed out", "unreachable", "no route")):
        return there(host) or f"{host} doesn't answer. Try again"
    return f"{host} can't be used: {' '.join(said.split())[-300:] or 'the connection ended at once'}"


# ---- connecting one for the first time

def connect(user: str, host: str, port: int = 22, tell=lambda text: None) -> Plug:
    """Get to know a board. If it doesn't have Atlas's key yet, a window asks the person for its password once. tell: what is going on, in words."""
    user, host = user.strip(), host.strip()
    if not HOST.fullmatch(host):
        raise CommandError(f"{host or 'nothing'!r} can't be the address of a board. It is a name such as raspberrypi.local, or a number such as 192.168.1.20")
    if not USER.fullmatch(user):
        raise CommandError(f"{user or 'nothing'!r} can't be a user name on the board. It is the one you chose when you set the board up")
    tell(f"Looking for {host}")
    if why := there(host, port):
        raise CommandError(why)
    where, public = port_of(user, host, port), _key()
    if where not in {r["port"] for r in boards()}:
        forget(where)       # one that had this address before
    try:
        line = _Remote(where)
    except Stranger:
        tell(f"Type the password of {user} in the window that has opened")
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2]), "PYTHONIOENCODING": "utf-8"}
        from ..agent.providers import python_exe
        p = bound.to_me(subprocess.Popen([python_exe() or sys.executable, "-m", "atlas.elec.remote", user, host, str(port), public], env=env, **WINDOW))
        try:
            code = p.wait(TYPING)
        except subprocess.TimeoutExpired:
            p.kill()
            raise CommandError("nobody typed the password") from None
        if code:
            raise CommandError(f"{host} wasn't connected. The window said why" if code == 1 else "the window for the password was closed, so the board wasn't connected") from None
        line = _Remote(where)
    facts = line.facts
    line.close()
    row = {"port": where, "model": facts["model"], "serial": facts["serial"], "since": time.time()}
    _keep([*(r for r in boards() if r["port"] != where), row])
    return plug_of(row)


def _window(user: str, host: str, port: str, public: str) -> int:
    """What the window for the password does."""
    print(f"\n  This connects Colosseum to your board {host}.\n\n  Type the password of {user} on that board and press Enter. Nothing shows while you type.\n  Colosseum doesn't see it. The board then remembers this computer, so it is asked for only once.\n")
    line = f"restrict {public} atlas"
    add = f"umask 077; mkdir -p ~/.ssh && {{ grep -qsF '{public}' ~/.ssh/authorized_keys || printf '\\n%s\\n' '{line}' >> ~/.ssh/authorized_keys; }}"
    code = subprocess.run(_call(user, host, int(port), add, typed=True)).returncode
    if code:
        print(f"\n  That didn't work, so {host} isn't connected. Check the user name and the password, then connect it again from Colosseum.")
        try:
            input("  Press Enter to close this window. ")
        except EOFError:
            pass
    return int(bool(code))


# ---- the line to one

class _Remote(Line):
    """To the keeper on a board, which holds the design's program there."""
    far = True

    def __init__(self, port: str, speed: int = 0, way=None, boot: int = 0):
        super().__init__(port, speed, plugged.Way("a computer", "ssh", "", ()), boot)

    def _open(self):
        self.user, self.host, number = split(self.port)
        self.said, self.inbox, self.asked, self.notes = tempfile.TemporaryFile(), queue.Queue(), 0, []
        self.heard, self.began, self.running, self.known, self.held = 0.0, 0.0, None, {}, []
        self.p = bound.to_me(subprocess.Popen(_call(self.user, self.host, number, LOADER), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.said, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
        threading.Thread(target=self._listen, daemon=True).start()
        try:
            source = KEEPER.read_bytes()
            self._put(b"%d\n" % len(source) + source)
            self.facts = self._until("hello")
            self._clock()
        except BaseException:
            self.close()
            raise

    def _listen(self):
        try:
            for raw in self.p.stdout:
                self.inbox.put((time.perf_counter(), json.loads(raw)))
        except (OSError, ValueError):
            pass
        self.inbox.put(None)

    def _put(self, data: bytes):
        try:
            self.p.stdin.write(data)
            self.p.stdin.flush()
        except OSError:
            self._lost()

    def _lost(self):
        self.p.wait()
        self.said.seek(0)
        said = self.said.read().decode("utf-8", "replace")
        if hasattr(self, "facts"):
            raise Gone(f"the connection to {self.host} was lost. A program that runs on the board goes on")
        low = said.lower()
        raise (Stranger if "has changed" not in low and ("permission denied" in low or "host key is known" in low) else Gone)(_why(said, self.host))

    def _next(self, wait: float):
        """The next thing it said, or None if that takes longer than wait."""
        if self.held:
            return self.held.pop(0)
        try:
            got = self.inbox.get(timeout=wait) if wait > 0 else self.inbox.get_nowait()
        except queue.Empty:
            return None
        if got is None:
            self.inbox.put(None)
            self._lost()
        return got

    def _until(self, key: str, value=None) -> dict:
        """Wait for one answer. What comes before it is held for later."""
        end, before = time.perf_counter() + SLOW, []
        while (left := end - time.perf_counter()) > 0:
            if (got := self._next(left)) is None:
                continue
            if key in got[1] and value in (None, got[1][key]):
                self.came, self.held = got[0], before + self.held
                return got[1]
            before.append(got)
        raise Gone(f"{self.host} doesn't answer any more")

    def ask(self, do: str, **more) -> dict:
        self.asked += 1
        self._put(json.dumps({"id": self.asked, "do": do, **more}).encode() + b"\n")
        got = self._until("id", self.asked)
        if "error" in got:
            raise CommandError(got["error"])
        return got

    def _clock(self):
        """Find how the board's clock runs beside this computer's, from the quickest of a few answers."""
        tries = []
        for _ in range(5):
            at = time.perf_counter()
            there_ = self.ask("clock")["clock"]
            tries.append((self.came - at, (self.came + at) / 2 - there_))
        self.lag, self.ahead = min(tries)

    def follow(self):
        """Have what the program prints come here, beginning with the last of what it printed before."""
        self.ask("follow")
        end = time.perf_counter() + SLOW
        while self.running is None and time.perf_counter() < end:
            self._take(self._next(.2))

    def _take(self, got):
        """Take in one message. Returns what the program printed, if it is that."""
        if got is None:
            return b""
        m = got[1]
        if "got" in m:
            self.heard = m["t"] + self.ahead
            return m["got"].encode()
        if "note" in m:
            self.notes.append((m["note"], time.perf_counter()))
        elif "runs" in m:
            self.running, self.known = m["runs"], m
            if "began" in m:
                self.began = m["began"] + self.ahead
            if not m["runs"]:
                self.notes.append((_ended(m), m["ended"] + self.ahead) if "ended" in m else ("No program from Colosseum is running on it", time.perf_counter()))
        return b""

    def _read(self, wait=0.0) -> bytes:
        self.heard = 0.0
        return self._take(self._next(wait))

    def news(self) -> list[tuple[str, float]]:
        out, self.notes = self.notes, []
        return out

    def begin(self) -> tuple[float, float]:
        how = self.ask("start")["how"]
        self.notes, self.running, self.held = [], None, []      # those were the last words of the one before
        end = time.perf_counter() + SLOW
        while self.running is None and time.perf_counter() < end:
            self._take(self._next(.2))
        if how == "SIGKILL":
            self.notes.append((KILLED, time.perf_counter()))
        return self.began or time.perf_counter(), OFF + self.lag

    def restart(self) -> float:
        return self.begin()[0]

    def end(self) -> str:
        """End the program. Returns what there is to say about that."""
        how = self.ask("stop")["how"]
        return KILLED if how == "SIGKILL" else "" if how else "No program from Colosseum was running on it"

    def speed(self, baud: int):
        pass

    def write(self, data: bytes):
        self.asked += 1
        self._put(json.dumps({"id": self.asked, "do": "type", "text": data.decode("utf-8", "replace")}).encode() + b"\n")
        if self.running is False:
            self.notes.append(("Nothing was sent, because no program is running on it", time.perf_counter()))

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(1)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.said.close()


KILLED = "The program didn't end when it was asked to, so it was cut off. Pins that it had switched on can still be on: switch off the power of motors before you go near"


def _ended(m: dict) -> str:
    code, how = m["code"], m.get("how")
    if how:
        return "The program was ended, in the way that Ctrl+C does" if how == "SIGINT" else "The program was ended"
    if code == 0:
        return "The program came to its end"
    if code < 0:
        return f"The program was cut off by the board itself (signal {-code})" + (", which happens when it runs out of memory" if code == -9 else "")
    return f"The program ended with an error (code {code})"


# ---- putting a program on it

def fits(title: str, plug: Plug) -> str:
    """Refuse a board of another kind than the design's. Returns what there is to say about one that is nearly the same."""
    if not plug.title:
        return ""
    jetson = "Jetson" in title
    if jetson != ("Jetson" in plug.title) or not jetson and "Raspberry Pi" not in plug.title:
        raise CommandError(f"the program is for a {title}, and the board at {plug.port.removeprefix('ssh:')} is a {plug.title}")
    known = re.match(r"Raspberry Pi \w+|.*?Jetson Orin Nano", title)
    return "" if known is None or known[0].replace("NVIDIA ", "") in plug.title else f"This is a {plug.title}, and the design has a {title}. The pins have the same names, but Colosseum checked the limits of the other one"


def put(b: programs.Build, title: str, mark: str, plug: Plug) -> list[str]:
    """Put a program on a board in the place of the one from before, which is ended. It isn't started yet. Returns what there is to say about it."""
    from .. import consent
    said = [fits(title, plug)]
    must, _ = pi.imports(b.files)
    line = _Remote(plug.port)
    try:
        got = line.ask("put", files={**b.files, "pins.py": b.pins}, main=b.main, needs=must, ref=b.ref, mark=mark, asks_for=consent.settings(b.files))
    finally:
        line.close()
    if lacks := got["lacks"]:
        raise CommandError(missing(b.ref, lacks))
    said += [f"{name} on the board had been changed there, so that one was kept as {spare}" for name, spare in got["kept"]]
    if got["how"] == "SIGKILL":
        said.append(KILLED)
    if got["unset"]:
        said.append(f"The program looks up {in_words(got['unset'])}, which the board doesn't have. Write {got['unset'][0]}=… in the file ~/atlas_program/settings.env on the board, a line for each, and restart it")
    return [s for s in said if s]


def missing(ref: str, lacks: list[str]) -> str:
    """How to get what a program needs onto the board, where Atlas installs nothing."""
    ready, rest = [APT[m] for m in lacks if m in APT], [pi.PIP.get(m, m) for m in lacks if m not in APT]
    how = [f"sudo apt install {' '.join(ready)}"] if ready else []
    if rest:
        how.append(f"python3 -m venv --system-site-packages ~/atlas_program/venv && ~/atlas_program/venv/bin/pip install {' '.join(rest)}")
    return f"the program of {ref} needs {in_words(lacks)}, which the board doesn't have, so it keeps the program it had. Run this on the board: {' && '.join(how)}"


if __name__ == "__main__":
    sys.exit(_window(*sys.argv[1:]))
