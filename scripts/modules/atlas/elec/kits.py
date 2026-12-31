"""What a kind of board needs on this computer: its compiler and uploader, which the Arduino tools install. That happens only when the person asks for it, after they have seen how big it is."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .. import bound
from ..doc import CommandError
from . import programs

HOW = "Install it from the Real board panel, or in the Arduino IDE's Boards Manager"
IDE = "https://www.arduino.cc/en/software"
SPARE = 2e9             # bytes that have to stay free
QUIET = 1200            # s without any progress before it is given up


@dataclass(frozen=True)
class Kit:
    id: str             # as the Arduino tools call it
    version: str        # the one that Atlas was tried with
    name: str
    maker: str
    down: float         # bytes to download
    disk: float         # bytes it takes on this disk in the end, with the downloads, which the Arduino tools keep
    index: str = ""     # where its list of files is, if it isn't Arduino's own


KITS = {k.id: k for k in (
    Kit("arduino:avr", "1.8.8", "Arduino AVR Boards", "Arduino", 73e6, 350e6),
    Kit("esp32:esp32", "3.3.13", "ESP32 boards", "Espressif", 1.23e9, 5.5e9, "https://espressif.github.io/arduino-esp32/package_esp32_index.json"))}


def of(board: dict | None) -> Kit | None:
    """What a board's programs are compiled and put on it with. None if that takes nothing, or nothing that Atlas can install."""
    return named(core_of(board)) if board else None


def core_of(board: dict) -> str:
    return ":".join(board.get("fqbn", "").split(":")[:2])


def named(core: str) -> Kit | None:
    from . import packages
    return packages.kit(core)


def here(kit: Kit) -> bool:
    base = programs._data()
    maker, _, kind = kit.id.partition(":")
    # The boards come last, after all their tools.
    return bool(base) and any((p / "boards.txt").is_file() for p in (base / "packages" / maker / "hardware" / kind).glob("*"))


def size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def offer(kit: Kit) -> str:
    """What the person is asked."""
    return (f"It downloads {size(kit.down)} from {kit.maker} and takes about {size(kit.disk)} on this disk, where {size(_free())} is free. "
            f"{'With a slow connection that can take an hour. ' if kit.down > 2e8 else ''}You can go on working, and stop it at any time.")


def _free() -> float:
    spot = programs._data() or Path.home()
    return shutil.disk_usage(spot).free


def _staging() -> Path | None:
    if own := os.environ.get("ARDUINO_DIRECTORIES_DOWNLOADS"):
        return Path(own) / "packages"
    base = programs._data()
    return base / "staging" / "packages" if base else None


def _bytes(folder: Path | None) -> int:
    try:
        # Windows tells the size of a file that is still being written only when it is asked for that one.
        return sum(os.stat(e.path).st_size for e in os.scandir(folder)) if folder else 0
    except OSError:
        return 0


class Install(threading.Thread):
    """One installation, which ends when Atlas does. The Arduino tools go on where they were when it is asked for again."""

    def __init__(self, kit: Kit, told=lambda: None):
        super().__init__(daemon=True)
        self.kit, self.told, self.state, self.said, self.share = kit, told, "working", "Fetching the list of files", 0.0
        self._end, self._ends = threading.Event(), None

    def stop(self):
        self._end.set()

    def _show(self, **more):
        for k, v in more.items():
            setattr(self, k, v)
        self.told()

    def run(self):
        from . import packages
        try:
            self._call("core", "update-index", *(["--additional-urls", self.kit.index] if self.kit.index else []))
            # A brand can need tools from another brand's list.
            others = [u for u in packages.links().values() if u != self.kit.index and u not in packages.missing().values()]
            more = ["--additional-urls", ",".join([self.kit.index, *others])] if self.kit.index else []
            programs._data.cache_clear()        # the first time, the Arduino tools have just made that folder
            self._show(said="Downloading")
            self._call("core", "install", f"{self.kit.id}@{self.kit.version}", "--skip-post-install", *more, watch=True)
            programs._data.cache_clear()
            if not here(self.kit):
                raise CommandError("the Arduino tools said that it was done, but it isn't there")
            self._show(state="done", said=f"{self.kit.name} are installed.", share=1.0)
        except _Stopped:
            self._show(state="stopped", said="Stopped. What was downloaded is kept for the next time.")
        except (CommandError, OSError) as e:
            self._show(state="failed", said=f"{self.kit.name} couldn't be installed: {e}.")

    def _call(self, *args, watch=False):
        p = subprocess.Popen([str(programs.compiler()), *args, "--no-color"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ends, lines = bound.alone(p), []
        reader = threading.Thread(target=lambda: lines.extend(p.stdout), daemon=True)
        reader.start()
        began, seen, moved = _bytes(_staging()), (0, 0), time.time()
        while p.poll() is None:
            if watch:
                got = _bytes(_staging()) - began
                share = min(max(got, 0) / self.kit.down, 1.0)
                unpacking = any("nstalling" in x for x in lines[-3:])
                if abs(share - self.share) > .002 or unpacking and self.said == "Downloading":
                    self._show(share=share, said="Unpacking" if unpacking else "Downloading")
                if (got, len(lines)) != seen:
                    seen, moved = (got, len(lines)), time.time()
            if self._end.is_set() or time.time() - moved > QUIET:
                ends() if ends else p.kill()
                p.wait()
                if self._end.is_set():
                    raise _Stopped
                raise CommandError("nothing happened any more. Check the internet connection and try again")
            time.sleep(.1)
        reader.join(5)
        if p.returncode:
            raise CommandError(_why([x.strip() for x in lines if x.strip()]))


class Lists(Install):
    """Fetching the lists that say which boards the other brands have."""

    def __init__(self, wanted: dict[str, str], told=lambda: None):
        super().__init__(Kit("", "", "The lists of boards", "the brands", 1.0, 0), told)
        self.wanted, self.said = wanted, "Fetching the lists"

    def run(self):
        from . import packages
        lost = {}
        try:
            for i, (name, url) in enumerate(self.wanted.items()):
                self._show(share=i / len(self.wanted))
                try:
                    self._call("core", "update-index", "--additional-urls", url)
                except CommandError as e:
                    lost[name] = str(e)
                programs._data.cache_clear()
            lost |= {name: "no list came" for name in packages.missing() if name in self.wanted and name not in lost}
            if len(lost) == len(self.wanted):
                raise CommandError(next(iter(lost.values())))
            self._show(state="done", said="The boards of more brands are in Parts now." + (f" No list came from {', '.join(lost)}." if lost else ""), share=1.0)
        except _Stopped:
            self._show(state="stopped", said="Stopped.")
        except (CommandError, OSError) as e:
            self._show(state="failed", said=f"The lists couldn't be fetched: {e}.")


class _Stopped(Exception):
    pass


def _why(lines: list[str]) -> str:
    last, low = lines[-1][-300:] if lines else "", " ".join(lines[-3:]).lower()
    if any(w in low for w in ("no such host", "connection", "timeout", "dial tcp", "tls", "network")):
        return "the files couldn't be downloaded. Check the internet connection and try again"
    if "no space" in low or "not enough space" in low:
        return "the disk is full"
    return f"the Arduino tools said: {last.rstrip('.')}" if last else "the Arduino tools gave no reason"


now: Install | None = None


def busy() -> bool:
    return now is not None and now.state == "working"


def ready(kit: Kit):
    """Refuse what can't be installed now."""
    if programs.compiler() is None:
        raise CommandError(f"the Arduino tools aren't on this computer. Install the Arduino IDE from {IDE} and open it once. It holds what Colosseum installs the rest with")
    if busy():
        raise CommandError(f"{now.kit.name} are still being installed")
    if (free := _free()) < kit.disk + SPARE:
        raise CommandError(f"{kit.name} need about {size(kit.disk)}, and {size(SPARE)} has to stay free, but only {size(free)} is free on this disk. Make room first")


def offer_lists(wanted: dict[str, str]) -> str:
    from . import packages
    return f"It downloads the lists of boards of {', '.join(wanted)}, {size(packages.LISTS_SIZE)} at most. What a board needs is only downloaded when you choose that board."


def fetch(wanted: dict[str, str], told=lambda: None) -> Install:
    """Begin to fetch lists of boards. Only for when the person asked for it."""
    global now
    ready(Kit("", "", "The lists of boards", "", 0, 1e7))
    now = Lists(wanted, told)
    now.start()
    return now


def install(kit: Kit, told=lambda: None) -> Install:
    """Begin to install. Only for when the person said yes to offer()."""
    global now
    ready(kit)
    now = Install(kit, told)
    now.start()
    return now
