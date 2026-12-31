"""The real board on the desk: one program of its own holds the line to it, puts the design's program on it, runs the code tests on it, writes down all it prints, and passes on what is sent.

Whatever acts on the board is started by the person, from the window. The assistant can only ask, and waits for their answer.
"""
from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import code_tests, jobs, runs, toolchain, units
from .doc import CommandError, Design
from .elec import esp, plugged, programs, remote, support
from .elec.circuit import Circuit
from .elec.firmware import board_of
from .elec.library import fmt, props_of
from .elec.live import SERIAL
from .elec.plugged import LATE, Gone, Line, Plug

KEEP = 20               # records of what a board printed
MOST = 20_000_000       # bytes in one of them
HANDS = 900             # s to wait for the person to do something, or to answer
RESET = re.compile(r"\brst:0x([0-9a-f]+)", re.I)             # what an ESP32 prints whenever it starts, with why
WHY = {**esp.RESETS, 1: "its power had been off, or its EN button was pressed", 3: "its program asked for that, or had crashed", 12: "its program asked for that, or had crashed", 15: "its supply voltage dropped too low"}
CRASH = re.compile(r"Guru Meditation Error|\bBacktrace:|abort\(\) was called|assert failed|Brownout detector|Stack smashing|CORRUPT HEAP|Hard ?Fault|Traceback \(most recent call last\)", re.I)
FREE = ("listen", "stop")                                   # what the assistant may do without asking
CAME = {"passed": "passed", "failed": "did not pass", "unsure": "can't be told", "partial": "is incomplete, because not every check can be made"}
ACTS = ("upload", "test", "restart", "send", "end")         # what only the person can say yes to


# ---- the files

def _folder(root) -> Path:
    return Path(root) / ".atlas" / "bench"


def _read(f: Path, default=None):
    got = jobs._read(f)
    return default if got is None else got


def _write(f: Path, value, patience: float = 1.0):
    f.parent.mkdir(parents=True, exist_ok=True)
    jobs._write(f, value, patience)


def _me() -> dict:
    import psutil
    return {"pid": os.getpid(), "born": psutil.Process().create_time()}


def now(root) -> dict:
    """What the program that holds the line is doing. state is compiling, uploading, testing, driving, listening or ended."""
    j = _read(_folder(root) / "now.json", {"state": "ended", "said": "", "record": 0})
    if j["state"] != "ended" and not jobs._alive(j) and (j2 := _read(_folder(root) / "now.json", j)) and j2["state"] != "ended":
        return {**j2, "state": "ended", "said": "It ended without an answer.", "wrong": True, "wants": ""}
    return j


def tell(root, do: str, **more):
    """Pass something on to the program that holds the line."""
    if now(root)["state"] == "ended":
        raise CommandError("nothing is listening to a board. Listen to it first")
    with open(_folder(root) / "inbox.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"do": do, **more}) + "\n")


def start(root, job: dict, python: str | None = None, parent: int = 0, wait: float = 6):
    """Begin with a board, in a program of its own. job: ref, port, speed or 0 for the program's own, upload, tests: names or None. It ends with the program whose number is parent."""
    stop(root)
    f = _folder(root)
    f.mkdir(parents=True, exist_ok=True)
    (f / "inbox.jsonl").write_text("", encoding="utf-8")
    _write(f / "now.json", {**_me(), "state": "starting", "said": "", "record": 0, "ref": job.get("ref", ""), "port": job.get("port", ""), "wants": "", "drives": bool(job.get("drive"))})
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8"}
    p = subprocess.Popen([python or sys.executable, "-m", "atlas.bench", str(root)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    p.stdin.write(json.dumps({**job, "parent": parent}).encode())
    p.stdin.close()
    end = time.time() + wait
    while time.time() < end and _read(f / "now.json", {}).get("pid") == os.getpid():
        if p.poll() is not None:
            _write(f / "now.json", {"state": "ended", "said": "It couldn't be started.", "wrong": True, "record": 0, "wants": ""})
            break
        time.sleep(.03)


def stop(root, wait: float = 4):
    """Let go of the line."""
    import psutil
    if (j := now(root))["state"] == "ended":
        return
    if j["state"] != "uploading":       # a board that is cut off halfway has no program that works, so that is always finished
        wait = min(wait, 4)
    else:
        wait = 190
    tell(root, "stop")
    end = time.time() + wait
    while time.time() < end:
        if now(root)["state"] == "ended":
            return
        time.sleep(.03)
    if j.get("pid") != os.getpid():
        try:
            psutil.Process(j["pid"]).kill()
        except psutil.Error:
            pass
    _write(_folder(root) / "now.json", {**j, "state": "ended", "said": "Stopped.", "wants": ""})


# ---- the record of what was printed

def records(root) -> list[int]:
    return sorted(int(f.stem) for f in _folder(root).glob("[0-9]*.jsonl") if f.stem.isdigit())


@dataclass
class Row:
    t: float            # s since the board's program began, or since listening began
    kind: str           # got, sent or note
    text: str
    open: bool = False      # the end of the line hasn't come yet


class Record:
    """A record as lines, which grows while it is written."""

    def __init__(self, root, n: int):
        self.path, self.n, self.rows, self.about, self._at, self._rest, self._zero = _folder(root) / f"{n:05d}.jsonl", n, [], {}, 0, b"", 0.0

    def more(self) -> bool:
        """Read what was added. Whether there was anything."""
        try:
            with open(self.path, "rb") as f:
                f.seek(self._at)
                new = f.read()
        except OSError:
            return False
        self._at += len(new)
        *whole, self._rest = (self._rest + new).split(b"\n")
        for raw in whole:
            self._add(json.loads(raw))
        return bool(whole)

    def _add(self, e: dict):
        if "begun" in e:
            self.about, self._zero = e, e["begun"]
            return
        if "zero" in e:
            self._zero = e["zero"]
        t = e["t"] - self._zero
        if "note" in e or "sent" in e:
            if self.rows and self.rows[-1].open:
                self.rows[-1].open = False
            kind = "note" if "note" in e else "sent"
            self.rows.append(Row(t, kind, e[kind]))
            return
        for i, piece in enumerate(e["got"].split("\n")):
            last = self.rows[-1] if self.rows and self.rows[-1].open else None
            if i:
                if last is None:
                    self.rows.append(Row(t, "got", ""))
                else:
                    last.open, last.text = False, last.text.rstrip("\r")
            if piece:
                last = self.rows[-1] if self.rows and self.rows[-1].open else None
                if last:
                    last.text += piece
                else:
                    self.rows.append(Row(t, "got", piece, True))

    def words(self, last: int = 0) -> str:
        return "\n".join(said(r) for r in (self.rows[-last:] if last else self.rows))


def said(r: Row) -> str:
    if r.kind == "note":
        return f"--- {r.text}"
    return f"{r.t:10.3f} s  {'> ' if r.kind == 'sent' else ''}{r.text}"


def record(root, n: int = 0) -> Record | None:
    """A kept record, the last one for 0."""
    have = records(root)
    if not have or n and n not in have:
        return None
    r = Record(root, n or have[-1])
    r.more()
    return r


# ---- which program is on a board

def _known(root) -> dict:
    return _read(_folder(root) / "on.json", {})


def on_it(root, data: dict, plug: Plug) -> str:
    """What Atlas knows of the program on a board, which is only what it put there itself."""
    if (k := _known(root).get(plug.key)) is None:
        return "Colosseum hasn't put a program on it from this design"
    when = time.strftime("%d %b %H:%M", time.localtime(k["when"]))
    said = f"It has the program of {k['ref']}, put on it {when}"
    if _mark(programs.of(data).get(k["ref"], {})) != k["files"]:
        return f"{said}. The program has changed since"
    if "pins" not in k:
        return f"{said}. Which pins it was compiled for wasn't kept, so put it on again to be sure"
    return said + ("" if _pins(Circuit(data), k["ref"]) == k["pins"] else ". Its pins have changed since, so put it on again")


def _mark(files: dict) -> str:
    return hashlib.sha1(json.dumps(sorted(files.items())).encode()).hexdigest()[:16]


def _pins(ckt: Circuit, ref: str) -> str:
    """Changes when a program would be compiled for other pins or another board. The remarks in the pins file don't count."""
    if board_of(ckt.devices.get(ref)) is None:
        return ""
    lines = [line.partition("//")[0].rstrip() for line in programs.pins_of(ckt, ref).splitlines()]
    return _mark({"pins": "\n".join(lines), "board": board_of(ckt.devices[ref]).get("fqbn") or ckt.devices[ref].title})


def able(ckt: Circuit) -> list[str]:
    """The boards of the design whose program can be put on a real one."""
    return [r for r in programs.of(ckt.data) if support.loads(board_of(ckt.devices.get(r)))]


def unable(ckt: Circuit) -> list[str]:
    """The others that have a program, and how the person gets it onto theirs."""
    code = [r for r in programs.of(ckt.data) if board_of(ckt.devices.get(r))]
    return [support.yourself(r, ckt.devices[r].title) for r in code if r not in able(ckt)]


def chosen(data: dict, ref: str = "") -> str:
    ckt = Circuit(data)
    can = able(ckt)
    if ref in can:
        return ref
    if ref:
        code = programs.of(data)
        raise CommandError(f"there is no {ref} in the design" if ref not in ckt.symbols else f"{ref} has no program" if ref not in code else f"Colosseum can put programs on {plugged.ABLE} so far, and {ref} isn't one")
    if len(can) != 1:
        raise CommandError(f"several boards have a program: {', '.join(can)}. Say which one it is" if can else f"nothing in this design has a program for {plugged.ABLE}")
    return can[0]


# ---- tests on the real board

def steps(plan: code_tests.Plan) -> list[tuple[float, str, object]]:
    """What a test does, in order: at each moment first its checks, then what is set, then what is sent."""
    out = [(c.at, 0, "check", c) for c in plan.checks]
    for key, rows in plan.drive.items():
        for t, value in rows:
            out.append((t, 2, "send", (key.removesuffix("." + SERIAL), value)) if key.endswith("." + SERIAL) else (t, 1, "set", (key, value)))
    return [(t, kind, what) for t, _, kind, what in sorted(out, key=lambda x: x[:2])]


def unseen(c: code_tests.Check, ref: str) -> str:
    """Why a check can't be made on a real board, or nothing if it can."""
    if c.kind == "printed" or c.what.startswith("told("):
        about = c.what if c.kind == "printed" else c.what[5:].partition(",")[0].strip()
        return "" if about == ref else f"{about} isn't the board on this line"
    if c.kind == "level" or c.what.partition("(")[0] in code_tests.PULSES:
        return "nothing measures this pin. Have the program print what it does to check it here"
    what = c.what.partition("(")[0]
    if what in ("V", "I", "P", "charge") or c.unit in ("V", "A", "W"):
        return f"nothing measures {({'I': 'a current', 'P': 'the power', 'charge': 'the charge of a battery'}).get(what, 'a voltage')} here"
    return "nothing measures how the parts move"


def fit(data: dict, name: str, ref: str) -> tuple[code_tests.Plan, list[code_tests.Check]]:
    """A test, and which of its checks can be made on a real board. Refuses one that can't be run there."""
    plan = code_tests.parse(code_tests.of(data)[name]["test"], data)
    can = [c for c in plan.checks if not unseen(c, ref)]
    if not can:
        why = list(dict.fromkeys(unseen(c, ref).partition(".")[0] for c in plan.checks))
        raise CommandError(f"it checks nothing that can be seen on a real board: {'; '.join(why)}")
    other = next((what[0] for _, kind, what in steps(plan) if kind == "send" and what[0] != ref), None)
    if other:
        raise CommandError(f"it sends something to {other}, which isn't the board on this line")
    return plan, can


def drawn(ckt: Circuit, ref: str):
    """How a switch, knob or supply stands in the design, as a test would set it. None for other parts."""
    dev = ckt.devices.get(ref)
    m = next((m for m in dev.model if m[0] in ("SW", "POT", "V")), None) if dev else None
    if m is None:
        return None
    named = m[5 if m[0] == "POT" else 3]
    value = props_of(dev, ckt.symbols[ref])[named[1:]] if str(named).startswith("$") else named
    return ("closed" if value else "open") if m[0] == "SW" else float(value)


def at_first(data: dict, ckt: Circuit, plan: code_tests.Plan, stands: dict) -> list[tuple[str, object]]:
    """How everything that is set by hand must stand when a test begins: as the test says, or else as in the design, which is how the simulation begins."""
    turned = {r for j in data["assembly"]["joints"].values() for r in j.get("wired", {})}
    wired = lambda r: any(len(ckt.pins_on(ckt.net_of[f"{r}.{p.name}"])) > 1 for p in ckt.devices[r].pins)
    out = {r: v for r, dev in ckt.devices.items() if dev and r not in turned and wired(r) and (v := drawn(ckt, r)) is not None and (r in stands or not any(m[0] == "V" for m in dev.model))}
    out |= {key: value for t, kind, w in steps(plan) if kind == "set" and t == 0 for key, value in [w]}
    return list(out.items())


def asked(ref: str, value, unit: str = "") -> str:
    """What the person has to do for a test."""
    if isinstance(value, str):
        return f"{ref} {value}"
    return f"{ref} to {fmt(value, 'V')}" if unit == "V" else f"{ref} to {value * 100:.0f}%"


class Heard:
    """What a board printed, to be judged like a simulation."""

    def __init__(self, ref: str, lines: list, seconds: float):
        self.more, self.seconds = {"told": {ref: lines}}, seconds

    def line(self, what: str) -> runs.Line:
        m = re.fullmatch(r"told\s*\(\s*(\w+)\s*,(.+)\)", what)
        return runs.told_line(self.more["told"].get(m[1]), m[1], m[2].strip().strip("'\""), self.seconds, "on the board")


# ---- holding the line

class Stopped(Exception):
    pass


@dataclass
class Heart:
    """The program that holds the line."""
    root: Path
    job: dict
    plug: Plug | None = None
    line: Line | None = None
    out: object = None
    n: int = 0
    size: int = 0
    zero: float = 0.0           # when the board's program began, by time.perf_counter
    speed: int = 9600
    greets: list = field(default_factory=list)
    met: bool = False           # whether a greeting has come since the last start
    row: str = ""               # the line that is coming in
    since: float = 0.0
    lines: list = field(default_factory=list)       # [when its first byte came, text, whether it has ended], since the start
    odd: list = field(default_factory=lambda: [0, 0])       # characters that can't be read, and all of them
    falls: list = field(default_factory=list)       # restarts nobody asked for, and crash reports: [when, words]
    due: bool = False           # whether the next start that an ESP32 tells of is one that was asked for
    state: dict = field(default_factory=dict)
    untold: bool = False        # whether the state couldn't be written, because another program had its file open
    box: int = 0
    looked: float = 0.0
    remarks: list = field(default_factory=list)     # what there is to say about the upload
    done: str = ""              # the person's answer to what was wanted of them

    def __post_init__(self):
        self.wall = time.time() - time.perf_counter()
        self.text = codecs.getincrementaldecoder("utf-8")("replace")
        self.folder = _folder(self.root)
        self.state = {**_me(), "state": "starting", "said": "", "wants": "", "record": 0, "ref": self.job.get("ref", ""), "port": self.job.get("port", ""), "begun": time.time()}

    def show(self, patience: float = 1.0, **more):
        """Tell the window how it stands. A locked file is no reason to leave the board, so hear() tries that again. But stop() must know of an upload before it begins, and that it has ended."""
        self.state.update(more)
        must = self.state["state"] in ("uploading", "ended")
        try:
            _write(self.folder / "now.json", self.state, 10.0 if must else patience)
            self.untold = False
        except CommandError:
            if must:
                raise
            self.untold = True

    # the record

    def begin_record(self):
        self.n = max(records(self.root), default=0) + 1
        for old in records(self.root)[:-KEEP + 1]:
            (self.folder / f"{old:05d}.jsonl").unlink(missing_ok=True)
        if self.out:
            self.out.close()
        self.out, self.size = open(self.folder / f"{self.n:05d}.jsonl", "ab", buffering=0), 0
        self.zero = self.zero or time.perf_counter()
        self._put({"begun": self.zero + self.wall, "board": self.plug.called, "ref": self.job.get("ref", ""), "speed": 0 if self.plug.far else self.speed})
        self.show(record=self.n)

    def _put(self, e: dict):
        raw = json.dumps(e, ensure_ascii=False).encode() + b"\n"
        self.size += len(raw)
        self.out.write(raw)

    def note(self, words: str, at: float | None = None, zero=False):
        t = time.perf_counter() if at is None else at
        self._put({"t": t + self.wall, "note": words, **({"zero": t + self.wall} if zero else {})})

    # what comes in

    def hear(self, wait: float = .02):
        """Take what the board says, and what the window wants."""
        got = self.line.read(wait)
        t = self.line.heard or time.perf_counter()
        if got:
            text = self.text.decode(got)
            self._put({"t": t + self.wall, "got": text})
            if not (self.line.esp and t - self.zero < .5):      # an ESP32's own start-up text is at 115200 baud whatever its program uses
                self._odd(text)
            for i, piece in enumerate(text.split("\n")):
                if i:
                    self._ended()
                if piece:
                    if not self.lines or self.lines[-1][2]:
                        self.lines.append([t, "", False])
                    self.lines[-1][1] += piece
            if self.size > MOST:
                self.begin_record()
        for words, at in self.line.news():
            self.note(words, at)
        if time.time() - self.looked > .05:
            self.looked = time.time()
            if self.untold:
                self.show(patience=0)
            self._mail()

    def _ended(self):
        if not self.lines or self.lines[-1][2]:
            self.lines.append([time.perf_counter(), "", True])
        last = self.lines[-1]
        last[1], last[2] = last[1].rstrip("\r"), True
        if self.job.get("tests") is None and len(self.lines) > 2000:
            del self.lines[:1000]
        if self.greets and self.greets[0] in last[1]:
            if self.met:
                greeting = last[1][last[1].index(self.greets[0]):][:60]      # it can crash in the middle of a line, and the greeting then ends that line
                self.falls.append([last[0], f"restarted at {{}}: it printed {greeting!r} again, which it does only when it starts"])
                self.note(f"The board restarted by itself: {greeting!r} is only printed when it starts", last[0], True)
                self.zero = last[0]
            self.met = True
        if m := RESET.search(last[1]):
            if (code := int(m[1], 16)) == esp.WOKE:
                self.note("The board woke up from deep sleep, so its program began again", last[0])
            elif not self.due:
                why = WHY.get(code, "") if self.line.chip == "esp32" else ""     # other chips of its family count their reasons otherwise
                self.falls.append([last[0], f"restarted at {{}}{f': {why}' if why else ''}"])
                self.note(f"The board restarted by itself{f': {why}' if why else ''}", last[0], True)
                self.zero = last[0]
            self.due = self.met = False
        elif not (self.line and self.line.far) and (m := CRASH.search(last[1])):     # how a computer's program ended is told by the line itself
            self.falls.append([last[0], f"reported a crash at {{}}: {last[1][:160]}"])
            self.note(f"Crash report: {last[1][:160]}" if len(last[1]) > len(m[0]) else f"Crash report: {m[0]}", last[0])

    def _odd(self, text: str):
        if self.odd is None:
            return
        self.odd[0] += sum(c == "�" or c < " " and c not in "\r\n\t\x1b" for c in text)
        self.odd[1] += len(text)
        if self.odd[1] >= 40 or self.odd[0] >= 12:
            if self.odd[0] > .3 * self.odd[1]:
                self.note(f"What the board prints can't be read at {self.speed} baud. Choose the speed that is in Serial.begin of its program")
            self.odd = None

    def _mail(self):
        """What the window or a waiting assistant's yes asks for."""
        if (parent := self.job.get("parent")) and not _there(parent):
            raise Stopped
        with open(self.folder / "inbox.jsonl", "rb") as f:
            f.seek(self.box)
            new = f.read()
        new = new[:new.rfind(b"\n") + 1]
        self.box += len(new)
        for raw in new.splitlines():
            m = json.loads(raw)
            if m["do"] == "stop":
                raise Stopped
            if m["do"] == "done":
                self.done = m["said"]
            elif self.state["state"] != "listening":
                continue        # a test isn't disturbed
            elif m["do"] == "send":
                self.send(m["text"])
            elif m["do"] == "restart":
                if self.line.native:
                    self.note("This board can't be restarted from here, because its chip is the USB device itself. Press its reset button")
                else:
                    self.restart()
            elif m["do"] == "end":
                if self.line.far and (words := self.line.end()):
                    self.note(words)
            elif m["do"] == "speed":
                self.speed, self.odd = m["speed"], [0, 0]
                self.line.speed(self.speed)
                self.show(speed=self.speed)
                self.note(f"Listening at {self.speed} baud")

    # what goes out

    def send(self, text: str):
        self.line.write(text.encode())
        self._put({"t": time.perf_counter() + self.wall, "sent": text.rstrip("\r\n")})

    def restart(self) -> float:
        """Start the board's program from its beginning. Returns how far off the moment can be."""
        self.text.reset()
        zero, off = self.line.begin()
        self.zero, self.lines, self.falls, self.met, self.odd, self.due = zero, [], [], False, [0, 0], self.line.esp
        self.note("The board was restarted", zero, True)
        return off

    # the whole of it

    def run(self):
        self.show()
        try:
            self._work()
        except Stopped:
            self.show(state="ended", said="Stopped.", wants="")
        except Gone as e:
            if self.out:
                self.note(str(e)[:1].upper() + str(e)[1:])
            self.show(state="ended", said=f"{str(e)[:1].upper()}{str(e)[1:]}.", wrong=True, wants="")
        except CommandError as e:
            self.show(state="ended", said=f"{str(e)[:1].upper()}{str(e)[1:]}.", wrong=True, wants="")
        finally:
            if self.line:
                self.line.close()

    def _work(self):
        job, d = self.job, Design(self.root)
        self.plug = plugged.at(job.get("port", ""), board_of(Circuit(d.data).devices.get(job.get("ref", ""))))
        if (key := job.get("key")) and key != self.plug.key:
            raise CommandError(f"another board is on {self.plug.port} now. Look at which board is there, and try again")
        self.show(port=self.plug.port, title=self.plug.title)
        upload, tests, known = job.get("upload"), job.get("tests"), _known(self.root).get(self.plug.key, {})
        files = programs.of(d.data).get(job.get("ref") or known.get("ref", ""), {})
        self.speed = job.get("speed") or (plugged.speed_of(files) if upload or tests is not None or job.get("drive") else known.get("speed")) or plugged.speed_of(files) or 9600
        self.greets = plugged.greetings(files) if upload or tests is not None or job.get("drive") or not known else known["greets"]
        if (job.get("drive") or tests is not None) and self.plug.far:
            raise CommandError(f"{'a drive' if job.get('drive') else 'a code test'} compares when things happen, and how long the program takes to start on {self.plug.title or 'this board'} isn't known. The program can still be put on it, and what it prints is shown here")
        if (job.get("drive") or tests is not None) and plugged.way(fqbn := self._fqbn(d, job.get("ref", ""))).native:
            raise CommandError(f"{'a drive' if job.get('drive') else 'a code test'} begins with a restart of the board, and Colosseum can't restart {plugged.way(fqbn).name}, because its chip is the USB device itself. The program can still be put on it, and what it prints is shown here")
        if job.get("drive"):
            from . import drives
            return drives.take(self, d, job)
        if upload or tests is not None:
            self._upload(d, job["ref"], files, self.plug)
        self.line = self.open(d, self.plug, self.speed, job.get("ref", ""), upload or tests is not None)
        self.show(speed=self.speed, far=self.line.far)
        if self.line.far and not upload:
            self.line.follow()
            self.zero = self.line.began
        self.begin_record()
        if upload or tests is not None:
            for words in (f"The program of {job['ref']} was put on the board", *self.remarks):
                self.note(words)
            if tests is None and not self.line.native:
                self.restart()
        elif not self.line.far:
            self.note("Listening. The program was already running, so the times are from here")
        elif self.line.began:
            self.note("The program started. Of what it printed before you listened, only the last part is here", self.zero)
            if files and self.line.known.get("mark") not in (None, _mark(files)):
                self.note("It isn't the program that this design has now")
        if tests is not None:
            self._tests(d, job["ref"], tests)
        self.show(state="listening", said=self.state["said"] if tests is not None else "", wants="")
        while True:
            self.hear()

    def _fqbn(self, d: Design, ref: str) -> str:
        return (board_of(Circuit(d.data).devices.get(ref)) or {}).get("fqbn") or ""

    def open(self, d: Design, plug: Plug, speed: int, ref: str, sure: bool) -> Line:
        """The line to a board, which is restarted in the way of its kind. sure: whether it has the program of ref, or could have another."""
        known, mine = _known(self.root).get(plug.key, {}), self._fqbn(d, ref)
        kind = mine if sure else known.get("fqbn") or plug.fqbn or mine
        if sure:
            plugged.back(plug.port)
        return Line(plug.port, speed, plugged.way(kind) if kind else None, known.get("boot", 0))

    def _upload(self, d: Design, ref: str, files: dict, plug: Plug) -> programs.Build:
        self.show(state="compiling", ref=ref, port=plug.port, title=plug.title)
        ckt = Circuit(d.data)
        plugged.meant(board_of(ckt.devices[ref]), ckt.devices[ref].title, plug)
        b = programs.build(ckt, ref)
        if b.mistakes:
            raise CommandError(f"the program of {ref} doesn't compile, so the board keeps the one it had. {programs.in_words(b)}")
        self._mail()
        self.show(state="uploading")
        known = _known(self.root)
        known.pop(plug.key, None)      # until it is known to be there
        _write(self.folder / "on.json", known)
        if plug.far:
            self.remarks = remote.put(b, ckt.devices[ref].title, _mark(files), plug)
        boot, port = (0, plug.port) if plug.far else plugged.upload(b, plug)
        if port != plug.port:
            # A board whose chip is the USB device itself can come back on another port.
            self.plug = plug = replace(plug, port=port)
            self.show(port=port)
        _write(self.folder / "on.json", {**known, plug.key: {"ref": ref, "fqbn": b.fqbn, "boot": boot, "files": _mark(files), "pins": _pins(ckt, ref), "when": time.time(), "speed": plugged.speed_of(files), "greets": plugged.greetings(files), "program": toolchain.sha(b.program)}})
        units.happened(self.root, plug, "programmed", ref, sha256=toolchain.sha(b.program))
        self.show(uploaded=time.time())
        return b

    # tests

    def _tests(self, d: Design, ref: str, names: list[str]):
        got, stands = [], {}
        for i, name in enumerate(names):
            self.show(state="testing", test={"name": name, "k": i + 1, "of": len(names)}, said="")
            got.append(self._test(d, ref, name, stands))
        came = [code_tests.outcome(g) for g in got]
        good, partly = came.count("passed"), came.count("partial")
        self.show(said=f"{good} of {len(got)} code tests passed on the board" + (f", and {partly} {'is' if partly == 1 else 'are'} incomplete, because not every check can be made there" if partly else "") + "."
                  if len(got) != 1 else f"The code test {names[0]} {CAME[came[0]]} on the board.", wrong=good < len(got), test=None)

    def _test(self, d: Design, ref: str, name: str, stands: dict) -> dict:
        """Run one test on the board and keep what came of it. stands: what the person has set by hand so far."""
        got = {"mark": "", "ok": False, "rows": [], "notes": [], "wrong": "", "record": self.n, "on": self.plug.called, "real": self.plug.vid != "0000"}
        began = time.time()
        try:
            plan, can = fit(d.data, name, ref)
            got["mark"] = code_tests.mark(self.root, d.data, name, plan)
            self.note(f"Code test {name}")
            self._play(d.data, Circuit(d.data), ref, plan, can, stands, got)
        except Gone as e:
            got["wrong"] = str(e)
            self._keep(ref, name, got, began)
            raise
        except CommandError as e:
            got["wrong"] = str(e)
        self._keep(ref, name, got, began)
        self.note(f"Code test {name} {CAME[code_tests.outcome(got)]}")
        return got

    def _keep(self, ref: str, name: str, got: dict, began: float):
        got["took"], got["when"] = time.time() - began, time.time()
        _write(code_tests.home(self.root, name) / "board.json", got)
        units.tested(self.root, self.plug, ref, name, got)

    def _until(self, t: float):
        while (left := t - time.perf_counter()) > 0:
            self.hear(min(left, .01))

    def please(self, wants: str, note: str, hear=None) -> None:
        """Have the person do something, and wait until they say that it is done."""
        self.done = ""
        self.show(wants=wants)
        if self.out:
            self.note(note)
        end = time.perf_counter() + HANDS
        while not self.done:
            if hear or self.line:
                (hear or self.hear)()
            else:
                time.sleep(.05)
                self._mail()
            if time.perf_counter() > end:
                raise CommandError("nobody said that it was done")
        self.show(wants="")
        if self.done != "yes":
            raise CommandError("you said that it couldn't be done, so the robot didn't drive")

    def _hands(self, ckt: Circuit, what: list[tuple[str, object]], stands: dict) -> float:
        """Have the person set switches, knobs and supplies. Returns how long that took."""
        what = [(r, v) for r, v in what if stands.get(r) != v]
        if not what:
            return 0.0
        at = time.perf_counter()
        words = " and ".join(asked(r, v, "V" if any(m[0] == "V" for m in ckt.devices[r].model) and not isinstance(v, str) else "") for r, v in what)
        self.done = ""
        self.show(wants=f"Set {words}")
        self.note(f"Waiting for you to set {words}")
        while not self.done:
            self.hear()
            if time.perf_counter() - at > HANDS:
                raise CommandError(f"nobody set {words}")
        self.show(wants="")
        if self.done != "yes":
            raise CommandError(f"{words} couldn't be set by hand")
        stands.update(what)
        return time.perf_counter() - at

    def _play(self, data: dict, ckt: Circuit, ref: str, plan: code_tests.Plan, can: list, stands: dict, got: dict):
        todo = steps(plan)
        self._hands(ckt, at_first(data, ckt, plan, stands), stands)
        off = self.restart()
        paused, acted, held, seen = 0.0, 0, 0.0, []      # paused: how much later than in the test things happen. held: how long of that was waiting for the person
        times: list[tuple[float, float]] = [(self.zero, 0.0)]     # when, by the clock, each stretch of the test's time began
        moments = sorted({t for t, _, _ in todo} | {plan.seconds})
        for t in moments:
            due = self.zero + t + paused
            self._until(due)
            here = [(kind, w) for at, kind, w in todo if at == t and not (kind == "set" and t == 0)]
            checks = [w for kind, w in here if kind == "check" and w in can]
            acts = [w for kind, w in here if kind == "set"], [w for kind, w in here if kind == "send"]
            if checks or any(acts):
                self._until(due + LATE + off)        # what was printed before this can still be on its way
            for c in checks:
                seen.append((c, due, off, acted, times[:]))
            if any(acts):
                came = len(self.lines)
                if acts[0]:
                    held += self._hands(ckt, acts[0], stands)
                for _, text in acts[1]:
                    self.send(text)
                acted, off = came, .002        # from here on, times count from what was just done
                paused = time.perf_counter() - self.zero - t
                times.append((self.zero + t + paused, t))
        self._until(self.zero + plan.seconds + paused + LATE + .03)
        got["rows"] = [[c.line, *self._judge(c, ref, *more)] for c, *more in seen] + [[c.line, None, f"{code_tests.UNMADE}{unseen(c, ref)}"] for c in plan.checks if c not in can]
        got["rows"].sort(key=lambda r: r[0])
        falls = [(w.replace("{}", fmt(self._clock(t, times), "s"), 1), "restarted" in w[:10]) for t, w in self.falls]
        fell = [f"{ref} {w}." for w, again in falls if not (again and plan.restarts)]
        got["fell"] = len(fell)
        got["notes"] = [*fell, *([] if self.greets or self.line.esp and self.speed == 115200 else [f"A restart wouldn't be noticed here, because the program of {ref} prints nothing that it only prints when it starts."]),
                        *([f"The board ran on for {fmt(held, 's')} while it waited for you, so what the program counts from its start is that much ahead of the test."] if held > .5 else []),
                        *(["The movement of this test exists only in the simulation. On the board only the program and what is wired to it ran."] if plan.movement else [])]
        got["ok"] = not fell and all(ok for _, ok, _ in got["rows"])
        got["told"] = programs.told({"told": {ref: [[self._clock(t, times), s] for t, s, _ in self.lines]}} if self.lines else {}, 6)

    @staticmethod
    def _clock(t: float, times: list) -> float:
        """A moment by the test's own time, which stands still while the person is busy."""
        last = 0.0
        for i, (at, test) in enumerate(times):       # between two stretches it stands still
            if t < at:
                return last
            last = test + min(t, times[i + 1][0] if i + 1 < len(times) else t) - at
            if i + 1 < len(times):
                last = min(last, times[i + 1][1])
        return last

    def _judge(self, c, ref: str, due: float, off: float, acted: int, times: list) -> tuple[bool | None, str]:
        """Whether a check holds. None if it depends on what came too close to that moment to tell."""
        def read(by: float) -> Heard:
            rows = []
            for i, (t, text, _) in enumerate(self.lines):
                if t <= by:
                    at = min(self._clock(t, times), c.at)
                    rows.append([max(at, c.acted) if i >= acted else min(at, c.acted - 1e-6), text])
            return Heard(ref, rows, c.at)
        verdicts = [code_tests.judge(c, read(by)) for by in (due, due - off, due + LATE + off)]
        if len({ok for ok, _ in verdicts}) > 1:
            other = next(s for ok, s in verdicts if ok != verdicts[0][0])
            return None, f"Too close to tell on the board, which can only be timed to about {fmt(LATE + off, 's')}: {other}. Wait longer before this check"
        return verdicts[0]


def _there(pid: int) -> bool:
    import psutil
    return psutil.pid_exists(pid)


# ---- what the assistant asks for

def ask(root, do: str, wait: float = HANDS, **what) -> dict:
    """Ask the open window for something on the board, and wait until it is done. Returns the answer: said, and yes or no."""
    f, at = _folder(root) / "ask.json", time.time_ns()
    if (old := _read(f)) and jobs._alive(old) and old["pid"] != os.getpid():
        raise CommandError("they are still being asked about something else on the board")
    _write(f, {**_me(), "at": at, "do": do, **what})
    began, seen = time.time(), False
    try:
        while True:
            got = _read(_folder(root) / "answer.json", {})
            if got.get("at") == at:
                seen = True
                if got["state"] != "seen":
                    return got
                if got.get("going"):
                    began = time.time()
            if not seen and time.time() - began > 8:
                raise CommandError("Colosseum didn't answer. Open this design in Colosseum: only the person there can say yes to this")
            if time.time() - began > wait:
                raise CommandError("they haven't answered. Say what you would like to do with the board, and let them do it from the Real board panel")
            time.sleep(.1)
    finally:
        for _ in range(20):
            try:
                f.unlink(missing_ok=True)
                break
            except PermissionError:     # Windows refuses while the window is reading it
                time.sleep(.02)


def asking(root) -> dict | None:
    """What an assistant is waiting for, if it still is."""
    a = _read(_folder(root) / "ask.json")
    return a if a and jobs._alive(a) else None


def answer(root, at: int, state: str, said: str = "", going=False):
    """state: seen, no or done."""
    _write(_folder(root) / "answer.json", {"at": at, "state": state, "said": said, "going": going})


def question(a: dict) -> str:
    """What the person is asked, in words."""
    where = f"{a.get('title') or 'the board'} {'at' if a['port'].startswith('ssh:') else 'on'} {a['port'].removeprefix('ssh:')}"
    sure = f" Colosseum can't tell which board that is, so say yes only if it is {a.get('kind') or 'the right one'}." if a.get("unknown") else ""
    if a["do"] == "upload":
        return f"Put the program of {a['ref']} on {where}? It replaces what is on it and starts at once, so what is wired to it can move.{sure}"
    if a["do"] == "test":
        return f"Run {', '.join(a['names'])} on {where}? The program of {a['ref']} first replaces what is on it, and what is wired to it can move.{sure}"
    if a["do"] == "drive":
        return f"Have the real robot drive {a['movement']}{' ' + a['where'] if a.get('where') else ''}? The programs of {a['ref']} and {a['gauge']} replace what is on {where} and on {a['gauge_port']}. It starts only when you say that it stands at its start and its way is clear.{sure}"
    if a["do"] == "send":
        return f"Send {a['text']!r} to {where}?"
    if a["do"] == "end":
        return f"End the program on {where}? What it holds up or steers is let go."
    return f"Restart {where}? Its program starts from the beginning, so what is wired to it can move."


def headline(j: dict) -> str:
    """How things stand, in a few words."""
    where = f"{j.get('title') or 'the board'} {'at' if j.get('port', '').startswith('ssh:') else 'on'} {j.get('port', '').removeprefix('ssh:')}"
    test = j.get("test") or {}
    return {"starting": "Starting", "compiling": f"Compiling the program of {j.get('ref')}", "uploading": f"Putting the program on {where}. Don't {'switch it off' if j.get('port', '').startswith('ssh:') else 'unplug it'}",
            "testing": f"Testing on {where}: {test.get('name')}, {test.get('k')} of {test.get('of')}", "driving": "Driving the real robot", "listening": f"Listening to {where}" + ("" if j.get("far") else f" at {j.get('speed')} baud"), "ended": j.get("said") or ""}[j["state"]]


def main():
    root = Path(sys.argv[1])
    heart = Heart(root, json.load(sys.stdin))
    try:
        heart.run()
    except Exception as e:
        traceback.print_exc()
        heart.show(state="ended", said=f"Something in Colosseum went wrong with the board ({e}).", wrong=True, wants="")


if __name__ == "__main__":
    main()
