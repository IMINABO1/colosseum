"""A Raspberry Pi or Jetson on the network: connecting it, putting the program on it, reading it and what can go wrong. The SSH program is the real one, and what it connects to is a stand-in in front of a real Linux (stand_in_pi.py). The expected answers come from what the programs say in their text."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

_HOME = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["ATLAS_HOME"] = _HOME.name       # the person's own boards stay out of this

from test_bench import printed, refused, until
from test_code_tests import saved
from test_programs import coded
from test_solve import build, sym

from atlas import bench
from atlas.doc import COMMANDS
from atlas.elec import plugged, programs, remote
from atlas.elec.circuit import Circuit
from atlas.elec.plugged import Plug

NOWHERE = getattr(subprocess, "CREATE_NO_WINDOW", 0)
COUNTS = """import sys, threading, time
from pins import *
print("hello", LAMP_PIN)
def hear():
    for line in sys.stdin:
        print("got", line.strip())
threading.Thread(target=hear, daemon=True).start()
n = 0
while True:
    time.sleep(.1)
    n += 1
    print("count:", n)
"""


@lru_cache(1)
def linux() -> tuple:
    """How to run something in a Linux, or nothing if there is none that can be the stand-in."""
    how = ("wsl.exe", "--exec") if os.name == "nt" else ()
    try:
        ok = (not how or shutil.which(how[0])) and subprocess.run([*how, "python3", "-c", "import cryptography"], capture_output=True, timeout=60, creationflags=NOWHERE).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return ("yes", *how) if ok else ()


def needs_linux(fn):
    fn.skip = not linux()
    return fn


class Pi:
    def __init__(self):
        f = Path(__file__).resolve().with_name("stand_in_pi.py")
        there = f"/mnt/{f.drive[0].lower()}{f.as_posix()[2:]}" if os.name == "nt" else str(f)
        self.p = subprocess.Popen([*linux()[1:], "python3", there, "pi", "secret 1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", creationflags=NOWHERE)
        port, self.home = self.p.stdout.readline().split()
        self.port = int(port)
        self.address = f"ssh:pi@127.0.0.1:{port}"

    def do(self, what):
        self.p.stdin.write(what + "\n")
        self.p.stdin.flush()
        if what != "quit":
            assert self.p.stdout.readline().strip() == "ok"

    def sh(self, command) -> str:
        return subprocess.run([*linux()[1:], "sh", "-c", f"cd {self.home}/atlas_program 2>/dev/null || cd {self.home}; {command}"], capture_output=True, encoding="utf-8", creationflags=NOWHERE).stdout.strip()


@contextmanager
def pi(password="secret 1"):
    """One on the network that Atlas has not met, and a password that is typed for the person."""
    was = {k: os.environ.get(k) for k in ("ATLAS_SSH", "SSH_ASKPASS", "SSH_ASKPASS_REQUIRE")}
    window, remote.WINDOW = remote.WINDOW, {"creationflags": NOWHERE, "stdin": subprocess.DEVNULL}
    s = Pi()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        typed = Path(t, "typed.cmd" if os.name == "nt" else "typed.sh")
        typed.write_text(f"@echo {password}\n" if os.name == "nt" else f"#!/bin/sh\necho '{password}'\n")
        typed.chmod(0o700)
        os.environ.update(ATLAS_SSH=str(Path(t, "a folder", "ssh")), SSH_ASKPASS=str(typed), SSH_ASKPASS_REQUIRE="force")
        s.root = Path(t, "design")
        s.root.mkdir()
        try:
            yield s
        finally:
            bench.stop(s.root)
            s.do("quit")
            s.p.wait(10)
            remote.WINDOW = window
            remote._list().unlink(missing_ok=True)
            for k, v in was.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def meet(s) -> Plug:
    return remote.connect("pi", "127.0.0.1", s.port)


def design(text, root):
    d = build(sym("RASPBERRY_PI_5", "A1"))
    COMMANDS["set_code"](d, "A1", {"main.py": text} if isinstance(text, str) else text)
    d.data["code"]["A1"]["pins"] = "LAMP_PIN = 17\n"
    return saved(d, root)


def listening(root, **job):
    bench.start(root, {"ref": "A1", "port": "", "speed": 0, **job})
    j = until(lambda: (j := bench.now(root))["state"] in ("listening", "ended") and j)
    assert j["state"] == "listening", j
    return j


def lines(root) -> list:
    return [text for kind, text in printed(root) if kind == "got"]


def notes(root) -> str:
    return "\n".join(text for kind, text in printed(root) if kind == "note")


# ---- meeting

@needs_linux
def test_a_board_is_connected_once_with_its_password():
    said = []
    with pi() as s:
        plug = remote.connect(" pi ", "127.0.0.1", s.port, said.append)
        assert "Type the password" in said[-1] and plug.port == s.address and plug.far
        assert s.sh(f"cat {s.home}/.ssh/authorized_keys").startswith("restrict ssh-ed25519 ") and s.sh(f"stat -c %a {s.home}/.ssh/authorized_keys") == "600"
        assert [p.port for p in plugged.found() if p.far] == [s.address] and s.address in plugged.ports()
        said.clear()
        meet(s)
        remote.connect("pi", "127.0.0.1", s.port, said.append)
        assert len(said) == 1 and len(remote.boards()) == 1 and s.sh(f"grep -c ssh- {s.home}/.ssh/authorized_keys") == "1", "it knows this computer already"
        remote.forget(s.address)
        assert remote.boards() == [] and s.address not in plugged.ports()


@needs_linux
def test_a_wrong_password_connects_nothing():
    with pi("wrong") as s:
        assert "wasn't connected" in refused(lambda: meet(s))
        assert remote.boards() == [] and s.sh("ls -A") == ""


@needs_linux
def test_another_board_at_the_same_address_is_noticed():
    with pi() as s:
        plug = meet(s)
        s.do("key")
        said = refused(lambda: plugged.Line(plug.port))
        assert "may be another board" in said, said
        assert "may be another board" in refused(lambda: meet(s)), "and isn't taken on just because it is connected again"
        remote.forget(plug.port)
        assert meet(s).port == plug.port
        s.sh(f"mv {s.home}/.ssh/authorized_keys {s.home}/.ssh/old")
        assert "doesn't let Colosseum in any more" in refused(lambda: plugged.Line(plug.port))


def test_what_is_no_address_never_reaches_ssh():
    for user, host in (("pi", "-oProxyCommand=calc"), ("-l", "raspberrypi.local"), ("pi", "a b"), ("", "raspberrypi.local"), ("pi", "")):
        assert "can't be" in refused(lambda: remote.connect(user, host)), (user, host)
    for port in ("ssh:pi@-oProxyCommand=calc", "ssh:-x@host", "ssh:host"):
        assert "isn't the address" in refused(lambda: plugged.Line(port)), port


def test_a_board_that_is_not_there_says_what_to_look_at():
    assert "nothing called" in remote.there("no-such-board.invalid")
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        assert "SSH" in remote.there("127.0.0.1", s.getsockname()[1])


# ---- the program

@needs_linux
def test_a_program_is_put_on_it_and_goes_on_when_nobody_listens():
    with pi() as s:
        meet(s)
        design(COUNTS, s.root)
        j = listening(s.root, upload=True)
        assert j["far"] and "baud" not in bench.headline(j)
        until(lambda: "count: 3" in lines(s.root))
        assert lines(s.root)[:2] == ["hello 17", "count: 1"]
        r = bench.record(s.root)
        first = next(x for x in r.rows if x.text == "count: 1")
        assert .08 < first.t < .6, first
        bench.tell(s.root, "send", text="left\n")
        until(lambda: "got left" in lines(s.root))
        n = max(int(x.split()[1]) for x in lines(s.root) if x.startswith("count"))
        bench.stop(s.root)
        time.sleep(1)
        listening(s.root)
        until(lambda: any(x.startswith("count") and int(x.split()[1]) > n + 9 for x in lines(s.root)))
        assert "hello 17" in lines(s.root), "what it said before is still there"
        r = bench.record(s.root)
        tenth = next(x for x in r.rows if x.text == "count: 10")
        assert .9 < tenth.t < 2.5, "times count from the start of the program, not of listening"
        assert "has the program of A1" in bench.on_it(s.root, design(COUNTS, s.root).data, plugged.at(s.address))


@needs_linux
def test_restarting_and_ending_it():
    with pi() as s:
        meet(s)
        design("import atexit\natexit.register(lambda: print('let go', flush=True))\n" + COUNTS, s.root)
        listening(s.root, upload=True)
        until(lambda: "count: 2" in lines(s.root))
        bench.tell(s.root, "restart")
        until(lambda: lines(s.root).count("hello 17") == 2)
        assert s.sh("for p in /proc/[0-9]*; do [ \"$(readlink $p/cwd)\" = \"$PWD\" ] && tr '\\0' ' ' <$p/cmdline && echo; done | grep -c 'main[.]py'") == "1", "the one from before has ended"
        bench.tell(s.root, "end")
        until(lambda: "The program was ended" in notes(s.root))
        counted = [int(x.split()[1]) for x in lines(s.root)[lines(s.root).index("hello 17", 1):] if x.startswith("count")]
        assert counted == list(range(1, len(counted) + 1)), "nothing is lost while it ends"
        assert "let go" in lines(s.root), "it got the chance to switch its pins off"
        bench.tell(s.root, "send", text="x\n")
        until(lambda: "Nothing was sent" in notes(s.root))
        assert bench.now(s.root)["state"] == "listening"


@needs_linux
def test_a_program_that_will_not_end_is_cut_off_and_that_is_said():
    text = "import signal, time\nfor s in (signal.SIGINT, signal.SIGTERM):\n    signal.signal(s, signal.SIG_IGN)\nprint('deaf')\nwhile True:\n    time.sleep(1)\n"
    with pi() as s:
        meet(s)
        design(text, s.root)
        listening(s.root, upload=True)
        until(lambda: "deaf" in lines(s.root))
        bench.tell(s.root, "end")
        until(lambda: "cut off" in notes(s.root) and "motors" in notes(s.root))


@needs_linux
def test_one_that_ends_by_itself_or_crashes_says_so():
    with pi() as s:
        meet(s)
        design("print('all done')\n", s.root)
        listening(s.root, upload=True)
        until(lambda: "came to its end" in notes(s.root))
        assert lines(s.root) == ["all done"]
        design("print('start')\nx = 1 / 0\n", s.root)
        listening(s.root, upload=True)
        until(lambda: "error (code 1)" in notes(s.root))
        assert "ZeroDivisionError: division by zero" in lines(s.root)
        listening(s.root)
        until(lambda: "error (code 1)" in notes(s.root) and "start" in lines(s.root))


@needs_linux
def test_a_lost_connection_leaves_the_program_running():
    with pi() as s:
        meet(s)
        design(COUNTS, s.root)
        listening(s.root, upload=True)
        until(lambda: "count: 1" in lines(s.root))
        s.do("drop")
        j = until(lambda: (j := bench.now(s.root))["state"] == "ended" and j)
        assert "was lost" in j["said"] and "goes on" in j["said"], j
        listening(s.root)
        until(lambda: any(x.startswith("count") and int(x.split()[1]) > 12 for x in lines(s.root)))


@needs_linux
def test_what_cannot_run_there_leaves_the_old_program_alone():
    with pi() as s:
        meet(s)
        design(COUNTS, s.root)
        listening(s.root, upload=True)
        design("import cv2, no_such_thing\nprint('new')\n", s.root)
        bench.start(s.root, {"ref": "A1", "port": "", "speed": 0, "upload": True})
        j = until(lambda: (j := bench.now(s.root))["state"] == "ended" and j)
        assert "no_such_thing" in j["said"] and "pip install" in j["said"] and "keeps the program it had" in j["said"], j
        listening(s.root)
        until(lambda: "count: 1" in lines(s.root))
        assert "isn't the program that this design has now" in notes(s.root)


@needs_linux
def test_files_that_somebody_changed_or_made_on_the_board_are_kept():
    with pi() as s:
        meet(s)
        design({"main.py": "print(open('mine.txt').read().strip(), KEY if False else 1)\n".replace("KEY if False else ", ""), "help.py": "A = 1\n"}, s.root)
        s.sh(f"mkdir -p {s.home}/atlas_program && echo seven > {s.home}/atlas_program/mine.txt")
        listening(s.root, upload=True)
        until(lambda: "seven 1" in lines(s.root))
        s.sh("echo '# by hand' >> main.py")
        design("import os\nprint('key', os.environ.get('SOME_KEY'))\n", s.root)
        listening(s.root, upload=True)
        until(lambda: "key None" in lines(s.root))
        assert "had been changed there" in notes(s.root) and "SOME_KEY" in notes(s.root) and "settings.env" in notes(s.root)
        assert s.sh("cat main.py.before-*").endswith("# by hand") and s.sh("cat mine.txt") == "seven" and s.sh("ls help.py") == ""
        s.sh("echo 'SOME_KEY=\"abc\"' > settings.env")
        bench.tell(s.root, "restart")
        until(lambda: "key abc" in lines(s.root))


@needs_linux
def test_code_tests_are_refused_and_an_uno_does_not_get_python():
    with pi() as s:
        plug = meet(s)
        design(COUNTS, s.root)
        bench.start(s.root, {"ref": "A1", "port": "", "speed": 0, "tests": ["x"]})
        assert "how long the program takes to start" in until(lambda: (j := bench.now(s.root))["state"] == "ended" and j)["said"]
        uno = Circuit(coded("void setup() {}\nvoid loop() {}\n").data).devices["A1"]
        assert "isn't one" in refused(lambda: plugged.meant(uno.board, uno.title, plug))


@needs_linux
def test_the_assistant_sees_it_and_has_to_ask():
    from atlas.agent import server
    with pi() as s:
        design(COUNTS, s.root)
        was, server.ROOT = server.ROOT, s.root
        try:
            assert "button in the Real board panel" in server.atlas_board()
            meet(s)
            assert "pi@127.0.0.1" in server.atlas_board()
            assert "nothing is listening" in refused(lambda: server.atlas_board("end"))
            assert "can't run on a Raspberry Pi" in refused(lambda: server.atlas_board("test"))
            assert "end" in bench.ACTS and "upload" in bench.ACTS, "what only the person says yes to"
        finally:
            server.ROOT = was


def test_a_board_of_another_kind():
    at = lambda title: Plug("ssh:pi@x", title=title)
    assert remote.fits("Raspberry Pi 5", at("Raspberry Pi 5 Model B Rev 1.0")) == ""
    assert "design has a Raspberry Pi 5" in remote.fits("Raspberry Pi 5", at("Raspberry Pi 4 Model B Rev 1.4"))
    assert remote.fits("Jetson Orin Nano Developer Kit", at("NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super")) == ""
    assert "Jetson AGX" in remote.fits("Jetson Orin Nano Developer Kit", at("NVIDIA Jetson AGX Orin Developer Kit"))
    assert "is a NVIDIA Jetson" in refused(lambda: remote.fits("Raspberry Pi 5", at("NVIDIA Jetson Orin Nano Developer Kit")))
    assert "is a Raspberry Pi" in refused(lambda: remote.fits("Jetson Orin Nano Developer Kit", at("Raspberry Pi 5 Model B Rev 1.0")))


def test_what_a_board_lacks_is_said_as_a_command():
    said = remote.missing("A1", ["cv2", "ultralytics"])
    assert "sudo apt install python3-opencv && python3 -m venv --system-site-packages" in said and said.endswith("pip install ultralytics"), said


def test_a_design_with_an_uno_and_a_pi_keeps_them_apart():
    pi_, uno, far = {"language": "python"}, {"language": "arduino", "fqbn": "arduino:avr:uno"}, Plug("ssh:pi@x")
    assert plugged.suits(pi_, far) and not plugged.suits(uno, far) and plugged.suits(uno, Plug("COM3")) and not plugged.suits(pi_, Plug("COM3"))
