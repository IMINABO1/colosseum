"""When the program that simulates is killed, the solvers and all else it started end too: python tests/atlas/test_bound.py"""
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import test_coupled as moving
from test_solve import sym, wire
from test_spice import switched

from atlas import bound, faults
from atlas.agent import providers
from atlas.doc import CommandError
from atlas.elec import spice
from atlas.elec.circuit import Circuit
from atlas.mech import aside

import psutil       # Atlas says where its own copy is

LONG = 50       # simulated seconds, which take far longer to work out than any test here waits
BLINK = "void setup() { pinMode(13, OUTPUT); }\nvoid loop() { digitalWrite(13, HIGH); delay(1); digitalWrite(13, LOW); delay(1); }\n"


def turning():
    return moving.design(*moving.wheel(), *moving.POWER, spin={"M1": moving.SET})


# ---- what is killed halfway, each in a program of its own

def circuit():
    spice.over_time(Circuit(switched(True).data), LONG)


def with_a_program():
    spice.over_time(Circuit(moving.design(*moving.POWER, sym("ARDUINO_UNO", "A1"), wire("PS1.+", "A1.VIN"), wire("PS1.-", "A1.GND"), code={"A1": BLINK}).data), LONG)


def movement():
    aside.run(aside.start(sys.executable), tempfile.mkdtemp(), turning().data, print, seconds=LONG)


def with_faults():
    d = switched(True)
    faults.test(tempfile.mkdtemp(), d.data, d.params, {"seconds": LONG}, [{"open": "M1"}], processes=2)


@contextmanager
def running(code: str, *args):
    """A program with its own folder for temporary files, which goes with all it started."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        p = subprocess.Popen([sys.executable, "-c", code, *args], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, env={**os.environ, "TEMP": t, "TMP": t, "PYTHONPATH": os.pathsep.join(sys.path)}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        me, family = psutil.Process(p.pid), []
        try:
            yield p, lambda: family.extend(q for q in me.children(recursive=True) if q not in family) or family
        finally:
            for q in [p, *family]:
                try:
                    q.kill()
                except psutil.Error:
                    pass
            p.wait()


def is_solver(q) -> bool:
    try:
        return q.name().startswith("ngspice") and q.is_running()
    except psutil.Error:
        return False


def killed(which, solvers: int = 1, busy=False):
    """busy: hold what it started in the middle of a step, where it can't notice by itself that nobody listens any more."""
    if os.name != "nt":
        return
    with running(f"import test_bound; test_bound.{which.__name__}()") as (p, family):
        until = time.time() + 120
        while sum(map(is_solver, family())) < solvers:
            assert p.poll() is None and time.time() < until, f"{which.__name__} never got to a solver"
            time.sleep(.1)
        time.sleep(1)
        them = [q for q in family() if q.is_running()]
        assert sum(map(is_solver, them)) >= solvers, "it was over before it could be killed"
        for q in [q for q in them if busy and q.name() != "conhost.exe"]:       # Windows' own, which goes when what it serves is gone
            q.suspend()
        p.kill()
        _, left = psutil.wait_procs(them, timeout=5)
        assert not left, f"still there 5 s later: {left}"


def test_a_circuit():
    killed(circuit)


def test_a_circuit_with_a_program():
    killed(with_a_program)


def test_a_movement_in_a_program_of_its_own():
    killed(movement, busy=True)


def test_faults_tried_side_by_side():
    killed(with_faults, 2)


def test_stop_still_stops():
    for which in (circuit, with_a_program):
        said = []

        def go():
            try:
                which()
            except CommandError as e:
                said.append(str(e))
        t = threading.Thread(target=go)
        t.start()
        until = time.time() + 60
        while not spice.RUNNING and time.time() < until:
            time.sleep(.05)
        time.sleep(1)
        them = list(spice.RUNNING)
        assert them and not said, said
        spice.stop()
        t.join(10)
        assert not t.is_alive() and "Stopped" in said[0], said
        assert all(p.poll() is not None for p in them)


def test_the_assistants_server_ends_with_the_app_and_not_with_what_started_it():
    with running("input()") as (app, _), running("import sys; from atlas import bound; bound.end_with(int(sys.argv[1])); input()", str(app.pid)) as (server, _):
        time.sleep(2)
        assert server.poll() is None
        app.kill()
        server.wait(10)
    assert providers.atlas_server(Path("."))["env"]["ATLAS_APP"] == str(os.getpid())


def test_one_can_be_ended_earlier_with_all_it_started():
    if os.name != "nt":
        return
    with running("import subprocess, sys; input(); subprocess.run([sys.executable, '-c', 'import time; time.sleep(99)'])") as (p, family):
        end = bound.alone(p)
        p.stdin.write(b"\n")
        p.stdin.flush()
        until = time.time() + 20
        while not family() and time.time() < until:
            time.sleep(.05)
        them = list(family())
        assert them
        end()
        assert not psutil.wait_procs(them, timeout=5)[1] and p.wait(5) is not None


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t0:.1f}s")
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, str(e)[:600])
    sys.exit(bool(bad))
