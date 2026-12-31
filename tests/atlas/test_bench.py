"""A real board on USB: finding it, putting the program on it, reading it and testing on it. The board is a stand-in (stand_in.py); the uploader is the Arduino tools' own. The expected answers are worked out here."""
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from stand_in import StandIn
from test_code_tests import add, lamp, saved
from test_programs import coded
from test_solve import build, supply, sym, wire

from atlas import bench, code_tests
from atlas.agent.server import ToolError
from atlas.doc import CommandError, Design
from atlas.elec import plugged, programs
from atlas.elec.circuit import Circuit
from atlas.elec.plugged import Plug
from atlas.rules import stem

TALKS = '''#include "pins.h"
int n = 0;
void setup() { Serial.begin(57600); Serial.println("hello"); }
void loop() { delay(100); Serial.print("count: "); Serial.println(++n); if (Serial.available()) { char c = Serial.read(); if (c == 'x') ((void (*)())0x3F00)(); Serial.print("got "); Serial.println(c); } }'''


@contextmanager
def board(d=None, **k):
    """A stand-in that is plugged in, and a folder with this design."""
    was, s = os.environ.get("ATLAS_STAND_IN"), StandIn(**k)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        f = Path(t, "plugged.txt")
        f.write_text(s.address)
        os.environ["ATLAS_STAND_IN"] = str(f)
        root = Path(t, "design")
        root.mkdir()
        s.file, s.root, s.d = f, root, saved(d, root) if d else None
        try:
            yield s
        finally:
            bench.stop(root)
            s.close()
            os.environ.pop("ATLAS_STAND_IN")
            if was:
                os.environ["ATLAS_STAND_IN"] = was


def until(what, wait=20.0):
    end = time.time() + wait
    while time.time() < end:
        if got := what():
            return got
        time.sleep(.03)
    raise AssertionError("it never happened")


def refused(fn) -> str:
    try:
        fn()
    except (CommandError, ToolError) as e:
        return str(e)
    raise AssertionError("not refused")


def printed(root) -> list:
    r = bench.record(root)
    return [(x.kind, x.text) for x in r.rows] if r else []


def program(d, ref="A1") -> bytes:
    return programs.build(Circuit(d.data), ref).program


def bare(text=TALKS):
    return coded(text)


# ---- which boards there are

def test_the_boards_in_the_tools_list():
    row = lambda port, vid, pid, boards, serial="": {"matching_boards": boards, "port": {"address": port, "protocol": "serial", "properties": {"vid": vid, "pid": pid, "serialNumber": serial}}}
    got = plugged.read_list(json.dumps({"detected_ports": [
        row("COM3", "0x2341", "0x0043", [{"name": "Arduino UNO", "fqbn": "arduino:avr:uno"}], "857353137383"), row("COM5", "0x1a86", "0x7523", None),
        {"port": {"address": "COM1", "protocol": "serial"}}, {"port": {"address": "192.168.1.4", "protocol": "network", "properties": {"vid": "0x1"}}}]}))
    assert [(p.port, p.fqbn, p.key) for p in got] == [("COM3", "arduino:avr:uno", "2341:857353137383"), ("COM5", "", "COM5")], got
    assert got[0].words() == "Arduino UNO on COM3" and "CH340" in got[1].words() and "can't be told" in got[1].words()
    assert plugged.read_list('{"detected_ports": []}') == []
    assert "Try again" in refused(lambda: plugged.read_list("oops"))


def test_a_board_that_comes_and_goes_and_one_of_several():
    with board() as s:
        assert plugged.at().port == s.address and s.address in plugged.ports()
        assert "no board on COM77" in refused(lambda: plugged.at("COM77"))
        s.file.unlink()
        assert s.address not in plugged.ports()
    kept = plugged.found
    try:
        plugged.found = lambda: [Plug("COM3", title="Arduino UNO"), Plug("COM4")]
        assert "Say which port" in refused(plugged.at) and plugged.at("com4").port == "COM4"
        plugged.found = lambda: []
        assert "plugged in" in refused(plugged.at)
    finally:
        plugged.found = kept


def test_a_port_that_is_not_there_says_so():
    assert "no board on COM231" in refused(lambda: plugged.Line("COM231"))


# ---- what a program says of itself

def test_the_speed_and_the_greeting_are_read_from_the_program():
    assert plugged.speed_of({"main.ino": "// Serial.begin(1);\nvoid setup() { Serial.begin( 115200 ); }"}) == 115200
    assert plugged.speed_of({"main.ino": "#define FAST BAUD\nconst long BAUD = 38400UL;\nvoid setup() { Serial.begin(FAST); }"}) == 38400
    assert plugged.speed_of({"main.ino": "void setup() {}"}) is None and plugged.speed_of({"main.ino": "void setup() { Serial.begin(pick()); }"}) is None
    say = lambda setup, loop="": plugged.greetings({"main.ino": f"void setup() {{ {setup} }}\nvoid loop() {{ {loop} }}"})
    assert say('Serial.println(F("ready }"));') == ["ready }"] and say('if (1) { Serial.print("v2 {\\n"); }') == ["v2 {"]
    assert say('Serial.println("ready");', 'Serial.println("ready again");') == [] and say('while (1) { Serial.println("waiting"); }') == [] and say("Serial.println(5);") == []


# ---- putting a program on it

def test_the_real_uploader_puts_the_program_on_it():
    d = bare()
    with board() as s:
        b = programs.build(Circuit(d.data), "A1")
        plugged.upload(b, plugged.at())
        assert bytes(s.flash[:len(b.program)]) == b.program and s.uploads == 1
    assert programs.from_hex(plugged.to_hex(b.program)) == b.program


def test_an_upload_that_fails_says_why():
    d = bare()
    b = programs.build(Circuit(d.data), "A1")
    with board(signature=b"\x1e\x98\x01") as s:
        assert "isn't an ATmega328P" in refused(lambda: plugged.upload(b, plugged.at())) and not s.uploads
    assert "isn't one" in refused(lambda: plugged.upload(b, Plug("COM9", "arduino:avr:mega", "Arduino Mega")))
    assert "can put programs on a board that is programmed with the Arduino tools" in refused(lambda: plugged.upload(programs.Build("U1", "", b"x"), Plug("COM9")))
    for said, says in (("ser_open(): can't open device \"\\\\.\\COM3\": Access is denied.", "another program is using COM3"), ("can't open device COM3: The system cannot find the file specified.", "no board on COM3"),
                       ("stk500_getsync() attempt 10 of 10: not in sync: resp=0x00", "pins 0 and 1"), ("verification mismatch at 0x0000", "may not work"), ("odd\nthing", "The uploader said: odd thing")):
        assert says in plugged._why(said, Plug("COM3"), plugged.LOADS["arduino:avr:uno"]), said


def test_a_silent_board_fails_the_upload():
    b = programs.build(Circuit(bare().data), "A1")
    with board(deaf=True) as s:
        assert "doesn't answer the uploader" in refused(lambda: plugged.upload(b, plugged.at())) and not s.uploads


# ---- listening

def test_uploading_then_listening_from_the_first_line():
    with board(bare()) as s:
        assert "hasn't put a program" in bench.on_it(s.root, s.d.data, plugged.at())
        bench.start(s.root, {"ref": "A1", "upload": True})
        until(lambda: ("got", "count: 3") in printed(s.root))
        rows = [r for r in bench.record(s.root).rows if r.kind == "got"]
        j = bench.now(s.root)
        assert (j["state"], j["speed"], s.uploads) == ("listening", 57600, 1), j
        assert [r.text for r in rows[:4]] == ["hello", "count: 1", "count: 2", "count: 3"], rows
        assert -.02 < rows[0].t < .06, rows[0]
        assert abs(rows[3].t - .3) < .06, rows[3]
        assert "has the program of A1" in bench.on_it(s.root, s.d.data, plugged.at()) and "changed since" not in bench.on_it(s.root, s.d.data, plugged.at())
        assert "changed since" in bench.on_it(s.root, bare(TALKS + "\n").data | {"code": {"A1": {"files": {"main.ino": "x"}}}}, plugged.at())
        bench.tell(s.root, "send", text="q\n")
        until(lambda: ("got", "got q") in printed(s.root))
        assert ("sent", "q") in printed(s.root) and "> q" in bench.record(s.root).words()
        n = s.resets
        bench.tell(s.root, "restart")
        until(lambda: s.resets > n and printed(s.root)[-1] == ("got", "count: 2"))
        again = [r for r in bench.record(s.root).rows if r.text == "hello"]
        assert len(again) == 2 and abs(again[1].t) < .06 and not any("by itself" in r.text for r in bench.record(s.root).rows)
        bench.stop(s.root)
        assert bench.now(s.root)["state"] == "ended" and "nothing is listening" in refused(lambda: bench.tell(s.root, "send", text="x"))


def test_listening_leaves_the_program_running_and_a_crash_is_noticed():
    d = bare()
    with board(d, program=program(d)) as s:
        time.sleep(.5)
        n = s.resets
        bench.start(s.root, {"ref": "A1"})
        until(lambda: [1 for k, t in printed(s.root) if t.startswith("count")])
        assert s.resets == n and not s.uploads and ("got", "hello") not in printed(s.root)
        bench.tell(s.root, "restart")
        until(lambda: ("got", "count: 2") in printed(s.root) and ("got", "hello") in printed(s.root))
        bench.tell(s.root, "send", text="x")
        note = until(lambda: next((t for k, t in printed(s.root) if "by itself" in t), None))
        assert "'hello' is only printed when it starts" in note and s.crashes == 1


def heart(root, **k):
    return bench.Heart(root, {"ref": "A1"}, **k)


def test_a_crash_in_the_middle_of_a_line_still_shows_the_greeting():
    """The chip starts again while a line is on its way, so the greeting ends that line."""
    with tempfile.TemporaryDirectory() as t:
        h, said = heart(t, greets=["hello"], met=True), []
        h.note = lambda words, *a: said.append(words)
        h.lines = [[1.0, "count: 5hello\r", False]]
        h._ended()
        assert said == ["The board restarted by itself: 'hello' is only printed when it starts"] and "printed 'hello' again" in h.falls[0][1], (said, h.falls)


def test_a_locked_file_does_not_end_the_listening():
    """Another program, such as a virus scanner, can hold the file that says how it stands for longer than anybody waits."""
    d = bare()
    with board(d, program=program(d)) as s:
        bench.start(s.root, {"ref": "A1"})
        until(lambda: bench.now(s.root)["state"] == "listening" and len(printed(s.root)) > 2)
        with open(Path(s.root) / ".atlas" / "bench" / "now.json", encoding="utf-8"):
            bench.tell(s.root, "speed", speed=19200)
            time.sleep(1.5)
        until(lambda: bench.now(s.root).get("speed") == 19200)
        assert bench.now(s.root)["state"] == "listening"
        bench.stop(s.root)
        assert bench.now(s.root)["said"] == "Stopped."


def test_an_upload_waits_until_it_can_be_told():
    """Whoever stops the board must know that a program is on its way to it."""
    with tempfile.TemporaryDirectory() as t:
        h, put = heart(t), bench._write
        waits = []
        def locked(f, value, patience=1.0):
            waits.append(patience)
            raise CommandError("now.json is locked by another program")
        try:
            bench._write = locked
            h.show(state="compiling")
            assert h.untold
            for state in ("uploading", "ended"):
                assert "is locked" in refused(lambda: h.show(state=state))
            assert waits == [1.0, 10.0, 10.0]
        finally:
            bench._write = put
        h.show(state="listening")
        assert not h.untold and bench._read(h.folder / "now.json")["state"] == "listening"


def test_unplugging_ends_it_and_says_so():
    d = bare()
    with board(d, program=program(d)) as s:
        bench.start(s.root, {"ref": "A1"})
        until(lambda: len(printed(s.root)) > 2)
        s.unplug()
        j = until(lambda: (j := bench.now(s.root))["state"] == "ended" and j)
        assert j["wrong"] and "unplugged" in j["said"] and printed(s.root)[-1] == ("note", "The board was unplugged")


def test_a_program_with_a_mistake_or_another_board_changes_nothing():
    with board(bare("void setup() { oops }\nvoid loop() {}")) as s:
        bench.start(s.root, {"ref": "A1", "upload": True})
        j = until(lambda: (j := bench.now(s.root))["state"] == "ended" and j)
        assert "doesn't compile, so the board keeps the one it had" in j["said"] and not s.uploads
        bench.start(s.root, {"ref": "A1", "upload": True, "key": "2341:123"})
        j = until(lambda: (j := bench.now(s.root))["state"] == "ended" and j)
        assert "Another board is on" in j["said"] and not s.uploads


def test_a_record_puts_pieces_together_and_the_old_ones_go():
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / ".atlas" / "bench"
        f.mkdir(parents=True)
        rows = [{"begun": 100, "board": "x"}, {"t": 101, "got": "he"}, {"t": 101.5, "got": "llo\r\nwor"}, {"t": 102, "note": "again", "zero": 102}, {"t": 102.5, "got": "a\n\nb"}, {"t": 103, "sent": "go"}]
        (f / "00004.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        r = bench.record(t)
        assert [(x.t, x.kind, x.text, x.open) for x in r.rows] == [(1, "got", "hello", False), (1.5, "got", "wor", False), (0, "note", "again", False), (.5, "got", "a", False), (.5, "got", "", False), (.5, "got", "b", False), (1, "sent", "go", False)], r.rows
        assert not r.more() and bench.record(t, 3) is None


def test_garbage_and_crash_reports_are_named():
    h = bench.Heart(Path("."), {})
    h.said = []
    h.note = lambda words, *a: h.said.append(words)
    h._odd("�" * 12)
    assert "can't be read at 9600 baud" in h.said[0]
    h.lines.append([1.0, "Guru Meditation Error: Core 1 panic'ed {LoadProhibited}", False])
    h._ended()
    assert "Crash report: Guru" in h.said[1] and len(h.falls) == 1


# ---- tests on the board

def tested(s, name, by_hand=None, wait=40):
    """Run one test on the board. by_hand: what the person does when something is wanted of them."""
    bench.start(s.root, {"ref": "A1", "tests": [name]})
    asked, over = [], threading.Event()

    def hands():
        while not over.wait(.02):
            if (w := bench.now(s.root).get("wants")) and w != (asked or [""])[-1]:
                asked.append(w)
                bench.tell(s.root, "done", said=by_hand(w) if by_hand else "no")
    threading.Thread(target=hands, daemon=True).start()
    try:
        until(lambda: bench.now(s.root)["state"] in ("listening", "ended") and (code_tests.home(s.root, name) / "board.json").is_file(), wait)
    finally:
        over.set()
    return next(r for r in code_tests.standing(s.root, s.d.data) if r["name"] == name), asked


def test_a_code_test_runs_on_the_board_beside_the_simulation():
    d = bare()
    add(d, "talk", 'wait 250 ms\ncheck A1 printed "hello"\ncheck told(A1, count) = 2\ncheck A1.D13 = low\nsend A1 "q"\nwait 150 ms\ncheck A1 printed "got q"\ncheck A1 not printed "got z"')
    with board(d) as s:
        code_tests.trial(s.root, s.d.data, "talk")
        row, asked = tested(s, "talk")
        b = row["board"]
        assert (row["state"], b["state"], asked, s.uploads, b["real"]) == ("passed", "partial", [], 1, False), b
        assert [ok for _, ok, _ in b["rows"]] == [True, True, None, True, True] and "nothing measures this pin" in b["rows"][2][2]
        assert "INCOMPLETE. 4 checks passed, but 1 can't be made there: line 4: nothing measures this pin" in code_tests.in_words(row) and "isn't a real board" in code_tests.in_words(row)
        k, text, here, there = code_tests.beside(row)[2]
        assert (k, text, here[0], there[0]) == (4, "check A1.D13 = low", True, None) and "D13 is low" in here[1]
        j = bench.now(s.root)
        assert j["said"] == "The code test talk is incomplete, because not every check can be made on the board." and j["wrong"]
        add(s.d, "talk", 'wait 1 s\ncheck A1 printed "hello"')
        assert next(iter(code_tests.standing(s.root, s.d.data)))["board"]["state"] == "old"


def test_the_person_presses_the_switch_and_the_clock_waits():
    d = lamp()
    add(d, "press", 'SW1 = open\nwait 100 ms\ncheck A1 not printed "on"\nSW1 = closed\nwait 100 ms\ncheck A1 printed "on"\ncheck A1.D9 = high')
    with board(d) as s:
        def hand(w):
            time.sleep(.6)
            s.set("D2", "closed" not in w)
            time.sleep(.2)
            return "yes"
        row, asked = tested(s, "press", hand)
        assert asked == ["Set SW1 open and RV1 to 50%", "Set SW1 closed"] and row["board"]["state"] == "partial", (asked, row["board"])
        assert "waited for you" in " ".join(row["board"]["notes"])
        row, asked = tested(s, "press")
        assert row["board"]["state"] == "failed" and "couldn't be set by hand" in code_tests.on_board(row)


def test_a_board_that_does_otherwise_fails_and_is_a_finding():
    d = lamp()
    add(d, "press", 'wait 100 ms\nSW1 = closed\nwait 100 ms\ncheck A1 printed "on"', why="the lamp")
    with board(d) as s:
        row, _ = tested(s, "press", lambda w: "yes")       # says so, but the wire is off
        assert row["board"]["state"] == "failed" and "printed nothing" in code_tests.on_board(row)
        f = next(f for f in code_tests.findings(s.root, s.d.data) if stem(f.key) == "code_test_board:press")
        assert "failed on the real board" in f.title and f.severity == "error" and "the lamp" in f.message


def test_a_crash_on_the_board_fails_its_test():
    d = bare()
    add(d, "crash", 'wait 150 ms\nsend A1 "x"\nwait 300 ms\ncheck A1 printed "hello"')
    with board(d) as s:
        row, _ = tested(s, "crash")
        assert row["board"]["state"] == "failed" and row["board"]["fell"] == 1 and "A1 restarted at" in code_tests.on_board(row), row["board"]


def test_what_comes_too_close_to_a_check_is_not_judged():
    d = bare()
    add(d, "edge", 'wait 100 ms\ncheck A1 printed "count: 1"\nwait 100 ms\ncheck A1 printed "hello"')
    with board(d) as s:
        row, _ = tested(s, "edge")
        assert row["board"]["state"] == "unsure" and [ok for _, ok, _ in row["board"]["rows"]] == [None, True] and "Too close to tell" in code_tests.on_board(row), row["board"]


def test_a_bootloader_that_does_not_answer_makes_the_start_less_sure():
    d = bare()
    with board(d, program=program(d), dull=True) as s:
        line = plugged.Line(s.address, 57600)
        began, off = line.begin()
        got = b""
        while b"hello" not in got:
            got += line.read(.05)
            assert time.perf_counter() - began < 3
        assert off == .5 and abs(time.perf_counter() - began) < off
        line.close()


def test_which_tests_cannot_run_on_a_board():
    d = lamp()
    add(d, "pins", "wait 100 ms\ncheck A1.D9 = low\ncheck V(A1.5V) > 4 V")
    add(d, "talks", 'RV1 = 30%\nwait 100 ms\ncheck A1 printed "ready"\ncheck hz(A1.D13) = 100 +- 5%')
    assert "nothing measures this pin" in (why := refused(lambda: bench.fit(d.data, "pins", "A1"))) and "a voltage" in why
    plan, can = bench.fit(d.data, "talks", "A1")
    assert len(can) == 1 and [k for _, k, _ in bench.steps(plan)] == ["set", "check", "check"] and bench.asked("RV1", .3) == "RV1 to 30%" and bench.asked("BT1", 3.3, "V") == "BT1 to 3.3 V"


def test_every_test_begins_with_the_switches_as_the_simulation_has_them():
    d = lamp()
    add(d, "press", 'SW1 = closed\nwait 100 ms\ncheck A1 printed "on"')
    add(d, "leave", 'wait 100 ms\ncheck A1 not printed "on"')
    ckt = Circuit(d.data)
    assert dict(bench.at_first(d.data, ckt, code_tests.parse(code_tests.of(d.data)["press"]["test"], d.data), {})) == {"SW1": "closed", "RV1": .5}
    assert dict(bench.at_first(d.data, ckt, code_tests.parse(code_tests.of(d.data)["leave"]["test"], d.data), {"SW1": "closed"})) == {"SW1": "open", "RV1": .5}
    b = Circuit(build(supply(5), sym("R", "R1", ohms=100), wire("PS1.+", "R1.1"), wire("PS1.-", "R1.2")).data)
    assert bench.drawn(b, "PS1") == 5 and bench.drawn(b, "R1") is None


def test_the_clock_of_a_test_stands_still_while_someone_is_busy():
    times = [(10.0, 0.0), (15.0, 1.0), (17.0, 2.0)]        # from 11 to 15 the person was busy
    got = [bench.Heart._clock(t, times) for t in (9, 10.5, 11, 14, 15, 15.5, 16.5, 17, 18)]
    assert got == [0, .5, 1, 1, 1, 1.5, 2, 2, 3], got


# ---- the assistant asks

def test_the_assistant_waits_for_the_persons_answer():
    with tempfile.TemporaryDirectory() as t:
        got = []
        th = threading.Thread(target=lambda: got.append(bench.ask(t, "upload", ref="A1", port="COM3")))
        th.start()
        a = until(lambda: bench.asking(t))
        assert "replaces what is on it" in bench.question(a) and "A1" in bench.question(a) and "COM3" in bench.question(a)
        bench.answer(t, a["at"], "seen")
        time.sleep(.3)
        assert not got
        bench.answer(t, a["at"], "no", "They said no.")
        th.join(5)
        assert got[0]["state"] == "no" and bench.asking(t) is None


def test_nobody_there_means_no():
    with tempfile.TemporaryDirectory() as t:
        assert "Colosseum didn't answer" in refused(lambda: bench.ask(t, "upload", ref="A1"))


class Stalls(plugged.Line):
    """A line to a bootloader, on a computer that is busy for this long each time after the goodbye. The program says hello as it starts."""
    def _open(self):
        self.stalls, self.starts, self.coming = [], 0, b""

    def speed(self, baud):
        self.baud = baud

    def restart(self):
        self.starts += 1

    def write(self, data):
        self.coming = b"\x14\x10"
        if data == b"Q " and (s := self.stalls.pop(0)):
            time.sleep(s)
            self.coming += b"hello\r\n"

    def _read(self, wait):
        got, self.coming = self.coming, b""
        return got


def test_a_busy_computer_neither_loses_the_first_line_nor_misjudges_the_start():
    x = Stalls("COM1", 57600)
    x.stalls = [.1, 0]
    zero, off = x.begin()
    assert x.starts == 2 and off == .015 and abs(zero - time.perf_counter() - plugged.LEAVES) < .02 and x.read() == b"" and x.baud == 57600
    x = Stalls("COM1", 57600)
    x.stalls = [.1] * 3
    zero, off = x.begin()
    assert x.starts == 3 and .1 < off < .2 and x.read() == b"hello\r\n" and x.read() == b""


def test_which_board_of_the_design_is_meant():
    d = lamp()
    assert bench.chosen(d.data) == "A1" and "has no program" in refused(lambda: bench.chosen(d.data, "SW1")) and "there is no A9" in refused(lambda: bench.chosen(d.data, "A9"))
    assert "nothing in this design" in refused(lambda: bench.chosen(Design.from_data({}).data))


# ---- what an assistant can do

@contextmanager
def assistant(root, does="", said=""):
    """The assistant's tool in this folder, with a person at the window who answers this way. Gives the tool and the questions they got."""
    from atlas.agent import server
    was, server.ROOT, asked, end = server.ROOT, root, [], threading.Event()

    def person():
        while not end.wait(.03):
            if (a := bench.asking(root)) and a["at"] not in [x["at"] for x in asked]:
                asked.append(a)
                bench.answer(root, a["at"], does, said)
    t = threading.Thread(target=person)
    if does:
        t.start()
    try:
        yield server.atlas_board, asked
    finally:
        server.ROOT = was
        end.set()
        if does:
            t.join()


def test_the_assistant_only_asks_and_a_no_leaves_the_board_alone():
    d = lamp()
    add(d, "press", 'wait 100 ms\ncheck A1 printed "on"')
    old = program(bare())
    with board(d, program=old) as s, assistant(s.root, "no", "They said no.") as (tool, asked):
        assert tool("upload") == "They said no." and tool("test") == "They said no."
        assert [(a["do"], a["ref"], a["port"]) for a in asked] == [("upload", "A1", s.address), ("test", "A1", s.address)] and asked[1]["names"] == ["press"]
        assert "replaces what is on it" in bench.question(asked[0]) and asked[0]["title"] in bench.question(asked[0]) and s.address in bench.question(asked[0])
        assert bench.now(s.root)["state"] == "ended" and bench.record(s.root) is None and bytes(s.flash[:len(old)]) == old


def test_an_answer_arrives_while_the_window_still_reads_the_question():
    with tempfile.TemporaryDirectory() as t:
        def person():
            a = until(lambda: bench.asking(t))
            with open(bench._folder(t) / "ask.json", encoding="utf-8"):
                bench.answer(t, a["at"], "no", "They said no.")
                time.sleep(.25)
        them = threading.Thread(target=person)
        them.start()
        assert bench.ask(t, "upload")["said"] == "They said no."
        them.join()
        assert bench.asking(t) is None


def test_the_assistant_hears_what_came_of_a_yes():
    with board(lamp()) as s, assistant(s.root, "done", "The program of A1 is on the board and running.") as (tool, asked):
        assert tool("upload") == "The program of A1 is on the board and running." and len(asked) == 1


def test_without_atlas_open_the_assistant_can_do_nothing_to_the_board():
    with board(lamp()) as s, assistant(s.root) as (tool, asked):
        assert "only the person there can say yes" in refused(lambda: tool("upload"))
        assert bench.asking(s.root) is None and bench.now(s.root)["state"] == "ended"


def test_the_assistant_looks_and_is_told_what_is_wrong():
    with board(lamp()) as s, assistant(s.root, "no", "no") as (tool, asked):
        assert s.address in tool("look") and "hasn't put a program on it" in tool("look")
        assert "look, read, listen" in refused(lambda: tool("erase"))
        assert "listen to it first" in refused(lambda: tool("read"))
        assert "nothing is listening" in refused(lambda: tool("send", text="g")) and "nothing is listening" in refused(lambda: tool("restart"))
        assert "no test 'nope'" in refused(lambda: tool("test", names=["nope"]))
        s.file.unlink()
        assert "No board is plugged in" in tool("look") and "plugged in" in refused(lambda: tool("upload"))
        assert not asked


def test_the_assistant_cannot_put_a_scratch_copy_on_the_board():
    from atlas import drafts
    with board(lamp()) as s, assistant(s.root, "done", "done") as (tool, asked):
        kept, drafts.current = drafts.current, lambda root: "try"
        try:
            assert "scratch copy" in refused(lambda: tool("upload")) and not asked
        finally:
            drafts.current = kept


def test_a_test_passes_on_the_board_only_when_every_check_was_made():
    got = lambda *rows, **k: code_tests.outcome({"wrong": "", "fell": 0, "ok": True, "rows": [[i, *r] for i, r in enumerate(rows)], **k})
    yes, no, unmade, close = (True, ""), (False, ""), (None, f"{code_tests.UNMADE}nothing measures this pin"), (None, "Too close to tell")
    assert got(yes, yes) == "passed" and got(yes, unmade) == "partial" and got(yes, unmade, no) == "failed" and got(yes, close, unmade) == "unsure"
    assert got(yes, fell=1) == "failed" and got(wrong="unplugged") == "failed" and got() == "unsure"


def test_a_board_whose_pins_were_moved_has_an_old_program():
    plug, text = Plug("COM3"), '#include "pins.h"\nvoid setup() { pinMode(LED_D1_PIN, OUTPUT); }\nvoid loop() {}'
    with tempfile.TemporaryDirectory() as t:
        d = saved(lamp(text), t)
        said = lambda: bench.on_it(t, d.data, plug)
        record = {"ref": "A1", "when": 1e9, "files": bench._mark(programs.of(d.data)["A1"])}
        put = lambda **more: bench._write(bench._folder(t) / "on.json", {plug.key: {**record, **more}})
        put()
        assert "wasn't kept" in said()
        put(pins=bench._pins(Circuit(d.data), "A1"))
        assert "has the program of A1" in said() and "since" not in said()
        d.apply({"do": "rename_symbol", "ref": "R1", "to": "R7"})
        assert "since" not in said(), "only a remark in the pins file is different"
        w = next(w for w in d.data["circuit"]["wires"].values() if "A1.D9" in (w["from"], w["to"]))
        w["from" if w["from"] == "A1.D9" else "to"] = "A1.D8"
        assert "Its pins have changed since" in said()
