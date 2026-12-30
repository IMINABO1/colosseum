"""Tests of what a device does: what they can say, that they pass and fail when they should, and that they notice a change. The expected answers are worked out here."""
import json
import tempfile
from pathlib import Path

import test_coupled as moving
from test_programs import coded, near, refused
from test_solve import build, supply, sym, wire

from atlas import code_tests as ct
from atlas import runs, script
from atlas.doc import COMMANDS, Design
from atlas.elec import programs, spice
from atlas.elec.circuit import Circuit
from atlas.mech import moves
from atlas.rules import check, stem

LAMP = '''#include "pins.h"
int n = 0;
void setup() { Serial.begin(115200); pinMode(9, OUTPUT); pinMode(13, OUTPUT); pinMode(2, INPUT_PULLUP); analogWrite(10, 64); Serial.println("ready"); }
void loop() { static int was = HIGH; int now = digitalRead(2); if (now != was) { was = now; Serial.println(now ? "off" : "on"); } digitalWrite(9, !now);
  digitalWrite(13, (micros() / 5000) % 2); if (Serial.available()) { char c = Serial.read(); if (c == 'g') { Serial.print("pot: "); Serial.println(analogRead(A0)); } if (c == 'x') ((void (*)())0x3F00)(); } }'''


def lamp(text=LAMP):
    return coded(text, sym("SWITCH", "SW1", closed=False), sym("LED", "D1"), sym("R", "R1", ohms=330), sym("POT", "RV1"), wire("A1.D9", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "A1.GND"), wire("SW1.1", "A1.D2"), wire("SW1.2", "A1.GND"),
                 wire("RV1.1", "A1.GND"), wire("RV1.3", "A1.5V"), wire("RV1.W", "A1.A0"))


def add(d, name, text, **k):
    return COMMANDS["set_code_test"](d, name, text, **k)


def tried(d, *texts):
    """What came of each test, run here."""
    with tempfile.TemporaryDirectory() as t:
        for i, text in enumerate(texts):
            add(d, f"t{i}", text)
        return [ct.trial(Path(t), d.data, f"t{i}") for i in range(len(texts))]


def saved(d, folder) -> Design:
    kept = Design(folder)
    kept.path.write_text(json.dumps(d.data), encoding="utf-8")
    kept.reload()
    return kept


def wrong(got):
    return [k for k, ok, _ in got["rows"] if not ok]


# ---- what a test can say

def test_a_test_is_read_into_times_and_checks():
    d = lamp()
    p = ct.parse('SW1 = open RV1 = 25%   # both\nwait 200 ms\ncheck A1 printed "a # b"\nSW1=pressed\nwait 1.5 s\nsend A1 "go\\n"\nwait 500us\ncheck told(A1, pot) = 5 +- 10%\ncheck A1.D9=high\nmay restart\nSW1 = open', d.data)
    near(p.seconds, 1.7005, 1e-9)
    assert p.drive == {"SW1": [[0, "open"], [.2, "closed"]], "RV1": [[0, .25]], "A1.serial": [[1.7, "go\n"]]}, p.drive
    a, b, c = p.checks
    assert (a.kind, a.want, a.acted, a.at) == ("printed", "a # b", 0, .2) and (b.off, b.unit, b.since, b.acted) == (.5, "", 1.7, 1.7) and (c.kind, c.want) == ("level", "high") and p.restarts


def test_what_cannot_work_is_refused_with_its_line():
    d = lamp()
    for text, says in (("wait 1 s", "checks nothing"), ("check A1.D9 = high", "nothing has run yet"), ("wait 50\ncheck A1.D9 = high", "line 1: write how long with its unit"), ("wait 0 s\ncheck A1.D9 = high", "line 1"),
                       ("SW9 = closed\nwait 1 s\ncheck A1.D9 = high", "no part 'SW9' to set; did you mean SW1"), ("R1 = 5\nwait 1 s\ncheck A1.D9 = high", "R1 can't be set"), ("SW1 = maybe\nwait 1 s\ncheck A1.D9 = high", "open or closed"),
                       ("RV1 = 130%\nwait 1 s\ncheck A1.D9 = high", "0% to 100%"), ("wait 1 s\ncheck A1.D99 = high", "no pin 'D99'"), ("wait 1 s\ncheck A1.D9 > high", "go with ="),
                       ("wait 1 s\ncheck V(A1.D9) = 5 V", "how close"), ("wait 1 s\ncheck V(A1.D9) > 5 mA", "in V, not mA"), ("wait 1 s\ncheck V(NOPE) > 5 V", "no 'NOPE' in the circuit"), ("wait 1 s\ncheck x(lid) > 5", "Begin the test with the movement"),
                       ("wait 1 s\ncheck SW1.1 printed", "write what to check"), ("wait 1 s\ncheck R1 printed \"a\"", "R1 has no program"), ("jump\nwait 1 s", "isn't something a test can do"), ("wait 1 s\ncheck lowest hz(A1.D9) > 5", "leave out lowest"),
                       ("wait 1 s\nmovement \"Go\"\ncheck A1.D9 = high", "comes first"), ('send A1 go\nwait 1 s\ncheck A1.D9 = high', "send A1 \"go")):
        refused(says, add, d, "t", text)
    assert not ct.of(d.data)
    add(d, "Lamp", "wait 1 s\ncheck A1.D9 = high")
    refused("differs only in capitals", add, d, "lamp", "wait 1 s\ncheck A1.D9 = high")


def test_a_program_that_cannot_be_run_yet_is_named():
    d = coded({"main.ino": "void setup() {}\nvoid loop() {}\n"}, sym("SUPPLY", "PS1", volts=5.0), type_="ESP32_S3_DEVKITC")
    refused("can't be run in a simulation yet", add, d, "t", 'wait 1 s\ncheck A1 printed "1"')


def test_units_and_near_misses():
    assert ct._amount("250 mV", "V", "") == .25 and ct._amount("2 cm", "mm", "") == 20 and ct._amount("-3e2", "", "") == -300 and ct._amount("30deg", "°", "") == 30
    refused("isn't a number", ct._amount, "five", "V", "")
    refused("isn't a unit of movement", ct._amount, "5 kg", None, "line 1")


# ---- running them

def test_a_lamp_a_button_a_knob_and_a_message():
    """D13 has nothing wired to it: 5 ms up and 5 ms down. D10 is on for 65 counts of 255, twice, as its timer goes up and down again. The knob gives 767 of 1023."""
    d = lamp()
    compiled = programs.build(Circuit(d.data), "A1").program
    good, bad = tried(d, '''RV1 = 25%
        wait 200 ms
        check A1 printed "ready"
        check A1.D9 = low
        check hz(A1.D13) = 100 +- 1
        check duty(A1.D13) = 50 +- 1
        check pulse(A1.D13) = 5 ms +- 1%
        check rises(A1.D13) = 20 +- 1
        check duty(A1.D10) = 25.1 +- 0.2
        check hz(A1.D9) = 0 +- 0.001
        check duty(A1.D9) = 0 +- 0.1
        SW1 = closed
        wait 20 ms
        check A1.D9 = high
        check A1 printed "on"
        check A1 not printed "ready"
        check I(R1) = 8.4 mA +- 5%
        RV1 = 75%
        wait 20 ms
        send A1 "g"
        wait 20 ms
        check told(A1, pot) = 767 +- 4
        check lowest V(A1.5V) > 4.9 V''', 'wait 50 ms\ncheck A1.D9 = high\ncheck A1 printed "on"\ncheck A1 not printed "ready"\ncheck V(A1.D9) > 3 V\ncheck told(A1, pot) > 3\ncheck pulse(A1.D9) > 1 ms\ncheck A1.D9 = low')
    assert good["ok"] and not good["wrong"], (good["wrong"], good["rows"], good["notes"])
    assert not bad["ok"] and wrong(bad) == [2, 3, 4, 5, 6, 7], bad["rows"]
    assert "A1.D9 is low" in bad["rows"][0][2] and "'ready'" in bad["rows"][1][2]
    # What is laid on D13 to see it must not change the program.
    plan = ct.parse("wait 1 s\ncheck A1.D13 = low", d.data)
    probed = ct._probed(d.data, plan)
    assert "PROBE_A1_D13" in probed["circuit"]["symbols"] and "PROBE_A1_D13" not in d.data["circuit"]["symbols"] and programs.build(Circuit(probed), "A1").program == compiled


def test_a_crash_fails_a_test_and_a_restart_only_if_it_may_not():
    d = coded('void setup() { Serial.begin(115200); Serial.println("hello"); } void loop() { if (Serial.read() == \'x\') ((void (*)())0x3F00)(); }', supply(9), wire("PS1.+", "A1.VIN"), wire("PS1.-", "A1.GND"),
              {"do": "set_props", "ref": "A1", "props": {"usb": False}})
    dip = "wait 100 ms\nPS1 = 0\nwait 200 ms\nPS1 = 9 V\nwait 200 ms\ncheck A1 printed \"hello\""
    crash, fell, may, early = tried(d, 'wait 50 ms\nsend A1 "x"\nwait 50 ms\ncheck V(A1.5V) > 4 V', dip, dip + "\nmay restart", 'PS1 = 0\nwait 20 ms\nsend A1 "x"\nwait 50 ms\ncheck A1 not printed "hello"')
    assert not crash["ok"] and not wrong(crash) and "crashed" in crash["notes"][0], crash
    assert not fell["ok"] and not wrong(fell) and "restarted" in fell["notes"][0], fell
    assert may["ok"], may
    assert not early["ok"] and any("was lost" in n for n in early["notes"]), early


def test_pulses_are_counted_from_the_whole_run_and_not_from_the_thinned_one():
    """62.5 kHz for 0.3 s is 18750 pulses, far more than the points that are kept of a voltage."""
    d = coded("void setup(){pinMode(5,OUTPUT);pinMode(6,OUTPUT);TCCR0B=TCCR0B&0xF8|1;analogWrite(5,63);analogWrite(6,191);} void loop(){}", sym("R", "R1", ohms=1000), wire("A1.D5", "R1.1"), wire("R1.2", "A1.GND"))
    got, = tried(d, "wait 100 ms\nwait 100 ms\ncheck hz(A1.D5) = 62.5 kHz +- 0.1%\ncheck duty(A1.D5) = 25 +- 0.5\ncheck duty(A1.D6) = 75 +- 0.5\ncheck rises(A1.D5) = 6250 +- 2")
    assert got["ok"], got["rows"]


def test_a_knob_turns_in_a_circuit_without_a_program():
    d = build(supply(10), sym("POT", "RV1"), sym("R", "R1", ohms=1e6), wire("PS1.+", "RV1.3"), wire("PS1.-", "RV1.1"), wire("RV1.W", "R1.1"), wire("R1.2", "PS1.-"))
    r = spice.over_time(Circuit(d.data), .03, ["R1"], "off", {"RV1": [[0, .2], [.01, .7]]})
    x, y = r["traces"][0]["x"], r["traces"][0]["y"]
    at = lambda t: y[min(range(len(x)), key=lambda i: abs(x[i] - t))]
    near(at(.005), 2, .01)
    near(at(.025), 7, .01)
    refused("from 0 to 1", spice.over_time, Circuit(d.data), .01, None, "off", {"RV1": [[0, 4]]})


def test_a_switch_starts_a_wheel():
    """The wheel's speed is the one its numbers give, as test_coupled works it out."""
    d = moving.design(*moving.wheel(), moving.VOID, sym("SUPPLY", "PS1", volts=12.0), sym("MOTOR", "M1"), sym("SWITCH", "SW1", closed=False), wire("PS1.+", "SW1.1"), wire("SW1.2", "M1.+"), wire("PS1.-", "M1.-"), spin={"M1": moving.SET})
    with tempfile.TemporaryDirectory() as t:
        moves.keep(t, moves.make(d.data, "Spin up", [], {"seconds": 5, "drive": {}}))
        text = 'movement "Spin up"\nwait 100 ms\ncheck spin = 0 +- 0.5\nSW1 = closed\nwait 400 ms\ncheck spin > 90\ncheck x(disc) = 0 cm +- 0.1\ncheck speed(disc) < 5 mm\nSW1 = open\nwait 10 ms\ncheck I(M1) = 0 A +- 5 mA'
        add(d, "wheel", text)
        got = ct.trial(Path(t), d.data, "wheel")
        assert wrong(got) == [8] and "speed(disc) is in m/s, not mm" in got["rows"][3][2] and not got["fell"], got
        assert ct.show(Path(t), d.data, "wheel")
        film = json.loads((Path(t) / ".atlas" / "motion.json").read_text(encoding="utf-8"))
        near(film["at"][-1], .51, .01)
        add(d, "lost", 'movement "Fly"\nwait 100 ms\ncheck spin = 0 +- 1')
        assert "no saved movement 'Fly'; there is Spin up" in ct.standing(Path(t), d.data)[1]["said"]


GO = """volatile long n = 0; void up() { n++; }
void setup() { Serial.begin(115200); pinMode(9, OUTPUT); attachInterrupt(digitalPinToInterrupt(2), up, RISING); Serial.println("ready"); }
void loop() { if (Serial.available()) { char c = Serial.read(); if (c == 'g') digitalWrite(9, HIGH); if (c == 's') digitalWrite(9, LOW); } static long last = 0; if (millis() - last >= 20) { last = millis(); noInterrupts(); long k = n; interrupts(); Serial.print("n: "); Serial.println(k); } }"""


def test_a_message_starts_a_motor_and_the_program_counts_its_turns():
    """180 marks a turn, so the count is half the angle in degrees."""
    d = moving.design(*moving.wheel(friction=.02), moving.VOID, *moving.UNO, *moving.POWER[:2], sym("NMOS", "Q1"), sym("D", "D1"), sym("ENCODER", "EN1"), wire("PS1.+", "M1.+"), wire("M1.-", "Q1.D"), wire("Q1.S", "PS1.-"), wire("PS1.-", "A1.GND"),
                      wire("A1.D9", "Q1.G"), wire("D1.A", "M1.-"), wire("D1.K", "M1.+"), wire("EN1.VCC", "A1.5V"), wire("EN1.GND", "A1.GND"), wire("EN1.A", "A1.D2"), code={"A1": GO}, spin={"M1": moving.SET, "EN1": {"per_turn": 180}})
    with tempfile.TemporaryDirectory() as t:
        moves.keep(t, moves.make(d.data, "Spin", [], {"seconds": 5}))
        add(d, "go", 'movement "Spin"\nwait 100 ms\ncheck A1 printed "ready"\ncheck told(A1, n) = 0\nsend A1 "g"\nwait 300 ms\ncheck A1.D9 = high\ncheck told(A1, n) > 60\ncheck spin > 120\nsend A1 "s"\nwait 100 ms\ncheck A1.D9 = low')
        got = ct.trial(Path(t), d.data, "go")
        assert got["ok"], got
        read = runs.reader(ct.home(t, "go"), 0)
        near(read.line("told(A1, n)").at(.4) * 2, read.line("spin").at(.39), .1)


# ---- how they stand

def test_a_test_notices_a_change_and_keeps_what_it_saw():
    d = lamp()
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        d.root = root
        add(d, "a", "wait 20 ms\ncheck A1.D9 = low", why="the lamp is off at first")
        add(d, "b", "SW1 = closed\nwait 20 ms\ncheck A1.D9 = low")
        states = lambda: [r["state"] for r in ct.standing(root, d.data)]
        assert states() == ["unrun", "unrun"] and {f.severity for f in ct.findings(root, d.data)} == {"warning"}
        rows = ct.run(root, d.data)
        assert states() == ["passed", "failed"], [ct.in_words(r) for r in rows]
        f, = [f for f in check(d, ("sim",)).findings if f.rule == "code_test"]
        assert f.severity == "error" and stem(f.key) == "code_test:b" and "A1.D9 is high" in f.message and "line 3" in f.message.lower(), f
        COMMANDS["waive"](d, f.key, "known")
        assert next(f for f in ct.findings(root, d.data)).waived == "known"
        before = [ct._kept(root, n)["when"] for n in "ab"]
        ct.run(root, d.data)
        assert ct._kept(root, "a")["when"] == before[0] and ct._kept(root, "b")["when"] > before[1], "only what hasn't passed runs again"
        assert runs.reader(ct.home(root, "b"), 0).line("V(A1.D9)").at(.02) > 4 and not runs.every(root)
        assert ct.show(root, d.data, "b") and not spice.stale(d.data, spice.load(root))
        COMMANDS["set_param"](d, "gap", 3)
        assert states() == ["passed", "failed"], "a dimension has nothing to do with it"
        COMMANDS["set_props"](d, "R1", {"ohms": 470.0})
        assert states() == ["old", "old"] and not ct.show(root, d.data, "a")
        COMMANDS["set_props"](d, "R1", {"ohms": 330.0})
        assert states() == ["passed", "failed"]
        COMMANDS["edit_code"](d, "A1", "main.ino", "!now", "now")
        assert states() == ["old", "old"]
        for _ in range(3):
            ct.run(root, d.data, which="all", names=["b"])
        assert len(runs._numbers(ct.home(root, "b"))) == ct.KEEP and states() == ["old", "passed"]
        COMMANDS["delete_code_test"](d, "a")
        COMMANDS["delete_code_test"](d, "b")
        assert "tests" not in d.data["rules"] and not ct.findings(root, d.data)


def test_a_program_that_does_not_compile_fails_the_test_and_says_why():
    d = lamp("void setup() { lamp(); } void loop() {}")
    got, = tried(d, "wait 10 ms\ncheck A1.D9 = low")
    assert not got["ok"] and "doesn't compile" in got["wrong"] and "main.ino line 1" in got["wrong"], got


def test_a_renamed_part_keeps_its_tests():
    d = lamp()
    add(d, "a", 'SW1 = open  # SW1 is the button\nwait 20 ms\ncheck A1 not printed "SW1"\ncheck V(SW1.1) > 4 V')
    COMMANDS["rename_symbol"](d, "SW1", "BTN")
    assert ct.of(d.data)["a"]["test"] == 'BTN = open  # SW1 is the button\nwait 20 ms\ncheck A1 not printed "SW1"\ncheck V(BTN.1) > 4 V\n'
    COMMANDS["delete_symbol"](d, "BTN")
    with tempfile.TemporaryDirectory() as t:
        row, = ct.standing(Path(t), d.data)
        assert row["state"] == "wrong" and "BTN" in row["said"] and ct.findings(Path(t), d.data)[0].severity == "error"


def test_the_script_holds_them_and_says_what_is_wrong():
    d = lamp()
    add(d, "a", "wait 20 ms\ncheck A1.D9 = low", why="off at first")
    with tempfile.TemporaryDirectory() as t:
        d = saved(d, t)
        text = script.written(d.data)
        assert "with rules.tests:" in text and "check A1.D9 = low" in text
        assert script.save(d, text.replace("wait 20 ms", "wait 30 ms"), text)
        assert ct.of(d.data)["a"] == {"test": "wait 30 ms\ncheck A1.D9 = low\n", "why": "off at first"}
        text = script.written(d.data)
        refused("no part 'SW7'", script.save, d, text.replace("wait 30 ms", "SW7 = open"), text)


def test_the_example_can_be_saved_as_it_is():
    assert "check A1.D9 = high" in ct.example(lamp().data)
    for d in (lamp(), build(supply(5), sym("R", "R1", ohms=100), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-"), {"do": "add_label", "net": "OUT", "at": [30, 30], "to": "R1.1"})):
        text = ct.example(d.data)
        add(d, "first", text)
        for line in text.splitlines()[1:]:
            if line.startswith(("# check", "# send")):      # what it offers can be used as well
                add(d, "more", text + line[2:])


def test_the_assistant_can_run_them():
    d = lamp()
    add(d, "a", "wait 20 ms\ncheck A1.D9 = low")
    add(d, "b", 'wait 20 ms\ncheck A1 printed "never"')
    from atlas.agent import server
    with tempfile.TemporaryDirectory() as t:
        saved(d, t)
        was, server.ROOT = server.ROOT, Path(t)
        try:
            assert "a: not run yet" in server.atlas_tests(run="none")
            said = server.atlas_tests()
            assert "a: passed, 1 check" in said and "b: FAILED" in said and "A1 printed 1 line" in said, said
            assert "V(A1.D9)" in server.atlas_read(["V(A1.D9)"], of_test="a")[1]
        finally:
            server.ROOT = was


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
