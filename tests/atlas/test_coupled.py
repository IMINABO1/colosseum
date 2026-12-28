"""The circuit, its programs and the assembly on one clock, against answers worked out by hand."""
import math
import re
import sys
import time

import numpy as np

from test_motion import G, around, box, make, near, part, put
from test_solve import sym, wire

from atlas import runs
from atlas.doc import COMMANDS, CommandError
from atlas.mech.motion import simulate, solid_of
from atlas.mech.model import Model
from atlas.mech.wired import motor
from atlas.elec.circuit import Circuit

VOID = around(place="space", medium="vacuum", floor=False)


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
        return
    raise AssertionError(f"not refused: {words}")


def design(*cmds, code=None, **ties):
    d = make(*cmds)
    for ref, text in (code or {}).items():
        COMMANDS["set_code"](d, ref, {"main.ino": text})
    for joint, what in ties.items():
        for ref, settings in what.items():
            COMMANDS["wire_joint"](d, joint, ref, settings)
    return d


def wheel(size=60, **joint):
    """A steel plate that turns about its middle on a post."""
    return [part("post", {"type": "box", "size": [10, 10, 40]}, {"type": "connector", "name": "pin", "origin": [0, 0, 40], "z": [0, 0, 1]}),
            part("disc", {"type": "box", "size": [size, size, 5]}, {"type": "connector", "name": "hub", "origin": [0, 0, 0], "z": [0, 0, -1]}),
            put("post", ground=True), put("disc"), {"do": "add_joint", "id": "spin", "a": "post.pin", "b": "disc.hub", "type": "revolute", **joint}]


def arm(length=100, material="PLA", **joint):
    """A bar that turns about a level axis at its end, level itself when the joint is at 0."""
    return [part("post", {"type": "box", "size": [10, 10, 10]}, {"type": "connector", "name": "pin", "origin": [0, 5, 5], "z": [0, 1, 0], "x": [1, 0, 0]}),
            part("bar", {"type": "box", "size": [length, 5, 5], "at": [length / 2, 0, 0]}, {"type": "connector", "name": "end", "origin": [0, -2.5, 2.5], "z": [0, -1, 0], "x": [1, 0, 0]}, material=material),
            put("post", ground=True), put("bar"), {"do": "add_joint", "id": "lift", "a": "post.pin", "b": "bar.end", "type": "revolute", **joint}]


def cart(*more, far=400):
    """A block on a slide, and a wall in front of it."""
    return [part("rail", {"type": "box", "size": [20, 20, 20]}, {"type": "connector", "name": "out", "origin": [10, 0, 10], "z": [1, 0, 0]}),
            part("block", {"type": "box", "size": [30, 30, 20]}, {"type": "connector", "name": "back", "origin": [-15, 0, 10], "z": [-1, 0, 0]}, material="PLA"),
            box("wall", 5, 200, 200), put("rail", ground=True), put("block"), put("wall", at=[far, 0, -90], ground=True), {"do": "add_joint", "id": "slide", "a": "rail.out", "b": "block.back", "type": "slider"}, *more]


def trace(r, name):
    t = next(t for t in r["traces"] if t["name"] == name)
    return np.array(t["x"]), np.array(t["y"])


def told(r, word, ref="A1"):
    return [(t, float(s.split(word)[1].split()[0])) for t, s in r["told"][ref] if word in s]


POWER = [sym("SUPPLY", "PS1", volts=12.0), sym("MOTOR", "M1"), wire("PS1.+", "M1.+"), wire("PS1.-", "M1.-")]
SET = {"rpm": 200, "stall_nm": .5}


def test_a_motor_speeds_up_as_its_numbers_say():
    d = design(*wheel(), VOID, *POWER, spin={"M1": SET})
    m = motor(Circuit(d.data), "M1", SET)
    k, ohm, share, w0 = m["push"], 6.0, 1 - m["lost"], 200 * math.pi / 30
    near(k, (12 - .35 * 6) / w0, 1e-6)
    near(share * k * (2 - .35), .5, 1e-6)
    s = solid_of(Model.of(d).components["disc"])
    inertia = m["rotor"] + s.inertia[2, 2] * 7850
    tau = inertia * ohm / (share * k * k)
    r = simulate(d.data, d.params, .5, ["spin", "I(M1)"])
    t, a = trace(r, "spin")
    want = np.degrees(w0 * (t - tau * (1 - np.exp(-t / tau))))
    assert np.abs(a - want).max() < .01 * want[-1], (np.abs(a - want).max(), want[-1])
    x, i = trace(r, "I(M1)")
    late = i[x > .45].mean()
    assert abs(late - (.35 + 1.65 * math.exp(-.475 / tau))) < .01, late


def test_reversed_it_turns_the_other_way():
    d = design(*wheel(), VOID, *POWER, spin={"M1": {**SET, "reverse": True}})
    _, a = trace(simulate(d.data, d.params, .2, ["spin"]), "spin")
    assert a[-1] < -50


HOLDS = .0031 * G * .05     # what the bar of arm() needs to stay level, in N m
RAISED = [[0, 90], [1, 90], [2, 20], [3, 20], [4, 90]]


def raised(share, plan=RAISED, seconds=6, two=False, limits=None, **k):
    """The arm hangs, is told to go up and come back down, and has this share of the strength to hold it level. Returns what is said about its motors, and where it was."""
    joint = {"value": 90, "torque_nm": HOLDS * share, "friction": 0, **({"limits": limits} if limits else {})}
    d = design(*arm(**joint), around(medium="vacuum", floor=False))
    if two:
        d.data["assembly"]["joints"]["other"] = dict(d.data["assembly"]["joints"]["lift"])
    r = simulate(d.data, d.params, seconds, ["lift"], drive={j: plan for j in ("lift", "other")[:1 + two]}, **k)
    return [x for x in r["over"] if "motor" in x], trace(r, "lift")


def test_a_motor_that_falls_behind_and_catches_up_is_said():
    """It can only lift the arm to where cos(angle) is its share, and is back in place at the end."""
    said, (t, y) = raised(.7)
    assert abs(y[-1] - 90) < 3 and y.min() > 30, (y[-1], y.min())
    late = np.abs(np.interp(t, *zip(*RAISED)) - y)
    worst = int(late.argmax())
    assert len(said) == 1 and said[0].startswith(f"The motor on lift fell {late[worst]:.0f}° behind, ") and "at its full strength" in said[0] and "is too weak" in said[0], said
    near(float(re.search(r"([\d.]+) s in", said[0])[1]), t[worst], .01)


def test_two_motors_on_one_hinge_are_said_once():
    said, _ = raised(.35, two=True)
    assert len(said) == 1 and said[0].startswith("The motors on lift and other fell ") and "N·m each is too weak" in said[0], said
    said, (t, y) = raised(.35, [[0, 90], [1, 90], [2, 20]], 4, two=True)
    assert len(said) == 1 and said[0].startswith("The motors on lift and other are ") and "at the end: " in said[0], said


def test_a_motor_that_keeps_up_is_not_said():
    """Nor one that is told to jump, to be elsewhere at once or to swing fast, and gets there as soon as it can, nor one that comes free after a jam."""
    assert raised(1.2)[0] == []
    assert raised(5, [[0, 90], [1, 90], [1, 0]], 2)[0] == []
    assert raised(5, [[0, 20], [1, 20]], 2)[0] == []
    assert raised(12, {"follow": "90 + 20 * sin(1800 * t)"}, 2)[0] == []
    assert raised(5, jam={"lift": [1.2, 1.5]})[0] == []


def test_a_motor_that_swings_too_fast_for_it_is_said():
    """It passes where it should be twice a swing, which isn't catching up."""
    said, _ = raised(1.2, {"follow": "90 + 20 * sin(1800 * t) * (t < 2)"}, 5)
    assert len(said) == 1 and "at its full strength" in said[0], said


def test_a_joint_held_by_its_limits_is_not_blamed_on_the_motor():
    said, _ = raised(5, limits=[50, 120])
    assert len(said) == 1 and "30° behind" in said[0] and "limits stop it at 50°" in said[0] and "too weak" not in said[0], said


def test_a_motor_that_is_too_weak_stands_still_and_says_so():
    """300 mm of steel weighs 0.087 N m, more than the motor's 0.06 but less than it and the rubbing of its gears can hold."""
    small = [POWER[0], sym("MOTOR", "M1", ohms=60.0, amps_run=.02), *POWER[2:]]
    d = design(*arm(300, "steel"), around(medium="vacuum", floor=False), *small, lift={"M1": {"rpm": 200, "stall_nm": .06, "reverse": True}})
    near(solid_of(Model.of(d).components["bar"]).volume * 7850 * G * .15, .087, .02)
    r = simulate(d.data, d.params, .5, ["lift", "I(M1)"])
    assert abs(trace(r, "lift")[1][-1]) < .5 and any("couldn't turn lift" in x for x in r["over"]), (trace(r, "lift")[1][-1], r["over"])
    near(trace(r, "I(M1)")[1][-1], .2, .01)
    d = design(*arm(300, "steel"), around(medium="vacuum", floor=False), *small, lift={"M1": {"rpm": 200, "stall_nm": .09, "reverse": True}})
    assert trace(simulate(d.data, d.params, 1, ["lift"]), "lift")[1][-1] < -5


def test_a_motor_that_is_turned_makes_no_power_from_nothing():
    """Let go with the wheel spinning and the motor shorted: the current brakes it, and its gears rub on top of that."""
    d = design(*wheel(), VOID, sym("SUPPLY", "PS1", volts=12.0), sym("MOTOR", "M1"), sym("R", "R1", ohms=1.0), sym("R", "R2", ohms=1000), wire("PS1.+", "R2.1"), wire("R2.2", "PS1.-"),
               wire("M1.+", "R1.1"), wire("R1.2", "M1.-"), wire("M1.-", "PS1.-"), spin={"M1": SET})
    r = simulate(d.data, d.params, .5, ["spin", "I(M1)", "spin(disc)"], throw={"disc": {"spin": [0, 0, 20]}})
    m = motor(Circuit(d.data), "M1", SET)
    inertia = m["rotor"] + solid_of(Model.of(d).components["disc"]).inertia[2, 2] * 7850
    t, w = trace(r, "spin(disc)")
    x, i = map(np.array, r["signals"]["amps"]["M1.+"])
    for at in (.005, .01, .02, .03):
        speed, amps = np.interp(at, t, w), abs(np.interp(at, x, i))
        near(amps, m["push"] * speed / 7, .025)     # its coil makes the current lag by half a millisecond
        near(-inertia * np.interp(at, t[:-1], np.diff(w) / np.diff(t)), m["push"] * amps * (1 + m["lost"]) + m["rubs"], .01)


SWEEP = """#include <Servo.h>
Servo s; void setup() { s.attach(9); s.writeMicroseconds(1500); } void loop() {}"""
UNO = [sym("ARDUINO_UNO", "A1", usb=True)]


def test_a_servo_goes_where_its_pulses_say():
    d = design(*arm(), around(medium="vacuum", floor=False), *UNO, sym("SERVO", "M1"), sym("SUPPLY", "PS1", volts=5.0), wire("PS1.+", "M1.VCC"), wire("PS1.-", "M1.GND"), wire("M1.GND", "A1.GND"), wire("A1.D9", "M1.SIG"),
               code={"A1": SWEEP}, lift={"M1": {"at_1ms": 0, "at_2ms": 90}})
    r = simulate(d.data, d.params, 1.0, ["lift", "I(M1.VCC)"])
    t, a = trace(r, "lift")
    # It hangs back by as much as it takes to hold the arm.
    assert 43.5 < a[-1] < 45.2, a[-1]
    assert not any("still pushing" in x for x in r["over"]), r["over"]


COUNT = """volatile long n = 0; void a() { if (digitalRead(2) == digitalRead(3)) n--; else n++; }
void setup() { Serial.begin(115200); pinMode(9, OUTPUT); attachInterrupt(0, a, CHANGE); analogWrite(9, 128); }
void loop() { delay(50); noInterrupts(); long k = n; interrupts(); Serial.print("n: "); Serial.println(k); if (k > 300) analogWrite(9, 0); }"""


def test_a_program_drives_a_motor_and_counts_its_turns():
    d = design(*wheel(friction=.02), VOID, *UNO, *POWER[:2], sym("NMOS", "Q1"), sym("D", "D1"), sym("ENCODER", "EN1"), wire("PS1.+", "M1.+"), wire("M1.-", "Q1.D"), wire("Q1.S", "PS1.-"), wire("PS1.-", "A1.GND"), wire("A1.D9", "Q1.G"),
               wire("D1.A", "M1.-"), wire("D1.K", "M1.+"), wire("EN1.VCC", "A1.5V"), wire("EN1.GND", "A1.GND"), wire("EN1.A", "A1.D2"), wire("EN1.B", "A1.D3"), code={"A1": COUNT}, spin={"M1": SET, "EN1": {"per_turn": 180}})
    r = simulate(d.data, d.params, 1.2, ["spin", "I(M1)"])
    t, a = trace(r, "spin")
    said = told(r, "n: ")
    assert len(said) > 15
    for when, n in said:
        assert abs(n - np.interp(when, t, a)) < 1.5 + .002 * abs(np.gradient(a, t)).max(), (when, n, np.interp(when, t, a))
    assert said[-1][1] > 300 and said[-1][1] - said[-3][1] < 3, said[-4:]


PING = """void setup() { Serial.begin(115200); pinMode(7, OUTPUT); pinMode(8, INPUT); }
void loop() { digitalWrite(7, HIGH); delayMicroseconds(10); digitalWrite(7, LOW); long us = pulseIn(8, HIGH, 40000); Serial.print("us: "); Serial.println(us); delay(20); }"""


def test_a_distance_sensor_sees_the_wall_come_closer():
    d = design(*cart(), around(gravity=0, floor=False), *UNO, sym("SONAR", "US1"), wire("US1.VCC", "A1.5V"), wire("US1.GND", "A1.GND"),
               wire("US1.TRIG", "A1.D7"), wire("US1.ECHO", "A1.D8"), code={"A1": PING})
    COMMANDS["mount_sensor"](d, "US1", "block", [15, 0, 10], [1, 0, 0])
    r = simulate(d.data, d.params, 1.0, ["slide"], drive={"slide": [[0, 0], [.2, 0], [1, 200]]})
    t, x = trace(r, "slide")
    x = x * 1000
    said = told(r, "us: ")
    assert len(said) > 20
    for when, us in said:
        # From the sensor, 40 mm out from the middle of the rail, to the wall's near side, there and back at 343 m/s.
        far = 400 - 2.5 - 40 - np.interp(when - us * 1e-6, t, x)
        near(us, 2 * far / 1000 / 343.2 * 1e6, .012)


FEEL = """#include <Wire.h>
int16_t two() { int16_t v = Wire.read() << 8; return v | Wire.read(); }
void setup() { Serial.begin(115200); Wire.begin(); Wire.setClock(400000); Wire.beginTransmission(0x68); Wire.write(0x6B); Wire.write(0); Wire.write(0); Wire.endTransmission(); Wire.beginTransmission(0x68); Wire.write(0x1A); Wire.write(3); Wire.endTransmission(); }
void loop() { delay(10); Wire.beginTransmission(0x68); Wire.write(0x3B); Wire.endTransmission(false); Wire.requestFrom(0x68, 14);
  float ax = two() / 16384.0, ay = two() / 16384.0, az = two() / 16384.0; two(); float gx = two() / 131.0, gy = two() / 131.0, gz = two() / 131.0;
  Serial.print("ax: "); Serial.print(ax, 3); Serial.print(" ay: "); Serial.print(ay, 3); Serial.print(" az: "); Serial.print(az, 3); Serial.print(" gx: "); Serial.print(gx); Serial.print(" gz: "); Serial.println(gz); }"""


def test_a_motion_sensor_feels_gravity_and_turning():
    d = design(*wheel(200), around(medium="vacuum", floor=False), *UNO, sym("MPU6050", "U1"), wire("U1.VCC", "A1.5V"), wire("U1.GND", "A1.GND"), wire("U1.SCL", "A1.A5"), wire("U1.SDA", "A1.A4"), code={"A1": FEEL})
    COMMANDS["mount_sensor"](d, "U1", "disc", [80, 0, 5])
    r = simulate(d.data, d.params, .8, ["spin"], drive={"spin": [[0, 0], [.1, 0], [.8, 210]]})
    late = lambda w: np.mean([v for t, v in told(r, w) if t > .4])
    early = lambda w: np.mean([v for t, v in told(r, w) if t < .1])
    w = math.radians(300)
    near(early("az: "), 1, .01)
    assert abs(early("gz: ")) < .1 and abs(early("ax: ")) < .01
    near(abs(late("gz: ")), 250.1, .005)       # as much as its smallest range can show
    near(late("ax: "), -w * w * .08 / G, .02)
    near(late("az: "), 1, .01)


BUMP = """void setup() { Serial.begin(115200); pinMode(4, INPUT_PULLUP); pinMode(5, INPUT_PULLUP); pinMode(9, OUTPUT); digitalWrite(9, HIGH); }
void loop() { if (!digitalRead(4)) { digitalWrite(9, LOW); Serial.print("hit: "); Serial.println(millis()); while (1); } if (!digitalRead(5)) { Serial.print("end: "); Serial.println(millis()); delay(500); } }"""


def test_a_bumper_and_an_end_switch_tell_the_program():
    d = design(*cart(far=150), around(gravity=0, floor=False), *UNO, *POWER[:2], sym("NMOS", "Q1"), sym("D", "D1"), sym("SWITCH", "SW1"), sym("SWITCH", "SW2"), wire("PS1.+", "M1.+"), wire("M1.-", "Q1.D"), wire("Q1.S", "PS1.-"), wire("PS1.-", "A1.GND"),
               wire("A1.D9", "Q1.G"), wire("D1.A", "M1.-"), wire("D1.K", "M1.+"), wire("SW1.1", "A1.D4"), wire("SW1.2", "A1.GND"), wire("SW2.1", "A1.D5"), wire("SW2.2", "A1.GND"), code={"A1": BUMP},
               slide={"M1": {"mm_s": 200, "stall_n": 20}, "SW2": {"closes_above": 60}})
    COMMANDS["mount_sensor"](d, "SW1", "block")
    r = simulate(d.data, d.params, 1.0, ["slide", "I(M1)"], damage=False)
    t, x = trace(r, "slide")
    x = x * 1000
    hit, end = told(r, "hit: ")[0][0], told(r, "end: ")[0][0]
    assert abs(np.interp(end, t, x) - 60) < 1, (end, np.interp(end, t, x))
    gap = 150 - 2.5 - 40
    assert abs(np.interp(hit, t, x) - gap) < 1.5, (hit, np.interp(hit, t, x), gap)
    y, i = trace(r, "I(M1)")
    assert abs(i[y > hit + .1]).max() < .02


def test_motors_that_react_to_what_happens():
    d = design(*arm(torque_nm=.3), around(medium="vacuum", floor=False))
    r = simulate(d.data, d.params, 1.0, ["lift"], drive={"lift": {"follow": "20 * sin(360 * t)"}})
    t, a = trace(r, "lift")
    assert np.abs(a - 20 * np.sin(2 * math.pi * t))[t > .1].max() < .8, np.abs(a - 20 * np.sin(2 * math.pi * t))[t > .1].max()
    r = simulate(d.data, d.params, 2.0, ["lift"], drive={"lift": {"torque": "pid(30 - lift, 0.0002, 0.001, 0.000012)", "every": 0.002}})
    near(trace(r, "lift")[1][-1], 30, .02)
    refused("no nonsense()", simulate, d.data, d.params, 1, [], drive={"lift": {"torque": "nonsense(2)"}})
    refused("is no joint", simulate, d.data, d.params, 1, [], drive={"lift": {"follow": "2 * other"}})
    refused("so it takes a torque", simulate, d.data, d.params, 1, [], drive={"lift": {"force": "2"}})


def test_what_can_be_tied_and_what_not():
    d = design(*wheel(), *POWER, sym("R", "R1"), sym("SWITCH", "SW1"), sym("SONAR", "US1"))
    tie = lambda *a: COMMANDS["wire_joint"](d, *a)
    refused("can be tied to a motor", tie, "spin", "R1", {})
    refused("it needs rpm", tie, "spin", "M1", {})
    refused("for a joint that slides", tie, "spin", "M1", {"mm_s": 20, "rpm": 10})
    refused("at most", tie, "spin", "M1", {"rpm": 200, "stall_nm": 5})
    refused("closes_above or closes_below", tie, "spin", "SW1", {})
    tie("spin", "M1", {"rpm": 200})
    tie("spin", "SW1", {"closes_above": 90})
    COMMANDS["rename_symbol"](d, "M1", "M2")
    assert list(d.data["assembly"]["joints"]["spin"]["wired"]) == ["M2", "SW1"]
    COMMANDS["mount_sensor"](d, "US1", "disc", [0, 0, 0], [0, 0, 2])
    refused("is tied to a joint", COMMANDS["mount_sensor"], d, "SW1", "disc")
    COMMANDS["delete_symbol"](d, "SW1")
    COMMANDS["delete_symbol"](d, "US1")
    assert list(d.data["assembly"]["joints"]["spin"]["wired"]) == ["M2"] and "carries" not in d.data["assembly"]["components"]["disc"]
    COMMANDS["unwire_joint"](d, "spin", "M2")
    assert "wired" not in d.data["assembly"]["joints"]["spin"]
    refused("inputs would do nothing", simulate, d.data, d.params, 1, [], inputs={"SW1": [[0, "open"]]})


def test_a_run_with_its_circuit_can_be_read_later():
    import tempfile
    from pathlib import Path

    from atlas.mech import motion
    d = design(*wheel(), VOID, *POWER, spin={"M1": SET})
    with tempfile.TemporaryDirectory() as root:
        n = motion.save(Path(root), d.data, simulate(d.data, d.params, .3, ["spin"]), {"seconds": .3})
        read = runs.reader(Path(root), n)
        assert abs(read.line("I(M1)").at(.0008) - 1.6) < .3
        near(read.line("M1").at(.2), 12, .01)
        assert read.line("spin").at(.3) > 100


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
