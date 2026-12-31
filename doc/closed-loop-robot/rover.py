"""The robot to build: two driven wheels, a sonar and an Arduino Uno that stops it before a wall, with a second Uno that measures what it really does.

    python rover.py FOLDER      saves the design there, to open in Atlas

Sizes and ratings are those of the parts in the plan. Four things are assumed and have to be checked on the real parts: the 20 slots of the encoder discs, the switch's resistance at 5 V, the size of the motors' shafts, and that both motors are equally fast.
The checks of the circuit look at it with the motors on, which is when it has the most to carry. The simulation runs the program, so there they start on "g" and stop before the wall.
"""
import sys
from pathlib import Path

import atlas.drives  # noqa: F401
import atlas.mech.commands  # noqa: F401
from atlas.doc import Design

WHEEL, TREAD, TRACK, SLOTS = 63.0, 11.0, 118.0, 20
SHAFT, REACH, BORE = 5.4, 37.0, 5.6     # mm. The motor's shaft comes out on both sides, 37 mm from end to end, and a wheel sits on the outer end
STOP_US = 2300              # an echo shorter than this, 39 cm, switches the motors off
PROGRAM = """// Drives to a wall and stops before it. It never starts by itself: it waits for a g on the serial line, and an s stops it.
const int TRIG = 7, ECHO = 8, GO = 9;
const long NEAR = %d, LONGEST = 6000;    // us of echo, ms of driving
const int SILENT = 3;                     // so many pings in a row without an echo stop it too
bool going = false;
unsigned long began;
int silent = 0;

void stop(const char* why, long us) {
  digitalWrite(GO, LOW);
  if (going) { Serial.print("off: "); Serial.print(us); Serial.print(" "); Serial.println(why); }
  going = false;
}

void setup() {
  digitalWrite(GO, LOW);
  pinMode(GO, OUTPUT);
  pinMode(TRIG, OUTPUT);
  pinMode(ECHO, INPUT);
  Serial.begin(115200);
  Serial.println("rover ready");
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 's') stop("told to", 0);
    if (c == 'g' && !going) { going = true; silent = 0; began = millis(); digitalWrite(GO, HIGH); }
  }
  if (!going) return;
  digitalWrite(TRIG, HIGH); delayMicroseconds(10); digitalWrite(TRIG, LOW);
  long us = pulseIn(ECHO, HIGH, 30000);
  Serial.print("us: "); Serial.println(us);
  silent = us > 0 ? 0 : silent + 1;
  if (us > 0 && us < NEAR) stop("wall", us);
  else if (silent >= SILENT) stop("no echo", us);
  else if (millis() - began > LONGEST) stop("too long", us);
  delay(25);
}
"""


def part(name, *features, material):
    return {"do": "add_part", "name": name, "material": material, "features": [{"id": f"f{i}", **f} for i, f in enumerate(features)]}


def at(name, x, y, z, up=1):
    return {"type": "connector", "name": name, "origin": [x, y, z], "z": [0, 0, up], "x": [1, 0, 0]}


def slab(name, size, material):
    """A bought part as a block of its size and weight, with a connector under it."""
    return part(name, {"type": "box", "size": size}, at("under", 0, 0, 0, -1), at("top", 0, 0, size[2]), material=material)


def symbol(kind, ref, **props):
    spot = [6 * (sum(map(ord, ref)) % 17), -6 * (len(kind) + ord(ref[-1]) % 7)]
    return {"do": "add_symbol", "type": kind, "ref": ref, "at": spot, **({"props": props} if props else {})}


def commands(rpm=(200, 200), stall_nm=.078, near=STOP_US):
    wire = lambda a, b: {"do": "connect", "a": a, "b": b}
    side = lambda y, s: {"type": "connector", "name": "left" if s > 0 else "right", "origin": [-45, y, -11], "z": [0, s, 0], "x": [1, 0, 0]}
    hub = {"type": "connector", "name": "hub", "origin": [0, 0, 0], "z": [0, -1, 0], "x": [1, 0, 0]}
    wheel = [{"type": "cylinder", "d": WHEEL, "h": TREAD, "axis": "Y"}, {"type": "cylinder", "d": BORE, "h": TREAD + 2, "axis": "Y", "op": "cut"}, hub]
    edge = TRACK / 2 - TREAD / 2 - 1
    shaft = {"type": "cylinder", "d": SHAFT, "h": REACH, "axis": "Y", "at": [-17, -REACH / 2, 7]}
    skid = WHEEL / 2 + 11           # the plate lies on the motors, whose shafts are 11 mm under it
    out = [
        part("base", {"type": "box", "size": [160, 2 * edge, 4]},
             {"type": "box", "size": [8, 8, skid - 7], "at": [60, 0, 7 - skid]}, {"type": "cylinder", "d": 14, "h": 12, "axis": "Y", "at": [60, -6, 7 - skid]},
             side(edge, 1), side(-edge, -1), at("cells", -36, 0, 4), at("robot", 40, 0, 4), at("motor_l", -28, edge - 12, 0, -1), at("motor_r", -28, 12 - edge, 0, -1), material="acrylic"),
        slab("cells", [64, 70, 19], "PLA"), slab("uno", [68.6, 53.4, 4], "FR4"), slab("breadboard", [55, 83, 7], "ABS"),
        part("motor", {"type": "box", "size": [70, 22, 18]}, shaft, {**at("under", 0, 0, 18), "z": [0, 0, 1]}, material="nylon"),
        part("wheel_l", *wheel, material="rubber"), part("wheel_r", *wheel, material="rubber"),
        {"do": "add_component", "part": "base", "at": [0, 0, skid], "ground": True},
        *({"do": "add_component", "part": p, "id": i} for p, i in (("cells", "cells"), ("uno", "robot"), ("uno", "gauge"), ("breadboard", "bench"), ("motor", "motor_l"), ("motor", "motor_r"), ("wheel_l", "wheel_l"), ("wheel_r", "wheel_r"))),
        *({"do": "add_joint", "id": f"on_{i}", "a": f"base.{i}", "b": f"{i}.under"} for i in ("cells", "robot", "motor_l", "motor_r")),
        {"do": "add_joint", "id": "on_bench", "a": "cells.top", "b": "bench.under"}, {"do": "add_joint", "id": "on_gauge", "a": "bench.top", "b": "gauge.under"},
        {"do": "add_joint", "id": "l", "a": "base.left", "b": "wheel_l.hub", "type": "revolute", "offset": 1}, {"do": "add_joint", "id": "r", "a": "base.right", "b": "wheel_r.hub", "type": "revolute", "offset": 1},
        # the robot
        symbol("ARDUINO_UNO", "A1", usb=True, pins={"D9": "high"}), symbol("BATTERY_4AA", "BT1"), symbol("NMOS", "Q1", part="SparkFun COM-24144", v_gs_th=2.0, v_gs_on=5.0, r_on=.05, amps_max=5.0, v_ds_max=55.0, v_gs_max=16.0, theta_ja=62.0), symbol("D", "D1", part="1N4001", v_reverse_max=50.0),
        symbol("R", "R1", ohms=220), symbol("R", "R2", ohms=10000), symbol("R", "RS1", ohms=.1, watts=1.0), symbol("SONAR", "US1"),
        *(symbol("MOTOR", m, volts=6.0, v_max=7.0, ohms=4.0, amps_run=.16) for m in ("M1", "M2")),
        *(wire("BT1.+", f"{m}.+") for m in ("M1", "M2")), *(wire(f"{m}.-", "Q1.D") for m in ("M1", "M2")), wire("D1.A", "Q1.D"), wire("D1.K", "BT1.+"),
        wire("Q1.S", "RS1.1"), wire("RS1.2", "BT1.-"), wire("BT1.-", "A1.GND"), wire("A1.D9", "R1.1"), wire("R1.2", "Q1.G"), wire("Q1.G", "R2.1"), wire("R2.2", "A1.GND"),
        wire("US1.VCC", "A1.5V"), wire("US1.GND", "A1.GND"), wire("US1.TRIG", "A1.D7"), wire("US1.ECHO", "A1.D8"),
        # what measures it
        symbol("ARDUINO_UNO", "A2", usb=True), *(symbol("ENCODER", e, part="slot sensor, Adafruit 3986, on a 20 slot disc") for e in ("EN1", "EN2")), symbol("R", "R3", ohms=10000), symbol("R", "R4", ohms=1500),
        wire("A2.GND", "A1.GND"), *(w for e, pin in (("EN1", "D2"), ("EN2", "D3")) for w in (wire(f"{e}.VCC", "A2.5V"), wire(f"{e}.GND", "A2.GND"), wire(f"{e}.A", f"A2.{pin}"))),
        wire("A1.D9", "A2.D4"), wire("US1.ECHO", "A2.D5"), wire("Q1.S", "A2.A0"), wire("BT1.+", "R3.1"), wire("R3.2", "A2.A1"), wire("A2.A1", "R4.1"), wire("R4.2", "A2.GND"),
        {"do": "mount_sensor", "part": "US1", "component": "base", "at": [80, 0, 20], "facing": [1, 0, 0]},
    ]
    for j, m, e, back, n in (("l", "M1", "EN1", False, rpm[0]), ("r", "M2", "EN2", True, rpm[1])):
        out += [{"do": "wire_joint", "joint": j, "part": m, "settings": {"rpm": n, "stall_nm": stall_nm, "reverse": back}}, {"do": "wire_joint", "joint": j, "part": e, "settings": {"per_turn": SLOTS}}]
    return [*out, {"do": "set_code", "ref": "A1", "files": {"main.ino": PROGRAM % near}},
            {"do": "set_drive", "robot": "A1", "gauge": "A2", "go": "A1.D9", "base": "base"}]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    d = Design(root)
    d.apply(commands())
    print(f"Saved in {root}")
