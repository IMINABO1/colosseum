"""The measuring board: a second Arduino Uno on the robot that only watches. Its program is written from what it is wired to, and what it prints is read here."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import numpy as np

from ..doc import CommandError
from . import mcu
from .circuit import Circuit
from .library import props_of

SPEED = 250000
EVERY = .005            # s from one line of analog readings to the next
REF, STEPS = 1.1, 1023  # V: the chip's own reference, which can be 10 % off
LOOSE = .1

PROGRAM = """// Written by Atlas from what %(ref)s is wired to, and written again when that changes. It only measures and never drives a pin.
// E <number> <us> <pins>   the pins it watches, in hex, each time one of them changes
// A <number> <us> <mean> <least> <most>...  each analog pin since the last such line, in steps of the chip's own 1.1 V / 1023
// P <number> <us>          the answer to a p, to compare clocks
// The number is that of the last change, so that none can be missing without a trace.
const byte LOOK_B = 0x%(b)02x, LOOK_C = 0x%(c)02x, LOOK_D = 0x%(d)02x;
const byte ANALOG[] = {%(analog)s};
const byte MANY = %(many)d, ROOM = 64;
volatile unsigned long when[ROOM], seen[ROOM], last = 0xFFFFFFFF;
volatile unsigned int number[ROOM], count = 0;
volatile byte head = 0;
byte tail = 0, now = 0;
unsigned long sum[MANY + 1], since;
unsigned int sent = 0;
unsigned int least[MANY + 1], most[MANY + 1], reads[MANY + 1];

void look() {
  unsigned long us = micros(), pins = (PINB & LOOK_B) | (unsigned long)(PINC & LOOK_C) << 8 | (unsigned long)(PIND & LOOK_D) << 16;
  if (pins == last) return;
  last = pins;
  count++;                       // also when there is no room, so that a gap in the numbers shows what was lost
  byte next = (head + 1) %% ROOM;
  if (next == tail) return;
  when[head] = us; seen[head] = pins; number[head] = count;
  head = next;
}

ISR(PCINT0_vect) { look(); }
ISR(PCINT1_vect) { look(); }
ISR(PCINT2_vect) { look(); }

void setup() {
%(pulls)s  analogReference(INTERNAL);
  Serial.begin(%(speed)d);
  Serial.println("gauge 1 %(mark)s");
  for (byte i = 0; i < 20; i++) analogRead(A0);    // the reference takes a moment to settle
  noInterrupts();
  look();
  PCMSK0 = LOOK_B; PCMSK1 = LOOK_C; PCMSK2 = LOOK_D;
  PCICR = 7;
  interrupts();
  since = micros();
}

void loop() {
  while (tail != head) {
    Serial.print("E "); Serial.print(number[tail]); Serial.print(' '); Serial.print(when[tail]); Serial.print(' '); Serial.println(seen[tail], HEX);
    sent = number[tail];
    tail = (tail + 1) %% ROOM;
  }
  if (Serial.available() && Serial.read() == 'p') { Serial.print("P "); Serial.print(sent); Serial.print(' '); Serial.println(micros()); }
  if (!MANY) return;
  unsigned int v = analogRead(ANALOG[now]);
  sum[now] += v; reads[now]++;
  if (reads[now] == 1 || v < least[now]) least[now] = v;
  if (v > most[now]) most[now] = v;
  now = (now + 1) %% MANY;
  if (now || micros() - since < %(every)d) return;
  since += %(every)d;
  Serial.print("A "); Serial.print(sent); Serial.print(' '); Serial.print(micros());
  for (byte i = 0; i < MANY; i++) {
    Serial.print(' '); Serial.print((float)sum[i] / reads[i], 1); Serial.print(' '); Serial.print(least[i]); Serial.print(' '); Serial.print(most[i]);
    sum[i] = 0; reads[i] = most[i] = 0;
  }
  Serial.println();
}
"""


@dataclass
class Wiring:
    """What a gauge is wired to."""
    ref: str
    watches: dict[str, str]             # pin: net, those that are high or low
    volts: dict[str, str]               # pin: net, those that are measured
    turns: dict[str, tuple[str, float]]     # joint: pin and pulses for each turn
    ground: str = ""


def wiring(ckt: Circuit, ref: str) -> Wiring:
    dev = ckt.devices.get(ref)
    if dev is None or not dev.board or dev.board["fqbn"] not in ("arduino:avr:uno", "arduino:avr:nano"):
        raise CommandError(f"{ref} can't be the gauge; that has to be an ARDUINO_UNO or ARDUINO_NANO of its own")
    joined = {p.name: ckt.net_of[f"{ref}.{p.name}"] for p in dev.pins if len(ckt.pins_on(ckt.net_of[f"{ref}.{p.name}"])) > 1}
    if used := [p for p in ("D0", "D1") if p in joined]:
        raise CommandError(f"take off what is wired to {ref}.{used[0]}: that pin carries what the gauge tells the computer")
    turns = {}
    for jid, j in ckt.data["assembly"]["joints"].items():
        for e, s in j.get("wired", {}).items():
            if ckt.symbols.get(e, {}).get("type") == "ENCODER" and "per_turn" in s:
                if pin := next((p for p, n in joined.items() if re.fullmatch(r"D\d+", p) and n == ckt.net_of[f"{e}.A"]), None):
                    turns[jid] = pin, float(s["per_turn"])
    return Wiring(ref, {p: n for p, n in joined.items() if re.fullmatch(r"D\d+", p)}, {p: n for p, n in joined.items() if re.fullmatch(r"A[0-5]", p)}, turns, ckt.net_of[f"{ref}.GND"])


def program(ckt: Circuit, ref: str) -> dict[str, str]:
    """The files of the gauge's program."""
    w = wiring(ckt, ref)
    if not w.watches:
        raise CommandError(f"{ref} watches nothing yet; wire the pin that starts the motors and the wheels' sensors to its digital pins")
    bits = sum(1 << mcu.BITS[p] for p in w.watches)
    # Only the wheels' sensors are pulled up. A pull-up on the line that switches the motors would push it towards on.
    pulls = "".join(f"  pinMode({p.removeprefix('D')}, INPUT_PULLUP);      // {j}\n" for j, (p, _) in w.turns.items())
    fill = {"ref": ref, "b": bits & 255, "c": bits >> 8 & 255, "d": bits >> 16 & 255, "analog": ", ".join(w.volts) or "A0", "many": len(w.volts), "pulls": pulls, "speed": SPEED, "every": round(EVERY * 1e6)}
    mark = hashlib.sha1((PROGRAM % {**fill, "mark": ""}).encode()).hexdigest()[:8]
    return {"main.ino": PROGRAM % {**fill, "mark": mark}}


def mark_of(files: dict[str, str]) -> str:
    m = re.search(r'"gauge 1 ([0-9a-f]{8})"', files.get("main.ino", ""))
    return m[1] if m else ""


# ---- reading what it prints

@dataclass
class Seen:
    """What a gauge printed, by its own clock in s."""
    mark: str = ""
    at: np.ndarray = field(default_factory=lambda: np.zeros(0))         # when a pin changed
    pins: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    lost: int = 0           # changes that never got here
    bad: int = 0            # lines that can't be read
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))          # when the voltages were read
    mean: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    least: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    most: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    answers: list[float] = field(default_factory=list)

    def level(self, pin: str) -> np.ndarray:
        return (self.pins >> mcu.BITS[pin] & 1).astype(bool)

    def edges(self, pin: str) -> tuple[np.ndarray, np.ndarray]:
        """When a pin changed, and to what. Its first level isn't a change."""
        on = self.level(pin)
        i = np.flatnonzero(on[1:] != on[:-1]) + 1
        return self.at[i], on[i]


def read(lines: list[str], many: int) -> Seen:
    """many: how many analog pins it measures."""
    out, edges, volts, numbers, over, was = Seen(), [], [], [], 0, 0

    def clock(text: str) -> float:
        nonlocal over, was
        us = int(text)
        if us < was - 2 ** 31:          # it begins again at 0 after 71 minutes
            over += 2 ** 32
        was = us
        return (over + us) / 1e6

    for text in lines:
        if m := re.fullmatch(r"gauge 1 ([0-9a-f]{8})", text):
            out.mark = m[1]
        elif m := re.fullmatch(r"E (\d+) (\d+) ([0-9A-F]+)", text):
            numbers.append(int(m[1]))
            edges.append((clock(m[2]), int(m[3], 16)))
        elif m := re.fullmatch(rf"A (\d+) (\d+)((?: \d+\.\d \d+ \d+){{{many}}})", text):
            numbers.append(int(m[1]))
            volts.append((clock(m[2]), [float(v) for v in m[3].split()]))
        elif m := re.fullmatch(r"P (\d+) (\d+)", text):
            numbers.append(int(m[1]))
            out.answers.append(clock(m[2]))
        elif text:
            out.bad += 1
    if edges:
        at, pins = zip(*edges)
        out.at, out.pins = np.array(at), np.array(pins, int)
        out.lost = int(np.sum(np.diff(np.array(numbers)) % 65536)) + 1 - len(edges)
    if volts:
        rows = np.array([v for _, v in volts])
        out.t, out.mean, out.least, out.most = np.array([t for t, _ in volts]), rows[:, ::3], rows[:, 1::3], rows[:, 2::3]
    return out


# ---- what a voltage at its pin means

def meanings(ckt: Circuit, w: Wiring) -> dict[str, tuple[str, float]]:
    """What each measured pin tells: {pin: (quantity, by what the volts there are multiplied)}. A small resistor to ground tells a current, and two resistors in a row tell the voltage above them."""
    out = {}
    for pin, net in w.volts.items():
        ways = []
        for ref, s in ckt.symbols.items():
            if s["type"] == "R" and net in (ends := [ckt.net_of[f"{ref}.1"], ckt.net_of[f"{ref}.2"]]) and ends[0] != ends[1]:
                ways.append((ref, float(props_of(ckt.devices[ref], s)["ohms"]), ends[1 - ends.index(net)], ends.index(net)))
        ground = [x for x in ways if x[2] == w.ground]
        others = [x for x in ways if x[2] != w.ground]
        if len(ground) == 1 and ground[0][1] <= 1:
            out[pin] = f"I({ground[0][0]})", (1 if ground[0][3] == 0 else -1) / ground[0][1]
        elif len(ground) == 1 and len(others) == 1 and len(ckt.pins_on(net)) == 3:
            out[pin] = f"V({others[0][2]})", (ground[0][1] + others[0][1]) / ground[0][1]
        else:
            out[pin] = f"V({net})", 1.0
    return out
