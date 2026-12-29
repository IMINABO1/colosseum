"""Parts that answer a program: a servo that reads pulses, an encoder, a distance sensor and a motion sensor. What moves the assembly tells them where they are; by themselves they sit still."""
from __future__ import annotations

import math
from functools import partial

import numpy as np

from . import mcu
from .live import Bus

SOUND_C = lambda celsius: 331.3 * math.sqrt(1 + celsius / 273.15)      # m/s in air
FAR, NEAR = 4.0, .02                # m that an HC-SR04 reaches; its datasheet gives 2 cm to 4 m
BURST, NOTHING = 450e-6, .038       # s from the trigger to the echo pin going up, and how long that stays up when nothing answers
TRIGGER = 8e-6                      # s; the datasheet asks for 10 us, and programs that wait 10 us hold it a little less
LIMP = .05                          # s without a pulse after which a servo lets go


class Answer:
    """What each of them does while the circuit runs: marks() to stop at, next() moment to be at, and meet() when the circuit has got there."""

    def wire(self, net):
        pass

    def marks(self) -> dict[str, tuple[str, float]]:
        return {}

    def next(self) -> float:
        return math.inf

    def meet(self, t: float, seen: dict[str, float], live):
        pass


class _Pulses(Answer):
    """Follows one pin up and down."""

    def __init__(self, ref: str, pin: str, vcc: str, gnd: str):
        self.ref, self.pins, self.name, self.up, self.since = ref, (pin, vcc, gnd), f"{ref}:{pin}", False, 0.0

    def wire(self, net):
        p, vcc, gnd = (net.at(f"{self.ref}.{x}") for x in self.pins)
        net.watch(self.name, p, gnd)
        net.watch(f"{self.ref}:supply", vcc, gnd)
        net.level(self.name, net.v(p, gnd))

    def marks(self):
        return {self.name: ("<", 1.2) if self.up else (">", 1.6)}

    def meet(self, t, seen, live):
        up = seen[self.name] > (1.2 if self.up else 1.6)
        if up != self.up:
            if not up:
                self.pulse(t, t - self.since, live)
            self.up, self.since = up, t

    def pulse(self, t: float, long: float, live):
        raise NotImplementedError


class Servo(_Pulses):
    def __init__(self, ref: str):
        super().__init__(ref, "SIG", "VCC", "GND")
        self.asked, self.last, self.volts = None, -math.inf, 0.0

    def pulse(self, t, long, live):
        if 4e-4 < long < 2.8e-3:
            self.asked, self.last = long, t

    def meet(self, t, seen, live):
        super().meet(t, seen, live)
        self.volts = seen[f"{self.ref}:supply"]

    def wants(self, t: float) -> float | None:
        """The pulse it is following, in seconds."""
        return self.asked if t - self.last < LIMP else None


class Sonar(_Pulses):
    def __init__(self, ref: str, far, celsius: float):
        """far(): metres to what is in front of it, or None."""
        super().__init__(ref, "TRIG", "VCC", "GND")
        self.far, self.sound, self.plan = far, SOUND_C(celsius), []

    def wire(self, net):
        super().wire(net)
        net.drive_output(f"{self.ref}.ECHO", f"{self.ref}.VCC", f"{self.ref}.GND", 0.0)

    def pulse(self, t, long, live):
        if long >= TRIGGER and not self.plan:
            d = self.far()
            up = t + BURST
            self.plan = [(up, 1.0), (up + (NOTHING if d is None or d > FAR else 2 * max(d, NEAR) / self.sound), 0.0)]

    def next(self):
        return self.plan[0][0] if self.plan else math.inf

    def meet(self, t, seen, live):
        super().meet(t, seen, live)
        while self.plan and self.plan[0][0] <= t + 1e-10:
            live.set(f"{self.ref}.ECHO", self.plan.pop(0)[1])


class Encoder(Answer):
    def __init__(self, ref: str, turns: float = 0.0):
        """turns: where it starts, in pulses."""
        self.ref, self.at, self.plan = ref, turns, []

    def wire(self, net):
        for ch, v in zip("AB", self._shows(self.at)):
            net.drive_output(f"{self.ref}.{ch}", f"{self.ref}.VCC", f"{self.ref}.GND", v)

    @staticmethod
    def _shows(x: float) -> tuple[float, float]:
        return float(x % 1 < .5), float((x - .25) % 1 < .5)

    def go(self, t0: float, t1: float, x: float):
        """It turns evenly to x pulses over this time."""
        a, self.at = self.at, x
        if x == a:
            return
        way = 1 if x > a else -1
        first, last = (math.floor(a * 4) + 1, math.floor(x * 4)) if way > 0 else (math.ceil(a * 4) - 1, math.ceil(x * 4))
        self.plan += [(t0 + (t1 - t0) * (q / 4 - a) / (x - a), self._shows(q / 4 + way * .01)) for q in range(first, last + way, way)]

    def next(self):
        return self.plan[0][0] if self.plan else math.inf

    def meet(self, t, seen, live):
        while self.plan and self.plan[0][0] <= t + 1e-10:
            for ch, v in zip("AB", self.plan.pop(0)[1]):
                live.set(f"{self.ref}.{ch}", v)


class MotionSensor(Answer):
    """An MPU6050's registers. Ranges, filters and noise as in its datasheet and register map."""
    ACCEL_HZ, GYRO_HZ = (260, 184, 94, 44, 21, 10, 5, 260), (256, 188, 98, 42, 20, 10, 5, 256)

    def __init__(self, ref: str, address: int, celsius: float):
        self.ref, self.address, self.celsius = ref, address, celsius
        self.pull, self.turn = np.array([0., 0., 1.]), np.zeros(3)      # g and degrees a second, along its own axes
        self.noise, self.filter = np.random.default_rng(address), 0

    def bus(self, pins: tuple[str, str]) -> Bus:
        return Bus(self.ref, self.address, self.fill, begin=self.begin, pins=pins)

    def begin(self, chip: mcu.Mcu):
        chip.fill(self.address, 0x75, bytes([0x68]))
        chip.fill(self.address, 0x6B, bytes([0x40]))

    def feel(self, pull: np.ndarray, turn: np.ndarray, dt: float):
        """What it is really subject to, through its own low-pass filter."""
        for name, x, hz in (("pull", pull, self.ACCEL_HZ), ("turn", turn, self.GYRO_HZ)):
            was = getattr(self, name)
            setattr(self, name, was + (x - was) * (1 - math.exp(-2 * math.pi * hz[self.filter] * dt)))

    def fill(self, chip: mcu.Mcu, t: float):
        self.filter = chip.registers(self.address, 0x1A, 1)[0] & 7
        if chip.registers(self.address, 0x6B, 1)[0] & 0x40:
            return
        gyro, accel = (chip.registers(self.address, 0x1B, 2)[i] >> 3 & 3 for i in (0, 1))
        a = (self.pull + self.noise.normal(0, 400e-6 * math.sqrt(1.57 * self.ACCEL_HZ[self.filter]), 3)) * (16384 >> accel)
        g = (self.turn + self.noise.normal(0, .05 * math.sqrt(self.GYRO_HZ[self.filter] / 98), 3)) * 131 / (1 << gyro)
        rows = [*a, (self.celsius - 36.53) * 340, *g]
        chip.fill(self.address, 0x3B, b"".join(int(max(min(round(v), 32767), -32768)).to_bytes(2, "big", signed=True) for v in rows))
        chip.fill(self.address, 0x3A, bytes([1]))


def _joined(ckt, *pins) -> bool:
    return len({ckt.net_of.get(p) for p in pins}) == 1 and pins[0] in ckt.net_of


def _bus_pins(ckt, ref: str, board: str) -> tuple[str, str] | None:
    """The pins of a board that a part's I2C wires go to. An ESP32 can use any of its pins, the others only certain ones."""
    dev = ckt.devices[board]
    if dev.board and dev.board["language"] == "python":
        from .pi import I2C
        return next((pins for pins in I2C[dev.board["model"]].values() if all(_joined(ckt, f"{ref}.{wire}", f"{board}.{p}") for wire, p in zip(("SDA", "SCL"), pins))), None)
    own = (("PC4",), ("PC5",)) if dev.board is None else (("A4",), ("A5",))
    if dev.board and dev.board["fqbn"].startswith("esp32:"):
        own = (next(m[3] for m in dev.model if m[0] == "MCU"),) * 2
    found = [next((p for p in names if _joined(ckt, f"{ref}.{wire}", f"{board}.{p}")), None) for wire, names in zip(("SDA", "SCL"), own)]
    return tuple(found) if all(found) else None


def around(ckt, boards, celsius: float) -> tuple[dict[str, Answer], dict[str, list[Bus]]]:
    """The answering parts of a circuit by name, and which motion sensors hang on which board's I2C pins."""
    out, buses = {}, {}
    wired = lambda p: len(ckt.pins_on(ckt.net_of[p])) > 1
    for ref, dev in ckt.devices.items():
        kind = dev.type if dev else ""
        if kind == "SERVO" and wired(f"{ref}.SIG"):
            out[ref] = Servo(ref)
        elif kind == "SONAR" and wired(f"{ref}.TRIG"):
            out[ref] = Sonar(ref, partial(_set_distance, ckt, ref), celsius)
        elif kind == "ENCODER":
            out[ref] = Encoder(ref)
        elif kind == "MPU6050":
            it = MotionSensor(ref, 0x69 if _joined(ckt, f"{ref}.AD0", f"{ref}.VCC") else 0x68, celsius)
            for b in boards:
                if pins := _bus_pins(ckt, ref, b):
                    out[ref] = it
                    buses.setdefault(b, []).append(it.bus(pins))
    return out, buses


def _set_distance(ckt, ref) -> float:
    from .library import props_of
    return props_of(ckt.devices[ref], ckt.symbols[ref])["distance_mm"] / 1000
