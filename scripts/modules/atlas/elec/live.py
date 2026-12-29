"""The circuit and the programs of its boards on one clock. A program runs ahead until it changes a pin or measures a voltage, and the circuit follows.
If one of its inputs changes on the way there, the program goes back to that moment and carries on from what it sees then."""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import bound
from ..doc import CommandError, real
from . import esp, mcu, programs
from .circuit import Circuit
from .library import fmt
from .spice import ALWAYS, FULL, RUNNING, Netlist, Probe, _n, _raw, ngspice, out_of_memory
from .solve import Element, Solver

AHEAD = .01             # s a program may run before the circuit catches up, even if nothing happens
FINEST = 20e-6          # s, the longest step of a circuit with a program, so that it sees its inputs change in time
OHM_PIN, OHM_PULL, OHM_OUT, PIN_FARADS = 25., 35e3, 100., "10p"
OHM_ANALOG = 500.       # of the analog outputs of an ESP32. Espressif gives no figure; it is meant for light loads
HIGH_ABOVE, LOW_BELOW = .52, .42        # shares of the supply; ATmega328P datasheet, figures for the input thresholds at 5 V
RESET_BELOW = .15
MOST_EDGES = 200_000    # of one pin that are kept with a run
BROWN_OUT, BROWN_BACK = 2.7, 2.75       # V; an Uno's fuses reset it below 2.7 V
WAKE = .065             # s from power to the first instruction
BOOTLOADER = 1.0        # s that an Uno waits for a new program after its reset button
SERIAL = "serial"       # what comes after a board's name to send it something
DRAIN_FARADS = "100p"    # between the drain and source of a MOSFET; an AO3400A has about that. Without it a motor's coil moves the drain in no time as it is switched off
PROBE = 1e10            # ohm, too much to matter to any circuit here
NEAR = 2e-4             # of a step. ngspice runs past a stop that is less than 1.42e-4 of one after the last (measured from 0.5 µs to 1 ms steps)


@dataclass
class Control:
    """A voltage in the circuit that is set from outside while it runs."""
    source: str
    node: str
    value: float


def is_pot(ckt: Circuit, ref: str) -> bool:
    dev = ckt.devices.get(ref)
    return bool(dev) and [m[0] for m in dev.model] == ["POT"]


def _sent(key, ref, what) -> list[tuple[float, str, bytes]]:
    if not isinstance(what, (list, tuple)) or not what or not all(isinstance(q, (list, tuple)) and len(q) == 2 and isinstance(q[1], (str, int, float)) for q in what):
        raise CommandError(f'{key} needs a list of [seconds, text], such as [[0.5, "go\\n"]]')
    return [(real(t, f"a time of {key}", least=0), ref, str(text).encode()) for t, text in what]


class LiveNetlist(Netlist):
    """The netlist with every pin of a programmed board, and every part that moves with the assembly, open to be set as it runs."""
    # The usual ones, 1 pA and 1e-14 C, are less than what rounding makes of 5 V across a milliohm, and of the charge on a pin. Now and then a circuit that switches a motor got stuck on that.
    TOLERANCES = " abstol=1e-11 chgtol=1e-12"

    def __init__(self, ckt: Circuit, boards: list[str], drive=None, seconds=0.0, start="off", celsius=None, moved: dict[str, float] | None = None):
        """moved: how the parts that follow a joint begin: {motor: 0, switch: 1 for closed, pot: its position, servo: 0}."""
        self.boards, self.moved, self.controls, self.watched, self.levels = boards, dict(moved or {}), {}, {}, {}
        self.by_hand: list[tuple[float, str, float | bytes]] = []       # (when, a pot and its new position, or a board and what is sent to its serial port)
        super().__init__(ckt, drive, seconds, start, celsius=celsius)
        self.notes = [n for n in self.notes if not n.startswith("Your Arduino code") or any(m[0] == "MCU" and r not in (*boards, *programs.unrunnable(ckt)) for r, dev in ckt.devices.items() if dev for m in dev.model)]
        if self.moved and not any(e.kind == "MOTOR" and e.ref not in self.moved for e in self.sv.els):
            self.notes = [n for n in self.notes if not n.startswith("Motors are taken")]

    def _solver(self) -> Solver:
        """What only a programmed pin is wired to would count as a part of the circuit that hangs loose."""
        sv = Solver(self.ckt)
        for ref in self.boards:
            _, _, gnd, pins, _ = next(m for m in self.ckt.devices[ref].model if m[0] == "MCU")
            sv.els += [Element(ref, "PIN", [sv.points[f"{ref}.{p}"], sv.points[f"{ref}.{gnd}"]], [], {}) for p in pins]
        return sv

    def control(self, name: str, value: float) -> str:
        node = self.inner()
        self.controls[name] = Control(self.add("V", node, "0", f"DC {_n(value)}").lower(), node, value)
        return node

    def watch(self, name: str, a: str, b: str = "0"):
        """Read the voltage between two points whenever the circuit stops."""
        self.watched[name] = (f"@{self.add('R', a, b, _n(PROBE)).lower()}[i]", PROBE)

    def watch_charge(self, name: str, pin: str):
        """How many amp seconds have gone into a pin. From one stop to the next that is its mean current, however fast it is switched."""
        q = self.inner()
        self.add("F", "0", q, f"Vm{self.sense[pin]}", "1")
        self.add("C", q, "0", "1")
        self.watch(name, q)

    def drive_output(self, pin: str, vcc: str, gnd: str, value: float):
        """An output of a sensor, which is at its supply for 1 and at its ground for 0."""
        p, hi, lo = (self.at(x) for x in (pin, vcc, gnd))
        c = self.control(pin, value)
        self.add("B", hi, p, f"I=V({c})*{self.v(hi, p)}/{OHM_OUT:g}")
        self.add("B", p, lo, f"I=(1-V({c}))*{self.v(p, lo)}/{OHM_OUT:g}")
        self.add("C", p, lo, PIN_FARADS)

    def level(self, name: str, text: str):
        """Something to wait for, as a voltage between 0 and 1 or so."""
        self.levels[name] = node = self.inner()
        self.add("B", node, "0", f"V={text}")

    def _read_drive(self, drive):
        for key in drive if isinstance(drive, dict) else ():
            ref, _, pin = key.partition(".")
            if pin and pin != SERIAL and ref in self.boards:
                raise CommandError(f"{key} is set by the program of {ref}, so it can't be driven as well. Change the program, or remove it with delete_code")
            if ref in self.moved:
                raise CommandError(f"{ref} follows the joint it is linked to, so it can't be driven as well")
        if not isinstance(drive, dict):
            return super()._read_drive(drive)
        rest = {}
        for key, what in drive.items():
            ref, _, pin = key.partition(".")
            if pin == SERIAL and ref in self.boards:
                self.by_hand += _sent(key, ref, what)
            elif not pin and is_pot(self.ckt, ref):
                steps = self._steps(key, what, None)
                if bad := next((v for _, v in steps if not 0 <= v <= 1), None):
                    raise CommandError(f"{ref} can be turned from 0 to 1, not to {bad:g}")
                now = self.ckt.symbols[ref]["props"].get("position", self.ckt.devices[ref].props.get("position", .5))
                self.moved[ref] = steps[0][1] if steps[0][0] <= 0 else float(now)
                self.by_hand += [(t, ref, v) for t, v in steps if t > 0]
            else:
                rest[key] = what
        self.by_hand.sort(key=lambda x: x[0])
        return super()._read_drive(rest)

    def _source(self, ref, volts, p=None):
        """Nothing jumps to its full voltage in no time, or every capacitor would seem to draw hundreds of amps."""
        text, late = super()._source(ref, volts, p), 10 * self.edge
        first = text[4:-1].split() if text.startswith("PWL(") else []
        if self.start != "off" or not first or float(first[1]) == 0 or len(first) > 2 and float(first[2]) <= late:
            return text
        return f"PWL(0 0 {_n(late)} {' '.join(first[1:])})"

    def _element(self, e: Element):
        if e.kind in ("IO", "PIN") and e.ref in self.boards:
            return
        if e.kind == "LOAD" and e.ref in self.boards and issubclass(own := _kind(self.ckt.devices[e.ref]), EspBoard):
            e = replace(e, p={**e.p, "v_min": own.BROWN_OUT})      # it draws its current for as long as it runs, which is longer than its maker promises
        if e.ref in self.moved and e.kind in ("SW", "R", "LOAD"):
            n = [self.pin(q, i) for q, i in zip(e.pins, e.nodes)]
            self._limits(e, n)
            if e.kind == "SW":
                self.add("S", *n, self.control(e.ref, self.moved[e.ref]), "0", self.model("contact", "SW(VT=.5 VH=.1 RON=.01 ROFF=1e9)"))
            elif e.kind == "R":
                at = self.controls[e.ref].node if e.ref in self.controls else self.control(e.ref, self.moved[e.ref])
                whole = float(self.ckt.symbols[e.ref]["props"].get("ohms", 0) or self.ckt.devices[e.ref].props["ohms"])
                share = f"V({at})" if e.pins[0].endswith(".1") else f"(1-V({at}))"
                self.add("B", *n, f"I={self.v(*n)}/max({_n(whole)}*{share},1)")
            else:
                self.add("B", *n, f"I=V({self.control(e.ref, self.moved[e.ref])})*min(max({self.v(*n)},0)/{_n(max(e.p['v_min'] * .3, .05))},1)")
            return
        super()._element(e)
        if e.kind == "NMOS":
            self.add("C", *(self.sense[q] for q in e.pins[1:]), DRAIN_FARADS)

    def _motor(self, p, n):
        # Once its current has died out, the coil rings with the little capacitance around it. A real motor's iron and windings damp that, and without it nearly all the work goes into following it.
        x = self.inner()
        self.add("R", n[0], x, _n(math.sqrt(p["ohm"] * 5e-4 / 220e-12)))
        self.add("C", x, n[1], "1n")
        ref = next((r for r in self.moved if f"{r}." in " ".join(k for k, v in self.sense.items() if v == n[0])), None)
        if ref is None:
            return super()._motor(p, n)
        x, y = self.inner(), self.inner()
        self.add("R", n[0], x, _n(p["ohm"]))
        self.add("L", x, y, _n(p["ohm"] * 5e-4))
        c = self.control(ref, self.moved[ref])
        self.add("E", y, n[1], c, "0", "1")
        self.add("C", *n, "100p")

    def drive_pin(self, name: str, pin: str, vcc: str, gnd: str, ohms=(OHM_PIN, OHM_PIN, OHM_PULL), sinks=False, analog=False):
        """A pin of a chip that a program sets, through voltages that are 0 or 1: drive it high, drive it low, pull it up and, with sinks, pull it down.
        With analog there is one more: the share of the supply that it puts out, or less than 0 for nothing. ohms: when driven high, when driven low, and of its pull resistors."""
        p = self.pin(pin, self.sv.points[pin])
        up, down, pull = (self.control(f"{name}{way}", 0.0) for way in "^_~")
        self.add("B", vcc, p, f"I=(V({up})/{ohms[0]:g}+V({pull})/{ohms[2]:g})*{self.v(vcc, p)}")
        low = f"V({down})/{ohms[1]:g}" + (f"+V({self.control(f'{name}!', 0.0)})/{ohms[2]:g}" if sinks else "")
        self.add("B", p, gnd, f"I={f'({low})' if sinks else low}*{self.v(p, gnd)}")
        if analog:
            c = self.control(f"{name}=", -1.0)
            self.add("B", p, gnd, f"I=V({c})<0?0:({self.v(p, gnd)}-V({c})*{self.v(vcc, gnd)})/{OHM_ANALOG:g}")
        self.add("C", p, gnd, PIN_FARADS)
        self.watch(name, p, gnd)
        self.level(name, f"{self.v(p, gnd)}/max({self.v(vcc, gnd)},0.5)")


class Pipe:
    """ngspice, run a little at a time."""

    def __init__(self, net: LiveNetlist, step: float, seconds: float, care: int = 0):
        exe = ngspice()
        if exe is None:
            raise CommandError("ngspice isn't installed. Put it in atlas_deps/ngspice, or set ATLAS_NGSPICE to ngspice_con.exe.")
        self.net, self.step, self.seconds, self.now, self.waiting, self.begun = net, step, seconds, 0.0, {}, False
        self.at = 0.0           # where ngspice itself is, which can be up to `near` from now
        self.near = max(NEAR * step, 1e-12)
        self.folder = tempfile.TemporaryDirectory(prefix="atlas_spice_", ignore_cleanup_errors=True)
        t = Path(self.folder.name)
        addons = [f"codemodel ../lib/ngspice/{m}.cm" for m in (("spice2poly", "analog") if net.maker else ()) + (("digital",) if net.digital else ())]
        (t / "spinit").write_text("\n".join(["* Atlas", *ALWAYS, "set noaskquit", "set nomoremode", "set numdgt=12", *addons]) + "\n", encoding="utf-8")
        args = [str(exe), "-n", *(["-D", "ngbehavior=ltpsa"] if net.maker else []), "-p"]
        self.process = subprocess.Popen(args, cwd=t, env={**os.environ, "SPICE_SCRIPTS": str(t)}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        bound.to_me(self.process)
        RUNNING.add(self.process)
        net.add("B", "clock", "0", "V=time")
        net.watch("time", "clock")
        (t / "c.cir").write_text(net.text("", care), encoding="ascii", errors="replace")
        kept = set(net.levels.values()) | {net.at(m[0]) for m in net.ckt.nets.values()} | {n for _, _, how, _ in net.limits if how[0] == "v" for n in how[1:]} | {gave for _, gave in net.packs.values()}
        self._ask("source c.cir", "save " + " ".join([*sorted(kept - {"0"}), *(f"vm{s}#branch" for s in net.sense.values())]))
        self.prints = [f"print {what}" for what, _ in net.watched.values()]

    def _ask(self, *lines: str) -> list[str]:
        try:
            self.process.stdin.write("\n".join([*lines, "echo @@@"]) + "\n")
            self.process.stdin.flush()
        except OSError:
            self._ended([])
        out = []
        while line := self.process.stdout.readline():
            if line.rstrip().endswith("@@@"):
                return out
            out.append(line)
        self._ended(out)

    def _ended(self, said):
        if getattr(self.process, "stopped", False):
            raise CommandError("Stopped. The last result is still here.")
        if out_of_memory(" ".join(said)):
            raise CommandError(FULL)
        raise Stuck(" ".join(s.strip() for s in said[-3:]))

    def set(self, name: str, value: float):
        c = self.net.controls[name]
        if value != c.value:
            c.value = value
            self.waiting[c.source] = value

    def to(self, t: float, until: dict[str, tuple[str, float]] = {}) -> dict[str, float]:
        """Go on to this moment, or until a level passes a mark, such as {"A1.D2": (">", 0.5)}. Reads what is watched."""
        t = min(t, self.seconds)
        lines = [f"alter {source} dc = {_n(v)}" for source, v in self.waiting.items()]
        self.waiting = {}
        if t > self.at + self.near or not self.begun and t > 1e-12:
            # It also misses a stop right beside an edge of one of the circuit's own sources. The second one catches it at its next point.
            lines += ["delete all", *([f"stop when time = {t:.13g}", f"stop when time > {t:.13g}"] if t < self.seconds else []), *(f"stop when {self.net.levels[k]} {way} {mark:g}" for k, (way, mark) in until.items()), "resume" if self.begun else f"tran {_n(self.step)} {_n(self.seconds)} 0 {_n(self.step)}{' uic' if self.net.start == 'off' else ''}"]
            self.begun = True
        said = self._ask(*lines, *self.prints)
        if bad := next((s for s in said if re.search(r"aborted|timestep too small|singular|no convergence|too many iterations", s, re.I)), None):
            raise Stuck(bad.strip())
        got = [float(m[1]) for s in said if (m := re.search(r"@\w+\[i\] = (\S+)", s))]
        if len(got) != len(self.net.watched):
            raise Stuck(next((s.strip() for s in said if re.search("error|unknown|no such", s, re.I)), "it gave no answer"))
        seen = {name: v * by for (name, (_, by)), v in zip(self.net.watched.items(), got)}
        self.at = seen["time"]
        if self.at > t + self.step + 1e-9:
            raise Stuck(f"it went on to {fmt(self.at, 's')} instead of stopping at {fmt(t, 's')}")
        if t > self.now:
            self.now = t if abs(self.at - t) < max(self.near, 1e-9) else max(self.at, self.now)
        return seen

    def result(self) -> dict[str, np.ndarray]:
        self._ask("write c.raw")
        return _raw(Path(self.folder.name, "c.raw"))

    def close(self):
        RUNNING.discard(self.process)
        self.process.kill()
        self.process.wait()
        for f in (self.process.stdin, self.process.stdout):
            try:
                f.close()
            except OSError:
                pass
        self.folder.cleanup()


class Stuck(Exception):
    """ngspice couldn't go on. Another try with calmer settings may."""


@dataclass
class Bus:
    """A part that answers on the I2C pins, whose names on the board are in pins: data, clock. begin(chip) sets its registers when the chip starts, and fill(chip, t) puts in what it measures now."""
    ref: str
    address: int
    fill: object = None
    plain: bool = False
    begin: object = None
    pins: tuple[str, str] = ("", "")


class Board:
    """A chip that runs its program: that of an Arduino Uno, or the same chip by itself."""
    BROWN_OUT, BROWN_BACK, RESET, RESET_BELOW = BROWN_OUT, BROWN_BACK, "RESET", RESET_BELOW
    PIN = {}                # how its pins drive and pull, for drive_pin
    ANALOG = ()             # pins that can also put out a voltage

    def __init__(self, net: LiveNetlist, ref: str, build: programs.Build, buses: list[Bus] = ()):
        self.ref, self.build, self.buses = ref, build, {b.address: b for b in buses}
        ckt = net.ckt
        dev = ckt.devices[ref]
        m = next(m for m in dev.model if m[0] == "MCU")
        self.bare = dev.board is None
        self.vcc, self.gnd = (net.at(f"{ref}.{p}") for p in m[1:3])
        if not self.bare:
            for p in {self.vcc, *(net.at(f"{ref}.{r[2]}") for r in dev.model if r[0] == "REG")} - {self.gnd}:
                net.add("C", p, self.gnd, "100n")       # every such board has them next to its chip and regulators
        wired = lambda p: len(ckt.pins_on(ckt.net_of[f"{ref}.{p}"])) > 1
        self.bits = {bit: f"{ref}.{p}" for p, bit in self.codes(dev, m[3]).items() if wired(p)}
        for bit, name in self.bits.items():
            net.drive_pin(name, name, self.vcc, self.gnd, **self.PIN, analog=bit in self.ANALOG)
        net.watch(f"{ref}:vcc", self.vcc, self.gnd)
        net.level(f"{ref}:vcc", net.v(self.vcc, self.gnd))
        self.reset, self.aref = None, None
        for p, use in ((self.RESET, "reset"), ("AREF", "aref")):
            if dev.pin(p) and wired(p):
                setattr(self, use, f"{ref}:{use}")
                node = net.at(f"{ref}.{p}")
                net.watch(f"{ref}:{use}", node, self.gnd)
                if use == "reset":
                    net.level(self.reset, f"{net.v(node, self.gnd)}/max({net.v(self.vcc, self.gnd)},0.5)")
                    net.add("R", node, self.vcc, "35k" if self.bare else "10k")
        self.live = sum(1 << b for b in self.bits)
        self.chip: mcu.Mcu | esp.Esp | None = None
        self.base = self.levels = self.starts = 0
        self.pending: tuple[int, float] | None = None
        self.wake, self.crashed, self.crashes, self.dips, self.unheard = 0.0, "", [], [], 0
        self.volts, self.meets = 0.0, 0
        self.said: list[tuple[float, int]] = []
        self.spare = None
        self.mail = b""         # what is sent to its serial port now
        self.missed: list[float] = []

    @staticmethod
    def codes(dev, pins) -> dict[str, int]:
        return {p: mcu.BITS[p] for p in pins}

    def close(self):
        if self.chip:
            self._listen()
            self.spare = min(self.chip.spare(), self.spare if self.spare is not None else 1 << 30)
            self.unheard |= self.chip.unheard
            self.chip.close()
            self.chip = None

    def _start(self, t: float):
        self.chip, self.base, self.pending, self.crashed = mcu.Mcu(self.build.program, self.build.floor()), t, None, ""
        self.starts += 1
        self.chip.wire(self.live, 1e9)
        for b in self.buses.values():
            self.chip.slave(b.address, b.plain)
            if b.begin:
                b.begin(self.chip)

    def run(self, until: float) -> float:
        """Go on until something needs the circuit. Returns when that is."""
        if self.chip is None or self.crashed:
            return until
        if self.pending is None:
            self.chip.keep()
            why = self.chip.run(until - self.base)
            self.pending = why, until if why == mcu.REACHED else self.base + self.chip.now
        return self.pending[1]

    def marks(self) -> dict[str, tuple[str, float]]:
        """What the circuit must stop for: an input that changes, the supply giving way or coming back, the reset pin."""
        on = self.chip is not None
        out = {f"{self.ref}:vcc": ("<", self.BROWN_OUT) if on else (">", self.BROWN_BACK)} if on != (self.volts < self.BROWN_OUT) else {}
        if self.reset and on:
            out[self.reset] = ("<", self.RESET_BELOW)
        if on and not self.crashed:
            out.update({name: ("<", LOW_BELOW) if self.levels >> bit & 1 else (">", HIGH_ABOVE) for bit, name in self.bits.items() if not self.chip.driven >> bit & 1})
        return out

    def meet(self, t: float, seen: dict[str, float], pipe: Pipe):
        """The circuit has got here: hand over what it shows, and take what the program did."""
        self.volts = volts = seen[f"{self.ref}:vcc"]
        held = self.reset and seen[self.reset] < self.RESET_BELOW * max(volts, .5)
        mail, self.mail = self.mail, b""
        if mail and (self.chip is None or self.crashed or volts < self.BROWN_OUT or held):
            self.missed.append(t)
        if self.chip is None:
            self._wait(t, seen, volts > self.BROWN_BACK and not held, held, pipe)
            return
        if volts < self.BROWN_OUT or held:
            self.dips.append((t, "its reset pin went low" if held else f"its supply fell to {fmt(volts, 'V')}"))
            self.close()
            self.wake, self.pending = self._rest(t, held), None
            self._pins(pipe)
            return
        if self.crashed:
            return
        why, at = self.pending
        changed = self._levels(seen, volts)
        if at > t + 1e-10:
            if not changed and not mail:
                return
            self.chip.back()
            self.chip.run(t - self.base)
            why = mcu.REACHED
        self.pending = None
        if mail:
            self.chip.tell(mail)
        if why == mcu.PIN:
            self._pins(pipe)
        if why == mcu.LOST:
            self._lost(t)
            return
        if why == mcu.VOLTS:
            self._convert(seen, volts)
        elif why == mcu.BUS:
            if (b := self.buses.get(self.chip.asked)) and b.fill:
                b.fill(self.chip, t)
            self.chip.fill(self.chip.asked, 0, b"")     # the program waits until something is filled in
        if changed or why == mcu.LOOK:
            self.chip.see(self.levels, self.live)
        self.meets += 1
        if self.meets % 500 == 0:
            self._listen()

    def _wait(self, t, seen, ready, held, pipe):
        """It isn't running. Starts it once it has power and isn't held in reset."""
        if ready:
            if self.wake <= t:
                self._start(t)
        elif self.starts:
            self.wake = self._rest(t, held)

    def _rest(self, t, held) -> float:
        return t + (BOOTLOADER if held and not self.bare else WAKE)

    def _lost(self, t):
        spot = self.build.spot(self.chip.lost_at() * 2)
        self.crashed = f"{self.chip.lost()}{f', near {spot}' if spot else ''}"
        self.crashes.append((t, self.crashed))

    def tells(self) -> list[str]:
        """What else there is to say about how its program ran."""
        return []

    def _listen(self):
        self.said += [(self.base + t, b) for t, b in self.chip.heard()]

    def hear_out(self):
        """Take in all that it has sent up to now, for whoever is at the other end of its serial port."""
        if self.chip and self.pending is None:
            self._listen()

    def port_opened(self, t: float, pipe: Pipe) -> bool:
        """Something opened its USB port, which starts an Uno again. True if it did."""
        if self.bare or self.chip is None:
            return False
        self.close()
        self.wake, self.pending = t + BOOTLOADER, None
        self._pins(pipe)
        return True

    def _levels(self, seen, volts) -> bool:
        """Whether an input has changed since the last time."""
        was = self.levels
        for bit, name in self.bits.items():
            if seen[name] > HIGH_ABOVE * volts:
                self.levels |= 1 << bit
            elif seen[name] < LOW_BELOW * volts:
                self.levels &= ~(1 << bit)
        return self.levels != was

    def _convert(self, seen, volts):
        which = self.chip.asked & 15
        name = self.bits.get(8 + which)
        self.chip.volts(seen[name] if name else 0.0, volts, seen[self.aref] if self.aref else volts)

    def _pins(self, pipe):
        """Puts what the program does with its pins into the circuit. Without a running program they are left alone."""
        driven, high, pulled = (self.chip.driven, self.chip.high, self.chip.pulled) if self.chip else (0, 0, 0)
        for bit, name in self.bits.items():
            on, up = driven >> bit & 1, high >> bit & 1
            for way, want in (("^", on and up), ("_", on and not up), ("~", not on and pulled >> bit & 1)):
                pipe.set(f"{name}{way}", float(bool(want)))


class EspBoard(Board):
    """The ESP32 of a DevKitC, with its real start-up code, crashes and restarts."""
    BROWN_OUT, BROWN_BACK, RESET, RESET_BELOW = 2.43, 2.55, "EN", .6 / 3.3      # the supply's level is the one that Espressif's own start-up code sets
    PIN = {"ohms": (33., 24.75, 45e3), "sinks": True}       # datasheet, table 5-3: 3.3 - 2.64 V and 0.495 V at the usual 20 mA, and its pull resistors
    ANALOG = (25, 26)
    WAKE = .0015            # s from power to the first instruction: the resistor and capacitor at EN
    AT_REST = (1 << 0 | 1 << 1 | 1 << 3 | 1 << 5 | 1 << 14 | 1 << 15, 1 << 2 | 1 << 4 | 1 << 12 | 1 << 13)      # which pins it pulls up and down before a program runs

    def __init__(self, net, ref, build, buses=()):
        super().__init__(net, ref, build, buses)
        self.wake, self.kept, self.lacks, self.restarts, self.waits, self.begun = math.inf, None, [], [], [], False

    @staticmethod
    def codes(dev, pins) -> dict[str, int]:
        return {p: int(dev.pin(p).code) for p in pins}

    def port_opened(self, t, pipe) -> bool:
        return False

    def run(self, until: float) -> float:
        return min(until, self.wake) if self.chip is None else super().run(until)

    def marks(self):
        out = super().marks()
        if self.reset and self.chip is None and self.wake == math.inf:
            out[self.reset] = (">", self.RESET_BELOW)
        return out

    def _rest(self, t, held):
        return math.inf

    def close(self):
        if self.chip:
            self._listen()
            self.lacks = list(dict.fromkeys([*self.lacks, *self.chip.missing()]))
            self.unheard |= self.chip.unheard
            self.begun |= self.chip.begun
            self.kept = self.chip.flash()
            self.chip.close()
            self.chip = None

    def _wait(self, t, seen, ready, held, pipe):
        if not ready:
            self.wake = math.inf
            self._pins(pipe)
        elif self.wake == math.inf:
            self.wake = t + self.WAKE
        elif self.wake <= t + 1e-9:
            self._start(t, seen)
            self._pins(pipe)

    def _start(self, t, seen):
        self.chip, self.base, self.pending, self.crashed = esp.Esp(self.kept or self.build.program, self.build.elf), t, None, ""
        self.starts += 1
        self.levels = 0
        self._levels(seen, self.volts)
        if self.live & 1 and not self.levels & 1:
            self.waits.append((t, "its pin 0 was low as it started, and then it waits for new code over USB"))
        elif self.levels >> 12 & 1:
            self.waits.append((t, "its pin 12 was high as it started, and then its flash memory gets 1.8 V instead of 3.3 V, so a real one can't start"))
        self.chip.wire(self.live)
        self.chip.see(self.levels, self.live)
        for b in self.buses.values():
            self.chip.slave(b.address, *(self.pin_of(p) for p in b.pins), b.plain)
            if b.begin:
                b.begin(self.chip)
        self.chip.boot()

    def pin_of(self, name: str) -> int:
        return next(bit for bit, pin in self.bits.items() if pin == f"{self.ref}.{name}")

    def _lost(self, t):
        self.crashed = self.chip.lost()
        if not self.waits:
            self.crashes.append((t, self.crashed))

    def _listen(self):
        super()._listen()
        for kind, when, *what in self.chip.story():
            t = self.base + when
            if kind == "restart":
                self.restarts.append((t, what[0], bool(self.crashes) and t - self.crashes[-1][0] < 5 and not any(r[0] > self.crashes[-1][0] for r in self.restarts)))
            elif not self.crashes or t - self.crashes[-1][0] > 1e-3:       # both cores tell of the same one
                why, _, places = what
                spot = self.build.spot(*places) if len(self.crashes) < 5 else ""
                self.crashes.append((t, f"{esp.CRASHES.get(why, 'it did something the chip does not allow')}{f', near {spot}' if spot else ''}"))

    def _convert(self, seen, volts):
        name = self.bits.get(self.chip.asked)
        self.chip.volts(seen[name] if name else 0.0)

    def _pins(self, pipe):
        if self.chip is None:
            driven, high, (up, down), analog = 0, 0, self.AT_REST, {}
        else:
            driven, high, up, down, analog = self.chip.driven, self.chip.high, self.chip.pulled, self.chip.sunk, self.chip.analog
        for bit, name in self.bits.items():
            on, one = driven >> bit & 1 and bit not in analog, high >> bit & 1
            for way, want in (("^", on and one), ("_", on and not one), ("~", up >> bit & 1), ("!", down >> bit & 1)):
                pipe.set(f"{name}{way}", float(bool(want)))
            if bit in self.ANALOG:
                pipe.set(f"{name}=", analog[bit] / 255 if bit in analog else -1.0)

    def tells(self) -> list[str]:
        out = [f"The program of {self.ref} uses {what}, which Atlas can't simulate. {LACKS.get(what, 'That part of it did nothing here.')}" for what in self.lacks]
        out += [f"{self.ref} didn't run its program at {fmt(t, 's')}: {why}." for t, why in self.waits[:3]]
        if self.starts and not (self.begun or self.waits or self.crashes):
            out.append(f"This was over before the program of {self.ref} began. An ESP32 takes 0.1 to 0.4 s to start, so simulate for longer.")
        for t, why, after_crash in self.restarts[:8]:
            if why != esp.WOKE and not after_crash:
                out.append(f"The program of {self.ref} restarted the chip itself at {fmt(t, 's')}." if why in esp.ASKED else f"{self.ref} restarted at {fmt(t, 's')}, because {esp.RESETS.get(why, 'its chip was reset')}.")
        return out


LACKS = {"Wi-Fi": "It gets an error when it switches Wi-Fi on, and never connects.", "Bluetooth": "It gets an error when it switches Bluetooth on, and never connects.",
         "touch pins": "They read 0 here.", "the chip's own temperature sensor": "What it reads there means nothing."}


def _kind(dev) -> type[Board]:
    if dev.board and dev.board["language"] == "python":
        from .pi import PiBoard
        return PiBoard
    return EspBoard if dev.board and dev.board["fqbn"].startswith("esp32:") else Board


@dataclass
class Told:
    """What a program sent over its serial port, a line at a time."""
    lines: list[list] = field(default_factory=list)

    @classmethod
    def of(cls, said: list[tuple[float, int]]) -> "Told":
        out, now, since = [], bytearray(), 0.0
        for t, b in said:
            if not now:
                since = t
            if b == 10:
                out.append([round(since, 6), now.decode("utf-8", "replace").rstrip("\r")])
                now = bytearray()
            else:
                now.append(b)
        if now:
            out.append([round(since, 6), now.decode("utf-8", "replace")])
        return cls(out)


class Live:
    """Everything that shares the clock. Whoever moves the assembly calls to() a step at a time."""

    def __init__(self, ckt: Circuit, builds: dict[str, programs.Build], seconds: float, start="off", drive=None, step: float = 1e9, celsius=None, moved=None, care: int = 0, watch=(), eyes=None):
        """watch: pins whose charge is counted. eyes: what the programs see through their cameras."""
        from .answer import around
        self.net = LiveNetlist(ckt, list(builds), drive, seconds, start, celsius, moved)
        self.answers, buses = around(ckt, list(builds), self.net.celsius)
        self.boards = [_kind(ckt.devices[ref])(self.net, ref, b, buses.get(ref, ())) for ref, b in builds.items()]
        self.boards.sort(key=lambda b: not b.build.files)       # what a computer sends another board gets there in the same moment
        for b in self.boards:
            b.eyes, b.peers = eyes, [x for x in self.boards if not x.build.files]
        for a in self.answers.values():
            a.wire(self.net)
        for pin in watch:
            self.net.watch_charge(pin, pin)
        step = min(step, seconds / 2000, FINEST if self.boards or self.answers else 1e9, 1 / (40 * self.net.fastest) if self.net.fastest else 1e9)
        self.pipe, self.t, self.seconds = Pipe(self.net, step, seconds, care), 0.0, seconds
        self.seen: dict[str, float] = {}
        self.by_hand = list(self.net.by_hand)

    def set(self, name: str, value: float):
        self.pipe.set(name, value)

    def to(self, t: float) -> dict[str, float]:
        """Go on to this moment, and tell what the watched points and pins show there."""
        while self.t < t - 1e-12:
            there = min(t, self.t + AHEAD if self.boards else t)
            there = min([there, *(max(a.next(), self.t) for a in self.answers.values()), *(max(x[0], self.t) for x in self.by_hand[:1])])
            for b in self.boards:
                there = min(there, max(b.run(there), self.t))
            self.seen = self.pipe.to(there, {k: v for x in (*self.boards, *self.answers.values()) for k, v in x.marks().items()})
            self.t = self.pipe.now
            while self.by_hand and self.by_hand[0][0] <= self.t + 1e-9:
                _, ref, what = self.by_hand.pop(0)
                if isinstance(what, bytes):
                    next(b for b in self.boards if b.ref == ref).mail += what
                else:
                    self.set(ref, what)
            for a in self.answers.values():
                a.meet(self.t, self.seen, self)
            for b in self.boards:
                b.meet(self.t, self.seen, self.pipe)
        return self.seen

    def finish(self) -> tuple[np.ndarray, Probe]:
        for b in self.boards:
            b.close()
        got = self.pipe.result()
        return got["time"], Probe(self.net, got)

    def close(self):
        for b in self.boards:
            b.close()
        self.pipe.close()

    def story(self) -> tuple[list[str], dict[str, list]]:
        """What went wrong with the programs, and what they sent over their serial ports."""
        notes, told = [], {}
        for b in self.boards:
            notes += [f"The program of {b.ref} crashed at {fmt(t, 's')}: {why}." for t, why in b.crashes[:5]]
            if len(b.crashes) > 5:
                notes.append(f"It crashed {len(b.crashes) - 5} more times after that, because the chip starts again after each crash.")
            notes += b.tells()
            notes += [f"{b.ref} restarted at {fmt(t, 's')}, because {why}." for t, why in b.dips[:5]]
            if not b.starts:
                notes.append(f"{b.ref} never got the {b.BROWN_BACK} V it needs to run its program.")
            notes += [f"{b.ref} wasn't running its program at {fmt(t, 's')}, so what was sent to it then was lost." for t in b.missed[:5]]
            if b.unheard:
                notes.append(f"{b.ref} asked for a part at I2C address {b.unheard & 0x7F:#04x}, and none answered.")
            if b.spare is not None and b.spare < 100:
                notes.append(f"{b.ref} came within {b.spare} bytes of running out of memory.")
            if lines := Told.of(b.said).lines:
                told[b.ref] = lines
        return notes, told


def upsets(notes: list[str]) -> list[str]:
    """Those of a story that say a program crashed, restarted, never ran, or missed what was sent to it."""
    return [n for n in notes if re.match(r"The program of \w+ (?:crashed|got stuck|was cut off) at |\w+ restarted at |\w+ never got the |\w+ wasn't running its program at |\w+ didn't run its program at ", n)]


def edges(net: LiveNetlist, volts, t) -> dict[str, list]:
    """How each pin of the boards that run a program goes up and down, as its chip would read it: {pin: [1 if it begins high, [when it changes]]}."""
    out = {}
    for ref in net.boards:
        m = next(m for m in net.ckt.devices[ref].model if m[0] == "MCU")
        vcc, gnd = (volts(net.at(f"{ref}.{p}")) for p in m[1:3])
        supply = np.maximum(vcc - gnd, .5)
        for p in m[3]:
            if len(net.ckt.pins_on(net.ckt.net_of[f"{ref}.{p}"])) < 2:
                continue
            y = (volts(net.at(f"{ref}.{p}")) - gnd) / supply
            sure = np.flatnonzero((y > HIGH_ABOVE) | (y < LOW_BELOW))
            if not len(sure):
                continue
            up = y[sure] > HIGH_ABOVE
            i = sure[1:][up[1:] != up[:-1]]
            if len(i) > MOST_EDGES:
                continue
            a, b, mid = y[i - 1], y[i], (HIGH_ABOVE + LOW_BELOW) / 2
            at = t[i - 1] + np.clip((mid - a) / np.where(b == a, 1, b - a), 0, 1) * (t[i] - t[i - 1])
            out[f"{ref}.{p}"] = [int(up[0]), [float(f"{v:.10g}") for v in at]]
    return out


def _at_rest(ckt: Circuit, builds):
    """The cameras of a circuit that is simulated by itself look at the design as it stands."""
    from ..mech import wired
    if builds and wired.seeing(ckt.data):
        from ..draw.camera import Eyes
        return Eyes(ckt.data)
    return None


def run_time(ckt: Circuit, builds: dict[str, programs.Build], seconds: float, start="off", drive=None, celsius=None) -> tuple[np.ndarray, Probe, tuple]:
    """The circuit and its programs over time."""
    for care in (0, 1, 2):
        live = None
        try:
            live = Live(ckt, builds, seconds, start, drive, celsius=celsius, care=care, eyes=_at_rest(ckt, builds))
            live.to(seconds)
            t, probe = live.finish()
            return t, probe, live.story()
        except Stuck as e:
            why = str(e)
        finally:
            if live:
                live.close()
    raise CommandError("ngspice couldn't work this circuit out." + (f" It said: {why[:200]}" if why else ""))
