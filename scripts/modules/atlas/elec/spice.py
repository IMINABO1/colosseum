"""The circuit over time and over frequency, worked out by ngspice from the same parts the steady solver uses.

What the steady solver leaves out is added here: capacitors and coils, a motor's inertia and windings, PWM as a
real square wave, and the speed limits of transistors and op-amps.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .. import bound, runs
from ..doc import CommandError, Design, command, get, real
from . import cells
from .circuit import Circuit
from .library import fmt, props_of
from .logic import chip
from .solve import BETA_R, SCR_DROP, SCR_OHM, SENSE, SOURCES, Element, Solver

VT = .025865
MOTOR_SPIN_UP, MOTOR_WINDING = .05, 5e-4      # seconds: how long a small motor takes to speed up, and its L/R
OPAMP_HZ, OPAMP_SLEW = 1e6, 1e6               # LMV358: gain-bandwidth, and volts per second
PWM_HZ, PWM_FAST = 490.2, 976.6               # what analogWrite gives on an Uno
BREAKDOWN = 1.2                               # a junction starts to conduct backwards this far above its rating
FAST_PINS = ("D5", "D6", "PD5", "PD6")
FILE = "scope.json"
KEEP = 700                                    # buckets kept of each trace; every one keeps its highest and lowest point
FINE = 3000                                   # the same for what is kept to be read later
PATIENCE = 4 * 3600.                          # s to wait for an answer; long simulations are normal
KEPT_UP = 1.0                                 # s over which a battery's amps are judged. A choice, because Energizer's handbook of alkaline cells gives no limit for a peak
RUNNING: set[subprocess.Popen] = set()
ALWAYS = ("set filetype=binary", "set num_threads=1", "set no_mem_check")       # without the last, ngspice refuses a run that needs more than the memory free right now, though Windows makes room
FULL = "the computer ran out of memory while ngspice worked the circuit out. Close other programs, or simulate a shorter time."


def ngspice() -> Path | None:
    here = Path(__file__).resolve()
    own = (p / "atlas_deps" / "ngspice" / "bin" / "ngspice_con.exe" for p in here.parents)
    return next((Path(c) for c in (os.environ.get("ATLAS_NGSPICE"), *own, shutil.which("ngspice_con"), shutil.which("ngspice")) if c and Path(c).is_file()), None)


# ---- a part maker's own model

MODEL_PINS = {"D": ("A", "K"), "NPN": ("C", "B", "E"), "PNP": ("C", "B", "E"), "NMOS": ("D", "G", "S", "S"), "PMOS": ("D", "G", "S", "S"), "VDMOS": ("D", "G", "S")}
LETTER = {"D": "D", "NPN": "Q", "PNP": "Q", "NMOS": "M", "PMOS": "M", "VDMOS": "M"}


def read_model(text: str) -> tuple[str, str, list[str], list[str]]:
    """Name, kind and pins of the first model in a maker's text, and the lines safe to pass on.
    ngspice can read files and run programs, even from a comment that starts with *#, so only plain part lines get through."""
    joined = re.sub(r"\r?\n[ \t]*\+", " ", text.strip())
    lines = [s for s in (re.split(r";|\s\$\s", ln)[0].strip() for ln in joined.splitlines()) if s and s[0] not in "*;"]
    found = None
    for ln in lines:
        word = ln.split()[0].lower()
        if not (word in (".model", ".subckt", ".ends", ".param", ".func") or re.fullmatch(r"[rclkdqmjefghvibxswt][\w.\-+#:$]*", word)):
            raise CommandError(f"a model may only hold parts, .model, .subckt, .param and .func; this line isn't one of them: {ln[:60]!r}")
        if re.search(r"file|shell|system|`|\.control|\.include|\.lib", ln, re.I):
            raise CommandError(f"a model can't read files or run anything: {ln[:60]!r}")
        if found is None and word == ".subckt":
            p = re.split(r"\bparams:|\s\w+\s*=", ln, flags=re.I)[0].split()
            if len(p) < 3:
                raise CommandError("the .subckt line needs a name and its pins")
            found = p[1], "SUBCKT", p[2:]
        elif found is None and word == ".model":
            m = re.match(r"\.model\s+(\S+?)\s+(?:ako:\S+\s+)?([a-z]+)", ln, re.I)
            if not m or m[2].upper() not in MODEL_PINS:
                raise CommandError(f"the model must be one of {', '.join(MODEL_PINS)}, or a .subckt")
            found = m[1], m[2].upper(), list(MODEL_PINS[m[2].upper()])
    if found is None:
        raise CommandError("there is no .model or .subckt in that text")
    if sum(ln.lower().startswith(".subckt") for ln in lines) != sum(ln.lower().startswith(".ends") for ln in lines):
        raise CommandError("a .subckt has no matching .ends")
    return *found, lines


@command
def set_spice_model(d: Design, ref: str, model: str = "", pins: list | None = None):
    """Use the maker's SPICE model for a part when simulating over time or frequency. model: the .model or .subckt text; empty goes back to Colosseum's own.
    pins: this symbol's pin names in the order the .subckt lists its own, needed when the names differ."""
    s = get(d.data["circuit"]["symbols"], ref, "symbol")
    if not model.strip():
        s.pop("spice", None)
        return
    name, kind, own, _ = read_model(model)
    dev = Circuit(d.data).devices[ref]
    pins = [str(p) for p in pins] if pins else own
    names = [p.name for p in dev.pins]
    if len(pins) != len(own):
        raise CommandError(f"{name} has {len(own)} pins ({', '.join(own)}), so pins needs {len(own)} names")
    if lost := [p for p in pins if p not in names]:
        raise CommandError(f"{ref} has no pin {', '.join(lost)}; it has {', '.join(names)}. Give pins in {name}'s order: {', '.join(own)}")
    s["spice"] = {"name": name, "kind": kind, "pins": pins, "text": model.strip()}


# ---- the netlist

def _n(v) -> str:
    return f"{float(v):.10g}"


class Netlist:
    def __init__(self, ckt: Circuit, drive: dict | None = None, seconds: float = 0.0, start: str = "off", ac: str | None = None, celsius: float | None = None):
        self.ckt, self.seconds, self.start, self.ac, self.celsius, self.digital = ckt, seconds, start, ac, ckt.celsius if celsius is None else celsius, False
        self.sv = self._solver()
        if not any(e.kind in SOURCES for e in self.sv.els):
            raise CommandError("there is no supply, battery or panel in the circuit, so nothing would happen")
        self.zero = set(self.sv._references())
        self.lines: list[str] = []
        self.models: dict[str, str] = {}
        self.sense: dict[str, str] = {}
        self.limits: list[tuple] = []
        self.notes: list[str] = []
        self.packs: dict[str, tuple[cells.Pack, str]] = {}       # each battery that runs down, and the point whose volts are the coulombs it has given
        self.fastest = 0.0
        self.k = 0
        self.edge = max(1e-6, seconds * 1e-6)
        self.drive = self._read_drive(drive or {})
        self.maker = {r: s["spice"] for r, s in ckt.symbols.items() if s.get("spice")}
        for e in self.sv.els:
            if e.ref not in self.maker:
                self._element(e)
        for ref, m in self.maker.items():
            self._maker(ref, m)
        kinds = {dev.type for dev in ckt.devices.values() if dev}
        if "CRYSTAL" in kinds:
            self.notes.append("The crystal is left out.")
        from . import programs
        cannot = programs.unrunnable(ckt)
        self.notes += [f"The program of {r} didn't run, as you chose. Its pins do what the design or this simulation sets." if r in ckt.left_out else
                       f"Colosseum can't simulate the program of {r}, because it has no model of the chip on the {ckt.devices[r].title} yet. Its pins do what the design or this simulation sets." for r in cannot]
        if any(m[0] == "MCU" for r, dev in ckt.devices.items() if dev and r not in cannot for m in dev.model):
            self.notes.append("Your Arduino code isn't run; its pins do what the design or this simulation sets.")
        if any(e.kind == "MOTOR" for e in self.sv.els):
            self.notes.append(f"Motors are taken to need {MOTOR_SPIN_UP * 1000:g} ms to speed up.")

    def _solver(self) -> Solver:
        return Solver(self.ckt)

    # -- names

    def node(self, i: int) -> str:
        return "0" if i in self.zero else f"n{i}"

    def at(self, point: str) -> str:
        return self.node(self.sv.points[point])

    @staticmethod
    def v(a: str, b: str = "0") -> str:
        t = lambda x: "0" if x == "0" else f"V({x})"
        return f"({t(a)}-{t(b)})"

    def pin(self, pin: str, node: int) -> str:
        """The net a pin sits on, seen through a meter so the pin's current can be read."""
        if pin not in self.sense:
            self.sense[pin] = f"p{len(self.sense)}"
            self.lines.append(f"Vm{self.sense[pin]} {self.node(node)} {self.sense[pin]} 0")
        return self.sense[pin]

    def add(self, letter: str, *rest):
        self.k += 1
        self.lines.append(" ".join([f"{letter}{self.k}", *map(str, rest)]))
        return f"{letter}{self.k}"

    def inner(self) -> str:
        self.k += 1
        return f"x{self.k}"

    # -- what changes during the run

    def _read_drive(self, drive: dict) -> dict:
        out = {}
        if not isinstance(drive, dict):
            raise CommandError('drive looks like {"SW1": [[0, false], [0.01, true]]}')
        for key, what in drive.items():
            ref, _, pin = key.partition(".")
            dev = self.ckt.devices.get(ref)
            kinds = {e.kind for e in self.sv.els if e.ref == ref}
            if dev is None:
                raise CommandError(f"there is no part {ref!r} to drive")
            if pin:
                if not any(m[0] == "MCU" and pin in m[3] for m in dev.model):
                    raise CommandError(f"{key} isn't a pin a program can drive")
                if not any(e.kind == "IO" and e.ref == ref and e.pins[2] == key for e in self.sv.els):
                    pins = {**self.ckt.symbols[ref]["props"].get("pins", {}), pin: "low"}
                    raise CommandError(f"{key} is an input in this design, so driving it would do nothing. Make it an output first: set_props with ref {ref} and pins {json.dumps(pins)}")
                out[key] = self._steps(key, what, {"high": 1.0, "low": 0.0, "true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0})
            elif "SW" in kinds:
                out[key] = self._steps(key, what, {"closed": 1.0, "open": 0.0, "true": 1.0, "false": 0.0, "on": 1.0, "off": 0.0, "1": 1.0, "0": 0.0})
            elif "V" in kinds:
                out[key] = self._wave(key, what) if isinstance(what, dict) else self._steps(key, what, None)
            else:
                raise CommandError(f"{ref} can't be driven; use a switch, a battery, a supply or a microcontroller pin such as A1.D9")
        return out

    @staticmethod
    def _steps(key, what, words) -> list[tuple[float, float]]:
        if not isinstance(what, (list, tuple)) or not what or not all(isinstance(q, (list, tuple)) and len(q) == 2 for q in what):
            raise CommandError(f"{key} needs a list of [seconds, value], such as [[0, 0], [0.01, 5]]")
        out = []
        for t, val in what:
            if words is None:
                val = real(val, f"a value of {key}")
            elif (val := words.get(str(val).strip().lower())) is None:
                raise CommandError(f"{key} can only be {', '.join(list(words)[:2])}")
            t = real(t, f"a time of {key}", least=0)
            if out and t <= out[-1][0]:
                raise CommandError(f"the times of {key} must go up")
            out.append((t, val))
        return out

    def _wave(self, key, what) -> dict:
        what = dict(what)
        bad = set(what) - {"wave", "hz", "low", "high", "duty"}
        if bad or what.get("wave", "sine") not in ("sine", "square"):
            raise CommandError(f'{key} takes {{"wave": "sine" or "square", "hz": 1000, "low": 0, "high": 5, "duty": 0.5}}')
        w = {"wave": what.get("wave", "sine"), "hz": real(what.get("hz", 1000), "hz", over=0), "low": real(what.get("low", 0), "low"),
             "high": real(what.get("high", 5), "high"), "duty": real(what.get("duty", .5), "duty", over=0, most=.999)}
        self.fastest = max(self.fastest, w["hz"])
        return w

    def _staircase(self, steps, before: float) -> str:
        pts = [(0.0, steps[0][1] if steps[0][0] <= 0 else before)]
        for t, val in steps:
            if t > 0:
                t = max(t, pts[-1][0] + 1e-9)
                pts += [(t, pts[-1][1]), (t + self.edge, val)]
        return "PWL(" + " ".join(f"{_n(t)} {_n(x)}" for t, x in pts) + ")"

    def _wave_source(self, p) -> str:
        """A part that makes its own signal."""
        kind, hz, mid = p["wave"], p["hz"], p["e"]
        top = p["rms"] * math.sqrt(2) if "rms" in p else p.get("peak", 1.0)
        self.fastest = max(self.fastest, hz * (2 if kind == "fm" else 1))
        edge = min(self.edge, .005 / hz)
        if kind == "bits":
            bits = p["bits"].replace(" ", "")
            pts, now = [(0.0, top * int(bits[0]))], top * int(bits[0])
            for i in range(1, min(int(self.seconds * hz) + 2, 20000)):
                want = top * int(bits[i % len(bits)])
                if want != now:
                    pts += [(i / hz, now), (i / hz + edge, want)]
                    now = want
            return "PWL(" + " ".join(f"{_n(t)} {_n(x)}" for t, x in pts) + ")"
        if kind in ("clock", "square", "triangle", "sawtooth"):
            offset, duty = p["e"], p.get("duty", .5)
            if kind == "square":
                offset -= top * (2 * duty - 1)
            low, high = (0.0, top) if kind == "clock" else (offset - top, offset + top)
            up, down, stay = {"triangle": (.5 / hz, .5 / hz, 0.0), "sawtooth": (1 / hz - edge, edge, 0.0)}.get(kind, (edge, edge, duty / hz - edge))
            return f"PULSE({_n(low)} {_n(high)} 0 {_n(up)} {_n(down)} {_n(max(stay, 1e-12))} {_n(1 / hz)})"
        if kind == "am":
            self.fastest = max(self.fastest, hz)
            return f"SIN({_n(mid)} {_n(top)} {_n(hz)})"
        if kind == "fm":
            return f"SFFM({_n(mid)} {_n(top)} {_n(hz)} {_n(hz * p.get('depth', .5) / p['mod_hz'])} {_n(p['mod_hz'])})"
        if kind == "noise":
            return f"DC {_n(mid)} TRNOISE({_n(top)} {_n(1 / (2 * hz))} 0 0)"
        return f"SIN({_n(mid)} {_n(top)} {_n(hz)} 0 0 {_n(p.get('phase', 0.0))})"

    def _source(self, ref: str, volts: float, p: dict | None = None) -> str:
        d = self.drive.get(ref)
        if self.ac:
            return f"DC {_n(volts)}" + (" AC 1" if ref == self.ac else "")
        if isinstance(d, dict):
            lo, hi, hz = d["low"], d["high"], d["hz"]
            if d["wave"] == "sine":
                return f"SIN({_n((lo + hi) / 2)} {_n((hi - lo) / 2)} {_n(hz)})"
            edge = min(self.edge, .01 / hz)
            return f"PULSE({_n(lo)} {_n(hi)} 0 {_n(edge)} {_n(edge)} {_n(d['duty'] / hz)} {_n(1 / hz)})"
        if d:
            return self._staircase(d, volts)
        if p and p.get("wave"):
            return self._wave_source(p)
        return f"PWL(0 0 {_n(self.edge * 10)} {_n(volts)})" if self.start == "off" else f"DC {_n(volts)}"

    # -- each kind of element

    def model(self, name: str, text: str) -> str:
        self.models[name] = f".model {name} {text}"
        return name

    def _diode(self, isat, nvt, v_rev=None, vz=None, gap=None) -> str:
        """gap is the energy gap that sets how the voltage drifts with heat. The usual one loses about 2 mV a degree, for silicon and LEDs alike."""
        gap = gap or max(1.11, nvt * math.log(.02 / isat) + .45)
        key = f"d{len(self.models)}_"
        text = f"D(IS={_n(isat)} N={_n(nvt / VT)} EG={_n(gap)} CJO=10p" + (f" BV={_n(vz)} IBV=5m NBV=2)" if vz else f" BV={_n(v_rev * BREAKDOWN)} IBV=1m)" if v_rev else ")")
        return next((k for k, m in self.models.items() if m.endswith(" " + text)), None) or self.model(key, text)

    def _element(self, e: Element):
        p, k = e.p, e.kind
        if e.ref.startswith("wire:"):
            self.add("R", *map(self.node, e.nodes), _n(p["ohm"]))
            return
        n = [self.pin(q, i) for q, i in zip(e.pins, e.nodes)]
        v = self.v
        props = props_of(self.ckt.devices[e.ref], self.ckt.symbols[e.ref])
        self._limits(e, n)
        if k == "R" and "henries" in props:
            x = self.inner()
            self.add("R", n[0], x, _n(max(p["ohm"], 1e-4)))
            self.add("L", x, n[1], _n(props["henries"]))
        elif k == "R":
            self.add("R", *n, _n(p["ohm"]))
        elif k == "FUSE":
            self.add("R", *n, _n(max(p["ohm"], 1e-3)))
        elif k == "OPEN":
            if "farads" in props:
                self.add("C", *n, _n(props["farads"]))
        elif k == "SW":
            if e.ref in self.drive:
                c = self.inner()
                steps = [(t, 1 - x) for t, x in self.drive[e.ref]] if p.get("inverted") else self.drive[e.ref]
                self.add("V", c, "0", self._staircase(steps, float(e.state == "on")))
                self.add("S", *n, c, "0", self.model("contact", "SW(VT=.5 VH=.1 RON=.01 ROFF=1e9)"))
            else:
                self.add("R", *n, ".01" if e.state == "on" else "1e9")
        elif k == "V" and p.get("pack") and e.ref not in self.drive and not self.ac:
            self._battery(e.ref, p, n)
        elif k == "V":
            x = self.inner()
            if p.get("wave") == "am" and e.ref not in self.drive and not self.ac:
                c, mod = self.inner(), 2 * math.pi * p["mod_hz"]
                self.add("V", c, "0", self._wave_source({**p, "e": 0.0}))
                self.add("B", x, n[1], f"V={_n(p['e'])}+V({c})*(1+{_n(p['depth'])}*sin({_n(mod)}*time))/{_n(1 + p['depth'])}")
            else:
                name = self.add("V", x, n[1], self._source(e.ref, p["e"], p))
                if e.ref == self.ac:
                    self.ac_name, self.ac_nodes = name, (x, n[1])
            self.add("R", x, n[0], _n(p["r"]))
        elif k == "PV":
            self.add("I", n[1], n[0], f"PWL(0 0 {_n(self.edge * 10)} {_n(p['isc'])})" if self.start == "off" and not self.ac else f"DC {_n(p['isc'])}")
            self.add("D", *n, self._diode(p["isc"] * p["c1"], p["a"], gap=1.8 * p["a"] * math.log(1 / p["c1"])))      # a panel loses about 0.3% a degree
        elif k == "D" and p.get("zener"):
            pass        # the diode in front of it carries its breakdown
        elif k == "D":
            fet = next((q.p for q in self.sv.els if q.ref == e.ref and q.kind == "NMOS"), {}) if p.get("body") else {}
            self.add("D", *n, self._diode(p["isat"], p["nvt"], p.get("v_rev") or fet.get("v_ds"), p.get("vz"), p.get("gap")))
        elif k == "LOAD":
            low = max(p["v_min"] * .3, .05)
            on = f"*0.5*(1+tanh(({v(*n)}-{_n(p['v_min'] - .05)})/0.02))" if p["v_min"] > 0 else ""
            self.add("B", *n, f"I={_n(p['amps'])}*min(max({v(*n)},0)/{_n(low)},1){on}")
        elif k == "MOTOR":
            self._motor(p, n)
        elif k == "REG":
            self._regulator(p, n[:3], *n[3:])
        elif k == "NMOS":
            g, d, s = n
            v = (lambda a, b: self.v(b, a)) if p.get("mirror") else v
            x = f"min(max(({v(g, s)}-{_n(p['th'])})/{_n(max(p['full'] - p['th'], .05))},0),1)"
            lo, hi = math.log(1e-9), math.log(1 / p["ron"])
            self.add("B", *((s, d) if p.get("mirror") else (d, s)), f"I={v(d, s)}*exp({_n(lo)}+{_n(hi - lo)}*{x})")
        elif k == "NPN":
            b, c, em = n
            self.add("Q", c, b, em, self.model(f"{'pnp' if p.get('mirror') else 'npn'}{_n(p['beta'])}".replace(".", "_"), f"{'PNP' if p.get('mirror') else 'NPN'}(IS=6.7f BF={_n(p['beta'])} BR={BETA_R:g} CJE=4.5p CJC=3.6p TF=300p)"))
        elif k == "OPAMP":
            self._opamp(n, p)
        elif k == "GM":
            a, b, vp, out, gnd = n
            on = f"0.5*(1+tanh(({v(vp, gnd)}-2.7)/0.05))"
            self.add("B", vp, out, f"I=max(min({_n(p['gm'])}*{v(a, b)},({v(vp, out)}-0.7)/1000),0)*{on}")
        elif k == "IO":
            self._pin_driver(e, p["mode"], n)
        elif k == "I":
            self.add("I", n[1], n[0], f"PWL(0 0 {_n(self.edge * 10)} {_n(p['amps'])})" if self.start == "off" and not self.ac else f"DC {_n(p['amps'])}")
            self.add("R", *n, "1e7")
        elif k == "CTRL":
            a, b, out, back = n
            gain = p["gain"]
            if p["how"][0] == "C":
                self.add("R", a, b, _n(SENSE))
                gain /= SENSE
            if p["how"].endswith("CS"):
                self.add("G", back, out, a, b, _n(gain))
            else:
                x = self.inner()
                self.add("E", x, back, a, b, _n(gain))
                self.add("R", x, out, ".01")
        elif k == "XFMR":
            self._transformer(p, n)
        elif k == "TLINE":
            self.add("T", *n, f"Z0={_n(p['z0'])} TD={_n(p['delay'])}")
        elif k == "RELAY":
            self._relay(p, n, props)
        elif k == "JFET":
            g, d, s = n
            name = self.model(f"jf{'p' if p.get('mirror') else 'n'}{len(self.models)}", f"{'PJF' if p.get('mirror') else 'NJF'}(VTO={_n(-p['vp'])} BETA={_n(p['idss'] / p['vp'] ** 2)} CGS=5p CGD=2p)")
            self.add("J", d, g, s, name)
        elif k == "IGBT":
            g, c, em = n
            x = f"min(max(({v(g, em)}-{_n(p['th'])})/{_n(max(p['full'] - p['th'], .05))},0),1)"
            self.add("B", c, em, f"I=max({v(c, em)}-{_n(p['drop'])},0)/{_n(p['ron'])}*exp({_n(-7 * math.log(10))}*(1-{x}))*min({x}*1000,1)+{v(c, em)}*1e-9")
        elif k == "SCR":
            self._thyristor(p, n)
        elif k == "OPTO":
            a, kk, c, em = n
            self.add("D", a, kk, self._diode(p["isat"], p["nvt"]))
            f = self.inner()        # the transistor follows the light a few microseconds late
            self.add("B", "0", f, f"I={_n(p['ctr'])}*max(I(Vm{a}),0)")
            self.add("R", f, "0", "1")
            self.add("C", f, "0", "4u")
            self.add("B", c, em, f"I=V({f})*tanh(max({v(c, em)},0)/0.1)+{v(c, em)}*1e-9")
        elif k == "COMP":
            ip, im, out, vp, vm = n
            c = self.inner()
            self.add("B", "0", c, f"I=0.5+0.5*tanh({v(im, ip)}/0.0005)")
            self.add("R", c, "0", "1")
            self.add("C", c, "0", "300n")
            self.add("B", out, vm, f"I={v(out, vm)}*(0.02/(1+exp(-40*(V({c})-0.5)))+1e-9)")
        elif k == "TIMER":
            self._timer(n)
        elif k == "LOGIC":
            self._logic(p, n)
        else:
            raise CommandError(f"{e.ref} can't be simulated over time")

    def _battery(self, ref, p, n):
        """Its voltage falls and its resistance rises with the charge it has given."""
        gave, on, x = self.inner(), self.inner(), self.inner()
        self.packs[ref] = p["pack"], gave
        self.add("F", "0", gave, f"Vm{n[0]}", "-1")
        self.add("C", gave, "0", "1")
        self.lines.append(f".ic V({gave})=0")
        self.add("V", on, "0", self._source(ref, 1.0))
        rows = p["pack"].used()
        curve = lambda i, less=0.0: f"pwl(min(max(V({gave}),{_n(rows[0][0])}),{_n(rows[-1][0])}),{','.join(f'{_n(r[0])},{_n(r[i] - less)}' for r in rows)})"       # beyond its ends ngspice would go on along the last slope
        self.add("B", x, n[1], f"V=V({on})*{curve(1)}+I(Vm{n[0]})*{curve(2, p['r'])}")
        self.add("R", x, n[0], _n(p["r"]))

    def _transformer(self, p, n):
        """Coupled coils. The ratio is primary turns to each secondary winding's turns."""
        coils = []
        for i in range(0, len(n), 2):
            x = self.inner()
            self.add("R", n[i], x, _n(p["rp"] if i == 0 else p["rs"]))
            coils.append(self.add("L", x, n[i + 1], _n(p["henries"] / (p["ratio"] ** 2 if i else 1))))
        for i, a in enumerate(coils):
            for b in coils[i + 1:]:
                self.add("K", a, b, _n(p["k"]))

    def _relay(self, p, n, props):
        """The contact moves about 5 ms after the coil gets most of its voltage, and falls back well below that."""
        c1, c2, com, no, nc = n
        x, arm, rest = self.inner(), self.inner(), self.inner()
        self.add("R", c1, x, _n(p["ohm"]))
        self.add("L", x, c2, _n(props.get("henries", .1)))
        f = self.inner()
        self.add("B", f, "0", f"V=min(abs({self.v(c1, c2)})/{_n(p['volts'])},1.2)")
        self.add("R", f, arm, "1k")
        self.add("C", arm, "0", "4u")
        self.add("B", rest, "0", f"V=1-V({arm})")
        self.add("S", com, no, arm, "0", self.model("made", "SW(VT=.45 VH=.25 RON=.01 ROFF=1e9)"))
        self.add("S", com, nc, rest, "0", self.model("broken", "SW(VT=.55 VH=.25 RON=.01 ROFF=1e9)"))

    def _thyristor(self, p, n):
        """Fires on gate voltage or breakover, then holds itself on while its current stays above the holding current."""
        a, k, g = n
        va, vg = self.v(a, k), self.v(g, k)
        if p.get("both"):
            va, vg = f"abs({va})", f"abs({vg})"
        over = lambda x, by: f"(0.5+0.5*tanh({x}/{by}))"
        push = f"max({va}-{SCR_DROP},0)"
        want, on = self.inner(), self.inner()
        fired = over(f"({vg}-{_n(p['gate'])})", ".02") + "*" + over(f"({va}-1)", ".02") if p["gate"] < 1e8 else "0"
        if p.get("v_break"):
            fired += "+" + over(f"({va}-{_n(p['v_break'])})", ".1")
        hold = over(f"(V({on})*{push}/{SCR_OHM}-{_n(p['hold'])})", _n(p["hold"] * .1))
        self.add("B", want, "0", f"V=min({fired}+{hold},1)")
        self.add("R", want, on, "1k")
        self.add("C", on, "0", "2n")
        sign = f"*tanh({self.v(a, k)}/0.05)" if p.get("both") else ""
        self.add("B", a, k, f"I=V({on})*V({on})*V({on})*{push}/{SCR_OHM}{sign}+{self.v(a, k)}*1e-8")

    def _timer(self, n):
        """Its memory is a small capacitor that pulls itself to 0 or 1; the comparators and the reset pin push harder."""
        vcc, gnd, trig, thr, ctrl, rst, dis, out = n
        v, q, late = self.v, self.inner(), self.inner()
        yes = lambda x: f"(0.5+0.5*tanh(({x})/0.002))"
        low, high = yes(f"{v(ctrl, gnd)}/2-{v(trig, gnd)}"), yes(f"{v(thr, ctrl)}")
        alive = yes(f"{v(rst, gnd)}-0.7")
        push = f"{alive}*{low}-(1-{alive})*2-{alive}*{high}*(1-{low})"
        self.add("B", "0", q, f"I=1m*({push})+0.1m*tanh(20*(V({q})-0.52))-10m*(max(V({q})-1,0)+min(V({q}),0))")
        self.add("C", q, "0", "100p")
        self.lines.append(f".nodeset V({q})=0")
        on = f"(1/(1+exp(-40*(V({q})-0.5))))"
        self.add("B", vcc, out, f"I={on}*max({v(vcc, out)}-1.2,0)/10")
        self.add("B", out, gnd, f"I=(1-{on})*{v(out, gnd)}/10")
        # its discharge pin follows 0.2 us behind; were it to act before the memory has flipped, the capacitor would hang at the threshold
        self.add("B", "0", late, f"I=1m*(V({q})-V({late}))")
        self.add("C", late, "0", "200p")
        self.add("B", dis, gnd, f"I={v(dis, gnd)}/10/(1+exp(80*(V({late})-0.52)))+{v(dis, gnd)}*1e-9")

    def _logic(self, p, n):
        """ngspice's own digital parts, with each pin turned into a share of the chip's supply on the way in and out."""
        self.digital = True
        net, base = chip(p["chip"]), self.inner()
        vcc, gnd = n[:2]
        numbers = {}        # ngspice ignores case, and the 4511 has both A and a
        sig = lambda s: f"{base}d{numbers.setdefault(s, len(numbers))}"
        used = {i for _, ins, _ in net.gates for i in ins} | {i for f in net.flops for i in (*f[1], *f[2:5]) if i}
        for name, node in zip(net.ins, n[2:]):
            x = self.inner()
            share = f"min(max({self.v(node, gnd)}/max({self.v(vcc, gnd)},0.5),0),1)"
            if net.schmitt:
                y, one = x, self.inner()
                x = self.inner()
                self.add("B", y, "0", f"V={share}")
                self.add("V", one, "0", "1")
                self.add("S", one, x, y, "0", self.model("schmitt", "SW(VT=.48 VH=.1 RON=1 ROFF=1e9)"))
                self.add("R", x, "0", "1k")
            else:
                self.add("B", x, "0", f"V={share}")
            self.add("R", node, gnd, "1e9")
            self.add("A", f"[{x}]", f"[{sig(name)}]", self.model("d_in", "adc_bridge(in_low=.499 in_high=.501)"))
        for level, kind in (("0", "d_pulldown"), ("1", "d_pullup")):
            if level in used:
                self.add("A", sig(level), self.model(kind, f"{kind}(load=1p)"))
        slow = "(rise_delay=8n fall_delay=8n)"
        for op, ins, out in net.gates:
            kind = {"not": "d_inverter", "buf": "d_buffer"}.get(op, f"d_{op}")
            pins = sig(ins[0]) if op in ("not", "buf") else f"[{' '.join(map(sig, ins))}]"
            self.add("A", pins, sig(out), self.model(f"m_{kind}", kind + slow))
        for kind, ins, clk, s, r, q in net.flops:
            name = {"d": "d_dff", "jk": "d_jkff", "latch": "d_dlatch"}.get(kind, "")
            ports = [*map(sig, ins), sig(clk) if clk else "", *(sig(x) if x else "null" for x in (s, r)), sig(q), "null"]
            if kind == "sr":
                self.add("A", sig(ins[0]), sig(ins[1]), self._always_on(base), "null", "null", sig(q), "null", self.model("m_sr", "d_srlatch(ic=0)"))
            else:
                self.add("A", *ports, self.model(f"m_{name}", f"{name}(ic=0)"))
        for name, node in zip(net.outs, n[2 + len(net.ins):]):
            u = self.inner()
            self.add("A", f"[{sig(name)}]", f"[{u}]", self.model("d_out", "dac_bridge(out_low=0 out_high=1 out_undef=0 t_rise=5n t_fall=5n)"))
            self.add("B", vcc, node, f"I=V({u})*{self.v(vcc, node)}/50")
            self.add("B", node, gnd, f"I=(1-V({u}))*{self.v(node, gnd)}/50")

    def _always_on(self, base) -> str:
        name = f"{base}don"
        self.add("A", name, self.model("d_pullup", "d_pullup(load=1p)"))
        return name

    def _motor(self, p, n):
        """Windings in series with the voltage the spinning rotor makes. Its inertia behaves like a capacitor."""
        x, y = self.inner(), self.inner()
        self.add("R", n[0], x, _n(p["ohm"]))
        self.add("L", x, y, _n(p["ohm"] * MOTOR_WINDING))
        slow = p["run"] * p["ohm"] / p["volts"]
        if p.get("stall") or slow >= 1:
            self.add("R", y, n[1], "1e-3")
        else:
            drag = p["ohm"] * (1 - slow) / slow if slow > 0 else 1e9
            # Its speed is a voltage on a point of its own, a millionth of the size. As a capacitor of some 10 mF among the windings, its rounding errors swamp the current in short steps, and ngspice gets stuck.
            spin = self.inner()
            self.add("G", "0", spin, n[0], x, _n(1e-6 / p["ohm"]))
            self.add("R", spin, "0", _n(drag * 1e6))
            self.add("C", spin, "0", _n(MOTOR_SPIN_UP * (1 / p["ohm"] + 1 / drag) * 1e-6))
            self.add("E", y, n[1], spin, "0", "1")
        self.add("C", *n, "100p")

    def _regulator(self, p, n, back=None):
        vin, out, gnd = n
        v, x = self.v, self.inner()
        want = f"max(min({_n(p['volts'])},{v(vin, gnd)}-{_n(p['drop'])}),0)-{v(out, gnd)}"
        if back:
            want = f"min({_n(p['volts'])}-{v(back, gnd)},{v(vin, gnd)}-{_n(p['drop'])}-{v(out, gnd)})*tanh(20*max({v(vin, gnd)}-0.3,0))"
        self.add("B", gnd, x, f"I=min(max(({want})/{.002 if back else .01},0),{_n(p['i_max'] * 1.5)})")
        meter = self.add("V", x, out, "0")
        idle = f"{_n(p.get('iq', 0))}*tanh(max({v(vin, gnd)},0))"
        load = f"min(max({v(out, gnd)},0)*I({meter})/({_n(p['eff'])}*max({v(vin, gnd)},0.5)),{_n(p['i_max'] * 3)})" if p.get("eff") else f"I({meter})"
        self.add("B", vin, gnd, f"I={load}+{idle}")

    def _opamp(self, n, p):
        ip, im, out, vp, vm = n
        v, x = self.v, self.inner()
        cap = 1e5 / (2 * math.pi * p.get("hz", OPAMP_HZ)) / 1e6
        most, foot = p.get("slew", OPAMP_SLEW) * cap, _n(p.get("foot", .02))
        top = f"max({v(vp, vm)}-{_n(p.get('head', .02))},{foot})"
        self.add("B", vm, x, f"I={_n(most)}*tanh(0.1*{v(ip, im)}/{_n(most)})")
        self.add("R", x, vm, "1e6")
        self.add("C", x, vm, _n(cap))
        self.add("B", x, vm, f"I=10*(max({v(x, vm)}-{top},0)+min({v(x, vm)}-{foot},0))")
        self.add("B", vp, out, f"I=max({v(x, out)}/50,0)")
        self.add("B", out, vm, f"I=max({v(out, x)}/50,0)")

    def _pin_driver(self, e, mode, n):
        vcc, gnd, pin = n
        v, steps = self.v, self.drive.get(e.pins[2])
        if mode == "pullup" and not steps:
            self.add("R", vcc, pin, "35k")
            return
        duty = float(mode[4:]) if mode.startswith("pwm:") else float(mode == "high")
        c = self.inner()
        if steps:
            self.add("V", c, "0", self._staircase(steps, duty))
        elif self.ac or duty in (0, 1):
            self.add("V", c, "0", f"DC {_n(duty)}")
        else:
            hz = PWM_FAST if e.pins[2].split(".")[1] in FAST_PINS else PWM_HZ
            self.fastest = max(self.fastest, hz)
            self.add("V", c, "0", f"PULSE(0 1 0 1u 1u {_n(duty / hz)} {_n(1 / hz)})")
        self.add("B", vcc, pin, f"I=V({c})*{v(vcc, pin)}/25")
        self.add("B", pin, gnd, f"I=(1-V({c}))*{v(pin, gnd)}/25")

    def _maker(self, ref, m):
        name, kind, _, lines = read_model(m["text"])
        nodes = [self.pin(f"{ref}.{p}", self.sv.points[f"{ref}.{p}"]) for p in m["pins"]]
        self.add("X" if kind == "SUBCKT" else LETTER[kind], *nodes, name)
        self.models["\n".join(lines)] = "\n".join(lines)

    # -- what must not be exceeded

    def _limits(self, e: Element, n):
        p, k = e.p, e.kind
        v = lambda a, b: ("v", n[a], n[b])
        i = lambda pin: ("i", self.sense[e.pins[pin]])
        rows = []
        if k == "OPEN":
            rows = [("volts", v(0, 1), p.get("v_max")), ("volts the wrong way round", v(1, 0), .5 if p.get("polar") else None)]
        elif k == "D":
            rows = [("amps", i(0), p.get("i_max")), ("reverse volts", v(1, 0), p.get("v_rev"))]
        elif k in ("NMOS", "JFET", "IGBT"):
            across = v(2, 1) if p.get("mirror") else v(1, 2)
            rows = [("drain volts" if k != "IGBT" else "collector volts", across, p.get("v_ds") or p.get("v_ce")), ("gate volts", v(0, 2), p.get("v_gs")), ("amps", i(1), p.get("i_max"))]
        elif k == "NPN":
            rows = [("collector volts", v(2, 1) if p.get("mirror") else v(1, 2), p.get("v_ce")), ("amps", i(1), p.get("i_max"))]
        elif k == "OPTO":
            rows = [("LED amps", i(0), p.get("i_max")), ("collector volts", v(2, 3), p.get("v_ce"))]
        elif k == "SCR":
            rows = [("amps", i(0), p.get("i_max")), ("volts", v(0, 1), p.get("v_off"))]
        elif k == "RELAY":
            rows = [("contact amps", i(2), p.get("i_max"))]
        elif k in ("R", "V"):
            rows = [("amps", i(0), p.get("i_max"))]
        elif k == "LOAD":
            rows = [("volts", v(0, 1), p.get("v_abs"))]
        elif k == "FUSE":
            rows = [("fuse amps", i(0), p["amps"] * 1.35)]
        self.limits += [(e.ref, what, how, float(most)) for what, how, most in rows if most]

    # -- the file

    TOLERANCES = ""

    def text(self, analysis: str, care=0) -> str:
        """care: 0 is exact, 1 puts a picofarad on every point to calm it, 2 is also less precise."""
        opts = ".options " + ("itl1=500 itl4=60", "itl1=500 itl4=100 cshunt=1e-12", "method=gear reltol=0.005 gmin=1e-10 cshunt=1e-12 itl1=1000 itl4=200")[care]
        return "\n".join(["* Atlas", *self.lines, *self.models.values(), opts + self.TOLERANCES + f" rshunt=1e12 temp={_n(self.celsius)}", analysis, ".end"]) + "\n"


# ---- running it

def _raw(path: Path) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    at = data.find(b"Binary:")
    if at < 0:
        return {}
    head = data[:at].decode("latin-1")
    start = data.index(b"\n", at) + 1
    nvar = int(re.search(r"No\. Variables:\s*(\d+)", head)[1])
    names = [ln.split()[1].lower() for ln in head.split("Variables:")[-1].strip().splitlines()[:nvar]]
    kind = np.complex128 if re.search(r"Flags:.*complex", head) else np.float64
    most, said = (len(data) - start) // (nvar * kind().nbytes), int(re.search(r"No\. Points:\s*(\d+)", head)[1])
    body = np.frombuffer(data, kind, offset=start, count=(min(most, said) if said else most) * nvar).reshape(-1, nvar)
    return dict(zip(names, body.T))


def stop():
    """Give up on the circuit that is being worked out."""
    for r in list(RUNNING):
        r.stopped = True
        r.kill()


def out_of_memory(said: str) -> bool:
    return bool(re.search(r"memory required|out of memory|can't allocate|not enough memory|memory allocation error|memory exhausted", said, re.I))


def _run(net: Netlist, analysis: str, done, limit: float) -> dict[str, np.ndarray]:
    exe = ngspice()
    if exe is None:
        raise CommandError("ngspice isn't installed. Put it in atlas_deps/ngspice, or set ATLAS_NGSPICE to ngspice_con.exe.")
    said, end = "", time.monotonic() + limit
    addons = [f"codemodel ../lib/ngspice/{m}.cm" for m in (("spice2poly", "analog") if net.maker else ()) + (("digital",) if net.digital else ())]     # ngspice looks beside itself, and can't take a path with spaces
    over_time = analysis.startswith(".tran")
    for care in (0, 2) if over_time else (0, 1, 2):
        # finding a steady state, its last resort can go on for minutes unless every point has its picofarad
        startup = "\n".join(["* Atlas", *ALWAYS, *addons, *(() if care or over_time else ("optran 0 0 0 0 0 0",))]) + "\n"
        with tempfile.TemporaryDirectory(prefix="atlas_spice_") as t:
            Path(t, "c.cir").write_text(net.text(analysis, care), encoding="ascii", errors="replace")
            Path(t, "spinit").write_text(startup, encoding="utf-8")
            args = [str(exe), "-n", *(["-D", "ngbehavior=ltpsa"] if net.maker else []), "-b", "-r", "c.raw", "c.cir"]
            with subprocess.Popen(args, cwd=t, env={**os.environ, "SPICE_SCRIPTS": t}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as r:
                bound.to_me(r)
                RUNNING.add(r)
                try:
                    said = r.communicate(timeout=max(end - time.monotonic(), 1))[0].decode("utf-8", "replace")
                except subprocess.TimeoutExpired:
                    r.kill()
                    raise CommandError(f"the simulation took more than {fmt(limit / 3600)} hours. Simulate a shorter time.") from None
                finally:
                    RUNNING.discard(r)
            if getattr(r, "stopped", False):
                raise CommandError("Stopped. The last result is still here.")
            got = _raw(Path(t, "c.raw")) if Path(t, "c.raw").exists() else {}
        if got and done(got):
            return got
        if out_of_memory(said):
            raise CommandError(FULL)
    why = next((ln.strip() for ln in said.splitlines() if re.search(r"error|singular|too small|no convergence|unknown|can't find", ln, re.I)), "")
    raise CommandError("ngspice couldn't work this circuit out." + (f" It said: {why[:200]}" if why else ""))


class Probe:
    """Reads a voltage or current out of a run by the names people use."""

    def __init__(self, net: Netlist, got: dict):
        self.net, self.got = net, got
        self.size = len(next(iter(got.values())))

    def volts(self, node: str):
        return np.zeros(self.size) if node == "0" else self.got.get(f"v({node})", self.got.get(node, np.zeros(self.size)))

    def read(self, how):
        return self.volts(how[1]) - self.volts(how[2]) if how[0] == "v" else self.got[f"i(vm{how[1]})"]

    def point(self, name: str) -> str:
        ckt = self.net.ckt
        if name in ckt.net_of:
            return self.net.at(name)
        if name in ckt.nets:
            return self.net.at(ckt.nets[name][0])
        raise CommandError(f"there is no net or pin {name!r}; nets are {', '.join(n for n in ckt.nets if not n.startswith('unconnected'))[:300]}")

    def charge(self, ref: str):
        """What is left in a battery, in %."""
        if ref not in self.net.packs:
            raise CommandError(f"{ref!r} isn't a battery that runs down here" + (f"; {', '.join(self.net.packs)} can be read" if self.net.packs else ""))
        pack, gave = self.net.packs[ref]
        return np.maximum(pack.left(self.volts(gave)), 0)

    def named(self, text: str) -> tuple[str, str, np.ndarray]:
        """OUT or U1.OUT, V(a, b), I(R1) or I(U1.VCC), P(R1) for watts, charge(BT1) for what is left in a battery. A part with two pins, such as C1, means the voltage across it."""
        text = text.strip()
        if m := re.fullmatch(r"charge\s*\((.+)\)", text, re.I):
            return f"charge({m[1].strip()})", "%", self.charge(m[1].strip())
        m = re.fullmatch(r"([VIP])\((.+)\)", text, re.I)
        what, inside = (m[1].upper(), [s.strip() for s in m[2].split(",")]) if m else ("V", [text])
        dev = self.net.ckt.devices.get(inside[0])
        if what == "I":
            pin = inside[0] if "." in inside[0] else f"{inside[0]}.{dev.pins[0].name}" if dev else ""
            if pin not in self.net.sense:
                raise CommandError(f"there is no current to read at {inside[0]!r}; name a part or a pin that conducts, such as I(R1)")
            return f"I({inside[0]})", "A", self.got[f"i(vm{self.net.sense[pin]})"]
        if what == "P":
            pins = [q for q in (f"{inside[0]}.{p.name}" for p in dev.pins) if q in self.net.sense] if dev else []
            if not pins:
                raise CommandError(f"there is no power to read at {inside[0]!r}; name a part that conducts, such as P(R1)")
            return f"P({inside[0]})", "W", sum(self.volts(self.point(q)) * self.got[f"i(vm{self.net.sense[q]})"] for q in pins)
        if len(inside) == 2:
            return f"{inside[0]} to {inside[1]}", "V", self.volts(self.point(inside[0])) - self.volts(self.point(inside[1]))
        if dev:
            if len(dev.pins) != 2:
                raise CommandError(f"{inside[0]} has {len(dev.pins)} pins; name one, such as {inside[0]}.{dev.pins[0].name}")
            a, b = (self.point(f"{inside[0]}.{p.name}") for p in dev.pins)
            return f"across {inside[0]}", "V", self.volts(a) - self.volts(b)
        return inside[0], "V", self.volts(self.point(inside[0]))

    def liveliest(self, most=4) -> list[tuple]:
        """The nets that change the most, for when nobody said what to show."""
        rows = []
        for name, members in self.net.ckt.nets.items():
            y = self.volts(self.net.at(members[0]))
            if not name.startswith("unconnected") and np.ptp(np.abs(y)) > 1e-3:
                rows.append((name, "V", y))
        rows.sort(key=lambda r: (r[0].startswith("N-"), -float(np.ptp(np.abs(r[2])))))
        return rows[:most]


def _measure(t, y) -> dict:
    span = t[-1] - t[0]
    w = lambda f: float(np.trapezoid(f, t) / span)
    lo, hi = float(y.min()), float(y.max())
    out = {"min": lo, "max": hi, "mean": w(y), "rms": math.sqrt(max(w(y * y), 0)), "end": float(y[-1])}
    late = t >= t[0] + span * .3
    a, b = float(y[late].min()), float(y[late].max())
    if b - a > max(1e-3 * max(abs(a), abs(b)), 1e-6):
        up_at, down_at = a + .6 * (b - a), a + .4 * (b - a)
        state, ups, downs = None, [], []
        for x, q in zip(t[late], y[late]):
            if q > up_at and state is not True:
                if state is False:
                    ups.append(x)
                state = True
            elif q < down_at and state is not False:
                if state is True:
                    downs.append(x)
                state = False
        if len(ups) >= 3:
            gaps = np.diff(ups)
            if gaps.max() < 1.25 * gaps.min():
                out["hz"] = float(1 / gaps.mean())
                pairs = [d - u for u in ups for d in [next((x for x in downs if x > u), None)] if d]
                out["duty"] = float(np.mean(pairs) / gaps.mean())
    return out


def _thin(x, y, keep=KEEP):
    """A few points for drawing, keeping every peak."""
    if len(x) <= 2 * keep:
        return x, y
    which = np.minimum(((x - x[0]) / (x[-1] - x[0]) * keep).astype(int), keep - 1)
    some = {0, len(x) - 1}
    for part in np.split(np.arange(len(x)), np.flatnonzero(np.diff(which)) + 1):
        some |= {int(part[0]), int(part[np.argmin(y[part])]), int(part[np.argmax(y[part])])}
    i = np.array(sorted(some))
    return x[i], y[i]


def _traces(probe: Probe, show, x, measure) -> list[dict]:
    if isinstance(show, str):
        show = [show]
    rows = [probe.named(s) for s in show] if show else probe.liveliest()
    if len(rows) > 8:
        raise CommandError("show at most 8 things at once")
    out = []
    for name, unit, y in rows:
        a, b = _thin(x, y)
        out.append({"name": name, "unit": unit, "x": [float(f"{v:.7g}") for v in a], "y": [float(f"{v:.6g}") for v in b], **measure(x, y)})
    return out


def _over(probe: Probe, t) -> list[str]:
    worst: dict[tuple, tuple] = {}
    for ref, what, how, most in probe.net.limits:
        if ref in probe.net.packs and what == "amps":
            continue        # see _overdrawn
        y = probe.read(how)
        if what == "fuse amps":
            top = math.sqrt(float(np.trapezoid(y * y, t) / (t[-1] - t[0])))
            if top > most:
                worst[ref, what] = (0, f"{ref} carries {fmt(top, 'A')} on average, enough to blow it.")
            continue
        y = np.abs(y) if what.endswith("amps") else y
        k = int(np.argmax(y))
        if y[k] > most * 1.02 and y[k] > worst.get((ref, what), (0,))[0]:
            unit = "A" if what.endswith("amps") else "V"
            word = "" if what in ("amps", "volts") else f" ({what})"
            worst[ref, what] = (float(y[k]), f"{ref} reaches {fmt(float(y[k]), unit)}{word} at {fmt(float(t[k]), 's')}; its limit is {fmt(most, unit)}.")
    return [text for _, text in worst.values()]


def _hardest(t, y, seconds: float) -> tuple[float, float, float]:
    """The most amps over any stretch this long, as the steady current that heats as much, when that stretch starts, and how long it is. A shorter run is one stretch."""
    seconds = min(seconds, float(t[-1] - t[0]))
    heat = np.concatenate([[0.0], np.cumsum(np.diff(t) * (y[1:] ** 2 + y[:-1] ** 2) / 2)])
    starts = np.concatenate([t[t <= t[-1] - seconds], t[t >= t[0] + seconds] - seconds])
    each = np.interp(starts + seconds, t, heat) - np.interp(starts, t, heat)
    k = int(np.argmax(each))
    return math.sqrt(max(float(each[k]), 0.0) / seconds), float(starts[k]), seconds


def _overdrawn(probe: Probe, t, ref: str, how, most: float) -> tuple[list[str], list[str]]:
    """A battery's amps are what it can keep up. A short peak costs volts, which the run already has, so it is told and not held against it."""
    y = np.abs(probe.read(how))
    k = int(np.argmax(y))
    if y[k] <= most * 1.02:
        return [], []
    amps, since, took = _hardest(t, y, KEPT_UP)
    peak = f"{fmt(float(y[k]), 'A')} at {fmt(float(t[k]), 's')}"
    if amps > most * 1.02:
        return [f"{ref} gives more than it can keep up: {fmt(amps, 'A')} over the {fmt(took, 's')} from {fmt(since, 's')}, with {peak}; its limit is {fmt(most, 'A')}."], []
    return [], [f"{ref} reaches {peak}. That is above the {fmt(most, 'A')} it can keep up, but short: over its hardest {fmt(took, 's')} it gives {fmt(amps, 'A')}."]


def batteries(probe: Probe, t) -> tuple[list[str], list[str]]:
    """What the run did to the batteries: what went too far, and what is good to know."""
    over, notes = [], []
    for ref, what, how, most in probe.net.limits:
        if ref in probe.net.packs and what == "amps":
            a, b = _overdrawn(probe, t, ref, how, most)
            over, notes = over + a, notes + b
    for ref, (pack, gave) in probe.net.packs.items():
        a, b = cells.story(ref, pack, t, probe.volts(gave))
        over, notes = over + a, notes + b
    if probe.net.packs and probe.net.celsius < 10:
        notes.append("In the cold a battery gives less than this. That isn't counted.")
    return over, notes


def run_time(ckt: Circuit, seconds: float, start="off", drive=None, limit: float = PATIENCE, celsius: float | None = None, step: float = 1e9) -> tuple[np.ndarray, Probe]:
    seconds = real(seconds, "seconds", over=0)
    if start not in ("off", "settled"):
        raise CommandError("start is off or settled")
    net = Netlist(ckt, drive, seconds, start, celsius=celsius)
    step = min(step, seconds / 2000, 1 / (40 * net.fastest) if net.fastest else 1e9)
    if seconds / step > 1e6:
        raise CommandError(f"{seconds:g} s holds {seconds * net.fastest:.0f} cycles, which is too many. Simulate at most {25000 / net.fastest:.2g} s.")
    got = _run(net, f".tran {_n(step)} {_n(seconds)} 0 {_n(step)}", lambda g: g["time"][-1] >= seconds * .999, limit)
    return got["time"], Probe(net, got)


def steady(ckt: Circuit, celsius: float | None = None) -> Probe:
    net = Netlist(ckt, start="settled", ac="-", celsius=celsius)     # no part is called "-", so every signal stays at its average
    return Probe(net, _run(net, ".op", bool, 30))


def driven(ckt: Circuit, source: str, celsius: float | None = None) -> Netlist:
    """The settled circuit, with one source carrying a small signal."""
    dev = ckt.devices.get(source)
    if dev is None or not any(m[0] in ("V", "WAVE") for m in dev.model):
        raise CommandError(f"{source!r} isn't a battery or supply; name the one that carries the signal")
    return Netlist(ckt, None, 1.0, "settled", source, celsius)


def run(net: Netlist, analysis: str, column: str = "", limit: float = PATIENCE) -> dict[str, np.ndarray]:
    return _run(net, analysis, lambda g: not column or len(g[column]) > 1, limit)


def over_time(ckt: Circuit, seconds: float, show=None, start: str = "off", drive: dict | None = None, limit: float = PATIENCE, celsius: float | None = None) -> dict:
    """start: off means everything is switched on at zero; settled means it has been on for a long time."""
    from . import live, programs
    told = {}
    builds = programs.loaded(ckt, without=True)
    if builds or isinstance(drive, dict) and any(live.is_pot(ckt, k) for k in drive):
        seconds = real(seconds, "seconds", over=0)
        if start not in ("off", "settled"):
            raise CommandError("start is off or settled")
        t, probe, (notes, told) = live.run_time(ckt, builds, seconds, start, drive, celsius)
        probe.net.notes[:0] = notes
    else:
        t, probe = run_time(ckt, seconds, start, drive, limit, celsius)
    flat, spent = batteries(probe, t)
    traces, notes = _traces(probe, show, t, _measure), [*spent, *probe.net.notes]
    late = lambda tr: [v for x, v in zip(tr["x"], tr["y"]) if x > t[-1] * .02]
    if traces and all(np.ptp(late(tr)) < max(.002 * abs(tr["max"]), 1e-6) for tr in traces):
        notes = ["The lines are flat because nothing makes these change. Add a signal generator or a clock, or ask the assistant to switch something.", *notes]
    return {"kind": "time", "seconds": float(seconds), "start": start, "drive": drive or {}, "show": _shown(show), "traces": traces, "over": [*flat, *_over(probe, t)], "notes": notes, "signals": _signals(probe, t), **({"told": told} if told else {})}


def _signals(probe: Probe, t) -> dict:
    """Every voltage and current, for questions nobody has asked yet."""
    def short(y):
        a, b = _thin(t, y, FINE)
        return [[float(f"{v:.9g}") for v in a], [float(f"{v:.7g}") for v in b]]

    more = {}
    if getattr(probe.net, "boards", None):
        from . import live
        more = {"edges": live.edges(probe.net, probe.volts, t)}
    return {**more, "nets": {name: short(probe.volts(probe.net.at(members[0]))) for name, members in probe.net.ckt.nets.items() if not name.startswith("unconnected")},
            "amps": {pin: short(probe.got[f"i(vm{n})"]) for pin, n in probe.net.sense.items() if ".*" not in pin},
            **({"charge": {ref: short(probe.charge(ref)) for ref in probe.net.packs}} if probe.net.packs else {})}


def _shown(show) -> list[str]:
    return [show] if isinstance(show, str) else list(show or [])


def _response(f, y) -> dict:
    top = float(y.max())
    inside = y >= top - 3.0103
    out = {"peak_db": top, "peak_hz": float(f[int(np.argmax(y))])}
    lo, hi = int(np.argmax(inside)), len(y) - 1 - int(np.argmax(inside[::-1]))

    def cross(a, b):
        s = (top - 3.0103 - y[a]) / (y[b] - y[a])
        return float(10 ** (math.log10(f[a]) + s * (math.log10(f[b]) - math.log10(f[a]))))

    if lo > 0:
        out["low_cut_hz"] = cross(lo - 1, lo)
    if hi < len(y) - 1:
        out["high_cut_hz"] = cross(hi, hi + 1)
    return out


def over_frequency(ckt: Circuit, source: str, show=None, low: float = 10, high: float = 1e6, limit: float = PATIENCE, celsius: float | None = None) -> dict:
    """How much of a small wobble on the source reaches each point, in dB, with the circuit settled."""
    low, high = real(low, "low", over=0), real(high, "high", over=0)
    if high <= low:
        raise CommandError("high must be above low")
    net = driven(ckt, source, celsius)
    got = _run(net, f".ac dec 60 {_n(low)} {_n(high)}", lambda g: len(g["frequency"]) > 1, limit)
    f, probe = got["frequency"].real, Probe(net, got)
    if show and any(str(s).strip().upper().startswith(("I(", "P(")) for s in ([show] if isinstance(show, str) else show)):
        raise CommandError("the frequency response is of voltages; name nets, pins or two-pin parts")
    db = lambda y: 20 * np.log10(np.maximum(np.abs(y), 1e-9))
    rows = [probe.named(s) for s in ([show] if isinstance(show, str) else show)] if show else [r for r in probe.liveliest(5)]
    traces = []
    for name, _, y in rows[:8]:
        traces.append({"name": name, "unit": "dB", "x": [float(f"{v:.6g}") for v in f], "y": [float(f"{v:.5g}") for v in db(y)],
                       "phase": [float(f"{v:.5g}") for v in np.degrees(np.unwrap(np.angle(y)))], **_response(f, db(y))})
    return {"kind": "frequency", "source": source, "low": low, "high": high, "show": _shown(show), "traces": traces, "over": [], "notes": net.notes}


# ---- the last run, shared by the app and the assistant

def _fingerprint(data: dict, kind: str = "time") -> str:
    import hashlib
    if kind == "motion":
        from ..mech.surroundings import fingerprint
        return fingerprint(data)
    c = data["circuit"]
    if kind == "chip":
        return hashlib.sha1(json.dumps([d for d in c["devices"].values() if "chip" in d], sort_keys=True).encode()).hexdigest()[:16]
    core = {"s": {k: {q: v for q, v in s.items() if q not in ("at", "rot", "mirror", "sourcing")} for k, s in c["symbols"].items()},
            "w": sorted((w["from"], w["to"], w.get("length_mm"), w.get("awg")) for w in c["wires"].values()), "l": {k: v["net"] for k, v in c["labels"].items()}, "d": c["devices"]}
    if (warm := data.get("surroundings", {}).get("temperature")) is not None:
        core["t"] = warm
    if data.get("code"):
        core["c"] = data["code"]
    from ..mech import wired
    if wired.seeing(data):
        core["seen"] = {k: data.get(k) for k in ("params", "parts", "assembly", "room", "surroundings")}
    return hashlib.sha1(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()[:16]


def save(root, data: dict, result: dict) -> int:
    """What the graphs show now, and a run to come back to. Returns the run's number."""
    _write(root, data, result)
    return runs.keep(root, data, result)


def _write(root, data: dict, result: dict):
    folder = Path(root) / ".atlas"
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{FILE}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps({**{k: v for k, v in result.items() if k != "signals"}, "circuit": _fingerprint(data, result["kind"])}), encoding="utf-8")
    os.replace(tmp, folder / FILE)


def load(root) -> dict | None:
    try:
        r = json.loads((Path(root) / ".atlas" / FILE).read_text(encoding="utf-8"))
        return r if r["traces"] is not None else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def stale(data: dict, result: dict) -> bool:
    return result.get("circuit") != _fingerprint(data, result["kind"])


def words(result: dict) -> list[str]:
    out = []
    for tr in result["traces"]:
        u = tr["unit"]
        if "about" in tr:
            s = f"{tr['name']}: {', '.join(filter(None, tr['about']))}"
        elif result["kind"] == "frequency":
            s = f"{tr['name']}: strongest {round(tr['peak_db'], 1) + 0.0:.1f} dB at {fmt(tr['peak_hz'], 'Hz')}"
            s += f", falls off below {fmt(tr['low_cut_hz'], 'Hz')}" if "low_cut_hz" in tr else ""
            s += f", falls off above {fmt(tr['high_cut_hz'], 'Hz')}" if "high_cut_hz" in tr else ""
        else:
            s = f"{tr['name']}: {fmt(tr['min'], u)} to {fmt(tr['max'], u)}, average {fmt(tr['mean'], u)}, ends at {fmt(tr['end'], u)}"
            s += f", repeats at {fmt(tr['hz'], 'Hz')}, high {tr['duty'] * 100:.0f}% of the time" if "hz" in tr else ""
        out.append(s)
    return out + [" | ".join(row) for row in result.get("table") or []]
