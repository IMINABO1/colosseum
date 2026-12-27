"""Questions about a circuit that take more than one plain run: sweeps, tolerances, distortion, noise, poles and truth tables.

Each answer holds graphs, a table or both, in the shape draw/scope.py draws and spice.save() keeps.
"""
from __future__ import annotations

import copy
import itertools
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..doc import CommandError, Design, real
from . import cells, spice
from .circuit import Circuit
from .library import fmt, props_of
from .logic import chip, simplify
from .solve import solve

STEADY, TIME, FREQ = ("steady",), ("min", "max", "mean", "rms", "end", "swing", "hz", "duty"), ("peak_db", "low_cut_hz", "high_cut_hz")
WORKS = ("LOAD", "MOTOR", "REG")       # parts that stop, or sag, when their supply is too low
READS = STEADY + TIME + FREQ
TOLERANCE = {"R": .05, "C": .2, "CP": .2, "L": .2, "POT": .2, "SUPERCAP": .2, "ZENER": .05}
BOLTZMANN = 1.380649e-23
AT_ONCE = 6
FLOOR = -120.0      # dB


def _list(show) -> list[str]:
    return [show] if isinstance(show, str) else list(show or [])


# ---- changing a value and reading an answer

def _prop(data: dict, name: str) -> tuple[str, str, float, str]:
    """"R1" or "R1.ohms" as part, property, its value now and its unit."""
    ref, _, prop = str(name).strip().partition(".")
    ckt = Circuit(data)
    dev = ckt.devices.get(ref)
    if dev is None:
        raise CommandError(f"there is no part {ref!r}")
    props = props_of(dev, ckt.symbols[ref])
    numbers = [k for k, v in props.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    prop = prop or dev.value_prop or ""
    if prop not in numbers:
        raise CommandError(f"name a value of {ref}: {', '.join(f'{ref}.{k}' for k in numbers) or 'it has none that can change'}")
    return ref, prop, float(props[prop]), dev.units.get(prop, "")


def _with(data: dict, changes: dict) -> dict:
    """The design with some values changed. Changing "temperature" warms the thermistors too."""
    out = {**data, "circuit": copy.deepcopy(data["circuit"])}
    symbols = out["circuit"]["symbols"]
    for name, v in changes.items():
        if name == "temperature":
            for ref, dev in Circuit(data).devices.items():
                if dev and "celsius" in dev.props:
                    symbols[ref].setdefault("props", {})["celsius"] = v
        else:
            ref, prop, _, _ = _prop(data, name)
            symbols[ref].setdefault("props", {})[prop] = v
    return out


class Reader:
    """Reads the same numbers from any version of the circuit."""

    def __init__(self, show, read="steady", seconds=None, start="settled", source="", low=10, high=1e6, drive=None):
        if read not in READS:
            raise CommandError(f"read can be {', '.join(READS)}")
        if read in TIME and not seconds:
            raise CommandError(f"reading {read} takes a run over time: give seconds")
        if read in FREQ and not source:
            raise CommandError(f"reading {read} needs source, the supply that carries the signal")
        self.show, self.read, self.seconds, self.start, self.source, self.low, self.high, self.drive = _list(show), read, seconds, start, source, low, high, drive

    def __call__(self, data, changes) -> list[tuple[str, str, float]]:
        ckt, celsius = Circuit(_with(data, changes)), changes.get("temperature")
        if self.read == "steady":
            probe = spice.steady(ckt, celsius)
            return [(name, unit, float(y[0])) for name, unit, y in map(probe.named, self.show)]
        if self.read in FREQ:
            tr = spice.over_frequency(ckt, self.source, self.show, self.low, self.high, celsius=celsius)["traces"]
            return [(t["name"], "dB" if self.read == "peak_db" else "Hz", t.get(self.read, math.nan)) for t in tr]
        tr = spice.over_time(ckt, self.seconds, self.show, self.start, self.drive, celsius=celsius)["traces"]
        unit = lambda t: {"hz": "Hz", "duty": ""}.get(self.read, t["unit"])
        return [(t["name"], unit(t), t["max"] - t["min"] if self.read == "swing" else t.get(self.read, math.nan)) for t in tr]

    def many(self, data, changes: list[dict]) -> list[list[tuple[str, str, float]]]:
        if not self.show:
            self.show = self._pick(data, changes)
        with ThreadPoolExecutor(AT_ONCE) as pool:
            return list(pool.map(lambda c: self(data, c), changes))

    def _pick(self, data, changes) -> list[str]:
        """The nets that these changes move the most, for when nobody said what to show."""
        if self.read != "steady":
            raise CommandError("say what to show, such as OUT or I(R1)")
        ckt = Circuit(data)
        nets = [n for n in ckt.nets if not n.startswith("unconnected")]
        rows = []
        for c in (changes[0], changes[len(changes) // 2], changes[-1]):
            probe = spice.steady(Circuit(_with(data, c)), c.get("temperature", 27.0))
            rows.append([float(probe.volts(probe.net.at(ckt.nets[n][0]))[0]) for n in nets])
        moves = np.ptp(np.array(rows), axis=0)
        best = [nets[i] for i in np.argsort(-moves) if moves[i] > 1e-4][:4]
        if not best:
            raise CommandError("no voltage moves with that; name what to show, such as I(R1)")
        return best


def _answer(kind, title, show, ask, traces=(), table=None, x=None, over=(), notes=()) -> dict:
    return {"kind": kind, "title": title, "show": _list(show), "ask": ask, "traces": list(traces), "table": table, "x": x, "over": list(over), "notes": list(notes)}


def _r(v, digits=6) -> float:
    return float(f"{v:.{digits}g}")


# ---- the questions

def sweep(data, part, low=None, high=None, points=21, values=None, also=None, show=None, log=None, **how) -> dict:
    """An answer against a part's value, a source's volts or the temperature. also, {"part": .., "values": [..]}, repeats it for each of its values."""
    warm = part == "temperature"
    ref, prop, now, unit = ("", "temperature", Circuit(data).celsius, "°C") if warm else _prop(data, part)
    if values:
        xs = [real(v, "a value") for v in values]
    else:
        low, high, points = real(low, "low"), real(high, "high"), int(real(points, "points", least=2, most=201))
        if high <= low:
            raise CommandError("high must be above low")
        log = low > 0 and high / low > 50 if log is None else bool(log) and low > 0
        xs = [float(v) for v in (np.geomspace if log else np.linspace)(low, high, points)]
    if len(xs) < 2 or sorted(xs) != xs:
        raise CommandError("give at least two values, going up")
    turns, extra_unit = [{}], ""
    if also:
        if not isinstance(also, dict) or not also.get("part") or not also.get("values") or len(also["values"]) > 8:
            raise CommandError('also looks like {"part": "R2", "values": [1000, 2000]}, with up to 8 values')
        extra_unit = "°C" if also["part"] == "temperature" else _prop(data, also["part"])[3]
        turns = [{also["part"]: real(v, "a value")} for v in also["values"]]
    read = Reader(show, **how)
    got = read.many(data, [{**t, part: x} for t in turns for x in xs])
    traces = []
    for t, turn in enumerate(turns):
        rows = got[t * len(xs):(t + 1) * len(xs)]
        for i, (name, u, _) in enumerate(rows[0]):
            y = [row[i][2] for row in rows]
            if all(math.isnan(v) for v in y):
                raise CommandError(f"{name} has no {read.read} to read")
            pts = [(x, v) for x, v in zip(xs, y) if not math.isnan(v)]
            lo, hi = min(pts, key=lambda p: p[1]), max(pts, key=lambda p: p[1])
            name += "".join(f", {k} = {fmt(v, extra_unit)}" for k, v in turn.items())
            say = lambda p: f"{fmt(p[1], u)} at {fmt(p[0], unit)}"
            traces.append({"name": name, "unit": u, "x": [_r(p[0]) for p in pts], "y": [_r(p[1]) for p in pts], "about": [f"lowest {say(lo)}", f"highest {say(hi)}"]})
    if len(traces) > 8:
        raise CommandError("that makes more than 8 graphs; show fewer things or give fewer values")
    title = f"{'' if read.read == 'steady' else read.read.replace('_', ' ') + ' '}against {'temperature' if warm else f'{ref} {prop}'}"
    notes = ["Only diodes, transistors and thermistors change with temperature here. Resistors and chips stay the same."] if "temperature" in (part, (also or {}).get("part")) else []
    if any(e.p.get("wave") for e in solve(Circuit(data)).elements) and read.read == "steady":
        notes.append("Signals count as their average here.")
    ask = {"part": part, "low": xs[0], "high": xs[-1], "also": also, **how}
    return _answer("sweep", title, show, ask, traces, x={"unit": unit, "log": bool(log), "low": xs[0], "high": xs[-1]}, notes=notes)


def _loose(data, tolerance) -> dict[str, float]:
    """How far each part's value may be off, as a share of it."""
    given = dict(tolerance or {})
    if any(not isinstance(v, (int, float)) or not 0 < v < 1 for v in given.values()):
        raise CommandError('tolerance looks like {"R": 0.05, "C1": 0.1}: parts or kinds of part, and how far off each may be')
    ckt, out = Circuit(data), {}
    known = {s["type"] for s in ckt.symbols.values()} | set(ckt.symbols) | {k for k in given if "." in k and k.partition(".")[0] in ckt.symbols}
    if odd := set(given) - known - set(TOLERANCE):
        raise CommandError(f"there is no part or kind of part {', '.join(sorted(odd))}")
    for ref, s in ckt.symbols.items():
        dev = ckt.devices[ref]
        if dev and (t := given.get(ref, given.get(s["type"], TOLERANCE.get(s["type"])))) and dev.value_prop:
            out[f"{ref}.{dev.value_prop}"] = t
    out |= {k: v for k, v in given.items() if "." in k}
    if not out:
        raise CommandError("nothing here has a tolerance; give one, such as {\"PS1\": 0.05}")
    return out


def spread(data, tolerance=None, runs=200, show=None, **how) -> dict:
    """What parts that aren't exact do to the answer: many random builds, and the worst build there could be."""
    runs, loose, read = int(real(runs, "runs", least=10, most=1000)), _loose(data, tolerance), Reader(show, **how)
    now = {k: _prop(data, k)[2] for k in loose}
    rng = np.random.default_rng(1)
    builds = [{k: now[k] * (1 + t * u) for (k, t), u in zip(loose.items(), rng.uniform(-1, 1, len(loose)))} for _ in range(runs)]
    got = read.many(data, [{}, *({k: now[k] * (1 + t)} for k, t in loose.items()), *builds])
    base, ups, rows = got[0], got[1:1 + len(loose)], got[1 + len(loose):]
    signs = [[1 if up[i][2] >= base[i][2] else -1 for up in ups] for i in range(len(base))]
    ends = read.many(data, [{k: now[k] * (1 + t * way * s) for (k, t), s in zip(loose.items(), sign)} for sign in signs for way in (-1, 1)])
    traces, table, most = [], [["", "As drawn", "Lowest possible", "Highest possible", f"9 in 10 of {runs} builds"]], 0.0
    offs = []
    for i, (name, u, mid) in enumerate(base):
        y = np.array([r[i][2] for r in rows])
        y = y[~np.isnan(y)]
        if math.isnan(mid) or not len(y):
            raise CommandError(f"{name} has no {read.read} to read")
        a, b = sorted((ends[2 * i][i][2], ends[2 * i + 1][i][2]))
        a, b = min(a, float(y.min())), max(b, float(y.max()))
        scale = abs(mid) if abs(mid) > 1e-9 else max(abs(a), abs(b), 1e-12)
        offs.append((name, (y - mid) / scale * 100))
        most = max(most, float(np.abs(offs[-1][1]).max()))
        five, top = np.percentile(y, (5, 95))
        table.append([name, *(fmt(v, u, 4) for v in (mid, a, b)), f"{fmt(five, u, 4)} to {fmt(top, u, 4)}"])
    most = max(most, .01) * 1.02
    for name, off in offs:
        count, edges = np.histogram(off, 31, (-most, most))
        xs = [_r(e) for e in np.repeat(edges, 2)]
        traces.append({"name": name, "unit": "", "x": xs, "y": [0.0, *(float(c) for c in np.repeat(count, 2)), 0.0], "about": [f"usually within ±{np.percentile(np.abs(off), 90):.2g}%", f"worst {np.abs(off).max():.2g}% off"]})
    parts = ", ".join(f"{k.partition('.')[0]} ±{t * 100:g}%" for k, t in list(loose.items())[:8]) + (" and more" if len(loose) > 8 else "")
    return _answer("spread", f"{runs} builds with parts that aren't exact", show, {"tolerance": tolerance or {}, "runs": runs, **how}, traces, table, {"unit": "%", "log": False, "low": -most, "high": most, "name": "off from the drawn value"},
                   notes=[f"Taken: {parts}. Each value is equally likely anywhere in its range.", "The highest and lowest possible assume that each part pushes the answer one way only."])


def sensitivity(data, parts=None, show=None, **how) -> dict:
    """Which parts matter: how far each answer moves when one value rises 1%."""
    ckt, read = Circuit(data), Reader(show, **how)
    names = _list(parts) or [r for r, d in ckt.devices.items() if d and d.value_prop and isinstance(props_of(d, ckt.symbols[r]).get(d.value_prop), (int, float))]
    where = [(*_prop(data, n),) for n in names]
    where = [w for w in where if w[2]]
    if not where:
        raise CommandError("no part here has a value to change")
    got = read.many(data, [{}, *({f"{ref}.{prop}": v * (1 + s)} for ref, prop, v, _ in where for s in (.01, -.01))])
    base, rows = got[0], []
    for k, (ref, prop, v, unit) in enumerate(where):
        up, down = got[1 + 2 * k], got[2 + 2 * k]
        rows.append((f"{ref} ({fmt(v, unit)})", [(u[2] - d[2]) / 2 / (abs(b[2]) or 1) * 100 for u, d, b in zip(up, down, base)]))
    rows.sort(key=lambda r: -max((abs(x) for x in r[1] if not math.isnan(x)), default=0))
    table = [["Part", *(f"{n} ({fmt(v, u)})" for n, u, v in base)], *([n, *("–" if math.isnan(x) else "0%" if abs(x) < 5e-4 else f"{x:+.3f}%" for x in xs)] for n, xs in rows[:16])]
    return _answer("sensitivity", "How far each answer moves when a part's value rises 1%", show, {"parts": _list(parts), **how}, table=table, notes=["The most important part is first."])


def spectrum(data, show=None, hz=None, cycles=10, harmonics=9, start="settled", wait=None, drive=None) -> dict:
    """What frequencies a signal is made of, its harmonics, and its distortion."""
    ckt = Circuit(data)
    if hz is None:
        waves = [e.p["hz"] for e in solve(ckt).elements if e.p.get("wave") not in (None, "noise", "bits")] + [d["hz"] for d in (drive or {}).values() if isinstance(d, dict) and "hz" in d]
        if not waves:
            raise CommandError("give hz, the signal's main frequency")
        hz = min(waves)
    hz, cycles, harmonics = real(hz, "hz", over=0), int(real(cycles, "cycles", least=2, most=50)), int(real(harmonics, "harmonics", least=2, most=30))
    wait = 10 / hz if wait is None else real(wait, "wait", least=0)
    length = cycles / hz
    t, probe = spice.run_time(ckt, wait + length, start, drive, step=1 / (hz * max(1000, 60 * harmonics)))
    if len(t) > 3e6:
        raise CommandError("that is too long a run; use fewer cycles or a shorter wait")
    n = cycles * 2048
    at = wait + np.arange(n) * length / n
    rows = [probe.named(s) for s in _list(show)] if show else probe.liveliest()
    traces, table = [], [["", *(r[0] for r in rows[:8])]]
    sizes = []
    for name, unit, y in rows[:8]:
        f = np.abs(np.fft.rfft(np.interp(at, t, y))) / n * 2
        f[0] /= 2
        size = [float(f[k * cycles]) for k in range(1, harmonics + 1)]
        thd = math.sqrt(sum(s * s for s in size[1:])) / size[0] * 100 if size[0] > 1e-9 else math.nan
        sizes.append([f"{fmt(float(f[0]), unit)}", *(fmt(s, unit) for s in size), "–" if math.isnan(thd) else f"{thd:.3g}%"])
        keep = slice(1, min(cycles * max(harmonics + 1, 30), len(f)))
        db = np.maximum(20 * np.log10(np.maximum(f[keep] / math.sqrt(2), 1e-30)), FLOOR)
        k = int(np.argmax(f[1:])) + 1
        traces.append({"name": name, "unit": f"dB{unit}", "x": [_r(q * hz / cycles) for q in range(1, len(db) + 1)], "y": [_r(v, 5) for v in db],
                       "about": [f"strongest at {fmt(k * hz / cycles, 'Hz')}", "" if math.isnan(thd) else f"distortion {thd:.3g}%"]})
    if not traces:
        raise CommandError("nothing changes in this circuit, so it holds no frequencies")
    for i, label in enumerate(["Steady part", *(f"{fmt(k * hz, 'Hz', 4)}" for k in range(1, harmonics + 1)), "Distortion"]):
        table.append([label, *(s[i] for s in sizes)])
    return _answer("spectrum", f"what the signal is made of, for {fmt(hz, 'Hz')}", show, {"hz": hz, "cycles": cycles}, traces, table, {"unit": "Hz", "log": True, "low": hz / cycles, "high": traces[0]["x"][-1]},
                   notes=["dBV: 0 dB is 1 V RMS. Distortion is all the harmonics together against the main frequency. The table gives peak sizes.", *probe.net.notes])


def noise(data, source, out, low=10, high=1e5, ohms=None, celsius=None) -> dict:
    """The hiss the parts themselves make at one point."""
    low, high = real(low, "low", over=0), real(high, "high", over=0)
    if high <= low:
        raise CommandError("high must be above low")
    net = spice.driven(Circuit(data), source, celsius)
    got = spice.run(net, f".noise v({spice.Probe(net, {'': np.zeros(1)}).point(out)}) {net.ac_name} dec 20 {low:g} {high:g}", "frequency")
    f, y = got["frequency"], got["onoise_spectrum"]
    total = math.sqrt(float(np.trapezoid(y * y, f)))
    mid = int(np.argmin(np.abs(np.log(f / math.sqrt(low * high)))))
    about = [f"{fmt(float(y[mid]), 'V')}/√Hz at {fmt(float(f[mid]), 'Hz')}", f"{fmt(total, 'V')} RMS in all"]
    table = None
    if ohms:
        r = real(ohms, "ohms", over=0)
        figure = lambda k: 10 * math.log10(1 + float(got["inoise_spectrum"][k]) ** 2 / (4 * BOLTZMANN * 290 * r))
        table = [["Frequency", "Noise figure"], *([fmt(float(f[k]), "Hz"), f"{figure(k):.2f} dB"] for k in np.linspace(0, len(f) - 1, 5).astype(int))]
    return _answer("noise", f"noise at {out}", [out], {"source": source, "low": low, "high": high, "ohms": ohms}, [{"name": out, "unit": "V/√Hz", "x": [_r(v) for v in f], "y": [_r(v) for v in y], "about": about}], table,
                   {"unit": "Hz", "log": True, "low": low, "high": high}, notes=["Resistors, diodes, junction transistors and JFETs make noise here. MOSFETs, op-amps and other chips count as silent, so a real circuit hisses more."])


def transfer(data, source, out, celsius=None) -> dict:
    """Small-signal gain from a source to a point, and the resistances at both ends."""
    net = spice.driven(Circuit(data), source, celsius)
    got = spice.run(net, f".tf v({spice.Probe(net, {'': np.zeros(1)}).point(out)}) {net.ac_name}")
    read = lambda word: next(float(v[0].real) for k, v in got.items() if word in k)
    gain, into, back = read("transfer_function"), read("input_impedance"), read("output_impedance")
    big = lambda r: "over 100 MΩ" if abs(r) > 1e8 else fmt(r, "Ω")
    table = [["", ""], [f"Volts at {out} for each volt at {source}", f"{gain:.4g}"], [f"Resistance {source} sees", big(into)], [f"Resistance behind {out}", big(back)]]
    return _answer("transfer", f"{source} to {out}, for small slow changes", [out], {"source": source}, table=table)


def poles(data, source, out, celsius=None) -> dict:
    """Poles and zeros: the circuit's own rhythms, and whether any of them grows."""
    net = spice.driven(Circuit(data), source, celsius)
    a, b = net.ac_nodes
    got = spice.run(net, f".pz {a} {b} {spice.Probe(net, {'': np.zeros(1)}).point(out)} 0 vol pz")
    rows, grows = [], False
    for kind in ("pole", "zero"):
        found = [complex(v[0]) for k, v in got.items() if f"{kind}(" in k]
        for s in sorted((s for s in found if s.imag >= -1e-9 * abs(s) and 1e-6 < abs(s) < 2 * math.pi * 1e9), key=abs):
            ring = abs(s.imag) > 1e-6 * abs(s)
            grows |= kind == "pole" and s.real > 0
            nature = "grows: unstable" if kind == "pole" and s.real > 0 else f"rings, Q = {abs(s) / (2 * abs(s.real) or 1e-30):.3g}" if ring and kind == "pole" else f"settles in {fmt(5 / abs(s.real), 's')}" if kind == "pole" else ""
            rows.append([kind.capitalize(), fmt(abs(s) / 2 / math.pi, "Hz", 4), f"{s.real:.4g}" + (f" ± {s.imag:.4g}j" if ring else ""), nature])
    if not rows:
        raise CommandError(f"there are no poles or zeros below 1 GHz between {source} and {out}")
    return _answer("poles", f"poles and zeros from {source} to {out}", [out], {"source": source}, table=[["", "Frequency", "s, per second", ""], *rows],
                   over=["This circuit is unstable: one of its poles grows by itself."] if grows else [])


def truth(data, inputs=None, show=None, high=None) -> dict:
    """Every combination of the inputs, and the shortest logic that does the same."""
    ckt = Circuit(data)
    kinds = {r: {m[0] for m in d.model} if d else set() for r, d in ckt.devices.items()}
    logic = [(ref, m) for ref, d in ckt.devices.items() if d for m in d.model if m[0] == "LOGIC"]
    fed = {ckt.net_of[f"{ref}.{p}"] for ref, m in logic for p in m[3]}
    made = {ckt.net_of[f"{ref}.{p}"] for ref, m in logic for p in m[4]}
    ins = _list(inputs) or [r for r, k in kinds.items() if k == {"SW"}]
    if not ins:
        ins = [n for n in ckt.nets if n in fed and all(q.partition(".")[0] in {r for r, _ in logic} for q in ckt.nets[n]) and n not in made]
        ins = [ckt.nets[n][0] for n in ins]
    outs = _list(show) or [f"{ref}.{p}" for ref, m in logic for p in m[4] if ckt.net_of[f"{ref}.{p}"] not in fed]
    if not 1 <= len(ins) <= 6 or not 1 <= len(outs) <= 8:
        raise CommandError("name 1 to 6 inputs (switches, supplies or pins) and 1 to 8 outputs to show")
    if any(len(chip(m[5]).flops) for _, m in logic):
        remembers = ["Chips here remember, so their outputs depend on what came before. Simulate over time to see that."]
    else:
        remembers = []
    top = real(high, "high", over=0) if high else max((e.p["e"] for e in solve(ckt).elements if e.kind == "V"), default=5.0)
    d = Design.from_data(copy.deepcopy(data))
    ground = next((f"{r}.{p.name}" for r, dev in ckt.devices.items() if dev for p in dev.pins if p.type == "ground"), None)
    knobs = []
    for i, name in enumerate(ins):
        ref, _, pin = name.partition(".")
        if not pin and kinds.get(ref) == {"SW"}:
            knobs.append((ref, "closed", (False, True)))
        elif not pin and "V" in kinds.get(ref, ()):
            knobs.append((ref, "volts", (1e-6, top)))
        else:
            at = name if name in ckt.net_of else ckt.nets[name][0] if name in ckt.nets else None
            if at is None or ground is None:
                raise CommandError(f"{name!r} isn't a switch, supply, net or pin" if at is None else "the circuit has no ground")
            extra = f"ZZ{i}"
            for c in ({"do": "add_symbol", "type": "SUPPLY", "ref": extra, "at": [0, 0], "props": {"volts": top}}, {"do": "connect", "a": f"{extra}.+", "b": at}, {"do": "connect", "a": f"{extra}.-", "b": ground}):
                d._one(c, 0)
            knobs.append((extra, "volts", (1e-6, top)))
    rows, ones, odd = [], [[] for _ in outs], False
    for row, bits in enumerate(itertools.product((0, 1), repeat=len(ins))):
        for (ref, prop, choice), b in zip(knobs, bits):
            d.data["circuit"]["symbols"][ref].setdefault("props", {})[prop] = choice[b]
        now = Circuit(d.data)
        r = solve(now)
        said = []
        for i, o in enumerate(outs):
            at = o if o in now.net_of else now.nets[o][0] if o in now.nets else None
            if at is None:
                raise CommandError(f"there is no net or pin {o!r}")
            v = r.volts.get(at) if r.converged else None
            if v is None:
                odd = True
            elif v > top / 2:
                ones[i].append(row)
            said.append("?" if v is None else str(int(v > top / 2)))
        rows.append([*map(str, bits), *said])
    names = [n.replace(".", "_") for n in ins]
    notes = [f"{o} = {simplify(names, m)}" for o, m in zip(outs, ones)] if not odd else ["? marks an output that floats or doesn't settle."]
    return _answer("truth", "every combination of the inputs", show, {"inputs": _list(inputs)}, table=[[*ins, *outs], *rows], notes=[*notes, *remembers])


def _working(res) -> dict[str, bool]:
    """Which parts have the supply they need. A regulator that can only pass on what it gets has not."""
    out = {}
    for e in res.elements:
        if e.kind in WORKS and not (e.kind == "MOTOR" and e.p.get("stall")):
            out[e.ref] = out.get(e.ref, True) and e.state in ("on", "limit") and e.ref not in res.cycling
    return out


def life(data, battery=None, amps=None, show=None, points=100) -> dict:
    """How long the batteries last, and what stops working on the way down. amps is the average current when it isn't the steady one, such as from a run with the program."""
    ckt, points = Circuit(data), int(real(points, "points", least=10, most=1000))
    packs = cells.packs(ckt)
    if not packs:
        raise CommandError("there is no battery here that runs down; give one a capacity_mah and a chemistry")
    if battery and battery not in packs:
        raise CommandError(f"{battery!r} isn't a battery that runs down; {', '.join(packs)} would do")
    if amps is not None:
        amps = real(amps, "amps", over=0)
        if not battery and len(packs) > 1:
            raise CommandError(f"say which battery gives those amps: {', '.join(packs)}")
        battery = battery or next(iter(packs))
    left, hours, rows, stopped, notes = {r: p.charge for r, p in packs.items()}, 0.0, [], {}, []
    ends = {r: [f"{r}.{x}" for x in ckt.devices[r].model[0][1:3]] for r in packs}

    def circuit(left) -> Circuit:
        out = {**data, "circuit": {**data["circuit"], "symbols": dict(data["circuit"]["symbols"])}}
        for r, v in left.items():
            s = out["circuit"]["symbols"][r]
            out["circuit"]["symbols"][r] = {**s, "props": {**s.get("props", {}), "charge": max(v, 0.0)}}
        return Circuit(out)

    def now():
        res = solve(circuit(left))
        flow = {r: -res.pin_amps.get(ends[r][0], 0.0) for r in packs}
        return res, flow if amps is None else {**flow, battery: amps}

    def drain(flow, r) -> float:
        """In % an hour."""
        return flow[r] / packs[r].mah * 1e5

    def note(res):
        rows.append((hours, dict(left), {r: res.across(*ends[r]) for r in packs}))

    res, flow = now()
    note(res)
    start, needs = flow, [r for r, on in _working(res).items() if on]
    while min(left.values()) > 0 and not (needs and len(stopped) == len(needs)) and len(rows) < 4 * points:
        quick = max(packs, key=lambda r: abs(drain(flow, r)))
        rate = drain(flow, quick)
        room = min(100 / points, left[quick] if rate > 0 else 100 - left[quick])
        if abs(flow[quick]) < 1e-9 or room < 1e-9:
            break
        was, before, at = left, flow, hours
        for turn in range(2):       # once with the current now, then with the average of now and then
            step = room / abs(rate)
            hours, left = at + step, {r: min(max(was[r] - drain(before, r) * step, 0.0), 100.0) for r in packs}
            left[quick] = was[quick] - math.copysign(room, rate)
            res, flow = now()
            rate = (drain(before, quick) + drain(flow, quick)) / 2 if drain(flow, quick) * rate > 0 else rate
        note(res)
        for ref, on in _working(res).items():
            if ref in needs and not on and ref not in stopped:
                stopped[ref] = hours
                notes.append(f"{ref} no longer gets the volts it needs after {cells.lasting(hours)}, with " + " and ".join(f"{left[r]:.0f} % left in {r} ({fmt(rows[-1][2][r], 'V')})" for r in packs) + ".")
    extra = []
    if show:
        with ThreadPoolExecutor(AT_ONCE) as pool:
            extra = list(pool.map(lambda row: [(n, u, float(y[0])) for n, u, y in map(spice.steady(circuit(row[1])).named, _list(show))], rows))
    dead = [r for r in packs if left[r] <= 1e-6]
    said = [f"{r} is empty after {cells.lasting(hours)}." for r in dead]
    if all(abs(i) < 1e-9 for i in start.values()):
        said = ["Nothing takes any current, so nothing runs down."]
    elif not dead and not stopped:
        said = [f"{r} gives {fmt(i, 'A')}." for r, i in start.items() if abs(i) >= 1e-9]
    if any(dev and any(m[0] == "MCU" for m in dev.model) for dev in ckt.devices.values()) and amps is None:
        notes.append("Programs aren't run here: every pin does what the design sets. For the real average, simulate the program and give its current as amps.")
    if hours > 24 * 60:
        notes.append("Batteries also lose charge by themselves over months. That isn't counted.")
    if ckt.celsius < 10:
        notes.append("In the cold a battery gives less than this. That isn't counted.")
    x = [_r(r[0]) for r in rows]
    about = lambda y, u: [f"from {fmt(y[0], u)} to {fmt(y[-1], u)}"]
    line = lambda name, u, y: {"name": name, "unit": u, "x": x, "y": [_r(v) for v in y], "about": about(y, u)}
    traces = [line(n, u, [e[k][2] for e in extra]) for k, (n, u, _) in enumerate(extra[0])] if extra else [line(f"across {r}", "V", [row[2][r] for row in rows]) for r in list(packs)[:3]]
    traces += [line(f"charge({r})", "%", [row[1][r] for row in rows]) for r in list(packs)[:8 - len(traces)]]
    return _answer("life", "as the battery runs down" if len(packs) == 1 else "as the batteries run down", show, {"battery": battery, "amps": amps}, traces, x={"unit": "h", "log": False, "low": 0.0, "high": max(hours, 1e-9)}, notes=[*said, *notes])


KINDS = {"life": life, "sweep": sweep, "spread": spread, "sensitivity": sensitivity, "spectrum": spectrum, "noise": noise, "transfer": transfer, "poles": poles, "truth": truth}


def run(data: dict, kind: str, **ask) -> dict:
    ckt = Circuit(data)
    if kind == "time":
        return spice.over_time(ckt, **ask)
    if kind == "frequency":
        return spice.over_frequency(ckt, **ask)
    if kind not in KINDS:
        raise CommandError(f"there is no analysis {kind!r}; there are time, frequency, {', '.join(KINDS)}")
    try:
        return KINDS[kind](data, **ask)
    except TypeError as e:
        if "argument" in str(e):
            raise CommandError(f"{kind}: {str(e).partition('() ')[2] or e}") from None
        raise
