"""DC operating point by modified nodal analysis, with parts that switch off, drop out, clamp or blow.

Each element is linearised around the last solution (Newton). Once the voltages settle, parts whose
conditions no longer hold change state (a load below its minimum turns off, a fuse over its rating opens)
and the circuit is solved again. If the states never settle, the parts that keep flipping are browning out.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import cells, logic
from .circuit import Circuit
from .library import props_of

GMIN = 1e-12
BETA_R = 2.0


def awg_ohm_per_m(awg: float) -> float:
    d = .127 * 92 ** ((36 - awg) / 39)
    return .01724 / (math.pi / 4 * d * d)


@dataclass
class Element:
    ref: str
    kind: str
    nodes: list[int]
    pins: list[str]
    p: dict
    state: str = "on"
    prev: str = "on"
    mem: dict = field(default_factory=dict)
    i: list[float] = field(default_factory=list)


def _val(x, props):
    return props.get(x[1:]) if isinstance(x, str) and x.startswith("$") else x


SOURCES = ("V", "PV", "I")
SENSE = 1e-3                        # ohms a current-controlled source puts in the way of what it measures
SCR_DROP, SCR_OHM = .9, .02
# parts whose sides only meet through a magnetic field, light or a contact
ISLANDS = {"XFMR": lambda n: [n[i:i + 2] for i in range(0, len(n), 2)], "RELAY": lambda n: [n[:2], n[2:]], "OPTO": lambda n: [n[:2], n[2:]], "CTRL": lambda n: [n[:2], n[2:]]}


def jfet(vgs, vds, idss, vp):
    """Square law. vp is the size of the pinch-off voltage."""
    if vds < 0:
        return -jfet(vgs - vds, -vds, idss, vp)
    over, b = max(vgs + vp, 0.0), idss / vp ** 2
    return b * (over ** 2 if vds > over else 2 * over * vds - vds ** 2)


class Result:
    def __init__(self):
        self.converged = True
        self.volts: dict[str, float] = {}
        self.pin_amps: dict[str, float] = {}
        self.wire_amps: dict[str, float] = {}
        self.elements: list[Element] = []
        self.cycling: set[str] = set()
        self.unsettled: set[str] = set()
        self.blown: set[str] = set()
        self.power: dict[str, float] = {}
        self.has_source = False

    def across(self, a: str, b: str) -> float | None:
        va, vb = self.volts.get(a), self.volts.get(b)
        return None if va is None or vb is None else va - vb

    def as_dict(self) -> dict:
        r = lambda v: round(v, 6)
        return {"converged": self.converged, "volts": {k: r(v) for k, v in self.volts.items() if ".*" not in k},
                "pin_amps": {k: r(v) for k, v in self.pin_amps.items() if ".*" not in k}, "wire_amps": {k: r(v) for k, v in self.wire_amps.items()},
                "power": {k: r(v) for k, v in self.power.items()}, "browning_out": sorted(self.cycling), "unsettled": sorted(self.unsettled), "blown": sorted(self.blown)}


class Solver:
    def __init__(self, ckt: Circuit):
        self.ckt = ckt
        self.ramp = 1.0
        self.points: dict[str, int] = {}
        self._nodes()
        self.els: list[Element] = []
        for ref, dev in ckt.devices.items():
            if dev is not None:
                self._elements(ref, dev)
        for wid, ohm in self.wire_ohm.items():
            w = ckt.c["wires"][wid]
            self.els.append(Element(f"wire:{wid}", "R", [self.points[w["from"]], self.points[w["to"]]], [], {"ohm": ohm}))

    def _nodes(self):
        c = self.ckt.c
        self.wire_ohm = {}
        parent: dict[str, str] = {}

        def find(a):
            parent.setdefault(a, a)
            while parent[a] != a:
                a = parent[a]
            return a

        for net in self.ckt.nets.values():
            for m in net:
                find(m)
        for wid, w in c["wires"].items():
            if w.get("length_mm"):
                self.wire_ohm[wid] = max(awg_ohm_per_m(w.get("awg", 22)) * w["length_mm"] / 1000, 1e-5)
            else:
                parent[find(w["to"])] = find(w["from"])
        first = {}
        for lid, lab in c["labels"].items():
            parent[find(lid)] = find(first.setdefault(lab["net"], lid))
        index: dict[str, int] = {}
        for p in list(parent):
            self.points[p] = index.setdefault(find(p), len(index))
        self.n = len(index)

    def _elements(self, ref, dev):
        pr = props_of(dev, self.ckt.symbols[ref])
        node = lambda name: self.points[f"{ref}.{name}"]
        for m in dev.model:
            kind, args = m[0], m[1:]
            opt = {k: _val(v, pr) for k, v in args[-1].items()} if args and isinstance(args[-1], dict) else {}

            def el(kind, pins, state="on", **p):
                self.els.append(Element(ref, kind, [node(x) for x in pins], [f"{ref}.{x}" for x in pins], {**opt, **p}, state))

            v = lambda i: float(_val(args[i], pr))
            if kind == "R":
                el("R", args[:2], ohm=max(v(2), 1e-4))
            elif kind == "OPEN":
                el("OPEN", args[:2])
            elif kind == "LIMIT":
                el("OPEN", args[:2], v_max=v(2))
            elif kind == "FUSE":
                el("FUSE", args[:2], ohm=v(2), amps=v(3))
            elif kind == "SW":
                el("SW", args[:2], "on" if bool(_val(args[2], pr)) != bool(opt.get("inverted")) else "off")
            elif kind == "POT":
                r, pos = v(3), min(max(v(4), 0), 1)
                el("R", [args[0], args[1]], ohm=max(r * pos, 1))
                el("R", [args[1], args[2]], ohm=max(r * (1 - pos), 1))
            elif kind == "V":
                pack = cells.pack(pr)
                volts, ohm = pack.at(pack.charge) if pack else (v(2), v(3))
                el("V", args[:2], e=volts, r=max(ohm, 1e-4), **({"pack": pack} if pack else {}))
            elif kind == "USB":
                if _val(args[2], pr):
                    el("V", args[:2], **{"e": 5.0, "r": 0.2, "i_max": 0.5, **opt})
            elif kind == "PV":
                voc, isc, vmp, imp, sun = (v(i) for i in range(2, 7))
                c2 = (vmp / voc - 1) / math.log(1 - imp / isc)
                el("PV", args[:2], isc=isc * sun, a=c2 * voc, c1=(1 - imp / isc) * math.exp(-vmp / (c2 * voc)))
            elif kind == "D":
                nvt = 0.05 if v(2) < 1.3 else 0.09
                el("D", args[:2], nvt=nvt, isat=v(3) / math.exp(v(2) / nvt))
            elif kind == "LOAD":
                el("LOAD", args[:2], amps=v(2), v_min=v(3), v_max=v(4), v_abs=v(5))
            elif kind == "MOTOR":
                el("MOTOR", args[:2], volts=v(2), ohm=v(3), run=v(4))
            elif kind == "REG":
                el("REG", args[:3], volts=v(3), drop=v(4), i_max=v(5))
            elif kind == "REGFB":       # drives its output to hold a fourth pin at volts, like the feedback pin of a regulator
                el("REG", [args[0], args[1], args[3], args[2]], volts=v(4), drop=v(5), i_max=v(6))
            elif kind == "NMOS":
                el("NMOS", args[:3], th=v(3), full=v(4), ron=v(5))
                el("D", [args[2], args[1]], nvt=0.05, isat=1e-9, body=True)
            elif kind == "NPN":
                el("NPN", args[:3], beta=v(3), nvt=0.05, isat=1e-3 / math.exp(.7 / .05))
            elif kind == "OPAMP":
                el("OPAMP", args[:5], "lin")
            elif kind == "PNP":
                el("NPN", args[:3], beta=v(3), nvt=0.05, isat=1e-3 / math.exp(.7 / .05), mirror=True)
            elif kind == "PMOS":
                el("NMOS", args[:3], th=v(3), full=v(4), ron=v(5), mirror=True)
                el("D", [args[1], args[2]], nvt=0.05, isat=1e-9, body=True)
            elif kind in ("NJFET", "PJFET"):
                el("JFET", args[:3], idss=v(3), vp=v(4), mirror=kind == "PJFET")
            elif kind == "IGBT":
                el("IGBT", args[:3], th=v(3), full=v(4), drop=v(5), ron=v(6))
            elif kind == "ZENER":
                nvt = max(.05, v(2) / 300)
                el("D", args[:2], nvt=.05, isat=v(3) / math.exp(.8 / .05), vz=v(2))
                el("D", [args[1], args[0]], nvt=nvt, isat=v(3) / math.exp(v(2) / nvt), start=v(2), zener=True)
            elif kind == "MOV":
                for a, b in (args[:2], args[1::-1]):
                    el("D", [a, b], nvt=v(2) / 25, isat=1e-3 / math.exp(25), start=v(2) * .9, gap=v(2))
            elif kind == "NTC":
                el("R", args[:2], ohm=v(2) * math.exp(v(3) * (1 / (v(4) + 273.15) - 1 / 298.15)))
            elif kind == "LDR":
                el("R", args[:2], ohm=min(v(2) * (max(v(4), .01) / 10) ** -v(3), 1e7))
            elif kind == "SCR":
                el("SCR", args[:3], "off", gate=v(3), hold=v(4))
            elif kind == "OPTO":
                el("OPTO", args[:4], nvt=.05, isat=v(5) / math.exp(v(4) / .05), ctr=v(6))
            elif kind == "I":
                el("I", args[:2], amps=v(2))
            elif kind == "WAVE":
                el("V", args[:2], e=self._average(v(2), opt), r=max(v(3), 1e-4))
            elif kind == "CTRL":
                el("CTRL", args[:4], gain=v(4))
            elif kind in ("XFMR", "XFMR_CT"):
                pins = args[:4] if kind == "XFMR" else [*args[:4], args[3], args[4]]
                turns, henries, link, rp, rs = (v(i) for i in range(len(args[:-5]) if not opt else len(args) - 6, len(args) - bool(opt)))
                el("XFMR", pins, ratio=turns, henries=henries, k=min(link, .99999), rp=max(rp, 1e-3), rs=max(rs, 1e-3))
            elif kind == "TLINE":
                el("TLINE", args[:4], z0=v(4), delay=v(5))
            elif kind == "RELAY":
                el("RELAY", args[:5], "off", volts=v(5), ohm=v(6))
            elif kind == "COMP":
                el("COMP", args[:5], "high")
            elif kind == "TIMER":
                el("TIMER", args[:8], "low")
            elif kind == "LOGIC":
                el("LOGIC", [*args[:2], *args[2], *args[3]], "0" * len(args[3]), chip=args[4])
            elif kind == "GM":
                el("GM", args[:5], gm=v(5))
            elif kind == "MCU":
                modes = _val(args[3], pr) or {}
                for pin in args[2]:
                    mode = str(modes.get(pin, "input"))
                    if mode != "input":
                        el("IO", [args[0], args[1], pin], mode=mode)

    @staticmethod
    def _average(offset, opt) -> float:
        """What a repeating signal comes to on average. That is all the steady solver can use."""
        if opt["wave"] == "clock":
            return opt["peak"] * opt.get("duty", .5)
        if opt["wave"] == "bits":
            bits = opt["bits"].replace(" ", "")
            return opt["peak"] * bits.count("1") / len(bits)
        return offset + (opt.get("peak", 1.0) * (2 * opt.get("duty", .5) - 1) if opt["wave"] == "square" else 0.0)

    def solve(self) -> Result:
        res = Result()
        res.elements = self.els
        res.has_source = any(e.kind in SOURCES for e in self.els)
        refs = self._references()
        v = np.zeros(self.n)
        for e in self.els:
            if e.kind == "V":
                v[e.nodes[0]] = max(v[e.nodes[0]], e.p["e"])
        seen: dict[tuple, int] = {}
        flips: list[str] = []
        held: set[int] = set()
        for _ in range(120):
            v, res.converged = self._settle(v, refs)
            worst = None
            for k, e in enumerate(self.els):
                if k in held:
                    continue
                want, how_bad = self._next_state(e, v)
                if want != e.state and (worst is None or how_bad > worst[2]):
                    worst = (k, want, how_bad)
            if worst is None:
                break
            k, want, _ = worst
            self.els[k].prev, self.els[k].state = self.els[k].state, want
            flips.append(k)
            sig = tuple(e.state for e in self.els)
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] > 2:
                loop = set(flips[-6:]) & {i for i, e in enumerate(self.els) if e.kind in ("LOAD", "MOTOR", "REG", "GM")}
                for i in loop or {k}:
                    held.add(i)
                    if i not in loop:
                        res.unsettled.add(self.els[i].ref)
                        continue
                    self.els[i].state = "off"
                    if self.els[i].kind != "GM":
                        res.cycling.add(self.els[i].ref)
                seen.clear()
                flips.clear()
        else:
            res.converged = False
        self._report(res, v)
        return res

    def _references(self) -> list[int]:
        """One 0 V reference per separate piece of circuit: its GND label if it has one, else a source's minus."""
        parent = list(range(self.n))

        def find(a):
            while parent[a] != a:
                a = parent[a]
            return a

        for e in self.els:
            for group in ISLANDS.get(e.kind, lambda n: [n])(e.nodes):
                for b in group[1:]:
                    parent[find(b)] = find(group[0])
        refs: dict[int, int] = {}
        for lab_id, lab in self.ckt.c["labels"].items():
            if lab.get("kind") == "ground":
                refs.setdefault(find(self.points[lab_id]), self.points[lab_id])
        for e in self.els:
            if e.kind in SOURCES:
                refs.setdefault(find(e.nodes[1]), e.nodes[1])
        for ref, dev in self.ckt.devices.items():
            for p in dev.pins if dev else ():
                if p.type == "ground":
                    n = self.points[f"{ref}.{p.name}"]
                    refs.setdefault(find(n), n)
        for n in range(self.n):
            refs.setdefault(find(n), n)
        return list(refs.values())

    def _settle(self, v, refs):
        """Newton from the last answer. If that fails, turn the sources up from zero and follow the circuit there."""
        got, ok = self._newton(v, refs)
        if ok:
            return got, True
        for e in self.els:
            e.mem.clear()
        got = np.zeros(self.n)
        try:
            for self.ramp in np.linspace(.05, 1, 20):
                got, ok = self._newton(got, refs)
        finally:
            self.ramp = 1.0
        return got, ok

    def _newton(self, v, refs):
        for it in range(400):
            G = np.zeros((self.n, self.n))
            I = np.zeros(self.n)
            G[np.arange(self.n), np.arange(self.n)] += GMIN
            for r in refs:
                G[r, r] += 1e6
            for e in self.els:
                for a, b, g, ieq in self._stamps(e, v):
                    a, b = e.nodes[a], e.nodes[b]
                    if isinstance(g, tuple):
                        gm, c, d = g[0], e.nodes[g[1]], e.nodes[g[2]]
                        G[a, c] += gm; G[a, d] -= gm; G[b, c] -= gm; G[b, d] += gm
                    else:
                        G[a, a] += g; G[b, b] += g; G[a, b] -= g; G[b, a] -= g
                    I[a] -= ieq; I[b] += ieq
            self.G = G
            new = np.linalg.solve(G, I)
            step = new - v
            if it > 30:
                step *= 0.5 if it < 200 else 0.2
            v = v + step
            lagging = any(abs(at - (v[e.nodes[a]] - v[e.nodes[b]]) * (-1 if e.p.get("mirror") else 1)) > 1e-5 for e in self.els for (a, b), at in e.mem.get("junctions", {}).items()) \
                or any(e.mem.get("behind") for e in self.els)
            # points that only leaks hold can't come closer than rounding lets them
            if np.max(np.abs(step), initial=0) < (1e-7 if it < 60 else 1e-5) and not lagging:
                return v, True
        return v, False

    def _junction(self, e: Element, v, a, b, vt, start=0.0):
        """The voltage to linearise a junction at: exponentials overflow unless each step is kept short."""
        at = e.mem.setdefault("junctions", {})
        last = at.get((a, b), start)
        hi = last + 2 * vt if last > 4 * vt else max(last, 0) + 6 * vt
        at[a, b] = min(max(v[e.nodes[a]] - v[e.nodes[b]], last - 40 * vt), hi)
        return at[a, b]

    @staticmethod
    def _lag(e: Element, name, want):
        """A current that depends on another one, approached over several iterations so Newton stays stable."""
        e.mem[name] = e.mem.get(name, 0.0) + .6 * (want - e.mem.get(name, 0.0))
        e.mem["behind"] = abs(want - e.mem[name]) > 1e-7 + 1e-6 * abs(want)
        return e.mem[name]

    def _stamps(self, e: Element, v):
        """Each stamp is a current from terminal a to terminal b of the element: g*(Va-Vb) + ieq, or gm*(Vc-Vd) + ieq."""
        if e.p.get("mirror"):       # a PNP or P-channel part is its N twin with every voltage and current turned round
            return [(a, b, g, -ieq) for a, b, g, ieq in self._one_way(e, -v)]
        return self._one_way(e, v)

    @staticmethod
    def _curve(v, n, a, b, amps):
        """Stamps for any smooth current from a to b. amps takes the element's voltages, measured from b."""
        at = [v[i] - v[n[b]] for i in n]
        i0 = rest = amps(at)
        out = []
        for k in range(len(n)):
            if k != b:
                g = (amps([x + 1e-6 * (j == k) for j, x in enumerate(at)]) - i0) / 1e-6
                out.append((a, b, (g, k, b), 0.0))
                rest -= g * at[k]
        return [*out, (a, b, 1e-10, rest)]

    def _one_way(self, e: Element, v):
        n, p = e.nodes, e.p
        dv = v[n[0]] - v[n[1]] if len(n) > 1 else 0.0
        k = e.kind
        if k == "R":
            return [(0, 1, 1 / p["ohm"], 0.0)]
        if k == "FUSE":
            return [(0, 1, 1 / max(p["ohm"], 1e-3) if e.state == "on" else 1e-9, 0.0)]
        if k == "SW":
            return [(0, 1, 100.0 if e.state == "on" else 1e-9, 0.0)]
        if k == "OPEN":
            return []
        if k == "V":
            return [(0, 1, 1 / p["r"], -p["e"] * self.ramp / p["r"])]
        if k in ("D", "PV"):
            vt = p["nvt"] if k == "D" else p["a"]
            vd = self._junction(e, v, 0, 1, vt, p.get("start", .6) if k == "D" else 0.0)
            if k == "D":
                ex = math.exp(min(max(vd / vt, -60), 400))
                i, g = p["isat"] * (ex - 1), p["isat"] / vt * ex + 1e-10
            else:
                ex = math.exp(min(vd / vt, 200))
                i, g = -p["isc"] * self.ramp + p["isc"] * p["c1"] * (ex - 1), p["isc"] * p["c1"] / vt * ex + 1e-9
            return [(0, 1, g, i - g * vd)]
        if k == "LOAD":
            if e.state == "on":
                soft = max(p["v_min"] * .3, .05)
                if dv >= soft:
                    return [(0, 1, 0.0, p["amps"])]
                return [(0, 1, p["amps"] / soft, 0.0)]
            return [(0, 1, 1e-7, 0.0)]
        if k == "MOTOR":
            if e.state == "on":
                bemf = max(p["volts"] - p["run"] * p["ohm"], 0) / p["volts"]
                return [(0, 1, (1 - bemf) / p["ohm"], 0.0)]
            return [(0, 1, 1 / p["ohm"], 0.0)]
        if k == "REG":
            vin, gnd = v[n[0]], n[2]
            if e.state == "off":
                return [(0, 2, 1e-7, 0.0)]
            target = p["volts"] if e.state != "dropout" else max(vin - v[gnd] - p["drop"], 0.0)
            if e.state == "limit":
                iout, st = p["i_max"] * 1.5, [(2, 1, 0.0, p["i_max"] * 1.5)]
            else:
                r = 0.01
                back = 3 if len(n) > 3 and e.state == "on" else 1
                r = .002 if back == 3 else r
                if e.state == "dropout" and (target > 0 or len(n) > 3):
                    iout, st = (vin - p["drop"] - v[n[1]]) / r, [(2, 1, (1 / r, 0, 1), -p["drop"] / r)]
                else:
                    iout, st = (target - (v[n[back]] - v[gnd])) / r, [(2, 1, (1 / r, 2, back), target / r)]
            iout = max(iout, 0.0)
            if p.get("eff"):
                want = max(v[n[1]] - v[gnd], 0) * iout / (p["eff"] * max(vin - v[gnd], 0.5)) + p.get("iq", 0)
            else:
                want = iout + p.get("iq", 0)
            e.mem["iout"] = iout
            return st + [(0, 2, 0.0, self._lag(e, "iin", min(want, p["i_max"] * 3)))]
        if k == "NMOS":
            vgs = v[n[0]] - v[n[2]]
            x = min(max((vgs - p["th"]) / max(p["full"] - p["th"], .05), 0), 1)
            g = 10 ** (math.log10(1e-9) * (1 - x) + math.log10(1 / p["ron"]) * x) if vgs > p["th"] else 1e-9
            prev = e.mem.get("g", g)
            g = math.exp((math.log(prev) + math.log(g)) / 2)
            e.mem["g"] = g
            return [(1, 2, g, 0.0)]
        if k == "NPN":  # Ebers-Moll: a base-emitter and a base-collector junction, and the current they steer
            vt, ib0, ic0 = p["nvt"], p["isat"], p["isat"] * p["beta"]
            vbe, vbc = self._junction(e, v, 0, 2, vt, .6), self._junction(e, v, 0, 1, vt)
            ef, er = math.exp(min(max(vbe / vt, -60), 400)), math.exp(min(max(vbc / vt, -60), 400))
            gbe, gbc, gf, gr = ib0 * ef / vt + 1e-10, ic0 / BETA_R * er / vt + 1e-10, ic0 * ef / vt, ic0 * er / vt
            return [(0, 2, gbe, ib0 * (ef - 1) - gbe * vbe), (0, 1, gbc, ic0 / BETA_R * (er - 1) - gbc * vbc),
                    (1, 2, (gf, 0, 2), ic0 * (ef - er) - gf * vbe + gr * vbc), (1, 2, (-gr, 0, 1), 0.0)]
        if k == "OPAMP":
            ip, im, out, vp, vm = n
            if v[vp] - v[vm] < 1.8:
                return []
            g = 1 / 50
            rail = v[vp] - v[vm] - p.get("head", .02) if e.state == "hi" else p.get("foot", .02)
            drive = 1e5 * (v[ip] - v[im]) if e.state == "lin" else rail
            top_up = (3, 4, 0.0, self._lag(e, "sourced", max(g * (min(drive, v[vp] - v[vm]) - v[out] + v[vm]), 0.0)))
            if e.state == "lin":
                return [(2, 4, g, 0.0), (4, 2, (g * 1e5, 0, 1), 0.0), top_up]
            return [(2, 4, g, -g * rail), top_up]
        if k == "GM":
            a, b, vp, out, gnd = n
            if e.state == "off":
                return []
            if e.state == "sat":
                return [(2, 3, 1 / 1000, -.7 / 1000)]
            return [(2, 3, (p["gm"], 0, 1), 0.0)]
        if k == "IO":
            vcc, gnd, pin = n
            m = p["mode"]
            if v[vcc] - v[gnd] < 2.5:
                return []
            if m == "pullup":
                return [(0, 2, 1 / 35000, 0.0)]
            if m.startswith("pwm:"):
                duty = min(max(float(m[4:]), 0), 1)
                on = duty * (v[vcc] - v[gnd])
                return [(2, 1, 1 / 25, -on / 25), (0, 1, 0.0, self._lag(e, "sourced", max((on - v[pin] + v[gnd]) / 25, 0.0)))]
            return [(0, 2, 1 / 25, 0.0)] if m == "high" else [(2, 1, 1 / 25, 0.0)]
        if k == "I":
            return [(1, 0, 0.0, p["amps"] * self.ramp), (0, 1, 1e-7, 0.0)]
        if k == "CTRL":
            if p["how"][0] == "V":
                gain, into = p["gain"], []
            else:
                gain, into = p["gain"] / SENSE, [(0, 1, 1 / SENSE, 0.0)]
            if p["how"].endswith("CS"):
                return [*into, (3, 2, (gain, 0, 1), 0.0), (2, 3, 1e-9, 0.0)]
            return [*into, (2, 3, 100.0, 0.0), (3, 2, (100 * gain, 0, 1), 0.0)]
        if k == "XFMR":
            return [(0, 1, 1 / p["rp"], 0.0), *((a, a + 1, 1 / p["rs"], 0.0) for a in range(2, len(n), 2))]
        if k == "TLINE":
            return [(0, 2, 100.0, 0.0), (1, 3, 100.0, 0.0)]
        if k == "RELAY":
            on = e.state == "on"
            return [(0, 1, 1 / p["ohm"], 0.0), (2, 3, 100.0 if on else 1e-9, 0.0), (2, 4, 1e-9 if on else 100.0, 0.0)]
        if k == "JFET":
            return self._curve(v, n, 1, 2, lambda x: jfet(x[0], x[1], p["idss"], p["vp"]))
        if k == "IGBT":
            def amps(x):
                on = min(max((x[0] - p["th"]) / max(p["full"] - p["th"], .05), 0), 1)
                return max(x[1] - p["drop"], 0) / p["ron"] * 10 ** (-7 * (1 - on)) * (on > 0) + x[1] * 1e-9
            return self._curve(v, n, 1, 2, amps)
        if k == "SCR":
            if e.state == "off":
                return [(0, 1, 1e-8, 0.0)]
            sign = 1 if dv >= 0 or not p.get("both") else -1
            return [(0, 1, 1 / SCR_OHM, -sign * SCR_DROP / SCR_OHM)]
        if k == "OPTO":
            vd, vt, vce = self._junction(e, v, 0, 1, p["nvt"], .6), p["nvt"], v[n[2]] - v[n[3]]
            ex = math.exp(min(max(vd / vt, -60), 400))
            i, g, sat = p["isat"] * (ex - 1), p["isat"] / vt * ex + 1e-10, math.tanh(max(vce, 0) / .1)
            gc = p["ctr"] * max(i, 0) * (1 - sat ** 2) / .1 + 1e-9
            return [(0, 1, g, i - g * vd), (2, 3, (p["ctr"] * g * sat, 0, 1), 0.0), (2, 3, gc, p["ctr"] * (max(i, 0) - g * vd) * sat - gc * vce)]
        if k == "COMP":
            return [(2, 4, 1 / 50 if e.state == "low" else 1e-9, 0.0)]
        if k == "TIMER":
            if e.state == "hi":
                return [(0, 7, 1 / 10, -.12), (6, 1, 1e-9, 0.0)]
            return [(7, 1, 1 / 10, 0.0), (6, 1, 1 / 10, 0.0)] if v[n[0]] - v[n[1]] > 2 else []
        if k == "LOGIC":
            first = len(n) - len(e.state)
            return [(0, first + i, 1 / 50, 0.0) if b == "1" else (first + i, 1, 1 / 50, 0.0) for i, b in enumerate(e.state)] if v[n[0]] - v[n[1]] > 1.5 else []
        raise ValueError(k)

    def _next_state(self, e: Element, v):
        n, p, k = e.nodes, e.p, e.kind
        dv = v[n[0]] - v[n[1]] if len(n) > 1 else 0.0
        if k in ("LOAD", "MOTOR"):
            if k == "MOTOR":
                dv = abs(dv)
            v_min = p.get("v_min") or 0
            if k == "MOTOR" and p.get("stall"):
                return "off", 1.0
            if e.state == "on" and dv < v_min - 1e-6:
                return "off", (v_min - dv) / max(v_min, .1)
            if e.state == "off" and dv >= v_min and dv > .1:
                return "on", 0.01
        elif k == "FUSE" and e.state == "on" and abs(dv) / p["ohm"] > p["amps"] * 1.35:
            return "off", 50 + abs(dv)
        elif k == "REG":
            vin = v[n[0]] - v[n[2]]
            vout = v[n[1]] - v[n[2]]
            iout = e.mem.get("iout", 0)
            if vin < (.3 if len(n) > 3 else max(1.5, p["drop"])) and not (len(n) > 3 and e.state in ("on", "limit")):
                return "off", .5
            if len(n) > 3:
                low, room = p["volts"] - (v[n[3]] - v[n[2]]), vin - p["drop"] - vout
                over = iout > p["i_max"] * 1.5 + 1e-6
                want = {"off": "on" if low > 1e-7 else "off", "on": "off" if low < -1e-7 else "dropout" if room < -1e-6 else "limit" if over else "on",
                        "dropout": "off" if room < -1e-3 else "limit" if over else "on" if low < -1e-6 else "dropout", "limit": "dropout" if room < -1e-3 else "on" if low < 0 else "limit"}[e.state]
                return want, .3
            if e.state == "off":
                return ("on" if vout < p["volts"] else "off"), .2
            if e.state in ("on", "dropout") and (p["volts"] if e.state == "on" else vin - p["drop"]) - vout < -1e-3:
                return "off", .3
            if e.state in ("on", "dropout") and iout > p["i_max"] * 1.5 + 1e-6:
                return "limit", 5
            if e.state == "limit" and vout > min(p["volts"], vin - p["drop"]) + 1e-3:
                return "on", .1
            if e.state == "on" and vin - p["drop"] < p["volts"] - 1e-6:
                return "dropout", .4
            if e.state == "dropout" and vin - p["drop"] > p["volts"] + 1e-6:
                return "on", .1
        elif k == "OPAMP":
            ip, im, out, vp, vm = n
            o, want = v[out] - v[vm], 1e5 * (v[ip] - v[im])
            top, foot = v[vp] - v[vm] - p.get("head", .02), p.get("foot", .02)
            if e.state == "lin" and top > 0 and (o > top or o < foot):
                return ("hi" if o > top else "lo"), .1
            if e.state == "lin" and top > 0 and self._runs_away(e):
                return "lo", .1
            if (e.state == "hi" and want < top) or (e.state == "lo" and want > foot):
                return ({"hi": "lo", "lo": "hi"}[e.state] if e.prev == "lin" else "lin"), .05
        elif k == "GM":
            a, b, vp, out, gnd = n
            head = v[vp] - v[out]
            if v[vp] - v[gnd] < 2.7 or v[a] < v[b]:
                return "off", .1
            if e.state == "on" and head < .7:
                return "sat", .1
            if e.state == "off":
                return "on", .05
            if e.state == "sat" and p["gm"] * (v[a] - v[b]) < (head - .7) / 1000 - 1e-9:
                return "on", .05
        elif k == "RELAY":
            pull = abs(dv) / p["volts"]
            if pull > .75 or pull < .1:
                return ("on" if pull > .75 else "off"), .3
        elif k == "SCR":
            size = abs(dv) if p.get("both") else dv
            gate = v[n[2]] - v[n[1]]
            fired = (abs(gate) if p.get("both") else gate) >= p["gate"] or size >= p.get("v_break", 1e9)
            if e.state == "off" and fired and size > SCR_DROP + .1:
                return "on", .2
            if e.state == "on" and (size - SCR_DROP) / SCR_OHM < p["hold"]:
                return "off", .2
        elif k == "COMP":
            diff = v[n[0]] - v[n[1]]
            if abs(diff) > 1e-6:
                return ("high" if diff > 0 or v[n[3]] - v[n[4]] < 1.5 else "low"), .1
        elif k == "TIMER":
            vcc, gnd, trig, thr, ctrl, rst = (v[i] for i in n[:6])
            if vcc - gnd > 2:
                if rst - gnd < .7:
                    return "low", .2
                if trig - gnd < (ctrl - gnd) / 2:
                    return "hi", .2
                if thr > ctrl:
                    return "low", .2
        elif k == "LOGIC":
            chip = logic.chip(p["chip"])
            half = (v[n[0]] - v[n[1]]) / 2
            if half > .75:
                bits = {name: bool(v[n[2 + i]] - v[n[1]] > half) for i, name in enumerate(chip.ins)}
                out = chip.steady(bits, e.mem.setdefault("held", {}))
                return "".join("01"[out[o]] for o in chip.outs), .1
        return e.state, 0.0

    def _runs_away(self, e: Element) -> bool:
        """With positive feedback the balance point is unstable: pushing the output up makes it fall further away."""
        push = np.zeros(self.n)
        push[e.nodes[2]] += 1
        push[e.nodes[4]] -= 1
        dv = np.linalg.solve(self.G, push)
        return dv[e.nodes[2]] - dv[e.nodes[4]] < 0

    def _report(self, res: Result, v):
        for pt, i in self.points.items():
            res.volts[pt] = float(v[i])
        into = defaultdict(float)
        for e in self.els:
            amps = [0.0] * len(e.nodes)
            for a, b, g, ieq in self._stamps(e, v):
                c, d = (g[1], g[2]) if isinstance(g, tuple) else (a, b)
                i = (g[0] if isinstance(g, tuple) else g) * (v[e.nodes[c]] - v[e.nodes[d]]) + ieq
                amps[a] += i
                amps[b] -= i
            e.i = [float(x) for x in amps]
            for pin, i in zip(e.pins, amps):
                into[pin] += float(i)
            if e.kind == "FUSE" and e.state == "off":
                res.blown.add(e.ref)
        res.pin_amps = dict(into)
        for ref in self.ckt.symbols:
            res.power[ref] = sum(res.volts[p] * i for p, i in into.items() if p.startswith(ref + "."))
        self._wire_currents(res, into)

    def _wire_currents(self, res, into):
        c = self.ckt.c
        for e in self.els:
            if e.ref.startswith("wire:"):
                res.wire_amps[e.ref[5:]] = e.i[0]
        groups = defaultdict(list)
        for pt, i in self.points.items():
            groups[i].append(pt)
        edges = defaultdict(list)
        for wid, w in c["wires"].items():
            if wid not in self.wire_ohm:
                edges[self.points[w["from"]]].append((w["from"], w["to"], wid))
        first = {}
        for lid, lab in c["labels"].items():
            root = first.setdefault(lab["net"], lid)
            if root != lid:
                edges[self.points[lid]].append((root, lid, None))
        extra = defaultdict(float)
        for wid in self.wire_ohm:
            w = c["wires"][wid]
            extra[w["from"]] += res.wire_amps[wid]
            extra[w["to"]] -= res.wire_amps[wid]
        for g, pts in groups.items():
            if not edges[g]:
                continue
            idx = {p: i for i, p in enumerate(pts)}
            Lm = np.zeros((len(pts), len(pts)))
            inj = np.array([-into.get(p, 0.0) - extra.get(p, 0.0) for p in pts])
            for a, b, _ in edges[g]:
                i, j = idx[a], idx[b]
                Lm[i, i] += 1; Lm[j, j] += 1; Lm[i, j] -= 1; Lm[j, i] -= 1
            x = np.linalg.lstsq(Lm, inj, rcond=None)[0]
            for a, b, wid in edges[g]:
                if wid:
                    res.wire_amps[wid] = float(x[idx[a]] - x[idx[b]])


def solve(ckt: Circuit) -> Result:
    return Solver(ckt).solve()
