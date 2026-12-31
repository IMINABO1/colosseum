"""Power on the board: the voltage lost in the copper on the way to each part and back, the current through each via, and how steady a supply stays when a part suddenly takes more.

The copper is the board's own: tracks as lines, filled areas as a grid, vias as thin tubes. For fast changes each piece also has the inductance of its loop with the ground plane below,
and each capacitor its own resistance and inductance. Those come from the design where it gives them, and otherwise are the usual ones for its size, which the finding then says.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np

from ..doc import CommandError, Design, command, get, real
from ..rules import found, rule
from .copper_current import OHM_MM, _at, entries, touching
from .library import fmt, in_words, props_of
from .signals import ER, LIGHT, impedance

WARM = 1.12             # copper at 50 °C against 20 °C
PLATING = .02           # mm of copper in a via, the least that IPC-6012 class 2 allows on average
MU0 = 4e-10 * math.pi   # H per mm
EPS0 = 8.8541878128e-15  # F per mm
CELLS = 150_000         # of one filled area at most
FAR = 5.0               # mm, the farthest that a via's way back is taken to be
REACTS, UPTO = 50.0, 20.0       # kHz from which the source no longer helps; MHz above which only the chip's own capacitors do
SIZES = {"0201": .3e-9, "0402": .4e-9, "0603": .6e-9, "0805": .8e-9, "1206": 1.0e-9, "1210": 1.0e-9}      # H inside a ceramic capacitor
LEADED = 5e-9
CERAMIC_OHM, CAN_OHM = .015, .5


# ---- what the design asks for

@command
def set_supply(d: Design, net: str, drop: float | None = None, source: str | None = None, loads: dict | None = None, ground: str | None = None, volts: float | None = None,
               ripple: float | None = None, step: float | None = None, at: str | None = None, reacts: float | None = None, upto: float | None = None, caps: dict | None = None):
    """Say what a supply net needs, so that the board is checked for it. net: its name, or any pin on it. source: the pin that feeds it, such as "U2.OUT".
    drop: the percent of its voltage that may be lost in the copper there and back. loads: the most each pin takes, in A: {"U1.VDD": 0.5}; left out, the currents of the solved circuit count.
    ripple and step: the percent it may move when the pin `at` suddenly takes `step` A more; both from the chip's datasheet. reacts: kHz up to which the source keeps it steady (50 if not given); upto: MHz to check to (20).
    caps: what the datasheet says about capacitors, {"C1": {"esr": 0.01, "esl": 5e-10, "farads": 6e-6}}; farads there is what is left at this voltage. ground: GND if not given. volts: if the circuit doesn't tell."""
    from .circuit import Circuit
    ckt, table = Circuit(d.data), d.data["pcb"].setdefault("supplies", {})

    def on(x):
        n = ckt.net_of.get(x, x)
        if n not in ckt.nets:
            raise CommandError(f"there is no net {x!r}")
        return n

    def pin(x, net):
        if ckt.net_of.get(x) != net or x.partition(".")[0] not in ckt.symbols:
            raise CommandError(f"{x} isn't a pin on {net}")
        return x

    name = on(net)
    new = dict(table.get(name, {}))
    if ground is not None:
        new["ground"] = on(ground)
    if new.get("ground", "GND") not in ckt.nets:
        raise CommandError("there is no net GND; say which net is the ground")
    if new.get("ground", "GND") == name:
        raise CommandError("a supply can't be its own ground")
    if source is not None:
        new["source"] = pin(source, name)
    if at is not None:
        new["at"] = pin(at, name)
    if loads is not None:
        new["loads"] = {pin(p, name): real(a, f"the current of {p}", least=0) for p, a in loads.items()}
    for key, v, least in (("drop", drop, .01), ("volts", volts, .1), ("ripple", ripple, .01), ("step", step, 1e-6), ("reacts", reacts, .001), ("upto", upto, .01)):
        if v is not None:
            new[key] = real(v, key, least=least)
    if caps is not None:
        for ref, own in caps.items():
            if ref not in ckt.symbols or ckt.symbols[ref]["type"] not in ("C", "CP") and "farads" not in own:
                raise CommandError(f"{ref} isn't a capacitor Colosseum knows the value of; give its farads too")
            if odd := set(own) - {"esr", "esl", "farads"}:
                raise CommandError(f"a capacitor has esr, esl and farads, not {in_words(sorted(odd))}")
        new["caps"] = {**new.get("caps", {}), **{r: {k: real(v, f"{k} of {r}", least=0) for k, v in own.items()} for r, own in caps.items()}}
    if "drop" not in new and "ripple" not in new:
        raise CommandError("say what the supply needs: drop, or ripple with step and at")
    if "ripple" in new and not {"step", "at"} <= set(new):
        raise CommandError("ripple also needs step, how many A more, and at, the pin that takes them")
    if new.get("loads") and "source" not in new:
        raise CommandError("loads also need the source, the pin that feeds them")
    if new.get("reacts", REACTS) / 1000 >= new.get("upto", UPTO):
        raise CommandError("upto has to be above reacts")
    table[name] = new


@command
def delete_supply(d: Design, net: str):
    """Forget what a supply net needs."""
    get(d.data["pcb"].get("supplies", {}), net, "supply")
    del d.data["pcb"]["supplies"][net]


# ---- one net as a network

class Copper:
    """All the copper of one net as resistors, with their inductance if a ground net is given."""

    def __init__(self, board, net: str, ground: str | None = None):
        self.b, self.net, self.ground = board, net, ground
        self.er = board.pcb.get("laminate", {}).get("er", ER)
        s = _stack(board)
        self.copper, self.gaps = s["copper"], s["gaps"]
        self.count, self.nodes, self.joins, self.links, self.pads, self.farads, self.vias = 0, {}, [], [], {}, defaultdict(float), []
        self.items = [i for i in board.items if i.net == net]
        self._tracks()
        self._holes()
        self._pours()
        self._merge()

    def _new(self, key) -> int:
        if key not in self.nodes:
            self.nodes[key] = self.count
            self.count += 1
        return self.nodes[key]

    def _key(self, j, layer):
        it = self.items[j]
        return ("pad", it.id) if it.kind == "pad" else ("via", j, layer)

    def _link(self, a, b, ohm, henry=0.0, what=None):
        self.links.append((np.atleast_1d(a), np.atleast_1d(b), np.broadcast_to(ohm, np.shape(np.atleast_1d(a))), np.broadcast_to(henry, np.shape(np.atleast_1d(a))), what))

    def _tracks(self):
        for it in self.items:
            if it.kind == "pad":
                self.pads[it.id] = self._new(("pad", it.id))
        stops, joins = touching(self.items, self._key)
        self.stops = stops
        self.joins += [(self._new(a), self._new(b)) for a, b in joins]
        for i, at in stops.items():
            it, at = self.items[i], sorted(at, key=lambda x: x[0])
            k, size, w = self.b.layers.index(it.layers[0]), math.dist(*it.pts), 2 * it.r
            for (t0, n0), (t1, n1) in zip(at, at[1:]):
                mm = (t1 - t0) * size
                if mm < 1e-6:
                    self.joins.append((self._new(n0), self._new(n1)))
                else:
                    self._link(self._new(n0), self._new(n1), OHM_MM * WARM * mm / (w * self.copper[k]), mm * self._loop(it.layers[0], w, _at(it, (t0 + t1) / 2)) if self.ground else 0.0, it.id)

    def _holes(self):
        for j, it in enumerate(self.items):
            if it.kind != "via":
                continue
            area = math.pi * PLATING * (it.drill + PLATING)
            back = min((math.dist(it.center, o.center) for o in self.b.items if o.net == self.ground and o.drill), default=FAR) if self.ground else FAR
            tube = MU0 / math.pi * math.log(max(min(back, FAR), it.drill * 1.5) / (it.drill / 2))       # H per mm, there and back
            for k, (z, z2) in enumerate(zip(self.b.layers, self.b.layers[1:])):
                mm = self.gaps[k] + (self.copper[k] + self.copper[k + 1]) / 2
                self._link(self._new(("via", j, z)), self._new(("via", j, z2)), OHM_MM * WARM * mm / area, mm * tube if self.ground else 0.0, ("via", it.id))

    def _under(self, layer: str, p=None) -> float | None:
        """mm of insulation to the nearest ground plane, at a place or anywhere."""
        k, best = self.b.layers.index(layer), None
        for z, (net, mask, _) in self.b.pours.items():
            if net != self.ground or z == layer:
                continue
            if p is not None:
                (x0, y0, _, _), g = self.b.bounds, self.b.rules["grid"]
                i, j = round((p[0] - x0) / g), round((p[1] - y0) / g)
                if not (0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and mask[i, j]):
                    continue
            m = self.b.layers.index(z)
            lo, hi = sorted((k, m))
            far = sum(self.gaps[lo:hi]) + sum(self.copper[lo + 1:hi])
            best = far if best is None else min(best, far)
        return best

    def _loop(self, layer, w, p) -> float:
        """H per mm of a track with its way back. Beside a plane it follows from its ohms and its speed; without one, from the board's thickness five times over."""
        h = self._under(layer, p)
        z, ps = impedance(round(w, 3), .035, round(h if h else 5 * sum(self.gaps), 3), None, self.er)
        return z * ps * 1e-12

    def _pours(self):
        g, (x0, y0, _, _) = self.b.rules["grid"], self.b.bounds
        for layer, (net, _, lab) in self.b.pours.items():
            if net != self.net:
                continue
            k, many = self.b.layers.index(layer), 1
            while (lab[::many, ::many] > 0).sum() > CELLS:
                many += 1
            cells, step = lab[::many, ::many], g * many
            n, at = int((cells > 0).sum()), np.full(cells.shape, -1)
            at[cells > 0] = np.arange(n)
            pairs = []
            for one, two, same in ((at[:-1], at[1:], cells[:-1] == cells[1:]), (at[:, :-1], at[:, 1:], cells[:, :-1] == cells[:, 1:])):
                ok = (one >= 0) & (two >= 0) & same
                pairs.append((one[ok], two[ok]))
            a, z = (np.concatenate(x) for x in zip(*pairs))
            touch = []
            for i, it in enumerate(self.items):
                if layer in it.layers:
                    ends = [(self._new((i, t)), type(it)(it.id, net, it.layers, [_at(it, t)], it.r, "track")) for t in (0.0, 1.0)] if it.kind == "track" else [(self._new(self._key(i, layer)), it)]
                    touch += [(node, hit) for node, shape in ends if len(hit := self._cells(shape, lab, cells, at, many, (x0, y0)))]
            ohm = OHM_MM * WARM / self.copper[k]
            if not self.ground:
                a, z, first = a + self.count, z + self.count, self.count
                self.count += n
                self._link(a, z, ohm, 0.0, ("pour", layer))
                self.joins += [(node, int(c) + first) for node, hit in touch for c in hit]
            elif touch:
                h = self._under(layer)
                self._reduced(n, a, z, touch, cells[cells > 0], ohm, MU0 * (h or 5 * sum(self.gaps)), EPS0 * self.er * step ** 2 / h if h else 0.0, layer)

    def _cells(self, shape, lab, cells, at, many, corner) -> np.ndarray:
        """The grid cells of a filled area that a pad, a via or the end of a track lies on."""
        s, near = self.b.near(shape, .05)
        pieces = set(np.unique(lab[s][near])) - {0}
        if not pieces:
            return np.array([], int)
        ii, jj = np.nonzero(near)
        ii, jj = ii + s[0].start, jj + s[1].start
        on = (ii % many == 0) & (jj % many == 0)
        hit = at[ii[on] // many, jj[on] // many]
        hit = hit[hit >= 0]
        if not len(hit):        # smaller than a cell: the nearest one of the same piece
            ci, cj = np.nonzero(np.isin(cells, list(pieces)))
            if len(ci):
                step = self.b.rules["grid"] * many
                m = np.argmin(np.hypot(corner[0] + ci * step - shape.center[0], corner[1] + cj * step - shape.center[1]))
                hit = at[ci[m]:ci[m] + 1, cj[m]]
        return hit

    def _reduced(self, n, a, z, touch, piece, ohm, henry, farads, layer):
        """A filled area as links between the places where something touches it. Each square of it has the same ohms and henry, so one solution on the fine grid holds for every frequency.
        Its capacitance is shared out between those places, which is right as long as the board is much smaller than a wave: to some 100 MHz."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import splu
        port, nodes = np.full(n, -1), []
        for node, hit in touch:
            taken = sorted(set(port[hit]) - {-1})
            if taken:
                self.joins += [(node, nodes[t]) for t in taken]
                port[hit[port[hit] == -1]] = taken[0]
            else:
                port[hit] = len(nodes)
                nodes.append(node)
        m = len(nodes)
        live = np.isin(piece, np.unique(piece[port >= 0]))
        inner = live & (port == -1)
        at = np.where(port >= 0, port, -1)
        at[inner] = m + np.arange(int(inner.sum()))
        ok = live[a]
        a, z, size = at[a[ok]], at[z[ok]], m + int(inner.sum())
        one = np.ones(len(a))
        lap = coo_matrix((np.concatenate([one, one, -one, -one]), (np.concatenate([a, z, a, z]), np.concatenate([a, z, z, a]))), (size, size)).tocsc()
        whole = lap[:m, :m].toarray()
        if size > m:
            across = lap[m:, :m].toarray()
            whole -= lap[:m, m:] @ splu(lap[m:, m:]).solve(across)
        i, j = np.nonzero(np.triu(-whole, 1) > 1e-9)
        nodes = np.array(nodes)
        if len(i):
            self._link(nodes[i], nodes[j], ohm / -whole[i, j], henry / -whole[i, j], ("pour", layer))
        for q in np.unique(piece[port >= 0]):
            mine = np.unique(port[(piece == q) & (port >= 0)])
            for t in mine:
                self.farads[int(nodes[t])] += farads * int((piece == q).sum()) / len(mine)

    def _merge(self):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        n = max(self.count, 1)
        a, b = np.array(self.joins or [(0, 0)]).T
        _, same = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
        self.size = int(same.max()) + 1
        self.pads = {p: int(same[k]) for p, k in self.pads.items()}
        self.what = [w for *_, w in self.links for _ in range(1)]
        cat = lambda k: np.concatenate([x[k] for x in self.links]) if self.links else np.array([])
        self.a, self.z = same[cat(0).astype(int)], same[cat(1).astype(int)]
        self.ohm, self.henry = cat(2).astype(float), cat(3).astype(float)
        self.starts = np.cumsum([0, *(len(x[0]) for x in self.links)])
        cap = np.zeros(self.size)
        for k, f in self.farads.items():
            cap[same[k]] += f
        self.cap = cap
        ok = self.a != self.z
        _, self.island = connected_components(coo_matrix((np.ones(ok.sum()), (self.a[ok], self.z[ok])), (self.size, self.size)), directed=False)

    def _matrix(self, y, more=None):
        from scipy.sparse import coo_matrix
        a, z, d = self.a, self.z, np.arange(self.size)
        extra = np.zeros(self.size, y.dtype) if more is None else more
        return coo_matrix((np.concatenate([y, y, -y, -y, extra]), (np.concatenate([a, z, a, z, d]), np.concatenate([a, z, z, a, d]))), (self.size, self.size)).tocsc()

    def volts(self, into: dict[str, float], zero: str) -> np.ndarray | None:
        """The voltage everywhere against one pad, for the amps that enter at each pad. What is left over leaves at that pad. None if a pad with current isn't joined to it."""
        from scipy.sparse.linalg import spsolve
        root = self.pads[zero]
        push = np.zeros(self.size)
        for p, amps in into.items():
            if p in self.pads and p != zero and abs(amps) > 1e-12:
                if self.island[self.pads[p]] != self.island[root]:
                    return None
                push[self.pads[p]] += amps
        out = np.zeros(self.size)
        free = (self.island == self.island[root])
        free[root] = False
        if free.any():
            m = self._matrix(1 / self.ohm)
            out[free] = np.atleast_1d(spsolve(m[free][:, free], push[free]))
        return out

    def through_vias(self, v: np.ndarray) -> dict[str, float]:
        out = defaultdict(float)
        for k, w in enumerate(self.what):
            if isinstance(w, tuple) and w[0] == "via":
                i = self.starts[k]
                out[w[1]] = max(out[w[1]], abs(v[self.a[i]] - v[self.z[i]]) / self.ohm[i])
        return dict(out)

    def ohms_at(self, pad: str, parts: list[tuple[str, float, float, float]], hz: np.ndarray) -> np.ndarray:
        """|Z| between a pad and ground. parts: capacitors to ground, as pad, farads, ohms and henry."""
        from scipy.sparse.linalg import spsolve
        root, out = self.pads[pad], []
        keep = self.island == self.island[root]
        index = np.cumsum(keep) - 1
        push = np.zeros(int(keep.sum()), complex)
        push[index[root]] = 1
        for f in hz:
            w = 2j * math.pi * f
            more = w * self.cap + 1e-9
            for p, c, r, l in parts:
                if p in self.pads:
                    more[self.pads[p]] += 1 / (r + w * l + 1 / (w * c))
            out.append(abs(np.atleast_1d(spsolve(self._matrix(1 / (self.ohm + w * self.henry), more)[keep][:, keep], push))[index[root]]))
        return np.array(out)


def _stack(board):
    from .board import stackup
    return stackup(board.pcb)


# ---- what each supply gets

def _pins(ckt, board, ref, net):
    return [p for p in ckt.pins_on(net) if p.partition(".")[0] == ref and p.partition(".")[0] in board.parts]


def volts_of(g: dict, net: str, ckt, dc) -> float | None:
    if "volts" in g:
        return g["volts"]
    a, b = next(iter(ckt.pins_on(net)), None), next(iter(ckt.pins_on(g.get("ground", "GND"))), None)
    v = dc.across(a, b) if a and b and dc.converged else None
    return abs(v) if v else None


def lost(board, dc, net: str, g: dict) -> dict:
    """What is lost on the way from the source to each load and back: {"loss": {pin: V}, "vias": {id: A}}, or {"why": ...} if it can't be told."""
    ckt, ground = board.ckt, g.get("ground", "GND")
    cases = {n: c for n, c in entries(ckt, dc, board).items() if n in (net, ground)} if not g.get("loads") else {}
    if not g.get("loads") and not dc.converged:
        return {"why": "the circuit has no steady answer, and no loads were given"}
    if g.get("loads"):
        feed = g["source"]
        there, back = {p: -a for p, a in g["loads"].items()}, defaultdict(float)
        for p, a in g["loads"].items():
            mine = _pins(ckt, board, p.partition(".")[0], ground)
            if not mine:
                return {"why": f"{p.partition('.')[0]} has no pin on {ground}"}
            for q in mine:
                back[q] += a / len(mine)
        cases = {net: [there], ground: [dict(back)]}
    else:
        if not cases.get(net) or not cases.get(ground):
            return {"why": f"{net if not cases.get(net) else ground} has no part on the board"}
        feed = g.get("source") or max(cases[net][0], key=cases[net][0].get)
    home = _pins(ckt, board, feed.partition(".")[0], ground) or ([min(cases[ground][0], key=cases[ground][0].get)] if not g.get("loads") else [])
    if feed.partition(".")[0] not in board.parts or not home:
        return {"why": f"{feed.partition('.')[0]} isn't on the board" if feed.partition(".")[0] not in board.parts else f"{feed.partition('.')[0]} has no pin on {ground}"}
    vias, falls = defaultdict(float), {}
    for n, zero in ((net, feed), (ground, home[0])):
        cu, fall = Copper(board, n), defaultdict(float)
        for case in cases[n]:
            v = cu.volts(case, zero)
            if v is None:
                return {"why": f"{n} isn't all joined on the board"}
            for p in case:
                fall[p] = max(fall[p], -v[cu.pads[p]] if n == net else v[cu.pads[p]])
            for i, a in cu.through_vias(v).items():
                vias[i] = max(vias[i], a)
        falls[n] = fall
    takes = {p for case in cases[net] for p, a in case.items() if a < -1e-9 and p != feed}
    return {"loss": {p: falls[net][p] + max((falls[ground][q] for q in _pins(ckt, board, p.partition(".")[0], ground)), default=0.0) for p in sorted(takes)}, "vias": dict(vias), "source": feed}


def capacitors(board, net: str, g: dict) -> tuple[list[tuple[str, float, float, float]], list[str]]:
    """The capacitors between a supply and ground that are on the board, and those whose resistance and inductance are only the usual ones."""
    ckt, out, guessed = board.ckt, [], []
    for ref in board.parts:
        own = g.get("caps", {}).get(ref, {})
        if ckt.symbols[ref]["type"] not in ("C", "CP") and not own:
            continue
        pins = [f"{ref}.{p.name}" for p in ckt.devices[ref].pins]
        here, there = [p for p in pins if ckt.net_of.get(p) == net], [p for p in pins if ckt.net_of.get(p) == g.get("ground", "GND")]
        if not here or not there:
            continue
        farads = own.get("farads") or props_of(ckt.devices[ref], ckt.symbols[ref])["farads"]
        size = next((v for k, v in SIZES.items() if re.search(rf"(?<!\d){k}(?!\d)", board.footprint_name(ref) or "")), LEADED)
        if not {"esr", "esl"} <= set(own):
            guessed.append(ref)
        out.append((here[0], farads, own.get("esr", CAN_OHM if farads > 47e-6 else CERAMIC_OHM), own.get("esl", size)))
    return out, guessed


def steady(board, dc, net: str, g: dict) -> dict:
    """The most ohms a part may see, and what it sees: {"most", "hz", "ohms", "guessed"}, or {"why": ...}."""
    volts, ground = volts_of(g, net, board.ckt, dc), g.get("ground", "GND")
    if not volts:
        return {"why": f"the voltage of {net} isn't known; give it as volts"}
    if g["at"].partition(".")[0] not in board.parts:
        return {"why": f"{g['at'].partition('.')[0]} isn't on the board"}
    if not any(n == ground and m.any() for n, m, _ in board.pours.values()):
        return {"why": f"{ground} has no filled area, so there is no known way back for fast current"}
    caps, guessed = capacitors(board, net, g)
    hz = np.geomspace(g.get("reacts", REACTS) * 1e3, g.get("upto", UPTO) * 1e6, 49)
    cu, back = Copper(board, net, ground), {i.id for piece in board.groups.get(ground, []) if any(i.id.partition(".")[0] == g["at"].partition(".")[0] for i in piece) for i in piece}
    caps = [c for c in caps if cu.island[cu.pads[c[0]]] == cu.island[cu.pads[g["at"]]] and set(_pins(board.ckt, board, c[0].partition(".")[0], ground)) & back]
    if not caps:
        return {"why": f"no capacitor is joined to {g['at']} and to {ground} on the board", "bare": True}
    return {"most": volts * g["ripple"] / 100 / g["step"], "hz": hz, "ohms": cu.ohms_at(g["at"], caps, hz), "guessed": [r for r in guessed if any(c[0].startswith(r + ".") for c in caps)]}


def table(ctx) -> list[dict]:
    """Every supply that has needs, with what it loses on the way and how steady it is."""
    b, out = ctx.board, []
    for net, r in _losses(ctx).items():
        g = b.pcb["supplies"][net]
        volts = volts_of(g, net, b.ckt, ctx.dc) if net in b.ckt.nets else None
        one = {"net": net, "volts": volts and round(volts, 3)}
        if "why" in r:
            one["loss"] = f"not known: {r['why']}"
        else:
            one |= {"from": r["source"], "lost_mV": {p: round(v * 1000, 2) for p, v in sorted(r["loss"].items(), key=lambda x: -x[1])[:12]}, "most_mV": round(volts * g["drop"] * 10, 2) if volts and "drop" in g else None, "vias_A": {v: round(a, 3) for v, a in sorted(r["vias"].items(), key=lambda x: -x[1])[:6]}}
        if "ripple" in g and net in b.ckt.nets and b.ckt.net_of.get(g["at"]) == net:
            q = steady(b, ctx.dc, net, g)
            if "why" in q:
                one["steady"] = f"not known: {q['why']}"
            else:
                k = int(np.argmax(q["ohms"]))
                one |= {"seen_by": g["at"], "most_ohms": round(float(q["most"]), 4), "ohms": round(float(q["ohms"][k]), 4), "at_MHz": round(float(q["hz"][k]) / 1e6, 3), "capacitors_assumed": q["guessed"]}
        out.append(one)
    return out


def _losses(ctx) -> dict[str, dict]:
    """Worked out once for all the rules that need it."""
    if "supply_losses" not in ctx.__dict__:
        b = ctx.board
        ctx.__dict__["supply_losses"] = {n: lost(b, ctx.dc, n, g) if n in b.ckt.nets and g.get("ground", "GND") in b.ckt.nets else {"why": "the circuit has no such net any more"} for n, g in b.pcb.get("supplies", {}).items()}
    return ctx.__dict__["supply_losses"]


@rule("P14", "Supply loses too much in the copper", "board")
def voltage_lost(ctx):
    """Long or thin copper takes voltage from the parts, on the way there and on the way back through ground. set_supply says how much may be lost."""
    b = ctx.board
    if not b.exists or not b.pcb.get("supplies"):
        return
    for net, r in _losses(ctx).items():
        g = b.pcb["supplies"][net]
        if "drop" not in g:
            continue
        volts = volts_of(g, net, b.ckt, ctx.dc) if net in b.ckt.nets else None
        if "why" in r or not volts:
            yield found(f"What {net} loses in the copper can't be told: {r.get('why') or 'its voltage is not known'}.", "Place and route its parts, and give volts with set_supply if the circuit doesn't tell.", kind="unmeasured", title="Supply not measured", nets=[net])
            continue
        most = volts * g["drop"] / 100
        bad = {p: v for p, v in r["loss"].items() if v > most + 1e-6}
        if bad:
            worst = max(bad, key=bad.get)
            yield found(f"{worst} gets {fmt(bad[worst], 'V')} less than {r['source']} gives, there and back; {g['drop']:g} % of {volts:g} V is {fmt(most, 'V')}{f'. So do {len(bad) - 1} more pins' if len(bad) > 1 else ''}.", "Make the tracks of the supply and of ground wider or shorter, fill a layer with them, or put more vias where they change layers.",
                        measured=round(bad[worst], 5), limit=round(most, 5), unit="V", nets=[net], pins=sorted(bad, key=bad.get, reverse=True)[:12])


@rule("P15", "Via too small for its current", "board", rise_c=10.0)
def via_current(ctx):
    """The copper in a via is a thin tube. It heats up like a track of the same cross-section."""
    from .board import width_for
    b = ctx.board
    if not b.exists or not b.pcb.get("supplies"):
        return
    worst = defaultdict(float)
    for r in _losses(ctx).values():
        for v, a in r.get("vias", {}).items():
            worst[v] = max(worst[v], a)
    have = math.pi * (b.rules["via_drill"] + PLATING)
    bad = {v: a for v, a in worst.items() if width_for(a, ctx.limit("P15", "rise_c"), PLATING, True) > have + 1e-3}
    for net in dict.fromkeys(b.pcb["vias"][v]["net"] for v in bad):
        mine = sorted((v for v in bad if b.pcb["vias"][v]["net"] == net), key=bad.get, reverse=True)
        need = width_for(bad[mine[0]], ctx.limit("P15", "rise_c"), PLATING, True)
        yield found(f"Via {mine[0]} on {net} carries {fmt(bad[mine[0]], 'A')}, and its copper is worth a track {have:.2f} mm wide where {need:.2f} mm are needed.", f"Put {math.ceil(need / have) - 1} more beside it, or make the holes larger.", measured=round(have, 2), limit=round(need, 2), unit="mm", nets=[net], items=mine[:12])


@rule("P16", "Supply isn't steady enough", "board")
def not_steady(ctx):
    """When a chip suddenly takes more current, the capacitors near it have to give it until the source reacts. How well they can is their impedance as the chip sees it, through the copper between them."""
    b = ctx.board
    if not b.exists:
        return
    for net, g in b.pcb.get("supplies", {}).items():
        if "ripple" not in g:
            continue
        r = steady(b, ctx.dc, net, g) if net in b.ckt.nets and b.ckt.net_of.get(g["at"]) == net else {"why": f"{g['at']} isn't on {net} any more"}
        if "why" in r:
            yield found(f"How steady {net} stays at {g['at']} can't be told: {r['why']}.", "Put a capacitor between it and ground beside the pin." if r.get("bare") else "Place and route its parts, with ground on a filled layer.", title="Supply has no capacitor" if r.get("bare") else "Supply not measured", kind="bare" if r.get("bare") else "unmeasured", nets=[net], pins=[g["at"]])
            continue
        over = r["ohms"] > r["most"] * 1.0001
        if over.any():
            k = int(np.argmax(np.where(over, r["ohms"], 0)))
            low = r["hz"][k] < r["hz"][len(r["hz"]) // 2]
            fix = "Add more capacitance, such as 10 µF." if low else f"Put small capacitors closer to {g['at']}, with their vias right beside them, or more of them."
            yield found(f"{g['at']} sees up to {fmt(float(r['ohms'][k]), 'Ω')} at {fmt(float(r['hz'][k]), 'Hz')}; {fmt(g['step'], 'A')} more in {g['ripple']:g} % allows {fmt(r['most'], 'Ω')}. It is over from {fmt(float(r['hz'][over][0]), 'Hz')} to {fmt(float(r['hz'][over][-1]), 'Hz')}."
                        + (f" {in_words(r['guessed'][:6])}: usual values for the size, not from a datasheet." if r["guessed"] else ""), fix, measured=round(float(r["ohms"][k]), 4), limit=round(r["most"], 4), unit="Ω", nets=[net], pins=[g["at"]])
