"""What goes to the bench for a harness: the cut list, the connector table, the test sheet, and a drawing of it."""
from __future__ import annotations

import csv
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from .draw.display import Drawing, rgb
from .draw.sheet import PAPER, _short, _wrapped, to_pdf
from .draw.wiring import WIRES
from .elec.library import fmt
from .harness import Harness

W, H = PAPER["A4"]
EDGE, INK, GREY, PALE = 12.0, (0, 0, 0, 1), (.4, .4, .4, 1), rgb("#eef0f3")
PROBES = .2             # ohms a multimeter adds with its own leads, about
OPEN = 1e6              # from here on a meter shows nothing


def cut_list(h: Harness) -> list[dict]:
    """A row for each wire. A wire without a way has no length yet."""
    out = []
    for l in h.links:
        (sa, ta), (sb, tb) = h.strip(l.a), h.strip(l.b)
        r, cut = h.run(l), h.cut(l)
        note = [] if cut else ["no length yet: " + ("it hasn't been laid" if not any(isinstance(h.place(p), str) for p in (l.a, l.b)) else "an end has no place in the model")]
        if l.assumed:
            note.append("gauge assumed")
        if h.given(l):
            note.append("length given by hand")
        out.append({"wire": l.id, "colour": l.color, "awg": l.awg, "cut mm": cut, "from": l.a, "strip from mm": sa, "end from": ta, "to": l.b, "strip to mm": sb, "end to": tb, "net": l.net, "bundle": r.bundle if r and r.bundle else "", "note": "; ".join(note)})
    return out


def connectors(h: Harness) -> list[dict]:
    """A row for each pin that has a wire, by part and pin."""
    out = []
    for l in h.links:
        for p, q in ((l.a, l.b), (l.b, l.a)):
            ref, _, pin = p.partition(".")
            dev = h.ckt.devices[ref]
            out.append({"connector": ref, "what": dev.title if dev else "", "pin": pin, "net": l.net, "wire": l.id, "colour": l.color, "awg": l.awg, "goes to": q, "_at": [x.name for x in dev.pins].index(pin) if dev else 0})
    out.sort(key=lambda r: (r["connector"], r.pop("_at"), r["wire"]))
    return out


def _kinds(h: Harness) -> tuple[set, set]:
    """The nets that are ground, and the ones that bring power."""
    ground, supply = set(), set()
    for net, members in h.ckt.nets.items():
        if sum("." in m for m in members) < 2:
            continue
        types = {h.ckt.pin(m).type for m in members if "." in m and h.ckt.pin(m)}
        if "ground" in types or net.upper() in ("GND", "0V"):
            ground.add(net)
        elif types & {"power_in", "power_out"}:
            supply.add(net)
    return ground, supply


def between(h: Harness, a: str, b: str) -> float:
    """The ohms a meter would see between two nets with the sources out: resistors, windings, fuses and closed switches. Diodes and chips are left out."""
    of = h.ckt.net_of
    parts = []
    for e in h.dc.elements:
        ohm = {"R": e.p.get("ohm"), "FUSE": e.p.get("ohm"), "MOTOR": e.p.get("ohm"), "RELAY": e.p.get("ohm"), "SW": .01 if e.state == "on" else None, "XFMR": e.p.get("rp")}.get(e.kind)
        pins = e.pins[:2]
        if ohm and len(pins) == 2 and all(p in of for p in pins) and of[pins[0]] != of[pins[1]]:
            parts.append((of[pins[0]], of[pins[1]], max(ohm, 1e-3)))
    nets, todo = {a}, [a]
    for n in todo:
        for x, y, _ in parts:
            for p, q in ((x, y), (y, x)):
                if p == n and q not in nets:
                    nets.add(q)
                    todo.append(q)
    if b not in nets:
        return math.inf
    at = {n: i for i, n in enumerate(sorted(nets))}
    G = np.zeros((len(at), len(at)))
    for x, y, ohm in parts:
        if x in at:
            i, j = at[x], at[y]
            G[[i, j], [i, j]] += 1 / ohm
            G[[i, j], [j, i]] -= 1 / ohm
    keep = [i for i in range(len(at)) if i != at[b]]
    return float(np.linalg.inv(G[np.ix_(keep, keep)])[keep.index(at[a]), keep.index(at[a])])


def _ohms(v: float) -> str:
    return "open" if v >= OPEN else f"{v:.2f} ohm" if v < 10 else f"{v:.3g} ohm" if v < 1000 else f"{v / 1000:.3g} kohm"


def test_sheet(h: Harness) -> list[dict]:
    """What to measure, in an order that finds a mistake before there is power: {step, stage, red, black, expect, why}."""
    ground, supply = _kinds(h)
    rank = lambda net: 0 if net in ground else 1 if net in supply else 2
    rows = []

    def add(stage, red, black, expect, why=""):
        rows.append({"step": len(rows) + 1, "stage": stage, "red probe": red, "black probe": black, "expect": expect, "if not": why, "seen": ""})

    add("1 The meter", "the probes together", "", f"a beep, and about {PROBES:g} ohm", "Take what it shows off every reading below. Set the meter to continuity or its lowest ohms.")
    stage = "2 Each wire by itself, not joined to anything"
    for l in sorted(h.links, key=lambda l: (rank(l.net), l.net, l.id)):
        ohm = h.ohm(l)
        add(stage, f"{l.a} end of {l.id}" if "~" not in l.id else f"{l.a} end", f"{l.b} end", "a beep" + (f", {ohm:.3f} ohm and the probes" if ohm else ""), f"The {l.color} wire is broken, or an end isn't through its insulation.")
    stage = "3 Between the wires, not joined to any part"
    nets = {l.net: l for l in reversed(h.links)}
    groups = [{l.net for l in h.links if ref in (l.a.partition(".")[0], l.b.partition(".")[0])} for ref in {p.partition(".")[0] for l in h.links for p in (l.a, l.b)}]
    groups += [{l.net for l in h.members(n)} for n in h.kept["bundles"]]
    pairs = [p for p in combinations(sorted(nets, key=lambda n: (rank(n), n)), 2)]
    if len(nets) > 8:
        pairs = [(a, b) for a, b in pairs if {rank(a), rank(b)} == {0, 1} or any({a, b} <= g for g in groups)]
    first = lambda p: (0 if {rank(p[0]), rank(p[1])} == {0, 1} else 1, rank(p[0]) + rank(p[1]), p)
    for a, b in sorted(pairs, key=first):
        joined = between(h, a, b)
        already = f" If the parts are already joined it shows {_ohms(joined)}{', which can beep too' if joined < 50 else ''}: that is the circuit, not a fault." if joined < OPEN else ""
        add(stage, f"{nets[b].id} at {nets[b].a} ({b})", f"{nets[a].id} at {nets[a].a} ({a})", "no beep, open", f"{'The supply is shorted to ground' if first((a, b))[0] == 0 else 'Two wires touch'}: look for a stray strand or wires in each other's place.{already}")
    stage = "4 Everything joined, battery and supply out"
    sources = [r for r, dev in h.ckt.devices.items() if dev and dev.category == "Source"]
    touched = [n for n in sorted(h.ckt.nets) if n in supply and any(p.partition(".")[0] in sources for p in h.ckt.pins_on(n)) or n in supply and n in nets]
    for g in sorted(ground):
        for n in touched:
            joined = between(h, n, g)
            pin = lambda net: nets[net].a if net in nets else next(iter(h.ckt.pins_on(net)), net)
            add(stage, f"{pin(n)} ({n})", f"{pin(g)} ({g})", f"about {_ohms(joined)}" if joined < OPEN else "no steady beep; it may start low and rise while capacitors fill",
                "A short here burns something at power-on. Don't connect the source until it is found." + ("" if joined < OPEN else " Chips and diodes can show some kilohms or more."))
    stage = "5 The source, before it is joined"
    for r in sources:
        pins = [p for p in (f"{r}.{q.name}" for q in h.ckt.devices[r].pins) if p in h.dc.volts and any(p in (l.a, l.b) for l in h.links)]
        if len(pins) == 2:
            hi, lo = sorted(pins, key=lambda p: -h.dc.volts[p])
            add(stage, hi, lo, f"about {fmt(h.dc.volts[hi] - h.dc.volts[lo], 'V')}, and not negative", f"{r} is the wrong way round or empty. A bit more than this is usual without a load.")
    stage = "6 Power on, with a current limit"
    for r in sources:
        most = max((abs(h.dc.pin_amps.get(f"{r}.{q.name}", 0)) for q in h.ckt.devices[r].pins), default=0)
        if most > 1e-6 and any(r in (l.a.partition(".")[0], l.b.partition(".")[0]) for l in h.links):
            add(stage, f"in series with {r}", "", f"about {fmt(most, 'A')} in the calculated state; limit the supply to about {fmt(1.5 * most, 'A')}", "Switch off at once if it is much more, then go back to stage 3. A motor takes more while it starts.")
    g = next(iter(sorted(ground & set(nets)) or sorted(ground)), None)
    if g:
        for l in sorted(h.links, key=lambda l: (rank(l.net), l.id)):
            far = next((p for p in (l.b, l.a) if p.partition(".")[0] not in h.board.parts), l.b)
            low = nets[g].a if g in nets else g
            if l.net not in ground and abs(h.dc.volts.get(far, 0) - h.dc.volts.get(low, 0)) > .05:
                add(stage, far, low, f"about {fmt(h.dc.volts[far] - h.dc.volts[low], 'V')}", f"{l.id} loses too much, or isn't joined at one end.")
    return rows


# ---- the printed sheets

class _Pages:
    def __init__(self, title):
        self.title, self.pages = title, []
        self.new()

    def new(self):
        self.d = Drawing(extent=(0, 0, W, H))
        self.pages.append(self.d)
        self.d.text(EDGE, H - EDGE, _short(self.title, 3.6, 200), 3.6, INK, ay="t", bold=True)
        self.y = H - EDGE - 9

    def heading(self, text, under="", room=30.0):
        if self.y < EDGE + room:
            self.new()
        self.d.text(EDGE, self.y, text, 3.2, INK, ay="t", bold=True)
        self.y -= 6
        for row in _wrapped(under, W - 2 * EDGE, 2.2) if under else ():
            self.d.text(EDGE, self.y, row, 2.2, GREY, ay="t")
            self.y -= 3.6
        self.y -= 1.5

    def table(self, rows: list[dict], columns: list[tuple[str, str, float]], stage=None):
        """columns: (key, heading, share of the width). A row that gets a new value of stage starts with that as a heading."""
        full = W - 2 * EDGE
        size = 2.1
        k = full / sum(w for *_, w in columns)
        xs, x = [], EDGE
        for *_, w in columns:
            xs.append(x)
            x += w * k

        def head():
            self.d.rect(EDGE, self.y - 5, full, 5, PALE)
            for (_, name, w), x in zip(columns, xs):
                self.d.text(x + 1, self.y - 2.5, name, size, INK, bold=True)
            self.y -= 5
        head()
        last = None
        for r in rows:
            cells = [_wrapped(str("" if r[key] is None else f"{r[key]:g}" if isinstance(r[key], float) else r[key]), (w * k - 2) * .95, size) for key, _, w in columns]
            tall = max(map(len, cells)) * 3.3 + 1.8
            title = stage and r[stage] != last and r[stage]
            if self.y - tall - (7 if title else 0) < EDGE + 5:
                self.new()
                head()
            if title:
                self.y -= 1.5
                self.d.text(EDGE, self.y - 2.6, title, 2.6, INK, bold=True)
                self.y -= 5.5
                last = title
            for (key, _, w), x, cell in zip(columns, xs, cells):
                for i, row in enumerate(cell):
                    self.d.text(x + 1, self.y - 2.5 - i * 3.3, row, size, INK)
                if key == "seen":
                    self.d.rect(x + 1, self.y - 4.3, 3.4, 3.4, None, INK, .2)
            self.y -= tall
            self.d.line([(EDGE, self.y), (W - EDGE, self.y)], GREY, .08)
        self.y -= 6

    def bytes(self):
        for i, d in enumerate(self.pages, 1):
            d.text(W - EDGE, EDGE - 3, f"{i} / {len(self.pages)}", 2.1, GREY, "r")
        return to_pdf(self.pages, self.title)


def _diagram(p: _Pages, h: Harness):
    """Every wire as a line between the parts it joins, with its length. Not to scale."""
    ref = lambda ep: ep.partition(".")[0]
    many: dict = {}
    for l in h.links:
        for r in (ref(l.a), ref(l.b)):
            many[r] = many.get(r, 0) + 1
    rows = []
    for l in h.links:
        a, b = (l.a, l.b) if (ref(l.a) in h.board.parts, many[ref(l.a)]) <= (ref(l.b) in h.board.parts, many[ref(l.b)]) else (l.b, l.a)
        r = h.run(l)
        rows.append((r.bundle if r and r.bundle else "", ref(a), ref(b), a, b, l))
    rows.sort(key=lambda r: (r[1], r[2], r[0], r[3]))
    step, x0, x1 = 8.0, EDGE + 48, W - EDGE - 48
    while rows:
        fits = max(int((p.y - EDGE - 8) // step), 1)
        page, rows = rows[:fits], rows[fits:]
        top = p.y
        at = lambda i: top - step * (i + .5)
        for side, x, w in ((1, EDGE, 48), (2, x1, 48)):
            i = 0
            while i < len(page):
                j = i
                while j + 1 < len(page) and page[j + 1][side] == page[i][side]:
                    j += 1
                name, dev = page[i][side], h.ckt.devices[page[i][side]]
                p.d.rect(x, at(j) - step / 2 + .6, w, (j - i + 1) * step - 1.2, PALE, INK, .25)
                mid = (at(i) + at(j)) / 2
                p.d.text(x + (2 if side == 1 else w - 2), mid + 1.5, name, 2.8, INK, "l" if side == 1 else "r", bold=True)
                p.d.text(x + (2 if side == 1 else w - 2), mid - 2, _short(dev.title if dev else "", 1.8, 32), 1.8, GREY, "l" if side == 1 else "r")
                i = j + 1
        for i, (bundle, _, _, a, b, l) in enumerate(page):
            y, color = at(i), WIRES.get(l.color, l.color if str(l.color).startswith("#") else "#8b919b")
            p.d.line([(x0, y), (x1, y)], rgb("#8b919b") if l.color == "white" else rgb(color), .7)
            p.d.text(x0 - 1.5, y, a.partition(".")[2], 2.2, INK, "r")
            p.d.text(x1 + 1.5, y, b.partition(".")[2], 2.2, INK)
            cut = h.cut(l)
            p.d.text((x0 + x1) / 2, y + 1, f"{l.id if '~' not in l.id else 'no name'}   {f'{cut:g} mm' if cut else 'no length yet'}   {l.awg:g} AWG {l.color}", 2.3, INK, "c", "b")
        i = 0
        while i < len(page):
            j = i
            while page[i][0] and j + 1 < len(page) and page[j + 1][0] == page[i][0]:
                j += 1
            if j > i:
                for x in (x0 + 12, x1 - 12):
                    p.d.rect(x - 1.2, at(j) - 1.4, 2.4, at(i) - at(j) + 2.8, None, INK, .3, 1.1)
                p.d.text(x0 + 15, at(j) - 2.4, _short(f"tied: {page[i][0]}", 1.9, 70), 1.9, GREY)
            i = j + 1
        p.y = at(len(page) - 1) - step / 2 - 4
        if rows:
            p.new()


def files(design, folder) -> list[Path]:
    folder = Path(folder)
    if not design.data["wiring"].get("harness"):
        return []
    h = Harness(design)
    if not h.links:
        return []
    folder.mkdir(parents=True, exist_ok=True)
    cut, pins, test = cut_list(h), connectors(h), test_sheet(h)
    out = []
    for name, rows in (("harness-cut-list.csv", cut), ("harness-connectors.csv", pins), ("harness-test.csv", test)):
        with (folder / name).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        out.append(folder / name)
    p = _Pages(f"{design.data['name']}: wiring harness")
    total = sum(r["cut mm"] or 0 for r in cut)
    p.heading("The harness, not to scale", f"{len(cut)} wires, {total / 1000:.2f} m in all. Lengths are cut lengths: they include {h.set['slack_percent']:g}% and {h.set['slack_mm']:g} mm to spare and what goes into each end.")
    _diagram(p, h)
    p.new()
    p.heading("Cut list", "Strip lengths and ends are usual ones unless they were set for this design: check them against the terminals you have.")
    p.table(cut, [("wire", "Wire", 18), ("colour", "Colour", 14), ("awg", "AWG", 10), ("cut mm", "Cut, mm", 14), ("from", "From", 22), ("strip from mm", "Strip", 10), ("end from", "End", 30), ("to", "To", 22), ("strip to mm", "Strip", 10), ("end to", "End", 30),
                  ("bundle", "Bundle", 28), ("note", "Note", 34)])
    p.heading("Connectors")
    p.table(pins, [("connector", "Part", 16), ("what", "What it is", 50), ("pin", "Pin", 18), ("net", "Net", 34), ("wire", "Wire", 24), ("colour", "Colour", 18), ("awg", "AWG", 12), ("goes to", "Goes to", 28)])
    p.new()
    p.heading("Test sheet", "Go from top to bottom and stop at the first thing that is wrong. Ohms are calculated from the gauge and cut length at 20 °C; most meters can't tell less than 0.1 ohm apart.")
    p.table(test, [("step", "", 7), ("red probe", "Red probe", 48), ("black probe", "Black probe", 48), ("expect", "Should be", 50), ("if not", "If it isn't", 84), ("seen", "OK", 8)], "stage")
    (folder / "harness.pdf").write_bytes(p.bytes())
    return [*out, folder / "harness.pdf"]
