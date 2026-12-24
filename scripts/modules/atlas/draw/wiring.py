"""The circuit as you would wire it on a bench: pictures of the real parts and coloured wires between their terminals."""
from __future__ import annotations

import math
from collections import defaultdict

from ..elec.circuit import Circuit, _cells, rotate, route, simplify
from ..elec.library import fmt, props_of, value_text
from .display import Drawing, Flow, Tag, along, fade, length, mix, rgb, soften
from .marks import RED, hot_path, spark, states

G = 2.54
BG, INK, SOFT = rgb("#ffffff"), rgb("#20242b"), rgb("#6b7280")
SCREW, METAL, BLACK, GOLD, WHITE = rgb("#c9ccd2"), rgb("#aeb4bd"), rgb("#1b1d21"), rgb("#d9a92f"), rgb("#ffffff")
WIRES = {"red": "#d92b2b", "black": "#24262b", "yellow": "#e3b505", "blue": "#2c6fd6", "green": "#1e9e4a", "orange": "#ea7a17", "white": "#c9ced6", "purple": "#8246c4", "brown": "#7d4c23", "grey": "#8b919b"}
SIGNAL = ("yellow", "blue", "green", "orange", "purple", "brown")


def module_of(dev):
    if dev.module:
        return dev.module
    n = len(dev.pins)
    half = (n + 1) // 2
    h = max(half, 2) * 5 + 4
    return {"kind": "pcb", "size": (34, h), "color": "#2b3a55", "chips": [(9, 4, 16, h - 8, dev.title if len(dev.title) < 13 else (dev.footprint or ''))],
            "pins": {p.name: (0 if i < half else 34, h - 5 - 5 * (i % half)) for i, p in enumerate(dev.pins)}}


class Bench:
    """Where each part sits and which wire goes from which terminal to which."""

    def __init__(self, ckt: Circuit):
        self.ckt = ckt
        self.mod = {r: module_of(dev) for r, dev in ckt.devices.items() if dev}
        self.at = self._layout()
        self.links = self._links()

    def pos(self, ep):
        ref, _, name = ep.partition(".")
        x, y = self.mod[ref]["pins"][name]
        return self._turn(ref, x, y)

    def _turn(self, ref, x, y):
        (w, h), rot = self.mod[ref]["size"], self.at[ref][2]
        rx, ry = rotate(x - w / 2, y - h / 2, rot)
        return self.at[ref][0] + rx, self.at[ref][1] + ry

    def out(self, ep):
        """Direction a wire leaves a terminal: away from the nearest edge."""
        ref, _, name = ep.partition(".")
        (w, h), (x, y) = self.mod[ref]["size"], self.mod[ref]["pins"][name]
        side = min(((x, (-1, 0)), (w - x, (1, 0)), (y, (0, -1)), (h - y, (0, 1))), key=lambda t: t[0])[1]
        return tuple(int(v) for v in rotate(*side, self.at[ref][2]))

    def box(self, ref):
        w, h = self.mod[ref]["size"]
        if self.at[ref][2] % 180:
            w, h = h, w
        x, y, _ = self.at[ref]
        return x - w / 2, y - h / 2, x + w / 2, y + h / 2

    def _layout(self):
        fixed = self.ckt.data["wiring"]["modules"]
        at = {r: (*fixed[r]["at"], fixed[r].get("rot", 0)) for r in self.mod if r in fixed}
        free = [r for r in self.mod if r not in at]
        pos = {r: [self.ckt.symbols[r]["at"][0] * 5.0, self.ckt.symbols[r]["at"][1] * 5.0] for r in free}
        size = {r: self.mod[r]["size"] for r in self.mod}
        for _ in range(200):
            moved = False
            for i, a in enumerate(free):
                for b in [*free[i + 1:], *[r for r in at]]:
                    pb = pos[b] if b in pos else at[b]
                    dx, dy = pos[a][0] - pb[0], pos[a][1] - pb[1]
                    ox = (size[a][0] + size[b][0]) / 2 + 22 - abs(dx)
                    oy = (size[a][1] + size[b][1]) / 2 + 16 - abs(dy)
                    if ox > 0 and oy > 0:
                        moved = True
                        k = 0 if ox < oy else 1
                        push = (ox if k == 0 else oy) / (2 if b in pos else 1) + .5
                        s = 1 if (dx if k == 0 else dy) >= 0 else -1
                        pos[a][k] += s * push
                        if b in pos:
                            pos[b][k] -= s * push
            if not moved:
                break
        at.update({r: (round(p[0], 1), round(p[1], 1), 0) for r, p in pos.items()})
        return at

    def _links(self):
        """One real wire per connection: wires drawn pin to pin are kept, the rest join up by shortest distance."""
        c = self.ckt.c
        out = []
        for net, members in self.ckt.nets.items():
            pins = [m for m in members if "." in m and m.partition(".")[2] in self.mod[m.partition(".")[0]]["pins"]]
            if len(pins) < 2:
                continue
            parent = {p: p for p in pins}

            def find(a):
                while parent[a] != a:
                    a = parent[a]
                return a

            for wid in self.ckt.wires_on(net):
                w = c["wires"][wid]
                a, b = w["from"], w["to"]
                if a in parent and b in parent and find(a) != find(b):
                    parent[find(b)] = find(a)
                    out.append({"a": a, "b": b, "net": net, "wires": [wid], **{k: w[k] for k in ("awg", "color") if k in w}})
            pairs = sorted(((math.dist(self.pos(a), self.pos(b)) + (30 if a.partition(".")[0] == b.partition(".")[0] else 0), a, b)
                            for i, a in enumerate(pins) for b in pins[i + 1:]))
            for _, a, b in pairs:
                if find(a) != find(b):
                    parent[find(b)] = find(a)
                    path = self.ckt.path(a, b)
                    w = c["wires"][path[0]] if path else {}
                    out.append({"a": a, "b": b, "net": net, "wires": path, **{k: w[k] for k in ("awg", "color") if k in w}})
        return out

    def currents(self, dc) -> list[float]:
        """Current a to b in each wire. Every net is a tree here, so it is what the far side of the wire takes in."""
        adj = defaultdict(list)
        for i, l in enumerate(self.links):
            adj[l["a"]].append((l["b"], i))
            adj[l["b"]].append((l["a"], i))
        out = []
        for i, l in enumerate(self.links):
            seen, todo = {l["b"]}, [l["b"]]
            while todo:
                for n, k in adj[todo.pop()]:
                    if k != i and n not in seen:
                        seen.add(n)
                        todo.append(n)
            out.append(sum(dc.pin_amps.get(p, 0.0) for p in seen))
        return out

    def paths(self):
        fixed = self.ckt.data["wiring"].get("routes", {})
        blocked, pins, used, out = set(), {}, {}, [None] * len(self.links)
        for r in self.mod:
            x0, y0, x1, y1 = self.box(r)
            for i in range(math.floor(x0 / G), math.ceil(x1 / G) + 1):
                for j in range(math.floor(y0 / G), math.ceil(y1 / G) + 1):
                    blocked.add((i, j))
        patience = min(20000, 1_200_000 // max(len(self.links), 1))      # so a big design still opens in seconds
        order = sorted(range(len(self.links)), key=lambda i: math.dist(self.pos(self.links[i]["a"]), self.pos(self.links[i]["b"])))
        for i in order:
            l = self.links[i]
            pa, pb = self.pos(l["a"]), self.pos(l["b"])
            key = "~".join(sorted((l["a"], l["b"])))
            if key in fixed:
                out[i] = [pa, *map(tuple, fixed[key]), pb]
                continue
            ends = []
            for p, d in ((pa, self.out(l["a"])), (pb, self.out(l["b"]))):
                q = [round(p[0] / G), round(p[1] / G)]
                for _ in range(40):
                    if tuple(q) not in blocked:
                        break
                    q = [q[0] + d[0], q[1] + d[1]]
                ends.append((tuple(q), d))
            (qa, da), (qb, db) = ends
            pts = route(qa, da, qb, db, blocked, pins, used, i, patience) or [qa, (qb[0], qa[1]), qb]
            for p, q in zip(pts, pts[1:]):
                for cell, hor in _cells(p, q):
                    used[(cell, hor)] = i
            mm = [(x * G, y * G) for x, y in pts]
            mm[0] = (pa[0], mm[0][1]) if da[0] == 0 else (mm[0][0], pa[1])
            mm[-1] = (pb[0], mm[-1][1]) if db[0] == 0 else (mm[-1][0], pb[1])
            if len(mm) > 2:
                mm[1] = (mm[0][0], mm[1][1]) if da[0] == 0 else (mm[1][0], mm[0][1])
                mm[-2] = (mm[-1][0], mm[-2][1]) if db[0] == 0 else (mm[-2][0], mm[-1][1])
            else:
                mid = (mm[0][0], mm[1][1]) if da[0] == 0 else (mm[1][0], mm[0][1])
                mm = [mm[0], mid, mm[1]]
            out[i] = simplify([pa, *mm, pb])
        return out


def net_colors(ckt) -> dict[str, str]:
    out, k = {}, 0
    for net, members in ckt.nets.items():
        types = [ckt.pin(m).type for m in members if "." in m and ckt.pin(m)]
        if len(types) < 2:
            continue
        if "ground" in types or net.upper() in ("GND", "0V"):
            out[net] = "black"
        elif "power_out" in types or "power_in" in types:
            out[net] = "red" if "red" not in out.values() else "orange" if "orange" not in out.values() else "brown"
        else:
            out[net] = SIGNAL[k % len(SIGNAL)]
            k += 1
    return out


def draw(ckt: Circuit, report=None, dc=None, selected=(), title="", flow=True, volts=False) -> Drawing:
    d = Drawing(bg=BG, grid=rgb("#eef0f3"), unit=G)
    b = Bench(ckt)
    paths, colors = b.paths(), net_colors(ckt)
    amps = b.currents(dc) if dc else [0.0] * len(b.links)
    findings = report.findings if report else []
    shorts = [f for f in findings if f.rule == "E01" and f.severity == "error" and not f.waived]
    bad_nets = {n for f in shorts for n in f.where.get("nets", ())}
    boxes = {r: b.box(r) for r in b.mod}
    for ref in b.mod:
        _module(d, b, ref, f"symbol:{ref}" in selected)
        x0, y0, x1, y1 = boxes[ref]
        d.hit(f"symbol:{ref}", "box", [(x0, y0), (x1, y1)], 1)
    order = sorted(range(len(paths)), key=lambda i: b.links[i]["net"] in bad_nets)
    for i in order:
        l = b.links[i]
        pts = soften(paths[i], G * 1.1)
        w = 1.25 if l.get("awg", 22) >= 20 else 1.9
        c = l.get("color") or colors.get(l["net"], "grey")
        col = rgb(WIRES.get(c, c if str(c).startswith("#") else "#8b919b"))
        tag = f"wire:{l['wires'][0]}" if l["wires"] else f"net:{l['net']}"
        if tag in selected:
            d.line(pts, fade(rgb("#2f7cf6"), .35), w * 3.2)
        d.line(pts, WHITE, w * 1.9)
        d.line(pts, mix(col, (0, 0, 0), .35), w * 1.25)
        d.line(pts, col, w * .9)
        d.hit(tag, "line", pts, 2)
        for p in (pts[0], pts[-1]):
            d.circle(*p, w * .8, mix(col, (0, 0, 0), .35))
        if l["net"] in bad_nets and abs(amps[i]) >= .5 * max((abs(a) for a, q in zip(amps, b.links) if q["net"] in bad_nets), default=1):
            hot_path(d, pts, w * .5, amps[i] or 1e-3)
        elif flow and abs(amps[i]) > 1e-7:
            d.flows.append(Flow(pts, amps[i], tag))
        if volts and dc and abs(amps[i]) > 1e-7:
            d.tags.append(Tag(along(pts, length(pts) / 2), fmt(abs(amps[i]), "A"), 1.6, INK, mix(col, (0, 0, 0), .2)))
    for ref in b.mod:
        _caption(d, b, ref)
        for name in b.mod[ref]["pins"]:
            d.hit(f"pin:{ref}.{name}", "point", [b.pos(f"{ref}.{name}")], 4)
    if report:
        states(d, report.device_state, boxes, 2.1, 3.1)
        for f in shorts:
            for p in f.where.get("pins", ())[:1]:
                if p.partition(".")[0] in b.mod:
                    spark(d, *b.pos(p), 3.2)
    if title and boxes:
        x0, y1 = min(v[0] for v in boxes.values()), max(v[3] for v in boxes.values())
        d.text(x0, y1 + 14, title, 4.2, INK, "l", "b", bold=True)
    return d


class _Pen:
    """Draws in a part's own millimetres; the part may be turned on the bench."""

    def __init__(self, d, b, ref):
        self.d, self.b, self.ref, self.rot = d, b, ref, b.at[ref][2]

    def p(self, x, y):
        return self.b._turn(self.ref, x, y)

    def rect(self, x, y, w, h, fill, edge=None, lw=.25, r=0.0):
        from .display import rounded
        pts = rounded(x, y, w, h, r) if r else [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        self.d.poly([self.p(*q) for q in pts], fill, edge, lw)

    def circle(self, x, y, r, fill, edge=None, w=.2):
        self.d.circle(*self.p(x, y), r, fill, edge, w)

    def line(self, pts, c, w=.3):
        self.d.line([self.p(*q) for q in pts], c, w)

    def text(self, x, y, t, size, c, ax="c", ay="c", rot=0, bold=False):
        a = (rot + self.rot) % 180
        self.d.text(*self.p(x, y), t, size, c, ax if self.rot in (0, 90) else {"l": "r", "r": "l"}.get(ax, ax), ay, a, bold)


def _module(d, b, ref, selected):
    dev, sym, m = b.ckt.devices[ref], b.ckt.symbols[ref], b.mod[ref]
    w, h = m["size"]
    p = _Pen(d, b, ref)
    if selected:
        p.rect(-2, -2, w + 4, h + 4, fade(rgb("#2f7cf6"), .16), rgb("#2f7cf6"), .4, r=1.5)
    props = props_of(dev, sym)
    PICTURES.get(m["kind"], _pcb)(p, m, w, h, dev, props)


def _caption(d, b, ref):
    dev, sym = b.ckt.devices[ref], b.ckt.symbols[ref]
    x0, y0, x1, _ = b.box(ref)
    name = props_of(dev, sym).get("part") or dev.title
    val = value_text(dev, sym) if dev.value_prop else ""
    t = f"{ref}  {name if not val or val == name else f'{dev.title}, {val}'}"
    w = len(t) * 1.12 + 1.6
    d.rect((x0 + x1 - w) / 2, y0 - 4.2, w, 3.2, fade(BG, .9), None, round=.8)
    d.text((x0 + x1) / 2, y0 - 2.6, t, 1.9, SOFT, "c", "c")


def _terminal(p, x, y, w, h, ways, vertical):
    p.rect(x, y, w, h, rgb("#1f7a4d"), rgb("#11492d"), .3, r=.5)
    for i in range(ways):
        cx, cy = (x + w * .55, y + h * (i + .5) / ways) if vertical else (x + w * (i + .5) / ways, y + h * .55)
        p.circle(cx, cy, 1.5, SCREW, rgb("#6d737d"), .2)
        p.line([(cx - 1, cy - 1), (cx + 1, cy + 1)], rgb("#565c66"), .35)


def _pins(p, m, skip=(), size=1.35, color=WHITE):
    w, h = m["size"]
    for n, (x, y) in m["pins"].items():
        if n in skip:
            continue
        p.circle(x, y, .95, GOLD, rgb("#8a6a14"), .2)
        left, right = x < 2, x > w - 2
        if left or right:
            p.text(x + (2 if left else -2), y, n, size, color, "l" if left else "r", bold=True)
        else:
            beside = [b - y for a, b in m["pins"].values() if abs(a - x) < .5 and 0 < abs(b - y) < 4]
            up = beside[0] > 0 if beside else y > h / 2
            off_board = not up and y + 1.6 + len(n) * size * .65 > h
            p.text(x, max(y + 1.6, h + .6) if off_board else y + (-1.6 if up else 1.6), n, size, INK if off_board else color, "r" if up else "l", rot=90, bold=True)


def _pcb(p, m, w, h, dev, props):
    base = rgb(m.get("color", "#1d3f73"))
    p.rect(0, 0, w, h, base, mix(base, (0, 0, 0), .4), .35, r=1.2)
    for x, y in ((2, 2), (w - 2, h - 2)):
        if w > 20 and h > 12 and not m.get("terminals") and m.get("holes", True):
            p.circle(x, y, 1.1, BG, GOLD, .3)
    skip = set()
    for x, y, tw, th in m.get("terminals", ()):
        _terminal(p, x, y, tw, th, 2, True)
        skip |= {n for n, (px, py) in m["pins"].items() if x - .1 <= px <= x + tw and y <= py <= y + th}
    for x, y, cw, ch, label in m.get("chips", ()):
        for i in range(int(ch // 1.27)):
            p.line([(x - .7, y + .9 + 1.27 * i), (x + cw + .7, y + .9 + 1.27 * i)], METAL, .45)
        p.rect(x, y, cw, ch, BLACK, rgb("#000000"), .2, r=.3)
        p.text(x + cw / 2, y + ch / 2, label, min(1.5, cw / max(len(label), 1) * 1.3), rgb("#d8dbe0"), rot=90 if ch > cw * 1.6 else 0)
    title = str(props.get("part", dev.title))
    crowded = any(y > h - 4 and w * .25 < x < w * .75 for x, y in m["pins"].values())
    p.text(w / 2, 3 if crowded else h - 1.9, title, min(1.5, w / max(len(title), 6) * 1.1), WHITE, bold=True)
    _pins(p, m, skip)
    for n in skip:
        x, y = m["pins"][n]
        p.text(9.2, y, n, 1.25, WHITE, "l", bold=True)


def _uno(p, m, w, h, dev, props):
    from ..mech.hardware import UNO_HOLES, UNO_OUTLINE
    base = rgb(m["color"])
    p.d.poly([p.p(*q) for q in UNO_OUTLINE], base, mix(base, (0, 0, 0), .45), .4)
    for q in UNO_HOLES:
        p.circle(*q, 1.6, BG, WHITE, .35)
    p.rect(-6.2, 32, 16.2, 12, rgb("#c3c7cd"), rgb("#7f858f"), .3, r=.6)
    p.line([(-4, 34), (7, 34)], rgb("#8f959f"), .3)
    p.line([(-4, 42), (7, 42)], rgb("#8f959f"), .3)
    p.rect(-1.8, 3.3, 14, 9, BLACK, rgb("#000000"), .3, r=.6)
    p.rect(-1.8, 4.6, 3, 6.4, rgb("#2d3036"))
    for y in (2.5, 50.8):
        xs = sorted(x for x, q in m["pins"].values() if q == y)
        start = xs[0]
        for a, c in zip(xs, [*xs[1:], 1e9]):
            if c - a > 3:
                p.rect(start - 1.27, y - 1.27, a - start + 2.54, 2.54, BLACK, rgb("#000000"), .15)
                start = c
    p.rect(33.5, 11.7, 32.5, 7.2, rgb("#17191d"), rgb("#000000"), .25, r=.4)
    p.text(49, 15.3, "ATMEGA328P-PU", 1.7, rgb("#c5cad2"))
    for i in range(13):
        for y in (11.0, 19.6):
            p.line([(35.2 + 2.4 * i, y - .5), (35.2 + 2.4 * i, y + .5)], METAL, .7)
    p.circle(8.1, 48.7, 1.7, rgb("#d8412f"), rgb("#7f1f15"), .25)
    for y in (17.5, 24.5):
        p.circle(16.6, y, 3.1, METAL, rgb("#6d737d"), .3)
    p.text(46, 34, "ARDUINO", 4.2, WHITE, bold=True)
    p.text(46, 28.5, "UNO", 4.2, WHITE, bold=True)
    for (x, y), c, t in (((25, 40), rgb("#f2c230"), "L"), ((62, 28), rgb("#46d160"), "ON")):
        p.rect(x, y, 2, 1.2, c)
        p.text(x + 3, y + .6, t, 1.2, WHITE, "l")
    for n, (x, y) in m["pins"].items():
        up = y > 25
        p.rect(x - .5, y - .5, 1, 1, rgb("#4a4f58"))
        short = n.rstrip("23") if n.startswith("GND") else n.replace("D", "") if n[0] == "D" else n
        p.text(x, y + (-2.0 if up else 2.0), short, 1.2, WHITE, "r" if up else "l", rot=90, bold=True)


def _pv(p, m, w, h, dev, props):
    p.rect(0, 0, w, h, rgb("#d3d7dc"), rgb("#7f858f"), .5, r=.8)
    cols, rows = 4, 6
    cw, ch = (w - 5) / cols, (h - 5) / rows
    for i in range(cols):
        for j in range(rows):
            x, y = 2.5 + i * cw, 2.5 + j * ch
            p.rect(x + .35, y + .35, cw - .7, ch - .7, rgb("#17315e"), rgb("#0c1c39"), .2, r=1.0)
            for k in (1, 2):
                p.line([(x + cw * k / 3, y + .5), (x + cw * k / 3, y + ch - .5)], rgb("#8ea3c4"), .22)
    for n, (x, y) in m["pins"].items():
        p.rect(x - 4, y - 2, 4, 4, BLACK, None, r=.5)
        p.text(x - 2, y, n if n == "+" else "–", 2.6, WHITE, bold=True)


def _load(p, m, w, h, dev, props):
    p.rect(w / 2 - 1, 0, 2, h, METAL)
    p.rect(0, 5, w, h - 10, rgb("#ece6d2"), rgb("#7e775f"), .4, r=1.2)
    p.text(w / 2, h / 2, "LOAD", 3.4, INK, rot=90, bold=True)
    p.text(w / 2 + 5.4, h / 2, fmt(props["ohms"], "Ω"), 2.0, SOFT, rot=90)


def _battery(p, m, w, h, dev, props):
    p.rect(0, 0, w, h, rgb("#2b2f36"), rgb("#101216"), .4, r=2)
    p.rect(w * .68, 0, w * .32, h, rgb("#c98b2b"), rgb("#101216"), .3, r=2)
    p.text(w * .34, h / 2, fmt(props["volts"], "V"), 5.0, WHITE, bold=True)
    for n, (x, y) in m["pins"].items():
        p.rect(x - 3, y - 1.6, 3.2, 3.2, METAL, rgb("#6d737d"), .2, r=.5)
        p.text(x - 5, y, "+" if n == "+" else "–", 3, WHITE, bold=True)


def _supply(p, m, w, h, dev, props):
    p.rect(0, 0, w, h, rgb("#e7e9ed"), rgb("#8b919b"), .4, r=1.5)
    p.rect(4, h - 15, 26, 11, rgb("#10231a"), rgb("#0a130e"), .3, r=.8)
    p.text(17, h - 9.5, f"{props['volts']:.1f} V", 5.2, rgb("#58f08c"), bold=True)
    p.text(17, 8, "DC SUPPLY", 2.2, SOFT, bold=True)
    for n, (x, y) in m["pins"].items():
        p.circle(x - 5, y, 3, rgb("#d92b2b") if n == "+" else BLACK, rgb("#40444c"), .3)
        p.line([(x - 5, y), (x, y)], METAL, 1.2)
        p.text(x - 11, y, "+" if n == "+" else "–", 3.2, INK, bold=True)


def _leads(p, m, c=METAL):
    w, h = m["size"]
    for x, y in m["pins"].values():
        tx, ty = (max(w * .2, min(w * .8, x)), y) if x in (0, w) else (x, h * .4)
        p.line([(x, y), (tx, ty)], c, .6)


BANDS = ["#111111", "#7a4a1f", "#cc2f2f", "#ee8a1c", "#efd12d", "#2f9e44", "#2c6fd6", "#8246c4", "#8b919b", "#f4f4f4"]


def _resistor(p, m, w, h, dev, props):
    _leads(p, m)
    p.rect(3, .3, w - 6, h - .6, rgb("#e4d3a8"), rgb("#8b7a4c"), .25, r=1.8)
    v = max(float(props["ohms"]), .01)
    e = math.floor(math.log10(v)) - 1
    digits = round(v / 10 ** e)
    if digits >= 100:
        digits, e = 10, e + 1
    for i, c in enumerate((BANDS[digits // 10], BANDS[digits % 10], BANDS[max(0, min(9, e))] if e >= 0 else "#d9a92f", "#d9a92f")):
        p.rect((4.6, 6.6, 8.6, 11.2)[i] * w / 16, .3, .9, h - .6, rgb(c))


def _cap(p, m, w, h, dev, props):
    _leads(p, m)
    if m["kind"] == "electrolytic":
        p.circle(w / 2, h / 2 + .6, w * .45, rgb("#1f2a44"), rgb("#0c1324"), .3)
        p.circle(w / 2, h / 2 + .6, w * .3, METAL)
        p.text(1.2, 1.2, "+", 2.2, INK, bold=True)
    else:
        p.circle(w / 2, h * .6, w * .4, rgb("#d9922e"), rgb("#8d5a14"), .3)


def _led(p, m, w, h, dev, props):
    c = rgb({"red": "#f04438", "green": "#37c871", "blue": "#3b82f6", "yellow": "#f5c518", "white": "#f4f6fa"}.get(str(props["color"]), "#37c871"))
    _leads(p, m)
    p.circle(w / 2, h * .65, w * .48, c, mix(c, (0, 0, 0), .4), .3)
    p.circle(w / 2 - 1, h * .72, w * .14, fade(WHITE, .7))
    p.text(m["pins"]["A"][0] - 1.4, .4, "+", 1.8, INK, bold=True)


def _diode(p, m, w, h, dev, props):
    _leads(p, m)
    p.rect(3, .6, w - 6, h - 1.2, BLACK, None, r=.6)
    p.rect(w - 5, .6, 1.1, h - 1.2, METAL)


def _fuse(p, m, w, h, dev, props):
    p.line([(0, h / 2), (w, h / 2)], METAL, .6)
    p.rect(2, .4, w - 4, h - .8, fade(rgb("#dfe9ee"), 1), rgb("#8b919b"), .25, r=1)
    p.line([(4, h / 2), (w - 4, h / 2)], rgb("#8b919b"), .35)
    for x in (2, w - 6):
        p.rect(x, .4, 4, h - .8, METAL, rgb("#6d737d"), .2, r=.6)


def _round(label, body):
    def pic(p, m, w, h, dev, props):
        _leads(p, m)
        r = min(w, h) / 2
        p.circle(w / 2, h / 2, r, rgb(body), rgb("#4b515b"), .4)
        p.circle(w / 2, h / 2, r * .35, METAL, rgb("#4b515b"), .3)
        if label:
            p.text(w / 2, h / 2 + r * .62, label, 2.2, INK, bold=True)
    return pic


def _servo(p, m, w, h, dev, props):
    p.rect(4, 0, w - 4, h, rgb("#2b62c4"), rgb("#173a78"), .4, r=1)
    p.circle(w - 9, h / 2, 6, rgb("#3d78dd"), rgb("#173a78"), .3)
    p.rect(w - 10.4, h / 2 - 1.4, 11, 2.8, WHITE, rgb("#8b919b"), .25, r=1.3)
    for n, (x, y) in m["pins"].items():
        p.line([(x, y), (4, y)], rgb({"GND": "#7d4c23", "VCC": "#d92b2b", "SIG": "#ea7a17"}[n]), 1.1)
        p.text(5, y, n, 1.4, WHITE, "l", bold=True)


def _header(p, m, w, h, dev, props):
    n = m.get("ways", 1)
    if m["kind"] == "terminal":
        _terminal(p, 0, 0, w, h, n, False)
    else:
        p.rect(0, 0, w, h, BLACK, rgb("#000000"), .15)
    for name, (x, y) in m["pins"].items():
        if m["kind"] != "terminal":
            p.rect(x - .4, y - .4, .8, .8, GOLD)
        p.text(x, h + 1.3, name, 1.5, SOFT)


def _switch(p, m, w, h, dev, props):
    _leads(p, m)
    p.rect(2, 0, w - 4, h, rgb("#2b2f36"), rgb("#101216"), .3, r=.8)
    on = bool(props["closed"])
    p.rect(3.4, 2.2, w - 6.8, h - 4.4, rgb("#11131a"), None, r=.6)
    p.rect(w / 2 if on else 3.4, 2.2, w / 2 - 3.4, h - 4.4, rgb("#37c871") if on else METAL, None, r=.6)


def _oled(p, m, w, h, dev, props):
    _pcb(p, {**m, "chips": (), "pins": {}}, w, h, dev, {"part": ""})
    p.rect(1.5, 4, w - 3, 15, rgb("#05070b"), rgb("#2a3140"), .3, r=.5)
    p.text(w / 2, 11.5, "0.96 OLED", 2.4, rgb("#7fd4ff"), bold=True)
    _pins(p, m)


def _to220(p, m, w, h, dev, props):
    p.rect(0, 8, w, 8, METAL, rgb("#6d737d"), .3)
    p.circle(w / 2, 13, 1.7, BG, rgb("#6d737d"), .2)
    p.rect(0, 3, w, 8, BLACK, None)
    for x, y in m["pins"].values():
        p.line([(x, y), (x, 3)], METAL, 1)


def _generic(p, m, w, h, dev, props):
    p.rect(0, 0, w, h, rgb("#39424f"), rgb("#1d232c"), .4, r=1.5)
    p.text(w / 2 + 3, h - 4, str(props.get("part", dev.title)), 2.2, WHITE, bold=True)
    _pins(p, m)


PICTURES = {"uno": _uno, "pv": _pv, "load": _load, "battery": _battery, "supply": _supply, "resistor": _resistor, "ceramic": _cap, "electrolytic": _cap, "led": _led,
            "diode": _diode, "fuse": _fuse, "motor": _round("M", "#c9ccd2"), "pot": _round("", "#3f66b0"), "servo": _servo, "terminal": _header, "header": _header,
            "switch": _switch, "oled": _oled, "to220": _to220, "generic": _generic}
