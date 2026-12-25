"""The circuit board: copper as shapes on nets, the ground pour, connectivity and an autorouter."""
from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..doc import CommandError, Design, check_id, command, fresh_id, get, numbers, quarter_turn, real
from .circuit import Circuit, rotate
from .copper_current import entries, total
from .footprints import Footprint, footprint

RULES = {"clearance": .2, "track": .3, "via": .8, "via_drill": .4, "edge": .4, "annular": .15, "min_track": .15, "grid": .254, "pour_clearance": .3}
# Toner transfer holds about this. The gap is no wider because the legs of a SOT-23-5 are .3 apart.
HOME = {"clearance": .3, "track": .5, "via": 1.6, "via_drill": .8, "annular": .3, "min_track": .3, "pour_clearance": .5}
LAYERS = ("top", "bottom")


@dataclass
class Copper:
    """A convex outline (or segment, or point) grown by a radius."""
    id: str
    net: str | None
    layers: tuple[str, ...]
    pts: list[tuple[float, float]]
    r: float
    kind: str
    drill: float = 0.0

    @cached_property
    def box(self):
        xs, ys = [p[0] for p in self.pts], [p[1] for p in self.pts]
        return min(xs) - self.r, min(ys) - self.r, max(xs) + self.r, max(ys) + self.r

    @property
    def center(self):
        return sum(p[0] for p in self.pts) / len(self.pts), sum(p[1] for p in self.pts) / len(self.pts)

    def outline(self, grow=0.0) -> list[tuple[float, float]]:
        """The copper's own edge as points, for a pad or a track, `grow` wider all round."""
        if len(self.pts) == 2:
            (ax, ay), (bx, by) = self.pts
            t = math.atan2(by - ay, bx - ax)
            corners = [((bx, by), t - math.pi / 2), ((bx, by), t), ((ax, ay), t + math.pi / 2), ((ax, ay), t + math.pi)]
        else:
            corners = [(p, math.pi + k * math.pi / 2) for k, p in enumerate(self.pts)]
        if not self.r:
            return [(x + grow * math.sqrt(2) * math.cos(t + math.pi / 4), y + grow * math.sqrt(2) * math.sin(t + math.pi / 4)) for (x, y), t in corners]
        r = self.r + grow
        return [(x + r * math.cos(t + k * math.pi / 12), y + r * math.sin(t + k * math.pi / 12)) for (x, y), t in corners for k in range(7)]

    def edges(self):
        n = len(self.pts)
        return [(self.pts[0], self.pts[0])] if n == 1 else [(self.pts[0], self.pts[1])] if n == 2 else [(self.pts[i], self.pts[(i + 1) % n]) for i in range(n)]


def _pt_seg(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = 0 if l2 == 0 else max(0, min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _cross(a, b, c, d):
    o = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def in_outline(p, outline) -> bool:
    odd = False
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        if (ay > p[1]) != (by > p[1]) and p[0] < (bx - ax) * (p[1] - ay) / (by - ay) + ax:
            odd = not odd
    return odd


def overlap(a, b) -> bool:
    """Whether two outlines of any shape share some area."""
    sides = lambda p: zip(p, [*p[1:], p[0]])
    if any(_cross(p, q, s, t) for p, q in sides(a) for s, t in sides(b)):
        return True
    middle = lambda p: (sum(q[0] for q in p) / len(p), sum(q[1] for q in p) / len(p))
    halfway = lambda p: [((q[0] + r[0]) / 2, (q[1] + r[1]) / 2) for q, r in sides(p)] + [middle(p)]
    return any(in_outline(q, b) and in_outline(q, a) for q in halfway(a) + halfway(b))


def _inside(p, poly):
    if len(poly) < 3:
        return False
    s = [(b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) for a, b in zip(poly, poly[1:] + poly[:1])]
    return all(x >= 0 for x in s) or all(x <= 0 for x in s)


def distance(a: Copper, b: Copper) -> float:
    if _inside(a.pts[0], b.pts) or _inside(b.pts[0], a.pts):
        return -a.r - b.r
    best = 1e9
    for p, q in a.edges():
        for s, t in b.edges():
            if _cross(p, q, s, t):
                return -a.r - b.r
            best = min(best, _pt_seg(p, s, t), _pt_seg(q, s, t), _pt_seg(s, p, q), _pt_seg(t, p, q))
    return best - a.r - b.r


def meeting(a: Copper, b: Copper) -> tuple[float, float]:
    """Where two pieces of copper touch, or the middle of the narrowest gap between them."""
    for p, q in ((a, b), (b, a)):
        if _inside(p.pts[0], q.pts):
            return p.pts[0]
    best = (1e9, a.center)
    for p, q in a.edges():
        for s, t in b.edges():
            if _cross(p, q, s, t):
                dx, dy, ex, ey = q[0] - p[0], q[1] - p[1], t[0] - s[0], t[1] - s[1]
                k = ((s[0] - p[0]) * ey - (s[1] - p[1]) * ex) / (dx * ey - dy * ex)
                return p[0] + k * dx, p[1] + k * dy
            for at, u, v in ((p, s, t), (q, s, t), (s, p, q), (t, p, q)):
                if (gap := _pt_seg(at, u, v)) < best[0]:
                    dx, dy = v[0] - u[0], v[1] - u[1]
                    k = max(0, min(1, ((at[0] - u[0]) * dx + (at[1] - u[1]) * dy) / ((dx * dx + dy * dy) or 1)))
                    best = gap, ((at[0] + u[0] + k * dx) / 2, (at[1] + u[1] + k * dy) / 2)
    return best[1]


class Board:
    def __init__(self, ckt: Circuit):
        self.ckt = ckt
        self.pcb = ckt.data["pcb"]
        self.rules = {**RULES, **self.pcb.get("rules", {})}
        self.exists = bool(self.pcb.get("outline"))
        self.outline = [tuple(p) for p in self.pcb.get("outline", [])]
        self.holes = self.pcb.get("holes", [])
        self.placement = {r: p for r, p in self.pcb.get("placement", {}).items() if r in ckt.symbols}
        self.items: list[Copper] = []
        self.parts: dict[str, Footprint] = {}
        for ref, p in self.placement.items():
            fp = footprint(self.footprint_name(ref))
            if fp is None:
                continue
            self.parts[ref] = fp
            dev = ckt.devices[ref]
            by_num = {q.num: q.name for q in dev.pins}
            for pad in fp.pads:
                x, y = self.world(ref, pad.x, pad.y)
                swap = int(p.get("rot", 0)) % 180 == 90
                w, h = (pad.h, pad.w) if swap else (pad.w, pad.h)
                name = by_num.get(pad.num)
                net = ckt.net_of.get(f"{ref}.{name}") if name else None
                r = min(w, h) / 2 if pad.shape != "rect" else min(pad.corner, w / 2, h / 2)
                a, c = (v if v > 1e-6 else 0 for v in (w / 2 - r, h / 2 - r))
                pts = list(dict.fromkeys([(x - a, y - c), (x + a, y - c), (x + a, y + c), (x - a, y + c)]))
                self.items.append(Copper(f"{ref}.{name or pad.num}", net, LAYERS if pad.drill else ("top",), pts, r, "hole" if pad.shape == "hole" else "pad", pad.drill))
        for tid, t in self.pcb.get("tracks", {}).items():
            for k, (a, b) in enumerate(zip(t["pts"], t["pts"][1:])):
                self.items.append(Copper(f"{tid}", t["net"], (t["layer"],), [tuple(a), tuple(b)], t["w"] / 2, "track"))
        for vid, v in self.pcb.get("vias", {}).items():
            self.items.append(Copper(vid, v["net"], LAYERS, [tuple(v["at"])], self.rules["via"] / 2, "via", self.rules["via_drill"]))

    def footprint_name(self, ref):
        return self.ckt.symbols[ref].get("footprint") or self.ckt.devices[ref].footprint

    def world(self, ref, x, y):
        p = self.placement[ref]
        rx, ry = rotate(x, y, p.get("rot", 0))
        return p["at"][0] + rx, p["at"][1] + ry

    def court(self, ref):
        x0, y0, x1, y1 = self.parts[ref].court
        pts = [self.world(ref, x, y) for x, y in ((x0, y0), (x1, y1))]
        return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)

    def court_shape(self, ref) -> list[tuple[float, float]]:
        x0, y0, x1, y1 = self.parts[ref].court
        return [self.world(ref, *p) for p in self.parts[ref].court_shape or ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]

    @property
    def bounds(self):
        xs, ys = [p[0] for p in self.outline], [p[1] for p in self.outline]
        return min(xs), min(ys), max(xs), max(ys)

    def in_the_way(self, new: list[Copper]) -> dict[str, tuple[float, float]]:
        """What copper that isn't on the board yet would touch or come too close to, and where."""
        need, out = self.rules["clearance"] - 1e-3, {}
        for a in new:
            for b in self.items:
                if a.net != b.net and set(a.layers) & set(b.layers) and _boxes(a.box, b.box, need) and distance(a, b) < need:
                    out.setdefault(b.id, meeting(a, b))
        return out

    def edge_gap(self, item: Copper) -> float:
        """Copper to the nearest board edge or mounting hole. Zero or less if it hangs over."""
        cuts = [Copper("", None, (), [a, b], 0.0, "") for a, b in zip(self.outline, self.outline[1:] + self.outline[:1])]
        cuts += [Copper("", None, (), [tuple(h["at"])], h["d"] / 2, "") for h in self.holes]
        gap = min(distance(item, c) for c in cuts)
        return gap if in_outline(item.pts[0], self.outline) else min(gap, 0.0)

    # ---- raster, shared by the pour and the router

    @cached_property
    def grid(self):
        g = self.rules["grid"]
        x0, y0, x1, y1 = self.bounds
        nx, ny = int((x1 - x0) / g) + 1, int((y1 - y0) / g) + 1
        X, Y = np.meshgrid(x0 + np.arange(nx) * g, y0 + np.arange(ny) * g, indexing="ij")
        inside = np.zeros((nx, ny), bool)
        edge = np.full((nx, ny), 1e9)
        for (ax, ay), (bx, by) in zip(self.outline, self.outline[1:] + self.outline[:1]):
            with np.errstate(divide="ignore", invalid="ignore"):
                inside ^= ((ay > Y) != (by > Y)) & (X < (bx - ax) * (Y - ay) / (by - ay) + ax)
            edge = np.minimum(edge, _seg_field(X, Y, (ax, ay), (bx, by)))
        for h in self.holes:
            edge = np.minimum(edge, np.hypot(X - h["at"][0], Y - h["at"][1]) - h["d"] / 2)
        return X, Y, inside, edge

    def near(self, item: Copper, reach: float) -> tuple:
        """Grid cells closer than `reach` to a piece of copper, as (slice, mask)."""
        X, Y, _, _ = self.grid
        g, (x0, y0, _, _) = self.rules["grid"], self.bounds
        b = item.box
        i0, i1 = max(int((b[0] - reach - x0) / g), 0), int((b[2] + reach - x0) / g) + 2
        j0, j1 = max(int((b[1] - reach - y0) / g), 0), int((b[3] + reach - y0) / g) + 2
        s = (slice(i0, max(i1, i0)), slice(j0, max(j1, j0)))
        x, y = X[s], Y[s]
        d = np.full(x.shape, 1e9)
        for a, c in item.edges():
            d = np.minimum(d, _seg_field(x, y, a, c))
        if len(item.pts) > 2:
            xs, ys = [p[0] for p in item.pts], [p[1] for p in item.pts]
            d[(x >= min(xs)) & (x <= max(xs)) & (y >= min(ys)) & (y <= max(ys))] = 0
        return s, d - item.r < reach

    @cached_property
    def pours(self) -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
        """Filled copper areas: layer -> (net, mask, labels of connected pieces). Each cell is a square, so its corners must be clear too."""
        from scipy import ndimage
        out, corner = {}, self.rules["grid"] * math.sqrt(.5)
        for z in self.pcb.get("pours", []):
            _, _, inside, edge = self.grid
            m = inside & (edge > self.rules["edge"] + corner)
            for it in self.items:
                if z["layer"] in it.layers and it.net != z["net"]:
                    s, near = self.near(it, max(self.rules["pour_clearance"], self.rules["clearance"]) + corner)
                    m[s] &= ~near
            m = ndimage.binary_opening(m, iterations=1)
            out[z["layer"]] = (z["net"], m, ndimage.label(m)[0])
        return out

    @cached_property
    def groups(self) -> dict[str, list[list[Copper]]]:
        """For each net, its copper split into pieces that really touch."""
        by_net = defaultdict(list)
        for it in self.items:
            if it.net:
                by_net[it.net].append(it)
        out = {}
        for net, items in by_net.items():
            parent = list(range(len(items)))

            def find(a):
                while parent[a] != a:
                    a = parent[a]
                return a

            for i, a in enumerate(items):
                for j in range(i + 1, len(items)):
                    b = items[j]
                    if a.id == b.id and a.kind == "pad":  # one pin with two pads is joined inside the part
                        parent[find(j)] = find(i)
                    elif set(a.layers) & set(b.layers) and _boxes(a.box, b.box, .01) and distance(a, b) <= .001:
                        parent[find(j)] = find(i)
            for layer, (pnet, _, lab) in self.pours.items():
                if pnet != net:
                    continue
                first: dict[int, int] = {}
                for i, a in enumerate(items):
                    if layer in a.layers:
                        s, near = self.near(a, .05)
                        for piece in np.unique(lab[s][near]):
                            if piece:
                                parent[find(i)] = find(first.setdefault(int(piece), i))
            g = defaultdict(list)
            for i, it in enumerate(items):
                g[find(i)].append(it)
            out[net] = list(g.values())
        return out

    def missing(self) -> list[tuple[str, Copper, Copper]]:
        """Connections still to route: the shortest links that would join each net's pieces."""
        out = []
        for net, groups in self.groups.items():
            groups = [list(g) for g in groups if any(i.kind == "pad" for i in g)]
            while len(groups) > 1:
                best = min(((math.dist(a.center, b.center), k, a, b) for k in range(1, len(groups)) for a in groups[0] for b in groups[k]), key=lambda t: t[0])
                out.append((net, best[2], best[3]))
                groups[0] += groups.pop(best[1])
        return out


def _seg_field(X, Y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = 0 if l2 == 0 else np.clip(((X - a[0]) * dx + (Y - a[1]) * dy) / l2, 0, 1)
    return np.hypot(X - a[0] - t * dx, Y - a[1] - t * dy)


def _boxes(a, b, pad):
    return a[0] - pad < b[2] and b[0] - pad < a[2] and a[1] - pad < b[3] and b[1] - pad < a[3]


class Router:
    """Two-layer maze router with 45° moves. A net that can't get through pushes others aside and they reroute."""

    def __init__(self, board: Board, widths: dict[str, float], fixed_widths=()):
        self.b, self.r = board, board.rules
        self.w, self.keep = dict(widths), set(fixed_widths)
        self.margin = 0.0
        self.fixed = [i for i in board.items]
        self.new: dict[str, list[Copper]] = defaultdict(list)
        self.paths: dict[str, list] = defaultdict(list)
        X, _, self.inside, self.edge = board.grid
        self.shape = X.shape
        self.history = np.zeros((2, *self.shape), np.float32)

    def run(self) -> list[str]:
        """Routes everything it can. Copper that still ends up too close is laid again with more room."""
        failed = self._route()
        for _ in range(4):
            tight = self._too_close()
            if not tight:
                return failed
            self.margin += .03
            for net in tight:
                self.new[net].clear()
                self.paths[net].clear()
            failed = sorted(set(failed) | set(self._route(tight)))
        for net in self._too_close():
            self.new[net].clear()
            self.paths[net].clear()
            failed.append(net)
        return sorted(set(failed))

    def _too_close(self) -> list[str]:
        out, need = [], self.r["clearance"] - 1e-3
        laid = [(net, it) for net, items in self.new.items() for it in items]
        for k, (net, a) in enumerate(laid):
            others = [(o.net, o) for o in self.fixed if o.net != net] + [(n, o) for n, o in laid[k + 1:] if n != net]
            if net not in out and any(set(a.layers) & set(o.layers) and _boxes(a.box, o.box, need) and distance(a, o) < need for _, o in others):
                out.append(net)
        return out

    def _route(self, only=None, max_rounds=120) -> list[str]:
        links = defaultdict(list)
        for net, a, b in self.b.missing():
            if only is None or net in only:
                links[net].append((a, b))
        order = sorted(links, key=lambda n: (-self.w.get(n, self.r["track"]), sum(math.dist(a.center, b.center) for a, b in links[n])))
        todo, tries, failed = list(order), defaultdict(int), []
        rounds = 0
        while todo and rounds < max_rounds:
            rounds += 1
            net = todo.pop(0)
            tries[net] += 1
            hit = self._net(net, soft=tries[net] > 1)
            if hit is None:
                if tries[net] < 6:
                    todo.append(net)
                elif self.w.get(net, 0) > self.r["track"] and net not in self.keep:
                    self.w[net] = max(self.r["track"], round(self.w[net] * .75, 2))
                    tries[net] = 1
                    todo.append(net)
                else:
                    failed.append(net)
                continue
            for other in hit:
                self.new[other].clear()
                self.paths[other].clear()
                if other not in todo:
                    todo.append(other)
        return failed + todo

    def _masks(self, net, w):
        hard = np.zeros((2, *self.shape), bool)
        via_hard = ~(self.inside & (self.edge > self.r["edge"] + self.r["via"] / 2))
        base = ~(self.inside & (self.edge > self.r["edge"] + w / 2))
        hard[0] |= base
        hard[1] |= base
        gap = self._between_cells(self.r["clearance"] + w / 2 + self.margin)
        vgap = self._between_cells(self.r["clearance"] + self.r["via"] / 2 + self.margin)
        for it in self.fixed:
            if it.net == net:
                if it.kind == "pad" and it.drill == 0:
                    s, m = self.b.near(it, self.r["via"] / 2 + .05)
                    via_hard[s] |= m
                continue
            s, m = self.b.near(it, gap)
            for k, layer in enumerate(LAYERS):
                if layer in it.layers:
                    hard[k][s] |= m
            s, m = self.b.near(it, vgap)
            via_hard[s] |= m
        owner = {}
        soft = np.zeros((2, *self.shape), np.int16)
        vsoft = np.zeros(self.shape, np.int16)
        for n, (other, items) in enumerate(self.new.items(), 1):
            if other == net or not items:
                continue
            owner[n] = other
            for it in items:
                s, m = self.b.near(it, gap)
                for k, layer in enumerate(LAYERS):
                    if layer in it.layers:
                        soft[k][s][m] = n
                s, m = self.b.near(it, vgap)
                vsoft[s][m] = n
        return hard, via_hard, soft, vsoft, owner

    def _between_cells(self, gap):
        """How far cell centres must stay away so that a diagonal step between two of them still keeps the gap."""
        return math.hypot(gap, self.r["grid"] * math.sqrt(.5)) + .005

    def _fits_its_pads(self, net, w):
        """A track wider than its pad can reach a neighbouring pad."""
        ends = [Copper("", net, i.layers, [i.center], w / 2, "track") for i in self.fixed if i.kind == "pad" and i.net == net]
        need = self.r["clearance"] - 1e-3
        return all(not set(e.layers) & set(o.layers) or distance(e, o) >= need for e in ends for o in self.fixed if o.net != net)

    def _net(self, net, soft):
        w = self.w.get(net, self.r["track"])
        if w > self.r["track"] and net not in self.keep and not self._fits_its_pads(net, w):
            return None
        hard, via_hard, occupied, vocc, owner = self._masks(net, w)
        self.new[net].clear()
        self.paths[net].clear()
        groups = [list(g) for g in self.b.groups[net] if any(i.kind == "pad" for i in g)]
        hits = set()
        while len(groups) > 1:
            groups.sort(key=len)
            src, rest = groups[0], groups[1:]
            path = self._search(src, rest, hard, via_hard, occupied, vocc, soft)
            if path is None:
                return None
            for k, i, j in path:
                n = occupied[k, i, j]
                if n:
                    hits.add(owner[n])
                    self.history[k, i, j] += 3
            for (k0, i0, j0), (k1, i1, j1) in zip(path, path[1:]):
                if k0 != k1 and vocc[i0, j0]:
                    hits.add(owner[vocc[i0, j0]])
            items = self._lay(net, path, w, [i for g in groups for i in g if i.kind == "pad"])
            end = path[-1]
            target = next((g for g in rest if any(self._touches(it, end) for it in g)), rest[0])
            groups = [g for g in groups if g is not src and g is not target] + [src + target + items]
        return hits

    def _touches(self, it, cell):
        k, i, j = cell
        if LAYERS[k] not in it.layers:
            return False
        s, m = self.b.near(it, .02 if it.kind == "pad" else .13)
        a, b = i - s[0].start, j - s[1].start
        return 0 <= a < m.shape[0] and 0 <= b < m.shape[1] and bool(m[a, b])

    def _cells(self, items):
        out = np.zeros((2, *self.shape), bool)
        for it in items:
            if it.kind == "pad":
                i, j = self._cell(it.center)
                for k, layer in enumerate(LAYERS):
                    out[k, i, j] |= layer in it.layers
                continue
            s, m = self.b.near(it, .13)
            for k, layer in enumerate(LAYERS):
                if layer in it.layers:
                    out[k][s] |= m
        return out

    def _cell(self, p):
        x0, y0, _, _ = self.b.bounds
        g = self.r["grid"]
        return min(max(round((p[0] - x0) / g), 0), self.shape[0] - 1), min(max(round((p[1] - y0) / g), 0), self.shape[1] - 1)

    def _search(self, src, rest, hard, via_hard, occ, vocc, soft):
        starts, goals = self._cells(src), self._cells([i for g in rest for i in g])
        free = ~hard & ((occ == 0) | soft)
        free |= starts | goals
        gi = np.argwhere(goals)
        if not len(gi):
            return None
        lo, hi = gi[:, 1:].min(0), gi[:, 1:].max(0)
        nx, ny = self.shape
        h = lambda i, j: max(lo[0] - i, i - hi[0], 0) + max(lo[1] - j, j - hi[1], 0) * 1.0
        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
        best = {}
        q = []
        for k, i, j in np.argwhere(starts):
            q.append((float(max(h(i, j) * .7, 0)), 0.0, (int(k), int(i), int(j)), None, -1))
            best[(int(k), int(i), int(j))] = 0.0
        heapq.heapify(q)
        came = {}
        goals_l, free_l, occ_l, vh, vo, hist = goals, free, occ, via_hard, vocc, self.history
        while q:
            _, g, at, prev, d = heapq.heappop(q)
            if at in came:
                continue
            came[at] = prev
            k, i, j = at
            if goals_l[k, i, j]:
                path = [at]
                while came[path[-1]] is not None:
                    path.append(came[path[-1]])
                return path[::-1]
            for m, (di, dj, c) in enumerate(moves):
                a, b = i + di, j + dj
                if not (0 <= a < nx and 0 <= b < ny) or not free_l[k, a, b] or (k, a, b) in came:
                    continue
                cost = g + c + (0 if m == d or d < 0 else .6) + (14 if occ_l[k, a, b] else 0) + hist[k, a, b] + (.35 if k else 0)
                n = (k, a, b)
                if cost < best.get(n, 1e18):
                    best[n] = cost
                    heapq.heappush(q, (cost + h(a, b) * .7, cost, n, at, m))
            o = (1 - k, i, j)
            if o not in came and free_l[1 - k, i, j] and not vh[i, j] and (not vo[i, j] or soft):
                cost = g + 12 + (20 if vo[i, j] else 0)
                if cost < best.get(o, 1e18):
                    best[o] = cost
                    heapq.heappush(q, (cost + h(i, j) * .7, cost, o, at, -1))
        return None

    def _lay(self, net, path, w, pads):
        X, Y, _, _ = self.b.grid
        items, runs = [], [[path[0]]]
        for a, b in zip(path, path[1:]):
            if a[0] != b[0]:
                self.paths[net].append(("via", None, (float(X[a[1], a[2]]), float(Y[a[1], a[2]]))))
                items.append(Copper("via", net, LAYERS, [(X[a[1], a[2]], Y[a[1], a[2]])], self.r["via"] / 2, "via"))
                runs.append([b])
            else:
                runs[-1].append(b)
        for run in runs:
            if len(run) < 2:
                continue
            keep = [run[0]]
            for p, q, r in zip(run, run[1:], run[2:]):
                if (q[1] - p[1], q[2] - p[2]) != (r[1] - q[1], r[2] - q[2]):
                    keep.append(q)
            keep.append(run[-1])
            pts = [(round(float(X[i, j]), 3), round(float(Y[i, j]), 3)) for _, i, j in keep]
            for end, cell in ((0, keep[0]), (-1, keep[-1])):
                pad = next((p for p in pads if LAYERS[cell[0]] in p.layers and self._cell(p.center) == cell[1:]), None)
                if pad:
                    c = tuple(round(v, 3) for v in pad.center)
                    pts = [c, *pts] if end == 0 else [*pts, c]
            pts = [p for k, p in enumerate(pts) if k == 0 or p != pts[k - 1]]
            self.paths[net].append(("track", LAYERS[run[0][0]], pts))
            items += [Copper("t", net, (LAYERS[run[0][0]],), [a, b], w / 2, "track") for a, b in zip(pts, pts[1:])]
        self.new[net] += items
        return items


def width_for(amps: float, rise_c=10.0, copper_mm=.035) -> float:
    """IPC-2221 track width for a temperature rise, outer layers."""
    area_mil2 = (abs(amps) / (.048 * rise_c ** .44)) ** (1 / .725)
    return area_mil2 * .00064516 / copper_mm


@command
def set_board(d: Design, size: list | None = None, outline: list | None = None, holes: list | None = None, thickness: float | None = None, rules: dict | None = None, pours: list | None = None,
              made: str | None = None):
    """Create or change the circuit board. size [w, h] or outline [[x,y],...] in mm; holes [{"at":[x,y],"d":3.2}];
    pours [{"net":"GND","layer":"bottom"}] fills a layer; rules: clearance, track, via, via_drill, edge (mm).
    made "home" sets wider tracks, gaps and holes for etching it yourself, "factory" goes back; then clear_tracks and autoroute, because old tracks stay as they are.
    outline="arduino_uno" gives an Uno shield."""
    p = d.data["pcb"]
    if not any((size, outline, holes is not None, thickness is not None, rules, pours is not None, made)):
        raise CommandError("say what to set: size, outline, holes, thickness, rules, pours or made")
    if made not in (None, "home", "factory"):
        raise CommandError("made is home or factory")
    if outline == "arduino_uno":
        from ..mech.hardware import UNO_HOLES, UNO_OUTLINE
        p["outline"] = [list(q) for q in UNO_OUTLINE]
        p["holes"] = [{"at": list(q), "d": 3.2} for q in UNO_HOLES]
        p["stack"] = "arduino_uno"
    elif outline:
        if not isinstance(outline, (list, tuple)) or len(outline) < 3:
            raise CommandError("an outline needs at least three points [[x, y], ...], or \"arduino_uno\"")
        pts = [numbers(q, 2, "an outline point") for q in outline]
        if abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))) < 2:
            raise CommandError("that outline encloses no area")
        p["outline"] = pts
    elif size:
        w, h = (real(v, "size", over=0) for v in numbers(size, 2, "size"))
        p["outline"] = [[0, 0], [w, 0], [w, h], [0, h]]
    if holes is not None:
        p["holes"] = [{"at": numbers(h.get("at"), 2, "a hole's at"), "d": real(h.get("d"), "a hole's d", over=0)} for h in holes]
    if thickness is not None:
        p["thickness"] = real(thickness, "thickness", over=0)
    if made:
        kept = {k: v for k, v in p.get("rules", {}).items() if k not in HOME}
        p["rules"] = {**kept, **HOME} if made == "home" else kept
    if rules:
        bad = set(rules) - set(RULES)
        if bad:
            raise CommandError(f"unknown board rules {', '.join(bad)}; use {', '.join(RULES)}")
        may_be_zero = ("edge", "clearance", "pour_clearance", "annular")
        new = {k: real(v, k, least=0) if k in may_be_zero else real(v, k, least=.05 if k == "grid" else None, over=0) for k, v in rules.items()}
        full = {**RULES, **p.get("rules", {}), **new}
        if full["via_drill"] >= full["via"]:
            raise CommandError(f"via_drill ({full['via_drill']:g}) must be smaller than via ({full['via']:g})")
        p.setdefault("rules", {}).update(new)
    if pours is not None:
        for z in pours:
            if not isinstance(z, dict) or z.get("layer") not in LAYERS or not isinstance(z.get("net"), str):
                raise CommandError(f"a pour looks like {{\"net\": \"GND\", \"layer\": \"bottom\"}} with layer top or bottom, not {z!r}")
        p["pours"] = pours
    for k, v in (("placement", {}), ("tracks", {}), ("vias", {})):
        p.setdefault(k, v)


@command
def place_part(d: Design, ref: str, at: list, rot: int = 0):
    """Put a symbol's footprint on the board (mm). Its tracks must be redone if it moves."""
    if not d.data["pcb"].get("outline"):
        raise CommandError("make a board first with set_board")
    s = get(d.data["circuit"]["symbols"], ref, "symbol")
    from .library import device
    name = s.get("footprint") or device(d.data["circuit"], s["type"]).footprint
    if footprint(name) is None:
        raise CommandError(f"{ref} has no footprint; set one with set_footprint, or leave it off the board")
    old = d.data["pcb"]["placement"].get(ref)
    d.data["pcb"]["placement"][ref] = {"at": [round(v, 3) for v in numbers(at, 2, "at")], "rot": quarter_turn(rot)}
    if old and old != d.data["pcb"]["placement"][ref]:
        ckt = Circuit(d.data)
        nets = {ckt.net_of[f"{ref}.{p.name}"] for p in ckt.devices[ref].pins}
        for table in ("tracks", "vias"):
            for k in [k for k, t in d.data["pcb"][table].items() if t["net"] in nets]:
                del d.data["pcb"][table][k]


@command
def set_footprint(d: Design, ref: str, footprint: str):
    """Choose another package for a symbol, e.g. R_0805, R_2512, LED_5mm, SW_Slide_SPDT, PinHeader_1x04, TerminalBlock_5.08_2. A wrong name lists them all."""
    from .footprints import FIXED, PATTERNS
    from .footprints import footprint as find
    from .library import device
    fp = find(footprint)
    if fp is None:
        raise CommandError(f"unknown footprint {footprint!r}; there are {', '.join([*FIXED, *PATTERNS])}")
    s = get(d.data["circuit"]["symbols"], ref, "symbol")
    pads = {p.num for p in fp.pads}
    dev = device(d.data["circuit"], s["type"])
    if lost := [p.name for p in dev.pins if p.num not in pads and p.type != "no_connect"]:
        raise CommandError(f"{footprint} has no pad for {ref}'s pin {', '.join(lost[:6])}")
    if {footprint, dev.footprint} <= {"SOT-23", "SOT-223", "TO-92_Wide", "TO-220"} and footprint != dev.footprint and next((p.name for p in dev.pins if p.num == "1"), "") not in ("GND", "ADJ"):
        raise CommandError(f"{ref} is a {dev.title} in a {dev.footprint}. The same part in a {footprint} has its legs in another order, so it would be joined up wrongly. "
                           f"Use a part that is sold in a {footprint}; KiCad's library has many")
    s["footprint"] = footprint


@command
def unplace_part(d: Design, ref: str):
    """Take a part off the board."""
    get(d.data["pcb"].get("placement", {}), ref, "placed part")
    del d.data["pcb"]["placement"][ref]


@command
def add_track(d: Design, net: str, pts: list, layer: str = "top", w: float | None = None, id: str | None = None):
    """Draw a copper track through points (mm). Net: a net name or any pin on it."""
    if layer not in LAYERS:
        raise CommandError("layer must be top or bottom")
    ckt = Circuit(d.data)
    net = ckt.net_of.get(net, net)
    if net not in ckt.nets:
        raise CommandError(f"there is no net {net!r}")
    path = [[round(v, 3) for v in numbers(q, 2, "a track point")] for q in pts]
    path = [q for k, q in enumerate(path) if not k or q != path[k - 1]]
    if len(path) < 2:
        raise CommandError("a track needs at least two different points")
    t = d.data["pcb"].setdefault("tracks", {})
    tid = check_id(id) if id else fresh_id(t, "T")
    if tid in t or tid in d.data["pcb"].get("vias", {}):
        raise CommandError(f"{tid} already exists; delete it first, or leave id out")
    width = {**RULES, **d.data["pcb"].get("rules", {})}["track"] if w is None else real(w, "w", over=0)
    t[tid] = {"net": net, "layer": layer, "w": width, "pts": path}
    return tid


@command
def add_via(d: Design, net: str, at: list):
    """Join the two copper layers at a point."""
    ckt = Circuit(d.data)
    net = ckt.net_of.get(net, net)
    if net not in ckt.nets:
        raise CommandError(f"there is no net {net!r}")
    v = d.data["pcb"].setdefault("vias", {})
    vid = fresh_id(v, "V")
    v[vid] = {"net": net, "at": [round(x, 3) for x in numbers(at, 2, "at")]}
    return vid


@command
def delete_track(d: Design, id: str):
    """Remove a track or via."""
    for table in ("tracks", "vias"):
        if id in d.data["pcb"].get(table, {}):
            del d.data["pcb"][table][id]
            return
    raise CommandError(f"there is no track or via {id!r}")


@command
def clear_tracks(d: Design, net: str | None = None):
    """Remove all tracks and vias, or those of one net. Net: a net name or any pin on it."""
    if net is not None:
        ckt = Circuit(d.data)
        net = ckt.net_of.get(net, net)
        if net not in ckt.nets:
            raise CommandError(f"there is no net {net!r}")
    for table in ("tracks", "vias"):
        t = d.data["pcb"].get(table, {})
        for k in [k for k, x in t.items() if net in (None, x["net"])]:
            del t[k]


@command
def autoroute(d: Design, widths: dict | None = None):
    """Route every unconnected net. Widths default to what all the current on a net needs (IPC-2221, 10 °C rise), and shrink
    where that can't fit; the rules then say which tracks are too thin. Returns the nets it could not finish."""
    from .solve import solve
    ckt = Circuit(d.data)
    b = Board(ckt)
    if not b.exists:
        raise CommandError("make a board first with set_board")
    amps = {n: total(cases) for n, cases in entries(ckt, solve(ckt), b).items()}
    w = {n: float(max(b.rules["track"], round(width_for(a) * 1.15 + .049, 1) if a > .3 else 0)) for n, a in amps.items()}
    asked = {ckt.net_of.get(k, k): real(v, f"the width of {k}", over=0) for k, v in (widths or {}).items()}
    if unknown := set(asked) - set(ckt.nets):
        raise CommandError(f"there is no net {', '.join(sorted(unknown))}")
    r = Router(b, {**w, **asked}, asked)
    failed = r.run()
    p = d.data["pcb"]
    for net, parts in r.paths.items():
        for kind, layer, pts in parts:
            if kind == "track":
                p["tracks"][fresh_id(p["tracks"], "T")] = {"net": net, "layer": layer, "w": r.w.get(net, b.rules["track"]), "pts": [list(q) for q in pts]}
            else:
                p["vias"][fresh_id(p["vias"], "V")] = {"net": net, "at": [round(pts[0], 3), round(pts[1], 3)]}
    return {"unfinished": failed}
