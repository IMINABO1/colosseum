"""Sets parts down on the circuit board so that their connections are short. plan() can outlast the design's lock, so it only gives back a quick command to run."""
from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..doc import CommandError, Design, command, get
from .board import Board, in_outline, put_parts
from .circuit import Circuit, _kind_of, rotate
from .footprints import footprint
from .parts import UNREAL

ROOM = 1.2              # mm that a screw head needs around its hole, as in rule P06
AWAY = 1e6
PLANE = .15             # a net with a poured layer needs only a short track to a via, so its length hardly counts
CLOSE = 4.0             # how much more a decoupling capacitor's distance to its supply pin counts than other wire
CROWDED = .5            # mm of wire that a mm² of a part's elbow room is worth
OFF_BOARD = ("Module", "Source", "Load")


def belongs(ckt) -> list[str]:
    """The parts that go on the board: those with a footprint that aren't kept off it."""
    return [r for r, dev in ckt.devices.items() if dev and not ckt.symbols[r].get("off_board") and dev.category not in OFF_BOARD and _shape(ckt, r)]


def lacks_footprint(ckt, ref: str) -> bool:
    """Whether a real part would go on the board if it had a footprint."""
    dev = ckt.devices[ref]
    return dev.type not in UNREAL and dev.category not in OFF_BOARD and not ckt.symbols[ref].get("off_board") and not _shape(ckt, ref)


def _shape(ckt, ref):
    return footprint(ckt.symbols[ref].get("footprint") or ckt.devices[ref].footprint)


@command
def place_parts(d: Design, parts: dict):
    """Put many parts on the board at once: {"U1": {"at": [20, 15], "rot": 90, "side": "top"}, ...}. at is in mm, rot in quarter turns as seen from the top, and side may be left out.
    The tracks on the nets of parts that moved are taken away, so route again. The automatic placement comes as this command."""
    if not isinstance(parts, dict) or not parts or not all(isinstance(p, dict) and "at" in p and set(p) <= {"at", "rot", "side"} for p in parts.values()):
        raise CommandError('parts must look like {"U1": {"at": [20, 15], "rot": 90}}')
    put_parts(d, parts)


def decouplers(ckt, refs) -> dict[str, tuple[str, str, str, str]]:
    """Each decoupling capacitor among refs: its supply pin, its ground pin, and the chip's supply and ground pin it belongs beside.

    When several chips share the supply, a capacitor goes with the one it is drawn nearest to, and each supply pin gets one before any gets two."""
    ground = lambda ep, pin: pin.type == "ground" or _kind_of(ckt.net_of[ep]) == "ground"
    feeds, wanted = defaultdict(list), []
    for r in sorted(refs):
        dev = ckt.devices[r]
        if len(dev.pins) < 3 or dev.category == "Connector":
            continue
        pins = [(f"{r}.{p.name}", p) for p in dev.pins]
        for hot, p in pins:
            for cold, q in pins:
                if p.type in ("power_in", "power_out") and not ground(hot, p) and ground(cold, q):
                    feeds[ckt.net_of[hot], ckt.net_of[cold]].append((r, hot, cold))
    for c in sorted(refs):
        dev = ckt.devices[c]
        if len(dev.pins) != 2 or "farads" not in dev.props:
            continue
        a, b = (f"{c}.{p.name}" for p in dev.pins)
        for hot, cold in ((a, b), (b, a)):
            for chip, *its in feeds.get((ckt.net_of[hot], ckt.net_of[cold]), ()):
                wanted.append((math.dist(ckt.symbols[c]["at"], ckt.symbols[chip]["at"]), c, hot, cold, *its))
    out, taken = {}, defaultdict(int)
    while left := [w for w in wanted if w[1] not in out]:
        _, c, *pins = min(left, key=lambda w: (taken[w[4]], w))
        out[c] = tuple(pins)
        taken[pins[2]] += 1
    return out


def _facing(fp) -> tuple[int, int] | None:
    """The way the wires go into a connector, in the footprint's own directions."""
    return (0, -1) if fp.name.startswith("TerminalBlock") else None


class Pose:
    """A part turned one way on one side, measured from its origin."""

    def __init__(self, fp, rot, side, edge_rule, both):
        self.rot, self.side = rot, side
        turn = lambda x, y: rotate(x, y, rot, side == "bottom")
        box = lambda pts: (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
        half = lambda p: (p.h / 2, p.w / 2) if rot % 180 else (p.w / 2, p.h / 2)
        self.pads = [turn(p.x, p.y) for p in fp.pads]
        copper = [(x - w, y - h, x + w, y + h) for (x, y), (w, h) in zip(self.pads, map(half, fp.pads))]
        body = [turn(x + i * w / 2, y + j * l / 2) for x, y, w, l in ((s[1], s[2], s[4], s[5]) if s[0] == "box" else (s[1], s[2], s[4], s[4]) for s in fp.body) for i in (-1, 1) for j in (-1, 1)]
        self.keep = box([(x + i * edge_rule, y + i * edge_rule) for a, b, c, d in copper for x, y, i in ((a, b, -1), (c, d, 1))] + body)
        here, there = (0, 1) if side == "top" else (1, 0)
        leads = [c for c, p in zip(copper, fp.pads) if p.drill]
        solid = fp.court != (0, 0, 0, 0)
        rects = [(here, box([turn(*fp.court[:2]), turn(*fp.court[2:])]))] if solid else [(here, c) for c in leads]
        rects += [(there, c) for c in leads] if both else []
        self.layer = np.array([r[0] for r in rects], int)
        self.rects = np.array([r[1] for r in rects], float).reshape(-1, 4)


class Floor:
    """The board with parts that can move. Lengths are in mm; the lower the cost the better."""

    def __init__(self, data: dict, movers: list[str], edge=(), both_sides=False):
        self.ckt = Circuit(data)
        self.board = b = Board(self.ckt)
        self.refs = [r for r in b.parts if r not in movers] + list(movers)
        self.first = len(self.refs) - len(movers)
        self.index = {r: k for k, r in enumerate(self.refs)}
        fps = {r: _shape(self.ckt, r) for r in self.refs}
        both = both_sides or any(b.side(r) == "bottom" for r in b.parts)
        self.poses: list[list[Pose]] = []
        for k, r in enumerate(self.refs):
            own = b.placement.get(r, {})
            sides, rots = [own.get("side", "top")], (own.get("rot", 0),) if k < self.first else (0, 90, 180, 270)
            if both_sides and k >= self.first and r not in edge and not any(p.drill for p in fps[r].pads):
                sides.append("bottom" if sides[0] == "top" else "top")
            self.poses.append([Pose(fps[r], rot, s, b.rules["edge"], both) for s in sides for rot in rots])
        self.edge = {self.index[r]: self._edge_spots(self.index[r], _facing(fps[r])) for r in edge}
        still = [(z, (x - r, y - r, x + r, y + r)) for h in b.holes for (x, y), r in [(h["at"], h["d"] / 2 + ROOM)] for z in (0, 1)]
        self.start = np.cumsum([len(still), *(len(p[0].rects) for p in self.poses)]).tolist()
        self.rect = np.full((self.start[-1], 4), AWAY)
        self.rect[:len(still)] = np.array([s[1] for s in still]).reshape(-1, 4)
        self.layer = np.array([s[0] for s in still] + [0] * (self.start[-1] - len(still)), int)
        self.gap = b.rules["track"] + 2 * b.rules["clearance"]
        self._raster()
        self._nets(fps)
        self.x, self.y, self.k = ([0] * len(self.refs) for _ in range(3))

    # ---- what doesn't change

    def _raster(self):
        """A summed table of the cells that are wholly on the board, so that what sticks out of it is known at once."""
        b = self.board
        x0, y0, x1, y1 = b.bounds
        self.nx, self.ny = (max(1, min(1500, math.ceil((q - p) / .1 - 1e-6))) for p, q in ((x0, x1), (y0, y1)))
        self.gx, self.gy, self.x0, self.y0 = (x1 - x0) / self.nx, (y1 - y0) / self.ny, x0, y0
        X, Y = np.meshgrid(x0 + np.arange(self.nx) * self.gx, y0 + np.arange(self.ny) * self.gy, indexing="ij")
        good = np.ones(X.shape, bool)
        for dx in (1e-6, self.gx - 1e-6):
            for dy in (1e-6, self.gy - 1e-6):
                px, py, inside = X + dx, Y + dy, np.zeros_like(good)
                for (ax, ay), (bx, by) in zip(b.outline, b.outline[1:] + b.outline[:1]):
                    if ay != by:
                        inside ^= ((ay > py) != (by > py)) & (px < (bx - ax) * (py - ay) / (by - ay) + ax)
                good &= inside
        self.table = np.pad(good.cumsum(0).cumsum(1), ((1, 0), (1, 0))).tolist()
        self.area = float(good.sum()) * self.gx * self.gy

    def _nets(self, fps):
        ckt = self.ckt
        poured = {z["net"] for z in self.board.pcb.get("pours", [])}
        at, ends = defaultdict(list), defaultdict(list)
        for k, r in enumerate(self.refs):
            names = {q.num: q.name for q in ckt.devices[r].pins}
            for j, p in enumerate(fps[r].pads):
                if p.num in names and p.shape != "hole":
                    ep = f"{r}.{names[p.num]}"
                    at[ckt.net_of[ep]].append((k, j, ep))
                    ends[ep].append((k, j, ep))
        self.nets = [(PLANE if net in poured else 1.0, pads) for net, pads in at.items() if len({p[2] for p in pads}) > 1]
        self.beside = {}
        for c, (hot, cold, supply, ground) in decouplers(ckt, self.refs).items():
            chip = supply.partition(".")[0]
            if not all(e in ends for e in (hot, cold, supply, ground)) or max(self.index[c], self.index[chip]) < self.first:
                continue
            self.beside[c] = supply
            pads, s = fps[chip].pads, ends[supply][0]
            far = lambda q: math.dist((pads[q[1]].x, pads[q[1]].y), (pads[s[1]].x, pads[s[1]].y))
            grounds = [q for q in at[ckt.net_of[ground]] if q[0] == self.index[chip]]
            self.nets += [(CLOSE, [ends[hot][0], s]), (CLOSE / 4, [ends[cold][0], min(grounds, key=far)])]
        self.on = [[e for e, (_, pads) in enumerate(self.nets) if any(p[0] == k for p in pads)] for k in range(len(self.refs))]
        self.near = [[p[0] for e in on for p in self.nets[e][1] if p[0] != k and len(self.nets[e][1]) <= 6] for k, on in enumerate(self.on)]

    def _edge_spots(self, k, facing) -> list[tuple]:
        """Where a part can sit against a straight edge of the board, as (pose, x range, y range). Its wires face outward, or its long side lies along the edge."""
        out, line = [], self.board.outline
        for (ax, ay), (bx, by) in zip(line, line[1:] + line[:1]):
            flat = abs(ay - by) < 1e-6
            if not flat and abs(ax - bx) > 1e-6:
                continue
            mid = (ax + bx) / 2, (ay + by) / 2
            ways = ((0, 1), (0, -1)) if flat else ((1, 0), (-1, 0))
            way = next((w for w in ways if not in_outline((mid[0] + w[0] * .01, mid[1] + w[1] * .01), line)), None)
            for j, p in enumerate(self.poses[k]):
                a, b, c, d = p.keep
                along, deep = (c - a, d - b) if flat else (d - b, c - a)
                if way is None or (rotate(*facing, p.rot, p.side == "bottom") != way if facing else along < deep - 1e-6):
                    continue
                lo, hi = (min(ax, bx) - a, max(ax, bx) - c) if flat else (min(ay, by) - b, max(ay, by) - d)
                off = ay - (d if way[1] > 0 else b) if flat else ax - (c if way[0] > 0 else a)
                if hi >= lo:
                    out.append((j, (lo, hi), (off, off)) if flat else (j, (off, off), (lo, hi)))
        if not out:
            raise CommandError(f"{self.refs[k]} doesn't fit against any straight edge of the board")
        return out

    # ---- where things are

    def put(self, k, x, y, j):
        self.x[k], self.y[k], self.k[k] = x, y, j
        p, s = self.poses[k][j], slice(self.start[k], self.start[k + 1])
        self.rect[s] = p.rects + (x, y, x, y)
        self.layer[s] = p.layer

    def _lift(self, k):
        self.rect[self.start[k]:self.start[k + 1]] = AWAY

    def _spot(self, k):
        return self.x[k], self.y[k], self.k[k]

    def _all(self) -> list[tuple]:
        return [(k, *self._spot(k)) for k in range(self.first, len(self.refs))]

    def crowd(self, k, x, y, j) -> tuple[float, float]:
        """How much a part there would overlap the others, and how much it would take the room a track needs beside them. The part itself must be lifted."""
        p, r = self.poses[k][j], self.rect
        hard = soft = 0.0
        for (a, b, c, d), z in zip(p.rects.tolist(), p.layer.tolist()):
            w = np.minimum(r[:, 2], c + x) - np.maximum(r[:, 0], a + x)
            h = np.minimum(r[:, 3], d + y) - np.maximum(r[:, 1], b + y)
            near = np.flatnonzero((w > -self.gap) & (h > -self.gap) & (self.layer == z))
            for w, h in zip(w[near].tolist(), h[near].tolist()):
                if w > 1e-6 and h > 1e-6:
                    hard += w * h + min(w, h)
                soft += (w + self.gap) * (h + self.gap)
        return hard, soft

    def outside(self, k, x, y, j) -> float:
        """The area of a part that isn't on the board, in mm²."""
        a, b, c, d = self.poses[k][j].keep
        i0, i1 = math.floor((a + x - self.x0) / self.gx + 1e-4), math.ceil((c + x - self.x0) / self.gx - 1e-4)
        j0, j1 = math.floor((b + y - self.y0) / self.gy + 1e-4), math.ceil((d + y - self.y0) / self.gy - 1e-4)
        t, p, q, r, s = self.table, min(max(i0, 0), self.nx), min(max(i1, 0), self.nx), min(max(j0, 0), self.ny), min(max(j1, 0), self.ny)
        return ((i1 - i0) * (j1 - j0) - (t[q][s] - t[p][s] - t[q][r] + t[p][r])) * self.gx * self.gy

    def length(self, e) -> float:
        """The shortest tree that joins a net's pads, times what the net counts for."""
        weight, pads = self.nets[e]
        at = []
        for k, j, ep in pads:
            px, py = self.poses[k][self.k[k]].pads[j]
            at.append((self.x[k] + px, self.y[k] + py, ep))
        if len(at) == 2:
            return weight * math.hypot(at[0][0] - at[1][0], at[0][1] - at[1][1])
        x, y, ep = at.pop()
        best, total = [1e18] * len(at), 0.0
        while at:
            for i, (a, b, other) in enumerate(at):
                d = 0.0 if other == ep else math.hypot(a - x, b - y)
                if d < best[i]:
                    best[i] = d
            i = best.index(min(best))
            total += best.pop(i)
            x, y, ep = at.pop(i)
        return weight * total

    def wire(self) -> float:
        return sum(map(self.length, range(len(self.nets))))

    def state(self) -> tuple[float, float]:
        """The overlap and overhang of the parts that move, zero when everything fits, and how crowded they are."""
        hard = soft = 0.0
        for k, *spot in self._all():
            self._lift(k)
            over, near = self.crowd(k, *spot)
            hard, soft = hard + over + self.outside(k, *spot), soft + near
            self.put(k, *spot)
        return hard, soft

    def cost(self) -> float:
        return self.wire() + CROWDED * self.state()[1]

    def spots(self) -> dict[str, dict]:
        return {self.refs[k]: {"at": [round(x, 3), round(y, 3)], "rot": self.poses[k][j].rot, "side": self.poses[k][j].side} for k, x, y, j in self._all()}

    # ---- the search

    def begin(self, rng, now: bool):
        """Fixed parts where they are, and the rest where they are now or anywhere."""
        x0, y0, x1, y1 = self.board.bounds
        for k, r in enumerate(self.refs):
            if k in self.edge:
                self.put(k, *self._edge_spot(k, rng))
            elif k < self.first or now:
                p = self.board.placement[r]
                self.put(k, *p["at"], next(j for j, q in enumerate(self.poses[k]) if (q.rot, q.side) == (p.get("rot", 0), self.board.side(r))))
            else:
                self.put(k, rng.uniform(x0, x1), rng.uniform(y0, y1), rng.randrange(len(self.poses[k])))

    def _edge_spot(self, k, rng):
        j, (a, b), (c, d) = rng.choices(self.edge[k], [b - a + d - c + .1 for _, (a, b), (c, d) in self.edge[k]])[0]
        return rng.uniform(a, b), rng.uniform(c, d), j

    def _step(self, rng, reach) -> list[tuple]:
        """One change to try: (part, x, y, pose) for one part, or for two that change places."""
        k = rng.randrange(self.first, len(self.refs))
        x, y, j = self._spot(k)
        near = lambda v, r: round((v + rng.gauss(0, r)) * 20) / 20
        if k in self.edge:
            here = [s for s in self.edge[k] if s[0] == j and s[1][0] - 1e-6 <= x <= s[1][1] + 1e-6 and s[2][0] - 1e-6 <= y <= s[2][1] + 1e-6]
            if not here or rng.random() < .3:
                return [(k, *self._edge_spot(k, rng))]
            _, (a, b), (c, d) = here[0]
            return [(k, min(max(x + rng.gauss(0, reach), a), b), min(max(y + rng.gauss(0, reach), c), d), j)]
        dice, n = rng.random(), len(self.poses[k])
        if dice < .5:
            return [(k, near(x, reach), near(y, reach), j)]
        if dice < .65:
            return [(k, x, y, j // 4 * 4 + (j + rng.randrange(1, 4)) % 4)]
        if dice < .72 and n > 4:
            return [(k, x, y, (j + 4) % 8)]
        if dice < .85 and self.near[k]:
            q = rng.choice(self.near[k])
            return [(k, near(self.x[q], 2 + reach / 2), near(self.y[q], 2 + reach / 2), rng.randrange(n))]
        q = rng.randrange(self.first, len(self.refs))
        if q == k or q in self.edge:
            return [(k, near(x, 2 * reach), near(y, 2 * reach), rng.randrange(n))]
        return [(k, self.x[q], self.y[q], j), (q, x, y, self.k[q])]

    def anneal(self, rng, steps: int, hot: float, cold=.03):
        """Changes are kept when they help, and less and less often when they don't. Overlaps cost more and more, until nothing is worth one."""
        x0, y0, x1, y1 = self.board.bounds
        size, best, keep = max(x1 - x0, y1 - y0), math.inf, None
        total = self.wire()
        for n in range(steps):
            part = n / steps
            heat = hot * (cold / hot) ** (part / .9) if part < .9 else 1e-9
            hard, loose = 3 * 40 ** part, CROWDED * min(1, 2 * part)
            new = self._step(rng, max(.05, size * .35 * (1 - part) ** 2.5))
            old = [(k, *self._spot(k)) for k, *_ in new]
            nets = self.on[new[0][0]] if len(new) == 1 else {*self.on[new[0][0]], *self.on[new[1][0]]}
            before = sum(map(self.length, nets))
            was = self._weigh(old, hard, loose)
            now = self._weigh(new, hard, loose)
            change = sum(map(self.length, nets)) - before
            if now + change - was > heat * -math.log(max(rng.random(), 1e-12)):
                for spot in old:
                    self.put(*spot)
                continue
            total += change
            if part > .6 and total < best:
                over, near = self.state()
                if over < 1e-6 and total + CROWDED * near < best:
                    best, keep = total + CROWDED * near, self._all()
        for spot in keep or ():
            self.put(*spot)

    def _weigh(self, some, hard, loose) -> float:
        """What the overlaps of these parts cost at these spots. They end up there."""
        for k, *_ in some:
            self._lift(k)
        total = 0.0
        for k, *spot in some:
            over, near = self.crowd(k, *spot)
            total += hard * (over + self.outside(k, *spot)) + loose * near
            self.put(k, *spot)
        return total

    def settle(self, rng):
        """Moves whatever still overlaps to the best free spot there is, the largest parts first."""
        x0, y0, x1, y1 = self.board.bounds
        fits = lambda k, *spot: self.outside(k, *spot) + self.crowd(k, *spot)[0] < 1e-6
        size = lambda k: (lambda a, b, c, d: (c - a) * (d - b))(*self.poses[k][0].keep)
        for k in sorted(range(self.first, len(self.refs)), key=size, reverse=True):
            spot, options = self._spot(k), []
            self._lift(k)
            for _ in range(0 if fits(k, *spot) else 6000):
                to = self._edge_spot(k, rng) if k in self.edge else (round(rng.uniform(x0, x1), 2), round(rng.uniform(y0, y1), 2), rng.randrange(len(self.poses[k])))
                if fits(k, *to):
                    self.put(k, *to)
                    options.append((sum(map(self.length, self.on[k])), to))
                    self._lift(k)
            self.put(k, *(min(options)[1] if options else spot))


# ---- the whole job

def bare(data: dict) -> dict:
    """The same board without copper."""
    return {**data, "pcb": {**data["pcb"], "tracks": {}, "vias": {}, "pours": []}}


def ratsnest(data: dict) -> float:
    """The straight lines that would join every net's pads, in mm: the total that a placement tries to make small."""
    return sum(math.dist(a.center, b.center) for _, a, b in Board(Circuit(bare(data))).missing())


def wrong(data: dict, refs=None) -> list[str]:
    """What keeps these parts from being built where they are: overlaps, and copper or bodies off the board or over a hole."""
    b = Board(Circuit(bare(data)))
    names = list(b.parts)
    mine = set(names if refs is None else refs)
    out = [f"{x} and {y} overlap" for i, x in enumerate(names) for y in names[i + 1:] if {x, y} & mine and b.clash(x, y)]
    out += [f"{r} is too close to the edge or a hole" for r in sorted({i.id.partition(".")[0] for i in b.items if b.edge_gap(i) < b.rules["edge"] - 1e-3} & mine)]
    for r in (r for r in names if r in mine and b.parts[r].court != (0, 0, 0, 0)):
        x0, y0, x1, y1 = b.court(r)
        if any(x0 < x + s and x1 > x - s and y0 < y + s and y1 > y - s for h in b.holes for (x, y), s in [(h["at"], h["d"] / 2 + ROOM)]):
            out.append(f"{r} sits over a mounting hole")
    return out


def routed(data: dict) -> tuple[float, list[str]]:
    """How much of the board the autorouter can join from nothing, as a share of the links needed, and the nets it leaves open."""
    d = Design.from_data({**data, "pcb": {**data["pcb"], "tracks": {}, "vias": {}}})
    need = len(Board(Circuit(d.data)).missing())
    left = d._one({"do": "autoroute"}, 0)["unfinished"]
    return 1 - len(Board(Circuit(d.data)).missing()) / need if need else 1.0, left


def _judged(data, movers, route) -> dict:
    bad = wrong(data, movers)
    share, left = routed(data) if route and not bad else (0.0, [])
    return {"wrong": bad, "wire_mm": ratsnest(data), "routed": share, "open": left}


def attempt(data: dict, movers: list[str], edge: list[str], both_sides: bool, seed: int, now: bool, steps: int, route: bool) -> dict:
    """One placement, from the parts as they are or from nothing. The same seed gives the same one."""
    rng, floor = random.Random(seed), Floor(data, movers, edge, both_sides)
    floor.begin(rng, now)
    x0, y0, x1, y1 = floor.board.bounds
    floor.anneal(rng, steps, max(x1 - x0, y1 - y0) * (.03 if now else .3))
    if floor.state()[0] > 1e-6:
        floor.settle(rng)
    d = Design.from_data(data)
    put_parts(d, floor.spots())
    return {"parts": floor.spots(), "cost": floor.cost(), **_judged(d.data, movers, route)}


def chosen(data: dict, refs, fixed, edge) -> tuple[list[str], list[str]]:
    """The parts to move and the ones to keep at an edge, from what was asked for."""
    if not data["pcb"].get("outline"):
        raise CommandError("make a board first with set_board")
    ckt = Circuit(data)
    on, can = [r for r in data["pcb"].get("placement", {}) if r in ckt.symbols], belongs(ckt)
    want = list(dict.fromkeys([*on, *can] if refs == "all" else refs or on or can))
    for r in [*want, *fixed, *(edge if edge != "connectors" else ())]:
        get(ckt.symbols, r, "symbol")
    if lost := [r for r in want if r not in on and r not in can]:
        raise CommandError(f"{', '.join(lost)} can't go on the board: no footprint, or kept off it")
    if lost := [r for r in fixed if r not in on]:
        raise CommandError(f"{', '.join(lost)} can't stay fixed without being on the board; place it first")
    movers = [r for r in want if r not in fixed and (fp := _shape(ckt, r)) and fp.court != (0, 0, 0, 0)]      # a shield's headers can only go in one place
    if not movers:
        raise CommandError("there are no parts to place")
    return movers, [r for r in movers if (ckt.devices[r].category == "Connector" if edge == "connectors" else r in edge)]


def plan(data: dict, refs: list[str] | str | None = None, fixed=(), edge: list[str] | str = (), both_sides=False, seed: int = 0, tries: int = 4, route=True, fresh=False,
         effort: float = 1.0, processes: int = 4, python: str | None = None) -> dict:
    """Works out where parts should go, without changing the design, and gives the command that puts them there.

    refs: the parts to place; "all" for every part that belongs on the board; left out, those on it now, or all when it is empty. The others stay and are worked around.
    fixed: parts that stay where they are. edge: parts to keep against the board's edge, or "connectors". both_sides: surface-mount parts may also go underneath.
    route: lets the autorouter try each placement, and takes the one it can finish. fresh: ignores where the parts are now; otherwise the result is never worse than that.
    The same seed gives the same result, however many processes share the work. python: the program to start them with, when this runs inside Blender."""
    movers, edges = chosen(data, refs, fixed, edge)
    floor = Floor(data, movers, edges, both_sides)
    start = not fresh and all(r in floor.board.placement for r in movers)
    steps = int(min(20000 + 5000 * len(movers), 300000) * effort)
    jobs = [dict(movers=movers, edge=edges, both_sides=both_sides, seed=seed * 1000 + k, now=start and k == 0, steps=steps, route=route) for k in range(max(tries, 1))]
    if python is None and Path(sys.executable).stem.lower().startswith("python"):
        python = sys.executable
    if python is None or min(processes, len(jobs)) < 2:
        got = [attempt(copy.deepcopy(data), **j) for j in jobs]
    else:
        with ThreadPoolExecutor(min(processes, len(jobs))) as pool:
            got = list(pool.map(lambda j: _aside(data, j, python), jobs))
    good, before = [g for g in got if not g["wrong"]], None
    if start:
        plain = Floor(data, movers, (), both_sides)
        plain.begin(random.Random(0), True)
        before = {**_judged(data, movers, route), "cost": plain.cost(), "parts": {}}
        if not before["wrong"] and not edges:
            good.append(before)
    if not good:
        need = sum((c[2] - c[0]) * (c[3] - c[1]) for c in (_shape(floor.ckt, r).court for r in movers))
        raise CommandError(f"no way was found to fit these {len(movers)} parts: {got[0]['wrong'][0]}. Their courtyards take {need:.0f} mm², and the board has {floor.area:.0f} mm² on a side. "
                           f"Make the board larger{'' if both_sides else ', allow both sides'}, or leave some parts off")
    best = min(good, key=lambda g: (round(1 - g["routed"], 4), g["cost"]))
    now = {r: {"at": p["at"], "rot": p.get("rot", 0), "side": p.get("side", "top")} for r, p in floor.board.placement.items()}
    parts = {r: s for r, s in best["parts"].items() if s != now.get(r)}
    said = lambda g: {"wire_mm": round(g["wire_mm"], 1), **({"routed_percent": round(100 * g["routed"], 1), "unfinished": g["open"]} if route else {}), **({"wrong": g["wrong"]} if g["wrong"] else {})}
    return {"commands": [{"do": "place_parts", "parts": parts}] if parts else [], "moved": len(parts), "after": said(best), **({"before": said(before)} if before else {}),
            "decoupling": floor.beside, "tried": len(got), "fitted": sum(not g["wrong"] for g in got)}


def _aside(data, job, python) -> dict:
    """One attempt in a process of its own."""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2]), "PYTHONIOENCODING": "utf-8", "OPENBLAS_NUM_THREADS": "1"}
    done = subprocess.run([python, "-m", "atlas.elec.place"], input=json.dumps({"data": data, "job": job}), capture_output=True, env=env, encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        told = json.loads(done.stdout.splitlines()[-1])
    except (IndexError, ValueError):
        raise CommandError(f"the placement stopped by itself. {(done.stderr.strip().splitlines() or [''])[-1]}") from None
    if "refused" in told:
        raise CommandError(told["refused"])
    return told


def main():
    job = json.load(sys.stdin)
    try:
        said = attempt(Design.from_data(job["data"]).data, **job["job"])
    except CommandError as e:
        said = {"refused": str(e)}
    print(json.dumps(said, default=float), flush=True)


if __name__ == "__main__":
    main()
