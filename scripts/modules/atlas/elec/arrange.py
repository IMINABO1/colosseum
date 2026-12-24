"""Tidies a schematic: parts close to what they connect to, straight wires, grounds down, power up. No connection changes.

It works like a person with sticky notes. First it sets the parts down one at a time, each where it fits best next
to the ones already there. Then it nudges, turns and swaps them for as long as that helps. It does this from scratch
and also from the layout as it stands, draws the wires of both, and keeps whichever is neatest.
"""
from __future__ import annotations

import copy
import math
import random
from collections import defaultdict

from ..doc import CommandError, Design, command, get
from .circuit import DIRS, Circuit, _kind_of, rotate
from .library import value_text

GAP = 1.0
Box = tuple[float, float, float, float]


def _hits(a: Box, b: Box, gap=0.0) -> float:
    """How deep two boxes overlap."""
    x, y = min(a[2], b[2]) - max(a[0], b[0]) + gap, min(a[3], b[3]) - max(a[1], b[1]) + gap
    return min(x, y) if x > 1e-9 and y > 1e-9 else 0.0


def _join(boxes) -> Box:
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


class Pose:
    """A part turned one way: where its pins, body, text and the flags on its pins are, measured from its centre."""

    def __init__(self, rot, mirror, pins, core, soft, flags, fault):
        self.rot, self.mirror, self.pins, self.core, self.soft, self.flags, self.fault = rot, mirror, pins, core, soft, flags, fault
        self.all = _join([core, *soft])


def _flag_box(kind, net, x, y, rot) -> Box:
    if kind == "signal":
        w = len(net) * .5 + 1.1
        pts = [rotate(*p, rot) for p in ((0, -.45), (w, .45))]
    else:
        wide = max(.8, len(net) * .2)
        pts = [rotate(*p, rot) for p in (((-wide, -1.85), (wide, 0)) if kind == "ground" else ((-wide, 0), (wide, 1.55)))]
    (a, b), (c, d) = pts
    return x + min(a, c), y + min(b, d), x + max(a, c), y + max(b, d)


class Layout:
    def __init__(self, ckt: Circuit, movers: set[str]):
        """movers: the symbols, labels and junctions that may move. Everything else stays, and is worked around."""
        self.ckt, c = ckt, ckt.c
        ends = defaultdict(list)
        for w in c["wires"].values():
            ends[w["from"]].append(w["to"])
            ends[w["to"]].append(w["from"])
        self.wires_on = defaultdict(int, {e: len(v) for e, v in ends.items()})
        self.flag_of = {}                    # a label with one wire, to a pin, travels with that pin's part
        for lid in c["labels"]:
            if len(ends[lid]) == 1 and "." in ends[lid][0]:
                self.flag_of[lid] = ends[lid][0]
        self.flags = defaultdict(list)
        for lid, pin in self.flag_of.items():
            self.flags[pin.partition(".")[0]].append((lid, pin))
        self.nodes = [r for r, d in ckt.devices.items() if d] + [x for x in (*c["labels"], *c["junctions"]) if x not in self.flag_of]
        self.free = [n for n in self.nodes if n in movers]
        used = {e for e in ends if "." in e}
        self.poses = {n: self._poses(n, used, n in movers) for n in self.nodes}
        self.edges, self.on = [], defaultdict(list)
        for w in c["wires"].values():
            a, b = w["from"], w["to"]
            if a in self.flag_of or b in self.flag_of:
                continue
            ends_ = [(e.partition(".")[0], e) if "." in e else (e, e) for e in (a, b)]
            if any(n not in self.poses for n, _ in ends_):
                continue
            for n in {n for n, _ in ends_}:
                self.on[n].append(len(self.edges))
            self.edges.append((*ends_[0], *ends_[1], ckt.net_of[a]))
        self.source = {r for r, d in ckt.devices.items() if d and d.category == "Source"}
        self.at: dict[str, tuple[int, int]] = {}
        self.pose: dict[str, Pose] = {}
        self.lines: dict[int, list] = {}
        for n in self.nodes:
            if n not in movers:
                self.put(n, tuple((c["symbols"].get(n) or c["labels"].get(n) or c["junctions"].get(n))["at"]), self.poses[n][0])

    # -- the shapes

    def _poses(self, n, used, moves) -> list[Pose]:
        c = self.ckt.c
        if n in c["junctions"]:
            return [Pose(0, False, {n: (0, 0, 0, 0)}, (-.3, -.3, .3, .3), [], {}, 0)]
        if n in c["labels"]:
            lab, out = c["labels"][n], []
            dx, dy = {"ground": (0, 1), "power": (0, -1)}.get(lab["kind"], (-1, 0))
            for rot in dict.fromkeys((lab.get("rot", 0), *((0, 180, 90, 270) if lab["kind"] == "signal" else (0,)))) if moves else (lab.get("rot", 0),):
                out.append(Pose(rot, False, {n: (0, 0, *rotate(dx, dy, rot))}, _flag_box(lab["kind"], lab["net"], 0, 0, rot), [], {}, 2 if rot % 180 else 0))
            return out
        s, dev = self.ckt.symbols[n], self.ckt.devices[n]
        now = (s.get("rot", 0), bool(s.get("mirror", False)))
        boxy = len(dev.art) == 1 and dev.art[0][0] == "poly"
        if not moves:
            ways = [now]
        elif len(dev.pins) == 2:
            ways = [now, (0, False), (90, False), (180, False), (270, False)]
        else:
            ways = [(0, now[1]), (0, not now[1])] if boxy else [now, (0, False), (0, True)]        # a chip on its side is hard to read
        return [self._turned(n, s, dev, rot, mirror, used, boxy, moves) for rot, mirror in dict.fromkeys(ways)]

    def _turned(self, n, s, dev, rot, mirror, used, boxy, moves) -> Pose:
        pins, fault = {}, (5 if mirror and len(dev.pins) > 2 else 0) + (4 if boxy and rot else 0)
        for p in dev.pins:
            ep = f"{n}.{p.name}"
            x, y = rotate(p.x, p.y, rot, mirror)
            dx, dy = rotate(*DIRS[p.out], rot, mirror)
            pins[ep] = (round(x), round(y), round(dx), round(dy))
            if len(dev.pins) == 2 or not boxy:
                net = self.ckt.net_of.get(ep, "")
                low = _kind_of(net) == "ground" or p.type == "ground" or dev.category == "Source" and p is dev.pins[-1]
                high = _kind_of(net) == "power" or p.type == "power_out"
                if ep in used and (low or high) and low != high:
                    fault += 1.5 * (1 + dy) if low else 1.5 * (1 - dy)
        x0, y0, x1, y1 = dev.body
        corners = [rotate(*q, rot, mirror) for q in ((x0, y0), (x1, y1))]
        body = (min(q[0] for q in corners), min(q[1] for q in corners), max(q[0] for q in corners), max(q[1] for q in corners))
        core = _join([body, *((x, y, x, y) for x, y, _, _ in pins.values())])
        val = value_text(dev, s)
        upright, wide = any(dy for _, _, _, dy in pins.values()), max(len(n) * .5, len(val) * .4)
        if upright and boxy and len(dev.pins) > 2:
            text = [(body[0], body[3], body[0] + len(n) * .5, body[3] + 1.1), (body[2] - len(val) * .4, body[1] - 1, body[2], body[1])]
        elif upright:
            mid = (body[1] + body[3]) / 2
            text = [(body[2], mid - .9, body[2] + .5 + wide, mid + .9)]
        else:
            mid = (body[0] + body[2]) / 2
            text = [(mid - wide / 2, body[1] - 1, mid + wide / 2, body[3] + 1.1)]
        flags, soft = {}, list(text)
        shared = self.wires_on
        for lid, pin in sorted(self.flags.get(n, ()), key=lambda f: (-pins[f[1]][1], pins[f[1]][0])):
            x, y, dx, dy = pins[pin]
            lab = self.ckt.c["labels"][lid]
            if not moves:
                ax, ay = s["at"]
                spots = [(lab["at"][0] - ax, lab["at"][1] - ay, lab.get("rot", 0))]
            elif lab["kind"] == "signal":
                turn = {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}
                spots = [(x + dx * k, y + dy * k, turn[dx, dy]) for k in (1, 2, 3)]
                if shared[pin] > 1:         # the other wire leaves straight ahead, so step aside
                    spots = [(x + dx + side * dy, y + dy + side * dx, turn[side * dy, side * dx]) for side in (1, -1)] + spots
            else:
                way = -1 if lab["kind"] == "ground" else 1
                spots = [(x, y + way * k, 0) for k in (1, 2)] if dy == way else [(x + dx * k, y + way * q, 0) for k in range(1, 10) for q in (1, 2)] if dy == 0 else [(x + 2 * k, y, 0) for k in (1, -1)]
            stubs = [(px + min(0, ddx * 2), py + min(0, ddy * 2), px + max(0, ddx * 2), py + max(0, ddy * 2)) for q, (px, py, ddx, ddy) in pins.items() if shared[q] > (q == pin)]
            boxes = [_flag_box(lab["kind"], lab["net"], *spot) for spot in spots]
            clash = [sum(_hits(b, o, .2) for o in [core, *soft, *stubs]) for b in boxes]
            k = min(range(len(spots)), key=lambda i: (clash[i], i))
            flags[lid] = spots[k]
            soft.append(boxes[k])
            fault += clash[k] * 3
        return Pose(rot, mirror, pins, core, soft, flags, fault)

    # -- where things are

    def put(self, n, at, pose):
        self.at[n], self.pose[n] = at, pose
        for e in self.on[n]:
            self.lines.pop(e, None)

    def take(self, n):
        del self.at[n], self.pose[n]
        for e in self.on[n]:
            self.lines.pop(e, None)

    def _end(self, n, ep):
        (x, y), (px, py, dx, dy) = self.at[n], self.pose[n].pins[ep]
        return x + px, y + py, dx, dy

    def line(self, e):
        """The wire as it will roughly be drawn, and what is wrong with it."""
        if e not in self.lines:
            a, ea, b, eb, net = self.edges[e]
            if a not in self.at or b not in self.at:
                return None
            (ax, ay, adx, ady), (bx, by, bdx, bdy) = self._end(a, ea), self._end(b, eb)
            dx, dy = bx - ax, by - ay
            long, cost = abs(dx) + abs(dy), 0.0
            for d in ([dx * adx + dy * ady] if adx or ady else []) + ([-dx * bdx - dy * bdy] if bdx or bdy else []):
                cost += 6 if d < 0 else 3 if d == 0 else 0
            cost += long + (1.5 if dx and dy else 0) + (8 if long == 0 else 3 if long == 1 else 0)
            if not dx or not dy:
                segs = [(ax, ay, bx, by)]
            elif adx or not ady and bdy:
                segs = [(ax, ay, bx, ay), (bx, ay, bx, by)]
            else:
                segs = [(ax, ay, ax, by), (ax, by, bx, by)]
            self.lines[e] = cost, [(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)) for x0, y0, x1, y1 in segs], net
        return self.lines[e]

    def _boxes(self, n):
        x, y = self.at[n]
        p = self.pose[n]
        move = lambda b: (b[0] + x, b[1] + y, b[2] + x, b[3] + y)
        return move(p.all), move(p.core), [move(b) for b in p.soft]

    def cost(self, some: tuple, enough=math.inf) -> float:
        """What is wrong with these parts where they are now: their wires, overlaps and crossings."""
        total, touched, mean = 0.0, {e for n in some for e in self.on[n]}, len(self.source) / max(len(self.nodes), 1)
        for n in some:
            total += self.pose[n].fault + .25 * self.at[n][0] * ((n in self.source) - mean)       # power comes in from the left
        mine = [(e, got) for e in touched if (got := self.line(e))]
        total += sum(got[0] for _, got in mine)
        shapes = {n: self._boxes(n) for n in self.at}
        done = set()
        for n in some:
            done.add(n)
            whole, core, soft = shapes[n]
            for m, (whole2, core2, soft2) in shapes.items():
                if m in done or not _hits(whole, whole2, GAP):
                    continue
                if deep := _hits(core, core2, GAP):
                    total += 10 + 4 * deep
                for box in soft2:
                    if deep := _hits(core, box):
                        total += 5 + 2 * deep
                for box in soft:
                    for other in (core2, *soft2):
                        if deep := _hits(box, other):
                            total += 5 + 2 * deep
        if total > enough:
            return total
        lines = [(e, got) for e in range(len(self.edges)) if (got := self.line(e))]
        for e, (_, segs, net) in mine:
            for x0, y0, x1, y1 in segs:
                for whole, core, soft in shapes.values():
                    if x0 >= whole[2] or x1 <= whole[0] or y0 >= whole[3] or y1 <= whole[1]:
                        continue
                    if x0 < core[2] - .2 and x1 > core[0] + .2 and y0 < core[3] - .2 and y1 > core[1] + .2:
                        total += 6
                    for b in soft:
                        if x0 < b[2] - .1 and x1 > b[0] + .1 and y0 < b[3] - .1 and y1 > b[1] + .1:
                            total += 2
                for f, (_, others, net2) in lines:
                    if net2 == net or f in touched and f < e:
                        continue
                    for a0, b0, a1, b1 in others:
                        if x0 <= a1 and x1 >= a0 and y0 <= b1 and y1 >= b0:
                            total += 8 if (y0 == y1) == (b0 == b1) else 2.5
        for n in some:
            whole, core, soft = shapes[n]
            for e, (_, segs, _) in lines:
                if e not in touched:
                    for x0, y0, x1, y1 in segs:
                        if x0 < core[2] - .2 and x1 > core[0] + .2 and y0 < core[3] - .2 and y1 > core[1] + .2:
                            total += 6
                        total += 2 * sum(x0 < b[2] - .1 and x1 > b[0] + .1 and y0 < b[3] - .1 and y1 > b[1] + .1 for b in soft)
        return total

    # -- moving things about

    def _beside(self, n, e, pose, far, aside=0):
        """Where n goes to put its end of a wire straight in front of the other end."""
        a, ea, b, eb, _ = self.edges[e]
        mine, m, theirs = (ea, b, eb) if a == n else (eb, a, ea)
        if m not in self.at or m == n:
            return None
        x, y, dx, dy = self._end(m, theirs)
        px, py, qx, qy = pose.pins[mine]
        if not dx and not dy:
            dx, dy = (-qx, -qy) if qx or qy else (1, 0)
        return x + dx * far - px - dy * aside, y + dy * far - py + dx * aside

    def build(self, start: str):
        """Set the parts down one by one, nearest neighbours first."""
        if not self.at:
            self.put(start, (0, 0), min(self.poses[start], key=lambda p: p.fault))
        waiting = [n for n in self.free if n not in self.at]
        while waiting:
            links = lambda n: sum(self.edges[e][0] in self.at or self.edges[e][2] in self.at for e in self.on[n])
            n = max(waiting, key=lambda n: (links(n) > 0, links(n) / max(len(self.on[n]), 1), len(self.on[n])))
            waiting.remove(n)
            tries = {}
            for pose in self.poses[n]:
                for e in self.on[n]:
                    for far in (2, 3, 4, 6, 9, 13):
                        for aside in (0, 3, -3, 6, -6):
                            if at := self._beside(n, e, pose, far, aside):
                                tries[at, id(pose)] = pose
            if not tries:
                x1 = max((self._boxes(m)[0][2] for m in self.at), default=0)
                tries = {((math.ceil(x1 - p.all[0] + 3), 0), id(p)): p for p in self.poses[n]}
            best = (math.inf, None, None)
            for (at, _), pose in tries.items():
                self.put(n, at, pose)
                c = self.cost((n,), best[0])
                if c < best[0]:
                    best = c, at, pose
            self.put(n, best[1], best[2])

    def improve(self, rng: random.Random, steps: int, hot=6.0):
        """Try small changes. Early on also keep some that make it worse, so it can get out of a corner."""
        free = [n for n in self.free if n in self.at]
        if not free:
            return
        now, best = 0.0, 0.0
        keep = {n: (self.at[n], self.pose[n]) for n in free}
        for k in range(steps):
            heat, n = hot * (1 - k / steps) ** 2 + .05, rng.choice(free)
            at, pose, roll, some = self.at[n], self.pose[n], rng.random(), (n,)
            old = {n: (at, pose)}
            if roll < .12 and len(free) > 1:
                m = rng.choice([q for q in free if q != n])
                some, old[m] = (n, m), (self.at[m], self.pose[m])
                new = {n: (self.at[m], pose), m: (at, self.pose[m])}
            elif roll < .5 and self.on[n]:
                turned = rng.choice(self.poses[n]) if rng.random() < .4 else pose
                spot = self._beside(n, rng.choice(self.on[n]), turned, rng.choice((2, 3, 4, 5, 7)), rng.choice((0, 0, 0, 2, -2)))
                new = {n: (spot or at, turned)}
            elif roll < .62 and len(self.poses[n]) > 1:
                new = {n: (at, rng.choice(self.poses[n]))}
            else:
                r = max(1, round(6 * (1 - k / steps)))
                new = {n: ((at[0] + rng.randint(-r, r), at[1] + rng.randint(-r, r)), pose)}
            if new == old:
                continue
            before = self.cost(some)
            for q, spot in new.items():
                self.put(q, *spot)
            most = before - heat * math.log(max(rng.random(), 1e-12))
            after = self.cost(some, most)
            if after <= most:
                now += after - before
                if now < best - 1e-9:
                    best, keep = now, {q: (self.at[q], self.pose[q]) for q in free}
            else:
                for q, spot in old.items():
                    self.put(q, *spot)
        for q, spot in keep.items():
            self.put(q, *spot)

    def snapshot(self) -> dict:
        return {n: (self.at[n], self.pose[n]) for n in self.free}


# ---- judging the drawn result

def _apply(data: dict, lay: Layout, spots: dict) -> dict:
    """A copy of the design with its circuit redrawn. Wires that touch a moved thing find their own way again."""
    out = {**data, "circuit": copy.deepcopy(data["circuit"])}
    c, moved = out["circuit"], set()
    for n, (at, pose) in spots.items():
        if n in c["symbols"]:
            s = c["symbols"][n]
            if (tuple(s["at"]), s.get("rot", 0), bool(s.get("mirror", False))) != (at, pose.rot, pose.mirror):
                moved.add(n)
            s.update(at=[int(at[0]), int(at[1])], rot=pose.rot, mirror=pose.mirror)
            for lid, (x, y, rot) in pose.flags.items():
                c["labels"][lid].update(at=[int(at[0] + x), int(at[1] + y)], rot=rot)
                moved.add(lid)
        else:
            item = c["labels"].get(n) or c["junctions"][n]
            item["at"] = [int(at[0]), int(at[1])]
            if n in c["labels"]:
                item["rot"] = pose.rot
            moved.add(n)
    for w in c["wires"].values():
        if any(e.partition(".")[0] in moved for e in (w["from"], w["to"])):
            w.pop("via", None)
    return out


def mess(data: dict) -> float:
    """How untidy a schematic looks, with its wires really drawn: length, corners, crossings, overlaps, and wires through parts."""
    ckt = Circuit(data)
    lay = Layout(ckt, set())
    total = sum(p.fault for p in lay.pose.values())
    if lay.source and len(lay.source) < len(lay.nodes):
        middle = lambda some: sum(lay.at[n][0] for n in some) / len(some)
        total += .5 * max(middle(lay.source) - middle([n for n in lay.nodes if n not in lay.source]), 0)
    shapes = [(n, lay._boxes(n)) for n in lay.nodes]
    for i, (_, (whole, core, soft)) in enumerate(shapes):
        for _, (whole2, core2, soft2) in shapes[i + 1:]:
            if _hits(whole, whole2, GAP):
                total += 15 * bool(_hits(core, core2)) + 4 * bool(_hits(core, core2, GAP - .01)) + 8 * sum(bool(_hits(a, b)) for a in (core, *soft) for b in (core2, *soft2) if (a, b) != (core, core2))
    segs = []
    for wid, pts in ckt.routes().items():
        w = ckt.c["wires"][wid]
        net = ckt.net_of[w["from"]]
        total += 3 * max(len(pts) - 2, 0) * (.3 if w["from"] in lay.flag_of or w["to"] in lay.flag_of else 1)
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            total += abs(ax - bx) + abs(ay - by)
            segs.append((min(ax, bx), min(ay, by), max(ax, bx), max(ay, by), net))
    for i, (x0, y0, x1, y1, net) in enumerate(segs):
        for a0, b0, a1, b1, net2 in segs[i + 1:]:
            if net != net2 and x0 <= a1 and x1 >= a0 and y0 <= b1 and y1 >= b0:
                total += 25 if (y0 == y1) == (b0 == b1) else 6
        for _, (_, core, soft) in shapes:
            total += 15 * (x0 < core[2] - .2 and x1 > core[0] + .2 and y0 < core[3] - .2 and y1 > core[1] + .2)
            total += 3 * sum(x0 < b[2] - .1 and x1 > b[0] + .1 and y0 < b[3] - .1 and y1 > b[1] + .1 for b in soft)
    return total


# ---- the whole job

def _groups(lay: Layout) -> list[list[str]]:
    """Parts joined by drawn wires. Groups that only share a net name are drawn apart."""
    left, out = list(lay.nodes), []
    while left:
        group, todo = [], [left[0]]
        while todo:
            n = todo.pop()
            if n in left:
                left.remove(n)
                group.append(n)
                todo += [m for e in lay.on[n] for m in (lay.edges[e][0], lay.edges[e][2])]
        out.append(group)
    return out


def _part_of(data, group) -> dict:
    """The design with only these things on the sheet."""
    c, keep = data["circuit"], set(group)
    inside = lambda e: e.partition(".")[0] in keep
    wires = {k: w for k, w in c["wires"].items() if inside(w["from"]) or inside(w["to"])}
    ends = {e for w in wires.values() for e in (w["from"], w["to"])}
    return {**data, "circuit": {**c, "symbols": {k: v for k, v in c["symbols"].items() if k in keep}, "wires": wires,
                                "labels": {k: v for k, v in c["labels"].items() if k in keep | ends}, "junctions": {k: v for k, v in c["junctions"].items() if k in keep}}}


def _best(data, movers) -> tuple[dict, Layout]:
    """The neatest of: as it is now, that one improved, and a few built from nothing."""
    ckt = Circuit(data)
    lay, c = Layout(ckt, movers), ckt.c
    size = len(lay.free)
    steps = min(600 * size, 12000)
    options = [(mess(data), {}, lay)]
    for seed in range(5 if size <= 100 else 3):
        lay = Layout(ckt, movers)
        if seed:
            first = sorted(lay.free, key=lambda n: (-len(lay.on[n]), n not in lay.source))
            lay.build(first[(seed - 1) % min(len(first), 2)])
        else:
            for n in lay.free:
                s = c["symbols"].get(n) or c["labels"].get(n) or c["junctions"][n]
                lay.put(n, tuple(s["at"]), lay.poses[n][0])
        lay.improve(random.Random(seed), steps, 6.0 if seed else 4.0)
        spots = lay.snapshot()
        options.append((mess(_apply(data, lay, spots)), spots, lay))
    _, spots, lay = min(options, key=lambda o: o[0])
    return spots, lay


def tidy(data: dict, refs: list[str] | None = None) -> dict:
    """The design with its schematic arranged: all of it, or only the named parts."""
    everything = Layout(Circuit(data), set())
    if refs:
        chosen = set(refs)
        around = defaultdict(set)
        for a, _, b, _, _ in everything.edges:
            around[a].add(b)
            around[b].add(a)
        for n in everything.nodes:
            if n not in data["circuit"]["symbols"] and around[n] and around[n] <= chosen:
                chosen.add(n)
        spots, lay = _best(data, chosen)
        return _apply(data, lay, spots)
    done = []
    for group in _groups(everything):
        part = _part_of(data, group)
        spots, lay = _best(part, set(group))
        part = _apply(part, lay, spots)
        shown = Layout(Circuit(part), set())
        box = _join([shown._boxes(n)[0] for n in shown.nodes] + [(p[0], p[1], p[0], p[1]) for pts in shown.ckt.routes().values() for p in pts])
        done.append((not any(n in everything.source for n in group), -len(group), part, box))
    done.sort(key=lambda g: g[:2])
    out = {**data, "circuit": copy.deepcopy(data["circuit"])}
    if not done:
        return out
    wide = max(max(b[2] - b[0] for *_, b in done), 1.6 * math.sqrt(sum((b[2] - b[0] + 5) * (b[3] - b[1] + 5) for *_, b in done)))
    x = y = tall = 0.0
    for *_, part, (x0, y0, x1, y1) in done:
        if x and x + x1 - x0 > wide:
            x, y, tall = 0.0, y - tall - 4, 0.0
        dx, dy = math.ceil(x - x0), math.floor(y - y1)
        for kind in ("symbols", "labels", "junctions"):
            for k, item in part["circuit"][kind].items():
                out["circuit"][kind][k] = {**item, "at": [item["at"][0] + dx, item["at"][1] + dy]}
        for k, w in part["circuit"]["wires"].items():
            out["circuit"]["wires"][k] = {**w, **({"via": [[a + dx, b + dy] for a, b in w["via"]]} if w.get("via") else {})}
        x, tall = x + x1 - x0 + 5, max(tall, y1 - y0)
    return out if _spread(out) < .85 * _spread(data) else {**data, "circuit": copy.deepcopy(data["circuit"])}     # leave a sheet that is already neat


def _spread(data) -> float:
    lay = Layout(Circuit(data), set())
    box = _join([lay._boxes(n)[0] for n in lay.nodes])
    return mess(data) + 2 * (box[2] - box[0] + box[3] - box[1])


def moves(data: dict, refs: list[str] | None = None) -> list[dict]:
    """The commands that arrange a schematic, for doing the thinking away from the screen."""
    old, new, out = data["circuit"], tidy(data, refs)["circuit"], []
    for k, s in new["symbols"].items():
        if s != old["symbols"][k]:
            out.append({"do": "move_symbol", "ref": k, "at": s["at"], "rot": s.get("rot", 0), "mirror": s.get("mirror", False)})
    for kind in ("labels", "junctions"):
        for k, item in new[kind].items():
            if item != old[kind][k]:
                out.append({"do": "move_label", "id": k, "at": item["at"], **({"rot": item["rot"]} if "rot" in item else {})})
    return out + [{"do": "set_wire", "wire": k, "via": w["via"]} for k, w in new["wires"].items() if out and w.get("via")]


@command
def arrange(d: Design, refs: list | None = None):
    """Tidy the schematic: moves and turns parts so wires are short and straight, and changes no connection.
    refs: only these parts, such as ["R1", "C2"]; leave it out for the whole sheet."""
    c = d.data["circuit"]
    for r in refs or ():
        get(c["symbols"], r, "symbol")
    if refs is not None and not refs:
        raise CommandError("name the parts to arrange, or leave refs out for the whole sheet")
    before = {k: copy.deepcopy(c[k]) for k in ("symbols", "labels", "junctions")}
    after = tidy(d.data, refs)["circuit"]
    for k in ("symbols", "labels", "junctions", "wires"):
        c[k] = after[k]
    return {"moved": sum(before[k][i] != c[k][i] for k in before for i in before[k])}
