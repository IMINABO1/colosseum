"""How much current each track carries, from the copper that is really there."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np

OHM_MM = 1.72e-5
MAX_CASES = 16


def entries(ckt, dc, board) -> dict[str, list[dict[str, float]]]:
    """For each net, the current entering its copper at each pad (into the copper is positive).

    Parts that aren't on the board feed it through the nearest connector in the schematic. Where two connectors
    are equally near, each choice is a separate case and the worst one counts."""
    out = {}
    for net in ckt.nets:
        pins = ckt.pins_on(net)
        here = [p for p in pins if p.partition(".")[0] in board.parts]
        if not here:
            continue
        base = {p: -dc.pin_amps.get(p, 0.0) for p in here}
        doors = [p for p in here if ckt.devices[p.partition(".")[0]].category == "Connector"] or here
        away, choices = [], []
        for p in pins:
            amps = -dc.pin_amps.get(p, 0.0)
            if p in base or abs(amps) < 1e-9:
                continue
            hops = {q: len(ckt.path(p, q)) for q in doors}
            away.append(amps)
            choices.append([q for q in doors if hops[q] == min(hops.values())])
        cases = []
        for pick in itertools.islice(itertools.product(*choices), MAX_CASES):
            case = dict(base)
            for amps, door in zip(away, pick):
                case[door] += amps
            cases.append(case)
        out[net] = cases
    return out


def total(cases: list[dict[str, float]]) -> float:
    """The most that can flow through one place on the net: everything that enters it."""
    return max((sum(a for a in case.values() if a > 0) for case in cases), default=0.0)


def track_amps(ckt, dc, board) -> dict[str, float]:
    """The largest current in any stretch of each track."""
    out: dict[str, float] = defaultdict(float)
    for net, cases in entries(ckt, dc, board).items():
        if total(cases) > 1e-6:
            for tid, amps in _net_tracks(board, net, cases).items():
                out[tid] = max(out[tid], amps)
    return dict(out)


def _along(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    return 0.0 if l2 == 0 else min(max(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2, 0.0), 1.0)


def _at(seg, t):
    (a, b) = seg.pts
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _meeting(s, o):
    """Where two segments come closest, as a fraction along each."""
    (a, b), (c, d) = s.pts, o.pts
    r, q = (b[0] - a[0], b[1] - a[1]), (d[0] - c[0], d[1] - c[1])
    cross = r[0] * q[1] - r[1] * q[0]
    if abs(cross) > 1e-12:
        t = ((c[0] - a[0]) * q[1] - (c[1] - a[1]) * q[0]) / cross
        u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / cross
        if 0 <= t <= 1 and 0 <= u <= 1:
            return t, u
    tries = [(t, _along(_at(s, t), c, d)) for t in (0.0, 1.0)] + [(_along(_at(o, u), a, b), u) for u in (0.0, 1.0)]
    return min(tries, key=lambda tu: math.dist(_at(s, tu[0]), _at(o, tu[1])))


def touching(items, key):
    """Where the pieces of one net touch. For every track, the places along it that something joins, each with its node (i, t); and the pairs of nodes that are one.
    key(j, layer) names the node of a pad or via."""
    from .board import _boxes, distance
    stops: dict[int, list] = {i: [(0.0, (i, 0.0)), (1.0, (i, 1.0))] for i, it in enumerate(items) if it.kind == "track"}
    joins = []

    def spot(i, t):
        stops[i].append((t, (i, t)))
        return i, t

    for i, a in enumerate(items):
        for j in range(i + 1, len(items)):
            b = items[j]
            both = [z for z in a.layers if z in b.layers]
            if not both or not _boxes(a.box, b.box, .01) or distance(a, b) > .001:
                continue
            if i in stops and j in stops:
                t, u = _meeting(a, b)
                joins.append((spot(i, t), spot(j, u)))
            elif i in stops:
                joins.append((spot(i, _along(b.center, *a.pts)), key(j, both[0])))
            elif j in stops:
                joins.append((spot(j, _along(a.center, *b.pts)), key(i, both[0])))
            else:
                joins += [(key(i, z), key(j, z)) for z in both]
    return stops, joins


def _net_tracks(board, net, cases):
    items = [i for i in board.items if i.net == net]
    parent: dict = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a, b):
        parent[find(b)] = find(a)

    key = [("pad", it.id) if it.kind == "pad" else ("item", i) for i, it in enumerate(items)]
    stops, joins = touching(items, lambda j, layer: key[j])
    for a, b in joins:
        join(a, b)
    for layer, (pour_net, _, pieces) in board.pours.items():
        if pour_net != net:
            continue
        for i, it in enumerate(items):
            if layer not in it.layers:
                continue
            ends = [((i, t), type(it)(it.id, net, it.layers, [_at(it, t)], it.r, "track")) for t in (0.0, 1.0)] if i in stops else [(key[i], it)]
            for node, shape in ends:
                s, near = board.near(shape, .05)
                for piece in np.unique(pieces[s][near]):
                    if piece:
                        join(("pour", layer, int(piece)), node)
    ohm_per_square = {z: OHM_MM / board.copper_mm(z) for z in board.layers}
    links = []
    for i, at in stops.items():
        at.sort(key=lambda x: x[0])
        length = math.dist(*items[i].pts)
        for (t0, n0), (t1, n1) in zip(at, at[1:]):
            if (t1 - t0) * length < 1e-6:
                join(n0, n1)
            else:
                links.append((n0, n1, (t1 - t0) * length / (2 * items[i].r) * ohm_per_square[items[i].layers[0]], items[i].id))
    links = [(find(a), find(b), ohm, tid) for a, b, ohm, tid in links if find(a) != find(b)]
    out: dict[str, float] = defaultdict(float)
    for nodes in _islands(links):
        index = {n: k for k, n in enumerate(nodes)}
        mine = [l for l in links if l[0] in index]
        lap = np.zeros((len(nodes), len(nodes)))
        for a, b, ohm, _ in mine:
            i, j = index[a], index[b]
            lap[i, i] += 1 / ohm; lap[j, j] += 1 / ohm; lap[i, j] -= 1 / ohm; lap[j, i] -= 1 / ohm
        inject = np.zeros((len(nodes), len(cases)))
        pads = {k: index[find(k)] for k in set(key) if k[0] == "pad" and find(k) in index}
        for c, case in enumerate(cases):
            for (_, pad), n in pads.items():
                inject[n, c] += case.get(pad, 0.0)
        if pads:  # an unrouted net doesn't balance; share the rest so the island still solves
            left_over = inject.sum(axis=0) / len(pads)
            for n in pads.values():
                inject[n] -= left_over
        lap[0, 0] += 1 / min(l[2] for l in mine)
        volts = np.linalg.solve(lap, inject)
        for a, b, ohm, tid in mine:
            out[tid] = max(out[tid], float(np.abs(volts[index[a]] - volts[index[b]]).max() / ohm))
    return out


def _islands(links):
    near = defaultdict(set)
    for a, b, *_ in links:
        near[a].add(b)
        near[b].add(a)
    seen = set()
    for start in near:
        if start in seen:
            continue
        island, todo = [], [start]
        seen.add(start)
        while todo:
            n = todo.pop()
            island.append(n)
            for m in near[n] - seen:
                seen.add(m)
                todo.append(m)
        yield island
