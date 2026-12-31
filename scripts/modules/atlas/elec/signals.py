"""Fast signals on the board: the impedance of their tracks, how long each one is, and whether its current has a way back underneath.

The impedance comes from the electric field around the track's cross-section, solved on a grid. It leaves out the solder mask, which lowers an outer track by 1 to 3 ohms,
and how the factory's etching slopes the edges. The factory's own stack-up sheet and a measured test strip decide in the end.
"""
from __future__ import annotations

import functools
import heapq
import math
from collections import defaultdict

import numpy as np

from ..doc import CommandError, Design, check_id, command, get, real
from ..rules import found, rule
from .library import in_words

ER = 4.3                    # ordinary FR4 at 1 GHz
LIGHT = 299.792458          # mm per ns
EPS0 = 8.8541878128e-15     # F per mm
STEP = .25                  # mm between the places where a track is looked at
LOOSE = 2.0                 # mm at each end where a track may be anything, because it has to reach its pads
REACH = 3.0                 # how many times its height a track's field spreads to each side


# ---- the field around a track

def _ticks(edges: list[float], fine: float) -> np.ndarray:
    """Places along a line that hold every edge, close together at the edges and further apart between them."""
    out = [edges[0]]
    for a, b in zip(edges, edges[1:]):
        room, steps, s = b - a, [], min(fine, (b - a) / 4)
        while 2 * sum(steps) < room:
            steps.append(s)
            s *= 1.25
        scale = room / (2 * sum(steps))
        steps = [x * scale for x in steps]
        out += list(a + np.cumsum([*steps, *steps[::-1]]))
        out[-1] = b
    return np.array(out)


def _farads(x0, x1, below, above, t, er, wall, side, fine) -> float:
    """F per mm of a conductor from x0 to x1 beside the plane x = 0, which is a mirror, or grounded if wall is set."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    far = x1 + 12 * max(below, above or 0, x1 - x0, t)
    top = below + t + (above if above else 14 * max(below, x1 - x0))
    xs = _ticks(sorted({0.0, x0, x1, far, *((x1 + side,) if side else ())}), fine)
    ys = _ticks([0.0, below, below + t, top], fine)
    nx, ny = len(xs), len(ys)
    dx, dy = np.diff(xs), np.diff(ys)
    e = np.where((ys[:-1] + ys[1:]) / 2 < below + (t if above else 0), er, er if above else 1.0)        # an outer track lies on the insulation, an inner one in it
    area_x, area_y = (dy * e)[None, :] / dx[:, None], dx[:, None] * e[None, :] / dy[None, :]
    at = np.arange(nx * ny).reshape(nx, ny)
    pairs = [(at[:-1, :-1], at[1:, :-1], area_x / 2), (at[:-1, 1:], at[1:, 1:], area_x / 2), (at[:-1, :-1], at[:-1, 1:], area_y / 2), (at[1:, :-1], at[1:, 1:], area_y / 2)]
    a, b, g = (np.concatenate([np.broadcast_to(p[k], (nx - 1, ny - 1)).ravel() for p in pairs]) for k in range(3))
    n = nx * ny
    m = coo_matrix((np.concatenate([g, g, -g, -g]), (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))), (n, n)).tocsr()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    near = 1e-9
    in_t = (Y >= below - near) & (Y <= below + t + near)
    hot = in_t & (X >= x0 - near) & (X <= x1 + near)
    cold = (Y <= near) | (X >= far - near) | (in_t & (X >= x1 + side - near) if side else False) | (Y >= top - near if above else False) | (X <= near if wall else False)
    v = np.where(hot, 1.0, 0.0).ravel()
    free = ~(hot | cold).ravel()
    v[free] = spsolve(m[free][:, free].tocsc(), -(m[free] @ v))
    return EPS0 * float(v @ (m @ v))


@functools.lru_cache(maxsize=4096)
def impedance(w: float, t: float, below: float, above: float | None = None, er: float = ER, gap: float | None = None, side: float | None = None) -> tuple[float, float]:
    """Ohms of a track, and how many ps a mm of it takes. below: insulation down to the plane under it; above: up to the one over it, or None for air.
    gap: to the other track of a pair, which makes it the ohms between the two. side: to grounded copper beside it."""
    if min(w, t, below, *(v for v in (above, gap, side) if v is not None)) <= 0 or er < 1:
        raise CommandError("a track needs a width, a thickness and insulation around it")
    x0, x1, wall = (gap / 2, gap / 2 + w, True) if gap else (0.0, w / 2, False)
    fine = min(t / 3, w / 16, below / 10, *(v / 10 for v in (above, gap, side) if v))
    c, air = (_farads(x0, x1, below, above, t, k, wall, side, fine) for k in (er, 1.0))
    ohms = 1 / (LIGHT * 1e9 * math.sqrt(c * air))
    return (2 * ohms if gap else ohms / 2), math.sqrt(c / air) / LIGHT * 1000


def width_of(ohms: float, t: float, below: float, above: float | None = None, er: float = ER, gap: float | None = None, side: float | None = None) -> float | None:
    """The width that gives these ohms, or None if none between 0.05 and 5 mm does."""
    lo, hi = .05, 5.0
    of = lambda w: impedance(round(w, 4), t, below, above, er, gap, side)[0]
    if not of(hi) <= ohms <= of(lo):
        return None
    for _ in range(14):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if of(mid) > ohms else (lo, mid)
    return round(math.sqrt(lo * hi), 3)


def width_on(board, ohms: float, layer: str = "top", gap: float | None = None) -> dict:
    """How wide a track on a layer has to be for these ohms, over the filled layers this board has. gap: to the other one of a pair."""
    from .board import stackup
    if layer not in board.layers:
        raise CommandError(f"this board has no layer {layer!r}; it has {', '.join(board.layers)}")
    s, k = stackup(board.pcb), board.layers.index(layer)
    full = {board.layers.index(z["layer"]) for z in board.pcb.get("pours", [])}
    away = lambda j: sum(s["gaps"][min(j, k):max(j, k)]) + sum(s["copper"][min(j, k) + 1:max(j, k)])
    up, down = max((j for j in full if j < k), default=None), min((j for j in full if j > k), default=None)
    near = sorted(away(j) for j in (up, down) if j is not None)
    if not near:
        raise CommandError(f"no other layer of this board is filled, so a track on {layer} has no fixed impedance. Fill the next layer with ground (set_board pours)")
    outer = k in (0, len(board.layers) - 1)
    if not outer and len(near) == 1:
        raise CommandError(f"{layer} has a filled layer on one side only, and Colosseum works out inner tracks between two of them. Fill the other side too, or use an outer layer")
    er = board.pcb.get("laminate", {}).get("er", ER)
    at = (s["copper"][k], near[0], None if outer else near[1], er, gap)
    w = width_of(ohms, *at)
    if w is None:
        raise CommandError(f"no width between 0.05 and 5 mm gives {ohms:g} Ω on {layer}, {near[0]:g} mm from the filled layer. Use another layer, another stack-up{' or another gap' if gap else ''}")
    w = max(round(w, 2), .05)
    z, ps = impedance(w, *at)
    return {"layer": layer, "width_mm": w, **({"gap_mm": gap} if gap else {}), "ohms": round(z, 1), "ps_per_mm": round(ps, 2), "to_plane_mm": round(near[0], 3), "er": er}


# ---- what the design asks for

@command
def set_fast_nets(d: Design, name: str, nets: list | None = None, pairs: list | None = None, ohms: float | None = None, pair_ohms: float | None = None, tolerance: float | None = None,
                  skew: float | None = None, match: float | None = None, longest: float | None = None, loose: float | None = None):
    """Say what a fast interface needs from its tracks, such as USB, Ethernet or a memory bus. The board is checked against it, and KiCad gets it too.
    nets: names, or any pin on them. pairs: [["U1.DP", "U1.DM"]] for signals that run as two. ohms: of each single net; pair_ohms: between the two of a pair, 90 for USB. tolerance: percent, 10 if not given.
    skew: mm that the two of a pair may differ; match: mm that all of them may differ; longest: mm. loose: mm at each end that don't count, 2 if not given.
    Take the numbers from the standard or the chip's datasheet."""
    from .circuit import Circuit
    ckt, table = Circuit(d.data), d.data["pcb"].setdefault("fast", {})
    old = dict(table.get(check_id(name), {}))

    def net(x):
        n = ckt.net_of.get(x, x)
        if n not in ckt.nets:
            raise CommandError(f"there is no net {x!r}")
        return n

    if nets is not None:
        old["nets"] = list(dict.fromkeys(net(x) for x in nets))
    if pairs is not None:
        if any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in pairs):
            raise CommandError('pairs look like [["U1.DP", "U1.DM"]]')
        old["pairs"] = [[net(a), net(b)] for a, b in pairs]
        if any(a == b for a, b in old["pairs"]):
            raise CommandError("the two of a pair are on the same net")
    for key, v, least in (("ohms", ohms, 1), ("pair_ohms", pair_ohms, 1), ("tolerance", tolerance, .1), ("skew", skew, 0), ("match", match, 0), ("longest", longest, 0), ("loose", loose, 0)):
        if v is not None:
            old[key] = real(v, key, least=least)
    both = [n for p in old.get("pairs", []) for n in p]
    if not old.get("nets") and not both:
        raise CommandError("name the nets or the pairs")
    if len(set(both)) != len(both) or set(both) & set(old.get("nets", [])):
        raise CommandError("a net can be in one pair only, and not in nets as well")
    if elsewhere := {n for k, g in table.items() if k != name for n in members(g)} & {*old.get("nets", []), *both}:
        raise CommandError(f"{in_words(sorted(elsewhere))} already belongs to another fast interface")
    if not {"ohms", "pair_ohms", "skew", "match", "longest"} & set(old):
        raise CommandError("say what the tracks need: ohms, pair_ohms, skew, match or longest")
    if "ohms" in old and not old.get("nets") or {"pair_ohms", "skew"} & set(old) and not both:
        raise CommandError("ohms is for nets; pair_ohms and skew are for pairs")
    table[name] = old


@command
def delete_fast_nets(d: Design, name: str):
    """Forget what a fast interface needs."""
    get(d.data["pcb"].get("fast", {}), name, "fast interface")
    del d.data["pcb"]["fast"][name]


@command
def set_laminate(d: Design, er: float, source: str = ""):
    """The board material's dielectric constant (4.3 if not given), from the factory's stack-up sheet at about 1 GHz. source: where it was read."""
    d.data["pcb"]["laminate"] = {"er": real(er, "er", least=1, most=20), **({"source": source} if source else {})}


def members(g: dict) -> list[str]:
    return [*g.get("nets", []), *(n for p in g.get("pairs", []) for n in p)]


# ---- what the board has

class Lines:
    """The fast tracks of a board, measured."""

    def __init__(self, board):
        from .board import stackup
        self.b, self.er = board, board.pcb.get("laminate", {}).get("er", ER)
        s = stackup(board.pcb)
        self.copper, self.gaps = s["copper"], s["gaps"]
        self.pieces = defaultdict(list)
        for i in board.items:
            if i.kind == "track" and i.net:
                self.pieces[i.net].append(i)

    def way(self, net: str) -> tuple[float, list, int] | None:
        """The longest way along the copper from one pad of a net to another: mm, the stretches of track on it, and how many vias it passes."""
        from .board import _pt_seg
        b, nodes, joins = self.b, [], defaultdict(dict)
        pads = [i for i in b.items if i.net == net and i.kind == "pad"]
        if len(pads) < 2:
            return None
        spots: dict[tuple, int] = {}

        def node(p, z):
            k = (round(p[0], 4), round(p[1], 4), z)
            if k not in spots:
                spots[k] = len(nodes)
                nodes.append(k)
            return spots[k]

        def join(i, j, mm, what=None):
            if i != j and mm < joins[i].get(j, (1e9,))[0]:
                joins[i][j] = joins[j][i] = (mm, what)

        drilled = [i for i in b.items if i.net == net and i.drill]
        for i in drilled:
            for z, z2 in zip(b.layers, b.layers[1:]):
                k = b.layers.index(z)
                join(node(i.center, z), node(i.center, z2), (self.copper[k] + self.copper[k + 1]) / 2 + self.gaps[k], "via")
        ends = [(p, z) for i in self.pieces[net] for p in i.pts for z in i.layers] + [(i.center, z) for i in (*pads, *drilled) for z in i.layers]
        for p, z in ends:
            node(p, z)
        for i in self.pieces[net]:
            (a, c), z = i.pts, i.layers[0]
            size = math.dist(a, c) or 1e-9
            on = {0.0: a, size: c}
            for p, z2 in dict.fromkeys(ends):
                if z2 == z and _pt_seg(p, a, c) <= i.r + .01:
                    k = min(max(((p[0] - a[0]) * (c[0] - a[0]) + (p[1] - a[1]) * (c[1] - a[1])) / size, 0), size)
                    on[k] = q = (a[0] + (c[0] - a[0]) * k / size, a[1] + (c[1] - a[1]) * k / size)
                    join(node(p, z), node(q, z), math.dist(p, q))
            along = sorted(on.items())
            for (k, p), (k2, q) in zip(along, along[1:]):
                join(node(p, z), node(q, z), k2 - k, (i, p, q))
        for pad in pads:        # a track that ends anywhere on a pad has reached it
            for p, z in dict.fromkeys(ends):
                if z in pad.layers and pad.box[0] <= p[0] <= pad.box[2] and pad.box[1] <= p[1] <= pad.box[3]:
                    join(node(pad.center, z), node(p, z), math.dist(pad.center, p))
        best = None
        for a in pads:
            starts = {node(a.center, z) for z in a.layers}
            far, came, todo = dict.fromkeys(starts, 0.0), {}, [(0.0, i) for i in starts]
            while todo:
                mm, i = heapq.heappop(todo)
                if mm > far[i]:
                    continue
                for j, (more, what) in joins[i].items():
                    if mm + more < far.get(j, 1e9) - 1e-9:
                        far[j], came[j] = mm + more, (i, what)
                        heapq.heappush(todo, (mm + more, j))
            for c in pads:
                if c is not a and (end := min((node(c.center, z) for z in c.layers), key=lambda i: far.get(i, 1e9))) in far and (best is None or far[end] > best[0]):
                    path, i = [], end
                    while i not in starts:
                        i, what = came[i]
                        path.append(what)
                    best = far[end], [x for x in path[::-1] if isinstance(x, tuple)], sum(x == "via" for x in path)
        return best and (best[0], best[1], best[2] // max(len(b.layers) - 1, 1) if best[2] else 0)

    def _plane(self, layer: str, x: float, y: float, nx: float, ny: float, reach: float) -> bool:
        """Whether a filled area covers a place on a layer and `reach` to both sides of it."""
        if layer not in self.b.pours:
            return False
        _, mask, _ = self.b.pours[layer]
        (x0, y0, _, _), g = self.b.bounds, self.b.rules["grid"]
        for s in (-1, -.5, 0, .5, 1):
            i, j = round((x + s * reach * nx - x0) / g), round((y + s * reach * ny - y0) / g)
            if not (0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and mask[i, j]):
                return False
        return True

    def section(self, item, x, y, ux, uy, other: str | None = None) -> dict:
        """The cross-section of a track at one place: how far the planes are, and its partner."""
        k = self.b.layers.index(item.layers[0])
        nx, ny, w = -uy, ux, 2 * item.r

        def to(way):
            far, j = 0.0, k
            while 0 <= j + way < len(self.b.layers):
                far += self.gaps[min(j, j + way)]
                j += way
                if self._plane(self.b.layers[j], x, y, nx, ny, w / 2 + REACH * min(far, .4)):
                    return round(far, 4)
                far += self.copper[j]
            return None

        out = {"w": round(w, 3), "t": self.copper[k], "up": to(-1), "down": to(1), "outer": k in (0, len(self.b.layers) - 1), "gap": None, "side": None, "layer": self.b.layers[k]}
        if other:
            from .board import _pt_seg
            near = min(((_pt_seg((x, y), *p.pts) - p.r - item.r, p) for p in self.pieces[other] if p.layers == item.layers), key=lambda t: t[0], default=(1e9, None))
            if near[1] is not None and near[0] < 4 * max(out["down"] or 0, out["up"] or 0, w):
                (ax, ay), (bx, by) = near[1].pts
                if abs((bx - ax) * ny - (by - ay) * nx) > .97 * math.dist((ax, ay), (bx, by)) - 1e-9:      # side by side, not crossing
                    out["gap"] = round(near[0], 2)
        if out["layer"] in self.b.pours:
            out["side"] = round(max(self.b.rules["pour_clearance"], self.b.rules["clearance"]) + self.b.rules["grid"] / 2, 2)
        return out

    def ohms(self, s: dict, paired: bool) -> tuple[float, float] | None:
        """Ohms and ps per mm there, or None if nothing is under it or its partner is missing."""
        if s["outer"]:
            below, above = s["down"] if s["layer"] == "top" else s["up"], None
        else:
            both = sorted(v for v in (s["up"], s["down"]) if v is not None)
            below, above = (both[0], both[1]) if len(both) == 2 else (None, None)
        if below is None or paired and not s["gap"] or paired and s["gap"] <= 0:
            return None
        return impedance(s["w"], s["t"], below, above, self.er, s["gap"] if paired else None, s["side"])

    def walk(self, net: str, other: str | None = None) -> list[dict] | None:
        """The way along a net, in steps: where it is, its cross-section, its ohms and its delay."""
        got = self.way(net)
        if got is None:
            return None
        out, done = [], 0.0
        for item, a, c in got[1]:
            size = math.dist(a, c)
            if size < 1e-6:
                continue
            ux, uy, n = (c[0] - a[0]) / size, (c[1] - a[1]) / size, max(1, round(size / STEP))
            for k in range(n):
                along = size * (k + .5) / n
                x, y = a[0] + ux * along, a[1] + uy * along
                s = self.section(item, x, y, ux, uy, other)
                z = self.ohms(s, bool(other))
                out.append({"at": (x, y), "mm": size / n, "from": done + along, "id": item.id, "section": s, "ohms": z and z[0], "ps": (z[1] if z else math.sqrt(self.er) / LIGHT * 1000) * size / n})
            done += size
        for p in out:
            p["left"] = done - p["from"]
        return out


def asked(board) -> list[tuple[str, dict, str, str | None, float | None]]:
    """Every net of the fast interfaces: the interface, its wishes, the net, its partner, and the ohms it should have."""
    out = []
    for name, g in board.pcb.get("fast", {}).items():
        out += [(name, g, n, None, g.get("ohms")) for n in g.get("nets", [])]
        out += [(name, g, n, m, g.get("pair_ohms")) for p in g.get("pairs", []) for n, m in (p, p[::-1])]
    return out


def _lines(ctx) -> Lines:
    if "fast_lines" not in ctx.__dict__:
        ctx.__dict__["fast_lines"] = Lines(ctx.board)
    return ctx.__dict__["fast_lines"]


@rule("P10", "Fast track has the wrong impedance", "board")
def wrong_impedance(ctx):
    """A signal faster than its track is long bounces off every place where the impedance changes. set_fast_nets says what a net needs."""
    b = ctx.board
    if not b.exists or not b.pcb.get("fast"):
        return
    lines = _lines(ctx)
    for name, g, net, other, want in asked(b):
        if want is None or other and net > other:
            continue
        if net not in b.ckt.nets or other and other not in b.ckt.nets:
            yield found(f"{name} needs {net}{f' and {other}' * bool(other)}, and the circuit has no such net any more.", "Set the interface again with set_fast_nets.", kind="gone", nets=[net])
            continue
        steps = lines.walk(net, other)
        if not steps:
            yield found(f"The impedance of {net} can't be worked out, because no track joins two of its pads.", "Place its parts and route it.", kind="unmeasured", title="Fast track not measured", nets=[net])
            continue
        loose, near = g.get("loose", LOOSE), want * g.get("tolerance", 10) / 100
        counted = [s for s in steps if s["from"] > loose and s["left"] > loose]
        bad = [s for s in counted if s["ohms"] is not None and abs(s["ohms"] - want) > near + 1e-6]
        if bad:
            worst = max(bad, key=lambda s: abs(s["ohms"] - want))
            s = worst["section"]
            fix = _better(lines, s, want, bool(other))
            yield found(f"{net}{f' and {other}' * bool(other)} should be {want:g} Ω and {sum(x['mm'] for x in bad):.1f} mm of {sum(x['mm'] for x in counted):.1f} mm {'are' if len(bad) > 1 else 'is'} off, up to {worst['ohms']:.0f} Ω.", fix, measured=round(worst["ohms"], 1),
                        limit=want, unit="Ω", nets=[net, *([other] if other else [])], items=list(dict.fromkeys(x["id"] for x in bad))[:12], point=[round(v, 2) for v in worst["at"]])
        apart = [s for s in counted if other and s["ohms"] is None and not s["section"]["gap"]]
        if apart:
            yield found(f"{net} and {other} should run side by side, and for {sum(x['mm'] for x in apart):.1f} mm they don't.", "Route them next to each other all the way.", title="Pair comes apart", kind="apart", measured=round(sum(x["mm"] for x in apart), 1), limit=0, unit="mm",
                        nets=[net, other], items=list(dict.fromkeys(x["id"] for x in apart))[:12], point=[round(v, 2) for v in apart[0]["at"]])


def _better(lines: Lines, s: dict, want: float, paired: bool) -> str:
    outer = s["outer"]
    planes = [s["down"] if s["layer"] == "top" else s["up"], None] if outer else sorted((s["up"], s["down"]))
    w = width_of(want, s["t"], planes[0], planes[1], lines.er, s["gap"] if paired else None, s["side"])
    return f"Make it {w:.2f} mm wide there{f' and keep the {s['gap']:g} mm gap' if paired else ''}." if w else "No width gives that with this stack-up. Change the distance to the plane, or the gap."


@rule("P11", "Fast tracks differ in length", "board")
def wrong_length(ctx):
    """Signals that belong together have to arrive together, so their tracks need the same length."""
    b = ctx.board
    if not b.exists or not b.pcb.get("fast"):
        return
    lines = _lines(ctx)
    for name, g in b.pcb["fast"].items():
        if not {"skew", "match", "longest"} & set(g):
            continue
        ways = {n: lines.way(n) if n in b.ckt.nets else None for n in members(g)}
        if lost := [n for n, w in ways.items() if w is None]:
            yield found(f"The length of {in_words(lost)} can't be measured, because no track joins two of {'its' if len(lost) == 1 else 'their'} pads.", "Place the parts and route them.", kind="unmeasured", title="Fast track not measured", nets=lost)
        mm = {n: w[0] for n, w in ways.items() if w}
        for p, q in g.get("pairs", []):
            if "skew" in g and p in mm and q in mm and (off := abs(mm[p] - mm[q])) > g["skew"] + 1e-3:
                short = min(p, q, key=mm.get)
                yield found(f"{p} is {mm[p]:.2f} mm and {q} is {mm[q]:.2f} mm, {off:.2f} mm apart; {g['skew']:g} mm is the most for {name}.", f"Make {short} {off:.2f} mm longer with a few small bends near where they come apart.", kind="skew", measured=round(off, 3), limit=g["skew"], unit="mm", nets=[p, q])
        if "match" in g and mm and (off := max(mm.values()) - min(mm.values())) > g["match"] + 1e-3:
            short, far = min(mm, key=mm.get), max(mm, key=mm.get)
            yield found(f"{name}'s tracks go from {mm[short]:.2f} mm ({short}) to {mm[far]:.2f} mm ({far}), {off:.2f} mm apart; {g['match']:g} mm is the most.", "Make the short ones longer with bends.", kind="match", measured=round(off, 3), limit=g["match"], unit="mm", nets=[short, far])
        for n, v in mm.items():
            if "longest" in g and v > g["longest"] + 1e-3:
                yield found(f"{n} is {v:.2f} mm long; {g['longest']:g} mm is the most for {name}.", "Put its parts closer together or route it straighter.", kind="long", measured=round(v, 2), limit=g["longest"], unit="mm", nets=[n])


@rule("P12", "Nothing under a fast track", "board")
def no_way_back(ctx):
    """The current of a fast signal comes back in the plane right under its track. Over a gap it has to go round, which radiates and disturbs other signals."""
    b = ctx.board
    if not b.exists or not b.pcb.get("fast"):
        return
    lines = _lines(ctx)
    for name, g, net, other, want in asked(b):
        steps = lines.walk(net, other) if net in b.ckt.nets else None
        if not steps:
            continue
        loose = g.get("loose", LOOSE)
        bare = [s for s in steps if s["from"] > loose and s["left"] > loose and lines.ohms({**s["section"], "gap": None}, False) is None]
        if bare:
            mm = sum(s["mm"] for s in bare)
            inside = not bare[0]["section"]["outer"]
            yield found(f"{net} runs {mm:.1f} mm without a filled plane {'above and below' if inside else 'under'} it.", "Fill the next layer with ground there (set_board pours), and don't let it cross a gap in the plane.", measured=round(mm, 1), limit=0, unit="mm", nets=[net],
                        items=list(dict.fromkeys(s["id"] for s in bare))[:12], point=[round(v, 2) for v in bare[0]["at"]])


def table(board) -> list[dict]:
    """Every fast net with its length, delay and range of ohms."""
    lines, out = Lines(board), []
    for name, g, net, other, want in asked(board):
        way, steps = (lines.way(net), lines.walk(net, other)) if net in board.ckt.nets else (None, None)
        z = [s["ohms"] for s in steps or () if s["ohms"] is not None and s["from"] > g.get("loose", LOOSE) and s["left"] > g.get("loose", LOOSE)]
        out.append({"interface": name, "net": net, "pair": other, "mm": way and round(way[0], 2), "ps": steps and round(sum(s["ps"] for s in steps), 1), "vias": way and way[2], "wants": want, "ohms": z and [round(min(z), 1), round(max(z), 1)] or None})
    return out
