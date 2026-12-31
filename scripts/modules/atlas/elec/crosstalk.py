"""Crosstalk: how much of a signal that switches appears on the tracks beside it.

Two tracks share part of their electric and magnetic field, and a changing signal puts some of itself on its neighbour through both. What arrives at the near end lasts as long as
the way there and back, and what arrives at the far end grows with the length. Both follow from the capacitance and inductance between the two tracks, solved on a grid over their
cross-section. Ends without resistors send it back and forth, so they count twice; ngspice finds no more than that. Left out: what vias, pads and connectors add.
"""
from __future__ import annotations

import functools
import math
from collections import defaultdict

import numpy as np

from ..doc import CommandError, Design, command, get, real
from ..rules import WARNING, digest, found, rule
from .library import in_words
from .signals import EPS0, ER, LIGHT, STEP, _ticks, members

SHARE = .10             # of its swing that a net without a limit of its own may be disturbed by
REACH = 10.0            # how many times its height over the plane a track is felt beside it
FARTHEST = 15.0         # mm
CLOSE = 3.0             # mm, how near two tracks have to be for a missing plane to matter
FORM = "in the form What switches, and what is easily disturbed (set_crosstalk)"
BARE = 2.0              # mm that may run without a plane before it is said


# ---- the field around two tracks

@functools.lru_cache(maxsize=8192)
def coupling(a: tuple, b: tuple, top: float | None, skin: float | None, er: float = ER, guard: tuple | None = None) -> tuple[float, float, float]:
    """What of a step on track a appears at the near end of track b, what appears at its far end in ps per mm, and how many ps a mm of b takes.
    a, b: middle, height over the plane, width and thickness, in mm. top: height of a plane over them; without one, skin is where the insulation ends and air begins. guard: from where to where grounded copper lies between them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    if min(*a[1:], *b[1:], er) <= 0:
        raise CommandError("a track needs a width, a thickness and insulation around it")
    boxes = [(x - w / 2, x + w / 2, y, y + t) for x, y, w, t in (a, b)]
    if guard:
        boxes.append((*guard, b[1], b[1] + b[3]))
    left, right = min(q[0] for q in boxes), max(q[1] for q in boxes)
    high = max(top or 0, *(q[3] for q in boxes))
    roof = top or high + 14 * max(high, a[2], b[2])
    room = 12 * max(high, a[2], b[2])
    side_by_side = a[1] == b[1]
    gap = max(boxes[0][0], boxes[1][0]) - min(boxes[0][1], boxes[1][1]) if side_by_side else abs(a[1] - b[1]) - (a[3] if a[1] < b[1] else b[3])
    if gap <= 0:
        raise CommandError("the two tracks touch")
    fine = min(a[3] / 3, b[3] / 3, a[2] / 16, b[2] / 16, a[1] / 10, b[1] / 10, gap / 10)
    xs = _ticks(sorted({round(v, 6) for v in (left - room, right + room, *(v for q in boxes for v in q[:2]))}), fine)
    ys = _ticks(sorted({round(v, 6) for v in (0.0, roof, *(() if top else (skin,)), *(v for q in boxes for v in q[2:]))}), fine)
    nx, ny = len(xs), len(ys)
    dx, dy = np.diff(xs), np.diff(ys)
    at = np.arange(nx * ny).reshape(nx, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    near = 1e-6
    held = (Y <= near) | (X <= xs[0] + near) | (X >= xs[-1] - near) | (Y >= roof - near if top else False)
    inside = [(X >= x0 - near) & (X <= x1 + near) & (Y >= y0 - near) & (Y <= y1 + near) for x0, x1, y0, y1 in boxes]
    free = ~functools.reduce(np.logical_or, inside, held).ravel()
    drive = np.stack([m.ravel().astype(float) for m in inside[:2]], axis=1)

    def farads(k: float) -> np.ndarray:
        e = np.where((ys[:-1] + ys[1:]) / 2 < (top or skin), k, 1.0)
        area_x, area_y = (dy * e)[None, :] / dx[:, None], dx[:, None] * e[None, :] / dy[None, :]
        pairs = [(at[:-1, :-1], at[1:, :-1], area_x / 2), (at[:-1, 1:], at[1:, 1:], area_x / 2), (at[:-1, :-1], at[:-1, 1:], area_y / 2), (at[1:, :-1], at[1:, 1:], area_y / 2)]
        i, j, g = (np.concatenate([np.broadcast_to(p[n], (nx - 1, ny - 1)).ravel() for p in pairs]) for n in range(3))
        m = coo_matrix((np.concatenate([g, g, -g, -g]), (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))), (nx * ny, nx * ny)).tocsr()
        v = drive.copy()
        v[free] = splu(m[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve(-(m[free] @ v))
        return EPS0 * (v.T @ (m @ v))

    c, air = farads(er), farads(1.0)
    ind = np.linalg.inv(air) / (LIGHT * 1e9) ** 2          # H per mm
    by_c, by_l = -c[0, 1] / math.sqrt(c[0, 0] * c[1, 1]), ind[0, 1] / math.sqrt(ind[0, 0] * ind[1, 1])
    ps = math.sqrt(c[1, 1] * ind[1, 1] * (1 - by_c * by_l)) * 1e12
    return float(by_c + by_l) / 4, float(by_c - by_l) / 2 * ps, ps


# ---- what the design asks for

@command
def set_crosstalk(d: Design, nets: list, swing: float | None = None, rise: float | None = None, noise: float | None = None, matched: bool | None = None):
    """Say which nets switch and how sharply, or how little a net may be disturbed, so that the board is checked for crosstalk. nets: names, or any pin on them.
    swing: V between low and high, of each net of a pair. rise: ns from 10 to 90 %, or the fall if that is shorter; the quickest in the datasheet of the chip that drives it. Every net beside one with both is checked.
    noise: mV that these nets may pick up, such as what an analog input can bear; without it, a tenth of the swing. For a pair it is what arrives between the two.
    matched: both ends of the net have a resistor of the track's own impedance. If not, what it picks up bounces, and up to twice as much arrives."""
    from .circuit import Circuit
    ckt, table = Circuit(d.data), d.data["pcb"].setdefault("crosstalk", {})
    new = {k: real(v, k, least=0, over=0) for k, v in (("swing", swing), ("rise", rise), ("noise", noise)) if v is not None}
    if matched is not None:
        new["matched"] = bool(matched)
    if not nets or not new:
        raise CommandError("name the nets, and say what they do: swing and rise, noise, or matched")
    for x in nets:
        n = ckt.net_of.get(x, x)
        if n not in ckt.nets:
            raise CommandError(f"there is no net {x!r}")
        own = {**table.get(n, {}), **new}
        if ("swing" in own) != ("rise" in own):
            raise CommandError("a net that switches needs both swing and rise")
        table[n] = own


@command
def delete_crosstalk(d: Design, net: str):
    """Forget how a net switches and what it can bear."""
    get(d.data["pcb"].get("crosstalk", {}), net, "net with crosstalk values")
    del d.data["pcb"]["crosstalk"][net]


# ---- what the board has

class Beside:
    """The tracks of a board that run beside a net that switches, and what they pick up."""

    def __init__(self, board):
        from .board import stackup
        self.b, self.er = board, board.pcb.get("laminate", {}).get("er", ER)
        s = stackup(board.pcb)
        self.copper, self.gaps = s["copper"], s["gaps"]
        self.top_of = [sum(self.copper[:k]) + sum(self.gaps[:k]) for k in range(len(board.layers))]
        self.pieces = defaultdict(list)
        for i in board.items:
            if i.kind == "track" and i.net:
                self.pieces[i.net].append(i)
        self.table = board.pcb.get("crosstalk", {})
        self.partner = {n: m for g in board.pcb.get("fast", {}).values() for p in g.get("pairs", []) for n, m in (p, p[::-1])}
        self.solid = {self.b.layers.index(z): self._solid(z) for z in board.pours}

    def _solid(self, layer: str) -> np.ndarray:
        """Where a filled layer counts as a plane: also in the small holes round pins and vias, and along the edge of the board."""
        net, mask, _ = self.b.pours[layer]
        r, (_, _, _, edge) = self.b.rules, self.b.grid
        m, spare = mask | (edge < r["edge"] + 3 * r["grid"]), max(r["pour_clearance"], r["clearance"]) + 3 * r["grid"]
        for i in self.b.items:
            if i.drill and i.net != net:
                s, near = self.b.near(i, spare)
                m[s] |= near
        return m

    def told(self, net: str) -> dict:
        """What was said about a net, or about the other one of its pair."""
        return {**self.table.get(self.partner.get(net), {}), **self.table.get(net, {})}

    def units(self, nets) -> list[tuple]:
        """Nets one by one, and those that run as a pair together."""
        return list(dict.fromkeys(tuple(sorted((n, self.partner[n]))) if self.partner.get(n) in self.b.ckt.nets else (n,) for n in nets))

    def quiet(self) -> set[str]:
        """Grounds and supplies, which their planes and capacitors hold still."""
        labels = {v["net"] for v in self.b.ckt.c["labels"].values() if v.get("kind") in ("ground", "power")}
        supplies = self.b.pcb.get("supplies", {})
        return labels | {z["net"] for z in self.b.pcb.get("pours", [])} | set(supplies) | {g.get("ground", "GND") for g in supplies.values()}

    def _planes(self, x, y, nx, ny, lo, hi, k, j) -> np.ndarray:
        """The nearest filled layers over and under both tracks at each place, -1 for none; -2 where one lies between the two."""
        g, (x0, y0, _, _) = self.b.rules["grid"], self.b.bounds
        along = np.linspace(0, 1, max(3, int((hi - lo).max() / g) + 2))
        s = lo[:, None] + (hi - lo)[:, None] * along
        gi, gj = np.rint((x[:, None] + s * nx - x0) / g).astype(int), np.rint((y[:, None] + s * ny - y0) / g).astype(int)
        out = np.full((len(x), 2), -1)

        def covered(z):
            if z not in self.solid:
                return np.zeros(len(x), bool)
            m = self.solid[z]
            on = (gi >= 0) & (gj >= 0) & (gi < m.shape[0]) & (gj < m.shape[1])
            return (~on | m[gi.clip(0, m.shape[0] - 1), gj.clip(0, m.shape[1] - 1)]).all(axis=1)

        for col, layers in ((0, range(min(k, j))), (1, range(len(self.b.layers) - 1, max(k, j), -1))):
            for z in layers:
                out[covered(z), col] = z
        for z in range(min(k, j) + 1, max(k, j)):
            out[covered(z)] = -2
        return out

    def _guarded(self, layer, x, y) -> np.ndarray:
        if layer not in self.b.pours:
            return np.zeros(len(x), bool)
        m, g, (x0, y0, _, _) = self.b.pours[layer][1], self.b.rules["grid"], self.b.bounds
        i, j = np.rint((x - x0) / g).astype(int).clip(0, m.shape[0] - 1), np.rint((y - y0) / g).astype(int).clip(0, m.shape[1] - 1)
        return m[i, j]

    def between(self, k: int, j: int, wv: float, wa: float, apart: float, up: int, down: int, guard: bool) -> tuple[float, float, float]:
        """The coupling of a track on layer j into one on layer k, with their middles this far apart."""
        z, cu = self.top_of, self.copper
        if down >= 0:
            high, top = (lambda i: z[down] - z[i] - cu[i]), z[down] - z[up] - cu[up] if up >= 0 else None
            skin = z[down] - cu[0]
        else:
            high, top, skin = (lambda i: z[i] - z[up] - cu[up]), None, z[-1] - z[up] - cu[up]
        way = None
        if guard:
            room = max(self.b.rules["pour_clearance"], self.b.rules["clearance"]) + self.b.rules["grid"] / 2
            way = round(wv / 2 + room, 3), round(apart - wa / 2 - room, 3)
            way = way if way[1] - way[0] > .02 else None
        r = lambda v: round(v, 4)
        return coupling((apart, r(high(j)), r(wa), cu[j]), (0.0, r(high(k)), r(wv), cu[k]), top and r(top), None if top else r(skin), self.er, way)

    def height(self, k: int, up: int, down: int) -> float:
        return min(*([self.top_of[down] - self.top_of[k] - self.copper[k]] if down >= 0 else ()), *([self.top_of[k] - self.top_of[up] - self.copper[up]] if up >= 0 else ()), math.inf, math.inf)

    def _offsets(self, x, y, nx, ny, item) -> tuple[np.ndarray, float]:
        """How far to the side another track is at each place, nan where it isn't beside it, and how much of it runs the same way."""
        (ax, ay), (bx, by) = item.pts
        size = math.dist((ax, ay), (bx, by)) or 1e-9
        ux, uy = (bx - ax) / size, (by - ay) / size
        same = abs(ux * ny - uy * nx)
        if same < .2:
            return np.full(len(x), np.nan), 0.0
        det = nx * uy - ny * ux
        s, t = ((ax - x) * uy - (ay - y) * ux) / det, ((ax - x) * ny - (ay - y) * nx) / det
        return np.where((t >= 0) & (t <= size), s, np.nan), same

    def picked_up(self, net: str, noisy: tuple, partner: str | None) -> dict:
        """What one net, or one side of a pair against the other, gets from a net or pair that switches: its coupling step by step."""
        rows, bare, near_by = [], 0.0, []
        for item in self.pieces[net]:
            (ax, ay), (bx, by) = item.pts
            size = math.dist((ax, ay), (bx, by))
            others = [(o, 1 - 2 * n) for n, other in enumerate(noisy) for o in self.pieces[other]
                      if o.box[0] - FARTHEST < item.box[2] and o.box[2] + FARTHEST > item.box[0] and o.box[1] - FARTHEST < item.box[3] and o.box[3] + FARTHEST > item.box[1]]
            if size < 1e-6 or not others:
                continue
            n = max(1, round(size / STEP))
            along = size * (np.arange(n) + .5) / n
            ux, uy = (bx - ax) / size, (by - ay) / size
            x, y, nx, ny, k = ax + ux * along, ay + uy * along, -uy, ux, self.b.layers.index(item.layers[0])
            mate, mate_w = np.full(n, np.nan), 0.0
            for q in self.pieces[partner] if partner else ():
                if q.layers == item.layers:
                    s, same = self._offsets(x, y, nx, ny, q)
                    closer = same > .97 and np.isnan(mate) | (np.abs(s) < np.abs(mate))
                    mate, mate_w = np.where(closer & ~np.isnan(s), s, mate), 2 * q.r
            kb, kf, ps, open_ = np.zeros(n), np.zeros(n), np.full(n, np.nan), np.zeros(n, bool)
            for o, sign in others:
                s, same = self._offsets(x, y, nx, ny, o)
                j = self.b.layers.index(o.layers[0])
                gap = np.abs(s) - item.r - o.r
                here = np.nonzero(~np.isnan(s) & (gap < FARTHEST) & (gap > 0 if j == k else True))[0]
                if not len(here):
                    continue
                sh = s[here]
                planes = self._planes(x[here], y[here], nx, ny, np.minimum(0, sh) - item.r - .4, np.maximum(0, sh) + o.r + .4, k, j)
                middle = np.sign(sh) * (item.r + np.maximum(gap[here], 0) / 2)
                guard = self._guarded(item.layers[0], x[here] + middle * nx, y[here] + middle * ny) if j == k else np.zeros(len(here), bool)
                off = _about(np.abs(sh))
                to_mate = np.where(np.isnan(mate[here]) | (np.abs(sh - mate[here]) <= (mate_w / 2 + o.r if j == k else 0)), -1, _about(np.abs(sh - mate[here])))
                alike, which = np.unique(np.column_stack([off, planes, guard, to_mate]), axis=0, return_inverse=True)
                for n_th, (apart, up, down, g, apart2) in enumerate(alike.tolist()):
                    at = here[which.ravel() == n_th]
                    up, down, closest = int(up), int(down), float(gap[at].min())
                    if up == -2:
                        continue
                    if up < 0 and down < 0:
                        open_[at] |= gap[at] < CLOSE
                        continue
                    if closest > REACH * self.height(k, up, down):
                        continue
                    b, f, t = self.between(k, j, 2 * item.r, 2 * o.r, apart, up, down, bool(g))
                    if apart2 >= 0:
                        b2, f2, _ = self.between(k, j, mate_w, 2 * o.r, apart2, up, down, bool(g))
                        b, f = b - b2, f - f2
                    kb[at] += sign * same * b
                    kf[at] += sign * same * f
                    ps[at] = t
                    near_by.append((abs(b), o.id, item.id, closest, (float(x[at[0]]), float(y[at[0]])), (k, j, 2 * item.r, 2 * o.r, apart, up, down, bool(g))))
            bare += int(open_.sum()) * size / n
            rows += [(abs(float(b)), abs(float(f)), float(t), size / n) for b, f, t in zip(kb, kf, ps) if not np.isnan(t)]
        return {"steps": rows, "bare": bare, "near": near_by}

    def volts(self, steps: list, swing: float, rise: float, matched: bool, noisy_matched: bool = False) -> float:
        """The most that arrives at an end. The near end adds up what comes back within one edge, taken where the tracks are closest; the far end adds up all of it, up to half the swing.
        Only if both nets are matched do the two stay apart."""
        edge, back, left = rise * 1000, 0.0, rise * 1000
        for b, _, ps, mm in sorted(steps, reverse=True):
            took = min(left, 2 * ps * mm)
            back += b * took / edge
            left -= took
            if left <= 0:
                break
        ahead = min(.5, sum(f * mm for _, f, _, mm in steps) / edge)
        return swing * (max(back, ahead) if matched and noisy_matched else (back + ahead) * (1 if matched else 2))

    def rows(self) -> list[dict]:
        """Every net that runs beside one that switches or that has a limit, with what it picks up from each."""
        nets, held = self.b.ckt.nets, self.quiet()
        noisy = [u for u in self.units(n for n in self.table if n in nets) if "swing" in self.told(u[0])]
        out = []
        for unit in self.units(n for n in (*self.pieces, *(n for n in self.table if n in nets)) if n not in held or "noise" in self.told(n)):
            own, got, bare = self.told(unit[0]), [], []
            for other in noisy:
                if set(other) & set(unit):
                    continue
                t = self.told(other[0])
                sides = [self.picked_up(a, other, b) for a, b in ((unit[0], unit[-1]), (unit[-1], unit[0]))] if len(unit) == 2 else [self.picked_up(unit[0], other, None)]
                v, side = max(((self.volts(s["steps"], t["swing"], t["rise"], own.get("matched", False), t.get("matched", False)), s) for s in sides), key=lambda r: r[0])
                if (mm := max(s["bare"] for s in sides)) > BARE:
                    bare.append((mm, other))
                if v > 0:
                    most = max(side["near"])
                    strong = [s for s in side["steps"] if s[0] > most[0] / 4]
                    got.append({"nets": other, "volts": v, "mm": sum(s[3] for s in strong), "gap": most[3], "at": most[4], "section": most[5], "items": list(dict.fromkeys(i for r in sorted(side["near"], reverse=True) if r[0] > most[0] / 4 for i in r[1:3]))[:12],
                                "swing": t["swing"], "steps": side["steps"], "rise": t["rise"], "matched": t.get("matched", False)})
            if not got and not bare and "noise" not in own:
                continue
            got.sort(key=lambda g: -g["volts"])
            swing = own.get("swing") or min((g["swing"] for g in got), default=None)
            out.append({"nets": unit, "volts": sum(g["volts"] for g in got), "limit": own["noise"] / 1000 if "noise" in own else swing and SHARE * swing, "own": "noise" in own, "matched": own.get("matched", False), "from": got, "bare": bare,
                        "routed": all(self.pieces[n] for n in unit)})
        return out

    def farther(self, g: dict, share: float) -> float | None:
        """The gap at which this neighbour gives only this share of what it gives now."""
        k, j, wv, wa, apart, up, down, guard = g["section"]
        if k != j or share <= 0:
            return None
        b, f, _ = self.between(k, j, wv, wa, apart, up, down, guard)
        gap = apart - (wv + wa) / 2
        while gap < REACH * self.height(k, up, down):
            gap = gap * 1.1 + .01
            b2, f2, _ = self.between(k, j, wv, wa, float(_about(gap + (wv + wa) / 2)), up, down, False)
            if b2 <= share * b and abs(f2) <= share * abs(f) + 1e-6:
                return math.ceil(gap * 20) / 20
        return None


    def shorter(self, g: dict, share: float, matched: bool) -> int:
        """How many mm the two may run beside each other for this neighbour to give only this share of what it gives now."""
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = (lo + hi) / 2
            ok = self.volts([(b, f, ps, mm * mid) for b, f, ps, mm in g["steps"]], g["swing"], g["rise"], matched, g["matched"]) <= share * g["volts"]
            lo, hi = (mid, hi) if ok else (lo, mid)
        return int(lo * g["mm"])


def _about(mm):
    """Rounded, so that places that are almost alike are worked out once."""
    return np.where(mm < 2, np.round(mm, 2), np.where(mm < 5, np.round(mm, 1), np.round(mm * 4) / 4))


_known: dict[str, tuple] = {}       # the last few boards, because the board is checked again after every change of the design


def _beside(ctx) -> tuple[Beside, list[dict]]:
    if "crosstalk" not in ctx.__dict__:
        b = ctx.board
        key = digest([{k: v for k, v in b.pcb.items() if k != "placement"}, [(i.id, i.net, i.layers, i.pts, i.r, i.drill) for i in b.items], sorted(b.ckt.nets), sorted((v["net"], v.get("kind")) for v in b.ckt.c["labels"].values())])
        if key not in _known:
            near = Beside(b)
            _known[key] = near, near.rows()
            for old in list(_known)[:-4]:
                del _known[old]
        ctx.__dict__["crosstalk"] = _known[key]
    return ctx.__dict__["crosstalk"]


def _most(r: dict) -> float:
    """What a net picks up in all, at most a whole swing: tracks shield each other, so many neighbours give less than their sum."""
    return min(r["volts"], max((g["swing"] for g in r["from"]), default=0.0))


def _mv(v: float) -> str:
    return f"{v * 1000:.0f} mV" if v >= .01 else f"{v * 1000:.2g} mV"


_named = lambda nets: " and ".join(nets)


@rule("P19", "Too much crosstalk", "board")
def too_much_crosstalk(ctx):
    """A signal that switches puts part of itself on the tracks beside it. set_crosstalk says which nets switch, how sharply, and what a net can bear."""
    b = ctx.board
    if not b.exists or not b.pcb.get("crosstalk"):
        return
    for net in b.pcb["crosstalk"]:
        if net not in b.ckt.nets:
            yield found(f"{net} has crosstalk values, and the circuit has no such net any more.", f"Set them again for the net as it is called now {FORM}, and delete these.", title="Crosstalk not measured", kind="gone", nets=[net])
    near, rows = _beside(ctx)
    for net in b.pcb["crosstalk"]:
        if net in b.ckt.nets and not near.pieces[net] and sum(i.kind == "pad" and i.net == net for i in b.items) != 1:
            yield found(f"What {net} gives or picks up can't be worked out, because it has no tracks.", "Place its parts and route it.", title="Crosstalk not measured", kind="unmeasured", nets=[net])
    for r in rows:
        for mm, other in r["bare"]:
            yield found(f"{_named(r['nets'])} {'run' if len(r['nets']) > 1 else 'runs'} {mm:.0f} mm beside {_named(other)} with no filled layer all the way over or under them. How much crosstalk that gives can't be worked out, and it is far more than with one.",
                        "Fill the next layer with ground there (set_board pours), or keep the two far apart.", title="Crosstalk not measured", kind="bare", measured=round(mm, 1), limit=0, unit="mm", nets=[*r["nets"], *other])
        if not r["from"] or r["volts"] <= r["limit"]:
            continue
        lead, total = r["from"][0], r["volts"]
        said = [f"{_mv(g['volts'])} from {_named(g['nets'])}" for g in r["from"] if g["volts"] > .02 * total][:3]
        share = (r["limit"] - (total - lead["volts"])) / lead["volts"]
        away, ways = near.farther(lead, share), []
        if away:
            ways.append(f"keep {'them' if len(r['nets']) > 1 else 'it'} {away:g} mm from {_named(lead['nets'])}")
        if mm := near.shorter(lead, share, r["matched"]):
            ways.append(f"let {'them' if len(r['nets']) > 1 else 'it'} run at most {mm} mm beside {_named(lead['nets'])}")
        ways.append("put a filled layer between them")
        fix = f"{', '.join(ways[:-1])}{',' * (len(ways) > 2)} or {ways[-1]}" if len(ways) > 1 else ways[0]
        where = f"They come within {lead['gap']:.2f} mm of each other." if lead["section"][0] == lead["section"][1] else f"They run over each other on {near.b.layers[lead['section'][0]]} and {near.b.layers[lead['section'][1]]}."
        ends = "" if r["matched"] or sum(near.volts(g["steps"], g["swing"], g["rise"], True, g["matched"]) for g in r["from"]) > r["limit"] else f" Resistors that match both its ends would do too; then say so {FORM}."
        yield found(f"{_named(r['nets'])} may pick up {_mv(_most(r))}{f': {in_words(said)}' if len(said) > 1 else f" from {_named(lead['nets'])}"}. {_mv(r['limit'])} is the most{'' if r['own'] else ', a tenth of the swing, unless you give another'}. {where}",
                    f"{fix[0].upper()}{fix[1:]}.{ends}", measured=round(_most(r) * 1000, 1), limit=round(r["limit"] * 1000, 2), unit="mV", nets=[*r["nets"], *lead["nets"]], items=lead["items"], point=[round(v, 2) for v in lead["at"]])


@rule("P20", "Crosstalk not checked", "board", WARNING)
def crosstalk_unasked(ctx):
    """Without the swing and the rise time of the nets that switch, nobody knows what they do to the tracks beside them."""
    b = ctx.board
    if not b.exists:
        return
    table = b.pcb.get("crosstalk", {})
    switches = {n for n, t in table.items() if "swing" in t}
    for name, g in b.pcb.get("fast", {}).items():
        pairs = {n: m for p in g.get("pairs", []) for n, m in (p, p[::-1])}
        if quiet := [n for n in members(g) if n not in switches and pairs.get(n) not in switches]:
            yield found(f"Nothing says how sharply {in_words(quiet[:4])}{f' and {len(quiet) - 4} more' if len(quiet) > 4 else ''} of {name} {'switches' if len(quiet) == 1 else 'switch'}, so what {'it does' if len(quiet) == 1 else 'they do'} to the tracks beside {'it' if len(quiet) == 1 else 'them'} isn't checked.",
                        f"Give their swing and rise time, from the datasheet of the chip that drives them, {FORM}.", nets=quiet, kind=name)
    if table and not switches:
        yield found(f"{in_words(list(table)[:4])} {'has' if len(table) == 1 else 'have'} a limit for crosstalk, and nothing says which nets switch, so nothing was checked against it.", f"Give the nets that switch their swing and rise time {FORM}.", nets=list(table), kind="no source")


def table(ctx) -> list[dict]:
    """What every net beside one that switches picks up, in mV."""
    if not ctx.board.pcb.get("crosstalk"):
        return []
    return [{"nets": list(r["nets"]), "mv": round(_most(r) * 1000, 1) if r["routed"] and not r["bare"] else None, "limit_mv": r["limit"] and round(r["limit"] * 1000, 2), "from": [{"nets": list(g["nets"]), "mv": round(g["volts"] * 1000, 1), "beside_mm": round(g["mm"], 1), "gap_mm": round(g["gap"], 2)} for g in r["from"][:5]],
             **({"no_plane_mm": round(max(mm for mm, _ in r["bare"]), 1)} if r["bare"] else {})} for r in sorted(_beside(ctx)[1], key=lambda r: -r["volts"])]
