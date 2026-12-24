"""Board rules: what a fab house and the current through each track require."""
from __future__ import annotations

import itertools
import math

from ..rules import WARNING, found, rule
from .board import _boxes, distance, width_for, overlap
from .copper_current import track_amps
from .footprints import footprint
from .library import fmt


@rule("P01", "Copper too close", "board")
def clearance(ctx):
    """Copper on different nets must keep the board's clearance. Touching copper is a short."""
    b = ctx.board
    if not b.exists:
        return
    need, seen = b.rules["clearance"], set()
    for x, y in itertools.combinations(b.items, 2):
        if (x.net is not None and x.net == y.net) or not set(x.layers) & set(y.layers) or not _boxes(x.box, y.box, need):
            continue
        d = distance(x, y)
        key = tuple(sorted((x.id, y.id)))
        if d < need - 1e-3 and key not in seen:
            seen.add(key)
            cx, cy = (x.center[0] + y.center[0]) / 2, (x.center[1] + y.center[1]) / 2
            where = {"items": [x.id, y.id], "nets": [n for n in (x.net, y.net) if n], "point": [round(cx, 2), round(cy, 2)]}
            if d <= 0:
                yield found(f"{x.id} ({x.net}) touches {y.id} ({y.net}). That is a short circuit on the board.", "Move or reroute one of them.",
                            title="Short circuit on the board", measured=0, limit=need, unit="mm", **where)
            else:
                yield found(f"{x.id} and {y.id} are {d:.2f} mm apart; {need:g} mm is the minimum.", "Move or reroute one of them.", measured=round(d, 3), limit=need, unit="mm", **where)


@rule("P02", "Track too thin for its current", "board", rise_c=10.0)
def track_width(ctx):
    """IPC-2221: a track that carries too much current for its width heats up."""
    b = ctx.board
    if not b.exists:
        return
    amps, thin = track_amps(ctx.ckt, ctx.dc, b), {}
    for tid, t in ctx.data["pcb"].get("tracks", {}).items():
        need = width_for(amps.get(tid, 0), ctx.limit("P02", "rise_c"))
        if t["w"] < need - 1e-3:
            thin.setdefault(t["net"], []).append((need, tid, t["w"]))
        if t["w"] < b.rules["min_track"] - 1e-6:
            yield found(f"Track {tid} is {t['w']:g} mm wide; {b.rules['min_track']:g} mm is the thinnest that can be made.", f"Widen it to {b.rules['min_track']:g} mm.",
                        title="Track too thin to make", measured=t["w"], limit=b.rules["min_track"], unit="mm", nets=[t["net"]], items=[tid])
    for net, tracks in thin.items():
        need, tid, w = max(tracks)
        yield found(f"Track {tid} on {net} is {w:g} mm wide and carries {fmt(amps[tid], 'A')}; it needs {need:.2f} mm.",
                    f"Widen it to {math.ceil(need * 10) / 10:g} mm.", measured=w, limit=round(need, 2), unit="mm", nets=[net], items=[t for _, t, _ in sorted(tracks, reverse=True)])


@rule("P03", "Not routed", "board")
def unrouted(ctx):
    """Pads on the same net with no copper between them."""
    if ctx.board.exists:
        for net, a, b in ctx.board.missing():
            yield found(f"{a.id} still needs a track to {b.id} ({net}).", "Route it, or run the autorouter.", nets=[net], items=[a.id, b.id],
                        point=[round(a.center[0], 2), round(a.center[1], 2)])


@rule("P04", "Too close to the edge", "board")
def edge(ctx):
    """Copper near the board edge or a mounting hole gets cut by the router bit."""
    b = ctx.board
    if not b.exists:
        return
    need, worst = b.rules["edge"], {}
    for it in b.items:
        gap = b.edge_gap(it)
        if gap < need - 1e-3 and gap < worst.get(it.id, (need,))[0]:
            worst[it.id] = (gap, it)
    for gap, it in worst.values():
        yield found(f"{it.id} is {'off the board or over a hole' if gap <= 0 else f'{gap:.2f} mm from the edge'}; keep {need:g} mm.", "Move it inward.",
                    measured=round(max(gap, 0), 3), limit=need, unit="mm", items=[it.id], point=[round(c, 2) for c in it.center])


@rule("P05", "Hole too large for its pad", "board")
def annular(ctx):
    """The copper ring left around a drilled hole."""
    b = ctx.board
    seen = set()
    for it in b.items if b.exists else ():
        if it.drill and it.kind != "hole":
            w = min(it.box[2] - it.box[0], it.box[3] - it.box[1])
            ring = (w - it.drill) / 2
            if ring < b.rules["annular"] - 1e-6 and it.id not in seen:
                seen.add(it.id)
                yield found(f"{it.id} leaves only {ring:.2f} mm of copper around its hole; {b.rules['annular']:g} mm is needed.", "Use a larger pad or smaller drill.",
                            measured=round(ring, 3), limit=b.rules["annular"], unit="mm", items=[it.id])


@rule("P06", "Parts overlap on the board", "board")
def courtyards(ctx):
    """Two components need the same space."""
    b = ctx.board
    if not b.exists:
        return
    refs = [r for r in b.parts if b.parts[r].court != (0, 0, 0, 0)]
    for x, y in itertools.combinations(refs, 2):
        if _boxes(b.court(x), b.court(y), -.01) and overlap(b.court_shape(x), b.court_shape(y)):
            yield found(f"{x} and {y} overlap.", "Move one of them.", symbols=[x, y])
    for r in refs:
        c = b.court(r)
        for h in b.holes:
            (hx, hy), rad = h["at"], h["d"] / 2 + 1.2
            if c[0] < hx + rad and c[2] > hx - rad and c[1] < hy + rad and c[3] > hy - rad:
                yield found(f"{r} sits over the mounting hole at ({hx:g}, {hy:g}), so a screw head won't fit.", "Move it away.", severity=WARNING, symbols=[r], point=[hx, hy])


@rule("P08", "Pour joined to nothing", "board", WARNING)
def loose_pour(ctx):
    """A filled area on a net that doesn't exist fills nothing useful."""
    for z in ctx.board.pcb.get("pours", []) if ctx.board.exists else ():
        if z["net"] not in ctx.ckt.nets:
            yield found(f"The {z['layer']} pour is on {z['net']}, and the circuit has no net with that name.", f"Name a net {z['net']}, or pour a net that exists.", items=[z["net"]])


@rule("P07", "Left off the board", "board", WARNING)
def unplaced(ctx):
    """A symbol that has a footprint but isn't on the board, while the parts around it are."""
    b = ctx.board
    if not b.exists:
        return
    for ref, dev in ctx.ckt.devices.items():
        s = ctx.ckt.symbols[ref]
        if ref in b.placement or s.get("off_board") or dev.category in ("Module", "Source", "Load"):
            continue
        if footprint(b.footprint_name(ref)):
            yield found(f"{ref} isn't placed on the board.", "Place it, or mark it off-board.", symbols=[ref])
