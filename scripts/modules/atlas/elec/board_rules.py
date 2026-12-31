"""Board rules: what a fab house and the current through each track require."""
from __future__ import annotations

import itertools
import math
import re
from collections import Counter

from ..rules import WARNING, digest, found, rule
from .board import LAYERS, _boxes, distance, meeting, width_for
from .copper_current import track_amps
from .library import fmt
from .parts import NOBODY_SELLS
from .place import ROOM, belongs, lacks_footprint
from . import sourcing  # noqa: F401


@rule("P01", "Copper too close", "board")
def clearance(ctx):
    """Copper on different nets must keep the board's clearance. Touching copper is a short."""
    b = ctx.board
    if not b.exists:
        return
    need, seen, close = b.rules["clearance"], set(), []
    for x, y in itertools.combinations(b.items, 2):
        if (x.net is not None and x.net == y.net) or not set(x.layers) & set(y.layers) or not _boxes(x.box, y.box, need):
            continue
        d = distance(x, y)
        key = tuple(sorted((x.id, y.id)))
        if d < need - 1e-3 and key not in seen:
            seen.add(key)
            close.append((x, y, d, [round(v, 2) for v in meeting(x, y)]))
    while close:
        # One track laid across others is one mistake, however much it touches. The newest is the likeliest to be it.
        count = Counter(i.id for x, y, *_ in close for i in (x, y) if i.kind == "track")
        worst = max(count, key=lambda i: (count[i], int(re.sub(r"\D", "", i) or 0)), default=None)
        if worst is None or count[worst] < 3:
            break
        mine = sorted((c for c in close if worst in (c[0].id, c[1].id)), key=lambda c: c[2] > 0)
        close = [c for c in close if c not in mine]
        track = next(i for i in mine[0][:2] if i.id == worst)
        others, shorts = [next(i.id for i in c[:2] if i.id != worst) for c in mine], sum(c[2] <= 0 for c in mine)
        did = " and ".join(([f"touches {shorts} other thing{'s' * (shorts != 1)}"] if shorts else []) + ([f"comes too close to {len(mine) - shorts}{' more' if shorts else ' other things'}"] if len(mine) > shorts else []))
        all_of_it = [need, sorted([i, max(round(c[2], 3), 0)] for i, c in zip(others, mine))]
        yield found(f"The {track.net} track {worst} {did}: {', '.join(others[:4])}{f' and {len(others) - 4} more' if len(others) > 4 else ''}." + (" That is a short circuit on the board." if shorts else ""),
                    f"Delete {worst}, and if its ends still need joining, lead it round them.", title="Short circuit on the board" if shorts else "", bound=digest(all_of_it), measured=max(round(mine[0][2], 3), 0), limit=need, unit="mm",
                    items=[worst, *others], nets=[track.net], tracks=[worst], point=mine[0][3], points=[c[3] for c in mine], places=shorts or len(mine))
    for x, y, d, at in close:
        where = {"items": [x.id, y.id], "nets": [n for n in (x.net, y.net) if n], "point": at}
        if d <= 0:
            yield found(f"{x.id} ({x.net}) touches {y.id} ({y.net}). That is a short circuit on the board.", "Move or reroute one of them.",
                        title="Short circuit on the board", measured=0, limit=need, unit="mm", **where)
        else:
            yield found(f"{x.id} and {y.id} are {d:.2f} mm apart; {need:g} mm is the minimum.", "Move or reroute one of them.", measured=round(d, 3), limit=need, unit="mm", **where)


@rule("P02", "Track too thin for its current", "board", rise_c=10.0)
def track_width(ctx):
    """IPC-2221: a track that carries too much current for its width heats up. On an inner layer, where no air cools it, it must be wider."""
    b = ctx.board
    if not b.exists:
        return
    amps, thin = track_amps(ctx.ckt, ctx.dc, b), {}
    for tid, t in ctx.data["pcb"].get("tracks", {}).items():
        need = width_for(amps.get(tid, 0), ctx.limit("P02", "rise_c"), b.copper_mm(t["layer"]), t["layer"] not in LAYERS)
        if t["w"] < need - 1e-3:
            thin.setdefault(t["net"], []).append((need, tid, t["w"]))
        if t["w"] < b.rules["min_track"] - 1e-6:
            yield found(f"Track {tid} is {t['w']:g} mm wide; {b.rules['min_track']:g} mm is the thinnest that can be made.", f"Widen it to {b.rules['min_track']:g} mm.",
                        title="Track too thin to make", measured=t["w"], limit=b.rules["min_track"], unit="mm", nets=[t["net"]], items=[tid])
    for net, tracks in thin.items():
        need, tid, w = max(tracks)
        inside = ctx.data["pcb"]["tracks"][tid]["layer"] not in LAYERS
        yield found(f"Track {tid} on {net} is {w:g} mm wide and carries {fmt(amps[tid], 'A')}; it needs {need:.2f} mm{' inside the board' * inside}.",
                    f"Widen it to {math.ceil(need * 10) / 10:g} mm{', or move it to the top or bottom' * inside}.", measured=w, limit=round(need, 2), unit="mm", nets=[net], items=[t for _, t, _ in sorted(tracks, reverse=True)])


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
    """Two components need the same space, or the leads of one come through under one on the other side."""
    b = ctx.board
    if not b.exists:
        return
    for x, y in itertools.combinations(b.parts, 2):
        if b.clash(x, y):
            yield found(f"{x} and {y} overlap." if b.side(x) == b.side(y) else f"{x} and {y} are on opposite sides, but the leads of one come through under the other.", "Move one of them.", symbols=[x, y])
    for r in (r for r in b.parts if b.parts[r].court != (0, 0, 0, 0)):
        c = b.court(r)
        for h in b.holes:
            (hx, hy), rad = h["at"], h["d"] / 2 + ROOM
            if c[0] < hx + rad and c[2] > hx - rad and c[1] < hy + rad and c[3] > hy - rad:
                yield found(f"{r} sits over the mounting hole at ({hx:g}, {hy:g}), so a screw head won't fit.", "Move it away.", severity=WARNING, symbols=[r], point=[hx, hy])


@rule("P08", "Pour joined to nothing", "board", WARNING)
def loose_pour(ctx):
    """A filled area on a net that doesn't exist fills nothing useful."""
    for z in ctx.board.pcb.get("pours", []) if ctx.board.exists else ():
        if z["net"] not in ctx.ckt.nets:
            yield found(f"The {z['layer']} pour is on {z['net']}, and the circuit has no net with that name.", f"Name a net {z['net']}, or pour a net that exists.", items=[z["net"]])


@rule("P18", "Package is only a stand-in", "board", WARNING)
def made_up_package(ctx):
    """Colosseum made up the package and pin numbers of this part, because nobody sells it or its real package isn't known. A release waits until it is replaced or accepted."""
    b = ctx.board
    if not b.exists:
        return
    for ref in b.placement:
        dev = ctx.ckt.devices.get(ref)
        if dev is None or dev.type not in NOBODY_SELLS and "chip" not in ctx.data["circuit"]["devices"].get(dev.type, {}):
            continue
        package = b.footprint_name(ref)
        yield found(f"{ref} is {dev.title}, which has no real package here: Colosseum made up the {package} and which pin is on which leg.",
                    "Put the real part in its place, with its pins from the datasheet. If something with exactly these legs goes there, accept this and say what.", bound=digest([package, sorted((p.name, p.num) for p in dev.pins)]), symbols=[ref])


@rule("P07", "Left off the board", "board", WARNING)
def unplaced(ctx):
    """A part of the circuit that belongs on the board but isn't on it, or can't be because it has no footprint. A release waits until it is placed or accepted, because the board would be made without it."""
    b, ckt = ctx.board, ctx.ckt
    if not b.exists:
        return
    on = set(belongs(ckt))
    for ref, dev in ckt.devices.items():
        if dev is None or ref in b.placement or ref not in on and not lacks_footprint(ckt, ref):
            continue
        yield found(f"{ref} isn't placed on the board." if ref in on else f"{ref} has no footprint, so it isn't on the board.",
                    ("Place it." if ref in on else "Choose a footprint and place it.") + " If it is wired by hand or left out on purpose, accept this and say so.",
                    bound=digest([ckt.symbols[ref]["type"], sorted((p.name, ckt.net_of[f"{ref}.{p.name}"]) for p in dev.pins)]), symbols=[ref])
