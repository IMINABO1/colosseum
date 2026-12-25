"""Close-ups: where to look for something named in plain words, what is connected to it, and whether the text comes out large enough to read."""
from __future__ import annotations

import difflib
from dataclasses import replace

from .. import view as screen
from ..doc import CommandError
from ..elec.circuit import Circuit
from ..elec.library import value_text
from .display import Drawing, Op
from .views import VIEWS

ROOM = {"schematic": 5.0, "wiring": 14.0, "board": 2.0}       # surroundings on each side, in the drawing's own units
LEAST = {"schematic": 38.0, "wiring": 110.0, "board": 11.0}     # nothing is shown closer than this many units across
FLAT, TALL = .65, 1.1       # the height of a close-up, as a share of its width
READABLE = 5.0      # px, the height of a capital letter
ROWS, EACH = 70, 8      # lines in a list of connections, and pins named on one line


def _table(ckt: Circuit) -> dict[str, tuple[str, str]]:
    """Everything that has a name: what kind of thing it is, and its key. A symbol wins over a net of the same name."""
    c, pcb, out = ckt.c, ckt.data["pcb"], {}

    def add(kind, names, key=None):
        for n in names:
            out.setdefault(n, (kind, key or n))
    add("symbol", ckt.symbols)
    add("wire", c["wires"])
    pins = [(r, p) for r, dev in ckt.devices.items() if dev for p in dev.pins]
    for part in (lambda p: p.name, lambda p: p.num, lambda p: p.num.split(".")[-1]):
        for r, p in pins:
            add("pin", [f"{r}.{part(p)}"], f"{r}.{p.name}")
    for net, labels in ckt.names.items():
        add("net", [net, *labels], net)
    for kind, names in (("label", c["labels"]), ("junction", c["junctions"]), ("track", pcb.get("tracks", {})), ("track", pcb.get("vias", {}))):
        add(kind, names)
    return out


def _find(ckt: Circuit, what: str, view: str) -> tuple[str, str]:
    table = _table(ckt)
    if what in table:
        return table[what]
    loose = {}
    for n, hit in table.items():
        loose.setdefault(n.casefold(), hit)
    if what.casefold() in loose:
        return loose[what.casefold()]
    if what in ckt.data["assembly"]["components"]:
        raise CommandError(f"{what} is a part of the 3D model, so it isn't in the {view}. Look at the model instead.")
    ref = next((r for r in ckt.symbols if r.casefold() == what.partition(".")[0].casefold()), None)
    if ref and "." in what and ckt.devices[ref]:
        raise CommandError(f"{ref} has no pin {what.partition('.')[2]!r}; its pins are {', '.join(p.name for p in ckt.devices[ref].pins)}")
    refs = [r for r in ckt.symbols if view != "board" or r in ckt.data["pcb"].get("placement", {})]
    pool = [*refs, *(n for labels in ckt.names.values() for n in labels), *(ckt.c["wires"] if view != "board" else ())]
    lower = {n.casefold(): n for n in reversed(pool)}
    near = [lower[n] for n in difflib.get_close_matches(what.casefold(), lower, 8, .6)]
    near += [r for r in refs if r.rstrip("0123456789").casefold() == what.rstrip("0123456789").casefold() and r not in near]
    raise CommandError(f"there is no {what!r} in the {view}" + (f"; did you mean {', '.join(near[:8])}?" if near else f" (have: {', '.join(pool[:12]) or 'nothing yet'})"))


def _tags(d: Drawing, ckt: Circuit, what: str, view: str) -> set[str]:
    """The tags of what is drawn for something named in plain words."""
    kind, key = _find(ckt, what, view)
    have = {h.tag for h in d.hits}
    ends = lambda eps: {f"{k}:{ep}" for ep in eps for k in ("pin", "pad", "label", "junction")}
    if kind == "symbol":
        screen.find(ckt.data, key, view)
        want = {f"symbol:{key}", f"part:{key}"} | {t for t in have if t.startswith((f"pin:{key}.", f"pad:{key}."))}
    elif kind == "track":
        want = {f"track:{key}"}
    else:
        wire = ckt.c["wires"].get(key) if kind == "wire" else None
        want = {f"wire:{key}"} if wire else ends([key]) if kind != "net" else set()
        if wire and not want & have:
            want = ends([wire["from"], wire["to"]])
        if kind != "pin" and not want & have:       # drawn as something else here, so show its whole net
            net = key if kind == "net" else ckt.net_of[wire["from"] if wire else key]
            copper = {k: v for t in ("tracks", "vias") for k, v in ckt.data["pcb"].get(t, {}).items()}
            want = ends(ckt.nets[net]) | {f"wire:{w}" for w in ckt.wires_on(net)} | {f"net:{net}"} | {f"track:{k}" for k, v in copper.items() if v["net"] == net}
    if not want & have:
        raise CommandError(f"{what} isn't drawn in the {view}." + (" Show it in the schematic instead." if view != "schematic" else ""))
    return want & have


def framed(box, room: float, least: float, within=None) -> tuple:
    """A box with room around it, in a shape that suits a picture, kept inside `within` where it fits."""
    x0, y0, x1, y1 = box
    w, h = max(x1 - x0 + 2 * room, least), y1 - y0 + 2 * room
    h = max(h, w * FLAT)
    w = max(w, h / TALL)
    x, y = (x0 + x1 - w) / 2, (y0 + y1 - h) / 2
    if within:
        a, b, c, e = within
        x = min(max(x, a), c - w) if w < c - a else x
        y = min(max(y, b), e - h) if h < e - b else y
    return x, y, x + w, y + h


def area(d: Drawing, data: dict, names: list[str], view: str, room: float | None = None) -> tuple[tuple, list[str]]:
    """Where to look for the named things: a box for render_png, and the other symbols and net labels that are in it.
    names: symbols (U1), pins (U1.OUT or U1.5), wires (W4), nets and labels (GND). room: surroundings on each side, in grid squares on the schematic and mm elsewhere."""
    if view not in VIEWS:
        raise CommandError(f"view must be one of {', '.join(VIEWS)}")
    names = [names] if isinstance(names, str) else names
    if not names:
        raise CommandError("name at least one thing to look at")
    ckt = Circuit(data)
    tags = set().union(*(_tags(d, ckt, n, view) for n in names))
    x0, y0, x1, y1 = d.extent or d.box()
    slack = 0 if d.extent else ROOM[view]       # captions hang out below the parts
    box = framed(d.box(tags), ROOM[view] if room is None else room, LEAST[view], (x0 - slack, y0 - slack, x1 + slack, y1 + slack))
    asked = {key for kind, key in (_find(ckt, n, view) for n in names) if kind in ("symbol", "net")}
    others, m = [], d.unit      # render_png adds this margin
    for h in d.hits:
        kind, _, key = h.tag.partition(":")
        if kind == "label":
            key = ckt.c["labels"][key]["net"]
        if kind in ("symbol", "part", "label") and key not in asked and h.pts[0][0] < box[2] + m and h.pts[1][0] > box[0] - m and h.pts[0][1] < box[3] + m and h.pts[1][1] > box[1] - m:
            others.append(key)
    return box, list(dict.fromkeys(others))


def label_pads(d: Drawing) -> Drawing:
    """The same board drawing with a name on the pads that were too narrow for one, written along the pad."""
    done = {(round(o.pts[0][0], 2), round(o.pts[0][1], 2)) for o in d.ops if o.kind == "text"}
    extra = []
    for h in d.hits:
        if not h.tag.startswith("pad:"):
            continue
        (x0, y0), (x1, y1) = h.pts
        x, y, w, t = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        name = h.tag.partition(".")[2]
        if (round(x, 2), round(y, 2)) not in done:
            extra.append(Op("text", [(x, y)], (1, 1, 1, .95), text=name, size=min(.55, max(w, t) / (len(name) * .85 + .3), min(w, t) * .7), ax="c", rot=90 if t > w else 0))
    return replace(d, ops=[*d.ops, *extra])


def unreadable(d: Drawing, box=None, width: int = 1400, margin: float = 1.0) -> str:
    """How much of the text comes out too small to read when render_png draws this box at this width, or "" when all of it is fine."""
    x0, y0, x1, y1 = box or d.box() or (0, 0, 10, 10)
    m = margin * d.unit
    k = min(width / (x1 - x0 + 2 * m), 2400 / (y1 - y0 + 2 * m))        # as in display.picture
    inside = lambda p: x0 - m <= p[0] <= x1 + m and y0 - m <= p[1] <= y1 + m
    high = [o.size * k for o in d.ops if o.kind == "text" and inside(o.pts[0])] + [max(t.size * k, 3) for t in d.tags if inside(t.at)]
    small = [h for h in high if h < READABLE]
    if not small:
        return ""
    return f"{len(small)} of the {len(high)} texts in this picture {'is' if len(small) == 1 else 'are'} too small to read, with letters down to {min(small):.1f} px high. " + \
        ("Name fewer things, or things closer together, for a sharper close-up." if box and tuple(box) != d.box() else "Name the parts you want to look at for a close-up.")


def _some(eps: list[str], most=EACH) -> str:
    return ", ".join(eps[:most]) + (f" and {len(eps) - most} more" if len(eps) > most else "")


def _pin_row(ckt: Circuit, ep: str, p, name: str, told: set) -> str:
    """told: the busy nets already listed, so that ground isn't spelled out again for every pin on it."""
    num, net = p.num.split(".")[-1], ckt.net_of[ep]
    rest = [m for m in ckt.pins_on(net) if m != ep]
    title = f"{name} (pin {num})" if num != p.name else name if name == ep else f"pin {num}"
    again = net in told
    if len(rest) > EACH:
        told.add(net)
    return f"{title}: net {net}, " + ("as above" if again else f"with {_some(rest)}" if rest else "nothing else on it")


def _about(ckt: Circuit, kind: str, key: str, told: set) -> list[str]:
    if kind == "symbol":
        dev, sym = ckt.devices[key], ckt.symbols[key]
        if dev is None:
            return [f"{key}: unknown type {sym['type']}"]
        value = value_text(dev, sym)
        rows = [f"{key}: {dev.title}" + (f", {value}" if value and value != dev.title else "")]
        wired = {ep for w in ckt.c["wires"].values() for ep in (w["from"], w["to"])}
        rows += [f"  {_pin_row(ckt, f'{key}.{p.name}', p, p.name, told)}" for p in dev.pins if f"{key}.{p.name}" in wired]
        loose = [p.name if p.num.split(".")[-1] == p.name else f"{p.name} (pin {p.num.split('.')[-1]})" for p in dev.pins if f"{key}.{p.name}" not in wired]
        return rows + ([f"  Not wired: {_some(loose, 40)}"] if loose else [])
    if kind == "pin":
        return [_pin_row(ckt, key, ckt.pin(key), key, told)]
    if kind == "wire":
        w = ckt.c["wires"][key]
        net = ckt.net_of[w["from"]]
        rest = [m for m in ckt.pins_on(net) if m not in (w["from"], w["to"])]
        look = [text.format(w[k]) for k, text in (("awg", "AWG {}"), ("color", "{}")) if k in w]
        return [f"{key}: {w['from']} to {w['to']}, net {net}" + "".join(f", {t}" for t in look) + (f", also with {_some(rest)}" if rest else "")]
    if kind == "track":
        t = ckt.data["pcb"].get("tracks", {}).get(key)
        if t is None:
            return [f"{key}: via, net {ckt.data['pcb']['vias'][key]['net']}"]
        return [f"{key}: copper track on the {t['layer']}, {t['w']:g} mm wide, net {t['net']}"]
    net = key if kind == "net" else ckt.net_of[key]
    pins = ckt.pins_on(net)
    return [("" if kind == "net" else f"{key}: ") + f"net {net}, {len(pins)} pin{'s' * (len(pins) != 1)}: {_some(pins, 40) or 'none'}"]


def snapshot(data: dict, view: str, names: list[str]) -> str:
    """The exact connections of the named things, to read beside their close-up."""
    ckt, rows, cut, late, told = Circuit(data), [], 0, [], set()
    for what in dict.fromkeys([names] if isinstance(names, str) else names):
        kind, key = _find(ckt, what, view)
        new = _about(ckt, kind, key, told)
        fits = max(ROWS - len(rows), 0)
        rows += new[:fits]
        if len(new) > fits:
            cut += len(new) - fits
            late.append(key)
    return "\n".join(rows + ([f"Left out: {cut} more line{'s' * (cut != 1)}, about {_some(late, 12)}. Name fewer things to see them."] if cut else []))
