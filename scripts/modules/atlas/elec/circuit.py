"""The circuit graph: symbols, labels and junctions joined by wires. Nets follow from the graph.

A wire end is "U1.VCC" (a pin), or the id of a label or junction. Because wires name what they
connect, moving a symbol never disconnects it, and the schematic, wiring and board views always agree.
"""
from __future__ import annotations

import heapq
import math
from collections import defaultdict

from ..doc import CommandError, Design, check_id, command, fresh_id, get, numbers, quarter_turn, real
from .footprints import bring
from .library import DEVICES, DIRS, Device, check_spec, device, drawn, inner, props_of, read_props

LABEL_KINDS = ("ground", "power", "signal")


def rotate(x, y, rot, mirror=False):
    if mirror:
        x = -x
    for _ in range(int(rot // 90) % 4):
        x, y = -y, x
    return x, y


class Circuit:
    """Read-only view of the circuit with nets resolved."""

    def __init__(self, data: dict):
        self.data = data
        self.c = data["circuit"]
        self.celsius: float = data.get("surroundings", {}).get("temperature", 27.0)
        self.left_out: set[str] = set()     # boards whose program the person chose to simulate without
        self.symbols: dict = self.c["symbols"]
        self.devices: dict[str, Device] = {r: device(self.c, s["type"]) for r, s in self.symbols.items()}
        for r, s in self.symbols.items():
            if s.get("drawn") and self.devices[r]:
                self.devices[r] = drawn(self.devices[r], s["drawn"])
        for spec in data["pcb"].get("footprints", {}).values():
            bring(spec)
        self._nets()

    def _nets(self):
        parent: dict[str, str] = {}

        def find(a):
            parent.setdefault(a, a)
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def join(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for r, dev in self.devices.items():
            for p in (*(p.name for p in dev.pins), *inner(dev.model)) if dev else ():
                find(f"{r}.{p}")
        for j in self.c["junctions"]:
            find(j)
        for w in self.c["wires"].values():
            join(w["from"], w["to"])
        first: dict[str, str] = {}
        for lid, lab in self.c["labels"].items():
            find(lid)
            join(first.setdefault(lab["net"], lid), lid)
        groups = defaultdict(list)
        for n in parent:
            groups[find(n)].append(n)
        self.nets: dict[str, list[str]] = {}
        self.net_of: dict[str, str] = {}
        self.names: dict[str, list[str]] = {}

        for members in sorted(groups.values(), key=lambda m: sorted(m)[0]):
            labels = sorted({self.c["labels"][m]["net"] for m in members if m in self.c["labels"]},
                            key=lambda n: (n.upper() not in ("GND", "0V"), n))
            pins = sorted(m for m in members if "." in m)
            if labels:
                name = labels[0]
            elif len(pins) > 1:
                name = f"N-{pins[0]}"
            else:

                name = f"unconnected-{pins[0] if pins else members[0]}"
            self.nets[name] = sorted(members)
            self.names[name] = labels
            for m in members:
                self.net_of[m] = name

    def pins_on(self, net: str) -> list[str]:
        return [m for m in self.nets.get(net, ()) if "." in m and ".*" not in m]

    def pin(self, ep: str):
        ref, _, name = ep.partition(".")
        dev = self.devices.get(ref)
        return dev.pin(name) if dev else None

    def pin_pos(self, ep: str):
        """Where a wire attaches, and which way it leaves."""
        if ep in self.c["labels"]:
            lab = self.c["labels"][ep]
            out = {"ground": (0, 1), "power": (0, -1)}.get(lab.get("kind"), (-1, 0))
            return tuple(lab["at"]), rotate(*out, lab.get("rot", 0))
        if ep in self.c["junctions"]:
            return tuple(self.c["junctions"][ep]["at"]), None
        ref, _, _ = ep.partition(".")
        s, p = self.symbols[ref], self.pin(ep)
        x, y = rotate(p.x, p.y, s.get("rot", 0), s.get("mirror", False))
        return (s["at"][0] + x, s["at"][1] + y), rotate(*DIRS[p.out], s.get("rot", 0), s.get("mirror", False))

    def body_box(self, ref: str, piece=None):
        s, dev = self.symbols[ref], self.devices[ref]
        x0, y0, x1, y1 = piece[:4] if piece else dev.body
        pts = [rotate(x, y, s.get("rot", 0), s.get("mirror", False)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        ax, ay = s["at"]
        return ax + min(p[0] for p in pts), ay + min(p[1] for p in pts), ax + max(p[0] for p in pts), ay + max(p[1] for p in pts)

    def body_boxes(self, ref: str) -> list:
        """One box, or one for each piece of a chip that is drawn in several places, with the piece's letter."""
        return [(self.body_box(ref, p), p[4]) for p in self.devices[ref].pieces] or [(self.body_box(ref), "")]

    def wires_on(self, net: str) -> list[str]:
        return [w for w, d in self.c["wires"].items() if self.net_of[d["from"]] == net]

    def path(self, a: str, b: str) -> list[str]:
        """Wires on the shortest route between two connected points; labels with the same name jump for free."""
        adj = defaultdict(list)
        for wid, w in self.c["wires"].items():
            adj[w["from"]].append((w["to"], wid))
            adj[w["to"]].append((w["from"], wid))
        by_net = defaultdict(list)
        for lid, lab in self.c["labels"].items():
            by_net[lab["net"]].append(lid)
        q, seen = [(0, a, ())], set()
        while q:
            cost, at, used = heapq.heappop(q)
            if at == b:
                return list(used)
            if at in seen:
                continue
            seen.add(at)
            for nxt, wid in adj[at]:
                heapq.heappush(q, (cost + 1, nxt, (*used, wid)))
            if at in self.c["labels"]:
                for other in by_net[self.c["labels"][at]["net"]]:
                    if other != at:
                        heapq.heappush(q, (cost + .1, other, used))
        return []

    def routes(self) -> dict[str, list]:
        """Drawn path of each wire: the stored corner points, or an automatic right-angled route."""
        blocked = set()
        for r in self.symbols:
            if self.devices[r] is None:
                continue
            for (x0, y0, x1, y1), _ in self.body_boxes(r):
                for x in range(math.ceil(x0), math.floor(x1) + 1):
                    for y in range(math.ceil(y0), math.floor(y1) + 1):
                        blocked.add((x, y))
        pins = {}
        for r, dev in self.devices.items():
            for p in dev.pins if dev else ():
                ep = f"{r}.{p.name}"
                pins[self.pin_pos(ep)[0]] = self.net_of[ep]
        used: dict[tuple, str] = {}
        out = {}
        order = sorted(self.c["wires"].items(), key=lambda kv: (not kv[1].get("via"), _span(self, kv[1])))
        for wid, w in order:
            (a, da), (b, db) = self.pin_pos(w["from"]), self.pin_pos(w["to"])
            net = self.net_of[w["from"]]
            if w.get("via"):
                pts = _square([a, *map(tuple, w["via"]), b])
            else:
                pts = route(a, da, b, db, blocked, pins, used, net) or _square([a, b])
            out[wid] = pts
            for p, q in zip(pts, pts[1:]):
                for cell, horizontal in _cells(p, q):
                    used[(cell, horizontal)] = net
        return out


def _span(c, w):
    (a, _), (b, _) = c.pin_pos(w["from"]), c.pin_pos(w["to"])
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _cells(p, q):
    dx, dy = (q[0] > p[0]) - (q[0] < p[0]), (q[1] > p[1]) - (q[1] < p[1])
    n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1])))
    for i in range(n + 1):
        yield (round(p[0] + dx * i), round(p[1] + dy * i)), dx != 0


def _square(pts):
    out = [pts[0]]
    for q in pts[1:]:
        p = out[-1]
        if p[0] != q[0] and p[1] != q[1]:
            out.append((q[0], p[1]))
        if q != out[-1]:
            out.append(q)
    return simplify(out)


def simplify(pts):
    out = []
    for p in pts:
        if out and out[-1] == p:
            continue
        if len(out) > 1 and ((out[-1][0] == out[-2][0] == p[0]) or (out[-1][1] == out[-2][1] == p[1])):
            out[-1] = p
        else:
            out.append(p)
    return out


def route(a, da, b, db, blocked, pins, used, net, limit=12000):
    """A* on the grid: short, few bends, around symbols, never along another net's wire."""
    a, b = (round(a[0]), round(a[1])), (round(b[0]), round(b[1]))
    if a == b:
        return [a, b]
    m = 8
    x0, x1 = min(a[0], b[0]) - m, max(a[0], b[0]) + m
    y0, y1 = min(a[1], b[1]) - m, max(a[1], b[1]) + m
    want_end = (-db[0], -db[1]) if db else None
    q = [(0, 0, a, da if da else (0, 0), None)]
    best, came = {}, {}
    count = 0
    while q:
        _, g, at, d, prev = heapq.heappop(q)
        key = (at, d)
        if key in came:
            continue
        came[key] = prev
        if at == b:
            pts = [at]
            k = key
            while came[k]:
                k = came[k]
                pts.append(k[0])
            return simplify(pts[::-1])
        count += 1
        if count > limit:
            return None
        for nd in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if d != (0, 0) and nd == (-d[0], -d[1]):
                continue
            if at == a and da and nd != tuple(da):
                continue
            n = (at[0] + nd[0], at[1] + nd[1])
            if not (x0 <= n[0] <= x1 and y0 <= n[1] <= y1):
                continue
            if n != b and (n in blocked or pins.get(n, net) != net or n in pins):
                continue
            if n == b and want_end and nd != want_end:
                continue
            cost = 1.0 + (0 if nd == d or d == (0, 0) else 2.5)
            hor = nd[0] != 0
            same = used.get((n, hor))
            if same is not None and same != net and used.get((at, hor)) == same:
                cost += 40
            elif same is not None and same != net:
                cost += 6
            if used.get((n, not hor), net) != net:
                cost += .8
            ng = g + cost
            if ng < best.get((n, nd), 1e9):
                best[(n, nd)] = ng
                heapq.heappush(q, (ng + abs(n[0] - b[0]) + abs(n[1] - b[1]), ng, n, nd, key))
    return None


def _endpoint(d: Design, ep: str) -> str:
    c = d.data["circuit"]
    if ep in c["labels"] or ep in c["junctions"]:
        return ep
    ref, dot, name = ep.partition(".")
    if not dot:
        raise CommandError(f"{ep!r} is not a pin, label or junction; write pins as U1.VCC")
    dev = device(c, get(c["symbols"], ref, "symbol")["type"])
    p = dev.pin(name)
    if p is None:
        raise CommandError(f"{ref} ({dev.title}) has no pin {name!r}; its pins are {', '.join(q.name for q in dev.pins)}")
    return f"{ref}.{p.name}"


def _snap(at) -> list:
    return [round(x) for x in numbers(at, 2, "a position")]


def _net_name(net) -> str:
    if not isinstance(net, str) or not net.strip():
        raise CommandError("a net needs a name")
    return net.strip()


def _kind_of(net: str) -> str:
    if net.upper() in ("GND", "0V", "AGND", "PGND", "DGND"):
        return "ground"
    return "power" if net[:1] == "+" or net.upper() in ("VCC", "VDD", "VIN", "VBAT") else "signal"


def _gauge(awg) -> int:
    g = real(awg, "awg", least=0, most=40)
    if g % 1:
        raise CommandError("awg is a whole number from 0 (thick) to 40 (thin)")
    return int(g)


@command
def add_symbol(d: Design, type: str, at: list, ref: str | None = None, props: dict | None = None, rot: int = 0, mirror: bool = False):
    """Place a device on the schematic (grid units, y up). Returns its reference such as "R1".
    See atlas_library for types, pins and properties."""
    c = d.data["circuit"]
    dev = device(c, type)
    if dev is None:
        raise CommandError(f"unknown device {type!r}; types: {', '.join([*DEVICES, *c['devices']])}")
    ref = check_id(ref) if ref else fresh_id(c["symbols"], dev.ref)
    if ref in c["symbols"]:
        raise CommandError(f"{ref} already exists")
    c["symbols"][ref] = {"type": type, "at": _snap(at), "rot": quarter_turn(rot), "mirror": bool(mirror), "props": read_props(dev, {}, props or {})}
    return ref


@command
def define_device(d: Design, type: str, title: str, pins: list, ref: str = "U", props: dict | None = None, units: dict | None = None,
                  model: list | None = None, footprint: str | dict | None = None, source: str = "", origin: str = "", drawn: dict | None = None, assumed: dict | None = None, board: dict | None = None):
    """Add a device from its datasheet. For one another app already has, use atlas_import instead. pins: [{name, num, type, side}], type one of power_in, power_out, ground, input,
    output, bidirectional, passive, open_collector, analog, no_connect; side left/right/top/bottom.
    model: behaviour elements, e.g. [["LOAD","VCC","GND","$amps","$v_min","$v_max","$v_abs_max"]] with those names in props.
    Always give v_min, v_max and v_abs_max for a powered device, and the datasheet link in source. Rule E16 warns about a
    part without a model or a voltage limit; a plain connector only needs amps_max in props. Leave origin, drawn, assumed and board to the importers."""
    check_id(type)
    if type in DEVICES:
        raise CommandError(f"{type} is a built-in device; pick another name")
    spec = {"title": title, "ref": check_id(ref), "pins": pins, "props": props or {}, "units": units or {}, "model": model or [], "footprint": footprint, "source": source}
    if origin:
        spec["origin"] = origin
    if assumed:
        spec["assumed"] = assumed
    if drawn:
        if set(drawn.get("pins", {})) != {p.get("name") for p in pins if isinstance(p, dict)}:
            raise CommandError("the drawing must place every pin")
        spec["drawn"] = drawn
    if board:
        spec["board"] = board
    check_spec(spec, type)
    c = d.data["circuit"]
    names = {p["name"] for p in pins}
    for w in c["wires"].values():
        for end in (w["from"], w["to"]):
            sym, _, pin = end.partition(".")
            if pin and c["symbols"][sym]["type"] == type and pin not in names:
                raise CommandError(f"{end} is wired up, so {type} must keep its pin {pin}")
    c["devices"][type] = spec
    return type


@command
def set_behaviour(d: Design, type: str, props: dict, model: list, units: dict | None = None, source: str = ""):
    """Give a device of this design, such as an imported one, its electrical limits and behaviour from the datasheet. Its pins and footprint stay.
    props and model are as in define_device, e.g. {"amps": 0.012, "v_min": 3.0, "v_max": 3.6, "v_abs_max": 4.0} and [["LOAD","VDD","GND","$amps","$v_min","$v_max","$v_abs_max"]].
    Rule E21 stops calling a value assumed once you give it here."""
    devices = d.data["circuit"]["devices"]
    old = get(devices, type, "device of this design")
    spec = {**old, "props": {**old["props"], **props}, "model": model, "units": {**old["units"], **(units or {})}, "source": source or old["source"]}
    check_spec(spec, type)
    same = [list(m) for m in model] == [list(m) for m in old["model"]]
    spec["assumed"] = {k: text for k, text in old.get("assumed", {}).items() if k not in props and (same or k in spec["props"])}
    if not spec["assumed"]:
        del spec["assumed"]
    devices[type] = spec


@command
def set_props(d: Design, ref: str, props: dict):
    """Change a symbol's values, e.g. {"ohms": "4k7"} or {"pins": {"D9": "high"}} on an Arduino."""
    c = d.data["circuit"]
    s = get(c["symbols"], ref, "symbol")
    s["props"].update(read_props(device(c, s["type"]), s["props"], props))


@command
def move_symbol(d: Design, ref: str, at: list | None = None, rot: int | None = None, mirror: bool | None = None):
    """Move, rotate or mirror a symbol. Wires stay connected."""
    s = get(d.data["circuit"]["symbols"], ref, "symbol")
    if at is not None:
        s["at"] = _snap(at)
    if rot is not None:
        s["rot"] = quarter_turn(rot)
    if mirror is not None:
        s["mirror"] = bool(mirror)
    _forget_corners(d, lambda ep: ep.startswith(ref + "."))


def _forget_corners(d, touches):
    for w in d.data["circuit"]["wires"].values():
        if touches(w["from"]) or touches(w["to"]):
            w.pop("via", None)


@command
def rename_symbol(d: Design, ref: str, to: str):
    """Change a reference, e.g. R1 to R7."""
    c = d.data["circuit"]
    get(c["symbols"], ref, "symbol")
    if check_id(to) in c["symbols"]:
        raise CommandError(f"{to} already exists")
    c["symbols"] = {to if k == ref else k: v for k, v in c["symbols"].items()}
    for w in c["wires"].values():
        for end in ("from", "to"):
            if w[end].startswith(ref + "."):
                w[end] = to + w[end][len(ref):]
    for table in (d.data["wiring"]["modules"], d.data["pcb"].get("placement", {})):
        if ref in table:
            table[to] = table.pop(ref)
    from .. import harness
    from ..mech import wired
    from . import programs
    for m in (programs, wired, harness):
        m.renamed(d.data, ref, to)


@command
def delete_symbol(d: Design, ref: str):
    """Remove a symbol and the wires on its pins."""
    c = d.data["circuit"]
    get(c["symbols"], ref, "symbol")
    del c["symbols"][ref]
    for wid in [k for k, w in c["wires"].items() if w["from"].startswith(ref + ".") or w["to"].startswith(ref + ".")]:
        del c["wires"][wid]
    d.data["wiring"]["modules"].pop(ref, None)
    d.data["pcb"].get("placement", {}).pop(ref, None)
    from .. import harness
    from ..mech import wired
    from . import programs
    for m in (programs, wired, harness):
        m.deleted(d.data, ref)
    _tidy(d)


def _tidy(d):
    """Drop junctions that no longer join anything, and merge wires through 2-way ones. Wires of different gauge stay apart."""
    c = d.data["circuit"]
    changed = True
    while changed:
        changed = False
        for j in list(c["junctions"]):
            on = [k for k, w in c["wires"].items() if j in (w["from"], w["to"])]
            if len(on) == 2:
                w1, w2 = c["wires"][on[0]], c["wires"][on[1]]
                real_wires = [w for w in (w1, w2) if w.get("awg") is not None or w.get("length_mm")]
                if len({w.get("awg") for w in real_wires}) > 1:
                    continue
                a = w1["from"] if w1["to"] == j else w1["to"]
                b = w2["from"] if w2["to"] == j else w2["to"]
                del c["wires"][on[1]]
                if a == b:
                    del c["wires"][on[0]]
                else:
                    length = sum(w.get("length_mm") or 0 for w in real_wires)
                    c["wires"][on[0]] = {**{k: v for w in (w2, w1) for k, v in w.items() if k != "via"}, "from": a, "to": b, **({"length_mm": length} if length else {})}
            elif len(on) > 2:
                continue
            else:
                for k in on:
                    del c["wires"][k]
            del c["junctions"][j]
            changed = True


@command
def connect(d: Design, a: str, b: str, id: str | None = None, via: list | None = None, awg: int | None = None, color: str | None = None):
    """Wire two points together: pins ("U1.VCC"), labels or junctions. via: optional corner points on the schematic.
    awg and color describe the real wire in the wiring view."""
    c = d.data["circuit"]
    a, b = _endpoint(d, a), _endpoint(d, b)
    if a == b:
        raise CommandError("a wire needs two different ends")
    for wid, w in c["wires"].items():
        if {w["from"], w["to"]} == {a, b}:
            set_wire(d, wid, via=via, awg=awg, color=color)
            return wid
    wid = check_id(id) if id else fresh_id(c["wires"], "W")
    if wid in c["wires"]:
        raise CommandError(f"wire {wid} already exists")
    w = {"from": a, "to": b}
    if via:
        w["via"] = [_snap(p) for p in via]
    if awg is not None:
        w["awg"] = _gauge(awg)
    if color:
        w["color"] = color
    c["wires"][wid] = w
    for end, other in ((a, b), (b, a)):
        _turn_flag(d, end, other)
    return wid


def _turn_flag(d: Design, end: str, other: str):
    lab = d.data["circuit"]["labels"].get(end)
    if lab is None or lab["kind"] != "signal" or "rot" in lab:
        return
    (px, py), out = Circuit(d.data).pin_pos(other)
    dx, dy = lab["at"][0] - px, lab["at"][1] - py
    if not dx and not dy:
        dx, dy = out or (1, 0)
    lab["rot"] = (0 if dx > 0 else 180) if abs(dx) >= abs(dy) else (90 if dy > 0 else 270)


@command
def branch(d: Design, wire: str, at: list, to: str | None = None):
    """Tee off a wire: puts a junction on it at a grid point and, if `to` is given, wires that to it.
    A real length is shared between the two halves in the proportion they are drawn."""
    c = d.data["circuit"]
    w = get(c["wires"], wire, "wire")
    j = fresh_id(c["junctions"], "J_")
    at = _snap(at)
    ckt = Circuit(d.data)
    near, far = (abs(p[0] - at[0]) + abs(p[1] - at[1]) for p in (ckt.pin_pos(w["from"])[0], ckt.pin_pos(w["to"])[0]))
    c["junctions"][j] = {"at": at}
    b, w["to"] = w["to"], j
    w.pop("via", None)
    rest = {**{k: v for k, v in w.items() if k in ("awg", "color")}, "from": j, "to": b}
    if length := w.pop("length_mm", None):
        w["length_mm"] = round(length * (near / (near + far) if near + far else .5), 3)
        rest["length_mm"] = round(length - w["length_mm"], 3)
    c["wires"][fresh_id(c["wires"], "W")] = rest
    if to:
        connect(d, j, to)
    return j


@command
def set_wire(d: Design, wire: str, via: list | None = None, awg: int | None = None, color: str | None = None, length_mm: float | None = None):
    """Set a wire's corner points, gauge, colour or real length (used for voltage drop)."""
    w = get(d.data["circuit"]["wires"], wire, "wire")
    if via is not None:
        w["via"] = [_snap(p) for p in via]
    for k, v in (("awg", None if awg is None else _gauge(awg)), ("color", color), ("length_mm", None if length_mm is None else real(length_mm, "length_mm", least=0))):
        if v is not None:
            w[k] = v


@command
def disconnect(d: Design, wire: str | list):
    """Delete a wire, or a list of wires."""
    wires = d.data["circuit"]["wires"]
    for w in {wire} if isinstance(wire, str) else dict.fromkeys(wire):
        get(wires, w, "wire")
        del wires[w]
    _tidy(d)


@command
def add_label(d: Design, net: str, at: list, kind: str | None = None, rot: int | None = None, to: str | None = None, id: str | None = None):
    """Name a net, or place a ground or power symbol. All labels with the same net name are connected.
    kind: ground, power or signal (guessed from the name). to: a pin to wire it to.
    Leave rot out and a net flag turns to point away from the first thing it is wired to."""
    c = d.data["circuit"]
    net = _net_name(net)
    if kind is None:
        kind = _kind_of(net)
    if kind not in LABEL_KINDS:
        raise CommandError(f"kind must be one of {', '.join(LABEL_KINDS)}")
    lid = check_id(id) if id else fresh_id(c["labels"], "L_")
    if lid in c["labels"] or lid in c["junctions"]:
        raise CommandError(f"{lid} already exists; use set_label to change its net, or leave id out")
    c["labels"][lid] = {"net": net, "kind": kind, "at": _snap(at), **({} if rot is None else {"rot": quarter_turn(rot)})}
    if to:
        connect(d, lid, to)
    return lid


@command
def move_label(d: Design, id: str, at: list | None = None, rot: int | None = None):
    """Move or rotate a label or junction."""
    c = d.data["circuit"]
    item = c["labels"].get(id) or c["junctions"].get(id)
    if item is None:
        raise CommandError(f"there is no label or junction {id!r}")
    if at is not None:
        item["at"] = _snap(at)
    if rot is not None:
        item["rot"] = quarter_turn(rot)
    _forget_corners(d, lambda ep: ep == id)


@command
def set_label(d: Design, id: str, net: str):
    """Change the net a label names. Its symbol changes too if the old one came from the name."""
    lab, net = get(d.data["circuit"]["labels"], id, "label"), _net_name(net)
    if lab["kind"] == _kind_of(lab["net"]):
        lab["kind"] = _kind_of(net)
    lab["net"] = net


@command
def delete_label(d: Design, id: str):
    """Remove a label and its wires."""
    c = d.data["circuit"]
    get(c["labels"], id, "label")
    del c["labels"][id]
    for wid in [k for k, w in c["wires"].items() if id in (w["from"], w["to"])]:
        del c["wires"][wid]
    _tidy(d)


@command
def mark_unused(d: Design, pin: str, unused: bool = True):
    """Say that a pin is meant to stay unconnected, so the rules don't ask about it."""
    ref, _, name = _endpoint(d, pin).partition(".")
    s = d.data["circuit"]["symbols"][ref]
    marks = [n for n in s.get("unused", []) if n != name]
    s["unused"] = marks + ([name] if unused else [])


@command
def place_module(d: Design, ref: str, at: list, rot: int = 0):
    """Move a part in the wiring picture (mm)."""
    get(d.data["circuit"]["symbols"], ref, "symbol")
    d.data["wiring"]["modules"][ref] = {"at": [round(x, 2) for x in numbers(at, 2, "at")], "rot": quarter_turn(rot)}
