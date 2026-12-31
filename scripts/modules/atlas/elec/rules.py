"""Electrical rules: how things are wired, and whether every part actually gets what it needs."""
from __future__ import annotations

import heapq
import itertools
import math
import re
from dataclasses import replace

import numpy as np

from ..doc import CommandError
from ..rules import WARNING, found, rule
from .boards import CALLED, JOB_OF, able, one_of, taken
from .library import DEVICES, fmt, in_words

AMPACITY = {30: .5, 28: .8, 26: 1.3, 24: 2.1, 22: 3.0, 20: 5.0, 18: 7.0, 16: 10.0, 14: 15.0, 12: 20.0}
SOURCES = tuple(t for t, d in DEVICES.items() if d.category == "Source")


def _state(ctx, ref, state, why, rank=1):
    old = ctx.device_state.get(ref)
    if old is None or rank > old["rank"]:
        ctx.device_state[ref] = {"state": state, "why": why, "rank": rank}


def _label(ctx, ref):
    p = ctx.props(ref)
    return f"{ref} ({p.get('part') or ctx.ckt.devices[ref].title})"


def ampacity_of(awg: float) -> float:
    """Between table entries, and past its ends at the same rate of about 23 % per gauge."""
    gauges = sorted(AMPACITY)
    inside = min(max(awg, gauges[0]), gauges[-1])
    return float(np.exp(np.interp(inside, gauges, [math.log(AMPACITY[g]) for g in gauges]))) * 1.2274 ** (inside - awg)


def _low_path(ctx, a, b, limit, through_sources=False):
    """The way from pin a to pin b through less than `limit` ohms, as (in, out) pins of each part crossed. None if there is no such way.
    Sources are only crossed from - to +, the way they push."""
    net, links = ctx.ckt.net_of, {}
    for e in ctx.dc.elements:
        if e.ref.startswith("wire:"):
            continue
        if through_sources and e.kind in ("V", "PV"):
            links.setdefault(net.get(e.pins[1]), []).append((0.0, e.pins[1], e.pins[0]))
        ohms = e.p.get("ohm") if e.kind in ("R", "FUSE") else 0.0 if e.kind == "SW" and e.state == "on" else None
        if ohms is not None and ohms <= limit:
            for p, q in (e.pins[:2], e.pins[1::-1]):
                links.setdefault(net.get(p), []).append((ohms, p, q))
    queue, seen = [(0.0, 0, net[a], ())], set()
    while queue:
        total, _, at, hops = heapq.heappop(queue)
        if at == net[b]:
            return hops
        if at in seen:
            continue
        seen.add(at)
        for ohms, p, q in links.get(at, ()):
            if total + ohms <= limit:
                heapq.heappush(queue, (total + ohms, len(seen) * 100 + len(queue), net.get(q), (*hops, (p, q))))
    return None


@rule("E01", "Short circuit", "elec", short_ohms=0.5)
def short(ctx):
    """The two terminals of a source, or a supply rail and ground, are joined with nothing in between."""
    ckt, loops = ctx.ckt, set()
    for ref, s in ckt.symbols.items():
        dev = ckt.devices[ref]
        outs = [p for p in dev.pins if p.type == "power_out"] if dev else []
        gnds = [p for p in dev.pins if p.type == "ground"] if dev else []
        done = set()
        for a, b in itertools.product(outs, gnds):
            ea, eb = f"{ref}.{a.name}", f"{ref}.{b.name}"
            if a.name in done:
                continue
            hops = _low_path(ctx, ea, eb, ctx.limit("E01", "short_ohms"))
            if hops is None and s["type"] in SOURCES:
                hops = _low_path(ctx, ea, eb, ctx.limit("E01", "short_ohms"), through_sources=True)
            if hops is None:
                continue
            done.add(a.name)
            chain = [p.partition(".")[0] for p, _ in hops if ckt.symbols[p.partition(".")[0]]["type"] in SOURCES]
            loop = frozenset([ref, *chain])
            if chain and loop in loops:
                continue
            loops.add(loop)
            at, path, via = ea, [], []
            for into, out in hops:
                path += ckt.path(at, into)
                via.append(into.partition(".")[0])
                at = out
            path += ckt.path(at, eb)
            amps = max((abs(ctx.dc.wire_amps.get(w, 0)) for w in path), default=abs(ctx.dc.pin_amps.get(ea, 0)))
            for r in (ref, *chain):
                _state(ctx, r, "short", f"shorted from {a.name} to {b.name}" if not chain else f"shorted in a loop with {', '.join(x for x in (ref, *chain) if x != r)}", 9)
            passive = [r for r in dict.fromkeys(via) if r not in chain]
            through = f" through {' and '.join(passive)}, which barely resists," if passive else " straight"
            if chain:
                message = f"{' and '.join(dict.fromkeys((ref, *chain)))} feed each other in a closed loop{through if passive else ''} with no load. About {fmt(amps, 'A')} flows."
            else:
                message = f"{ea} is joined{through} to {eb}. About {fmt(amps, 'A')} flows, limited only by the source."
            yield found(message,
                        f"Remove one of these wires: {', '.join(path)}." if path else "Rename one of the net labels.",
                        measured=round(amps, 2), unit="A", pins=[ea, eb], wires=path,
                        nets=list(dict.fromkeys([ckt.net_of[ea], *(ckt.net_of[p] for hop in hops for p in hop)])), symbols=[ref, *via])
    for net, names in ckt.names.items():
        if len(names) < 2:
            continue
        labels = {n: next(m for m in ckt.nets[net] if m in ckt.c["labels"] and ckt.c["labels"][m]["net"] == n) for n in names}
        kinds = {n: ckt.c["labels"][i]["kind"] for n, i in labels.items()}
        grounds, supplies = ([n for n in names if kinds[n] == k] for k in ("ground", "power"))
        clash = next(((a, b) for a, b in itertools.combinations(supplies, 2) if None not in (_named_volts(a), _named_volts(b)) and _named_volts(a) != _named_volts(b)), None)
        a, b = (grounds[0], supplies[0]) if grounds and supplies else clash or names[:2]
        path = ckt.path(labels[a], labels[b])
        if clash or grounds and supplies:
            yield found(f"The nets {a} and {b} are joined together.", f"Remove one of these wires: {', '.join(path)}.",
                        title="Supply shorted to ground" if grounds and supplies else "Two supplies shorted together",
                        wires=path, nets=[net], items=[labels[a], labels[b]])
        elif len(grounds) < len(names):
            yield found(f"One net carries two names, {a} and {b}.", "Keep one name, or separate the two nets.", severity=WARNING,
                        title="Net has two names", wires=path, nets=[net], items=[labels[a], labels[b]])


def _named_volts(net: str) -> float | None:
    """The voltage a supply's name promises: +5V, 3V3, -12V."""
    m = re.fullmatch(r"([+-]?)(\d+)(?:\.(\d+))?V(\d*)", net.upper().replace(" ", ""))
    return float(f"{m[1]}{m[2]}.{m[3] or m[4] or 0}") if m else None


@rule("E02", "Outputs fight each other", "elec")
def conflicts(ctx):
    """Two pins that both drive the same net."""
    for net in ctx.ckt.nets:
        pins = [(p, ctx.ckt.pin(p).type) for p in ctx.ckt.pins_on(net)]
        drivers = [p for p, t in pins if t in ("power_out", "output")]
        grounded = {p.split(".")[0] for p, t in pins if t == "ground"}
        for a, b in itertools.combinations(drivers, 2):
            ra, rb = a.split(".")[0], b.split(".")[0]
            if ra == rb or ra in grounded or rb in grounded:
                continue
            if boards := [p for p in (a, b) if ctx.ckt.pin(p).takes_power]:
                if any(not _powered_elsewhere(ctx, p) for p in boards):
                    continue
                yield found(f"{a} and {b} both drive {net}, and {boards[0].partition('.')[0]} has another supply too.",
                            "Power the board one way only: by USB, or by one of its supply pins.", pins=[a, b], wires=ctx.ckt.path(a, b), nets=[net])
                continue
            ta, tb = ctx.ckt.pin(a).type, ctx.ckt.pin(b).type
            what = "supplies" if ta == tb == "power_out" else "outputs"
            sources = all(ctx.ckt.symbols[r]["type"] in SOURCES for r in (ra, rb))
            yield found(f"{a} and {b} both drive {net}.", f"Give each its own net, or put a diode or switch between the {what}.",
                        severity=WARNING if sources else "", pins=[a, b], wires=ctx.ckt.path(a, b), nets=[net])


def _powered_elsewhere(ctx, pin) -> bool:
    ref = pin.partition(".")[0]
    others = [o for p in ctx.ckt.devices[ref].pins if p.takes_power and ctx.ckt.net_of[o := f"{ref}.{p.name}"] != ctx.ckt.net_of[pin]]
    return bool(ctx.props(ref).get("usb")) or any(ctx.ckt.pin(m).type == "power_out" and not ctx.ckt.pin(m).takes_power
                                                  for o in others for m in ctx.ckt.pins_on(ctx.ckt.net_of[o]))


@rule("E03", "Not enough voltage to run", "elec")
def undervoltage(ctx):
    """A powered part sits below its minimum supply voltage, so it doesn't work."""
    if not ctx.dc.has_source:
        return
    waves = _fed_by_waves(ctx)
    for e in ctx.dc.elements:
        if e.kind not in ("LOAD", "MOTOR") or not e.p.get("v_min"):
            continue
        a, b = e.pins[:2]
        if waves and ctx.dc.across(a, b) < e.p["v_min"]:
            _state(ctx, e.ref, "off", "fed by a changing voltage: press Simulate", 1)
            continue
        v, need = ctx.dc.across(a, b), e.p["v_min"]
        backwards = e.kind == "MOTOR" and v < 0
        if backwards:
            v = -v
        if e.ref in ctx.dc.cycling:
            _state(ctx, e.ref, "brownout", "keeps switching off and on", 6)
            yield found(f"{_label(ctx, e.ref)} pulls its own supply below {need:g} V each time it starts, so it keeps resetting.",
                        "Use a supply with lower internal resistance, a thicker or shorter wire, or a part that draws less.",
                        title="Brown-out", measured=round(v, 3), limit=need, unit="V", symbols=[e.ref], pins=[a, b])
        elif v < need - 1e-6 and v > -.3:
            _state(ctx, e.ref, "off", f"gets {v:.2f} V, needs {need:g} V", 5)
            linked = len(ctx.ckt.pins_on(ctx.ckt.net_of[a])) > 1
            if v < .05 and not linked:
                continue
            yield found(f"{_label(ctx, e.ref)} needs at least {need:g} V and gets {v:.2f} V, so it stays off.",
                        _supply_hint(ctx, a, need), measured=round(v, 3), limit=need, unit="V", symbols=[e.ref], pins=[a, b],
                        nets=[ctx.ckt.net_of[a]])
        elif e.state == "on":
            _state(ctx, e.ref, "working", f"{'turns backwards, ' if backwards else ''}{v:.2f} V, {fmt(abs(e.i[0]), 'A')}", 0)


def _fed_by_waves(ctx) -> bool:
    """With a signal or mains in the circuit, the average the steady solver sees says little about what a part gets."""
    return any(e.kind == "V" and e.p.get("wave") in ("sine", "triangle", "sawtooth", "am", "fm", "noise", "square") for e in ctx.dc.elements)


def _supply_hint(ctx, pin, need):
    best = [(ctx.dc.volts[m[0]], n) for n, m in ctx.ckt.nets.items() if m and ctx.dc.volts.get(m[0], 0) >= need and len(ctx.ckt.pins_on(n)) > 1]
    if best:
        v, n = min(best)
        return f"Feed {pin} from {n} ({v:.2f} V), or raise its supply to {need:g} V."
    return f"No net in this circuit reaches {need:g} V. Use a higher supply or a step-up converter."


@rule("E04", "Too much voltage", "elec")
def overvoltage(ctx):
    """A part sees more than its recommended or absolute maximum voltage."""
    for e in ctx.dc.elements:
        for a, b, top, rec, either_way in _voltage_limits(e):
            v = ctx.dc.across(a, b)
            if either_way:
                v = abs(v)
            if top and v > top + 1e-6:
                _state(ctx, e.ref, "damaged", f"{v:.2f} V, absolute maximum {top:g} V", 8)
                where = f" from {a.partition('.')[2]} to {b.partition('.')[2]}" if e.kind in ("NMOS", "NPN") else ""
                yield found(f"{_label(ctx, e.ref)} gets {v:.2f} V{where} but {top:g} V is the most it survives. It would be damaged.",
                            f"Lower the supply below {rec or top:g} V or add a regulator.", measured=round(v, 3), limit=top, unit="V",
                            symbols=[e.ref], pins=[a, b], nets=[ctx.ckt.net_of[a]])
            elif rec and v > rec + 1e-6:
                yield found(f"{_label(ctx, e.ref)} gets {v:.2f} V, above the {rec:g} V it is meant to run at.",
                            f"Bring it down to {rec:g} V.", severity=WARNING, title="Above recommended voltage", measured=round(v, 3), limit=rec,
                            unit="V", symbols=[e.ref], pins=[a, b])


def _voltage_limits(e):
    """(pin, pin, absolute maximum, recommended maximum, whether polarity doesn't matter) for each limit an element has.
    Parts that polarity does matter to are left to E05."""
    p, n = e.p, e.pins
    if e.kind == "REG" and p.get("v_in_max"):
        yield n[0], n[2], p["v_in_max"], p.get("v_in_rec"), False
    elif e.kind in ("LOAD", "MOTOR"):
        yield n[0], n[1], p.get("v_abs") or p.get("v_max"), p.get("v_max"), e.kind == "MOTOR"
    elif e.kind == "OPEN" and p.get("v_max"):
        yield n[0], n[1], p["v_max"], None, not p.get("polar")
    elif e.kind in ("NMOS", "JFET"):
        yield n[2 if p.get("mirror") else 1], n[1 if p.get("mirror") else 2], p.get("v_ds"), None, False
        yield n[0], n[2], p.get("v_gs"), None, True
    elif e.kind in ("NPN", "IGBT"):
        yield n[2 if p.get("mirror") else 1], n[1 if p.get("mirror") else 2], p.get("v_ce"), None, False
    elif e.kind == "OPTO":
        yield n[2], n[3], p.get("v_ce"), None, False
    elif e.kind == "SCR":
        yield n[0], n[1], p.get("v_off"), None, True
    elif e.kind == "GM":
        yield n[0], n[4], p.get("v_cm_abs"), None, True


@rule("E05", "Connected backwards", "elec")
def reversed_(ctx):
    """Reverse polarity on a part that can't take it."""
    for e in ctx.dc.elements:
        if e.p.get("body") or e.ref.startswith("wire:"):
            continue
        polar = e.kind in ("LOAD", "REG") or (e.kind == "OPEN" and e.p.get("polar"))
        limit = .3 if polar else e.p.get("v_rev") if e.kind == "D" else None
        if limit is None:
            continue
        b = e.pins[2] if e.kind == "REG" else e.pins[1]
        v = ctx.dc.across(e.pins[0], b)
        if v < -limit:
            _state(ctx, e.ref, "damaged", f"reversed, {v:.2f} V", 7)
            yield found(f"{_label(ctx, e.ref)} has {abs(v):.2f} V across it the wrong way round.", f"Swap the wires on {e.pins[0]} and {b}.",
                        measured=round(v, 3), limit=-limit, unit="V", symbols=[e.ref], pins=[e.pins[0], b])


@rule("E06", "Too much current", "elec")
def overcurrent(ctx):
    """Current above what the part, source or pin is rated for."""
    for ref in ctx.dc.blown:
        _state(ctx, ref, "blown", "fuse blown", 8)
        e = next(x for x in ctx.dc.elements if x.ref == ref and x.kind == "FUSE")
        yield found(f"{ref} has blown: the circuit tries to pull more than its {e.p['amps']:g} A rating.",
                    "Find the overload or short after the fuse before fitting a bigger one.", title="Fuse blown", symbols=[ref], pins=e.pins)
    for e in ctx.dc.elements:
        if e.ref.startswith("wire:"):
            continue
        i = abs(e.mem.get("iout", 0)) if e.kind == "REG" else abs(e.i[0]) if e.i else 0
        if e.kind in ("NMOS", "NPN", "IGBT", "JFET"):
            i = abs(e.i[1])
        if e.kind == "RELAY":
            i = abs(e.i[2])
        top = e.p.get("i_max")
        if top and i > top * 1.0001:
            what = "source" if e.kind == "V" else "regulator" if e.kind == "REG" else "part"
            if ctx.device_state.get(e.ref, {}).get("state") == "short":
                continue
            _state(ctx, e.ref, "overload", f"{fmt(i, 'A')}, rated {fmt(top, 'A')}", 6)
            hint = {"source": "Use a stronger supply or reduce the load.", "regulator": "Use a bigger regulator or move loads to another rail.",
                    "part": "Add series resistance or use a higher-rated part."}[what]
            if e.kind == "D" and "light" in e.p:
                hint = _led_hint(ctx, e, top)
            yield found(f"{_label(ctx, e.ref)} carries {fmt(i, 'A')}; its limit is {fmt(top, 'A')}.", hint, measured=round(i, 4), limit=top, unit="A",
                        symbols=[e.ref], pins=e.pins[:2])
        elif e.kind == "D" and "light" in e.p:
            v_on = i >= e.p["light"] and ctx.dc.across(*e.pins) > 0
            _state(ctx, e.ref, "working" if v_on else "off", f"{fmt(i, 'A')}, {'lit' if v_on else 'dark'}", 0)
        if e.kind == "IO" and (weak := ctx.ckt.pin(e.pins[2]).drive_max):
            if abs(e.i[2]) > weak:
                yield found(f"{e.pins[2]} would have to give {fmt(abs(e.i[2]), 'A')}, but it can only give {fmt(weak, 'A')}, so what it drives won't work.",
                            "Let the pin switch a MOSFET that turns on fully at this voltage, with nothing else on its gate, or add a buffer chip.", title="Pin too weak",
                            measured=round(abs(e.i[2]), 6), limit=weak, unit="A", symbols=[e.ref], pins=[e.pins[2]])
        elif e.kind == "IO" and abs(e.i[2]) > ctx.props(e.ref).get("io_amps_rec", .02):
            p = {"io_amps_rec": .02, "io_amps_max": .04, **ctx.props(e.ref)}
            hard = abs(e.i[2]) > p["io_amps_max"]
            pin = e.pins[2]
            if hard:
                _state(ctx, e.ref, "damaged", f"{pin} overloaded", 7)
            yield found(f"{pin} {'sinks' if e.i[2] > 0 else 'supplies'} {fmt(abs(e.i[2]), 'A')}. A pin is meant for {fmt(p['io_amps_rec'], 'A')} and fails above {fmt(p['io_amps_max'], 'A')}.",
                        "Drive the load through a transistor, or raise the series resistor.", severity="" if hard else WARNING, title="Pin overloaded",
                        measured=round(abs(e.i[2]), 4), limit=p["io_amps_max"], unit="A", symbols=[e.ref], pins=[pin])


@rule("E20", "All pins together overloaded", "elec")
def pins_together(ctx):
    """Every pin of a board is inside its own limit, but together they give more than the board can."""
    for ref, dev in ctx.ckt.devices.items():
        if not dev or not dev.board or not (most := dev.board["limits"].get("io_amps_total")):
            continue
        busy = {e.pins[2]: abs(e.i[2]) for e in ctx.dc.elements if e.ref == ref and e.kind == "IO" and e.i and abs(e.i[2]) > 1e-4}
        if (total := sum(busy.values())) > most:
            yield found(f"The signal pins of {_label(ctx, ref)} carry {fmt(total, 'A')} together; all of them share a limit of {fmt(most, 'A')}.",
                        "Drive the bigger loads through transistors, or raise their resistors.", measured=round(total, 4), limit=most, unit="A", symbols=[ref], pins=list(busy))


@rule("E15", "Connector overloaded", "elec")
def connector_current(ctx):
    """Current through a header or terminal contact, from the wires that meet on it."""
    for ref, dev in ctx.ckt.devices.items():
        if dev is None or dev.model or not dev.props.get("amps_max"):
            continue
        top = ctx.props(ref)["amps_max"]
        for p in dev.pins:
            ep = f"{ref}.{p.name}"
            wires = [w for w, d in ctx.ckt.c["wires"].items() if ep in (d["from"], d["to"])]
            i = sum(abs(ctx.dc.wire_amps.get(w, 0)) for w in wires) / 2
            if i > top * 1.0001:
                _state(ctx, ref, "overload", f"{fmt(i, 'A')} through pin {p.name}, rated {fmt(top, 'A')}", 6)
                yield found(f"{ep} carries {fmt(i, 'A')}; its contact is rated {fmt(top, 'A')}.", "Use a bigger connector, or share the current over several pins.",
                            measured=round(i, 3), limit=top, unit="A", symbols=[ref], pins=[ep], wires=wires)


def _led_hint(ctx, e, top):
    net = ctx.ckt.net_of[e.pins[0]]
    open_v = [x.p.get("e", x.p.get("volts", 0)) for x in ctx.dc.elements if x.kind in ("V", "REG") and
              ctx.ckt.net_of[x.pins[0 if x.kind == "V" else 1]] == net]
    v = max(open_v, default=ctx.dc.volts[e.pins[0]])
    drop = v - ctx.props(e.ref).get("vf", 2.0)
    near = [r for n in e.pins for p in ctx.ckt.pins_on(ctx.ckt.net_of[n]) if ctx.ckt.symbols[r := p.split('.')[0]]["type"] == "R"]
    if near:
        return f"Raise {near[0]} so less than {fmt(top, 'A')} flows."
    ohms = max(drop, .5) / .01 if drop > 0 else 330
    return f"An LED needs a series resistor. About {fmt(_e12(ohms), 'Ω')} gives 10 mA."


def _e12(r):
    d = 10 ** math.floor(math.log10(r))
    return min((x * d for x in (1, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2, 10)), key=lambda x: abs(x - r) if x >= r * .98 else 1e9)


@rule("E07", "Overheats", "elec", ambient_c=25.0, tj_max_c=125.0)
def heat(ctx):
    """Dissipation above the part's rating."""
    around = ctx.data.get("surroundings", {}).get("temperature", ctx.limit("E07", "ambient_c"))
    for e in ctx.dc.elements:
        if e.ref.startswith("wire:") or not e.i:
            continue
        if e.p.get("p_max") and e.kind == "R":
            p = e.i[0] ** 2 * e.p["ohm"]
            if p > e.p["p_max"]:
                _state(ctx, e.ref, "overheats", f"{fmt(p, 'W')}, rated {fmt(e.p['p_max'], 'W')}", 6)
                yield found(f"{_label(ctx, e.ref)} burns {fmt(p, 'W')} and is rated {fmt(e.p['p_max'], 'W')}.", "Use a higher-power part or reduce the current.",
                            measured=round(p, 4), limit=e.p["p_max"], unit="W", symbols=[e.ref])
        elif e.kind in ("NMOS", "NPN") and e.p.get("theta"):
            loss = sum(ctx.dc.volts[p] * i for p, i in zip(e.pins, e.i))
            tj = around + loss * e.p["theta"]
            if tj > ctx.limit("E07", "tj_max_c"):
                _state(ctx, e.ref, "overheats", f"{tj:.0f} °C", 6)
                yield found(f"{_label(ctx, e.ref)} turns {fmt(loss, 'W')} into heat and reaches about {tj:.0f} °C.",
                            "Switch it fully on, lower the voltage across it, or use a transistor in a bigger package.", measured=round(tj, 1),
                            limit=ctx.limit("E07", "tj_max_c"), unit="°C", symbols=[e.ref])
        elif e.kind == "REG" and e.p.get("theta") and e.state != "off":
            iout = e.mem.get("iout", 0)
            loss = ctx.dc.across(e.pins[0], e.pins[2]) * e.i[0] - ctx.dc.across(e.pins[1], e.pins[2]) * iout
            tj = around + loss * e.p["theta"]
            if tj > ctx.limit("E07", "tj_max_c"):
                _state(ctx, e.ref, "overheats", f"{tj:.0f} °C", 6)
                yield found(f"The regulator in {_label(ctx, e.ref)} drops {fmt(loss, 'W')} as heat and reaches about {tj:.0f} °C.",
                            "Use a switching (buck) converter, lower the input voltage, or draw less.", measured=round(tj, 1),
                            limit=ctx.limit("E07", "tj_max_c"), unit="°C", symbols=[e.ref])


@rule("E08", "Regulator can't hold its output", "elec")
def dropout(ctx):
    """The input is too close to the output, so the regulator drops out or limits."""
    if _fed_by_waves(ctx):
        return
    for e in ctx.dc.elements:
        if e.kind != "REG" or ".*" in e.pins[0]:
            continue
        fed = len(ctx.ckt.pins_on(ctx.ckt.net_of[e.pins[0]])) > 1
        vin = ctx.dc.across(e.pins[0], e.pins[2])
        vout = ctx.dc.across(e.pins[1], e.pins[2])
        if e.state == "dropout" or (e.state == "off" and fed and vin > .3 and vout < e.p["volts"] * .95):
            need = e.p["volts"] + e.p["drop"]
            _state(ctx, e.ref, "off" if e.state == "off" else "dropout", f"input {vin:.2f} V, needs {need:g} V", 4)
            yield found(f"{_label(ctx, e.ref)} needs {need:g} V in to give {e.p['volts']:g} V, and gets {vin:.2f} V. Its output is {vout:.2f} V.",
                        f"Raise its input to {need:g} V, or use a low-dropout regulator.", measured=round(vin, 3), limit=need, unit="V", symbols=[e.ref],
                        pins=[e.pins[0], e.pins[1]])


@rule("E09", "Pin not connected", "elec")
def unconnected(ctx):
    """Supply, ground and input pins that go nowhere."""
    for ref, dev in ctx.ckt.devices.items():
        if dev is None:
            yield found(f"{ref} uses an unknown device {ctx.ckt.symbols[ref]['type']!r}.", symbols=[ref], title="Unknown device")
            continue
        skip = set(ctx.ckt.symbols[ref].get("unused", ()))
        alone = {p.name: len([m for m in ctx.ckt.pins_on(ctx.ckt.net_of[f"{ref}.{p.name}"])]) < 2 for p in dev.pins}
        module = dev.category == "Module"
        for p in dev.pins:
            if not alone[p.name] or p.name in skip or p.optional or p.type in ("no_connect", "bidirectional", "output", "power_out") and dev.type not in SOURCES:
                continue
            same = [q for q in dev.pins if q.type == p.type and not alone[q.name]]
            first = next(q for q in dev.pins if q.type == p.type)
            if module and (p.type == "ground" and (same or p is not first) or p.name in ("RESET", "IOREF", "AREF", "VIN")):
                continue
            hard = p.type in ("power_in", "ground")
            yield found(f"{ref}.{p.name} isn't connected to anything.", f"Wire it up, or mark it unused if that is on purpose.",
                        severity="" if hard else WARNING, pins=[f"{ref}.{p.name}"], symbols=[ref])


@rule("E10", "No common ground", "elec")
def common_ground(ctx):
    """Two powered parts exchange a signal but their grounds aren't connected, so the signal has no return."""
    ground = {}
    for ref, dev in ctx.ckt.devices.items():
        g = [f"{ref}.{p.name}" for p in dev.pins if p.type == "ground"] if dev else []
        if g:
            ground[ref] = {ctx.ckt.net_of[x] for x in g}
    seen = set()
    for net in ctx.ckt.nets:
        pins = [p for p in ctx.ckt.pins_on(net) if ctx.ckt.pin(p).type in ("input", "output", "bidirectional", "analog")]
        for a, b in itertools.combinations(pins, 2):
            ra, rb = a.split(".")[0], b.split(".")[0]
            if ra != rb and ra in ground and rb in ground and not ground[ra] & ground[rb] and (ra, rb) not in seen and \
                    all(_low_path(ctx, ctx.ckt.pins_on(x)[0], ctx.ckt.pins_on(y)[0], 1.0) is None for x in ground[ra] for y in ground[rb]):
                seen.add((ra, rb))
                yield found(f"{a} and {b} share a signal, but {ra} and {rb} have separate grounds.", f"Join the grounds of {ra} and {rb}.",
                            pins=[a, b], symbols=[ra, rb], nets=[net])


@rule("E11", "Signal voltage too high", "elec")
def signal_level(ctx):
    """A signal pin sits above its chip's own supply or below its ground, which pushes current into the chip."""
    for ref, dev in ctx.ckt.devices.items():
        if dev is None:
            continue
        mcu = next((m for m in dev.model if m[0] == "MCU"), None)
        if not mcu:
            continue
        vcc, gnd, pins = f"{ref}.{mcu[1]}", f"{ref}.{mcu[2]}", mcu[3]
        rail, over = ctx.dc.across(vcc, gnd), dev.board["limits"].get("pin_over", .5) if dev.board else .5
        for name in pins:
            pin = f"{ref}.{name}"
            v = ctx.dc.across(pin, gnd)
            if len(ctx.ckt.pins_on(ctx.ckt.net_of[pin])) < 2:
                continue
            if v < -over:
                _state(ctx, ref, "damaged", f"{pin} at {v:.2f} V", 7)
                yield found(f"{pin} sits {-v:.2f} V below the chip's ground. More than {over:g} V below damages the pin.", "Check which way round the signal is wired, or shift its level.",
                            title="Signal below ground", measured=round(v, 3), limit=-over, unit="V", pins=[pin], symbols=[ref])
            elif v > rail + over:
                _state(ctx, ref, "damaged", f"{pin} at {v:.2f} V", 7)
                yield found(f"{pin} gets {v:.2f} V while the chip runs at {rail:.2f} V. More than {rail + over:.1f} V damages the pin.",
                            "Use a voltage divider or level shifter.", measured=round(v, 3), limit=round(rail + over, 2), unit="V", pins=[pin], symbols=[ref])


@rule("E12", "Wire too thin", "elec")
def ampacity(ctx):
    """Current above what the wire gauge carries without heating up."""
    for wid, w in ctx.ckt.c["wires"].items():
        if w.get("awg") is None:
            continue
        i, top = abs(ctx.dc.wire_amps.get(wid, 0)), ampacity_of(w["awg"])
        if i > top:
            need = next((g for g in range(40, -1, -2) if ampacity_of(g) >= i), None)
            yield found(f"Wire {wid} is {w['awg']} AWG and carries {fmt(i, 'A')}; it is good for {fmt(top, 'A')}.",
                        f"Use {need} AWG or thicker." if need is not None else "Split the current over several wires, or use a bus bar.",
                        measured=round(i, 3), limit=top, unit="A", wires=[wid])


@rule("E14", "Circuit has no steady answer", "elec")
def unsolved(ctx):
    """The equations didn't settle, so the voltages and currents shown can't be trusted."""
    if not ctx.dc.converged:
        yield found("The circuit can't be solved, so the voltages, currents and every check that uses them can't be trusted.",
                    "Look for a value that is far too large or small, or remove parts until it solves.", symbols=sorted(ctx.dc.unsettled))
    elif ctx.dc.unsettled:
        names = ", ".join(sorted(ctx.dc.unsettled))
        yield found(f"{names} keeps switching back and forth, so there is no steady voltage to show.", "Press Simulate to see what it does over time. If it is meant to hold still, look for feedback that makes it switch.",
                    severity=WARNING, title="Keeps switching", symbols=sorted(ctx.dc.unsettled))


@rule("E16", "Colosseum can't check this part", "elec", WARNING)
def uncheckable(ctx):
    """A wired part comes without its electrical behaviour or its voltage limit, so the other rules pass it without looking."""
    for ref, dev in ctx.ckt.devices.items():
        if dev is None or dev.type in DEVICES and not dev.board:
            continue
        wired = [p for p in dev.pins if len(ctx.ckt.pins_on(ctx.ckt.net_of[f"{ref}.{p.name}"])) > 1]
        powered = [f"{ref}.{p.name}" for p in wired if p.type == "power_in"]
        if not dev.model:
            connector = dev.props.get("amps_max") and not any(p.type == "power_in" for p in dev.pins)
            if wired and not connector:
                _state(ctx, ref, "unchecked", "no electrical behaviour given", 1)
                yield found(f"{_label(ctx, ref)} has no electrical behaviour, so Colosseum counts it as drawing no current and can't tell if it would survive.",
                            "Ask the assistant to add its supply limits and current from the datasheet. If it is only a connector, give it amps_max.",
                            symbols=[ref], pins=powered)
            continue
        own = [e for e in ctx.dc.elements if e.ref == ref]
        known = {a for e in own for a, _, top, _, _ in _voltage_limits(e) if top}
        for e in own:
            if e.kind == "R" and e.p["ohm"] <= 1 and known & set(e.pins[:2]):
                known |= set(e.pins[:2])
        if blind := [p for p in powered if p not in known]:
            _state(ctx, ref, "unchecked", "voltage limit not given", 1)
            yield found(f"{_label(ctx, ref)} doesn't say how much voltage {' and '.join(blind)} can take, so Colosseum can't tell if it would survive.",
                        "Ask the assistant to add its highest supply voltage from the datasheet.", title="Voltage limit not given", symbols=[ref], pins=blind)


@rule("E21", "Some values are assumed", "elec", WARNING)
def assumed(ctx):
    """An imported part simulates with typical values where its library gives none, so what depends on them may differ from the real part."""
    kinds = {}
    for ref, dev in ctx.ckt.devices.items():
        given = ctx.ckt.symbols[ref].get("props", {})
        wired = dev and dev.assumed and any(len(ctx.ckt.pins_on(ctx.ckt.net_of[f"{ref}.{p.name}"])) > 1 for p in dev.pins)
        if wired and (left := tuple(text for k, text in dev.assumed.items() if k not in given)):
            kinds.setdefault((dev.title, left), []).append(ref)
    for (title, left), refs in kinds.items():
        yield found(f"For {', '.join(sorted(refs))} ({title}) Colosseum assumed {in_words(left)}.", "Compare that with the datasheet, or ask the assistant to, and correct what differs.", symbols=sorted(refs))


@rule("E22", "Chip fails its test", "chip")
def own_chips(ctx):
    """A chip designed here doesn't do what its own test expects, or its code would act differently once made."""
    from .chips import chips, test
    for name, c in chips(ctx.data).items():
        try:
            r = test(ctx.data, name)
        except CommandError as e:
            yield found(f"{name}: {e}.", "Change the chip's code or its test.", chips=[name])
            continue
        if r["wrong"]:
            yield found(f"{name} fails {f"{r['wrong']} of the {r['checks']} checks" if r['checks'] > 1 else 'the check'} in its test. {r['over'][0]}", "Open the Chip tab and run the test to see where it goes wrong.", chips=[name])
        for note in c["notes"]:
            if "starting value" in note or "latch" in note or "nothing gives it" in note:
                yield found(f"{name}: {note}", "Change it on the Chip tab, or ask the assistant to.", severity=WARNING, title="Look at this chip's code", chips=[name])


@rule("E23", "Program has mistakes", "code")
def device_programs(ctx):
    """The program of a board or microcontroller doesn't compile, or leaves it too little memory."""
    from . import programs
    for ref in programs.of(ctx.data):
        try:
            b = programs.build(ctx.ckt, ref)
        except programs.CantCompile as e:
            yield found(f"The program of {ref} wasn't checked: {e}.", severity=WARNING, title="Program not checked", symbols=[ref])
            continue
        except CommandError as e:
            yield found(f"The program of {ref} can't be compiled: {e}.", "Change the program.", symbols=[ref])
            continue
        for m in b.mistakes[:8]:
            yield found(f"In the program of {ref}, {m.file}{f' line {m.line}' if m.line else ''}: {m.text}.", "Change the program.", symbols=[ref])
        if b.memory[1] and b.memory[0] > .75 * b.memory[1]:
            yield found(f"The variables of {ref}'s program take {b.memory[0]:,} of its {b.memory[1]:,} bytes of memory, which leaves little for running it.", "Keep fixed texts out of memory with F(\"...\"), or make the arrays smaller.", WARNING, "Little memory left", symbols=[ref])


@rule("E18", "Pin can't do that job", "elec")
def pin_jobs(ctx):
    """A board's pin is used for something its hardware can't do, such as PWM or reading a voltage."""
    for ref, dev in ctx.ckt.devices.items():
        if dev is None or not dev.board:
            continue
        props = ctx.props(ref)
        modes = props.get("pins", {})
        buses: dict[tuple, list[str]] = {}
        for p in dev.pins:
            pin, mode = f"{ref}.{p.name}", str(modes.get(p.name, "input"))
            if taken(p, props):
                if p.name in modes or len(ctx.ckt.pins_on(ctx.ckt.net_of[pin])) > 1:
                    yield found(f"{pin} is in use, but {dev.title} needs it for {p.reserved}, so the board may stop working.",
                                f"Use another pin{f', or turn off {p.reserved_when} if your board does not have it' if p.reserved_when else ''}.", symbols=[ref], pins=[pin])
                continue
            if not p.can:
                continue
            if p.name in modes and (job := JOB_OF.get(mode.partition(":")[0])) not in p.can:
                yield found(f"{pin} is set to {mode}, but it can't do {CALLED[job]} on {dev.title}.", f"Use {one_of(able(dev, job, props))}.", symbols=[ref], pins=[pin])
            net = ctx.ckt.net_of[pin]
            others = [m for m in ctx.ckt.pins_on(net) if not m.startswith(ref + ".")]
            if mode in ("input", "pullup") and "analog" not in p.can and (src := next((m for m in others if _varies(ctx, m)), None)):
                spots = able(dev, "analog", props)
                yield found(f"{src} gives a voltage that varies, but {pin} can only read high or low.", f"Wire it to {one_of(spots)}." if spots else
                            f"No pin of {dev.title} can read a voltage. Add an analog-to-digital converter chip, such as an ADS1115.", symbols=[ref], pins=[pin, src])
            if p.pull_min and mode == "input":
                for r, ohms in _pulls(ctx, net):
                    if ohms < p.pull_min:
                        yield found(f"{r} pulls {pin} with {fmt(ohms, 'Ω')}, but this pin's level shifter needs more than {fmt(p.pull_min, 'Ω')}.", f"Use {fmt(p.pull_min * 2, 'Ω')} for {r}.",
                                    severity=WARNING, title="Pull resistor too strong", measured=ohms, limit=p.pull_min, unit="Ω", symbols=[r, ref], pins=[pin])
            for m in others:
                if (job := m.partition(".")[2].lower()) in ("sda", "scl", "mosi", "miso", "sck"):
                    buses.setdefault((job, m), []).append(p.name)
        for (job, m), names in buses.items():
            good = able(dev, job, props)
            if good and not set(good) & set(names):
                stuck = job != "miso" and not set(able(dev, "output", props)) & set(names)
                yield found(f"{m} goes to {one_of(names)}, but {dev.title} has {job.upper()} on {one_of(good)}.",
                            f"Wire it to {one_of(good)}{'' if stuck else ', or use a software library that can use any pin'}.",
                            severity="" if stuck else WARNING, symbols=[ref], pins=[m, *(f"{ref}.{n}" for n in names)])


@rule("E19", "Board may not start", "elec")
def startup(ctx):
    """A board reads some pins as it starts, before any code runs, and the circuit holds one of them at the wrong level."""
    from .circuit import Circuit
    from .solve import solve
    for ref, dev in ctx.ckt.devices.items():
        read = [p for p in dev.pins if p.boot and len(ctx.ckt.pins_on(ctx.ckt.net_of[f"{ref}.{p.name}"])) > 1] if dev else []
        if not read:
            continue
        _, vcc, gnd, *_ = next(m for m in dev.model if m[0] == "MCU")
        limits = dev.board["limits"]
        quiet = {r: {**s, "props": {k: v for k, v in s["props"].items() if k != "pins"}} for r, s in ctx.ckt.symbols.items()}
        ckt = Circuit({**ctx.data, "circuit": {**ctx.data["circuit"], "symbols": quiet}})
        pulls = [("R", p.name, vcc if p.boot["pull"] == "up" else gnd, limits["boot_pull"], {}) for p in dev.pins if p.boot]
        ckt.devices[ref] = replace(dev, model=[*dev.model, *pulls])
        dc = solve(ckt)
        if (rail := dc.across(f"{ref}.{vcc}", f"{ref}.{gnd}")) < 1:
            continue
        for p in read:
            pin, needs = f"{ref}.{p.name}", p.boot["needs"]
            v = dc.across(pin, f"{ref}.{gnd}")
            severity = WARNING if p.boot.get("only_uploading") else ""
            if v < limits["logic_high"] * rail if needs == "high" else v > limits["logic_low"] * rail:
                yield found(f"{pin} sits at {v:.2f} V as {dev.title} starts, but it has to be {needs}. Otherwise {p.boot['else']}.",
                            f"Move this wire to another pin, or make sure nothing pulls it {'low' if needs == 'high' else 'high'} during startup.",
                            severity=severity, measured=round(v, 2), unit="V", symbols=[ref], pins=[pin])
            elif drives := [m for m in ctx.ckt.pins_on(ctx.ckt.net_of[pin]) if ctx.ckt.pin(m).type == "output" and not _modelled(ctx, m)]:
                yield found(f"{drives[0]} drives {pin}, which has to be {needs} as {dev.title} starts. Otherwise {p.boot['else']}. Colosseum can't tell what {drives[0]} does at power-on.",
                            "Move this wire to another pin, or check its datasheet.", severity=WARNING, title="Check this pin at startup", symbols=[ref], pins=[pin, drives[0]])


def _modelled(ctx, pin) -> bool:
    ref, _, name = pin.partition(".")
    return any(name in m[1:] or any(isinstance(x, (list, tuple)) and name in x for x in m) for m in ctx.ckt.devices[ref].model)


def _pulls(ctx, net):
    """The resistors between this net and a supply or ground."""
    for m in ctx.ckt.pins_on(net):
        ref = m.partition(".")[0]
        if ctx.ckt.symbols[ref]["type"] != "R":
            continue
        far = next(n for p in ctx.ckt.devices[ref].pins if (n := ctx.ckt.net_of[f"{ref}.{p.name}"]) and f"{ref}.{p.name}" != m)
        if any(ctx.ckt.pin(x).type in ("power_in", "power_out", "ground") for x in ctx.ckt.pins_on(far)):
            yield ref, ctx.props(ref)["ohms"]


def _varies(ctx, pin) -> bool:
    """Whether a part puts a voltage that isn't simply high or low on this pin: a current monitor's output or a potentiometer's wiper."""
    ref, _, name = pin.partition(".")
    return any(m[0] == "GM" and m[4] == name or m[0] == "POT" and m[2] == name for m in ctx.ckt.devices[ref].model)


def _kinds(dev) -> set:
    return {m[0] for m in dev.model} if dev else set()


@rule("E17", "Mains voltage", "elec", WARNING)
def mains(ctx):
    """Mains can kill, and Colosseum doesn't check the gaps and fuses it needs."""
    refs = [e.ref for e in ctx.dc.elements if e.kind == "V" and e.p.get("rms", 0) > 50]
    if refs:
        yield found("This circuit is fed by mains voltage, which can kill. Colosseum doesn't check the gaps, fuses or insulation that needs.",
                    "Simulate it freely, but build with a certified plug-in adapter in place of the mains side.", symbols=sorted(set(refs)))


@rule("E13", "Nothing clamps the coil", "elec", WARNING)
def flyback(ctx):
    """A transistor switches a motor or coil with no diode across it; the voltage spike at switch-off can kill the transistor."""
    for ref, s in ctx.ckt.symbols.items():
        if s["type"] not in ("MOTOR", "L", "RELAY"):
            continue
        a, b = (ctx.ckt.net_of[f"{ref}.{p.name}"] for p in ctx.ckt.devices[ref].pins[:2])
        nets = {a, b}
        switched = any(e.kind in ("NMOS", "NPN", "IGBT") and ctx.ckt.net_of[e.pins[1]] in nets for e in ctx.dc.elements)
        clamped = any(_kinds(ctx.ckt.devices[r]) == {"D"} and {p.name for p in ctx.ckt.devices[r].pins} == {"A", "K"} and {ctx.ckt.net_of[f"{r}.A"], ctx.ckt.net_of[f"{r}.K"]} == nets for r in ctx.ckt.symbols)
        # In an H-bridge both ends already have a diode to each supply, and one across the motor would short it in reverse.
        bridged = all({bool(e.p.get("mirror")) for e in ctx.dc.elements if e.kind == "NMOS" and ctx.ckt.net_of[e.pins[1]] == n} == {True, False} for n in nets)
        if switched and not clamped and not bridged:
            yield found(f"{ref} is switched by a transistor with no flyback diode.", f"Add a diode across {ref}, cathode to the positive side.", symbols=[ref])
