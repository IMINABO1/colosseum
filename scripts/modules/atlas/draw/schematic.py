"""The circuit as an engineer's schematic sheet: symbols, nets, frame and title block."""
from __future__ import annotations

import math

from ..elec.circuit import Circuit, rotate
from ..elec.library import fmt, props_of, value_text
from .display import Drawing, Flow, Tag, fade, rgb
from .marks import hot_path, shorted_wires, spark, states

STYLES = {
    "sheet": dict(bg="#ffffff", body="#a40000", fill=None, wire="#0a8a0a", pin="#a40000", text="#7a7a7a", value="#6f6f6f", ref="#6f6f6f", label="#a40000", frame="#a40000", grid="#e6e9ec"),
    "kicad": dict(bg="#fbfaf3", body="#840000", fill="#ffffc2", wire="#009600", pin="#a90000", text="#006464", value="#006464", ref="#006464", label="#0f0f0f", frame="#840000", grid="#dddccf"),
    "print": dict(bg="#ffffff", body="#111111", fill=None, wire="#111111", pin="#111111", text="#111111", value="#111111", ref="#111111", label="#111111", frame="#111111", grid=None),
    "dark": dict(bg="#14171c", body="#e8b04a", fill="#1d222a", wire="#4cc38a", pin="#c9ced6", text="#9fb4d0", value="#8fa3b8", ref="#e6e9ee", label="#f0f2f5", frame="#3d4550", grid="#20252d"),
}
ZIGZAG = [("line", [(-1, 0), (-.83, .4), (-.5, -.4), (-.17, .4), (.17, -.4), (.5, .4), (.83, -.4), (1, 0)])]


def draw(ckt: Circuit, report=None, dc=None, style="sheet", ansi=False, title="", rev=0, flow=True, volts=False, selected=(), frame=True) -> Drawing:
    s = {k: rgb(v) if v else None for k, v in STYLES[style].items()}
    d = Drawing(bg=s["bg"], grid=s["grid"], unit=1.0)
    routes = ckt.routes()
    if frame:
        _frame(d, s, ckt, routes, title, rev)
    findings = report.findings if report else []
    bad = shorted_wires(findings)
    hot_pins = {p for f in findings if f.severity == "error" and not f.waived for p in f.where.get("pins", ())}

    for wid, pts in routes.items():
        d.hit(f"wire:{wid}", "line", pts, 2)
        if f"wire:{wid}" in selected:
            d.line(pts, fade(rgb("#2f7cf6"), .35), .55)
        d.line(pts, s["wire"], .11)
        amps = dc.wire_amps.get(wid, 0.0) if dc else 0.0
        if wid in bad:
            hot_path(d, pts, .1, amps or 1e-3)
        elif flow and abs(amps) > 1e-7:
            d.flows.append(Flow(pts, amps, wid))
    for j, data in ckt.c["junctions"].items():
        d.circle(*data["at"], .22, s["wire"])
        d.hit(f"junction:{j}", "point", [data["at"]], 3)
    joints = {}
    for w in ckt.c["wires"].values():
        for ep in (w["from"], w["to"]):
            joints[ep] = joints.get(ep, 0) + 1
    for ep, n in joints.items():
        if n > 1 and ep not in ckt.c["junctions"] and ep not in ckt.c["labels"]:
            d.circle(*ckt.pin_pos(ep)[0], .22, s["wire"])

    boxes = {}
    for ref, sym in ckt.symbols.items():
        dev = ckt.devices[ref]
        if dev is None:
            x, y = sym["at"]
            d.rect(x - 2, y - 1, 4, 2, None, rgb("#e5261f"), .1)
            d.text(x, y, f"{ref}: unknown {sym['type']}", .6, rgb("#e5261f"), "c")
            continue
        places = [box for box, _ in ckt.body_boxes(ref)]
        boxes[ref] = places[0]
        if f"symbol:{ref}" in selected:
            for x0, y0, x1, y1 in places:
                d.rect(x0 - .5, y0 - .5, x1 - x0 + 1, y1 - y0 + 1, fade(rgb("#2f7cf6"), .16), rgb("#2f7cf6"), .08, round=.3)
        _symbol(d, s, ckt, ref, sym, dev, joints, hot_pins, ansi)
        for x0, y0, x1, y1 in places:
            d.hit(f"symbol:{ref}", "box", [(x0 - .3, y0 - .3), (x1 + .3, y1 + .3)], 1)
    for lid, lab in ckt.c["labels"].items():
        _label(d, s, lab, lid, f"label:{lid}" in selected)
    if volts and dc:
        _volts(d, ckt, dc, routes, s)
    if report:
        states(d, report.device_state, boxes, .62)
        for f in findings:
            if f.rule == "E01" and not f.waived:
                for p in f.where.get("pins", ())[:1]:
                    x, y = ckt.pin_pos(p)[0]
                    spark(d, x, y, .6)
    return d


def _symbol(d, s, ckt, ref, sym, dev, joints, hot_pins, ansi):
    ax, ay = sym["at"]
    rot, mir = sym.get("rot", 0), sym.get("mirror", False)

    def T(x, y):
        rx, ry = rotate(x, y, rot, mir)
        return ax + rx, ay + ry

    art = ZIGZAG if ansi and dev.type == "R" else dev.art
    if dev.type == "SWITCH" and props_of(dev, sym).get("closed"):
        art = [*dev.art[:-1], ("line", [(-.8, 0), (.8, 0)])]
    for a in art:
        if a[0] == "line":
            d.line([T(*p) for p in a[1]], s["body"], .1 * (a[2] if len(a) > 2 else 1.1))
        elif a[0] == "poly":
            d.poly([T(*p) for p in a[1]], s["fill"] if a[2] == "body" else s["body"], s["body"], .11)
        elif a[0] == "circle":
            d.circle(*T(a[1], a[2]), a[3], s["fill"] if a[4] == "body" else None, s["body"], .11)
        elif a[0] == "arc":
            pts = [T(a[1] + a[3] * math.cos(math.radians(t)), a[2] + a[3] * math.sin(math.radians(t))) for t in range(a[4], a[5] + 1, 15)]
            d.line(pts, s["body"], .11)
        elif a[0] == "text":
            d.text(*T(a[1], a[2]), a[3], a[4], s["body"], "c", "c")
    is_box = len(art) == 1 and art[0][0] == "poly" and dev.category not in ("Passive",)
    for p in dev.pins:
        ep = f"{ref}.{p.name}"
        (px, py), (ox, oy) = ckt.pin_pos(ep)
        inner = (px - ox * p.length, py - oy * p.length)
        d.line([(px, py), inner], s["pin"], .09)
        d.hit(f"pin:{ep}", "point", [(px, py)], 4)
        flat = oy == 0
        if p.show_name and dev.category != "Connector" and not flat and len(p.name) > 3:
            d.text(inner[0], inner[1] - oy * (.32 + len(p.name) * .17), p.name, .56, s["text"], "c", "c", rot=90)
        elif p.show_name and dev.category != "Connector":
            t = .32
            d.text(inner[0] - ox * t, inner[1] - oy * t, p.name, .56, s["text"], "c" if not flat else ("l" if ox < 0 else "r"), "c" if flat else ("t" if oy > 0 else "b"))
        if is_box or p.show_name:
            mid = ((px + inner[0]) / 2, (py + inner[1]) / 2)
            num = p.num.split(".")[-1]
            d.text(mid[0] + (0 if flat else -.18), mid[1] + (.17 if flat else 0), num, .4, fade(s["pin"], .9), "c" if flat else "r", "b" if flat else "c")
        if ep not in joints:
            if p.name in sym.get("unused", ()) or p.type == "no_connect":
                d.line([(px - .25, py - .25), (px + .25, py + .25)], rgb("#3c5fd0"), .08)
                d.line([(px - .25, py + .25), (px + .25, py - .25)], rgb("#3c5fd0"), .08)
            else:
                d.circle(px, py, .17, None, s["pin"], .06)
        if ep in hot_pins:
            d.pulse = True
            d.circle(px, py, .42, None, rgb("#e5261f"), .11)
            d.pulse = False
    val = value_text(dev, sym)
    if dev.pieces:
        for (x0, y0, x1, y1), letter in ckt.body_boxes(ref):
            d.text((x0 + x1) / 2, y1 + .35, ref + letter, .74, s["ref"], "c", "b", bold=True)
            d.text((x0 + x1) / 2, y0 - .35, val, .62, s["value"], "c", "t")
        return
    x0, y0, x1, y1 = ckt.body_box(ref)
    sides = {ckt.pin_pos(f"{ref}.{p.name}")[1] for p in dev.pins}
    if (0, 1) in sides or (0, -1) in sides:
        if is_box and len(dev.pins) > 2:
            d.text(x0, y1 + .3, ref, .74, s["ref"], "l", "b", bold=True)
            d.text(x1, y0 - .3, val, .58, s["value"], "r", "t")
        else:
            d.text(x1 + .45, (y0 + y1) / 2 + .1, ref, .74, s["ref"], "l", "b", bold=True)
            d.text(x1 + .45, (y0 + y1) / 2 - .15, val, .62, s["value"], "l", "t")
    else:
        d.text((x0 + x1) / 2, y1 + .35, ref, .74, s["ref"], "c", "b", bold=True)
        d.text((x0 + x1) / 2, y0 - .35, val, .62, s["value"], "c", "t")


def _label(d, s, lab, lid, sel):
    (x, y), rot, c = lab["at"], lab.get("rot", 0), s["label"]

    def T(px, py):
        rx, ry = rotate(px, py, rot)
        return x + rx, y + ry

    d.hit(f"label:{lid}", "box", [(x - 1, y - 1.3), (x + 1, y + 1.3)], 1)
    d.hit(f"pin:{lid}", "point", [(x, y)], 3)
    if sel:
        d.rect(x - 1.1, y - 1.4, 2.2, 2.8, fade(rgb("#2f7cf6"), .16), rgb("#2f7cf6"), .08, round=.3)
    if lab["kind"] == "ground":
        d.line([T(0, 0), T(0, -.5)], c, .1)
        for i, w in enumerate((.75, .48, .2)):
            d.line([T(-w, -.5 - .25 * i), T(w, -.5 - .25 * i)], c, .12)
        d.text(*T(0, -1.55), lab["net"], .55, c, "c", "c")
    elif lab["kind"] == "power":
        d.line([T(0, 0), T(0, .6)], c, .1)
        d.line([T(-.4, .25), T(0, .75), T(.4, .25)], c, .12)
        d.text(*T(0, 1.2), lab["net"], .62, c, "c", "c", bold=True)
    else:
        w = len(lab["net"]) * .5 + .7
        d.poly([T(0, 0), T(.4, .45), T(.4 + w, .45), T(.4 + w, -.45), T(.4, -.45)], None, c, .09)
        cx, cy = T(.4 + w / 2, 0)
        d.text(cx, cy, lab["net"], .55, c, "c", "c", rot=90 if rot % 180 else 0)


def _volts(d, ckt, dc, routes, s):
    """One voltage tag per net, on its longest straight wire."""
    done = {}
    for wid, pts in routes.items():
        net = ckt.net_of[ckt.c["wires"][wid]["from"]]
        for a, b in zip(pts, pts[1:]):
            n = math.dist(a, b)
            if a[1] == b[1] and n > done.get(net, (1.5,))[0]:
                done[net] = (n, (a[0] + b[0]) / 2, a[1], dc.volts.get(ckt.c["wires"][wid]["from"]))
    for _, x, y, v in done.values():
        if v is None:
            continue
        t = fmt(round(v, 4), "V") if abs(v) > 5e-4 else "0 V"
        d.tags.append(Tag((x, y + .62), t, .42, rgb("#b36200"), rgb("#c77700"), s["bg"]))


def _frame(d, s, ckt, routes, title, rev):
    xs, ys = [], []
    for r, dev in ckt.devices.items():
        if dev:
            b = ckt.body_box(r)
            xs += [b[0] - 3, b[2] + 3]
            ys += [b[1] - 2, b[3] + 2]
    for pts in routes.values():
        xs += [p[0] for p in pts]
        ys += [p[1] for p in pts]
    for lab in ckt.c["labels"].values():
        xs.append(lab["at"][0])
        ys += [lab["at"][1] - 2, lab["at"][1] + 2]
    if not xs:
        xs, ys = [0, 60], [0, 40]
    x0, x1, y0, y1 = min(xs) - 3, max(xs) + 3, min(ys) - 8, max(ys) + 3
    if x1 - x0 < 1.414 * (y1 - y0):
        g = (1.414 * (y1 - y0) - (x1 - x0)) / 2
        x0, x1 = x0 - g, x1 + g
    else:
        g = ((x1 - x0) / 1.414 - (y1 - y0)) / 2
        y0, y1 = y0 - g, y1 + g
    x0, y0, x1, y1 = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    d.extent = (x0, y0, x1, y1)
    c = s["frame"]
    d.rect(x0, y0, x1 - x0, y1 - y0, None, c, .09)
    d.rect(x0 + 1, y0 + 1, x1 - x0 - 2, y1 - y0 - 2, None, c, .06)
    cols, rows = max(4, round((x1 - x0) / 12)), max(3, round((y1 - y0) / 12))
    for i in range(cols):
        a = x0 + (x1 - x0) * i / cols
        for y in (y0, y1 - 1):
            if i:
                d.line([(a, y), (a, y + 1)], c, .06)
            d.text(a + (x1 - x0) / cols / 2, y + .5, str(i + 1), .55, c, "c")
    for i in range(rows):
        a = y1 - (y1 - y0) * i / rows
        for x in (x0, x1 - 1):
            if i:
                d.line([(x, a), (x + 1, a)], c, .06)
            d.text(x + .5, a - (y1 - y0) / rows / 2, chr(65 + i), .55, c, "c")
    w, h = 21, 4.2
    bx, by = x1 - 1 - w, y0 + 1
    d.rect(bx, by, w, h, fade(s["bg"], 1), c, .08)
    d.line([(bx, by + 1.5), (bx + w, by + 1.5)], c, .06)
    d.line([(bx + 14.5, by), (bx + 14.5, by + 1.5)], c, .06)
    d.text(bx + .5, by + 3.5, "TITLE", .4, fade(c, .75))
    d.text(bx + .5, by + 2.4, title or "Untitled", 1.0, c, bold=True)
    d.text(bx + .5, by + .75, "Colosseum schematic", .55, c)
    d.text(bx + 15, by + .75, f"REV {rev}", .55, c)
