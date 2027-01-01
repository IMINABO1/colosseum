"""The schematic, wiring and board editors: drawing, and tools that edit the same design file the agent edits."""
from __future__ import annotations

import math
import time

import blf
import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty

from .. import importers
from ..doc import CommandError
from ..draw.display import Drawing, fade, rgb
from ..elec.board import Copper
from ..elec.library import fmt, value_text
from . import gpu2d, loom
from .gpu2d import View
from .state import S, on_canvas, redraw, view_of, while_shown

VIEWS: dict[tuple, View] = {}
T0 = time.time()
over: Drawing | None = None
hint = ""
BLUE = rgb("#2f7cf6")
BAR, SCALE_INK = rgb("#5b6575"), rgb("#8b94a3")
NOTCH = 1 / .925     # how much closer one step of the wheel goes, as in Blender's video editor


def view_for(area) -> View:
    return VIEWS.setdefault((area.as_pointer(), area.spaces.active.tree_type), View())


def draw():
    ctx = bpy.context
    kind = view_of(ctx)
    if kind is None:
        return
    region = ctx.region
    if kind == "chat":
        from . import chat
        chat.draw(region)
        return
    if S.design is None:
        gpu2d.box(region, 0, 0, region.width, region.height, (.95, .95, .95, 1))
        return
    if region.width < 60 or region.height < 60:
        return
    v = view_for(ctx.area)
    if kind == "loom":
        return loom.draw(region, v)
    if kind == "scope":
        from ..draw.scope import least
        wide, tall, _ = _room(region)
        unit = 3.8 * ctx.preferences.system.ui_scale
        unit *= max(min(tall / unit / max(least(S.scope), 1), 1), .72)      # a little smaller before anything has to be scrolled to
        pane = round(wide / unit, 1), round(tall / unit, 1)
        if pane != getattr(v, "pane", None):
            v.pane, v.k = pane, 0
        S.scope_pane = pane
    d = S.drawing(kind)
    if kind == "scope" and hasattr(d, "axis"):
        _place_graphs(region, v, d, unit)
    elif not v.k:
        v.fit(region, d.box() or (0, 0, 40, 25))
    extra = over if over and getattr(over, "area", None) == ctx.area.as_pointer() else _hover(d)
    reading = None
    if kind == "scope":
        from ..draw.scope import cursor
        from . import motion
        playing = at = motion.playhead(d) if ctx.workspace.name == motion.TAB else None
        if at is None and S.scope_mouse is not None and hasattr(d, "axis") and 0 <= S.scope_mouse <= d.axis.wide:
            at = d.axis.value(S.scope_mouse)
        if at is not None and (got := cursor(S.scope, d, at)):
            extra, reading = got
            if playing is not None:
                reading += "    Drag to move through time. Space plays."
    gpu2d.paint(region, v, d, time.time() - T0, extra)
    if kind == "scope" and hasattr(d, "axis"):
        _edges(region, v, d)
    _way_back(region, v, d if kind != "scope" else None)
    _status(region, kind, d.bg, reading)


def _way_back(region, v, d):
    """A button in the middle of the view when the drawing has been lost from it."""
    v.back = None
    s, wide = bpy.context.preferences.system.ui_scale, region.width - gpu2d._overlap(region)
    if d is None or not d.lost(*v.to_unit(region, 0, 0), *v.to_unit(region, wide, region.height), 40 * s / v.k):
        return
    text, size = "Back to the drawing", 15 * s
    blf.size(0, size)
    w, h = blf.dimensions(0, text)[0] + 36 * s, 36 * s
    x, y = (wide - w) / 2, (region.height - h) / 2
    v.back = x, y, x + w, y + h
    gpu2d.box(region, x, y, w, h, BLUE, None, 8 * s)
    gpu2d.draw_text(x + 18 * s, y + h / 2 - size * .35, text, size, (1, 1, 1, 1))


def _room(region) -> tuple[float, float, float]:
    """Width and height there is for graphs, and how high up they start: over the bar and the line of text at the bottom."""
    s = bpy.context.preferences.system.ui_scale
    foot = 12 + 22 * s
    return region.width - gpu2d._overlap(region) - 40 * s, max(region.height - foot - 8 * s, 20), foot


def _place_graphs(region, v, d, unit):
    """Graphs keep their size when you zoom: only the part of the scale they show changes. Strips that don't fit are scrolled to."""
    x0, y0, x1, y1 = d.box()
    side = gpu2d._overlap(region)
    wide, tall, foot = _room(region)
    v.k = min(unit, wide / (x1 - x0))
    v.beyond = max((y1 - y0) * v.k - tall, 0)
    if v.beyond < 2:
        v.beyond = 0
    v.scroll = min(max(v.scroll, 0), v.beyond)
    v.cx = (x0 + x1) / 2 + side / 2 / v.k
    v.cy = y1 - (foot + tall - region.height / 2 + v.scroll) / v.k


def _edges(region, v, d):
    """The numbers of the bottom scale when it is scrolled out of sight, and thin bars that show which part you are looking at."""
    ax, s = d.axis, bpy.context.preferences.system.ui_scale
    left, right = v.to_px(region, (0, 0))[0], v.to_px(region, (ax.wide, 0))[0]
    _, tall, foot = _room(region)
    if v.beyond:
        size = 1.7 * v.k * 1.35
        gpu2d.box(region, 0, 0, region.width, foot + size, d.bg)
        gpu2d.box(region, 0, foot + tall, region.width, region.height - foot - tall, d.bg)
        for x, text in d.scale:
            gpu2d.draw_text(v.to_px(region, (x, 0))[0], foot + size * .8, text, size, SCALE_INK, "c", "t")
        seen = tall * tall / (tall + v.beyond)
        gpu2d.box(region, region.width - gpu2d._overlap(region) - 6 * s, foot + (tall - seen) * (1 - v.scroll / v.beyond), 3 * s, seen, BAR, None, 1.5 * s)
    if not ax.whole:
        per = (right - left) / (ax.high - ax.low)
        gpu2d.box(region, left, foot - 5 * s, right - left, 3 * s, fade(BAR, .3), None, 1.5 * s)
        gpu2d.box(region, left + (ax.lo - ax.low) * per, foot - 5 * s, max((ax.hi - ax.lo) * per, 6 * s), 3 * s, BAR, None, 1.5 * s)


def _graphs(context):
    """The bottom scale of the graphs under the mouse, or None for a drawing or a table, which zoom like a picture."""
    return getattr(S.drawing("scope"), "axis", None) if view_of(context) == "scope" else None


def _hover(d):
    if not S.hover or S.hover in S.selected:
        return None
    o = Drawing()
    for h in d.hits:
        if h.tag == S.hover:
            if h.kind == "line":
                o.line(h.pts, fade(BLUE, .4), .35 * d.unit)
            elif h.kind == "box":
                (x0, y0), (x1, y1) = h.pts
                o.rect(x0, y0, x1 - x0, y1 - y0, fade(BLUE, .07), fade(BLUE, .8), .06 * d.unit)
            else:
                o.circle(*h.pts[0], .4 * d.unit, fade(BLUE, .25), BLUE, .08 * d.unit)
    return o


def _status(region, kind, paper, reading=None):
    dark = kind in ("board", "scope") or S.opts.sheet_style == "dark" and kind == "schematic"
    ink = rgb("#c9ced6") if dark else rgb("#4b5260")
    if kind == "sketch":
        from .pad import HINTS
        reading = HINTS["slider" if (S.hover or "").startswith("slider:") else S.opts.pad_tool]
    line = hint or reading or describe(S.hover) or {
        "schematic": "Drag a part to move it. Drag from a pin to wire it. Shift A adds a device, R rotates, X deletes, E edits.",
        "wiring": "Drag a part to move it on the bench. Drag from a terminal to wire it.",
        "board": "Drag a part to move it. T draws a track, R rotates, X deletes.",
        "scope": "Move the mouse over a graph to read it. Wheel zooms in on it, middle button drags, Home shows all."}[kind]
    y, size = gpu2d.floor(region, 12), 13 * bpy.context.preferences.system.ui_scale
    rows = gpu2d.beside(region, line, size)
    blf.size(0, round(size))
    if line:        # the drawing may reach down here
        gpu2d.box(region, 6, y - size * .5, max(blf.dimensions(0, r)[0] for r in rows) + 16, len(rows) * size * 1.4 + size * .5, fade(paper, .9), None, 4)
    for row in reversed(rows):
        gpu2d.draw_text(14, y, row, size, ink)
        y += size * 1.4
    if not (kind == "scope" and bpy.context.workspace.name == "Simulation"):      # the 3D view above says it
        gpu2d.notes(region, y + 6)


def describe(tag) -> str:
    """What the solver says about the thing under the cursor."""
    if not tag or S.ctx is None:
        return ""
    kind, _, key = tag.partition(":")
    ckt, dc = S.ctx.ckt, S.ctx.dc
    if kind == "pad":
        kind = "pin"
    if kind == "pin" and key in ckt.net_of:
        if not dc.converged:
            return f"{key}    net {ckt.net_of[key]}    not solved"
        v, i = dc.volts.get(key), dc.pin_amps.get(key)
        return f"{key}    net {ckt.net_of[key]}    {fmt(v, 'V') if v is not None else 'floating'}" + (f"    {fmt(abs(i), 'A')} {'in' if i > 0 else 'out'}" if i else "")
    if kind == "wire" and key in ckt.c["wires"]:
        w = ckt.c["wires"][key]
        if not dc.converged:
            return f"{key}    {w['from']} to {w['to']}    not solved"
        v, i = dc.volts.get(w["from"]), dc.wire_amps.get(key, 0)
        return f"{key}    {w['from']} to {w['to']}    {fmt(v, 'V') if v is not None else 'floating'}    {fmt(abs(i), 'A')}"
    if kind in ("symbol", "part") and key in ckt.symbols and ckt.devices[key]:
        st = S.report.device_state.get(key, {})
        dev = ckt.devices[key]
        return f"{key}    {dev.title}    {value_text(dev, ckt.symbols[key])}" + (f"    {st['state']}: {st['why']}" if st else "")
    return ""


def _find(context, event, kinds=None):
    v = view_for(context.area)
    kind = view_of(context)
    d = S.drawing(kind)
    x, y = v.to_unit(context.region, event.mouse_region_x, event.mouse_region_y)
    return kind, d, (x, y), d.pick(x, y, max(10 / v.k, .3 * d.unit), kinds)


class In2D:
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return view_of(context) in ("schematic", "wiring", "board") and S.design is not None

    def leave(self, context):
        global over, hint
        over, hint = None, ""


class ATLAS_OT_enlarge(bpy.types.Operator):
    """Give the graphs the whole window, or put them back"""
    bl_idname, bl_label = "atlas.enlarge", "Enlarge"

    @classmethod
    def poll(cls, context):
        return view_of(context) == "scope"

    def execute(self, context):
        view_for(context.area).k = 0
        return bpy.ops.screen.screen_full_area()


class ATLAS_OT_view_zoom(bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.view_zoom", "Zoom", {"INTERNAL"}
    factor: bpy.props.FloatProperty(default=1.25, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return view_of(context) is not None

    def invoke(self, context, event):
        if view_of(context) == "chat":
            from . import chat
            dy = event.mouse_y - event.mouse_prev_y
            chat.scroll(-dy / 40 if event.type == "TRACKPADPAN" else 1 if self.factor > 1 else -1)
        elif view_of(context) == "loom":
            loom.zoom(context, view_for(context.area), event.mouse_region_x, 1.01 ** (event.mouse_x - event.mouse_prev_x) if event.type == "TRACKPADZOOM" else self.factor)
        else:
            v, pinch = view_for(context.area), event.type == "TRACKPADZOOM"
            f = 1.01 ** (event.mouse_x - event.mouse_prev_x) if pinch else self.factor
            if (ax := _graphs(context)) is None:
                v.zoom(context.region, event.mouse_region_x, event.mouse_region_y, f)
            elif v.k:
                step, up = 40 * context.preferences.system.ui_scale, 1 if f > 1 else -1
                if event.ctrl and not pinch:
                    S.scope_span = ax.moved(-up * step / v.k)
                elif event.shift and not pinch:
                    v.scroll -= up * step
                else:
                    S.scope_span = ax.zoomed(v.to_unit(context.region, event.mouse_region_x, 0)[0], f if pinch else NOTCH ** up)
        context.area.tag_redraw()
        return {"FINISHED"}


class Looks(In2D):
    """For tools that only move the view, so they work on graphs and History too."""

    @classmethod
    def poll(cls, context):
        return view_of(context) in ("schematic", "wiring", "board", "scope", "loom", "sketch") and S.design is not None


class ATLAS_OT_hover(Looks, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.hover", "Hover", {"INTERNAL"}

    def invoke(self, context, event):
        if context.region.type == "WINDOW" and view_for(context.area).k:
            if view_of(context) == "loom":
                loom.hover(context, event)
                return {"PASS_THROUGH"}
            if view_of(context) == "scope":
                S.scope_mouse = view_for(context.area).to_unit(context.region, event.mouse_region_x, event.mouse_region_y)[0]
                context.area.tag_redraw()
                return {"PASS_THROUGH"}
            tag = _find(context, event)[3]
            if tag != S.hover:
                S.hover = tag
                context.area.tag_redraw()
        return {"PASS_THROUGH"}


class ATLAS_OT_view_pan(Looks, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.view_pan", "Pan", {"INTERNAL", "GRAB_CURSOR", "BLOCKING"}

    def invoke(self, context, event):
        if event.type == "TRACKPADPAN":
            self._by(context, event.mouse_x - event.mouse_prev_x, event.mouse_y - event.mouse_prev_y)
            return {"FINISHED"}
        self.last = event.mouse_x, event.mouse_y
        self.closer = event.mouse_region_x if event.ctrl and _graphs(context) else None
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    @while_shown
    def modal(self, context, event):
        if event.type == "MOUSEMOVE":
            self._by(context, event.mouse_x - self.last[0], event.mouse_y - self.last[1])
            self.last = event.mouse_x, event.mouse_y
        elif event.value == "RELEASE":
            return {"FINISHED"}
        return {"RUNNING_MODAL"}

    closer = None       # where a drag that zooms began

    def _by(self, context, dx, dy):
        v, ax = view_for(context.area), _graphs(context)
        if view_of(context) == "loom":
            loom.pan(context, v, dx, dy)
        elif not v.k:
            return
        elif ax is None:
            v.cx -= dx / v.k
            v.cy -= dy / v.k
        elif self.closer is not None:
            S.scope_span = ax.zoomed(v.to_unit(context.region, self.closer, 0)[0], 1.01 ** dx)
        else:
            S.scope_span = ax.moved(-dx / v.k)
            v.scroll += dy
        context.area.tag_redraw()


class ATLAS_OT_view_all(Looks, bpy.types.Operator):
    """Fit the whole drawing in the view"""
    bl_idname, bl_label = "atlas.view_all", "Show all"

    def execute(self, context):
        if _graphs(context):
            S.scope_span, view_for(context.area).scroll = None, 0
            context.area.tag_redraw()
            return {"FINISHED"}
        region = next(r for r in context.area.regions if r.type == "WINDOW")
        if view_of(context) == "loom":
            loom.fit(region, view_for(context.area))
            context.area.tag_redraw()
            return {"FINISHED"}
        view_for(context.area).fit(region, S.drawing(view_of(context)).box() or (0, 0, 40, 25))
        context.area.tag_redraw()
        return {"FINISHED"}


def show_over(context, d: Drawing | None, text=""):
    global over, hint
    over, hint = d, text
    if d is not None:
        d.area = context.area.as_pointer()
    context.area.tag_redraw()


BOXED = ("symbol", "wire", "label", "junction", "part", "track")


class ATLAS_OT_select(In2D, bpy.types.Operator):
    """Click to select, drag to move, drag from a pin to wire, drag on empty paper to select everything in a box"""
    bl_idname, bl_label, bl_options = "atlas.select", "Select", {"INTERNAL", "BLOCKING"}
    extend: BoolProperty(options={"SKIP_SAVE"})

    def invoke(self, context, event):
        self.px = event.mouse_region_x, event.mouse_region_y
        if (b := view_for(context.area).back) and b[0] <= self.px[0] <= b[2] and b[1] <= self.px[1] <= b[3]:
            return bpy.ops.atlas.view_all()
        self.kind, self.d, self.start, self.tag = _find(context, event)
        self.moving = False
        if self.tag and self.tag.startswith("pin:") and self.kind != "board":
            bpy.ops.atlas.wire("INVOKE_DEFAULT")
            return {"FINISHED"}
        if self.tag and self.tag.startswith("pad:"):
            self.tag = f"part:{self.tag[4:].partition('.')[0]}"
        self.group = self.tag in S.selected and not self.extend
        self.before = S.selected if self.extend else []
        if not self.group:
            S.select(self.tag, self.extend)
        if self.tag and self.tag.split(":")[0] in ("wire", "track", "net"):
            S.select(self.tag, self.extend) if self.group else None
            return {"FINISHED"}
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    @while_shown
    def modal(self, context, event):
        v = view_for(context.area)
        x, y = v.to_unit(context.region, event.mouse_region_x, event.mouse_region_y)
        if event.type == "MOUSEMOVE":
            if not self.moving and math.dist(self.px, (event.mouse_region_x, event.mouse_region_y)) > 5:
                self.moving = True
            if self.moving and self.tag is None:
                o = Drawing()
                x0, y0, x1, y1 = self._area(x, y)
                o.rect(x0, y0, x1 - x0, y1 - y0, fade(BLUE, .12), BLUE, 1.2 / v.k)
                show_over(context, o)
            elif self.moving:
                self.delta = self._snap(x - self.start[0], y - self.start[1], event)
                show_over(context, self._ghost(), f"{self.delta[0]:g}, {self.delta[1]:g}")
        elif event.type in ("ESC", "RIGHTMOUSE"):
            show_over(context, None)
            return {"CANCELLED"}
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            show_over(context, None)
            if self.moving and self.tag is None:
                S.choose([*self.before, *self.d.within(*self._area(x, y), BOXED)])
            elif self.moving and self.delta != (0, 0):
                S.do(*move_commands(self.kind, S.selected, self.delta), note="move")
            elif self.group and not self.moving:
                S.select(self.tag)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}

    def _area(self, x, y):
        (a, b), (c, d) = zip(self.start, (x, y))
        return min(a, b), min(c, d), max(a, b), max(c, d)

    def _snap(self, dx, dy, event):
        step = {"schematic": 1.0, "wiring": 1.27, "board": .1 if event.shift else .5}[self.kind]
        return round(round(dx / step) * step, 3), round(round(dy / step) * step, 3)

    def _ghost(self):
        o = Drawing()
        dx, dy = self.delta
        for h in self.d.hits:
            if h.tag in S.selected and h.kind == "box":
                (x0, y0), (x1, y1) = h.pts
                o.rect(x0 + dx, y0 + dy, x1 - x0, y1 - y0, fade(BLUE, .14), BLUE, .08 * self.d.unit)
        ckt = S.ctx.ckt
        if self.kind == "schematic":
            for w in ckt.c["wires"].values():
                ends = [(w["from"], self._in(w["from"])), (w["to"], self._in(w["to"]))]
                if any(m for _, m in ends):
                    pts = [(p[0] + (dx if m else 0), p[1] + (dy if m else 0)) for (ep, m) in ends for p in [ckt.pin_pos(ep)[0]]]
                    o.line(pts, fade(BLUE, .7), .07)
        elif self.kind == "board":
            b = S.ctx.board
            for net, groups in b.groups.items():
                pads = [i for g in groups for i in g if i.kind == "pad"]
                mine = [p for p in pads if f"part:{p.id.partition('.')[0]}" in S.selected]
                rest = [p for p in pads if p not in mine]
                for p in mine if rest else ():
                    a = (p.center[0] + dx, p.center[1] + dy)
                    q = min(rest, key=lambda q: math.dist(q.center, a)).center
                    o.line([a, q], fade((1, 1, 1, 1), .5), .06)
        return o

    @staticmethod
    def _in(ep):
        return f"symbol:{ep.partition('.')[0]}" in S.selected or f"label:{ep}" in S.selected or f"junction:{ep}" in S.selected


def move_commands(kind, tags, delta):
    d, out = S.data, []
    for t in tags:
        k, _, key = t.partition(":")
        if kind == "schematic" and k == "symbol":
            at = d["circuit"]["symbols"][key]["at"]
            out.append({"do": "move_symbol", "ref": key, "at": [at[0] + delta[0], at[1] + delta[1]]})
        elif kind == "schematic" and k in ("label", "junction"):
            at = d["circuit"][k + "s"][key]["at"]
            out.append({"do": "move_label", "id": key, "at": [at[0] + delta[0], at[1] + delta[1]]})
        elif kind == "wiring" and k == "symbol":
            from ..draw.wiring import Bench
            x, y, r = Bench(S.ctx.ckt).at[key]
            out.append({"do": "place_module", "ref": key, "at": [x + delta[0], y + delta[1]], "rot": r})
        elif kind == "board" and k == "part":
            p = d["pcb"]["placement"][key]
            out.append({"do": "place_part", "ref": key, "at": [p["at"][0] + delta[0], p["at"][1] + delta[1]], "rot": p.get("rot", 0)})
    return out


class ATLAS_OT_wire(In2D, bpy.types.Operator):
    """Click a pin, then another pin or wire. Click empty paper to place a corner"""
    bl_idname, bl_label, bl_options = "atlas.wire", "Wire", {"REGISTER", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return view_of(context) in ("schematic", "wiring") and S.design is not None

    def invoke(self, context, event):
        self.a, self.via, self.dragged = None, [], False
        self._click(context, event)
        self.px = event.mouse_region_x, event.mouse_region_y
        context.window_manager.modal_handler_add(self)
        self._show(context, event)
        return {"RUNNING_MODAL"}

    def _click(self, context, event):
        kind, d, at, tag = _find(context, event, ("pin", "junction", "wire"))
        k, _, key = (tag or "").partition(":")
        if self.a is None:
            if k in ("pin", "junction"):
                self.a = key
            elif k == "wire" and kind == "schematic":
                self.a = ("wire", key, [round(at[0]), round(at[1])])
            return False
        if k in ("pin", "junction") and key != self.a:
            self._finish(key)
            return True
        if k == "wire" and kind == "schematic":
            self._finish(("wire", key, [round(at[0]), round(at[1])]))
            return True
        if kind == "schematic" and not k:
            self.via.append([round(at[0]), round(at[1])])
        return False

    def _finish(self, b):
        a, via = self.a, self.via
        if isinstance(a, tuple) and isinstance(b, tuple):
            r = S.do({"do": "branch", "wire": a[1], "at": a[2]})
            a = r[0] if r else None
            if a is None:
                return
        if isinstance(a, tuple):
            a, b, via = b, a, via[::-1]
        if isinstance(b, tuple):
            S.do({"do": "branch", "wire": b[1], "at": b[2], "to": a}, note="branch a wire")
        else:
            S.do({"do": "connect", "a": a, "b": b, **({"via": via} if via else {})}, note="wire")

    def _show(self, context, event):
        kind, d, at, tag = _find(context, event, ("pin", "junction", "wire"))
        o = Drawing()
        if self.a is None:
            show_over(context, o, "Wire: click a pin to start. Esc stops.")
            return
        if isinstance(self.a, tuple):
            p = tuple(self.a[2])
        else:
            p = next((h.pts[0] for h in d.hits if h.tag in (f"pin:{self.a}", f"junction:{self.a}")), at)
        pts = [p, *map(tuple, self.via)]
        q = next((h.pts[0] for h in d.hits if h.tag == tag and h.kind == "point"), at if kind == "wiring" else (round(at[0]), round(at[1])))
        for n in [q]:
            if pts[-1][0] != n[0] and pts[-1][1] != n[1] and kind == "schematic":
                pts.append((n[0], pts[-1][1]))
            pts.append(n)
        o.line(pts, BLUE, .14 * d.unit)
        if tag:
            o.circle(*q, .45 * d.unit, fade(BLUE, .25), BLUE, .08 * d.unit)
        src = self.a if isinstance(self.a, str) else self.a[1]
        show_over(context, o, f"{src} to {tag.partition(':')[2]}" if tag else f"{src} to … click a pin or a wire. Esc stops.")

    @while_shown
    def modal(self, context, event):
        if event.type == "LEFTMOUSE" and not on_canvas(context, event):
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self.dragged |= math.dist(self.px, (event.mouse_region_x, event.mouse_region_y)) > 8
            self._show(context, event)
        elif event.type in ("ESC", "RIGHTMOUSE"):
            show_over(context, None)
            return {"CANCELLED"}
        elif event.type == "LEFTMOUSE" and (event.value == "PRESS" or (event.value == "RELEASE" and self.dragged)):
            self.dragged = False
            self.px = event.mouse_region_x, event.mouse_region_y
            if self._click(context, event):
                show_over(context, None)
                return {"FINISHED"}
            self._show(context, event)
        elif event.type in ("WHEELUPMOUSE", "WHEELDOWNMOUSE", "MIDDLEMOUSE"):
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}


_parts_cache: list = []
WHOLE = "*"


def part_items(self, context):
    return _parts_cache


class ATLAS_OT_import_part(bpy.types.Operator):
    """Bring in a part, or a whole design, from KiCad. For other apps, open the file in KiCad and save it there first"""
    bl_idname, bl_label = "atlas.import_part", "Import part"
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.kicad_sym;*.kicad_sch;*.kicad_pro", options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if self.filepath.lower().endswith(".kicad_pro"):
            return bpy.ops.atlas.import_design(filepath=self.filepath)
        try:
            names = importers.look(self.filepath)
        except CommandError as e:
            S.say(f"{e}.", True)
            return {"CANCELLED"}
        if not names:
            S.say("There are no parts in that file.", True)
            return {"CANCELLED"}
        if len(names) == 1 and not self.filepath.lower().endswith(".kicad_sch"):
            return bpy.ops.atlas.import_named(file=self.filepath, part=next(iter(names)))
        _parts_cache[:] = [(n, n, about) for n, about in names.items()]
        if self.filepath.lower().endswith(".kicad_sch"):
            _parts_cache.insert(0, (WHOLE, "The whole design, as a new design", "Every part, the wiring and the board"))
        return bpy.ops.atlas.import_named("INVOKE_DEFAULT", file=self.filepath)


class ATLAS_OT_import_named(bpy.types.Operator):
    bl_idname, bl_label, bl_property, bl_options = "atlas.import_named", "Choose a part", "choice", {"INTERNAL"}
    file: StringProperty(options={"SKIP_SAVE"})
    part: StringProperty(options={"SKIP_SAVE"})
    choice: EnumProperty(items=part_items, options={"SKIP_SAVE"})

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if not self.part and self.choice == WHOLE:
            return bpy.ops.atlas.import_design(filepath=self.file)
        try:
            made, notes = importers.bring(self.file, self.part or self.choice)
        except CommandError as e:
            S.say(f"{e}.", True)
            return {"CANCELLED"}
        if not S.do(made, note=f"import {made['type']}"):
            return {"CANCELLED"}
        S.say(" ".join([f"{made['type']} is in this design. Press Device to place it.", *notes]))
        return {"FINISHED"}


class ATLAS_OT_place(In2D, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.place", "Place", {"INTERNAL", "BLOCKING"}
    kind: StringProperty(options={"SKIP_SAVE"})
    name: StringProperty(options={"SKIP_SAVE"})

    def invoke(self, context, event):
        self.rot = 0
        context.window_manager.modal_handler_add(self)
        self._show(context, event)
        return {"RUNNING_MODAL"}

    def _show(self, context, event):
        from ..elec.circuit import rotate
        from ..elec.library import device
        v = view_for(context.area)
        self.at = [round(c) for c in v.to_unit(context.region, event.mouse_region_x, event.mouse_region_y)]
        o = Drawing()
        if self.kind == "device":
            dev = device(S.data["circuit"], self.name)
            x0, y0, x1, y1 = dev.body
            pts = [rotate(x, y, self.rot) for x, y in ((x0, y0), (x1, y1))]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            o.rect(self.at[0] + min(xs), self.at[1] + min(ys), max(xs) - min(xs), max(ys) - min(ys), fade(BLUE, .12), BLUE, .09)
            for p in dev.pins:
                x, y = rotate(p.x, p.y, self.rot)
                o.circle(self.at[0] + x, self.at[1] + y, .18, BLUE)
        else:
            o.circle(*self.at, .3, BLUE)
            o.text(self.at[0] + .6, self.at[1], self.name, .9, BLUE)
        show_over(context, o, "Click to place. R rotates. Esc cancels.")

    @while_shown
    def modal(self, context, event):
        if event.type == "LEFTMOUSE" and not on_canvas(context, event):
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self._show(context, event)
        elif event.type == "R" and event.value == "PRESS":
            self.rot = (self.rot + 90) % 360
            self._show(context, event)
        elif event.type in ("ESC", "RIGHTMOUSE"):
            show_over(context, None)
            return {"CANCELLED"}
        elif event.type == "LEFTMOUSE" and event.value == "PRESS":
            show_over(context, None)
            if self.kind == "device":
                r = S.do({"do": "add_symbol", "type": self.name, "at": self.at, "rot": self.rot})
                if r:
                    S.select(f"symbol:{r[0]}")
            else:
                r = S.do({"do": "add_label", "net": self.name, "at": self.at, "rot": self.rot})
                if r:
                    S.select(f"label:{r[0]}")
            return {"FINISHED"}
        elif event.type in ("WHEELUPMOUSE", "WHEELDOWNMOUSE", "MIDDLEMOUSE"):
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}


class ATLAS_OT_add_label(In2D, bpy.types.Operator):
    """Name a net, or place a ground or supply symbol"""
    bl_idname, bl_label = "atlas.add_label", "Add net label"
    net: StringProperty(name="Net", default="GND")

    @classmethod
    def poll(cls, context):
        return view_of(context) == "schematic" and S.design is not None

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=260)

    def execute(self, context):
        bpy.ops.atlas.place("INVOKE_DEFAULT", kind="label", name=self.net.strip() or "GND")
        return {"FINISHED"}


class ATLAS_OT_rotate(In2D, bpy.types.Operator):
    """Turn the selection a quarter turn"""
    bl_idname, bl_label = "atlas.rotate", "Rotate"

    def execute(self, context):
        kind, d, out = view_of(context), S.data, []
        for t in S.selected:
            k, _, key = t.partition(":")
            if kind == "schematic" and k == "symbol":
                out.append({"do": "move_symbol", "ref": key, "rot": (d["circuit"]["symbols"][key].get("rot", 0) + 90) % 360})
            elif kind == "schematic" and k == "label":
                out.append({"do": "move_label", "id": key, "rot": (d["circuit"]["labels"][key].get("rot", 0) + 90) % 360})
            elif kind == "wiring" and k == "symbol":
                from ..draw.wiring import Bench
                x, y, r = Bench(S.ctx.ckt).at[key]
                out.append({"do": "place_module", "ref": key, "at": [x, y], "rot": (r + 90) % 360})
            elif kind == "board" and k == "part":
                p = d["pcb"]["placement"][key]
                out.append({"do": "place_part", "ref": key, "at": p["at"], "rot": (p.get("rot", 0) + 90) % 360})
        if out:
            S.do(*out, note="rotate")
        return {"FINISHED"}


class ATLAS_OT_other_side(In2D, bpy.types.Operator):
    """Put the selected parts on the other side of the board"""
    bl_idname, bl_label = "atlas.other_side", "Other side"

    @classmethod
    def poll(cls, context):
        return view_of(context) == "board" and S.design is not None

    def execute(self, context):
        placed, out = S.data["pcb"]["placement"], []
        for t in S.selected:
            key = t.partition(":")[2]
            if t.startswith("part:") and key in placed:
                p = placed[key]
                out.append({"do": "place_part", "ref": key, "at": p["at"], "rot": p.get("rot", 0), "side": "top" if p.get("side") == "bottom" else "bottom"})
        if out:
            S.do(*out, note="other side of the board")
        return {"FINISHED"}


class ATLAS_OT_arrange(bpy.types.Operator):
    """Tidy the selected parts, or the whole schematic when nothing is selected. No connection changes. Drag a box to select an area"""
    bl_idname, bl_label = "atlas.arrange", "Arrange"

    @classmethod
    def poll(cls, context):
        return view_of(context) == "schematic" and S.design is not None

    def execute(self, context):
        S.arrange([t[7:] for t in S.selected if t.startswith("symbol:")])
        if not S.selected:
            view_for(context.area).k = 0
        return {"FINISHED"}


class ATLAS_OT_mirror(In2D, bpy.types.Operator):
    """Flip the selected symbols left to right"""
    bl_idname, bl_label = "atlas.mirror", "Mirror"

    def execute(self, context):
        out = [{"do": "move_symbol", "ref": t[7:], "mirror": not S.data["circuit"]["symbols"][t[7:]].get("mirror", False)} for t in S.selected if t.startswith("symbol:")]
        if out:
            S.do(*out, note="mirror")
        return {"FINISHED"}


class ATLAS_OT_delete(In2D, bpy.types.Operator):
    """Delete the selection"""
    bl_idname, bl_label = "atlas.delete", "Delete"

    def execute(self, context):
        on_board = view_of(context) == "board"
        wires = [t[5:] for t in S.selected if t.startswith("wire:")]
        out = [{"do": "disconnect", "wire": wires}] if wires else []  # first, because deleting a part takes its wires along
        for t in S.selected:
            k, _, key = t.partition(":")
            c = {"symbol": {"do": "delete_symbol", "ref": key}, "label": {"do": "delete_label", "id": key},
                 "track": {"do": "delete_track", "id": key}, "part": {"do": "unplace_part", "ref": key}}.get(k)
            if k == "symbol" and on_board:
                c = {"do": "unplace_part", "ref": key}
            if c:
                out.append(c)
        if out:
            S.do(*out, note="delete")
        return {"FINISHED"}


def _some(names) -> str:
    names = list(names)
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


class ATLAS_OT_track(In2D, bpy.types.Operator):
    """Draw copper: click a pad, then corners, then another pad. V changes layer with a via"""
    bl_idname, bl_label, bl_options = "atlas.track", "Draw track", {"REGISTER", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return view_of(context) == "board" and S.design is not None

    def invoke(self, context, event):
        self.net, self.pts, self.layer, self.cmds = None, [], "top", []
        context.window_manager.modal_handler_add(self)
        self._show(context, event)
        return {"RUNNING_MODAL"}

    def _at(self, context, event):
        _, d, (x, y), tag = _find(context, event, ("pad",))
        b = S.ctx.board
        pad = next((i for i in b.items if i.kind == "pad" and f"pad:{i.id}" == tag), None) if tag else None
        if pad:
            return tuple(round(v, 3) for v in pad.center), pad
        x, y = round(x * 4) / 4, round(y * 4) / 4
        if self.pts and not event.ctrl:
            px, py = self.pts[-1]
            dx, dy = x - px, y - py
            if abs(dx) > 2 * abs(dy):
                y = py
            elif abs(dy) > 2 * abs(dx):
                x = px
            else:
                m = max(abs(dx), abs(dy))
                x, y = px + math.copysign(m, dx), py + math.copysign(m, dy)
        return (x, y), None

    def _show(self, context, event):
        from ..draw.board2d import COLOR
        at, pad = self._at(context, event)
        o = Drawing()
        for c in self.cmds:
            if c["do"] == "add_track":
                o.line(c["pts"], fade(COLOR[c["layer"]], .8), S.opts.track_width)
        hits = S.ctx.board.in_the_way(self._copper([*self.pts, at])) if self.pts else {}
        if self.pts:
            o.line([*self.pts, at], fade(rgb("#ffffff") if hits else COLOR[self.layer], .8), S.opts.track_width)
        for x, y in hits.values():
            o.circle(x, y, .45, None, rgb("#ff5a52"), .12)
        if self.net:
            for g in S.ctx.board.groups.get(self.net, ()):
                for i in g:
                    if i.kind == "pad":
                        o.circle(*i.center, i.r or .7, None, (1, 1, 1, 1), .12)
        show_over(context, o, f"{self.net or 'Click a pad to start'}    " + (f"Would touch {_some(hits)}    " if hits else "") + f"{self.layer} copper, {S.opts.track_width:g} mm    V: via    Esc: stop")

    def _copper(self, pts, layer="") -> list[Copper]:
        return [Copper("", self.net, (layer or self.layer,), [a, b], S.opts.track_width / 2, "track") for a, b in zip(pts, pts[1:])]

    def _finish(self):
        b, new = S.ctx.board, []
        for c in self.cmds:
            new += self._copper(c["pts"], c["layer"]) if c["do"] == "add_track" else [Copper("", self.net, b.layers, [tuple(c["at"])], b.rules["via"] / 2, "via")]
        hits = b.in_the_way(new)
        if S.do(*self.cmds, note="draw a track") is not None and hits:
            S.say(f"That track touches or crowds {_some(hits)}. Ctrl Z takes it away.", True)

    def _commit(self):
        if len(self.pts) > 1:
            self.cmds.append({"do": "add_track", "net": self.net, "pts": [list(p) for p in self.pts], "layer": self.layer, "w": S.opts.track_width})

    def leave(self, context):
        super().leave(context)
        self._commit()
        if self.cmds:
            self._finish()

    @while_shown
    def modal(self, context, event):
        if event.type == "LEFTMOUSE" and not on_canvas(context, event):
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self._show(context, event)
        elif event.type in ("ESC", "RIGHTMOUSE"):
            self.leave(context)
            context.area.tag_redraw()
            return {"FINISHED"}
        elif event.type == "V" and event.value == "PRESS" and self.pts:
            at, _ = self._at(context, event)
            self.pts.append(at)
            self._commit()
            self.cmds.append({"do": "add_via", "net": self.net, "at": list(at)})
            names = S.ctx.board.layers
            self.layer, self.pts = names[(names.index(self.layer) + 1) % len(names)], [at]
            self._show(context, event)
        elif event.type == "LEFTMOUSE" and event.value == "PRESS":
            at, pad = self._at(context, event)
            if self.net is None:
                if pad is None or pad.net is None:
                    S.say("Start on a pad that belongs to a net.", True)
                    return {"RUNNING_MODAL"}
                self.net, self.pts = pad.net, [at]
                if "top" not in pad.layers:
                    self.layer = "bottom"
            elif at != self.pts[-1]:
                self.pts.append(at)
                if pad is not None:
                    self._commit()
                    show_over(context, None)
                    self._finish()
                    return {"FINISHED"}
            self._show(context, event)
        elif event.type in ("WHEELUPMOUSE", "WHEELDOWNMOUSE", "MIDDLEMOUSE"):
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}


class ATLAS_OT_autoroute(bpy.types.Operator):
    """Route every unconnected net, with widths sized from the current each one carries"""
    bl_idname, bl_label = "atlas.autoroute", "Autoroute"

    @classmethod
    def poll(cls, context):
        return S.design is not None and bool(S.data["pcb"].get("outline"))

    def execute(self, context):
        r = S.do({"do": "autoroute"})
        if r:
            left = r[0]["unfinished"]
            S.say(f"Couldn't finish {', '.join(left)}. Move some parts apart and try again." if left else "Every net is routed.", bool(left))
        return {"FINISHED"}


class ATLAS_OT_undo(bpy.types.Operator):
    """Undo the last change to the design, to what is drawn on the model, or to the drawing board on the Sketch tab, whoever made it"""
    bl_idname, bl_label = "atlas.undo", "Undo"
    redo: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def execute(self, context):
        from . import notes, pad
        if pad.on_tab(context.window):
            pad.undo(self.redo)
        elif not (context.area and context.area.type == "VIEW_3D" and notes.undo(self.redo)):
            S.undo(self.redo)
        return {"FINISHED"}


class AtlasTree:
    @classmethod
    def poll(cls, context):
        return True


class AtlasSchematicTree(AtlasTree, bpy.types.NodeTree):
    bl_idname, bl_label, bl_icon = "AtlasSchematicTree", "Schematic", "NODETREE"


class AtlasWiringTree(AtlasTree, bpy.types.NodeTree):
    bl_idname, bl_label, bl_icon = "AtlasWiringTree", "Wiring", "PLUGIN"


class AtlasBoardTree(AtlasTree, bpy.types.NodeTree):
    bl_idname, bl_label, bl_icon = "AtlasBoardTree", "Board", "MESH_GRID"


class AtlasScopeTree(AtlasTree, bpy.types.NodeTree):
    bl_idname, bl_label, bl_icon = "AtlasScopeTree", "Simulation", "GRAPH"


class AtlasChatTree(AtlasTree, bpy.types.NodeTree):
    bl_idname, bl_label, bl_icon = "AtlasChatTree", "Assistant", "OUTLINER_OB_SPEAKER"


CLASSES = (ATLAS_OT_hover, ATLAS_OT_enlarge, ATLAS_OT_view_zoom, ATLAS_OT_view_pan, ATLAS_OT_view_all, ATLAS_OT_select, ATLAS_OT_wire, ATLAS_OT_import_part, ATLAS_OT_import_named, ATLAS_OT_place,
           ATLAS_OT_add_label, ATLAS_OT_rotate, ATLAS_OT_other_side, ATLAS_OT_arrange, ATLAS_OT_mirror, ATLAS_OT_delete, ATLAS_OT_track, ATLAS_OT_autoroute, ATLAS_OT_undo, AtlasSchematicTree,
           AtlasWiringTree, AtlasBoardTree, AtlasScopeTree, AtlasChatTree)
_keys: list = []
_handler = None


def register():
    global _handler
    for c in CLASSES:
        bpy.utils.register_class(c)
    _handler = bpy.types.SpaceNodeEditor.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is None:
        return
    nodes = kc.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
    first = kc.keymaps.new(name="View2D", space_type="EMPTY")     # sees the wheel and middle button before "Node Editor" does

    def key(op, type, value="PRESS", mods=(), km=nodes, **props):
        it = km.keymap_items.new(op, type, value, head=True, **{m: True for m in mods})
        for k, v in props.items():
            setattr(it.properties, k, v)
        _keys.append((km, it))

    key("atlas.hover", "MOUSEMOVE", "ANY")
    for mods in ((), ("ctrl",), ("shift",)):
        key("atlas.view_zoom", "WHEELUPMOUSE", mods=mods, km=first, factor=1.2)
        key("atlas.view_zoom", "WHEELDOWNMOUSE", mods=mods, km=first, factor=1 / 1.2)
        key("atlas.view_pan", "MIDDLEMOUSE", mods=mods, km=first)
    key("atlas.view_zoom", "NUMPAD_PLUS", km=first, factor=1.2)
    key("atlas.view_zoom", "NUMPAD_MINUS", km=first, factor=1 / 1.2)
    key("atlas.view_zoom", "TRACKPADZOOM", "ANY", km=first)
    key("atlas.view_zoom", "TRACKPADPAN", "ANY", km=first)     # reaches the chat only: panning a drawing is tried first
    key("atlas.view_pan", "TRACKPADPAN", "ANY", km=first)
    key("atlas.view_all", "HOME")
    key("atlas.select", "LEFTMOUSE")
    key("atlas.select", "LEFTMOUSE", mods=("shift",), extend=True)
    key("atlas.wire", "W")
    key("atlas.add_device", "A", mods=("shift",))
    key("atlas.add_label", "L")
    key("atlas.rotate", "R")
    key("atlas.other_side", "B")
    key("atlas.mirror", "M")
    key("atlas.delete", "X")
    key("atlas.delete", "DEL")
    key("atlas.track", "T")
    key("atlas.track", "T", km=kc.keymaps.new(name="Node Generic", space_type="NODE_EDITOR"))     # where Blender's T, its toolbar, is tried first
    km2 = kc.keymaps.new(name="Screen", space_type="EMPTY")
    _keys.append((km2, km2.keymap_items.new("atlas.mouse", "MOUSEMOVE", "ANY", any=True, head=True)))
    for typ, mods, redo in (("Z", ("ctrl",), False), ("Z", ("ctrl", "shift"), True), ("Y", ("ctrl",), True)):
        it = km2.keymap_items.new("atlas.undo", typ, "PRESS", head=True, **{m: True for m in mods})
        it.properties.redo = redo
        _keys.append((km2, it))


def unregister():
    if _handler:
        bpy.types.SpaceNodeEditor.draw_handler_remove(_handler, "WINDOW")
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
