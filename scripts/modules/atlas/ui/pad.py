"""The Sketch tab: a drawing board shared with the assistant, and the button that turns a sketch into a design."""
from __future__ import annotations

import math

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty

from .. import pad
from ..doc import CommandError
from ..draw import pad as pages
from ..draw.display import Drawing, fade
from .state import S, redraw, view_of, while_shown

TAB = "Sketch"
TOOLS = [("select", "Select", "Click to select, drag to move, double-click to write (V)", "RESTRICT_SELECT_OFF", 0), ("pen", "Pen", "Draw freehand (P)", "GREASEPENCIL", 1),
         ("line", "Line", "Drag a straight line (L)", "IPO_LINEAR", 2), ("arrow", "Arrow", "Drag from one shape to another to tie them together (A)", "FORWARD", 3), ("box", "Box", "Drag a box (B)", "MESH_PLANE", 4),
         ("circle", "Circle", "Drag a circle from its middle (C)", "MESH_CIRCLE", 5), ("text", "Text", "Click where the words go (T)", "FONT_DATA", 6)]
KEYS = {"V": "select", "P": "pen", "L": "line", "A": "arrow", "B": "box", "C": "circle", "T": "text"}
HINTS = {"select": "Drag a shape to move it. Double-click it to write in it. X deletes, Ctrl Z takes back.", "pen": "Drag to draw. V goes back to selecting.", "line": "Drag a line. Shift keeps it straight.",
         "arrow": "Drag from one shape to another, and the arrow stays tied to both.", "box": "Drag a box. Double-click it with Select to write in it.", "circle": "Drag from the middle outwards.",
         "text": "Click where the words should go.", "slider": "Drag the slider. Double-click it to change how far it goes, X deletes it."}
SNAP = 1.0
_pages: list = [None, []]
_choices: list = []
_trial: list = [None, None, None]       # the page, slider and value being dragged
DOES = [("turn", "Turn", "Turn the selected shapes, in degrees"), ("across", "Move across", "Move them left and right"), ("up", "Move up", "Move them up and down"), ("size", "Grow", "Make them bigger and smaller, in percent"),
        ("none", "Nothing yet", "Only the slider, for the assistant or a formula to use")]
START = {"turn": ("fold", 0, 90, "°"), "across": ("slide", 0, 40, ""), "up": ("lift", 0, 30, ""), "size": ("size", 50, 150, "%"), "none": ("size", 0, 100, "")}
ABOUT = [(k, k.capitalize(), "") for k in ("middle", "left", "right", "top", "bottom")]


def on_tab(window=None) -> bool:
    win = window or bpy.context.window or bpy.context.window_manager.windows[0]
    return win.workspace.name == TAB


def do(*cmds: dict) -> list | None:
    """Change the board as the person. A refusal is shown, never raised."""
    try:
        out = S.pad.apply(list(cmds))
    except CommandError as e:
        text = str(e)
        S.say(text.split("): ", 1)[1] if text.startswith("command ") and "): " in text else text, True)
        return None
    changed()
    return out


def undo(redo=False):
    if not S.pad.undo(redo):
        S.say(f"Nothing to {'redo' if redo else 'undo'} on the drawing board.")
    changed()


def changed():
    kept = [t for t in S.selected if S.exists(t)]
    if kept != S.selected:
        S.choose(kept)
    redraw()


def tick():
    """Pick up what the assistant drew."""
    if S.pad is None:
        return
    if S.pad.reload():
        changed()
        if S.pad.data["by"] != pad.YOU and not on_tab():
            S.say("The assistant drew on the Sketch tab.")
    now = [S.pad.root, [bool(pages.under(S.pad.data, k)) for k in S.pad.data["options"]]]
    if now != _pages:
        from .edit2d import view_for
        _pages[:] = now
        for a in bpy.context.window_manager.windows[0].screen.areas:
            if a.type == "NODE_EDITOR" and a.spaces.active.tree_type == "AtlasPadTree":
                view_for(a).fit(next(r for r in a.regions if r.type == "WINDOW"), drawing().box())


def drawing() -> Drawing:
    key = S.pad.root, S.pad.mtime, tuple(t for t in S.selected if t.startswith(("sketch:", "option:", "slider:"))), tuple(_trial)
    if S.drawings.get("sketch", (None,))[0] != key:
        S.drawings["sketch"] = key, pages.draw(S.pad.data, key[2], sliders_at={_trial[1]: _trial[2]}, on=_trial[0] or "")
    return S.drawings["sketch"][1]


def exists(kind: str, key: str) -> bool:
    if S.pad is None:
        return False
    if kind == "slider":
        page, _, name = key.partition(".")
        return page in S.pad.data["options"] and name in pad.sliders(S.pad.data, page)
    return key in S.pad.data["shapes" if kind == "sketch" else "options"]


def label(tag: str) -> str | None:
    kind, _, key = tag.partition(":")
    if kind not in ("sketch", "option", "slider") or not exists(kind, key):
        return None
    if kind == "slider":
        return f"slider {key.partition('.')[2]}"
    return pad.label(S.pad.data, key) if kind == "sketch" else _titled(key)


def _titled(option: str) -> str:
    title = S.pad.data["options"][option]["title"]
    return f"option {option}" if title == f"Option {option}" else f"option {option}, {title}"


def names() -> dict[str, str]:
    """Every selected thing on the board, in words for the assistant."""
    out = {}
    for t in S.selected:
        if words := label(t):
            key = t.partition(":")[2]
            out[t] = {"sketch": lambda: f"{words} (shape {key} on page {S.pad.data['shapes'][key]['option']})", "option": lambda: f"the sketch page of {words}", "slider": lambda: f"the {words} on page {key[0]}"}[t.partition(":")[0]]()
    return out


def on_screen() -> str:
    if S.pad is None or not on_tab():
        return ""
    d = S.pad.data
    have = "; ".join(f"{k} {o['title']}, {n} shapes" if (n := sum(s["option"] == k for s in d["shapes"].values())) else f"{k} {o['title']}, empty" for k, o in d["options"].items())
    return f"This is the drawing board: draw with atlas_sketch. The design can't change until they press Build this. Pages: {have}."


# ---- drawing with the mouse

class OnPad:
    @classmethod
    def poll(cls, context):
        return view_of(context) == "sketch" and S.pad is not None

    def leave(self, context):
        from .edit2d import show_over
        show_over(context, None)


def _snapped(p, event):
    return p if event.alt else (round(p[0] / SNAP) * SNAP, round(p[1] / SNAP) * SNAP)


class ATLAS_OT_pad(OnPad, bpy.types.Operator):
    """Draw or select on the drawing board"""
    bl_idname, bl_label, bl_options = "atlas.pad", "Draw", {"INTERNAL", "BLOCKING"}
    extend: BoolProperty(options={"SKIP_SAVE"})

    def invoke(self, context, event):
        from .edit2d import _find, view_for
        if not view_for(context.area).k:
            return {"CANCELLED"}
        self.px = event.mouse_region_x, event.mouse_region_y
        if (b := view_for(context.area).back) and b[0] <= self.px[0] <= b[2] and b[1] <= self.px[1] <= b[3]:
            return bpy.ops.atlas.view_all()
        self.tool = S.opts.pad_tool
        _, self.d, self.start, self.tag = _find(context, event)
        self.page = pages.page_at(S.pad.data, *self.start)
        self.moving, self.group = False, False
        if self.tag and self.tag.startswith("slider:"):
            self.tool = "slider"
            S.choose([self.tag])
            self._slide(self.start)
        elif self.tool == "select":
            self.group = self.tag in S.selected and not self.extend
            self.before = S.selected if self.extend else []
            if not self.group:
                S.select(self.tag, self.extend)
            if self.tag and self.tag.startswith("option:"):
                return {"FINISHED"}
        elif self.page is None:
            S.say("Draw on a page. Press Option for another one.", True)
            return {"CANCELLED"}
        elif self.tool == "text":
            x, y = self._local(self.start)
            bpy.ops.atlas.pad_write("INVOKE_DEFAULT", at=f"{self.page} {x:.1f} {y:.1f}")
            return {"FINISHED"}
        elif self.tool != "pen":
            self.start = _snapped(self.start, event)
        self.pts = [self.start]
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _slide(self, p):
        page, _, name = self.tag[7:].partition(".")
        s, (a, b, _) = pad.sliders(S.pad.data, page)[name], pages.track(S.pad.data, page, name)
        if self.start[0] < a - 3 or self.start[0] > b + 3:
            return
        by = pad.step(s)
        v = s["least"] + (s["most"] - s["least"]) * min(max((p[0] - a) / (b - a), 0), 1)
        _trial[:] = page, name, min(max(round(v / by) * by, s["least"]), s["most"])
        redraw()

    def leave(self, context):
        super().leave(context)
        _trial[:] = None, None, None

    def _local(self, p):
        x, y = pages.places(S.pad.data)[self.page]
        return min(max(p[0] - x, 0), pad.WIDE), min(max(p[1] - y, 0), pad.TALL)

    def _held(self, p):
        """The point, kept on the page the drawing began on."""
        x, y = pages.places(S.pad.data)[self.page]
        a, b = self._local(p)
        return a + x, b + y

    @while_shown
    def modal(self, context, event):
        from .edit2d import show_over, view_for
        p = view_for(context.area).to_unit(context.region, event.mouse_region_x, event.mouse_region_y)
        if event.type in ("ESC", "RIGHTMOUSE"):
            self.leave(context)
            redraw()
            return {"CANCELLED"}
        if self.tool == "slider":
            return self._sliding(context, p, event)
        if event.type == "MOUSEMOVE":
            self.moving = self.moving or math.dist(self.px, (event.mouse_region_x, event.mouse_region_y)) > 4
            if self.moving:
                show_over(context, self._preview(context, p, event), HINTS[self.tool])
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            show_over(context, None)
            if self.tool == "select":
                self._drop(p, event)
            elif self.moving:
                self._made(p, event)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}

    def _sliding(self, context, p, event):
        if event.type == "MOUSEMOVE":
            self._slide(p)
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            page, name, value = _trial
            self.leave(context)
            if page and value != pad.values(S.pad.data, page).get(name):
                do({"do": "set_slider", "option": page, "name": name, "value": value})
            redraw()
            return {"FINISHED"}
        return {"RUNNING_MODAL"}

    def _to(self, p, event):
        q = _snapped(p, event)
        if event.shift and self.tool in ("line", "arrow"):
            dx, dy = q[0] - self.start[0], q[1] - self.start[1]
            turn, far = round(math.atan2(dy, dx) / (math.pi / 4)) * math.pi / 4, math.hypot(dx, dy)
            q = self.start[0] + far * math.cos(turn), self.start[1] + far * math.sin(turn)
        elif event.shift and self.tool == "box":
            side = max(abs(q[0] - self.start[0]), abs(q[1] - self.start[1]))
            q = self.start[0] + math.copysign(side, q[0] - self.start[0]), self.start[1] + math.copysign(side, q[1] - self.start[1])
        return self._held(q)

    def _round(self, p, event):
        """How far a circle reaches, without leaving the page."""
        x, y = self._local(self.start)
        return min(math.dist(self.start, _snapped(p, event)), x, y, pad.WIDE - x, pad.TALL - y)

    def _preview(self, context, p, event) -> Drawing:
        from .edit2d import BLUE, view_for
        o, color, k = Drawing(), pages.COLORS[S.opts.pad_color], view_for(context.area).k
        if self.tool == "pen":
            q = self._held(p)
            if math.dist(q, self.pts[-1]) > 1.5 / k:
                self.pts.append(q)
            o.line(self.pts, color, pages.LINE)
        elif self.tool in ("line", "arrow"):
            q = self._to(p, event)
            o.line([self.start, q], color, pages.LINE)
            if self.tool == "arrow" and q != self.start:
                o.poly(pages.arrow_head(q, self.start), color)
        elif self.tool == "box":
            q = self._to(p, event)
            o.rect(min(q[0], self.start[0]), min(q[1], self.start[1]), abs(q[0] - self.start[0]), abs(q[1] - self.start[1]), fade(color, .13), color, pages.LINE)
        elif self.tool == "circle":
            o.circle(*self.start, max(self._round(p, event), .1), fade(color, .13), color, pages.LINE)
        elif self.tag is None:
            x0, y0, x1, y1 = self._area(p)
            o.rect(x0, y0, x1 - x0, y1 - y0, fade(BLUE, .12), BLUE, 1.2 / k)
        else:
            dx, dy = p[0] - self.start[0], p[1] - self.start[1]
            for h in self.d.hits:
                if h.tag in S.selected and h.tag.startswith("sketch:"):
                    pts = [(x + dx, y + dy) for x, y in h.pts]
                    if h.kind == "line":
                        o.line(pts, fade(BLUE, .6), pages.LINE)
                    else:
                        o.rect(*pts[0], pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], fade(BLUE, .14), BLUE, .4)
        return o

    def _area(self, p):
        (a, b), (c, d) = zip(self.start, p)
        return min(a, b), min(c, d), max(a, b), max(c, d)

    def _made(self, p, event):
        data, tie = S.pad.data, {}
        s = {"kind": self.tool, "color": S.opts.pad_color}
        if self.tool == "pen":
            pts = pad.simpler([self._local(q) for q in [*self.pts, self._held(p)]])
            s["pts"] = pts if len(pts) <= pad.MOST_POINTS else pts[::len(pts) // pad.MOST_POINTS + 1] + [pts[-1]]
        elif self.tool == "circle":
            s.update(pts=[self._local(self.start)], r=self._round(p, event))
            if s["r"] < 1:
                return
        else:
            q = self._to(p, event)
            s["pts"] = [self._local(self.start), self._local(q)]
            if self.tool == "arrow":
                ends = [self._under(self.start), self._under(p)]
                tie = {k: t for k, t in zip(("from", "to"), ends) if t and data["shapes"][t]["option"] == self.page} if ends[0] != ends[1] else {}
            if s["pts"][0] == s["pts"][1]:
                return
        made = do({"do": "draw", "option": self.page, "shapes": [{**s, **tie}]})
        if made and self.tool in ("box", "circle"):
            S.choose([f"sketch:{made[0][0]}"])

    def _under(self, p) -> str | None:
        """The shape an arrow's end is on."""
        for h in reversed(self.d.hits):
            if h.kind == "box" and h.tag.startswith("sketch:") and h.pts[0][0] <= p[0] <= h.pts[1][0] and h.pts[0][1] <= p[1] <= h.pts[1][1]:
                return h.tag[7:]
        return None

    def _drop(self, p, event):
        if not self.moving:
            if self.group:
                S.select(self.tag)
            return
        if self.tag is None:
            S.choose([*self.before, *self.d.within(*self._area(p), ("sketch",))])
            return
        shapes, at = S.pad.data["shapes"], pages.places(S.pad.data)
        ids = [t[7:] for t in S.selected if t.startswith("sketch:")]
        home = shapes[self.tag[7:]]["option"]
        to = pages.page_at(S.pad.data, *p) or home
        dx, dy = _snapped((p[0] - self.start[0] + at[home][0] - at[to][0], p[1] - self.start[1] + at[home][1] - at[to][1]), event)
        ids = [i for i in ids if shapes[i]["option"] == home]
        now = pad.shown(S.pad.data)["shapes"]
        boxes = [pad.bounds(now[i]) for i in ids]
        dx = min(max(dx, -min(b[0] for b in boxes)), pad.WIDE - max(b[2] for b in boxes))
        dy = min(max(dy, -min(b[1] for b in boxes)), pad.TALL - max(b[3] for b in boxes))
        do({"do": "move_shapes", "ids": ids, "by": [dx, dy], **({"option": to} if to != home else {})})


class ATLAS_OT_pad_write(OnPad, bpy.types.Operator):
    """Write in the selected shape, or name the selected page"""
    bl_idname, bl_label, bl_options = "atlas.pad_write", "Write", {"INTERNAL"}
    at: StringProperty(options={"SKIP_SAVE", "HIDDEN"})
    text: StringProperty(name="Text", options={"SKIP_SAVE"})
    high: FloatProperty(name="Letter size", default=4, min=1.5, max=20, options={"SKIP_SAVE"})
    title: StringProperty(name="Name", options={"SKIP_SAVE"})
    note: StringProperty(name="Note", description="A line or two under the page", options={"SKIP_SAVE"})
    mm: FloatProperty(name="Page width in mm", description="How wide the page is in real life. 0 if the sketch isn't to scale", min=0, max=100000, precision=1, options={"SKIP_SAVE"})

    def invoke(self, context, event):
        self.kind, self.key = ("sketch", "") if self.at else S.active or ("", "")
        if self.kind == "option":
            o = S.pad.data["options"][self.key]
            self.title, self.note, self.mm = o["title"], o["note"], (o["mm"] or 0) * pad.WIDE
        elif self.kind == "sketch":
            s = S.pad.data["shapes"].get(self.key, {})
            if s.get("kind") == "pen":
                return {"CANCELLED"}
            self.text, self.high = s.get("text", ""), s.get("high", 4)
        elif self.kind == "slider":
            return bpy.ops.atlas.pad_slider("INVOKE_DEFAULT", tag=self.key)
        else:
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=380, confirm_text="Done")

    def draw(self, context):
        la = self.layout
        if self.kind == "option":
            for p in ("title", "note", "mm"):
                la.prop(self, p)
            return
        r = la.row()
        r.activate_init = True
        r.prop(self, "text")
        la.prop(self, "high")

    def execute(self, context):
        if self.kind == "option":
            do({"do": "edit_option", "option": self.key, "title": self.title, "note": self.note, "mm": self.mm / pad.WIDE})
        elif self.key:
            do({"do": "edit_shape", "id": self.key, "text": self.text, "high": self.high})
        elif self.text.strip():
            page, x, y = self.at.split()
            made = do({"do": "draw", "option": page, "shapes": [{"kind": "text", "pts": [[float(x), float(y)]], "text": self.text, "high": self.high, "color": S.opts.pad_color}]})
            if made:
                S.opts.pad_tool = "select"
                S.choose([f"sketch:{made[0][0]}"])
        return {"FINISHED"}


def _start(self, context):
    if self.tag:
        return
    word, self.least, self.most, self.unit = START[self.does]
    if self.name.rstrip("0123456789") in ("", *(v[0] for v in START.values())):
        have = pad.sliders(S.pad.data, self.page)
        self.name = next(n for n in (word, *(f"{word}{i}" for i in range(2, 99))) if n not in have)


class ATLAS_OT_pad_slider(OnPad, bpy.types.Operator):
    """Add a slider that turns, moves or grows the selected shapes when you drag it"""
    bl_idname, bl_label, bl_options = "atlas.pad_slider", "Slider", {"INTERNAL"}
    tag: StringProperty(options={"SKIP_SAVE", "HIDDEN"})
    page: StringProperty(options={"SKIP_SAVE", "HIDDEN"})
    name: StringProperty(name="Name", options={"SKIP_SAVE"})
    does: EnumProperty(name="It makes them", items=DOES, update=_start, options={"SKIP_SAVE"})
    about: EnumProperty(name="Around their", description="The part that stays in place", items=ABOUT, options={"SKIP_SAVE"})
    least: FloatProperty(name="From", default=0, precision=2, options={"SKIP_SAVE"})
    most: FloatProperty(name="To", default=90, precision=2, options={"SKIP_SAVE"})
    unit: StringProperty(name="Unit", description="Shown after the number", default="°", maxlen=6, options={"SKIP_SAVE"})

    def invoke(self, context, event):
        self.ids, self.old = [t[7:] for t in S.selected if t.startswith("sketch:")], ""
        shapes = S.pad.data["shapes"]
        if self.tag:
            self.page, _, self.old = self.tag.partition(".")
            s = pad.sliders(S.pad.data, self.page)[self.old]
            self.name, self.least, self.most, self.unit = self.old, s["least"], s["most"], s["unit"]
        else:
            home = {shapes[i]["option"] for i in self.ids} or {t[7:] for t in S.selected if t.startswith("option:")} or set(S.pad.data["options"])
            if len(home) != 1:
                S.say("Select the shapes it should move, on one page.", True)
                return {"CANCELLED"}
            self.page = home.pop()
            self.does = "turn" if self.ids else "none"
        return context.window_manager.invoke_props_dialog(self, width=380, title="Change the slider" if self.old else "Add a slider", confirm_text="Done" if self.old else "Add")

    def draw(self, context):
        la = self.layout
        if not self.old:
            la.prop(self, "name")
        if self.ids and not self.old:
            la.prop(self, "does")
            if self.does in ("turn", "size"):
                la.prop(self, "about")
        r = la.row(align=True)
        r.prop(self, "least")
        r.prop(self, "most")
        la.prop(self, "unit")
        if not self.ids and not self.old:
            la.label(text="Nothing is selected, so it won't move anything yet.", icon="INFO")

    def execute(self, context):
        name = self.old or "_".join(self.name.lower().split())
        if not self.old and name in pad.sliders(S.pad.data, self.page):
            S.say(f"This page already has a slider called {name}.", True)
            return {"CANCELLED"}
        cmd = {"do": "add_slider", "option": self.page, "name": name, "least": round(self.least, 4), "most": round(self.most, 4), "unit": self.unit}
        drives = not self.old and self.ids and self.does != "none"
        if drives and self.does == "size":
            cmd["value"] = min(max(100, cmd["least"]), cmd["most"])
        if do(cmd, *([{"do": "drive", "option": self.page, "name": name, "ids": self.ids, "does": self.does, "about": self.about}] if drives else [])):
            S.choose([f"slider:{self.page}.{name}"])
        return {"FINISHED"}


class ATLAS_OT_pad_tool(OnPad, bpy.types.Operator):
    """Choose a drawing tool"""
    bl_idname, bl_label, bl_options = "atlas.pad_tool", "Drawing tool", {"INTERNAL"}
    tool: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        S.opts.pad_tool = self.tool
        return {"FINISHED"}


class ATLAS_OT_pad_option(OnPad, bpy.types.Operator):
    """Add a page for another idea, to compare side by side"""
    bl_idname, bl_label = "atlas.pad_option", "Option"

    def execute(self, context):
        if made := do({"do": "add_option"}):
            S.choose([f"option:{made[0]}"])
        return {"FINISHED"}


class ATLAS_OT_pad_delete(OnPad, bpy.types.Operator):
    """Delete the selected shapes or slider, or the selected page with everything on it"""
    bl_idname, bl_label = "atlas.pad_delete", "Delete"

    def execute(self, context):
        gone = [t[7:] for t in S.selected if t.startswith("option:")]
        ids = [t[7:] for t in S.selected if t.startswith("sketch:") and S.pad.data["shapes"][t[7:]]["option"] not in gone]
        if cmds := [*({"do": "delete_option", "option": k} for k in gone), *([{"do": "delete_shapes", "ids": ids}] if ids else []),
                       *({"do": "delete_slider", "option": t[7:].partition(".")[0], "name": t[7:].partition(".")[2]} for t in S.selected if t.startswith("slider:"))]:
            do(*cmds)
        return {"FINISHED"}


def _drawn(self, context):
    _choices[:] = [(k, f"{k}   {S.pad.data['options'][k]['title']}", "") for k in S.pad.drawn()] or [("", "Nothing drawn yet", "")]
    return _choices


class ATLAS_OT_pad_build(bpy.types.Operator):
    """Settle on a sketch and have the assistant make it in the design"""
    bl_idname, bl_label = "atlas.pad_build", "Build this"
    option: EnumProperty(name="Sketch", items=_drawn)
    why: StringProperty(name="Why this one", description="Kept with the sketch, so you know later why you chose it", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.pad is not None and bool(S.pad.drawn())

    def invoke(self, context, event):
        from .chat import C
        if S.refused():
            return {"CANCELLED"}
        if C.busy:
            S.say("The assistant is still working. Wait for it, or press Stop.", True)
            return {"CANCELLED"}
        kind, key = S.active or ("", "")
        page = key if kind == "option" else key[0] if kind == "slider" else S.pad.data["shapes"][key]["option"] if kind == "sketch" else ""
        drawn = S.pad.drawn()
        self.option = page if page in drawn else drawn[-1]
        return context.window_manager.invoke_props_dialog(self, width=380, title="Build this sketch", confirm_text="Build this")

    def draw(self, context):
        la = self.layout
        la.prop(self, "option")
        r = la.row()
        r.activate_init = True
        r.prop(self, "why")
        col = la.column(align=True)
        col.label(text="The assistant starts making it in your design now.", icon="INFO")
        col.label(text="Your sketches all stay here.", icon="BLANK1")

    def execute(self, context):
        from ..draw.display import render_png
        from .chat import C
        if C.busy or do({"do": "choose", "option": self.option, "why": self.why}) is None:
            return {"CANCELLED"}
        shot = S.design.root / ".atlas" / "chosen-sketch.png"
        render_png(pages.draw(S.pad.data, only=self.option), shot, width=1400)
        text, why = f"Build this: {_titled(self.option)}, from the Sketch tab.", " ".join(self.why.split())
        context.window.workspace = bpy.data.workspaces["Model"]

        def ask():
            C.attach_picture(shot)
            C.send(text + (f" Why I chose it: {why}" if why else ""))
            redraw()
        bpy.app.timers.register(ask, first_interval=.2)     # once the Model tab is up, so the assistant is told it's there and may change the design
        return {"FINISHED"}


def recolour(self, context):
    """A colour picked while shapes are selected goes to them."""
    ids = [t[7:] for t in S.selected if t.startswith("sketch:")]
    if ids and on_tab():
        do(*({"do": "edit_shape", "id": i, "color": self.pad_color} for i in ids))


def header(la, context):
    o = S.opts
    la.template_header()
    la.operator("atlas.view_all", text="", icon="FULLSCREEN_ENTER")
    roomy = context.region.width > 820 * context.preferences.system.ui_scale
    r = la.row(align=True)
    for name, title, _, icon, _ in TOOLS:
        r.prop_enum(o, "pad_tool", name, text=title if roomy else "", icon=icon)
    r = la.row()
    r.ui_units_x = 4.5
    r.prop(o, "pad_color", text="")
    la.operator("atlas.pad_slider", icon="OPTIONS")
    la.operator("atlas.pad_option", icon="ADD")
    la.separator_spacer()
    la.operator("atlas.pad_build", icon="PLAY")


class AtlasPadTree(bpy.types.NodeTree):
    bl_idname, bl_label, bl_icon = "AtlasPadTree", "Sketch", "GREASEPENCIL"

    @classmethod
    def poll(cls, context):
        return True


CLASSES = (ATLAS_OT_pad, ATLAS_OT_pad_write, ATLAS_OT_pad_slider, ATLAS_OT_pad_tool, ATLAS_OT_pad_option, ATLAS_OT_pad_delete, ATLAS_OT_pad_build, AtlasPadTree)
_keys: list = []


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is None:
        return
    maps = [kc.keymaps.new(name=name, space_type="NODE_EDITOR") for name in ("Node Editor", "Node Generic")]

    def key(op, type, value="PRESS", kms=maps[:1], **props):
        for km in kms:
            it = km.keymap_items.new(op, type, value, head=True, shift=props.get("extend", False))
            for k, v in props.items():
                setattr(it.properties, k, v)
            _keys.append((km, it))

    key("atlas.pad", "LEFTMOUSE")
    key("atlas.pad", "LEFTMOUSE", extend=True)
    key("atlas.pad_write", "LEFTMOUSE", "DOUBLE_CLICK")
    key("atlas.pad_write", "E")
    key("atlas.pad_delete", "X")
    key("atlas.pad_delete", "DEL")
    for letter, tool in KEYS.items():
        key("atlas.pad_tool", letter, kms=maps, tool=tool)


def unregister():
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
