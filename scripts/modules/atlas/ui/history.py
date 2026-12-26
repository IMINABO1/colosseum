"""The list of every version of the design: look at one, name it, or go back to it."""
from __future__ import annotations

import threading
import time
import traceback
from itertools import groupby

import blf
import bpy
from bpy.props import IntProperty, StringProperty

from ..doc import CommandError, Design
from .state import S, redraw

TAB, STEP = "History", 40
_list = {"key": None, "log": [], "now": 0, "wrong": "", "more": STEP, "picked": None, "named": False}
_import: list[threading.Thread] = []


def _read():
    """The versions, read again only after the design's file changed."""
    key = S.now.root, S.now.mtime
    if _list["key"] == key:
        return
    if _list["key"] is None or _list["key"][0] != key[0]:
        _list.update(more=STEP, named=False)
    _list.update(key=key, wrong="", picked=None if S.looking is None else _list["picked"])
    try:
        _list["log"], _list["now"] = S.now.log()
    except (OSError, ValueError) as e:
        traceback.print_exc()
        _list.update(log=[], now=0, wrong=str(e))


def _ready() -> bool:
    """A design from before there were versions brings its undo steps along. That takes a second, so it isn't done while drawing."""
    try:
        if S.now.versions.tip() or not S.now.path.exists():
            return True
    except OSError:
        return True
    if not (_import and _import[-1].is_alive()):
        root = S.now.root

        def work():
            try:
                Design(root).log()
            except (OSError, ValueError):
                traceback.print_exc()

        _import[:] = [threading.Thread(target=work, daemon=True)]
        _import[0].start()
        bpy.app.timers.register(_wait, first_interval=.2)
    return False


def _wait():
    if _import[0].is_alive():
        return .2
    redraw()


def clock(at: float) -> str:
    return time.strftime("%I:%M %p", time.localtime(at)).lstrip("0")


def day(at: float) -> str:
    d, now = time.localtime(at), time.localtime()
    ago = (time.mktime((*now[:3], 12, 0, 0, 0, 0, -1)) - time.mktime((*d[:3], 12, 0, 0, 0, 0, -1))) / 86400
    return "Today" if round(ago) == 0 else "Yesterday" if round(ago) == 1 else f"{d.tm_mday} " + time.strftime("%B" if d.tm_year == now.tm_year else "%B %Y", d)


def title(v) -> str:
    text = v.title if " " in v.title else v.title.replace("_", " ")
    return text[:1].upper() + text[1:]


def topbar(layout, brief):
    """brief: the strip is open, and has the buttons."""
    v = S.looking
    layout.operator("atlas.history", text="History" if brief or not v else "", icon="RECOVER_LAST", depress=brief)
    if v and not brief:
        r = layout.row(align=True)
        r.alert = True
        r.label(text=f"Version {v.number}")
        r.operator("atlas.version_restore").number = v.number
        layout.operator("atlas.version_latest")


def _cut(text: str, room: float, context, size=0.0) -> str:
    """Blender cuts long text in the middle, which makes these hard to read."""
    p = context.preferences
    blf.size(0, size or p.ui_styles[0].widget.points * p.system.ui_scale)
    if blf.dimensions(0, text)[0] <= room:
        return text
    while text and blf.dimensions(0, text + "…")[0] > room:
        text = text[:-1]
    return text.rstrip() + "…"


def draw(layout, context, paragraphs):
    if not _ready():
        layout.label(text="Getting the earlier versions ready…", icon="SORTTIME")
        return
    _read()
    if _list["wrong"]:
        paragraphs(layout, context, f"The versions can't be read: {_list['wrong']}", "ERROR")
        return
    log, now = _list["log"], _list["now"]
    if not log:
        paragraphs(layout, context, "Every change you or the assistant makes will be listed here.", "INFO")
        return
    names = sum(bool(v.name) for v in log)
    top = layout.row()
    top.label(text=f"{len(log)} version{'s' * (len(log) != 1)}")
    if names or _list["named"]:
        top.operator("atlas.version_named", text=f"{names} named", icon="SOLO_ON", depress=_list["named"])
    picked = S.looking.number if S.looking else _list["picked"] or now
    rows = [v for v in reversed(log) if v.name or not _list["named"]]
    k = 20 * context.preferences.system.ui_scale
    wide = max(context.region.width - 2.6 * k, 6 * k)
    share = 1 - 3.1 * k / wide
    for name, group in groupby(rows[:_list["more"]], lambda v: day(v.time)):
        layout.label(text=name)
        col = layout.column(align=True)
        for v in group:
            r = col.split(factor=share, align=True)
            b = r.row(align=True)
            b.alignment = "LEFT"
            text = _cut(title(v), wide * share - 1.5 * k, context)
            b.operator("atlas.version_look", text=text, translate=False, emboss=v.number == picked, depress=v.number == picked,
                       icon="SOLO_ON" if v.name else "USER" if v.author == "you" else "CONSOLE").number = v.number
            t = r.row(align=True)
            t.alignment = "RIGHT"
            t.label(text="now" if v.number == now else clock(v.time))
            if v.number == picked:
                _details(col.box(), context, v, v.number == now, text != title(v), paragraphs)
    if len(rows) > _list["more"]:
        layout.operator("atlas.version_more", text=f"Show {min(STEP, len(rows) - _list['more'])} older", icon="TRIA_DOWN")


def _details(box, context, v, now, cut, paragraphs):
    if v.name and cut:
        paragraphs(box, context, v.name, drop=3)
    if v.name or cut:
        paragraphs(box, context, v.note[:1].upper() + v.note[1:], drop=3)
    box.label(text=f"Version {v.number}, by {'you' if v.author == 'you' else 'the assistant'}, {clock(v.time)}")
    r = box.row(align=True)
    if not now:
        r.operator("atlas.version_restore", icon="LOOP_BACK").number = v.number
    r.operator("atlas.version_name", text="Rename" if v.name else "Name it", icon="SOLO_OFF").number = v.number


class HasDesign:
    @classmethod
    def poll(cls, context):
        return S.design is not None


class ATLAS_OT_version_look(HasDesign, bpy.types.Operator):
    """Look at this version"""
    bl_idname, bl_label, bl_options = "atlas.version_look", "Look", {"INTERNAL"}
    number: IntProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        v = next((v for v in _list["log"] if v.number == props.number), None)
        return f"{title(v)}\nClick to look at it. Your design stays as it is" if v else "Look at this version"

    def execute(self, context):
        _list["picked"] = self.number
        if self.number == _list["now"]:
            S.latest()
            redraw()
        else:
            try:
                S.look(self.number)
            except (CommandError, OSError) as e:
                S.say(str(e), True)
        return {"FINISHED"}


class ATLAS_OT_version_latest(HasDesign, bpy.types.Operator):
    """Stop looking at this version and show your design as it is now"""
    bl_idname, bl_label, bl_options = "atlas.version_latest", "Back to now", {"INTERNAL"}

    def execute(self, context):
        _list["picked"] = None
        S.latest()
        return {"FINISHED"}


class ATLAS_OT_version_restore(HasDesign, bpy.types.Operator):
    """Make your design this version again and carry on from here. Every other version stays, on its own branch"""
    bl_idname, bl_label, bl_options = "atlas.version_restore", "Use this version", {"INTERNAL"}
    number: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        _list["picked"] = None
        S.restore(self.number)
        return {"FINISHED"}


class ATLAS_OT_version_name(HasDesign, bpy.types.Operator):
    """Give this version a name, so it is easy to find again"""
    bl_idname, bl_label, bl_options = "atlas.version_name", "Name this version", {"INTERNAL"}
    number: IntProperty(options={"HIDDEN", "SKIP_SAVE"})
    name: StringProperty(name="Name", description="Leave it empty to take the name away")

    def invoke(self, context, event):
        self.name = S.now.version(self.number).name
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        self.layout.activate_init = True        # ready to type in
        self.layout.prop(self, "name")

    def execute(self, context):
        try:
            S.now.rename(self.number, self.name)
        except (CommandError, OSError) as e:
            S.say(str(e), True)
        _list["key"] = _list["key"] and (_list["key"][0], None)
        redraw()
        return {"FINISHED"}


class ATLAS_OT_version_named(HasDesign, bpy.types.Operator):
    """Show only the versions with a name"""
    bl_idname, bl_label, bl_options = "atlas.version_named", "Named only", {"INTERNAL"}

    def execute(self, context):
        _list["named"] = not _list["named"]
        redraw()
        return {"FINISHED"}


class ATLAS_OT_version_more(HasDesign, bpy.types.Operator):
    """Show older versions"""
    bl_idname, bl_label, bl_options = "atlas.version_more", "Show older", {"INTERNAL"}

    def execute(self, context):
        _list["more"] += STEP
        redraw()
        return {"FINISHED"}


CLASSES = [ATLAS_OT_version_look, ATLAS_OT_version_latest, ATLAS_OT_version_restore, ATLAS_OT_version_name, ATLAS_OT_version_named, ATLAS_OT_version_more]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
