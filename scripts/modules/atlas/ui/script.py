"""The design, or one part of it, as text in a window of its own. Saving checks it and makes it one change that can be undone."""
from __future__ import annotations

import json
import textwrap

import bpy
from bpy.props import BoolProperty, StringProperty

from .. import script
from ..doc import CommandError
from ..mech.part import FEATURES
from . import typed
from .state import S

_keys: list = []
_draw: list = []
KEY = "atlas_script"        # on the text: the part it is about, or "" for the whole design
TYPED = ("atlas_code", "atlas_form", "atlas_test")     # other texts of Atlas that are typed in
_now: dict = {"root": None, "base": {}, "seen": {}, "wrong": {}, "draft": {}}      # base: the text as the design had it


def _texts():
    return [t for t in bpy.data.texts if t.get(KEY) is not None]


def _of(context):
    return typed.of(context, KEY)


def _drafts():
    return S.design.root / ".atlas" / "script.json"


def _base(part: str) -> str:
    return script.written(S.data, part or None)


def _dirty(t) -> bool:
    return t.as_string().rstrip() != _now["base"].get(t[KEY], "").rstrip()


def _load(part: str):
    t = next((t for t in _texts() if t[KEY] == part), None)
    if t is None:
        words = _base(part)
        t = bpy.data.texts.new(f"Script of {part}" if part else "Script")
        t[KEY] = part
        t.use_fake_user = True
        kept = _read_drafts().get(part)
        _now["base"][part] = kept["base"] if kept else words
        _now["seen"][part] = None if kept else S.version
        typed.write(t, kept["text"] if kept else words)
        typed.remember(t)
        if kept:
            S.say("This is what you typed last time and hadn't saved. Go back shows the design as it is.")
    return t


def _read_drafts() -> dict:
    try:
        return json.loads(_drafts().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _keep_drafts(mine):
    """What is typed and not saved yet is kept beside the design, so closing Atlas doesn't lose it."""
    now = {**_read_drafts(), **{t[KEY]: None for t in mine}}
    now |= {t[KEY]: {"base": _now["base"][t[KEY]], "text": t.as_string()} for t in mine if _dirty(t)}
    now = {k: v for k, v in now.items() if v}
    if now:
        _drafts().parent.mkdir(parents=True, exist_ok=True)
        _drafts().write_text(json.dumps(now), encoding="utf-8")
    else:
        _drafts().unlink(missing_ok=True)


def _fresh(t):
    part = t[KEY]
    words, line = _base(part), t.current_line_index
    _now["base"][part], _now["seen"][part] = words, S.version
    _now["wrong"].pop(part, None)
    if t.as_string().rstrip() != words.rstrip():
        typed.write(t, words, line)


def tick():
    if S.design is None:
        return
    mine = _texts()
    if _now["root"] != S.design.root:
        for t in mine:
            typed.forget(t)
            bpy.data.texts.remove(t)
        _now.update(root=S.design.root, base={}, seen={}, wrong={}, draft={})
        return
    for t in mine:
        part = t[KEY]
        words = t.as_string()
        if _now["draft"].get(part) != words:
            _now["draft"][part] = words
            _now["wrong"].pop(part, None)
            typed.remember(t)
            _keep_drafts(mine)
        if _now["seen"].get(part) != S.version and not _dirty(t):
            if part and part not in S.data["parts"]:
                whole = _load("")
                for w in bpy.context.window_manager.windows:
                    for a in w.screen.areas:
                        if a.type == "TEXT_EDITOR" and a.spaces.active.text == t:
                            a.spaces.active.text = whole
                typed.forget(t)
                bpy.data.texts.remove(t)
                return
            _fresh(t)


def save(t) -> bool:
    part = t[KEY]
    if S.refused():
        return False
    try:
        done = script.save(S.design, t.as_string(), _now["base"][part])
    except CommandError as e:
        said, line = str(e), getattr(e, "line", 0)
        _now["wrong"][part] = said, line
        if line:
            t.cursor_set(min(line, len(t.lines)) - 1)
        return False
    if done:
        S.changed()
        S.say(f"Changed, but History couldn't keep this version: {S.design.unkept}" if S.design.unkept else "Saved. Ctrl Z in the model takes it back.", bool(S.design.unkept))
    _fresh(t)
    _now["draft"][part] = t.as_string()
    typed.remember(t)
    _keep_drafts(_texts())
    return True


class ATLAS_OT_script(bpy.types.Operator):
    """Read and change the design as text. Saving checks it first, and can be undone"""
    bl_idname, bl_label, bl_options = "atlas.script", "Script", {"INTERNAL"}
    part: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def execute(self, context):
        try:
            typed.show(context, _load(self.part), KEY)
        except CommandError as e:
            S.say(str(e), True)
            return {"CANCELLED"}
        return {"FINISHED"}


class OnScript:
    @classmethod
    def poll(cls, context):
        return S.design is not None and _of(context) is not None


def _why(self, context):
    said, line = _now["wrong"].get(_of(context)[KEY], ("", 0)) if _of(context) else ("", 0)
    for i, row in enumerate(textwrap.wrap(said, 70)):
        self.layout.label(text=row, icon="CANCEL" if i == 0 else "BLANK1")
    if line:
        self.layout.label(text=f"The cursor is on line {line}. Nothing was saved.")


class ATLAS_OT_script_save(OnScript, bpy.types.Operator):
    """Check what you changed and put it in the design"""
    bl_idname, bl_label = "atlas.script_save", "Save script"

    def execute(self, context):
        t = _of(context)
        if not save(t) and t[KEY] in _now["wrong"]:
            if line := _now["wrong"][t[KEY]][1]:
                bpy.ops.text.jump(line=line)
            context.window_manager.popup_menu(_why, title="Not saved")
            return {"CANCELLED"}
        return {"FINISHED"}


class ATLAS_OT_script_why(OnScript, bpy.types.Operator):
    """Read the whole message"""
    bl_idname, bl_label, bl_options = "atlas.script_why", "Why it can't be saved", {"INTERNAL"}

    def execute(self, context):
        if line := _now["wrong"].get(_of(context)[KEY], ("", 0))[1]:
            bpy.ops.text.jump(line=line)
        context.window_manager.popup_menu(_why, title="Not saved")
        return {"FINISHED"}


class ATLAS_OT_script_back(OnScript, bpy.types.Operator):
    """Show the design as it is, without what you typed since you last saved"""
    bl_idname, bl_label, bl_options = "atlas.script_back", "Go back to saved", {"INTERNAL"}

    def execute(self, context):
        t = _of(context)
        typed.remember(t)
        _fresh(t)
        S.say("This is the design as it is. Ctrl Z here brings back what you typed.")
        return {"FINISHED"}


class ATLAS_OT_script_insert(OnScript, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.script_insert", "Insert", {"INTERNAL"}
    what: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return FEATURES[props.what] if props.what in FEATURES else "Put one in to change into your own"

    def execute(self, context):
        t = _of(context)
        try:
            words, line = script.insert(t.as_string(), t.current_line_index + 1, self.what)
        except CommandError as e:
            _now["wrong"][t[KEY]] = str(e), getattr(e, "line", 0)
            context.window_manager.popup_menu(_why, title="Nothing was put in")
            return {"CANCELLED"}
        typed.remember(t)
        typed.write(t, words, line - 1)
        bpy.ops.text.jump(line=line)
        return {"FINISHED"}


class ATLAS_OT_type_undo(bpy.types.Operator):
    """Take back what you typed"""
    bl_idname, bl_label, bl_options = "atlas.type_undo", "Undo typing", {"INTERNAL"}
    redo: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return _of(context) is not None or any(typed.of(context, k) is not None for k in TYPED)

    def execute(self, context):
        if not typed.step(_of(context) or next(t for k in TYPED if (t := typed.of(context, k))), self.redo):
            S.say(f"There is nothing more to {'redo' if self.redo else 'undo'} in this text.")
        return {"FINISHED"}


class ATLAS_MT_script(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_script", "What to show"

    def draw(self, context):
        now = _of(context)
        for part, name in (("", "Whole design"), *((p, p) for p, spec in S.data["parts"].items() if "library" not in spec)):
            self.layout.operator("atlas.script", text=name, icon="CHECKMARK" if now and now[KEY] == part else "BLANK1").part = part


class ATLAS_MT_script_insert(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_script_insert", "Insert"

    def draw(self, context):
        cols = self.layout.row()
        a = cols.column()
        a.label(text="Step of a part")
        for k in script.STEPS:
            a.operator("atlas.script_insert", text=k.capitalize()).what = k
        if (t := _of(context)) and t[KEY]:
            return
        b = cols.column()
        b.label(text="In the design")
        for k in ("Part", *script.LINES):
            b.operator("atlas.script_insert", text=k).what = k


def _header(self, context):
    if (t := _of(context)) is None or S.design is None:
        return _draw[0][1](self, context)
    la = self.layout
    la.template_header()
    name = t[KEY] or "Whole design"
    for menu, text, icon in (("ATLAS_MT_script", name, "DOWNARROW_HLT"), ("ATLAS_MT_script_insert", "Insert", "ADD")):
        r = la.row()
        r.ui_units_x = min(len(text) * .45 + 2.2, 10)      # a menu with an icon cuts its own text short
        r.menu(menu, text=text, icon=icon)
    changed = _dirty(t)
    r = la.row()
    r.enabled = changed
    r.operator("atlas.script_save", text="Save" if changed else "Saved", icon="CHECKMARK")
    if changed:
        la.operator("atlas.script_back", text="", icon="LOOP_BACK")
    if (wrong := _now["wrong"].get(t[KEY])) and changed:
        r = la.row()
        r.alert = True
        r.operator("atlas.script_why", text=(f"Line {wrong[1]}: " if wrong[1] else "") + wrong[0].splitlines()[0][:110], icon="CANCEL")
    elif S.looking:
        la.label(text=f"Version {S.looking.number}, to look at only", icon="INFO")
    elif changed and _now["seen"].get(t[KEY]) != S.version:
        la.label(text="The design changed too. Saving keeps both.", icon="INFO")


CLASSES = [ATLAS_OT_script, ATLAS_OT_script_save, ATLAS_OT_script_why, ATLAS_OT_script_back, ATLAS_OT_script_insert, ATLAS_OT_type_undo, ATLAS_MT_script, ATLAS_MT_script_insert]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    _draw.append((bpy.types.TEXT_HT_header, bpy.types.TEXT_HT_header.draw))
    bpy.types.TEXT_HT_header.draw = _header
    if kc := bpy.context.window_manager.keyconfigs.addon:
        km = kc.keymaps.new(name="Text", space_type="TEXT_EDITOR")
        for typ in ("RET", "S"):
            _keys.append((km, km.keymap_items.new("atlas.script_save", typ, "PRESS", ctrl=True, head=True)))
        for typ, shift, redo in (("Z", False, False), ("Z", True, True), ("Y", False, True)):
            it = km.keymap_items.new("atlas.type_undo", typ, "PRESS", ctrl=True, shift=shift, head=True)
            it.properties.redo = redo
            _keys.append((km, it))


def unregister():
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for cls, fn in _draw:
        cls.draw = fn
    _draw.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
