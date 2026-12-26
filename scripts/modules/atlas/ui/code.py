"""A board's program in a text window of its own, kept in the design when it is saved."""
from __future__ import annotations

import bpy
from bpy.props import StringProperty

from ..elec import programs
from .state import S

_keys: list = []
_draw: list = []
_now: dict = {"root": None, "seen": {}}       # seen: what the design held for each file when its text was last the same

SKETCH = '#include "pins.h"\n\nvoid setup() {\n}\n\nvoid loop() {\n}\n'
SCRIPT = "from pins import *\n"


def _text(ref: str, file: str):
    return next((t for t in bpy.data.texts if t.get("atlas_code") == ref and t.get("atlas_file") == file), None)


def _of(context):
    t = getattr(context.space_data, "text", None) if context.space_data and context.space_data.type == "TEXT_EDITOR" else None
    return t if t and t.get("atlas_code") else None


def _write(t, words: str):
    t.clear()
    t.write(words)
    t.cursor_set(0)


def _load(ref: str, file: str):
    kept = programs.of(S.data).get(ref, {}).get(file)
    if (t := _text(ref, file)) is None:
        t = bpy.data.texts.new(f"{ref} {file}")
        t["atlas_code"], t["atlas_file"] = ref, file
        t.use_fake_user = True
        _write(t, kept if kept is not None else SCRIPT if file.endswith(".py") else SKETCH)
        _now["seen"][ref, file] = kept
    return t


def _dirty(t) -> bool:
    return t.as_string().rstrip() != (programs.of(S.data).get(t["atlas_code"], {}).get(t["atlas_file"]) or "").rstrip()


def tick():
    if S.design is None:
        return
    mine = [t for t in bpy.data.texts if t.get("atlas_code")]
    if _now["root"] != S.design.root:
        for t in mine:
            bpy.data.texts.remove(t)
        _now.update(root=S.design.root, seen={})
        return
    have = programs.of(S.data)
    for t in mine:
        at = t["atlas_code"], t["atlas_file"]
        old, new = _now["seen"].get(at), have.get(at[0], {}).get(at[1])
        if new == old:
            continue
        if new is not None and t.as_string().rstrip() == (old or "").rstrip():
            _write(t, new)
        elif new is not None and t.as_string().rstrip() != new.rstrip():
            S.say(f"{at[1]} of {at[0]} was changed elsewhere while you were editing it. Your text is still here; Go back shows the other one.")
        _now["seen"][at] = new


class ATLAS_OT_program(bpy.types.Operator):
    """Open the program of this board. Simulations run it on an Arduino Uno or a bare ATmega328P"""
    bl_idname, bl_label, bl_options = "atlas.program", "Program", {"INTERNAL"}
    ref: StringProperty()
    file: StringProperty()

    def execute(self, context):
        files = programs.of(S.data).get(self.ref, {})
        python = programs.board_of(S.ctx.ckt.devices[self.ref])["language"] == "python"
        file = self.file or programs.main_of(files) or next(iter(files), "main.py" if python else "main.ino")
        t = _load(self.ref, file)
        if _of(context):
            context.space_data.text = t
            return {"FINISHED"}
        for w in context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == "TEXT_EDITOR" and a.spaces.active.text and a.spaces.active.text.get("atlas_code"):
                    a.spaces.active.text = t
                    a.tag_redraw()
                    return {"FINISHED"}
        bpy.ops.wm.window_new()
        area = context.window_manager.windows[-1].screen.areas[0]
        area.type = "TEXT_EDITOR"
        area.spaces.active.text = t
        area.spaces.active.show_line_numbers = True
        area.spaces.active.show_syntax_highlight = True
        return {"FINISHED"}


class OnCode:
    @classmethod
    def poll(cls, context):
        return S.design is not None and _of(context) is not None


class ATLAS_OT_program_save(OnCode, bpy.types.Operator):
    """Keep the program in the design. It is compiled for the board right after, and Problems shows any mistake"""
    bl_idname, bl_label = "atlas.program_save", "Save program"

    def execute(self, context):
        t = _of(context)
        S.do({"do": "set_code", "ref": t["atlas_code"], "files": {t["atlas_file"]: t.as_string().rstrip() + "\n"}}, note=f"program of {t['atlas_code']}")
        return {"FINISHED"}


class ATLAS_OT_program_back(OnCode, bpy.types.Operator):
    """Throw away what you typed since you last saved"""
    bl_idname, bl_label, bl_options = "atlas.program_back", "Go back to saved", {"INTERNAL"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event, title="Throw away your changes?", message="The program goes back to what the design holds.", confirm_text="Go back")

    def execute(self, context):
        t = _of(context)
        if (kept := programs.of(S.data).get(t["atlas_code"], {}).get(t["atlas_file"])) is not None:
            _write(t, kept)
        return {"FINISHED"}


class ATLAS_MT_program(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_program", "Files"

    def draw(self, context):
        now = _of(context)
        for ref, files in programs.of(S.data).items():
            for file in files:
                on = now and (now["atlas_code"], now["atlas_file"]) == (ref, file)
                op = self.layout.operator("atlas.program", text=f"{ref}   {file}", icon="CHECKMARK" if on else "BLANK1")
                op.ref, op.file = ref, file


def _header(self, context):
    if (t := _of(context)) is None or S.design is None:
        return _draw[0][1](self, context)
    la = self.layout
    la.template_header()
    la.menu("ATLAS_MT_program", text=t.name, icon="DOWNARROW_HLT")
    changed = _dirty(t)
    la.operator("atlas.program_save", text="Save" if changed else "Saved", icon="CHECKMARK")
    if changed:
        la.operator("atlas.program_back", text="", icon="LOOP_BACK")
    wrong = [f for f in S.report.findings if f.domain == "code" and not f.waived and t["atlas_code"] in f"{f.key} {f.message}"] if S.report and not changed else []
    if wrong:
        r = la.row()
        r.alert = wrong[0].severity == "error"
        r.label(text=wrong[0].message.splitlines()[0][:140], icon="CANCEL")


CLASSES = [ATLAS_OT_program, ATLAS_OT_program_save, ATLAS_OT_program_back, ATLAS_MT_program]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    _draw.append((bpy.types.TEXT_HT_header, bpy.types.TEXT_HT_header.draw))
    bpy.types.TEXT_HT_header.draw = _header
    if kc := bpy.context.window_manager.keyconfigs.addon:
        km = kc.keymaps.new(name="Text", space_type="TEXT_EDITOR")
        for typ in ("RET", "S"):
            _keys.append((km, km.keymap_items.new("atlas.program_save", typ, "PRESS", ctrl=True, head=True)))


def unregister():
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for cls, fn in _draw:
        cls.draw = fn
    _draw.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
