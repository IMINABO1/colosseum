"""A board's program in a text window of its own, kept in the design when it is saved."""
from __future__ import annotations

import bpy
from bpy.props import StringProperty

from ..elec import programs
from . import typed
from .state import S

_keys: list = []
_draw: list = []
_now: dict = {"root": None, "seen": {}}       # seen: what the design held for each file when its text was last the same

SKETCH = '#include "pins.h"\n\nvoid setup() {\n}\n\nvoid loop() {\n}\n'
SCRIPT = "from pins import *\n"


def _text(ref: str, file: str):
    return next((t for t in bpy.data.texts if t.get("atlas_code") == ref and t.get("atlas_file") == file), None)


def _of(context):
    return typed.of(context, "atlas_code")


def _load(ref: str, file: str):
    kept = programs.of(S.data).get(ref, {}).get(file)
    if (t := _text(ref, file)) is None:
        t = bpy.data.texts.new(f"{ref} {file}")
        t["atlas_code"], t["atlas_file"] = ref, file
        t.use_fake_user = True
        typed.write(t, kept if kept is not None else SCRIPT if file.endswith(".py") else SKETCH)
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
            typed.forget(t)
            bpy.data.texts.remove(t)
        _now.update(root=S.design.root, seen={})
        return
    have = programs.of(S.data)
    for t in mine:
        at = t["atlas_code"], t["atlas_file"]
        if typed.follow(t, _now["seen"], at, have.get(at[0], {}).get(at[1])):
            S.say(f"{at[1]} of {at[0]} was changed elsewhere while you were editing it. Your text is still here; Go back shows the other one.")


class ATLAS_OT_program(bpy.types.Operator):
    """Open the program of this board. Simulations run it"""
    bl_idname, bl_label, bl_options = "atlas.program", "Program", {"INTERNAL"}
    ref: StringProperty(options={"SKIP_SAVE"})
    file: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        files = programs.of(S.data).get(self.ref, {})
        python = programs.board_of(S.ctx.ckt.devices[self.ref])["language"] == "python"
        file = self.file or programs.main_of(files) or next(iter(files), "main.py" if python else "main.ino")
        typed.show(context, _load(self.ref, file), "atlas_code")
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
            typed.write(t, kept)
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
        if any(programs.board_of(dev)["language"] == "python" for ref in programs.of(S.data) if (dev := S.ctx.ckt.devices.get(ref)) and programs.board_of(dev)):
            self.layout.separator()
            self.layout.operator("atlas.program_python", text="Python for simulations…", icon="FILE_SCRIPT")
            self.layout.operator("atlas.program_python", text="Find a Python by itself").find = "yes"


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
    la.popover("ATLAS_PT_code_tests_popup", text="Tests", icon="EXPERIMENTAL")
    la.popover("ATLAS_PT_board_popup", text="Real board", icon="PLUGIN")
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
