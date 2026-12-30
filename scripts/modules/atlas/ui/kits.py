"""Installing what a kind of board needs, after the person has seen how big it is and said yes."""
from __future__ import annotations

import bpy
from bpy.props import StringProperty

from ..doc import CommandError
from ..elec import kits, programs, support
from .state import S, redraw

_seen: dict = {"state": ""}


def tick():
    """Say how an installation ended, and look at the design again, because its programs can be compiled now."""
    now = kits.now
    if now is None or _seen["state"] == (now, now.state):
        return
    _seen["state"] = (now, now.state)
    if now.state != "working":
        S.say(now.said, now.state == "failed")
        if now.state == "done" and S.design is not None:
            S.changed()
    redraw()


class ATLAS_OT_kit_install(bpy.types.Operator):
    """Install what this kind of board needs, with the Arduino tools. It first says how big it is and asks"""
    bl_idname, bl_label, bl_options = "atlas.kit_install", "Install", {"INTERNAL"}
    kit: StringProperty(options={"SKIP_SAVE"})

    def _refused(self) -> bool:
        try:
            kits.ready(kits.KITS[self.kit])
            return False
        except CommandError as e:
            S.say(f"{str(e)[:1].upper()}{str(e)[1:]}.", True)
            return True

    def invoke(self, context, event):
        if self._refused():
            return {"CANCELLED"}
        kit = kits.KITS[self.kit]
        return context.window_manager.invoke_confirm(self, event, title=f"Install {kit.name}?", message=kits.offer(kit), confirm_text="Download and install", icon="IMPORT")

    def execute(self, context):
        if self._refused():
            return {"CANCELLED"}
        kits.install(kits.KITS[self.kit], redraw)
        return {"FINISHED"}


class ATLAS_OT_kit_stop(bpy.types.Operator):
    """Stop installing. What was downloaded is kept for the next time"""
    bl_idname, bl_label, bl_options = "atlas.kit_stop", "Stop", {"INTERNAL"}

    def execute(self, context):
        if kits.busy():
            kits.now.stop()
        return {"FINISHED"}


def needed(la, context, boards: list[dict], wide=None):
    """What these boards still need on this computer, each with a button."""
    from .panels import paragraphs
    todo = list(dict.fromkeys(k for b in boards if (k := kits.of(b)) and not kits.here(k)))
    if todo and programs.compiler() is None:
        paragraphs(la, context, "Programs are compiled with the Arduino tools, which aren't on this computer. Install the Arduino IDE and open it once.", "ERROR", wide=wide)
        la.operator("wm.url_open", text="Get the Arduino IDE", icon="URL").url = kits.IDE
        return
    for kit in todo:
        if kits.busy() and kits.now.kit == kit:
            row = la.row(align=True)
            row.progress(factor=kits.now.share, text=f"{kit.name}: {kits.now.said.lower()}")
            row.operator("atlas.kit_stop", text="", icon="X")
            continue
        paragraphs(la, context, f"{kit.name} aren't installed, so these programs can't be compiled or put on a board yet.", "ERROR", wide=wide)
        row = la.row()
        row.operator_context = "INVOKE_DEFAULT"
        row.enabled = not kits.busy()
        row.operator("atlas.kit_install", text=f"Install {kit.name} ({kits.size(kit.down)})…", icon="IMPORT").kit = kit.id


def abilities(la, context, board: dict, wide=None):
    """What can and can't be done with a board."""
    from .panels import paragraphs
    col = la.column(align=True)
    for can, text in support.rows(board):
        paragraphs(col, context, text, "CHECKMARK" if can else "X", wide=wide)


CLASSES = [ATLAS_OT_kit_install, ATLAS_OT_kit_stop]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
