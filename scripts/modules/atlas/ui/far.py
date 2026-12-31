"""Boards on the network, in the Real board panel: connecting a Raspberry Pi or Jetson once, and taking it off the list."""
from __future__ import annotations

import threading
import traceback

import bpy
from bpy.props import StringProperty

from ..doc import CommandError
from ..elec import remote
from .state import S, redraw

_now: dict = {"at": None, "said": "", "wrong": ""}


def busy() -> bool:
    return bool(_now["at"] and _now["at"].is_alive())


class ATLAS_OT_board_connect(bpy.types.Operator):
    """Connect a Raspberry Pi or Jetson that is in the same network as this computer. A window asks for its password once"""
    bl_idname, bl_label, bl_options = "atlas.board_connect", "Connect a Raspberry Pi or Jetson", {"INTERNAL"}
    host: StringProperty(name="Address", description="The name of the board on the network, or its number, such as 192.168.1.20")
    user: StringProperty(name="User name", description="The one that you chose when you set the board up")

    def invoke(self, context, event):
        if busy():
            return {"CANCELLED"}
        self.host = self.host or "raspberrypi.local"
        return context.window_manager.invoke_props_dialog(self, width=460, confirm_text="Connect")

    def draw(self, context):
        from .panels import paragraphs
        la, wide = self.layout, 440 * context.preferences.system.ui_scale
        la.use_property_split = True
        la.prop(self, "host")
        la.prop(self, "user", placeholder="pi")
        for text in ("The board must be on, in the same network, and let you in over SSH. On a Raspberry Pi, switch SSH on when you write its card, or later in sudo raspi-config.",
                     "A Jetson that is joined to this computer by a USB cable is at 192.168.55.1.",
                     "A window then asks for the password of that user. Colosseum doesn't see it. The board remembers this computer, by a line in the file ~/.ssh/authorized_keys on it, so it is asked for only once."):
            paragraphs(la, context, text, wide=wide)

    def execute(self, context):
        if busy():
            return {"CANCELLED"}
        user, host = self.user, self.host

        def say(text):
            _now["said"] = text
            redraw()

        def work():
            from . import bench
            try:
                plug = remote.connect(user, host, tell=say)
                bench._now.update(port=plug.port, ports=None)
                S.say(f"{plug.words()} is connected.")
            except Exception as e:
                if not isinstance(e, CommandError):
                    traceback.print_exc()
                _now["wrong"] = f"{str(e)[:1].upper()}{str(e)[1:]}."
                S.say(_now["wrong"], True)
            _now["at"] = None
            redraw()
        _now.update(said="", wrong="", at=threading.Thread(target=work, daemon=True))
        _now["at"].start()
        return {"FINISHED"}


class ATLAS_OT_board_forget(bpy.types.Operator):
    """Take this board off the list. Its program stays on it"""
    bl_idname, bl_label, bl_options = "atlas.board_forget", "Forget this board", {"INTERNAL"}
    port: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        from . import bench
        if bench.busy() and bench._now["state"].get("port") == self.port:
            S.say("Stop listening to it first.", True)
            return {"CANCELLED"}
        remote.forget(self.port)
        bench._now["ports"] = None
        redraw()
        return {"FINISHED"}


def away(la, there: set[str]):
    """The boards that were connected but can't be reached now."""
    for r in remote.boards():
        if r["port"] not in there:
            row = la.row(align=True)
            text = row.row()
            text.active = False
            text.label(text=f"{r['port'].removeprefix('ssh:')} can't be reached now", icon="UNLINKED", translate=False)
            row.operator("atlas.board_forget", text="", icon="X").port = r["port"]


def meet(la, context, wide=None):
    """The button that connects one, and how that goes."""
    from .panels import paragraphs
    if busy():
        paragraphs(la, context, f"{_now['said'] or 'Connecting'}…", "SORTTIME", wide=wide)
        return
    if _now["wrong"]:
        col = la.column()
        col.alert = True
        paragraphs(col, context, _now["wrong"], "ERROR", wide=wide)
    la.operator("atlas.board_connect", text="Connect a Raspberry Pi or Jetson…", icon="LINKED")


CLASSES = [ATLAS_OT_board_connect, ATLAS_OT_board_forget]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
