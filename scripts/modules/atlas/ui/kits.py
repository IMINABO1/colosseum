"""Installing what a kind of board needs, after the person has seen how big it is and said yes."""
from __future__ import annotations

import os
import re
import textwrap

import bpy
from bpy.props import FloatProperty, StringProperty

from ..doc import CommandError
from ..elec import kits, packages, programs, support
from .state import S, redraw

WIDE = 72           # letters in a line of a question, which Blender doesn't break by itself
_seen: dict = {"state": ""}


def tick():
    """Say how an installation ended, and look at the design again, because its programs can be compiled now."""
    now = kits.now
    if now is None or _seen["state"] == (now, now.state):
        return
    _seen["state"] = (now, now.state)
    if now.state != "working":
        board = _seen.pop("board", "")
        S.say(f"{now.said} You can place {board} from Parts now." if board and now.state == "done" else now.said, now.state == "failed")
        if now.state == "done" and S.design is not None:
            S.changed()
    redraw()


def _refused(do) -> bool:
    """Whether something couldn't be done. If so, it says why."""
    try:
        do()
        return False
    except (CommandError, OSError) as e:
        S.say(f"{str(e)[:1].upper()}{str(e)[1:]}.", True)
        return True


def _filled_in(form, do) -> bool:
    """Do what a form is for. If that can't be done, the form comes back as it was filled in, and says why."""
    try:
        do()
        return True
    except (CommandError, OSError) as e:
        wrong = f"{str(e)[:1].upper()}{str(e)[1:]}."
    getattr(bpy.ops.atlas, type(form).__name__.partition("_OT_")[2])("INVOKE_DEFAULT", **{**{k: getattr(form, k) for k in type(form).__annotations__}, "wrong": wrong})
    return False


class ATLAS_OT_board_lists(bpy.types.Operator):
    """Get the lists of the boards of Adafruit, Raspberry Pi Pico, STM32 and other brands. It first says how big they are and asks"""
    bl_idname, bl_label, bl_options = "atlas.board_lists", "Get more brands", {"INTERNAL"}

    def invoke(self, context, event):
        if not (lists := packages.missing()):
            S.say("The lists of all brands are here already.")
            return {"CANCELLED"}
        return context.window_manager.invoke_confirm(self, event, title="Get more brands?", message=textwrap.fill(kits.offer_lists(lists), WIDE), confirm_text="Download the lists", icon="QUESTION")

    def execute(self, context):
        return {"CANCELLED"} if _refused(lambda: kits.fetch(packages.missing(), redraw)) else {"FINISHED"}


class ATLAS_OT_board_link(bpy.types.Operator):
    """Add a brand that Colosseum doesn't know, by the package link that it gives for the Arduino IDE, and fetch its list of boards"""
    bl_idname, bl_label, bl_options = "atlas.board_link", "Add a brand by its link", {"INTERNAL"}
    name: StringProperty(name="Brand", options={"SKIP_SAVE"})
    url: StringProperty(name="Link", description="Begins with https:// and ends with package_…_index.json", options={"SKIP_SAVE"})
    wrong: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=520, confirm_text="Add and fetch its list")

    def draw(self, context):
        from .panels import paragraphs
        la = self.layout
        la.use_property_split = True
        la.prop(self, "name", placeholder="My brand")
        la.prop(self, "url", placeholder="https://example.com/package_mybrand_index.json")
        paragraphs(la, context, "Add only links of brands that you trust. What you install from them runs on this computer.", "INFO", wide=520 * context.preferences.system.ui_scale)
        if self.wrong:
            paragraphs(la, context, self.wrong, "ERROR", wide=520 * context.preferences.system.ui_scale)

    def execute(self, context):
        def do():
            packages.add_link(self.name, self.url)
            if new := {n: u for n, u in packages.missing().items() if n == self.name.strip()}:
                kits.fetch(new, redraw)
        return {"FINISHED"} if _filled_in(self, do) else {"CANCELLED"}


def _known(self, context, edit_text):
    words = edit_text.lower().split()
    return [(k.fqbn, k.name) for k in packages.every() if k.fqbn and not k.own and all(w in f"{k.fqbn} {k.name}".lower() for w in words)][:60]


class ATLAS_OT_board_own(bpy.types.Operator):
    """Add a custom board of your own to the list. It is kept in boards.json, where you can change it"""
    bl_idname, bl_label, bl_options = "atlas.board_own", "Add your own board", {"INTERNAL"}
    name: StringProperty(name="Name", options={"SKIP_SAVE"})
    like: StringProperty(name="Compiled as", description="The board that its programs are compiled for, usually one with the same chip", search=_known, options={"SKIP_SAVE"})
    volts: FloatProperty(name="Pins work at (V)", description="0 if it is the same as that board", min=0, max=6, precision=1, options={"SKIP_SAVE"})
    pins: StringProperty(name="Pins", description="Its pins and the number of each in programs. Leave this empty if they are the same as that board's", options={"SKIP_SAVE"})
    wrong: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=520, confirm_text="Add")

    def draw(self, context):
        from .panels import paragraphs
        la = self.layout
        la.use_property_split = True
        la.prop(self, "name", placeholder="My robot board")
        la.prop(self, "like", placeholder="esp32:esp32:esp32s3")
        la.prop(self, "volts")
        la.prop(self, "pins", placeholder="MOTOR_LEFT=4, SDA=8, SCL=9")
        if self.wrong:
            paragraphs(la, context, self.wrong, "ERROR", wide=520 * context.preferences.system.ui_scale)

    def execute(self, context):
        def do():
            rows = [x.strip() for x in self.pins.split(",") if x.strip()]
            if bad := [x for x in rows if not re.fullmatch(r"\w+ *= *\w+", x)]:
                raise CommandError(f"write each pin as a name and its number, such as SDA=8, not {bad[0]!r}")
            packages.add_own({"name": self.name, "as": self.like.strip(), "volts": round(self.volts, 2) or None, "pins": {a.strip(): b.strip() for a, b in (x.split("=") for x in rows)}})
        if not _filled_in(self, do):
            return {"CANCELLED"}
        S.say(f"{self.name.strip()} is in Parts now, under {packages.GROUP}.")
        return {"FINISHED"}


class ATLAS_OT_board_file(bpy.types.Operator):
    """Open boards.json, the settings file with your own boards and links. It holds an example"""
    bl_idname, bl_label, bl_options = "atlas.board_file", "Open boards.json", {"INTERNAL"}

    def execute(self, context):
        if _refused(packages.open_own):
            return {"CANCELLED"}
        f = packages.own_file()
        packages.own()
        S.say(" ".join([f"Your boards are in {f}. Colosseum reads it again whenever you save it.", *(f"{p}." for p in packages.PROBLEMS)]), bool(packages.PROBLEMS))
        # Windows may have no program for this kind of file, but it always has this one.
        return bpy.ops.wm.path_open(filepath=str(f)) if os.name != "nt" else _notepad(f)


def _notepad(f):
    import subprocess
    subprocess.Popen(["notepad.exe", str(f)])
    return {"FINISHED"}


class ATLAS_OT_kit_install(bpy.types.Operator):
    """Install what this kind of board needs, with the Arduino tools. It first says how big it is and asks"""
    bl_idname, bl_label, bl_options = "atlas.kit_install", "Install", {"INTERNAL"}
    kit: StringProperty(options={"SKIP_SAVE"})
    board: StringProperty(options={"SKIP_SAVE"})

    def _refused(self) -> bool:
        def look():
            if (kit := packages.kit(self.kit)) is None:
                raise CommandError(f"no list on this computer has {self.kit}. Get the lists of more brands first")
            kits.ready(kit)
        return _refused(look)

    def invoke(self, context, event):
        if self._refused():
            return {"CANCELLED"}
        kit = packages.kit(self.kit)
        return context.window_manager.invoke_confirm(self, event, title=f"Install {kit.name}?", message=textwrap.fill(kits.offer(kit), WIDE), confirm_text="Download and install", icon="QUESTION")

    def execute(self, context):
        if self._refused():
            return {"CANCELLED"}
        kits.install(packages.kit(self.kit), redraw)
        _seen["board"] = self.board
        return {"FINISHED"}


class ATLAS_OT_kit_stop(bpy.types.Operator):
    """Stop installing. What was downloaded is kept for the next time"""
    bl_idname, bl_label, bl_options = "atlas.kit_stop", "Stop", {"INTERNAL"}

    def execute(self, context):
        if kits.busy():
            kits.now.stop()
        return {"FINISHED"}


def going(la) -> bool:
    """How far an installation is, with a button that stops it."""
    if not kits.busy():
        return False
    row = la.row(align=True)
    row.progress(factor=kits.now.share, text=f"{kits.now.kit.name}: {kits.now.said.lower()}")
    row.operator("atlas.kit_stop", text="", icon="X")
    return True


def needed(la, context, boards: list[dict], wide=None):
    """What these boards still need on this computer, each with a button."""
    from .panels import paragraphs
    todo = list(dict.fromkeys(k for b in boards if (k := kits.of(b)) and not kits.here(k)))
    unknown = sorted({kits.core_of(b) for b in boards if b["language"] == "arduino" and not kits.of(b)} - set(packages.here()))
    if todo and programs.compiler() is None:
        paragraphs(la, context, "Programs are compiled with the Arduino tools, which aren't on this computer. Install the Arduino IDE and open it once.", "ERROR", wide=wide)
        la.operator("wm.url_open", text="Get the Arduino IDE", icon="URL").url = kits.IDE
        return
    if unknown and packages.missing():
        paragraphs(la, context, f"No list on this computer has {' or '.join(unknown)}, which these programs need.", "ERROR", wide=wide)
        row = la.row()
        row.operator_context = "INVOKE_DEFAULT"
        row.enabled = not kits.busy()
        row.operator("atlas.board_lists", text="Get more brands…", icon="IMPORT")
    going(la)
    for kit in todo:
        if kits.busy() and kits.now.kit == kit:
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


CLASSES = [ATLAS_OT_board_lists, ATLAS_OT_board_link, ATLAS_OT_board_own, ATLAS_OT_board_file, ATLAS_OT_kit_install, ATLAS_OT_kit_stop]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
