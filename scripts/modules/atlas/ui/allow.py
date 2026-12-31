"""Asks the person whether a program of the design may run on this computer, with the whole program in a text window. The answer goes to the simulation that waits for it."""
from __future__ import annotations

import textwrap
import time

import bpy
from bpy.props import EnumProperty, StringProperty

from .. import consent
from ..elec import pi
from . import typed
from .state import S, redraw

KEY = "atlas_allow"
_draw: list = []
_now: dict = {"q": None, "shown": None, "looked": 0.0}


def _words(q: dict) -> str:
    intro = textwrap.wrap(consent.question(q), 100) + ["The buttons are at the top of this window."]
    return "".join(f"# {ln}\n" for ln in intro) + "#" + "-" * 101 + "\n\n" + consent.text(q)


def _text():
    return next((t for t in bpy.data.texts if t.get(KEY) is not None), None)


def show():
    """Put the program that is asked about in front of the person."""
    if (q := _now["q"]) is None:
        return
    if (t := _text()) is None:
        t = bpy.data.texts.new("May this run?")
        t[KEY] = ""
    typed.write(t, _words(q))
    win = bpy.context.window or bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=win, screen=win.screen, area=win.screen.areas[0]):
        typed.show(bpy.context, t, KEY)
    redraw()


def tick():
    if bpy.app.background or time.time() - _now["looked"] < .3:
        return
    _now["looked"] = time.time()
    q = consent.asking()
    if (q and q["at"]) == (_now["q"] and _now["q"]["at"]):
        return
    _now["q"] = q
    if q is None:
        if t := _text():
            _close(t)
        return redraw()
    show()
    consent.seen(q)
    S.say(f"The program of {q['ref']} wants to run on this computer. Read it in its window, and say yes or no at the top.")


def waiting(layout) -> bool:
    """A button to the program, for where a simulation shows how far it is."""
    if _now["q"]:
        layout.operator("atlas.allow_look", icon="QUESTION")
    return _now["q"] is not None


def _close(t):
    wm = bpy.context.window_manager
    for w in list(wm.windows):
        areas = w.screen.areas
        if len(wm.windows) > 1 and len(areas) == 1 and areas[0].type == "TEXT_EDITOR" and areas[0].spaces.active.text == t:
            with bpy.context.temp_override(window=w):
                bpy.ops.wm.window_close()
    typed.forget(t)
    bpy.data.texts.remove(t)


def answer(what: str):
    if (q := _now["q"]) is None:
        return
    if (t := _text()) and what == consent.YES and t.as_string().rstrip() != _words(q).rstrip():
        typed.write(t, _words(q))
        return S.say("What you typed in this window isn't the program that would run, so it shows that one again. To change the program, answer Don't, and change it in the program's own window.", True)
    consent.say(q, consent.YES if what == "keys" else what, q["settings"] if what == "keys" else ())
    _now["looked"] = 0.0
    S.say({consent.NO: "The program doesn't run.", consent.WITHOUT: "It is simulated without the program."}.get(what, "The program runs in simulations until its text changes."))


class ATLAS_OT_allow(bpy.types.Operator):
    """Say whether this program may run on your computer while it is simulated"""
    bl_idname, bl_label, bl_options = "atlas.allow", "May it run?", {"INTERNAL"}
    say: EnumProperty(items=[(consent.YES, "Let it run", ""), ("keys", "Let it run with those", ""), (consent.WITHOUT, "Simulate without it", ""), (consent.NO, "Don't", "")], options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return {consent.YES: "It runs in every simulation, until its text changes", "keys": "It runs, and gets what it asks for from the settings of this computer", consent.WITHOUT: "Its pins stay as they are, and nothing runs on your computer"}.get(props.say, "Nothing is simulated")

    @classmethod
    def poll(cls, context):
        return _now["q"] is not None

    def execute(self, context):
        answer(self.say)
        return {"FINISHED"}


class ATLAS_OT_allow_look(bpy.types.Operator):
    """Show the program that waits for your yes"""
    bl_idname, bl_label, bl_options = "atlas.allow_look", "Read the program…", {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _now["q"] is not None

    def execute(self, context):
        show()
        return {"FINISHED"}


class ATLAS_OT_program_python(bpy.types.Operator):
    """Choose the Python on this computer that runs the programs of a Raspberry Pi or Jetson in simulations, such as one that has the packages they need"""
    bl_idname, bl_label, bl_options = "atlas.program_python", "Use this Python", {"INTERNAL"}
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    find: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        if self.find:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            got = pi.choose("" if self.find else self.filepath)
        except Exception as e:
            S.say(str(e), True)
            return {"CANCELLED"}
        S.say(f"Programs run in {got} now." if got else "Colosseum finds a Python for each program by itself again.")
        return {"FINISHED"}


def _header(self, context):
    if typed.of(context, KEY) is None:
        return _draw[0][1](self, context)
    la, q = self.layout, _now["q"]
    la.template_header()
    if q is None:
        return
    la.label(text=f"May the program of {q['ref']} run on this computer?", icon="QUESTION")
    row = la.row(align=True)
    if q["settings"]:
        row.operator("atlas.allow", text=f"Let it run, with {' and '.join(q['settings'])}").say = "keys"
        row.operator("atlas.allow", text="Let it run without").say = consent.YES
    else:
        row.operator("atlas.allow", text="Let it run", icon="CHECKMARK").say = consent.YES
    if q["without"]:
        la.operator("atlas.allow", text="Simulate without it").say = consent.WITHOUT
    la.operator("atlas.allow", text="Don't", icon="CANCEL").say = consent.NO


CLASSES = [ATLAS_OT_allow, ATLAS_OT_allow_look, ATLAS_OT_program_python]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    _draw.append((bpy.types.TEXT_HT_header, bpy.types.TEXT_HT_header.draw))
    bpy.types.TEXT_HT_header.draw = _header


def unregister():
    for cls, fn in _draw:
        cls.draw = fn
    _draw.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
