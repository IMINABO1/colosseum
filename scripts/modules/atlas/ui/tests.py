"""The code tests: a list of them with how each stands, a text window to write one in, and running them again by themselves when what they test has changed."""
from __future__ import annotations

import threading
import time
import traceback

import bpy
from bpy.props import BoolProperty, StringProperty

from .. import code_tests, jobs
from ..agent.providers import python_exe
from ..doc import CommandError, check_id
from . import motion, typed
from .state import S, redraw, remember, settings, view_of

KEY = "atlas_test"
QUIET = 20              # s without a change before the tests run by themselves
LOOK = .7
ICONS = {"passed": "CHECKMARK", "failed": "CANCEL", "wrong": "CANCEL", "old": "SORTTIME", "unrun": "RADIOBUT_OFF"}
_now: dict = {"root": None, "seen": {}, "rows": [], "for": None, "job": 0, "begun": 0.0, "looked": 0.0, "changed": 0.0, "tried": None, "itself": False}
_keys: list = []
_draw: list = []


# ---- the texts

def _of(context):
    return typed.of(context, KEY)


def _text(name: str):
    return next((t for t in bpy.data.texts if t.get(KEY) == name), None)


def _stored(name: str) -> str | None:
    return code_tests.of(S.data).get(name, {}).get("test")


def _load(name: str, ref=""):
    if (t := _text(name)) is None:
        t, kept = bpy.data.texts.new(f"Test {name}"), _stored(name)
        t[KEY] = name
        t.use_fake_user = True
        typed.write(t, kept if kept is not None else code_tests.example(S.data, ref))
        _now["seen"][name] = kept
    return t


def _dirty(t) -> bool:
    return t.as_string().rstrip() != (_stored(t[KEY]) or "").rstrip()


def _save(t) -> bool:
    name = t[KEY]
    if not _dirty(t):
        return True
    return S.do({"do": "set_code_test", "name": name, "test": t.as_string(), "why": code_tests.of(S.data).get(name, {}).get("why", "")}, note=f"code test {name}") is not None


# ---- running

def busy() -> bool:
    return bool(_now["begun"])


def start(names=(), which="changed", itself=False):
    if busy():
        return S.say("The code tests are still running.")
    root = S.design.root
    _now.update(begun=time.time(), job=0, itself=itself)
    redraw()

    def work():
        try:
            _now["job"] = jobs.start(root, "atlas_tests", {"names": list(names), "run": which}, python=python_exe(), hand=True)
        except Exception as e:
            if not isinstance(e, CommandError):
                traceback.print_exc()
            _now["begun"] = 0.0
            S.say(f"The code tests couldn't be started: {e}", True)
    threading.Thread(target=work, daemon=True).start()


def _refresh():
    try:
        _now["rows"] = code_tests.standing(S.design.root, S.data, S.ctx.ckt if S.ctx else None)
    except CommandError as e:
        _now["rows"] = []
        S.say(f"The code tests can't be read: {e}", True)
    redraw()


def _follow():
    j = next((j for j in jobs.every(_now["root"]) if j["id"] == _now["job"]), None)
    if j and j["state"] == "working":
        return _refresh()
    _now["begun"] = 0.0
    _refresh()
    bad = [r["name"] for r in _now["rows"] if r["state"] in ("failed", "wrong")]
    if j is None or j["state"] == "failed":
        S.say(j["said"] if j else "The code tests ended without an answer.", True)
    elif j["state"] == "stopped":
        S.say("The code tests were stopped.")
    elif bad and not _now["itself"]:       # the checks say it otherwise
        S.say(f"{len(bad)} code test{'s' * (len(bad) != 1)} failed: {', '.join(bad[:4])}{' and more' if len(bad) > 4 else ''}.", True)
    elif not _now["itself"]:
        S.say("The code tests passed.")
    S.changed()


def _due() -> bool:
    """Whether to run them without being asked: nothing has changed for a while, nothing else is being worked out, and this version hasn't been tried."""
    from . import chat
    return (settings().get("tests_run_themselves", True) and not busy() and not S.looking and not S.progress and not chat.C.busy and not (S.simulating and S.simulating.is_alive())
            and time.time() - _now["changed"] > QUIET and _now["tried"] != S.version and any(r["state"] in ("old", "unrun") for r in _now["rows"]))


def tick():
    if S.design is None:
        return
    mine = [t for t in bpy.data.texts if t.get(KEY)]
    if _now["root"] != S.design.root:
        for t in mine:
            typed.forget(t)
            bpy.data.texts.remove(t)
        _now.update({"root": S.design.root, "seen": {}, "rows": [], "for": None, "job": 0, "begun": 0.0, "tried": None})
        return
    have = code_tests.of(S.data)
    for t in mine:
        if typed.follow(t, _now["seen"], t[KEY], have.get(t[KEY], {}).get("test")):
            S.say(f"The test {t[KEY]} was changed elsewhere while you were editing it. Your text is still here; Go back shows the other one.")
    if not have and not _now["rows"] and not busy():
        return
    if _now["for"] != S.version:
        _now.update({"for": S.version, "changed": time.time()})
        _refresh()
    if time.time() - _now["looked"] < LOOK:
        return
    _now["looked"] = time.time()
    if _now["job"] and busy():
        _follow()
    elif _due():
        _now["tried"] = S.version
        start([r["name"] for r in _now["rows"] if r["state"] in ("old", "unrun")], itself=True)


# ---- buttons

class WithDesign:
    @classmethod
    def poll(cls, context):
        return S.design is not None


class ATLAS_OT_test_new(WithDesign, bpy.types.Operator):
    """Write a test of what your device does: flip a switch, wait, and check a pin or what the program prints"""
    bl_idname, bl_label = "atlas.test_new", "New test"
    name: StringProperty(name="Name", description="Such as lamp_follows_button")
    ref: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        n = 1
        while f"test_{n}" in code_tests.of(S.data) or _text(f"test_{n}"):
            n += 1
        self.name = f"test_{n}"
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        try:
            name = check_id("_".join(self.name.split()))
        except CommandError as e:
            S.say(str(e), True)
            return {"CANCELLED"}
        typed.show(context, _load(name, self.ref), KEY)
        return {"FINISHED"}


class ATLAS_OT_test_open(WithDesign, bpy.types.Operator):
    """Open this test to read or change it"""
    bl_idname, bl_label, bl_options = "atlas.test_open", "Open test", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        typed.show(context, _load(self.name), KEY)
        return {"FINISHED"}


class ATLAS_OT_test_run(WithDesign, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.test_run", "Run tests", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})
    every: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return "Run this test now" if props.name else "Run every test again, also those that passed" if props.every else "Run the tests that haven't passed on the design as it is"

    def execute(self, context):
        if S.refused():
            return {"CANCELLED"}
        start([self.name] if self.name else (), "all" if self.every else "changed")
        return {"FINISHED"}


class ATLAS_OT_test_stop(WithDesign, bpy.types.Operator):
    """Stop the tests that are running"""
    bl_idname, bl_label, bl_options = "atlas.test_stop", "Stop", {"INTERNAL"}

    def execute(self, context):
        if not _now["job"]:
            S.say("They are still starting. Try again in a moment.")
            return {"CANCELLED"}
        jobs.stop(_now["root"], _now["job"])
        _now["tried"] = S.version
        return {"FINISHED"}


class ATLAS_OT_test_show(WithDesign, bpy.types.Operator):
    """Show what this test saw: the graphs, and the movement if it has one"""
    bl_idname, bl_label, bl_options = "atlas.test_show", "Show what it saw", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        if not code_tests.show(S.design.root, S.data, self.name):
            S.say("This test hasn't run on the design as it is now. Run it first.", True)
            return {"CANCELLED"}
        S._read_scope()
        if code_tests.parse(_stored(self.name), S.data).movement:
            motion.play()
        else:
            from .panels import show_scope
            show_scope()
        S.say(f"This is what the test {self.name} saw.")
        return {"FINISHED"}


class ATLAS_OT_test_delete(WithDesign, bpy.types.Operator):
    """Delete this test. Ctrl Z brings it back"""
    bl_idname, bl_label, bl_options = "atlas.test_delete", "Delete test", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        if S.do({"do": "delete_code_test", "name": self.name}, note=f"delete code test {self.name}") is not None:
            S.say(f"The test {self.name} is deleted. Ctrl Z brings it back.")
        return {"FINISHED"}


class ATLAS_OT_test_themselves(bpy.types.Operator):
    """Run the tests again by themselves, 20 seconds after the last change to what they test"""
    bl_idname, bl_label, bl_options = "atlas.test_themselves", "Run after changes", {"INTERNAL"}

    def execute(self, context):
        remember(tests_run_themselves=not settings().get("tests_run_themselves", True))
        redraw()
        return {"FINISHED"}


class OnTest:
    @classmethod
    def poll(cls, context):
        return S.design is not None and _of(context) is not None


class ATLAS_OT_test_save(OnTest, bpy.types.Operator):
    """Keep this test in the design"""
    bl_idname, bl_label = "atlas.test_save", "Save test"
    run: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return "Keep this test in the design and run it now" if props.run else cls.__doc__

    def execute(self, context):
        t = _of(context)
        if not _save(t):
            return {"CANCELLED"}
        if self.run:
            start([t[KEY]])
        return {"FINISHED"}


class ATLAS_OT_test_back(OnTest, bpy.types.Operator):
    """Go back to the test as the design holds it. Ctrl Z here brings back what you typed"""
    bl_idname, bl_label, bl_options = "atlas.test_back", "Go back to saved", {"INTERNAL"}

    def execute(self, context):
        t = _of(context)
        if (kept := _stored(t[KEY])) is not None:
            typed.remember(t)
            typed.write(t, kept)
        return {"FINISHED"}


class ATLAS_MT_code_tests(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_code_tests", "Tests"

    def draw(self, context):
        for r in _now["rows"]:
            self.layout.operator("atlas.test_open", text=r["name"], icon=ICONS[r["state"]], translate=False).name = r["name"]
        self.layout.separator()
        self.layout.operator_context = "INVOKE_DEFAULT"
        self.layout.operator("atlas.test_new", icon="ADD")


# ---- the list

def listed(la, context, wide=None):
    from .panels import paragraphs
    rows = _now["rows"]
    if not rows:
        paragraphs(la, context, "A test flips switches, waits, and checks pins or what the program prints. It runs your real program on the real circuit.", wide=wide)
    for r in rows:
        box = la.box()
        row = box.row(align=True)
        row.alert = r["state"] in ("failed", "wrong")
        row.operator("atlas.test_open", text=r["name"], icon=ICONS[r["state"]], translate=False).name = r["name"]
        sub = row.row(align=True)
        sub.enabled = not busy()
        sub.operator("atlas.test_run", text="", icon="PLAY").name = r["name"]
        if r["state"] in ("passed", "failed") and r["run"]:
            row.operator("atlas.test_show", text="", icon="GRAPH").name = r["name"]
        if r.get("board"):
            row.operator("atlas.test_beside", text="", icon="ARROW_LEFTRIGHT").name = r["name"]
        row.operator("atlas.test_delete", text="", icon="X").name = r["name"]
        if there := code_tests.on_board(r):
            col = box.column()
            col.alert = r["board"]["state"] == "failed"
            paragraphs(col, context, there[:300], "PLUGIN", wide=wide)
        if r["state"] == "passed":
            continue
        if r["state"] != "failed":
            paragraphs(box, context, code_tests.simulated(r).partition(": ")[2][:300], wide=wide)
            continue
        for text in [*([r["said"]] if r["said"] else []), *r["notes"][:r["fell"]], *(f"Line {k}, {what}: {said}" for k, ok, said, what in r["rows"] if not ok)][:4]:
            paragraphs(box, context, text, wide=wide)
    la.operator_context = "INVOKE_DEFAULT"
    if busy():
        r = la.row()
        r.label(text=f"Running for {jobs.long(time.time() - _now['begun'])}", icon="SORTTIME")
        r.operator("atlas.test_stop", icon="CANCEL")
    elif rows:
        r = la.row(align=True)
        r.operator("atlas.test_run", text="Run changed" if any(x["state"] != "passed" for x in rows) else "Run again", icon="PLAY").every = all(x["state"] == "passed" for x in rows)
        r.operator("atlas.test_run", text="All").every = True
    la.operator("atlas.test_new", icon="ADD")
    if rows and wide:       # elsewhere the Real board panel is beside this one
        la.operator("atlas.board_test", text="Run on the real board…", icon="PLUGIN")
    if rows:
        on = settings().get("tests_run_themselves", True)
        la.operator("atlas.test_themselves", icon="CHECKBOX_HLT" if on else "CHECKBOX_DEHLT", emboss=False)


class ATLAS_PT_code_tests(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_code_tests", "Code tests", 1
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", motion.TAB

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == motion.TAB

    def draw(self, context):
        listed(self.layout, context)


class ATLAS_PT_code_tests_2d(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_code_tests_2d", "Code tests", 1
    bl_space_type, bl_region_type, bl_category = "NODE_EDITOR", "UI", "Checks"

    @classmethod
    def poll(cls, context):
        return S.design is not None and view_of(context) in ("schematic", "wiring")

    def draw(self, context):
        listed(self.layout, context)


class ATLAS_PT_code_tests_popup(bpy.types.Panel):
    bl_idname, bl_label = "ATLAS_PT_code_tests_popup", "Code tests"
    bl_space_type, bl_region_type, bl_options, bl_ui_units_x = "TOPBAR", "HEADER", {"INSTANCED"}, 20

    def draw(self, context):
        listed(self.layout, context, self.bl_ui_units_x * 20 * context.preferences.system.ui_scale)


def _header(self, context):
    if (t := _of(context)) is None or S.design is None:
        return _draw[0][1](self, context)
    la, name = self.layout, t[KEY]
    la.template_header()
    la.menu("ATLAS_MT_code_tests", text=t.name, icon="DOWNARROW_HLT")
    changed, row = _dirty(t), next((r for r in _now["rows"] if r["name"] == name), None)
    la.operator("atlas.test_save", text="Save" if changed else "Saved", icon="CHECKMARK")
    if changed and row:
        la.operator("atlas.test_back", text="", icon="LOOP_BACK")
    if busy():
        la.label(text=f"Running for {jobs.long(time.time() - _now['begun'])}", icon="SORTTIME")
        la.operator("atlas.test_stop", icon="CANCEL")
        return
    la.operator("atlas.test_save", text="Save and run" if changed else "Run", icon="PLAY").run = True
    if row and not changed:
        r = la.row()
        r.alert = row["state"] in ("failed", "wrong")
        r.label(text=code_tests.in_words(row).partition(": ")[2][:160], icon=ICONS[row["state"]])
    elif S.message[1] and time.time() - S.message[2] < 20:
        r = la.row()
        r.alert = True
        r.label(text=S.message[0][:200], icon="CANCEL")


CLASSES = [ATLAS_OT_test_new, ATLAS_OT_test_open, ATLAS_OT_test_run, ATLAS_OT_test_stop, ATLAS_OT_test_show, ATLAS_OT_test_delete, ATLAS_OT_test_themselves, ATLAS_OT_test_save, ATLAS_OT_test_back,
           ATLAS_MT_code_tests, ATLAS_PT_code_tests, ATLAS_PT_code_tests_2d, ATLAS_PT_code_tests_popup]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    _draw.append((bpy.types.TEXT_HT_header, bpy.types.TEXT_HT_header.draw))
    bpy.types.TEXT_HT_header.draw = _header
    if kc := bpy.context.window_manager.keyconfigs.addon:
        km = kc.keymaps.new(name="Text", space_type="TEXT_EDITOR")
        for typ, run in (("RET", True), ("S", False)):
            it = km.keymap_items.new("atlas.test_save", typ, "PRESS", ctrl=True, head=True)
            it.properties.run = run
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
