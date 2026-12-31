"""Releases on the History tab: see what is still open, release a version, approve it or not, and keep what was built from it. Approving is only here, never for the assistant."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import traceback
from pathlib import Path

import bpy
from bpy.props import IntProperty, StringProperty

from .. import changes, release, units
from ..agent.providers import python_exe
from ..doc import CommandError
from . import bench, history
from .state import S, redraw, remember, settings

LOOK, MOST = 1.0, 8
ICONS = {"waiting": "SORTTIME", "approved": "CHECKMARK", "superseded": "RECOVER_LAST", "rejected": "CANCEL", "withdrawn": "CANCEL", "damaged": "ERROR",
         release.FAIL: "CANCEL", release.STALE: "SORTTIME", release.UNMEASURED: "RADIOBUT_OFF", release.BLOCKED: "ERROR", release.PASS: "CHECKMARK", release.WAIVED: "CHECKMARK"}
ASKED = {"approved": ("Approve", "Let this release go"), "rejected": ("Turn down", "Say why it can't go. Whoever turned it down can still approve it later"), "withdrawn": ("Take back", "It must not be used any more. This is final")}
_now: dict = {}


def _fresh(root=None) -> dict:
    return {"root": root, "looked": 0.0, "rows": [], "got": None, "doing": "", "program": None, "picked": "", "units": [], "unit": "", "stands": {}}


_now.update(_fresh())


def _read():
    """The releases and units as they are in the folder, read again at most once a second."""
    root = S.now.root
    if _now["root"] != root:
        stop()
        _now.update(_fresh(root))
    if time.time() - _now["looked"] < LOOK:
        return
    _now.update(looked=time.time(), rows=release.standing(root), units=units.every(root))
    if _now["unit"] not in _now["units"]:
        _now["unit"] = ""


def _stands(serial: str) -> dict:
    """How a unit stands, worked out again only when its file or a decision changed, because every file of the release is looked at."""
    root = S.now.root
    key = tuple(f.stat().st_mtime for f in (root / units.FOLDER / f"{serial}.json", *sorted(root.glob(f"{release.FOLDER}/*/{release.DECISIONS}"))))
    had = _now["stands"].get(serial)
    if had is None or had[0] != key:
        had = _now["stands"][serial] = key, units.standing(root, serial)
    return had[1]


# ---- the same program that automated testing runs, aside

def _run(doing: str, args: list[str], then):
    """Run atlas.release in a program of its own. then: gets its exit code and what it printed."""
    if _now["doing"]:
        return S.say("The release is still being worked on.")
    _now["doing"], root = doing, S.now.root
    redraw()

    def work():
        code, out, wrong, p = 2, "", "", None
        try:
            env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2]), "PYTHONIOENCODING": "utf-8"}
            p = subprocess.Popen([python_exe(), "-m", "atlas.release", *args], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            _now["program"] = p
            out, wrong = p.communicate()
            code = p.returncode
        except OSError as e:
            wrong = str(e)
        if _now["root"] != root or _now["program"] is not p:       # stopped, or another design is open
            return
        _now.update(doing="", program=None, looked=0.0)
        try:
            then(code, out, (wrong.strip().splitlines() or ["It ended without an answer."])[-1])
        except (ValueError, KeyError):
            traceback.print_exc()
            S.say("The answer about the release can't be read.", True)
        redraw()
    threading.Thread(target=work, daemon=True).start()


def stop():
    import psutil
    p = _now["program"]
    _now.update(doing="", program=None)
    if p is None or p.poll() is not None:
        return
    try:
        it = psutil.Process(p.pid)
        for q in [it, *it.children(recursive=True)]:
            q.kill()
    except psutil.Error:
        pass


def look(run=False):
    def then(code, out, wrong):
        if code == 2:
            return S.say(wrong, True)
        got = _now["got"] = json.loads(out)
        left = len(release.open_ones(got))
        S.say(f"Version {got['version']} is ready to be released." if got["ready"] else f"{left} of {len(got['rows'])} checks are open.", not got["ready"])
        if run:
            S.changed()
    _run("Simulating and testing what is out of date…" if run else "Checking everything…", ["review", str(S.now.root), "--json", *(["--run"] if run else [])], then)


# ---- the panel

def draw(layout, context, paragraphs):
    _read()
    if _now["doing"]:
        r = layout.row()
        r.label(text=_now["doing"], icon="SORTTIME")
        r.operator("atlas.release_stop", text="", icon="X")
    else:
        if not _now["rows"] and not _now["got"]:
            paragraphs(layout, context, "A release is one version with every check answered, and all the files to make it. It never changes afterwards.", "INFO")
        r = layout.row(align=True)
        r.operator("atlas.release_look", text="What is open?", icon="VIEWZOOM")
        r.operator("atlas.release_make", text="Release…", icon="PACKAGE")
    if _now["got"]:
        _open(layout.box(), context, _now["got"], paragraphs)
    for row in reversed(_now["rows"]):
        on = row["name"] == _now["picked"]
        r = layout.row(align=True)
        r.alignment = "LEFT"
        r.operator("atlas.release_pick", text=f"{row['name']}  {row['state']}", translate=False, icon=ICONS[row["state"]], emboss=on, depress=on).name = row["name"]
        if on:
            _details(layout.box(), context, row, paragraphs)
    layout.operator("atlas.form", text="What a release takes…", icon="PREFERENCES").name = "set_release_needs"


def _open(box, context, got, paragraphs):
    history._read()
    if got["version"] != history._list["now"]:
        paragraphs(box, context, f"The design has changed since this was looked at, in version {got['version']}.", "SORTTIME", 3)
    left = release.open_ones(got)
    n = sum(r["state"] == release.WAIVED for r in got["rows"])
    box.label(text=f"{len(left)} of {len(got['rows'])} checks open" if left else f"All {len(got['rows'])} checks answered" + (f", {n} accepted" if n else ""), icon="ERROR" if left else "CHECKMARK")
    for r in left[:MOST]:
        paragraphs(box, context, f"{r['what']}. {r['said']}", ICONS[r["state"]], 3)
    if len(left) > MOST:
        box.label(text=f"and {len(left) - MOST} more")
    if any(release.by_hand(r) for r in left):
        paragraphs(box, context, "What was left out, made up or can't be checked waits for you: put it right, or accept it on the Checks tab and say why.", "INFO", 3)
    if any(r["state"] in (release.STALE, release.UNMEASURED) and not release.by_hand(r) for r in left):
        box.operator("atlas.release_look", text="Simulate and test those out of date", icon="FILE_REFRESH").run = 1
    for x in got["remarks"]:
        paragraphs(box, context, x, "INFO", 3)


def _details(box, context, row, paragraphs):
    paragraphs(box, context, release.told(row), drop=3)
    if row["state"] == "damaged":
        return
    box.label(text=f"Made by {row['by']}, {history.day(row['when'])} {history.clock(row['when'])}")
    r = box.row(align=True)
    r.operator("wm.path_open", text="Read it", icon="FILE_TEXT").filepath = str(row["folder"] / release.SHEET)
    r.operator("wm.path_open", text="Its files", icon="FILE_FOLDER").filepath = str(row["folder"])
    r.operator("atlas.release_verify", text="", icon="VIEWZOOM").name = row["name"]
    if row["state"] != "withdrawn":
        r = box.row(align=True)
        for what in ASKED if row["state"] != "approved" else ("rejected", "withdrawn"):
            op = r.operator("atlas.release_decide", text=ASKED[what][0])
            op.name, op.what = row["name"], what
    if row["state"] == "approved":
        box.operator("atlas.unit_build", text="A unit was built from it…", icon="ADD").release = row["name"]
    for serial in _now["units"]:
        try:
            got = _stands(serial)
        except (CommandError, OSError):
            continue
        if got["release"] != row["name"]:
            continue
        on = serial == _now["unit"]
        box.operator("atlas.unit_pick", text=f"Unit {serial}", translate=False, icon="CHECKMARK" if got["ok"] else "RADIOBUT_OFF", emboss=on, depress=on).serial = serial
        if on:
            for x in got["rows"]:
                paragraphs(box, context, f"{x['what']}: {release.WORDS[x['state']].lower()}. {x['said']}", ICONS[x["state"]], 3)
            r = box.row(align=True)
            r.operator("atlas.unit_pair", text="Its board…").serial = serial
            r.operator("atlas.unit_part", text="Its parts…").serial = serial
            if (new := next((x["name"] for x in _now["rows"] if x["state"] == "approved"), "")) and new != got["release"]:
                op = box.operator("atlas.unit_bring", text=f"It was brought up to release {new}…", translate=False, icon="FILE_REFRESH")
                op.serial, op.release = serial, new


# ---- buttons

class HasDesign:
    @classmethod
    def poll(cls, context):
        return S.design is not None


def _done(fn, said: str = "") -> set:
    """Do something that can be refused, and say so."""
    try:
        got = fn()
    except (CommandError, OSError) as e:
        S.say(str(e)[:1].upper() + str(e)[1:] + ".", True)
        return {"CANCELLED"}
    _now["looked"] = 0.0
    S.say(said or str(got))
    return {"FINISHED"}


class Named(HasDesign):
    """Something that somebody puts their name to. The name is remembered on this computer."""

    def ask(self, context, wide=420):
        self.by = settings().get("your_name", "")
        return context.window_manager.invoke_props_dialog(self, width=wide)

    def signed(self) -> str:
        if self.by.strip():
            remember(your_name=self.by.strip())
        return self.by


class ATLAS_OT_release_look(HasDesign, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.release_look", "What is still open?", {"INTERNAL"}
    run: IntProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return "Simulate and test again whatever the design has changed under, then check everything" if props.run else "Check everything a release needs. Nothing is changed or released"

    def execute(self, context):
        look(bool(self.run))
        return {"FINISHED"}


class ATLAS_OT_release_stop(HasDesign, bpy.types.Operator):
    """Stop. Nothing is released"""
    bl_idname, bl_label, bl_options = "atlas.release_stop", "Stop", {"INTERNAL"}

    def execute(self, context):
        stop()
        redraw()
        return {"FINISHED"}


class ATLAS_OT_release_make(Named, bpy.types.Operator):
    """Release the design as it is now: everything is checked, and all the files to make it are packed with the proof. It is refused while a check is open"""
    bl_idname, bl_label = "atlas.release_make", "Release the design"
    name: StringProperty(name="Name", description="Such as A, or 1.2", options={"SKIP_SAVE"})
    why: StringProperty(name="Why", description="What this release is for, or what is new in it", options={"SKIP_SAVE"})
    by: StringProperty(name="Your name")

    def invoke(self, context, event):
        if S.refused():
            return {"CANCELLED"}
        return self.ask(context)

    def draw(self, context):
        self.layout.activate_init = True
        for k in ("name", "why", "by"):
            self.layout.prop(self, k)

    def execute(self, context):
        if S.refused():
            return {"CANCELLED"}
        name = self.name

        def then(code, out, wrong):
            if code:
                return S.say(wrong, True)
            _now.update(picked=name, got=None)
            S.say(f"Release {name} is made. It has to be approved before anything is built from it.")
        _run(f"Releasing {name}…", ["make", str(S.now.root), f"--name={name}", f"--why={self.why}", f"--by={self.signed()}", "--json"], then)
        return {"FINISHED"}


class ATLAS_OT_release_pick(HasDesign, bpy.types.Operator):
    """Show this release"""
    bl_idname, bl_label, bl_options = "atlas.release_pick", "Show", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        _now["picked"] = "" if _now["picked"] == self.name else self.name
        redraw()
        return {"FINISHED"}


class ATLAS_OT_release_verify(HasDesign, bpy.types.Operator):
    """See whether every file is as it was released, and check the design in it again from its own evidence"""
    bl_idname, bl_label, bl_options = "atlas.release_verify", "Check the files", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        name = self.name
        _run(f"Checking release {name}…", ["verify", str(release.folder(S.now.root) / name), "--again"], lambda code, out, wrong: S.say(f"{name}: {wrong.splitlines()[0] if not out.strip() else out.splitlines()[0] if code else ' '.join(out.split())}", bool(code)))
        return {"FINISHED"}


class ATLAS_OT_release_decide(Named, bpy.types.Operator):
    bl_idname, bl_label = "atlas.release_decide", "Decide about a release"
    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    what: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    by: StringProperty(name="Your name")
    role: StringProperty(name="Your role", description="Such as electronics, or safety. You can leave it empty", options={"SKIP_SAVE"})
    note: StringProperty(name="Note", description="Why. Needed to turn a release down or take it back", options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return ASKED.get(props.what, ("", "Decide about a release"))[1]

    def invoke(self, context, event):
        return self.ask(context, 520)

    def draw(self, context):
        from .panels import paragraphs
        la = self.layout
        try:
            a = release.about(release.pick(S.now.root, self.name))
        except CommandError as e:
            return la.label(text=str(e), icon="ERROR")
        wide = 500 * context.preferences.system.ui_scale
        took = [r for r in a["rows"] if r["state"] == release.WAIVED]
        la.label(text=f"{ASKED[self.what][0]} release {self.name}, version {a['design']['version']}")
        paragraphs(la, context, f"{len(a['rows'])} checks, {len(took)} of them accepted, and {len(a['warnings'])} warnings. Read it before you decide.", wide=wide)
        for r in took[:6]:
            paragraphs(la, context, f"{r['what']}, accepted because: {r['accepted']['reason']}", "INFO", wide=wide)
        for x in a["gone"][:6]:
            paragraphs(la, context, f"No longer checked since release {a['before']['name']}: {x}", "ERROR", wide=wide)
        for x in a["remarks"]:
            paragraphs(la, context, x, "INFO", wide=wide)
        for k in ("by", "role", "note"):
            la.prop(self, k)

    def execute(self, context):
        if self.what not in ASKED:
            return {"CANCELLED"}
        said = {"waiting": "is still waiting for approval", "approved": "is approved", "rejected": "is turned down", "withdrawn": "is taken back"}
        return _done(lambda: f"Release {self.name} {said[release.decide(release.pick(S.now.root, self.name), self.what, self.signed(), self.note, self.role)]}.")


class ATLAS_OT_unit_build(Named, bpy.types.Operator):
    """Write down that one was built from this release, by its serial number"""
    bl_idname, bl_label = "atlas.unit_build", "A unit was built"
    release: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    serial: StringProperty(name="Serial number", options={"SKIP_SAVE"})
    by: StringProperty(name="Your name")
    note: StringProperty(name="Note", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        return self.ask(context)

    def execute(self, context):
        serial = self.serial.strip()
        got = _done(lambda: units.build(S.now.root, serial, self.release, self.signed(), self.note), f"Unit {serial} is written down.")
        if got == {"FINISHED"}:
            _now["unit"] = serial
        return got


class ATLAS_OT_unit_bring(Named, bpy.types.Operator):
    """Write down that this unit was changed into what a later release says"""
    bl_idname, bl_label = "atlas.unit_bring", "A unit was brought up to a later release"
    serial: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    release: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    by: StringProperty(name="Your name")
    note: StringProperty(name="Note", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        return self.ask(context, 520)

    def draw(self, context):
        from .panels import paragraphs
        la, wide = self.layout, 500 * context.preferences.system.ui_scale
        paragraphs(la, context, f"From now on unit {self.serial} has to be what release {self.release} says, with its program and its tests.", wide=wide)
        for x in changes.after(S.now.root, units.of(S.now.root, self.serial)["release"])[:8]:
            paragraphs(la, context, f"Change {x['number']}: {x['title']}. {'; '.join(x['items'][:4])}", "INFO", wide=wide)
        la.prop(self, "by")
        la.prop(self, "note")

    def execute(self, context):
        return _done(lambda: units.bring(S.now.root, self.serial, self.release, self.signed(), self.note), f"Unit {self.serial} is release {self.release} now. Put its program on it and test it again.")


class ATLAS_OT_unit_pick(HasDesign, bpy.types.Operator):
    """Show what is known of this unit"""
    bl_idname, bl_label, bl_options = "atlas.unit_pick", "Show", {"INTERNAL"}
    serial: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        _now["unit"] = "" if _now["unit"] == self.serial else self.serial
        redraw()
        return {"FINISHED"}


class ATLAS_OT_unit_pair(Named, bpy.types.Operator):
    """Say that the board on USB is the one in this unit. What is put on it and tested on it then counts for the unit"""
    bl_idname, bl_label = "atlas.unit_pair", "The board plugged in is in this unit"
    serial: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    by: StringProperty(name="Your name")

    def invoke(self, context, event):
        if bench.plug() is None:
            S.say(bench._now["trouble"] or "Plug the board in first, or choose one under Real board.", True)
            return {"CANCELLED"}
        return self.ask(context)

    def execute(self, context):
        plug, ref = bench.plug(), bench.ref()
        if plug is None:
            return {"CANCELLED"}
        return _done(lambda: units.pair(S.now.root, self.serial, ref, plug, self.signed()), f"{plug.called} is {ref} of unit {self.serial}. Put the program on it and run its code tests.")


class ATLAS_OT_unit_part(Named, bpy.types.Operator):
    """Write down what was really soldered in a place, such as an approved alternate, or its lot"""
    bl_idname, bl_label = "atlas.unit_part", "What is really in it"
    serial: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    ref: StringProperty(name="Place", description="Such as R1", options={"SKIP_SAVE"})
    mpn: StringProperty(name="Maker's part number", options={"SKIP_SAVE"})
    lot: StringProperty(name="Lot", options={"SKIP_SAVE"})
    why: StringProperty(name="Why", options={"SKIP_SAVE"})
    by: StringProperty(name="Your name")

    def invoke(self, context, event):
        return self.ask(context)

    def execute(self, context):
        return _done(lambda: units.fit(S.now.root, self.serial, self.ref.strip(), self.signed(), mpn=self.mpn, lot=self.lot, why=self.why), f"{self.ref} of unit {self.serial} is written down.")


CLASSES = [ATLAS_OT_release_look, ATLAS_OT_release_stop, ATLAS_OT_release_make, ATLAS_OT_release_pick, ATLAS_OT_release_verify, ATLAS_OT_release_decide, ATLAS_OT_unit_build, ATLAS_OT_unit_bring, ATLAS_OT_unit_pick, ATLAS_OT_unit_pair, ATLAS_OT_unit_part]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    stop()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
