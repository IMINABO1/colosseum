"""Will it work? A panel that tries a movement many times with other values for what nobody knows exactly, says how often it works, and plays the runs that failed."""
from __future__ import annotations

import copy
import threading
import time
import traceback

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from .. import goals, jobs, reality, trials
from ..agent.providers import python_exe
from ..doc import CommandError, Design
from ..mech import motion as physics
from . import motion
from .state import S, redraw

LOOK, LAST = .7, "\n"       # no movement can be called this
NOTHING = "hits() == 0"
_now: dict = {"root": None, "for": None, "stamp": None, "set": None, "plan": None, "job": 0, "begun": 0.0, "looked": 0.0, "seen": None, "play": None, "items": [], "working": None, "real": None, "real_for": None, "comparing": None}


# ---- running

def busy() -> bool:
    return bool(_now["begun"])


def start(args: dict, play: int | None = None, tool: str = "atlas_trials"):
    if busy():
        return S.say("The runs are still going.")
    root = S.design.root
    _now.update(begun=time.time(), job=0, play=play)
    redraw()

    def work():
        try:
            _now["job"] = jobs.start(root, tool, args, python=python_exe(), hand=True)
        except Exception as e:
            if not isinstance(e, CommandError):
                traceback.print_exc()
            _now["begun"] = 0.0
            S.say(f"The runs couldn't be started: {e}", True)
    threading.Thread(target=work, daemon=True).start()


def _same(r: dict, runs: int) -> dict:
    """What to ask for to go on with these runs."""
    s = r["set"]
    named = s["movement"] and s["movement"] in goals.named(S.design.root, s["ask"])
    return {**({"movement": s["movement"]} if named else {"settings": s["ask"]}), "runs": runs, "expect": [e for e, id in s["want"].items() if not id], "only_goals": s["only_goals"]}


def _last() -> dict | None:
    """The movement simulated last, on any version of the design."""
    film = physics.load(S.design.root)
    return film.get("ask") if film else None


# ---- following

def _read():
    """The newest set of runs, if it isn't the one on screen."""
    known = trials.every(S.design.root)
    rows = known[0] / "rows" if known else None
    stamp = (str(known[0]), rows.stat().st_mtime_ns if rows.is_dir() else 0, (known[0] / "aim.json").stat().st_mtime_ns) if known else None
    if stamp != _now["stamp"]:
        if stamp is None or _now["stamp"] is None or stamp[0] != _now["stamp"][0]:
            _now["seen"], _now["for"] = None, None
        _now["stamp"], _now["set"] = stamp, trials.standing(known[0]) if known else None
        redraw()


def _look_ahead():
    """Work out what would vary now, aside, because a large design takes a while."""
    if _now["working"] and _now["working"].is_alive() or _now["for"] == S.version:
        return
    root, version, data, r = S.design.root, S.version, copy.deepcopy(S.data), _now["set"]
    ask = r["set"]["ask"] if r else _last() or {}

    def work():
        try:
            d = Design.from_data(data)
            got = trials.plan(root, d, ask, [e for e, id in r["set"]["want"].items() if not id] if r else (), r["set"]["only_goals"] if r else False)
        except Exception as e:
            if not isinstance(e, CommandError):
                traceback.print_exc()
            got = {"wrong": str(e), "vary": [], "mark": ""}
        if S.design and S.design.root == root:
            _now.update({"plan": got, "for": version})
            redraw()
    _now["working"] = threading.Thread(target=work, daemon=True)
    _now["working"].start()


def _real_stamp() -> tuple:
    times = []
    for f in (S.design.root / ".atlas" / reality.FILE, trials.every(S.design.root)[0] / "lines"):
        times.append(f.stat().st_mtime_ns if f.exists() else 0)
    return S.version, _now["stamp"], *times


def _compare():
    """Lay what was really measured over the runs, aside, because it takes a second or two."""
    if _now["set"] is None or busy() or _now["comparing"] and _now["comparing"].is_alive() or (stamp := _real_stamp()) == _now["real_for"]:
        return
    root, data = S.design.root, copy.deepcopy(S.data)
    if not reality.given(root):
        _now.update(real=None, real_for=stamp)
        return redraw()

    def work():
        from ..draw.display import render_png
        from ..draw.spread import draw
        try:
            got = reality.compare(root, Design.from_data(data))
            if got["results"]:
                got["picture"] = root / ".atlas" / "real.png"
                new = got["picture"].with_name("real.new.png")
                render_png(draw(got["results"], data["name"]), new, width=1400)
                new.replace(got["picture"])         # the panel may be reading the old one
        except Exception as e:
            if not isinstance(e, CommandError):
                traceback.print_exc()
            got = {"refused": str(e)}
        if S.design and S.design.root == root:
            _now.update(real=got, real_for=stamp)
            redraw()
    _now["comparing"] = threading.Thread(target=work, daemon=True)
    _now["comparing"].start()


def _follow():
    j = next((j for j in jobs.every(_now["root"]) if j["id"] == _now["job"]), None)
    if j and j["state"] == "working":
        return
    play, _now["begun"], _now["play"], _now["for"] = _now["play"], 0.0, None, None
    if j is None or j["state"] == "failed":
        S.say(j["said"] if j else "The runs ended without an answer.", True)
    elif j["state"] == "stopped":
        S.say("Stopped. The runs that are done stay.")
    elif play is not None:
        S._read_scope()
        _now["seen"] = play
        motion.play()
    elif _now["set"]:
        S.say(trials.headline(_now["set"]) + ".", _now["set"]["good"] < _now["set"]["done"])
    redraw()


def tick():
    if S.design is None:
        return
    if _now["root"] != S.design.root:
        _now.update({"root": S.design.root, "for": None, "stamp": None, "set": None, "plan": None, "job": 0, "begun": 0.0, "seen": None, "play": None, "real": None, "real_for": None})
    if time.time() - _now["looked"] < LOOK or not (busy() or motion.here()):
        return
    _now["looked"] = time.time()
    _read()
    if _now["job"] and busy():
        _follow()
    if motion.here():
        _look_ahead()
        _compare()


def old() -> bool:
    """Whether the design, a goal or a range has changed since the last runs."""
    r, p = _now["set"], _now["plan"]
    return bool(r and p and p["mark"] != r["set"]["mark"])


# ---- buttons

class WithDesign:
    @classmethod
    def poll(cls, context):
        return S.design is not None


def _what(self, context):
    _now["items"] = [*((k, k, "") for k in motion.made_for()), *([(LAST, "The last one simulated", "")] if _last() else [])] or [(LAST, "Nothing simulated yet", "")]
    return _now["items"]


class ATLAS_OT_trials(WithDesign, bpy.types.Operator):
    """Run a movement many times, each with other values for grip, weights, charge and whatever else nobody knows exactly"""
    bl_idname, bl_label = "atlas.trials", "Try it many times"
    what: EnumProperty(name="What", items=_what, options={"SKIP_SAVE"})
    runs: IntProperty(name="Runs", description="More runs make the answer surer. You can add runs later", default=50, min=1, max=trials.MOST)
    clear: BoolProperty(name="It must not hit anything", description="A run fails if any part hits a wall or a thing in the room")
    must: StringProperty(name="It must", description="What has to hold, such as end('y(base)') > 900. Several with ; between them", options={"SKIP_SAVE"})
    only: BoolProperty(name="Only goals count", description="Otherwise a run also fails when something breaks, tips over, falls or goes over a limit")

    def invoke(self, context, event):
        if S.refused():
            return {"CANCELLED"}
        motion.learn()
        if not motion.made_for() and not _last():
            S.say("Simulate the movement once first. Then it can be tried many times.", True)
            return {"CANCELLED"}
        self.what = _what(self, context)[0][0]
        return context.window_manager.invoke_props_dialog(self, width=360, confirm_text="Run them")

    def _ask(self) -> dict:
        return motion._asked(self.what) if self.what != LAST else _last() or {}

    def draw(self, context):
        la = self.layout
        if len(_now["items"]) > 1:
            la.column().prop(self, "what", expand=True)
        la.prop(self, "runs")
        have = goals.about(S.design.root, S.data, "motion", {k: v for k, v in self._ask().items() if k != "show"})
        for expect, id in have.items():
            la.label(text=f"Goal {id}: {expect}", icon="CHECKMARK", translate=False)
        if S.data.get("room"):
            la.prop(self, "clear")
        la.prop(self, "must", placeholder="end('y(base)') > 900")
        la.prop(self, "only")

    def execute(self, context):
        expect = [s.strip() for s in self.must.split(";") if s.strip()] + [NOTHING] * bool(self.clear and S.data.get("room"))
        start({"settings": {k: v for k, v in self._ask().items() if v is not None and k != "show"}, "runs": self.runs, "expect": expect, "only_goals": self.only})
        return {"FINISHED"}


class ATLAS_OT_trials_more(WithDesign, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.trials_more", "More runs", {"INTERNAL"}
    runs: IntProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return "Run them again on the design as it is now" if old() else "Go on from the runs that are done, so that the answer gets surer"

    def execute(self, context):
        if S.refused() or not _now["set"]:
            return {"CANCELLED"}
        start(_same(_now["set"], self.runs))
        return {"FINISHED"}


class ATLAS_OT_trials_stop(WithDesign, bpy.types.Operator):
    """Stop here. The runs that are done stay"""
    bl_idname, bl_label, bl_options = "atlas.trials_stop", "Stop", {"INTERNAL"}

    def execute(self, context):
        if not _now["job"]:
            S.say("They are still starting. Try again in a moment.")
            return {"CANCELLED"}
        jobs.stop(_now["root"], _now["job"])
        return {"FINISHED"}


class ATLAS_OT_trial_show(WithDesign, bpy.types.Operator):
    """Play this run, with its graphs"""
    bl_idname, bl_label, bl_options = "atlas.trial_show", "Play this run", {"INTERNAL"}
    run: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        r = _now["set"]
        if r is None:
            return {"CANCELLED"}
        if r["set"]["print"] != physics.fingerprint(S.data):
            S.say("The design has changed since this run. Run them again first.", True)
            return {"CANCELLED"}
        if trials.show(S.design.root, S.data, r, self.run):
            S._read_scope()
            _now["seen"] = self.run
            motion.play()
            S.say("This is the design as drawn." if not self.run else f"This is run {self.run}.")
        elif not busy():
            S.say(f"Working out run {self.run} again. It plays when it is done.")
            start({"run": self.run}, play=self.run)
        return {"FINISHED"}


class ATLAS_MT_trials(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_trials", "Watch a run"

    def draw(self, context):
        if (r := _now["set"]) is None:
            return
        for x in [x for x in [r["drawn"], *trials.rows(r["folder"])[1:]] if x and "refused" not in x and (x["n"] in r["films"] or x["n"] <= 10)][:40]:
            text = "As drawn" if not x["n"] else f"Run {x['n']}"
            self.layout.operator("atlas.trial_show", text=text + (" works" if x["ok"] else f" fails: {x['wrong'][0][1][:60]}"), icon="CHECKMARK" if x["ok"] else "CANCEL", translate=False).run = x["n"]


class ATLAS_OT_trial_range(WithDesign, bpy.types.Operator):
    """Say between what this may lie"""
    bl_idname, bl_label = "atlas.trial_range", "How sure is it?"
    key: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    low: FloatProperty(name="Least", precision=4)
    high: FloatProperty(name="Most", precision=4, description="The same as the least keeps it fixed")
    why: StringProperty(name="How you know", description="Such as measured 5 of them")
    usual: BoolProperty(name="Go back to the usual range", options={"SKIP_SAVE"})

    def _of(self) -> dict | None:
        return next((u for u in (_now["plan"] or {}).get("vary", []) if u["key"] == self.key), None)

    def invoke(self, context, event):
        if (u := self._of()) is None:
            return {"CANCELLED"}
        self.low, self.high, self.why = u["low"], u["high"], u["why"] if u["own"] and u["why"] != "as you said" else ""
        return context.window_manager.invoke_props_dialog(self, width=340, title=u["label"][:1].upper() + u["label"][1:])

    def draw(self, context):
        la, u = self.layout, self._of()
        if u is None:
            return
        col = la.column()
        col.enabled = not self.usual
        col.label(text=f"In {'% of the usual' if u['unit'] == '%' and u['usual'] == 100 else u['unit'] or 'its own unit'}. Now {trials.between_words(u['unit'], u['low'], u['high'])}")
        col.prop(self, "low")
        col.prop(self, "high")
        col.prop(self, "why", placeholder=u["why"])
        if u["own"]:
            la.prop(self, "usual")

    def execute(self, context):
        if (u := self._of()) is None:
            return {"CANCELLED"}
        short = lambda v: float(f"{v:.6g}")
        if self.usual:
            S.do({"do": "set_range", "what": self.key}, note=f"usual range for {u['label']}")
        elif max(abs(self.low - u["low"]), abs(self.high - u["high"])) > 1e-5 * max(abs(u["low"]), abs(u["high"]), 1e-9) or self.why.strip():
            S.do({"do": "set_range", "what": self.key, "between": [short(self.low), short(self.high)], "why": self.why.strip()}, note=f"range of {u['label']}")
        return {"FINISHED"}


class ATLAS_OT_real_forget(WithDesign, bpy.types.Operator):
    """Forget this measurement. The recording's file stays"""
    bl_idname, bl_label, bl_options = "atlas.real_forget", "Forget this measurement?", {"INTERNAL"}
    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        try:
            reality.forget(S.design.root, self.name)
        except CommandError as e:
            S.say(str(e), True)
        return {"FINISHED"}


class ATLAS_OT_real_read(WithDesign, bpy.types.Operator):
    """Do the runs again to read this from them. They come out as they did"""
    bl_idname, bl_label, bl_options = "atlas.real_read", "Read it from the runs", {"INTERNAL"}

    def execute(self, context):
        start({}, tool="atlas_reality")
        return {"FINISHED"}


class ATLAS_OT_real_narrow(WithDesign, bpy.types.Operator):
    """Keep only the part of each range that agrees with what was measured. Undo takes it back"""
    bl_idname, bl_label = "atlas.real_narrow", "Narrow the ranges"

    @classmethod
    def poll(cls, context):
        return S.design is not None and bool((_now["real"] or {}).get("narrow"))

    def invoke(self, context, event):
        return {"CANCELLED"} if S.refused() else context.window_manager.invoke_props_dialog(self, width=420, confirm_text="Narrow them")

    def draw(self, context):
        from .panels import paragraphs
        wide = 420 * context.preferences.system.ui_scale
        for text in reality.changes(_now["real"]):
            paragraphs(self.layout, context, text + ".", "DOT", wide=wide)
        paragraphs(self.layout, context, "Later runs only take values from these. The reason is kept beside each range, and Undo takes it all back.", wide=wide)

    def execute(self, context):
        if S.refused():
            return {"CANCELLED"}
        if _now["real_for"] != _real_stamp():
            S.say("Something has changed since this was worked out. Look again in a moment.", True)
            return {"CANCELLED"}
        them = reality.commands(_now["real"])
        if S.do(*them, note="ranges narrowed to what was measured") is not None:
            S.say(f"{len(them)} range{'s' * (len(them) > 1)} narrowed. Run them again to see what is predicted now.")
        return {"FINISHED"}


# ---- the panel

class ATLAS_PT_trials(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_trials", "Will it work?", 1
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", motion.TAB

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == motion.TAB

    def draw(self, context):
        from .panels import paragraphs
        la, r = self.layout, _now["set"]
        la.operator_context = "INVOKE_DEFAULT"
        say = lambda where, text, icon="NONE": paragraphs(where, context, text, icon)
        if r is None and not busy():
            say(la, "One simulation rests on one guess for grip, weights and charge. This tries many, and says how often it works and what goes wrong first.")
        if busy():
            row = la.row().split(factor=.68)
            row.label(text=f"{r['done']} of {r['aim']} runs, {jobs.long(time.time() - _now['begun'])}" if r and _now["play"] is None and _now["stamp"][2] / 1e9 > _now["begun"] else f"Working for {jobs.long(time.time() - _now['begun'])}", icon="SORTTIME")
            row.operator("atlas.trials_stop", icon="CANCEL")
        else:
            if r:
                row = la.row(align=True)
                row.operator("atlas.trials_more", text="Run again" if old() else f"{min(50, trials.MOST - r['done'])} more runs", icon="PLAY").runs = max(r["aim"], 1) if old() else min(r["done"] + 50, trials.MOST)
                row.menu("ATLAS_MT_trials", text="", icon="FILE_MOVIE")
            la.operator("atlas.trials", text="Try something else…" if r else "Try it many times…", icon="PHYSICS")
        if r and (r["done"] or r["drawn"]):
            self._result(la, r, say)

    def _result(self, la, r, say):
        if old():
            say(la, "The design, a goal or a range has changed since these runs.", "SORTTIME")
        fine = r["good"] == r["done"]
        if r["done"]:
            col = la.column(align=True)
            col.alert = not fine
            say(col, trials.headline(r) + ".", "CHECKMARK" if fine else "ERROR")
            if not r["always"]:
                say(la, trials.doubt(r) + ".")
        if (d := r["drawn"]) and not d["ok"]:
            say(la, "Even as drawn it fails.", "ERROR")
        for text in r["always"][:3]:
            say(la, f"In every run: {text}", "ERROR")
        if r["always"]:
            say(la, f"Apart from that, it works in {r['apart']} of {r['done']} ({trials.percent(r['apart'] / r['done'])}). {trials.doubt(r)}.")
        if r["first"]:
            la.label(text="What else goes wrong first" if r["always"] else "What goes wrong first")
        for w in r["first"][:6]:
            box = la.box()
            row = box.row(align=True)
            row.label(text=f"In {w['count']} run{'s' * (w['count'] > 1)}, {trials.moment(w['at'])}")
            row.operator("atlas.trial_show", text="", icon="PLAY").run = w["run"]
            say(box, w["text"])
        if r["decides"]:
            la.label(text="What decides it")
            for d in r["decides"]:
                say(la, d["text"][:1].upper() + d["text"][1:] + ".", "DOT")
        for x in r["numbers"][:4]:
            say(la, trials.spread(x) + ".", "DOT")
        if r["lost"]:
            say(la, f"{len(r['lost'])} couldn't be worked out: {r['lost'][0]['refused'][:200]}", "ERROR")
        if _now["seen"] is not None:
            box = la.box()
            for line in trials.about(r, _now["seen"], 5):
                say(box, line.strip())
        if not r["set"]["want"]:
            say(la, "No goal is about this movement, so a run only fails when something breaks, tips, falls or goes over a limit.")
            la.operator("atlas.form", text="Say what it has to do…", icon="ADD").name = "add_goal"


class ATLAS_PT_trials_vary(bpy.types.Panel):
    bl_idname, bl_label, bl_parent_id = "ATLAS_PT_trials_vary", "What nobody knows exactly", "ATLAS_PT_trials"
    bl_space_type, bl_region_type, bl_category, bl_options = "VIEW_3D", "UI", motion.TAB, {"DEFAULT_CLOSED"}

    def draw(self, context):
        from .panels import paragraphs
        la, p = self.layout, _now["plan"]
        la.operator_context = "INVOKE_DEFAULT"
        if p is None:
            return la.label(text="Looking…")
        if p.get("wrong"):
            paragraphs(la, context, p["wrong"], "ERROR")
        paragraphs(la, context, "Each run takes another value from every range. Narrow a range with the pencil once you have measured.")
        col = la.column(align=True)
        for u in p["vary"]:
            if u["many"]:
                continue
            row = col.row(align=True)
            split = row.split(factor=.58)
            split.label(text=u["label"][:1].upper() + u["label"][1:], translate=False)
            split.label(text=trials.between_words(u["unit"], u["low"], u["high"]), translate=False)
            row.operator("atlas.trial_range", text="", icon="GREASEPENCIL", depress=u["own"]).key = u["key"]
        for why, them in trials.together(p["vary"]).items():
            paragraphs(la, context, f"{len(them)} values such as {them[0]['key']}, each by itself: {trials.share(them[0])}. {why[:1].upper() + why[1:]}.", "DOT")
        la.operator("atlas.form", text="Something else…", icon="ADD").name = "set_range"


class ATLAS_PT_trials_real(bpy.types.Panel):
    bl_idname, bl_label, bl_parent_id, bl_order = "ATLAS_PT_trials_real", "Real versus predicted", "ATLAS_PT_trials", 1
    bl_space_type, bl_region_type, bl_category, bl_options = "VIEW_3D", "UI", motion.TAB, {"DEFAULT_CLOSED"}

    def draw(self, context):
        from . import forms
        from .panels import paragraphs
        la, r = self.layout, _now["real"]
        la.operator_context = "INVOKE_DEFAULT"
        if _now["set"] is None:
            return paragraphs(la, context, "Try the movement many times first. Then do it with the real robot and see here whether that was predicted.")
        if r is None:
            paragraphs(la, context, "Drive the real robot, then give what you measured: a number, or a recording. This says whether it lies inside what the runs predicted, and what explains it if not.")
        elif "refused" in r:
            paragraphs(la, context, r["refused"][:1].upper() + r["refused"][1:] + ".", "ERROR")
        else:
            self._result(la, context, r, forms, paragraphs)
        la.operator("atlas.form", text="Give what you measured…", icon="ADD").name = "atlas_reality"

    def _result(self, la, context, r, forms, paragraphs):
        if (p := r.get("picture")) and p.is_file():
            key = f"{p}{p.stat().st_mtime_ns}"
            la.template_icon((forms.pictures.get(key) or forms.pictures.load(key, str(p), "IMAGE")).icon_id, scale=12)
            la.operator("wm.path_open", text="Open the picture", icon="IMAGE_DATA").filepath = str(p)
        for s in r["results"]:
            box = la.box()
            row = box.row(align=True)
            row.alert = s.inside == "outside"
            row.label(text=f"{s.name}: {reality.VERDICT[s.inside].lower()}", icon={"inside": "CHECKMARK", "outside": "ERROR"}.get(s.inside, "QUESTION"), translate=False)
            row.operator("atlas.real_forget", text="", icon="X", emboss=False).name = s.name
            for text in s.said:
                paragraphs(box, context, text)
        for name in [*r["wrong"], *r["other"], *(k for k in reality.given(S.design.root) if r["unread"] and k not in r["other"])]:
            row = la.row(align=True)
            row.label(text=f"{name}: not compared", icon="QUESTION", translate=False)
            row.operator("atlas.real_forget", text="", icon="X", emboss=False).name = name
        for text in reality.about(r):
            paragraphs(la, context, text, "DOT")
        if r["unread"]:
            la.operator("atlas.real_read", icon="FILE_REFRESH")
        if r["narrow"]:
            la.operator("atlas.real_narrow", text=f"Narrow {len(r['narrow'])} range{'s' * (len(r['narrow']) > 1)}…", icon="FULLSCREEN_EXIT")


CLASSES = [ATLAS_OT_trials, ATLAS_OT_trials_more, ATLAS_OT_trials_stop, ATLAS_OT_trial_show, ATLAS_OT_trial_range, ATLAS_OT_real_forget, ATLAS_OT_real_read, ATLAS_OT_real_narrow, ATLAS_MT_trials, ATLAS_PT_trials, ATLAS_PT_trials_real, ATLAS_PT_trials_vary]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
