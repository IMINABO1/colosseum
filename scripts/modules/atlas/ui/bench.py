"""The real board: which one is there, putting the design's program on it, watching what it prints and writing to it, and running the code tests on it."""
from __future__ import annotations

import os
import threading
import time
import traceback

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from .. import bench, code_tests, drives, jobs
from ..agent.providers import python_exe
from ..doc import CommandError
from ..mech import under
from ..elec import plugged, programs
from . import far, kits, motion, typed
from .state import S, redraw, view_of

KEY = "atlas_bench"
SHOWN = 10              # lines of what it prints on the panel
LOOK = .15
_now: dict = {}
_draw: list = []


def _fresh(root=None) -> dict:
    return {"root": root, "plugs": None, "ports": None, "looking": None, "trouble": "", "port": "", "ref": "", "speed": 0, "state": {"state": "ended", "said": "", "record": 0}, "record": None, "looked": 0.0, "begun": 0.0, "starting": False,
            "ask": None, "doing": None, "answered": 0, "beat": 0.0, "able": [], "unable": [], "boards": [], "on": {}, "drives": None, "for": None, "text": None}


_now.update(_fresh())


# ---- finding boards

def look():
    """Find out which boards are plugged in, aside, because the Arduino tools take a second or two."""
    if _now["looking"] and _now["looking"].is_alive():
        return
    now = _now["ports"] = plugged.ports()

    def work():
        try:
            got, trouble = plugged.found(), ""
            if not got:
                trouble = plugged.none_there() + "."
        except Exception as e:
            if not isinstance(e, CommandError):
                traceback.print_exc()
            got, trouble = [], f"{str(e)[:1].upper()}{str(e)[1:]}."
        if _now["ports"] == now:
            _now.update(plugs=got, trouble=trouble)
            _now["for"] = None
            redraw()
    _now["looking"] = threading.Thread(target=work, daemon=True)
    _now["looking"].start()


def plug():
    """The board that is chosen, or the only one."""
    have = plugs()
    return next((p for p in have if p.port == _now["port"]), have[0] if len(have) == 1 else None)


def plugs() -> list:
    """The boards that the chosen program could be for."""
    return [p for p in _now["plugs"] or [] if plugged.suits(_board(), p)]


def _board() -> dict | None:
    """What the chosen program is for."""
    return programs.board_of(S.ctx.ckt.devices.get(ref())) if ref() and S.ctx else None


def _far() -> bool:
    """Whether that is a computer on the network."""
    return (_board() or {}).get("language") == "python"


def ref() -> str:
    return _now["ref"] if _now["ref"] in _now["able"] else next(iter(_now["able"]), "")


def busy() -> bool:
    return _now["starting"] or _now["state"]["state"] != "ended"


def occupied() -> bool:
    """Whether it is doing something that listening or another upload would cut off."""
    return _now["starting"] or _now["state"]["state"] in ("starting", "compiling", "uploading", "testing", "driving")


def begin(job: dict, for_ask: dict | None = None):
    """Start with the board. for_ask: what the assistant is waiting for."""
    if occupied():
        return S.say("The board is still busy.")
    root, p = S.design.root, plug()
    _now.update(starting=True, begun=time.time(), doing=for_ask)
    job = {"speed": _now["speed"], **job, "port": job.get("port") or p.port, "key": p.key if p and job.get("port") in (None, "", p.port) else ""}
    redraw()

    def work():
        try:
            bench.start(root, job, python_exe(), os.getpid())
        except Exception as e:
            if not isinstance(e, CommandError):
                traceback.print_exc()
            S.say(f"The board couldn't be reached: {e}", True)
        _now["state"], _now["starting"] = bench.now(root), False
    threading.Thread(target=work, daemon=True).start()


def pass_on(do: str, **more) -> bool:
    try:
        bench.tell(S.design.root, do, **more)
        return True
    except CommandError as e:
        S.say(str(e)[:1].upper() + str(e)[1:] + ".", True)
        return False


# ---- following

def _follow():
    was, j = _now["state"], bench.now(S.design.root)
    _now["state"] = j
    if j.get("record") and (_now["record"] is None or _now["record"].n != j["record"]):
        _now["record"] = bench.Record(S.design.root, j["record"])
    if _now["record"] and _now["record"].more():
        _put_text()
        redraw()
    if (was["state"], was.get("wants"), was.get("test")) != (j["state"], j.get("wants"), j.get("test")):
        redraw()
        _now["for"] = None
        if j.get("wants"):
            S.say(f"The {'drive' if j.get('drives') else 'code test'} needs you: {j['wants']}. Then press Done.")
        if was["state"] in ("testing", "driving") and j["state"] != was["state"]:
            S.changed()     # a test that failed on the board is a problem of the design
        if j["state"] == "ended" and j.get("said") not in ("", "Stopped."):
            S.say(j["said"], j.get("wrong", False))
        elif j["state"] == "listening" and was["state"] in ("uploading", "testing"):
            S.say(j["said"] or f"The program of {j['ref']} is on {j.get('title') or 'the board'}.", j.get("wrong", False))


def _facts():
    """What only changes with the design or the boards."""
    if _now["for"] == S.version or S.ctx is None:
        return
    ckt = S.ctx.ckt
    _now["for"], _now["able"], _now["unable"] = S.version, bench.able(ckt), bench.unable(ckt)
    _now["boards"] = [board for r in programs.of(S.data) if (board := programs.board_of(ckt.devices.get(r)))]
    _now["drives"] = _driven() if drives.of(S.data) else None
    _now["on"] = {p.port: bench.on_it(S.design.root, S.data, p) for p in _now["plugs"] or []}
    redraw()


def _driven() -> dict:
    try:
        got = drives.standing(S.design)
        return {**got, "last": drives.verdict(S.design.root, got["rows"][-1]["n"]) if got["rows"] else None}
    except (CommandError, OSError, KeyError, ValueError) as e:
        traceback.print_exc()
        return {"said": f"The drives can't be read: {e}.", "rows": [], "last": None, "state": "none"}


def tick():
    if S.design is None:
        return
    if _now["root"] != S.design.root:
        if _now["root"] and bench.now(_now["root"])["state"] != "ended":
            root = _now["root"]
            threading.Thread(target=bench.stop, args=(root,), daemon=True).start()
        _now.update(_fresh(S.design.root))
        for t in [t for t in bpy.data.texts if t.get(KEY)]:
            bpy.data.texts.remove(t)
    if time.time() - _now["looked"] < LOOK:
        return
    _now["looked"] = time.time()
    _facts()
    if _now["able"] and plugged.ports() != _now["ports"]:
        look()
    if not _now["starting"]:
        _follow()
    _hear_assistant()


# ---- the assistant's questions

def _hear_assistant():
    a, was = bench.asking(S.design.root), _now["ask"]
    if a is None:
        if was:
            _now.update(ask=None, doing=None)
            redraw()
        return
    if _now["doing"] and _now["doing"]["at"] == a["at"]:
        return _finish(a)
    if was and was["at"] == a["at"] or a["at"] == _now["answered"]:
        return
    _now["ask"] = a
    if a["do"] in bench.FREE:
        return answer(True)
    bench.answer(S.design.root, a["at"], "seen")
    S.say("The assistant asks for your yes: " + bench.question(a))
    redraw()


def _finish(a: dict):
    """Tell the assistant once what it asked for is done."""
    j = _now["state"]
    if _now["starting"] or occupied() or time.time() - _now["begun"] < .5:
        if time.time() - _now["beat"] > 5:
            _now["beat"] = time.time()
            bench.answer(S.design.root, a["at"], "seen", going=True)
        return
    done = {"upload": f"The program of {a.get('ref')} is on the board and running.", "listen": "Listening.", "test": j.get("said") or ""}.get(a["do"], "Done.")
    bench.answer(S.design.root, a["at"], "done", j["said"] if j["state"] == "ended" else done)
    _now.update(ask=None, doing=None, answered=a["at"])


def answer(yes: bool):
    """What the person says to what the assistant asked."""
    a = _now["ask"]
    if a is None:
        return
    root = S.design.root
    _now.update(ask=None, answered=a["at"])
    redraw()
    if not yes:
        return bench.answer(root, a["at"], "no", "They said no. Don't ask again unless they bring it up.")
    if a["do"] in ("upload", "test", "listen", "drive"):
        if occupied():
            return bench.answer(root, a["at"], "no", "The board is busy with something they started.")
        for port in (a["port"], a.get("gauge_port") or a["port"]):
            if not any(p.port == port for p in _now["plugs"] or []):
                return bench.answer(root, a["at"], "no", f"There is no board on {port} any more.")
        bench.answer(root, a["at"], "seen", going=True)
        return begin({"ref": a["ref"], "port": a["port"], **({"drive": True, **{k: a[k] for k in ("gauge_port", "movement", "where", "purpose")}} if a["do"] == "drive" else {"upload": True} if a["do"] == "upload" else {"tests": a["names"]} if a["do"] == "test" else {"speed": a.get("speed") or 0})}, a)
    ok = pass_on(a["do"], **({"text": a["text"]} if a["do"] == "send" else {}))
    bench.answer(root, a["at"], "done", {"send": "Sent.", "restart": "Restarted.", "end": "Its program is being ended.", "stop": "Stopped listening."}[a["do"]] if ok else "Nothing is listening to the board. Listen first.")


# ---- the whole output as a text

def _put_text():
    t = next((t for t in bpy.data.texts if t.get(KEY)), None)
    if t is None:
        return
    r = _now["record"]
    if r is None:
        return
    had = _now["text"]
    whole = [x for x in r.rows if not x.open]
    if had is None or had[0] != (t.name, r.n) or had[1] > len(whole):
        typed.write(t, "")
        had = ((t.name, r.n), 0)
    if new := whole[had[1]:]:
        end = t.current_line_index >= len(t.lines) - 2
        at = t.current_line_index, t.current_character
        t.cursor_set(len(t.lines) - 1, character=len(t.lines[-1].body))
        t.write("".join(bench.said(x) + "\n" for x in new))
        if not end:
            t.cursor_set(at[0], character=at[1])
        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == "TEXT_EDITOR" and a.spaces.active.text == t:
                    if end:
                        a.spaces.active.top = max(len(t.lines) - a.spaces.active.visible_lines + 1, 0)
                    a.tag_redraw()
    _now["text"] = had[0], len(whole)


# ---- buttons

class WithDesign:
    @classmethod
    def poll(cls, context):
        return S.design is not None


class ATLAS_OT_board_look(WithDesign, bpy.types.Operator):
    """Look again which boards are plugged in by USB or can be reached over the network"""
    bl_idname, bl_label, bl_options = "atlas.board_look", "Look for boards", {"INTERNAL"}

    def execute(self, context):
        _now["plugs"] = None
        look()
        redraw()
        return {"FINISHED"}


class ATLAS_OT_board_pick(WithDesign, bpy.types.Operator):
    """Use this one"""
    bl_idname, bl_label, bl_options = "atlas.board_pick", "Use this board", {"INTERNAL"}
    port: StringProperty(options={"SKIP_SAVE"})
    ref: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        if self.port:
            _now["port"] = self.port
        if self.ref:
            _now["ref"] = self.ref
        redraw()
        return {"FINISHED"}


class Acts(WithDesign):
    """Something that changes the board, so it is confirmed first."""

    def _missing(self) -> str:
        if _now["plugs"] is None:
            return "Still looking which boards are there. Try again in a moment."
        if not ref():
            return f"Nothing in this design has a program for {plugged.ABLE}."
        if not plugs():
            return _nobody()
        if plug() is None:
            return "Several boards are there. Choose one first."
        if occupied():
            return "The board is still busy."
        try:
            plugged.meant(_board(), S.ctx.ckt.devices[ref()].title, plug())
        except CommandError as e:
            return str(e)[:1].upper() + str(e)[1:] + "."
        return ""

    def refuse(self) -> bool:
        if S.refused():
            return True
        if text := self._missing():
            S.say(text, True)
        return bool(text)

    def unknown(self) -> str:
        p = plug()
        return "" if p.fqbn or p.far and p.title else f"\nColosseum can't tell which board this is. Go on only if it is {plugged.way_of(_board(), S.ctx.ckt.devices[ref()].title).name}."


class ATLAS_OT_board_upload(Acts, bpy.types.Operator):
    """Put the program of this design on the real board. It asks first, because that replaces what is on it"""
    bl_idname, bl_label = "atlas.board_upload", "Put the program on it"

    def invoke(self, context, event):
        if self.refuse():
            return {"CANCELLED"}
        gone = "It ends the program that Colosseum put there before and takes its place.\nEverything else on the board stays." if plug().far else "It replaces the program that is on the board, which can't be brought back from here."
        return context.window_manager.invoke_confirm(self, event, title=f"Put the program of {ref()} on {plug().called}?", confirm_text="Replace the program", icon="WARNING",
                                                     message=f"{gone}\nIt starts at once, so motors and other things wired to it can move.{self.unknown()}")

    def execute(self, context):
        if self.refuse():
            return {"CANCELLED"}
        begin({"ref": ref(), "upload": True})
        return {"FINISHED"}


class ATLAS_OT_board_test(Acts, bpy.types.Operator):
    bl_idname, bl_label = "atlas.board_test", "Run code tests on the board"
    name: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def description(cls, context, props):
        return "Run this test on the real board" if props.name else "Run the code tests on the real board, and show what it did beside the simulation"

    def _missing(self) -> str:
        return super()._missing() or ("Code tests can't run on a Raspberry Pi or Jetson yet, because how long its program takes to start isn't known. Put the program on it and look at what it prints." if plug().far else "")

    def _split(self) -> tuple[list[str], list[str]]:
        """The tests that can be run on a board, and why the others can't."""
        can, cannot = [], []
        for name in [self.name] if self.name else code_tests.of(S.data):
            try:
                bench.fit(S.data, name, ref())
                can.append(name)
            except CommandError as e:
                cannot.append(f"{name} can't be run there: {e}")
        return can, cannot

    def invoke(self, context, event):
        if self.refuse():
            return {"CANCELLED"}
        can, cannot = self._split()
        if not can:
            S.say(cannot[0][:1].upper() + cannot[0][1:] + "." if cannot else "There are no code tests yet.", True)
            return {"CANCELLED"}
        others = "".join(f"\n{c[:150]}" for c in cannot[:4])
        return context.window_manager.invoke_confirm(self, event, title=f"Run {can[0] if len(can) == 1 else f'{len(can)} code tests'} on {plug().called}?", confirm_text="Replace the program and test", icon="WARNING",
                                                     message=f"The program of {ref()} first replaces what is on the board, which can't be brought back from here.\nWhat is wired to it can move. Stay near, because a test can ask you to press a switch.{self.unknown()}{others}")

    def execute(self, context):
        if self.refuse():
            return {"CANCELLED"}
        if not (can := self._split()[0]):
            return {"CANCELLED"}
        begin({"ref": ref(), "tests": can})
        return {"FINISHED"}


def _others(self, context):
    _others.kept = [(p.port, p.called[:1].upper() + p.called[1:], "") for p in _now["plugs"] or [] if not p.far]     # Blender needs the texts to stay
    return _others.kept or [("", "None", "")]


def _drivable(self, context):
    left = (_now["drives"] or {}).get("left", {})
    _drivable.kept = [(m, f"{m}, {k} more needed" if k else m, "") for m, k in sorted(left.items(), key=lambda x: -x[1])]
    return _drivable.kept or [("-", "None yet", "")]


_drivable.kept = []


def _say_drive(self, context):
    """What the dialog says of the chosen movement. It isn't kept on self, because that is only the dialog's values when Blender calls this."""
    try:
        plan = drives.ready(S.design, self.movement if self.movement != "-" else "")
    except CommandError as e:
        _say_drive.text = [f"{str(e)[:1].upper()}{str(e)[1:]}."]
        return
    _say_drive.text = [f"{plan['movement']}: {len(plan['goals'])} goal{'s' * (len(plan['goals']) != 1)} of simulation {plan['run']} will judge it.",
                 f"The programs of {plan['setup']['robot']} and {plan['setup']['gauge']} replace what is on the two boards, which can't be brought back from here.",
                 *([f"This one is driven {under.in_words(plan['under'])}. It says when to do that, and when to undo it."] if plan["under"] else []), *plan["beware"],
                 "It asks you to switch the battery on and starts only when you press Done. Stay within reach of its switch."]


class ATLAS_OT_drive_start(Acts, bpy.types.Operator):
    """Have the real robot drive by itself while the second board on it measures, and judge that by the goals of the movement"""
    bl_idname, bl_label = "atlas.drive_start", "Drive the real robot"
    movement: EnumProperty(name="Movement", items=_drivable, update=_say_drive, options={"SKIP_SAVE"})
    robot: EnumProperty(name="Board that drives", items=_others, options={"SKIP_SAVE"})
    gauge: EnumProperty(name="Board that measures", items=_others, options={"SKIP_SAVE"})
    where: StringProperty(name="Where", description="The place and floor, in a few words")
    fit: BoolProperty(name="Only to correct the model", description="This drive then never counts as a check of the design", options={"SKIP_SAVE"})

    def _plan(self) -> dict | None:
        try:
            if S.refused():
                return None
            if occupied():
                raise CommandError("the board is still busy")
            plan = drives.ready(S.design, self.movement if self.movement != "-" else "")
            if len(_others(self, None)) < 2:
                raise CommandError("plug in both boards of the robot by USB first")
            return plan
        except CommandError as e:
            S.say(str(e)[:1].upper() + str(e)[1:] + ".", True)
            return None

    def invoke(self, context, event):
        if self._plan() is None:
            return {"CANCELLED"}
        _say_drive(self, context)
        try:
            robot, other = drives.pair(S.design.root, S.data, _now["plugs"])
            self.robot, self.gauge = robot.port, other.port
        except CommandError:
            self.gauge = _others.kept[1][0]
        return context.window_manager.invoke_props_dialog(self, width=460, confirm_text="Replace the programs and drive")

    def draw(self, context):
        from .panels import paragraphs
        k = context.preferences.system.ui_scale
        for text in _say_drive.text:
            paragraphs(self.layout, context, text, wide=440 * k)
        for name in (*(["movement"] if len(_drivable.kept) > 1 else []), "robot", "gauge", "where", "fit"):
            self.layout.prop(self, name)
        if self.robot == self.gauge:
            row = self.layout.row()
            row.alert = True
            row.label(text="Choose two different boards", icon="ERROR")

    def execute(self, context):
        if (plan := self._plan()) is None:
            return {"CANCELLED"}
        if self.robot == self.gauge:
            S.say("The robot's board and the one that measures are two boards. Choose each.", True)
            return {"CANCELLED"}
        key = next((p.key for p in _now["plugs"] if p.port == self.gauge), "")
        begin({"ref": plan["setup"]["robot"], "port": self.robot, "drive": True, "movement": plan["movement"], "gauge_port": self.gauge, "gauge_key": key, "where": self.where, "purpose": "fit" if self.fit else "check"})
        return {"FINISHED"}


class ATLAS_OT_drive_hand(WithDesign, bpy.types.Operator):
    """Say what you measured by hand after a drive"""
    bl_idname, bl_label = "atlas.drive_hand", "Measured by hand"
    drive: IntProperty(options={"SKIP_SAVE", "HIDDEN"})
    tape: BoolProperty(name="Measured with a tape", options={"SKIP_SAVE"})
    went: FloatProperty(name="Went (mm)", description="In a straight line from where it started to where it stands", min=0, options={"SKIP_SAVE"})
    aside: FloatProperty(name="Aside, to the left (mm)", description="How far it stands beside the line it was aimed along. To the right is negative", options={"SKIP_SAVE"})
    error: FloatProperty(name="Exact to (mm)", min=.5, default=drives.TAPE, options={"SKIP_SAVE"})
    touched: EnumProperty(name="It touched", items=[("unsaid", "Not said", ""), ("no", "Nothing", ""), ("yes", "Something", "")], options={"SKIP_SAVE"})
    meter: BoolProperty(name="Measured the battery with a multimeter", options={"SKIP_SAVE"})
    battery: FloatProperty(name="Battery, motors at rest (V)", min=0, options={"SKIP_SAVE"})
    battery_error: FloatProperty(name="Exact to (V)", min=.001, default=.05, options={"SKIP_SAVE"})

    def invoke(self, context, event):
        h = drives.load(S.design.root, self.drive)["hand"]
        self.drive = drives.load(S.design.root, self.drive)["n"]
        self.tape, self.went, self.aside, self.error = "went" in h, h.get("went", 0), h.get("aside", 0), h.get("error", drives.TAPE)
        self.meter, self.battery, self.battery_error = "battery" in h, h.get("battery", 0), h.get("battery_error", .05)
        self.touched = {None: "unsaid", True: "yes", False: "no"}[h.get("touched")]
        return context.window_manager.invoke_props_dialog(self, width=360, confirm_text="Keep")

    def draw(self, context):
        for on, names in ((None, ("tape",)), ("tape", ("went", "aside", "error")), (None, ("touched", "meter")), ("meter", ("battery", "battery_error"))):
            col = self.layout.column()
            col.enabled = on is None or getattr(self, on)
            for name in names:
                col.prop(self, name)

    def execute(self, context):
        tape, meter = (lambda v: v if self.tape else None), (lambda v: v if self.meter else None)
        try:
            drives.by_hand(S.design.root, self.drive, tape(self.went), tape(self.aside), tape(self.error), {"unsaid": None, "yes": True, "no": False}[self.touched], meter(self.battery), meter(self.battery_error))
        except CommandError as e:
            S.say(str(e)[:1].upper() + str(e)[1:] + ".", True)
            return {"CANCELLED"}
        _now["for"] = None
        S.changed()
        return {"FINISHED"}


class ATLAS_OT_drive_look(WithDesign, bpy.types.Operator):
    """Show what was measured in this drive beside what was predicted"""
    bl_idname, bl_label, bl_options = "atlas.drive_look", "A real drive", {"INTERNAL"}
    drive: IntProperty(options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        self.lines = drives.in_words(drives.verdict(S.design.root, self.drive))
        return context.window_manager.invoke_popup(self, width=640)

    def draw(self, context):
        from .panels import paragraphs
        k = context.preferences.system.ui_scale
        for text in self.lines:
            paragraphs(self.layout, context, text.strip(), "DOT" if text.startswith("  ") else "NONE", wide=620 * k)

    def execute(self, context):
        return {"FINISHED"}


class ATLAS_OT_drive_learn(WithDesign, bpy.types.Operator):
    """Give this drive to Real versus predicted, which finds the values that explain it"""
    bl_idname, bl_label = "atlas.drive_learn", "Correct the model with it"
    drive: IntProperty(options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event, title=f"Correct the model with drive {self.drive}?", confirm_text="Correct the model", message="From then on it doesn't count as a check of the design any more, and that can't be undone.")

    def execute(self, context):
        try:
            said = drives.learn(S.design.root, S.design, self.drive)
        except CommandError as e:
            S.say(str(e)[:1].upper() + str(e)[1:] + ".", True)
            return {"CANCELLED"}
        S.say(said[-1] if said else "Real versus predicted has this drive already.")
        _now["for"] = None
        S.changed()
        return {"FINISHED"}


class ATLAS_OT_board_listen(WithDesign, bpy.types.Operator):
    """Show what the board prints. Its program keeps running"""
    bl_idname, bl_label, bl_options = "atlas.board_listen", "Listen", {"INTERNAL"}

    def execute(self, context):
        if plug() is None:
            S.say(_nobody() if not plugs() else "Choose a board first.", True)
            return {"CANCELLED"}
        begin({"ref": ref()})
        return {"FINISHED"}


class ATLAS_OT_board_stop(WithDesign, bpy.types.Operator):
    """Stop, and let go of the board, so that other programs can use it. An upload is finished first"""
    bl_idname, bl_label, bl_options = "atlas.board_stop", "Stop", {"INTERNAL"}

    def execute(self, context):
        pass_on("stop")
        return {"FINISHED"}


class ATLAS_OT_board_restart(WithDesign, bpy.types.Operator):
    """Restart the board, as its reset button does. What is wired to it can move"""
    bl_idname, bl_label, bl_options = "atlas.board_restart", "Restart", {"INTERNAL"}

    def execute(self, context):
        pass_on("restart")
        return {"FINISHED"}


class ATLAS_OT_board_end(WithDesign, bpy.types.Operator):
    """End the program that runs on the board. Motors and other things that it steers are let go"""
    bl_idname, bl_label, bl_options = "atlas.board_end", "End its program", {"INTERNAL"}

    def execute(self, context):
        pass_on("end")
        return {"FINISHED"}


class ATLAS_OT_board_speed(WithDesign, bpy.types.Operator):
    """How fast the board prints. It must be the same as in Serial.begin of its program"""
    bl_idname, bl_label, bl_options = "atlas.board_speed", "Speed", {"INTERNAL"}
    baud: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        _now["speed"] = self.baud
        if _now["state"]["state"] == "listening" and (baud := self.baud or _own()):
            pass_on("speed", speed=baud)
        redraw()
        return {"FINISHED"}


def _nobody() -> str:
    """Why there is no board for the chosen program."""
    return plugged.FAR + "." if _far() else _now["trouble"] or plugged.none_there() + "."


def _own() -> int | None:
    return plugged.speed_of(programs.of(S.data).get(ref(), {}))


class ATLAS_MT_board_speed(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_board_speed", "Speed"

    def draw(self, context):
        for baud in (0, *plugged.SPEEDS):
            text = f"{baud} baud" if baud else f"As in the program, {_own()} baud" if _own() else "As in the program"
            self.layout.operator("atlas.board_speed", text=text, icon="CHECKMARK" if baud == _now["speed"] else "BLANK1").baud = baud


class ATLAS_OT_board_send(WithDesign, bpy.types.Operator):
    """Send this to the board's serial port"""
    bl_idname, bl_label = "atlas.board_send", "Send to the board"
    text: StringProperty(name="Send", options={"SKIP_SAVE"})
    end: EnumProperty(name="End with", items=[("n", "New line", "End it with a new line, as most programs expect"), ("rn", "Return and new line", "End it with both"), ("no", "Nothing", "Send only what you typed")])

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, confirm_text="Send")

    def execute(self, context):
        pass_on("send", text=self.text + {"n": "\n", "rn": "\r\n", "no": ""}[self.end])
        return {"FINISHED"}


class ATLAS_OT_board_hands(WithDesign, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.board_hands", "Done", {"INTERNAL"}
    said: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return "It is done, so it can go on" if props.said == "yes" else "It can't be done. It ends here"

    def execute(self, context):
        pass_on("done", said=self.said)
        return {"FINISHED"}


class ATLAS_OT_board_answer(WithDesign, bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.board_answer", "Answer the assistant", {"INTERNAL"}
    yes: IntProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return "Let it, this once" if props.yes else "Don't let it"

    def execute(self, context):
        answer(bool(self.yes))
        return {"FINISHED"}


class ATLAS_OT_board_output(WithDesign, bpy.types.Operator):
    """Open all it printed in a window of its own, which goes on while it prints"""
    bl_idname, bl_label, bl_options = "atlas.board_output", "Whole output", {"INTERNAL"}
    record: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        r = bench.record(S.design.root, self.record) if self.record else _now["record"] or bench.record(S.design.root)
        if r is None:
            S.say("Nothing has been printed yet.")
            return {"CANCELLED"}
        _now["record"], _now["text"] = r, None
        t = next((t for t in bpy.data.texts if t.get(KEY)), None) or bpy.data.texts.new("Board output")
        t[KEY] = "output"
        _put_text()
        typed.show(context, t, KEY)
        return {"FINISHED"}


class ATLAS_MT_board_records(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_board_records", "Earlier output"

    def draw(self, context):
        for n in reversed(bench.records(S.design.root)):
            r = bench.record(S.design.root, n)
            when = time.strftime("%d %b %H:%M", time.localtime(r.about.get("begun", 0)))
            lines = sum(x.kind == "got" for x in r.rows)
            self.layout.operator("atlas.board_output", text=f"{when}, {r.about.get('board', '')}, {lines} line{'s' * (lines != 1)}", translate=False).record = n


class ATLAS_OT_test_beside(WithDesign, bpy.types.Operator):
    """Show for each check what the simulation and the real board said"""
    bl_idname, bl_label = "atlas.test_beside", "Simulation and board"
    name: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=720)

    def draw(self, context):
        from . import tests
        from .panels import paragraphs
        la, r = self.layout, next((r for r in tests._now["rows"] if r["name"] == self.name), None)
        la.label(text=f"Code test {self.name}", icon="EXPERIMENTAL", translate=False)
        if r is None or "asks" not in r:
            return
        k = context.preferences.system.ui_scale
        old = [w for w, on in (("the simulation", r["state"] == "old"), ("the board", (r["board"] or {}).get("state") == "old")) if on]
        if old:
            la.label(text=f"The design has changed since {' and '.join(old)} ran it.", icon="SORTTIME")
        head = la.row()
        for text in ("Check", "In simulation", f"On {r['board']['on']}" if r["board"] else "On the board"):
            head.label(text=text, translate=False)
        for line, text, here, there in code_tests.beside(r):
            row = la.box().row()
            for ok, said in ((None, f"Line {line}, {text}"), here, there):
                col = row.column()
                col.alert = ok is False
                paragraphs(col, context, said, "NONE" if said.startswith("Line") else {True: "CHECKMARK", False: "CANCEL", None: "BLANK1"}[ok], wide=235 * k)
        for note in (r["board"] or {}).get("notes", []):
            paragraphs(la, context, note, wide=700 * k)
        if (r["board"] or {}).get("wrong"):
            paragraphs(la, context, f"On the board it couldn't be run, because {r['board']['wrong']}.", "ERROR", wide=700 * k)

    def execute(self, context):
        return {"FINISHED"}


# ---- the panel

def question(la, context, wide=None):
    """What the assistant wants to do with the board, if it waits for an answer."""
    from .panels import paragraphs
    if (a := _now["ask"]) is None:
        return
    box = la.box()
    paragraphs(box, context, f"The assistant asks: {bench.question(a)}", "QUESTION", wide=wide)
    row = box.row()
    row.operator("atlas.board_answer", text="Yes", icon="CHECKMARK").yes = 1
    row.operator("atlas.board_answer", text="No", icon="X").yes = 0


def _drives(la, context, wide):
    """How the real robot stands, and its last drives."""
    from .panels import paragraphs
    if (got := _now["drives"]) is None:
        return
    box = la.box()
    paragraphs(box, context, got["said"], {"proven": "CHECKMARK", "failed": "ERROR"}.get(got["state"], "AUTO"), wide=wide)
    for x in reversed(got["rows"][-4:]):
        row = box.row(align=True)
        came = {"passed": "passed", "failed": "failed", "unsure": "not settled", "unusable": "can't be judged"}[x["came"]]
        more = "older design" if x["old"] else "for the model" if x["purpose"] == "fit" else "stand-in" if x["why_not"] else ""
        name = f"{x['movement']}, " if len(got.get("left", {})) > 1 else ""
        row.operator("atlas.drive_look", text=f"{x['n']}: {name}{came}{', ' + more if more else ''}", icon={"passed": "CHECKMARK", "failed": "CANCEL"}.get(x["came"], "QUESTION"), translate=False).drive = x["n"]
        row.operator("atlas.drive_hand", text="", icon="DRIVER_DISTANCE").drive = x["n"]
        if not x["old"] and x["purpose"] == "check" and x["came"] != "unusable":
            row.operator("atlas.drive_learn", text="", icon="MOD_PHYSICS").drive = x["n"]
    col = box.column()
    col.enabled = not occupied()
    col.operator("atlas.drive_start", text="Drive the real robot…", icon="AUTO")


def drawn(la, context, wide=None):
    from .panels import paragraphs
    say = lambda where, text, icon="NONE": paragraphs(where, context, text, icon, wide=wide)
    j, p = _now["state"], plug()
    la.operator_context = "INVOKE_DEFAULT"
    question(la, context, wide)
    kits.needed(la, context, _now["boards"], wide)
    for text in _now["unable"]:
        say(la, text, "INFO")
    if not _now["able"]:
        if not _now["unable"]:
            say(la, f"Write a program for {plugged.ABLE} in this design first. Then it can be put on a real one here.")
        return
    if _now["plugs"] is None:
        la.label(text="Looking for boards…", icon="SORTTIME")
    elif not _far() and not plugs():
        say(la, _nobody(), "INFO")
    for x in plugs():
        row = la.row(align=True)
        row.operator("atlas.board_pick", text=x.called[:1].upper() + x.called[1:], icon="RADIOBUT_ON" if x == p else "RADIOBUT_OFF", emboss=False, translate=False).port = x.port
        if x == p:
            row.operator("atlas.board_look", text="", icon="FILE_REFRESH")
            if x.far:
                row.operator("atlas.board_forget", text="", icon="X").port = x.port
            known = _now["on"].get(x.port) if x.title or x.far else x.words()
            if known and j["state"] not in ("compiling", "uploading"):
                say(la, known + ".")
    if _far() and _now["plugs"] is not None:
        far.away(la, {x.port for x in plugs()})
        far.meet(la, context, wide)
    if not p:
        la.operator("atlas.board_look", text="Look again", icon="FILE_REFRESH")
    if len(_now["able"]) > 1:
        row = la.row(align=True)
        row.label(text="Its program")
        for r in _now["able"]:
            row.operator("atlas.board_pick", text=r, depress=r == ref(), translate=False).ref = r
    if busy():
        if not j.get("wants"):
            say(la, bench.headline(j) + ".", "SORTTIME" if j["state"] != "listening" else "PLAY")
        if j.get("wants"):
            box = la.box()
            say(box, f"{j['wants']}. Then press Done.", "VIEW_PAN")
            row = box.row()
            row.operator("atlas.board_hands", text="Done", icon="CHECKMARK").said = "yes"
            row.operator("atlas.board_hands", text="I can't", icon="X").said = "no"
    elif j.get("wrong"):
        col = la.column()
        col.alert = True
        say(col, j["said"], "ERROR")
    col = la.column()
    col.enabled = p is not None and not occupied()
    col.operator("atlas.board_upload", text=f"Put the program of {ref()} on it…", icon="EXPORT")
    if code_tests.of(S.data) and not _far():
        col.operator("atlas.board_test", text="Run code tests on it…", icon="EXPERIMENTAL")
    _drives(la, context, wide)
    row = la.row(align=True)
    if busy():
        row.operator("atlas.board_stop", text="Stop listening" if j.get("far") else "Stop", icon="CANCEL")
        sub = (la if j.get("far") else row).row(align=True)
        sub.enabled = j["state"] == "listening"
        sub.operator("atlas.board_restart", icon="LOOP_BACK")
        if j.get("far"):
            sub.operator("atlas.board_end", text="End", icon="SNAP_FACE")
        sub.operator("atlas.board_send", text="Send…", icon="CONSOLE")
    else:
        sub = row.row(align=True)
        sub.enabled = p is not None
        sub.operator("atlas.board_listen", icon="PLAY")
    now = j.get("speed") if j["state"] == "listening" else _now["speed"] or _own()
    if not _far():
        if busy():
            row = la.row(align=True)
        row.menu("ATLAS_MT_board_speed", text=f"{now} baud" if now else "Speed")
    if r := _now["record"]:
        box = la.box()
        if not r.rows:
            box.label(text="Nothing printed yet")
        col = box.column(align=True)
        col.scale_y = .8
        k = context.preferences.system.ui_scale
        most = max(18, int(((wide or context.region.width) - 60 * k) / (6.6 * k)))
        for x in r.rows[-SHOWN:]:
            text = x.text if x.kind == "note" else f"{x.t:.2f}  {'> ' if x.kind == 'sent' else ''}{x.text}"
            col.label(text=text if len(text) <= most else text[:most - 1] + "…", icon="INFO" if x.kind == "note" else "NONE", translate=False)
    if bench.records(S.design.root):
        row = la.row(align=True)
        row.operator("atlas.board_output", icon="TEXT")
        row.menu("ATLAS_MT_board_records", text="Earlier")


class ATLAS_PT_board(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_board", "Real board", 2
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", motion.TAB

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == motion.TAB

    def draw(self, context):
        drawn(self.layout, context)


class ATLAS_PT_board_2d(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_board_2d", "Real board", 2
    bl_space_type, bl_region_type, bl_category = "NODE_EDITOR", "UI", "Checks"

    @classmethod
    def poll(cls, context):
        return S.design is not None and view_of(context) in ("schematic", "wiring")

    def draw(self, context):
        drawn(self.layout, context)


class ATLAS_PT_board_popup(bpy.types.Panel):
    bl_idname, bl_label = "ATLAS_PT_board_popup", "Real board"
    bl_space_type, bl_region_type, bl_options, bl_ui_units_x = "TOPBAR", "HEADER", {"INSTANCED"}, 20

    def draw(self, context):
        drawn(self.layout, context, self.bl_ui_units_x * 20 * context.preferences.system.ui_scale)


def _header(self, context):
    if typed.of(context, KEY) is None or S.design is None:
        return _draw[0][1](self, context)
    la, j, r = self.layout, _now["state"], _now["record"]
    la.template_header()
    la.menu("ATLAS_MT_board_records", text=f"{r.about.get('board', 'Board')}, {time.strftime('%d %b %H:%M', time.localtime(r.about.get('begun', 0)))}" if r else "Board output")
    la.operator_context = "INVOKE_DEFAULT"
    if busy():
        if j["state"] != "listening":
            la.label(text=bench.headline(j))
        la.operator("atlas.board_stop", icon="CANCEL")
        row = la.row(align=True)
        row.enabled = j["state"] == "listening"
        row.operator("atlas.board_restart", icon="LOOP_BACK")
        if j.get("far"):
            row.operator("atlas.board_end", icon="SNAP_FACE")
        row.operator("atlas.board_send", text="Send…", icon="CONSOLE")
    else:
        la.operator("atlas.board_listen", icon="PLAY")
    now = j.get("speed") if j["state"] == "listening" else _now["speed"] or _own()
    if not _far():
        la.menu("ATLAS_MT_board_speed", text=f"{now} baud" if now else "Speed")


CLASSES = [ATLAS_OT_drive_start, ATLAS_OT_drive_hand, ATLAS_OT_drive_look, ATLAS_OT_drive_learn, ATLAS_OT_board_look, ATLAS_OT_board_pick, ATLAS_OT_board_upload, ATLAS_OT_board_test, ATLAS_OT_board_listen, ATLAS_OT_board_stop, ATLAS_OT_board_restart, ATLAS_OT_board_end, ATLAS_OT_board_speed, ATLAS_MT_board_speed, ATLAS_OT_board_send,
           ATLAS_OT_board_hands, ATLAS_OT_board_answer, ATLAS_OT_board_output, ATLAS_MT_board_records, ATLAS_OT_test_beside, ATLAS_PT_board, ATLAS_PT_board_2d, ATLAS_PT_board_popup]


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
