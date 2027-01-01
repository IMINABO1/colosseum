"""The open design and everything worked out from it. Reloads when anyone, person or agent, changes the file."""
from __future__ import annotations

import atexit
import copy
import functools
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path

import bpy

from .. import alerts, reuse, view  # noqa: F401
from ..checker import Checker
from ..doc import FILE, CommandError, Design, OldVersion
from ..elec import analyses, arrange, board, circuit, spice  # noqa: F401
from ..mech import commands  # noqa: F401
from ..pad import Pad
from ..rules import Context, Finding, Report, check

VIEW_OF = {"AtlasSchematicTree": "schematic", "AtlasWiringTree": "wiring", "AtlasBoardTree": "board", "AtlasScopeTree": "scope", "AtlasChatTree": "chat", "AtlasLoomTree": "loom", "AtlasPadTree": "sketch"}


class State:
    def __init__(self):
        self.design: Design | None = None       # what is on screen: the design, or an old version of it
        self.now: Design | None = None          # the design itself
        self.pad: Pad | None = None             # the drawing board beside it
        self.ctx: Context | None = None
        self.report: Report | None = None
        self.alerts: list[alerts.Alert] = []    # what is wrong, one for each cause
        self.steps: list[int] = []      # the changes that can be undone, by the revision each made
        self._told_of: set | None = None        # the alerts there were at the last whole check, or None before the first
        self._opened = ("", "", ())     # the alert picked in the list, the finding in it, and what was selected then
        self.stale = True               # mechanical checks still running for the current revision
        self.version = 0                # bumps whenever the picture must be rebuilt
        self.drawings: dict[str, tuple] = {}
        self.selected: list[str] = []
        self.hover: str | None = None
        self.message = ("", False, 0.0)
        self.alarm = ("", True, 0.0)    # the last alert to appear, shown above the message
        self.pick: dict | None = None   # face picked in the 3D view
        self.first_connector: str | None = None
        self.hidden: list[str] = []
        self._seen = (0, "")
        self.listeners: list = []
        self._worker: threading.Thread | None = None
        self._result = None
        self._checker = Checker()
        atexit.register(self._checker.stop)
        self.apart: tuple | None = None     # the design's folder, and how it comes apart: what mech.apart.exploded takes
        self._apart = None
        self.scope: dict | None = None  # the last simulation, whoever ran it
        self._scope_at = 0
        self.scope_pane = None
        self.scope_span: tuple[float, float] | None = None      # the part of the graphs on screen, None for all of it
        self.scope_mouse: float | None = None
        self.simulating: threading.Thread | None = None
        self.arranging: threading.Thread | None = None
        self._arranged = None
        self._simulated = None
        self._told = None               # how far a simulation is, set by its thread
        self.progress = ""              # what the movement being worked out is up to
        self._process: subprocess.Popen | None = None

    @property
    def data(self):
        return self.design.data if self.design else None

    @property
    def looking(self):
        """The old version on screen, if there is one."""
        return getattr(self.design, "shown", None)

    @property
    def opts(self):
        return bpy.context.window_manager.atlas

    def say(self, text: str, error=False):
        self.message = (text, error, time.time())
        redraw()

    def open(self, root: str | Path):
        root = Path(root)
        if root.is_file():
            root = root.parent
        self.design, self.pad = Design(root), Pad(root)
        self.now = self.design
        view.hold(root, False)
        self.selected, self.pick, self.first_connector = [], None, None
        self._seen = (view.stamp(root), "")
        self.hidden = view.hidden(root, self.data)
        self._told_of, self._opened = None, ("", "", ())
        self.scope, self._scope_at, self._simulated = None, 0, None
        self._read_scope()
        remember(root)
        self.changed()

    def do(self, *cmds: dict, note="") -> list | None:
        """Apply commands as the user. A refusal is shown, never raised."""
        if self.design is None:
            self.say("Open or create a design first.", True)
            return None
        try:
            out = self.design.apply([dict(c) for c in cmds], "you", note)
        except CommandError as e:
            text = str(e)
            self.say(text.split("): ", 1)[1] if text.startswith("command ") and "): " in text else text, True)
            return None
        if self.design.unkept:
            self.say(f"Changed, but History couldn't keep this version: {self.design.unkept}", True)
        elif time.time() - self.message[2] > .5:
            self.say("")
        self.changed()
        return out

    def undo(self, redo=False):
        if self.design is None:
            return
        if self.refused():
            return
        note = self.design.redo() if redo else self.design.undo()
        self.say((("Redid: " if redo else "Undid: ") + note) if note else f"Nothing to {'redo' if redo else 'undo'}.")
        self.changed()

    def look(self, number: int):
        """Put a version on screen. The design stays as it is, and nothing can be changed until they go back or restore it."""
        now, v = self.now, self.now.version(number)
        self._put_up(OldVersion(now, v))
        self.say(f"This is version {number}. Your design hasn't changed.")

    def latest(self):
        if self.looking:
            self._put_up(self.now)
            self.say("")

    def restore(self, number: int):
        try:
            done = self.now.restore(number)
        except CommandError as e:
            return self.say(str(e), True)
        self._put_up(self.now)
        self.say(f"Your design is version {number} again. What you change next starts from here." if done else f"Your design is already the same as version {number}.")

    def _put_up(self, design: Design):
        from . import chips
        chips.keep()
        design.reload()
        self.design, self.pick, self.first_connector = design, None, None
        self.hidden = view.hidden(design.root, design.data)
        self.changed()

    def refused(self) -> bool:
        if self.looking:
            self.say(f"This is version {self.looking.number}, to look at only. Press Use this version or Back to now first.", True)
        return bool(self.looking)

    def changed(self):
        self.version += 1
        self.alarm = ("", True, 0.0)
        self.ctx = Context(self.design)
        self.stale = True
        self.selected = [t for t in self.selected if self.exists(t)]
        self.hidden = [c for c in self.hidden if self.exists(f"component:{c}")]
        try:
            self.report = check(self.design, ("elec", "board"), self.ctx)
        except Exception as e:
            traceback.print_exc()
            self.report = Report([], {}, {})
            self.say(f"The checks stopped: {e}", True)
        self._weigh("elec", self.report.findings)
        for fn in self.listeners:
            try:
                fn()
            except Exception:
                traceback.print_exc()
        self._start_mech()
        redraw()

    def _weigh(self, slot="", new=()):
        """Say since when what was just found is there, if that isn't known yet, and make the alerts anew."""
        if slot and not self.looking:
            try:
                alerts.date(self.design.root, self.data, new, slot)
            except Exception:
                traceback.print_exc()
        self.alerts = alerts.gather(self.report.findings, self.data)
        self.steps = self.design.steps()

    def _tell_new(self):
        """Say what the last change broke. The whole check can take minutes, so they may be doing something else by now."""
        now = {a.key for a in self.alerts if a.worst.severity == "error"}
        if self._told_of is not None and not self.looking:
            new = [a for a in self.alerts if a.key in now - self._told_of and a.since and a.worst.domain in ("mech", "chip", "code", "sim")]
            if new:
                self.alarm = (f"{new[0].head}. {alerts.in_words(new[0].since)}." + (f" And {len(new) - 1} more under Checks." if len(new) > 1 else ""), True, time.time())
                redraw()
        self._told_of = now

    @property
    def alert(self) -> tuple[alerts.Alert, Finding | None] | None:
        """The alert that is being shown in the model, and the one place of it if they picked one. Selecting something else ends it."""
        key, one, chosen = self._opened
        a = next((a for a in self.alerts if a.key == key), None)
        return (a, next((f for f in a.findings if f.key == one), None)) if a and chosen == tuple(self.selected) else None

    def undo_since(self, rev: int):
        if self.refused():
            return
        n = 0
        while (steps := self.design.steps()) and steps[-1] >= rev and self.design.undo():
            n += 1
        self.say(f"Undid {n} change{'s' * (n != 1)}. Redo brings {'them' if n != 1 else 'it'} back." if n else "That change was undone already.", not n)
        if n:
            self.changed()

    def simulate(self, then=lambda: None, kind="time", **ask):
        """Run ngspice in the background; tick() shows what it found."""
        if self.refused():
            return
        if self.simulating and self.simulating.is_alive():
            self.say("A simulation is still running.", True)
            return
        data, root = copy.deepcopy(self.data), self.design.root
        self.progress = "Working out the circuit…"
        self._simulate(root, lambda: spice.save(root, data, analyses.run(data, kind, **ask)), then)

    def move(self, then=lambda: None, **ask):
        """Work out how the assembly moves, in the background."""
        if self.refused():
            return
        if self.simulating and self.simulating.is_alive():
            self.say("A simulation is still running.", True)
            return
        from ..agent.providers import python_exe
        from ..mech import aside
        data, root = copy.deepcopy(self.data), self.design.root
        self.progress, self._process = "Getting ready…", aside.start(python_exe())

        def tell(text):
            self._told = text

        def run():
            if not aside.run(self._process, root, data, tell, **ask):
                raise CommandError("Stopped. The last result is still here.")

        self._simulate(root, run, then)

    def stop(self):
        """Give up on what is being worked out."""
        spice.stop()
        if self._process and self._process.poll() is None:
            self._process.stopped = True
            self._process.kill()

    def _simulate(self, root, run, then):
        def work():
            try:
                run()
                self._simulated = (root, None, then)
            except CommandError as e:
                self._simulated = (root, str(e), then)
            except Exception as e:
                traceback.print_exc()
                self._simulated = (root, f"The simulation stopped: {e}", then)

        self.say("Simulating…")
        self.simulating = threading.Thread(target=work, daemon=True)
        self.simulating.start()

    def arrange(self, refs: list[str]):
        """Work out a neater schematic in the background; tick() moves the parts."""
        if self.arranging and self.arranging.is_alive():
            return
        data, root, version = copy.deepcopy(self.data), self.design.root, self.version

        def work():
            try:
                self._arranged = (root, version, arrange.moves(data, refs or None), None)
            except Exception as e:
                traceback.print_exc()
                self._arranged = (root, version, [], str(e))

        self.say("Arranging…")
        self.arranging = threading.Thread(target=work, daemon=True)
        self.arranging.start()

    def _place(self):
        (root, version, moves, wrong), self._arranged = self._arranged, None
        if root != self.design.root:
            return
        if wrong:
            self.say(f"Couldn't arrange it: {wrong}", True)
        elif version != self.version:
            self.say("The circuit changed while it was being arranged. Press Arrange again.", True)
        elif not moves:
            self.say("This is already as neat as Colosseum can make it.")
        elif self.do(*moves, note="arrange") is not None:
            self.say("Arranged. Ctrl Z puts it back.")

    def _summary(self) -> str:
        if not self.scope or self.scope["kind"] != "motion":
            return "Simulated."
        return next((n for n in self.scope["notes"] if " hits " in n), "Simulated.")

    def _read_scope(self) -> bool:
        """Pick up a new simulation, from here or from the assistant."""
        try:
            at = (self.design.root / ".atlas" / spice.FILE).stat().st_mtime_ns
        except OSError:
            return False
        if at == self._scope_at:
            return False
        self._scope_at, self.scope, self.scope_span = at, spice.load(self.design.root), None
        self.drawings.pop("scope", None)
        if self.ctx and self.data["rules"].get("goals"):
            self.changed()
        return True

    def _start_mech(self):
        if self._worker and self._worker.is_alive():
            return
        from ..agent.providers import python_exe
        rev, data, root, watch = self.version, copy.deepcopy(self.data), self.design.root, not self.looking

        def tell(apart):
            self._apart = rev, apart

        def work():
            try:
                self._result = (rev, self._checker.run(python_exe(), data, tell, root, watch))
            except Exception as e:
                traceback.print_exc()
                self._result = (rev, Report([Finding("", "Checks could not run", f"The checks of parts and movement stopped: {e}", "This is a fault in Colosseum, not in your design. Any change to the design runs them again.", domain="mech")], {}, {}))

        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()

    def tick(self):
        if self.design is None:
            return
        if self._apart:
            (rev, apart), self._apart = self._apart, None
            if rev == self.version:
                self.apart = self.design.root, apart
                if self.opts.explode > 0:
                    for fn in self.listeners:
                        fn()
        if self._result:
            (rev, rep), self._result = self._result, None
            if rev == self.version:
                self.report.findings = sorted(self.report.findings + rep.findings, key=lambda f: (bool(f.waived), f.severity != "error", f.rule))
                self.report.ran.update(rep.ran)
                self.report.met = rep.met
                self.stale = False
                self._weigh()
                self._tell_new()
                for fn in self.listeners:
                    fn()
                redraw()
            else:
                self._start_mech()
        if self._told:
            text, self._told = self._told, None
            self.progress = text
            redraw()
        if self._arranged:
            self._place()
        if self._simulated:
            (root, wrong, then), self._simulated = self._simulated, None
            self.progress, self._told = "", None
            if root == self.design.root:
                self._read_scope()
                over = self.scope["over"] if self.scope and not wrong else []
                self.say(wrong or (over[0].partition(": ")[0].partition(", as far as")[0] if over else self._summary()), bool(wrong or over))
                if not wrong:
                    then()
        elif not (self.simulating and self.simulating.is_alive()) and self._read_scope():
            from .forms import working
            from .motion import play
            from .panels import show_scope
            who = "You" if working() else "The assistant"
            if self.scope and self.scope["kind"] == "motion":
                self.say(f"{who} simulated how it moves. It is on the Simulation tab.")
                play(asked=False)
            elif self.scope and self.scope["kind"] == "chip":
                from .chips import show
                self.say(f"{who} tested {self.scope['chip']}. It is on the Chip tab.")
                show(self.scope["chip"])
            else:
                self.say(f"{who} simulated the circuit.")
                show_scope(asked=False)
        try:
            if self.now.reload():
                last = self.now.history(1)
                if last and last[0]["author"] != "you":
                    self.say(f"{last[0]['author']}: {last[0]['note']}" + (". Press Back to now to see it." if self.looking else ""))
                if self.looking:
                    redraw()
                else:
                    self.changed()
            at, text = view.stamp(self.design.root), self.screen()
            was, self._seen = self._seen, (at, text)
            if at != was[0]:
                self.hidden = view.hidden(self.design.root, self.data)
                self._drop_hidden()
            if text != was[1]:
                view.save_screen(self.design.root, text)
        except (OSError, json.JSONDecodeError, CommandError):
            pass

    def screen(self) -> str:
        """What the person is looking at, in words for the assistant."""
        win = bpy.context.window or bpy.context.window_manager.windows[0]
        panels = ["model" if a.type == "VIEW_3D" else VIEW_OF.get(a.spaces.active.tree_type, "") for a in win.screen.areas if a.type in ("VIEW_3D", "NODE_EDITOR")]
        from . import chips, motion, pad
        fragments, playing = motion.on_screen()
        old = f"They are looking at version {self.looking.number} of {len(self.now.versions.log())} from History ({self.looking.title}), not at the design as it is now, which is what you read and change." if self.looking else ""
        from .. import drafts
        draft = f"You are working in the scratch copy {name}, while they see the real design." if (name := drafts.current(self.design.root)) else ""
        return view.describe(self.data, win.workspace.name, self.selected, self.pick, self.hidden, [p for p in panels if p in view.VIEWS], {**(fragments or {}), **pad.names()},
                             " ".join(t for t in (draft, old, playing or chips.on_screen() or pad.on_screen(), motion.saved()) if t))

    def show(self, hide=(), show=(), only=()):
        """Hide or show components in the 3D view. The design stays the same."""
        self.hidden = view.change(self.design.root, self.data, hide, show, only)
        self._drop_hidden()

    def _drop_hidden(self):
        self.choose(t for t in self.selected if t[10:] not in self.hidden or not t.startswith("component:"))

    def exists(self, tag: str) -> bool:
        kind, _, key = tag.partition(":")
        c, d = self.data["circuit"], self.data
        if kind in ("sketch", "option", "slider"):
            from .pad import exists
            return exists(kind, key)
        if kind == "thing":
            return key in (d.get("room") or {}).get("things", {})
        if kind == "fragment":
            from .motion import film
            return bool(got := film()) and key in got["pieces"]
        table = {"symbol": c["symbols"], "wire": c["wires"], "label": c["labels"], "junction": c["junctions"], "part": d["pcb"].get("placement", {}),
                 "component": d["assembly"]["components"], "solid": d["parts"], "joint": d["assembly"]["joints"]}.get(kind)
        if kind == "track":
            return key in d["pcb"].get("tracks", {}) or key in d["pcb"].get("vias", {})
        return table is None or key in table

    def select(self, tag: str | None, extend=False):
        if tag is None:
            self.choose(self.selected if extend else ())
        elif extend:
            self.choose([t for t in self.selected if t != tag] if tag in self.selected else [*self.selected, tag])
        else:
            self.choose([tag])

    def choose(self, tags):
        self.selected = list(dict.fromkeys(tags))
        if self.pick and f"component:{self.pick['component']}" not in self.selected:
            self.pick = None
        self.version += 1
        for fn in self.listeners:
            if getattr(fn, "on_select", False):
                fn()
        redraw()

    @property
    def active(self) -> tuple[str, str] | None:
        if not self.selected:
            return None
        k, _, v = self.selected[-1].partition(":")
        return k, v

    def drawing(self, view: str):
        o = self.opts
        if view == "sketch":
            from .pad import drawing
            return drawing()
        if view == "scope":
            key = (self.version, self.scope_pane, self.scope_span)
            if self.drawings.get(view, (None,))[0] != key:
                from ..draw import scope
                self.drawings[view] = (key, scope.draw(self.scope, self.data["name"], bool(self.scope) and spice.stale(self.data, self.scope), self.scope_pane, self.scope_span))
            return self.drawings[view][1]
        sel = tuple(self.selected) + tuple(f"part:{t[7:]}" for t in self.selected if t.startswith("symbol:")) + \
            tuple(f"symbol:{t[5:]}" for t in self.selected if t.startswith("part:"))
        key = (self.version, o.sheet_style, o.ansi, o.show_flow, o.show_values, o.layer_view)
        if self.drawings.get(view, (None,))[0] != key:
            from ..draw.views import draw_view
            kw = {"schematic": dict(style=o.sheet_style, ansi=o.ansi, flow=o.show_flow, volts=o.show_values), "wiring": dict(flow=o.show_flow, volts=o.show_values),
                  "board": dict(layers=None if o.layer_view == "both" else (o.layer_view,))}[view]
            self.drawings[view] = (key, draw_view(self.design, view, self.ctx, self.report, selected=sel, **kw))
        return self.drawings[view][1]


S = State()


def redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type in ("NODE_EDITOR", "VIEW_3D", "TEXT_EDITOR", "PROPERTIES", "TOPBAR", "STATUSBAR"):
                area.tag_redraw()


def view_of(context) -> str | None:
    sp = context.space_data
    return VIEW_OF.get(getattr(sp, "tree_type", "")) if sp and sp.type == "NODE_EDITOR" else None


def on_canvas(context, event) -> bool:
    """Whether the mouse is on the drawing or model itself, not on a header, a panel or another editor."""
    inside = lambda r: r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height
    return inside(context.region) and not any(inside(r) for r in context.area.regions if r.type != "WINDOW" and r.width > 1 and r.height > 1)


def while_shown(modal):
    """End a running tool once the view it began in has left the screen, as when someone switches tabs."""
    @functools.wraps(modal)
    def run(self, context, event):
        if context.region is None or not self.poll(context):
            self.leave(context)
            return {"CANCELLED"}
        return modal(self, context, event)
    return run


def _settings() -> Path:
    p = Path(bpy.utils.user_resource("CONFIG", create=True)) / "atlas.json"
    return p


def settings() -> dict:
    try:
        return json.loads(_settings().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def remember(root: Path | None = None, **extra):
    s = {**settings(), **extra}
    if root:
        r = str(Path(root).resolve())
        s["recent"] = [r, *[x for x in s.get("recent", []) if x != r]][:8]
    _settings().write_text(json.dumps(s, indent=1), encoding="utf-8")


def home() -> Path:
    return Path(os.environ.get("ATLAS_HOME") or Path.home() / "Documents" / "Atlas")


def start_project() -> Path:
    """The last design, or a copy of the example the first time."""
    if os.environ.get("ATLAS_PROJECT"):
        return Path(os.environ["ATLAS_PROJECT"])
    for r in settings().get("recent", []):
        if (Path(r) / FILE).exists():
            return Path(r)
    return example("solar_monitor")


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name: str) -> Path:
    """Your own copy of an example, made the first time you open it."""
    dst = home() / name
    if not (dst / FILE).exists():
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(EXAMPLES / name / FILE, dst / FILE)
    return dst
