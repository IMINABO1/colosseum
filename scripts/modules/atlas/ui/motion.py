"""Simulating how the assembly moves, playing it on its own tab, and the surroundings it moves in."""
from __future__ import annotations

import atexit
import bisect
import re
import time

import blf
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from mathutils import Matrix, Quaternion, Vector

from ..doc import CommandError
from ..elec.library import fmt, in_words, parse_value
from ..mech import motion, moves
from ..mech.commands import _members
from ..mech.model import MATERIALS
from ..mech.surroundings import DEFAULT, MEDIA, PLACES, SURFACES, edits, fluid, surroundings
from . import allow, room, scene
from .edit3d import framing
from .state import S, on_canvas, redraw, view_of, while_shown

TAB = "Simulation"
_keys: list = []
HOLD = 3.0      # seconds the last frame stays before it starts again
SPEEDS = ((.001, "1000× slower"), (.01, "100× slower"), (.05, "20× slower"), (.1, "10× slower"), (.25, "4× slower"), (.5, "Half speed"), (1, "Real speed"), (2, "2× faster"), (5, "5× faster"), (10, "10× faster"))
VIEWS = [("follow", "Follow", "Keep one thing in the middle, then show where every piece ended up"), ("all", "All pieces", "Keep every piece in view"), ("still", "Still", "Leave the view alone")]
_play = {"on": False, "paused": True, "now": 0.0, "clock": 0.0, "film": None, "read": 0, "shown": None, "seen": None, "shift": Vector(), "far": False, "target": None, "wide": None, "near": 1.0, "room": 1.0, "lumps": {}}


def film() -> dict | None:
    """The last simulation of this design's movement, unless the design has changed since."""
    if S.design is None:
        return None
    try:
        at = (S.design.root / ".atlas" / motion.FILE).stat().st_mtime_ns
    except OSError:
        return None
    if (at, S.design.root) != _play["read"]:
        _play["read"], _play["film"] = (at, S.design.root), motion.load(S.design.root)
    got = _play["film"]
    return got if got and got["design"] == _mark() else None


_marked = [None, ""]


def _mark() -> str:
    key = (S.design.root, S.version)
    if _marked[0] != key:
        _marked[:] = [key, motion.fingerprint(S.data)]
    return _marked[1]


def here() -> bool:
    return any(w.workspace.name == TAB for w in bpy.context.window_manager.windows)


def play(asked=True):
    """Play from the start, on the tab for it. What nobody here asked for doesn't take them off the tab they are on."""
    if film() is None:
        return S.say("Nothing to play yet. Press Simulate.", True)
    win = bpy.context.window or bpy.context.window_manager.windows[0]
    if asked and win.workspace.name != TAB and TAB in bpy.data.workspaces:
        win.workspace = bpy.data.workspaces[TAB]
    _closer(1.0)
    _play.update(paused=False, now=0.0, clock=time.time(), target=None)


def show(name="") -> str:
    """Play a movement for the assistant, or the last simulation. Says what the person sees now."""
    learn()
    if name and name not in made_for():
        return f"Nothing plays: {name} isn't on the list for this design."
    if name and not ready(name):
        if S.simulating and S.simulating.is_alive():
            return "Nothing plays: another simulation is still running."
        S.move(play, **_asked(name))
        return f"{name} is being simulated again, because the design or a slider changed. It plays on the Simulation tab when it is done."
    if film() is None:
        return "Nothing plays: the design changed since the last simulation. Run it again."
    play()
    return f"{name or 'The last simulation'} is playing on the Simulation tab."


def saved() -> str:
    """For the assistant: the movements the person can play."""
    learn()
    return f"Saved on the Simulation tab, to play for them: {', '.join(made_for())}." if made_for() else ""


def playing() -> bool:
    return _play["on"] and not _play["paused"]


def toggle():
    """Play on from this moment, or hold it."""
    got = film()
    if not _play["on"] or got is None:
        return play()
    _play["paused"] = not _play["paused"]
    if not _play["paused"] and _play["now"] >= got["at"][-1]:
        _play["now"] = 0.0
    redraw()


def get_time(_) -> float:
    return _play["now"]


def set_time(_, value):
    if (got := film()) and _play["on"]:
        _play["paused"], _play["now"] = True, min(max(value, 0.0), got["at"][-1])


def touched(self, context):
    redraw()


def _picked() -> str | None:
    """The fragment that was selected last."""
    kind, k = S.active or ("", "")
    got = film() if kind == "fragment" else None
    return k if got and k in got["pieces"] else None


def get_name(_) -> str:
    k = _picked()
    return film()["pieces"][k]["name"] if k else ""


def set_name(_, value):
    k, got = _picked(), film()
    if not k:
        return
    try:
        motion.rename(S.design.root, S.data, got["pieces"][k]["name"], value)
    except (CommandError, OSError) as e:
        return S.say(str(e), True)
    # The film on screen is the same one but for the name, so it plays on.
    got["pieces"][k]["name"] = value.strip()
    _play["read"] = (S.design.root / ".atlas" / motion.FILE).stat().st_mtime_ns, S.design.root
    redraw()


def linked() -> bool:
    """Whether the graphs show the movement that is on screen."""
    got = film()
    return bool(got and S.scope and S.scope["kind"] == "motion" and abs(S.scope["x"]["high"] - got["at"][-1]) < .01)


def playhead(drawing) -> float | None:
    """The moment on screen, if the graphs show it too."""
    return min(_play["now"], film()["at"][-1]) if getattr(drawing, "axis", None) and _play["on"] and linked() else None


def on_screen() -> tuple[dict, str]:
    """For the assistant: what each selected fragment is, and the moment of the simulation that is shown."""
    got = film()
    if got is None:
        return {}, ""
    mine = {t[9:] for t in S.selected if t.startswith("fragment:")}
    words = {f"fragment:{x['id']}": "fragment " + motion.in_short(x) for x in motion.fragments(got) if x["id"] in mine} if mine else {}
    words |= {f"fragment:{k}": f"fragment {got['pieces'][k]['name']}, which broke again later" for k in mine if f"fragment:{k}" not in words}
    if not _play["on"]:
        return words, ""
    end = fmt(got["at"][-1], "s")
    return words, f"The simulation is {'playing' if playing() else 'held at ' + fmt(min(_play['now'], got['at'][-1]), 's')}, of {end} in all."


def visit(k: str) -> str:
    """Take them to a fragment, where it ended up."""
    got = film()
    win = bpy.context.window or bpy.context.window_manager.windows[0]
    if win.workspace.name != TAB:
        win.workspace = bpy.data.workspaces[TAB]
    _play.update(paused=True, now=got["at"][-1])
    gone = got["frames"].get(k, [None])[-1] is None
    if gone:
        _play["now"] = got["pieces"][k]["from"]
    _watch(k)
    return f"Selected {got['pieces'][k]['name']} on the {TAB} tab, zoomed in to it and paused {'where it broke off, because it broke again later' if gone else 'at the end'}."


def _watch(k: str | None):
    _play["target"] = k
    _closer(_size(film(), k) if k else 1.0)
    S.opts.play_view = "follow"
    redraw()


def review(self, context):
    """The way of watching was changed."""
    _widen(None)
    if self.play_view == "still":
        _follow(None)


def _follow(to: Vector | None):
    """Shift the view by how far the part has gone from where it is in the design. None takes the shift away."""
    want = to or Vector()
    shift, _play["shift"] = want - _play["shift"], want
    if shift.length > 1e-6:
        for a in scene.views_of(TAB):
            a.spaces.active.region_3d.view_location += shift


def _widen(spots: list[Vector] | None, size=0.0):
    """Zoom out until all of these are in view. None goes back to how it was."""
    areas = scene.views_of(TAB)
    if spots is None:
        for a, (at, far) in zip(areas, _play["wide"] or ()):
            rv = a.spaces.active.region_3d
            rv.view_location, rv.view_distance = at, far
        _play["wide"] = None
        return
    if _play["wide"] is None:
        _play["wide"] = [(rv.view_location.copy(), rv.view_distance) for rv in (a.spaces.active.region_3d for a in areas)]
    edge = Vector((size, size, size)) / 2
    for a in areas:
        rv = a.spaces.active.region_3d
        rv.view_location, rv.view_distance = _fit(a, [p + d for p in spots for d in (edge, -edge)], rv.view_rotation)


def _fit(area, pts, turn) -> tuple[Vector, float]:
    """Where to look, and from how far, so that all of these are clear of the words, the buttons and the side panel."""
    at, far = framing(area, pts, turn)
    region = next(r for r in area.regions if r.type == "WINDOW")
    side, k = next((r.width for r in area.regions if r.type == "UI"), 0), bpy.context.preferences.system.ui_scale
    # Half the longer side of the view is 36 mm on Blender's 72 mm viewport film.
    pixels = max(region.width, region.height) / 2 * area.spaces.active.lens / 36
    lo, hi = Vector((75 * k, 75 * k)), Vector((max(region.width - side - 95 * k, 175 * k), max(region.height - 110 * k, 175 * k)))
    lo, hi, back = lo - Vector((region.width, region.height)) / 2, hi - Vector((region.width, region.height)) / 2, turn.inverted()
    for _ in range(12):
        seen = [back @ (p - at) for p in pts]
        far = max(far, 1.2 * max(q.z for q in seen))
        flat = [q.xy * pixels / (far - q.z) for q in seen]
        a, b = (Vector((f(q.x for q in flat), f(q.y for q in flat))) for f in (min, max))
        at = at + turn @ (((a + b) - (lo + hi)) / 2 * far / pixels).to_3d()
        far *= max((b.x - a.x) / (hi.x - lo.x), (b.y - a.y) / (hi.y - lo.y), .5)
    return at, max(far, 10)


def _size(got, k) -> float:
    """How much of the view a piece needs, against the whole thing."""
    if k not in got["pieces"]:
        return 1.0
    return min(max(3 * float(np.ptp(got["pieces"][k]["v"], 0).max()) / _play["size"], .15), 1.0)


def spread(self, context):
    """Exploded it needs more room."""
    scene.moved_slider("play_explode")
    _closer(_play["near"])


def _closer(near: float):
    room = near * (1 + S.opts.play_explode)
    more, _play["room"], _play["near"] = room / _play["room"], room, near
    for a in scene.views_of(TAB):
        a.spaces.active.region_3d.view_distance *= more
    if _play["wide"]:
        _play["wide"] = [(at, far * more) for at, far in _play["wide"]]


def leave():
    """Put the model back for the other tabs."""
    _widen(None)
    _follow(None)
    scene.pose(None)
    scene.crumbs(None)
    _play.update(on=False, shown=None, lumps={})


def tick():
    """On the Simulation tab, put the parts where they are at this moment."""
    learn()
    got = film() if here() and scene.views_of(TAB) else None
    if got is None:
        if _play["on"]:
            leave()
        room.follow(None) if here() and scene.views_of(TAB) else room.leave()
        return
    if not _play["on"]:
        _play.update(on=True, clock=time.time())
    if _play["shown"] is not got:
        if _play["seen"] not in (None, got):
            _closer(1.0)
            _play.update(now=0.0, target=None)
        _play["shown"] = _play["seen"] = got
        scene.crumbs(got)
        f = got["follow"]
        path = [Vector(p[:3]) for p in f["path"]] if f else []
        # Small movements are easier to judge from a view that stays still.
        _play["size"] = max((max(c.shape.bounding_box().size) for c in scene.model().components.values()), default=1)
        _play["far"] = bool(f) and max((p - Vector(f["home"])).length for p in path) > .8 * _play["size"]
        _play["middles"] = {k: Vector(np.mean(piece["v"], 0)) for k, piece in got["pieces"].items()}
        _play["middles"].update({k: Vector(scene.middle_of(k)) for k in scene.model().components})
    at, end, clock = got["at"], got["at"][-1], time.time()
    if not _play["paused"]:
        _play["now"] += (clock - _play["clock"]) * S.opts.play_speed
        if _play["now"] > end + HOLD * S.opts.play_speed:
            _play["now"] = 0.0
    _play["clock"] = clock
    now = min(_play["now"], end)
    k = min(max(bisect.bisect_right(at, now) - 1, 0), len(at) - 1)
    n = k + 1 if k + 1 < len(at) and at[k + 1] not in got["drops_at"] else k
    part = (now - at[k]) / (at[n] - at[k]) if at[n] > at[k] else 0.0
    where = {c: _between(f[k], f[n], part) for c, f in got["frames"].items()}
    bends = {b["id"]: b for b in got.get("bends", ()) if b["t"] <= now}
    room.follow(got, k, n, part)
    if now != _play.get("drawn"):
        _play["drawn"] = now
        for win in bpy.context.window_manager.windows:
            for a in win.screen.areas:
                if a.type == "NODE_EDITOR" and a.spaces.active.tree_type == "AtlasScopeTree":
                    a.tag_redraw()
    f = got["follow"]
    if not f:
        scene.pose(where, bends)
        return scene.moment(now, None, [])
    spot = [a + (b - a) * part for a, b in zip(f["path"][k], f["path"][n])]
    middle = Vector(spot[:3])
    lumps = _play["lumps"] = _lumps(got, now, where, middle)
    scene.pose(_apart(got, where, middle, now) if S.opts.play_explode else where, bends)
    k = _play["target"]
    target = where[k] @ _play["middles"][k] if where.get(k) else middle
    resting = not _play["paused"] and _play["now"] > end and lumps and _play["target"] is None
    if S.opts.play_view == "all" or S.opts.play_view == "follow" and resting:
        _widen([middle, *(at for _, _, at, _ in lumps.values())], _play["size"])
    elif S.opts.play_view == "follow":
        _widen(None)
        if _play["far"] or _play["target"]:
            _follow(target - Vector(f["home"]))
    scene.moment(now, middle, _words(got, now, spot), [(at, f"{c.partition(' (')[0]}, {far}", trail) for c, far, at, trail in lumps.values()])


def _lumps(got, now, where, middle) -> dict:
    """What has come off: {id: (what, how far, where it is, its way so far)}. What came off in an earlier drop has no way."""
    begun = max(t for t in got["drops_at"] if t <= now + 1e-9)
    out = {}
    for k, (t, lead) in got["loose"].items():
        if k != lead or t > now or where.get(k) is None:
            continue
        spot = where[k] @ _play["middles"][k]
        far = (spot - middle).length
        drop = f" (drop {bisect.bisect_right(got['drops_at'], t)})" if len(got["drops_at"]) > 1 else ""
        out[k] = (_called(got, k) + drop, fmt(far / 1000, "m"), spot, _trail(got, k, now, spot) if t >= begun else [])
    return out


def _called(got, k) -> str:
    return got["pieces"][k]["name"] if k in got["pieces"] else k


def _trail(got, k, now, spot) -> list[Vector]:
    trails = _play.setdefault("trails", {})
    if trails.get("film") is not got:
        trails.clear()
        trails["film"] = got
    if k not in trails:
        first = bisect.bisect_left(got["at"], got["loose"][k][0])
        rows = []
        for t, f in zip(got["at"][first:], got["frames"][k][first:]):
            p = _between(f, None, 0) @ _play["middles"][k] if f else None
            if p is not None and (not rows or (p - rows[-1][1]).length > .15 * _play["size"]):
                rows.append((t, p))
        trails[k] = rows
    return [p for t, p in trails[k] if t <= now] + [spot]


def _apart(got, where, middle, now) -> dict:
    """This moment, exploded: every part along the way it comes off, and the pieces of a broken one away from each other."""
    amount, name = S.opts.play_explode, got["follow"]["part"]
    lead = name if where.get(name) is not None else max((k for k, p in got["pieces"].items() if p["of"] == name and where.get(k) is not None), key=lambda k: got["pieces"][k]["mm3"], default=None)
    if lead is None:
        return where
    parts, ways, only = scene.model().components, scene.ways("play_explode"), scene.taken("play_explode")
    home = scene.matrix(parts[name].loc)
    turn = (where[lead].to_quaternion() @ home.to_quaternion().inverted())
    out = {}
    for k, at in where.items():
        c = got["pieces"][k]["of"] if k in got["pieces"] else k
        if at is None or only and not {k, c} & only:
            out[k] = at
            continue
        way = turn @ Vector(map(float, ways.get(c, (0, 0, 0))))
        if k != c:
            way += turn @ (scene.matrix(parts[c].loc).to_quaternion() @ (_play["middles"][k] - _play["middles"][c])) * .7
        if k in got["loose"] and got["loose"][k][0] <= now:
            # What already lies somewhere else stays there.
            gone = (at @ _play["middles"][k] - middle).length / (1.5 * _play["size"])
            way *= max(1 - gone, 0)
        out[k] = Matrix.Translation(way * amount) @ at
    return out


def _between(a, b, part: float) -> Matrix | None:
    if a is None:
        return None
    turn = lambda f: Quaternion((f[6], *f[3:6]))
    if b is None or part <= 0:
        return Matrix.LocRotScale(Vector(a[:3]), turn(a), None)
    return Matrix.LocRotScale(Vector(a[:3]).lerp(Vector(b[:3]), part), turn(a).slerp(turn(b), part), None)


def _words(got, now, here) -> list[str]:
    """What the 3D view says: the time, how high and how fast, then what has given way so far."""
    starts = got["drops_at"]
    n = max(bisect.bisect_right(starts, now), 1)
    head = f"Drop {n} of {len(starts)}   " if len(starts) > 1 else ""
    head += fmt(now - starts[n - 1], "s")
    if got["floor"]:
        head += f"   {fmt(max(here[3], 0) / 1000, 'm')} up"
    head += f"   {fmt(here[4], 'm/s') if here[4] > .005 else 'at rest'}"
    drop = lambda t: f"Drop {bisect.bisect_right(starts, t)}: " if len(starts) > 1 else ""
    return [head, *[drop(t) + text for t, text in got["captions"] if t <= now][-4:]]


class ATLAS_OT_rewind(bpy.types.Operator):
    """Go back to the start"""
    bl_idname, bl_label, bl_options = "atlas.rewind", "Back to the start", {"INTERNAL"}

    def execute(self, context):
        _play.update(now=0.0, paused=True)
        redraw()
        return {"FINISHED"}


class ATLAS_OT_watch(bpy.types.Operator):
    """Go to this piece and follow it"""
    bl_idname, bl_label, bl_options = "atlas.watch", "Watch", {"INTERNAL"}
    id: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        got = film()
        if self.id and got:
            _play["now"] = max(_play["now"], got["loose"].get(self.id, (0,))[0], got["pieces"].get(self.id, {}).get("from", 0))
            S.choose([scene.tag({"atlas_piece": self.id})])
        elif not self.id:
            S.choose(())
        _watch(self.id or None)
        return {"FINISHED"}


class ATLAS_OT_scrub(bpy.types.Operator):
    """Go to this moment of the simulation"""
    bl_idname, bl_label, bl_options = "atlas.scrub", "Move through time", {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return S.design is not None and view_of(context) == "scope" and context.workspace.name == TAB and _play["on"] and linked()

    def leave(self, context):
        _play["paused"] = self.paused

    def invoke(self, context, event):
        if not on_canvas(context, event):
            return {"PASS_THROUGH"}
        self.paused = _play["paused"]
        self._to(context, event)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _to(self, context, event):
        from .edit2d import view_for
        x = view_for(context.area).to_unit(context.region, event.mouse_region_x, event.mouse_region_y)[0]
        set_time(None, S.drawing("scope").axis.value(x))

    @while_shown
    def modal(self, context, event):
        if event.type == "MOUSEMOVE":
            self._to(context, event)
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE" or event.type == "ESC":
            self.leave(context)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class ATLAS_OT_stop(bpy.types.Operator):
    """Give up on this one. The last result stays"""
    bl_idname, bl_label, bl_options = "atlas.stop", "Stop", {"INTERNAL"}

    def execute(self, context):
        S.stop()
        return {"FINISHED"}


class ATLAS_OT_speed(bpy.types.Operator):
    """Play at this speed"""
    bl_idname, bl_label, bl_options = "atlas.speed", "Speed", {"INTERNAL"}
    speed: FloatProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        S.opts.play_speed = self.speed
        redraw()
        return {"FINISHED"}


class ATLAS_MT_speed(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_speed", "Speed"

    def draw(self, context):
        for v, name in SPEEDS:
            self.layout.operator("atlas.speed", text=name).speed = v
        self.layout.separator()
        self.layout.prop(S.opts, "play_speed", text="Any other")


class ATLAS_OT_play(bpy.types.Operator):
    """Play it, or hold this moment"""
    bl_idname, bl_label, bl_options = "atlas.play", "Play", {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == TAB and view_of(context) != "chat"

    def execute(self, context):
        toggle()
        return {"FINISHED"}


_moves = {"read": None, "all": {}, "items": [], "keys": {}}
FREE = "\n"       # no movement can be called this


def made_for() -> dict[str, dict]:
    """The movements this design is made for that its parts can still do."""
    return {k: m for k, m in _moves["all"].items() if moves.usable(S.data, m)} if S.design else {}


def learn():
    """Pick up the movements the assistant kept, and give each control a slider."""
    if S.design is None:
        return
    try:
        at = (S.design.root / ".atlas" / moves.FILE).stat().st_mtime_ns
    except OSError:
        at = 0
    if _moves["read"] == (at, S.design.root):
        return
    _moves.update(read=(at, S.design.root), all=moves.load(S.design.root) if at else {}, keys={})
    wm = bpy.context.window_manager
    for n, (name, m) in enumerate(_moves["all"].items()):
        for i, c in enumerate(m["controls"]):
            key = f"atlas_move_{n}_{i}"
            wm[key] = float(c["value"])
            wm.id_properties_ui(key).update(min=c["least"], max=c["most"], soft_min=c["least"], soft_max=c["most"], default=float(c["value"]), precision=1, description="Right-click to go back to where it was")
            _moves["keys"][name, i] = key
    redraw()


def sliders(layout, name):
    wm = bpy.context.window_manager
    col = layout.column(align=True)
    for i, c in enumerate(_moves["all"][name]["controls"]):
        if key := _moves["keys"].get((name, i)):
            col.prop(wm, f'["{key}"]', text=f"{c['label']} ({c['unit']})", slider=True)


def _asked(name) -> dict:
    """What to simulate for this movement, with its sliders where they are."""
    m, wm = _moves["all"][name], bpy.context.window_manager
    return moves.adjusted(m, [wm[_moves["keys"][name, i]] for i in range(len(m["controls"]))])


def ready(name) -> bool:
    """Whether the last simulation is this movement, with its sliders where they are."""
    got = film()
    return bool(got and got.get("ask")) and moves.same(got["ask"], _asked(name))


def _what(self, context):
    _moves["items"] = [(k, k, "") for k in made_for()] + [(FREE, "Something else", "Drop it, let go of it or move one joint")]
    return _moves["items"]


def _motors() -> list[str]:
    return [k for k, j in S.data["assembly"]["joints"].items() if j.get("torque_nm") or j.get("force_n")]


def _to_limit(self, context):
    """Start from the furthest the joint can go."""
    lim = S.data["assembly"]["joints"].get(self.joint, {}).get("limits")
    if lim and all(isinstance(v, (int, float)) for v in lim):
        self.goal = max(lim, key=abs) if abs(lim[0]) != abs(lim[1]) else lim[1]


class ATLAS_OT_run_move(bpy.types.Operator):
    """Simulate this movement, with the sliders where they are"""
    bl_idname, bl_label, bl_options = "atlas.run_move", "Simulate", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})
    start: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return "Play it, or hold this moment. Nothing is simulated again until you move a slider or change the design" if props.name in made_for() and ready(props.name) else cls.__doc__

    def execute(self, context):
        if self.name not in made_for():
            return {"CANCELLED"}
        if ready(self.name):
            play() if self.start else toggle()
            return {"FINISHED"}
        _play["paused"] = True
        S.move(play, **_asked(self.name))
        return {"FINISHED"}


class ATLAS_OT_forget_move(bpy.types.Operator):
    """Take this movement off the list. The design stays as it is"""
    bl_idname, bl_label, bl_options = "atlas.forget_move", "Take off the list", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        moves.forget(S.design.root, self.name)
        learn()
        return {"FINISHED"}


class ATLAS_OT_move(bpy.types.Operator):
    """See how the parts really move: gravity, friction, air, magnets and motors"""
    bl_idname, bl_label = "atlas.move", "Simulate movement"
    seconds: StringProperty(name="How long", description="Empty goes on until everything has come to rest. Or a time, such as 2 s")
    release: BoolProperty(name="Let go of it", description="Nothing is held, so it stands on the floor and can slide or tip")
    lift: FloatProperty(name="Drop it from (mm)", description="0 leaves it where it is", default=0, min=0, max=100000, precision=0)
    land: EnumProperty(name="Land on", items=[("as it is", "As it is", "The way it stands in the design"), ("faces", "Every face", "6 drops"), ("edges", "Every edge", "12 drops"),
                                              ("corners", "Every corner", "8 drops"), ("all", "Every face, edge and corner", "26 drops, like a transit drop test")])
    drops: IntProperty(name="Drops in a row", description="Each drop starts with the damage of the ones before. 1 with several sides to land on drops it once on each", default=1, min=1, max=200)
    damage: BoolProperty(name="Can be damaged", description="Hard hits bend, crack and break parts, and work on the screws", default=True)
    joint: StringProperty(name="Move joint", description="A joint with a motor, or empty", update=_to_limit, search=lambda self, context, text: [k for k in _motors() if text.lower() in k.lower()])
    goal: FloatProperty(name="To (° or mm)", default=90)
    what: EnumProperty(name="What", items=_what, options={"SKIP_SAVE"})
    fall: BoolProperty(name="Drop it or let go of it", description="See if it falls, slides, tips or breaks", default=True, options={"SKIP_SAVE"})
    show: StringProperty(name="Graphs", description="Empty shows what moves most. Or name joints and parts: joint_1; z(lid); speed(lid); tilt(base); spin(wheel)")

    @classmethod
    def poll(cls, context):
        return S.design is not None and bool(S.data["assembly"]["components"])

    def invoke(self, context, event):
        if S.refused():
            return {"CANCELLED"}
        joints = S.data["assembly"]["joints"]
        learn()
        self.what = next(iter(made_for()), FREE)
        self.fall = not _motors()
        if self.joint not in joints:
            self.joint = next(iter(_motors()), "")
            _to_limit(self, context)
        if not any(j["type"] not in ("rigid", "fastener") for j in joints.values()) and all(c.get("ground") or any(k in _members(j) for j in joints.values()) for k, c in S.data["assembly"]["components"].items()):
            self.release = True
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        la = self.layout
        if made_for():
            la.column().prop(self, "what", expand=True)
            la.separator(type="LINE")
        if self.what != FREE:
            sliders(la, self.what)
        else:
            if _motors():
                la.prop(self, "joint", placeholder="None")
                if self.joint:
                    la.prop(self, "goal")
                la.prop(self, "fall")
            if self.fall:
                la.prop(self, "lift")
                if self.lift:
                    la.prop(self, "land")
                    la.prop(self, "drops")
                else:
                    la.prop(self, "release")
            la.prop(self, "damage")
            la.prop(self, "seconds", placeholder="Until it comes to rest")
            la.prop(self, "show", placeholder="What moves most")
        words = surroundings(S.data).words()
        col = la.column(align=True)
        col.scale_y = .8
        for line in re.split(r", (?![^(]*\))", words):
            col.label(text=line[0].upper() + line[1:])

    def execute(self, context):
        if self.properties.is_property_set("what") and self.what != FREE:
            return bpy.ops.atlas.run_move(name=self.what, start=True)
        try:
            seconds = parse_value(self.seconds) if self.seconds.strip() else None
        except ValueError as e:
            S.say(str(e), True)
            return {"CANCELLED"}
        lift = self.lift if self.fall else 0
        ask = {"release": self.release and self.fall, "lift": lift, "damage": self.damage, "land": self.land if lift else "as it is", "drops": self.drops if lift else 1, "show": [s.strip() for s in self.show.split(";") if s.strip()]}
        if k := self.joint.strip():
            j = S.data["assembly"]["joints"].get(k)
            if j is None:
                S.say(f"There is no joint {k}.", True)
                return {"CANCELLED"}
            start = j.get("value", 0) if isinstance(j.get("value", 0), (int, float)) else 0
            ask["drive"] = {k: [[0, start], [(seconds or 2) / 2, self.goal]]}
        _play["paused"] = True
        S.move(play, seconds=seconds, **ask)
        return {"FINISHED"}


def _items(names):
    return [(k, k[0].upper() + k[1:], "") for k in names]


class ATLAS_OT_surroundings(bpy.types.Operator):
    """Where the design is: gravity, air or water, wind, the Earth's magnetic field and the floor"""
    bl_idname, bl_label = "atlas.surroundings", "Surroundings"

    def _place(self, context):
        self.gravity, self.medium = PLACES[self.place][:2]

    def _medium(self, context):
        self.density, self.viscosity = fluid(self.medium, self.temperature)

    place: EnumProperty(name="Place", items=_items(PLACES), update=_place)
    gravity: FloatProperty(name="Gravity (m/s²)", min=0, max=1000, precision=3)
    medium: EnumProperty(name="Around it", items=_items(MEDIA), update=_medium)
    density: FloatProperty(name="Density (kg/m³)", min=0, max=25000, precision=3)
    viscosity: FloatProperty(name="Viscosity (Pa·s)", min=0, max=1000, precision=7)
    temperature: FloatProperty(name="Temperature (°C)", min=-200, max=600, precision=1, update=_medium, description="Plastics snap in the cold and go soft in the heat, and screws lose their grip")
    wind: FloatVectorProperty(name="Wind (m/s)", precision=2)
    latitude: FloatProperty(name="Latitude (°)", min=-90, max=90, precision=1, description="Sets the Earth's magnetic field. +Y is north")
    floor: BoolProperty(name="Floor")
    floor_material: EnumProperty(name="Floor made of", items=_items([*SURFACES, *MATERIALS]))
    tilt: FloatVectorProperty(name="Floor leans (°)", size=2, min=-80, max=80, precision=1)

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def invoke(self, context, event):
        now, kept = surroundings(S.data), {**DEFAULT, **S.data["surroundings"]}
        self.place, self.latitude = kept["place"], kept["latitude"]
        self.temperature = now.temperature
        self.medium = now.medium
        self.gravity, self.density, self.viscosity, self.wind = now.gravity, now.density, now.viscosity, now.wind
        self.floor, self.floor_material, self.tilt = now.floor, now.floor_material, now.floor_tilt
        return context.window_manager.invoke_props_dialog(self, width=360)

    def _values(self):
        short = lambda v: float(f"{v:.6g}")
        return {"place": self.place, "temperature": short(self.temperature), "medium": self.medium, "gravity": short(self.gravity), "density": short(self.density), "viscosity": short(self.viscosity), "wind": [short(v) for v in self.wind],
                "latitude": short(self.latitude), "floor": self.floor, "floor_material": self.floor_material, "floor_tilt": [short(v) for v in self.tilt]}

    def draw(self, context):
        la = self.layout
        for k in ("place", "temperature", "gravity", "medium", "density", "viscosity", "wind", "latitude", "floor"):
            la.prop(self, k)
        if self.floor:
            la.prop(self, "floor_material")
            la.prop(self, "tilt")

    def execute(self, context):
        if changes := edits(S.data, self._values()):
            S.do({"do": "set_surroundings", **changes}, note="surroundings")
        return {"FINISHED"}


def header(layout, tab=False):
    r = layout.row(align=True)
    if not tab:
        r.operator("atlas.move", text="Simulate", icon="PHYSICS")
    r.operator("atlas.surroundings", text="", icon="WORLD")
    if tab and S.progress:
        r = layout.row(align=True)
        if film():
            r.operator("atlas.play", text="", icon="PAUSE" if playing() else "PLAY")
        if not allow.waiting(r):
            r.label(text=S.progress)
        r.operator("atlas.stop", icon="CANCEL")
    elif tab and film():
        r = layout.row(align=True)
        r.operator("atlas.rewind", text="", icon="REW")
        r.operator("atlas.play", text="Pause" if playing() else "Play", icon="PAUSE" if playing() else "PLAY")
        r.menu("ATLAS_MT_speed", text=f"{S.opts.play_speed:g}×")
        r = layout.row(align=True)
        r.prop(S.opts, "play_view", expand=True)


class ATLAS_OT_light(bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.light", "Show parts", {"INTERNAL"}
    ids: StringProperty(options={"SKIP_SAVE"})
    wide: IntProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        ids = props.ids.split("\n")
        scene.glow(ids, props.wide)
        return f"{in_words(ids)}. Click to select and keep lit"

    def execute(self, context):
        scene.pin(self.ids.split("\n"))
        return {"FINISHED"}


class ATLAS_OT_mouse(bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.mouse", "Mouse", {"INTERNAL"}

    def invoke(self, context, event):
        scene.mouse_at(event.mouse_x, event.mouse_y)
        return {"PASS_THROUGH"}


def sentence(col, context, text, icon, events=()):
    """Wrapped text in which each part's name is a button that lights the part up."""
    ui = context.preferences.system.ui_scale
    blf.size(0, context.preferences.ui_styles[0].widget.points * ui)
    long = lambda t: blf.dimensions(0, t)[0]
    pad, edge, room = 7 * ui, 24 * ui, context.region.width - 84 * ui
    means = motion.meanings(S.data)
    lines, used = [[]], 0.0
    for words, ids in motion.named(text, means, events):
        for w in [words] if ids else words.split():
            line, joined = lines[-1], bool(lines[-1]) and not ids and not lines[-1][-1][1]
            more = long(" " + w) if joined else long(w) + (edge if ids else pad)
            if line and used + more > room and w not in ",.":
                lines.append([])
                line, joined, used, more = lines[-1], False, 0.0, long(w) + (edge if ids else pad)
            if joined:
                line[-1] = (line[-1][0] + " " + w, ())
            else:
                line.append((w, ids))
            used += more
    for i, line in enumerate(lines):
        r = col.row(align=True)
        r.alignment = "LEFT"
        r.label(text="", icon=icon if i == 0 else "BLANK1")
        for words, ids in line:
            if ids:
                op = r.operator("atlas.light", text=words, depress=scene.glowing() >= set(ids))
                op.ids, op.wide = "\n".join(ids), int(long(words) + edge)
            else:
                r.label(text=words)


class ATLAS_PT_playback(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_playback", "Movement", 0
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", TAB

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == TAB

    def draw(self, context):
        la, o, got = self.layout, S.opts, film()
        for name in made_for():
            box = la.box()
            r = box.row(align=True)
            is_ready = ready(name)
            sub = r.row(align=True)
            sub.enabled = is_ready or not S.progress
            sub.operator("atlas.run_move", text=name, icon="PHYSICS" if not is_ready else "PAUSE" if playing() else "PLAY", translate=False).name = name
            r.operator("atlas.forget_move", text="", icon="X").name = name
            sliders(box, name)
        if got is None:
            if not made_for():
                for line in ("Drop it, let go of it, push it", "or run its motors, and see", "what holds and what breaks."):
                    la.label(text=line)
            la.operator("atlas.move", text="Something else…" if made_for() else "Simulate", icon="PHYSICS")
            return
        r = la.row(align=True)
        r.operator("atlas.rewind", text="", icon="REW")
        r.operator("atlas.play", text="Pause" if playing() else "Play", icon="PAUSE" if playing() else "PLAY")
        la.prop(o, "play_time", text="Time (s)")
        r = la.row(align=True)
        r.prop(o, "play_speed", text="Speed ×")
        r.menu("ATLAS_MT_speed", text="", icon="DOWNARROW_HLT")
        la.prop(o, "play_explode", slider=True)
        if got.get("bends"):
            la.prop(o, "play_bends")
        la.row(align=True).prop(o, "play_view", expand=True)
        col = la.column(align=True)
        col.scale_y = .8
        for text, icon in [*((t, "ERROR") for t in got["over"]), *((t, "DOT") for t in got["notes"])]:
            sentence(col, context, text, icon, got["events"])
        if rows := got.get("table"):
            col.separator()
            for n, side, what in rows[1:]:
                sentence(col, context, f"{n}. {side}: {what}", "CHECKMARK" if what == "nothing" else "BLANK1", [e for e in got["events"] if e["drop"] == int(n)])


class ATLAS_PT_pieces(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_pieces", "Fragments", 2
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", TAB

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == TAB and film() is not None

    def draw(self, context):
        got, col = film(), self.layout.column(align=True)
        if not got["loose"] and not got["pieces"]:
            col.label(text="Nothing broke or came off.")
            return
        r = col.row()
        r.operator("atlas.watch", text="The rest of it", icon="HOME", depress=_play["target"] is None).id = ""
        size = lambda k: got["pieces"][k]["mm3"] if k in got["pieces"] else 1e9
        lumps = _play["lumps"]
        there = {k for k in got["pieces"] if got["frames"].get(k, [None])[-1]} | {k for k, (_, lead) in got["loose"].items() if lead == k and "~" not in k}
        for k in sorted(there, key=size, reverse=True)[:30]:
            when, lead = got["loose"].get(k, (None, None))
            if k in lumps:
                text = f"{lumps[k][0]}, {lumps[k][1]} away"
            elif when is None:
                text = f"{_called(got, k)}, still held on"
            elif when > _play["now"]:
                text = f"{_called(got, k)}, comes off at {fmt(when, 's')}"
            else:
                text = f"{_called(got, k)}, with {_called(got, lead)}"
            col.operator("atlas.watch", text=text, icon="VIEWZOOM", depress=_play["target"] == k).id = k


class ATLAS_PT_fragment(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_fragment", "Selected fragment", 1
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", TAB

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == TAB and _picked() is not None

    def draw(self, context):
        k, got, col = _picked(), film(), self.layout.column()
        p = got["pieces"][k]
        col.prop(S.opts, "fragment_name")
        size = np.ptp(np.array(p["v"]), 0)
        rows = [f"Piece of {p['of']}", " × ".join(f"{x:.3g}" for x in size) + " mm" + (f", {p['g']:.3g} g" if p.get("g") else ""), f"Broke off at {fmt(p['from'], 's')}"]
        rows += [f"{_play['lumps'][k][1]} away from the rest"] if k in _play["lumps"] else []
        for text in rows:
            col.label(text=text)
        col.operator("atlas.watch", text="Go to it", icon="ZOOM_SELECTED", depress=_play["target"] == k).id = k


CLASSES = [ATLAS_OT_scrub, ATLAS_OT_stop, ATLAS_PT_fragment, ATLAS_OT_light, ATLAS_OT_mouse, ATLAS_PT_playback, ATLAS_PT_pieces, *room.CLASSES, ATLAS_OT_play, ATLAS_OT_rewind, ATLAS_OT_watch, ATLAS_OT_speed, ATLAS_MT_speed, ATLAS_OT_run_move, ATLAS_OT_forget_move, ATLAS_OT_move, ATLAS_OT_surroundings]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    S.listeners.append(tick)
    atexit.register(S.stop)
    if kc := bpy.context.window_manager.keyconfigs.addon:
        km = kc.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
        _keys.append((km, km.keymap_items.new("atlas.scrub", "LEFTMOUSE", "PRESS", head=True)))
        km = kc.keymaps.new(name="Frames", space_type="EMPTY")      # where Blender keeps its own play key
        _keys.append((km, km.keymap_items.new("atlas.play", "SPACE", "PRESS", head=True)))


def unregister():
    S.stop()
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
