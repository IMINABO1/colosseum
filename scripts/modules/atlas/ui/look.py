"""Takes the person to something: opens a tab that shows it if none does, zooms in, and clears what is in the way."""
from __future__ import annotations

import time

import bpy
from bpy.props import EnumProperty, StringProperty
from mathutils import Vector

from .. import view
from . import motion, scene
from .state import S, VIEW_OF, view_of

TAB = {"model": "Model", "schematic": "Schematic", "wiring": "Wiring", "board": "Board"}
_seen: list = [None, 0]


def area_of(what: str):
    win = bpy.context.window or bpy.context.window_manager.windows[0]
    for a in win.screen.areas:
        if a.type == "VIEW_3D" and what == "model" and win.workspace.name != motion.TAB or a.type == "NODE_EDITOR" and VIEW_OF.get(a.spaces.active.tree_type) == what:
            return a
    return None


def go(tags: list[str], what: str, then=lambda did: None):
    """Show these things in a view. The tab may have to open first, so what was done is handed to `then`."""
    win = bpy.context.window or bpy.context.window_manager.windows[0]
    S.choose(t for t in tags if S.exists(t))
    if pieces := [t[9:] for t in S.selected if t.startswith("fragment:")]:
        return then(motion.visit(pieces[-1]))
    if area_of(what):
        return then(_arrive(what))
    win.workspace = bpy.data.workspaces[TAB[what]]

    def later():
        then(_arrive(what))
    bpy.app.timers.register(later, first_interval=.15)      # its panels have no size until the tab has been drawn once


def _arrive(what) -> str:
    area = area_of(what)
    if area is None or not S.selected:
        return "Nothing moved: that view isn't open."
    names = ", ".join(t.partition(":")[2] for t in S.selected[:6])
    said = f"Zoomed the {what} to {names} on the {(bpy.context.window or bpy.context.window_manager.windows[0]).workspace.name} tab."
    if what == "model":
        cleared = _model(area)
        return f"{said} Hid {', '.join(cleared)}, which covered it." if cleared else said
    from .edit2d import view_for
    d = S.drawing(what)
    b = d.box({*S.selected, *(f"part:{t[7:]}" for t in S.selected if t.startswith("symbol:"))})
    if b is None:
        return "Nothing moved: it isn't drawn there."
    m = 6 * d.unit
    view_for(area).fit(next(r for r in area.regions if r.type == "WINDOW"), (b[0] - m, b[1] - m, b[2] + m, b[3] + m))
    area.tag_redraw()
    return said


def _model(area) -> list[str]:
    from .edit3d import framing
    spots = [(t, *p) for t in S.selected if (p := scene.where(t))]
    if not spots:
        return []
    owners = {c for _, c, _ in spots}
    if unseen := [c for c in owners if c in S.hidden]:
        S.show(show=unseen)
    rv, turn, pts = area.spaces.active.region_3d, None, []
    for tag, cid, corners in spots:
        if tag.startswith("component:"):
            pts += corners
            continue
        board = scene.placed(cid).to_3x3()
        turn = (board @ Vector((-.25, -.55, 1))).to_track_quat("Z", "Y")
        pts += [p + board @ Vector((dx, dy, 0)) for p in corners for dx in (-7, 7) for dy in (-7, 7)]
    turn = turn or rv.view_rotation.copy()
    centre, distance = framing(area, pts, turn)
    cleared = _in_the_way(owners, [p for *_, corners in spots for p in corners], turn, distance)
    if cleared:
        S.show(hide=cleared)
    _glide(area, centre, distance, turn)
    return cleared


def _in_the_way(owners, pts, turn, distance) -> list[str]:
    """Components between the eye and the middle of the target, or a good part of the rest."""
    middle = sum(pts, Vector()) / len(pts)
    toward = turn @ Vector((0, 0, 1))
    far = max(distance, 1000)
    eyes = [p + toward * far for p in (middle, *(middle.lerp(q, .7) for q in pts[:24]))]

    def depths(ob):
        back = ob.matrix_world.inverted()
        for eye in eyes:
            hit, at, *_ = ob.ray_cast(back @ eye, back.to_3x3() @ -toward, distance=far)
            yield (ob.matrix_world @ at - eye).length if hit else far
    near, others = [far] * len(eyes), {}
    for ob in scene.collection().objects:
        cid = ob.get("atlas_id")
        if cid in owners:
            near = [min(a, b) for a, b in zip(near, depths(ob))]
        elif cid not in S.hidden:
            others[cid] = list(depths(ob))
    out = []
    for cid, found in others.items():
        covered = [a < b - .01 for a, b in zip(found, near)]
        if covered[0] or sum(covered) * 5 > len(eyes):
            out.append(cid)
    return out


def _glide(area, centre, distance, turn, seconds=.45):
    rv, t0 = area.spaces.active.region_3d, time.time()
    a = rv.view_location.copy(), rv.view_distance, rv.view_rotation.copy()
    if rv.view_perspective == "CAMERA":
        rv.view_perspective = "PERSP"

    def step():
        t = min((time.time() - t0) / seconds, 1)
        s = t * t * (3 - 2 * t)
        try:
            rv.view_location = a[0].lerp(centre, s)
            rv.view_distance = a[1] + (distance - a[1]) * s
            rv.view_rotation = a[2].slerp(turn, s)
            area.tag_redraw()
        except ReferenceError:
            return None
        return .015 if t < 1 else None
    bpy.app.timers.register(step)


def follow():
    """Do what the assistant asked for since the last look."""
    if S.design is None:
        return
    root = S.design.root
    at = view.stamp(root, view.LOOK)
    if _seen[0] != root:
        _seen[:] = root, at         # asked for before this design was open
    elif _seen[1] != at:
        want = view.wanted(root)
        _seen[1] = at
        if want.get("view") == "simulation":
            S.latest()
            view.answer(root, want["at"], motion.show(*want["tags"]))
        elif want.get("view") in TAB:
            S.latest()      # it means the design as it is now
            go(want["tags"], want["view"], lambda did: view.answer(root, want["at"], did))


class ATLAS_OT_look(bpy.types.Operator):
    """Zoom to what's selected, and hide what covers it"""
    bl_idname, bl_label = "atlas.look", "Show in the model"
    what: EnumProperty(items=[(k, v, "") for k, v in TAB.items()])
    tag: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.design is not None and view_of(context) != "chat"

    def execute(self, context):
        tags = [self.tag] if self.tag else S.selected[:]
        if self.what == "model":
            tags = [f"symbol:{t[5:]}" if t.startswith("part:") else t for t in tags]
            tags = [t for t in tags if scene.where(t)]
        if not tags:
            S.say("Select a part that's in the model first.", True)
            return {"CANCELLED"}
        go(tags, self.what, lambda did: S.say(did) if "Hid " in did else None)
        return {"FINISHED"}


_keys: list = []


def register():
    bpy.utils.register_class(ATLAS_OT_look)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        for name, space in (("Object Mode", "EMPTY"), ("Node Editor", "NODE_EDITOR")):
            km = kc.keymaps.new(name=name, space_type=space)
            _keys.append((km, km.keymap_items.new("atlas.look", "F", "PRESS", head=True)))


def unregister():
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    bpy.utils.unregister_class(ATLAS_OT_look)
