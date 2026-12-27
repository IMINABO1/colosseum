"""The scanned room round the design on the Simulation tab: seeing it, saying what its things weigh, and where the design stands."""
from __future__ import annotations

import json

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, StringProperty
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector

from ..doc import CommandError
from ..mech.room import CEILING, FLOOR, Room, _faces
from ..mech.surroundings import SURFACES, surroundings
from . import scene
from .state import S, redraw

COLLECTION = "Atlas room"
KINDS = 160             # colours in one room; the rest become the nearest of them
_now: dict = {"key": None, "room": None, "wrong": "", "built": None, "seen": None, "at": None}


def room() -> Room | None:
    """The room of the design as it is now."""
    spec = S.data.get("room") if S.design else None
    if not spec:
        _now.update(key=None, room=None)
        return None
    key = S.design.root, json.dumps(spec, sort_keys=True)
    if _now["key"] != key:
        _now.update(key=key, wrong="")
        try:
            _now["room"] = Room.of(S.data)
        except CommandError as e:
            _now.update(room=None, wrong=str(e))
    return _now["room"]


def _paint(rgb):
    name = f"atlas scan {tuple(rgb)}"
    if m := bpy.data.materials.get(name):
        return m
    m = bpy.data.materials.new(name)
    x = np.array(rgb) / 255
    m.diffuse_color = (*np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4), 1)
    m.roughness, m.use_backface_culling = .9, True
    m.use_nodes = True
    if b := next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None):
        b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = m.diffuse_color, .9
    return m


def _clear():
    col = bpy.data.collections.get(COLLECTION)
    for ob in list(col.objects) if col else ():
        me = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)


def _build(r: Room):
    from scipy.spatial import cKDTree
    _clear()
    col = bpy.data.collections.get(COLLECTION) or bpy.data.collections.new(COLLECTION)
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    kinds, which, much = np.unique(r.colour // 12 * 12 + 6, axis=0, return_inverse=True, return_counts=True)
    best = np.argsort(-much)[:KINDS]
    which = cKDTree(kinds[best].astype(float)).query(kinds.astype(float))[1][which.reshape(-1)]
    paints = [_paint(k) for k in kinds[best].tolist()]
    rest = np.ones(len(r.f), bool)
    for k, rows in [*((k, x.rows) for k, x in r.things.items()), (None, rest)]:
        if k:
            rest[rows] = False
        else:
            rows = np.flatnonzero(rest)
        if not len(rows):
            continue
        used, f = np.unique(r.f[rows], return_inverse=True)
        mine, own = np.unique(which[rows], return_inverse=True)
        me = bpy.data.meshes.new("atlas room")
        me.vertices.add(len(used))
        me.vertices.foreach_set("co", (r.v[used] * 1000).astype("f").ravel())
        me.loops.add(3 * len(rows))
        me.loops.foreach_set("vertex_index", f.astype("i").ravel())
        me.polygons.add(len(rows))
        me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(rows), 3, "i"))
        for i in mine:
            me.materials.append(paints[i])
        me.polygons.foreach_set("material_index", own.astype("i").ravel())
        me.update(calc_edges=True)
        ob = bpy.data.objects.new(f"atlas room {k or ''}".strip(), me)
        ob["atlas_room"] = True
        if k:
            ob["atlas_thing"] = k
            ob.lock_location = ob.lock_rotation = ob.lock_scale = (True, True, True)
        else:
            ob.hide_select = True
        col.objects.link(ob)


def follow(film: dict | None, k: int = 0, n: int = 0, part: float = 0.0):
    """Show the room, with its things where they are in this film from frame k part of the way to frame n."""
    from .motion import TAB, _between
    r = room() if S.opts.show_room else None
    if r is None or not surroundings(S.data).floor or scene.model() is None:
        return leave()
    col = bpy.data.collections.get(COLLECTION)
    built = _now["key"][0], json.dumps([r.spec["scan"], r.scale, {i: [x.get(a) for a in ("of", "from", "to")] for i, x in r.spec["things"].items()}])
    if _now["built"] != built or col is None or len(col.objects) < len(r.things) or any("atlas_room" not in ob for ob in col.objects):
        _build(r)
        _now["built"] = built
        col = bpy.data.collections[COLLECTION]
        if S.selected:
            scene.follow_selection()
    for a in scene.views_of(TAB):
        if not a.spaces.active.shading.show_backface_culling:
            a.spaces.active.shading.show_backface_culling = True
    shown = (film or {}).get("room")
    if shown:
        T = Matrix(shown["at"])
    else:
        T = standing()
    _now["at"] = T
    moved = shown["things"] if shown else {}
    for ob in col.objects:
        rows = moved.get(ob.get("atlas_thing"))
        at = _between(rows[k], rows[n], part) if rows else T
        if max(abs(a - b) for p, q in zip(ob.matrix_world, at) for a, b in zip(p, q)) > 1e-3:
            ob.matrix_world = at
    if _now["seen"] != r.spec["scan"]:
        _now["seen"] = r.spec["scan"]
        look()


def standing() -> Matrix:
    """Where the room is round the design before anything moves, from its axes to the design's, in mm."""
    from ..mech.motion import in_room
    m = scene.model()
    key = m, _now["key"]
    if _now.get("stood", (None,))[0] != key:
        got = in_room(m, S.data)
        T = Matrix.Identity(4)
        if got:
            T = Matrix(got[1].tolist())
            T.translation *= 1000
        _now["stood"] = key, T
    return _now["stood"][1]


def leave():
    """Take the room out of the 3D view, for the other tabs."""
    if _now["built"] is None:
        return
    from .motion import TAB
    _clear()
    _now["built"] = None
    for a in scene.views_of(TAB):
        a.spaces.active.shading.show_backface_culling = False


def look(id: str = ""):
    """Bring the whole room, or one thing, into view."""
    from .motion import TAB, _fit
    r, T = room(), _now["at"] or standing()
    if r is None:
        return
    p = r.v if not id else r.v[r.f[r.things[id].rows]].reshape(-1, 3)
    low, high = p.min(0) * 1000, p.max(0) * 1000
    corners = [T @ Vector((x, y, z)) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    for a in scene.views_of(TAB):
        rv = a.spaces.active.region_3d
        rv.view_location, rv.view_distance = _fit(a, corners, rv.view_rotation)
    redraw()


def visit(id: str) -> str:
    """Take them to a thing in the room."""
    from . import motion
    win = bpy.context.window or bpy.context.window_manager.windows[0]
    if win.workspace.name != motion.TAB:
        win.workspace = bpy.data.workspaces[motion.TAB]
    S.opts.show_room = True
    bpy.app.timers.register(lambda: look(id), first_interval=.3)
    return f"Selected {id} in the scanned room and zoomed in to it, on the {motion.TAB} tab."


def under(o: Vector, d: Vector):
    """What a line of sight meets first in the room: the thing, or "floor", or None for a wall, whether that is level, and where, in the room's mm. The backs of walls can be seen through."""
    r, T = room(), _now["at"]
    if r is None or T is None:
        return None
    back = T.inverted()
    p, w = np.array(back @ o) / 1000, np.array(back.to_3x3() @ d)
    t = r.v[r.f]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    h = np.cross(w, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = det > 1e-12        # only faces that look at the eye
    with np.errstate(divide="ignore", invalid="ignore"):
        s = p - t[:, 0]
        u = np.einsum("ij,ij->i", s, h) / det
        q = np.cross(s, e1)
        v, far = q @ w / det, np.einsum("ij,ij->i", e2, q) / det
        far = np.where(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (far > 0), far, np.inf)
    i = int(far.argmin())
    if not np.isfinite(far[i]):
        return None
    what = next((k for k, x in r.things.items() if i in x.rows), "floor" if r.label[i] == FLOOR else None)
    return what, bool(_faces(r.v, r.f[[i]])[0][0, 2] > .8 and r.label[i] != CEILING), (p + far[i] * w) * 1000


# ---- by hand

def _materials(self, context, text):
    from ..mech.model import MATERIALS
    return [n for n in (*SURFACES, *MATERIALS) if text.lower() in n.lower()]


class ATLAS_OT_scan(bpy.types.Operator):
    """Bring in a scan of a real place from a phone. Export it from the scanning app as a mesh, best as GLB"""
    bl_idname, bl_label = "atlas.scan", "Bring in a scanned room"
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.glb;*.gltf;*.obj;*.ply;*.stl;*.zip", options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from . import forms
        forms.bring(context, "atlas_room")
        forms.Now.typed["atlas_room"].update(file=self.filepath, look="")
        forms.run()
        S.say("Reading the scan. It shows on the Simulation tab when it is done.")
        return {"FINISHED"}


class OnRoom:
    @classmethod
    def poll(cls, context):
        return room() is not None


class ATLAS_OT_thing(OnRoom, bpy.types.Operator):
    """Say what this weighs and is made of. A scan can't tell"""
    bl_idname, bl_label = "atlas.thing", "Thing in the room"
    id: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    name: StringProperty(name="Name")
    mass: FloatProperty(name="Weight (kg)", min=0, max=5000, precision=3, description="0 is unknown. Then it can't be pushed")
    moves: BoolProperty(name="Can be pushed", description="Off for what is built in, whatever it weighs")
    material: StringProperty(name="Outside made of", search=_materials, search_options={"SORT"}, description="Says how it grips and bounces")
    friction: FloatProperty(name="Grip (-1: as its material)", min=-1, max=5, precision=2, description="While it slides. 0 is slippery, 1 grips hard")
    guess: BoolProperty(name="Only a guess", description="Off once you have weighed it or know it")

    def invoke(self, context, event):
        s = self._spec()
        self.name, self.mass, self.moves, self.material = self.id, s.get("mass_kg", 0), s.get("moves", True), s.get("material", "")
        self.friction, self.guess = s.get("friction", -1), bool(s.get("guess"))
        if self.id == "floor":
            self.material = surroundings(S.data).floor_material
        return context.window_manager.invoke_props_dialog(self, width=340, title={"floor": "The floor", "walls": "The walls"}.get(self.id, f"{self.id} in the room"))

    def _spec(self) -> dict:
        r = S.data["room"]
        return r[self.id] if self.id in ("floor", "walls") else r["things"].get(self.id, {})

    def draw(self, context):
        la = self.layout
        whole = self.id in ("floor", "walls")
        if not whole:
            la.prop(self, "name")
            la.prop(self, "mass")
            la.prop(self, "moves")
        la.prop(self, "material", placeholder="Not known")
        if not whole:
            la.prop(self, "friction")
        la.prop(self, "guess")
        if why := self._spec().get("why"):
            la.label(text=why[:70])

    def execute(self, context):
        s, new = self._spec(), {}
        sure = not self.guess and s.get("guess")
        if self.material.strip() and (sure or self.material != s.get("material")):
            new["material"] = self.material
        if self.id not in ("floor", "walls"):
            if self.name.strip() and self.name != self.id:
                new["name"] = self.name.strip()
            if self.mass == 0 and s.get("mass_kg"):
                new["mass_kg"] = 0
            elif self.mass > 0 and (sure or abs(self.mass - s.get("mass_kg", 0)) > 1e-6):
                new["mass_kg"] = float(f"{self.mass:.6g}")
            if self.moves != s.get("moves", True):
                new["moves"] = self.moves
            if self.friction >= 0 and (sure or abs(self.friction - s.get("friction", -1)) > 1e-6):
                new["friction"] = float(f"{self.friction:.6g}")
        if new:
            S.do({"do": "set_thing", "id": self.id, **new, **({"guess": True} if self.guess else {})}, note=f"say what {new.get('name', self.id)} is")
        return {"FINISHED"}


def _tops(self, context):
    _now["tops"] = [("floor", "The floor", ""), *((k, k, "") for k in (S.data.get("room") or {}).get("things", {}))]       # Blender doesn't keep them alive itself
    return _now["tops"]


class ATLAS_OT_stand(OnRoom, bpy.types.Operator):
    """Where the design stands in the room, and the size of the scan"""
    bl_idname, bl_label = "atlas.stand", "Position in the room"
    at: FloatVectorProperty(name="From the corner (mm)", size=2, precision=0, description="Along the two walls, for the middle of the design's foot")
    turn: FloatProperty(name="Turned (°)", precision=1, description="Counterclockwise from above")
    on: EnumProperty(name="On", items=_tops)
    scale: FloatProperty(name="Size of the scan ×", min=.2, max=5, precision=4, description="Measure something real, such as a door, and divide it by what it measures in the scan")

    def invoke(self, context, event):
        r = S.data["room"]
        self.at, self.turn, self.scale, self.on = r["at"], r.get("turn", 0), r.get("scale", 1), r.get("on", "floor")
        return context.window_manager.invoke_props_dialog(self, width=340)

    def execute(self, context):
        r, new, short = S.data["room"], {}, lambda v: float(f"{v:.6g}")
        if max(abs(a - b) for a, b in zip(self.at, r["at"])) > .01:
            new["at"] = [short(v) for v in self.at]
        for k, was in (("turn", 0), ("scale", 1)):
            if abs(getattr(self, k) - r.get(k, was)) > 1e-5:
                new[k] = short(getattr(self, k))
        if self.on != r.get("on", "floor"):
            new["on"] = self.on
        if new:
            S.do({"do": "place_in_room", **new}, note="place it in the room")
        return {"FINISHED"}


class ATLAS_OT_stand_here(OnRoom, bpy.types.Operator):
    """Click where the design should stand: the floor, or a flat top such as a table's"""
    bl_idname, bl_label = "atlas.stand_here", "Click where it stands"

    def invoke(self, context, event):
        context.window.cursor_modal_set("CROSSHAIR")
        context.window_manager.modal_handler_add(self)
        S.say("Click the floor, or the top of a table. Esc stops.")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in ("ESC", "RIGHTMOUSE"):
            return self._end(context, "CANCELLED")
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"PASS_THROUGH"}
        for a in context.window.screen.areas:
            region = next((r for r in a.regions if r.type == "WINDOW"), None)
            if a.type == "VIEW_3D" and region and region.x <= event.mouse_x < region.x + region.width and region.y <= event.mouse_y < region.y + region.height:
                xy, rv = (event.mouse_x - region.x, event.mouse_y - region.y), a.spaces.active.region_3d
                d = view3d_utils.region_2d_to_vector_3d(region, rv, xy)
                o = view3d_utils.region_2d_to_origin_3d(region, rv, xy)
                put(o if rv.is_perspective else o - d * 50000, d)
                return self._end(context, "FINISHED")
        return self._end(context, "CANCELLED")

    def _end(self, context, how):
        context.window.cursor_modal_restore()
        return {how}


def put(o: Vector, d: Vector) -> bool:
    """Stand the design where this line of sight meets the room."""
    got = under(o, d)
    if got is None or got[0] is None or not got[1]:
        S.say("That isn't the floor or a flat top. Click there from above.", True)
        return False
    what, _, p = got
    r = S.data["room"]
    return S.do({"do": "place_in_room", "at": [round(float(p[0])), round(float(p[1]))], **({"on": what} if what != r.get("on", "floor") else {})}, note="place it in the room") is not None


class ATLAS_OT_room_look(OnRoom, bpy.types.Operator):
    """Bring the whole room into view"""
    bl_idname, bl_label = "atlas.room_look", "See the whole room"

    def execute(self, context):
        look()
        return {"FINISHED"}


class ATLAS_PT_room(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_room", "Scanned room", 1
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "Simulation"

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == "Simulation"

    def draw(self, context):
        la, r = self.layout, room()
        la.operator_context = "INVOKE_DEFAULT"
        if r is None:
            if _now["wrong"]:
                la.label(text=_now["wrong"], icon="ERROR")
            for line in ("Scan a real place with a phone,", "and see if the design works there."):
                la.label(text=line)
            la.operator("atlas.scan", text="Bring in a scan…", icon="IMPORT")
            return
        s = r.spec
        row = la.row(align=True)
        row.prop(S.opts, "show_room", text=s["file"], icon="HIDE_OFF" if S.opts.show_room else "HIDE_ON")
        row.operator("atlas.room_look", text="", icon="HOME")
        row.operator("atlas.scan", text="", icon="IMPORT")
        row.operator("atlas.form", text="", icon="X").name = "remove_room"
        la.label(text=" × ".join(f"{x / 1000 * r.scale:.2f}" for x in s["size"]) + " m")
        if not surroundings(S.data).floor:
            la.label(text="Left out: there is no floor now", icon="ERROR")
        row = la.row(align=True)
        row.operator("atlas.stand_here", icon="CURSOR")
        row.operator("atlas.stand", text="", icon="PREFERENCES")
        la.label(text=f"At {s['at'][0]:g}, {s['at'][1]:g} mm, turned {s.get('turn', 0):g}°" + (f", on {s['on']}" if s.get("on") else ""))
        col = la.column(align=True)
        for k, x in r.things.items():
            row = col.row(align=True)
            sub = row.row(align=True)
            sub.alignment = "LEFT"
            sub.operator("atlas.select_tag", text=k, depress=f"thing:{k}" in S.selected, translate=False).tag = f"thing:{k}"
            sub = row.row(align=True)
            sub.alignment = "RIGHT"
            sub.label(text=weighs(x))
            sub.operator("atlas.thing", text="", icon="GREASEPENCIL").id = k
        floor = surroundings(S.data).floor_material
        for k, name, made in (("floor", "Floor", floor), ("walls", "Walls", s["walls"].get("material", "not known"))):
            row = col.row(align=True)
            row.label(text=f"{name}: {made}" + (", a guess" if s[k].get("guess") and s[k].get("material") == made or k == "floor" and "floor_material" not in S.data["surroundings"] else ""))
            row.operator("atlas.thing", text="", icon="GREASEPENCIL").id = k


def weighs(x) -> str:
    m = x.spec.get("mass_kg")
    if not m:
        return "weight?" if x.spec.get("moves") is not False else "fixed"
    return f"{m:g} kg" + ("?" if "mass_kg" in x.spec.get("guess", ()) else "") + ("" if x.moves else ", fixed")


CLASSES = [ATLAS_OT_scan, ATLAS_OT_thing, ATLAS_OT_stand, ATLAS_OT_stand_here, ATLAS_OT_room_look, ATLAS_PT_room]
