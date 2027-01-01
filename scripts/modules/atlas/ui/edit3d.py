"""CAD tools in the 3D view: pick a real face, then drill, pad, pocket, fillet, join or screw it."""
from __future__ import annotations

import json
import math

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras import view3d_utils as vu
from mathutils import Matrix, Vector

from .. import view
from . import gpu2d, scene
from .state import S, on_canvas, redraw, while_shown


class In3D:
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.area is not None and context.area.type == "VIEW_3D"

    def leave(self, context):
        context.window.cursor_modal_restore()


class Picked:
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        if S.design is None or not S.pick or not S.exists(f"component:{S.pick['component']}"):
            return False
        return "library" not in S.data["parts"].get(S.pick["part"], {"library": 1})


def _ray(context, event):
    r, rv, c = context.region, context.region_data, (event.mouse_region_x, event.mouse_region_y)
    return vu.region_2d_to_origin_3d(r, rv, c), vu.region_2d_to_vector_3d(r, rv, c)


def _hit(context, event):
    """What the mouse is on. The backs of a scanned room's walls can be seen through, so they don't count."""
    o, d = _ray(context, event)
    o = o if context.region_data.is_perspective else o - d * 50000
    for _ in range(40):
        got = context.scene.ray_cast(context.evaluated_depsgraph_get(), o, d)
        if not got[0] or "atlas_room" not in got[4] or got[2] @ d < 0:
            break
        o = got[1] + d * .01
    return got


def _broken_under(context, event) -> str | None:
    """The piece or the thing in a scanned room under the mouse, or the part if it is one that has bent, while a simulation plays."""
    hit, *_, ob, _ = _hit(context, event)
    return scene.tag(ob) if hit and ("atlas_piece" in ob or "atlas_thing" in ob) else None


def face_under(context, event) -> dict | None:
    hit, loc, _, index, ob, _ = _hit(context, event)
    if not hit or "atlas_id" not in ob:
        return None
    c = scene.model().components.get(ob["atlas_id"])
    if c is None:
        return None
    n = ob.data.attributes["atlas_face"].data[index].value
    face = scene.geo(c.built).faces[n]
    p = ob.matrix_world.inverted() @ loc
    flat = face.is_planar
    normal = tuple(face.normal_at(tuple(p)))
    under = [(math.prod(b - a for a, b in zip(lo, hi)), ref) for ref, (lo, hi) in c.built.places.items() if all(lo[i] - .05 <= p[i] <= hi[i] + .05 for i in range(3))]
    on = min(under)[1] if under and p.z > min(lo[2] for lo, _ in c.built.places.values()) + .05 else None     # the smallest, since a header's box spans parts between its pins
    return {"component": c.id, "part": c.part, "on": on, "face": n, "flat": bool(flat), "point": tuple(p), "normal": normal, "select": selector(c.built.solid, p, normal, flat)}


def selector(solid, p, normal, flat):
    """The most durable way to name this face: ">Z" if it is the outermost one, else a direction and a nearby point."""
    from ..mech.part import pick_face
    near = [round(v, 2) for v in p]
    if flat:
        for i, ax in enumerate("XYZ"):
            if abs(normal[i]) > .9999:
                s = (">" if normal[i] > 0 else "<") + ax
                f = pick_face(solid, s)
                return s if f.distance_to(tuple(p)) < .02 else {"dir": s, "near": near}
    return {"near": near}


def face_uv(pick) -> list[float]:
    """The picked point in the face's own coordinates, snapped to half millimetres."""
    from ..mech.model import part_built
    from ..mech.part import plane_of
    pl = plane_of(pick["select"], part_built(S.data, S.design.params, pick["part"]).solid, S.design.params)
    q = (pl.location.inverse() * _pos(pick["point"])).position
    return [round(q.X * 2) / 2, round(q.Y * 2) / 2]


def _pos(p):
    from build123d import Pos
    return Pos(*p)


class ATLAS_OT_pick(In3D, bpy.types.Operator):
    """Select a part and the face under the cursor"""
    bl_idname, bl_label, bl_options = "atlas.pick", "Pick", {"INTERNAL"}
    extend: BoolProperty(options={"SKIP_SAVE"})

    def invoke(self, context, event):
        p = face_under(context, event)
        S.pick = p
        S.select(f"component:{p['component']}" if p else _broken_under(context, event), self.extend)
        return {"FINISHED"}


def num(text: str):
    """A number, or an expression of the design's dimensions such as =wall*2."""
    t = text.strip()
    if t.startswith("="):
        return t
    try:
        return float(t)
    except ValueError:
        return t


def _dialog(self, context, event):
    return context.window_manager.invoke_props_dialog(self, width=300)


class ATLAS_OT_hole(Picked, bpy.types.Operator):
    """Drill the picked face where you clicked"""
    bl_idname, bl_label = "atlas.hole", "Hole"
    size: StringProperty(name="Size", default="M3", description="A thread such as M3, or a diameter in mm")
    kind: EnumProperty(name="Type", items=[(k, k.capitalize(), "") for k in ("clearance", "tapped", "counterbore", "countersink", "simple")])
    depth: StringProperty(name="Depth", default="", description="Empty goes right through")
    u: StringProperty(name="X on face")
    v: StringProperty(name="Y on face")

    def invoke(self, context, event):
        self.u, self.v = (f"{c:g}" for c in face_uv(S.pick))
        return _dialog(self, context, event)

    def execute(self, context):
        f = {"type": "hole", "face": S.pick["select"], "at": [[num(self.u), num(self.v)]], "size": num(self.size), "kind": self.kind}
        if self.depth.strip():
            f["depth"] = num(self.depth)
        S.do({"do": "add_feature", "part": S.pick["part"], "feature": f}, note="hole")
        return {"FINISHED"}


class ATLAS_OT_boss(Picked, bpy.types.Operator):
    """Raise a round post on the picked face, with a screw hole in it"""
    bl_idname, bl_label = "atlas.boss", "Post"
    d: StringProperty(name="Diameter", default="7")
    h: StringProperty(name="Height", default="6")
    hole: StringProperty(name="Hole", default="M3", description="A thread such as M3, a diameter, or empty")

    def execute(self, context):
        f = {"type": "boss", "face": S.pick["select"], "at": [face_uv(S.pick)], "d": num(self.d), "h": num(self.h)}
        if self.hole.strip():
            f["hole"] = num(self.hole)
        S.do({"do": "add_feature", "part": S.pick["part"], "feature": f}, note="post")
        return {"FINISHED"}

    invoke = _dialog


class ATLAS_OT_edge(Picked, bpy.types.Operator):
    """Round or bevel the edge nearest to where you clicked, or every edge of that face"""
    bl_idname, bl_label = "atlas.edge", "Fillet or chamfer"
    kind: EnumProperty(name="Type", items=[("fillet", "Fillet", "Round"), ("chamfer", "Chamfer", "Bevel")])
    size: StringProperty(name="Size", default="1")
    where: EnumProperty(name="Edges", items=[("near", "Nearest edge", ""), ("face", "All round this face", "")])

    def execute(self, context):
        p = S.pick
        near = [round(v, 2) for v in p["point"]]
        edges = {"near": [near]} if self.where == "near" else {"face": p["select"]}
        S.do({"do": "add_feature", "part": p["part"], "feature": {"type": self.kind, "edges": edges, "r" if self.kind == "fillet" else "d": num(self.size)}}, note=self.kind)
        return {"FINISHED"}

    invoke = _dialog


class ATLAS_OT_shell(Picked, bpy.types.Operator):
    """Hollow the part out, open at the picked face"""
    bl_idname, bl_label = "atlas.shell", "Hollow out"
    wall: StringProperty(name="Wall", default="2")

    def execute(self, context):
        S.do({"do": "add_feature", "part": S.pick["part"], "feature": {"type": "shell", "open": S.pick["select"], "wall": num(self.wall)}}, note="hollow out")
        return {"FINISHED"}

    invoke = _dialog


class ATLAS_OT_connector(Picked, bpy.types.Operator):
    """Name a point on the picked face, so another part can be joined there"""
    bl_idname, bl_label = "atlas.connector", "Connector"
    name: StringProperty(name="Name", default="mount")
    centre: BoolProperty(name="At the face's centre", default=True)

    def execute(self, context):
        p = S.pick
        uv = face_uv(p)
        if self.centre:
            c = scene.geo(scene.model().components[p["component"]].built).faces[p["face"]].center()
            uv = face_uv({**p, "point": tuple(c)})
        S.do({"do": "add_feature", "part": p["part"], "feature": {"type": "connector", "name": self.name, "face": p["select"], "at": uv}}, note="connector")
        S.opts.show_connectors = True
        return {"FINISHED"}

    invoke = _dialog


class ATLAS_OT_sketch(In3D, bpy.types.Operator):
    """Draw a dimensioned outline on the picked face (or the ground), then give it a height or cut it in"""
    bl_idname, bl_label, bl_options = "atlas.sketch", "Sketch", {"REGISTER", "BLOCKING"}
    shape: EnumProperty(name="Shape", items=[("rect", "Rectangle", ""), ("circle", "Circle", ""), ("line", "Outline", "Click corners, close on the first")])
    part: StringProperty(options={"SKIP_SAVE"})

    def invoke(self, context, event):
        from ..mech.model import part_built
        from ..mech.part import plane_of
        p = S.pick
        self.target, self.plane_sel, self.at = self.part, "XY", None
        if not self.part:
            if not p or not p["flat"] or "library" in S.data["parts"][p["part"]]:
                S.say("Click a flat face of one of your own parts first, or use Add, New part.", True)
                return {"CANCELLED"}
            self.target, self.plane_sel = p["part"], p["select"]
            pl = plane_of(p["select"], part_built(S.data, S.design.params, p["part"]).solid, S.design.params)
            self.mat = scene.matrix(scene.model().components[p["component"]].loc) @ scene.matrix(pl.location)
        else:
            from mathutils import Matrix
            self.mat = Matrix()
        self.pts, self.typed = [], ""
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self._draw, (context,), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _uv(self, context, event):
        o, d = _ray(context, event)
        n, c = self.mat.to_3x3() @ Vector((0, 0, 1)), self.mat.translation
        k = d.dot(n)
        if abs(k) < 1e-6:
            return self.at
        q = self.mat.inverted() @ (o + d * ((c - o).dot(n) / k))
        g = .1 if event.shift else 1.0
        u, v = round(q.x / g) * g, round(q.y / g) * g
        if self.shape == "line" and self.pts and not event.ctrl:
            a = self.pts[-1]
            if abs(u - a[0]) < abs(v - a[1]) * .12:
                u = a[0]
            elif abs(v - a[1]) < abs(u - a[0]) * .12:
                v = a[1]
        return round(u, 3), round(v, 3)

    def _corners(self):
        if not self.pts or self.at is None:
            return []
        a, b = self.pts[0], self.at
        if self.shape == "rect":
            return [a, (b[0], a[1]), b, (a[0], b[1]), a]
        if self.shape == "circle":
            r = math.dist(a, b)
            return [(a[0] + r * math.cos(t * math.pi / 32), a[1] + r * math.sin(t * math.pi / 32)) for t in range(65)]
        return [*self.pts, b]

    def _draw(self, context):
        from .gpu2d import Mesh, draw_text, pixels
        region, rv = context.region, context.region_data
        px = lambda p: vu.location_3d_to_region_2d(region, rv, self.mat @ Vector((*p, 0)))
        k, m, c = context.preferences.system.ui_scale, Mesh(), (1, .62, .05, 1)
        pts = [q for q in (px(p) for p in self._corners()) if q]
        m.line([tuple(p) for p in pts], 2.4 * k, c)
        if self.at and (q := px(self.at)):
            m.fan(tuple(q), 4 * k, c, 12)
        pixels(region, m)
        if self.pts and self.at and (q := px(self.at)):
            a, b = self.pts[-1], self.at
            t = self.typed or {"rect": f"{abs(b[0] - a[0]):g} × {abs(b[1] - a[1]):g}", "circle": f"Ø {2 * math.dist(a, b):g}"}.get(self.shape, f"{math.dist(a, b):g}")
            draw_text(q.x + 12 * k, q.y + 10 * k, t + " mm", 14 * k, c)
        draw_text(14, 14, "Click to draw. Type a size and press Enter for an exact one (40, or 40x25). Shift: 0.1 mm steps. Esc cancels.", 13 * k, (1, .8, .4, 1))

    def leave(self, context):
        self._end(None)

    @while_shown
    def modal(self, context, event):
        context.area.tag_redraw()
        if event.type == "LEFTMOUSE" and over_controls(context, event):
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self.at = self._uv(context, event)
            return {"PASS_THROUGH"}
        elif event.type in ("ESC", "RIGHTMOUSE") and event.value == "PRESS":
            return self._end({"CANCELLED"})
        elif event.type == "BACK_SPACE" and event.value == "PRESS":
            self.typed = self.typed[:-1]
        elif event.value == "PRESS" and event.unicode and event.unicode in "0123456789.x":
            self.typed += event.unicode
        elif event.type in ("RET", "NUMPAD_ENTER") and event.value == "PRESS" and self.pts:
            if self.typed:
                self._exact()
            return self._click(context)
        elif event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.at = self._uv(context, event)
            return self._click(context)
        elif event.type in ("WHEELUPMOUSE", "WHEELDOWNMOUSE", "MIDDLEMOUSE"):
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}

    def _exact(self):
        a, b = self.pts[-1], self.at
        try:
            v = [float(x) for x in self.typed.split("x") if x]
        except ValueError:
            v = []
        self.typed = ""
        if not v:
            return
        if self.shape == "rect":
            w, h = v[0], v[-1]
            self.at = a[0] + math.copysign(w, b[0] - a[0] or 1), a[1] + math.copysign(h, b[1] - a[1] or 1)
        elif self.shape == "circle":
            self.at = a[0] + v[0] / 2, a[1]
        else:
            d = math.dist(a, b) or 1
            self.at = a[0] + (b[0] - a[0]) * v[0] / d, a[1] + (b[1] - a[1]) * v[0] / d

    def _click(self, context):
        if self.at is None:
            return {"RUNNING_MODAL"}
        if not self.pts:
            self.pts = [self.at]
            return {"RUNNING_MODAL"}
        if self.at == self.pts[-1]:
            return {"RUNNING_MODAL"}
        if self.shape == "line":
            if math.dist(self.at, self.pts[0]) > .6 or len(self.pts) < 3:
                self.pts.append(self.at)
                return {"RUNNING_MODAL"}
        f = outline(self.shape, self.pts, self.at)
        self._end(None)
        bpy.ops.atlas.extrude("INVOKE_DEFAULT", part=self.target, sketch=json.dumps({"type": "sketch", "plane": self.plane_sel, **f}), first=bool(self.part))
        return {"FINISHED"}

    def _end(self, result):
        if self.handle:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        return result


def outline(shape, pts, end) -> dict:
    """A fully constrained sketch: every size and position is a dimension you can edit later."""
    r = lambda v: round(float(v), 3)
    points = {"o": [0, 0]}
    cons = [{"type": "fix", "of": ["o"]}]

    def place(name, p):
        for t, v in (("dx", p[0]), ("dy", p[1])):
            cons.append({"type": t, "of": ["o", name], "value": r(v)})

    if shape == "circle":
        points["c"] = [r(v) for v in pts[0]]
        place("c", pts[0])
        rad = math.dist(pts[0], end)
        cons.append({"type": "diameter", "of": ["round"], "value": r(2 * rad)})
        return {"points": points, "curves": {"round": {"circle": ["c"], "r": r(rad)}}, "constraints": cons}
    if shape == "rect":
        a, b = pts[0], end
        x0, x1, y0, y1 = min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    else:
        corners = list(pts)
    names = [f"p{i + 1}" for i in range(len(corners))]
    points.update({n: [r(c) for c in p] for n, p in zip(names, corners)})
    curves = {}
    for i, n in enumerate(names):
        curves[f"l{i + 1}"] = {"line": [n, names[(i + 1) % len(names)]]}
    place("p1", corners[0])
    if shape == "rect":
        cons += [{"type": t, "of": [k]} for t, k in (("horizontal", "l1"), ("vertical", "l2"), ("horizontal", "l3"), ("vertical", "l4"))]
        cons += [{"type": "length", "of": ["l1"], "value": r(x1 - x0)}, {"type": "length", "of": ["l2"], "value": r(y1 - y0)}]
    else:
        for i in range(1, len(corners)):
            a, b = corners[i - 1], corners[i]
            if a[1] == b[1]:
                cons += [{"type": "horizontal", "of": [f"l{i}"]}, {"type": "dx", "of": [names[i - 1], names[i]], "value": r(b[0] - a[0])}]
            elif a[0] == b[0]:
                cons += [{"type": "vertical", "of": [f"l{i}"]}, {"type": "dy", "of": [names[i - 1], names[i]], "value": r(b[1] - a[1])}]
            else:
                cons += [{"type": t, "of": [names[i - 1], names[i]], "value": r(b[j] - a[j])} for j, t in enumerate(("dx", "dy"))]
    return {"points": points, "curves": curves, "constraints": cons}


class ATLAS_OT_extrude(bpy.types.Operator):
    """Turn the outline into material, or cut it away"""
    bl_idname, bl_label, bl_options = "atlas.extrude", "Extrude", {"REGISTER", "INTERNAL"}
    part: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    sketch: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    first: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    op: EnumProperty(name="Do", items=[("add", "Add material", ""), ("cut", "Cut away", "")])
    distance: StringProperty(name="Distance", default="5")

    def draw(self, context):
        if not self.first:
            self.layout.prop(self, "op", expand=True)
        self.layout.prop(self, "distance")

    def execute(self, context):
        from ..doc import fresh_id
        ids = {f["id"] for f in S.data["parts"][self.part]["features"]}
        sid = fresh_id(ids, "sketch_")
        S.do({"do": "add_feature", "part": self.part, "feature": {"id": sid, **json.loads(self.sketch)}},
             {"do": "add_feature", "part": self.part, "feature": {"type": "extrude", "sketch": sid, "distance": num(self.distance), "op": self.op}}, note="sketch and extrude")
        return {"FINISHED"}

    invoke = _dialog


_mat_items: list = []


def _materials(self=None, context=None):
    from ..mech.model import MATERIALS
    if not _mat_items:
        _mat_items.extend((k, k, f"{v[0]:g} g/cm³, yields at {v[1]} MPa") for k, v in MATERIALS.items())
    return _mat_items


class ATLAS_OT_new_part(bpy.types.Operator):
    """Start a new part from a block, a cylinder or a sketch"""
    bl_idname, bl_label, bl_options = "atlas.new_part", "New part", {"REGISTER"}
    name: StringProperty(name="Name", default="part")
    material: EnumProperty(name="Material", items=_materials)
    start: EnumProperty(name="Start with", items=[("box", "Block", ""), ("cylinder", "Cylinder", ""), ("rect", "Sketch: rectangle", ""), ("circle", "Sketch: circle", ""), ("line", "Sketch: outline", "")])
    size: StringProperty(name="Size", default="40 30 10", description="Block: x y z. Cylinder: diameter height")

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def draw(self, context):
        for p in ("name", "material", "start"):
            self.layout.prop(self, p)
        if self.start in ("box", "cylinder"):
            self.layout.prop(self, "size")

    def execute(self, context):
        import re
        name = re.sub(r"[^A-Za-z0-9_]", "_", self.name.strip()) or "part"
        v = [num(x) for x in self.size.replace(",", " ").split()]
        base = {"box": [{"id": "body", "type": "box", "size": (v + [10, 10, 10])[:3]}],
                "cylinder": [{"id": "body", "type": "cylinder", "d": v[0] if v else 10, "h": v[-1] if v else 10}]}.get(self.start, [])
        comps = S.data["assembly"]["components"]
        ground = not any(c.get("ground") for c in comps.values())
        at = None if ground else [round(scene.model().size()[0]) + 20, 0, 0]
        r = S.do({"do": "add_part", "name": name, "title": self.name.strip(), "material": self.material, "features": base},
                 {"do": "add_component", "part": name, "ground": ground, **({"at": at} if at else {})}, note=f"new part {name}")
        if r:
            S.select(f"component:{r[1]}")
            if not base:
                bpy.ops.atlas.sketch("INVOKE_DEFAULT", shape=self.start, part=name)
        return {"FINISHED"}

    invoke = _dialog


class ATLAS_OT_bought_part(bpy.types.Operator):
    """Add a standard part with its real dimensions"""
    bl_idname, bl_label, bl_options = "atlas.bought_part", "Standard part", {"REGISTER"}
    library: EnumProperty(name="Part", items=[(k, t, "") for k, t in (("nut", "Hex nut"), ("washer", "Washer"), ("standoff", "Standoff"), ("cable_gland", "Cable gland"),
                                                                       ("gland_nut", "Cable gland locknut"), ("arduino_uno", "Arduino Uno Rev3"), ("pcb", "This design's circuit board"))])
    size: EnumProperty(name="Size", items=[(s, s, "") for s in ("M2", "M2.5", "M3", "M4", "M5", "M6", "M8")], default="M3")
    gland: EnumProperty(name="Size", items=[("PG7", "PG7", ""), ("PG9", "PG9", "")])
    length: FloatProperty(name="Length", default=10, min=2, max=100)

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def draw(self, context):
        la = self.layout
        la.prop(self, "library")
        if self.library in ("nut", "washer", "standoff"):
            la.prop(self, "size")
        if self.library in ("cable_gland", "gland_nut"):
            la.prop(self, "gland")
        if self.library == "standoff":
            la.prop(self, "length")

    def execute(self, context):
        p = {"size": self.size} if self.library in ("nut", "washer", "standoff") else {"size": self.gland} if "gland" in self.library else {}
        if self.library == "standoff":
            p["length"] = self.length
        name = "_".join([self.library, *[str(v).replace(".", "_") for v in p.values()]])
        cmds = [] if name in S.data["parts"] else [{"do": "add_bought_part", "name": name, "library": self.library, "params": p}]
        r = S.do(*cmds, {"do": "add_component", "part": name, "at": [round(scene.model().size()[0]) + 20 if scene.model().components else 0, 0, 0]}, note=f"add {name}")
        if r:
            S.opts.show_connectors = True
            S.select(f"component:{r[-1]}")
        return {"FINISHED"}

    invoke = _dialog


class ATLAS_OT_join(In3D, bpy.types.Operator):
    """Join two parts: click a connector on each. They turn to face each other and meet exactly"""
    bl_idname, bl_label, bl_options = "atlas.join", "Join", {"REGISTER", "BLOCKING"}
    screw: BoolProperty(options={"SKIP_SAVE"})

    def invoke(self, context, event):
        self.show = S.opts.show_connectors
        S.opts.show_connectors = True
        S.first_connector = None
        S.choose(())
        S.say("Click the hole the screw head sits on." if self.screw else "Click a connector on the part that stays, then one on the part that moves.")
        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set("CROSSHAIR")
        return {"RUNNING_MODAL"}

    def _near(self, context, event):
        best = None
        for ref, loc in scene.shown_connectors(scene.model()):
            q = scene.project(context.region, context.region_data, tuple(loc.position))
            if q:
                d = math.dist(q, (event.mouse_region_x, event.mouse_region_y))
                depth = (context.region_data.view_matrix @ Vector(tuple(loc.position))).z
                if d < 16 and (best is None or (round(d / 6), -depth) < best[0]):
                    best = ((round(d / 6), -depth), ref)
        return best[1] if best else None

    def leave(self, context):
        self._end(context, None)

    @while_shown
    def modal(self, context, event):
        if event.type in ("ESC", "RIGHTMOUSE"):
            return self._end(context, {"CANCELLED"})
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and not over_controls(context, event):
            ref = self._near(context, event)
            if ref is None:
                S.say("No connector there. Connectors are the blue dots.", True)
            elif self.screw:
                S.do({"do": "add_screw", "hole": ref}, note="screw")
                return self._end(context, {"FINISHED"})
            elif S.first_connector is None:
                S.first_connector = ref
                S.say(f"{ref}. Now click a connector on the other part.")
            elif ref.partition(".")[0] != S.first_connector.partition(".")[0]:
                S.do({"do": "add_joint", "a": S.first_connector, "b": ref, "type": S.opts.joint_type}, note="join")
                return self._end(context, {"FINISHED"})
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}

    def _end(self, context, result):
        S.first_connector = None
        S.opts.show_connectors = self.show
        context.window.cursor_modal_restore()
        redraw()
        return result


class ATLAS_OT_delete3d(In3D, bpy.types.Operator):
    """Remove the selected parts from the assembly"""
    bl_idname, bl_label = "atlas.delete3d", "Delete"

    def execute(self, context):
        ids = [t[10:] for t in S.selected if t.startswith("component:")]
        if ids:
            S.do(*[{"do": "delete_component", "id": i} for i in ids], note="delete")
        return {"FINISHED"}


class ATLAS_OT_hide(In3D, bpy.types.Operator):
    """Choose which parts you see. Hidden parts stay in the design and are still checked"""
    bl_idname, bl_label = "atlas.hide", "Hide"
    what: EnumProperty(items=[("hide", "Hide", "Hide the selected parts (H)"), ("only", "Show only these", "Hide everything except the selected parts (Shift H)"),
                              ("all", "Show all", "Show every hidden part (Alt H)"), ("toggle", "Hide or show", "Hide or show this part")], options={"SKIP_SAVE"})
    id: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return props.bl_rna.properties["what"].enum_items[props.what].description

    def execute(self, context):
        ids = [self.id] if self.id else [t[10:] for t in S.selected if t.startswith("component:")]
        if self.what == "all":
            S.show(show=["*"] if S.hidden else [])
        elif not ids:
            S.say("Click a part first, or drag a box over several.", True)
        elif self.what == "only":
            S.show(only=ids)
        elif self.what == "toggle" and set(view.pick(S.data, ids)) <= set(S.hidden):
            S.show(show=ids)
        else:
            S.show(hide=ids)
            S.say(f"Hid {', '.join(ids[:4])}{' and more' if len(ids) > 4 else ''}. Alt H shows everything again.")
        return {"FINISHED"}


class ATLAS_OT_menu3d(In3D, bpy.types.Operator):
    """What you can do with the part under the mouse"""
    bl_idname, bl_label, bl_options = "atlas.menu3d", "Menu", {"INTERNAL"}

    def invoke(self, context, event):
        p = face_under(context, event)
        if p and f"component:{p['component']}" not in S.selected:
            S.pick = p
            S.select(f"component:{p['component']}")
        return bpy.ops.wm.call_menu(name="ATLAS_MT_part")


class ATLAS_OT_frame(In3D, bpy.types.Operator):
    """Fit the assembly in the view"""
    bl_idname, bl_label = "atlas.frame", "Show all"

    def execute(self, context):
        frame_all(context.area)
        return {"FINISHED"}


def frame_all(area):
    m = scene.model()
    shown = scene.shown(m) if m else {}
    if not shown:
        return
    from ..mech.model import _aabb
    off = scene.offsets()
    pts = []
    for c in shown.values():
        b, o = _aabb(c), off.get(c.id, Vector())
        pts += [Vector(b[:3]) + o, Vector(b[3:]) + o]
    rv = area.spaces.active.region_3d
    rv.view_location, rv.view_distance = framing(area, pts, rv.view_rotation)
    area.tag_redraw()


def framing(area, pts, turn) -> tuple[Vector, float]:
    """Where to look, and from how far, to fit these points left of the side panel."""
    lo, hi = (Vector(tuple(f(p[i] for p in pts) for i in range(3))) for f in (min, max))
    centre = (lo + hi) / 2
    region = next(r for r in area.regions if r.type == "WINDOW")
    side = next((r.width for r in area.regions if r.type == "UI"), 0)
    w, h = max(region.width - max(side, 0), 50), max(region.height, 50)
    distance = max((hi - lo).length * .85 * max(region.width, h) / min(w, h) * area.spaces.active.lens / 50, 10)
    if side > 1:
        right = turn @ Vector((1, 0, 0))
        centre += right * (side / 2) * distance * 36 / area.spaces.active.lens / max(region.width, h)
    return centre, distance


def _pixel(area):
    """Millimetres per pixel at the point the view turns around."""
    sp, region = area.spaces.active, next(r for r in area.regions if r.type == "WINDOW")
    return sp.region_3d.view_distance * 72 / sp.lens / max(region.width, region.height)     # a 3D view shows twice what a 36 mm camera would


def see_far(area):
    sp = area.spaces.active
    if want := view.reach(sp.region_3d.view_distance, sp.clip_start, sp.clip_end):
        sp.clip_start, sp.clip_end = want
        area.tag_redraw()


def zoom(area, factor):
    """Scale about the middle of what is visible, left of the side panel."""
    rv = area.spaces.active.region_3d
    side = next((r.width for r in area.regions if r.type == "UI" and r.width > 1), 0)
    before = _pixel(area)
    rv.view_distance = min(max(rv.view_distance * factor, .5), 1e5)
    rv.view_location += rv.view_rotation @ Vector((side / 2 * (_pixel(area) - before), 0, 0))
    area.tag_redraw()


class ATLAS_OT_pinch3d(In3D, bpy.types.Operator):
    """Zoom to the mouse, as far as the fingers spread. Blender's own is many times faster at the top of the window than at the bottom"""
    bl_idname, bl_label, bl_options = "atlas.pinch3d", "Pinch", {"INTERNAL"}

    def invoke(self, context, event):
        rv, inputs = context.region_data, context.preferences.inputs
        if rv is None or rv.view_perspective == "CAMERA" or context.space_data.region_quadviews:
            return {"PASS_THROUGH"}
        larger = gpu2d.pinched(event)
        far = min(max(rv.view_distance * (larger if inputs.invert_mouse_zoom else 1 / larger), .5), 1e5)
        if inputs.use_zoom_to_mouse:
            # Blender's own matrices lag behind: several pinches can come before it draws again.
            mouse = Vector((event.mouse_region_x - context.region.width / 2, event.mouse_region_y - context.region.height / 2, 0)) * _pixel(context.area)
            rv.view_location += rv.view_rotation @ mouse * (1 - far / rv.view_distance)
        rv.view_distance = far
        context.area.tag_redraw()
        return {"FINISHED"}


class DragView(In3D):
    bl_options = {"INTERNAL", "BLOCKING", "GRAB_CURSOR"}

    def invoke(self, context, event):
        self.area = context.area
        rv = context.area.spaces.active.region_3d
        self.at, self.moved, self.free = (event.mouse_x, event.mouse_y), False, False
        self.start = rv.view_distance, rv.view_location.copy()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def leave(self, context):
        context.window.cursor_modal_restore()
        self.area.header_text_set(None)

    @while_shown
    def modal(self, context, event):
        if event.type == "MOUSEMOVE":
            dx, dy = event.mouse_x - self.at[0], event.mouse_y - self.at[1]
            if self.moved or self.free or max(abs(dx), abs(dy)) > 4 * context.preferences.system.ui_scale:
                self.moved, self.at = True, (event.mouse_x, event.mouse_y)
                self.drag(context.area, dx, dy)
        elif event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            rv = context.area.spaces.active.region_3d
            rv.view_distance, rv.view_location = self.start
            return self.finish(context)
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self.moved or self.free or self.click(context):
                return self.finish(context)
        return {"RUNNING_MODAL"}

    def finish(self, context):
        self.leave(context)
        context.area.tag_redraw()
        return {"FINISHED"}


class ATLAS_OT_zoom3d(DragView, bpy.types.Operator):
    """Click to zoom, or hold and drag up or down"""
    bl_idname, bl_label = "atlas.zoom3d", "Zoom"
    out: BoolProperty(options={"SKIP_SAVE"})

    def click(self, context):
        zoom(context.area, 1.25 if self.out else .8)
        return True

    def drag(self, area, dx, dy):
        zoom(area, 2 ** (-dy / 200))


class ATLAS_OT_pan3d(DragView, bpy.types.Operator):
    """Hold and drag to move the view, or click once, move the mouse, and click again to stop"""
    bl_idname, bl_label = "atlas.pan3d", "Pan"

    def click(self, context):
        self.free = True
        context.window.cursor_modal_set("SCROLL_XY")
        context.area.header_text_set("Move the mouse to pan. Click to stop, Esc to go back.")
        return False

    def drag(self, area, dx, dy):
        rv = area.spaces.active.region_3d
        rv.view_location -= rv.view_rotation @ Vector((dx, dy, 0)) * _pixel(area)
        area.tag_redraw()


def _button_spots(context):
    """Centres of the view buttons in the 3D view, top to bottom, and the pixel size they scale with."""
    prefs, region = context.preferences, context.region
    u = prefs.system.ui_scale
    side = next((r.width for r in context.area.regions if r.type == "UI" and r.width > 1), 0)
    top = sum(r.height for r in context.area.regions if r.type in {"HEADER", "TOOL_HEADER"} and r.height > 1)
    x, y = region.width - side - 22.5 * u, region.height - top - (10 + prefs.view.gizmo_size_navigate_v3d / 2) * 2.2 * u
    return [(round(x), round(y - 30 * u * i)) for i in range(5)], u


def over_controls(context, event) -> bool:
    """Whether the mouse is on the view buttons, the axis ball or a panel, so a running tool should let the click through."""
    if not on_canvas(context, event):
        return True
    if not context.space_data.show_gizmo_navigate:
        return False
    spots, u = _button_spots(context)
    mx, my = event.mouse_x - context.region.x, event.mouse_y - context.region.y
    if any(math.dist((mx, my), s) <= 15 * u for s in spots):
        return True
    ball = context.preferences.view.gizmo_size_navigate_v3d * u
    return mx > spots[0][0] + 22.5 * u - ball - 20 * u and my > spots[0][1] + 15 * u


class ATLAS_GGT_view(bpy.types.GizmoGroup):
    bl_idname, bl_label = "ATLAS_GGT_view", "View buttons"
    bl_space_type, bl_region_type, bl_options = "VIEW_3D", "WINDOW", {"PERSISTENT", "SCALE"}

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.space_data.show_gizmo_navigate

    def setup(self, context):
        def button(icon, op, **props):
            g = self.gizmos.new("GIZMO_GT_button_2d")
            g.icon, g.draw_options, g.scale_basis, g.show_drag = icon, {"BACKDROP", "OUTLINE"}, 14, False
            g.color, g.alpha, g.color_highlight, g.alpha_highlight = (0, 0, 0), 0, (.5, .5, .5), .5
            p = g.target_set_operator(op)
            for k, v in props.items():
                setattr(p, k, v)
            return g
        self.column = [button("ZOOM_IN", "atlas.zoom3d"), button("ZOOM_OUT", "atlas.zoom3d", out=True), button("VIEW_PAN", "atlas.pan3d"), button("FULLSCREEN_ENTER", "atlas.frame")]
        self.flat, self.deep = button("VIEW_ORTHO", "view3d.view_persportho"), button("VIEW_PERSPECTIVE", "view3d.view_persportho")

    def draw_prepare(self, context):
        spots, _ = _button_spots(context)
        deep = context.region_data.is_perspective
        self.flat.hide, self.deep.hide = deep, not deep
        for (x, y), g in zip(spots, [*self.column, self.deep if deep else self.flat]):
            g.matrix_basis = Matrix.Translation((x, y, 0))
            g.alpha = .55 if S.opts.style3d == "drawing" else 0     # the icons are white, and so is that paper


CLASSES = (ATLAS_OT_pinch3d, ATLAS_OT_zoom3d, ATLAS_OT_pan3d, ATLAS_GGT_view, ATLAS_OT_pick, ATLAS_OT_hole, ATLAS_OT_boss, ATLAS_OT_edge, ATLAS_OT_shell, ATLAS_OT_connector, ATLAS_OT_sketch, ATLAS_OT_extrude, ATLAS_OT_new_part,
           ATLAS_OT_bought_part, ATLAS_OT_join, ATLAS_OT_delete3d, ATLAS_OT_hide, ATLAS_OT_menu3d, ATLAS_OT_frame)
_keys: list = []
_had: dict = {}
TOOLS = ("builtin.select", "builtin.select_box", "builtin.select_circle", "builtin.select_lasso", "atlas.drag_face", "builtin.move", "builtin.rotate", "builtin.scale", "builtin.scale_cage", "builtin.transform",
         "builtin.primitive_cube_add", "builtin.primitive_cone_add", "builtin.primitive_cylinder_add", "builtin.primitive_uv_sphere_add", "builtin.primitive_ico_sphere_add", "builtin.annotate", "builtin.annotate_line", "builtin.annotate_polygon", "builtin.annotate_eraser",
         "builtin.measure")


def _buttons(on: bool):
    """The buttons on the left of the model view: only those that do something to a design."""
    from bl_ui.space_toolsystem_toolbar import VIEW3D_PT_tools_active as bar
    from bl_ui.space_toolsystem_toolbar import _defs_view3d_generic
    _had.setdefault("OBJECT", bar._tools["OBJECT"])
    bar._tools["OBJECT"] = [*bar._tools_select, None, *bar._tools_transform, None, *bar._tools_annotate, _defs_view3d_generic.ruler, None, bar._tools_view3d_add] if on else _had["OBJECT"]


def usable_button(area):
    """Go back to selecting if the button that was left on is one Atlas doesn't have."""
    if (tool := bpy.context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)) and tool.idname not in TOOLS:
        region = next(r for r in area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(area=area, region=region):
            bpy.ops.wm.tool_set_by_id(name="builtin.select_box", space_type="VIEW_3D")


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    _buttons(True)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is None:
        return
    km = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
    km2 = kc.keymaps.new(name="Object Mode", space_type="EMPTY")
    for m, op, typ, val, mods, props in (
            (km, "atlas.pick", "LEFTMOUSE", "CLICK", {}, {}), (km, "atlas.pick", "LEFTMOUSE", "CLICK", {"shift": True}, {"extend": True}),
            (km2, "atlas.delete3d", "X", "PRESS", {}, {}), (km2, "atlas.delete3d", "DEL", "PRESS", {}, {}), (km, "atlas.frame", "HOME", "PRESS", {}, {}), (km, "atlas.pinch3d", "TRACKPADZOOM", "ANY", {}, {}), (km2, "atlas.menu3d", "RIGHTMOUSE", "PRESS", {}, {}),
            (km2, "atlas.hide", "H", "PRESS", {}, {"what": "hide"}), (km2, "atlas.hide", "H", "PRESS", {"shift": True}, {"what": "only"}), (km2, "atlas.hide", "H", "PRESS", {"alt": True}, {"what": "all"}),
            (km2, "atlas.group", "G", "PRESS", {"ctrl": True}, {}),
            (km2, "wm.call_menu", "A", "PRESS", {"shift": True}, {"name": "ATLAS_MT_add"})):
        it = m.keymap_items.new(op, typ, val, head=True, **mods)
        for k, v in props.items():
            setattr(it.properties, k, v)
        _keys.append((m, it))


def unregister():
    _buttons(False)
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
