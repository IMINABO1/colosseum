"""Take hold of a face and drag it: the dimension that sets it changes. An arrow on the picked face does the same."""
from __future__ import annotations

import math
import textwrap
import time

import blf
import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from mathutils import Matrix, Vector

from ..doc import CommandError
from ..mech.part import FeatureError
from ..mech.push import Pull
from . import motion, scene
from .edit3d import In3D, Picked, face_under, num, over_controls, selector
from .state import S, redraw, while_shown

MOVERS = {"builtin.move", "builtin.rotate", "builtin.scale", "builtin.scale_cage", "builtin.transform"}
QUICK = .3          # seconds that building the part may take for it to change under the mouse
INK, WRONG = (1, .62, .05, 1), (1, .25, .18, 1)


def hold(pick: dict):
    """The picked face with the dimensions that could move it, or None after saying why it can't be moved."""
    from ..mech.push import Face
    if S.opts.explode > 0 or scene.posed():
        return S.say("The parts aren't in their own places now. Set Explode to 0, or put the movement back to its start, then drag the face.", True)
    try:
        return Face(S.data, pick["part"], pick["select"], pick["point"])
    except CommandError as e:
        return S.say(str(e)[0].upper() + str(e)[1:], True)


def settle(pick: dict, part, by: float):
    """Keep hold of a face where it has gone."""
    c = scene.model().components.get(pick["component"])
    if c is None or not c.built.solid.faces():
        return
    from build123d import Vector as V
    near, p = c.built.solid, V(*pick["point"]) + part.way * by
    face = min(near.faces(), key=lambda f: (f.distance_to(p) > .05, 1 - f.normal_at(f.center()).dot(part.way) if part.flat else 0, f.distance_to(p)))
    p = V(*face.distance_to_with_closest_points(p)[1])
    way, sides = tuple(face.normal_at(p)), getattr(scene.geo(c.built), "faces", None) or []
    S.pick = {**pick, "point": tuple(p), "normal": way, "flat": bool(face.is_planar), "select": selector(near, tuple(p), way, face.is_planar),
              "face": next((i for i, f in enumerate(sides) if f.wrapped.IsSame(face.wrapped)), pick["face"])}
    redraw()


class ATLAS_OT_push(In3D, bpy.types.Operator):
    """Drag a face of a part to make it longer, thicker or wider. The dimension that sets the face changes"""
    bl_idname, bl_label, bl_options = "atlas.push", "Drag a face", {"INTERNAL", "BLOCKING"}
    picked: BoolProperty(description="Hold the face that is picked already", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        if not self.picked:
            if over_controls(context, event):
                return {"PASS_THROUGH"}
            pick = face_under(context, event)
            S.select(f"component:{pick['component']}" if pick else None)
            S.pick = pick
            redraw()
        self.pick = S.pick
        if not self.pick or S.refused():
            return {"FINISHED"}
        self.held = hold(self.pick)
        if self.held is None:
            return {"CANCELLED"}
        c = scene.model().components[self.pick["component"]]
        self.at = scene.matrix(c.loc)
        self.foot, self.way = self.at @ Vector(self.held.at), (self.at.to_3x3() @ Vector(self.held.way)).normalized()
        self.start, self.pull = (event.mouse_x, event.mouse_y), Pull.seen(self.foot, self.way, context.region_data.view_rotation @ Vector((1, 0, 0)), context.region_data.perspective_matrix, (context.region.width, context.region.height))
        self.which, self.by, self.typed, self.moved, self.far = 0, 0.0, "", False, False
        self.shown, self.cost, self.since, self.wrong = 0.0, 0.0, time.time(), ""
        self.hits = ""
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self._draw, (context,), "WINDOW", "POST_PIXEL")
        self.timer = context.window_manager.event_timer_add(.04, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    @property
    def now(self):
        return self.held.ways[self.which]

    def _dragged(self, event, step=.5) -> float:
        by, most = self.pull.by(event.mouse_x - self.start[0], event.mouse_y - self.start[1]), self.held.furthest
        self.far = abs(by) > most
        return self.now.snapped(min(max(by, -most), most), step)

    def _set(self, by: float):
        if abs(by - self.by) > 1e-9:
            self.by, self.since = by, time.time()

    @while_shown
    def modal(self, context, event):
        context.area.tag_redraw()
        if event.type == "TIMER":
            self._show()
        elif event.type == "MOUSEMOVE":
            far = math.dist(self.start, (event.mouse_x, event.mouse_y)) > 4 * context.preferences.system.ui_scale
            self.moved = self.moved or far
            if self.moved and not self.typed:
                self._set(self._dragged(event, .1 if event.shift else .5))
        elif event.value == "PRESS" and event.type in ("ESC", "RIGHTMOUSE"):
            return self._end({"CANCELLED"})
        elif event.value == "PRESS" and event.type == "TAB":
            self.which, self.typed = (self.which + 1) % len(self.held.ways), ""
            self._set(self._dragged(event) if self.moved else 0.0)
            self.shown = None
        elif event.value == "PRESS" and event.type == "BACK_SPACE":
            self.typed = self.typed[:-1]
            self._typed()
        elif event.value == "PRESS" and event.unicode and event.unicode in ("mM0123456789." if self.now.stops else "0123456789.-"):
            self.typed += event.unicode.upper()
            self._typed()
        elif event.value == "PRESS" and event.type in ("RET", "NUMPAD_ENTER"):
            return self._commit()
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and not self.typed:
            return self._commit() if self.moved else self._end({"FINISHED"})
        elif event.type == "LEFTMOUSE" and event.value == "PRESS":
            return self._commit()
        return {"RUNNING_MODAL"}

    def _typed(self):
        try:
            self._set(self.now.to(self.typed if self.now.stops else float(self.typed)))
        except (CommandError, ValueError):
            pass

    def _show(self):
        """Build the part as it would be: at once if that is quick, else when the mouse rests."""
        if self.by == self.shown or self.cost > QUICK and time.time() - self.since < .25:
            return
        from ..expr import ExprError, resolve_params
        from ..mech.part import build_part
        self.shown, begun = self.by, time.time()
        try:
            steps, params = self.held.moved(self.now, self.by)
            built = build_part({"features": steps}, resolve_params(params), S.data.get("solids")) if self.by else None
            scene.trial(self.pick["part"], built)
            self.wrong, self.hits = "", self._runs_into(built)
        except (FeatureError, ExprError) as e:
            self.wrong, self.hits = str(e), ""
            scene.trial(None)
        self.cost = time.time() - begun

    def _runs_into(self, built) -> str:
        if built is None:
            return ""
        try:
            return hits_in_words(self.pick["component"], *scene.model().would_hit(self.pick["component"], built))
        except Exception:       # a shape that can't be meshed; the checks say what is wrong with it afterwards
            return ""

    def _commit(self):
        by, way, pick, held = self.by, self.now, self.pick, self.held
        if self.typed:
            try:
                by = way.to(self.typed if way.stops else float(self.typed))
            except (CommandError, ValueError) as e:
                self.wrong, self.typed = str(e) if isinstance(e, CommandError) else f"{self.typed} isn't a number", ""
                return {"RUNNING_MODAL"}
        hits = self.hits if self.shown == by else ""
        self._end(None)
        if push(pick, held, self.which, by) and hits:
            S.say(f"{way.said(by)}. {hits} Ctrl Z takes it back.", True)
        return {"FINISHED"}

    def leave(self, context):
        self._end(None)

    def _end(self, result):
        if self.handle:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            bpy.context.window_manager.event_timer_remove(self.timer)
            self.handle = None
            scene.trial(None)
        redraw()
        return result

    def _draw(self, context):
        from .gpu2d import Mesh, box, draw_text, floor, pixels
        region, rv, k = context.region, context.region_data, context.preferences.system.ui_scale
        room = region.width - next((r.width for r in context.area.regions if r.type == "UI" and r.width > 1), 0)
        wide = lambda t, size: (blf.size(0, size), blf.dimensions(0, t)[0])[1]
        px = lambda p: scene.project(region, rv, self.at @ Vector(p))
        m, c, gone = Mesh(), WRONG if self.wrong else INK, Vector(self.held.way) * self.by
        for e in self.held.group[0][0].edges():
            pts = [q for q in (px(Vector(p) + gone) for p in map(tuple, e.positions([i / 16 for i in range(17)]))) if q]
            m.line([tuple(p) for p in pts], 2.4 * k, c)
        a, b = px(Vector(self.held.at)), px(Vector(self.held.at) + gone)
        if a and b and self.by:
            m.line([tuple(a), tuple(b)], 1.6 * k, c)
            m.fan(tuple(b), 4 * k, c, 12)
        pixels(region, m)
        text = f"{self.now.name}: {self.typed}" if self.typed else self.now.said(self.by)
        if b or a:
            q, w = b or a, wide(text, 14 * k)
            x = max(min(q.x + 14 * k, room - w - 70 * k), 10 * k)
            box(region, x - 6 * k, q.y + 7 * k, w + 12 * k, 22 * k, (.03, .04, .05, .8), None, 4)
            draw_text(x, q.y + 13 * k, text, 14 * k, c)
        others = f" Tab: change {self.held.ways[(self.which + 1) % len(self.held.ways)].name} instead." if len(self.held.ways) > 1 else ""
        size = "a thread such as M4" if self.now.stops else "the new size"
        hint = f"It doesn't fit: {self.wrong}." if self.wrong else f"That's as far as a drag goes. Type {size} and press Enter to go further. Esc cancels." if self.far and not self.typed else f"{self.now.name} sets this face. Type {size} and press Enter for an exact one.{others} Shift: 0.1 mm steps. Esc cancels."
        lines = textwrap.wrap(hint, max(int((room - 28 * k) / wide(hint, 13 * k) * len(hint)) - 1, 20))
        if self.hits and not self.wrong:
            lines = textwrap.wrap(self.hits, max(int((room - 28 * k) / wide(self.hits, 13 * k) * len(self.hits)) - 1, 20)) + lines
        for i, line in enumerate(reversed(lines)):
            y = floor(region, 12 * k) + 20 * i * k
            box(region, 8 * k, y - 5 * k, wide(line, 13 * k) + 12 * k, 20 * k, (.03, .04, .05, .8), None, 0)
            draw_text(14 * k, y, line, 13 * k, WRONG if self.wrong or line in self.hits else (1, .8, .4, 1))


def hits_in_words(id: str, hits: list[str], all_of_them: bool) -> str:
    if not hits:
        return ""
    more = len(hits) - 2
    return f"{id} now runs into {' and '.join(hits) if len(hits) < 3 else f'{hits[0]}, {hits[1]}'}" + (f" and {'' if all_of_them else 'at least '}{more} more" if more > 0 else "" if all_of_them else " and maybe more") + "."


def push(pick: dict, held, which: int, by: float) -> bool:
    way = held.ways[which]
    if way.becomes(by) == way.value:
        return False
    out = S.do({"do": "move_face", "part": pick["part"], "face": {**(pick["select"] if isinstance(pick["select"], dict) else {}), "near": [round(v, 4) for v in held.at]}, "by": by, "way": which}, note=way.said(by))
    if not out:
        return False
    settle(pick, held, by)
    S.say(out[0].partition(" Other ways: ")[0])
    return True


_ways: list = [("0", "", "")]


class ATLAS_OT_push_exact(Picked, bpy.types.Operator):
    """Type the size that sets the picked face, instead of dragging it"""
    bl_idname, bl_label = "atlas.push_exact", "Set its size"
    way: EnumProperty(name="Dimension", items=lambda self, context: _ways, update=lambda self, context: setattr(self, "size", str(self.held.ways[int(self.way)].becomes(0.0)) if self.held else self.size))
    size: StringProperty(name="Becomes", description="In mm, or a thread such as M4 for a threaded hole")
    held = None

    def invoke(self, context, event):
        type(self).held = hold(S.pick)
        if self.held is None or S.refused():
            return {"CANCELLED"}
        _ways[:] = [(str(i), w.name, "Moves the least else" if i == 0 else "") for i, w in enumerate(self.held.ways)]
        self.way = "0"
        self.size = str(self.held.ways[0].becomes(0.0))
        return context.window_manager.invoke_props_dialog(self, width=300)

    def execute(self, context):
        way = self.held.ways[int(self.way)]
        try:
            by = way.to(self.size.strip().upper() if way.stops else num(self.size))
        except CommandError as e:
            S.say(str(e)[0].upper() + str(e)[1:], True)
            return {"CANCELLED"}
        push(S.pick, self.held, int(self.way), by)
        return {"FINISHED"}


class ATLAS_GGT_push(bpy.types.GizmoGroup):
    bl_idname, bl_label = "ATLAS_GGT_push", "Arrow on the picked face"
    bl_space_type, bl_region_type, bl_options = "VIEW_3D", "WINDOW", {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
        if tool and tool.idname in MOVERS:      # their own arrows are in the same place, and move the part instead
            return False
        return Picked.poll.__func__(Picked, context) and S.opts.explode == 0 and not scene.posed() and not scene._trial and context.workspace.name != motion.TAB

    def setup(self, context):
        g = self.arrow = self.gizmos.new("GIZMO_GT_arrow_3d")
        g.draw_style, g.length, g.line_width = "NORMAL", .7, 3
        g.color, g.alpha, g.color_highlight, g.alpha_highlight = INK[:3], .9, (1, .85, .4), 1
        g.target_set_operator("atlas.push").picked = True

    def draw_prepare(self, context):
        p = S.pick
        c = scene.model().components.get(p["component"]) if p else None
        if c is None:
            return
        at = scene.matrix(c.loc)
        way = (at.to_3x3() @ Vector(p["normal"])).normalized()
        self.arrow.matrix_basis = Matrix.Translation(at @ Vector(p["point"])) @ way.to_track_quat("Z", "Y").to_matrix().to_4x4()

    refresh = draw_prepare


class ATLAS_TOOL_drag_face(bpy.types.WorkSpaceTool):
    """Drag a face of a part: the dimension that sets it changes. While you drag, type a size for an exact one"""
    bl_space_type, bl_context_mode = "VIEW_3D", "OBJECT"
    bl_idname, bl_label, bl_icon = "atlas.drag_face", "Drag a face", "ops.mesh.extrude_region_move"
    bl_keymap = (("atlas.push", {"type": "LEFTMOUSE", "value": "PRESS"}, None),)


CLASSES = (ATLAS_OT_push, ATLAS_OT_push_exact, ATLAS_GGT_push)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.utils.register_tool(ATLAS_TOOL_drag_face, after={"builtin.transform"})


def unregister():
    try:
        bpy.utils.unregister_tool(ATLAS_TOOL_drag_face)
    except Exception:       # the buttons were put back as Blender has them, without it
        pass
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
