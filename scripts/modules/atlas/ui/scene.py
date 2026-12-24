"""Shows the assembly in Blender's 3D view: exact solids as meshes, their real edges, exploded views and rule marks."""
from __future__ import annotations

import math
import time
from itertools import product

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from .. import view
from ..draw.display import rgb
from . import gpu2d
from .state import S

COLLECTION = "Atlas"
STYLES = (("solid", "Solid", "Shaded solids with their edges"), ("rendered", "Realistic", "Materials and studio light"),
          ("wire", "Blueprint", "Glowing edges on black"), ("drawing", "Service drawing", "Black lines on white, with part numbers"))
_geo: dict[int, "Geo"] = {}
_placed: dict[str, Matrix] = {}
_chosen: set = set()
_explode: tuple = (None, {}, [])


class Geo:
    """Triangles, face numbers and edge lines of one part."""

    def __init__(self, built):
        self.built = built
        self.pieces = [(s, c, f) for s, c, f in built.looks] or [(built.solid, None, None)]
        self.meshes: dict[tuple, bpy.types.Mesh] = {}
        self.lines = self._lines()
        self.batches: dict = {}

    def mesh(self, key, color, finish):
        if key not in self.meshes or not _alive(self.meshes[key]):
            self.meshes[key] = self._mesh(color, finish)
        return self.meshes[key]

    def _mesh(self, color, finish):
        verts, tris, mats, faces, slots = [], [], [], [], []
        self.faces = []
        for shape, c, fin in self.pieces:
            m = material(c or color, fin or finish)
            if m not in slots:
                slots.append(m)
            for solid in shape.solids():
                solid.mesh(.04, .2)
            for face in shape.faces():
                v, t = face.tessellate(.04, .2)
                base = len(verts)
                verts += [(p.X, p.Y, p.Z) for p in v]
                tris += [(a + base, b + base, d + base) for a, b, d in t]
                mats += [slots.index(m)] * len(t)
                faces += [len(self.faces)] * len(t)
                self.faces.append(face)
        me = bpy.data.meshes.new("atlas")
        me.from_pydata(verts, [], tris)
        me.polygons.foreach_set("material_index", mats)
        me.polygons.foreach_set("use_smooth", [True] * len(tris))
        me.attributes.new("atlas_face", "INT", "FACE").data.foreach_set("value", faces)
        for m in slots:
            me.materials.append(m)
        me.update()
        return me

    def _lines(self):
        out = []
        for shape, _, _ in self.pieces:
            for e in shape.edges():
                n = 1 if str(e.geom_type).endswith("LINE") else max(6, min(48, int(e.length / .6)))
                p = [tuple(q) for q in e.positions([i / n for i in range(n + 1)])]
                for a, b in zip(p, p[1:]):
                    out += [a, b]
        return out

    def rings(self):
        """Extra lines round cylinders, so a bore still reads as round without shading."""
        out = []
        for shape, _, _ in self.pieces:
            for f in shape.faces():
                if not any(str(f.geom_type).endswith(k) for k in ("CYLINDER", "CONE", "TORUS", "SPHERE")):
                    continue
                for i in range(12):
                    try:
                        a, b = f.position_at(i / 12, 0.0), f.position_at(i / 12, 1.0)
                    except Exception:
                        break
                    if f.distance_to((a + b) / 2) < .02:
                        out += [tuple(a), tuple(b)]
        return out

    def batch(self, kind="edges"):
        if kind not in self.batches:
            pts = self.lines if kind == "edges" else self.rings()
            sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            self.batches[kind] = batch_for_shader(sh, "LINES", {"pos": pts}) if pts else None
        return self.batches[kind]


def _alive(idb):
    try:
        return idb.name is not None
    except ReferenceError:
        return False


def material(color, finish):
    color = tuple(round(float(c), 3) for c in color[:3])
    name = f"atlas {finish} {color}"
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    metal, rough = {"metal": (1.0, .32), "pcb": (.0, .38), "rubber": (0, .85), "clear": (0, .08)}.get(finish, (0, .48))
    m.metallic, m.roughness = metal * .8, rough
    m.use_nodes = True
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b:
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Metallic"].default_value = metal
        b.inputs["Roughness"].default_value = rough
        if finish == "clear":
            b.inputs["Alpha"].default_value = .35
    return m


def geo(built) -> Geo:
    if id(built) not in _geo or _geo[id(built)].built is not built:
        if len(_geo) > 300:
            _geo.clear()
        _geo[id(built)] = Geo(built)
    return _geo[id(built)]


def matrix(loc) -> Matrix:
    from ..mech.model import _mat
    return Matrix([*[list(map(float, r)) for r in _mat(loc)], [0, 0, 0, 1]])


def collection():
    col = bpy.data.collections.get(COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COLLECTION)
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    return col


def model():
    return S.ctx.model if S.ctx else None


def shown(m) -> dict:
    return {k: c for k, c in m.components.items() if k not in S.hidden}


def placed(cid) -> Matrix:
    return Matrix.Translation(offsets().get(cid, Vector())) @ matrix(model().components[cid].loc)


def where(tag: str) -> tuple[str, list[Vector]] | None:
    """The component a selected thing belongs to and the corners of the box it fills in the model."""
    kind, _, key = tag.partition(":")
    m = model()
    if m is None or kind not in ("component", "symbol", "part") or not S.exists(tag):
        return None
    cid = key if kind == "component" else view.home(S.data, key)
    c = m.components.get(cid)
    if c is None:
        return None
    box = c.built.places.get(key) if kind != "component" else None
    if box is None:
        # The drawn mesh, because measuring the solid here breaks the rule check meshing it on another thread.
        ob = next((o for o in collection().objects if o.get("atlas_id") == cid), None)
        if ob is None:
            return None
        box = tuple(tuple(f(axis) for axis in zip(*ob.bound_box)) for f in (min, max))
    at = placed(cid)
    return cid, [at @ Vector(p) for p in product(*zip(*box))]


def offsets() -> dict:
    """How far each part has moved in the exploded view."""
    global _explode
    amount = S.opts.explode
    if amount <= 0 or model() is None or not model().components:
        return {}
    if _explode[0] is not S.ctx:
        order = model().removal_order()
        _explode = (S.ctx, model().exploded(order), order)
    return {k: Vector(map(float, v)) * amount for k, v in _explode[1].items()}


def sync():
    """Make the 3D view match the design file."""
    from ..mech.hardware import LOOK
    from ..mech.model import material as props
    if S.design is None:
        return
    col, m, off = collection(), model(), offsets()
    want = set()
    for c in m.components.values():
        spec = S.data["parts"][c.part]
        color, finish = LOOK.get(spec.get("library"), (None, None))
        base = props(c.material)
        color, finish = spec.get("color") or color or base[2], finish or base[3]
        g = geo(c.built)
        me = g.mesh((tuple(color), finish), color, finish)
        ob = col.objects.get(f"atlas:{c.id}")
        if ob is None:
            ob = bpy.data.objects.new(f"atlas:{c.id}", me)
            col.objects.link(ob)
        elif ob.data is not me:
            ob.data = me
        ob["atlas_id"] = c.id
        ob.color = (*color[:3], 1)
        mat = Matrix.Translation(off.get(c.id, Vector())) @ matrix(c.loc)
        if ob.matrix_world != mat:
            ob.matrix_world = mat
        ob.hide_viewport = c.id in S.hidden
        _placed[c.id] = mat.copy()
        want.add(ob.name)
    for ob in list(col.objects):
        if ob.name not in want:
            bpy.data.objects.remove(ob)
    follow_selection()


def follow_selection():
    global _chosen
    ids = {t[10:] for t in S.selected if t.startswith("component:")}
    vl = bpy.context.view_layer
    for ob in collection().objects:
        if ob.name in vl.objects:
            sel = ob.get("atlas_id") in ids
            if ob.hide_viewport != (ob.get("atlas_id") in S.hidden):
                ob.hide_viewport = not ob.hide_viewport
            if ob.select_get() != sel:
                ob.select_set(sel)
            if sel and vl.objects.active != ob:
                vl.objects.active = ob
    _chosen = _lit()


follow_selection.on_select = True


def _lit() -> set:
    return {ob.get("atlas_id") for ob in collection().objects if ob.select_get()}


def selected_by_hand():
    """Blender's own tools, such as dragging a box, light up parts without telling us: select those."""
    if S.design is None or any(w.modal_operators for w in bpy.context.window_manager.windows):
        return
    lit = _lit()
    if lit != _chosen:
        S.choose(f"component:{c}" for c in S.data["assembly"]["components"] if c in lit)


def moved_by_hand():
    """Someone dragged a part with Blender's own tools: keep the move if nothing holds the part, else put it back."""
    if S.design is None or S.opts.explode > 0 or any(w.modal_operators for w in bpy.context.window_manager.windows):
        return
    cmds, held = [], []
    joints = S.data["assembly"]["joints"].values()
    from ..mech.commands import _members
    for ob in collection().objects:
        cid = ob.get("atlas_id")
        old = _placed.get(cid)
        if old is None or cid not in S.data["assembly"]["components"]:
            continue
        if max(abs(a - b) for r, q in zip(ob.matrix_world, old) for a, b in zip(r, q)) < 1e-4:
            continue
        if any(cid in _members(j) for j in joints) and not S.data["assembly"]["components"][cid].get("ground"):
            held.append(cid)
            ob.matrix_world = old
            continue
        p, r = ob.matrix_world.to_translation(), ob.matrix_world.to_euler("XYZ")
        ob.matrix_world = Matrix.LocRotScale(p, r, None)
        cmds.append({"do": "move_component", "id": cid, "at": [round(v, 2) for v in p], "rot": _intrinsic(ob.matrix_world)})
    if held:
        S.say(f"{', '.join(held)} is held by a joint. Change the joint's offset or angle, or delete the joint.", True)
    if cmds:
        S.do(*cmds, note="move")


def _intrinsic(m: Matrix):
    """Angles in the order the design file uses (turn about x, then the new y, then the new z)."""
    r = m.to_3x3()
    b = math.asin(max(-1, min(1, r[0][2])))
    if abs(math.cos(b)) > 1e-6:
        a, c = math.atan2(-r[1][2], r[2][2]), math.atan2(-r[0][1], r[0][0])
    else:
        a, c = math.atan2(r[2][1], r[1][1]), 0.0
    return [round(math.degrees(v), 3) for v in (a, b, c)]


def apply_style(*_):
    st = S.opts.style3d
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            sp = area.spaces.active
            sh, ov = sp.shading, sp.overlay
            sh.type = "MATERIAL" if st == "rendered" else "SOLID"
            sh.color_type = "MATERIAL" if st in ("solid", "rendered") else "SINGLE"
            sh.show_xray = st == "wire"
            sh.show_cavity = st == "solid"
            sh.show_shadows = False
            sh.show_object_outline = False
            sh.background_type = "VIEWPORT"
            if st == "wire":
                sh.light, sh.single_color, sh.xray_alpha, sh.background_color = "FLAT", (.0, .25, .32), .04, (.003, .008, .014)
            elif st == "drawing":
                sh.light, sh.single_color, sh.background_color = "FLAT", (1, 1, 1), (1, 1, 1)
            elif st == "solid":
                sh.light, sh.background_color = "STUDIO", (.045, .05, .058)
            elif st == "rendered":
                sh.use_scene_lights = sh.use_scene_world = False
                sh.studio_light, sh.studiolight_intensity, sh.studiolight_background_alpha = "studio.exr", .55, 0
            for name in ("show_floor", "show_axis_x", "show_axis_y"):
                setattr(ov, name, st in ("solid",))
            ov.show_cursor = ov.show_relationship_lines = ov.show_object_origins = ov.show_extras = False
            ov.show_outline_selected = st in ("solid", "rendered")
            area.tag_redraw()


def _rv3d():
    c = bpy.context
    return c.region, c.space_data.region_3d


def draw_view():
    m = model()
    if m is None or S.design is None or bpy.context.space_data.type != "VIEW_3D":
        return
    region, rv = _rv3d()
    st, off = S.opts.style3d, offsets()
    sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    bad = {p for f in S.report.findings if f.domain == "mech" and f.severity == "error" and not f.waived for p in f.where.get("parts", ())}
    gpu.state.blend_set("ALPHA")

    def lines(kind, color, width, only=None):
        sh.bind()
        sh.uniform_float("viewportSize", (region.width, region.height))
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("color", color)
        for c in shown(m).values():
            if only is not None and c.id not in only:
                continue
            b = geo(c.built).batch(kind)
            if b is None:
                continue
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(Matrix.Translation(off.get(c.id, Vector())) @ matrix(c.loc))
                b.draw(sh)

    with gpu.matrix.push_pop_projection():
        proj = gpu.matrix.get_projection_matrix().copy()
        # Pull lines a hair towards the eye, so the faces they border don't hide them.
        proj[2][3] -= 2e-3 if rv.is_perspective else .0015 * rv.view_distance * abs(proj[2][2])
        gpu.matrix.load_projection_matrix(proj)
        if st == "wire":
            gpu.state.depth_test_set("NONE")
            gpu.state.blend_set("ADDITIVE")
            for w, a in ((9, .035), (4.5, .10), (1.3, .75)):
                lines("edges", (.05, .85, 1, a), w)
            lines("rings", (.02, .6, .85, .22), 1.0)
            gpu.state.blend_set("ALPHA")
        elif st != "rendered":
            gpu.state.depth_test_set("LESS_EQUAL")
            lines("edges", (0, 0, 0, 1) if st == "drawing" else (.01, .012, .015, .85), 1.7 if st == "drawing" else 1.2)
        gpu.state.depth_test_set("NONE")
        if bad:
            lines("edges", (1, .18, .12, .55 + .4 * math.sin(time.time() * 5)), 2.0, bad)
        _marks(sh, region, m, off)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def _marks(sh, region, m, off):
    def strip(pts, color, width):
        sh.bind()
        sh.uniform_float("viewportSize", (region.width, region.height))
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("color", color)
        batch_for_shader(sh, "LINES", {"pos": pts}).draw(sh)

    for f in S.report.findings:
        b = f.where.get("box")
        if b and not f.waived:
            q = [(b[i], b[j], b[k]) for i in (0, 3) for j in (1, 4) for k in (2, 5)]
            strip([q[i] for e in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)) for i in e], (1, .2, .1, 1), 2.5)
    if S.opts.explode > 0 and S.opts.style3d in ("drawing", "solid"):
        c = (.3, .3, .3, .8) if S.opts.style3d == "drawing" else (.6, .7, .85, .6)
        for k, v in off.items():
            if v.length > 1 and k not in S.hidden:
                a = Vector(tuple(m.components[k].shape.center()))
                n = max(2, int(v.length / 2))
                strip([a + v * ((2 * i + j) / (2 * n)) for i in range(n) for j in (0, 1)], c, 1.0)
    for _, c in _circuit_marks():
        strip([c[i] for e in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)) for i in e], (1, .62, .05, 1), 2.5)
    p = S.pick
    if p and p["component"] in m.components and S.opts.explode == 0:
        c = m.components[p["component"]]
        g = geo(c.built)
        if p["part"] == c.part and p["face"] < len(getattr(g, "faces", ())):
            face = g.faces[p["face"]]
            pts = []
            for e in face.edges():
                q = [tuple(x) for x in e.positions([i / 24 for i in range(25)])]
                for a, b in zip(q, q[1:]):
                    pts += [a, b]
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(matrix(c.loc))
                strip(pts, (1, .62, .05, 1), 3.0)
                o, n = Vector(p["point"]), Vector(p["normal"])
                strip([o, o + n * 6], (1, .62, .05, 1), 2.0)


def _circuit_marks():
    """Selected circuit parts that have a body on a board you can see."""
    for t in S.selected[:40]:
        if t.startswith(("symbol:", "part:")) and (spot := where(t)) and spot[0] not in S.hidden:
            yield t.partition(":")[2], spot[1]


def project(region, rv, p):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    return location_3d_to_region_2d(region, rv, Vector(p))


def draw_pixels():
    m = model()
    if m is None or S.design is None:
        return
    region, rv = _rv3d()
    k = bpy.context.preferences.system.ui_scale
    if S.opts.style3d == "drawing" and m.components:
        _callouts(region, rv, m, offsets(), k)
    if S.opts.show_connectors:
        _connectors(region, rv, m, k)
    for ref, corners in _circuit_marks():
        if q := max((p for c in corners if (p := project(region, rv, c))), key=lambda p: p.y, default=None):
            blf.size(0, 14 * k)
            w = blf.dimensions(0, ref)[0]
            gpu2d.box(region, q.x - w / 2 - 7 * k, q.y + 12 * k, w + 14 * k, 22 * k, rgb("#c46a00"), None, 5)
            gpu2d.draw_text(q.x, q.y + 23 * k, ref, 14 * k, (1, 1, 1, 1), "c", "c")
    if S.opts.explode == 0:
        for f in S.report.findings:
            b = f.where.get("box")
            q = b and not f.waived and project(region, rv, ((b[0] + b[3]) / 2, (b[1] + b[4]) / 2, b[5]))
            if q:
                blf.size(0, 13 * k)
                w = blf.dimensions(0, f.title)[0]
                gpu2d.box(region, q.x - w / 2 - 8 * k, q.y + 14 * k, w + 16 * k, 22 * k, rgb("#b3261e"), None, 5)
                gpu2d.draw_text(q.x, q.y + 25 * k, f.title, 13 * k, (1, 1, 1, 1), "c", "c")
    msg, bad, at = S.message
    if msg and time.time() - at < (9 if bad else 4):
        blf.size(0, 13 * k)
        w = blf.dimensions(0, msg)[0]
        gpu2d.box(region, 12, 16, w + 24, 26 * k, rgb("#b3261e") if bad else rgb("#1f2937"), None, 6)
        gpu2d.draw_text(24, 16 + 8 * k, msg, 13 * k, (1, 1, 1, 1))


def bill(m) -> list[tuple[int, str, str, str, list[str]]]:
    """Numbered parts list: number, title, quantity, material, component ids."""
    groups: dict[str, list] = {}
    for c in shown(m).values():
        groups.setdefault(c.part, []).append(c)
    out = []
    for i, (name, cs) in enumerate(groups.items(), 1):
        spec = S.data["parts"][name]
        p = spec.get("params", {})
        title = spec.get("title", name)
        if spec.get("library") == "screw":
            title = f"Screw {p.get('size', 'M3')} × {float(p.get('length', 8)):g}"
        out.append((i, title, len(cs), cs[0].material, [c.id for c in cs]))
    return out


def _callouts(region, rv, m, off, k):
    from .gpu2d import Mesh, draw_text, pixels
    ink, spots = (0, 0, 0, 1), []
    rows = bill(m)
    for n, _, _, _, ids in rows:
        best = None
        for cid in ids:
            c = m.components[cid]
            p = project(region, rv, Vector(tuple(c.shape.center())) + off.get(cid, Vector()))
            if p and (best is None or abs(p.x - region.width / 2) > abs(best.x - region.width / 2)):
                best = p
        if best:
            spots.append((n, best))
    if not spots:
        return
    mid = sum(p.x for _, p in spots) / len(spots)
    x0, x1 = min(p.x for _, p in spots), max(p.x for _, p in spots)
    g, r = Mesh(), 13 * k
    marks = []
    for side, group in ((-1, [s for s in spots if s[1].x < mid]), (1, [s for s in spots if s[1].x >= mid])):
        x = max(30 * k, x0 - 130 * k) if side < 0 else min(region.width - 30 * k, x1 + 150 * k)
        ys = []
        for n, p in sorted(group, key=lambda s: -s[1].y):
            y = p.y + 24 * k
            if ys and y > ys[-1] - 2.6 * r:
                y = ys[-1] - 2.6 * r
            ys.append(y)
            g.line([(x - side * r, y), (x - side * 34 * k, y), (p.x, p.y)], 1.2, ink, False)
            g.fan(tuple(p), 2.6 * k, ink, 12)
            marks.append((x, y, n))
    for x, y, _ in marks:
        ring = [(x + r * math.cos(t * math.pi / 16), y + r * math.sin(t * math.pi / 16)) for t in range(32)]
        g.poly(ring, (1, 1, 1, 1), ink, 1.4)
    w, h = 330 * k, 18 * k
    bx, by = 14 * k, 14 * k
    top = by + h * (len(rows) + 1)
    g.poly([(bx, by), (bx + w, by), (bx + w, top), (bx, top)], (1, 1, 1, .95), ink, 1.2)
    for i in range(1, len(rows) + 1):
        g.line([(bx, by + h * i), (bx + w, by + h * i)], 1, (0, 0, 0, .35), False)
    for c in (30, 200, 235):
        g.line([(bx + c * k, by), (bx + c * k, top)], 1, (0, 0, 0, .35), False)
    pixels(region, g)
    for x, y, n in marks:
        draw_text(x, y, str(n), 13 * k, ink, "c", "c")
    for i, (a, b, c, d) in enumerate([("No.", "Part", "Qty", "Material"), *[(str(n), t, str(q), mt) for n, t, q, mt, _ in rows]]):
        y = top - h * (i + .5)
        for x, t in ((8, a), (36, b[:26]), (206, c), (242, d[:14])):
            draw_text(bx + x * k, y, t, 11 * k, ink, "l", "c")


def shown_connectors(m):
    ids = {t[10:] for t in S.selected if t.startswith("component:")}
    for c in shown(m).values():
        if ids and c.id not in ids and S.first_connector is None:
            continue
        for name in c.built.connectors:
            yield f"{c.id}.{name}", c.world(name)


def _connectors(region, rv, m, k):
    from .gpu2d import Mesh, draw_text, pixels
    if S.opts.explode > 0:
        return
    g, names = Mesh(), []
    for ref, loc in shown_connectors(m):
        a = project(region, rv, tuple(loc.position))
        mt = matrix(loc)
        b = project(region, rv, mt @ Vector((0, 0, 5)))
        if not a or not b:
            continue
        first = ref == S.first_connector
        col = (1, .62, .05, 1) if first else (.25, .75, 1, 1)
        g.line([tuple(a), tuple(b)], 2 * k, col)
        g.fan(tuple(a), (6 if first else 4) * k, col, 16)
        names.append((a, ref.partition(".")[2]))
    pixels(region, g)
    if len(names) < 40:
        ink = (0, .2, .35, 1) if S.opts.style3d == "drawing" else (.75, .9, 1, .9)
        for a, t in names:
            draw_text(a.x + 7 * k, a.y + 6 * k, t, 10.5 * k, ink)


_handlers: list = []


def register():
    v = bpy.types.SpaceView3D
    _handlers.append(v.draw_handler_add(draw_view, (), "WINDOW", "POST_VIEW"))
    _handlers.append(v.draw_handler_add(draw_pixels, (), "WINDOW", "POST_PIXEL"))
    S.listeners += [sync, follow_selection]


def unregister():
    for h in _handlers:
        bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
    _handlers.clear()
