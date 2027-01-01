"""Shows the assembly in Blender's 3D view: exact solids as meshes, their real edges, exploded views and rule marks."""
from __future__ import annotations

import math
import textwrap
import time
from itertools import product

import blf
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from .. import view
from ..draw.display import rgb
from ..mech.drag import SHAPES, copied, dragged, drawn
from . import gpu2d
from .state import S, redraw

COLLECTION = "Atlas"
STYLES = (("solid", "Solid", "Shaded solids with their edges"), ("rendered", "Realistic", "Materials and studio light"),
          ("wire", "Blueprint", "Glowing edges on black"), ("drawing", "Service drawing", "Black lines on white, with part numbers"))
_geo: dict[int, "Geo"] = {}
_placed: dict[str, Matrix] = {}
_moved: dict[str, Matrix] = {}
_gone: set = set()       # parts that are in pieces at this moment
_drop: dict = {"cracks": [], "lines": [], "floor": None, "at": None, "marks": (), "rims": {}, "bent": {}, "shapes": {}, "bends": {}}      # what else to draw while it plays
WIRES = "Atlas wires"
_wires: dict = {"of": None}
CRUMBS = "Atlas pieces"
_glow: dict = {"ids": (), "pinned": (), "mouse": (0, 0), "at": (0, 0), "wide": 0, "fills": {}}
_chosen: set = set()
_trial: dict = {}        # part to how it would look, while one of its faces is dragged
_only: dict[str, tuple] = {}     # by slider: the design's folder, and the parts that were selected when it began to be pulled apart
_ways: dict = {"of": None, "ways": {}}
_glide = {"name": "", "to": None, "begun": None, "start": 0.0, "each": None}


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
    return {k: c for k, c in m.components.items() if k not in S.hidden and k not in _gone}


def look_of(c):
    """How a component is built, or how it would be with the face that is being dragged."""
    return _trial.get(c.part, c.built)


def trial(part: str | None, built=None):
    """Show a part as it would be, without changing the design. None puts it back."""
    was = dict(_trial)
    _trial.clear()
    if part and built:
        _trial[part] = built
    if was != _trial:
        sync()
        redraw()


def spot(c) -> Matrix:
    """Where a component is: in the design, or at this moment of the simulation that is playing."""
    return _moved[c.id] if c.id in _moved else matrix(c.loc)


def placed(cid) -> Matrix:
    return Matrix.Translation(offsets().get(cid, Vector())) @ spot(model().components[cid])


def pose(where_: dict | None, bends=None):
    """Show the parts somewhere else without changing the design: a matrix for each, or None for one that is in pieces. None for all puts them back.
    bends: the lasting bend each member has by now."""
    if not where_ and not _moved:
        return
    m, bends, changed = model(), bends or {}, False
    _moved.clear()
    _gone.clear()
    _gone.update(k for k, at in (where_ or {}).items() if at is None)
    _moved.update({k: at for k, at in (where_ or {}).items() if at is not None})
    _gone.update(k for k in bends if k in _moved and "~" not in k)
    for ob in collection().objects:
        if ob.hide_viewport != (away := ob.get("atlas_id") in S.hidden or ob.get("atlas_id") in _gone):
            ob.hide_viewport, changed = away, True
    if col := bpy.data.collections.get(CRUMBS):
        for ob in col.objects:
            k = ob["atlas_piece"]
            at = _moved.get(k)
            away = at is None or ob["atlas_of"] in S.hidden or ob["atlas_bent"] != (k in bends)
            if ob.hide_viewport != away:
                ob.hide_viewport, changed = away, True
            if not away:
                ob.matrix_world = at
                if ob["atlas_bent"]:
                    _bend(ob, bends[k])
    for ob in collection().objects:
        cid = ob.get("atlas_id")
        if m and cid in m.components:
            at = placed(cid)
            ob.matrix_world = at
            _placed[cid] = at.copy()
    _drop["bends"] = bends
    wires()
    if changed and S.selected:
        follow_selection()
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _bend(ob, bend: dict):
    """Give a mesh this bend, drawn as many times larger as the slider says."""
    k, times = ob["atlas_piece"], S.opts.play_bends
    if _drop["bent"].get(k) == (bend["t"], times):
        return
    _drop["bent"][k] = bend["t"], times
    v = np.array(_drop["shapes"][k]["v"]) + times * np.array(bend["u"])
    ob.data.vertices.foreach_set("co", v.astype("f").ravel())
    ob.data.update()
    _glow["fills"].pop(ob.data.name, None)
    _drop["rims"][k, True] = _edges(v, _drop["shapes"][k]["sharp"])


def _edges(v, pairs):
    return batch_for_shader(gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR"), "LINES", {"pos": np.asarray(v, "f")[np.asarray(pairs, int).ravel()]}) if len(pairs) else None


def _sharp(v, f) -> np.ndarray:
    """The edges of a mesh where its faces turn by more than 25°."""
    v, f = np.asarray(v, float), np.asarray(f, int)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(f)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    two = np.flatnonzero((e[1:] == e[:-1]).all(1))
    return e[two[np.einsum("ij,ij->i", n[owner[two]], n[owner[two + 1]]) < .9]]


def crumbs(film: dict | None):
    """Bring in the pieces and cracks of a simulation, or take them away again."""
    col = bpy.data.collections.get(CRUMBS)
    if col:
        for ob in list(col.objects):
            me = ob.data
            bpy.data.objects.remove(ob)
            bpy.data.meshes.remove(me)
    _drop.update(cracks=[], lines=[], floor=None, at=None, marks=(), rims={}, bent={}, shapes={}, bends={})
    if film is None:
        return
    _drop["floor"] = film.get("floor") if not film.get("room") else None        # a scanned room has its own
    _drop["cracks"] = [(c["t"], c["id"], _seam(c)) for c in film.get("cracks", ()) if c.get("at")]
    bent = film.get("bent", {})
    if not film.get("pieces") and not bent:
        return
    if col is None:
        col = bpy.data.collections.new(CRUMBS)
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    m = model()
    for k, piece, curved in [*((k, p, False) for k, p in film["pieces"].items()), *((k, {**p, "of": k.partition("~")[0]}, True) for k, p in bent.items())]:
        me = bpy.data.meshes.new("atlas piece")
        me.from_pydata(piece["v"], [], piece["f"])
        whole = collection().objects.get(f"atlas:{piece['of']}")
        if whole and whole.data.materials:
            me.materials.append(whole.data.materials[0])
            me.materials.append(material([.45 + .55 * x for x in whole.data.materials[0].diffuse_color[:3]], "matte"))
            me.polygons.foreach_set("material_index", [int(i >= piece["fresh"]) for i in range(len(piece["f"]))])
        if curved:
            _drop["shapes"][k] = {"v": piece["v"], "sharp": _sharp(piece["v"], piece["f"])}
        else:
            _drop["rims"][k, False] = _edges(piece["v"], piece["rim"])
        me.update()
        ob = bpy.data.objects.new(f"atlas~{k}{' bent' * curved}", me)
        ob["atlas_piece"], ob["atlas_of"], ob["atlas_bent"], ob.hide_viewport = k, piece["of"], curved, True
        if whole:
            ob.color = whole.color
        col.objects.link(ob)


def _seam(crack: dict) -> list:
    """A crack as line segments through the middles of the bricks that gave, each joined to its nearest neighbour nearer the start."""
    at = np.array(crack["at"], float)
    if len(at) == 1:
        x, half = at[0], np.array(crack["size"][0]) / 2
        return [tuple(x - half), tuple(x + half)]
    done, left, out = [0], set(range(1, len(at))), []
    far = np.linalg.norm(at[:, None] - at[None], axis=2)
    while left:
        rest = np.array(sorted(left))
        block = far[np.ix_(done, rest)]
        i, j = np.unravel_index(block.argmin(), block.shape)
        out += [tuple(at[done[i]]), tuple(at[rest[j]])]
        done.append(int(rest[j]))
        left.remove(int(rest[j]))
    return out


def moment(now: float, middle: Vector | None, lines: list[str], marks=()):
    """What to draw besides the parts at this time: cracks so far, the floor under what is followed, words, and (place, name, way so far) of what came off."""
    _drop["now"], _drop["at"], _drop["lines"], _drop["marks"] = now, middle, lines, marks


def views_of(tab: str) -> list:
    """The 3D panes of a tab that have the design in them, also while another tab is open."""
    from .panels import framed
    ws = bpy.data.workspaces.get(tab)
    return [a for screen in ws.screens for a in screen.areas if a.type == "VIEW_3D" and a.as_pointer() in framed] if ws else []


def middle_of(cid) -> tuple:
    """The middle of a component in its own axes."""
    b = model().components[cid].built.solid.bounding_box()
    return tuple(b.center())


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
    amount = S.opts.explode
    if amount <= 0 or _moved or model() is None or not model().components:
        return {}
    return {k: Vector(map(float, v)) * amount for k, v in ways("explode").items()}


def ways(name: str) -> dict:
    """How far each part goes when this slider is at its end. The checks find the way out, because that would freeze the window here."""
    if not _known():
        return {}
    only = taken(name)
    if _ways["of"] is None or _ways["of"][0] is not S.apart or _ways["of"][1] != only:
        from ..mech.apart import exploded
        _ways.update(of=(S.apart, only), ways=exploded(**S.apart[1], only=only and {k.partition("~")[0] for k in only}))
    return _ways["ways"]


def picked() -> frozenset:
    """The parts and broken pieces that are selected."""
    return frozenset(t.partition(":")[2] for t in S.selected if t.startswith(("component:", "fragment:")))


def taken(name: str) -> frozenset | None:
    """The parts that this slider pulls out, or None for all of them."""
    root, ids = _only.get(name, (None, None))
    return ids if ids and S.design is not None and root == S.design.root else None


def moved_slider(name: str):
    """What is selected as it leaves 0 is what comes out. Selecting something else afterwards changes nothing until all is back."""
    if getattr(S.opts, name) <= 0:
        _only.pop(name, None)
    elif name not in _only:
        _only[name] = S.design and S.design.root, picked()
        if said := _stays(taken(name)):
            S.say(said, True)


def _stays(only) -> str:
    """Why nothing comes out, when only these parts are to."""
    if not only or not _known():
        return ""
    from ..mech.apart import exploded
    ids = {k.partition("~")[0] for k in only}
    if any(k not in ids for k in only) or any(np.any(v) for v in exploded(**S.apart[1], only=ids).values()):
        return ""
    one = len(ids) == 1
    return f"{next(iter(ids)) if one else 'These parts'} can't be pulled out: the others come off {'it' if one else 'them'}, or hold {'it' if one else 'them'} in. Select the parts around {'it' if one else 'them'}, or nothing to pull everything apart."


def _known() -> bool:
    return S.apart is not None and S.design is not None and S.apart[0] == S.design.root


def glide(name: str, each=lambda: None):
    """Pull it apart smoothly, or put it back if it already is."""
    _glide.update(name=name, to=0.0 if is_apart(name) else 1.0, begun=None, each=each)
    if _glide["to"] and not _known():
        S.say("Working out how it comes apart…")
    if not bpy.app.timers.is_registered(_gliding):
        bpy.app.timers.register(_gliding, first_interval=0)


def is_apart(name: str) -> bool:
    return _glide["to"] > 0 if _glide["to"] is not None and _glide["name"] == name else getattr(S.opts, name) > 0


def _gliding():
    g = _glide
    if g["to"] and not _known():
        return .1
    if g["begun"] is None:
        if g["to"] and g["name"] not in _only and (said := _stays(picked())):
            g["to"] = None
            return S.say(said, True)
        g.update(begun=time.time(), start=getattr(S.opts, g["name"]))
    part = min((time.time() - g["begun"]) / .35, 1)
    setattr(S.opts, g["name"], g["start"] + (g["to"] - g["start"]) * part * part * (3 - 2 * part))
    g["each"]()
    redraw()
    if part < 1:
        return .01
    g["to"] = None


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
        g = geo(look_of(c))
        me = g.mesh((tuple(color), finish), color, finish)
        ob = col.objects.get(f"atlas:{c.id}")
        if ob is None:
            ob = bpy.data.objects.new(f"atlas:{c.id}", me)
            col.objects.link(ob)
        elif ob.data is not me:
            ob.data = me
        ob["atlas_id"] = c.id
        ob.color = (*color[:3], 1)
        mat = Matrix.Translation(off.get(c.id, Vector())) @ spot(c)
        if ob.matrix_world != mat:
            ob.matrix_world = mat
        ob.hide_viewport = c.id in S.hidden or c.id in _gone
        _placed[c.id] = mat.copy()
        want.add(ob.name)
    for ob in list(col.objects):
        if ob.name not in want and "atlas_id" in ob:
            bpy.data.objects.remove(ob)
    wires()
    follow_selection()


def wires():
    """Show the wires off the board where they lie with the parts at rest. They are away while the parts they are fixed to are moved or pulled apart."""
    from ..harness import tubes
    kept, col = S.data["wiring"].get("harness"), bpy.data.collections.get(WIRES)
    if not kept and col is None:
        return
    if col is None:
        col = bpy.data.collections.new(WIRES)
        bpy.context.scene.collection.children.link(col)
    if _wires["of"] is not model():
        for ob in list(col.objects):
            me = ob.data
            bpy.data.objects.remove(ob)
            bpy.data.meshes.remove(me)
        for t in tubes(S.design, model()) if kept else ():
            me = bpy.data.meshes.new("atlas wire")
            me.from_pydata(t["v"].tolist(), [], t["f"].tolist())
            me.polygons.foreach_set("use_smooth", [True] * len(t["f"]))
            me.materials.append(material(t["color"], "rubber"))
            ob = bpy.data.objects.new(f"atlas wire:{t['wire']}", me)
            ob.color, ob.hide_select, ob["atlas_on"] = (*t["color"], 1), True, t["on"]
            col.objects.link(ob)
        _wires["of"] = model()
    out = {k for k, v in offsets().items() if v.length}
    for ob in col.objects:
        away = bool(_moved) or not out.isdisjoint(ob["atlas_on"])
        if ob.hide_viewport != away:
            ob.hide_viewport = away


def glow(ids, wide=0):
    """Light these parts up while the mouse stays on their name, which is this many pixels wide."""
    _glow.update(ids=tuple(ids), at=_glow["mouse"], wide=wide)
    redraw()


def pin(ids):
    """Select these parts and keep them lit until something else is selected. Again lets go of them."""
    tags = [f"component:{k}" for k in ids]
    again = S.selected == tags
    _glow["pinned"] = () if again else tuple(ids)
    S.choose(() if again else tags)


def mouse_at(x, y):
    """Blender tells us when the mouse comes to a button but not when it leaves."""
    _glow["mouse"] = x, y
    _keep_mouse(x, y)
    if _glow["ids"]:
        x0, y0 = _glow["at"]
        if abs(y - y0) > 11 * bpy.context.preferences.system.ui_scale or abs(x - x0) > _glow["wide"]:
            glow(())


def _keep_mouse(x, y):
    """Blender hides the mouse while a slider is dragged and lets it run past the edge of the screen. On our bars and panels it stays in sight; turning a view still needs the other way."""
    prefs, inside = bpy.context.preferences, lambda r: r.x <= x < r.x + r.width and r.y <= y < r.y + r.height
    free = not any(r.type in ("HEADER", "UI") and r.width > 1 and inside(r) for a in bpy.context.screen.areas if a.type in ("VIEW_3D", "NODE_EDITOR") for r in a.regions)
    if prefs.inputs.use_mouse_continuous != free:
        was = prefs.is_dirty
        prefs.inputs.use_mouse_continuous = free
        prefs.is_dirty = was


def glowing() -> set:
    pinned = _glow["pinned"]
    return {*_glow["ids"], *(pinned if S.selected == [f"component:{k}" for k in pinned] else ())}


def _fill(me):
    """All of a mesh's triangles, ready to draw."""
    if me.name not in _glow["fills"]:
        me.calc_loop_triangles()
        at, tri = np.empty(len(me.vertices) * 3, "f"), np.empty(len(me.loop_triangles) * 3, "i")
        me.vertices.foreach_get("co", at)
        me.loop_triangles.foreach_get("vertices", tri)
        _glow["fills"][me.name] = batch_for_shader(gpu.shader.from_builtin("UNIFORM_COLOR"), "TRIS", {"pos": at.reshape(-1, 3)}, indices=tri.reshape(-1, 3))
    return _glow["fills"][me.name]


def _lit_up(sh, region, m, off):
    """The parts whose name is pointed at, through whatever is in front of them."""
    ids = glowing()
    if not ids:
        _glow["fills"].clear()
        return
    flat = gpu.shader.from_builtin("UNIFORM_COLOR")
    todo = [(ob.matrix_world, ob.data, None) for ob in getattr(bpy.data.collections.get(CRUMBS), "objects", ()) if ob["atlas_of"] in ids and _moved.get(ob["atlas_piece"]) is not None]
    for c in m.components.values():
        ob = collection().objects.get(f"atlas:{c.id}")
        if c.id in ids and c.id not in _gone and ob:
            todo.append((Matrix.Translation(off.get(c.id, Vector())) @ spot(c), ob.data, geo(c.built).batch("edges")))
    for at, me, edges in todo:
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(at)
            flat.bind()
            flat.uniform_float("color", (1, .62, .1, .3))
            _fill(me).draw(flat)
            for width, alpha in ((11, .1), (6, .2), (2, 1)) if edges else ():
                sh.bind()
                sh.uniform_float("viewportSize", (region.width, region.height))
                sh.uniform_float("lineWidth", width)
                sh.uniform_float("color", (1, .7, .2, alpha))
                edges.draw(sh)


def follow_selection():
    global _chosen
    vl = bpy.context.view_layer
    for ob in _things():
        if ob.name in vl.objects:
            sel = tag(ob) in S.selected
            if "atlas_id" in ob and ob.hide_viewport != (ob.get("atlas_id") in S.hidden or ob.get("atlas_id") in _gone):
                ob.hide_viewport = not ob.hide_viewport
            if ob.select_get() != sel:
                ob.select_set(sel)
            if sel and vl.objects.active != ob:
                vl.objects.active = ob
    _chosen = _lit()


follow_selection.on_select = True


def _things() -> list:
    """Every object that is a part, a piece of one or a thing in the scanned room."""
    return [*(ob for ob in collection().objects if "atlas_id" in ob), *getattr(bpy.data.collections.get(CRUMBS), "objects", ()), *(ob for ob in bpy.context.scene.objects if "atlas_thing" in ob)]


def tag(ob) -> str:
    if "atlas_thing" in ob:
        return f"thing:{ob['atlas_thing']}"
    k = ob.get("atlas_id") or ob["atlas_piece"]
    return f"fragment:{k}" if "~" in k else f"component:{k}"


def _lit() -> set:
    return {tag(ob) for ob in _things() if ob.select_get()}


def selected_by_hand():
    """Blender's own tools, such as dragging a box, light up parts without telling us: select those."""
    if S.design is None or any(w.modal_operators for w in bpy.context.window_manager.windows):
        return
    lit = _lit()
    if lit != _chosen:
        S.choose(sorted(lit, key=lambda t: (t not in S.selected, t)))


_by_tool: list = [None, []]       # the change that Blender's own tool made last, by its revision, and what it worked on


def _with_tool(*cmds, note, on=None) -> list | None:
    on = [f"component:{k}" for k in on] if on is not None else list(S.selected)
    out = S.do(*cmds, note=note)
    if out is not None:
        _by_tool[:] = S.data["rev"], on
    return out


@persistent
def read_all(*_):
    """Make Blender's undo read everything again: it doesn't know what Atlas changed since, so it would hold on to parts that are gone, and crash."""
    p = bpy.context.preferences
    if not _prefs:
        _prefs.extend((p.is_dirty, p.view.show_developer_ui, p.experimental.use_undo_legacy))
    p.view.show_developer_ui = p.experimental.use_undo_legacy = True


def _prefs_back():
    if _prefs:
        p = bpy.context.preferences
        dirty, p.view.show_developer_ui, p.experimental.use_undo_legacy = _prefs
        p.is_dirty = dirty
        _prefs.clear()


_prefs: list = []


@persistent
def taken_back(*_):
    """The numbers of the last tool were changed in its box. Blender puts the parts where it remembers them and runs the tool again, so take back what it did to the design, and put the parts where they really are."""
    if S.design is None:
        return _prefs_back()
    brought_back()
    if _by_tool[0] is not None and not S.looking and S.design.steps()[-1:] == [_by_tool[0]]:
        S.design.undo()
        S.changed()
        S.choose(t for t in _by_tool[1] if S.exists(t))     # Blender doesn't remember what was selected by a click
    else:
        sync()
    _boxed[:] = S.steps[-1:]        # the tool is about to run again, so its box stays
    brought_back()


@persistent
def brought_back(*_):
    """Until Blender works them out again, everything it has just put back says it is at 0, 0, 0."""
    _prefs_back()
    bpy.context.view_layer.update()


def close_box():
    """The box with the last tool's numbers would bring that change back, on top of what was done since: take it away once the design has moved on."""
    now = S.steps[-1:] if S.design else []
    if now == _boxed:
        return
    _boxed[:] = now
    boxed = next((o.bl_idname for o in reversed(bpy.context.window_manager.operators) if {"REGISTER", "UNDO"} <= set(o.bl_options)), "")
    if now != _by_tool[:1] and boxed.startswith(("TRANSFORM_OT", "MESH_OT_primitive", "OBJECT_OT_duplicate", "VIEW3D_OT_paste", "VIEW3D_OT_interactive")):
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
            bpy.ops.atlas.settled("EXEC_DEFAULT", True)


_boxed: list = []


class ATLAS_OT_settled(bpy.types.Operator):
    """Nothing: it has no numbers, so Blender shows no box for it"""
    bl_idname, bl_label, bl_options = "atlas.settled", "Changed", {"REGISTER", "UNDO", "INTERNAL"}

    def execute(self, context):
        return {"FINISHED"}


def copied_by_hand():
    """Someone copied parts with Duplicate or Paste: make real copies in the design."""
    if S.design is None or model() is None or any(w.modal_operators for w in bpy.context.window_manager.windows):
        return
    m, to, extra = model(), {}, [ob for ob in bpy.context.scene.objects if "atlas_id" in ob and ob.name != f"atlas:{ob['atlas_id']}"]
    if not extra:
        return
    for ob in extra:
        p, r, _ = ob.matrix_world.decompose()
        if ob["atlas_id"] in m.components:
            to[ob["atlas_id"]] = np.array(Matrix.LocRotScale(p, r, None))[:3]
        bpy.data.objects.remove(ob)
    if not to:
        return S.say("Those parts aren't in this design. Use Library to bring parts from another one.", True)
    if S.opts.explode > 0 or _moved:
        follow_selection()
        return S.say("The parts aren't in their own places now. Set Explode to 0, or put the movement back to its start, then copy them.", True)
    cmds, new = copied(m, to)
    on_top = all(np.allclose(there[:, 3], _placed[k].translation, atol=.01) for k, there in to.items())
    if _with_tool(*cmds, note=f"copy {next(iter(to))}" + (f" and {len(to) - 1} more" if len(to) > 1 else ""), on=to) is None:
        return follow_selection()
    S.choose([f"component:{k}" for k in new.values()])
    old = {v: k for k, v in new.items()}
    was, now = next(iter(new.items()))
    S.say(("It lies exactly on the first one: press G to move it. " if on_top else "")
          + (f"{now} is a copy of {was}. They are the same part, so a change to its shape changes both." if len(new) == 1 else f"Copied {len(new)} parts. Each copy is the same part as the one it came from, so a change to its shape changes both.")
          + (f" Nothing holds {alone[0]} yet, so it stands still until you join it to something." if (alone := [q["id"] for q in cmds if q.get("ground") and not S.data["assembly"]["components"][old[q["id"]]].get("ground")]) else ""))


def drawn_by_hand():
    """Someone drew a cube or another shape with Blender's own tool: make it a real part of the design in its place."""
    if S.design is None or model() is None or any(w.modal_operators for w in bpy.context.window_manager.windows):
        return
    for ob in list(bpy.context.scene.objects):
        shape = ob.name.partition(".")[0]
        if ob.type != "MESH" or shape not in SHAPES or "atlas_id" in ob or "atlas_piece" in ob:
            continue
        lo, hi = (Vector(tuple(f(axis) for axis in zip(*ob.bound_box))) for f in (min, max))
        at, turn, size = ob.matrix_world.decompose()
        size = [abs(s * (b - a)) for s, a, b in zip(size, lo, hi)]
        foot = ob.matrix_world @ Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z if ob.matrix_world.to_scale().z >= 0 else hi.z))
        place = np.column_stack([np.array(turn.to_matrix()), foot])
        me = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        if min(size) < .05:
            S.say("Hold and drag to give it a base, let go, then move the mouse for the height and click.", True)
            continue
        cmds = drawn(S.data, shape, size, place)
        if _with_tool(*cmds, note=f"draw {cmds[0]['name']}"):
            S.select(f"component:{cmds[1]['part']}")
            S.say(f"{cmds[0]['title']} is a new part: {_sizes(cmds[0]['features'])}. Drag its faces to change it.")


def _sizes(steps) -> str:
    last = steps[-1]
    if last["type"] == "box":
        return " × ".join(f"{v:g}" for v in last["size"]) + " mm"
    if last["type"] == "cylinder":
        return f"Ø {last['d']:g} × {last['h']:g} mm"
    if "shapes" in steps[0]:
        _, (r, _), (_, h) = steps[0]["shapes"][0]["polygon"]
        return f"Ø {2 * r:g} × {h:g} mm"
    return f"Ø {steps[0]['constraints'][-1]['value']:g} mm"


def stretched(cid: str, by) -> dict | None:
    """The command for a part that was stretched with the Scale button, to a round size, or None after saying why not."""
    c = model().components[cid]
    size = tuple(c.built.solid.bounding_box().size)
    if min(by) <= 0:
        return S.say("A part can't be scaled to nothing or turned inside out.", True)
    if max(by) - min(by) < 1e-3 * max(by):
        big = max(size)
        by = [max(round(big * max(by), 1), .1) / big] * 3
    else:
        by = [1.0 if abs(k - 1) < 1e-4 else max(round(s * k, 1), .1) / s for s, k in zip(size, by)]
    return {"do": "scale_part", "part": c.part, "by": [round(k, 9) for k in by]}


def moved_by_hand():
    """Someone dragged parts with the Move, Rotate or Scale button: give the design the move their joints allow or the new sizes, and put the rest back."""
    if S.design is None or model() is None or any(w.modal_operators for w in bpy.context.window_manager.windows):
        return
    to, larger, apart = {}, {}, S.opts.explode > 0 or bool(_moved)
    for ob in collection().objects:
        cid = ob.get("atlas_id")
        old = _placed.get(cid)
        if old is None or cid not in S.data["assembly"]["components"]:
            continue
        if max(abs(a - b) for r, q in zip(ob.matrix_world, old) for a, b in zip(r, q)) < 1e-4:
            continue
        p, r, size = ob.matrix_world.decompose()
        ob.matrix_world = old
        if cid not in model().components:
            continue
        if max(abs(v - 1) for v in size) > 1e-4:
            larger[cid] = size
        else:
            to[cid] = np.array(Matrix.LocRotScale(p, r, None))[:3]
    if not to and not larger:
        return
    if apart:
        return S.say("The parts aren't in their own places now. Set Explode to 0, or put the movement back to its start, then move them.", True)
    if larger:
        cmds = list({c["part"]: c for k, by in larger.items() if (c := stretched(k, by))}.values())
        if cmds and (out := _with_tool(*cmds, note="scale")):
            S.say(" ".join(out[:2]) + (f" And {len(out) - 2} more." if len(out) > 2 else ""))
        return
    cmds, said = dragged(model(), to, _looked(to))
    who = [next((k for k, c in model().components.items() if c.via == q["id"]), q["id"]) if q["do"] == "set_joint" else q["id"] for q in cmds]
    if not cmds or _with_tool(*cmds, note=f"move {who[0]}" + (f" and {len(who) - 1} more" if len(who) > 1 else "")):
        for x in said[:1]:
            S.say(x, not cmds)


def _looked(to: dict) -> np.ndarray | None:
    """The way they look at what they dragged, if it went across the view and not along an arrow."""
    cid, there = next(iter(to.items()))
    by = Vector(there[:, 3]) - _placed[cid].translation
    done = bpy.context.window_manager.operators
    if by.length < 1e-6 or not done or done[-1].bl_idname != "TRANSFORM_OT_translate" or any(done[-1].properties.constraint_axis):
        return None
    for area in (a for w in bpy.context.window_manager.windows for a in w.screen.areas if a.type == "VIEW_3D"):
        rv = area.spaces.active.region_3d
        eye = rv.view_matrix.inverted()
        if abs(by.normalized() @ eye.col[2].to_3d()) < .01:
            return np.array((Vector(model().components[cid].centre) - eye.translation if rv.is_perspective else eye.col[2].to_3d()).normalized())
    return None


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


MANY = 12       # more places than this aren't boxed one by one
FEW = 4         # an alert about more parts than this is marked by the one part they share


def marked() -> set[str]:
    """The components outlined in red: those of the alert that was picked in Checks, else the culprits of every alert."""
    if got := S.alert:
        a, f = got
        return set(f.where.get("parts", ()) if f else a.parts)
    out = set()
    for a in S.alerts:
        if a.worst.domain == "mech" and a.worst.severity == "error":
            out |= {a.hub} if a.hub else set(a.parts) if len(a.parts) <= FEW else set()
    return out


def _boxes() -> list:
    """The findings whose place is drawn: of the picked alert, else those that stand alone."""
    if got := S.alert:
        a, f = got
        return [f] if f else a.findings if len(a.findings) <= MANY else a.findings[:1]
    return [a.worst for a in S.alerts if len(a.findings) == 1]


def draw_view():
    m = model()
    if m is None or S.design is None or bpy.context.space_data.type != "VIEW_3D":
        return
    region, rv = _rv3d()
    st, off = S.opts.style3d, offsets()
    sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    bad = marked()
    gpu.state.blend_set("ALPHA")

    def lines(kind, color, width, only=None):
        sh.bind()
        sh.uniform_float("viewportSize", (region.width, region.height))
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("color", color)
        for c in shown(m).values():
            if only is not None and c.id not in only:
                continue
            b = geo(look_of(c)).batch(kind)
            if b is None:
                continue
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(Matrix.Translation(off.get(c.id, Vector())) @ spot(c))
                b.draw(sh)

    with gpu.matrix.push_pop_projection():
        proj = gpu.matrix.get_projection_matrix().copy()
        # Pull lines a hair towards the eye, so the faces they border don't hide them.
        proj[2][3] -= .02 * bpy.context.space_data.clip_start if rv.is_perspective else .0015 * rv.view_distance * abs(proj[2][2])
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
            red, beat = (1, .18, .12), .55 + .4 * math.sin(time.time() * 5)
            first = {S.alert[0].hub} & bad if S.alert and len(bad) > FEW else bad
            if bad - first:     # only what is in sight, since so many outlines on top would hide the parts themselves
                gpu.state.depth_test_set("LESS_EQUAL")
                lines("edges", (*red, .3), 1.0, bad - first)
                gpu.state.depth_test_set("NONE")
            lines("edges", (*red, beat), 2.0, first)
        _marks(sh, region, m, off)
        _lit_up(sh, region, m, off)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def posed() -> bool:
    """Whether a simulation is moving the parts."""
    return bool(_moved)


def outline(size, style: str):
    """The parts' edges for a picture seen straight on, as draw_view gives them on the screen."""
    if style not in ("solid", "drawing"):
        return
    sh = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    proj = gpu.matrix.get_projection_matrix().copy()
    proj[2][3] -= 1e-4
    gpu.matrix.load_projection_matrix(proj)
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    sh.bind()
    sh.uniform_float("viewportSize", size)
    sh.uniform_float("lineWidth", 1.7 if style == "drawing" else 1.2)
    sh.uniform_float("color", (0, 0, 0, 1) if style == "drawing" else (.01, .012, .015, .85))
    for c in shown(model()).values():
        if b := geo(c.built).batch("edges"):
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(spot(c))
                b.draw(sh)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def _marks(sh, region, m, off):
    def strip(pts, color, width):
        sh.bind()
        sh.uniform_float("viewportSize", (region.width, region.height))
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("color", color)
        batch_for_shader(sh, "LINES", {"pos": pts}).draw(sh)

    if _moved:
        _played(strip)
        gpu.state.depth_test_set("LESS_EQUAL")
        for (k, curved), rim in _drop["rims"].items():
            if rim and k in _moved and curved == (k in _drop["bends"]) and k.partition("~")[0] not in S.hidden:
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(_moved[k])
                    sh.bind()
                    sh.uniform_float("viewportSize", (region.width, region.height))
                    sh.uniform_float("lineWidth", 1.6)
                    sh.uniform_float("color", (.05, .04, .03, .9))
                    rim.draw(sh)
        gpu.state.depth_test_set("NONE")
        for _, _, trail in _drop["marks"]:
            if len(trail) > 1:
                strip([p for ab in zip(trail, trail[1:]) for p in ab], (1, .72, .25, .55), 1.4)
        return
    for f in _boxes():
        if b := f.where.get("box"):
            q = [(b[i], b[j], b[k]) for i in (0, 3) for j in (1, 4) for k in (2, 5)]
            strip([q[i] for e in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)) for i in e], (1, .2, .1, 1), 2.5)
    if S.opts.explode > 0 and S.opts.style3d in ("drawing", "solid"):
        c = (.3, .3, .3, .8) if S.opts.style3d == "drawing" else (.6, .7, .85, .6)
        pts = []
        for k, v in off.items():
            if v.length > 1 and k in m.components and k not in S.hidden:
                a, n = Vector(m.components[k].centre), max(2, int(v.length / 2))
                pts += [a + v * ((2 * i + j) / (2 * n)) for i in range(n) for j in (0, 1)]
        if pts:
            strip(pts, c, 1.0)
    for _, c in _circuit_marks():
        strip([c[i] for e in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)) for i in e], (1, .62, .05, 1), 2.5)
    p = S.pick
    if p and p["component"] in m.components and S.opts.explode == 0 and not _trial:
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


def _played(strip):
    """The floor and the cracks of a simulation that is playing."""
    if _drop["floor"] and _drop["at"]:
        *n, low = _drop["floor"]
        n, at = Vector(n), _drop["at"]
        size = max(max(c.shape.bounding_box().size) for c in model().components.values())
        step = 10 ** math.floor(math.log10(size)) * (1 if size / 10 ** math.floor(math.log10(size)) < 3 else 2)
        across = n.orthogonal().normalized() if abs(n.x) > 1e-6 or abs(n.y) > 1e-6 else Vector((1, 0, 0))
        along = n.cross(across)
        under = at + n * (low - at.dot(n))
        i0, j0 = round(under.dot(across) / step), round(under.dot(along) / step)
        base = n * low
        thin, thick = [], []
        reach = 12
        for i in range(-reach, reach + 1):
            for k, u, v, k0 in ((i0 + i, across, along, j0), (j0 + i, along, across, i0)):
                a = base + u * (k * step)
                (thick if k % 5 == 0 else thin).extend([a + v * ((k0 - reach) * step), a + v * ((k0 + reach) * step)])
        ink = (0, 0, 0) if S.opts.style3d == "drawing" else (.55, .68, .8)
        gpu.state.depth_test_set("LESS_EQUAL")
        strip(thin, (*ink, .22), 1.0)
        strip(thick, (*ink, .5), 1.6)
        gpu.state.depth_test_set("NONE")
    for t, k, seam in _drop["cracks"]:
        at = _moved.get(k)
        if at is not None and t <= _drop["now"] and k.partition("~")[0] not in S.hidden:
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(at)
                strip(seam, (1, .16, .08, 1), 2.6)


def _circuit_marks():
    """Selected circuit parts that have a body on a board you can see."""
    for t in S.selected[:40]:
        if t.startswith(("symbol:", "part:")) and (spot := where(t)) and spot[0] not in S.hidden:
            yield t.partition(":")[2], spot[1]


def project(region, rv, p):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    return location_3d_to_region_2d(region, rv, Vector(p))


def _pointers(region, rv, k, taken):
    """Name what came off, with an arrow at the edge of the view for what is out of sight. taken: (x, y, width) of the words already there."""
    side = next((r.width for r in bpy.context.area.regions if r.type == "UI"), 0)
    x0, y0, x1, y1 = 60 * k, 60 * k, region.width - side - 80 * k, region.height - 90 * k
    middle, g, words = Vector(((x0 + x1) / 2, (y0 + y1) / 2)), gpu2d.Mesh(), []
    for at, text, trail in _drop["marks"]:
        q, eye = project(region, rv, at), rv.view_matrix @ at
        behind = rv.is_perspective and eye.z > 0
        if q is None or behind or not (x0 <= q.x <= x1 and y0 <= q.y <= y1):
            if not trail:       # from an earlier drop
                continue
            way = Vector((eye.x, eye.y))
            way = way.normalized() if way.length > 1e-6 else Vector((0, -1))
            much = min(((x1 - x0) / 2) / max(abs(way.x), 1e-6), ((y1 - y0) / 2) / max(abs(way.y), 1e-6))
            q, across = middle + way * much, Vector((-way.y, way.x))
            g.poly([tuple(q + way * 9 * k), tuple(q - way * 5 * k + across * 6 * k), tuple(q - way * 5 * k - across * 6 * k)], (1, .72, .25, 1), None, 0)
        else:
            g.fan(tuple(q), 3 * k, (1, .72, .25, 1), 12)
        blf.size(0, 11 * k)
        w = blf.dimensions(0, text)[0]
        x, y = q.x + 10 * k if q.x + 10 * k + w <= x1 else q.x - 10 * k - w, q.y - 4 * k
        for _ in range(12):
            if all(abs(y - b) > 16 * k or x > a + v + 6 * k or a > x + w + 6 * k for a, b, v in taken):
                taken.append((x, y, w))
                words.append((x, y, w, text))
                break
            y -= 17 * k
    gpu2d.pixels(region, g)
    for x, y, w, text in words:
        gpu2d.box(region, x - 4 * k, y - 4 * k, w + 8 * k, 16 * k, (.03, .04, .05, .6), None, 3)
        gpu2d.draw_text(x, y, text, 11 * k, (1, .85, .6, 1))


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
    if S.opts.explode == 0 and not _moved and (got := S.alert):
        a, f = got
        text, b = f.title if f else a.head, (f or a.worst).where.get("box")
        if b and (q := project(region, rv, ((b[0] + b[3]) / 2, (b[1] + b[4]) / 2, b[5]))):
            blf.size(0, 13 * k)
            w = blf.dimensions(0, text)[0]
            gpu2d.box(region, q.x - w / 2 - 8 * k, q.y + 14 * k, w + 16 * k, 22 * k, rgb("#b3261e"), None, 5)
            gpu2d.draw_text(q.x, q.y + 25 * k, text, 13 * k, (1, 1, 1, 1), "c", "c")
    if _moved:
        said = []
        side = next((r.width for r in bpy.context.area.regions if r.type == "UI"), 0)
        room, y = max(region.width - side - 120 * k, 200 * k), region.height - 44 * k
        for i, text in enumerate(_drop["lines"]):
            size = (14 if i == 0 else 11) * k
            blf.size(0, size)
            for line in textwrap.wrap(text, max(int(room / (blf.dimensions(0, text)[0] / max(len(text), 1) + 1e-6)), 12)):
                w = blf.dimensions(0, line)[0]
                gpu2d.box(region, 12 * k, y - size * .45, w + 12 * k, size * 1.45, (.03, .04, .05, .6), None, 3)
                gpu2d.draw_text(18 * k, y, line, size, (1, 1, 1, 1))
                said.append((18 * k, y, w))
                y -= size * 1.55
        _pointers(region, rv, k, said)
    gpu2d.notes(region, 16)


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
    bpy.utils.register_class(ATLAS_OT_settled)
    bpy.app.handlers.undo_pre.append(read_all)
    bpy.app.handlers.redo_pre.append(read_all)
    bpy.app.handlers.undo_post.append(taken_back)
    bpy.app.handlers.redo_post.append(brought_back)
    v = bpy.types.SpaceView3D
    _handlers.append(v.draw_handler_add(draw_view, (), "WINDOW", "POST_VIEW"))
    _handlers.append(v.draw_handler_add(draw_pixels, (), "WINDOW", "POST_PIXEL"))
    S.listeners += [sync, follow_selection]


def unregister():
    bpy.app.handlers.undo_pre.remove(read_all)
    bpy.app.handlers.redo_pre.remove(read_all)
    bpy.app.handlers.undo_post.remove(taken_back)
    bpy.app.handlers.redo_post.remove(brought_back)
    bpy.utils.unregister_class(ATLAS_OT_settled)
    for h in _handlers:
        bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
    _handlers.clear()
