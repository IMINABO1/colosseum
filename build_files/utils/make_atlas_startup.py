# SPDX-License-Identifier: GPL-2.0-or-later
"""Makes the Atlas startup file. Run: blender --factory-startup --app-template Atlas --python make_atlas_startup.py -- <out.blend>"""
import sys
import traceback

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]
TREES = {"Schematic": "AtlasSchematicTree", "Wiring": "AtlasWiringTree", "Board": "AtlasBoardTree"}


def win():
    return bpy.context.window_manager.windows[0]


def override(area=None):
    w = win()
    return bpy.context.temp_override(window=w, screen=w.screen, **({"area": area, "region": next(r for r in area.regions if r.type == "WINDOW")} if area else {}))


def node(area, tree):
    area.type = "NODE_EDITOR"
    area.spaces.active.tree_type = tree
    area.spaces.active.show_region_ui = tree != "AtlasChatTree"
    area.spaces.active.show_region_toolbar = False


def view3d(area):
    area.type = "VIEW_3D"
    sp = area.spaces.active
    sp.show_region_ui, sp.show_region_toolbar, sp.show_region_tool_header, sp.show_gizmo_navigate = True, False, False, True
    sp.clip_start, sp.clip_end = .1, 20000
    sp.lens = 60
    sp.overlay.show_text = sp.overlay.show_stats = False
    rv = sp.region_3d
    rv.view_perspective = "ORTHO"
    from mathutils import Euler
    rv.view_rotation = Euler((1.08, 0, .72)).to_quaternion()
    rv.view_distance = 260


def split(area, direction, factor):
    before = set(win().screen.areas)
    with override(area):
        bpy.ops.screen.area_split(direction=direction, factor=factor)
    return next(a for a in win().screen.areas if a not in before)


def steps():
    scene = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    u = scene.unit_settings
    u.system, u.scale_length, u.length_unit = "METRIC", .001, "MILLIMETERS"
    scene.name = "Design"
    first = win().workspace
    for ws in list(bpy.data.workspaces):
        if ws != first:
            with override():
                with bpy.context.temp_override(workspace=ws):
                    bpy.ops.workspace.delete()
            yield
    while len(win().screen.areas) > 1:
        small = min(win().screen.areas, key=lambda a: a.width * a.height)
        with override(small):
            r = bpy.ops.screen.area_close()
        if "FINISHED" not in r:
            raise RuntimeError("could not close an area")
        yield
    view3d(win().screen.areas[0])
    yield
    first.name = "Model"
    for name in ("Schematic", "Wiring", "Board", "Overview"):
        win().workspace = first
        yield
        with override():
            bpy.ops.workspace.duplicate()
        yield
        win().workspace.name = name
    yield
    for ws in ("Model", "Schematic", "Wiring", "Board", "Overview"):
        win().workspace = bpy.data.workspaces[ws]
        yield
        yield
        main = win().screen.areas[0]
        if ws in TREES:
            node(main, TREES[ws])
        a, b = main, split(main, "VERTICAL", .77)
        left, right = sorted((a, b), key=lambda x: x.x)
        node(right, "AtlasChatTree")
        yield
        if ws == "Overview":
            a, b = left, split(left, "VERTICAL", .5)
            l, r = sorted((a, b), key=lambda x: x.x)
            node(r, "AtlasSchematicTree")
            yield
            a, b = r, split(r, "HORIZONTAL", .5)
            lo, hi = sorted((a, b), key=lambda x: x.y)
            node(lo, "AtlasBoardTree")
            for x in (l, lo, hi):
                x.spaces.active.show_region_ui = False
        yield
    for ws in ("Model", "Schematic", "Wiring", "Board", "Overview"):
        win().workspace = bpy.data.workspaces[ws]
        yield
        with override():
            bpy.ops.workspace.reorder_to_back()
        yield
    win().workspace = bpy.data.workspaces["Model"]
    yield
    for w in bpy.data.worlds:
        w.color = (.05, .055, .065)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, compress=True)
    print("SAVED", OUT, [(w.name, [a.type for a in w.screens[0].areas]) for w in bpy.data.workspaces])


gen = steps()


def pump():
    try:
        next(gen)
        return .15
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(pump, first_interval=2)
