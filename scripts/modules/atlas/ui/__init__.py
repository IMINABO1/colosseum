from __future__ import annotations

import time
import traceback

import bpy

from . import allow, bench, changes, chat, chips, code, edit2d, edit3d, far, forms, groups, history, kits, look, loom, motion, notes, pad, panels, parts, push, release, scene, script, tests, training, trials
from .state import S, redraw, remember, settings, start_project, view_of  # noqa: F401

_last = [0.0]
_failed: dict[str, str] = {}


def _pump():
    if chat.C.pump():
        redraw()


def tick():
    """Runs all the time: picks up edits from agents, typed values, chat text, and keeps the current moving."""
    for each in (panels.run_edits, S.tick, chips.tick, code.tick, tests.tick, bench.tick, kits.tick, allow.tick, trials.tick, script.tick, notes.tick, forms.tick, pad.tick, _pump, motion.tick, scene.copied_by_hand, scene.moved_by_hand, scene.drawn_by_hand,
                 scene.selected_by_hand, scene.close_box, look.follow, loom.follow):
        try:
            each()
            _failed.pop(each.__qualname__, None)
        except Exception as e:      # one that fails must not stop the others, or nothing they do by hand arrives any more
            if _failed.get(each.__qualname__) != repr(e):
                _failed[each.__qualname__] = repr(e)
                traceback.print_exc()
                S.say(f"Something in Colosseum went wrong ({e}). The rest keeps working, and your design is safe.", True)
    try:
        live = False
        for win in bpy.context.window_manager.windows:
            for a in win.screen.areas:
                kind = view_of_area(a)
                if S.design and (kind or a.type == "VIEW_3D"):
                    panels.settle(a)
                if a.type == "VIEW_3D":
                    edit3d.see_far(a)
                bad = a.type == "VIEW_3D" and S.report and bool(scene.marked())
                if kind in ("schematic", "wiring") and S.design and (S.opts.show_flow or S.report.errors) or kind == "board" and S.report and S.report.errors or bad:
                    a.tag_redraw()
                    live = True
                elif kind == "loom":
                    a.tag_redraw()
                    live = True
                elif kind == "chat" and (chat.C.busy or chat.C.focus) and time.time() - _last[0] > .25:
                    a.tag_redraw()
        if time.time() - _last[0] > .25:
            _last[0] = time.time()
        return .04 if live or motion.playing() else .1
    except Exception:
        traceback.print_exc()
        return 1.0


def view_of_area(a):
    from .state import VIEW_OF
    return VIEW_OF.get(a.spaces.active.tree_type) if a.type == "NODE_EDITOR" else None


def _zoom_to_mouse():
    """Blender comes with this off, so turn it on. Once a start finds it on, it is the person's own choice and is left alone."""
    if settings().get("zoom_to_mouse"):
        return
    if bpy.context.preferences.inputs.use_zoom_to_mouse:
        remember(zoom_to_mouse=True)
    else:
        bpy.context.preferences.inputs.use_zoom_to_mouse = True


def begin():
    """Open the last design once the window exists."""
    if S.design is None and not bpy.app.background:
        try:
            bpy.context.preferences.view.show_navigate_ui = False  # ATLAS_GGT_view draws these buttons
            _zoom_to_mouse()
            bpy.context.scene.tool_settings.use_keyframe_insert_auto = False    # a drag changes the design; Blender's own animation isn't used
            panels.open_design(start_project())
            scene.apply_style()
        except Exception:
            traceback.print_exc()
    return None


def register():
    for m in (edit2d, pad, parts, edit3d, push, chat, look, motion, history, loom, groups, notes, forms, panels, chips, code, tests, bench, far, kits, allow, release, changes, trials, training, script, scene):
        m.register()
    bpy.app.timers.register(tick, first_interval=.5, persistent=True)
    bpy.app.timers.register(begin, first_interval=.2, persistent=True)


def unregister():
    for fn in (tick, begin):
        if bpy.app.timers.is_registered(fn):
            bpy.app.timers.unregister(fn)
    for m in (scene, script, training, trials, changes, release, allow, kits, far, bench, tests, code, chips, panels, forms, notes, groups, loom, history, motion, look, chat, push, edit3d, parts, pad, edit2d):
        m.unregister()
