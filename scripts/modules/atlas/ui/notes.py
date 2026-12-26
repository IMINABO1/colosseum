"""What is drawn on the model with Annotate: undone and redone like any other change, cleared at once, and kept with the design."""
from __future__ import annotations

import json
import time

import bpy

from .state import S, redraw

LOOKS = ("color", "thickness", "annotation_opacity", "show_in_front", "annotation_hide")
_now: dict = {"root": None, "past": [], "at": -1, "sign": None}       # past: (when, what was drawn), at: which of them is on screen


def _layers():
    ann = bpy.context.scene.annotation
    return [x for x in ann.layers if not x.is_ruler] if ann else []


def _sign():
    return [(x.info, x.annotation_hide, [(f.frame_number, [len(s.points) for s in f.strokes]) for f in x.frames]) for x in _layers()]


def _taken() -> list:
    def points(s):
        flat = [0.0] * (3 * len(s.points))
        s.points.foreach_get("co", flat)
        return flat
    return [{"name": x.info, "looks": {k: list(v) if k == "color" else v for k in LOOKS for v in [getattr(x, k)]},
             "frames": [[f.frame_number, [[s.display_mode, points(s)] for s in f.strokes]] for f in x.frames]} for x in _layers()]


def _put(drawn: list):
    s = bpy.context.scene
    if s.annotation is None:
        if not drawn:
            return
        s.annotation = bpy.data.annotations.new("Annotations")
    ann = s.annotation
    for x in _layers():
        ann.layers.remove(x)
    for x in drawn:
        layer = ann.layers.new(x["name"])
        for k, v in x["looks"].items():
            setattr(layer, k, v)
        for number, strokes in x["frames"]:
            f = layer.frames.new(number)
            for mode, flat in strokes:
                stroke = f.strokes.new()
                stroke.display_mode = mode
                stroke.points.add(count=len(flat) // 3)
                stroke.points.foreach_set("co", flat)
    _now["sign"] = _sign()
    redraw()


def _strokes(drawn: list) -> int:
    return sum(len(f[1]) for x in drawn for f in x["frames"])


def any_drawn() -> bool:
    return any(f.strokes for x in _layers() for f in x.frames)


def _file():
    return S.design.root / ".atlas" / "drawing.json"


def _keep(drawn: list):
    if _strokes(drawn):
        _file().parent.mkdir(parents=True, exist_ok=True)
        _file().write_text(json.dumps(drawn), encoding="utf-8")
    else:
        _file().unlink(missing_ok=True)


def tick():
    if S.design is None:
        return
    if _now["root"] != S.design.root:
        try:
            drawn = json.loads(_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            drawn = []
        _put(drawn)
        _now.update(root=S.design.root, past=[(0.0, drawn)], at=0, sign=_sign())
        return
    if (sign := _sign()) == _now["sign"]:
        return
    _now["sign"] = sign
    past, drawn, now = _now["past"][:_now["at"] + 1], _taken(), time.time()
    if not any(f[1] for x in drawn for f in x["frames"]) and not _strokes(past[-1][1]):
        past[-1] = (past[-1][0], drawn)     # only an empty layer, made as the first line starts
    elif len(past) > 1 and now - past[-1][0] < .5 and _erased(past[-1][1], drawn) and _erased(past[-2][1], past[-1][1]):
        past[-1] = (now, drawn)     # one sweep of the eraser is one step
    else:
        past.append((now, drawn))
    _now["past"] = past[-100:]
    _now["at"] = len(_now["past"]) - 1
    _keep(drawn)


def _erased(before: list, after: list) -> bool:
    size = lambda d: sum(len(s[1]) for x in d for f in x["frames"] for s in f[1])
    return size(after) < size(before)


def when(redo: bool) -> float | None:
    """When the line that undo or redo would change was drawn, or None if there is none."""
    at = _now["at"] + redo
    return _now["past"][at][0] if 0 < at < len(_now["past"]) else None


def step(redo: bool):
    _now["at"] += 1 if redo else -1
    drawn = _now["past"][_now["at"]][1]
    _put(drawn)
    _keep(drawn)
    S.say("Put back what you drew." if redo else "Took back the last thing you drew.")


def undo(redo: bool) -> bool:
    """In the model, Ctrl Z takes back whichever came last: a line you drew or a change to the design."""
    tick()
    mine, theirs = when(redo), S.design.when(redo)
    if mine is None or theirs is not None and (theirs < mine if redo else theirs > mine):
        return False
    step(redo)
    return True


class ATLAS_OT_clear_notes(bpy.types.Operator):
    """Take away everything drawn on the model with Annotate. Ctrl Z brings it back"""
    bl_idname, bl_label, bl_options = "atlas.clear_notes", "Clear drawing", {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return S.design is not None and any_drawn()

    def execute(self, context):
        tick()
        ann = context.scene.annotation
        for x in _layers():
            ann.layers.remove(x)
        tick()
        S.say("Cleared what was drawn. Ctrl Z brings it back.")
        redraw()
        return {"FINISHED"}


def header(la, context):
    """The colour and width of the lines while Annotate is on, and the button that clears them."""
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    ann = context.scene.annotation
    if tool and tool.idname.startswith("builtin.annotate") and ann and (layer := next((x for i, x in enumerate(ann.layers) if i == ann.layers.active_index and not x.is_ruler), None)):
        r = la.row(align=True)
        r.ui_units_x = 6
        r.prop(layer, "color", text="")
        r.prop(layer, "thickness", text="")
    if any_drawn():
        la.operator("atlas.clear_notes", icon="TRASH")


def register():
    bpy.utils.register_class(ATLAS_OT_clear_notes)


def unregister():
    bpy.utils.unregister_class(ATLAS_OT_clear_notes)
