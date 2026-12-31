"""Other simulators: the panel that takes the robot and its room to them, checks a movement in MuJoCo and saves movements as a dataset."""
from __future__ import annotations

import bpy

from .. import second
from ..mech import motion as physics
from . import motion
from .state import S

_seen: dict = {"stamp": None, "result": None, "print": (None, None)}


def _last() -> dict | None:
    """What MuJoCo made of a movement last, read again only when it is new."""
    try:
        stamp = str(S.design.root), second.result(S.design.root).stat().st_mtime_ns
    except OSError:
        return None
    if stamp != _seen["stamp"]:
        _seen.update(stamp=stamp, result=second.last(S.design.root))
    return _seen["result"]


def _old(r: dict) -> bool:
    key = S.design.root, S.version
    if _seen["print"][0] != key:
        _seen["print"] = key, physics.fingerprint(S.data)
    return _seen["print"][1] != r["print"]


class ATLAS_PT_training(bpy.types.Panel):
    bl_idname, bl_label, bl_order = "ATLAS_PT_training", "Other simulators", 2
    bl_space_type, bl_region_type, bl_category, bl_options = "VIEW_3D", "UI", motion.TAB, {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == motion.TAB

    def draw(self, context):
        from .panels import paragraphs
        la = self.layout
        col = la.column(align=True)
        col.operator("atlas.form", text="Export robot and room…" if S.data.get("room") else "Export robot…", icon="EXPORT").name = "atlas_robot"
        col.operator("atlas.form", text="Check a movement in MuJoCo…", icon="VIEWZOOM").name = "atlas_second_opinion"
        col.operator("atlas.form", text="Save movements as a dataset…", icon="FILE_TICK").name = "atlas_dataset"
        if (r := _last()) is None:
            return paragraphs(la, context, "MuJoCo is another simulator. Where it and Colosseum agree, a movement is less likely to be a mistake of either.")
        box = la.box()
        paragraphs(box, context, f"MuJoCo against simulation {r['run']}, {r['called']}", "CHECKMARK")
        paragraphs(box, context, second.headline(r) + ".")
        for line in second.why(r):
            paragraphs(box, context, line.strip())
        if r["warnings"]:
            paragraphs(box, context, "MuJoCo gave warnings, so don't rely on this.", "ERROR")
        if _old(r):
            paragraphs(box, context, "The design has changed since.", "SORTTIME")


def register():
    bpy.utils.register_class(ATLAS_PT_training)


def unregister():
    bpy.utils.unregister_class(ATLAS_PT_training)
