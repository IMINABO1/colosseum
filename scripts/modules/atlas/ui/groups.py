"""Named groups of components in the Assembly list: one row each, opened to see what is in it."""
from __future__ import annotations

import bpy
from bpy.props import EnumProperty, StringProperty

from .. import view
from . import scene
from .state import S, redraw

FEW = 12
_open: set[str] = set()
_joints = {"open": None}


def chosen() -> list[str]:
    return [t[10:] for t in S.selected if t.startswith("component:")]


def draw(la):
    data = S.data
    comps, groups = data["assembly"]["components"], view.groups(data)
    if S.hidden:
        la.operator("atlas.hide", text=f"Show {len(S.hidden)} hidden", icon="HIDE_OFF").what = "all"
    if comps:
        r = la.row(align=True)
        r.enabled = bool(chosen())
        r.operator("atlas.group", icon="OUTLINER_COLLECTION")
        if any(c in cs for cs in groups.values() for c in chosen()):
            r.operator("atlas.group_leave", text="Take out")
    picked = set(chosen())
    col = la.column(align=True)
    for name, ids in groups.items():
        r = col.row(align=True)
        op = r.operator("atlas.group_open", text="", icon="DISCLOSURE_TRI_DOWN" if name in _open else "DISCLOSURE_TRI_RIGHT", emboss=False)
        op.name = name
        s = r.row(align=True)
        s.alignment = "LEFT"
        s.operator("atlas.group_select", text=f"{name}   {len(ids)}", icon="OUTLINER_COLLECTION", emboss=set(ids) <= picked).name = name
        end = r.row(align=True)
        end.alignment = "RIGHT"
        _eye(end, name, set(ids) <= set(S.hidden))
        end.context_string_set("atlas_group", name)
        end.menu("ATLAS_MT_group", text="", icon="DOWNARROW_HLT")
        if name in _open:
            for c in ids:
                _component(col, c, comps[c], True)
    inside = {c for ids in groups.values() for c in ids}
    for k, c in comps.items():
        if k not in inside:
            _component(col, k, c)
    joints = data["assembly"]["joints"]
    if joints:
        la.separator()
        shown = len(joints) <= FEW if _joints["open"] is None else _joints["open"]
        r = la.row(align=True)
        r.alignment = "LEFT"
        r.operator("atlas.group_open", text=f"Joints   {len(joints)}", icon="DISCLOSURE_TRI_DOWN" if shown else "DISCLOSURE_TRI_RIGHT", emboss=False).name = ""
        col = la.column(align=True)
        for k, j in joints.items() if shown else ():
            r = col.row(align=True)
            r.alignment = "LEFT"
            op = r.operator("atlas.select_tag", text=f"{k}   {j['type']}", icon="LINKED" if j["type"] != "fastener" else "MOD_SCREW", emboss=f"joint:{k}" in S.selected)
            op.tag = f"joint:{k}"


def _component(col, k, c, inside=False):
    row = col.row(align=True)
    if inside:
        row.separator(factor=4)
    r = row.row(align=True)
    r.alignment = "LEFT"
    op = r.operator("atlas.select_tag", text=k, icon="PINNED" if c.get("ground") else "CUBE", emboss=f"component:{k}" in S.selected)
    op.tag = f"component:{k}"
    r = row.row(align=True)
    r.alignment = "RIGHT"
    _eye(r, k, k in S.hidden)


def _eye(row, key, hidden):
    op = row.operator("atlas.hide", text="", icon="HIDE_ON" if hidden else "HIDE_OFF", emboss=False)
    op.what, op.id = "toggle", key


class _Named:
    bl_options = {"INTERNAL"}
    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.design is not None


class ATLAS_OT_group(bpy.types.Operator):
    """Put the selected parts together under one name in the Assembly list (Ctrl G). Shift click or drag a box to select several"""
    bl_idname, bl_label = "atlas.group", "Group"
    name: StringProperty(name="Name", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def invoke(self, context, event):
        if not chosen():
            S.say("Click a part first, or drag a box over several.", True)
            return {"CANCELLED"}
        n = 1
        while f"Group {n}" in view.groups(S.data):
            n += 1
        self.name = f"Group {n}"
        return context.window_manager.invoke_props_dialog(self, width=360, confirm_text="Group")

    def draw(self, context):
        self.layout.activate_init = True
        self.layout.prop(self, "name")

    def execute(self, context):
        S.do({"do": "group", "name": self.name, "members": chosen()}, note=f"group {self.name}")
        return {"FINISHED"}


class ATLAS_OT_group_leave(_Named, bpy.types.Operator):
    """Take the selected parts out of their group. The parts stay"""
    bl_idname, bl_label = "atlas.group_leave", "Take out of the group"

    def execute(self, context):
        ids = set(chosen())
        S.do(*[{"do": "ungroup", "name": g, "members": out} for g, cs in view.groups(S.data).items() if (out := [c for c in cs if c in ids])], note="take parts out of a group")
        return {"FINISHED"}


class ATLAS_OT_group_select(_Named, bpy.types.Operator):
    """Select everything in this group"""
    bl_idname, bl_label = "atlas.group_select", "Select the group"

    @classmethod
    def description(cls, context, props):
        scene.glow(view.groups(S.data).get(props.name, ()), 200 * context.preferences.system.ui_scale)
        return "Select everything in this group"

    def execute(self, context):
        S.choose(f"component:{c}" for c in view.groups(S.data).get(self.name, ()) if c not in S.hidden)
        return {"FINISHED"}


class ATLAS_OT_group_open(_Named, bpy.types.Operator):
    """Show or fold away what is in here"""
    bl_idname, bl_label = "atlas.group_open", "Open or close"

    def execute(self, context):
        if self.name:
            _open.symmetric_difference_update({self.name})
        else:
            _joints["open"] = not (len(S.data["assembly"]["joints"]) <= FEW if _joints["open"] is None else _joints["open"])
        redraw()
        return {"FINISHED"}


class ATLAS_OT_group_rename(_Named, bpy.types.Operator):
    """Give this group another name"""
    bl_idname, bl_label = "atlas.group_rename", "Rename"
    to: StringProperty(name="Name", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        self.to = self.name
        return context.window_manager.invoke_props_dialog(self, width=360, confirm_text="Rename")

    def draw(self, context):
        self.layout.activate_init = True
        self.layout.prop(self, "to")

    def execute(self, context):
        if (made := S.do({"do": "rename_group", "name": self.name, "to": self.to}, note=f"rename {self.name}")) and self.name in _open:
            _open.add(made[0])
        return {"FINISHED"}


class ATLAS_OT_group_change(_Named, bpy.types.Operator):
    """Change this group. The parts in it stay where they are"""
    bl_idname, bl_label = "atlas.group_change", "Change the group"
    what: EnumProperty(items=[(k, k, "") for k in ("up", "down", "add", "break")], options={"SKIP_SAVE"})

    def execute(self, context):
        order = list(view.groups(S.data))
        if self.what == "add":
            S.do({"do": "group", "name": self.name, "members": chosen()}, note=f"add to {self.name}")
        elif self.what == "break":
            S.do({"do": "ungroup", "name": self.name}, note=f"ungroup {self.name}")
        else:
            i = order.index(self.name)
            j = i + (1 if self.what == "down" else -1)
            if 0 <= j < len(order):
                order[i], order[j] = order[j], order[i]
                S.do({"do": "arrange_groups", "order": order}, note=f"move {self.name} {self.what} the list")
        return {"FINISHED"}


class ATLAS_MT_group(bpy.types.Menu):
    bl_label = "Group"

    def draw(self, context):
        la, name = self.layout, getattr(context, "atlas_group", "")
        order = list(view.groups(S.data))
        if name not in order:
            return
        la.operator_context = "INVOKE_DEFAULT"
        la.operator("atlas.group_rename", text="Rename…", icon="GREASEPENCIL").name = name
        for what, text, icon, can in (("add", "Add the selected parts", "ADD", bool(set(chosen()) - set(view.groups(S.data)[name]))), ("up", "Move up", "TRIA_UP", name != order[0]),
                                      ("down", "Move down", "TRIA_DOWN", name != order[-1]), ("break", "Ungroup", "X", True)):
            r = la.row()
            r.enabled = can
            op = r.operator("atlas.group_change", text=text, icon=icon)
            op.name, op.what = name, what


CLASSES = (ATLAS_OT_group, ATLAS_OT_group_leave, ATLAS_OT_group_select, ATLAS_OT_group_open, ATLAS_OT_group_rename, ATLAS_OT_group_change, ATLAS_MT_group)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
