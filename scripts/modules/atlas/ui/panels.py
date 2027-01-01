"""Side panels, headers and menus. Every field writes to the design file through a command."""
from __future__ import annotations

import copy
import re
import textwrap
import time
from pathlib import Path

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from .. import alerts, view
from ..doc import CommandError
from ..elec import packages, programs
from ..elec.library import fmt, parse_value
from ..mech import contacts
from ..mech import motion as mechanics
from ..mech.commands import _members
from ..pad import COLORS
from . import allow, changes, chat, edit3d, forms, groups, history, kits, loom, motion, notes, pad, release, scene
from .edit3d import num
from .state import S, VIEW_OF, example, home, redraw, settings, view_of

_queue: list = []
_filling = False
ICONS = {"error": "CANCEL", "warning": "ERROR"}


def _edited(self, context):
    if not _filling:
        _queue.append((self.target, self.key, self.value))


class AtlasField(bpy.types.PropertyGroup):
    label: StringProperty()
    unit: StringProperty()
    target: StringProperty()
    key: StringProperty()
    group: StringProperty()
    value: StringProperty(update=_edited)


def _style(self, context):
    scene.apply_style()


def _explode(self, context):
    scene.moved_slider("explode")
    scene.sync()


def _touch(self, context):
    redraw()


def _provider(self, context):
    self["model"] = 0
    self["effort"] = 0


class AtlasSettings(bpy.types.PropertyGroup):
    fields: CollectionProperty(type=AtlasField)
    sheet_style: EnumProperty(name="Sheet", update=_touch, items=[("sheet", "Red on white", ""), ("kicad", "Cream", ""), ("print", "Black and white", ""), ("dark", "Dark", "")])
    ansi: BoolProperty(name="Zigzag resistors", description="ANSI symbols instead of IEC", update=_touch)
    show_flow: BoolProperty(name="Current", description="Show charge moving where current really flows", default=True, update=_touch)
    show_values: BoolProperty(name="Values", description="Show solved voltages and currents", default=True, update=_touch)
    layer_view: EnumProperty(name="Copper", update=_touch, items=[("both", "All", ""), ("top", "Top", ""), *((f"in{k}", f"Inner {k}", "") for k in range(1, 5)), ("bottom", "Bottom", "")])
    track_width: FloatProperty(name="Track", default=.3, min=.1, max=10, precision=2)
    style3d: EnumProperty(name="Look", items=scene.STYLES, update=_style)
    explode: FloatProperty(name="Explode", min=0, max=1, subtype="FACTOR", update=_explode, description="Pull the assembly apart the way it really comes apart, or only the parts that are selected")
    play_speed: FloatProperty(name="Speed", description="1 is real speed, 0.1 is ten times slower, 4 is four times faster", default=1, min=.0005, max=1000, soft_min=.001, soft_max=100, precision=3, step=10)
    play_time: FloatProperty(name="Time", description="Drag to any moment. It pauses there", unit="NONE", precision=4, step=.1, get=motion.get_time, set=motion.set_time)
    show_room: BoolProperty(name="Show the room", description="Show the scanned room on this tab. Hidden, it is still there for the simulation", default=True, update=motion.touched)
    play_bends: FloatProperty(name="Bends ×", description="Draw lasting bends this many times larger than they are, because most are too small to see", default=1, min=1, max=200, soft_max=50, precision=0, step=100, update=motion.touched)
    fragment_name: StringProperty(name="Name", description="What this piece is called, here and for the assistant", get=motion.get_name, set=motion.set_name)
    play_view: EnumProperty(name="View", items=motion.VIEWS, update=motion.review)
    play_explode: FloatProperty(name="Explode", min=0, max=1, subtype="FACTOR", update=motion.spread, description="Pull this moment of the simulation apart, pieces and all, or only the parts that are selected")
    show_connectors: BoolProperty(name="Connectors", description="Show where parts can be joined", update=_touch)
    joint_type: EnumProperty(name="Joint", items=[(k, k.capitalize(), d) for k, d in (("rigid", "Fixed"), ("revolute", "Turns about its axis"), ("slider", "Slides along its axis"),
                                                                                     ("cylindrical", "Turns and slides"), ("planar", "Slides on a plane"), ("ball", "Swivels"))])
    pad_tool: EnumProperty(name="Tool", items=pad.TOOLS, update=_touch)
    pad_color: EnumProperty(name="Colour", description="For what you draw next, and for the shapes that are selected", items=[(c, c.capitalize(), "") for c in COLORS], update=pad.recolour)
    provider: EnumProperty(name="Assistant", items=chat.provider_items, update=_provider)
    model: EnumProperty(name="Model", items=chat.model_items)
    effort: EnumProperty(name="Effort", items=chat.effort_items)
    permit: EnumProperty(name="Permission", description="Whether the assistant waits for you before it runs commands and changes files. Changing the design never waits", items=chat.PERMITS, get=chat.get_permit, set=chat.set_permit)
    feature: StringProperty()
    new_dim: StringProperty(name="Name")
    new_dim_value: StringProperty(name="Value", default="10")


def _leaves(prefix, v):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _leaves(f"{prefix}.{k}" if prefix else str(k), x)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _leaves(f"{prefix}.{i}", x)
    else:
        yield prefix, v


def _set_path(obj, path, value):
    *head, last = path.split(".")
    for h in head:
        obj = obj[int(h)] if isinstance(obj, list) else obj[h]
    if isinstance(obj, list):
        obj[int(last)] = value
    else:
        obj[last] = value


def _text(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


XYZ = {"0": "X", "1": "Y", "2": "Z"}


def refill():
    """List the editable values of whatever is selected."""
    global _filling
    if S.design is None:
        return
    rows = []
    add = lambda group, label, target, key, value, unit="": rows.append((group, label, target, key, _text(value), unit))
    d = S.data
    for k, v in d["params"].items():
        add("dims", k, "param", k, v, "mm")
    kind, key = S.active or ("", "")
    if kind == "part":
        kind = "symbol"
    if kind == "symbol" and key in d["circuit"]["symbols"]:
        from ..elec.library import props_of
        sym, dev = d["circuit"]["symbols"][key], S.ctx.ckt.devices[key]
        add("sel", "Name", "rename", key, key)
        for k, v in props_of(dev, sym).items() if dev else ():
            if isinstance(v, dict):
                used = [p.name for p in dev.pins if p.type == "bidirectional" and len(S.ctx.ckt.pins_on(S.ctx.ckt.net_of[f"{key}.{p.name}"])) > 1]
                for p in used:
                    add("sel", f"Pin {p}", f"pinmode:{key}", p, v.get(p, "input"))
            else:
                u = dev.units.get(k, "")
                shown = fmt(v, "", 6).replace(" ", "") if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                add("sel", k.replace("_", " ").capitalize(), f"prop:{key}", k, shown, u)
        if key in d["pcb"].get("placement", {}):
            p = d["pcb"]["placement"][key]
            for i in (0, 1):
                add("sel", f"Board {XYZ[str(i)]}", f"place:{key}", f"at.{i}", p["at"][i], "mm")
            add("sel", "Board turn", f"place:{key}", "rot", p.get("rot", 0), "°")
    elif kind == "wire" and key in d["circuit"]["wires"]:
        w = d["circuit"]["wires"][key]
        for k, u in (("awg", "AWG"), ("color", ""), ("length_mm", "mm")):
            add("sel", {"awg": "Gauge", "color": "Colour", "length_mm": "Length"}[k], f"wire:{key}", k, w.get(k, ""), u)
    elif kind == "label" and key in d["circuit"]["labels"]:
        add("sel", "Net", f"label:{key}", "net", d["circuit"]["labels"][key]["net"])
    elif kind == "track" and key in d["pcb"].get("tracks", {}):
        add("sel", "Width", f"track:{key}", "w", d["pcb"]["tracks"][key]["w"], "mm")
    elif kind == "joint" and key in d["assembly"]["joints"]:
        _joint_rows(add, key, d["assembly"]["joints"][key])
    elif kind == "component" and key in d["assembly"]["components"]:
        c = d["assembly"]["components"][key]
        spec = d["parts"][c["part"]]
        if "library" in spec:
            for k, v in spec.get("params", {}).items():
                add("feat", k.capitalize(), f"bought:{c['part']}", k, v)
        else:
            f = next((f for f in spec["features"] if f["id"] == S.opts.feature), None)
            if f:
                if f["type"] == "sketch" and f.get("constraints"):
                    for i, q in enumerate(f["constraints"]):
                        if "value" in q:
                            add("feat", f"{q['type'].replace('_', ' ').capitalize()}  {' '.join(x for x in q['of'] if x != 'o')}", f"feature:{c['part']}:{f['id']}", f"constraints.{i}.value", q["value"], "°" if q["type"] == "angle" else "mm")
                else:
                    for path, v in _leaves("", {} if f["type"] == "step" else {k: v for k, v in f.items() if k not in ("id", "type")}):
                        head, _, tail = path.rpartition(".")
                        lab = f"{head.replace('.', ' ')} {XYZ.get(tail, tail)}".strip() if head else path
                        add("feat", lab.replace("_", " ").capitalize(), f"feature:{c['part']}:{f['id']}", path, v)
        held = [(k, j) for k, j in d["assembly"]["joints"].items() if key in _members(j)]
        for k, j in held[:3]:
            if j["type"] != "fastener":
                _joint_rows(add, k, j)
        own = c.get("physics", {})
        for k, label, u in (("friction", "Friction", ""), ("rest_friction", "Friction at rest", ""), ("bounce", "Bounce", ""), ("drag", "Drag coefficient", "")):
            add("moves", label, f"physics:{key}", k, own.get(k, ""), u)
        for i in range(3):
            add("moves", f"Magnet {XYZ[str(i)]}", f"physics:{key}", f"magnet.{i}", own.get("magnet", ["", "", ""])[i], "A·m²")
        if not held or c.get("ground"):
            for g, u in (("at", "mm"), ("rot", "°")):
                v = c.get(g, [0, 0, 0])
                for i in range(3):
                    add("place", f"{'Position' if g == 'at' else 'Turn'} {XYZ[str(i)]}", f"component:{key}", f"{g}.{i}", v[i], u)
    _filling = True
    try:
        fs = S.opts.fields
        same = len(fs) == len(rows) and all((f.target, f.key) == (r[2], r[3]) for f, r in zip(fs, rows))
        if not same:
            fs.clear()
        for i, r in enumerate(rows):
            f = fs[i] if same else fs.add()
            f.group, f.label, f.target, f.key, f.unit = r[0], r[1], r[2], r[3], r[5]
            if f.value != r[4]:
                f.value = r[4]
    finally:
        _filling = False


refill.on_select = True


def _joint_rows(add, k, j):
    add("joint", f"{k}: type", f"joint:{k}", "type", j["type"])
    if j["type"] == "fastener":
        add("joint", "Pull on it", f"joint:{k}", "load_n", j.get("load_n", ""), "N")
        return
    add("joint", "Gap", f"joint:{k}", "offset", j.get("offset", 0), "mm")
    add("joint", "Twist", f"joint:{k}", "angle", j.get("angle", 0), "°")
    for key, label, unit in (("shift", "Moved", "mm"), ("tilt", "Turned", "°")):
        if key in j or key == "shift" and "tilt" in j:
            for i, v in enumerate(j.get(key) or (0, 0, 0)):
                add("joint", f"{label} {'XYZ'[i]}", f"joint:{k}", f"{key}.{i}", v, unit)
    if j["type"] != "rigid":
        lim = j.get("limits") or ["", ""]
        add("joint", "Position", f"joint:{k}", "value", j.get("value", 0), "mm" if j["type"] in ("slider", "cylindrical") else "°")
        add("joint", "From", f"joint:{k}", "limits.0", lim[0])
        add("joint", "To", f"joint:{k}", "limits.1", lim[1])
        if j["type"] in ("slider", "cylindrical"):
            add("joint", "Motor force", f"joint:{k}", "force_n", j.get("force_n", ""), "N")
        elif j["type"] != "ball":
            add("joint", "Motor torque", f"joint:{k}", "torque_nm", j.get("torque_nm", ""), "N·m")
        if j["type"] != "ball":
            add("joint", "Friction", f"joint:{k}", "friction", j.get("friction", ""), "N" if j["type"] in ("slider", "cylindrical") else "N·m")
            add("joint", "Friction at rest", f"joint:{k}", "rest_friction", j.get("rest_friction", ""), "N" if j["type"] in ("slider", "cylindrical") else "N·m")


def run_edits():
    """Apply typed values outside the callback that reported them."""
    while _queue:
        target, key, text = _queue.pop(0)
        kind, _, ref = target.partition(":")
        d, v = S.data, num(text) if text.strip() else None
        ok = True
        if kind == "param":
            ok = S.do({"do": "set_param", "name": key, "value": v}, note=f"{key} = {text}")
        elif kind == "rename":
            ok = S.do({"do": "rename_symbol", "ref": key, "to": text.strip()})
            if ok:
                S.select(f"symbol:{text.strip()}")
        elif kind == "prop":
            old = S.ctx.props(ref).get(key)
            val = text.strip().lower() in ("true", "yes", "on", "1") if isinstance(old, bool) else text.strip()
            ok = S.do({"do": "set_props", "ref": ref, "props": {key: val}}, note=f"{ref} {key} = {text}")
        elif kind == "pinmode":
            ok = S.do({"do": "set_props", "ref": ref, "props": {"pins": {**d["circuit"]["symbols"][ref]["props"].get("pins", {}), key: text.strip().lower()}}})
        elif kind == "place":
            p = copy.deepcopy(d["pcb"]["placement"][ref])
            p.setdefault("rot", 0)
            _set_path(p, key, v or 0)
            ok = S.do({"do": "place_part", "ref": ref, **p})
        elif kind == "wire":
            val = v if key == "color" else int(v or 22) if key == "awg" else v
            ok = S.do({"do": "set_wire", "wire": ref, key: val})
        elif kind == "label":
            ok = S.do({"do": "set_label", "id": ref, "net": text.strip()})
        elif kind == "track":
            t = d["pcb"]["tracks"][ref]
            ok = S.do({"do": "delete_track", "id": ref}, {"do": "add_track", "net": t["net"], "pts": t["pts"], "layer": t["layer"], "w": v or t["w"], "id": ref}, note="track width")
        elif kind == "joint":
            j = d["assembly"]["joints"][ref]
            if key.startswith("limits."):
                lim = list(j.get("limits") or [0, 0])
                end = int(key[-1])
                lim[end] = v or 0
                if lim[0] > lim[1]:
                    lim[1 - end] = lim[end]
                key, v = "limits", lim
            elif key.startswith(("shift.", "tilt.")):
                key, _, i = key.partition(".")
                own = list(j.get(key) or (0, 0, 0))
                own[int(i)] = v or 0
                v = own if any(own) else None
            ok = S.do({"do": "set_joint", "id": ref, "changes": {key: v}}, note=f"{ref} {key}")
        elif kind == "physics":
            own = copy.deepcopy(d["assembly"]["components"][ref].get("physics", {}))
            if key.startswith("magnet."):
                own.setdefault("magnet", [0, 0, 0])[int(key[-1])] = v or 0
                if not any(own["magnet"]):
                    del own["magnet"]
            else:
                own[key] = v
            ok = S.do({"do": "set_physics", "id": ref, "reset": True, **{k: x for k, x in own.items() if x is not None}}, note=f"{ref} {key}")
        elif kind == "component":
            c = d["assembly"]["components"][ref]
            box = {g: list(c.get(g, [0, 0, 0])) for g in ("at", "rot")}
            _set_path(box, key, v or 0)
            ok = S.do({"do": "move_component", "id": ref, **box})
        elif kind == "bought":
            ok = S.do({"do": "set_part", "name": ref, "params": {key: v}})
        elif kind == "feature":
            part, _, fid = ref.partition(":")
            f = copy.deepcopy(next(f for f in d["parts"][part]["features"] if f["id"] == fid))
            _set_path(f, key, v)
            top = key.partition(".")[0]
            ok = S.do({"do": "edit_feature", "part": part, "id": fid, "changes": {top: f[top]}}, note=f"{fid} {key} = {text}")
        if ok is None:
            refill()


def rows(layout, group):
    any_ = False
    col = layout.column(align=True)
    for f in S.opts.fields:
        if f.group == group:
            any_ = True
            sp = col.split(factor=.46, align=True)
            sp.label(text=f.label)
            r = sp.row(align=True)
            r.prop(f, "value", text="")
            if f.unit:
                r.label(text=f.unit)
    return any_


def paragraphs(layout, context, text, icon="NONE", drop=0, wide=None):
    k = context.preferences.system.ui_scale
    n = max(18, int(((wide or context.region.width) - 50 * k) / (6.6 * k)) - drop)
    col = layout.column(align=True)
    col.scale_y = .8
    for i, line in enumerate(textwrap.wrap(text, n)):
        col.label(text=line, icon=icon if i == 0 else ("BLANK1" if icon != "NONE" else "NONE"))


class Side:
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name != motion.TAB and (context.space_data.type == "VIEW_3D" or view_of(context) in ("schematic", "wiring", "board"))


class SelectionPanel(Side):
    bl_label, bl_category, bl_order = "Selected", "Design", 0

    def draw(self, context):
        la = self.layout
        kind, key = S.active or ("", "")
        if len(S.selected) > 1:
            ids = groups.chosen()
            whole, rest = view.whole_groups(S.data, ids)
            if whole and not rest and len(ids) == len(S.selected):
                have = scene.model().components
                la.label(text=", ".join(whole[:3]) + (f" and {len(whole) - 3} more" if len(whole) > 3 else ""), icon="OUTLINER_COLLECTION")
                la.label(text=f"{len(ids)} parts, {sum(have[c].mass for c in ids if c in have):.1f} g")
                return
            la.label(text=f"{len(S.selected)} selected. Showing the last one")
        if not kind:
            la.label(text="Nothing selected")
            return
        forms.more(la)
        if scene.where(f"{kind}:{key}"):
            la.operator("atlas.look", icon="ZOOM_SELECTED").what = "model"
        d = S.data
        if kind == "part":
            kind = "symbol"
        if kind == "symbol" and key in d["circuit"]["symbols"]:
            dev = S.ctx.ckt.devices[key]
            la.label(text=dev.title if dev else key, icon="PLUGIN")
            st = S.report.device_state.get(key)
            if st:
                bad = st["state"] != "working"
                paragraphs(la, context, f"{st['state'].capitalize()}: {st['why']}", "CANCEL" if bad else "CHECKMARK")
            rows(la, "sel")
            if view_of(context) != "board" and d["pcb"].get("outline") and key not in d["pcb"].get("placement", {}):
                la.operator("atlas.to_board", icon="MESH_GRID").ref = key
            if dev and (board := programs.board_of(dev)):
                kits.abilities(la, context, board)
                kits.needed(la, context, [board])
                la.operator("atlas.program", text="Program" if key in programs.of(d) else "Write a program", icon="TEXT").ref = key
                if key in programs.of(d):
                    la.popover("ATLAS_PT_code_tests_popup", text="Code tests", icon="EXPERIMENTAL")
                    la.popover("ATLAS_PT_board_popup", text="Real board", icon="PLUGIN")
            if dev and dev.source:
                la.operator("wm.url_open", text="Datasheet", icon="URL").url = dev.source
        elif kind == "component" and key in d["assembly"]["components"]:
            self._component(la, context, d, key)
        else:
            la.label(text=f"{kind.capitalize()} {key}")
            if not rows(la, "sel"):
                rows(la, "joint")

    def _component(self, la, context, d, key):
        c = d["assembly"]["components"][key]
        spec = d["parts"][c["part"]]
        m = scene.model()
        row = la.row()
        row.label(text=key, icon="CUBE")
        if key in m.components:
            row.label(text=f"{m.components[key].mass:.1f} g")
        la.label(text=f"{spec.get('title', c['part'])}, {m.components[key].material if key in m.components else spec.get('material', '')}")
        if "library" not in spec:
            col = la.column(align=True)
            for f in spec["features"]:
                r = col.row(align=True)
                r.alignment = "LEFT"
                op = r.operator("atlas.feature", text=f"{f['id']}   {f['type']}", icon="TRIA_DOWN" if f["id"] == S.opts.feature else "TRIA_RIGHT", emboss=f["id"] == S.opts.feature)
                op.id = f["id"]
                if f["id"] == S.opts.feature:
                    r.operator("atlas.delete_feature", text="", icon="X").part = c["part"]
                    rows(col.box(), "feat")
            la.operator("atlas.script", text="Edit as a script", icon="TEXT").part = c["part"]
        else:
            rows(la, "feat")
        if any(f.group == "joint" for f in S.opts.fields):
            la.label(text="Held by", icon="LINKED")
            rows(la, "joint")
        rows(la, "place")
        if any(f.group == "moves" for f in S.opts.fields):
            la.label(text="When it moves", icon="PHYSICS")
            rows(la, "moves")


class DimsPanel(Side):
    bl_label, bl_category, bl_order = "Dimensions", "Design", 1

    def draw(self, context):
        la = self.layout
        if not rows(la, "dims"):
            paragraphs(la, context, "Name a dimension, then type =name in any field to use it.")
        r = la.row(align=True)
        r.prop(S.opts, "new_dim", text="")
        r.prop(S.opts, "new_dim_value", text="")
        r.operator("atlas.add_dim", text="", icon="ADD")
        la.menu(forms.menu_name("Tolerances"))


class PartsPanel(Side):
    bl_label, bl_category, bl_order = "Assembly", "Design", 2

    @classmethod
    def poll(cls, context):
        return Side.poll.__func__(cls, context) and context.space_data.type == "VIEW_3D"

    def draw(self, context):
        groups.draw(self.layout)


def list_checks(la, context, wide=None):
    """What the rules found, with buttons to go there. wide is in pixels, for when it isn't in a side panel."""
    r = S.report
    if r is None:
        return
    n, w = (sum(a.worst.severity == s for a in S.alerts) for s in ("error", "warning"))
    top = la.row()
    top.label(text=f"{alerts.counted(S.alerts, 'error')}, {alerts.counted(S.alerts, 'warning')}" if n or w else "Every rule passes", icon="CANCEL" if n else "ERROR" if w else "CHECKMARK")
    if wide:
        shut = top.row()
        shut.alignment = "RIGHT"
        shut.operator("atlas.close_checks", text="Close", icon="X")
    if S.stale:
        la.label(text="Checking the assembly…", icon="SORTTIME")
    if (came := S.data.get("imported")) and came["notes"]:
        b = la.box()
        top = b.row()
        top.label(text=f"Imported from {came['from']}", icon="IMPORT")
        top.operator("atlas.dismiss_notes", text="", icon="X")
        for note in came["notes"]:
            paragraphs(b, context, note, "DOT", 3, wide)
    shown = S.alert
    dated = any(a.since for a in S.alerts)
    for i, a in enumerate(S.alerts):
        if dated and not a.since and (i == 0 or S.alerts[i - 1].since or S.alerts[i - 1].worst.severity != a.worst.severity):
            la.label(text=f"Older {'problems' if a.worst.severity == 'error' else 'warnings'}")
        _alert(la.box(), context, a, shown and shown[0] is a, wide)
    if not S.stale:
        for said in contacts.in_words(S.data, r.met):
            paragraphs(la, context, said, "LINKED", 3, wide)
    waived = [f for f in r.findings if f.waived]
    if waived:
        la.label(text=f"{len(waived)} accepted by you")
        for f in waived:
            la.label(text=f"{f.title}: {f.waived}", icon="CHECKBOX_HLT")


def _alert(b, context, a, shown, wide):
    f, many = a.worst, len(a.findings)
    top = b.row()
    say = top.column()
    paragraphs(say, context, a.head, ICONS.get(f.severity, "INFO"), 11, wide)
    top.operator("atlas.show_finding", text="", icon="VIEWZOOM", depress=bool(shown)).key = a.key
    top.operator("atlas.accept", text="", icon="CHECKBOX_DEHLT").key = a.key
    if f.touching:
        b.operator("atlas.meant_to_touch", icon="LINKED").key = a.key
    if a.since:
        paragraphs(b, context, alerts.in_words(a.since) + ".", "TIME", 3, wide)
        if a.since.get("note") and a.since["rev"] in S.steps:
            back = sum(s >= a.since["rev"] for s in S.steps)
            b.operator("atlas.undo_since", text="Undo it" if back == 1 else f"Undo back to before it ({back} changes)", icon="LOOP_BACK").rev = a.since["rev"]
    paragraphs(b, context, ("The worst: " if many > 1 and f.rule == "M01" else "For example: " if many > 1 else "") + f.message, wide=wide)
    if f.fix:
        paragraphs(b, context, f.fix, "FORWARD", 3, wide)
    if once := [x for x in a.findings if x.accepted_before]:
        paragraphs(b, context, f"You accepted {'this' if many == 1 else f'{len(once)} of these'} before: “{once[0].accepted_before}”. {'It is' if many == 1 else 'They are'} worse now, or what you accepted then wasn't kept.", "RECOVER_LAST", 3, wide)
    if many == 1:
        return
    page = _open.get(a.key)
    b.operator("atlas.open_alert", text=f"All {many} places", icon="RIGHTARROW" if page is None else "DOWNARROW_HLT", emboss=False).key = a.key
    if page is None:
        return
    first = min(page, (many - 1) // PAGE) * PAGE
    for x in a.findings[first:first + PAGE]:
        r = b.row(align=True)
        r.label(text=" and ".join(x.where.get("parts", ())) or x.message)
        r.operator("atlas.show_finding", text="", icon="VIEWZOOM").key = x.key
        r.operator("atlas.accept", text="", icon="CHECKBOX_DEHLT").key = x.key
    if many > PAGE:
        r = b.row(align=True)
        for icon, to in (("TRIA_LEFT", first // PAGE - 1), ("TRIA_RIGHT", first // PAGE + 1)):
            c = r.row(align=True)
            c.enabled = 0 <= to <= (many - 1) // PAGE
            op = c.operator("atlas.open_alert", text="", icon=icon)
            op.key, op.page = a.key, to
        r.label(text=f"{first + 1} to {min(first + PAGE, many)} of {many}")


PAGE = 10
_open: dict[str, int] = {}      # the alerts whose places are all listed, and the page each is at


class ATLAS_OT_open_alert(bpy.types.Operator):
    """List every place where this is wrong"""
    bl_idname, bl_label, bl_options = "atlas.open_alert", "All places", {"INTERNAL"}
    key: StringProperty(options={"SKIP_SAVE"})
    page: IntProperty(default=-1, options={"SKIP_SAVE"})

    def execute(self, context):
        if self.page >= 0:
            _open[self.key] = self.page
        elif _open.pop(self.key, None) is None:
            _open[self.key] = 0
        redraw()
        return {"FINISHED"}


class ATLAS_OT_undo_since(bpy.types.Operator):
    """Undo the change that brought this, and what was changed after it. Redo brings it back"""
    bl_idname, bl_label, bl_options = "atlas.undo_since", "Undo it", {"INTERNAL"}
    rev: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        S.undo_since(self.rev)
        return {"FINISHED"}


class ChecksPanel(Side):
    bl_label, bl_category, bl_order = "Checks", "Checks", 0

    def draw(self, context):
        list_checks(self.layout, context)
        self.layout.menu(forms.menu_name("Rules and goals"))


class HistoryPanel(Side):
    bl_label, bl_category, bl_order = "History", history.TAB, 0

    def draw(self, context):
        history.draw(self.layout, context, paragraphs)


class ReleasePanel(Side):
    bl_label, bl_category, bl_order, bl_options = "Releases", history.TAB, -1, {"DEFAULT_CLOSED"}

    def draw(self, context):
        release.draw(self.layout, context, paragraphs)


class ChangesPanel(Side):
    bl_label, bl_category, bl_order, bl_options = "Changes", history.TAB, -1, {"DEFAULT_CLOSED"}

    def draw(self, context):
        changes.draw(self.layout, context, paragraphs)


class ATLAS_PT_problems(bpy.types.Panel):
    bl_idname, bl_label = "ATLAS_PT_problems", "Checks"
    bl_space_type, bl_region_type, bl_options, bl_ui_units_x = "TOPBAR", "HEADER", {"INSTANCED"}, 22

    def draw(self, context):
        list_checks(self.layout, context, self.bl_ui_units_x * 20 * context.preferences.system.ui_scale)


def _pair(cls, idname):
    out = []
    for space in ("VIEW_3D", "NODE_EDITOR"):
        out.append(type(f"ATLAS_PT_{idname}_{space.lower()}", (cls, bpy.types.Panel), {"bl_idname": f"ATLAS_PT_{idname}_{space.lower()}", "bl_space_type": space, "bl_label": cls.bl_label,
                                                                                    "bl_category": cls.bl_category, "bl_order": cls.bl_order, "bl_region_type": "UI", "bl_options": getattr(cls, "bl_options", set())}))
    return out


class ATLAS_OT_select_tag(bpy.types.Operator):
    """Select this"""
    bl_idname, bl_label, bl_options = "atlas.select_tag", "Select", {"INTERNAL"}
    tag: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        kind, _, key = props.tag.partition(":")
        if kind in ("component", "joint") and (ids := mechanics.meanings(S.data).get(key)):
            scene.glow(ids, 200 * context.preferences.system.ui_scale)
        return "Select this. Shift: add it to the others, or take it out"

    def invoke(self, context, event):
        S.select(self.tag, event.shift or event.ctrl)
        return {"FINISHED"}

    def execute(self, context):
        S.select(self.tag)
        return {"FINISHED"}


class ATLAS_OT_feature(bpy.types.Operator):
    """Edit this step"""
    bl_idname, bl_label, bl_options = "atlas.feature", "Feature", {"INTERNAL"}
    id: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        S.opts.feature = "" if S.opts.feature == self.id else self.id
        refill()
        return {"FINISHED"}


class ATLAS_OT_delete_feature(bpy.types.Operator):
    """Remove this step from the part"""
    bl_idname, bl_label, bl_options = "atlas.delete_feature", "Delete step", {"INTERNAL"}
    part: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        S.do({"do": "delete_feature", "part": self.part, "id": S.opts.feature}, note=f"delete {S.opts.feature}")
        return {"FINISHED"}


class ATLAS_OT_add_dim(bpy.types.Operator):
    """Add a named dimension"""
    bl_idname, bl_label = "atlas.add_dim", "Add dimension"

    def execute(self, context):
        if S.do({"do": "set_param", "name": S.opts.new_dim.strip(), "value": num(S.opts.new_dim_value)}, note="new dimension"):
            S.opts.new_dim = ""
        return {"FINISHED"}


class ATLAS_OT_to_board(bpy.types.Operator):
    """Put this part's footprint on the circuit board"""
    bl_idname, bl_label = "atlas.to_board", "Put on the board"
    ref: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        x0, y0, x1, y1 = S.ctx.board.bounds
        S.do({"do": "place_part", "ref": self.ref, "at": [(x0 + x1) / 2, (y0 + y1) / 2]}, note=f"place {self.ref}")
        return {"FINISHED"}


class ATLAS_OT_new_board(bpy.types.Operator):
    """Start a circuit board for this circuit"""
    bl_idname, bl_label = "atlas.new_board", "New board"
    kind: EnumProperty(name="Shape", items=[("rect", "Rectangle", ""), ("arduino_uno", "Arduino Uno shield", "")])
    w: FloatProperty(name="Width", default=60, min=5)
    h: FloatProperty(name="Height", default=40, min=5)
    pour: BoolProperty(name="Fill the bottom with ground", default=True)
    home: BoolProperty(name="I'll etch it at home", description="Wider tracks, gaps and holes than a board factory needs", default=False)

    @classmethod
    def poll(cls, context):
        return S.design is not None

    @staticmethod
    def was_home():
        from ..elec.board import HOME
        return HOME.items() <= S.data["pcb"].get("rules", {}).items()

    def invoke(self, context, event):
        self.home = self.was_home()
        return context.window_manager.invoke_props_dialog(self, width=280)

    def draw(self, context):
        la = self.layout
        la.prop(self, "kind")
        if self.kind == "rect":
            la.prop(self, "w")
            la.prop(self, "h")
        la.prop(self, "pour")
        la.prop(self, "home")

    def execute(self, context):
        c = {"do": "set_board", "pours": [{"net": "GND", "layer": "bottom"}] if self.pour else []}
        c.update({"size": [self.w, self.h]} if self.kind == "rect" else {"outline": "arduino_uno"})
        if self.home != self.was_home():
            c["made"] = "home" if self.home else "factory"
        S.do(c, note="new board")
        return {"FINISHED"}


_led = 0.0


def show_scope(asked=True):
    """Put the graphs on screen, on the tab that is open if it has a drawing, or on the Schematic tab."""
    global _led
    from . import edit2d
    win = bpy.context.window or bpy.context.window_manager.windows[0]
    at = lambda *kinds: [a for a in win.screen.areas if a.type == "NODE_EDITOR" and VIEW_OF.get(a.spaces.active.tree_type) in kinds]
    if not at("scope"):
        home = max(at("schematic", "wiring", "board"), key=lambda a: a.width * a.height, default=None)
        if home is None:
            if not asked and time.time() - _led < 300:      # taking someone off their tab again and again would be a nuisance
                return S.say("The assistant simulated the circuit. The graphs are on the Schematic tab.")
            _led = time.time()
            win.workspace = bpy.data.workspaces["Schematic"]
            bpy.app.timers.register(lambda: show_scope(asked) if at("scope", "schematic") else None, first_interval=.15)     # its panes have no size until it has been drawn once
            return
        before = set(win.screen.areas)
        with bpy.context.temp_override(window=win, screen=win.screen, area=home, region=next(r for r in home.regions if r.type == "WINDOW")):
            bpy.ops.screen.area_split(direction="HORIZONTAL", factor=.5)
        low = next(a for a in win.screen.areas if a not in before)      # a split at half makes the new pane at the bottom
        low.spaces.active.tree_type = "AtlasScopeTree"
        low.spaces.active.show_region_ui = False
    for a in at("scope"):
        a.spaces.active.show_region_toolbar = False
    for key, v in edit2d.VIEWS.items():
        if key[1] == "AtlasScopeTree":
            v.k = 0
    redraw()


NEEDS = {"time": ("seconds", "start", "show"), "frequency": ("source", "low", "high", "show"), "spectrum": ("hz", "show"), "sweep": ("part", "from_", "to", "show"), "temperature": ("cold", "hot", "show"),
         "spread": ("percent", "show"), "sensitivity": ("show",), "noise": ("source", "out", "low", "high"), "transfer": ("source", "out"), "poles": ("source", "out"), "truth": ("inputs", "show"), "life": ("battery", "amps", "show")}


class ATLAS_OT_simulate(bpy.types.Operator):
    """See how the circuit's voltages and currents change over time, how it treats each frequency, and more"""
    bl_idname, bl_label = "atlas.simulate", "Simulate"
    kind: EnumProperty(name="Show", items=[
        ("time", "Over time", "What happens after switch-on, or while it runs, like an oscilloscope"), ("frequency", "Over frequency", "How much of a signal gets through at each frequency"),
        ("life", "Until the battery is empty", "How long it lasts, and what stops working on the way down"), ("spectrum", "Spectrum and distortion", "Which frequencies a signal is made of"), ("sweep", "Changing a part", "How the answer moves as one part's value or a supply's volts change"),
        ("temperature", "Changing the temperature", "How the answer moves from cold to hot"), ("spread", "Parts that aren't exact", "Many builds with real tolerances, and the worst build there could be"),
        ("sensitivity", "Which parts matter most", "How far the answer moves when each part changes by 1%"), ("noise", "Noise", "The hiss the parts make themselves"),
        ("transfer", "Gain and resistance", "Gain from a source to a point, and the resistance at both ends"), ("poles", "Poles and zeros", "Whether the circuit rings, settles or is unstable"),
        ("truth", "Truth table", "Every combination of the inputs, and the logic it makes")])
    seconds: StringProperty(name="How long", description="For example 20 ms, 500 us, or 2 s", default="20 ms")
    start: EnumProperty(name="Start", items=[("off", "Switching on", "Everything is off, then the power comes on"), ("settled", "Already running", "It has been on for a long time")])
    source: StringProperty(name="Signal from", description="The battery, supply or generator that carries the signal")
    low: StringProperty(name="From", default="10 Hz")
    high: StringProperty(name="To", default="1 MHz")
    hz: StringProperty(name="Main frequency", description="Empty takes it from the signal generator")
    part: StringProperty(name="Part", description="For example R1, PS1 or Q1.beta")
    from_: StringProperty(name="From", default="100")
    to: StringProperty(name="To", default="10k")
    cold: FloatProperty(name="From °C", default=-20)
    hot: FloatProperty(name="To °C", default=80)
    percent: FloatProperty(name="Resistors off by up to %", default=5, min=.01, max=50, description="Capacitors and coils count as 20% off")
    out: StringProperty(name="Read at", description="A net or a pin, such as OUT or U1.OUT")
    battery: StringProperty(name="Battery", description="Empty takes all of them")
    amps: StringProperty(name="Average current", description="Such as 120 mA, when you measured or simulated it. Empty takes what the circuit draws all the time")
    inputs: StringProperty(name="Inputs", description="Empty takes the switches, or the gate inputs nothing drives. Or name them: SW1; U1.A")
    show: StringProperty(name="Signals", description="Empty shows what changes most. Or name nets, pins, parts, currents or power: OUT; U1.OUT; C1; I(R1); P(R1)")

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def invoke(self, context, event):
        if context.workspace.name == "Chip":
            bpy.ops.atlas.chip_run() if bpy.ops.atlas.chip_run.poll() else S.say("Make a chip first, with New chip.")
            return {"CANCELLED"}
        if S.refused():
            return {"CANCELLED"}
        if context.workspace.name in (SCREEN["mech"], motion.TAB) and bpy.ops.atlas.move.poll():
            bpy.ops.atlas.move("INVOKE_DEFAULT")
            return {"CANCELLED"}
        last, symbols = S.scope if S.scope and S.scope["kind"] in NEEDS else {}, S.data["circuit"]["symbols"]
        self.kind = last["kind"] if last.get("kind") in NEEDS else "time"
        self.show = "; ".join(last.get("show", []))
        if self.kind == "time" and last:
            self.seconds, self.start = fmt(last["seconds"], "s", 6), last["start"]
        elif self.kind == "frequency":
            self.source, self.low, self.high = last["source"], fmt(last["low"], "Hz", 6), fmt(last["high"], "Hz", 6)
        feeds = lambda r, kinds: (d := S.ctx.ckt.devices.get(r)) and any(m[0] in kinds for m in d.model) if S.ctx else False
        if self.source not in symbols:
            self.source = next((r for kinds in (("WAVE",), ("V",)) for r in symbols if feeds(r, kinds)), "")
        if self.part.partition(".")[0] not in symbols:
            self.part = next((t[7:] for t in reversed(S.selected) if t.startswith("symbol:")), "") or next((r for r, s in symbols.items() if s["type"] == "R"), "")
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        la = self.layout
        la.prop(self, "kind")
        for k in NEEDS[self.kind]:
            la.prop(self, k)

    def execute(self, context):
        split = lambda text: [s.strip() for s in text.split(";") if s.strip()]
        kind, show = self.kind, split(self.show)
        band = lambda: {"low": parse_value(self.low), "high": parse_value(self.high)}
        if kind in ("noise", "transfer", "poles") and not self.out.strip():
            S.say("Say where to read it, such as OUT or U1.OUT.", True)
            return {"CANCELLED"}
        try:
            if kind == "time":
                drive = (S.scope or {}).get("drive", {})
                ask = {"seconds": parse_value(self.seconds), "start": self.start, "drive": {k: v for k, v in drive.items() if k.partition(".")[0] in S.data["circuit"]["symbols"]}}
            elif kind == "frequency":
                ask = {"source": self.source.strip(), **band()}
            elif kind == "spectrum":
                ask = {"hz": parse_value(self.hz) if self.hz.strip() else None}
            elif kind == "sweep":
                ask = {"part": self.part.strip(), "low": parse_value(self.from_), "high": parse_value(self.to), "points": 41}
            elif kind == "temperature":
                kind, ask = "sweep", {"part": "temperature", "low": self.cold, "high": self.hot}
            elif kind == "spread":
                ask = {"tolerance": {"R": self.percent / 100}}
            elif kind == "life":
                ask = {"battery": self.battery.strip() or None, "amps": parse_value(self.amps) if self.amps.strip() else None}
            elif kind == "truth":
                ask = {"inputs": split(self.inputs)}
            else:
                ask = {} if kind == "sensitivity" else {"source": self.source.strip(), "out": self.out.strip(), **(band() if kind == "noise" else {})}
        except ValueError as e:
            S.say(str(e), True)
            return {"CANCELLED"}
        if "show" in NEEDS[self.kind]:
            ask["show"] = show
        S.simulate(show_scope, kind, **ask)
        return {"FINISHED"}


SCREEN = {"elec": "Schematic", "board": "Board", "mech": "Model", "chip": "Chip", "code": "Schematic", "sim": motion.TAB}


def _found(key: str):
    """The alert a key is of, or that the finding is in, and the finding itself or the worst of the alert."""
    for a in S.alerts:
        if a.key == key:
            return a, a.worst
        if f := next((f for f in a.findings if f.key == key), None):
            return a, f
    return None, next((f for f in S.report.findings if f.key == key), None)


class ATLAS_OT_show_finding(bpy.types.Operator):
    """Go to where the problem is"""
    bl_idname, bl_label, bl_options = "atlas.show_finding", "Show", {"INTERNAL"}
    key: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        a, f = _found(self.key)
        if f is None:
            return {"CANCELLED"}
        if (now := S.alert) and (now[1].key if now[1] else now[0].key) == self.key:      # pressed again: stop showing it
            S.choose(())
            S._opened = ("", "", ())
            return {"FINISHED"}
        w = {**f.where, "parts": [a.hub]} if a and a.key == self.key and a.hub else f.where
        tags = [f"component:{p}" for p in w.get("parts", ())] + [f"wire:{x}" for x in w.get("wires", ())] + [f"symbol:{s}" for s in w.get("symbols", ())]
        tags += [f"symbol:{p.partition('.')[0]}" for p in w.get("pins", ())] if not tags else []
        tags += [f"joint:{j}" for j in w.get("joints", ())] if not tags else []
        tags += [f"track:{t}" for t in w.get("tracks", ())]
        if unseen := [p for p in w.get("parts", ()) if p in S.hidden]:
            S.show(show=unseen)
        S.choose(t for t in tags if S.exists(t))
        S._opened = (a.key if a else "", f.key if a and a.key != self.key else "", tuple(S.selected))
        if "chips" in w:
            from . import chips
            chips.show(w["chips"][0])
        ws = bpy.data.workspaces.get(SCREEN[f.domain])
        here = view_of(context)
        if ws and not (f.domain == "elec" and here in ("schematic", "wiring")):
            context.window.workspace = ws
        bpy.app.timers.register(lambda: _go(f), first_interval=.1)
        return {"FINISHED"}


def _go(f):
    from .edit2d import view_for
    want = {"elec": "schematic", "board": "board"}.get(f.domain)
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            if want and a.type == "NODE_EDITOR":
                kind = VIEW_OF.get(a.spaces.active.tree_type)
                if kind not in (want, "wiring") or kind == "chat":
                    continue
                d = S.drawing(kind)
                p = f.where.get("point") if kind == "board" else None
                xs, ys = zip(*(f.where.get("points") or [p])) if p else ((), ())
                b = (min(xs) - 6, min(ys) - 6, max(xs) + 6, max(ys) + 6) if p else d.box(set(S.selected) | {f"pad:{i}" for i in f.where.get("items", ())})
                region = next(r for r in a.regions if r.type == "WINDOW")
                if b:
                    m = 6 * d.unit
                    view_for(a).fit(region, (b[0] - m, b[1] - m, b[2] + m, b[3] + m))
                a.tag_redraw()


def show_tab(name):
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            if a.type == "VIEW_3D" or a.type == "NODE_EDITOR" and VIEW_OF.get(a.spaces.active.tree_type) in ("schematic", "wiring", "board"):
                a.spaces.active.show_region_ui = True
                ui = next(r for r in a.regions if r.type == "UI")
                try:
                    ui.active_panel_category = name
                except (TypeError, AttributeError):
                    pass
                a.tag_redraw()


class ATLAS_OT_explode(bpy.types.Operator):
    """Pull the assembly apart the way it really comes apart, or put it back together. Select parts first to pull out only those"""
    bl_idname, bl_label, bl_options = "atlas.explode", "Explode", {"INTERNAL"}
    name: StringProperty(default="explode", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.design is not None and bool(S.data["assembly"]["components"])

    def execute(self, context):
        scene.glide(self.name, motion.tick if self.name == "play_explode" else lambda: None)
        return {"FINISHED"}


class ATLAS_OT_open_checks(bpy.types.Operator):
    """List what the rules found"""
    bl_idname, bl_label, bl_options = "atlas.open_checks", "Checks", {"INTERNAL"}

    def execute(self, context):
        # The side panel isn't there on every tab, and may be closed.
        return bpy.ops.wm.call_panel(name=ATLAS_PT_problems.bl_idname, keep_open=False)


class ATLAS_OT_close_checks(bpy.types.Operator):
    """Close this list. Esc does the same"""
    bl_idname, bl_label, bl_options = "atlas.close_checks", "Close", {"INTERNAL"}

    def execute(self, context):
        return {"FINISHED"}     # pressing any button in the list closes it


class ATLAS_OT_accept(bpy.types.Operator):
    """Accept this and say why, so it stops counting as a problem. For an alert with many places that is all of them"""
    bl_idname, bl_label = "atlas.accept", "Accept"
    key: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    why: StringProperty(name="Why", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        a, f = _found(self.key)
        self.why = next((x.accepted_before for x in (a.findings if a and a.key == self.key else [f] if f else []) if x.accepted_before), "")
        return context.window_manager.invoke_props_dialog(self, width=360)

    def execute(self, context):
        if self.why.strip():
            a, _ = _found(self.key)
            keys = [f.key for f in a.findings] if a and a.key == self.key else [self.key]
            S.do(*({"do": "waive", "finding": k, "reason": self.why} for k in keys), note="accept a finding" if len(keys) == 1 else f"accept {len(keys)} findings")
        return {"FINISHED"}


class ATLAS_OT_meant_to_touch(bpy.types.Operator):
    """Say that these are meant to touch, such as a hook and its catch. They may then meet as things move, and what is hit behind them is still found"""
    bl_idname, bl_label = "atlas.meant_to_touch", "They are meant to touch"
    key: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    why: StringProperty(name="What for", options={"SKIP_SAVE"})

    def said(self) -> list[dict]:
        return contacts.to_say(S.data, self.pairs, self.why)

    def look(self):
        a, _ = _found(self.key)
        self.pairs = [f.where["parts"] for f in a.findings] if a else []

    def invoke(self, context, event):
        self.look()         # now, because the list is made anew when the checks run while this is open
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        la = self.layout
        for c in self.said()[:8]:
            la.label(text=f"Every {c['a']} and every {c['b']}" if c.get("parts") else f"{c['a']} and {c['b']}", icon="DOT")
        la.prop(self, "why")

    def execute(self, context):
        if not hasattr(self, "pairs"):
            self.look()
        if self.why.strip() and (said := self.said()):
            S.do(*said, note="say what is meant to touch")
        return {"FINISHED"}


class ATLAS_OT_open(bpy.types.Operator):
    """Open a design folder"""
    bl_idname, bl_label = "atlas.open", "Open design"
    directory: StringProperty(subtype="DIR_PATH", options={"SKIP_SAVE"})
    path: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        if self.path:
            return self.execute(context)
        self.directory = str(home())
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        root = Path(self.path or self.directory)
        if not (root / "design.atlas.json").exists():
            S.say(f"{root.name} has no design.atlas.json in it.", True)
            return {"CANCELLED"}
        open_design(root)
        return {"FINISHED"}


class ATLAS_OT_import_design(bpy.types.Operator):
    """Bring in a whole KiCad project as a new design: parts, wiring and board. For Altium, Eagle and others, open the project in KiCad and save it there first"""
    bl_idname, bl_label = "atlas.import_design", "Import design"
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.kicad_pro;*.kicad_sch;*.kicad_pcb", options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from .. import importers
        try:
            name = importers.whole(self.filepath)[0]["name"]
        except CommandError as e:
            S.say(f"{e}.", True)
            return {"CANCELLED"}
        root, k = folder_for(name), 2
        while root.exists():
            root, k = folder_for(f"{name} {k}"), k + 1
        root.mkdir(parents=True)
        open_design(root)
        if S.do({"do": "import_design", "file": self.filepath}, note=f"import {name}") is None:
            return {"CANCELLED"}
        framed.clear()
        c, pcb = S.data["circuit"], S.data["pcb"]
        S.say(f"{name} is in: {len(c['symbols'])} parts, {len(pcb.get('placement', {}))} of them on the board. The Checks tab says what to know about it.")
        show_tab("Checks")
        return {"FINISHED"}


class ATLAS_OT_dismiss_notes(bpy.types.Operator):
    """Hide these notes"""
    bl_idname, bl_label, bl_options = "atlas.dismiss_notes", "Hide notes", {"INTERNAL"}

    def execute(self, context):
        S.do({"do": "dismiss_import_notes"}, note="hide the import notes")
        return {"FINISHED"}


def folder_for(name: str) -> Path:
    return home() / (re.sub(r"[^\w\- ]", "", name).strip().replace(" ", "_").lower() or "design")


class ATLAS_OT_new(bpy.types.Operator):
    """Start an empty design in Documents, Atlas"""
    bl_idname, bl_label = "atlas.new", "New design"
    name: StringProperty(name="Name", default="My design")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=300)

    def execute(self, context):
        root = folder_for(self.name)
        if (root / "design.atlas.json").exists():
            S.say(f"{root.name} already exists. Pick another name.", True)
            return {"CANCELLED"}
        root.mkdir(parents=True, exist_ok=True)
        open_design(root)
        S.do({"do": "set_name", "name": self.name.strip()})
        return {"FINISHED"}


framed: set = set()       # panes already set up for the open design


seen: set[int] = set()      # these have their side tab, and only need fitting again
was_empty = False


def settle(area):
    """The first time a pane is seen, fit the design in it and show its own side tab. A design's first part is fitted too."""
    global was_empty
    empty = not S.data["assembly"]["components"] if S.design else True
    if was_empty and not empty and area.type == "VIEW_3D":
        framed.discard(area.as_pointer())
    if area.type == "VIEW_3D":
        was_empty = empty
    key = area.as_pointer()
    region = next((r for r in area.regions if r.type == "WINDOW"), None)
    if key in framed or region is None or region.width < 60:
        return
    again = area.type == "VIEW_3D" and key in seen
    framed.add(key)
    seen.add(key)
    ui = next((r for r in area.regions if r.type == "UI"), None)
    if area.type == "VIEW_3D":
        area.spaces.active.show_region_tool_header = False
        edit3d.usable_button(area)
        edit3d.frame_all(area)
        scene.apply_style()
    if ui and ui.width > 1 and not again:
        try:
            ui.active_panel_category = motion.TAB if bpy.context.window_manager.windows[0].workspace.name == motion.TAB and area.type == "VIEW_3D" else "Design"
        except (TypeError, AttributeError):
            framed.discard(key)     # its tabs haven't been drawn yet
            seen.discard(key)


def open_design(root):
    from . import edit2d
    S.open(root)
    edit2d.VIEWS.clear()
    framed.clear()
    seen.clear()


class ATLAS_OT_export(bpy.types.Operator):
    """Write STEP, STL, Gerber, drill, an etching sheet, a parts list and the code's pins file into the design's export folder"""
    bl_idname, bl_label = "atlas.export", "Export for making"
    draft: BoolProperty(options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def description(cls, context, props):
        return "Write the same files into the folder export-draft, also when the board has open problems. Not for making" if props.draft else cls.__doc__

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def execute(self, context):
        from ..export import everything
        if S.refused():
            return {"CANCELLED"}
        try:
            files = everything(S.design, self.draft)
        except CommandError as e:
            S.say(f"Not exported: {e}.", True)
            return {"CANCELLED"}
        if S.report.errors:
            S.say(f"Exported {'a draft ' * self.draft}with {alerts.counted(S.alerts, 'error')} open. Look at Checks before you make it.", True)
        else:
            S.say(f"Wrote {len(files)} files to {files[0].parent}")
        return {"FINISHED"}


class ATLAS_OT_example(bpy.types.Operator):
    """Open your own copy of an example"""
    bl_idname, bl_label, bl_options = "atlas.example", "Open example", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        open_design(example(self.name))
        return {"FINISHED"}


class ATLAS_MT_examples(bpy.types.Menu):
    bl_label = "Examples"

    def draw(self, context):
        for name, text in (("solar_monitor", "Solar monitor: circuit, Uno shield and case"), ("solar_wiring", "Solar wiring: ready-made boards and jumper wires"),
                           ("nightlight", "Nightlight: designed by the assistant from nothing")):
            self.layout.operator("atlas.example", text=text).name = name


class ATLAS_MT_file(bpy.types.Menu):
    bl_label = "File"

    def draw(self, context):
        la = self.layout
        la.operator("atlas.new", icon="FILE_NEW")
        la.operator_context = "INVOKE_DEFAULT"
        la.operator("atlas.open", text="Open…", icon="FILE_FOLDER")
        la.operator("atlas.import_design", text="Import design…", icon="IMPORT")
        la.operator("atlas.scan", text="Bring in a scanned room…", icon="HOME")
        la.menu("ATLAS_MT_examples", icon="ASSET_MANAGER")
        rec = [r for r in settings().get("recent", []) if Path(r).exists()]
        if rec:
            la.separator()
            for r in rec[:6]:
                la.operator("atlas.open", text=Path(r).name).path = r
        la.separator()
        la.operator("atlas.export", icon="EXPORT")
        la.operator("atlas.export", text="Export a draft", icon="FILE").draft = True
        la.separator()
        la.operator("wm.quit_blender", text="Quit", icon="QUIT")


class ATLAS_MT_edit(bpy.types.Menu):
    bl_label = "Edit"

    def draw(self, context):
        self.layout.operator("atlas.undo", text="Undo", icon="LOOP_BACK").redo = False
        self.layout.operator("atlas.undo", text="Redo", icon="LOOP_FORWARDS").redo = True
        self.layout.operator("atlas.history", icon="RECOVER_LAST")
        self.layout.operator("atlas.script", text="Design as a script", icon="TEXT").part = ""
        self.layout.operator("atlas.clear_notes", icon="TRASH")
        self.layout.separator()
        self.layout.operator("screen.userpref_show", text="Preferences…", icon="PREFERENCES")


class ATLAS_MT_add(bpy.types.Menu):
    bl_label = "Add"

    def draw(self, context):
        la = self.layout
        la.operator_context = "INVOKE_DEFAULT"
        la.operator("atlas.new_part", icon="MESH_CUBE")
        la.operator("atlas.bought_part", icon="PACKAGE")
        la.menu(forms.menu_name("Parts"), text="More about parts")
        la.menu(forms.menu_name("Library"))
        la.separator()
        la.operator("atlas.join", icon="LINKED").screw = False
        la.operator("atlas.join", text="Screw", icon="MOD_SCREW").screw = True
        la.menu(forms.menu_name("Assembly"), text="More about the assembly")


class ATLAS_MT_part(bpy.types.Menu):
    bl_label = "Part"

    def draw(self, context):
        la, on = self.layout, [t for t in S.selected if t.startswith("component:")]
        la.operator_context = "INVOKE_DEFAULT"
        if on:
            la.operator("object.duplicate_move", text="Duplicate", icon="DUPLICATE")
            la.operator("atlas.delete3d", icon="TRASH")
            la.separator()
            la.operator("atlas.hide", icon="HIDE_ON").what = "hide"
            la.operator("atlas.hide", text="Show only these" if len(on) > 1 else "Show only this").what = "only"
        if S.hidden:
            la.operator("atlas.hide", text=f"Show {len(S.hidden)} hidden", icon="HIDE_OFF").what = "all"
        if on:
            la.operator("atlas.group", icon="GROUP")
            la.separator()
            la.operator("atlas.script", text="Edit as a script", icon="TEXT").part = S.data["assembly"]["components"][on[-1][10:]]["part"]
            r = la.column()
            r.enabled = edit3d.Picked.poll.__func__(edit3d.Picked, context)
            r.menu("ATLAS_MT_face", icon="SNAP_FACE")
            forms.more(la)
        la.separator()
        la.menu("ATLAS_MT_add", icon="ADD")
        la.operator("atlas.frame", icon="FULLSCREEN_ENTER")
        la.separator()
        la.menu("VIEW3D_MT_object_context_menu", text="Blender's own menu")


class ATLAS_MT_face(bpy.types.Menu):
    bl_label = "Face"

    def draw(self, context):
        la = self.layout
        la.operator_context = "INVOKE_DEFAULT"
        for s, t in (("rect", "Sketch a rectangle"), ("circle", "Sketch a circle"), ("line", "Sketch an outline")):
            op = la.operator("atlas.sketch", text=t, icon="GREASEPENCIL")
            op.shape, op.part = s, ""
        la.separator()
        la.operator("atlas.push_exact", icon="FULLSCREEN_ENTER")
        la.separator()
        la.operator("atlas.hole", icon="MESH_CIRCLE")
        la.operator("atlas.boss", icon="MESH_CYLINDER")
        la.operator("atlas.edge", icon="MOD_BEVEL")
        la.operator("atlas.shell", icon="MOD_SOLIDIFY")
        la.operator("atlas.connector", icon="EMPTY_ARROWS")
        la.operator("atlas.form", text="Every kind of step…", icon="ADD").name = "add_feature"


def view3d_header(self, context):
    la, o = self.layout, S.opts
    la.template_header()
    if context.workspace.name == motion.TAB:
        la.menu("VIEW3D_MT_view")
        motion.header(la, True)
        la.separator_spacer()
        _explode_buttons(la, "play_explode")
        la.prop(o, "style3d", text="")
        return
    la.menu("ATLAS_MT_add")
    r = la.row()
    r.enabled = edit3d.Picked.poll.__func__(edit3d.Picked, context)
    r.menu("ATLAS_MT_face")
    la.menu("VIEW3D_MT_view")
    r = la.row(align=True)
    r.operator("atlas.join", text="Join", icon="LINKED").screw = False
    r.prop(o, "joint_type", text="")
    la.operator("atlas.join", text="Screw", icon="MOD_SCREW").screw = True
    motion.header(la)
    la.operator("atlas.script", icon="TEXT").part = ""
    la.separator_spacer()
    notes.header(la, context)
    r = la.row(align=True)
    r.operator("atlas.hide", icon="HIDE_ON").what = "hide"
    if S.hidden:
        r.operator("atlas.hide", text=f"Show {len(S.hidden)} hidden", icon="HIDE_OFF").what = "all"
    la.prop(o, "show_connectors", toggle=True, icon="EMPTY_ARROWS", text="")
    _explode_buttons(la, "explode")
    la.prop(o, "style3d", text="")


def _explode_buttons(layout, name):
    r = layout.row(align=True)
    apart = scene.is_apart(name)
    r.operator("atlas.explode", text="Explode selected" if scene.picked() and not apart else "Explode", depress=apart).name = name
    r = r.row(align=True)
    r.ui_units_x = 3
    r.prop(S.opts, name, text="", slider=True)


def _simulate(la, icon):
    if S.progress:
        allow.waiting(la)
        la.operator("atlas.stop", icon="CANCEL")
    else:
        la.operator("atlas.simulate", icon=icon)


def _simulate_icon(context) -> str:
    """Where a movement can be played, the play icon is kept for that."""
    return "PHYSICS" if context.workspace.name in (SCREEN["mech"], motion.TAB) else "PLAY"


def node_header(self, context):
    kind = view_of(context)
    if kind is None:
        return _old_node_header(self, context)
    la, o = self.layout, S.opts
    if kind == "chat":
        return chat.header(la, context)
    if kind == "loom":
        return loom.header(la, context)
    if kind == "sketch":
        return pad.header(la, context)
    la.template_header()
    if kind == "scope":
        if context.workspace.name == motion.TAB and motion.film():
            la.operator("atlas.play", text="Pause" if motion.playing() else "Play", icon="PAUSE" if motion.playing() else "PLAY")
        _simulate(la, _simulate_icon(context))
        la.separator_spacer()
        big = context.screen.show_fullscreen
        la.operator("atlas.enlarge", text="Back" if big else "Enlarge", icon="FULLSCREEN_EXIT" if big else "FULLSCREEN_ENTER")
        return
    la.operator("atlas.view_all", text="", icon="FULLSCREEN_ENTER")
    if kind != "board":
        la.operator("atlas.add_device", text="Device", icon="ADD")
        la.operator("atlas.add_device", text="Boards", icon="PLUGIN").group = packages.GROUP
        kits.going(la)
        if kind == "schematic":
            la.operator("atlas.import_part", text="Import", icon="IMPORT")
        la.operator("atlas.wire", text="Wire", icon="NODE")
        if kind == "schematic":
            la.operator("atlas.add_label", text="Net", icon="TAG").net = "GND"
            la.operator("atlas.arrange", text="Arrange selected" if any(t.startswith("symbol:") for t in S.selected) else "Arrange", icon="SNAP_GRID")
            _simulate(la, "GRAPH")
    else:
        la.operator("atlas.new_board", text="Board", icon="ADD")
        la.operator("atlas.track", text="Track", icon="NODE")
        r = la.row()
        r.ui_units_x = 5
        r.prop(o, "track_width")
        la.operator("atlas.autoroute", icon="AUTO")
    la.menu(forms.menu_name({"schematic": "Circuit", "wiring": "Wires", "board": "Board"}[kind]), text="More")
    la.separator_spacer()
    if kind != "board":
        la.prop(o, "show_flow", toggle=True, icon="PLAY")
        la.prop(o, "show_values", toggle=True)
    else:
        la.prop(o, "layer_view", text="")
    if kind == "schematic":
        la.prop(o, "ansi", toggle=True, text="ANSI")
        la.prop(o, "sheet_style", text="")


# An app that was built before it had the logo doesn't know that icon, and would draw nothing at the top.
LOGO = "COLOSSEUM" if "COLOSSEUM" in bpy.types.UILayout.bl_rna.functions["operator"].parameters["icon"].enum_items else "INFO"


def topbar(self, context):
    la, region = self.layout, context.region
    if region.alignment == "RIGHT":
        if S.design:
            chat.topbar(la)
            history.topbar(la, loom.shown(context.window))
        if S.design and S.report:
            n = any(a.worst.severity == "error" for a in S.alerts)
            r = la.row()
            r.alert = n
            r.operator("atlas.open_checks", text=alerts.counted(S.alerts, "error") if n else "Checking…" if S.stale else "All rules pass",
                       icon="CANCEL" if n else "SORTTIME" if S.stale else "CHECKMARK", emboss=n)
        return
    la.operator("wm.splash_about", text="", icon=LOGO, emboss=False)
    la.menu("ATLAS_MT_file")
    la.menu("ATLAS_MT_edit")
    if S.design:
        la.menu("ATLAS_MT_tools")
    if context.screen.show_fullscreen:
        la.operator("screen.back_to_previous", text="Back", icon="SCREEN_BACK")
        return
    la.separator()
    la.template_ID_tabs(context.window, "workspace", new="workspace.add", menu="TOPBAR_MT_workspace_menu")
    la.separator()
    if S.design:
        la.operator("atlas.simulate", icon=_simulate_icon(context))
        la.label(text=S.data["name"])


_old_node_header = None
_hidden: list = []
_saved: list = []
CLASSES = [AtlasField, AtlasSettings, ATLAS_OT_select_tag, ATLAS_OT_feature, ATLAS_OT_delete_feature, ATLAS_OT_add_dim, ATLAS_OT_to_board, ATLAS_OT_new_board, ATLAS_OT_simulate, ATLAS_OT_show_finding, ATLAS_OT_open_alert, ATLAS_OT_undo_since, ATLAS_OT_explode, ATLAS_OT_open_checks, ATLAS_OT_close_checks,
           ATLAS_OT_accept, ATLAS_OT_meant_to_touch, ATLAS_OT_open, ATLAS_OT_import_design, ATLAS_OT_dismiss_notes, ATLAS_OT_new, ATLAS_OT_export, ATLAS_OT_example, ATLAS_MT_examples, ATLAS_MT_file, ATLAS_MT_edit, ATLAS_MT_add, ATLAS_MT_part, ATLAS_MT_face]
PANELS = [*_pair(SelectionPanel, "selected"), *_pair(DimsPanel, "dims"), _pair(PartsPanel, "assembly")[0], *_pair(ChecksPanel, "checks"), *_pair(ReleasePanel, "releases"), *_pair(ChangesPanel, "changes"), *_pair(HistoryPanel, "history"), ATLAS_PT_problems]


def _swap(cls, fn):
    _saved.append((cls, cls.draw))
    cls.draw = fn


def _hide_defaults():
    """Blender's own sidebar tabs are for animation and sculpting."""
    for c in list(bpy.types.Panel.__subclasses__()):
        if getattr(c, "bl_space_type", "") in ("VIEW_3D", "NODE_EDITOR", "TEXT_EDITOR") and getattr(c, "bl_region_type", "") == "UI" and getattr(c, "is_registered", False) \
                and not c.__name__.startswith("ATLAS"):
            try:
                bpy.utils.unregister_class(c)
                _hidden.append(c)
            except RuntimeError:
                pass


def register():
    global _old_node_header
    _hide_defaults()
    for c in [*CLASSES, *PANELS]:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.atlas = bpy.props.PointerProperty(type=AtlasSettings)
    _old_node_header = bpy.types.NODE_HT_header.draw
    _swap(bpy.types.NODE_HT_header, node_header)
    _swap(bpy.types.VIEW3D_HT_header, view3d_header)
    _swap(bpy.types.TOPBAR_HT_upper_bar, topbar)
    S.listeners.append(refill)


def unregister():
    for cls, fn in _saved:
        cls.draw = fn
    _saved.clear()
    del bpy.types.WindowManager.atlas
    for c in reversed([*CLASSES, *PANELS]):
        bpy.utils.unregister_class(c)
    while _hidden:
        try:
            bpy.utils.register_class(_hidden.pop())
        except (RuntimeError, ValueError):
            pass
