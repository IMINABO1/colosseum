"""The parts window: kinds of part on the left, the parts in the middle, and the chosen one's symbol, tags and facts on the right."""
from __future__ import annotations

import copy
import textwrap
import traceback

import bpy
import bpy.utils.previews
from bpy.props import BoolProperty, CollectionProperty, IntProperty, PointerProperty, StringProperty

from .. import browse
from ..doc import EMPTY, CommandError
from ..draw import schematic
from ..draw.display import picture
from ..elec import packages, programs, support
from ..elec import kits as needs
from ..elec.circuit import Circuit, _kind_of, props_of
from ..importers import shelf
from . import kits
from .state import S, view_of

SIDE = 512          # pixels of a symbol's picture
FEW, MOST = 4, 300  # parts shown of each kind when several are listed, and of one kind

pictures = None
_facts: dict[str, dict] = {}
_filling = False


class AtlasPartKind(bpy.types.PropertyGroup):
    group: StringProperty()
    family: StringProperty()
    count: IntProperty()
    tip: StringProperty()


class AtlasPartRow(bpy.types.PropertyGroup):
    id: StringProperty()     # empty for a heading, which has only a kind
    title: StringProperty()
    about: StringProperty()
    tags: StringProperty()
    source: StringProperty()
    group: StringProperty()
    family: StringProperty()
    count: IntProperty()
    simulates: BoolProperty()
    tip: StringProperty()


def _searched(self, context):
    if not _filling:
        fill(self)


def _kind_picked(self, context):
    if _filling:
        return
    k = self.kinds[self.kind]
    self.group, self.family = k.group, k.family
    fill(self)


def _row_picked(self, context):
    if _filling:
        return
    row = self.rows[self.row]
    if row.id:
        look_up(row.id)
    else:
        self.group, self.family = row.group, row.family
        fill(self)


class AtlasParts(bpy.types.PropertyGroup):
    query: StringProperty(name="Search", description="A name, a kind of part or what it does. Every word has to match", options={"TEXTEDIT_UPDATE"}, update=_searched)
    only: BoolProperty(name="Only parts that simulate", description="Leave out parts Colosseum has no limits or behaviour for", update=_searched)
    group: StringProperty()
    family: StringProperty()
    kinds: CollectionProperty(type=AtlasPartKind)
    kind: IntProperty(update=_kind_picked)
    rows: CollectionProperty(type=AtlasPartRow)
    row: IntProperty(update=_row_picked)
    symbols_too: BoolProperty()
    found: IntProperty()


def fill(p):
    """List what matches the search, under a heading for each kind of part unless one kind is chosen."""
    global _filling
    _filling = True
    try:
        hits = [it for it in browse.search(p.query, S.data if S.design else None, nets=p.symbols_too, more=p.symbols_too) if it.simulates or not p.only]
        tally = browse.count(hits)
        if p.query.strip():
            best = {}
            for n, it in enumerate(hits):
                best.setdefault(it.group, n)
            tally = dict(sorted(tally.items(), key=lambda g: best[g[0]]))
        if p.family not in tally.get(p.group, {}):
            p.family = ""
        if p.group not in tally:
            p.group = ""
        p.kinds.clear()
        _add(p.kinds, count=len(hits))
        p.kind = 0
        for group, families in tally.items():
            _add(p.kinds, group=group, count=sum(families.values()))
            if group == p.group:
                p.kind = len(p.kinds) - 1
                for family, n in families.items():
                    _add(p.kinds, group=group, family=family, count=n)
                    if family == p.family:
                        p.kind = len(p.kinds) - 1
        shown = [it for it in hits if p.group in ("", it.group) and p.family in ("", it.family)]
        p.found = len(shown)
        p.rows.clear()
        if p.family:
            for it in shown[:MOST]:
                _part(p.rows, it)
        else:
            by = {}
            for it in shown:
                by.setdefault((it.group, it.family), []).append(it)
            for (group, family), parts in by.items():
                _add(p.rows, group=group, family=family, count=len(parts))
                for it in parts[:FEW]:
                    _part(p.rows, it)
        p.row = next((i for i, r in enumerate(p.rows) if r.id), 0)
    finally:
        _filling = False
    if p.rows:
        look_up(p.rows[p.row].id)


def _add(rows, **what):
    row = rows.add()
    for k, v in what.items():
        setattr(row, k, v)
    if not what.get("id"):
        row.tip = f"{row.family or row.group or 'All parts'}: {row.count:,}"


def _part(rows, it: browse.Item):
    _add(rows, id=it.id, tip="\n".join(filter(None, dict.fromkeys((it.name, it.about)))), title=it.name, about=it.brief, tags="\n".join(it.tags[:2]), source=it.source, group=it.group, family=it.family, simulates=it.simulates)


def look_up(id_: str) -> dict:
    """What the right side shows for a part, with its picture made ready."""
    if id_ in _facts:
        return _facts[id_]
    if id_.startswith("more:"):
        return {"source": "", "pins": 0, "footprint": "", "board": None, "icon": 0}
    try:
        data = copy.deepcopy(EMPTY)
        c, facts = data["circuit"], {"source": "", "pins": 0, "footprint": "", "board": None}
        if id_.startswith("net:"):
            net = id_[4:]
            c["labels"]["L1"] = {"net": net, "at": [0, 0], "kind": _kind_of(net)}
        else:
            type_ = id_
            if id_.startswith("board:"):
                kind = packages.find(id_)
                if kit := packages.wanted(kind):
                    return _facts.setdefault(id_, facts | {"icon": 0, "kit": kit})
                made, type_, _ = packages.part(kind, c)
                if made:
                    c["devices"][type_] = made
            elif ":" in id_:
                made, type_, _ = shelf.take(data, id_)
                c["devices"][type_] = made[0]
            elif id_ in S.data["circuit"]["devices"]:
                c["devices"][type_] = S.data["circuit"]["devices"][id_]
            c["symbols"]["U1"] = {"type": type_, "at": [0, 0]}
        ckt = Circuit(data)
        if dev := ckt.devices.get("U1"):
            c["symbols"] = {f"{dev.ref}1": {**c["symbols"]["U1"], "props": props_of(dev, {})}}
            ckt = Circuit(data)
            facts = {"board": programs.board_of(dev), "source": dev.source if str(dev.source).startswith("http") else "", "pins": len(dev.pins),
                     "footprint": dev.footprint if isinstance(dev.footprint, str) else getattr(dev.footprint, "name", "")}
        d = schematic.draw(ckt, style=S.opts.sheet_style, ansi=S.opts.ansi, flow=False, frame=False)
        facts["icon"] = _picture(id_, d)
    except (CommandError, KeyError, ValueError):
        traceback.print_exc()
        facts = {"source": "", "pins": 0, "footprint": "", "board": None, "icon": 0}
    _facts[id_] = facts
    return facts


def _picture(id_, d) -> int:
    import numpy as np
    pts = [q for o in d.ops for q in o.pts]
    for o in d.ops:
        if o.kind == "text" and not o.rot:
            (x, y), w = o.pts[0], len(o.text) * o.size * .8
            left = x - {"l": 0, "c": w / 2, "r": w}[o.ax]
            pts += [(left, y - o.size), (left + w, y + o.size)]
    x0, x1, y0, y1 = min(q[0] for q in pts), max(q[0] for q in pts), min(q[1] for q in pts), max(q[1] for q in pts)
    half = max(x1 - x0, y1 - y0, 6) / 2 + .6
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    im = picture(d, SIDE, (cx - half, cy - half, cx + half, cy + half), 0).convert("RGBA")
    p = pictures.new(id_)
    p.image_size = im.size
    p.image_pixels = np.asarray(im)[::-1].copy().view(np.int32).ravel().tolist()
    return p.icon_id


class ATLAS_UL_part_kinds(bpy.types.UIList):
    def draw_item(self, context, layout, data, k, icon, active, prop, index):
        r = layout.row()
        if k.family:
            r.separator(factor=2.5)
        text = k.family or k.group or "All parts"
        r.label(text=text, icon="NONE" if k.family or not k.group else "DOWNARROW_HLT" if k.group == data.group else "RIGHTARROW")
        n = r.row()
        n.alignment, n.active = "RIGHT", False
        n.label(text=f"{k.count:,}")

    def draw_filter(self, context, layout):
        pass


class ATLAS_UL_part_rows(bpy.types.UIList):
    def draw_item(self, context, layout, data, it, icon, active, prop, index):
        if not it.id:
            r = layout.row()
            r.label(text=it.family, icon="RIGHTARROW")
            n = r.row()
            n.alignment, n.active = "RIGHT", False
            n.label(text=f"See all {it.count:,}" if it.count > FEW else "")
            return
        long = it.group == browse.DEV       # the names of boards are, and often differ only at their end
        s = layout.split(factor=.52 if long else .3)
        s.label(text=it.title, icon="GRAPH" if it.simulates else "BLANK1")
        s = s.split(factor=.7 if long else .46)
        about = s.row()
        about.active = False
        about.label(text=it.about)
        end = s.row()
        tags = end.row(align=True)
        tags.alignment = "RIGHT"
        for t in filter(None, it.tags.split("\n")):
            tags.operator("atlas.part_tag", text=t).word = t
        source = end.row()
        source.ui_units_x = 4
        source.label(text=browse.SHOWN.get(it.source, it.source))

    def draw_filter(self, context, layout):
        pass


class ATLAS_OT_part_tag(bpy.types.Operator):
    """Find more parts like this. Click it again to take it back"""
    bl_idname, bl_label, bl_options = "atlas.part_tag", "Tag", {"INTERNAL"}
    word: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        p = context.window_manager.atlas_parts
        words = p.query.split()
        same = [w for w in words if w.lower() == self.word.lower()]
        p.query = " ".join([w for w in words if w not in same] if same else [*words, self.word])
        return {"FINISHED"}


class ATLAS_OT_add_device(bpy.types.Operator):
    """Find a part by its kind, name or what it does, and place it"""
    bl_idname, bl_label = "atlas.add_device", "Parts"
    group: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def poll(cls, context):
        return view_of(context) in ("schematic", "wiring", "board") and S.design is not None

    def invoke(self, context, event):
        p = context.window_manager.atlas_parts
        # The design's own parts, and how the sheet draws, may have changed since.
        _facts.clear()
        pictures.clear()
        global _filling
        _filling = True
        p.query, p.only, p.group, p.family, p.symbols_too = "", False, self.group, "", view_of(context) == "schematic"
        _filling = False
        fill(p)
        scale = context.preferences.system.ui_scale
        self.tall = max(8, min(20, int(context.window.height / (20 * scale)) - 9))
        return context.window_manager.invoke_props_dialog(self, width=int(max(560, min(1080, context.window.width / scale - 50))), title="Parts", confirm_text="Place")

    def draw(self, context):
        p, la = context.window_manager.atlas_parts, self.layout
        top = la.split(factor=.72)
        top.activate_init = True
        top.prop(p, "query", text="", icon="VIEWZOOM", placeholder="Try Arduino, Adafruit, ESP32 or Pico" if p.group == browse.DEV else "Try voltage, battery, op-amp, NE555 or sot-23")
        top.prop(p, "only")
        cols = la.split(factor=.24)
        cols.template_list("ATLAS_UL_part_kinds", "", p, "kinds", p, "kind", item_dyntip_propname="tip", rows=self.tall, maxrows=self.tall)
        cols = cols.split(factor=.74)
        mid = cols.column()
        mid.template_list("ATLAS_UL_part_rows", "", p, "rows", p, "row", item_dyntip_propname="tip", rows=self.tall - 1, maxrows=self.tall - 1)
        foot = mid.row()
        foot.active = False
        foot.label(text="Nothing matches. Try fewer words." if not p.found else f"The first {MOST} of {p.found:,}. Type more to narrow it down." if p.family and p.found > MOST else f"{p.found:,} part{'s' * (p.found != 1)}")
        if p.rows and p.rows[p.row].id:
            self._chosen(cols.column(), p.rows[p.row], context)
        else:
            cols.label(text="")

    def _chosen(self, col, row, context):
        from . import panels
        facts, small = look_up(row.id), self.tall < 12
        it = next((i for i in browse.items(S.data) if i.id == row.id), None)
        if facts["icon"]:
            col.template_icon(facts["icon"], scale=max(3, min(9, self.tall - (11 if facts["board"] else 7))))
        col.label(text=row.title)
        words = col.column(align=True)
        words.scale_y = .8
        width = context.region.width / context.preferences.system.ui_scale * .19 / 6.2 if context.region else 34
        for line in textwrap.wrap(it.about if it else row.about, max(int(width), 20))[:2 if small else 4]:
            words.label(text=line)
        tags = it.tags[:3 if small else 7] if it else []
        for i in range(0, len(tags), 3):
            r = col.row(align=False)
            for t in tags[i:i + 3]:
                r.operator("atlas.part_tag", text=t, depress=t.lower() in context.window_manager.atlas_parts.query.lower().split()).word = t
        about = col.column(align=True)
        about.scale_y = .85
        if row.id.startswith("net:"):
            about.label(text="Joins every wire with this name", icon="CHECKMARK")
            return
        wide = context.region.width * .2 + 50 * context.preferences.system.ui_scale if context.region else None
        if row.id.startswith("more:"):
            for line in packages.PROBLEMS if row.id == "more:file" else ():
                panels.paragraphs(about, context, f"{line}.", "ERROR", wide=wide)
            return
        if kit := facts.get("kit"):
            panels.paragraphs(about, context, f"Place asks first, then downloads {needs.size(kit.down)} from {kit.maker}. It takes about {needs.size(kit.disk)} on this disk.", "IMPORT", wide=wide)
            panels.paragraphs(about, context, "Then you can write programs for it and put them on a real one.", "CHECKMARK", wide=wide)
            return
        about.label(text=f"{facts['pins']} pins")
        if facts["board"]:
            kits.abilities(about, context, facts["board"], wide)
        elif it and it.drawn:
            panels.paragraphs(about, context, f"{support.DRAWN}.", "ERROR", wide=wide)
        else:
            about.label(text="Simulates" if row.simulates else "Can't simulate yet", icon="GRAPH" if row.simulates else "ERROR")
        about.label(text="Can go on a board" if facts["footprint"] else "No footprint yet", icon="CHECKMARK" if facts["footprint"] else "ERROR")
        if facts["source"]:
            col.operator("wm.url_open", text="Datasheet", icon="URL").url = facts["source"]

    def execute(self, context):
        p = context.window_manager.atlas_parts
        name = p.rows[p.row].id if p.rows else ""
        if not name:
            return {"CANCELLED"}
        if name.startswith("net:"):
            return bpy.ops.atlas.place("INVOKE_DEFAULT", kind="label", name=name[4:])
        if name.startswith("more:"):
            getattr(bpy.ops.atlas, {"more:lists": "board_lists", "more:own": "board_own", "more:link": "board_link", "more:file": "board_file"}[name])("INVOKE_DEFAULT")
            return {"FINISHED"}
        if name.startswith("board:"):
            try:
                kind = packages.find(name)
                if kit := packages.wanted(kind):
                    bpy.ops.atlas.kit_install("INVOKE_DEFAULT", kit=kit.id, board=kind.name)
                    return {"FINISHED"}
                made, name, notes = packages.part(kind, S.data["circuit"])
            except CommandError as e:
                S.say(f"{str(e)[:1].upper()}{str(e)[1:]}.", True)
                return {"CANCELLED"}
            if made:
                if not S.do(made, note=f"add {kind.name}"):
                    return {"CANCELLED"}
                S.say(" ".join(notes))
        elif ":" in name:
            drawn = next((it.drawn for it in browse.items(S.data) if it.id == name), False)
            try:
                made, name, notes = shelf.take(S.data, name)
            except CommandError as e:
                S.say(f"{e}.", True)
                return {"CANCELLED"}
            if made:
                if not S.do(*made, note=f"add {name} from KiCad's library"):
                    return {"CANCELLED"}
                spec = made[0]
                does = (f"{name} comes from KiCad's library, which holds no limits, so Colosseum can't check or simulate it until the assistant adds them from its datasheet." if not spec.get("model") else
                        f"{name} simulates. Some of its values are typical ones; the Checks tab says which." if spec.get("assumed") else f"{name} simulates.")
                S.say(" ".join([does, *([f"{support.DRAWN}. {support.known()}."] if drawn else []),
                                *(["It has no footprint yet, so it can't go on a board."] if not spec["footprint"] else [])]))
        bpy.ops.atlas.place("INVOKE_DEFAULT", kind="device", name=name)
        return {"FINISHED"}


CLASSES = (AtlasPartKind, AtlasPartRow, AtlasParts, ATLAS_UL_part_kinds, ATLAS_UL_part_rows, ATLAS_OT_part_tag, ATLAS_OT_add_device)


def register():
    global pictures
    pictures = bpy.utils.previews.new()
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.atlas_parts = PointerProperty(type=AtlasParts)


def unregister():
    global pictures
    del bpy.types.WindowManager.atlas_parts
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    bpy.utils.previews.remove(pictures)
    pictures = None
