"""Every command and tool as a form to fill in. byhand.py says what there is; this draws it, fills in what is selected, and runs it."""
from __future__ import annotations

import json
import re
import threading
import time
import traceback
from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, IntProperty, StringProperty

from .. import byhand, drafts, jobs, measured, reality, reuse
from ..agent.providers import python_exe
from ..byhand import FORMS, MENUS, Choice, Data, Either, Face, Fixed, Group, List, Many, Num, Place, Plan, Switch, Table, Value, Vec, Words, Wrong
from ..doc import CommandError
from ..elec.footprints import FIXED
from ..elec.library import DEVICES, props_of
from ..mech import moves
from ..rules import RULES
from . import scene, typed
from .state import S, redraw, view_of

TAB, KEY = "Form", "atlas_form"
NONE = "none_"
ENOUGH = 40         # lines of an answer in the panel; the rest opens as text
pictures = None


class Now:
    """What is on screen. What was typed in a form is kept until Atlas closes or another design opens."""
    name = ""
    root = None
    typed: dict = {}
    auto: dict = {}         # what a form was filled in with from the selection, so that a new selection can replace it
    answers: dict = {}      # form: {"text", "wrong", "pictures", "job", "since"}
    folds: dict = {}        # (form, path): whether it is unfolded; what has something in it is, unless it was folded
    explain = True
    front = 0               # times still to try to bring the tab forward
    area = 0


_items: dict = {}       # Blender keeps no reference to the items of a list itself
_cells: dict[tuple, int] = {}   # which cell shows each path of each form; drawing can't make cells, only hand them out
_paths: list[tuple] = []
SPARE = 500


def _form():
    return FORMS.get(Now.name)


def _at(path):
    """The input at a path of the form on screen, what holds what is typed there, and its key in that."""
    f = _form()
    kind, holder, key = f.fields[path[0]].kind, Now.typed[f.name], path[0]
    for step in path[1:]:
        value = holder[key]
        if isinstance(kind, Group):
            kind = kind.fields[step].kind
        elif isinstance(kind, Many):
            kind = kind.item
        elif isinstance(kind, Either):
            kind = kind if step == "which" else kind.options[value["which"]]
        elif isinstance(kind, Table):
            kind = kind.key, kind.value
        elif isinstance(kind, tuple):
            kind = kind[step]
        holder, key = value, step
        holder[key]
    return kind, holder, key


def _safe(fallback):
    """A cell can outlive its row for a moment. Blender counts the arguments, so there is one of these for each number."""
    def wrap(fn):
        def run(*a):
            try:
                return fn(*a)
            except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                return fallback
        return {1: lambda self: run(self), 2: lambda self, a: run(self, a), 3: lambda self, a, b: run(self, a, b)}[fn.__code__.co_argcount]
    return wrap


def _path(cell):
    form, path = _paths[cell.number]
    if form != Now.name:
        raise KeyError(form)
    return path


def _make_cells():
    cells = bpy.context.window_manager.atlas_cells
    if len(cells) < len(_paths) + SPARE // 2:
        for number in range(len(cells), len(_paths) + SPARE):
            cells.add().number = number


@_safe("")
def _get(self):
    _, holder, key = _at(_path(self))
    return holder[key] if isinstance(holder[key], str) else ""


@_safe(None)
def _set(self, value):
    _, holder, key = _at(_path(self))
    holder[key] = value
    _wrong_no_more()


@_safe(False)
def _get_on(self):
    _, holder, key = _at(_path(self))
    return bool(holder[key])


def _wrong_no_more():
    if (a := Now.answers.get(Now.name)) and a.get("wrong"):
        Now.answers.pop(Now.name)


@_safe([(NONE, "", "")])
def _options(self, context):
    kind, _, _ = _at(_path(self))
    empty = (NONE, "Not set", "")
    if isinstance(kind, Either):
        items = [empty, *((k, k, "") for k in kind.options)]
    else:
        items = [empty, *((str(k), v, "") for k, v in kind.options.items())]
    return _items.setdefault(tuple(items), items)


@_safe(0)
def _get_pick(self):
    _, holder, key = _at(_path(self))
    return next((i for i, x in enumerate(_options(self, None)) if x[0] == holder[key]), 0)


@_safe(None)
def _set_pick(self, i):
    path = _path(self)
    kind, holder, key = _at(path)
    picked = _options(self, None)[i][0]
    picked = "" if picked == NONE else picked
    if isinstance(kind, Either):
        if holder["which"] != picked:
            holder.update(kind.chosen(picked))
    else:
        holder[key] = picked
    _wrong_no_more()


@_safe([])
def _suggest(self, context, text):
    kind, _, _ = _at(_path(self))
    of = getattr(kind, "of", "") or getattr(getattr(kind, "item", None), "of", "")
    names = byhand.suggest(of, S.data, Now.typed[Now.name], More())
    return [n for n in dict.fromkeys(names) if text.lower() in n.lower()][:300]


class More(dict):
    """The names only the window knows, looked up when a list is opened."""
    MAKE = {
        "connectors": lambda: [f"{k}.{n}" for k, c in scene.model().components.items() for n in c.built.connectors], "connector": lambda: More.MAKE["connectors"](), "materials": lambda: list(_materials()), "nets": lambda: list(S.ctx.ckt.nets), "net": lambda: list(S.ctx.ckt.nets),
        "pin": lambda: [p for p in S.ctx.ckt.net_of if "." in p], "device": lambda: [*S.data["circuit"]["devices"], *DEVICES], "footprint": lambda: [*FIXED, "PinHeader_1x04", "TerminalBlock_5.08_2", "DIP-14_7.62"], "rule": lambda: list(RULES),
        "finding": lambda: [f.key for f in S.report.findings], "design": lambda: list(reuse.entries()), "draft": lambda: list(drafts.every(S.design.root)), "measurement": lambda: [m["name"] for m in measured.every(S.design.root)], "movement": lambda: list(moves.load(S.design.root)), "result": lambda: list(reality.given(S.design.root)),
        "chips": lambda: [k for k, v in S.data["circuit"]["devices"].items() if v.get("verilog")], "fragment": lambda: _fragments()}

    def __init__(self):
        super().__init__(props=_props, rule_limits=lambda r: list(RULES[r].limits) if r in RULES else [])

    def get(self, of, default=()):
        return self.MAKE[of]() if of in self.MAKE else super().get(of, default)


def _materials():
    from ..mech.model import MATERIALS
    return MATERIALS


def _fragments():
    from .motion import film
    return list(film()["pieces"]) if film() else []


def _props(ref):
    dev = S.ctx.ckt.devices.get(ref)
    return list(props_of(dev, S.data["circuit"]["symbols"][ref])) if dev else []


class AtlasCell(bpy.types.PropertyGroup):
    number: IntProperty()
    text: StringProperty(get=_get, set=_set)
    named: StringProperty(get=_get, set=_set, search=_suggest, search_options={"SUGGESTION"})
    file: StringProperty(get=_get, set=_set, subtype="FILE_PATH")
    on: BoolProperty(get=_get_on, set=_set)
    pick: EnumProperty(items=_options, get=_get_pick, set=_set_pick)


# ---- filling in what is selected

def _clicked(kind) -> list[str]:
    """What is selected, as it would be typed in this input."""
    of, d = {"room_part": "thing"}.get(getattr(kind, "of", ""), getattr(kind, "of", "")), S.data
    tags = [t.partition(":")[::2] for t in S.selected]
    comps = [k for t, k in tags if t == "component" and k in d["assembly"]["components"]]
    joints = d["assembly"]["joints"]
    if of in ("place", "face", "drawn") and S.pick:
        select = S.pick["select"]
        if isinstance(kind, Face):
            return [kind.show(select)]
        return [f"{S.pick['component']}.{select}" if isinstance(select, str) else Place().show({"component": S.pick["component"], "face": select})]
    if of in ("component", "anything") and comps:
        return comps
    if of in ("part", "tolerance") and comps:
        return [d["assembly"]["components"][comps[-1]]["part"]]
    if of == "joint":
        return [k for t, k in tags if t == "joint"] or [k for c in comps for k, j in joints.items() if any(str(j.get(e, j.get("screw", ""))).partition(".")[0] == c for e in "ab")]
    if of in ("symbol", "anything"):
        return [k for t, k in tags if t in ("symbol", "part") and k in d["circuit"]["symbols"]]
    if of == "own_device":
        return [d["circuit"]["symbols"][k]["type"] for t, k in tags if t in ("symbol", "part") and d["circuit"]["symbols"].get(k, {}).get("type") in d["circuit"]["devices"]]
    return [k for t, k in tags if t == of]


def _fill_in():
    """Put what is selected in what the form is about, unless something else was typed there."""
    f = _form()
    now, was, used = Now.typed[f.name], Now.auto.setdefault(f.name, {}), set()
    fresh, about = byhand.blank(f), {next(iter(f.fields), ""), "on", "refs", *byhand.needed(f)}
    for k, x in f.fields.items():
        of = getattr(x.kind, "of", "")
        if k not in about and not (of == _active() and of in f.on):
            continue
        if of not in ("component", "part", "joint", "symbol", "wire", "label", "track", "place", "face", "drawn", "own_device", "thing", "room_part") or of in used or now[k] not in (fresh[k], was.get(k)):
            continue
        used.add(of)
        many = isinstance(x.kind, Many)
        if got := _clicked(x.kind.item if many else x.kind):
            now[k] = was[k] = got if many else got[0]
    if "part" in f.fields and not isinstance(f.fields["part"].kind, Many) and now.get("part") and "name" not in f.fields and S.opts.feature and "id" in f.fields and f.fields["id"].kind.of == "feature" and now["id"] in ("", was.get("id")):
        now["id"] = was["id"] = S.opts.feature


def _room(context):
    """The pane to put the form in: this one, or the largest with a side panel."""
    fits = [a for a in context.window.screen.areas if a.type == "VIEW_3D" or a.type == "NODE_EDITOR" and _kind(a) in ("schematic", "wiring", "board")]
    return context.area if context.area in fits else max(fits, key=lambda a: a.width * a.height, default=None)


def _kind(area):
    from .state import VIEW_OF
    return VIEW_OF.get(getattr(area.spaces.active, "tree_type", ""))


def bring(context, name: str):
    Now.name = name
    f = FORMS[name]
    Now.typed.setdefault(name, byhand.blank(f))
    _fill_in()
    Now.explain = len(f.fields) <= 8
    _make_cells()
    if area := _room(context):
        area.spaces.active.show_region_ui = True
        Now.area, Now.front = area.as_pointer(), 20
    else:
        bpy.ops.wm.call_panel("INVOKE_DEFAULT", name=ATLAS_PT_form_popup.bl_idname, keep_open=True)
    redraw()


# ---- drawing

LINES = (Words, Num, Value, Data, Place, Face, Plan, List)


def _cell(path):
    p = Now.name, json.dumps(path)
    if p not in _cells:
        _cells[p] = len(_paths)
        _paths.append((Now.name, path))
    cells = bpy.context.window_manager.atlas_cells
    return cells[_cells[p]] if _cells[p] < len(cells) else None


def _line(la, kind, path, hint=""):
    if isinstance(kind, Vec):
        for i, n in enumerate(kind.names):
            if c := _cell([*path, i]):
                la.prop(c, "text", text="", placeholder=n)
        return
    if isinstance(kind, Fixed) or (c := _cell(path)) is None:
        return
    if isinstance(kind, Switch):
        la.prop(c, "on", text="")
    elif isinstance(kind, Choice):
        la.prop(c, "pick", text="")
    elif getattr(kind, "file", ""):
        la.prop(c, "file", text="")
    else:
        of = getattr(kind, "of", "") or getattr(getattr(kind, "item", None), "of", "")
        la.prop(c, "named" if of else "text", text="", placeholder=hint[:60])
        if unit := getattr(kind, "unit", ""):
            la.label(text=unit)
        if of and _clicked(kind):
            la.operator("atlas.form_take", text="", icon="EYEDROPPER").path = json.dumps(path)


def _short(kind):
    return isinstance(kind, (*LINES, Vec, Switch, Choice, Fixed)) and not getattr(kind, "long", False)


def _label(field, need):
    unit = getattr(field.kind, "unit", "")
    return field.label + (f" ({unit})" if unit and isinstance(field.kind, Vec) else "") + (" *" if need or field.need else "")


def _hint(la, context, text, always=False):
    from .panels import paragraphs
    if text and (Now.explain or always):
        r = la.column()
        r.active = False
        paragraphs(r, context, text, drop=2)


def _input(la, context, field, path, need=False):
    kind, label = field.kind, _label(field, need)
    if _short(kind):
        if isinstance(kind, Fixed):
            return
        if isinstance(kind, Switch):
            if c := _cell(path):
                la.prop(c, "on", text=field.label)
        else:
            wide = isinstance(kind, Vec)
            sp = la.column(align=True) if wide else la.split(factor=.4)
            sp.label(text=label)
            _line(sp.row(align=True), kind, path, field.hint)
        return _hint(la, context, field.hint)
    _, holder, key = _at(path)
    value = holder[key]
    if isinstance(kind, Words):
        r = la.row(align=True)
        n = len(value.splitlines())
        r.label(text=f"{label}: {n} line{'s' * (n != 1)}" if value else label)
        for op, icon in (("atlas.form_write", "GREASEPENCIL"), ("atlas.form_paste", "PASTEDOWN"), ("atlas.form_file", "FILE_FOLDER")):
            r.operator(op, text="", icon=icon).path = json.dumps(path)
        return _hint(la, context, field.hint)
    if isinstance(kind, Either):
        sp = la.split(factor=.4)
        sp.label(text=label)
        if c := _cell([*path, "which"]):
            sp.prop(c, "pick", text="")
        _hint(la, context, field.hint)
        return _chosen(la, context, kind, path)
    if isinstance(kind, Group):
        spot = (Now.name, json.dumps(path))
        shown = field.need or need or Now.folds.get(spot, value != kind.blank())
        r = la.row()
        r.alignment = "LEFT"
        if field.need or need:
            r.label(text=label)
        else:
            r.operator("atlas.form_fold", text=label, icon="DOWNARROW_HLT" if shown else "RIGHTARROW", emboss=False).path = spot[1]
        _hint(la, context, field.hint)
        if shown:
            _group(la.box(), context, kind, path)
        return
    r = la.row(align=True)
    r.label(text=label)
    r.operator("atlas.form_add", text="", icon="ADD").path = json.dumps(path)
    _hint(la, context, field.hint)
    for i in range(len(value)):
        at = [*path, i]
        away = lambda row: _away(row, path, i)
        if isinstance(kind, Table):
            _pair(la, context, kind, at, away)
        elif _short(kind.item):
            r = la.row(align=True)
            _line(r, kind.item, at)
            away(r)
        else:
            b = la.box()
            r = b.row(align=True)
            if isinstance(kind.item, Either):
                if c := _cell([*at, "which"]):
                    r.prop(c, "pick", text="")
                away(r)
                _chosen(b, context, kind.item, at)
            else:
                r.label(text=f"{i + 1}")
                away(r)
                _group(b, context, kind.item, at)


def _away(row, path, i):
    op = row.operator("atlas.form_remove", text="", icon="X")
    op.path, op.index = json.dumps(path), i


def _pair(la, context, kind, at, away):
    if _short(kind.value):
        r = la.row(align=True)
        _line(r, kind.key, [*at, 0], kind.heads[0])
        _line(r, kind.value, [*at, 1], kind.heads[1])
        return away(r)
    b = la.box()
    r = b.row(align=True)
    _line(r, kind.key, [*at, 0], kind.heads[0])
    away(r)
    if isinstance(kind.value, Group):
        _group(b, context, kind.value, [*at, 1])
    else:
        _input(b, context, byhand.Field(kind.heads[1], kind.value), [*at, 1])


def _group(la, context, kind, path):
    for k, f in kind.fields.items():
        _input(la, context, f, [*path, k])


def _chosen(la, context, kind, path):
    _, holder, key = _at(path)
    which = holder[key]["which"]
    if not which or isinstance(inner := kind.options[which], Fixed):
        return
    at = [*path, "in"]
    if isinstance(inner, Group):
        _group(la.box(), context, inner, at)
    elif _short(inner):
        _line(la.row(align=True), inner, at)
    else:
        _input(la.box(), context, byhand.Field(which, inner, need=True), at)


def _deed(f) -> str:
    """What the button does: what is picked under "do", or else the form's title."""
    if (do := f.fields.get("do")) and isinstance(do.kind, Choice):
        return do.kind.options.get(Now.typed[f.name]["do"], f.title)
    return f.title if len(f.title) < 32 else "Do it"


def draw(la, context):
    f = _form()
    if f is None:
        la.label(text="Pick what to do under Tools")
        return
    from .panels import paragraphs
    paragraphs(la, context, f.title)
    r = la.row(align=True)
    r.operator("atlas.find", text="Find another", icon="VIEWZOOM")
    r.operator("atlas.form_explain", text="", icon="QUESTION", depress=Now.explain)
    r.operator("atlas.form_clear", text="", icon="LOOP_BACK")
    r.operator("atlas.form_close", text="", icon="X")
    if f.help:
        _hint(la, context, f.help, True)
    need, col = byhand.needed(f), la.column()
    for k, x in f.fields.items():
        _input(col, context, x, [k], k in need)
    if need and Now.explain:
        _hint(la, context, "* has to be filled in")
    a = Now.answers.get(f.name, {})
    if a.get("wrong"):
        paragraphs(la, context, a["wrong"], "CANCEL")
    if a.get("since") and not a.get("ended"):
        r = la.row()
        r.label(text=f"Working for {jobs.long(time.time() - a['since'])}", icon="SORTTIME")
        r.operator("atlas.form_stop", text="Stop", icon="CANCEL").job = a.get("job", 0)
        if a.get("doing"):
            paragraphs(la, context, a["doing"])
        return
    r = la.row()
    r.scale_y = 1.4
    r.operator("atlas.form_run", text=_deed(f), icon="CHECKMARK" if not f.tool else "PLAY")
    if a.get("text"):
        b = la.box()
        lines = a["text"].splitlines()
        for line in lines[:ENOUGH]:
            drop = len(line) - len(line.lstrip())
            if line.strip():
                row = b.row()
                if drop:
                    row.separator(factor=drop)
                paragraphs(row, context, line.strip(), drop=drop + 2)
        for p in dict.fromkeys(re.findall(r"[A-Za-z]:[\\/][^\n\"*?<>|:]*\.\w+", a["text"])):
            if Path(p).is_file():
                b.operator("wm.path_open", text=f"Open {Path(p).name}", icon="FILE").filepath = p
        for p in a.get("pictures", ()):
            if Path(p).is_file():
                key = f"{p}{Path(p).stat().st_mtime_ns}"
                b.template_icon((pictures.get(key) or pictures.load(key, p, "IMAGE")).icon_id, scale=12)
                b.operator("wm.path_open", text="Open the picture", icon="IMAGE_DATA").filepath = p
        b.operator("atlas.form_answer", text="Open as text" if len(lines) <= ENOUGH else f"All {len(lines)} lines as text", icon="TEXT")


class FormPanel:
    bl_region_type, bl_label, bl_category, bl_order = "UI", "Form", TAB, 0

    @classmethod
    def poll(cls, context):
        return S.design is not None and bool(Now.name) and (context.space_data.type == "VIEW_3D" or view_of(context) in ("schematic", "wiring", "board"))

    def draw(self, context):
        draw(self.layout, context)


class ATLAS_PT_form_3d(FormPanel, bpy.types.Panel):
    bl_idname, bl_space_type = "ATLAS_PT_form_3d", "VIEW_3D"


class ATLAS_PT_form_2d(FormPanel, bpy.types.Panel):
    bl_idname, bl_space_type = "ATLAS_PT_form_2d", "NODE_EDITOR"


class ATLAS_PT_form_popup(bpy.types.Panel):
    """For the tabs that have no side panel, such as the chat."""
    bl_idname, bl_label, bl_space_type, bl_region_type, bl_ui_units_x = "ATLAS_PT_form_popup", "Form", "TOPBAR", "HEADER", 24

    def draw(self, context):
        draw(self.layout, context)


# ---- running

def _answer(name, **a):
    Now.answers[name] = a
    redraw()


def run():
    f = _form()
    try:
        args = byhand.filled(f, Now.typed[f.name])
    except Wrong as e:
        return _answer(f.name, wrong=str(e))
    if S.refused():
        return
    if f.name == "arrange":
        return S.arrange(args.get("refs", []))
    if not f.tool:
        got = S.do({"do": f.name, **args}, note=f.title[0].lower() + f.title[1:])
        if got is None:
            return _answer(f.name, wrong=byhand.plain(S.message[0], f))
        return _answer(f.name, text=("Done. Undo takes it back.\n" + byhand.plain(byhand.readable(got[0]), f) if got[0] is not None else "Done. Undo takes it back.").strip())
    _answer(f.name, since=time.time())
    root, mine = S.design.root, Now.answers[f.name]

    def work():
        try:
            mine["job"] = jobs.start(root, f.name, args, python=python_exe(), hand=True)
        except Exception as e:
            if not isinstance(e, CommandError):
                traceback.print_exc()
            mine.update(ended=time.time(), wrong=str(e))
    threading.Thread(target=work, daemon=True).start()


def working() -> bool:
    """Whether something the person asked for is being worked out, or was a moment ago."""
    return any(a.get("since") and time.time() - a.get("ended", time.time()) < 5 for a in Now.answers.values())


_looked = [0.0]


def _follow():
    if time.time() - _looked[0] < .5:
        return
    _looked[0] = time.time()
    for name, a in Now.answers.items():
        if not a.get("job") or a.get("ended"):
            continue
        redraw()
        j = next((j for j in jobs.every(Now.root) if j["id"] == a["job"]), None)
        if j and j["state"] == "working":
            a["doing"] = j.get("doing", "")
            continue
        a["ended"] = time.time()
        said = byhand.plain(byhand.readable(j["said"]), FORMS[name]) if j else "The answer is gone."
        title = FORMS[name].title.rstrip("?")
        if j and j["state"] in ("done", "stopped"):
            a.update(text=said or "Done.", pictures=j.get("pictures", []))
            S.say(f"{title}: {j['state']}.")
        else:
            a["wrong"] = said = said[:1].upper() + said[1:]
            S.say(f"{title}: {said}", True)


def tick():
    if S.design is None:
        return
    if Now.root != S.design.root:
        if Now.root is not None:
            Now.typed.clear(), Now.auto.clear(), Now.answers.clear(), Now.folds.clear()
            Now.name = ""
        Now.root = S.design.root
    _make_cells()
    if Now.front:
        Now.front -= 1
        for a in (a for w in bpy.context.window_manager.windows for a in w.screen.areas if a.as_pointer() == Now.area):
            ui = next((r for r in a.regions if r.type == "UI"), None)
            try:
                if ui and ui.active_panel_category != TAB:
                    ui.active_panel_category = TAB
                elif ui:
                    Now.front = 0
            except (TypeError, AttributeError):
                pass
            a.tag_redraw()
    for t in bpy.data.texts:
        if t.get(KEY):
            _read_text(t)
    _follow()


def _read_text(t):
    name, path = json.loads(t[KEY])
    words = t.as_string()
    if t.get("was") == words or name not in Now.typed:
        return
    typed.remember(t)
    t["was"] = words
    was, Now.name = Now.name, name
    try:
        _, holder, key = _at(path)
        holder[key] = words
    except (KeyError, IndexError, TypeError):
        pass
    finally:
        Now.name = was
    redraw()


# ---- buttons

class ATLAS_OT_form(bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.form", "Form", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        f = FORMS.get(properties.name)
        return f"{f.title}. {f.help}".rstrip(". ") if f else ""

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def execute(self, context):
        bring(context, self.name)
        return {"FINISHED"}


def _found(self, context):
    items = [(n, f"{f.title}   ({f.menu})", f.help) for n, f in sorted(FORMS.items(), key=lambda x: x[1].title)]
    return _items.setdefault("find", items)


class ATLAS_OT_find(bpy.types.Operator):
    """Find anything the assistant can do, and do it yourself"""
    bl_idname, bl_label, bl_options, bl_property = "atlas.find", "Find a tool", {"INTERNAL"}, "name"
    name: EnumProperty(items=_found, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"FINISHED"}

    def execute(self, context):
        bring(context, self.name)
        return {"FINISHED"}


class OnForm:
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return S.design is not None and bool(Now.name)


class ATLAS_OT_form_run(OnForm, bpy.types.Operator):
    """Do this. Ctrl Z takes a change to the design back"""
    bl_idname, bl_label = "atlas.form_run", "Do it"

    def execute(self, context):
        run()
        return {"FINISHED"}


class ATLAS_OT_form_stop(OnForm, bpy.types.Operator):
    """Give up on this"""
    bl_idname, bl_label = "atlas.form_stop", "Stop"
    job: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        if not self.job:
            S.say("It is still starting. Try again in a moment.")
            return {"CANCELLED"}
        S.say(jobs.stop(Now.root, self.job))
        _looked[0] = 0
        return {"FINISHED"}


class ATLAS_OT_form_close(OnForm, bpy.types.Operator):
    """Close this form. What you typed is kept, and what is running goes on"""
    bl_idname, bl_label = "atlas.form_close", "Close"

    def execute(self, context):
        Now.name = ""
        redraw()
        return {"FINISHED"}


class ATLAS_OT_form_clear(OnForm, bpy.types.Operator):
    """Empty this form"""
    bl_idname, bl_label = "atlas.form_clear", "Start again"

    def execute(self, context):
        f = _form()
        Now.typed[f.name] = byhand.blank(f)
        Now.auto.pop(f.name, None)
        if not Now.answers.get(f.name, {}).get("since") or Now.answers[f.name].get("ended"):
            Now.answers.pop(f.name, None)
        redraw()
        return {"FINISHED"}


class ATLAS_OT_form_explain(OnForm, bpy.types.Operator):
    """Say under each input what it is for"""
    bl_idname, bl_label = "atlas.form_explain", "Explain"

    def execute(self, context):
        Now.explain = not Now.explain
        redraw()
        return {"FINISHED"}


class OnInput(OnForm):
    path: StringProperty()

    @property
    def at(self):
        return _at(json.loads(self.path))


class ATLAS_OT_form_add(OnInput, bpy.types.Operator):
    """Add one. What is selected is filled in"""
    bl_idname, bl_label = "atlas.form_add", "Add"

    def execute(self, context):
        kind, holder, key = self.at
        if isinstance(kind, Table):
            holder[key].append([kind.key.fresh(), kind.value.fresh()])
        else:
            have = holder[key]
            new = [v for v in _clicked(kind.item) if v not in have] if _short(kind.item) else []
            have.extend(new or [kind.item.fresh()])
        redraw()
        return {"FINISHED"}


class ATLAS_OT_form_remove(OnInput, bpy.types.Operator):
    """Take this one out"""
    bl_idname, bl_label = "atlas.form_remove", "Remove"
    index: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        _, holder, key = self.at
        del holder[key][self.index]
        redraw()
        return {"FINISHED"}


class ATLAS_OT_form_fold(OnInput, bpy.types.Operator):
    """Show or hide these"""
    bl_idname, bl_label = "atlas.form_fold", "Unfold"

    def execute(self, context):
        spot = (Now.name, self.path)
        kind, holder, key = self.at
        Now.folds[spot] = not Now.folds.get(spot, holder[key] != kind.blank())
        redraw()
        return {"FINISHED"}


class ATLAS_OT_form_take(OnInput, bpy.types.Operator):
    """Use what is selected"""
    bl_idname, bl_label = "atlas.form_take", "Use what is selected"

    def execute(self, context):
        kind, holder, key = self.at
        if got := _clicked(kind):
            holder[key] = got[0]
            _wrong_no_more()
            redraw()
        return {"FINISHED"}


class ATLAS_OT_form_paste(OnInput, bpy.types.Operator):
    """Paste the text you copied"""
    bl_idname, bl_label = "atlas.form_paste", "Paste"

    def execute(self, context):
        _put(self.path, context.window_manager.clipboard)
        return {"FINISHED"}


class ATLAS_OT_form_file(OnInput, bpy.types.Operator):
    """Take the text of a file"""
    bl_idname, bl_label = "atlas.form_file", "From a file"
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            _put(self.path, Path(self.filepath).read_text(encoding="utf-8", errors="replace"))
        except OSError as e:
            S.say(f"That file can't be read: {e.strerror}.", True)
            return {"CANCELLED"}
        return {"FINISHED"}


class ATLAS_OT_form_write(OnInput, bpy.types.Operator):
    """Write it in a window of its own. The form follows what you type"""
    bl_idname, bl_label = "atlas.form_write", "Write"

    def execute(self, context):
        _, holder, key = self.at
        t = _text_of(self.path) or bpy.data.texts.new(f"{_form().title}")
        t[KEY] = json.dumps([Now.name, json.loads(self.path)])
        typed.write(t, holder[key])
        t["was"] = holder[key]
        typed.show(context, t, KEY)
        return {"FINISHED"}


def _text_of(path):
    return next((t for t in bpy.data.texts if t.get(KEY) == json.dumps([Now.name, json.loads(path)])), None)


def _put(path, words):
    _, holder, key = _at(json.loads(path))
    holder[key] = words
    if t := _text_of(path):
        typed.write(t, words)
        t["was"] = words
    _wrong_no_more()
    redraw()


class ATLAS_OT_form_answer(OnForm, bpy.types.Operator):
    """Read the whole answer in a window of its own, where you can also copy it"""
    bl_idname, bl_label = "atlas.form_answer", "Open as text"

    def execute(self, context):
        t = next((t for t in bpy.data.texts if t.get("atlas_answer") is not None), None) or bpy.data.texts.new("Answer")
        t["atlas_answer"] = ""
        typed.write(t, Now.answers.get(Now.name, {}).get("text", ""))
        typed.show(context, t, "atlas_answer")
        return {"FINISHED"}


# ---- where to find them

def _entries(la, forms):
    la.operator_context = "INVOKE_DEFAULT"
    for f in forms:
        la.operator("atlas.form", text=f.title).name = f.name


def menu_name(menu: str) -> str:
    return "ATLAS_MT_tools_" + str(MENUS.index(menu))


def _menu(menu):
    def draw(self, context):
        _entries(self.layout, [f for f in FORMS.values() if f.menu == menu and not f.minor])
    return type(menu_name(menu), (bpy.types.Menu,), {"bl_idname": menu_name(menu), "bl_label": menu, "draw": draw})


class ATLAS_MT_tools(bpy.types.Menu):
    bl_label = "Tools"

    def draw(self, context):
        la = self.layout
        la.operator_context = "INVOKE_DEFAULT"
        la.operator("atlas.find", text="Find…", icon="VIEWZOOM")
        la.separator()
        for m in MENUS:
            if any(f.menu == m and not f.minor for f in FORMS.values()):
                la.menu(menu_name(m))


class ATLAS_MT_more(bpy.types.Menu):
    bl_label = "More for this"

    def draw(self, context):
        kind = _active()
        _entries(self.layout, [f for f in FORMS.values() if kind in f.on and not f.minor])


def _active() -> str:
    kind = (S.active or ("",))[0]
    return "symbol" if kind == "part" else kind


def more(la):
    if any(_active() in f.on for f in FORMS.values()):
        la.menu("ATLAS_MT_more", icon="DOWNARROW_HLT")


SUBMENUS = [_menu(m) for m in MENUS]
CLASSES = (AtlasCell, ATLAS_OT_form, ATLAS_OT_find, ATLAS_OT_form_run, ATLAS_OT_form_stop, ATLAS_OT_form_close, ATLAS_OT_form_clear, ATLAS_OT_form_explain, ATLAS_OT_form_add, ATLAS_OT_form_remove, ATLAS_OT_form_fold, ATLAS_OT_form_take, ATLAS_OT_form_paste,
           ATLAS_OT_form_file, ATLAS_OT_form_write, ATLAS_OT_form_answer, *SUBMENUS, ATLAS_MT_tools, ATLAS_MT_more, ATLAS_PT_form_3d, ATLAS_PT_form_2d, ATLAS_PT_form_popup)


def register():
    global pictures
    byhand.everything()
    pictures = bpy.utils.previews.new()
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.atlas_cells = CollectionProperty(type=AtlasCell)


def unregister():
    global pictures
    del bpy.types.WindowManager.atlas_cells
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    bpy.utils.previews.remove(pictures)
    pictures = None
