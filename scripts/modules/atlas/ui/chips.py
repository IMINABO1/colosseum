"""The Chip tab: a chip's Verilog, the test beside it, and the signals underneath."""
from __future__ import annotations

import copy
import re
import textwrap
import threading
import time
import traceback

import bpy
from bpy.props import BoolProperty, StringProperty

from ..doc import CommandError, Design, check_id
from ..elec import chips, spice, verilog
from ..elec.logic import chip
from ..elec.library import in_words
from .panels import show_scope
from .state import S, redraw

TAB = "Chip"
KINDS = ("verilog", "test")
_now: dict = {"name": "", "root": None, "wrong": "", "line": 0, "job": None, "done": None, "kept": 0.0, "draft": {}, "seen": {}, "past": {}, "result": {}}      # past: what each text was, and which of those it is now; result: by name, the code and test it is of, and what came out
_keys: list = []
_draw: list = []


# ---- the two texts

def _text(name: str, kind: str):
    return next((t for t in bpy.data.texts if t.get("atlas_chip") == name and t.get("atlas_kind") == kind), None)


def _write(t, words: str):
    t.clear()
    t.write(words)
    t.cursor_set(0)


def _draft(name: str, kind: str):
    return S.design.root / ".atlas" / "chips" / f"{name}.{'v' if kind == 'verilog' else 'txt'}"


def _stored(name: str) -> dict | None:
    return chips.chips(S.data).get(name)


def _load(name: str):
    """Texts for this chip: what is in the design, or what was typed after that and never built."""
    kept = _stored(name)
    for kind in KINDS:
        if _text(name, kind) is None:
            t = bpy.data.texts.new(f"{name}.v" if kind == "verilog" else f"{name} test")
            t["atlas_chip"], t["atlas_kind"] = name, kind
            t.use_fake_user = True
            words = kept[kind] if kept else ""
            try:
                words = _draft(name, kind).read_text(encoding="utf-8")
            except OSError:
                pass
            _write(t, words)
    _now["seen"][name] = {k: kept[k] for k in KINDS} if kept else {}


def dirty(name: str) -> bool:
    kept = _stored(name)
    return any((t := _text(name, k)) is not None and t.as_string().rstrip() != (kept[k].rstrip() if kept else "") for k in KINDS)


def _areas():
    for w in bpy.context.window_manager.windows:
        if w.workspace.name == TAB:
            panes = sorted((a for a in w.screen.areas if a.type == "TEXT_EDITOR"), key=lambda a: a.x)
            yield from zip(panes, KINDS)


def _which(area) -> str:
    return next((k for a, k in _areas() if a == area), "verilog")


def show(name: str):
    _now.update(name=name, wrong="", line=0)
    if name:
        _load(name)
    redraw()


def keep():
    """What is typed is saved beside the design as it goes, so nothing is lost before it is built."""
    for name in {t.get("atlas_chip") for t in bpy.data.texts} - {None}:
        kept = _stored(name)
        for kind in KINDS:
            if (t := _text(name, kind)) is None:
                continue
            words, at = t.as_string(), _draft(name, kind)
            same = kept is not None and words.rstrip() == kept[kind].rstrip()
            if _now["draft"].get((name, kind)) == (words, same):
                continue
            if same:
                at.unlink(missing_ok=True)
            else:
                at.parent.mkdir(parents=True, exist_ok=True)
                at.write_text(words, encoding="utf-8")
            _now["draft"][name, kind] = words, same


def _remember():
    """Atlas has its own undo for the design, so typing needs one too."""
    for kind in KINDS if _now["name"] else ():
        if t := _text(_now["name"], kind):
            h = _now["past"].setdefault((_now["name"], kind), [[], -1])
            if h[1] < 0 or h[0][h[1]][0] != t.as_string():
                h[0] = [*h[0][:h[1] + 1], (t.as_string(), t.current_line_index, t.current_character)][-300:]
                h[1] = len(h[0]) - 1


def tick():
    if S.design is None:
        return
    if _now["root"] != S.design.root:
        for t in [t for t in bpy.data.texts if t.get("atlas_chip")]:
            bpy.data.texts.remove(t)
        _now.update(root=S.design.root, name="", wrong="", line=0, draft={}, seen={}, past={}, result={})
    if _now["done"]:
        _finish()
    have = chips.chips(S.data)
    for name in list(_now["seen"]):
        if name not in have:
            was = _now["seen"].pop(name)
            if _now["name"] == name:
                _now["name"] = ""
            for k in KINDS:
                if t := _text(name, k):
                    if t.as_string().rstrip() == was.get(k, "").rstrip():
                        _draft(name, k).unlink(missing_ok=True)
                    bpy.data.texts.remove(t)
                _now["past"].pop((name, k), None)
                _now["draft"].pop((name, k), None)
        elif (new := {k: have[name][k] for k in KINDS}) != (old := _now["seen"][name]):
            for k in KINDS:
                t = _text(name, k)
                if t.as_string().rstrip() == old.get(k, "").rstrip():
                    _write(t, new[k])
                elif new[k].rstrip() != t.as_string().rstrip():
                    S.say(f"{name} was changed elsewhere while you were editing it. Your text is still here; Go back to built shows the other one.")
            _now["seen"][name] = new
    if not _now["name"] and have:
        show(next(reversed(have)))
    for area, kind in _areas():
        t = _text(_now["name"], kind) if _now["name"] else None
        if area.spaces.active.text != t:
            area.spaces.active.text = t
            area.spaces.active.show_line_numbers = True
            area.spaces.active.show_word_wrap = kind == "test"
        if kind == "verilog" and _now["line"] and t:
            t.cursor_set(min(_now["line"], len(t.lines)) - 1)
            _now["line"] = 0
    name = _now["name"]
    if any(True for _ in _areas()):
        _remember()
        if _stored(name) and not busy() and not _now["wrong"] and not dirty(name) and _result(name) is None:
            run(name, *(_stored(name)[k] for k in KINDS), quiet=True)
    if time.time() - _now["kept"] > 1:
        _now["kept"] = time.time()
        keep()


def on_screen() -> str:
    """For the assistant: which chip they are working on."""
    win = bpy.context.window or bpy.context.window_manager.windows[0]
    name = _now["name"]
    if win.workspace.name != TAB or not name:
        return ""
    return f"They have the chip {name} open" + (", with changes they haven't run yet." if dirty(name) else ".") + (f" Their last run was refused: {_now['wrong']}." if _now["wrong"] else "")


# ---- building and testing

def busy() -> bool:
    return bool(_now["job"] and _now["job"].is_alive()) or _now["done"] is not None


def run(name: str, code: str, test: str | None, quiet=False):
    """quiet: only for the panel. The graphs and messages stay as they are."""
    data, root, old = copy.deepcopy(S.data), S.design.root, _stored(name)
    commands = []
    if old is None or code.rstrip() != old["verilog"].rstrip():
        commands.append({"do": "design_chip", "name": name, "verilog": code, **({"test": test} if test else {})})
    elif test is not None and test.rstrip() != old["test"].rstrip():
        commands.append({"do": "set_chip_test", "name": name, "test": test})

    def work():
        got, wrong = None, ""
        try:
            d = Design.from_data(data)
            for k, c in enumerate(commands):
                d._one(dict(c), k)
            got = chips.test(d.data, name)
        except CommandError as e:
            text = str(e)
            wrong = text.split("): ", 1)[1] if text.startswith("command ") and "): " in text else text
        except Exception as e:
            traceback.print_exc()
            wrong = f"it stopped: {e}"
        _now["done"] = root, name, commands, got, wrong, quiet and {k: v for k, v in zip(KINDS, (code, test))}

    _now.update(wrong="", line=0, job=threading.Thread(target=work, daemon=True))
    _now["job"].start()
    if not quiet:
        S.say("Setting up the chip tools. This happens once and takes some seconds…" if not (verilog.tool() or S.design.root).joinpath("cache").is_dir() else f"Building and testing {name}…")


def _finish():
    (root, name, commands, got, wrong, quiet), _now["done"] = _now["done"], None
    redraw()
    if root != S.design.root or quiet and name not in chips.chips(S.data):
        return
    if wrong:
        if _text(name, "verilog") is None:
            _now["name"] = ""
        _now["wrong"] = wrong
        if m := re.match(r"line (\d+)", wrong):
            _now["line"] = int(m.group(1))
        return None if quiet else S.say(f"{name}: {wrong}", True)
    if commands and S.do(*commands, note=f"chip {name}") is None:
        return
    _now["result"][name] = quiet or {k: _stored(name)[k] for k in KINDS}, got
    if quiet:
        return
    _now["seen"][name] = {k: _stored(name)[k] for k in KINDS}
    if _text(name, "verilog") is None:
        show(name)
    for k in KINDS:
        if not _text(name, k).as_string().strip():
            _write(_text(name, k), _stored(name)[k])
    spice.save(root, S.data, got)
    S._read_scope()
    show_scope()
    S.say(f"{name}: {got['over'][0] if got['over'] else got['notes'][0]}", bool(got["over"]))


def _result(name: str) -> dict | None:
    """What its test says about the chip as it is in the design, once that has been worked out."""
    of, got = _now["result"].get(name, (None, None))
    return got if (kept := _stored(name)) and of == {k: kept[k] for k in KINDS} else None


class OnChip:
    @classmethod
    def poll(cls, context):
        return S.design is not None and bool(_now["name"]) and not busy()


class ATLAS_OT_chip_run(OnChip, bpy.types.Operator):
    """Turn the Verilog into gates and run its test. Ctrl Enter does the same"""
    bl_idname, bl_label, bl_options = "atlas.chip_run", "Run test", {"INTERNAL"}

    def execute(self, context):
        name = _now["name"]
        code, test = (_text(name, k).as_string() for k in KINDS)
        run(name, code, test if test.strip() else None)
        return {"FINISHED"}


class ATLAS_OT_chip_new(bpy.types.Operator):
    """Start a new chip, with a small counter to change into your own"""
    bl_idname, bl_label, bl_options = "atlas.chip_new", "New chip", {"INTERNAL"}
    name: StringProperty(name="Name", default="counter")

    @classmethod
    def poll(cls, context):
        return S.design is not None and not busy()

    def invoke(self, context, event):
        taken, k = S.data["circuit"]["devices"], 1
        while (name := "counter" if k == 1 else f"counter{k}") in taken:
            k += 1
        self.name = name
        return context.window_manager.invoke_props_dialog(self, width=260)

    def execute(self, context):
        try:
            name = check_id(self.name.strip())
            if not re.fullmatch(r"[A-Za-z_]\w*", name) or name in S.data["circuit"]["devices"]:
                raise CommandError(f"{name} is already a part of this design" if name in S.data["circuit"]["devices"] else "a chip's name is letters, digits and _")
        except CommandError as e:
            S.say(str(e), True)
            return {"CANCELLED"}
        for k in KINDS:
            _draft(name, k).unlink(missing_ok=True)
        _now["name"] = name
        run(name, chips.START.format(name=name), None)
        return {"FINISHED"}


class ATLAS_OT_chip_open(bpy.types.Operator):
    """Work on this chip"""
    bl_idname, bl_label, bl_options = "atlas.chip_open", "Open chip", {"INTERNAL"}
    name: StringProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        show(self.name)
        if not busy() and not dirty(self.name):
            run(self.name, *(_text(self.name, k).as_string() for k in KINDS))
        return {"FINISHED"}


class ATLAS_OT_chip_back(OnChip, bpy.types.Operator):
    """Throw away what you typed since the last run that worked"""
    bl_idname, bl_label, bl_options = "atlas.chip_back", "Go back to built", {"INTERNAL"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event, title="Throw away your changes?", message="The code and test go back to the last run that worked.", confirm_text="Throw away")

    def execute(self, context):
        for k in KINDS if _stored(_now["name"]) else ():
            _write(_text(_now["name"], k), _stored(_now["name"])[k])
        _now["wrong"] = ""
        return {"FINISHED"}


class ATLAS_OT_chip_undo(OnChip, bpy.types.Operator):
    """Take back what you typed, and after that the last change to the design"""
    bl_idname, bl_label, bl_options = "atlas.chip_undo", "Undo typing", {"INTERNAL"}
    redo: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.workspace.name == TAB

    def execute(self, context):
        _remember()
        h = _now["past"].get((_now["name"], _which(context.area)))
        to = h[1] + (1 if self.redo else -1) if h else -1
        if h is None or not 0 <= to < len(h[0]):
            S.undo(self.redo)
            return {"FINISHED"}
        h[1] = to
        words, line, char = h[0][to]
        t = _text(_now["name"], _which(context.area))
        _write(t, words)
        t.cursor_set(line, character=char)
        return {"FINISHED"}


class ATLAS_OT_chip_place(bpy.types.Operator):
    """Put this chip in the circuit, on the Schematic tab"""
    bl_idname, bl_label, bl_options = "atlas.chip_place", "Put in circuit", {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return S.design is not None and _stored(_now["name"]) is not None

    def execute(self, context):
        from . import look
        ckt = S.ctx.ckt
        boxes = [ckt.body_box(r) for r in ckt.symbols if ckt.devices[r]]
        at = [max(b[2] for b in boxes) + 14, sum(b[1] + b[3] for b in boxes) / 2 / len(boxes)] if boxes else [0, 0]
        if (made := S.do({"do": "add_symbol", "type": _now["name"], "at": at}, note=f"add {_now['name']}")) is None:
            return {"CANCELLED"}
        look.go([f"symbol:{made[0]}"], "schematic", lambda did: S.say(f"{made[0]} is in the circuit. Wire its pins, VCC and GND too. It runs on 3.3 V unless you change that."))
        return {"FINISHED"}


class ATLAS_OT_chip_delete(OnChip, bpy.types.Operator):
    """Remove this chip from the design"""
    bl_idname, bl_label, bl_options = "atlas.chip_delete", "Delete chip", {"INTERNAL"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event, title=f"Delete {_now['name']}?", message="Ctrl Z brings it back.", confirm_text="Delete")

    def execute(self, context):
        S.do({"do": "delete_chip", "name": _now["name"]})
        return {"FINISHED"}


class ATLAS_MT_chips(bpy.types.Menu):
    bl_idname, bl_label = "ATLAS_MT_chips", "Chips"

    def draw(self, context):
        for name in chips.chips(S.data):
            self.layout.operator("atlas.chip_open", text=name, icon="CHECKMARK" if name == _now["name"] else "BLANK1").name = name
        self.layout.separator()
        self.layout.operator("atlas.chip_new", icon="ADD")


class ATLAS_PT_chip(bpy.types.Panel):
    bl_idname, bl_label = "ATLAS_PT_chip", "This chip"
    bl_space_type, bl_region_type, bl_category = "TEXT_EDITOR", "UI", TAB

    @classmethod
    def poll(cls, context):
        return S.design is not None and context.workspace.name == TAB

    def draw(self, context):
        col, name = self.layout.column(), _now["name"]
        wide = max(int(context.region.width / context.preferences.system.ui_scale / 7.4) - 8, 13)

        def say(text, icon="BLANK1", alert=False):
            c = col.column(align=True)
            c.alert = alert
            for i, line in enumerate(textwrap.wrap(text, wide)):
                c.label(text=line, icon=icon if i == 0 else "BLANK1")

        if not name:
            say("A chip here is written in Verilog, tested on its own, and then used in your circuit like any other part.", "INFO")
            col.operator("atlas.chip_new", icon="ADD")
            say("Or ask the assistant for the chip you want.")
            return
        if _now["wrong"]:
            say(_now["wrong"][:1].upper() + _now["wrong"][1:], "CANCEL", True)
            return
        kept, got = _stored(name), _result(name)
        if not kept:
            return
        if dirty(name):
            say("You changed it since the last run. Press Run test.", "GREASEPENCIL")
        elif got:
            for text in got["over"]:
                say(text, "CANCEL", True)
            for k, text in enumerate(got["notes"]):
                say(text, "CHECKMARK" if k == 0 and got["checks"] and not got["wrong"] else "INFO")
        for text in kept["notes"]:
            say(text, "ERROR")
        col.separator()
        n = chip(chips.gates(S.data, name))
        say(verilog.size(n))
        for way in ("input", "output"):
            say(f"{way.capitalize()}s: " + in_words([p if len(names) == 1 else f"{p} ({len(names)})" for p, w, names in kept["ports"] if w == way] or ["none"]))
        used = [r for r, s in S.data["circuit"]["symbols"].items() if s["type"] == name]
        say(f"In the circuit as {in_words(used)}" if used else "Not in the circuit yet")


def _header(self, context):
    if context.workspace.name != TAB:
        return _draw[0][1](self, context)
    la, name = self.layout, _now["name"]
    la.template_header()
    if _which(context.area) == "test":
        la.label(text="Test")
        return
    if not name:
        la.operator("atlas.chip_new", icon="ADD")
        return
    r = la.row()
    r.ui_units_x = min(len(name) * .45 + 2, 8)      # a menu with an icon cuts its own text short
    r.menu("ATLAS_MT_chips", text=name, icon="DOWNARROW_HLT")
    la.operator("atlas.chip_run", text="Working…" if busy() else "Run test", icon="PLAY")
    if dirty(name) and _stored(name) and not busy():
        la.operator("atlas.chip_back", text="", icon="LOOP_BACK")
    la.separator_spacer()
    la.operator("atlas.chip_place", icon="ADD")
    la.operator("atlas.chip_delete", text="", icon="TRASH")


CLASSES = [ATLAS_OT_chip_run, ATLAS_OT_chip_new, ATLAS_OT_chip_open, ATLAS_OT_chip_back, ATLAS_OT_chip_undo, ATLAS_OT_chip_place, ATLAS_OT_chip_delete, ATLAS_MT_chips, ATLAS_PT_chip]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    _draw.append((bpy.types.TEXT_HT_header, bpy.types.TEXT_HT_header.draw))
    bpy.types.TEXT_HT_header.draw = _header
    if kc := bpy.context.window_manager.keyconfigs.addon:
        km = kc.keymaps.new(name="Text", space_type="TEXT_EDITOR")
        _keys.append((km, km.keymap_items.new("atlas.chip_run", "RET", "PRESS", ctrl=True, head=True)))
        for typ, shift, redo in (("Z", False, False), ("Z", True, True), ("Y", False, True)):
            it = km.keymap_items.new("atlas.chip_undo", typ, "PRESS", ctrl=True, shift=shift, head=True)
            it.properties.redo = redo
            _keys.append((km, it))


def unregister():
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for cls, fn in _draw:
        cls.draw = fn
    _draw.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
