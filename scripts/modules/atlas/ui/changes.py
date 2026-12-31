"""Changes on the History tab: write down what should be different in the next release and why, put what is different in the design under it, and agree to it or not. Agreeing is only here, never for the assistant."""
from __future__ import annotations

import time

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, IntProperty, StringProperty

from .. import changes, release
from ..doc import CommandError
from .release import HasDesign, Named
from .state import S, redraw

LOOK, MOST, ROWS = 1.0, 8, 90
ICONS = {changes.PROPOSED: "SORTTIME", changes.AGREED: "CHECKMARK", changes.DECLINED: "CANCEL"}
ASKED = {changes.AGREED: ("Agree", "Let this go into the next release, as it is written here"), changes.DECLINED: ("Decline", "Say why it won't be done")}
_built = [("", "", "")]
_now: dict = {}


def _fresh(root=None) -> dict:
    return {"root": root, "looked": 0.0, "key": None, "got": None, "all": {}, "done": {}, "wrong": "", "picked": 0}


_now.update(_fresh())


def _read(at_once=False):
    """How the changes stand, looked at at most once a second and worked out again only when a file it rests on was written."""
    root = S.now.root
    if _now["root"] != root:
        _now.update(_fresh(root))
    if not at_once and time.time() - _now["looked"] < LOOK:
        return
    _now["looked"] = time.time()
    files = [*root.glob(f"{changes.FOLDER}/*.json"), *root.glob(f"{release.FOLDER}/*/{release.ABOUT}"), *root.glob(f"{release.FOLDER}/*/{release.DECISIONS}"), *root.glob("units/*.json")]
    key = S.now.mtime, tuple(sorted((str(f), f.stat().st_mtime_ns) for f in files))
    if key == _now["key"]:
        return
    try:
        _now.update(key=key, wrong="", got=changes.standing(S.now, changes.basis(S.now)), all={n: changes.of(root, n) for n in changes.every(root)}, done=changes.released(root))
    except (CommandError, OSError, ValueError, KeyError) as e:
        _now.update(key=key, wrong=str(e), got=None)


def _things(keys) -> dict[str, list[str]]:
    """The differences, those about the same thing together."""
    out = {}
    for k in keys:
        out.setdefault(changes.thing(k), []).append(k)
    return out


def _called(thing: str) -> str:
    return " ".join(thing.split(changes.SEP))


def draw(layout, context, paragraphs):
    _read()
    got = _now["got"]
    if got is None:
        return paragraphs(layout, context, f"The changes can't be read: {_now['wrong']}.", "ERROR")
    if not _now["all"]:
        paragraphs(layout, context, "A change says what should be different in the next release and why, before it goes out.", "INFO")
    layout.operator("atlas.change_new", text="New change…", icon="ADD")
    for n in sorted(_now["all"], reverse=True):
        it, on, done = _now["all"][n], n == _now["picked"], _now["done"].get(n, "")
        r = layout.row(align=True)
        r.alignment = "LEFT"
        r.operator("atlas.change_pick", text=f"{n}  {it['title']}", translate=False, icon="PACKAGE" if done else ICONS[it["state"]], emboss=on, depress=on).number = n
        if on:
            _details(layout.box(), context, next((x for x in got["rows"] if x["number"] == n), it), done, paragraphs)
    if got["since"] is None:
        paragraphs(layout, context, "No release is approved yet, so nothing counts as different. The first one needs no changes.", "INFO")
        return
    left = got["left"]
    if not left:
        paragraphs(layout, context, f"Everything different from release {got['since']['name']} belongs to a change." if got["differs"] else f"Nothing is different from release {got['since']['name']}.", "CHECKMARK")
        return
    paragraphs(layout, context, f"{len(left)} of {got['differs']} differences from release {got['since']['name']} belong to no change:", "SORTTIME")
    _list(layout, context, left.values(), paragraphs)


def _list(layout, context, texts, paragraphs, icon="DOT", **more):
    texts = list(texts)
    for x in texts[:MOST]:
        paragraphs(layout, context, x, icon, 3, **more)
    if len(texts) > MOST:
        layout.label(text=f"and {len(texts) - MOST} more")


def _details(box, context, it, done, paragraphs):
    paragraphs(box, context, changes.told(it, done), drop=3)
    if it["built"]:
        paragraphs(box, context, f"{changes.BUILT[it['built']]}.", "INFO", 3)
    _list(box, context, (x["text"] for x in it["items"].values()), paragraphs)
    if done:
        return
    for x in it.get("off", [])[:MOST]:
        paragraphs(box, context, f"Not as it says here: {x}", "ERROR", 3)
    r = box.row(align=True)
    r.operator("atlas.change_edit", text="Edit…").number = it["number"]
    if _now["got"]["since"]:
        r.operator("atlas.change_fill", text="What is in it…").number = it["number"]
    r = box.row(align=True)
    for what in ASKED:
        if what != it["state"]:
            op = r.operator("atlas.change_decide", text=ASKED[what][0])
            op.number, op.what = it["number"], what


# ---- buttons

def _done(fn, said) -> set:
    try:
        got = fn()
    except (CommandError, OSError) as e:
        S.say(str(e)[:1].upper() + str(e)[1:] + ".", True)
        return {"CANCELLED"}
    _now["looked"] = 0.0
    S.say(said(got))
    return {"FINISHED"}


def _choices(self, context):
    _built[:] = [("none", "Not said yet", ""), *((k, text, "") for k, text in changes.BUILT.items())]
    return _built


class Written(Named):
    """What a change says, to fill in."""

    def draw(self, context):
        self.layout.activate_init = True
        self.layout.use_property_split = True
        for k in ("title", "why", "built", "by"):
            self.layout.prop(self, k)

    def said(self) -> dict:
        return {"title": self.title, "why": self.why, "built": "" if self.built in ("", "none") else self.built}


class ATLAS_OT_change_new(Written, bpy.types.Operator):
    """Write down that something should change, and why. You can do that before or after changing the design"""
    bl_idname, bl_label = "atlas.change_new", "New change"
    title: StringProperty(name="What", description="In a few words, such as Slower edge on the output", options={"SKIP_SAVE"})
    why: StringProperty(name="Why", options={"SKIP_SAVE"})
    built: EnumProperty(name="Units already built", items=_choices, options={"SKIP_SAVE"})
    by: StringProperty(name="Your name")

    def invoke(self, context, event):
        return self.ask(context, 520)

    def execute(self, context):
        def new():
            _now["picked"] = changes.propose(S.now.root, by=self.signed(), **self.said())
            return _now["picked"]
        return _done(new, lambda n: f"Change {n} is written down.")


class ATLAS_OT_change_edit(Written, bpy.types.Operator):
    """Say something else about this change. It then has to be agreed to again"""
    bl_idname, bl_label = "atlas.change_edit", "Edit a change"
    number: IntProperty(options={"HIDDEN", "SKIP_SAVE"})
    title: StringProperty(name="What", options={"SKIP_SAVE"})
    why: StringProperty(name="Why", options={"SKIP_SAVE"})
    built: EnumProperty(name="Units already built", items=_choices, options={"SKIP_SAVE"})
    by: StringProperty(name="Your name")

    def invoke(self, context, event):
        try:
            it = changes.of(S.now.root, self.number)
        except CommandError as e:
            S.say(str(e), True)
            return {"CANCELLED"}
        self.title, self.why, self.built = it["title"], it["why"], it["built"] or "none"
        return self.ask(context, 520)

    def execute(self, context):
        def new():
            it = changes.of(S.now.root, self.number)
            differ = {k: v for k, v in self.said().items() if v and v != it[k]}
            return bool(differ and changes.say(S.now.root, self.number, self.signed(), **differ))
        return _done(new, lambda did: f"Change {self.number} says something else now." if did else "Nothing is different.")


class ATLAS_OT_change_pick(HasDesign, bpy.types.Operator):
    """Show this change"""
    bl_idname, bl_label, bl_options = "atlas.change_pick", "Show", {"INTERNAL"}
    number: IntProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        _now["picked"] = 0 if _now["picked"] == self.number else self.number
        redraw()
        return {"FINISHED"}


class AtlasDifference(bpy.types.PropertyGroup):
    on: BoolProperty(name="Belongs to this change")
    thing: StringProperty()
    text: StringProperty()


class ATLAS_OT_change_fill(Named, bpy.types.Operator):
    """Tick what is different in the design because of this change. Each thing goes in as it is now"""
    bl_idname, bl_label = "atlas.change_fill", "What is in this change"
    number: IntProperty(options={"HIDDEN", "SKIP_SAVE"})
    rows: CollectionProperty(type=AtlasDifference, options={"SKIP_SAVE"})
    all: BoolProperty(name="Everything that belongs to no other change", options={"SKIP_SAVE"})
    by: StringProperty(name="Your name")

    def _sorted(self) -> tuple[dict, dict]:
        """What is different by thing: what is under this change, as it is now, and what is under none."""
        _read(at_once=True)
        got = _now["got"] or {"rows": [], "left": {}}
        it = next((x for x in got["rows"] if x["number"] == self.number), {"items": {}})
        return _things(it["items"]), _things(k for k in got["left"] if k not in it["items"])

    def invoke(self, context, event):
        mine, left = self._sorted()
        self.rows.clear()
        for thing in [*dict.fromkeys([*mine, *left])][:ROWS]:
            r = self.rows.add()
            keys = [*mine.get(thing, []), *left.get(thing, [])]
            r.thing, r.on, r.text = thing, thing in mine, _called(thing) + (f" ({len(keys)})" if len(keys) > 1 else "")
        if not self.rows:
            S.say(f"Nothing that is different from release {_now['got']['since']['name']} is without a change." if _now["got"] and _now["got"]["since"] else "Nothing is different yet.")
            return {"CANCELLED"}
        return self.ask(context, 520)

    def draw(self, context):
        la = self.layout
        la.prop(self, "all")
        if len(self.rows) == ROWS:
            la.label(text=f"Only the first {ROWS} are listed.", icon="INFO")
        col = la.column()
        col.enabled = not self.all
        col = col.grid_flow(row_major=True, columns=1 if len(self.rows) <= 16 else 2 if len(self.rows) <= 40 else 3, align=True)
        for r in self.rows:
            col.prop(r, "on", text=r.text, translate=False)
        la.prop(self, "by")

    def execute(self, context):
        mine, left = self._sorted()
        on = {r.thing for r in self.rows if r.on}
        shown = {r.thing for r in self.rows}
        by = self.signed()

        def fill():
            if self.all:
                return changes.put(S.now, self.number, by)
            differ = changes.differences(S.now, changes.basis(S.now))
            if gone := [k for thing, keys in mine.items() if thing in shown for k in keys if thing not in on or k not in differ]:
                changes.put(S.now, self.number, by, gone, out=True)
            if new := [k for thing in on for k in (*mine.get(thing, []), *left.get(thing, [])) if k in differ]:
                changes.put(S.now, self.number, by, new)
            return changes.of(S.now.root, self.number)
        return _done(fill, lambda it: f"Change {self.number} has {len(_things(it['items']))} things in it.")


class ATLAS_OT_change_decide(Named, bpy.types.Operator):
    bl_idname, bl_label = "atlas.change_decide", "Decide about a change"
    number: IntProperty(options={"HIDDEN", "SKIP_SAVE"})
    what: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    seen: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    by: StringProperty(name="Your name")
    note: StringProperty(name="Note", description="Why. Needed to decline a change", options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return ASKED.get(props.what, ("", "Decide about a change"))[1]

    def invoke(self, context, event):
        try:
            self.seen = changes.mark(changes.of(S.now.root, self.number))
        except CommandError as e:
            S.say(str(e), True)
            return {"CANCELLED"}
        return self.ask(context, 560)

    def draw(self, context):
        from .panels import paragraphs
        la, wide = self.layout, 540 * context.preferences.system.ui_scale
        try:
            it = changes.of(S.now.root, self.number)
        except CommandError as e:
            return la.label(text=str(e), icon="ERROR")
        la.label(text=f"{ASKED[self.what][0]}: change {self.number}, {it['title']}", translate=False)
        paragraphs(la, context, it["why"], wide=wide)
        paragraphs(la, context, f"{changes.BUILT[it['built']]}." if it["built"] else "It doesn't say what happens to units already built.", "INFO", wide=wide)
        if it["items"]:
            _list(la, context, (x["text"] for x in it["items"].values()), paragraphs, wide=wide)
        else:
            paragraphs(la, context, "Nothing in the design is under it yet. Once something is, it has to be agreed to again.", "INFO", wide=wide)
        for k in ("by", "note"):
            la.prop(self, k)

    def execute(self, context):
        if self.what not in ASKED:
            return {"CANCELLED"}
        return _done(lambda: changes.decide(S.now.root, self.number, self.what, self.signed(), self.note, self.seen), lambda it: f"Change {self.number} is {'agreed to' if it['state'] == changes.AGREED else 'declined'}.")


CLASSES = [AtlasDifference, ATLAS_OT_change_new, ATLAS_OT_change_edit, ATLAS_OT_change_pick, ATLAS_OT_change_fill, ATLAS_OT_change_decide]


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
