"""Nothing is for the assistant alone: every command and tool has a form or a button, and a form loses nothing."""
import asyncio
import inspect
import json
import re
import tempfile
from pathlib import Path

import atlas
from atlas import byhand, jobs, pad
from atlas.agent import server
from atlas.byhand import BUTTONS, FORMS, INSIDE, MENUS, STEPS, THROUGH, Wrong, blank, filled, find, plain, readable, typed
from atlas.doc import COMMANDS, CommandError, Design
from atlas.mech import motion, part, surroundings, wired  # noqa: F401
from atlas.mech.part import FEATURES

byhand.everything()
UI = {f.name: f.read_text(encoding="utf-8") for f in (Path(atlas.__file__).parent / "ui").glob("*.py")}
ALL_UI = "\n".join(UI.values())
TOOLS = [t.name for t in asyncio.run(server.mcp.list_tools())]
FOR = "Add it to FORMS in atlas/byhand.py, so that a person can do it too."


def _params(fn):
    return {k: p for k, p in inspect.signature(fn).parameters.items() if k != "d"}


def _missing(commands) -> list[str]:
    """What a person can't do, or not all of."""
    out = []
    for name, fn in commands.items():
        f = FORMS.get(name)
        if name in THROUGH:
            continue
        if f is None:
            out.append(f"{name} has no form")
        elif lost := set(_params(fn)) ^ set(f.fields):
            out.append(f"the form of {name} differs in {', '.join(sorted(lost))}")
    return out


def test_every_command_has_a_form_with_all_its_inputs():
    assert len(COMMANDS) > 90
    assert not (wrong := _missing(COMMANDS)), f"{wrong}. {FOR}"
    assert not [f for f in FORMS if not f.startswith("atlas_") and f not in COMMANDS], "forms of commands that are gone"
    assert all(k in COMMANDS and t in FORMS for k, t in THROUGH.items())


def test_a_new_command_or_input_without_a_form_is_noticed():
    def set_sparkle(d, much: int):
        pass

    def set_name(d, name: str, loud: bool = False):
        pass
    assert _missing({"set_sparkle": set_sparkle}) == ["set_sparkle has no form"]
    assert _missing({"set_name": set_name}) == ["the form of set_name differs in loud"]


def test_no_module_with_commands_is_left_out():
    root = Path(atlas.__file__).parent
    for f in root.rglob("*.py"):
        for name in re.findall(r"^@command\b.*\n(?:@.*\n)*def (\w+)", f.read_text(encoding="utf-8"), re.M):
            assert name in COMMANDS, f"{name} in {f.name} isn't loaded by byhand.everything()"


def test_every_tool_has_a_form_or_a_button():
    assert len(TOOLS) > 50
    for t in TOOLS:
        assert (t in FORMS) + (t in BUTTONS) + (t in INSIDE) == 1, f"{t} needs one place where a person can do it. {FOR}"
    for t in [*BUTTONS, *INSIDE, *(f for f in FORMS if f.startswith("atlas_"))]:
        assert t in TOOLS, f"{t} isn't a tool any more"


def test_a_tools_form_has_its_inputs_and_what_they_usually_are():
    for t in TOOLS:
        if t not in FORMS:
            continue
        ps = _params(getattr(server, t))
        assert set(ps) == set(FORMS[t].fields), t
        assert {k for k, p in ps.items() if p.default is p.empty} == byhand.needed(FORMS[t]), t
        usual = byhand.TOOL_DEFAULTS.get(t, {})
        for k, p in ps.items():
            if p.default is not p.empty:
                assert usual[k] == p.default if k in usual else p.default in (None, "", False) or p.default in ([], {}, ()), f"{t} {k}"


def test_every_button_named_exists_and_is_somewhere():
    for op in {*BUTTONS.values(), "atlas.form", "atlas.find"}:
        assert re.search(rf'bl_idname.*"{re.escape(op)}"', ALL_UI), f"there is no {op}"
        assert len(re.findall(rf'"{re.escape(op)}"', ALL_UI)) > 1, f"{op} is on no menu or header"
    assert '"ATLAS_MT_tools"' in UI["panels.py"] and '"ATLAS_MT_more"' in UI["forms.py"]


def test_every_form_can_be_found():
    titles = [f.title for f in FORMS.values()]
    assert len({(f.menu, f.title) for f in FORMS.values()}) == len(titles)
    for f in FORMS.values():
        assert f.menu in MENUS and f.title and len(f.title) < 60, f.name
        assert f in find(f.title), f.name
        assert not re.search(r"atlas_|set_|add_|[_{}]", f.title), f"{f.name} is named for the assistant"
    assert find("friction")[0].name == "set_friction"


def test_every_step_and_drawing_command_can_be_reached():
    # A STEP file's own step comes from importing it.
    assert set(STEPS) == set(FEATURES) - {"step"}
    for name in pad.DOES:
        assert re.search(rf'"do": "{name}"', UI["pad.py"]), f"the Sketch tab can't {name}"


def _keys(form, *path):
    kind = FORMS[form].fields[path[0]].kind
    for p in path[1:]:
        kind = (getattr(kind, "item", kind)).fields[p].kind
    return set(kind.options)


def test_the_choices_are_the_ones_the_commands_take():
    from atlas import notebook
    from atlas.finder import PLACES
    from atlas.mech.commands import JOINTS
    assert _keys("add_joint", "type") == set(JOINTS)
    assert _keys("set_surroundings", "place") == set(surroundings.PLACES)
    assert _keys("set_surroundings", "medium") == set(surroundings.MEDIA)
    assert _keys("atlas_notes", "kind") == set(notebook.KINDS)
    assert set(FORMS["atlas_search"].fields["places"].kind.item.options) == set(PLACES)


def _trip(name, args):
    f = FORMS[name]
    return filled(f, typed(f, args))


def test_what_is_given_comes_back_from_the_form():
    lid = {"component": "lid", "face": {"dir": ">Z", "near": [1, 2.5, -3]}}
    for name, args in (
        ("add_feature", {"part": "lid", "feature": {"type": "hole", "face": {"dir": ">Z", "near": [1, 2, 3]}, "at": [[0, "=wall*2"]], "size": "M3", "kind": "tapped"}}),
        ("add_feature", {"part": "lid", "feature": {"id": "s", "type": "sketch", "plane": {"base": "XY", "offset": 4}, "shapes": [{"rect": [10, "=w"], "r": 2}, {"circle": 3, "at": [1, 1], "cut": True}]}, "after": "b"}),
        ("add_load_case", {"name": "push", "on": ["lid"], "supports": [{"at": ["lid.<Z", lid], "hold": "all"}, {"at": ["lid.a"], "hold": ["x", "z"]}, {"at": ["lid.b"], "move": [None, 1, None]}],
                           "loads": [{"on": [lid], "force": [0, 0, -5]}, {"on": ["lid.>X"], "force": 12, "steady": True}, {"on": ["lid.c"], "torque": [0, 0, 2]}, {"gravity": True}, {"temperature": 80, "from": 20}], "needs": {"safety": 2},
                           "options": {"mesh": "fine", "blocks": [{"cycles": 1000.0, "from": -1}]}}),
        ("atlas_motion", {"seconds": 2, "drive": {"arm": [[0, 0], [1, 90]], "wrist": "loose", "leg": {"follow": "30*sin(90*t)"}}, "throw": {"ball": {"speed": [1, 0, 2]}}, "inputs": {"SW1": [[0, "open"], [0.5, "closed"]]}, "damage": False}),
        ("atlas_simulate", {"seconds": 0.01, "drive": {"PS1": {"wave": "sine", "hz": 50, "low": -1, "high": 1}, "U1.EN": [[0, False], [0.001, True]]}, "show": ["OUT", "V(a, b)"]}),
        ("set_props", {"ref": "R1", "props": {"ohms": 4700.0, "part": "RC0805", "closed": False, "text": "12"}}),
        ("set_param", {"name": "wall", "value": "=t*2"}),
        ("define_device", {"type": "X1", "title": "X", "pins": [{"name": "V", "num": "1", "type": "power_in", "side": "left"}], "model": [["LOAD", "V", "G", "$amps", {"hz": 5}]]}),
        ("set_wire_path", {"wire": "W1", "through": ["lid.clip", {"component": "lid", "at": [1, 2, 3]}, [4, 5, 6]]}),
        ("set_board", {"size": [50, 30], "layers": 4, "pours": [{"net": "GND", "layer": "in1"}], "rules": {"track": 0.3}, "assembled": False}),
        ("atlas_faults", {"seconds": 1, "broken": [{"open": "W3", "from": 0.2}, {"short": ["U1.VCC", "U1.GND"]}, {"dip": "BT1", "volts": 3.0}], "expect": ["lowest('V(5V)') > 4.5"]}),
        ("set_code", {"ref": "U1", "files": {"main.ino": "void setup() {\n}\n"}})):
        assert byhand._lean(_trip(name, args)) == byhand._lean(args), (name, _trip(name, args))


def test_what_is_empty_is_left_out_unless_empty_means_something():
    assert _trip("add_component", {"part": "lid"}) == {"part": "lid"}
    assert _trip("set_param", {"name": "wall"}) == {"name": "wall", "value": None}
    assert _trip("bundle_wires", {"name": "b"}) == {"name": "b", "wires": []}
    assert filled(FORMS["atlas_camera"], {**blank(FORMS["atlas_camera"]), "on": "head", "at": ["0", "0", "5"], "facing": ["1", "0", "0"]}) == {"on": "head", "at": [0, 0, 5], "facing": [1, 0, 0]}


def _refused(name, **state):
    f = FORMS[name]
    try:
        filled(f, {**blank(f), **state})
    except Wrong as e:
        return str(e)
    raise AssertionError("it was taken")


def test_a_mistake_says_where_it_is():
    assert _refused("add_component") == "Part: fill this in"
    assert _refused("add_component", part="lid", at=["1", "x", "2"]) == "At: 'x' is not a number"
    assert _refused("add_component", part="lid", at=["1", "", "2"]) == "At: fill in all of X, Y, Z"
    assert _refused("place_parts", parts=[["U1", {"at": ["1", "q"], "rot": "", "side": ""}]]) == "Parts: U1: At: 'q' is not a number"
    assert "number 2" in _refused("atlas_motion", seconds="1", push=[{"on": "a", "force": ["1", "0", "0"], "from": "", "to": ""}, {"on": "", "force": ["1", "0", "0"], "from": "", "to": ""}])


def test_the_forms_design_something_for_real():
    d = Design(tempfile.mkdtemp())
    do = lambda what, /, **a: d.apply([{"do": what, **_trip(what, a)}], "you", FORMS[what].title)
    do("set_param", name="wall", value=3)
    do("add_part", name="plate", material="PETG", process="3D print", features=[{"id": "body", "type": "box", "size": [40, 20, "=wall"]}, {"id": "h", "type": "hole", "face": ">Z", "at": [[0, 0]], "size": "M3", "kind": "clearance"}])
    do("add_component", part="plate", ground=True)
    do("set_tolerance", of="plate", plus=.1)
    do("add_load_case", name="push", on=["plate"], supports=[{"at": "plate.<X", "hold": "all"}], loads=[{"on": "plate.>X", "force": [0, 0, -5]}], needs={"safety": 2})
    do("set_friction", a="PETG", b="steel", value=.3)
    do("add_symbol", type="R", at=[0, 0], ref="R1", props={"ohms": 220})
    do("mark_unused", pin="R1.1")
    do("add_assert", id="light", expect="mass('*') < 500")
    assert d.data["parts"]["plate"]["features"][0]["size"][2] == "=wall" and "push" in d.data["rules"]["load_cases"] and "light" in d.data["rules"]["asserts"]
    assert d.history(1)[0]["author"] == "you" and d.undo() and "light" not in d.data["rules"]["asserts"]


def test_there_is_something_to_suggest_for_every_name():
    d = Design(tempfile.mkdtemp())
    d.apply([{"do": "add_part", "name": "plate", "features": [{"id": "body", "type": "box", "size": [4, 2, 1]}]}, {"do": "add_component", "part": "plate", "id": "base"}, {"do": "add_symbol", "type": "R", "at": [0, 0], "ref": "R1"}])
    said = lambda of, more={}, **state: byhand.suggest(of, d.data, state, more)
    assert said("component") == ["base"] and said("feature", part="plate") == ["body"] and "R1" in said("symbol") and "base.>Z" in said("place", {"connectors": ["base.x"]})
    window = dict.fromkeys(re.findall(r'"(\w+)": lambda', re.search(r"MAKE = \{(.*?)\n\n", UI["forms.py"], re.S)[1]), ["x"])
    window |= {"props": lambda ref: ["ohms"], "rule_limits": lambda rule: ["least"], "pin": ["R1.1"], "connectors": ["base.x"]}
    none_here = {"datum", "geometric", "section", "cut", "fast", "supply", "switching", "bundle", "label", "track", "group", "joint", "dimension", "sketch", "fit", "contact", "goal", "code_test", "load_case", "assert", "own_device", "thing"}
    for f in FORMS.values():
        for x in f.fields.values():
            for of in _names(x.kind):
                got = said(of, window, part="plate", ref="R1", component="base")
                assert isinstance(got, list) and (got or of in none_here), f"{f.name}: nothing knows what {of!r} is"


def _names(kind):
    if of := getattr(kind, "of", ""):
        yield of
    for inner in (getattr(kind, "item", None), getattr(kind, "key", None), getattr(kind, "value", None) if isinstance(kind, byhand.Table) else None, *(f.kind for f in getattr(kind, "fields", {}).values()), *(getattr(kind, "options", {}).values() if isinstance(kind, byhand.Either) else ())):
        if isinstance(inner, byhand.Kind):
            yield from _names(inner)


def test_an_answer_reads_as_words():
    assert readable('{"unfinished": [], "tracks": 12, "nets": {"GND": {"volts": 0.0, "ok": true}}}') == "unfinished: none\ntracks: 12\nnets:\n  GND:\n    volts: 0\n    ok: yes"
    assert readable("Drawing: a.pdf") == "Drawing: a.pdf"
    assert plain("Run add_fit(...) or atlas_stack to see it") == 'Run "Watch a gap" or "How far can a gap drift?" to see it'
    assert plain("Let go of it (release), or (try) again", FORMS["atlas_motion"]) == 'Let go of it ("Let go of what is held still"), or (try) again'
    assert plain("the part add_ons") == "the part add_ons"


def test_a_person_can_run_any_tool_and_gets_its_picture():
    import time
    d = Design(tempfile.mkdtemp())
    d.apply([{"do": "add_part", "name": "plate", "features": [{"id": "body", "type": "box", "size": [40, 20, 3]}]}, {"do": "add_component", "part": "plate", "ground": True}])
    try:
        jobs.start(d.root, "atlas_drawing", {"part": "plate"})
        raise AssertionError("the assistant runs this itself")
    except CommandError:
        pass
    f = FORMS["atlas_drawing"]
    n = jobs.start(d.root, f.name, _trip(f.name, {"part": "plate"}), hand=True)
    end = time.time() + 90
    while (j := next(j for j in jobs.every(d.root) if j["id"] == n))["state"] == "working" and time.time() < end:
        time.sleep(.1)
    assert j["state"] == "done" and j["hand"] and j["told"], j
    assert j["pictures"] and Path(j["pictures"][0]).read_bytes()[:4] == b"\x89PNG"
    assert not jobs.news(d.root) and json.dumps(j)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
