"""The design as a script: nothing is lost, what is changed is checked like any command, and mistakes name their line."""
import copy
import json
import tempfile
from pathlib import Path

import atlas
from atlas import rules, script
from atlas.doc import EMPTY, CommandError, Design, _filled
from atlas.elec import board  # noqa: F401
from atlas.mech import commands  # noqa: F401

rules.all_rules()
EXAMPLES = Path(atlas.__file__).parent / "examples"
PIN = {"id": "peg", "type": "connector", "name": "peg", "origin": [0, 0, 3], "z": [0, 0, 1]}


def _new():
    d = Design(tempfile.mkdtemp())
    d.apply([{"do": "set_param", "name": "wall", "value": 2.5}, {"do": "set_param", "name": "long", "value": "=wall*8"},
             {"do": "add_part", "name": "plate", "features": [{"id": "body", "type": "box", "size": ["=long", 20, 3]}, PIN]},
             {"do": "add_part", "name": "cap", "features": [{"id": "body", "type": "box", "size": [5, 5, 3]}, {"id": "low", "type": "connector", "name": "low", "origin": [0, 0, 0], "z": [0, 0, -1]}]},
             {"do": "add_component", "part": "plate", "ground": True}, {"do": "add_component", "part": "cap"},
             {"do": "add_joint", "a": "plate.peg", "b": "cap.low", "id": "j"},
             {"do": "add_symbol", "type": "R", "at": [0, 0], "ref": "R1", "props": {"ohms": 220}}, {"do": "add_symbol", "type": "R", "at": [9, 0], "ref": "R2"},
             {"do": "connect", "a": "R1.2", "b": "R2.1", "id": "W1"}])
    return d


def _edit(d, *swaps, part=None):
    base = script.written(d.data, part)
    text = base
    for a, b in swaps:
        assert text.count(a) == 1, (a, text)
        text = text.replace(a, b)
    return script.save(d, text, base)


def _refused(d, *swaps, says, on, part=None):
    was, text = copy.deepcopy(d.data), script.written(d.data, part)
    for a, b in swaps:
        assert text.count(a) == 1, (a, text)
        text = text.replace(a, b)
    try:
        script.save(d, text, script.written(d.data, part))
    except script.ScriptError as e:
        assert says in str(e), str(e)
        assert on in text.splitlines()[e.line - 1], (e.line, text.splitlines()[e.line - 1], str(e))
    else:
        raise AssertionError("it was saved")
    assert d.data == was and json.loads(d.path.read_text(encoding="utf-8")) == was


def test_examples_come_back_the_same_and_pass_every_check():
    for f in sorted(EXAMPLES.glob("*/design.atlas.json")):
        data = _filled(json.loads(f.read_text(encoding="utf-8")))
        text = script.written(data)
        assert script.written(_filled(script.read(text).data)) == text, f
        out = script.checked({**copy.deepcopy(EMPTY), "rev": data["rev"]}, _filled({**script.read(text).data, "rev": data["rev"]}))
        for p in out["parts"].values():
            p["material"] = p.get("material", "").lower()
        for p in data["parts"].values():
            p["material"] = p.get("material", "").lower()
        assert out == data, f


def test_change_a_size_and_undo_it():
    d = _new()
    assert _edit(d, ("size=[long, 20, 3]", "size=[long+wall, 24, 3]"))
    f = d.data["parts"]["plate"]["features"][0]
    assert f["size"] == ["=long+wall", 24, 3]
    assert d.history()[0]["note"] == "Script: plate" and d.history()[0]["author"] == "you"
    d.undo()
    assert d.data["parts"]["plate"]["features"][0]["size"] == ["=long", 20, 3]


def test_nothing_changed_saves_nothing():
    d = _new()
    rev = d.data["rev"]
    assert not _edit(d) and d.data["rev"] == rev


def test_add_rows_with_and_without_names():
    d = _new()
    assert _edit(d, ("    peg = connector(", "    hole(face=\">Z\", at=[[5, 5]], size=\"M3\", kind=\"clearance\")\n    ease = fillet(edges=\"|Z\", r=1)\n    peg = connector("),
                 ("    j = rigid(", "    j = rigid("), ("    cap = place(\"cap\")", "    cap = place(\"cap\")\n    place(\"cap\", at=[40, 0, 0])"))
    assert [f["id"] for f in d.data["parts"]["plate"]["features"]] == ["body", "hole_1", "ease", "peg"]
    assert d.data["assembly"]["components"]["place_1"] == {"part": "cap", "at": [40, 0, 0]}


def test_values_are_read_as_their_commands_read_them():
    d = _new()
    assert _edit(d, ('"ohms": 220', '"ohms": "4k7"'))
    assert d.data["circuit"]["symbols"]["R1"]["props"]["ohms"] == 4700


def test_mistakes_name_their_line_and_save_nothing():
    d = _new()
    for swap, says, on in ((("wall = 2.5", "wall = = 2.5"), "can't be read", "= ="),
                           (("wall = 2.5", "wal = 2.5"), "there is no dimension wall", "wall"),
                           (("size=[long, 20, 3]", "size=[lon, 20, 3]"), "there is no dimension lon", "lon"),
                           (("size=[long, 20, 3]", "size=[long, 20, 3], rr=2"), "no rr", "rr=2"),
                           (("size=[long, 20, 3]", "size=[long, 20, 3], op=\"cutt\""), "op must be", "cutt"),
                           (("body = box(size=[long, 20, 3])", "body = bx(size=[long, 20, 3])"), "no step bx()", "bx("),
                           (('part("plate", title="plate", material="PETG"', 'part("plate", title="plate", material="cheese"'), "unknown material", "cheese"),
                           (('rigid("plate.peg", "cap.low")', 'rigid("plate.pegg", "cap.low")'), "pegg", "pegg"),
                           (('rigid("plate.peg", "cap.low")', 'rigged("plate.peg", "cap.low")'), "joint type", "rigged"),
                           (('rigid("plate.peg", "cap.low")', 'rigid("plate.peg", "cap.low", ofset=2)'), "ofset", "ofset"),
                           (('cap = place("cap")', 'cap = place("cup")'), "cup", "cup"),
                           (('wire("R1.2", "R2.1")', 'wire("R1.2", "R3.1")'), "R3", "R3"),
                           (('"ohms": 220', '"ohms": -5'), "ohms", "-5"),
                           (('symbol("R", at=[9, 0]', 'symbol("RR", at=[9, 0]'), "RR", "RR"),
                           (("with wires:", "with wire:"), "no section", "with wire:"),
                           (("    j = rigid(", "    import os\n    j = rigid("), "name = value", "import os"),
                           (("wall = 2.5", "wall = open(\"x\")"), "", "open")):
        _refused(d, swap, says=says, on=on)


def test_deleting_a_part_in_use_is_refused_and_an_unused_one_goes():
    d = _new()
    text = script.written(d.data)
    cap = text[text.index('with part("cap"'):text.index("with components:")]
    _refused(d, (cap, ""), says="isn't there", on='cap = place("cap")')
    assert _edit(d, (cap, ""), ('    cap = place("cap")\n', ""), ('\nwith joints:\n    j = rigid("plate.peg", "cap.low")\n', ""))
    assert list(d.data["parts"]) == ["plate"] and not d.data["assembly"]["joints"]


def test_changes_made_meanwhile_are_kept():
    d = _new()
    base = script.written(d.data)
    d.apply([{"do": "set_param", "name": "gap", "value": 0.3}, {"do": "set_props", "ref": "R2", "props": {"ohms": 1000}}], author="assistant")
    assert script.save(d, base.replace("size=[5, 5, 3]", "size=[6, 6, 3]"), base)
    assert d.data["params"]["gap"] == 0.3 and d.data["circuit"]["symbols"]["R2"]["props"]["ohms"] == 1000
    assert d.data["parts"]["cap"]["features"][0]["size"] == [6, 6, 3]


def test_the_same_thing_changed_twice_is_not_overwritten():
    d = _new()
    base = script.written(d.data)
    d.apply({"do": "set_param", "name": "wall", "value": 3}, author="assistant")
    try:
        script.save(d, base.replace("wall = 2.5", "wall = 4"), base)
    except script.ScriptError as e:
        assert "while you were editing" in str(e) and e.line
    else:
        raise AssertionError("it overwrote the other change")
    assert d.data["params"]["wall"] == 3


def test_one_part_alone():
    d = _new()
    text = script.written(d.data, "cap")
    assert "plate" not in text and "wall" in text and "joints" not in text
    assert _edit(d, ("size=[5, 5, 3]", "size=[wall*3, 5, 3]"), part="cap")
    assert d.data["parts"]["cap"]["features"][0]["size"][0] == "=wall*3" and "plate" in d.data["parts"] and d.data["assembly"]["joints"]


def test_one_part_of_every_example():
    for f in sorted(EXAMPLES.glob("*/design.atlas.json")):
        d = Design(tempfile.mkdtemp())
        d.path.write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        d.reload()
        for name in [k for k, p in d.data["parts"].items() if "library" not in p]:
            was = copy.deepcopy(d.data)
            base = script.written(d.data, name)
            assert script.save(d, base.replace('title="', 'title="New ', 1), base), (f, name)
            now = copy.deepcopy(d.data)
            for x in (was, now):
                x.pop("rev"), x["parts"].pop(name)
            assert now == was, (f, name)


def test_comments_stay_with_their_line():
    d = _new()
    assert _edit(d, ("    wall = 2.5", "    # printed twice, 2.5 held\n    wall = 2.5"), ('    j = rigid("plate.peg", "cap.low")', '    j = rigid("plate.peg", "cap.low")  # glue'))
    text = script.written(d.data).splitlines()
    assert text[text.index("    wall = 2.5") - 1] == "    # printed twice, 2.5 held"
    assert text[text.index('    j = rigid("plate.peg", "cap.low")') - 1] == "    # glue"
    assert "# glue" not in script.written(d.data, "cap") and "2.5 held" in script.written(d.data, "cap")


def test_a_renamed_symbol_keeps_its_program():
    d = Design(tempfile.mkdtemp())
    d.apply([{"do": "add_symbol", "type": "ARDUINO_UNO", "at": [0, 0], "ref": "U1"}, {"do": "set_code", "ref": "U1", "files": {"main.ino": "void setup() {}\nvoid loop() {}\n"}}])
    assert _edit(d, ("    U1 = symbol(", "    U7 = symbol("))
    assert list(d.data["code"]) == ["U7"]
    assert _edit(d, (next(x for x in script.written(d.data).splitlines(True) if "U7 = symbol(" in x), "    pass\n"))
    assert "code" not in d.data


def test_every_command_that_changes_a_design_shows_in_the_script():
    d = _new()
    d.apply([{"do": "group", "name": "Left arm", "members": ["cap"]}, {"do": "set_surroundings", "wind": [1, 0, 0]}, {"do": "set_friction", "a": "steel", "b": "nylon", "value": 0.3},
             {"do": "set_tolerance", "of": "=wall", "plus": 0.1}, {"do": "add_fit", "id": "snug", "a": "plate.peg", "b": "cap.low", "least": -1}, {"do": "waive", "finding": "M05:cap+plate", "reason": "glued"},
             {"do": "add_load_case", "name": "push", "on": ["plate"], "supports": [{"at": "plate.<X", "hold": "all"}], "loads": [{"on": "plate.>X", "force": [0, 0, -5]}], "needs": {"safety": 2}},
             {"do": "set_board", "size": [40, 30]}, {"do": "place_part", "ref": "R1", "at": [10, 10]}, {"do": "set_physics", "id": "cap", "drag": 0.5}])
    data = _filled({**script.read(script.written(d.data)).data, "rev": d.data["rev"]})
    data["pcb"] |= {"tracks": {}, "vias": {}}
    assert data == d.data
    old = {**copy.deepcopy(EMPTY), "rev": d.data["rev"]}
    assert script.checked(old, data, d.root) == d.data


def test_a_symbol_without_its_usual_values_can_go():
    d = _new()
    for k in ("rot", "mirror"):
        del d.data["circuit"]["symbols"]["R2"][k]
    d._write()
    text = script.written(d.data)
    gone = [x for x in text.splitlines(True) if "R2 = " in x or "W1 = " in x or x == "with wires:\n"]
    assert _edit(d, *((x, "") for x in gone)) and list(d.data["circuit"]["symbols"]) == ["R1"] and not d.data["circuit"]["wires"]


def test_the_first_track_of_a_board():
    d = _new()
    d.apply([{"do": "set_board", "size": [40, 30]}, {"do": "place_part", "ref": "R1", "at": [10, 10]}, {"do": "place_part", "ref": "R2", "at": [25, 10]}])
    base = script.written(d.data)
    assert script.save(d, base + '\nwith board.tracks:\n    track("R1.2", layer="top", w=0.5, pts=[[12, 10], [23, 10]])\n', base)
    (id, t), = d.data["pcb"]["tracks"].items()
    assert id == "T1" and t["net"] == "N-R1.2" and t["w"] == 0.5
    assert _edit(d, ('with board.tracks:\n    T1 = track("N-R1.2", layer="top", w=0.5, pts=[[12, 10], [23, 10]])\n', ""))
    assert d.data["pcb"]["tracks"] == {} and list(d.data["pcb"]["placement"]) == ["R1", "R2"]


def test_a_refusal_is_a_command_error():
    assert issubclass(script.ScriptError, CommandError)


def _inserted(d, line, what, *swaps, part=None):
    base = script.written(d.data, part)
    text, at = script.insert(base, line, what)
    for a, b in swaps:
        assert a in text, (a, text)
        text = text.replace(a, b)
    assert script.save(d, text, base), what
    return text.splitlines()[at - 1]


def test_every_step_in_the_insert_menu_makes_something():
    from atlas.mech.model import part_built
    from atlas.mech.part import FEATURES
    assert set(script.STEPS) | {"sketch", "step"} == set(FEATURES), "a kind of step can't be put in by hand"
    for what in script.STEPS:
        d = Design(tempfile.mkdtemp())
        d.apply({"do": "add_part", "name": "plate", "features": [{"id": "body", "type": "box", "size": [30, 30, 8]}, {"id": "peg", "type": "cylinder", "d": 4, "h": 12, "at": [8, 8, 0]}]})
        text = script.written(d.data)
        row = next(i for i, x in enumerate(text.splitlines(), 1) if "peg = " in x)
        _inserted(d, row, what)
        assert len(d.data["parts"]["plate"]["features"]) > 2 and part_built(d.data, d.params, "plate").solid.volume > 0, what
        script.read(script.insert(script.written(d.data), row, what)[0])     # again, so names it makes up don't clash


def test_a_step_goes_after_the_one_the_cursor_is_on():
    d = _new()
    text = script.written(d.data)
    row = next(i for i, x in enumerate(text.splitlines(), 1) if "size=[5, 5, 3]" in x)
    assert "hole(" in _inserted(d, row, "hole")
    assert [f["type"] for f in d.data["parts"]["cap"]["features"]] == ["box", "hole", "connector"]
    try:
        script.insert(script.written(d.data), 1, "hole")
    except script.ScriptError as e:
        assert "cursor" in str(e)
    else:
        raise AssertionError("it guessed a part")
    assert "fillet(" in _inserted(d, 1, "fillet", part="plate")


def test_every_line_in_the_insert_menu_can_be_saved():
    fix = {"Rigid joint": [('"base.top", "lid.under"', '"plate.peg", "third.low"')], "Hinge": [('"base.pin", "arm.eye"', '"plate.peg", "third.low"')],
           "Slide": [('"rail.start", "sled.under"', '"plate.peg", "third.low"')], "Screw": None, "Group": [('"arm", "hand"', '"cap", "third"')], "Code test": [("SW1 = closed\n", ""), ("A1.D9 = high", "V(R1.1) < 1 V")],
           "Wire": [('wire("R1.1", "R2.1")', 'wire("R1.1", "R2.2")')], "Fit": [("base.rim", "plate.peg"), ("lid.under", "cap.low"), ("least=0.1", "least=-1")], "Meant contact": [('"hook"', '"plate"'), ('"catch"', '"cap"')],
           "Load case": [("lid.under", "cap.low"), ('"lid.>Z"', '"cap.>Z"'), ('on=["lid"]', 'on=["cap"]')]}
    for what in ("Part", *script.LINES):
        d = _new()
        d.apply({"do": "add_component", "part": "cap", "id": "third"})
        swaps = fix.get(what, [])
        if swaps is None:
            script.read(script.insert(script.written(d.data), 1, what)[0])
            continue
        _inserted(d, 1, what, *swaps)


def test_when_the_last_change_was_made():
    d = _new()
    assert d.when(True) is None
    before = d.when(False)
    d.apply({"do": "set_param", "name": "wall", "value": 3})
    last = d.when(False)
    assert last >= before
    d.undo()
    assert d.when(True) == last and d.when(False) == before
