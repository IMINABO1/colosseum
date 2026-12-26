"""STEP files as parts, against shapes made with the kernel alone and volumes worked out by hand."""
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas import export  # noqa: E402
from atlas.doc import CommandError, Design  # noqa: E402
from atlas.mech import commands, step_in  # noqa: E402,F401
from atlas.mech.model import Model, _mat  # noqa: E402
from atlas.rules import check  # noqa: E402

from build123d import Box, Color, Compound, Cone, Cylinder, Face, Location, Pos, Rectangle, export_step, extrude  # noqa: E402

PI = math.pi


def near(got, want, tol=1e-6):
    assert abs(got - want) <= tol * max(1, abs(want)), f"got {got}, want {want}"


def fails(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), str(e)
        return
    raise AssertionError(f"should have failed with {words!r}")


def folder() -> Path:
    return Path(tempfile.mkdtemp())


def bracket():
    """60 × 40 × 10 on z = 0 to 10: a hole through at (-20, 0), a counterbored one at (0, 0), a countersunk one at (20, 0), a blind Ø2.5 one at (0, 14), and a Ø8 × 6 pin at (0, -13)."""
    s = Pos(0, 0, 5) * Box(60, 40, 10)
    s -= Pos(-20, 0, 5) * Cylinder(3, 10)
    s -= Pos(0, 0, 5) * Cylinder(2, 10) + Pos(0, 0, 8) * Cylinder(4, 4)
    s -= Pos(20, 0, 5) * Cylinder(2, 10) + Pos(0, 0, 0) * Pos(20, 0, 9) * Cone(2, 4, 2)
    s -= Pos(0, 14, 7) * Cylinder(1.25, 6)
    return s + Pos(0, -13, 13) * Cylinder(4, 6)


VOLUME = 60 * 40 * 10 - PI * 9 * 10 - (PI * 4 * 6 + PI * 16 * 4) - (PI * 4 * 8 + PI * 2 / 3 * (4 + 8 + 16)) - PI * 1.25 ** 2 * 6 + PI * 16 * 6


def write(shape, name="bracket.step", root=None) -> Path:
    f = (root or folder()) / name
    export_step(shape, f)
    return f


def in_inches(f: Path) -> Path:
    """The same numbers, with the file saying that they are inches."""
    text = f.read_text()
    unit = re.search(r"#(\d+) = \( LENGTH_UNIT\(\) NAMED_UNIT\(\*\) SI_UNIT\(\.MILLI\.,\.METRE\.\) \);", text)
    n = max(int(k) for k in re.findall(r"^#(\d+)", text, re.M))
    text = text.replace(unit[0], f"""#{unit[1]} = ( CONVERSION_BASED_UNIT('INCH',#{n + 2}) LENGTH_UNIT() NAMED_UNIT(#{n + 1}) );
#{n + 1} = DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);
#{n + 2} = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#{n + 3});
#{n + 3} = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );""")
    out = f.with_name("inch.step")
    out.write_text(text)
    return out


def test_one_solid_with_its_holes():
    d = Design(folder())
    got, notes = step_in.add(d, write(bracket()), material="6061")
    assert got == ["bracket"], got
    m = Model.of(d)
    b = m.components["bracket"].built
    near(b.solid.volume, VOLUME)
    kept = d.data["parts"]["bracket"]["features"][0]
    assert kept["size"] == [60, 40, 16] and kept["file"] == "bracket.step" and abs(kept["volume"] - VOLUME) < 1e-3
    near(m.components["bracket"].mass, VOLUME * 2.70 / 1000, .02)
    cons = {k: (c.kind, round(c.d, 6), round(c.depth, 6), c.through, tuple(round(v, 6) + 0.0 for v in c.loc.position)) for k, c in b.connectors.items()}
    by_place = {v[4]: v for v in cons.values()}
    assert by_place[-20, 0, 10] == ("hole", 6, 10, True, (-20, 0, 10)), cons
    assert by_place[0, 0, 10] == ("hole", 4, 10, True, (0, 0, 10)), cons
    assert by_place[20, 0, 10] == ("hole", 4, 10, True, (20, 0, 10)), cons
    assert by_place[0, 14, 10] == ("hole", 2.5, 6, False, (0, 14, 10)), cons
    assert by_place[0, -13, 16] == ("shaft", 8, 6, False, (0, -13, 16)), cons
    assert len([c for c in cons if c.endswith(".back")]) == 3, cons
    holes, _ = step_in.rounds(b.solid)
    assert [h.bore for h in holes if h.bore] == [(8.0, 4.0)] and [tuple(round(v, 6) for v in h.sink) for h in holes if h.sink] == [(8.0, 90.0)], holes
    middle = next(c for c in b.connectors.values() if abs(c.seat - 4) < 1e-9)
    assert abs(middle.loc.position.X) < 1e-9, "a screw head sits at the bottom of the counterbore"


def test_inches():
    f = write(Pos(0, 0, .5) * Box(2, 1, 1) - Pos(0, 0, .5) * Cylinder(.25, 1))
    want = 2 - PI / 16
    d, e = Design(folder()), Design(folder())
    step_in.add(d, f)
    _, notes = step_in.add(e, in_inches(f))
    near(Model.of(d).components["bracket"].built.solid.volume, want)
    near(Model.of(e).components["inch"].built.solid.volume, want * 25.4 ** 3)
    assert any("inch" in n for n in notes), notes
    near(next(c.d for c in Model.of(e).components["inch"].built.connectors.values()), 12.7)


def machine():
    plate, pin = Box(80, 50, 6), Cylinder(4, 30) - Pos(3, 0, 14) * Box(10, 10, 2)
    plate.label, plate.color = "Base plate", Color(.2, .4, .8)
    places = [Location((30, 15, 18)), Location((-30, 15, 18), (0, 0, 90)), Location((0, -40, 20), (90, 0, 30))]
    pins = []
    for at in places:
        p = at * pin
        p.label = "Pin 4"
        pins.append(p)
    inner = Compound(label="Pins", children=pins)
    return Compound(label="Machine", children=[plate, Location((5, 6, 7), (0, 30, 0)) * inner]), plate, pin, [Location((5, 6, 7), (0, 30, 0)) * at for at in places]


def test_assembly_keeps_parts_places_names_and_colours():
    whole, plate, pin, places = machine()
    d = Design(folder())
    got, _ = step_in.add(d, write(whole, "machine.step"))
    assert set(d.data["parts"]) == {"Base_plate", "Pin_4"} and len(got) == 4 and len(d.data["solids"]) == 2, d.data["parts"].keys()
    assert all(abs(a - b) < .02 for a, b in zip(d.data["parts"]["Base_plate"]["color"], (.2, .4, .8))), d.data["parts"]["Base_plate"]
    m = Model.of(d)
    assert not m.joint_errors and all(c.placed for c in m.components.values())
    assert [c for c, v in d.data["assembly"]["components"].items() if v.get("ground")] == ["Base_plate"]
    for want in places:
        assert min(np.abs(_mat(m.components[c].loc) - _mat(want)).max() for c in got if c != "Base_plate") < 1e-6
    near(sum(c.shape.volume for c in m.components.values()), 80 * 50 * 6 + 3 * pin.volume)
    near(pin.volume, PI * 16 * 30 - 2 * (PI * 8 + (2 * math.sqrt(12) + 16 * math.asin(.5))) , 1e-6)
    assert d.data["assembly"]["groups"] == {"machine": got}


def test_same_solid_written_twice_is_one_part():
    a, b = Box(10, 6, 4), extrude(Pos(30, 5, -2) * Rectangle(10, 6), 4)
    mirrored = Pos(60, 0, 0) * (Box(10, 6, 4) - Pos(4, 2, 0) * Box(4, 4, 4))
    other = Pos(90, 0, 0) * (Box(10, 6, 4) - Pos(-4, 2, 0) * Box(4, 4, 4))
    d = Design(folder())
    got, _ = step_in.add(d, write(Compound(children=[a, b, mirrored, other]), "four.step"))
    assert len(got) == 4 and len(d.data["parts"]) == 3, "a mirrored part isn't the same part"


def test_works_with_the_rest():
    root = folder()
    d = Design(root)
    step_in.add(d, write(bracket(), root=root), material="6061")
    hole = next(k for k, c in Model.of(d).components["bracket"].built.connectors.items() if c.d == 2.5)
    d.apply({"do": "add_feature", "part": "bracket", "feature": {"id": "tapped", "type": "holes", "d": 2.5, "thread": "M3"}})
    d.apply({"do": "add_feature", "part": "bracket", "feature": {"id": "mine", "type": "connector", "name": "mine", "hole": [-20, 0, 10]}})
    m = Model.of(d)
    c = m.components["bracket"].connector("mine")
    assert c.kind == "hole" and abs(c.d - 6) < 1e-9 and abs(abs(c.loc.position.X) - 20) < 1e-9
    d.apply([{"do": "add_part", "name": "lid", "features": [{"id": "p", "type": "box", "size": [12, 12, 3]}, {"id": "h", "type": "hole", "size": 3.4}, {"id": "under", "type": "connector", "name": "under", "face": "<Z"}]},
             {"do": "add_component", "part": "lid"}, {"do": "add_joint", "a": f"bracket.{hole}", "b": "lid.under"},
             {"do": "add_bought_part", "name": "m3", "library": "screw", "params": {"size": "M3", "length": 8}}, {"do": "add_component", "part": "m3", "id": "s"},
             {"do": "add_fastener", "screw": "s", "through": ["lid.h.1"], "into": "bracket.tapped.1"}])
    found = check(d, ["mech"]).errors
    assert not found, [f.message for f in found]
    d.apply({"do": "set_joint", "id": next(k for k, j in d.data["assembly"]["joints"].items() if j["type"] == "rigid"), "changes": {"offset": -1}})
    assert "M01" in {f.rule for f in check(d, ["mech"]).errors}
    d.undo()
    out = folder()
    export.step(d, out)
    from build123d import import_step
    near(import_step(out / "assembly.step").volume, sum(c.shape.volume for c in Model.of(d).components.values()), 1e-5)


def test_falls_and_is_drawn_like_any_part():
    from atlas.draw.model_image import render_model
    from atlas.mech.motion import simulate
    d = Design(folder())
    step_in.add(d, write(bracket()))
    d.apply([{"do": "move_component", "id": "bracket", "ground": False}, {"do": "set_surroundings", "medium": "vacuum", "floor": False}])
    z = simulate(d.data, d.params, .5, ["z(bracket)"])["traces"][0]["y"]
    assert abs(z[0] - z[-1] - 9.80665 / 8) < 2e-3, z[0] - z[-1]
    png = folder() / "a.png"
    render_model(d, png)
    from PIL import Image
    assert len(Image.open(png).convert("RGB").getcolors(1 << 24)) > 20


def test_undo_versions_and_moving_the_folder():
    root = folder()
    f = write(bracket(), root=folder())
    d = Design(root)
    step_in.add(d, f)
    d.apply([{"do": "delete_component", "id": "bracket"}, {"do": "delete_part", "name": "bracket"}])
    assert "solids" not in d.data, "a solid nothing uses is dropped"
    d.undo()
    near(Model.of(d).components["bracket"].built.solid.volume, VOLUME)
    d.redo()
    assert not d.data["parts"]
    d.undo()
    f.unlink()
    copy = folder() / "elsewhere"
    shutil.copytree(root, copy)
    near(Model.of(Design(copy)).components["bracket"].built.solid.volume, VOLUME)
    d.undo()
    assert not d.data["parts"] and "solids" not in d.data
    near(Model.of(Design.from_data(Design(copy).data)).components["bracket"].built.solid.volume, VOLUME)


def test_only_some_parts_and_twice_the_same_file():
    whole, *_ = machine()
    f = write(whole, "machine.step")
    d = Design(folder())
    got, _ = step_in.add(d, f, only=["pin*"])
    assert len(got) == 3 and set(d.data["parts"]) == {"Pin_4"}
    fails("it holds Base plate, Pin 4", step_in.add, d, f, only=["wheel"])
    again, notes = step_in.add(d, f)
    assert len(d.data["solids"]) == 2 and "Pin_4_2" in d.data["parts"] and not Model.of(d).joint_errors
    assert sum(bool(c.get("ground")) for c in d.data["assembly"]["components"].values()) == 1 and any("isn't joined to your design yet" in n for n in notes), notes


def test_what_cannot_be_used_is_said():
    root, d = folder(), Design(folder())
    fails("there is no file", step_in.add, d, root / "no.step")
    (root / "a.stl").write_text("solid")
    fails("isn't a STEP file", step_in.add, d, root / "a.stl")
    (root / "bad.step").write_text("hello")
    fails("can't be read", step_in.add, d, root / "bad.step")
    fails("holds no solid", step_in.add, d, write(Face.make_rect(10, 10), "flat.step", root))
    was, step_in.MOST = step_in.MOST, 1000
    try:
        fails("too detailed", step_in.add, d, write(bracket(), root=root))
    finally:
        step_in.MOST = was
    assert not d.data["parts"], "nothing is changed when it fails"
    step_in.add(d, write(bracket(), root=root))
    key = next(iter(d.data["solids"]))
    d.data["solids"][key] = "AAAA"
    d.data["params"]["other"] = 1
    assert "damaged" in str(Model(d.data, d.params).part_errors["bracket"])
    del d.data["solids"]
    assert "missing" in str(Model(d.data, d.params).part_errors["bracket"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            fn()
            print("ok", name, flush=True)
