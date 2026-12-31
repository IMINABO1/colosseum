"""Sections and geometric tolerances: what a cut shows against the solid itself, and that a drawing asks for what was asked, or says why not."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas import script  # noqa: E402
from atlas.doc import EMPTY, CommandError, Design  # noqa: E402
from atlas.draw import frames, section, sheet  # noqa: E402
from atlas.mech import commands, gdt, stack  # noqa: E402,F401
from atlas.mech.model import part_built  # noqa: E402
from atlas.mech.step_in import rounds  # noqa: E402
from atlas.rules import check  # noqa: E402


def f(id, type, **k):
    return {"id": id, "type": type, **k}


def design(**parts):
    d = Design.from_data(EMPTY)
    for name, features in parts.items():
        d._one({"do": "add_part", "name": name, "material": "6061", "process": "CNC", "features": features}, 0)
    return d


def do(d, what, part="p", **k):
    return d._one({"do": what, "part": part, **k}, 0)


def refused(said, d, what, **k):
    try:
        do(d, what, **k)
    except CommandError as e:
        assert said in str(e), str(e)
        return
    raise AssertionError(f"it was taken; expected {said!r}")


def words(page) -> list[str]:
    return [o.text for o in page.ops if o.kind == "text"]


PLATE = [f("a", "box", size=[60, 40, 10]), f("h", "hole", at=[[20, 10], [-20, 10], [-20, -10], [20, -10]], size=5)]
TRAY = [f("a", "box", size=[60, 40, 20]), f("s", "shell", open=">Z", wall=2.4)]
VOID = [f("a", "box", size=[40, 40, 40]), f("v", "box", size=[20, 20, 20], at=[0, 0, 10], op="cut")]


def cut_of(d, across, at, flip=False, part="p"):
    solid = part_built(d.data, d.params, part).solid
    c = section.Cut("A", "XYZ".index(across), at, section.seen(across, flip, False))
    rest, faces = section.halves(solid, c)
    return solid, c, rest, faces


def test_a_cut_shows_the_material_that_is_there():
    d = design(p=TRAY, v=VOID)
    for part, across, at, area in (("p", "Y", 0, 2 * 2.4 * 20 + 55.2 * 2.4), ("p", "X", 0, 2 * 2.4 * 20 + 35.2 * 2.4), ("p", "Z", 10, 60 * 40 - 55.2 * 35.2), ("v", "Y", 0, 40 * 40 - 20 * 20)):
        solid, c, rest, faces = cut_of(d, across, at, part=part)
        assert abs(sum(q.area for q in faces) - area) < 1e-4, (part, across)
        v = sheet.look(rest, c.name)
        rows = [r for q in faces for r in section.outline(v, q)]
        lines = section.hatch(rows, .5)
        assert abs(sum(math.dist(a, b) for a, b in lines) * .5 / area - 1) < .03, "the hatching covers the cut and nothing else"


def test_a_post_that_just_touches_a_wall_is_hatched_with_it():
    d = design(p=[*TRAY, f("post", "cylinder", d=6, h=17.6, at=[-24.6, 0, 2.4]), f("h", "hole", size=2, depth=10, at=[-24.6, 0], on=">Z")])
    solid, c, rest, faces = cut_of(d, "Y", 0)
    v, area = sheet.look(rest, c.name), sum(q.area for q in faces)
    assert any(section.outline(v, q, inside=True) for q in faces), "the post touches the wall in one line"
    lines = section.hatch([r for q in faces for r in section.outline(v, q)], .1)
    assert abs(sum(math.dist(a, b) for a, b in lines) * .1 / area - 1) < .03


def test_a_cut_takes_away_the_side_the_eye_is_on():
    # A low pin in front and a high one behind. Seen from the front only the high one is left, and from the back only the low one.
    d = design(p=[f("a", "box", size=[40, 40, 5]), f("low", "cylinder", d=4, h=10, at=[0, -15, 5]), f("high", "cylinder", d=4, h=20, at=[0, 15, 5])])
    for flip, tall in ((False, 25), (True, 15)):
        _, c, rest, _ = cut_of(d, "Y", 0, flip)
        assert abs(sheet.look(rest, c.name).box[3] - tall) < 1e-6, flip
    # The arrows on the top view point away from the eye: up the paper when seen from the front.
    for flip, up in ((False, 1), (True, -1)):
        do(d, "add_section", id="S", across="Y", at=0, flip=flip)
        page = sheet.draw(d, "p")[0]
        tips = [o.pts for o in page.ops if o.kind == "poly" and o.color and len(o.pts) == 3 and abs(math.dist(o.pts[0], ((o.pts[1][0] + o.pts[2][0]) / 2, (o.pts[1][1] + o.pts[2][1]) / 2)) - 2.8) < 1e-6]
        assert len(tips) == 2 and all((t[0][1] - t[1][1]) * up > 2 for t in tips), flip


def test_a_cut_along_a_face_shows_only_what_was_cut():
    # The step's side lies at x = 0. Only the low half goes on in front of the cut.
    d = design(p=[f("a", "box", size=[40, 20, 5]), f("b", "box", size=[20, 20, 10], at=[10, 0, 5])])
    for flip in (False, True):
        _, _, _, faces = cut_of(d, "X", 0, flip)
        assert abs(sum(q.area for q in faces) - 100) < 1e-4


def test_a_cut_that_leaves_several_pieces_is_drawn():
    # A bar with two blocks under it, cut just below the bar: what is left are the blocks.
    d = design(p=[f("bar", "box", size=[60, 10, 4], at=[0, 0, 10]), f("a", "box", size=[8, 10, 10], at=[-20, 0, 0]), f("b", "box", size=[8, 10, 10], at=[20, 0, 0])])
    _, _, rest, faces = cut_of(d, "Z", 5)
    assert len(rest.solids()) == 2 and abs(sum(q.area for q in faces) - 160) < 1e-6
    d._one({"do": "add_section", "part": "p", "across": "Z", "at": 5}, 0)
    assert len(sheet.draw(d, "p")) == 2


def test_marks_and_sizes_keep_apart_with_cuts_through_the_middle():
    from test_sheet import boxes
    d = design(p=[f("a", "box", size=[70, 44, 60])], rod=[f("a", "cylinder", d=8, h=180)])
    for part in ("p", "rod"):
        for across in "XYZ":
            d._one({"do": "add_section", "part": part, "across": across}, 0)
        s = sheet.draw(d, part)[0]
        said = boxes(s)
        for i, (words, a) in enumerate(said):
            assert not any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3] for _, b in said[:i]), (part, words)
            assert not any(sheet._crosses(p, q, a) for o in s.ops if o.kind == "line" and o.w >= .3 for p, q in zip(o.pts, o.pts[1:])), (part, words)


def test_a_drawing_gets_a_section_only_when_something_is_hidden():
    d = design(tray=TRAY, void=VOID, plate=PLATE, sunk=[f("a", "box", size=[30, 30, 8]), f("h", "hole", size="M4", kind="counterbore")],
               cup=[f("a", "cylinder", d=40, h=50), f("h", "hole", size=34, depth=46)], angle=[f("a", "box", size=[60, 40, 5]), f("b", "box", size=[5, 40, 35], at=[-27.5, 0, 5])])
    assert {k: len(sheet.draw(d, k)) for k in d.data["parts"]} == {"tray": 2, "void": 2, "plate": 1, "sunk": 2, "cup": 2, "angle": 1}
    page = sheet.draw(d, "tray")
    assert "A-A" in words(page[1]) and words(page[0]).count("A") == 2 and "Sheet 1 of 2" in words(page[0]) and "(2.4)" in words(page[1])
    do(d, "remove_section", "tray")
    assert len(sheet.draw(d, "tray")) == 1
    do(d, "remove_section", "tray", automatic=True)
    assert len(sheet.draw(d, "tray")) == 2 and "drawing" not in d.data["parts"]["tray"]


def test_sections_are_where_they_were_asked():
    d = design(p=PLATE)
    assert do(d, "add_section", across="Y", at="h.1") == "A" and do(d, "add_section", across="X", at=-3.5) == "B"
    built, spec = part_built(d.data, d.params, "p"), d.data["parts"]["p"]
    assert [gdt.place(built, spec, d.params, r) for r in spec["drawing"]["sections"].values()] == [10, -3.5]
    for _ in range(4):
        do(d, "add_section", across="Z", at=5)
    pages = sheet.draw(d, "p")
    assert len(pages) == 3 and [w for p in pages[1:] for w in words(p) if len(w) == 3 and w[0] == w[2] and w[1] == "-"] == ["A-A", "B-B", "C-C", "D-D", "E-E", "F-F"]
    refused("outside the part", d, "add_section", across="Y", at=20)
    refused("cut across another axis", d, "add_section", across="Z", at="h.1")
    refused("across must be", d, "add_section", across="W")
    refused("one capital letter", d, "add_section", id="I")
    d.data["params"]["y"] = 4
    do(d, "add_section", id="A", across="Y", at="=y*2")
    assert gdt.place(built, spec, d.params, spec["drawing"]["sections"]["A"]) == 8


def plate():
    d = design(p=PLATE)
    for k, of in (("A", "<Z"), ("B", "<X"), ("C", "<Y")):
        do(d, "set_datum", id=k, of=of)
    return d


def test_a_position_is_counted_from_its_datums_in_boxes():
    def row(d):
        page = sheet.draw(d, "p")[0]
        boxed = [o.pts for o in page.ops if o.kind == "line" and len(o.pts) == 5 and o.w == .2]
        inside = lambda p: any(min(x for x, _ in q) < p[0] < max(x for x, _ in q) and min(y for _, y in q) < p[1] < max(y for _, y in q) for q in boxed)
        # A text up the paper starts at its lower end, and one across at its left, both in the box.
        return sorted(o.text for o in page.ops if o.kind == "text" and inside((o.pts[0][0] + .1 * (not o.rot), o.pts[0][1] + .1 * bool(o.rot))))
    d = plate()
    assert row(d) == []
    do(d, "add_geometric_tolerance", id="place", kind="position", of="h", mm=.2, datums=["A", "B", "C"])
    assert row(d) == ["10", "10", "30", "50"]       # x = ±20 is 10 and 50 from the left edge at -30; y = ±10 is 10 and 30 from the lower one
    do(d, "set_datum", id="B", of="h.1")
    assert row(d) == ["20", "40"]           # from the hole itself the others are 40 to the left and 20 down
    text = words(sheet.draw(d, "p")[0])
    assert "4× Ø5 through" in text and "Ø0.2" in text and any("ISO 1101" in w for w in text)
    assert any("ASME Y14.5" in w for w in words(sheet.draw(d, "p", projection="third")[0]))


def test_what_makes_no_sense_is_refused():
    d = plate()
    add = lambda said, **k: refused(said, d, "add_geometric_tolerance", **{"id": "x", "mm": .1, **k})
    add("takes no datums", kind="flatness", of=">Z", datums=["A"])
    add("needs a datum", kind="parallelism", of=">Z")
    add("no datum 'E'", kind="parallelism", of=">Z", datums=["E"])
    add("ask parallelism instead", kind="perpendicularity", of=">Z", datums=["A"])
    add("ask perpendicularity instead", kind="parallelism", of="h", datums=["A"])
    add("ask perpendicularity instead", kind="angularity", of=">X", datums=["A"])
    add("measured from itself", kind="parallelism", of="<Z", datums=["A"])
    add("flat face", kind="flatness", of="h")
    add("a hole or pin", kind="position", of=">Z", datums=["A"])
    add("in both directions", kind="position", of="h.1", datums=["A", "B"])
    add("in both directions", kind="position", of="h.1")
    add("the axis it turns about", kind="runout", of="h.1", datums=["A"])
    add("no hole or pin 'k'", kind="position", of="k", datums=["A"])
    add("axis of a hole or pin", kind="flatness", of=">Z", at_size="most")
    add("mm must be", kind="flatness", of=">Z", mm=0)
    add("kind must be", kind="squareness", of=">Z")
    refused("one hole or pin", d, "set_datum", id="D", of="h")
    refused("already a datum", d, "add_section", id="A")
    do(d, "add_geometric_tolerance", id="x", kind="position", of="h.1", mm=.1, datums=["A", "B", "C"])
    refused("change that first", d, "set_datum", id="C", of=None)
    refused("in both directions", d, "set_datum", id="C", of=">Z")
    assert d.data["parts"]["p"]["drawing"]["datums"]["C"] == "<Y"


def test_holes_are_found_with_their_copies_and_by_a_point_on_their_wall():
    d = design(p=[f("a", "box", size=[80, 40, 10]), f("h", "hole", at=[[-30, 10]], size=5), f("n", "pattern", of="h", linear={"dir": [1, 0, 0], "step": 20, "count": 4}), f("m", "mirror", of=["h"], plane="XZ"), f("o", "hole", at=[[0, 0]], size=5)])
    built, spec = part_built(d.data, d.params, "p"), d.data["parts"]["p"]
    at = lambda of: sorted((round(r.at.X), round(r.at.Y)) for r in gdt.resolve(built, spec, d.params, of).rounds)
    assert at("h") == [(-30, -10), (-30, 10), (-10, 10), (10, 10), (30, 10)] and at("h.1") == [(-30, 10)]
    assert at({"near": [12.5, 10, 5]}) == [(10, 10)]
    assert gdt.resolve(built, spec, d.params, {"near": [40, 0, 5]}).kind == "face"
    for k, of in (("A", "<Z"), ("B", "<X"), ("C", "<Y")):
        do(d, "set_datum", id=k, of=of)
    do(d, "add_geometric_tolerance", id="row", kind="position", of="h", mm=.2, datums=["A", "B", "C"])
    text = words(sheet.draw(d, "p")[0])
    assert "5× Ø5 through" in text and "Ø5 through" in text, text


def test_nothing_that_is_asked_gets_lost():
    # Far more than there is room for: what has no place in a view is written in the notes.
    d = plate()
    kinds = {"flatness": ((">Z", ()), ("<X", ())), "perpendicularity": ((">X", ("A",)), ("h.1", ("A",)), ("h.2", ("A",)), (">Y", ("A", "B"))), "position": tuple((f"h.{i}", ("A", "B", "C")) for i in (1, 2, 3, 4)),
             "profile": tuple((s, ("A", "B", "C")) for s in (">X", ">Y", ">Z")), "roundness": (("h.3", ()),), "parallelism": ((">Z", ("A",)), (">X", ("B",)), (">Y", ("C",)))}
    asked = [(k, of, dat) for k, rows in kinds.items() for of, dat in rows]
    for i, (k, of, dat) in enumerate(asked):
        do(d, "add_geometric_tolerance", id=f"t{i}", kind=k, of=of, mm=round(.101 + i / 1000, 3), datums=list(dat))
    for paper, projection in (("A4", "first"), ("A3", "third")):
        got = frames.read(part_built(d.data, d.params, "p"), d.data["parts"]["p"], d.params)
        text = words(sheet.draw(d, "p", paper, projection)[0])
        for c in got.controls:
            assert c.size in text or any(f"{c.id}: {c.words}" in " ".join(text[i:i + 3]) for i in range(len(text))) or any("more lines" in w for w in text), (paper, c.id, c.size)
        assert not any("more lines" in w for w in text), "all of it must be on the sheet"


def test_a_changed_part_says_what_its_drawing_can_no_longer_show():
    d = plate()
    do(d, "add_geometric_tolerance", id="place", kind="position", of="h", mm=.2, datums=["A", "B", "C"])
    do(d, "add_section", across="Y", at="h.1")
    d._one({"do": "add_component", "part": "p", "ground": True}, 0)
    found = lambda: [x for x in check(d, ("mech",)).findings if x.rule == "M15"]
    assert not found()
    d._one({"do": "delete_feature", "part": "p", "id": "h"}, 0)
    got = found()
    assert len(got) == 2 and "no hole or pin 'h'" in got[0].message, got
    text = " ".join(words(sheet.draw(d, "p")[0]))
    assert "Position place can't be drawn" in text and "Section D can't be drawn" in text


def test_the_drawing_of_a_part_changes_nothing_in_it_and_survives_the_script():
    d = plate()
    before = part_built(d.data, d.params, "p")
    do(d, "add_geometric_tolerance", id="place", kind="position", of="h", mm=.2, datums=["A", "B", "C"], at_size="most")
    do(d, "add_geometric_tolerance", id="rim", kind="profile", of={"dir": ">X", "near": [30, 0, 5]}, mm=.1)
    do(d, "add_section", across="X", at="h.1", flip=True)
    assert part_built(d.data, d.params, "p") is before
    text = script.written(d.data)
    again = {**script.read(text).data, "rev": d.data["rev"]}
    assert again["parts"]["p"]["drawing"] == d.data["parts"]["p"]["drawing"]
    old = {**d.data, "parts": {"p": {k: v for k, v in d.data["parts"]["p"].items() if k != "drawing"}}}
    assert script.checked(old, again)["parts"] == d.data["parts"]
    for a, b, said in (("'mm': 0.2", "'mm': 'x'", "mm"), ('"mm": 0.2', '"mm": "x"', "mm"), ('"kind": "profile"', '"kind": "shape"', "kind must be")):
        if a not in text:
            continue
        try:
            script.checked(old, {**script.read(text.replace(a, b)).data, "rev": d.data["rev"]})
        except CommandError as e:
            assert said in str(e), str(e)
            continue
        raise AssertionError(said)


def test_a_position_counts_in_the_fits():
    d = design(p=PLATE)
    d._one({"do": "add_component", "part": "p", "id": "c", "ground": True}, 0)
    gap = lambda: stack.of(d, "c.<X", "c.h.2", "X")
    of_place = lambda: {x.what: (x.plus, x.minus) for x in gap().shares if ".at." in x.what}
    assert abs(gap().nominal + 10) < 1e-9 and list(of_place().values()) == [(.125, .125)]
    for k, of in (("A", "<Z"), ("B", "<X"), ("C", "<Y")):
        do(d, "set_datum", id=k, of=of)
    do(d, "add_geometric_tolerance", id="place", kind="position", of="h", mm=.1, datums=["A", "B", "C"])
    assert list(of_place().values()) == [(.05, .05)]
    do(d, "add_geometric_tolerance", id="place", kind="position", of="h", mm=.1, datums=["A", "B", "C"], at_size="most")
    d._one({"do": "set_tolerance", "of": "p.h.size", "plus": .06, "minus": .02}, 0)
    # The hole can be .08 larger than its tightest size, and its zone grows by as much.
    assert all(abs(x - .09) < 1e-9 for x in list(of_place().values())[0])
    do(d, "remove_geometric_tolerance", id="place")
    assert list(of_place().values()) == [(.125, .125)]


def test_only_a_tapped_hole_is_said_to_have_a_thread():
    d = design(p=[f("a", "box", size=[60, 30, 8]), f("clear", "hole", at=[[-20, 0]], size="M4", kind="clearance"), f("tap", "hole", at=[[0, 0]], size="M4", kind="tapped"), f("bore", "hole", at=[[20, 0]], size="M4", kind="counterbore")])
    text = words(sheet.draw(d, "p")[0])
    assert "Ø4.5 through" in text and "M4 × 0.7 through (drill Ø3.3)" in text and sum("M4" in w for w in text) == 1, text
    assert len(rounds(part_built(d.data, d.params, "p").solid)[0]) == 3


def test_the_signs_are_all_different():
    seen = set()
    for kind in gdt.KINDS:
        s = sheet._Sheet(sheet.Drawing())
        frames.sign(s, kind, 0, 0)
        pts = [p for o in s.d.ops for p in o.pts] + [(o.r, 0) for o in s.d.ops if o.kind == "circle"]
        assert max(abs(v) for p in pts for v in p) <= 2.1, kind
        seen.add(str([(o.kind, o.pts, o.r) for o in s.d.ops]))
    assert len(seen) == len(gdt.KINDS) == 12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            try:
                fn()
                print("ok", name, flush=True)
            except Exception:
                import traceback
                print("FAILED", name)
                traceback.print_exc()
