"""Dragging a face changes the dimension that sets it, scaling changes real dimensions, and a drawn shape is a real part."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
import atlas  # noqa: E402
from atlas.doc import EMPTY, CommandError, Design  # noqa: E402
from atlas.mech import commands  # noqa: E402,F401
from atlas.mech.drag import SHAPES, drawn  # noqa: E402
from atlas.mech.model import Model, part_built  # noqa: E402
from atlas.mech.push import Face  # noqa: E402
from atlas.mech.scale import times  # noqa: E402

BOX = {"id": "b", "type": "box", "size": [40, 30, 10]}


def part(*features, params=None, **others):
    d = Design.from_data(EMPTY)
    for i, (k, v) in enumerate((params or {}).items()):
        d._one({"do": "set_param", "name": k, "value": v}, i)
    for i, (name, fs) in enumerate({"p": features, **others}.items()):
        d._one({"do": "add_part", "name": name, "features": list(fs)}, i)
    return d


def example(name="solar_monitor"):
    return Design.from_data(json.loads((Path(atlas.__file__).parent / "examples" / name / "design.atlas.json").read_text(encoding="utf-8")))


def edges(d, name="p"):
    b = part_built(d.data, d.params, name).solid.bounding_box()
    return [round(v, 3) + 0.0 for v in (*b.min, *b.max)]


def move(d, face, name="p", **k):
    return d._one({"do": "move_face", "part": name, "face": face, **k}, 0)


def step(d, i, name="p"):
    return d.data["parts"][name]["features"][i]


def refused(fn, *words):
    try:
        fn()
    except CommandError as e:
        assert all(w in str(e) for w in words), e
        return
    raise AssertionError("it should have been refused")


def test_each_side_of_a_block_moves_alone():
    for face, by, want in ((">X", 5, [-20, -15, 0, 25, 15, 10]), ("<X", 5, [-25, -15, 0, 20, 15, 10]), (">Y", -3, [-20, -15, 0, 20, 12, 10]), (">Z", 2.5, [-20, -15, 0, 20, 15, 12.5]), ("<Z", 4, [-20, -15, -4, 20, 15, 10])):
        d = part(BOX)
        said = move(d, face, by=by)
        assert edges(d) == want, (face, edges(d))
        assert "b size" in said and "→" in said


def test_the_other_way_grows_both_sides():
    d = part(BOX)
    assert [w.name for w in Face(d.data, "p", ">X").ways] == ["b size x", "b size x", "b place x"]
    move(d, ">X", by=5, way=1)
    assert edges(d) == [-25, -15, 0, 25, 15, 10] and "at" not in step(d, 0)
    move(d, ">X", by=5, way=2)
    assert edges(d) == [-20, -15, 0, 30, 15, 10]
    refused(lambda: move(d, ">X", by=5, way=3), "way goes from 0 to 2")


def test_a_size_can_be_given_exactly():
    d = part(BOX)
    move(d, ">Z", to=12.34)
    assert step(d, 0)["size"][2] == 12.34
    refused(lambda: move(d, ">Z"), "either")
    refused(lambda: move(d, ">Z", by=1, to=2), "either")
    refused(lambda: move(d, ">Z", to=-3), "above 0")


def test_a_named_dimension_is_what_changes_and_other_parts_follow():
    d = part({**BOX, "size": ["=w", 30, "=t*2"]}, params={"w": 40, "t": 5}, q=[{**BOX, "size": ["=w", 5, 5]}])
    said = move(d, ">Z", by=3)
    assert d.data["params"]["t"] == 6.5 and step(d, 0)["size"][2] == "=t*2" and "follow" not in said
    said = move(d, ">X", by=1)
    assert d.data["params"]["w"] == 42 and step(d, 0)["size"][0] == "=w" and "q follows it too" in said


def test_a_size_can_let_go_of_its_named_dimension():
    d = part({**BOX, "size": ["=w", 30, 10]}, params={"w": 40}, q=[{**BOX, "size": ["=w", 5, 5]}])
    names = [w.name for w in Face(d.data, "p", ">X").ways]
    move(d, ">X", by=2, way=names.index("b size x"))
    assert d.data["params"]["w"] == 40 and isinstance(step(d, 0)["size"][0], (int, float)) and edges(d)[3] == 22


def test_a_real_case_changes_by_its_own_dimensions():
    d = example()
    was = d.params
    move(d, ">X", "lid", by=4)
    assert d.params["x1"] == was["x1"] + 4, "the end of the box, not half of it"
    move(d, "<Z", "base", by=1)
    assert math.isclose(d.params["floor"], was["floor"] + 1)
    move(d, ">Z", "lid", to=5)
    assert d.params["lid_t"] == 5
    assert not Model.of(d).joint_errors and not Model.of(d).part_errors


def test_round_faces_change_their_diameter():
    d = part({"id": "c", "type": "cylinder", "d": 20, "h": 30}, {"id": "h", "type": "hole", "face": ">Z", "at": [[4, 0]], "size": 6, "depth": 12})
    move(d, {"near": [10, 0, 5]}, by=2)
    assert step(d, 0)["d"] == 24
    move(d, {"near": [7, 0, 25]}, by=-1)
    assert step(d, 1)["size"] == 8 and step(d, 1)["at"] == [[4, 0]]
    move(d, {"near": [4, 0, 18]}, by=-3)
    assert step(d, 1)["depth"] == 15


def test_a_threaded_hole_goes_from_thread_to_thread():
    d = part(BOX, {"id": "h", "type": "hole", "face": ">Z", "at": [[0, 0]], "size": "M3", "kind": "clearance"})
    assert "M3 → M4" in move(d, {"near": [1.7, 0, 5]}, by=-.5) and step(d, 1)["size"] == "M4"
    move(d, {"near": [2.25, 0, 5]}, to="M6")
    assert step(d, 1)["size"] == "M6"
    refused(lambda: move(d, {"near": [3.3, 0, 5]}, to="M7"), "M5, M6")


def test_sketched_sides_move_alone():
    L = {"id": "s", "type": "sketch", "plane": "XZ", "shapes": [{"polygon": [[0, 0], [40, 0], [40, 10], [10, 10], [10, 30], [0, 30]]}]}
    d = part(L, {"id": "e", "type": "extrude", "sketch": "s", "distance": 8})
    move(d, {"near": [10, -4, 20]}, by=3)
    assert step(d, 0)["shapes"][0]["polygon"] == [[0, 0], [40, 0], [40, 10], [13, 10], [13, 30], [0, 30]]
    slant = {"id": "s", "type": "sketch", "shapes": [{"polygon": [[0, 0], [40, 0], [30, 20], [0, 20]]}]}
    d = part(slant, {"id": "e", "type": "extrude", "sketch": "s", "distance": 8})
    move(d, ">Y", by=2)
    assert step(d, 0)["shapes"][0]["polygon"] == [[0, 0], [40, 0], [29, 22], [0, 22]], "the slanted side stays on its line"


def test_a_drawn_outline_held_by_dimensions_keeps_them():
    n = {"p1": [2, 3], "p2": [42, 3], "p3": [42, 23], "p4": [2, 23]}
    cons = [{"type": "fix", "of": ["o"]}, {"type": "dx", "of": ["o", "p1"], "value": 2}, {"type": "dy", "of": ["o", "p1"], "value": 3},
            *({"type": t, "of": [k]} for t, k in (("horizontal", "l1"), ("vertical", "l2"), ("horizontal", "l3"), ("vertical", "l4"))), {"type": "length", "of": ["l1"], "value": 40}, {"type": "length", "of": ["l2"], "value": 20}]
    s = {"id": "s", "type": "sketch", "points": {"o": [0, 0], **n}, "curves": {"l1": {"line": ["p1", "p2"]}, "l2": {"line": ["p2", "p3"]}, "l3": {"line": ["p3", "p4"]}, "l4": {"line": ["p4", "p1"]}}, "constraints": cons}
    d = part(s, {"id": "e", "type": "extrude", "sketch": "s", "distance": 5})
    said = move(d, ">X", by=6)
    assert edges(d) == [2, 3, 0, 48, 23, 5] and "s length of l1 40 → 46" in said
    move(d, "<X", by=1)
    assert edges(d) == [1, 3, 0, 48, 23, 5]
    move(d, "<Z", by=2)
    assert edges(d)[2] == -2 and edges(d)[5] == 5


def test_an_inner_wall_changes_the_wall_and_a_rounded_edge_its_radius():
    d = part(BOX, {"id": "s", "type": "shell", "open": ">Z", "wall": 2})
    move(d, {"near": [18, 0, 6]}, by=1)
    assert step(d, 1)["wall"] == 3 and step(d, 0) == BOX
    d = part(BOX, {"id": "f", "type": "fillet", "edges": "|Z", "r": 3})
    a = 20 - 3 + 3 * math.sqrt(.5)
    assert Face(d.data, "p", {"near": [a, a - 5, 5]}).ways[0].name == "f radius"


def test_what_is_on_the_face_goes_along():
    d = part(BOX, {"id": "round", "type": "fillet", "edges": {"near": [[20, 0, 10]]}, "r": 2}, {"id": "post", "type": "boss", "face": {"dir": ">Z", "near": [5, 5, 10]}, "at": [[5, 5]], "d": 6, "h": 4},
             {"id": "end", "type": "connector", "name": "end", "origin": [20, 0, 4], "z": [1, 0, 0]})
    move(d, ">X", by=15)
    assert step(d, 1)["edges"] == {"near": [[35, 0, 10]]} and step(d, 3)["origin"] == [35, 0, 4]
    move(d, {"near": [-10, 0, 10]}, by=5)
    assert step(d, 2)["face"]["near"] == [5, 5, 15] and edges(d)[5] == 19


def test_faces_that_cannot_be_moved_say_why():
    d = Design.from_data(EMPTY)
    d._one({"do": "add_bought_part", "name": "n", "library": "nut", "params": {"size": "M3"}}, 0)
    refused(lambda: move(d, ">Z", "n", by=1), "bought")
    d = part({"id": "g", "type": "gear", "module": 2, "teeth": 12, "width": 8})
    tooth = next(f for f in part_built(d.data, d.params, "p").solid.faces() if not f.is_planar)
    refused(lambda: move(d, {"near": list(tooth.position_at(.5, .5))}, by=1), "No dimension of g")
    d = part(BOX, {"id": "s", "type": "shell", "open": ">Z", "wall": 2})
    was = json.dumps(d.data)
    refused(lambda: Design.from_data(json.loads(was))._one({"do": "move_face", "part": "p", "face": ">X", "by": -45}, 0), "above 0")


def test_scaling_changes_dimensions():
    d = part(BOX, {"id": "h", "type": "hole", "face": ">Z", "at": [[10, 5]], "size": "M3", "kind": "clearance"}, {"id": "r", "type": "fillet", "edges": {"near": [[20, 15, 5]]}, "r": 2})
    assert "40 × 30 × 10 → 60 × 30 × 10 mm" in d._one({"do": "scale_part", "part": "p", "by": [1.5, 1, 1]}, 0)
    assert step(d, 0)["size"] == [60, 30, 10] and step(d, 1)["at"] == [[15, 5]] and step(d, 1)["size"] == "M3" and step(d, 2)["r"] == 2 and step(d, 2)["edges"]["near"] == [[30, 15, 5]]
    d._one({"do": "scale_part", "part": "p", "by": [2, 2, 2]}, 0)
    assert edges(d) == [-60, -30, 0, 60, 30, 20] and step(d, 2)["r"] == 4 and step(d, 1)["size"] == "M3"


def test_every_kind_of_step_scales_evenly_like_the_solid_itself():
    XZ = {"id": "s", "type": "sketch", "plane": "XZ"}
    ring = {**XZ, "shapes": [{"circle": 4, "at": [10, 3]}]}
    for features in ([{"id": "c", "type": "cylinder", "d": 8, "h": 20, "at": [1, 2, 3], "axis": "X"}, {"id": "q", "type": "pattern", "of": "c", "linear": {"dir": [0, 1, 0], "step": 12, "count": 3}}],
                     [ring, {"id": "v", "type": "revolve", "sketch": "s", "axis": "Y"}], [ring, {"id": "w", "type": "sweep", "sketch": "s", "path": [[0, 0, 0], [0, 0, 30], [30, 0, 30]], "r": 14}],
                     [{"id": "g", "type": "gear", "module": 2, "teeth": 12, "width": 8, "bore": 5}], [BOX, {"id": "s", "type": "shell", "open": ">Z", "wall": 2}, {"id": "k", "type": "boss", "face": {"dir": ">Z", "near": [0, 0, 2]}, "at": [[3, 3]], "d": 6, "h": 5}],
                     [{"id": "a", "type": "sketch", "shapes": [{"rect": [20, 10], "r": 2}]}, {"id": "z", "type": "sketch", "plane": {"base": "XY", "offset": 15}, "shapes": [{"rect": [10, 6], "r": 1}]}, {"id": "l", "type": "loft", "sketches": ["a", "z"], "ruled": True}]):
        d = part(*features)
        was = part_built(d.data, d.params, "p").solid.volume
        d._one({"do": "scale_part", "part": "p", "by": [1.5, 1.5, 1.5]}, 0)
        assert math.isclose(part_built(d.data, d.params, "p").solid.volume, was * 1.5 ** 3, rel_tol=2e-3), features[-1]["type"]


def test_scaling_leaves_other_parts_alone():
    d = part({**BOX, "size": ["=w", 30, "=t"]}, params={"w": 40, "t": 10}, q=[{**BOX, "size": ["=w", 5, 5]}])
    d._one({"do": "scale_part", "part": "p", "by": [2, 1, 2]}, 0)
    assert d.data["params"] == {"w": 40, "t": 20} and step(d, 0)["size"] == ["=(w)*2", 30, "=t"] and edges(d, "q")[3] == 20
    d._one({"do": "scale_part", "part": "p", "by": [.5, 1, 1]}, 0)
    assert step(d, 0)["size"][0] == "=w", "back to where it was"
    assert times("=(a)*2+(b)*3", 2) == "=((a)*2+(b)*3)*2"


def test_scaling_refuses_what_it_cannot_do():
    d = part({"id": "c", "type": "cylinder", "d": 20, "h": 30})
    refused(lambda: d._one({"do": "scale_part", "part": "p", "by": [2, 1, 1]}, 0), "round")
    d._one({"do": "scale_part", "part": "p", "by": [1, 1, 2]}, 0)
    assert step(d, 0)["h"] == 60 and step(d, 0)["d"] == 20
    refused(lambda: d._one({"do": "scale_part", "part": "p", "by": [0, 1, 1]}, 0), "0.001")
    refused(lambda: d._one({"do": "scale_part", "part": "p", "by": 2}, 0), "3 numbers")


def test_a_drawn_shape_is_a_part_with_sizes():
    a = math.radians(30)
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    d = part(BOX)
    for shape, size, want, main in (("Cube", [20.04, 30, 12], [20, 30, 12], (">X", "body size x")), ("Cylinder", [16, 16, 9], [16, 16, 9], (">Z", "body height")), ("Cone", [16, 16, 9], [16, 16, 9], None), ("Sphere", [16, 16, 16], [16, 16, 16], ({"near": [8, 0, 0]}, "half diameter of round")), ("Icosphere", [10, 10, 10], [10, 10, 10], None)):
        cmds = drawn(d.data, shape, size, np.column_stack([turn, [50, 60, 5]]))
        for i, c in enumerate(cmds):
            d._one(dict(c), i)
        name = cmds[0]["name"]
        b = part_built(d.data, d.params, name).solid.bounding_box()
        assert np.allclose(tuple(b.size), want, atol=.02), shape
        low = min(v.Z for v in ([c.shape.bounding_box().min for c in Model.of(d).components.values() if c.part == name]))
        assert math.isclose(low, 5, abs_tol=.02), shape
        if main:
            assert Face(d.data, name, main[0]).ways[0].name == main[1]
    assert [k for k in d.data["parts"]] == ["p", "block", "cylinder", "cone", "ball", "ball_1"] and sum(bool(c.get("ground")) for c in d.data["assembly"]["components"].values()) == 1
    assert set(SHAPES) == {"Cube", "Cylinder", "Cone", "Sphere", "Icosphere"}


def test_one_drag_is_one_undo():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        d = Design(t)
        d.apply([{"do": "add_part", "name": "p", "features": [BOX]}])
        d.apply([{"do": "move_face", "part": "p", "face": ">X", "by": 5}])
        assert edges(d)[3] == 25
        d.undo()
        assert step(d, 0) == BOX


def test_a_drag_never_runs_away():
    from atlas.mech.push import Pull

    def camera(eye_z, width=1000, height=800):
        """A camera that looks down from eye_z, with a 90° view across."""
        f, n, far = 1.0, 1.0, 1e5
        P = np.array([[f, 0, 0, 0], [0, f * width / height, 0, 0], [0, 0, -(far + n) / (far - n), -2 * far * n / (far - n)], [0, 0, -1, 0]])
        V = np.eye(4)
        V[2, 3] = -eye_z
        return P @ V, (width, height)

    def on_screen(view, size, p):
        c = view @ [*p, 1]
        return c[:2] / c[3] * np.array(size) / 2
    view, size = camera(1000)
    foot, right = np.array([200., 50, 0]), (1, 0, 0)
    for way in ((1, 0, 0), (0, 1, 0), (.6, 0, .8), (.6, 0, -.8), (-.8, .6, 0)):
        way = np.array(way, float)
        pull = Pull.seen(foot, way, right, view, size)
        for by in (-60, 5, 120):
            dx, dy = on_screen(view, size, foot + way * by) - on_screen(view, size, foot)
            assert math.isclose(pull.by(dx, dy), by, rel_tol=1e-6), "it stays under the mouse"
    for z in (1, -1):       # straight at the eye, or away from it: up is out
        pull = Pull.seen(foot, (0, 0, z), right, view, size)
        assert pull.by(0, 10) > 0 and math.isclose(pull.by(0, 10), 20, rel_tol=1e-6)
    most, eye = 0, math.radians(1)
    for a in np.arange(0, 2 * math.pi, eye):
        for b in np.arange(-math.pi / 2, math.pi / 2, eye * 5):
            way = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)])
            pull = Pull.seen(foot, way, right, view, size)
            walk = [pull.by(x * pull.along[0], x * pull.along[1]) for x in range(-400, 401, 20)]
            assert all(p < q for p, q in zip(walk, walk[1:])), "further is always more"
            most = max(most, abs(walk[0]), abs(walk[-1]))
    assert most < 400 * 2 / .35 * 2 + 1, most
    d = part(BOX)
    assert 20 <= Face(d.data, "p", ">X").furthest < 200
