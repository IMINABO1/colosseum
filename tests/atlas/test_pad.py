"""The drawing board: what can be drawn, whose drawing it is, undo, and that the design is left alone until Build this."""
import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "modules"))
from atlas import pad, view  # noqa: E402
from atlas.doc import CommandError  # noqa: E402
from atlas.draw import pad as picture_of  # noqa: E402
from atlas.draw.display import render_png  # noqa: E402

BOT = "assistant"


def board() -> pad.Pad:
    return pad.Pad(tempfile.mkdtemp(prefix="atlas_pad_"))


def box(x, y, w=30, h=20, **more):
    return {"kind": "box", "pts": [[x, y], [x + w, y + h]], **more}


def refused(p, *cmds, by=pad.YOU) -> str:
    before = json.dumps(p.data)
    try:
        p.apply(list(cmds), by)
    except CommandError as e:
        assert json.dumps(p.data) == before, "a refusal changed the board"
        return str(e)
    raise AssertionError(f"accepted {cmds}")


def test_a_new_board_has_one_empty_page_and_no_file():
    p = board()
    assert list(p.data["options"]) == ["A"] and not p.drawn() and not p.path.exists()


def test_both_draw_on_the_same_board():
    p = board()
    q = pad.Pad(p.root)
    p.apply([{"do": "draw", "option": "A", "shapes": [box(10, 10, text="Battery")]}])
    made = q.apply([{"do": "add_option", "title": "Hexagons"}, {"do": "draw", "option": "B", "shapes": [{"kind": "circle", "pts": [[50, 50]], "r": 20, "sides": 6, "id": "tile"}]}], BOT)
    assert made == ["B", ["tile"]]
    assert p.reload() and set(p.data["shapes"]) == {"s1", "tile"} and p.data["shapes"]["tile"]["by"] == BOT and p.drawn() == ["A", "B"]


def test_the_assistant_leaves_your_shapes_alone_unless_asked():
    p = board()
    p.apply([{"do": "draw", "option": "A", "shapes": [box(10, 10)]}])
    for c in ({"do": "move_shapes", "ids": ["s1"], "by": [5, 0]}, {"do": "delete_shapes", "ids": ["s1"]}, {"do": "edit_shape", "id": "s1", "text": "x"}, {"do": "delete_option", "option": "A"}):
        assert "the person drew s1" in refused(p, c, by=BOT)
    p.apply([{"do": "move_shapes", "ids": ["s1"], "by": [5, 0], "theirs": True}], BOT)
    assert p.data["shapes"]["s1"]["pts"][0] == [15, 10] and p.data["shapes"]["s1"]["by"] == pad.YOU


def test_arrows_follow_what_they_are_tied_to():
    p = board()
    p.apply([{"do": "draw", "option": "A", "shapes": [box(10, 40, id="a"), box(100, 40, id="b"), {"kind": "arrow", "from": "a", "to": "b", "id": "link"}]}], BOT)
    assert pad.path(p.data, p.data["shapes"]["link"]) == [(40, 50), (100, 50)]
    p.apply([{"do": "move_shapes", "ids": ["b"], "by": [20, 0]}], BOT)
    assert pad.path(p.data, p.data["shapes"]["link"])[1] == (120, 50)
    p.apply([{"do": "add_option"}, {"do": "move_shapes", "ids": ["b"], "by": [0, 0], "option": "B"}], BOT)
    link = p.data["shapes"]["link"]
    assert "from" not in link and link["pts"] == [[40, 50], [120, 50]], "it stays where it was when its shape goes to another page"
    p.undo()
    p.apply([{"do": "delete_shapes", "ids": ["a"]}], BOT)
    assert set(p.data["shapes"]) == {"b"}


def test_moving_tied_things_together_to_another_page_keeps_them_tied():
    p = board()
    p.apply([{"do": "add_option"}, {"do": "draw", "option": "A", "shapes": [box(10, 40, id="a"), box(100, 40, id="b"), {"kind": "arrow", "from": "a", "to": "b", "id": "link"}]}])
    p.apply([{"do": "move_shapes", "ids": ["a", "b", "link"], "by": [10, 0], "option": "B"}])
    assert p.data["shapes"]["link"]["from"] == "a" and pad.path(p.data, p.data["shapes"]["link"]) == [(50, 50), (110, 50)]


def test_refusals_say_what_to_do():
    p = board()
    d = lambda *s: {"do": "draw", "option": "A", "shapes": list(s)}
    assert "off the page" in refused(p, d(box(150, 10)))
    assert "kind must be one of" in refused(p, d({"kind": "blob"}))
    assert "color must be one of" in refused(p, d(box(1, 1, color="pink")))
    assert "a width and a height" in refused(p, d(box(1, 1, 0, 5)))
    assert "no shape 'zz'" in refused(p, d({"kind": "arrow", "from": "zz", "to": "s1"}))
    assert "no option 'Q'" in refused(p, {"do": "draw", "option": "Q", "shapes": []})
    assert "must be a finite number" in refused(p, d({"kind": "circle", "pts": [[float("nan"), 5]], "r": 3}))
    assert "a shape has no colour" in refused(p, d(box(1, 1, colour="red")))
    assert "still empty" in refused(p, {"do": "choose", "option": "A"})
    assert "can't use these arguments" in refused(p, {"do": "draw"})
    assert "only the person" in refused(p, {"do": "choose", "option": "A"}, by=BOT)


def test_drawing_on_a_checked_page_makes_it_only_drawn():
    p = board()
    p.apply([{"do": "draw", "option": "A", "shapes": [box(10, 10)]}, {"do": "edit_option", "option": "A", "checked": "ran the motion simulation"}], BOT)
    assert p.data["options"]["A"]["checked"]
    p.apply([{"do": "edit_option", "option": "A", "title": "Folding"}], BOT)
    assert p.data["options"]["A"]["checked"], "a new name changes nothing that was checked"
    p.apply([{"do": "move_shapes", "ids": ["s1"], "by": [1, 1]}])
    assert not p.data["options"]["A"]["checked"]


def test_undo_and_redo_go_through_everyones_changes():
    p = board()
    p.apply([{"do": "draw", "option": "A", "shapes": [box(10, 10)]}])
    p.apply([{"do": "draw", "option": "A", "shapes": [box(60, 10)]}], BOT)
    assert p.undo() and list(p.data["shapes"]) == ["s1"]
    assert p.undo() and not p.data["shapes"] and not p.undo()
    assert p.undo(redo=True) and p.undo(redo=True) and list(p.data["shapes"]) == ["s1", "s2"] and not p.undo(redo=True)
    p.undo()
    p.apply([{"do": "draw", "option": "A", "shapes": [box(10, 50)]}])
    assert not p.undo(redo=True), "a new change leaves nothing to redo"


def test_choosing_keeps_why_and_what_was_dropped():
    p = board()
    p.apply([{"do": "edit_option", "option": "A", "title": "Triangles"}, {"do": "draw", "option": "A", "shapes": [box(10, 10)]}, {"do": "add_option", "title": "Hexagons"},
             {"do": "draw", "option": "B", "shapes": [box(10, 10)]}, {"do": "add_option", "title": "Empty"}, {"do": "choose", "option": "A", "why": "a wide hexagon sheet locks"}])
    c = pad.facts(p.data)["chosen"][0]
    assert (c["title"], c["why"], c["instead_of"]) == ("Triangles", "a wide hexagon sheet locks", ["Hexagons"])


def test_freehand_lines_are_thinned_and_not_read_back_point_by_point():
    p = board()
    raw = [(10 + i / 10, 20) for i in range(500)] + [(60, 20 + i / 10) for i in range(300)]
    pts = pad.simpler(raw)
    assert len(pts) < 8 and pts[0] == raw[0] and pts[-1] == raw[-1]
    p.apply([{"do": "draw", "option": "A", "shapes": [{"kind": "pen", "pts": pts}]}])
    s = pad.facts(p.data)["options"]["A"]["shapes"]["s1"]
    assert "pts" not in s and s["inside"] == [10, 20, 60, 49.9] and s["by"] == "the person"


def test_every_kind_is_drawn_and_can_be_picked():
    p = board()
    p.apply([{"do": "edit_option", "option": "A", "title": "All kinds", "note": "One of each", "mm": .5}, {"do": "draw", "option": "A", "shapes": [
        box(5, 70, text="Motor driver with a long name", id="b"), {"kind": "circle", "pts": [[70, 80]], "r": 10, "text": "Motor", "color": "blue", "id": "c"}, {"kind": "arrow", "from": "b", "to": "c", "text": "power", "id": "ar"},
        {"kind": "poly", "pts": [[100, 60], [130, 60], [115, 85]], "color": "green", "id": "po"}, {"kind": "line", "pts": [[5, 5], [60, 5]], "id": "li"},
        {"kind": "pen", "pts": [[5, 20], [20, 30], [40, 18]], "color": "red", "id": "pe"}, {"kind": "text", "pts": [[90, 40]], "text": "Folds here", "id": "te"}]}])
    d = picture_of.draw(p.data, ("sketch:b",))
    assert {h.tag for h in d.hits} == {"option:A", *(f"sketch:{k}" for k in p.data["shapes"])}
    assert d.pick(20, 80, 1) == "sketch:b" and d.pick(30, 5.2, 1) == "sketch:li"
    assert picture_of.page_at(p.data, 50, 50) == "A" and picture_of.page_at(p.data, 165, 50) is None
    out = p.root / "all.png"
    assert render_png(d, out, width=800)[0] == 800 and out.stat().st_size > 4000


def slider(name="fold", least=0, most=90, **more):
    return {"do": "add_slider", "option": "A", "name": name, "least": least, "most": most, **more}


def near(a, b):
    return all(abs(x - y) < .02 for p, q in zip(a, b, strict=True) for x, y in zip(p, q, strict=True))


def test_a_slider_changes_every_number_that_uses_it():
    p = board()
    p.apply([slider(unit="°"), {"do": "draw", "option": "A", "shapes": [{"kind": "line", "pts": [[60, 30], ["60+40*cos(fold)", "30+40*sin(fold)"]], "text": "{fold} deg {as is}", "id": "arm"},
             {"kind": "circle", "pts": [[20, 80]], "r": "5+fold/10", "id": "c"}, {"kind": "box", "pts": [[100, 10], [120, "10+fold/2"]], "id": "bar"}]}], BOT)
    now = pad.shown(p.data)["shapes"]
    assert now["arm"]["pts"] == [[60, 30], [100, 30]] and now["arm"]["text"] == "0 deg {as is}" and now["c"]["r"] == 5
    p.apply([{"do": "set_slider", "option": "A", "name": "fold", "value": 90}])
    now = pad.shown(p.data)["shapes"]
    assert near(now["arm"]["pts"], [[60, 30], [60, 70]]) and now["arm"]["text"] == "90 deg {as is}" and now["c"]["r"] == 14 and now["bar"]["pts"][1] == [120, 55]
    assert p.data["shapes"]["arm"]["pts"][1][0] == "60+40*cos(fold)", "the formula stays"
    assert pad.shown(p.data, {"fold": 0})["shapes"]["c"]["r"] == 5 and p.data["options"]["A"]["sliders"]["fold"]["value"] == 90
    assert pad.facts(p.data)["options"]["A"]["sliders"]["fold"]["value"] == 90
    assert p.undo() and p.data["options"]["A"]["sliders"]["fold"]["value"] == 0


def test_a_flap_turns_on_its_hinge_and_arrows_follow():
    p = board()
    p.apply([slider(), {"do": "draw", "option": "A", "shapes": [box(60, 20, 30, 10, id="flap", turn="fold", about=[60, 20]), box(10, 60, 10, 10, id="motor"), {"kind": "arrow", "from": "motor", "to": "flap", "id": "a"}]}])
    d = pad.shown(p.data, {"fold": 90})
    assert near(pad.outline(d["shapes"]["flap"]), [[60, 20], [60, 50], [50, 50], [50, 20]])
    assert near([d["shapes"]["a"]["pts"][1]], [[55, 35]])
    before = json.dumps(p.data)
    picture_of.draw(p.data, sliders_at={"fold": 45})
    assert json.dumps(p.data) == before, "a look at another value changes nothing"


def test_sliders_can_drive_what_is_already_drawn():
    p = board()
    p.apply([{"do": "draw", "option": "A", "shapes": [box(60, 40, 30, 10, id="flap"), box(20, 10, 10, 10, id="cart"), {"kind": "text", "pts": [[5, 95]], "text": "hi", "id": "t"}, {"kind": "circle", "pts": [[130, 50]], "r": 10, "id": "ball"}]},
             slider(value=30), slider("slide", 0, 40), slider("big", 50, 150, value=100, unit="%")])
    flat = pad.shown(p.data)["shapes"]
    p.apply([{"do": "drive", "option": "A", "name": "fold", "ids": ["flap"], "about": "left"}, {"do": "drive", "option": "A", "name": "slide", "ids": ["cart", "t"], "does": "across"}, {"do": "drive", "option": "A", "name": "big", "ids": ["ball"], "does": "size"}])
    assert pad.shown(p.data)["shapes"]["flap"]["pts"] == flat["flap"]["pts"] and pad.shown(p.data)["shapes"]["ball"]["r"] == 10, "nothing jumps"
    d = pad.shown(p.data, {"fold": 90, "slide": 40, "big": 150})["shapes"]
    assert d["cart"]["pts"][0] == [60, 10] and d["t"]["pts"] == [[45, 95]] and d["ball"]["r"] == 15
    assert abs(d["flap"]["pts"][0][0] - 64.33) < .02, "it turned 60 degrees around the middle of its left side"
    p.apply([{"do": "move_shapes", "ids": ["flap"], "by": [5, 5]}, {"do": "move_shapes", "ids": ["flap"], "by": [-5, -5]}])
    assert near(pad.shown(p.data, {"fold": 90})["shapes"]["flap"]["pts"], d["flap"]["pts"])
    assert "already turns" in refused(p, {"do": "drive", "option": "A", "name": "big", "ids": ["flap"], "does": "size"})
    assert "words can't turn" in refused(p, {"do": "drive", "option": "A", "name": "fold", "ids": ["t"]})


def test_what_a_slider_moved_stays_put_when_the_slider_is_deleted():
    p = board()
    p.apply([slider(value=30), slider("up", 0, 10, value=4), {"do": "draw", "option": "A", "shapes": [box(60, 40, 30, 10, id="flap", turn="fold", shift=[0, "up+fold/10"], text="{fold}/{up}"), {"kind": "circle", "pts": [["50+up", 20]], "r": 5, "id": "c"}]}])
    was = pad.shown(p.data)["shapes"]
    p.apply([{"do": "delete_slider", "option": "A", "name": "fold"}])
    now = pad.shown(p.data)["shapes"]
    assert near(now["flap"]["pts"], was["flap"]["pts"]) and now["flap"]["text"] == "30/4" and list(p.data["options"]["A"]["sliders"]) == ["up"]
    p.apply([{"do": "delete_slider", "option": "A", "name": "up"}])
    assert p.data["shapes"]["c"]["pts"] == [[54, 20]] and near(pad.shown(p.data)["shapes"]["flap"]["pts"], was["flap"]["pts"])


def test_shapes_take_their_sliders_to_another_page():
    p = board()
    p.apply([slider(value=20), {"do": "add_option"}, {"do": "draw", "option": "A", "shapes": [box(60, 40, id="flap", turn="fold"), {"kind": "circle", "pts": [["50+fold/9", 20]], "r": 5, "id": "c"}]}])
    was = pad.shown(p.data)["shapes"]["flap"]["pts"]
    p.apply([{"do": "move_shapes", "ids": ["flap", "c"], "by": [3, -2.5], "option": "B"}])
    assert near(pad.shown(p.data)["shapes"]["flap"]["pts"], [[x + 3, y - 2.5] for x, y in was])
    p.apply([{"do": "set_slider", "option": "B", "name": "fold", "value": 0}])
    assert p.data["options"]["A"]["sliders"]["fold"]["value"] == 20 and pad.shown(p.data)["shapes"]["c"]["pts"] == [[53, 17.5]]


def test_slider_refusals_say_what_to_do():
    p = board()
    p.apply([slider()])
    d = lambda *s: {"do": "draw", "option": "A", "shapes": list(s)}
    assert "with fold at 78.75, it reaches" in refused(p, d({"kind": "circle", "pts": [["80+fold", 50]], "r": 5}))
    assert "unknown name 'angle'. The sliders on this page are: fold" in refused(p, d({"kind": "circle", "pts": [["angle", 50]], "r": 5}))
    assert "division by zero" in refused(p, d({"kind": "circle", "pts": [["50+1/fold", 50]], "r": 5}))
    assert "with fold at" in refused(p, d({"kind": "circle", "pts": [["50+sqrt(20-fold)", 50]], "r": 5}))
    assert "is not allowed" in refused(p, d({"kind": "circle", "pts": [["__import__('os')", 50]], "r": 5}))
    assert "words can't have turn" in refused(p, d({"kind": "text", "pts": [[5, 50]], "text": "hi", "turn": "fold"}))
    for name in ("Fold", "sin", "if", "pi", "a b", ""):
        assert "can't be a slider's name" in refused(p, slider(name))
    assert "must be more than" in refused(p, slider(least=5, most=5)) and "can't be above 90" in refused(p, {"do": "set_slider", "option": "A", "name": "fold", "value": 91})
    assert "Give theirs=true" in refused(p, slider(most=10), by=BOT) and "Give theirs=true" in refused(p, {"do": "delete_slider", "option": "A", "name": "fold"}, by=BOT)
    p.apply([{"do": "set_slider", "option": "A", "name": "fold", "value": 5}], BOT)
    p.apply([d({"kind": "circle", "pts": [["50+fold", 50]], "r": 5, "id": "c"})])
    assert "c: with fold at 112.5" in refused(p, slider(most=180))


def test_moving_a_slider_keeps_a_check_and_its_range_does_not():
    p = board()
    p.apply([slider(), {"do": "draw", "option": "A", "shapes": [box(60, 40, id="flap", turn="fold"), box(5, 5, 9, 9, id="b"), {"kind": "arrow", "from": "b", "to": "flap"}]}, {"do": "edit_option", "option": "A", "checked": "worked out"}], BOT)
    p.apply([{"do": "set_slider", "option": "A", "name": "fold", "value": 45}])
    assert p.data["options"]["A"]["checked"]
    p.apply([{"do": "choose", "option": "A"}])
    assert p.data["choices"][-1]["sliders"] == {"fold": 45}
    p.apply([slider(most=80)])
    assert not p.data["options"]["A"]["checked"]


def test_sliders_are_under_their_page_and_boards_from_before_them_open():
    p = board()
    for o in p.data["options"].values():
        del o["sliders"]
    picture_of.draw(p.data)
    p.apply([{"do": "add_option"}, {"do": "add_option"}, slider(), slider("b"), slider("c")])
    d = picture_of.draw(p.data)
    a, b, y = picture_of.track(p.data, "A", "c")
    assert d.pick((a + b) / 2, y, 1) == "slider:A.c" and y < 0
    assert picture_of.places(p.data)["C"][1] + pad.TALL < y - 8, "the pages below make room"


def test_over_a_real_connection_the_design_waits_for_build_this():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from atlas.agent.providers import atlas_server
    root = Path(tempfile.mkdtemp(prefix="atlas_pad_"))
    shutil.copy2(ROOT / "scripts/modules/atlas/examples/solar_monitor/design.atlas.json", root)
    before = (root / "design.atlas.json").read_bytes()
    spec = atlas_server(root)
    rename = {"commands": [{"do": "set_name", "name": "Changed"}]}

    async def go():
        async with stdio_client(StdioServerParameters(command=spec["command"], args=spec["args"], env={**os.environ, **spec["env"]})) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            text = lambda res: "\n".join(c.text for c in res.content if c.type == "text")
            view.hold(root, True)
            res = await s.call_tool("atlas_sketch", {"commands": [{"do": "draw", "option": "A", "shapes": [box(10, 10, text="Battery")]}]})
            assert [c.type for c in res.content] == ["image", "text"] and "s1" in text(res), res
            got = json.loads(text(await s.call_tool("atlas_sketch", {})))
            assert got["options"]["A"]["shapes"]["s1"]["text"] == "Battery" and got["options"]["A"]["shapes"]["s1"]["by"] == "you"
            await s.call_tool("atlas_sketch", {"commands": [slider(), {"do": "draw", "option": "A", "shapes": [box(60, 40, id="flap", turn="fold")]}]})
            pictures = [(await s.call_tool("atlas_sketch", {"sliders": {"fold": v}})).content[0].data for v in (0, 0, 60)]
            assert pictures[0] == pictures[1] != pictures[2] and pad.Pad(root).data["options"]["A"]["sliders"]["fold"]["value"] == 0
            assert "Build this" in text(await s.call_tool("atlas_apply", rename))
            assert "Build this" in text(await s.call_tool("atlas_restore", {"version": 1}))
            assert (root / "design.atlas.json").read_bytes() == before
            view.hold(root, False)
            await s.call_tool("atlas_apply", rename)
            assert json.loads(text(await s.call_tool("atlas_get", {})))["name"] == "Changed"

    asyncio.run(go())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
