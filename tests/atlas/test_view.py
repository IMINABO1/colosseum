"""What the assistant is told about the screen, and hiding parts without touching the design."""
import asyncio
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "modules"))
from atlas import view  # noqa: E402
from atlas.doc import CommandError, Design  # noqa: E402
from atlas.draw.display import Drawing, with_room  # noqa: E402
from atlas.mech import moves  # noqa: E402


def project() -> Path:
    root = Path(tempfile.mkdtemp(prefix="atlas_test_"))
    shutil.copy2(ROOT / "scripts/modules/atlas/examples/solar_monitor/design.atlas.json", root)
    return root


def test_names_that_lie_over_each_other_give_way():
    assert with_room([(0, 0, 10, 2), (5, 1, 15, 3), (11, 0, 20, 2), (0, 2, 10, 4), (-9, -3, -1, -1)]) == [0, 2, 3, 4] and with_room([]) == []
    rng = random.Random(1)
    boxes = [(x, y, x + rng.uniform(1, 9), y + rng.uniform(.5, 2)) for x, y in ((rng.uniform(-50, 50), rng.uniform(-50, 50)) for _ in range(600))]
    over = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    kept = []
    for i, box in enumerate(boxes):
        if not any(over(box, boxes[k]) for k in kept):
            kept.append(i)
    assert with_room(boxes) == kept and len(kept) < 600


def test_hide_and_show_leave_the_design_alone():
    root = project()
    before = (root / "design.atlas.json").read_bytes()
    data = Design(root).data
    assert view.change(root, data, hide=["lid", "base"]) == [c for c in data["assembly"]["components"] if c in ("lid", "base")]
    assert set(view.hidden(root, data)) == {"lid", "base"}
    assert view.change(root, data, show=["lid"]) == ["base"]
    assert len(view.change(root, data, only=["lid"])) == len(data["assembly"]["components"]) - 1
    assert view.change(root, data, show=["*"]) == []
    assert (root / "design.atlas.json").read_bytes() == before


def test_hiding_something_unknown_is_refused_and_changes_nothing():
    root = project()
    data = Design(root).data
    view.change(root, data, hide=["lid"])
    try:
        view.change(root, data, hide=["base", "roof"])
        raise AssertionError("accepted a part that isn't there")
    except CommandError as e:
        assert "roof" in str(e) and "lid" in str(e)
    assert view.hidden(root, data) == ["lid"]


def test_description_names_what_is_selected():
    data = Design(project()).data
    wire = next(iter(data["circuit"]["wires"]))
    pick = {"component": "lid", "flat": True, "select": ">Z", "point": (1, 2, 3)}
    text = view.describe(data, "Model", ["component:lid", f"wire:{wire}", "symbol:U1"], pick, ["base"])
    for part in ("Model tab", "component lid (", f"wire {wire} ({data['circuit']['wires'][wire]['from']} to ", "symbol U1 (", 'flat face ">Z" of lid', "Hidden from view: base"):
        assert part in text, (part, text)
    assert "Nothing is selected" in view.describe(data, "Board", [], pick) and "face" not in view.describe(data, "Board", [], pick)


def test_finding_things_by_name_in_each_view():
    data = Design(project()).data
    assert view.find(data, "lid", "model") == "component:lid" and view.home(data, "R2") == "shield" and view.home(data, "A1") == "uno"
    assert view.find(data, "base_frag_2", "model", {"base_frag_2": "base~4"}) == "fragment:base~4"
    broken = view.describe(data, "Simulation", ["fragment:base~4"], fragments={"fragment:base~4": "fragment base_frag_2: a piece of base"}, playing="The simulation is held at 2 s.")
    assert "base_frag_2" in broken and "held at 2 s" in broken
    assert view.find(data, "R2", "model") == view.find(data, "R2", "board") == "symbol:R2"
    off = next(r for r in data["circuit"]["symbols"] if r not in data["pcb"]["placement"])
    for what, where in ((off, "model"), (off, "board"), ("roof", "model"), ("lid", "schematic"), ("R2", "kitchen")):
        try:
            view.find(data, what, where)
            raise AssertionError(f"found {what} in {where}")
        except CommandError:
            pass


def test_every_board_part_has_a_place_on_its_own_spot():
    from atlas.elec.board3d import board_solid
    data = Design(project()).data
    places = board_solid(data)
    at = data["pcb"]["placement"]["R2"]["at"]
    (x0, y0, z0), (x1, y1, z1) = places.places["R2"]
    assert x0 < at[0] < x1 and y0 < at[1] < y1 and x1 - x0 < 5 and z1 > z0


def test_looking_waits_for_the_app_and_says_when_none_answers():
    root = project()
    assert view.look(root, ["component:lid"], "model", wait=.3) is None

    def app():
        while (want := view.wanted(root)).get("tags") != ["symbol:R2"]:
            time.sleep(.02)
        view.answer(root, want["at"], "Zoomed")
    threading.Thread(target=app, daemon=True).start()
    assert view.look(root, ["symbol:R2"], "model", wait=5) == "Zoomed"


def test_pictures_go_to_claude_ahead_of_the_words():
    from atlas.agent.providers import _with_pictures
    f = project() / "a.jpg"
    f.write_bytes(b"xyz")

    async def first():
        return [m async for m in _with_pictures("hello", [str(f)], "m1")]
    (m,) = asyncio.run(first())
    a, b = m["message"]["content"]
    assert a["source"] == {"type": "base64", "media_type": "image/jpeg", "data": "eHl6"} and b["text"] == "hello"


def test_a_drawing_out_of_view_or_too_small_to_see_is_lost():
    d = Drawing()
    assert not d.lost(0, 0, 10, 10, 1), "there is nothing to go back to"
    d.hit("symbol:R1", "box", [(0, 0), (10, 4)])
    d.hit("wire:W1", "line", [(10, 2), (40, 2)])
    assert not d.lost(-5, -5, 50, 50, 1) and not d.lost(20, 1, 25, 3, 1) and not d.lost(2, 1, 3, 2, 1)
    assert d.lost(50, 0, 90, 40, 1) and d.lost(0, 10, 40, 30, 1), "beside it and above it"
    assert d.lost(-500, -500, 500, 500, 50), "a speck in the middle"


def test_box_takes_only_what_is_completely_inside():
    d = Drawing()
    d.hit("symbol:R1", "box", [(1, 1), (3, 3)])
    d.hit("symbol:R2", "box", [(3, 3), (9, 9)])
    d.hit("pin:R1.A", "point", [(1, 2)])
    assert d.within(0, 0, 5, 5, ("symbol",)) == ["symbol:R1"]


def test_assistant_tools_over_a_real_connection():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from atlas.agent.providers import atlas_server
    root = project()
    view.save_screen(root, "On the person's screen: the Model tab. Nothing is selected.")
    spec = atlas_server(root)

    async def go():
        async with stdio_client(StdioServerParameters(command=spec["command"], args=spec["args"], env={**os.environ, **spec["env"]})) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            text = lambda res: "\n".join(c.text for c in res.content if c.type == "text")
            assert "Model tab" in text(await s.call_tool("atlas_screen", {}))
            assert text(await s.call_tool("atlas_show", {"hide": ["base", "lid"]})) in ("Hidden now: base, lid", "Hidden now: lid, base")
            res = await s.call_tool("atlas_render", {"view": "model"})
            assert [c.type for c in res.content] == ["image", "text"], res
            assert "Left out" in text(res) and Path(text(res).split("Picture: ")[1].splitlines()[0]).exists()
            assert text(await s.call_tool("atlas_apply", {"commands": [{"do": "nonsense"}]})).startswith("Nothing was changed")
            assert json.loads(text(await s.call_tool("atlas_get", {})))["name"] == "Solar monitor"
            play = lambda *names: s.call_tool("atlas_look", {"names": list(names), "view": "simulation"})
            assert "no movement is saved" in text(await play("Open it"))
            moves.keep(root, {"name": "Open it", "ask": {}, "controls": []})
            assert "name one saved movement: Open it" in text(await play("Close it"))
            assert "Colosseum didn't answer" in text(await play("Open it"))
            assert view.wanted(root)["view"] == "simulation" and view.wanted(root)["tags"] == ["Open it"]

    asyncio.run(go())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
