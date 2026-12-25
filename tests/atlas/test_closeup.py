"""Close-ups of named things: the right place, text large enough to read, and the exact connections beside it."""
import copy
import sys
import tempfile
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "modules"))
from atlas.doc import CommandError, Design  # noqa: E402
from atlas.draw.closeup import FLAT, READABLE, TALL, area, label_pads, snapshot, unreadable  # noqa: E402
from atlas.draw.display import Drawing, picture  # noqa: E402
from atlas.draw.model_image import render_model  # noqa: E402
from atlas.draw.views import draw_view  # noqa: E402
from atlas.elec.circuit import Circuit  # noqa: E402

VIEWS = ("schematic", "wiring", "board")


@cache
def design(name="solar_monitor"):
    return Design(ROOT / "scripts/modules/atlas/examples" / name)


@cache
def drawing(view, name="solar_monitor"):
    return draw_view(design(name), view)


def look(view, *names, **options):
    return area(drawing(view), design().data, list(names), view, **options)


def covers(box, inner):
    return box[0] <= inner[0] and box[1] <= inner[1] and box[2] >= inner[2] and box[3] >= inner[3]


def refused(fn, *words):
    try:
        fn()
    except CommandError as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError(f"accepted, though it should say {words}")


def test_a_part_and_its_pins_are_inside_with_room_in_every_view():
    for view in VIEWS:
        d = drawing(view)
        box, others = look(view, "U1")
        mine = d.box({h.tag for h in d.hits if h.tag in ("symbol:U1", "part:U1") or h.tag.startswith(("pin:U1.", "pad:U1."))})
        assert covers(box, mine) and "U1" not in others, view
        assert box[2] - box[0] < .6 * (d.box()[2] - d.box()[0]), (view, "not much of a close-up")
        assert unreadable(label_pads(d) if view == "board" else d, box, 1400) == "", view
    assert {"RS", "C1"} <= set(look("board", "U1")[1]) | set(look("schematic", "U1")[1])


def test_every_part_gets_a_picture_with_legible_text():
    for name in ("solar_monitor", "nightlight"):
        data = design(name).data
        for view in ("schematic", "wiring"):
            d = drawing(view, name)
            for ref in data["circuit"]["symbols"]:
                box, _ = area(d, data, [ref], view)
                w, h = box[2] - box[0], box[3] - box[1]
                assert FLAT - 1e-6 <= h / w <= TALL + 1e-6, (name, view, ref, w, h)
                assert unreadable(d, box, 1400) == "", (name, view, ref)


def test_more_room_shows_more():
    small, big = look("schematic", "R1", room=2)[0], look("schematic", "R1", room=30)[0]
    assert covers(big, small) and big[2] - big[0] > small[2] - small[0]


def test_names_as_people_say_them():
    pin = Circuit(design().data).devices["U1"].pins[0]
    assert look("schematic", "u1") == look("schematic", "U1") == area(drawing("schematic"), design().data, "U1", "schematic")
    assert look("schematic", f"U1.{pin.num}")[0] == look("schematic", f"U1.{pin.name}")[0]
    assert look("schematic", "load")[0] == look("schematic", "LOAD")[0]


def test_a_wire_a_net_and_a_label():
    data, d = design().data, drawing("schematic")
    for wid, w in data["circuit"]["wires"].items():
        box, _ = look("schematic", wid)
        assert covers(box, d.box({f"wire:{wid}"})) and FLAT - 1e-6 <= (box[3] - box[1]) / (box[2] - box[0]) <= TALL + 1e-6
        look("wiring", wid)
    ckt = Circuit(data)
    box, others = look("schematic", "LOAD")
    assert covers(box, d.box({f"wire:{w}" for w in ckt.wires_on("LOAD")})) and "LOAD" not in others and others
    look("wiring", "GND"), look("board", "GND")
    lid = next(iter(data["circuit"]["labels"]))
    assert covers(look("schematic", lid)[0], d.box({f"label:{lid}"}))
    on_board = next(k for k, w in data["circuit"]["wires"].items() if all(w[e].split(".")[0] in data["pcb"]["placement"] for e in ("from", "to")))
    assert covers(look("board", on_board)[0], drawing("board").box({f"pad:{data['circuit']['wires'][on_board][e]}" for e in ("from", "to")}))


def test_two_far_apart_parts_are_both_in_the_picture():
    d = drawing("schematic")
    box, others = look("schematic", "PV1", "D1")
    assert covers(box, d.box({"symbol:PV1", "symbol:D1"})) and len(others) > 5 and not {"PV1", "D1"} & set(others)
    far = Drawing()
    far.text(0, 0, "3", .4, (0, 0, 0, 1))
    assert "closer together" in unreadable(far, (-100, -50, 100, 50), 1400)


def test_unknown_names_are_refused_with_help():
    refused(lambda: look("schematic", "R99"), "R99", "R1", "R2")
    refused(lambda: look("schematic", "U1.NOPE"), "U1", "NOPE", Circuit(design().data).devices["U1"].pins[0].name)
    refused(lambda: look("schematic", "lid"), "model")
    refused(lambda: look("schematic", "zzz"), "have:")
    refused(lambda: area(drawing("board"), design().data, ["R1"], "kitchen"), "schematic, wiring, board")
    refused(lambda: look("schematic"), "at least one")
    off = next(r for r in design().data["circuit"]["symbols"] if r not in design().data["pcb"]["placement"])
    refused(lambda: look("board", off), off, "isn't on the board")
    refused(lambda: snapshot(design().data, "schematic", ["R99"]), "R99")


def test_unreadable_agrees_with_the_picture():
    d = Drawing()
    d.text(5, 5, "12", .4, (0, 0, 0, 1))
    d.text(6, 6, "R1", 1.0, (0, 0, 0, 1))
    d.text(500, 500, "far", .001, (0, 0, 0, 1))
    box = (0, 0, 10, 8)
    assert unreadable(d, box, 1400) == ""
    width = int(READABLE / .4 * 12) - 5
    text = unreadable(d, box, width)
    assert text.startswith("1 of the 2 texts") and picture(d, width, box).size == (width, int(width * 10 / 12))
    tall = (0, 0, 10, 5000)
    k = picture(d, 1400, tall).size[1] / 5002
    assert f"{.4 * k:.1f} px" in unreadable(d, tall, 1400), "the height of a picture is limited"
    assert unreadable(Drawing(), None, 1400) == ""
    whole = unreadable(drawing("schematic"), None, 500)
    assert "Name the parts" in whole


def test_connections_beside_the_picture():
    data = design().data
    ckt = Circuit(data)
    text = snapshot(data, "schematic", ["U1", "R1", "GND"])
    assert "INA169" in text and "Ω" in next(r for r in text.splitlines() if r.startswith("R1:"))
    for p in ckt.devices["U1"].pins:
        row = next(r for r in text.splitlines() if f"{p.name} (pin {p.num})" in r)
        net = ckt.net_of[f"U1.{p.name}"]
        assert f"net {net}," in row and ("as above" in row or all(m in row for m in ckt.pins_on(net) if m != f"U1.{p.name}") or "more" in row), row
    wid, w = next(iter(data["circuit"]["wires"].items()))
    assert f"{wid}: {w['from']} to {w['to']}, net {ckt.net_of[w['from']]}" in snapshot(data, "schematic", [wid])
    assert f"net GND, {len(ckt.pins_on('GND'))} pins" in text
    assert "Not wired" in snapshot(data, "wiring", ["A1"])


def test_a_long_list_is_cut_and_says_so():
    data = copy.deepcopy(design().data)
    for i in range(80):
        data["circuit"]["symbols"][f"R{i + 100}"] = {"type": "R", "at": [i * 5, 80], "rot": 0, "mirror": False, "props": {"ohms": 100}}
    text = snapshot(data, "schematic", [f"R{i + 100}" for i in range(80)])
    assert len(text.splitlines()) < 80 and "Left out: " in text and "R179" not in text.splitlines()[0]


def test_narrow_pads_get_their_names():
    d = drawing("board")
    named = label_pads(d)
    pads = [h for h in d.hits if h.tag.startswith("pad:")]
    at = {(round(o.pts[0][0], 2), round(o.pts[0][1], 2)) for o in named.ops if o.kind == "text"}
    assert all((round((h.pts[0][0] + h.pts[1][0]) / 2, 2), round((h.pts[0][1] + h.pts[1][1]) / 2, 2)) in at for h in pads)
    assert len(label_pads(named).ops) == len(named.ops) and named.ops[:len(d.ops)] == d.ops


def test_model_close_up_shows_what_is_inside():
    from PIL import Image
    out = Path(tempfile.mkdtemp(prefix="atlas_test_")) / "a.png"
    whole = render_model(design(), out)
    assert len(whole) == 2 and whole == Image.open(out).size
    w, h, left_out = render_model(design(), out, around=["shield"])
    assert (w, h) == Image.open(out).size and "lid" in left_out and "in front" in left_out
    w, h, left_out = render_model(design(), out, angle="back", hidden=["screw_1"], around="lid")
    assert left_out == "", left_out
    w, h, left_out = render_model(design(), out, angle="front", only="uno", around=["uno"])
    assert left_out == ""
    assert "Still mostly hidden" in render_model(design(), out, around=["base", "lid", "uno"])[2]


def test_model_refuses_what_it_does_not_know():
    out = Path(tempfile.mkdtemp(prefix="atlas_test_")) / "a.png"
    refused(lambda: render_model(design(), out, angle="left"), "iso", "back", "top", "front", "side", "under")
    refused(lambda: render_model(design(), out, around=["roof"]), "roof", "lid")
    assert not out.exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
