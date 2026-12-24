"""Parts from KiCad files: the files here are written by hand in KiCad's format, so nothing is copied from its libraries."""
import contextlib
import json
import sys
import tempfile
from pathlib import Path

from test_solve import build, sym, wire

import atlas.elec.board  # noqa: F401
from atlas import export, importers
from atlas.doc import CommandError, Design
from atlas.elec.board import Board
from atlas.elec.circuit import Circuit
from atlas.elec.footprints import footprint
from atlas.rules import check


def pin(kind, name, num, at="0 0 0"):
    return f'(pin {kind} line (at {at}) (length 2.54) (name "{name}") (number "{num}"))'


def symbol(name, *units, ref="U", extends="", **about):
    props = "".join(f'(property "{k}" "{v}" (at 0 0 0))' for k, v in {"Reference": ref, "Value": name, **about}.items())
    body = "".join(f'(symbol "{name}_{u}" {" ".join(pins)})' for u, pins in units)
    return f'(symbol "{name}" {f"""(extends "{extends}")""" if extends else ""} {props} {body})'


def library(*symbols):
    return f'(kicad_symbol_lib (version 20241209) (generator "test") {" ".join(symbols)})'


def pad(num, x, y, kind="smd", shape="rect", w=1.0, h=.6, more='(layers "F.Cu" "F.Paste" "F.Mask")', turn=0):
    return f'(pad "{num}" {kind} {shape} (at {x} {y} {turn}) (size {w} {h}) {more})'


def package(name, *pads):
    return f'(footprint "{name}" (layer "F.Cu") (fp_line (start -2 -3) (end 2 3) (layer "F.CrtYd")) (fp_circle (center -2 -2) (end -1.8 -2) (layer "F.SilkS")) {" ".join(pads)})'


SENSOR = symbol("SENS-1.2 A", ("0_1", []), ("1_1", [pin("power_in", "VDD", 1, "0 7.62 270"), pin("power_in", "GND", 2, "0 -7.62 90"), pin("passive", "GND", 3, "2.54 -7.62 90"),
                pin("bidirectional", "~{SDA}/P0.1", 4, "-7.62 2.54 0"), pin("input", "SCL", 5, "-7.62 0 0"), pin("tri_state", "~", 6, "7.62 0 180")]),
                Footprint="My_Lib:SENS", Datasheet="https://example.com/sens.pdf", Description="Senses things")
SIX = [pad(k + 1, -1 if k < 3 else 1, -1 + k % 3) for k in range(6)]


@contextlib.contextmanager
def files(**texts):
    """Each keyword is a file: two underscores for a dot, three for a folder."""
    with tempfile.TemporaryDirectory() as folder:
        for name, text in texts.items():
            path = Path(folder) / name.replace("___", "/").replace("__", ".")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        yield Path(folder)


def refused(says, *args, **kw):
    try:
        importers.bring(*args, **kw)
    except CommandError as e:
        assert says in str(e), f"{e} doesn't say {says!r}"
    else:
        raise AssertionError(f"accepted what should be refused for {says!r}")


def test_a_symbol_and_its_footprint_become_a_part():
    with files(lib__kicad_sym=library(SENSOR), My_Lib__pretty___SENS__kicad_mod=package("SENS", *SIX)) as f:
        made, notes = importers.bring(f / "lib.kicad_sym")
    pins = {p["num"]: (p["name"], p["type"], p["side"]) for p in made["pins"]}
    assert pins == {"1": ("VDD", "power_in", "right"), "2": ("GND", "ground", "right"), "3": ("GND_3", "ground", "right"), "4": ("~SDA/P0_1", "bidirectional", "left"),
                    "5": ("SCL", "input", "left"), "6": ("6", "bidirectional", "right")}
    assert [p["num"] for p in made["pins"] if p["side"] == "right"] == ["1", "6", "2", "3"], "supplies on top, grounds below"
    assert made["type"] == "SENS-1_2_A" and made["source"].startswith("https://example.com") and made["footprint"]["name"] == "My_Lib:SENS"
    assert any("no electrical limits" in n for n in notes) and any("how tall" in n for n in notes)
    d = build(made, sym("SENS-1_2_A", "U1"), sym("R", "R1"), wire("U1.SCL", "R1.1"), wire("U1.VDD", "R1.2"))
    assert "E16" in {f.rule for f in check(d, ["elec"]).findings}, "a part without limits is never passed as fine"


def test_the_same_file_always_gives_the_same_part():
    with files(lib__kicad_sym=library(SENSOR)) as f:
        assert json.dumps(importers.bring(f / "lib.kicad_sym")) == json.dumps(importers.bring(f / "lib.kicad_sym"))


def test_a_footprint_is_seen_from_the_same_side():
    with files(a__kicad_sym=library(SENSOR), a__kicad_mod=package("A", *SIX)) as f:
        made, _ = importers.bring(f / "a.kicad_sym", footprint=str(f / "a.kicad_mod"), height=1.5)
    at = {p[0]: (p[1], p[2]) for p in made["footprint"]["pads"]}
    assert at["1"] == (-1, 1) and at["3"] == (-1, -1) and at["4"] == (1, 1), "KiCad counts y downwards"
    assert made["footprint"]["height"] == 1.5


def test_parts_based_on_another_in_both_layouts():
    child = symbol("SENS-2", extends="SENS-1.2 A", Datasheet="https://example.com/two.pdf")
    with files(old__kicad_sym=library(SENSOR, child), new__kicad_symdir___base__kicad_sym=library(SENSOR.replace("SENS-1.2 A", "base")),
               new__kicad_symdir___SENS_2__kicad_sym=library(child.replace("SENS-2", "SENS_2").replace("SENS-1.2 A", "base"))) as f:
        a, _ = importers.bring(f / "old.kicad_sym", "SENS-2")
        b, _ = importers.bring(f / "new.kicad_symdir" / "SENS_2.kicad_sym")
        c, _ = importers.bring(f / "new.kicad_symdir", "SENS_2")
        assert a["pins"] == b["pins"] == c["pins"] and len(a["pins"]) == 6 and a["source"] == b["source"] == "https://example.com/two.pdf"
        (f / "new.kicad_symdir" / "base.kicad_sym").rename(f / "gone")
        refused("based on base", f / "new.kicad_symdir" / "SENS_2.kicad_sym")


def test_gates_are_joined_and_numbers_shared_by_one_pin_are_split():
    gates = symbol("DUAL", ("1_1", [pin("input", "+", 3), pin("output", "~", 1)]), ("1_2", [pin("input", "other style", 9)]), ("2_1", [pin("input", "+", 5), pin("output", "~", 7)]),
                   ("3_1", [pin("power_in", "V+", 8), pin("power_in", "GND", "[4,10-12]")]))
    with files(a__kicad_sym=library(gates)) as f:
        made, notes = importers.bring(f / "a.kicad_sym")
    assert {p["num"]: p["name"] for p in made["pins"]} == {"3": "+", "1": "1", "5": "+_5", "7": "7", "8": "V+", "4": "GND", "10": "GND_10", "11": "GND_11", "12": "GND_12"}
    assert "3 pieces" in notes[0]


def test_parts_out_of_a_schematic_and_no_power_symbols():
    flag = '(symbol "power:GND" (power) (property "Reference" "#PWR" (at 0 0 0)) (symbol "GND_1_1" ' + pin("power_in", "GND", 1) + "))"
    with files(a__kicad_sch=f'(kicad_sch (version 20250114) (lib_symbols {SENSOR.replace("SENS-1.2 A", "Lib:SENS", 1)} {flag}))') as f:
        assert list(importers.look(f / "a.kicad_sch")) == ["Lib:SENS"]
        assert importers.bring(f / "a.kicad_sch")[0]["type"] == "Lib_SENS"


def test_a_diode_never_borrows_atlas_pads():
    two = lambda name, lib: symbol(name, ("1_1", [pin("passive", "K", 1), pin("passive", "A", 2)]), ref="D", Footprint=lib)
    with files(a__kicad_sym=library(two("D1X", "Diode_SMD:D_SMA"), two("D2X", "Package_TO_SOT_SMD:SOT-23"), two("D3X", "My_Lib:D_SMA"))) as f:
        kicads = importers.bring(f / "a.kicad_sym", "D1X")[0]["footprint"]
        assert isinstance(kicads, dict) and kicads["name"] == "Diode_SMD:D_SMA", "KiCad's pad 1 is the cathode and Atlas's is the anode"
        made, notes = importers.bring(f / "a.kicad_sym", "D3X")
        assert made["footprint"] is None and "wasn't found" in notes[0]
        assert importers.bring(f / "a.kicad_sym", "D2X")[0]["footprint"] == "SOT-23"


def test_footprints_atlas_cannot_make_are_refused_not_bent():
    through = '(drill oval 0.6 1.2) (layers "*.Cu" "*.Mask")'
    cases = {"slot": pad(6, 1, 1, "thru_hole", "oval", 1, 2, through), "underside": pad(6, 1, 1, more='(layers "B.Cu")'), "turned 30": pad(6, 1, 1, turn=30),
             "off centre": pad(6, 1, 1, "thru_hole", "rect", 2, 2, '(drill 0.8 (offset 0.3 0)) (layers "*.Cu")'), "would touch": pad(6, 1, .5), "no pad for pin 6": ""}
    for says, last in cases.items():
        with files(a__kicad_sym=library(SENSOR), a__kicad_mod=package("A", *SIX[:5], last)) as f:
            refused(says, f / "a.kicad_sym", footprint=str(f / "a.kicad_mod"))
    with files(a__kicad_sym=library(SENSOR), My_Lib__pretty___SENS__kicad_mod=package("SENS", *SIX[:5], cases["slot"])) as f:
        made, notes = importers.bring(f / "a.kicad_sym")
        assert made["footprint"] is None and "slot" in notes[0], "the part still comes, without its footprint"


def test_files_atlas_cannot_read_say_what_to_do():
    with files(a__SchLib="x", b__ms14="x", c__kicad_sym="(kicad_symbol_lib (symbol", d__kicad_sym=library(SENSOR, SENSOR.replace("SENS-1.2 A", "OTHER")), e__kicad_mod=package("E", *SIX)) as f:
        refused("Open a.SchLib in KiCad", f / "a.SchLib")
        refused("not .ms14", f / "b.ms14")
        refused("cut short", f / "c.kicad_sym")
        refused("2 parts; name one", f / "d.kicad_sym")
        refused("OTHER", f / "d.kicad_sym", "oth")
        refused("is a footprint", f / "e.kicad_mod")
        refused("no file at", f / "nothing.kicad_sym")


def imported_board():
    hole = pad("", 0, 2.5, "np_thru_hole", "circle", 2, 2, '(drill 2) (layers "*.Cu" "*.Mask")')
    with files(a__kicad_sym=library(SENSOR), a__kicad_mod=package("A", *SIX, hole, pad("", 0, 0, more='(layers "F.Paste")'))) as f:
        made, _ = importers.bring(f / "a.kicad_sym", footprint=str(f / "a.kicad_mod"))
    d = build(made, sym("SENS-1_2_A", "U1"), sym("R", "R1", ohms=4700), wire("U1.SCL", "R1.1"), wire("U1.VDD", "R1.2"))
    for i, c in enumerate([{"do": "set_board", "size": [30, 20]}, {"do": "place_part", "ref": "U1", "at": [10, 10]}, {"do": "place_part", "ref": "R1", "at": [20, 10]}]):
        d._one(c, i)
    return d


def test_an_imported_footprint_travels_with_the_design():
    d = imported_board()
    assert d._one({"do": "autoroute"}, 0) == {"unfinished": []}
    saved = json.loads(json.dumps(d.data))
    from atlas.elec import footprints
    footprints._brought.clear()
    footprints._made.pop("KiCad:a")
    footprints.FIXED.pop("KiCad:a")
    again = Design.from_data(saved)
    assert not check(again, ["board"]).errors and len(Board(Circuit(again.data)).parts["U1"].pads) == 7


def test_a_hole_without_copper_is_drilled_and_gets_none():
    d = imported_board()
    b = Board(Circuit(d.data))
    assert [(i.kind, i.net, i.drill) for i in b.items if i.kind == "hole"] == [("hole", None, 2.0)]
    assert "P05" not in {f.rule for f in check(d, ["board"]).findings}
    with tempfile.TemporaryDirectory() as folder:
        export.gerber(d, Path(folder))
        read = lambda name: (Path(folder) / name).read_text()
        assert "C2.000" in read("board.drl") and "C,2.1000" in read("board-F_Mask.gts") and "C,2.0000" not in read("board-F_Cu.gtl")


def test_behaviour_is_added_without_touching_the_pins():
    d = imported_board()
    before = json.dumps(d.data["circuit"]["devices"]["SENS-1_2_A"]["pins"])
    d._one({"do": "set_behaviour", "type": "SENS-1_2_A", "props": {"amps": .01, "v_min": 3.0, "v_max": 3.6, "v_abs_max": 4.0}, "model": [["LOAD", "VDD", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"]]}, 0)
    spec = d.data["circuit"]["devices"]["SENS-1_2_A"]
    assert json.dumps(spec["pins"]) == before and spec["props"]["part"] == "SENS-1.2 A" and spec["origin"].startswith("KiCad:") and footprint("KiCad:a")
    for bad, says in ((("R", {}), "device of this design"), (("SENS-1_2_A", {"model": [["LOAD", "NOPE", "GND", 1, 1, 1, 1]]}), "NOPE")):
        try:
            d._one({"do": "set_behaviour", "type": bad[0], "props": {}, "model": [], **bad[1]}, 0)
        except CommandError as e:
            assert says in str(e)
        else:
            raise AssertionError(bad)


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
