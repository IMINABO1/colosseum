"""The built-in parts have the shape and pin order they are really sold with, measured against KiCad's library."""
import math
import sys
import tempfile
from pathlib import Path

import atlas.elec.board  # noqa: F401
from atlas.doc import CommandError, Design
from atlas.elec.circuit import Circuit
from atlas.elec.board import Board
from atlas.elec.footprints import FIXED, footprint
from atlas.elec.library import DEVICES
from atlas.importers import kicad, shelf
from atlas.importers.kicad import kid, kids
from atlas.rules import check

SAME = {"VI": "IN", "VO": "OUT", "A1": "MT1", "A2": "MT2"}
SOLD_AS = {"NPN": "Transistor_BJT:2N3904", "PNP": "Transistor_BJT:2N3906", "2N2222": "Transistor_BJT:PN2222A", "2N2907": "Transistor_BJT:2N3906", "BC547": "Transistor_BJT:BC547", "BC557": "Transistor_BJT:BC557",
           "TIP31": "Transistor_BJT:TIP120", "TIP120": "Transistor_BJT:TIP120", "2N7000": "Transistor_FET:2N7000", "IRLZ44N": "Transistor_FET:IRLZ44N", "IRF520": "Transistor_FET:IRF540N",
           "IRF540N": "Transistor_FET:IRF540N", "IRF9540": "Transistor_FET:IRF9540N", "NJFET": "Transistor_FET:MMBFJ111", "TRIAC": "Triac_Thyristor:BTA16-600B",
           "LM7805": "Regulator_Linear:LM7805_TO220", "LM7809": "Regulator_Linear:LM7809_TO220", "LM7812": "Regulator_Linear:LM7812_TO220", "AMS1117_3V3": "Regulator_Linear:AMS1117-3.3"}
DRAWN_FROM = {"TO-92_Wide": "Package_TO_SOT_THT:TO-92_Inline_Wide", "TO-220": "Package_TO_SOT_THT:TO-220-3_Vertical", "DO-35_7.62": "Diode_THT:D_DO-35_SOD27_P7.62mm_Horizontal",
              "DO-41_10.16": "Diode_THT:D_DO-41_SOD81_P10.16mm_Horizontal", "DO-201_15.24": "Diode_THT:D_DO-201AD_P15.24mm_Horizontal"}
CHANGED = [*(t for t in SOLD_AS if t != "AMS1117_3V3"), "PJFET", "IGBT", "D", "1N4148", "1N5819", "1N5408", "LM317", "LM741", "SEVEN_SEG_CC"]


def pins(id_):
    return {p["num"]: SAME.get(p["name"], p["name"]) for p in shelf.bring(id_)[0]["pins"]}


def test_every_leg_does_what_the_real_one_does():
    for type_, id_ in SOLD_AS.items():
        assert {p.num: p.name for p in DEVICES[type_].pins} == pins(id_), type_
    real = pins("Amplifier_Operational:LM741")
    assert {p.name: real[p.num] for p in DEVICES["LM741"].pins} == {"+": "+", "-": "-", "OUT": "6", "V+": "V+", "V-": "V-"}
    real = pins("Display_Character:LTS-6980HR")
    assert all(real[p.num] == p.name for p in DEVICES["SEVEN_SEG_CC"].pins if p.name != "COM") and real["3"][:3] == real["8"][:3]


def test_holes_are_where_the_real_legs_are():
    for own, theirs in DRAWN_FROM.items():
        # KiCad counts y downwards, and calls a diode's cathode pad 1 where Atlas calls it 2.
        real = {p[1]: p for p in kids(kicad._open(shelf.footprint_file(theirs)), "pad")}
        turn = {"1": "2", "2": "1"} if own.startswith("DO") else {n: n for n in real}
        mine = {p.num: p for p in footprint(own).pads}
        for a in real:
            for b in real:
                (ax, ay), (bx, by) = ([float(v) for v in kid(real[n], "at")[1:3]] for n in (a, b))
                p, q = mine[turn[a]], mine[turn[b]]
                assert math.isclose(math.dist((p.x, p.y), (q.x, q.y)), math.dist((ax, ay), (bx, by)), abs_tol=.01), own
                assert own.startswith("DO") or math.isclose(q.x - p.x, bx - ax, abs_tol=.01), own
            assert math.isclose(mine[turn[a]].drill, float(kid(real[a], "drill")[1]), abs_tol=.11), own


def test_every_part_that_can_go_on_a_board_has_a_pad_for_each_leg():
    for t, d in DEVICES.items():
        if d.footprint:
            fp = footprint(d.footprint)
            assert {p.num for p in d.pins if p.type != "no_connect"} <= {p.num for p in fp.pads}, t


def test_no_outline_is_smaller_than_its_part():
    for name in FIXED:
        fp = footprint(name)
        x0, y0, x1, y1 = fp.court
        if fp.court != (0, 0, 0, 0):
            for x, y, w, h in [(p.x, p.y, p.w, p.h) for p in fp.pads] + [(s[1], s[2], s[4], s[5] if s[0] == "box" else s[4]) for s in fp.body]:
                assert x0 - .01 <= x - w / 2 and x + w / 2 <= x1 + .01 and y0 - .01 <= y - h / 2 and y + h / 2 <= y1 + .01, name


def test_a_shape_with_its_legs_in_another_order_is_refused():
    with tempfile.TemporaryDirectory() as home:
        d = Design(Path(home))
        d.apply([{"do": "add_symbol", "type": t, "ref": r, "at": [x, 0]} for t, r, x in (("BC547", "Q1", 0), ("LDO", "U1", 12), ("IRF520", "Q2", 24))], "test")
        d.apply([{"do": "set_footprint", "ref": "U1", "footprint": "TO-220"}, {"do": "set_footprint", "ref": "Q1", "footprint": "PinHeader_1x03"}], "test")
        for ref, shape in (("Q1", "SOT-23"), ("Q2", "SOT-23"), ("Q2", "SOT-223")):
            try:
                d.apply([{"do": "set_footprint", "ref": ref, "footprint": shape}], "test")
            except CommandError as e:
                assert "another order" in str(e)
            else:
                raise AssertionError(f"{ref} took a {shape}")


def test_the_new_shapes_fit_on_a_board_even_one_made_at_home():
    with tempfile.TemporaryDirectory() as home:
        d = Design(Path(home))
        d.apply([{"do": "set_board", "size": [130, 150], "made": "home"}], "test")
        for i, t in enumerate(CHANGED):
            at = [12 + 24 * (i % 5), 14 + 24 * (i // 5)]
            d.apply([{"do": "add_symbol", "type": t, "at": [i * 12, 0], "ref": f"X{i}"}, {"do": "place_part", "ref": f"X{i}", "at": at}], "test")
        b = Board(Circuit(d.data))
        assert len(b.parts) == len(CHANGED)
        wrong = [f for f in check(d, ["board"]).findings if f.severity == "error"]
        assert not wrong, [(f.rule, f.message) for f in wrong[:5]]


def test_both_common_pads_of_a_display_are_joined():
    with tempfile.TemporaryDirectory() as home:
        d = Design(Path(home))
        d.apply([{"do": "add_symbol", "type": "SEVEN_SEG_CC", "ref": "DS1", "at": [0, 0]}, {"do": "add_symbol", "type": "R", "ref": "R1", "at": [12, 0]}, {"do": "connect", "a": "DS1.COM", "b": "R1.1"},
                 {"do": "set_board", "size": [60, 40]}, {"do": "place_part", "ref": "DS1", "at": [20, 20]}, {"do": "place_part", "ref": "R1", "at": [45, 20]}], "test")
        pads = [i for i in Board(Circuit(d.data)).items if i.id == "DS1.COM"]
        assert len(pads) == 2 and pads[0].net == pads[1].net is not None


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
