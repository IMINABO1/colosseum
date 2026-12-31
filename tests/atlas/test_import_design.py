"""Whole KiCad projects: small ones written by hand here, each testing one way KiCad joins pins or draws a board."""
import json
import sys
import tempfile
from pathlib import Path

from test_import import files

import atlas.elec.arrange  # noqa: F401
import atlas.elec.board  # noqa: F401
from atlas import importers, release
from atlas.doc import CommandError, Design
from atlas.elec.circuit import Circuit
from atlas.importers.kicad_design import _value
from atlas.rules import Context, check

G = 2.54


def lib(name, *units, ref="U", power=False):
    """A library symbol. Each unit is its number and its pins: (number, name, x, y, type), in KiCad's y-up mm."""
    body = "".join(f'(symbol "{name}_{u}_1" {" ".join(f"""(pin {kind} line (at {x} {y} 0) (length 0) (name "{n}") (number "{num}"))""" for num, n, x, y, kind in pins)})' for u, pins in units)
    return f'(symbol "T:{name}" {"(power)" if power else ""} (property "Reference" "{ref}" (at 0 0 0)) (property "Value" "{name}" (at 0 0 0)) {body})'


TWO = [("1", "~", 0, G, "passive"), ("2", "~", 0, -G, "passive")]
LIBS = [lib("R", (1, TWO), ref="R"), lib("C", (1, TWO), ref="C"), lib("LED", (1, [("1", "K", 0, -G, "passive"), ("2", "A", 0, G, "passive")]), ref="D"),
        lib("VCC", (1, [("1", "VCC", 0, 0, "power_in")]), ref="#PWR", power=True), lib("GND", (1, [("1", "GND", 0, 0, "power_in")]), ref="#PWR", power=True),
        lib("AMP", (1, [("1", "OUT", 5.08, 0, "output"), ("2", "-", -5.08, -G, "input"), ("3", "+", -5.08, G, "input")]),
            (2, [("7", "OUT", 5.08, 0, "output"), ("6", "-", -5.08, -G, "input"), ("5", "+", -5.08, G, "input")]), (3, [("8", "V+", 0, G, "power_in"), ("4", "V-", 0, -G, "power_in")])),
        lib("BUSSED", (1, [(str(k + 1), f"D{k}", 0, -k * G, "bidirectional") for k in range(2)]))]


def part(name, ref, x, y, value="", unit=1, paths=("/root",), footprint=""):
    refs = ref if isinstance(ref, (list, tuple)) else [ref] * len(paths)
    used = "".join(f'(path "{p}" (reference "{r}") (unit {unit}))' for p, r in zip(paths, refs))
    return (f'(symbol (lib_id "T:{name}") (at {x} {y} 0) (unit {unit}) (uuid "{refs[0]}-{unit}-{x}-{y}") (property "Reference" "{refs[0]}" (at 0 0 0)) (property "Value" "{value or name}" (at 0 0 0)) '
            f'(property "Footprint" "{footprint}" (at 0 0 0)) (instances (project "p" {used})))')


def line(*pts, kind="wire"):
    return "".join(f'({kind} (pts (xy {a[0]} {a[1]}) (xy {b[0]} {b[1]})) (uuid "{kind}{a}{b}"))' for a, b in zip(pts, pts[1:]))


def tag(kind, name, x, y):
    return f'({kind} "{name}" (at {x} {y} 0) (uuid "{kind}{name}{x}{y}"))'


def child(name, file, uuid, *pins):
    return f'(sheet (at 200 200) (size 20 20) (uuid "{uuid}") (property "Sheetname" "{name}" (at 0 0 0)) (property "Sheetfile" "{file}" (at 0 0 0)) {" ".join(f"""(pin "{n}" passive (at {x} {y} 0))""" for n, x, y in pins)})'


def page(*items, uuid="root", version=20250114):
    return f'(kicad_sch (version {version}) (generator "test") (uuid "{uuid}") (paper "A4") (lib_symbols {" ".join(LIBS)}) {" ".join(items)})'


def nets(data) -> set:
    """Which pins are joined, whatever the nets are called. Single pins are left out."""
    ckt = Circuit(data)
    return {frozenset(p) for p in ({k for k, n in ckt.net_of.items() if n == net and "." in k} for net in set(ckt.net_of.values())) if len(p) > 1}


def opened(board=False, **texts):
    with files(**texts) as f:
        return importers.whole(f / "p.kicad_sch", board)


def joined(*groups):
    return {frozenset(g.split()) for g in groups}


def test_wires_power_and_labels_join_what_kicad_joins():
    data, notes = opened(p__kicad_sch=page(part("VCC", "#PWR1", 50, 50), part("R", "R1", 50, 50 + G, "4k7"), line((50, 50 + 2 * G), (50, 70)), part("LED", "D1", 50, 70 + G), part("GND", "#PWR2", 50, 70 + 2 * G),
                                               part("R", "R2", 80, 50, "10k"), part("VCC", "#PWR3", 80, 50 - G), tag("label", "MID", 80, 50 + G), part("C", "C1", 100, 50, "100nF/16V"), tag("label", "MID", 100, 50 - G),
                                               part("GND", "#PWR4", 100, 50 + G)))
    assert nets(data) == joined("R1.1 R2.1", "R1.2 D1.A", "D1.K C1.2", "R2.2 C1.1"), nets(data)
    s = data["circuit"]["symbols"]
    assert (s["R1"]["type"], s["R1"]["props"]["ohms"]) == ("R", 4700) and s["D1"]["type"] == "LED"
    assert s["C1"]["props"]["farads"] == 1e-7 and s["C1"]["props"]["volts_max"] == 16
    assert any("Colosseum assumed" in n for n in notes)


def test_a_wire_crossing_another_joins_only_at_a_dot():
    across = [part("R", "R1", 50, 50), part("R", "R2", 50, 70), line((50, 50 + G), (50, 70 - G)), part("R", "R3", 30, 60 + G), part("R", "R4", 70, 60 + G), line((30, 60), (70, 60))]
    apart, _ = opened(p__kicad_sch=page(*across))
    assert nets(apart) == joined("R1.2 R2.1", "R3.1 R4.1")
    dotted, _ = opened(p__kicad_sch=page(*across, '(junction (at 50 60) (uuid "j"))'))
    assert nets(dotted) == joined("R1.2 R2.1 R3.1 R4.1")


def test_a_sheet_used_twice_gives_two_sets_of_parts_with_nets_of_their_own():
    both = ("/root/a", "/root/b")
    inside = page(tag("hierarchical_label", "IN", 50, 50 - G), part("R", ["R1", "R11"], 50, 50, "1k", paths=both), tag("label", "SIG", 50, 50 + G), part("R", ["R2", "R12"], 80, 50, "1k", paths=both),
                  tag("label", "SIG", 80, 50 - G), tag("global_label", "ALL", 80, 50 + G), uuid="kid")
    top = page(child("one", "kid.kicad_sch", "a", ("IN", 200, 205)), child("two", "kid.kicad_sch", "b", ("IN", 200, 215)), part("R", "R9", 150, 205 + G, "1k"), line((150, 205), (200, 205)),
               part("R", "R8", 150, 215 + G, "1k"), line((150, 215), (200, 215)))
    data, _ = opened(p__kicad_sch=top, kid__kicad_sch=inside)
    assert nets(data) == joined("R9.1 R1.1", "R8.1 R11.1", "R1.2 R2.1", "R11.2 R12.1", "R2.2 R12.2"), nets(data)


def test_a_bus_carries_each_of_its_signals():
    wired = lambda ref, x: [part("BUSSED", ref, x, 50), *(line((x, 50 + k * G), (x + 5, 50 + k * G)) + tag("label", f"D{k}", x + 5, 50 + k * G) + f'(bus_entry (at {x + 5} {50 + k * G}) (size 2.54 2.54) (uuid "e{ref}{k}"))' for k in range(2))]
    bus = line((57.54, 50), (57.54, 80), (97.54, 80), (97.54, 50), kind="bus") + tag("label", "D[0..1]", 57.54, 70)
    data, _ = opened(p__kicad_sch=page(*wired("U1", 50), *wired("U2", 90), bus))
    assert nets(data) == joined("U1.D0 U2.D0", "U1.D1 U2.D1"), nets(data)


def test_a_chip_drawn_in_pieces_is_one_part():
    data, _ = opened(p__kicad_sch=page(part("AMP", "U1", 50, 50), part("AMP", "U1", 90, 50, unit=2), part("AMP", "U1", 120, 50, unit=3), line((55.08, 50), (70, 50), (70, 50 - G), (84.92, 50 - G)),
                                       part("VCC", "#PWR1", 120, 50 - G), part("R", "R1", 150, 50), part("VCC", "#PWR2", 150, 50 - G)))
    c = data["circuit"]
    assert set(c["symbols"]) == {"U1", "R1"}
    ckt = Circuit(data)
    assert len(ckt.body_boxes("U1")) == 3, "each piece keeps its own place on the sheet"
    at = {p.num: p.name for p in ckt.devices["U1"].pins}
    assert nets(data) == joined(f"U1.{at['1']} U1.{at['5']}", f"U1.{at['8']} R1.1"), nets(data)


def pad(num, x, y, net="", kind="smd", shape="rect", w=1.0, h=1.0, drill="", side="F"):
    return f'(pad "{num}" {kind} {shape} (at {x} {y}) (size {w} {h}) {drill} (layers {"*.Cu" if kind != "smd" else f"{side}.Cu"}) {net})'


def foot(ref, x, y, *pads, rot=0, side="F"):
    return f'(footprint "T:{ref}" (layer "{side}.Cu") (at {x} {y} {rot}) (property "Reference" "{ref}" (at 0 0 0)) (fp_rect (start -3 -1.5) (end 3 1.5) (layer "{side}.CrtYd")) {" ".join(pads)})'


def two(a, b, **how):
    return pad(1, -2, 0, a, **how), pad(2, 2, 0, b, **how)


A, B, GND = '(net 1 "A")', '(net 2 "B")', '(net 3 "GND")'
TRIO = page(part("R", "R1", 50, 50, "1k"), part("R", "R2", 50, 50 + 2 * G, "1k"), part("R", "R3", 50, 50 + 4 * G, "1k"), part("GND", "#PWR1", 50, 50 + 5 * G))


def board(*items, layers=2, edge=((100, 100), (140, 100), (140, 120), (100, 120))):
    more = " ".join(f'({k} "In{k}.Cu" signal)' for k in range(1, layers - 1))
    sides = "".join(f'(gr_line (start {a[0]} {a[1]}) (end {b[0]} {b[1]}) (layer "Edge.Cuts"))' for a, b in zip(edge, [*edge[1:], edge[0]]))
    return f'(kicad_pcb (version 20241229) (general (thickness 1.6)) (layers (0 "F.Cu" signal) {more} (31 "B.Cu" signal)) (net 0 "") {A} {B} {GND} {sides} {" ".join(items)})'


PLACED = [foot("R1", 110, 105, *two("", A)), foot("R2", 120, 110, *two(A, B), rot=90), foot("R3", 130, 105, *two(B, GND))]


def test_a_board_keeps_its_edge_parts_tracks_and_fill():
    track = '(segment (start 112 105) (end 120 112) (width 0.3) (layer "F.Cu") (net 1)) (segment (start 120 108) (end 128 105) (width 0.3) (layer "B.Cu") (net 2)) ' \
            '(via (at 120 108) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 2)) (via (at 128 105) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 2))'
    fill = '(zone (net 3) (net_name "GND") (layer "B.Cu") (connect_pads (clearance 0.3)) (polygon (pts (xy 100 100) (xy 140 100) (xy 140 120) (xy 100 120))))'
    with files(p__kicad_sch=TRIO, p__kicad_pcb=board(*PLACED, track, fill, '(gr_circle (center 103 103) (end 104.6 103) (layer "Edge.Cuts"))')) as f:
        d = Design.from_data(importers.whole(f / "p.kicad_pcb")[0])
    b, p = Context(d).board, d.data["pcb"]
    assert sorted(map(tuple, p["outline"])) == [(0, 0), (0, 20), (40, 0), (40, 20)] and p["holes"] == [{"at": [3, 17], "d": 3.2}]
    spots = {i.id: tuple(round(v, 3) for v in i.center) for i in b.items if i.kind == "pad"}
    assert spots["R1.2"] == (12, 15) and spots["R2.1"] == (20, 8) and spots["R2.2"] == (20, 12), spots
    assert len(p["tracks"]) == 2 and len(p["vias"]) == 2 and [z["layer"] for z in p["pours"]] == ["bottom"]
    assert not [x.message for x in check(d, ("board",)).findings if x.severity == "error"], [x.message for x in check(d, ("board",)).errors]


def test_what_a_board_cannot_hold_is_left_off_and_said():
    parts = [foot("R1", 110, 105, *two("", A, side="B"), side="B"), foot("R2", 120, 110, *two(A, B), rot=30), foot("R3", 130, 105, *two(B, GND, kind="thru_hole", drill="(drill oval 0.5 0.9)"))]
    data, notes = importers_whole(board(*parts, '(segment (start 112 105) (end 120 112) (width 0.3) (layer "In1.Cu") (net 1))', layers=8))
    assert set(data["pcb"]["placement"]) == {"R1"} and not data["pcb"]["tracks"] and set(data["circuit"]["symbols"]) == {"R1", "R2", "R3"}
    assert data["pcb"]["placement"]["R1"]["side"] == "bottom" and "layers" not in data["pcb"]
    for says in ("multiple of 90", "slot", "8 copper layers"):
        assert any(says in n for n in notes), (says, notes)


CUT_OUT = "".join(f'(gr_line (start {a} {b}) (end {c} {d}) (layer "Edge.Cuts"))' for a, b, c, d in ((104, 114, 108, 114), (108, 114, 108, 118), (108, 118, 104, 118), (104, 118, 104, 114)))
BLIND = '(via blind (at 125 115) (size 0.6) (drill 0.3) (layers "F.Cu" "In1.Cu") (net 3))'
KEEP_OUT = '(zone (net 0) (net_name "") (layer "F.Cu") (keepout (tracks not_allowed)) (polygon (pts (xy 130 112) (xy 138 112) (xy 138 118))))'
ANTENNA = '(gr_line (start 132 116) (end 136 116) (width 0.3) (layer "F.Cu"))'


def test_what_an_import_lost_is_open_until_somebody_accepts_it():
    with files(p__kicad_sch=TRIO, p__kicad_pcb=board(*PLACED, CUT_OUT, BLIND, KEEP_OUT, ANTENNA, layers=4)) as f, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        d = Design(Path(home))
        d.apply({"do": "import_design", "file": str(f / "p.kicad_pcb")})
        lost = lambda: {x.where["items"][0]: x for x in check(d).findings if x.rule == "P17"}
        assert set(lost()) == {"cut-outs", "vias", "keep-outs", "copper-drawings"} and all(x.severity == "warning" and "p.kicad_pcb" in x.fix for x in lost().values()), lost()
        d.apply({"do": "autoroute"})
        d.apply({"do": "dismiss_import_notes"})
        assert d.data["imported"]["notes"] == [] and len(lost()) == 4, "hiding the notes hides no loss"
        rows = lambda: {r["id"].partition(":")[2]: r["state"] for r in release.review(d)["rows"] if r["id"].startswith("P17")}
        assert set(rows().values()) == {"unmeasured"} and not release.review(d)["ready"]
        d.apply([{"do": "waive", "finding": x.key, "reason": "drawn again by hand"} for x in lost().values()])
        assert set(rows().values()) == {"waived"} and release.review(d)["ready"], release.in_words(release.review(d))


def test_a_plain_import_loses_nothing():
    with files(p__kicad_sch=TRIO, p__kicad_pcb=board(*PLACED)) as f, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        d = Design(Path(home))
        d.apply({"do": "import_design", "file": str(f / "p.kicad_pcb")})
        assert d.data["imported"]["lost"] == [] and not {x.rule for x in check(d).findings} & {"E24", "P17"}
        d.data["imported"] = {"from": "p.kicad_pcb", "notes": ["said by an older Atlas"]}
        assert [x.title for x in check(d).findings if x.rule == "P17"] == ["Import from before"]
        d.apply({"do": "dismiss_import_notes"})
        assert [x.title for x in check(d).findings if x.rule == "P17"] == ["Import from before"]


def test_rules_that_kicad_keeps_for_some_nets_are_a_loss():
    one = {"name": "Default", "clearance": .2, "track_width": .25}
    for classes, own, lost in (([one], "", False), ([one, {**one, "name": "Same"}], "(version 1)", False), ([one, {**one, "name": "Mains", "clearance": 3}], "", True), ([one], '(version 1) (rule "far" (constraint clearance (min 3mm)))', True)):
        with files(p__kicad_sch=TRIO, p__kicad_pcb=board(*PLACED), p__kicad_pro=json.dumps({"net_settings": {"classes": classes}}), p__kicad_dru=own) as f:
            notes = importers.whole(f / "p.kicad_pcb")[1]
            assert ("rules" in {getattr(n, "kind", "") for n in notes}) == lost, (classes, own, notes)


def test_what_the_circuit_lost_is_told_apart_from_the_board():
    with files(p__kicad_sch=page(child("Gone", "gone.kicad_sch", "s1"), part("R", "R1", 0, 0, "1k"))) as f, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        d = Design(Path(home))
        d.apply({"do": "import_design", "file": str(f / "p.kicad_sch")})
        assert ["sheets"] in [x.where["items"] for x in check(d).findings if x.rule == "E24"] and "P17" not in {x.rule for x in check(d).findings}


def importers_whole(pcb):
    with files(p__kicad_sch=TRIO, p__kicad_pcb=pcb) as f:
        return importers.whole(f / "p.kicad_pcb")


def test_rounded_pads_keep_their_corners():
    data, _ = importers_whole(board(foot("R1", 110, 105, *two("", A, shape="oval", w=2, h=1)), foot("R2", 120, 110, *(q.replace("(layers", "(roundrect_rratio 0.25) (layers") for q in two(A, B, shape="roundrect"))), PLACED[2]))
    items = {i.id: i for i in Context(Design.from_data(data)).board.items}
    assert (len(items["R1.1"].pts), items["R1.1"].r) == (2, .5) and (len(items["R2.1"].pts), items["R2.1"].r) == (4, .25) and items["R3.1"].r == 0
    x0, y0, x1, y1 = items["R1.1"].box
    assert (round(x1 - x0, 6), round(y1 - y0, 6)) == (2, 1)


def refused(says, do):
    try:
        do()
    except CommandError as e:
        assert says in str(e), f"{e} doesn't say {says!r}"
    else:
        raise AssertionError(f"accepted what should be refused for {says!r}")


def test_a_command_fills_an_empty_design_and_nothing_else():
    with files(p__kicad_sch=TRIO, p__kicad_pcb=board(*PLACED), old__sch="EESchema Schematic File Version 4", x__PcbDoc="x", y__ms14="x", broken__kicad_sch="(kicad_sch (version 1") as f, tempfile.TemporaryDirectory() as home:
        d = Design(Path(home))
        go = lambda name, on=None: (on or d).apply([{"do": "import_design", "file": str(f / name)}], "test")
        for name, says in (("nothing.kicad_sch", "no file"), ("old.sch", "in KiCad"), ("x.PcbDoc", "Altium"), ("y.ms14", "not .ms14"), ("broken.kicad_sch", "")):
            refused(says, lambda name=name: go(name))
            assert not d.data["circuit"]["symbols"]
        assert go("p.kicad_pcb")[0] and d.data["name"] == "p" and set(d.data["pcb"]["placement"]) == {"R1", "R2", "R3"}
        assert d.data["assembly"]["components"]["board"]["part"] == "board", "the board shows in 3D"
        refused("already has", lambda: go("p.kicad_sch"))
        again = Design(Path(home))
        assert json.dumps(again.data) == json.dumps(d.data), "it is the same after closing and opening"
        d.undo()
        assert not d.data["circuit"]["symbols"] and not d.data["pcb"].get("outline") and "imported" not in d.data


def test_an_imported_design_can_be_edited():
    with files(p__kicad_sch=TRIO, p__kicad_pcb=board(*PLACED)) as f, tempfile.TemporaryDirectory() as home:
        d = Design(Path(home))
        d.apply([{"do": "import_design", "file": str(f / "p.kicad_sch")}], "test")
        was = nets(d.data)
        d.apply([{"do": "move_symbol", "ref": "R1", "at": [90, -60], "rot": 90}, {"do": "place_part", "ref": "R3", "at": [30, 6], "rot": 180}, {"do": "autoroute"}, {"do": "arrange"}], "test")
        assert nets(d.data) == was and not [x for x in check(d, ("board",)).findings if x.rule == "P03"]


def test_a_part_kicad_describes_comes_in_with_its_limits():
    pins = [("1", "GND", 0, -G, "power_in"), ("2", "VO", 5.08, 0, "power_out"), ("3", "VI", -5.08, 0, "power_in")]
    symbol = lib("AMS1117-3.3", (1, pins)).replace("T:AMS", "Regulator_Linear:AMS", 1)
    text = page(part("AMS1117-3.3", "U1", 50, 50), part("BUSSED", "U2", 90, 50)).replace('(lib_id "T:AMS', '(lib_id "Regulator_Linear:AMS')
    for key in ("Description", "ki_description"):
        words = f'(property "{key}" "1A Low Dropout regulator, positive, 3.3V fixed output, SOT-223" (at 0 0 0)) (symbol "AMS1117-3.3_1_1"'
        d = opened(p__kicad_sch=text.replace("(lib_symbols ", "(lib_symbols " + symbol.replace('(symbol "AMS1117-3.3_1_1"', words)))
        spec = {k: d[0]["circuit"]["devices"][s["type"]] for k, s in d[0]["circuit"]["symbols"].items()}
        assert spec["U1"]["props"]["volts"] == 3.3 and spec["U1"]["model"][0][0] == "REG" and "theta_ja" in spec["U1"]["assumed"], key
        assert not spec["U2"]["model"]


def test_values_are_read_or_refused_never_guessed():
    for kind, text, want in (("R", "4k7", 4700), ("R", "10K", 10000), ("R", "0R1", .1), ("R", "330", 330), ("R", "2,2k", 2200), ("C", "100nF", 1e-7), ("C", "4u7", 4.7e-6), ("C", "22 pF", 2.2e-11), ("L", "10uH", 1e-5)):
        got = _value(kind, text)
        assert got and abs(next(iter(got.values())) - want) < want * 1e-6, (text, got)
    for kind, text in (("R", "DNP"), ("R", "R"), ("C", "100"), ("C", "CAP"), ("L", "BLM18"), ("R", "")):
        assert _value(kind, text) is None, (text, _value(kind, text))
    assert _value("C", "10uF/25V")["volts_max"] == 25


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
