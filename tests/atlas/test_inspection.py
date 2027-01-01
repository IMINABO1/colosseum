"""The inspection plan: nothing on a drawing goes without a number, limits and tools worked out by hand, and what filled lists say."""
import csv
import io
import re
import sys
import tempfile
from pathlib import Path

import test_sheet
from test_code_tests import saved
from test_stack import do, f, fails, near, part, rack

from atlas import export, inspection
from atlas.doc import EMPTY, Design
from atlas.draw import sheet


def plate(**k):
    """Holes of 8 mm: one that is a named size with a position to hold, and two blind ones that only look like it."""
    d = Design.from_data(EMPTY)
    do(d, "set_param", name="bore", value=8)
    part(d, "plate", f("b", "box", size=[60, 40, 10]), f("h", "hole", face=">Z", at=[[0, 0]], size="=bore"), f("k", "hole", face=">Z", at=[[20, 10], [-20, 10]], size=8, depth=6), **k)
    do(d, "add_component", part="plate", ground=True)
    return d


def held(at_size="most", mm=.1):
    d = plate()
    for id, of in (("A", "<Z"), ("B", "<X"), ("C", "<Y")):
        do(d, "set_datum", part="plate", id=id, of=of)
    do(d, "set_tolerance", of="=bore", plus=.1, minus=0)
    do(d, "add_geometric_tolerance", part="plate", id="mid", kind="position", of="h", mm=mm, datums=["A", "B", "C"], **({"at_size": at_size} if at_size else {}))
    return d


def right(p, pieces=1):
    """What a perfect part measures, by number."""
    out = {}
    for r in p.rows:
        for k in r.keys():
            v = "ok" if r.high is None else 0 if r.low is None else (r.low + r.high) / 2
            out[k] = {f"piece {i}": str(v) for i in range(1, pieces + 1)}
    return out


def row(p, what, n=0):
    return [r for r in p.rows if r.what.startswith(what)][n]


def one(p, got, piece="piece 1"):
    return next(v for v in inspection.judge(p, got, ["piece 1", "piece 2", "piece 3"]) if v.piece == piece)


def test_every_size_on_a_drawing_has_a_number():
    for d in (test_sheet.design(), test_sheet.asked()):
        for name in test_sheet.PARTS:
            p = inspection.plan(d, name)
            black = []
            for page in p.pages:
                boxed = [o for o in page.ops if o.kind == "line" and o.w == .2 and len(o.pts) == 5]
                for o in page.ops:
                    if o.kind == "text" and o.color == sheet.INK and o.pts[0][1] > sheet.EDGE + sheet.STRIP and re.match(r"(\d+× )?[ØRM]?\d", o.text) and o.text != "0" and " deep" not in o.text[:8]:
                        x, y = o.pts[0]
                        if not any(min(a for a, _ in q.pts) <= x <= max(a for a, _ in q.pts) and min(b for _, b in q.pts) <= y <= max(b for _, b in q.pts) for q in boxed):
                            black.append(o.text)
            if name == "shaft":
                black.remove("Ø20")     # written on both views
            blue = [int(o.text) for page in p.pages for o in page.ops if o.kind == "text" and o.color == inspection.BLUE]
            assert sorted(blue) == sorted({int(re.match(r"\d+", r.no)[0]) for r in p.rows if r.sheet}), (name, blue)
            assert len(blue) == len(black), (name, black, inspection.words(p))
            assert not p.lacks or p.lacks == [sheet.ONE_AXIS], (name, p.lacks)


def test_numbers_stand_free_and_only_add_to_the_drawing():
    d = test_sheet.design()
    for name in test_sheet.PARTS:
        plain, numbered = sheet.draw(d, name), inspection.plan(d, name).pages
        for a, b in zip(plain, numbered, strict=True):
            said = lambda s: [(o.kind, o.pts, o.text) for o in s.ops if o.color != inspection.BLUE and o.edge != inspection.BLUE]
            assert said(a) == said(b), name
            boxes = test_sheet.boxes(b)
            for i, (t, q) in enumerate(boxes):
                assert not [u for u, r in boxes[:i] if q[0] < r[2] and r[0] < q[2] and q[1] < r[3] and r[1] < q[3]], (name, t)


def test_limits_come_from_the_size_behind_the_number():
    d = plate()
    do(d, "set_tolerance", of="=bore", plus=.015, minus=0)
    do(d, "set_tolerance", of="plate.k.depth", plus=.05, minus=.02)
    p = inspection.plan(d, "plate")
    named, other = [r for r in p.rows if r.what == "diameter of the hole"]
    if len(other.places) == 1:
        named, other = other, named
    near(named.low, 8)
    near(named.high, 8.015)
    assert named.why == "its own tolerance" and named.often == "every piece"
    near(other.low, 7.875)          # as large, but not made from the named size
    assert len(other.places) == 2 and other.often == "first piece"
    deep = row(p, "depth of the hole")
    near(deep.low, 5.98)
    near(deep.high, 6.05)
    assert not [r for r in p.rows if not r.sheet], inspection.words(p)


def test_a_size_that_no_view_shows_gets_a_row_of_its_own():
    d = Design.from_data(EMPTY)
    part(d, "plate", f("b", "box", size=[60, 40, 10]), f("h", "hole", face=">Z", at=[[3, 0], [23, 0]], size=5))
    do(d, "set_tolerance", of="plate.h.at.0.0", plus=.03)
    p = inspection.plan(d, "plate")
    r = p.rows[-1]
    assert r.sheet == 0 and r.what == "h: place 1 along its first direction, from where the design counts" and r.no == str(1 + max(int(re.match(r"\d+", q.no)[0]) for q in p.rows[:-1])), inspection.words(p)
    near(r.high - r.low, .06)       # the drawing counts from the edge, this from the middle


def test_a_floor_drawn_below_where_the_design_starts():
    d = Design.from_data(EMPTY)
    do(d, "set_param", name="floor", value=2)
    part(d, "tray", f("body", "box", size=[60, 40, 20], at=[0, 0, "=-floor"]), f("room", "box", size=[50, 30, 30], op="cut"))
    do(d, "set_tolerance", of="=floor", plus=.1, minus=.02)
    p = inspection.plan(d, "tray")
    r = next(r for r in p.rows if r.nominal == 2)
    assert r.sheet and r.why == "its own tolerance" and not [r for r in p.rows if not r.sheet], inspection.words(p)
    near(r.low, 1.98)
    near(r.high, 2.1)


def test_places_left_of_the_middle_keep_their_sign():
    d = Design.from_data(EMPTY)
    part(d, "plate", f("b", "box", size=[60, 40, 10]), f("h", "hole", face=">Z", at=[[-3, 0]], size=5))
    do(d, "set_tolerance", of="plate.h.at.0.0", plus=.03, minus=.01)
    r = inspection.plan(d, "plate").rows[-1]
    assert r.says == "-3" and r.limits == "-3.01 to -2.97" and r.tool, r


def test_a_part_with_a_tolerance_and_general_ones():
    d = plate(process="ISO 2768-m")
    near(row(inspection.plan(d, "plate"), "length").high, 60.3)
    near(row(inspection.plan(d, "plate"), "height").high, 10.2)
    do(d, "set_tolerance", of="plate", plus=.04, minus=.01)
    r = row(inspection.plan(d, "plate"), "length")
    near(r.low, 59.99)
    near(r.high, 60.04)
    d = Design.from_data(EMPTY)
    part(d, "block", f("b", "box", size=[60, 40, 10]), f("r", "fillet", edges={"parallel": "Z"}, r=8), process="ISO 2768-m")
    near(row(inspection.plan(d, "block"), "rounded").high, 9)       # an outside radius over 6 mm


def test_sizes_that_a_watched_gap_hangs_on_are_checked_every_time():
    d = rack()
    do(d, "add_fit", id="lid", a="s3.top", b="frame.>Z", least=1, most=3)
    for name in ("frame", "spacer"):
        p = inspection.plan(d, name)
        assert [r.what for r in p.rows if r.why] == ["height over all"], (name, inspection.words(p))
        assert row(p, "height").why == "the gap lid"
    assert inspection.matters(d, "frame") and inspection.matters(d, "spacer") and not inspection.matters(rack(), "frame")


def test_tools_are_the_simplest_that_can_tell():
    def tool(plus, size=20.0, kind="length"):
        r = inspection.Row("1", "", "", size, size - plus, size + plus, kind=kind)
        inspection._choose(r)
        return r.tool.partition(",")[0], r.sure
    assert tool(.2) == ("caliper", True)
    assert tool(.05) == ("micrometer", True)
    assert tool(.0133) == ("coordinate measuring machine", True), tool(.0133)
    assert tool(.001)[1] is False
    assert tool(3, 900) == ("tape measure", True)
    assert tool(.2, 5, "hole") == ("caliper", True) and tool(.2, 1, "hole") == ("pin gauges", True)
    d = test_sheet.design()
    for name in test_sheet.PARTS:
        for r in inspection.plan(d, name).rows:
            assert r.tool and (not r.sure or r.high is None or r.high - (r.low if r.low is not None else 0) >= 2 * inspection.SURE * r.error - 1e-9), (name, r)


def test_what_measured_pieces_say():
    d = plate()
    do(d, "set_tolerance", of="=bore", plus=.1, minus=0)
    p = inspection.plan(d, "plate")
    named = next(r for r in p.rows if r.why)
    got = right(p, 3)
    assert one(p, got).state == "passes", one(p, got)
    got[named.no]["piece 1"] = "8.2"
    v = one(p, got)
    assert v.state == "fails" and v.out == [f"{named.no} diameter of the hole: 8.2 is over 8.1"], v
    got[named.no]["piece 1"] = "8,095 mm"
    assert one(p, got).state == "too close to call"
    got[named.no]["piece 1"] = "8.1"        # the limit itself is right
    assert not one(p, got).out
    got[named.no]["piece 1"] = "ok"
    assert one(p, got).state == "not finished" and "isn't a measured number" in one(p, got).unread[0]
    got[named.no]["piece 1"] = "80.5"
    assert "written down right" in one(p, got).out[0]
    del got["1"]["piece 2"], got["1"]["piece 1"]
    assert one(p, got, "piece 2").state == "passes" and one(p, got, "piece 2").others == 1       # only asked for on the first
    got[named.no]["piece 1"] = "8.05"
    assert one(p, got).state == "not finished" and one(p, got).missing == ["1 length over all"]
    got[named.no]["piece 3"] = ""
    assert one(p, got, "piece 3").state == "not finished"
    got["2"]["piece 3"] = "nan"
    assert one(p, got, "piece 3").unread


def test_gauges_say_yes_or_no():
    d = Design.from_data(EMPTY)
    part(d, "plate", f("b", "box", size=[60, 40, 10]), f("t", "hole", face=">Z", at=[[0, 0]], kind="tapped", size="M3"))
    p = inspection.plan(d, "plate")
    r = row(p, "thread M3")
    got = right(p)
    assert one(p, got).state == "passes"
    got[r.no]["piece 1"] = "no go"
    assert one(p, got).out == [f"{r.no} thread M3: the gauge says no"]
    got[r.no]["piece 1"] = "3.0"
    assert one(p, got).unread


def test_a_position_may_be_off_by_more_when_the_hole_is_larger():
    for at_size, size, off, state in (("most", "8.06", "0.15", "passes"), ("most", "8.06", "0.17", "fails"), ("most", "8.0", "0.11", "fails"), ("least", "8.04", "0.15", "passes"), ("least", "8.1", "0.11", "fails"), ("", "8.06", "0.15", "fails"),
                                      ("most", "", "0.15", "not finished"), ("most", "8.3", "0.15", "fails")):
        p = inspection.plan(held(at_size), "plate")
        got = right(p)
        place, bore = row(p, "position"), next(r for r in p.rows if r.why == "its own tolerance")
        got[place.no]["piece 1"], got[bore.no]["piece 1"] = off, size
        v = one(p, got)
        assert v.state.replace("too close to call", "passes") == state, (at_size, size, off, v)
    assert place.tool == "coordinate measuring machine" and "datum A, then datum B, then datum C" in place.how, place.how
    place = row(inspection.plan(held(mm=.3), "plate"), "position")
    assert place.tool.startswith("height gauge") and "x² + y²" in place.how and "datum A, then datum B, then datum C" in place.how, place.how


def test_lists_go_out_and_come_back():
    with tempfile.TemporaryDirectory() as t:
        d = saved(held(), t)
        folder = Path(t) / "export"
        folder.mkdir(exist_ok=True)
        p, (pdf, table) = inspection.save(d, "plate", folder)
        assert pdf.read_bytes()[:5] == b"%PDF-"
        fails("nothing is filled in", inspection.results, d, "plate", table)
        rows = list(csv.reader(io.StringIO(table.read_text(encoding="utf-8-sig"))))
        good = right(p)
        for r in rows[1:-1]:
            r[-3] = good[r[0]]["piece 1"].replace(".", ",")
        out = io.StringIO()
        csv.writer(out, delimiter=";").writerows(rows)      # as a spreadsheet in Germany saves it
        table.write_text(out.getvalue(), encoding="utf-8-sig", newline="")
        _, (v,), notes = inspection.results(d, "plate", table)
        assert v.state == "passes" and not notes, (v, notes)
        assert "piece 1 passes" in inspection.last(d, "plate", p) and "changed" not in inspection.last(d, "plate", p)

        was = table.read_bytes()
        inspection.save(d, "plate", folder)
        assert table.read_bytes() == was, "a filled list of the same plan stays"
        do(d, "set_tolerance", of="=bore", plus=.02, minus=0)
        _, (v,), notes = inspection.results(d, "plate", table)
        assert v.state == "not finished" and "changed since" in notes[0] and len(v.missing) == 1, (v, notes)
        q, _ = inspection.save(d, "plate", folder)
        assert q.mark != p.mark and not inspection.filled(table)
        aside = [x for x in (Path(t) / "inspected").glob("*.csv")]
        assert len(aside) == 1 and aside[0].read_bytes() == was
        table.write_text("a,b\n1,2\n", encoding="utf-8")
        fails("no column called number", inspection.results, d, "plate", table)
        fails("there is no file", inspection.results, d, "plate", "nothing.csv")


def test_two_measurements_under_one_number_are_never_taken_for_one():
    with tempfile.TemporaryDirectory() as t:
        d = saved(held(), t)
        folder = Path(t) / "export"
        folder.mkdir(exist_ok=True)
        p, (_, table) = inspection.save(d, "plate", folder)
        rows = list(csv.reader(io.StringIO(table.read_text(encoding="utf-8-sig"))))
        good = right(p)
        for r in rows[1:-1]:
            r[-3] = good[r[0]]["piece 1"]

        def write(lines):
            with table.open("w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(lines)

        bad = [*rows[1][:-3], "999", "", ""]
        same = f"has number {bad[0]} more than once"
        for lines in ([rows[0], bad, *rows[1:]], [*rows[:2], bad, *rows[2:]], [*rows[:-1], bad, rows[-1]], [*rows[:2], rows[1], *rows[2:]], [*rows[:2], [*bad[:-3], "", "", ""], *rows[2:]]):
            write(lines)
            fails(same, inspection.results, d, "plate", table)
        write([rows[0], bad, *rows[1:]])
        was = table.read_bytes()
        assert inspection.filled(table)
        inspection.save(d, "plate", folder)
        kept = [table, *(Path(t) / "inspected").glob("*.csv")]
        assert was in [x.read_bytes() for x in kept], "what was measured is never lost"

        write([[*rows[0][:-2], rows[0][-3], rows[0][-1]], *rows[1:]])
        fails("the column 'piece 1' more than once", inspection.results, d, "plate", table)
        write([*rows[:-1], ["77", *[""] * (len(bad) - 4), "5", "", ""], rows[-1]])
        fails("measurements for 77, which the plan doesn't have", inspection.results, d, "plate", table)
        write([[*rows[0][:-2], "piece 1 again", rows[0][-1]], [*bad[:-3], rows[1][-3], "999", ""], *rows[2:]])
        got = {v.piece: v.state for v in inspection.results(d, "plate", table)[1]}
        assert got["piece 1"] == "passes" and got["piece 1 again"] == "fails", got


def test_what_cannot_be_told_apart_is_refused():
    with tempfile.TemporaryDirectory() as t:
        d = saved(held(), t)
        folder = Path(t) / "export"
        folder.mkdir(exist_ok=True)
        p, (_, table) = inspection.save(d, "plate", folder)
        rows, good = list(csv.reader(io.StringIO(table.read_text(encoding="utf-8-sig")))), right(p)
        for r in rows[1:-1]:
            r[-3] = good[r[0]]["piece 1"]

        def write(change):
            lines = [list(r) for r in rows]
            change(lines)
            with table.open("w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(lines)

        size = next(i for i, r in enumerate(rows) if r[6] == "mm" and r[0] != "plan")
        write(lambda x: x[size].__setitem__(-3, x[size][-3] + "°"))
        _, (v,), _ = inspection.results(d, "plate", table)
        assert v.state == "not finished" and "is in °, but this is measured in mm" in v.unread[0] and rows[size][0] in v.unread[0], v
        write(lambda x: x[size].__setitem__(-3, x[size][-3] + " mm"))
        assert inspection.results(d, "plate", table)[1][0].state == "passes"
        write(lambda x: x[size].append("999"))
        fails(f"'999' in the row of {rows[size][0]}, to the right of the last column", inspection.results, d, "plate", table)
        write(lambda x: (x[size].__setitem__(-3, ""), [r.__setitem__(-3, "") for r in x[1:-1]], x[size].append("999")))
        was = table.read_bytes()
        assert inspection.filled(table), "it is still something that somebody measured"
        inspection.save(d, "plate", folder)
        assert table.read_bytes() == was
        write(lambda x: x[size].__setitem__(6, "in"))
        fails(f"{rows[size][0]} in 'in' instead of 'mm'", inspection.results, d, "plate", table)


def test_an_angle_takes_degrees_and_no_millimetres():
    assert inspection._value("90°", "°") == inspection._value("90", "°") == 90 and inspection._value("90 mm", "°") is None
    assert inspection._value("2,5 mm", "mm") == 2.5 and inspection._value("2.5°", "mm") is None and inspection._value("ok", "") is True


def test_an_export_has_plans_for_parts_with_tolerances_and_never_loses_a_filled_list():
    with tempfile.TemporaryDirectory() as t:
        d = saved(plate(), t)
        assert not [p for p in export.everything(d) if "inspection" in p.name]
        do(d, "set_tolerance", of="=bore", plus=.1, minus=0)
        assert sorted(p.name for p in export.everything(d) if "inspection" in p.name) == ["plate-inspection.csv", "plate-inspection.pdf"]
        table = Path(t) / "export" / "plate-inspection.csv"
        text = table.read_text(encoding="utf-8-sig").replace("first piece,,,", "first piece,60,,", 1)
        table.write_text(text, encoding="utf-8-sig", newline="")
        was = table.read_bytes()
        export.everything(d)
        assert table.read_bytes() == was
        do(d, "set_tolerance", of="=bore", plus=None)
        export.everything(d)
        assert table.read_bytes() == was and not table.with_suffix(".pdf").exists()


def test_the_printed_list():
    p = inspection.plan(d := held(), "plate")
    pages = inspection.pages(d, p)
    said = " ".join(o.text for s in pages[len(p.pages):] for o in s.ops if o.kind == "text")
    for words in (p.mark, "Must be", "8 to 8.1", "+ bonus", "How to measure these", "Bonus", "every piece"):
        assert words in said, words


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and (len(sys.argv) < 2 or name in sys.argv[1:]):
            try:
                fn()
                print("ok", name, flush=True)
            except Exception:
                import traceback
                print("FAILED", name)
                traceback.print_exc()
