"""The files that go to a workshop or a board house say what the design says."""
import csv
import os
import sys
import tempfile
import time
from pathlib import Path

from test_assembly import f, make
from test_board import small
from test_code_tests import saved
from test_solve import build, sym, supply, wire

from atlas import etch, export
from atlas.draw.views import draw_view
from atlas.doc import CommandError, Design
from atlas.rules import Context, check


def rows(d, folder):
    export.parts_list(d, Path(folder))
    with open(Path(folder) / "parts.csv", encoding="utf-8-sig") as fh:
        return list(csv.reader(fh))[1:]


def block(name, size=5):
    return {"do": "add_part", "name": name, "features": [f("b", "box", size=[size] * 3)]}


def test_parts_list_keeps_different_parts_apart():
    d = build(sym("C", "C1", volts_max=16), sym("C", "C2", volts_max=100), sym("C", "C3", volts_max=16), sym("R", "R1", watts=.125), sym("R", "R2", watts=2))
    with tempfile.TemporaryDirectory() as t:
        got = {r[1]: r[3] for r in rows(d, t)}
    assert set(got) == {"C1 C3", "C2", "R1", "R2"}, got
    assert "100" in got["C2"] and "16" in got["C1 C3"], got


def test_parts_list_names_the_part_that_matches_its_values():
    d = build(sym("LDO", "U1"), sym("LDO", "U2", volts=3.3), sym("LDO", "U3", volts=4), sym("D", "D1", v_reverse_max=50))
    with tempfile.TemporaryDirectory() as t:
        got = {r[1]: (r[2], r[3]) for r in rows(d, t)}
    assert got["U1"][1].startswith("NCP1117-5.0,") and got["U2"][1].startswith("NCP1117-3.3,"), got
    assert "NCP1117" not in got["U3"][1] and "volts 4" in got["U3"][1], got
    assert "1N4007" not in got["D1"][1] and got["D1"][0] == "Diode" and "Diode" not in got["D1"][1], got


def test_parts_list_works_out_expressions():
    d = make({"do": "set_param", "name": "L", "value": 10}, {"do": "add_bought_part", "name": "m3", "library": "screw", "params": {"size": "M3", "length": "=L"}},
             {"do": "add_component", "part": "m3", "ground": True})
    with tempfile.TemporaryDirectory() as t:
        assert rows(d, t)[0][3] == "M3 10", rows(d, t)


def test_a_part_called_assembly_keeps_its_own_file():
    from build123d import import_step
    d = make(block("assembly"), block("big", 50), {"do": "add_component", "part": "assembly", "id": "a", "ground": True, "at": [100, 0, 0]}, {"do": "add_component", "part": "big", "ground": True})
    with tempfile.TemporaryDirectory() as t:
        names = [p.name for p in export.step(d, Path(t))]
        assert len(names) == len(set(names)) == 5, names
        assert import_step(str(Path(t) / "assembly.step")).bounding_box().size.X > 100


def test_old_files_go_but_yours_stay():
    with tempfile.TemporaryDirectory() as t:
        d = Design(t)
        d.apply([block("one"), block("two"), {"do": "add_component", "part": "one", "ground": True}, {"do": "add_component", "part": "two", "at": [20, 0, 0]}])
        export.everything(d)
        out = Path(t) / "export"
        (out / "notes.txt").write_text("mine")
        d.apply([{"do": "delete_component", "id": "two"}, {"do": "delete_component", "id": "one"}, {"do": "add_component", "part": "one", "id": "again", "ground": True}])
        export.everything(d)
        assert not (out / "two.step").exists() and (out / "one.step").exists() and (out / "notes.txt").exists(), sorted(p.name for p in out.iterdir())
        d.apply([{"do": "add_component", "part": "two", "at": [20, 0, 0]}])
        export.everything(d)
        (out / "two.step").write_text("edited by hand")
        d.apply([{"do": "delete_component", "id": "two"}])
        export.everything(d)
        assert (out / "two.step").exists() and not (out / "two.stl").exists()


def test_round_markings_reach_the_silkscreen():
    d = small()
    d._one({"do": "set_footprint", "ref": "D1", "footprint": "LED_5mm"}, 0)
    with tempfile.TemporaryDirectory() as t:
        export.gerber(d, Path(t))
        text = (Path(t) / "board-F_Silkscreen.gto").read_text()
    assert f"X{round(23e6 + 2.9e6)}Y7000000D02*" in text, text[:300]


def test_an_unsolved_circuit_shows_no_numbers():
    d = build(supply(12), sym("LAMP", "LD1", ohms=24), wire("PS1.+", "LD1.1"), wire("LD1.2", "PS1.-"))
    from atlas.rules import Context
    for good in (True, False):
        ctx = Context(d)
        ctx.dc.converged = good
        for view in ("schematic", "wiring"):
            assert bool(draw_view(d, view, ctx).flows) == good, (view, good)


def test_deleting_a_part_with_its_wires():
    d = build(supply(12), sym("LAMP", "LD1", ohms=24), sym("R", "R1"), wire("PS1.+", "LD1.1"), wire("LD1.2", "PS1.-"), wire("R1.2", "PS1.-"), {"do": "branch", "wire": "W1", "at": [4, 0], "to": "R1.1"})
    mine = [k for k, w in d.data["circuit"]["wires"].items() if "LD1" in w["from"] + w["to"]]
    for c in ({"do": "disconnect", "wire": mine}, {"do": "delete_symbol", "ref": "LD1"}):
        d._one(c, 0)
    assert "LD1" not in d.data["circuit"]["symbols"] and not d.data["circuit"]["junctions"]


def files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def refused(d, **k):
    try:
        export.everything(d, **k)
    except CommandError as e:
        return str(e)
    raise AssertionError("not refused")


def board(folder):
    d = saved(small(), folder)
    d.apply({"do": "autoroute"})
    return d


def test_a_board_with_a_short_is_only_exported_as_a_draft():
    with tempfile.TemporaryDirectory() as t:
        d = board(t)
        export.everything(d)
        before = files(Path(t) / "export")
        d.apply({"do": "add_track", "net": "J1.1", "pts": [[6, 16], [6, 10.9]]})
        assert "Short circuit on the board" in refused(d)
        assert files(Path(t) / "export") == before
        made = export.everything(d, draft=True)
        assert made and all(p.is_file() and p.parent.name == "export-draft" for p in made) and files(Path(t) / "export") == before


def test_a_board_that_lacks_a_part_is_exported_once_that_is_accepted():
    with tempfile.TemporaryDirectory() as t:
        d = board(t)
        export.everything(d)
        before = files(Path(t) / "export")
        d.apply({"do": "unplace_part", "ref": "J2"})
        d.apply({"do": "autoroute"})
        assert "Left off the board" in refused(d) and files(Path(t) / "export") == before
        assert "board-F_Cu.gtl" in {p.name for p in export.everything(d, draft=True)}
        d.apply({"do": "waive", "finding": next(f.key for f in check(d, ["board"]).findings if f.rule == "P07"), "reason": "soldered to the wires by hand"})
        assert "board-F_Cu.gtl" in {p.name for p in export.everything(d)}


def test_a_board_whose_copper_is_far_apart_exports():
    with tempfile.TemporaryDirectory() as t:
        d = Design(t)
        d.apply([sym("TERMINAL_2", "J1"), sym("TERMINAL_2", "J2"), wire("J1.1", "J2.1"), wire("J1.2", "J2.2"), {"do": "set_board", "size": [50, 32]},
                 {"do": "place_part", "ref": "J1", "at": [15, 8]}, {"do": "place_part", "ref": "J2", "at": [15, 24]}, {"do": "autoroute"}])
        track, gap = etch.finest(Context(d).board)
        assert track and gap is None
        assert "board-etch.pdf" in {p.name for p in export.everything(d)}


def test_an_export_that_stops_halfway_leaves_the_last_one_whole():
    with tempfile.TemporaryDirectory() as t:
        d = board(t)
        export.everything(d)
        before = files(Path(t) / "export")
        d.apply({"do": "add_label", "net": "OTHER", "at": [30, 30]})
        kept, replace = export.parts_list, os.replace
        try:
            export.parts_list = lambda *a: 1 / 0
            try:
                export.everything(d)
                raise AssertionError("it was meant to stop")
            except ZeroDivisionError:
                pass
            assert files(Path(t) / "export") == before
            export.parts_list = kept

            def held(a, b):
                if Path(a).parts[-2:] == ("export", "board.drl"):
                    raise PermissionError(13, "in use")
                replace(a, b)
            os.replace = held
            assert "board.drl couldn't be written" in refused(d)
        finally:
            export.parts_list, os.replace = kept, replace
        assert files(Path(t) / "export") == before
        assert not list((Path(t) / ".atlas").glob("export-*"))


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t0:.1f}s")
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
