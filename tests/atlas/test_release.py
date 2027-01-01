"""A release is one version, checked as a whole and never changed afterwards, and a unit is what was built from it. What has to come out is worked out here."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from stand_in import StandIn
from stand_in_esp import StandInEsp
from test_bench import board, until
from test_board import small
from test_chips import COUNTER
from test_chips import TEST as COUNTS
from test_code_tests import add, lamp, saved
from test_fpga import made as chip_for_fpga
from test_kicad import KICAD, buried, needs_kicad, whole
from test_programs import coded
from test_solve import build, supply, sym, wire

from atlas import bench, changes, code_tests, export, outside, release, toolchain, units
from atlas.doc import CommandError, Design
from atlas.elec import fpga, kicad_board, plugged, spice
from atlas.elec.circuit import Circuit
from atlas.elec.plugged import Plug
from atlas.elec.sourcing import instead, kept
from atlas.rules import check

UNO = Plug("COM9", "arduino:avr:uno", "Arduino Uno", "2341", "A1B2")
STAND_IN = Plug("net:1", "arduino:avr:uno", "Stand-in", "0000", "stand-in")


def refused(fn) -> str:
    try:
        fn()
    except CommandError as e:
        return str(e)
    raise AssertionError("not refused")


@contextmanager
def design(d):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        yield saved(d, Path(t))


def rc():
    """5 V through 1 kΩ into 1 µF: the capacitor ends at 5 V, so a limit of 6 V holds and one of 4 V doesn't."""
    return build({"do": "set_name", "name": "Filter"}, supply(5), sym("R", "R1", ohms=1000), sym("C", "C1", farads=1e-6, volts_max=16), wire("PS1.+", "R1.1"), wire("R1.2", "C1.1"), wire("C1.2", "PS1.-"),
                 {"do": "set_param", "name": "most", "value": 6})


def simulated(d):
    return spice.save(d.root, d.data, spice.over_time(Circuit(d.data), .01, ["C1"]))


def with_goal(d):
    simulated(d)
    d.apply({"do": "add_goal", "id": "calm", "expect": "highest('C1') < most", "why": "the next chip takes 6 V"})
    return d


def made(d, name="A", **k):
    return release.make(d, name, k.pop("why", "First one"), k.pop("by", "Ada"), **k)


def stands(got, id):
    return next(r["state"] for r in got["rows"] if r["id"].partition("@")[0] == id)


def blinker():
    """A lamp that follows its button, with one test that a real board can make, because it is about what the program prints."""
    d = lamp()
    add(d, "talks", 'wait 200 ms\ncheck A1 printed "ready"')
    return d


# ---- what has to be so before anything is released

def test_a_goal_that_was_never_simulated_is_not_a_pass():
    with design(rc()) as d:
        with_goal(d)
        assert stands(release.review(release.frozen(d)), "goal:calm") == "pass"
        shutil.rmtree(d.root / ".atlas" / "runs")
        got = release.review(release.frozen(d))
        assert stands(got, "goal:calm") == "unmeasured" and not got["ready"]
        assert "calm" in refused(lambda: made(d)) and not (d.root / "releases").exists()


def test_changing_the_design_or_the_limit_opens_it_again():
    with design(rc()) as d:
        with_goal(d)
        d.apply({"do": "set_param", "name": "most", "value": 4})
        assert stands(release.review(release.frozen(d)), "goal:calm") == "fail"
        d.apply([{"do": "set_param", "name": "most", "value": 6}, {"do": "set_props", "ref": "R1", "props": {"ohms": 2000}}])
        assert stands(release.review(release.frozen(d)), "goal:calm") == "stale"
        release.refresh(d)
        assert release.review(release.frozen(d))["ready"]


def test_a_part_overloaded_while_every_goal_is_met_is_told():
    with design(rc()) as d:
        with_goal(d)
        assert not release.review(release.frozen(d))["warnings"]
        d.apply([{"do": "set_props", "ref": "R1", "props": {"ohms": 1}}, {"do": "set_props", "ref": "C1", "props": {"farads": 1e-3}}])
        assert not release.review(release.frozen(d))["warnings"], "the run of the version before says nothing about this one"
        release.refresh(d)
        got = release.review(release.frozen(d))
        assert got["ready"] and [w["said"].split(" at ")[0] for w in got["warnings"]] == ["PS1 reaches 4.97 A"], got["warnings"]
        made(d)
        assert "PS1 reaches 4.97 A" in (d.root / "releases" / "A" / "release.md").read_text(encoding="utf-8")


def test_rules_that_are_all_off_or_break_are_not_a_pass():
    from atlas import rules
    with design(rc()) as d:
        with_goal(d)
        d.apply([{"do": "set_rule", "rule": r.id, "severity": "off"} for r in rules.all_rules().values() if r.domain == "elec"])
        got = release.review(release.frozen(d))
        assert stands(got, "rules:elec") == "unmeasured" and not got["ready"]
        assert {r["rule"] for r in got["off"]} == {r.id for r in rules.all_rules().values() if r.domain == "elec"}
    with design(rc()) as d:
        with_goal(d)
        was = rules.RULES["E01"]
        try:
            rules.RULES["E01"] = rules.Rule(was.id, was.title, was.domain, was.severity, lambda ctx: 1 / 0, was.help, was.limits)
            with contextlib.redirect_stderr(io.StringIO()):
                got = release.review(release.frozen(d))
        finally:
            rules.RULES["E01"] = was
        assert [r["state"] for r in got["rows"] if r["id"].startswith("E01")] == ["blocked"], got["rows"]


def test_an_accepted_problem_says_who_and_when_and_can_run_out():
    with design(rc()) as d:
        with_goal(d)
        d.apply({"do": "set_props", "ref": "C1", "props": {"volts_max": 3}})
        release.refresh(d)
        key = check(d, ["elec"]).errors[0].key
        assert not release.review(release.frozen(d))["ready"]
        d.apply({"do": "waive", "finding": key, "reason": "a test fixture"}, "Ben")
        at = d.log()[1]
        d.apply({"do": "set_param", "name": "other", "value": 1}, "Ada")
        got = release.review(release.frozen(d))
        row = next(r for r in got["rows"] if r["state"] == "waived")
        assert got["ready"] and row["accepted"]["reason"] == "a test fixture" and (row["accepted"]["by"], row["accepted"]["version"]) == ("Ben", at), row
        d.apply({"do": "set_release_needs", "accepted_days": 30})
        assert release.review(release.frozen(d))["ready"]
        now = time.time
        try:
            time.time = lambda: now() + 31 * 86400
            got = release.review(release.frozen(d))
        finally:
            time.time = now
        assert not got["ready"] and [r["state"] for r in got["rows"] if "accepted" in r] == ["stale"], got["rows"]


def test_a_release_with_something_accepted_for_a_while_comes_out_the_same_later():
    """It was in order on the day it was made. What ran out since is told apart from that."""
    with design(rc()) as d:
        with_goal(d)
        d.apply({"do": "set_props", "ref": "C1", "props": {"volts_max": 3}})
        release.refresh(d)
        d.apply([{"do": "waive", "finding": check(d, ["elec"]).errors[0].key, "reason": "a test fixture"}, {"do": "set_release_needs", "accepted_days": 30}], "Ben")
        to = made(d)
        assert release.verify(to) == [] and release.judged_again(to) == [] and release.ran_out(to) == []
        now = time.time
        try:
            time.time = lambda: now() + 31 * 86400
            assert release.verify(to) == [] and release.judged_again(to) == []
            told, = release.ran_out(to)
            assert "for 30 days" in told and "accepted again" in told, told
            assert "open" in refused(lambda: made(d, "B")), "a new release needs it accepted again"
        finally:
            time.time = now

        about = release.about
        def undated(had):
            a = json.loads(json.dumps(about(had)))
            for r in a["rows"]:
                r.get("accepted", {}).pop("when", None)
            return a
        def otherwise(had):
            a = json.loads(json.dumps(about(had)))
            for r in a["rows"]:
                if "accepted" in r:
                    r["accepted"]["reason"] = "something else"
            return a
        try:
            for release.about in (undated, otherwise):
                assert release.judged_again(to), "what nobody can date or finds in the design doesn't count"
        finally:
            release.about = about


def test_a_part_that_is_not_on_the_board_stops_a_release_until_it_is_accepted():
    ends = [sym("TERMINAL_2", "J1"), sym("TERMINAL_2", "J2"), wire("J1.1", "J2.1"), wire("J1.2", "J2.2")]
    left = lambda d: [r for r in release.review(release.frozen(d))["rows"] if r["id"].startswith("P07")]
    with design(build(*ends)) as d:
        assert not left(d), "there is no board to make"
        d.apply([{"do": "set_board", "size": [50, 32]}, {"do": "place_part", "ref": "J1", "at": [15, 8]}, {"do": "place_part", "ref": "J2", "at": [15, 24]}, {"do": "autoroute"}])
        assert release.review(release.frozen(d))["ready"] and not left(d)
        d.apply({"do": "unplace_part", "ref": "J2"})
        row, = left(d)
        assert row["state"] == "fail" and "J2 isn't placed" in row["said"] and release.by_hand(row), row
        assert check(d, ["board"]).ok, "while it is being laid out that is only a warning"
        assert "open" in refused(lambda: made(d)) and not list(Path(d.root).rglob("board-F_Cu.gtl"))
        d.apply({"do": "waive", "finding": row["finding"], "reason": "soldered to the wires by hand"}, "Ben")
        assert left(d)[0]["state"] == "waived" and release.review(release.frozen(d))["ready"]
        to = made(d)
        assert release.verify(to) == [] and release.judged_again(to) == []
        d.apply([sym("R", "R1", ohms=100), wire("R1.1", "J2.1"), wire("R1.2", "J2.2")])
        assert {r["said"].split()[0]: r["state"] for r in left(d)}.get("R1") == "fail", "accepting one part doesn't accept another"


def test_a_part_without_a_footprint_can_not_be_forgotten_either():
    odd = {"do": "define_device", "type": "ODD", "title": "Odd chip", "pins": [{"name": "A", "num": "1", "type": "input"}, {"name": "G", "num": "2", "type": "ground"}]}
    with design(build(sym("TERMINAL_2", "J1"), odd, sym("ODD", "U1"), wire("U1.A", "J1.1"), wire("U1.G", "J1.2"), {"do": "set_board", "size": [50, 32]}, {"do": "place_part", "ref": "J1", "at": [15, 8]})) as d:
        f, = [f for f in check(d, ["board"]).findings if f.rule == "P07"]
        assert "U1 has no footprint" in f.message and "footprint" in f.fix, f
        d.apply({"do": "waive", "finding": f.key, "reason": "on a board of its own"})
        waived = lambda: [f.waived for f in check(d, ["board"]).findings if f.rule == "P07"]
        assert waived() == ["on a board of its own"]
        d.apply(wire("U1.A", "U1.G"))
        now, = waived()
        assert not now, "it is wired otherwise now"


def test_an_accepted_problem_holds_only_while_it_is_no_worse():
    with design(rc()) as d:
        with_goal(d)
        d.apply({"do": "set_props", "ref": "C1", "props": {"volts_max": 3}})
        release.refresh(d)
        f = next(f for f in check(d, ["elec"]).errors)
        d.apply({"do": "waive", "finding": f.key, "reason": "short pulses only"}, "Ben")
        d.apply({"do": "set_param", "name": "most", "value": 4})
        d.apply({"do": "waive", "finding": next(f.key for f in check(d).findings if f.rule == "goal"), "reason": "a stronger chip comes later"}, "Ben")
        got = release.review(release.frozen(d))
        assert got["ready"] and stands(got, "goal:calm") == "waived" and all(r["accepted"]["by"] == "Ben" for r in got["rows"] if r["state"] == "waived"), got["rows"]
        d.apply({"do": "set_props", "ref": "PS1", "props": {"volts": 5.02}})
        release.refresh(d)
        row = next(r for r in release.review(release.frozen(d))["rows"] if r["id"].startswith(f.rule))
        assert row["state"] == "waived" and row["accepted"]["by"] == "Ben", row
        d.apply({"do": "set_props", "ref": "PS1", "props": {"volts": 9}})
        release.refresh(d)
        got = release.review(release.frozen(d))
        assert [r["state"] for r in got["rows"] if "accepted before" in r["said"]] == ["fail", "fail"] and all(r["finding"] for r in release.open_ones(got)), got["rows"]


def test_leaving_a_goal_unchecked_cannot_be_accepted_for_a_release():
    with design(rc()) as d:
        with_goal(d)
        shutil.rmtree(d.root / ".atlas" / "runs")
        d.apply({"do": "waive", "finding": next(f.key for f in check(d).findings if f.rule == "goal"), "reason": "no time"})
        got = release.review(release.frozen(d))
        assert stands(got, "goal:calm") == "unmeasured" and not got["ready"] and any("needs it checked" in r["said"] for r in got["rows"])


# ---- the package

def test_a_release_holds_the_version_its_files_and_its_evidence():
    with design(small()) as d:
        d.apply({"do": "autoroute"})
        open_ = [r for r in release.review(release.frozen(d))["rows"] if r["state"] not in release.GOOD]
        d.apply([{"do": "waive", "finding": f.key, "reason": "only a test"} for f in check(d).findings if any(r["id"] == f.key or f.key.startswith(r["id"]) for r in open_)] or [{"do": "set_param", "name": "x", "value": 1}])
        number = d.log()[1]
        to = made(d)
        a = release.about(to)
        assert to == d.root / "releases" / "A" and a["design"]["version"] == number and not release.verify(to)
        assert {"making/board-F_Cu.gtl", "making/board.drl", "making/parts.csv", "design/design.atlas.json", "release.md"} <= set(a["files"]), sorted(a["files"])
        assert a["tools"]["Atlas"]["sha256"] == toolchain.source() and a["parts"]["R1"]["part"]
        assert f"| Colosseum | {toolchain.source()[:12]} |" in (to / "release.md").read_text(encoding="utf-8")
        assert d.version(number).name == "Release A"
        assert json.loads((to / "design" / "design.atlas.json").read_text(encoding="utf-8"))["pcb"] == d.data["pcb"]
        d.apply({"do": "clear_tracks"})
        assert not release.verify(to), "a change to the design changed a release"
        assert "already" in refused(lambda: made(d))
        assert not list((d.root / ".atlas").glob("release-*"))


def test_a_release_that_stops_halfway_leaves_nothing():
    with design(rc()) as d:
        with_goal(d)
        was = export.parts_list
        try:
            export.parts_list = lambda *_: 1 / 0
            try:
                made(d)
            except ZeroDivisionError:
                pass
            else:
                raise AssertionError("it was meant to stop")
        finally:
            export.parts_list = was
        assert not (d.root / "releases").exists() and not list((d.root / ".atlas").glob("release-*")) and release.standing(d.root) == []
        made(d)


def test_an_older_version_can_be_released_and_is_judged_as_it_was():
    with design(rc()) as d:
        with_goal(d)
        good = d.log()[1]
        d.apply({"do": "set_param", "name": "most", "value": 4})
        assert "calm" in refused(lambda: made(d))
        a = release.about(made(d, number=good))
        assert a["design"]["version"] == good and d.params["most"] == 4


def test_any_change_to_a_package_is_noticed():
    with design(rc()) as d:
        to = made(with_goal(d))
        parts, text = to / "making" / "parts.csv", (to / "making" / "parts.csv").read_bytes()
        parts.write_bytes(text + b"x")
        assert release.verify(to) == ["making/parts.csv was changed"]
        assert "changed" in refused(lambda: release.decide(to, "approved", "Ben"))
        parts.unlink()
        assert release.verify(to) == ["making/parts.csv is missing"]
        parts.write_bytes(text)
        (to / "making" / "extra.txt").write_text("x")
        assert release.verify(to) == ["making/extra.txt was added"]
        (to / "making" / "extra.txt").unlink()
        assert release.verify(to) == []


def test_the_checks_come_out_the_same_from_the_package_alone():
    with design(rc()) as d, tempfile.TemporaryDirectory() as t:
        to = made(with_goal(d))
        far = shutil.copytree(to, Path(t) / "elsewhere")
        shutil.rmtree(d.root / "releases")
        shutil.rmtree(d.root / ".atlas" / "runs")
        assert release.verify(far) == [] and release.judged_again(far) == []
        shutil.rmtree(far / "evidence" / "runs")
        assert any("calm" in s for s in release.judged_again(far))


def test_a_chip_goes_out_with_the_proof_of_its_build():
    d = chip_for_fpga()
    assert "open" in refused(lambda: made(d))
    r = fpga.build(d, "counter")
    to = made(d)
    a, home = release.about(to), f"evidence/outside/{r['id']:05d}-fpga"
    assert stands(a, "outside:fpga:counter") == release.PASS and "nextpnr-ice40" in a["tools_needed"]
    assert {t["name"]: t["version"] for t in r["tools"]}.items() <= {k: x["version"] for k, x in a["tools"].items()}.items()
    assert {f"{home}/record.json", f"{home}/log.txt", f"{home}/chip.bin", "making/counter.bin"} <= set(a["files"]), sorted(a["files"])
    assert "nextpnr-ice40" in (to / "release.md").read_text(encoding="utf-8")
    shutil.rmtree(d.root / ".atlas" / outside.FOLDER)
    assert release.verify(to) == [] and release.judged_again(to) == []
    (to / home / "chip.bin").write_bytes(b"another one")
    assert release.verify(to) and any("counter" in s for s in release.judged_again(to))


@needs_kicad
def test_a_board_kept_in_kicad_goes_out_with_kicads_file_and_proof():
    if not KICAD:
        return
    with design(whole()) as d:
        d.apply([{"do": "layout_from_kicad", "file": str(buried(d, "released")), "keep_in_kicad": True}])
        assert "KiCad" in refused(lambda: made(d))
        r = kicad_board.check(d)
        assert r["verdict"] == outside.PASS, outside.words(r)
        to = made(d)
        a = release.about(to)
        assert a["tools"]["KiCad"]["version"] == r["tools"][0]["version"] and "KiCad" in a["tools_needed"]
        assert {d.data["pcb"]["kicad"]["file"], f"evidence/outside/{r['id']:05d}-{r['kind']}/record.json", "making/gerbers/board-F_Cu.gtl"} <= set(a["files"]), sorted(a["files"])
        shutil.rmtree(d.root / "kicad")
        shutil.rmtree(d.root / ".atlas" / outside.FOLDER)
        assert release.verify(to) == [] and release.judged_again(to) == []


def test_kicads_second_opinion_is_told_but_stops_nothing():
    with design(small()) as d:
        with outside.Work(d.root, kicad_board.KIND, "board", kicad_board.basis(d.data), d.data) as job:
            job.find("a track is cut")
            job.end()
        got = release.review(d)
        assert any(w["id"] == "outside:kicad-check:board" and "a track is cut" in w["said"] for w in got["warnings"]), got["warnings"]
        assert not any(x["id"].startswith("outside:") for x in got["rows"])


def test_what_is_different_from_the_last_release_is_in_the_next():
    with design(rc()) as d:
        a = made(with_goal(d))
        release.decide(a, "approved", "Ben")
        d.apply([{"do": "set_props", "ref": "R1", "props": {"ohms": 2200}}, {"do": "remove_goal", "id": "calm"}], "Cleo", "slower")
        b = release.about(made(d, "B", why="Slower edge"))
        assert b["before"] == {"name": "A", "digest": release.digest(a)}
        assert any("ohms" in x and "2200" in x for x in b["changes"]), b["changes"]
        assert ["Goal calm: highest('C1') < most"] == b["gone"] and [(v["by"], v["note"]) for v in b["versions"]][-1][0] == "Cleo"
        assert b["remarks"] and "No longer checked: Goal calm" in (d.root / "releases" / "B" / "release.md").read_text(encoding="utf-8")
        assert any("2200" in x for x in release.compared(d.root, "A", "B"))


# ---- who lets it go

def test_approval_takes_as_many_people_as_it_should():
    with design(rc()) as d:
        with_goal(d)
        d.apply({"do": "set_release_needs", "approvals": 2, "independent": True})
        to = made(d)
        assert release.state(to) == "waiting"
        assert "somebody else" in refused(lambda: release.decide(to, "approved", " ada "))
        assert release.decide(to, "approved", "Ben") == "waiting" and release.decide(to, "approved", "ben") == "waiting"
        assert release.decide(to, "approved", "Cleo") == "approved"
        assert release.decide(to, "rejected", "Ben", "the cap is too small") == "rejected"
        assert release.decide(to, "approved", "Ben", "looked again") == "approved"
        assert release.decide(to, "withdrawn", "Cleo", "it gets hot") == "withdrawn"
        assert "final" in refused(lambda: release.decide(to, "approved", "Ben"))
        assert "taken back by Cleo: it gets hot" in release.told(release.standing(d.root)[0])
        rows = release.decisions(to)
        (to / "decisions.json").write_text(json.dumps([r for r in rows if r["what"] == "approved"][1:]))
        assert release.state(to) == "damaged"


def test_what_a_release_needs_is_fixed_when_it_is_made():
    with design(rc()) as d:
        with_goal(d)
        d.apply({"do": "set_release_needs", "approvals": 2})
        to = made(d)
        d.apply({"do": "set_release_needs", "approvals": 1})
        assert release.decide(to, "approved", "Ben") == "waiting"


def test_a_later_approved_release_replaces_an_earlier_one():
    with design(rc()) as d:
        a = made(with_goal(d))
        release.decide(a, "approved", "Ben")
        b = made(d, "B")
        assert [r["state"] for r in release.standing(d.root)] == ["approved", "waiting"]
        release.decide(b, "approved", "Ben")
        assert [r["state"] for r in release.standing(d.root)] == ["superseded", "approved"]


# ---- other parts, and the units that were built

def test_another_part_counts_only_while_the_place_is_the_same():
    d = rc()
    d._one({"do": "set_sourcing", "refs": "R1", "mpn": "RC0603-1K", "manufacturer": "Yageo"}, 0)
    d._one({"do": "approve_alternate", "refs": "R1", "mpn": "ERJ-1K", "why": "same value, rating and size"}, 0)
    assert [x["mpn"] for x in instead(Circuit(d.data), "R1")] == ["ERJ-1K"] and kept(Circuit(d.data), "R1")["mpn"] == "RC0603-1K"
    assert "say why" in refused(lambda: d._one({"do": "approve_alternate", "refs": "R1", "mpn": "X"}, 0))
    d._one({"do": "set_props", "ref": "R1", "props": {"ohms": 2000}}, 0)
    assert instead(Circuit(d.data), "R1") == [] and "mpn" not in kept(Circuit(d.data), "R1")


def released_lamp(d):
    release.refresh(d)
    to = made(d)
    release.decide(to, "approved", "Ben")
    return to


def test_a_unit_shows_that_it_is_what_was_released():
    with design(blinker()) as d:
        d.apply([{"do": "set_sourcing", "refs": "R1", "mpn": "RC-330"}, {"do": "approve_alternate", "refs": "R1", "mpn": "ERJ-330", "why": "the same"}])
        to = released_lamp(d)
        a = release.about(to)
        program, test = a["firmware"]["A1"]["sha256"], next(r for r in a["rows"] if r["id"] == "code_test:talks")
        assert toolchain.sha((to / "firmware" / "A1.bin").read_bytes()) == program
        units.build(d.root, "SN1", "A", "Ada", parts={"R1": {"mpn": "ERJ-330", "lot": "L7"}})
        state = lambda what: next(r["state"] for r in units.standing(d.root, "SN1")["rows"] if what in r["what"])
        assert (state("Built from"), state("R1"), state("program"), state("talks")) == ("pass", "pass", "unmeasured", "unmeasured")
        units.pair(d.root, "SN1", "A1", UNO, "Ada")
        units.happened(d.root, UNO, "programmed", "A1", sha256="0" * 64)
        assert state("program") == "fail"
        units.happened(d.root, UNO, "programmed", "A1", sha256=program)
        assert state("program") == "pass"
        passed = {"mark": test["mark"], "rows": [[2, True, "fine"]], "notes": [], "wrong": "", "fell": 0, "record": 1}
        units.tested(d.root, UNO, "A1", "talks", {**passed, "mark": "another"})
        assert state("talks") == "stale"
        units.tested(d.root, UNO, "A1", "talks", {**passed, "rows": [[2, None, code_tests.UNMADE + "nothing measures it"]]})
        assert state("talks") == "unmeasured"
        units.tested(d.root, UNO, "A1", "talks", passed)
        assert units.standing(d.root, "SN1")["ok"], units.in_words(units.standing(d.root, "SN1"))
        units.happened(d.root, UNO, "programmed", "A1", sha256=program)
        assert state("talks") == "stale"
        units.fit(d.root, "SN1", "R1", "Ada", mpn="WRONG-1", why="none left")
        assert state("R1") == "fail"
        units.tested(d.root, UNO, "A1", "talks", passed)
        release.decide(to, "withdrawn", "Ben", "it gets hot")
        assert state("Built from") == "fail"


def test_a_stand_in_never_counts_as_a_real_unit():
    with design(blinker()) as d:
        to = released_lamp(d)
        a = release.about(to)
        units.build(d.root, "SN1", "A", "Ada")
        units.pair(d.root, "SN1", "A1", STAND_IN, "Ada")
        units.happened(d.root, STAND_IN, "programmed", "A1", sha256=a["firmware"]["A1"]["sha256"])
        units.tested(d.root, STAND_IN, "A1", "talks", {"mark": next(r for r in a["rows"] if r["id"] == "code_test:talks")["mark"], "rows": [[2, True, ""]], "notes": [], "wrong": "", "record": 1})
        got = units.standing(d.root, "SN1")
        assert not got["ok"] and [r["state"] for r in got["rows"]] == ["pass", "unmeasured", "unmeasured"], got["rows"]
        units.build(d.root, "SN2", "A", "Ada")
        assert "already A1 of unit SN1" in refused(lambda: units.pair(d.root, "SN2", "A1", STAND_IN, "Ada"))
        assert "no number of its own" in refused(lambda: units.pair(d.root, "SN2", "A1", Plug("COM3", "", "", "1A86", ""), "Ada"))


def test_what_the_bench_does_to_a_board_is_kept_with_its_unit():
    with board(blinker()) as s:
        d = Design(s.root)
        a = release.about(released_lamp(d))
        units.build(d.root, "SN1", "A", "Ada")
        plug = plugged.found()[-1]
        units.pair(d.root, "SN1", "A1", plug, "Ada")
        bench.start(d.root, {"ref": "A1", "port": plug.port, "speed": 0, "upload": True, "tests": ["talks"]})

        def came():
            if bench.now(d.root).get("wants"):
                bench.tell(d.root, "done", said="yes")
            return any(e["what"] == "tested" for e in units.of(d.root, "SN1")["events"])
        until(came, 60)
        put, tried = (next(e for e in units.of(d.root, "SN1")["events"] if e["what"] == k) for k in ("programmed", "tested"))
        assert put["sha256"] == a["firmware"]["A1"]["sha256"] and tried["came"] == "passed" and not put["real"], (put, tried)
        assert tried["mark"] == next(r for r in a["rows"] if r["id"] == "code_test:talks")["mark"]


def test_units_and_changes_can_be_read_while_they_are_written():
    root = Path(tempfile.mkdtemp())
    (root / units.FOLDER).mkdir()
    n = changes.propose(root, "thicker wall", "it broke", "Ada")
    unit, stop = {"serial": "SN1", "events": [{"what": "built", "note": "x" * 20000}]}, threading.Event()
    units._put(root, unit)
    said = changes._events(root, n)

    def keep_writing():
        while not stop.is_set():
            units._put(root, unit)
            changes._put(root, n, said)

    writer = threading.Thread(target=keep_writing)
    writer.start()
    try:
        for _ in range(3000):
            assert units.of(root, "SN1") == unit and changes._events(root, n) == said
    finally:
        stop.set()
        writer.join()


def test_other_boards_than_the_uno_are_kept_with_their_unit_too():
    from test_kinds import ESP, NANO, plugged_in
    from test_packages import kind, placed
    of_atlas = lambda text, type: coded(text, type_=type, usb=True)
    for made_of, title, stand_in in ((of_atlas(NANO, "ARDUINO_NANO"), "an Arduino Nano", StandIn), (of_atlas(ESP, "ESP32_DEVKITC"), "an ESP32-DevKitC", StandInEsp),
                                     (placed(kind("arduino:avr:pro"), "D7"), "arduino:avr:pro", StandIn), (placed(kind("esp32:esp32:XIAO_ESP32C3"), "D3"), "esp32:esp32:XIAO_ESP32C3", lambda: StandInEsp(kind="esp32c3"))):
        with plugged_in(stand_in(), f"Stand-in for {title}", made_of) as s:
            d = Design(s.root)
            for f in {r["finding"] for r in release.open_ones(release.review(d)) if r.get("finding")}:
                d.apply({"do": "waive", "finding": f, "reason": "only a test"})
            a = release.about(released_lamp(d))
            units.build(d.root, "SN1", "A", "Ada")
            plug = plugged.found()[-1]
            assert "nothing has been put on it" not in str(units.standing(d.root, "SN1")) and "can't put a program" not in str(units.standing(d.root, "SN1"))
            units.pair(d.root, "SN1", "A1", plug, "Ada")
            bench.start(d.root, {"ref": "A1", "port": plug.port, "speed": 0, "upload": True})
            put = until(lambda: [e for e in units.of(d.root, "SN1")["events"] if e["what"] == "programmed"], 90)
            assert put and put[0]["sha256"] == a["firmware"]["A1"]["sha256"], (title, put, bench.now(d.root))
            assert "stand-in" in next(r["said"] for r in units.standing(d.root, "SN1")["rows"] if "program" in r["what"])


def test_a_part_that_atlas_cannot_check_stays_open_until_it_is_accepted():
    with design(rc()) as d:
        with_goal(d)
        d.apply([{"do": "define_device", "type": "ODD", "title": "Odd chip", "pins": [{"name": "A", "num": "1", "type": "input"}, {"name": "G", "num": "2", "type": "ground"}]}, sym("ODD", "U1"), wire("U1.A", "C1.1"), wire("U1.G", "C1.2")])
        release.refresh(d)
        got = release.review(release.frozen(d))
        assert [r["state"] for r in got["rows"] if r["id"].startswith("E16")] == ["unmeasured"] and not got["ready"], got["rows"]


def test_a_made_up_package_stays_open_until_it_is_accepted():
    ends = [("PS1.+", "U1.VCC"), ("PS1.-", "U1.GND"), ("U1.rst_n", "PS1.+"), ("U1.en", "PS1.+"), ("U1.clk", "PS1.-")]
    d = build({"do": "design_chip", "name": "counter", "verilog": COUNTER, "test": COUNTS}, supply(3.3), sym("counter", "U1"), *(wire(a, b) for a, b in ends))
    with design(d) as d:
        package = lambda: [f for f in check(d).findings if f.rule == "P18"]
        assert not package(), "without a board nobody needs a package"
        d.apply([{"do": "set_board", "size": [40, 30]}, {"do": "place_part", "ref": "U1", "at": [20, 15]}, {"do": "autoroute"}])
        f, = package()
        assert f.severity == "warning" and "made up the DIP-10" in f.message and "U1" in f.where["symbols"], f
        row = lambda: next(r for r in release.review(d)["rows"] if r["id"].startswith("P18"))
        assert row()["state"] == "unmeasured" and "checks are open" in refused(lambda: made(d))
        assert release.by_hand(row()) and [r["id"] for r in release.review(d)["rows"] if release.by_hand(r)] == [row()["id"]], "no simulation answers it"
        d.apply({"do": "waive", "finding": f.key, "reason": "an adapter with these legs carries the FPGA"})
        assert row()["state"] == "waived", row()
        d.apply({"do": "design_chip", "name": "counter", "verilog": COUNTER.replace("[3:0]", "[5:0]"), "test": COUNTS})
        assert row()["state"] == "unmeasured" and "accepted before" in row()["said"], "other legs, so it counts again"


def test_units_are_only_built_from_approved_releases():
    with design(rc()) as d:
        made(with_goal(d))
        assert "waiting" in refused(lambda: units.build(d.root, "SN1", "A", "Ada"))
        release.decide(d.root / "releases" / "A", "approved", "Ben")
        assert "no part R9" in refused(lambda: units.build(d.root, "SN1", "A", "Ada", parts={"R9": {"mpn": "x"}})) and units.every(d.root) == []
        units.build(d.root, "SN1", "A", "Ada")
        assert "already" in refused(lambda: units.build(d.root, "SN1", "A", "Ada"))
        assert "serial" in refused(lambda: units.build(d.root, "../x", "A", "Ada"))


# ---- without the window

def test_the_tools_a_program_needs_follow_its_board():
    needs = lambda type: toolchain.needed(build(sym(type, "A1"), {"do": "set_code", "ref": "A1", "files": {"main.ino": toolchain.BLINK}}).data)
    assert {"avr compiler", "chip model"} <= needs("ARDUINO_NANO") and needs("ARDUINO_NANO") == needs("ARDUINO_UNO")
    assert {"esp32 compiler", "ESP32 start-up code"} <= needs("ESP32_DEVKITC")


def test_a_release_names_the_compiler_of_any_board():
    from test_packages import folder
    with folder({"packages/rp2040/hardware/rp2040/5.4.0/boards.txt": "", "packages/arduino/hardware/avr/1.8.8/boards.txt": "", "packages/MiniCore/hardware/avr/3.1.2/boards.txt": ""}):
        have = {k: v["version"] for k, v in toolchain.found().items() if k.endswith(" compiler")}
    assert have == {"avr compiler": "1.8.8, 3.1.2", "esp32 compiler": "", "rp2040 compiler": "5.4.0"}


def test_automated_testing_can_tell_by_the_exit_code():
    def ran(*args):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(out):
            return release.main(list(args)), out.getvalue()
    with design(rc()) as d:
        with_goal(d)
        d.apply({"do": "set_props", "ref": "R1", "props": {"ohms": 2000}})
        assert ran("review", str(d.root))[0] == 1
        code, said = ran("review", str(d.root), "--run", "--json")
        assert code == 0 and json.loads(said)["ready"]
        assert ran("make", str(d.root), "--name", "A", "--why", "CI", "--by", "robot")[0] == 0
        assert ran("make", str(d.root), "--name", "A", "--why", "CI", "--by", "robot")[0] == 2
        assert ran("verify", str(d.root / "releases" / "A"), "--again") == (0, "Every file is as it was released, and every check comes out the same.\n")
        (d.root / "releases" / "A" / "release.md").write_text("x")
        assert ran("verify", str(d.root / "releases" / "A"))[0] == 1
        assert ran("review", str(d.root / "nothing"))[0] == 2


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or any(a in name for a in sys.argv[1:])):
            t = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t:.1f}s", flush=True)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e, flush=True)
                traceback.print_exc()
    sys.exit(bool(bad))
