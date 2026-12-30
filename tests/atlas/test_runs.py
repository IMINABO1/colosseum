"""Simulations that are kept: what can be read from them afterwards, against answers worked out by hand, and goals judged on them."""
import asyncio
import functools
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

from test_motion import G, around, arm, box, put
from test_solve import supply, sym, wire

from atlas import checker, goals, runs
from atlas.doc import CommandError, Design
from atlas.elec import spice
from atlas.elec.circuit import Circuit
from atlas.mech import motion, moves
from atlas.rules import check, stem


def saved(*cmds) -> Design:
    d = Design(Path(tempfile.mkdtemp(prefix="atlas_test_")))
    d.apply([dict(c) for c in cmds])
    return d


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"accepted, though it should say {words!r}")


def rc(ohms=1000):
    return supply(5, r=.001), sym("R", "R1", ohms=ohms), sym("C", "C1", farads=1e-6), wire("PS1.+", "R1.1"), wire("R1.2", "C1.1"), wire("C1.2", "PS1.-")


def charge(d, seconds=.01, **k):
    return spice.save(d.root, d.data, spice.over_time(Circuit(d.data), seconds, **k))


def move(d, **ask):
    return motion.save(d.root, d.data, motion.simulate(d.data, d.params, **ask), ask)


@functools.cache
def falling():
    """A block let go 100 mm above a plate."""
    d = saved(box("plate", 80, 80, 10), box("b", 20, 20, 20), put("plate", ground=True), put("b"), around(medium="vacuum", floor=False))
    at = d.data["assembly"]["components"]
    at["b"]["at"] = [0, 0, 110]
    d._write()
    d = Design(d.root)
    move(d, seconds=.4, show=["speed(b)"])
    return d


def test_a_charging_capacitor_can_be_questioned_afterwards():
    d = saved(*rc())
    assert charge(d, show=["I(R1)"]) == 1
    r = runs.Reader(d.root)
    v = r.line("C1")
    for t in (.0005, .001, .003):
        assert abs(v.at(t) - 5 * (1 - math.exp(-t / .001))) < .02, (t, v.at(t))
    assert abs(v.first(2.5) - .001 * math.log(2)) < 1e-5 and v.first(6) is None
    assert abs(v.average(.001, .003) - (5 - 5 * .001 * (math.exp(-1) - math.exp(-3)) / .002)) < .02
    assert abs(r.line("I(R1)").highest()[0] - .005) < 1e-4 and abs(r.line("P(R1)").at(.001) - (5 * math.exp(-1)) ** 2 / 1000) < 1e-4
    assert abs(r.line("V(R1.1, R1.2)").at(.001) - 5 * math.exp(-1)) < .02
    said = runs.tell(r, "C1", at=[.001], level=2.5)
    assert "at 1 ms it is 3.15" in said and "passes 2.5 V up at 698" in said, said
    refused("did you mean", r.line, "R1.3")
    refused("nothing at", v.at, .02)
    assert "signals" not in spice.load(d.root) and spice.load(d.root)["traces"][0]["name"] == "I(R1)"


def test_only_part_of_a_graph_is_drawn_in_full_detail():
    from atlas.draw.display import render_png
    from atlas.draw.scope import draw
    d = saved(*rc())
    charge(d)
    g = runs.graph([runs.Reader(d.root)], ["C1", "I(R1)"], (.001, .0012))
    assert (g["x"]["low"], g["x"]["high"]) == (.001, .0012) and abs(g["traces"][0]["max"] - 5 * (1 - math.exp(-1.2))) < .01
    render_png(draw(g, "rc"), d.root / "zoom.png", width=1000)
    assert (d.root / "zoom.png").stat().st_size > 5000
    refused("at most 8", runs.graph, [runs.Reader(d.root)], ["C1"] * 9)


def test_the_gap_between_two_parts_at_any_moment():
    r = runs.Reader(falling().root)
    gap, hit = r.line("gap(b, plate)"), math.sqrt(2 * .1 / G)
    for t in (0, .05, .1, .14):
        assert abs(gap.at(t) - (100 - 500 * G * t * t)) < .5, (t, gap.at(t))
    low, when = gap.lowest()
    assert low < .1 and abs(when - hit) < .02, (low, when)
    assert abs(gap.highest()[0] - 100) < .1 and gap.lowest(0, .1)[0] > 50
    assert abs(gap.first(50) - math.sqrt(2 * .05 / G)) < 1e-3
    assert abs(r.line("distance(b, plate)").at(0) - 115) < .01 and abs(r.line("z(b)").at(0) - 120) < .01
    assert abs(r.line("speed(b)").at(.1) - G * .1) < .01
    refused("did you mean plate", r.line, "gap(b, plat)")
    refused("can't be read", r.line, "weight(b)")


def test_the_gap_search_misses_nothing():
    d = saved(*arm(value=0, torque_nm=1), box("peg", 5, 5, 5), put("peg", ground=True), around(medium="vacuum", floor=False))
    d.data["assembly"]["components"]["peg"]["at"] = [60, -30, 150]
    d._write()
    d = Design(d.root)
    move(d, seconds=1, drive={"swing": [[0, 0], [.4, 70], [.9, -30]]})
    r = runs.Reader(d.root)
    fast, slow = r.line("gap(bar, peg)"), runs.Reader(d.root).line("gap(bar,peg)")
    low, high = fast.lowest(), fast.highest()
    looked = len(fast.known)
    y = slow.curve()[1]
    assert abs(low[0] - y.min()) < 2e-3 and abs(high[0] - y.max()) < 2e-3 and looked < len(y) / 2, (low, y.min(), high, y.max(), looked, len(y))
    level = (y.min() + y.max()) / 2
    assert [(round(t, 6), up) for t, up in fast.crossings(level)] == [(round(t, 6), bool(up)) for t, up in runs.Line("", "mm", slow.x, y).crossings(level)] != []
    assert abs(r.line("swing").at(.4) - 70) < 3 and abs(r.line("tilt(bar)").at(.4) - r.line("swing").at(.4)) < .05


def test_runs_are_numbered_and_old_ones_go_unless_a_goal_needs_them():
    d = saved(*rc())
    assert [charge(d, .001 * (i + 1)) for i in range(3)] == [1, 2, 3]
    d.apply({"do": "add_goal", "id": "slow", "expect": "end('C1') < 4", "run": 1})
    for _ in range(runs.KEEP):
        charge(d, .003)
    left = runs._numbers(d.root)
    assert left == [1, *range(4, 24)], left
    refused("there is no run 2", runs.pick, d.root, 2)
    assert runs.pick(d.root)["run"] == 23 and not list((d.root / ".atlas" / "runs").glob("*.tmp"))
    refused("nothing has been simulated", runs.pick, saved(*rc()).root)


def test_comparing_says_what_changed():
    d = saved(*rc())
    charge(d)
    d.apply({"do": "set_props", "ref": "R1", "props": {"ohms": 2000}})
    charge(d)
    a, b = runs.Reader(d.root, 1), runs.Reader(d.root, 2)
    assert abs(b.line("C1").first(2.5) / a.line("C1").first(2.5) - 2) < .01
    said = runs.changes(a.more["data"], b.more["data"])
    assert len(said) == 1 and "R1" in said[0] and "1000" in said[0] and "2000" in said[0], said
    names = [t["name"] for t in runs.graph([a, b], ["C1"])["traces"]]
    assert [n[:6] for n in names] == ["run 1:", "run 2:"], names


def test_a_goal_is_met_missed_or_out_of_date():
    d = saved(*rc())
    refused("nothing has been simulated", d.apply, {"do": "add_goal", "id": "fast", "expect": "first('C1', 2.5) < 0.001"})
    charge(d)
    d.apply([{"do": "add_goal", "id": "fast", "expect": "first('C1', 2.5) < 0.001", "why": "it must start quickly"}, {"do": "add_goal", "id": "safe", "expect": "highest('C1') < 4"},
             {"do": "add_goal", "id": "never", "expect": "first('C1', 9) < 1"}])
    now = {g["id"]: g for g in goals.standing(d)}
    assert {k: g["state"] for k, g in now.items()} == {"fast": "met", "safe": "missed", "never": "missed"}, now
    assert "never passes 9 V" in now["never"]["said"] and "the highest C1 is 5" in now["safe"]["said"], now
    found = {stem(f.key): f for f in check(d).findings if f.domain == "sim"}
    assert set(found) == {"goal:safe", "goal:never"} and found["goal:safe"].severity == "error"
    d.apply([{"do": "remove_goal", "id": k} for k in ("safe", "never")])
    d.apply({"do": "set_props", "ref": "R1", "props": {"ohms": 3000}})
    old = [f for f in check(d).findings if f.domain == "sim"]
    assert len(old) == 1 and old[0].severity == "warning" and "changed since run 1" in old[0].message, old
    assert goals.again(d) == [2] and goals.standing(d)[0]["state"] == "missed"
    d.apply({"do": "remove_goal", "id": "fast"})
    assert "goals" not in d.data["rules"] and not goals.standing(d)
    refused("there is no weight()", d.apply, {"do": "add_goal", "id": "x", "expect": "weight('C1') < 1"})
    refused("is a number", d.apply, {"do": "add_goal", "id": "x", "expect": "end('C1')"})
    refused("no net or pin 'R7.1'", d.apply, {"do": "add_goal", "id": "x", "expect": "end('R7.1') < 1"})
    refused("use add_assert", d.apply, {"do": "add_goal", "id": "x", "expect": "1 < 2"})


def test_a_goal_follows_a_movement_by_its_name_and_runs_beside_the_window():
    d = falling()
    ask = {"seconds": .4, "show": ["speed(b)"]}
    moves.keep(d.root, moves.make(d.data, "Drop it", [], ask))
    n = move(d, **ask)
    assert runs.facts(d.root, n)["name"] == "Drop it"
    d.apply({"do": "add_goal", "id": "lands", "expect": "end('gap(b, plate)') < 0.5 and lowest('gap(b, plate)', 0, 0.1) > 40"})
    assert d.data["rules"]["goals"]["lands"]["movement"] == "Drop it"
    c = checker.Checker()
    try:
        assert not [f for f in c.run(sys.executable, d.data, lambda _: None, d.root).findings if f.domain == "sim"]
        d.apply({"do": "add_goal", "id": "floats", "expect": "end('gap(b, plate)') > 5"})
        got = [f for f in c.run(sys.executable, d.data, lambda _: None, d.root).findings if f.domain == "sim"]
        assert [stem(f.key) for f in got] == ["goal:floats"], got
    finally:
        c.stop()


def test_frequency_goals_can_be_run_again():
    d = saved(*rc())
    spice.save(d.root, d.data, spice.over_frequency(Circuit(d.data), "PS1", ["C1"], 10, 1e5))
    name = runs.pick(d.root)["traces"][0]["name"]
    d.apply({"do": "add_goal", "id": "cuts", "expect": f"at(159.15, '{name}') < -2.8 and end('{name}') < -50"})
    assert goals.standing(d)[0]["state"] == "met", goals.standing(d)
    d.apply({"do": "set_props", "ref": "C1", "props": {"farads": 1e-8}})
    assert goals.again(d) == [2] and goals.standing(d)[0]["state"] == "missed"


def test_a_long_circuit_run_can_be_stopped():
    d, said = saved(*rc(10)), []

    def work():
        try:
            spice.over_time(Circuit(d.data), .25, drive={"PS1": {"wave": "square", "hz": 1e5, "low": 0, "high": 5}})
        except CommandError as e:
            said.append(str(e))
    t = threading.Thread(target=work)
    t.start()
    end = time.time() + 20
    while not spice.RUNNING and time.time() < end and t.is_alive():
        time.sleep(.02)
    time.sleep(.3)
    spice.stop()
    t.join(20)
    assert said and said[0].startswith("Stopped") and not spice.RUNNING, said


def test_the_assistant_can_use_them():
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
    from mcp.shared.exceptions import MCPError
    from atlas.agent.providers import atlas_server
    d = saved(*rc())
    spec = atlas_server(d.root)

    async def go():
        async with stdio_client(StdioServerParameters(command=spec["command"], args=spec["args"], env={**os.environ, **spec["env"]})) as (r, w), ClientSession(r, w) as s:
            await s.initialize()

            async def ask(tool, **args):
                got = (await s.call_tool(tool, args)).content
                return "\n".join(c.text for c in got if c.type == "text"), sum(c.type == "image" for c in got)
            assert "Nothing has been" in (await ask("atlas_runs"))[0]
            assert "Kept as run 1." in (await ask("atlas_simulate", seconds=.01, show=["C1"]))[0]
            said, pictures = await ask("atlas_read", what=["I(R1)", "C1"], at=[.001], between=[.0005, .002], level=2.5)
            assert pictures == 1 and "the design as it is now" in said and "at 1 ms it is 3.15" in said, said
            await ask("atlas_apply", commands=[{"do": "add_goal", "id": "quick", "expect": "first('C1', 2.5) < 0.001"}, {"do": "set_props", "ref": "R1", "props": {"ohms": 4000}}])
            assert "has changed since run 1, where it was met" in (await ask("atlas_goals"))[0]
            assert "NOT MET in run 2" in (await ask("atlas_goals", simulate=True))[0]
            said, _ = await ask("atlas_read", what=["C1"], compare=[1])
            assert "Run 1" in said and "4000" in said and "version 1" in said, said
            assert [r["design"] for r in json.loads((await ask("atlas_runs"))[0])] == ["now", "version 1"]
            said, pictures = await ask("atlas_render", names=["C1"])
            assert pictures == 1 and "C1:" in said and "R1.2" in said and "too small" not in said, said
            assert "did you mean" in (await ask("atlas_render", names=["C9"]))[0]
            try:
                await s.call_tool("atlas_simulate", {"seconds": .1, "drive": {"PS1": {"wave": "square", "hz": 1e5, "low": 0, "high": 5}}}, read_timeout_seconds=.5)
                raise AssertionError("it was meant to be cut off")
            except MCPError:
                pass
            assert "Still working on the circuit for 0.1 s" in (await ask("atlas_runs"))[0]
            assert json.loads((await ask("atlas_runs", wait=60))[0])[0]["run"] == 3, "it goes on after the assistant stopped waiting"
            assert "between is where" in (await ask("atlas_read", what=["C1"], between=[2, 1]))[0]
    asyncio.run(go())


def test_a_goal_is_judged_again_when_a_dimension_it_names_changes():
    with tempfile.TemporaryDirectory() as t:
        d = Design(t)
        limit = {"do": "set_param", "name": "threshold", "value": 6}
        d.apply([*rc(), limit])
        charge(d)
        d.apply({"do": "add_goal", "id": "limit", "expect": "highest('C1') < threshold"})
        state = lambda: [(g["state"], g["run"]) for g in goals.standing(d)]
        assert state() == [("met", 1)]
        d.apply({**limit, "value": 4})
        assert state() == [("missed", 1)] and goals.findings(d)[0].severity == "error" and goals.again(d) == []
        d.apply({"do": "waive", "finding": goals.findings(d)[0].key, "reason": "for now"})
        assert goals.findings(d)[0].waived == "for now"
        d.apply({**limit, "value": 3})
        f, = goals.findings(d)
        assert not f.waived and f.accepted_before == "for now", "it was accepted against another limit"
        d.apply({**limit, "value": 6})
        assert state() == [("met", 1)]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            fn()
            print("ok", name, flush=True)
