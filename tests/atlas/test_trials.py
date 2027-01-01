"""Tests of trying a movement many times: what varies, that the share that works and what decides it are what the physics says, and that runs can be stopped and gone on with."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from test_code_tests import saved
from test_motion import make, part, put
from test_programs import near
from test_programs import refused as _refused
from test_room import CRATE, robot, seen, thing

from atlas import goals, runs, script, trials
from atlas.doc import COMMANDS, Design
from atlas.elec import live, spice
from atlas.elec.circuit import Circuit
from atlas.mech import motion, moves
from atlas.mech.surroundings import surroundings
from atlas.mech.wired import motor

PUSH = {"throw": {"block": {"speed": [1.5, 0, 0]}}, "release": True, "damage": False}
G = 9.80665


def block(folder, fixed=("lean(x)", "lean(y)", "grip(steel)", "weight(steel)"), floor=(50, 150)):
    """A block that is pushed along the floor. Only the floor's grip is unsure, so it is known which runs go too far."""
    d = make(part("block", {"type": "box", "size": [100, 80, 40]}), put("block", at=[0, 0, 20]), {"do": "set_surroundings", "floor_material": "laminate"})
    for k in fixed:
        _, _, usual = trials.named(d, k)
        COMMANDS["set_range"](d, k, [usual, usual])
    if floor:
        COMMANDS["set_range"](d, "grip(floor)", list(floor), why="measured")
    return saved(d, folder)


def refused(fn, words):
    try:
        _refused(words, fn)
    except Exception as e:
        if type(e).__name__ != "ToolError" or words not in str(e):
            raise


def by(d, ask) -> dict:
    return {u.key: u for u in trials.unknowns(d, ask)}


# ---- how often it works

def test_the_share_that_works_is_what_friction_says():
    with tempfile.TemporaryDirectory() as t:
        d = block(t)
        s = trials.run(t, d, PUSH, 30, ["end('x(block)') < 400"])
        first = {r["n"]: r for r in trials.rows(s["folder"])}
        s = trials.run(t, d, PUSH, 50, ["end('x(block)') < 400"])
        rows = {r["n"]: r for r in trials.rows(s["folder"])}
        assert sorted(rows) == list(range(51)) and all(rows[n] == first[n] for n in first)      # it went on from those that were done
        grip = surroundings(d.data).grip("steel", "laminate")
        needs = 1.5 ** 2 / 2 / grip / G / .4 * 100          # the share of the grip that just stops it after 400 mm
        for r in list(rows.values())[1:]:
            v = r["values"]["grip(floor)"]
            assert 50 <= v <= 150 and r["values"]["lean(x)"] == 0
            if abs(v - needs) > 1.5:
                assert r["ok"] == (v > needs), (v, needs, r)
            if abs(v - 100) < 20:
                near(r["found"]["at the end x(block)"][0], 1.5 ** 2 / 2 / (grip * v / 100) / G * 1000, .03)
        r = trials.standing(s["folder"])
        assert r["done"] == 50 and r["drawn"]["ok"] and r["likely"][0] < (150 - needs) / 100 < r["likely"][1], (r["likely"], needs)
        assert [x["key"] for x in r["decides"]] == ["grip(floor)"] and "in 0 of" in r["decides"][0]["text"], r["decides"]
        assert len(r["first"]) == 1 and r["first"][0]["count"] == 50 - r["good"] and not r["always"]
        x, = r["numbers"]
        assert x["by"][0][1:] == ("grip of the floor", "less") and x["ends"][0] < x["nine"][0] < x["drawn"] < x["nine"][1] <= x["ends"][1], x
        assert all(n == 0 or not rows[n]["ok"] for n in r["films"]) and r["first"][0]["run"] in r["films"]
        said = "\n".join(trials.words(r))
        assert f"It works in {r['good']} of 50 runs" in said and "grip of the floor" in said, said
        n = r["first"][0]["run"]
        assert f"Run {n} fails" in trials.about(r, n)[0] and "couldn't" not in said
        refused(lambda: trials.about(r, 99), "there is no run 99")

        assert trials.show(t, d.data, r, n) and motion.load(t)["design"] == motion.fingerprint(d.data)
        fine = next(k for k in rows if k and rows[k]["ok"])
        assert trials.film(r, fine) is None and trials.show(t, d.data, r, fine, make=True) and trials.film(r, fine)
        assert not trials.show(t, make(part("block", {"type": "box", "size": [100, 80, 41]}), put("block")).data, r, n)


def test_runs_are_the_same_every_time_and_differ_from_each_other():
    s = {"vary": [{"key": k, "low": a, "high": b, "own": False} for k, a, b in (("grip(floor)", 50, 150), ("start(x)", -20, 20), ("lean(x)", 0, 0))]}
    assert trials.drawn(s, 0) == {} and trials.drawn(s, 3) == trials.drawn(s, 3) != trials.drawn(s, 4)
    a, b = trials.drawn(s, 3), trials.drawn(s, 3, again=1)
    assert a["grip(floor)"] == b["grip(floor)"] and a["start(x)"] != b["start(x)"] and "lean(x)" not in a
    many = np.array([trials.drawn(s, n)["grip(floor)"] for n in range(1, 2001)])
    near(many.mean(), 100, .02)
    near(np.percentile(many, 10), 60, .05)


def test_the_strength_of_a_joint_varies_in_the_runs():
    """An arm that has to lift itself: whether it can is known from its weight."""
    with tempfile.TemporaryDirectory() as t:
        d = make(part("post", {"type": "box", "size": [20, 20, 100]}, {"type": "connector", "name": "p", "origin": [0, 20, 40], "z": [0, 1, 0], "x": [1, 0, 0]}),
                 part("arm", {"type": "box", "size": [200, 10, 10]}, {"type": "connector", "name": "p", "origin": [-100, 0, 0], "z": [0, 1, 0], "x": [1, 0, 0]}), put("post", id="post", ground=True), put("arm", id="arm"),
                 {"do": "add_joint", "id": "h", "a": "post.p", "b": "arm.p", "type": "revolute"}, {"do": "set_surroundings", "floor": False})
        needs = 200 * 10 * 10 * 1e-9 * 7850 * G * .1
        d._one({"do": "set_joint", "id": "h", "changes": {"torque_nm": round(needs, 4)}}, 0)
        d = saved(d, t)
        for k in ("weight(steel)", "grip(steel)"):
            COMMANDS["set_range"](d, k, [100, 100])
        s = trials.run(t, d, {"seconds": .4, "drive": {"h": [[0, 0], [.3, -30]]}, "damage": False}, 12, ["end('h') < -5"], only_goals=True)
        rows = [r for r in trials.rows(s["folder"]) if r["n"]]
        assert not trials.standing(s["folder"])["lost"], trials.standing(s["folder"])["lost"]
        for r in rows:
            v = r["values"]["h.torque_nm"]
            assert .84 * needs < v < 1.16 * needs
            if abs(v / needs - 1) > .04:
                assert r["ok"] == (v > needs), (v / needs, r["found"])
        assert 0 < sum(r["ok"] for r in rows) < 12


def test_how_sure_a_share_is():
    for good, of, low, high in ((0, 50, 0, .0713), (50, 50, .9287, 1), (25, 50, .3664, .6336), (9, 10, .5958, .9821)):      # Wilson's interval, as published tables have it
        a, b = trials.likely(good, of)
        assert abs(a - low) < 2e-3 and abs(b - high) < 2e-3, (good, of, a, b)
    assert trials.likely(0, 0) == (0, 1)


def test_nothing_decides_it_when_it_is_chance():
    rng = np.random.default_rng(3)
    vary = [{"key": f"k{i}", "label": f"k{i}", "unit": "%", "low": 0, "high": 100, "own": False} for i in range(20)]
    seen_ = 0
    for _ in range(20):
        got = [{"values": {u["key"]: float(rng.uniform(0, 100)) for u in vary}} for _ in range(60)]
        seen_ += len(trials._decides({"vary": vary}, got, rng.random(60) < .6))
    assert seen_ <= 3, seen_
    got = [{"values": {u["key"]: float(rng.uniform(0, 100)) for u in vary}} for _ in range(100)]
    ends = np.array([20 < r["values"]["k4"] < 80 for r in got])
    d, = trials._decides({"vary": vary}, got, ends)
    assert d["key"] == "k4" and d["how"] == "ends" and "or above" in d["text"], d


def test_what_happens_every_time_does_not_hide_the_rest():
    with tempfile.TemporaryDirectory() as t:
        d = block(t)
        s = trials.run(t, d, PUSH, 20, ["end('x(block)') < 400", "highest('speed(block)') < 1"])
        r = trials.standing(s["folder"])
        assert not r["good"] and len(r["always"]) == 1 and "speed" in r["always"][0] and not r["drawn"]["ok"], r["always"]
        assert 0 < r["apart"] < 20 and [w["count"] for w in r["first"]] == [20 - r["apart"]] and [x["key"] for x in r["decides"]] == ["grip(floor)"], r["first"]
        assert f"Apart from that, it works in {r['apart']} of 20" in "\n".join(trials.words(r))


# ---- what varies

def test_ranges_follow_what_is_known():
    d, _ = seen()
    crate = thing(d, CRATE)
    refused(lambda: COMMANDS["set_range"](d, f"weight({crate})", [1, 2]), "nobody said what")
    COMMANDS["set_thing"](d, crate, mass_kg=4, guess=True)
    ask = {"release": True}
    has = by(d, ask)
    u = has[f"weight({crate})"]
    assert (u.low, u.usual, u.high) == (2, 4, 8)
    COMMANDS["set_thing"](d, crate, mass_kg=4)
    u = by(d, ask)[f"weight({crate})"]
    near(u.low, 3.8), near(u.high, 4.2)
    assert {"start(x)", "start(turn)", "size(room)", "grip(walls)", "grip(floor)", "lean(y)"} <= set(has)
    assert has["grip(floor)"].low == 65
    COMMANDS["set_surroundings"](d, floor_material="laminate")
    assert by(d, ask)["grip(floor)"].low == 85
    assert "strength(aluminium 6061)" not in by(d, {**ask, "damage": False}) and "strength(aluminium 6061)" in has

    COMMANDS["set_range"](d, "start(x)", [-5, 5], why="there is a mark on the floor")
    u = by(d, ask)["start(x)"]
    assert u.own and (u.low, u.high) == (-5, 5) and "mark" in u.why
    COMMANDS["set_range"](d, "temperature", [5, 35])
    assert by(d, ask)["temperature"].high == 35
    COMMANDS["set_range"](d, "start(x)")
    assert by(d, ask)["start(x)"].high == 20
    COMMANDS["set_range"](d, "temperature")
    assert "ranges" not in d.data["rules"]
    for args, why in ((("grip(cheese)", [80, 120]), "floor"), (("grip(floor)", [0, 120]), "more than 0"), (("grip(floor)", [120, 80]), "[least, most]"), (("nose", [1, 2]), "start"), (("start(z)", [0, 1]), "x, y, turn")):
        refused(lambda: COMMANDS["set_range"](d, *args), why)


def test_a_circuit_and_its_motors_vary_too():
    d = robot()
    has = by(d, {"seconds": 1.0, "release": True})
    assert {"l.M1.rpm", "r.M2.stall_nm", "BT1.charge", "BT1.r_internal", "weight(nylon)", "strength(nylon)", "grip(rubber)"} <= set(has), list(has)
    assert (has["BT1.charge"].low, has["BT1.charge"].high) == (40, 100) and has["weight(nylon)"].high == 102
    assert not {"l.M1.rpm", "BT1.charge"} & set(by(d, {"circuit": False}))
    full, _ = trials.applied(d.data, {"l.M1.rpm": 200, "l.M1.stall_nm": 9.0})
    now = full.data["assembly"]["joints"]["l"]["wired"]["M1"]
    near(now["stall_nm"], motor(Circuit(full.data), "M1", now)["most"], 1e-6)          # no motor gives more than its current allows
    assert now["rpm"] == 200
    x, other = trials.applied(d.data, {"grip(rubber)": 90, "BT1.charge": 50, "size(room)": 102, "start(turn)": 2, "start(y)": -10, "lean(x)": .3})
    a, b = d.data["room"], x.data["room"]
    assert other == {"grip": {"rubber": .9}} and x.data["circuit"]["symbols"]["BT1"]["props"]["charge"] == 50
    near(b["scale"], a.get("scale", 1) * 1.02), near(b["at"][1], a["at"][1] * 1.02 - 10), near(b["turn"], a["turn"] + 2)
    assert surroundings(x.data).floor_tilt[0] == .3 and d.data == robot().data


def test_many_alike_are_told_in_one_line():
    u = [{"key": f"R{i}.ohms", "label": "", "unit": "Ω", "usual": 1e3, "low": 950, "high": 1050, "why": "within its tolerance of 5%", "many": True, "own": False} for i in range(1, 16)]
    line, = trials.varies({"vary": u})
    assert line == "R1.ohms, R2.ohms, R3.ohms, R4.ohms, R5.ohms, R6.ohms, R7.ohms, R8.ohms, R9.ohms, R10.ohms, R11.ohms, R12.ohms and 3 more, each by itself: ±5%. Within its tolerance of 5%.", line
    assert trials.share({"usual": 4, "low": 2, "high": 8}) == "-50% to +100%"


def test_ranges_are_in_the_script():
    with tempfile.TemporaryDirectory() as t:
        d = block(t)
        text = script.written(d.data)
        assert "[50, 150]" in text
        assert script.save(d, text.replace("[50, 150]", "[60, 150]"), text)
        assert d.data["rules"]["ranges"]["grip(floor)"] == {"between": [60, 150], "why": "measured"} and len(d.data["rules"]["ranges"]) == 5


# ---- when things go wrong

def test_a_start_that_is_blocked():
    with tempfile.TemporaryDirectory() as t:
        d, _ = seen()
        d._one({"do": "place_in_room", "at": [2100, 650], "turn": 0}, 0)
        d = saved(d, t)
        COMMANDS["set_range"](d, "start(x)", [-450, 0])         # the crate stands there
        ask = {"seconds": .2, "release": True, "damage": False}
        s = trials.run(t, d, ask, 8, ["hits() == 0"])
        r = trials.standing(s["folder"])
        assert r["done"] == 8 and not r["lost"], r["lost"]
        assert any(x["values"] != trials.drawn(r["set"], x["n"]) for x in trials.rows(s["folder"]))
        d._one({"do": "place_in_room", "at": [1750, 650], "turn": 0}, 0)
        refused(lambda: trials.run(t, d, ask, 8), "inside")
        assert len(trials.every(t)) == 1


def test_a_run_that_dies_and_asking_too_little():
    with tempfile.TemporaryDirectory() as t:
        d = block(t)
        dies = Path(t) / "dies.bat"
        dies.write_text("@exit 3\n")
        refused(lambda: trials.run(t, d, PUSH, 5, python=str(dies)), "stopped by itself")
        refused(lambda: trials.run(t, d, PUSH, 5, only_goals=True), "no goal")
        refused(lambda: trials.asked(t), "simulate the movement once")
        refused(lambda: trials.asked(t, "walk"), "no saved movement")
        refused(lambda: trials.asked(t, settings={"speed": 3}), "no setting speed")
        COMMANDS["set_range"](d, "grip(floor)", [100, 100])
        refused(lambda: trials.run(t, d, PUSH, 5), "nothing varies")


def test_ngspice_goes_on_when_memory_is_short():
    d = robot()
    x = live.Live(Circuit(d.data), {}, 1e6, step=1e-10)          # storing every step of it would take far more than any computer has
    try:
        x.to(1e-8)
    finally:
        x.close()
    assert spice.out_of_memory("Error: memory required (291.04 TB), made of") and not spice.out_of_memory("Error: timestep too small")


def test_the_oldest_sets_go():
    with tempfile.TemporaryDirectory() as t:
        for i in range(8):
            f = trials.home(t) / f"s{i}"
            f.mkdir(parents=True)
            (f / "set.json").write_text("{}")
            (f / "aim.json").write_text("{}")
            os.utime(f / "aim.json", (1e9 + i, 1e9 + i))
        trials._forget_old(t)
        assert [f.name for f in trials.every(t)] == ["s7", "s6", "s5", "s4", "s3", "s2"]


# ---- the assistant and goals

def test_the_assistant_can_ask_for_it():
    from atlas.agent import server
    with tempfile.TemporaryDirectory() as t:
        d = block(t)
        moves.keep(t, moves.make(d.data, "slide", [], PUSH))
        motion.save(t, d.data, motion.simulate(d.data, d.params, **PUSH), PUSH)
        COMMANDS["add_goal"](d, "stops", "end('x(block)') < 400")
        d.path.write_text(json.dumps(d.data), encoding="utf-8")
        was, server.ROOT = server.ROOT, Path(t)
        try:
            refused(lambda: server.atlas_trials(run=2), "nothing has been tried")
            said = server.atlas_trials(settings=PUSH, runs=0)
            assert "Not tried yet" in said and "grip(floor)" in said and "Measured (you set this)" in said, said
            said = server.atlas_trials("slide", runs=12)
            assert "of 12 runs" in said and "stops isn't met" in said, said
            r = trials.standing(trials.every(t)[0])
            n = r["first"][0]["run"]
            assert f"Run {n} fails" in server.atlas_trials(run=n) and motion.load(t)
            assert "x(block)" in str(server.atlas_read(["x(block)"], of_trial=n))
            refused(lambda: server.atlas_read(["x(block)"], of_trial=next(x["n"] for x in trials.rows(r["folder"]) if x["n"] and x["ok"])), "isn't kept")
            assert "changed since" not in server.atlas_trials(runs=0)
            COMMANDS["set_range"](d, "grip(floor)", [60, 140])
            d.path.write_text(json.dumps(d.data), encoding="utf-8")
            assert "changed since" in server.atlas_trials(runs=0)
        finally:
            server.ROOT = was


def test_hits_can_be_a_goal():
    with tempfile.TemporaryDirectory() as t:
        d, _ = seen()
        d._one({"do": "place_in_room", "at": [2150, 650], "turn": 0}, 0)
        result = motion.simulate(d.data, d.params, .8, release=True, damage=False, throw={"block": {"speed": [-1.5, 0, 0]}})
        motion.save(t, d.data, result, {})
        read = runs.reader(Path(t), 1)
        speed, when, who = read.hits()
        crate = thing(d, CRATE)
        assert crate in who and .2 < speed < 1.5 and .1 < when < .6, (speed, when, who)
        assert read.hits("block", crate)[0] == speed and read.hits("the wall")[0] == 0
        ok, said = goals.judge(Path(t), 1, "hits() == 0", d.params)
        assert ok is False and crate in said, said
        assert goals.judge(Path(t), 1, "hits() < 1.5", d.params)[0]
        refused(lambda: read.hits("nobody"), "nobody")


def test_a_wheeled_robot_with_an_uno_many_times():
    with tempfile.TemporaryDirectory() as t:
        d = saved(robot(at=(600, 1950)), t)
        d.apply({"do": "set_props", "ref": "BT1", "props": {"amps_max": .3}})
        s = trials.run(t, d, {"seconds": .8, "release": True}, 5, ["hits() == 0", "end('x(chassis)') > 0"])
        r = trials.standing(s["folder"])
        assert r["done"] == 5 and not r["lost"] and len(r["always"]) == 1 and "BT1" in r["always"][0] and r["apart"] == 5, (r["always"], r["first"], r["lost"])
        far = [x["found"]["at the end x(chassis)"][0] for x in trials.rows(s["folder"])]
        assert len({round(x) for x in far}) == 6, far
