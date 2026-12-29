"""Tests of laying what a real robot did over the runs that predicted it. The recordings are made up, from runs whose hidden values are known. Most runs here are worked out by a formula instead of a simulation, so that hundreds of them take a second."""
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from test_code_tests import saved
from test_programs import near
from test_room import robot
from test_trials import PUSH, block, refused

from atlas import byhand, reality, runs, trials
from atlas.doc import COMMANDS, Design
from atlas.mech import motion

MOMENTS = np.linspace(0, 2, 201)


class Pretend:
    """A folder with a block that was pushed many times. How far it slides depends on the grip and on how the floor leans, and it turns with the lean.
    ranges: what is unsure, and between what if that isn't the usual. odd: a run that sets off much faster than the others."""

    def __init__(self, folder, count=50, ranges={"grip(floor)": (50, 150)}, odd=0):
        self.root, self.ways = Path(folder), {}
        self.d = block(folder, [k for k in ("lean(x)", "lean(y)", "grip(steel)", "weight(steel)") if k not in ranges], None)
        for k, between in ranges.items():
            if between:
                COMMANDS["set_range"](self.d, k, list(between), why="measured")
        saved(self.d, folder)
        s = trials.plan(folder, self.d, PUSH)
        self.folder = trials.home(folder) / s["mark"]
        (self.folder / "rows").mkdir(parents=True)
        (self.folder / "set.json").write_text(json.dumps({**s, "data": self.d.data}, default=float), encoding="utf-8")
        (self.folder / "aim.json").write_text(json.dumps({"count": count}), encoding="utf-8")
        self.s = trials._set(str(self.folder))
        for n in range(count + 1):
            values = trials.drawn(self.s, n)
            (self.folder / "rows" / f"{n:05d}.json").write_text(json.dumps({"n": n, "values": values, "ok": True, "wrong": [], "found": {}, "seconds": 2, "took": 0}), encoding="utf-8")
            self._keep(n, self.lines(values, 5 if n and n == odd else 1.5))

    def lines(self, values, speed=1.5) -> dict:
        slow = 9.80665 * (.35 * values.get("grip(floor)", 100) / 100 * values.get("grip(steel)", 100) / 100 + math.sin(math.radians(values.get("lean(x)", 0))))
        t = np.minimum(MOMENTS, speed / slow)
        way = 1000 * (speed * t - slow * t ** 2 / 2)
        turn = np.radians(20 * values.get("lean(x)", 0)) * t
        return {"went(block)": ("mm", way), "speed(block)": ("m/s", speed - slow * t), "heading(block)": ("°", np.degrees(turn)), "x(block)": ("mm", way * np.cos(turn)), "y(block)": ("mm", way * np.sin(turn) + way ** 2 / 4000)}

    def _keep(self, n, lines):
        class Reader:
            def line(self, q):
                return runs.Line(q, lines[q][0], MOMENTS, lines[q][1])
        trials._keep_lines(self.folder, n, Reader(), list(lines))

    def film(self, name, values, *what, noise=2.0, by=0.0, change=lambda t, v: v, seed=1) -> str:
        """A recording of a drive with these values, which began a while before the block was pushed."""
        rng, got, t = np.random.default_rng(seed), self.lines(values), np.arange(0, 2.2, 1 / 60)
        cols = [change(t, np.interp(t - .2, MOMENTS, got[q][1])) + by + rng.normal(0, noise, len(t)) for q in what]
        head = ",".join(["time (s)", *(f"{q[0]} ({got[q][0]})" for q in what)])
        (self.root / f"{name}.csv").write_text("\n".join([head, *(",".join(f"{v:.4f}" for v in row) for row in zip(t, *cols))]), encoding="utf-8")
        from atlas import measured
        return measured.load(self.root, self.root / f"{name}.csv").name

    def tape(self, values, off=0.0, **more) -> str:
        return reality.give(self.root, self.d, "went(block)", f"{self.lines(values)['went(block)'][1][-1] / 10 + off / 10:.2f} cm", "5 mm", **more)

    def compare(self) -> dict:
        return reality.compare(self.root, self.d)


def pretend(**more):
    return _Opened(more)


class _Opened(tempfile.TemporaryDirectory):
    def __init__(self, more):
        super().__init__()
        self.more = more

    def __enter__(self):
        return Pretend(super().__enter__(), **self.more)


def explained(r) -> str:
    return " ".join(r["explains"])


def narrowed(r, key="grip(floor)"):
    return next((x["to"] for x in r["narrow"] if x["key"] == key), None)


# ---- inside or outside

def test_a_number_by_hand():
    with pretend() as p:
        name = p.tape({"grip(floor)": 100})
        r = p.compare()
        (s,), said = r["results"], "\n".join(reality.words(r))
        assert s.inside == "inside" and len(s.runs) == 50 and "The 50 runs go from" in said and "isn't proof" in said, said
        near(s.high[0] - s.low[0], np.ptp([p.lines(x["values"])["went(block)"][1][-1] for x in trials.rows(p.folder) if x["n"]]))
        assert "mm wide" in said, said
        reality.forget(p.root, name)
        assert not reality.given(p.root) and not p.compare()["results"]
        refused(lambda: reality.forget(p.root, name), "there is no")
        far = float(s.high[0])
        reality.give(p.root, p.d, "went(block)", far + 30, 10, name="far")
        reality.give(p.root, p.d, "went(block)", far + 9, 10, name="just")
        r = p.compare()
        a, b = r["results"]
        assert a.inside == "outside" and "30 mm more than any" in a.said[0] and "20 mm beyond" in a.said[0], a.said
        assert b.inside == "edge", b.said        # the tape can be that far off


def test_what_can_be_given():
    with pretend() as p:
        give = lambda *a, **k: reality.give(p.root, p.d, *a, **k)
        refused(lambda: give(""), "say what was measured")
        refused(lambda: give("went(block)"), "give either value")
        refused(lambda: give("went(block)", 300), "no measurement is exact")
        refused(lambda: give("went(block)", "300 V", 5), "in V")
        refused(lambda: give("went(block)", "far", 5), "is a number")
        refused(lambda: give("went(block)", 300, -5), "can't be below 0")
        refused(lambda: give("went(block)", 300, 5, take="sometimes"), "take is")
        refused(lambda: give("went(block)", recording="nothing"), "no measurement has been loaded")
        assert not reality.given(p.root)
        assert give("end('went(block)') - at(.1, 'went(block)')", "0.2 m", "5 mm") in reality.given(p.root)
        assert give("speed(block)", 1.4, .05, take=.05) in reality.given(p.root)
        assert not (r := p.compare())["wrong"] and len(r["results"]) == 2, r["wrong"]
        assert "at 0.05 s" in reality.called(reality.given(p.root)["speed block"])


def test_it_says_outside_as_seldom_as_it_says():
    """Drives whose values come from the same ranges are as predicted. At most 1 in 20 may be called outside, and what is true has to stay in the narrowed ranges."""
    with pretend(ranges={"grip(floor)": (50, 150), "grip(steel)": None, "lean(x)": None}) as p:
        rng, wrong, lost, narrower = np.random.default_rng(3), {}, 0, 0
        spread = {u["key"]: (u["low"], u["high"]) for u in p.s["vary"]}
        for i in range(60):
            values = {k: rng.uniform(*v) for k, v in spread.items()}
            (p.root / ".atlas" / reality.FILE).unlink(missing_ok=True)
            p.tape(values, rng.uniform(-5, 5), name="number")
            reality.give(p.root, p.d, "speed(block)", recording=p.film("line", values, "speed(block)", noise=.02, seed=i), name="line")
            reality.give(p.root, p.d, "path(block)", recording=p.film("path", values, "x(block)", "y(block)", seed=i), name="path")
            r = p.compare()
            assert not r["wrong"], r["wrong"]
            for s in r["results"]:
                wrong[s.name] = wrong.get(s.name, 0) + (s.inside == "outside")
            lost += any(not x["to"][0] <= values[x["key"]] <= x["to"][1] for x in r["narrow"])
            narrower += bool(r["narrow"])
        assert all(n <= 6 for n in wrong.values()) and sum(wrong.values()) <= 12, wrong      # 3 each are to be expected, and more than 6 come 1 time in 30
        assert lost <= 2 and narrower > 40, (lost, narrower)


def test_too_few_runs_say_little():
    with pretend(count=10) as p:
        reality.give(p.root, p.d, "went(block)", 900, 5)
        r = p.compare()
        assert r["results"][0].inside == "few" or r["results"][0].inside == "outside", r["results"][0].said
        assert "10 runs are too few to see which values matter" in explained(r) and not r["narrow"]
        reality.forget(p.root, "went block")
        reality.give(p.root, p.d, "went(block)", float(r["results"][0].high[0]) + 30, 5)
        s = p.compare()["results"][0]
        assert s.inside == "few" and "With only 10 runs" in " ".join(s.said), s.said


def test_a_camera_may_stand_anywhere():
    with pretend(ranges={"grip(floor)": (50, 150), "lean(x)": None}) as p:
        values = {"grip(floor)": 90, "lean(x)": 1}
        got, t = p.lines(values), np.arange(0, 2, 1 / 60)
        x, y = (np.interp(t, MOMENTS, got[f"{q}(block)"][1]) for q in "xy")
        for name, way in (("turned", 1), ("mirror", -1)):
            a, v = math.radians(70), way * y
            rows = zip(t, 500 + math.cos(a) * x - math.sin(a) * v, math.sin(a) * x + math.cos(a) * v - 80)
            (p.root / f"{name}.csv").write_text("\n".join(["time (s),x (mm),y (mm)", *(",".join(f"{q:.3f}" for q in row) for row in rows)]), encoding="utf-8")
            from atlas import measured
            reality.give(p.root, p.d, "path(block)", recording=measured.load(p.root, p.root / f"{name}.csv").name, error="2 mm", name=name)
        a, b = p.compare()["results"]
        assert a.inside in ("inside", "edge") and b.inside == "outside" and "in a mirror" in " ".join(b.said), (a.said, b.said)


def test_one_strange_run_does_not_hide_the_rest():
    with pretend(odd=7) as p:
        reality.give(p.root, p.d, "went(block)", 1500, 10)
        s = p.compare()["results"][0]
        assert s.inside == "outside" and "Run 7 goes quite another way" in " ".join(s.notes) and "other 49 runs" in s.said[0], s.said


# ---- what explains it

def test_the_right_cause_and_the_ranges_that_agree():
    with pretend(ranges={"grip(floor)": (50, 150), "weight(steel)": None}) as p:
        p.tape({"grip(floor)": 56})
        r = p.compare()
        assert r["causes"][0]["keys"] == ["grip(floor)"] and 54 < r["causes"][0]["values"][0] < 58 and "less grip of" in explained(r), r["explains"]
        low, high = narrowed(r)
        assert low <= 56 <= high and high - low < 25 and not narrowed(r, "weight(steel)"), r["narrow"]      # how heavy it is makes no difference to how far it slides


def test_equal_explanations_are_all_told_and_how_to_tell_them_apart():
    with pretend(ranges={"grip(floor)": (70, 130), "grip(steel)": (70, 130), "lean(x)": (-4, 4)}) as p:
        true = {"grip(floor)": 70, "grip(steel)": 80}
        p.tape(true)
        r = p.compare()
        assert r["results"][0].inside == "edge" and {frozenset(c["keys"]) for c in r["causes"]} == {frozenset(x) for x in (("grip(floor)", "grip(steel)"), ("grip(floor)", "lean(x)"), ("grip(steel)", "lean(x)"))}, r["causes"]
        assert "2 other explanations fit about as well" in explained(r) and "a floor that leans about x" in explained(r) and "To tell them apart, measure the direction of block" in explained(r), r["explains"]
        reality.give(p.root, p.d, r["apart"], 0, 2)
        r = p.compare()
        assert [set(c["keys"]) for c in r["causes"]] == [{"grip(floor)", "grip(steel)"}], r["explains"]
        for key, v in {**true, "lean(x)": 0}.items():
            assert narrowed(r, key)[0] <= v <= narrowed(r, key)[1], r["narrow"]


def test_two_grips_that_are_multiplied_can_not_be_told_apart():
    X = np.random.default_rng(2).uniform(-1, 1, (50, 2))
    way = lambda X: 1 / (1 + X / 2).prod(1)
    vary = [{"key": f"grip({k})", "label": f"grip of {k}", "unit": "%", "low": 50, "high": 150} for k in ("floor", "steel")]
    found = reality.causes([reality.Told(0, reality.StandIn(X, way(X)), 1 / .7, .05)], vary, np.zeros(2))
    assert sorted(c["which"] for c in found) == [[0], [1]] and all(abs(c["at"][c["which"][0]] + .6) < .15 for c in found), found
    assert "divide the pull" in reality._by_itself("grip(floor)") and "voltage" in reality._by_itself("BT1.charge") and "turns" in reality._by_itself("left.M1.rpm")


def test_what_the_model_can_not_explain():
    with pretend() as p:
        reality.give(p.root, p.d, "went(block)", 1500, 5)
        r = p.compare()
        assert "Nothing inside the ranges explains this" in explained(r) and not r["narrow"] and not reality.commands(r), r["explains"]
        reality.forget(p.root, "went block")
        reality.give(p.root, p.d, "went(block)", 800, 5)
        r = p.compare()
        assert "If it is a range that is wrong, this would do it: less grip" in explained(r), r["explains"]
        reality.forget(p.root, "went block")
        shaken = p.film("shaken", {"grip(floor)": 100}, "went(block)", change=lambda t, v: v + 60 * np.sin(2 * np.pi * 2.5 * t) * (t > .2))
        reality.give(p.root, p.d, "went(block)", recording=shaken)
        r = p.compare()
        assert r["results"][0].strange and "No value explains the shape" in explained(r) and not r["narrow"], r["explains"]


def test_several_drives_together():
    with pretend(ranges={"grip(floor)": (50, 150), "grip(steel)": None}) as p:
        true = {"grip(floor)": 70, "grip(steel)": 100}
        p.tape(true, 4, name="first")
        one = narrowed(p.compare())
        p.tape(true, -4, name="second")
        reality.give(p.root, p.d, "went(block)", recording=p.film("third", true, "went(block)"), name="third")
        r = p.compare()
        both = narrowed(r)
        assert one[0] <= both[0] + 1 and both[0] <= 70 <= both[1] <= one[1] + 1 and both[1] - both[0] <= one[1] - one[0], (one, both)
        assert "first, second, third" in r["narrow"][0]["why"]
        p.tape({"grip(floor)": 140, "grip(steel)": 115}, name="other")
        r = p.compare()
        assert "together" in explained(r) and "Measure one of them again" in explained(r) and not r["narrow"], r["explains"]


# ---- narrowing, and what doesn't belong together

def test_narrowing_is_one_step_with_its_reason():
    with pretend() as p:
        d = Design(p.root)
        p.tape({"grip(floor)": 60}, name="tape")
        r = reality.compare(p.root, d)
        before = json.dumps(d.data["rules"])
        assert reality.changes(r) and json.dumps(Design(p.root).data["rules"]) == before
        d.apply(reality.commands(r), "you", "narrowed")
        kept = trials.ranges(d.data)["grip(floor)"]
        assert kept["between"] == narrowed(r) and "agrees with what was measured on" in kept["why"] and "tape" in kept["why"] and "Before that, measured" in kept["why"], kept
        again = reality.compare(p.root, d)
        assert not again["narrow"] and "already agrees with it" in explained(again), again["explains"]
        d.undo()
        assert json.dumps(d.data["rules"]) == before


def test_another_design_or_movement_is_not_compared():
    with pretend() as p:
        p.tape({"grip(floor)": 60}, name="tape")
        other = json.loads((p.root / ".atlas" / reality.FILE).read_text(encoding="utf-8"))
        other["tape"]["ask"] = {**other["tape"]["ask"], "seconds": 9}
        (p.root / ".atlas" / reality.FILE).write_text(json.dumps(other), encoding="utf-8")
        r = p.compare()
        assert not r["results"] and "tape" in r["other"] and "isn't compared" in " ".join(reality.words(r))
        COMMANDS["set_range"](p.d, "grip(floor)", [60, 140])
        p.compare()         # another range is no other design
        d = block(p.root)
        d.data["parts"]["block"]["features"][0]["size"] = [100, 80, 50]
        refused(lambda: reality.compare(p.root, Design.from_data(d.data)), "the design has changed since these runs")
        refused(lambda: reality.give(p.root, Design.from_data(d.data), "went(block)", 300, 5), "the design has changed since these runs")
    with tempfile.TemporaryDirectory() as t:
        refused(lambda: reality.give(t, block(t), "went(block)", 300, 5), "nothing has been tried many times yet")


# ---- with real simulations

def test_a_simulated_block_from_a_file():
    from atlas.agent import server
    with tempfile.TemporaryDirectory() as t:
        d = block(t)
        s = trials.run(t, d, PUSH, 40)
        hidden, other = trials.applied(d.data, {"grip(floor)": 52})
        film = motion.simulate(hidden.data, hidden.params, **PUSH, other=other)
        where = Path(t) / "hidden"
        motion.save(where, hidden.data, film, PUSH)
        x, y = runs.reader(where, 1).line("went(block)").curve()
        at = np.arange(0, x[-1], 1 / 60)
        (Path(t) / "drive.csv").write_text("\n".join(["time (s),went (mm)", *(f"{a:.4f},{b:.2f}" for a, b in zip(at, np.interp(at, x, y) + np.random.default_rng(1).normal(0, 2, len(at))))]), encoding="utf-8")
        was, server.ROOT = server.ROOT, Path(t)
        try:
            picture, said = server.atlas_reality("went(block)", recording="drive.csv", name="drive")
            picture, said = server.atlas_reality("went(block)", f"{y[-1] / 10:.1f} cm", "5 mm", name="tape")
            assert "drive: " in said and "tape: " in said and "40 runs" in said and '"set_range"' in said and "less grip of" in said, said
            low, high = narrowed(reality.compare(t, d))
            assert low <= 52 <= high and high - low < 25, (low, high)
            assert "nothing real" in str(server.atlas_reality(remove="tape") and server.atlas_reality(remove="drive")).lower()
        finally:
            server.ROOT = was
        assert not trials.unread(s["folder"], ["went(block)"])


def test_runs_that_did_not_keep_it_are_read_again():
    with tempfile.TemporaryDirectory() as t:
        d = block(t)
        s = trials.run(t, d, PUSH, 4)
        before = [r["values"] for r in trials.rows(s["folder"])]
        for f in (Path(s["folder"]) / "lines").glob("*"):       # as in a set from before lines were kept
            f.unlink()
        reality.give(t, d, "went(block)", 300, 5)
        r = reality.compare(t, d)
        assert not trials.unread(s["folder"], ["went(block)"]) and len(r["results"]) == 1 and [x["values"] for x in trials.rows(s["folder"])] == before
        assert (lines := trials.lines(s["folder"], 1)) and abs(lines["went(block)"].y[-1] - abs(lines["x(block)"].y[-1] - lines["x(block)"].y[0])) < 5


def test_a_wheeled_robot_with_an_uno():
    with tempfile.TemporaryDirectory() as t:
        d = saved(robot(at=(600, 1950)), t)
        s = trials.run(t, d, {"seconds": .8, "release": True}, 4)
        real = trials.lines(s["folder"], 4)
        reality.give(t, d, "went(chassis)", float(real["went(chassis)"].y[-1]), 5)
        reality.give(t, d, "I(BT1)", abs(reality.goals.value(reality._Kept(real), "average('I(BT1)')", d.params)[0]), .05, take="average")
        reality.give(t, d, "charge(BT1)", float(real["charge(BT1)"].y[-1] - real["charge(BT1)"].y[0]), .01, take="change")
        r = reality.compare(t, d)
        assert len(r["results"]) == 3 and not r["wrong"] and all(x.inside in ("inside", "edge") for x in r["results"]), [x.said for x in r["results"]]
        assert r["results"][1].runs.min() > 0, r["results"][1].runs


def test_the_form_asks_for_the_same():
    f = byhand.FORMS["atlas_reality"]
    assert {"what", "value", "error", "take", "recording", "columns", "align", "scale", "offset", "movement", "name", "remove"} == set(f.fields)
