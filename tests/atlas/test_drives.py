"""Real drives. The robot is the one in doc/closed-loop-robot, with a program that only drives for a moment. Its measuring board is checked against a simulation of all of it together, where the truth is known, and the whole of a drive with two stand-ins (stand_in.py) between which a small made-up world turns the wheels. No real robot takes part."""
import functools
import json
import math
import os
import pickle
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from stand_in import StandIn
from test_code_tests import saved
from test_room import BROWN, WHITE, Made, glb

from atlas import bench, drives, goals, release, runs, trials, units
from atlas.doc import CommandError, Design
from atlas.elec import gauge, mcu, plugged, programs
from atlas.elec.circuit import Circuit
from atlas.importers import scan
from atlas.mech import motion, moves, room, under
from atlas.mech.model import Model
from atlas.rules import check

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "doc" / "closed-loop-robot"))
import rover  # noqa: E402

DRIVES = '''const int GO = 9;
bool going = false;
unsigned long began = 0;
void setup() { digitalWrite(GO, LOW); pinMode(GO, OUTPUT); Serial.begin(115200); Serial.println("ready"); }
void loop() {
  int c = Serial.read();
  if (c == 'g' && !going) { going = true; began = millis(); digitalWrite(GO, HIGH); Serial.println("on"); }
  if (going && (c == 's' || millis() - began >= 400)) { digitalWrite(GO, LOW); going = false; Serial.println("off"); }
}'''
ASK = {"seconds": 1.4, "release": True, "damage": False, "inputs": {"A1.serial": [[.1, "g"]]}}
GOALS = {"far": "end('went(base)') > 100", "short": "end('went(base)') < 400", "straight": "abs(end('y(base)') - start('y(base)')) < 15", "current": "highest('I(RS1)') < 3", "off": "end('V(A1.D9)') < 2", "clear": "hits() == 0", "stands": "end('speed(base)') < 0.05"}
WHEEL = math.pi * rover.WHEEL       # mm for each turn


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
        return str(e)
    raise AssertionError("not refused")


@functools.lru_cache(1)
def simulated() -> bytes:
    """The design, and what a simulation of it with both programs gave."""
    d = Design(Path(tempfile.mkdtemp(prefix="atlas_test_")))
    d.apply([*rover.commands(), {"do": "set_code", "ref": "A1", "files": {"main.ino": DRIVES}}])
    lane = Made(noise=.001)
    lane.sheet((0, 0, 0), (1.6, 0, 0), (0, 1.2, 0), BROWN)
    lane.sheet((1.6, 0, 0), (0, 1.2, 0), (0, 0, .5), WHITE, .08)
    spec, triangles, _ = room.survey(scan.read(glb(*lane.scan(), "lane.glb")), "lane.glb")
    d.apply([{"do": "store_room", "room": spec, "triangles": triangles}, {"do": "place_in_room", "at": [400, 600], "turn": 0}])
    return pickle.dumps((d.data, motion.simulate(d.data, d.params, **ASK)))


def predicted(wanted=GOALS) -> tuple[Design, dict]:
    """A folder with the design, its movement, the goals and the simulation, as before a first drive."""
    data, r = pickle.loads(simulated())
    d = Design(Path(tempfile.mkdtemp(prefix="atlas_test_")))
    d.data.clear()
    d.data.update(data)
    (d.root / ".atlas").mkdir(exist_ok=True)
    moves.keep(d.root, moves.make(d.data, "Go", [], ASK))
    motion.save(d.root, d.data, r, ASK)
    d.apply([{"do": "add_goal", "id": k, "expect": g} for k, g in wanted.items()])
    return d, r


def driven(d, r, raw=None, state="done", real=True, purpose="check", hand=None, name="") -> int:
    """Keep what the measuring board said in the simulation, as if it had come from a drive."""
    plan = drives.ready(d, name)
    raw = [text for _, text in r["told"]["A2"]] if raw is None else raw
    return drives.keep(d.root, {**plan, "when": time.time(), "purpose": purpose, "where": "", "state": state, "said": "It was stopped.", "hand": hand or {}, "told": [], "real": real}, raw, d.data)


def truth(d, q) -> runs.Line:
    return runs.reader(d.root, 1).line(q)


def by_tape(d) -> dict:
    ends = {q: float(np.ptp(truth(d, f"{q}(base)").y[[0, -1]])) for q in ("went", "y")}
    return {"went": ends["went"], "aside": ends["y"], "error": 3.0, "touched": False}


def states(v) -> dict:
    return {g["id"]: g["state"] for g in v["goals"]}


# ---- the measuring board

def test_its_program_is_made_from_its_wiring():
    d, _ = predicted()
    ckt = Circuit(d.data)
    w = gauge.wiring(ckt, "A2")
    assert set(w.turns) == {"l", "r"} and all(n == rover.SLOTS for _, n in w.turns.values())
    told = list(gauge.meanings(ckt, w).values())
    assert [(q, round(by, 6)) for q, by in told if q.startswith("I(")] == [("I(RS1)", 10.0)]
    assert [round(by, 4) for q, by in told if q.startswith("V(")] == [round(11500 / 1500, 4)]
    assert programs.of(d.data)["A2"] == gauge.program(ckt, "A2")


def test_setting_up_refuses_what_could_not_judge_the_robot():
    d, _ = predicted()
    s = dict(drives.of(d.data))
    ask = lambda **k: lambda: d.apply({"do": "set_drive", **{x: s[x] for x in ("robot", "gauge", "go", "base")}, **k})
    refused("a board of its own", ask(gauge="A1"))
    refused("wire A1.D6 to a digital pin of A2", ask(go="A1.D6"))
    refused("a pin of A1", ask(go="A2.D4"))
    refused("make it stop", ask(stop=""))
    refused("no component", ask(base="nothing"))
    d.apply({"do": "rename_symbol", "ref": "A1", "to": "A7"})
    assert drives.of(d.data)["robot"] == "A7" and drives.of(d.data)["go"] == "A7.D9"


def test_what_it_measures_agrees_with_what_happened():
    d, r = predicted()
    got = drives.reading(d.root, driven(d, r))
    assert not got.wrong and not got.notes, (got.wrong, got.notes)
    for q in ("l", "r", "went(base)", "x(base)", "y(base)", "heading(base)", "speed(base)", "V(BT1.+)", "I(RS1)"):
        k, t = got.known(q), truth(d, q)
        x = np.linspace(.12, 1.39, 500)
        y, low, high = (np.interp(x, k.line.x, v) for v in (k.line.y, k.line.y - k.under, k.line.y + k.over))
        real = np.interp(x, t.x, t.y)
        off = np.maximum(low - real, real - high).max()
        assert off < .01 * np.ptp(t.y) + 1e-6, f"{q} is {off} outside what the gauge says it can be off"
    assert abs(got.known("went(base)").line.y[-1] - truth(d, "went(base)").y[-1]) < 15
    assert abs(got.known("I(RS1)").line.highest()[0] - truth(d, "I(RS1)").highest()[0]) < .15


def test_a_step_between_two_readings_is_inside_what_they_can_be_off():
    """The motors go off right after a reading, so it says 1 A and the next one 0, and neither saw both. Until the step it was still 1 A."""
    d, _ = predicted()
    ckt = Circuit(d.data)
    meant = gauge.meanings(ckt, gauge.wiring(ckt, "A2"))
    i = list(meant.values()).index(next(m for m in meant.values() if m[0] == "I(RS1)"))
    by, t = meant[list(meant)[i]][1], np.arange(20) * gauge.EVERY
    y = np.zeros((20, len(meant)))
    y[:10, i] = 1 / by / gauge.REF * gauge.STEPS
    out = drives.Reading(ckt=ckt, began=0.0)
    drives._volts(out, gauge.Seen(t=t, mean=y, least=y, most=y), meant, {}, t, lambda x: x)
    k = out.lines["I(RS1)"]
    step = t[9]
    x = np.linspace(step - 2 * gauge.EVERY, step, 50)
    low, high = np.interp(x, k.line.x, k.line.y - k.under), np.interp(x, k.line.x, k.line.y + k.over)
    assert (low <= 1).all() and (high >= 1).all(), (low, high)
    far = k.line.x < step - 2 * gauge.EVERY
    assert (k.over[far] < .2).all(), "where nothing changes, it is as sure as before"


# ---- the verdict

def test_a_goal_passes_only_if_it_holds_however_far_a_reading_is_off():
    x = np.linspace(0, 1, 11)
    line = drives.Known(runs.Line("I(R1)", "A", x, np.full(11, 2.0)), np.full(11, .3), np.full(11, .5))
    got = drives.Reading({"I(R1)": line}, {"went(base)": (500.0, 5.0, "mm")}, seconds=1.0)
    said = lambda expect: drives.judge(got, expect, {"most": 2.6})[0]
    assert said("highest('I(R1)') < most") == "passed" and said("highest('I(R1)') < 2.4") == "close" and said("highest('I(R1)') < 1.6") == "failed"
    assert said("lowest('I(R1)') > 1.6") == "passed" and said("lowest('I(R1)') > 1.8") == "close"
    assert said("end('went(base)') > 490 and highest('I(R1)') < 2.4") == "close" and said("end('went(base)') > 510 and highest('I(R1)') < 2.4") == "failed"
    assert said("first('I(R1)', 9) < 1") == "failed"
    assert said("highest('V(R1)') < 3") == "unmeasured" and said("highest('went(base)') < 900") == "unmeasured" and said("hits() == 0") == "unmeasured"
    got.touched = True
    assert said("hits() == 0") == "failed"


def test_what_a_goal_forbids_is_found_between_the_ends_of_a_reading():
    """What breaks or meets a goal can lie in the middle of what was possible, or right at its edge."""
    got = drives.Reading(ends={"went(base)": (500.0, 5.0, "mm"), "x(base)": (10.0, 2.0, "mm")})
    said = lambda expect: drives.judge(got, expect, {})[0]
    went, x = "end('went(base)')", "end('x(base)')"
    for expect, want in ((f"abs({went} - 502) > 1", "close"), (f"abs({went} - 502) < 1", "close"), (f"abs({went} - 502) < 8", "passed"), (f"abs({went} - 520) > 14", "passed"), (f"abs({went} - 520) < 14", "failed"),
                         (f"{went} != 501.3", "close"), (f"{went} == 501.3", "close"), (f"{went} != 506", "passed"), (f"{went} < 505", "close"), (f"{went} <= 505", "passed"), (f"{went} > 505", "failed"), (f"{went} >= 505", "close"),
                         (f"{went} < 497 or {went} > 503", "close"), (f"{went} < 503 or {went} > 497", "passed"), (f"{went} < 497 and {went} > 503", "failed"), (f"not (499 < {went} < 501)", "close"), (f"sin({went}) > 0.5", "passed"),
                         (f"sin({went} * 90) < 0.9", "close"), (f"{went} - {went} == 0", "close"), (f"{went} / {x} > 41", "passed"), (f"{went} / {x} > 42", "close"), (f"min({went}, 503) <= 503", "passed"), (f"({went} - 500) ** 2 > 0", "close")):
        assert said(expect) == want, (expect, said(expect), want)


def test_a_moment_that_may_never_come_does_not_pass():
    x = np.linspace(0, 1, 11)
    line = lambda y, off: drives.Reading({"I(R1)": drives.Known(runs.Line("I(R1)", "A", x, y), np.full(11, off), np.full(11, off))}, seconds=1.0)
    said = lambda got, expect: drives.judge(got, expect, {})[0]
    rises = line(np.linspace(0, 2, 11), .2)      # passes 1 A between 0.4 and 0.6 s
    assert said(rises, "first('I(R1)', 1) < 0.65") == "passed" and said(rises, "first('I(R1)', 1) < 0.5") == "close" and said(rises, "first('I(R1)', 1) < 0.35") == "failed"
    assert said(rises, "at(first('I(R1)', 1), 'I(R1)') < 1.5") == "passed" and said(rises, "at(first('I(R1)', 1), 'I(R1)') < 1") == "close"
    assert said(rises, "first('I(R1)', 1.9) < 2") == "close", "it may have ended below that"
    assert said(rises, "first('I(R1)', 2.5) < 2") == "failed", "it can't have reached that"


def test_a_touch_says_nothing_of_what_it_touched():
    parts = {"assembly": {"components": {"base": {}, "arm": {}}}}
    def said(expect, touched, whole=False):
        got = drives.Reading(touched=touched, ends={"went(base)": (500.0, 5.0, "mm")})
        if whole:
            got.ckt = type("Ckt", (), {"data": parts})()
        return drives.judge(got, expect, {})[0]
    assert said("hits() == 0", False) == said("hits('base', 'the wall') == 0", False) == "passed" and said("hits('base', 'the wall') > 0", False) == "failed"
    assert said("hits() == 0", True) == "failed" and said("hits() > 0", True) == "passed"
    for expect in ("hits('base', 'the wall') > 0", "hits('base', 'the wall') == 0", "hits('base') == 0", "hits() < 50", "hits('base', 'the wall') < 50 and end('went(base)') > 490"):
        assert said(expect, True) == "unmeasured", (expect, said(expect, True))
    assert said("hits('base', 'the wall') == 0 and end('went(base)') > 510", True) == "failed", "whatever it touched, it didn't go far enough"
    for touched in (True, False):
        assert said("hits('base', 'the floor') == 0", touched) == "unmeasured" and said("hits('base', 'arm') == 0", touched, True) == "unmeasured", "a person was only asked about what stands around it"
    assert said("hits() == 0", None) == "unmeasured"


def test_a_drive_passes_only_with_what_was_measured_by_hand():
    d, r = predicted()
    n = driven(d, r)
    v = drives.verdict(d.root, n)
    refused("how far it went", drives.by_hand, d.root, n, aside=5)
    assert v["came"] == "unsure" and states(v) | {"clear": "", "straight": ""} == {k: "passed" for k in GOALS} | {"clear": "", "straight": ""}, drives.in_words(v)
    assert states(v)["clear"] == "unmeasured" and states(v)["straight"] == "close" and "tape" in drives.in_words(v)[-1]
    drives.by_hand(d.root, n, **by_tape(d))
    v = drives.verdict(d.root, n)
    assert v["came"] == "passed", drives.in_words(v)
    drives.by_hand(d.root, n, touched=True)
    assert states(drives.verdict(d.root, n))["clear"] == "failed"
    assert len(drives.load(d.root, n)["hands"]) == 2
    refused("further to the side", drives.by_hand, d.root, n, went=10, aside=50)


def test_a_missed_goal_is_a_problem_of_the_design():
    d, r = predicted({**GOALS, "far": "end('went(base)') > 1000"})
    n = driven(d, r, hand=by_tape(d))
    assert drives.verdict(d.root, n)["came"] == "failed" and drives.standing(d)["state"] == "failed"
    found = [f for f in check(d, ["sim"]).findings if f.rule == "drive"]
    assert len(found) == 1 and "goal far" in found[0].title and "Measured: " in found[0].message and not found[0].waived
    d.apply({"do": "waive", "finding": found[0].key, "reason": "known"})
    assert [f.waived for f in check(d, ["sim"]).findings if f.rule == "drive"] == ["known"]


def test_a_tape_that_disagrees_leaves_only_what_it_measured():
    d, r = predicted({**GOALS, "along": "highest('went(base)', 0, 0.5) < 900"})
    n = driven(d, r, hand={**by_tape(d), "went": 120.0, "aside": 0.0})
    v = drives.verdict(d.root, n)
    assert "slipped" in v["notes"][0] and states(v)["far"] == "passed" and states(v)["along"] == "unmeasured" and v["came"] == "unsure", drives.in_words(v)


def test_readings_that_are_not_whole_judge_nothing():
    d, r = predicted()
    raw = [text for _, text in r["told"]["A2"]]
    edges = [i for i, x in enumerate(raw) if x.startswith("E ")]
    volts = [i for i, x in enumerate(raw) if x.startswith("A ")]
    middle = edges[len(edges) // 2]
    go = 1 << mcu.BITS["D4"]
    pins = lambda x: int(x.split()[3], 16)
    n, one, was = 0, [], None
    for x in raw:       # as if the sensor of one wheel never changed
        if x.startswith("E "):
            now = pins(x) & ~(1 << mcu.BITS["D2"])
            if now == was:
                continue
            was, n, x = now, n + 1, f"E {n + 1} {x.split()[2]} {now:X}"
        elif x.startswith("A "):
            x = f"A {n} {x.split(' ', 2)[2]}"
        one.append(x)
    for raws, why in (([x for i, x in enumerate(raw) if i != middle], "lost"), ([x for i, x in enumerate(raw) if not volts[40] < i < volts[80] or i in edges], "silent"),
                      (["gauge 1 00000000", *raw[1:]], "program"), ([x for i, x in enumerate(raw) if i != edges[-1]], "lost"), (one, "hardly turned")):
        v = drives.verdict(d.root, driven(d, r, raws, hand=by_tape(d)))
        assert v["came"] == "unusable" and why in v["wrong"] and set(states(v).values()) == {"unmeasured"}, (why, drives.in_words(v))
    assert "stopped" in drives.verdict(d.root, driven(d, r, state="broken off"))["wrong"]
    n = driven(d, r)
    f = drives._file(d.root, n, "txt")
    f.write_text(f.read_text() + "E 1 2 0\n")
    assert "changed after it" in drives.verdict(d.root, n)["wrong"]


# ---- what drives prove

def test_five_good_drives_of_the_same_revision_prove_it():
    d, r = predicted()
    assert drives.standing(d)["state"] == "none"
    driven(d, r, real=False, hand=by_tape(d))
    assert drives.standing(d)["state"] == "none", "a stand-in proves nothing"
    for k in range(drives.NEEDED):
        assert drives.standing(d)["state"] in ("none", "few")
        n = driven(d, r, hand=by_tape(d))
    assert drives.standing(d)["state"] == "proven", drives.standing(d)["said"]
    q = drives.load(d.root, n)
    drives._save(d.root, {**q, "purpose": "fit"})
    assert drives.standing(d)["state"] == "few" and "1 more to go" in drives.standing(d)["said"], "a drive the model was corrected with is no check"
    drives._save(d.root, q)
    late = driven(d, r, hand={**by_tape(d), "touched": True})
    assert drives.standing(d)["state"] == "failed"
    drives._save(d.root, {**drives.load(d.root, late), "purpose": "fit"})
    assert drives.standing(d)["state"] == "failed", "correcting the model with a failed drive doesn't make it good"
    d.apply({"do": "set_props", "ref": "R1", "props": {"ohms": 330}})
    assert drives.standing(d)["state"] == "old"
    refused("simulate Go", drives.ready, d)


def test_a_drive_is_refused_without_a_prediction_or_with_other_wiring():
    d, _ = predicted()
    assert drives.ready(d)["began"] < .12 and drives.ready(d)["send"] == [[.1, "g"]]
    code = programs.of(d.data)["A2"]
    code["main.ino"] += "// mine\n"
    refused("Use set_drive again", drives.ready, d)
    d, _ = predicted({})
    refused("goals", drives.ready, d)
    d.apply({"do": "remove_drive"})
    refused("set_drive", drives.ready, d)


def test_a_drive_that_corrects_the_model_is_no_check_any_more():
    d, r = predicted()
    n = driven(d, r, hand=by_tape(d))
    refused("Will it work?", drives.learn, d.root, d, n)
    assert drives.load(d.root, n)["purpose"] == "check"
    s = trials.plan(d.root, d, ASK, movement="Go")
    folder = trials.home(d.root) / s["mark"]
    (folder / "rows").mkdir(parents=True)
    (folder / "set.json").write_text(json.dumps({**s, "data": d.data}, default=float), encoding="utf-8")
    (folder / "aim.json").write_text('{"count": 3}', encoding="utf-8")
    for k in range(4):
        (folder / "rows" / f"{k:05d}.json").write_text(json.dumps({"n": k, "values": trials.drawn(trials._set(str(folder)), k), "ok": True, "wrong": [], "found": {}, "seconds": ASK["seconds"], "took": 0}), encoding="utf-8")
        trials._keep_lines(folder, k, runs.reader(d.root, 1), ["went(base)", "heading(base)", "I(RS1)"])
    assert len(drives.learn(d.root, d, n)) == 3 and drives.load(d.root, n)["purpose"] == "fit"
    from atlas import reality
    got = reality.compare(d.root, d)["results"]
    assert len(got) == 3 and "no check" not in drives.standing(d)["said"] and drives.standing(d)["state"] == "none"
    assert drives.learn(d.root, d, n) == [], "the same drive isn't given twice"


def released(d) -> tuple[Path, dict]:
    """Release it with every open check accepted that has nothing to do with drives."""
    open_ = {r.get("finding") for r in release.open_ones(release.review(d))} | {r["id"] for r in release.open_ones(release.review(d))}
    if known := [f.key for f in check(d).findings if f.key in open_]:
        d.apply([{"do": "waive", "finding": k, "reason": "only a test"} for k in known])
    to = release.make(d, "A", "First one", "Ada")
    return to, release.about(to)


def test_a_release_holds_the_drives_that_prove_it():
    d, r = predicted()
    driven(d, r, hand={**by_tape(d), "touched": True})
    drives._save(d.root, {**drives.load(d.root, 1), "print": "of another version"})
    for _ in range(drives.NEEDED):
        driven(d, r, hand=by_tape(d))
    to, a = released(d)
    assert next(x["state"] for x in a["rows"] if x["id"] == "drives:proven") == release.PASS and not any(w["id"] == "drives:proven" for w in a["warnings"])
    kept = {f for f in a["files"] if f.startswith("evidence/drives/")}
    assert kept == {f"evidence/drives/{n:04d}.{end}" for n in range(2, 7) for end in ("json", "txt", "design")}, "only the drives of this version belong to it"
    shutil.rmtree(d.root / ".atlas" / "drives")
    assert release.verify(to) == [] and release.judged_again(to) == []
    raw = to / "evidence" / "drives" / "0003.txt"
    raw.write_bytes(raw.read_bytes() + b"\n")
    assert release.verify(to) and any("real robot" in s for s in release.judged_again(to))


def test_too_few_drives_are_told_and_a_failed_one_stops_a_release():
    d, r = predicted()
    told = lambda: [w["said"] for w in release.review(d)["warnings"] if w["id"] == "drives:proven"]
    assert "hasn't driven" in told()[0]
    driven(d, r, hand=by_tape(d))
    assert "4 more to go" in told()[0]
    n = driven(d, r, hand={**by_tape(d), "touched": True})
    assert not told() and [x["id"] for x in release.open_ones(release.review(d)) if x["id"].startswith("drive")] == [f"drive:clear:{n}"]


# ---- a whole drive, with two stand-ins

class World(threading.Thread):
    """What is between the two boards: motors that follow the robot's pin, wheels with slotted discs, a battery."""

    def __init__(self, robot, meter, speed=(2.0, 2.0), go=True, stuck=False, volts=6.3):
        super().__init__(daemon=True)
        self.robot, self.meter, self.speed, self.go, self.stuck, self.volts = robot, meter, speed, go, stuck, volts
        self.turned, self.on, self.over = [0.0, 0.0], False, False
        for pin in ("D2", "D3", "D4", "D5"):
            meter.set(pin, False)
        self.start()

    def run(self):
        rate, last, was = [0.0, 0.0], time.perf_counter(), [False, False, False]
        while not self.over:
            now = time.perf_counter()
            dt, last = now - last, now
            chip, bit = self.robot.chip, 1 << mcu.BITS["D9"]
            on = bool(chip and chip.driven & chip.high & bit) or self.stuck and self.on
            self.on = self.on or on
            for i in (0, 1):
                rate[i] += ((self.speed[i] if on else 0) - rate[i]) * min(dt / .05, 1)
                if rate[i] < .02 and not on:
                    rate[i] = 0
                self.turned[i] += rate[i] * dt
            levels = [on and self.go, *(int(t * 2 * rover.SLOTS + .5) % 2 == 1 for t in self.turned)]
            for pin, a, b in zip(("D4", "D2", "D3"), was, levels):
                if a != b:
                    self.meter.set(pin, b)
            was = levels
            self.meter.knob = {0: (.6 if on else 0) * .1, 1: (self.volts - .4 * on) * 1500 / 11500}
            time.sleep(.001)


@contextmanager
def boards(d, swap=False, **k):
    """Both boards plugged in, and what is between them."""
    was, two = os.environ.get("ATLAS_STAND_IN"), [StandIn(), StandIn()]
    f = d.root / "plugged.txt"
    f.write_text("".join(f"{s.address} {name}\n" for s, name in zip(two, ("Robot's board", "Gauge"))))
    os.environ["ATLAS_STAND_IN"] = str(f)
    w = World(*two[::-1 if swap else 1], **k)
    saved(d, d.root)
    try:
        yield (*two, w)
    finally:
        bench.stop(d.root)
        w.over = True
        w.join()
        for s in two:
            s.close()
        os.environ.pop("ATLAS_STAND_IN")
        if was:
            os.environ["ATLAS_STAND_IN"] = was


def drive(d, a, b, during=None, say="yes", **job) -> tuple[dict, list[str]]:
    """Have a drive done, with a person who does all that is asked. Returns how it ended and what was asked."""
    bench.start(d.root, {"ref": "A1", "port": a.address, "gauge_port": b.address, "drive": True, "movement": "Go", **job})
    asked, end = [], time.time() + 90
    while (j := bench.now(d.root))["state"] != "ended":
        assert time.time() < end, j
        if j.get("wants") and (not asked or asked[-1] != j["wants"]):
            asked.append(j["wants"])
            bench.tell(d.root, "done", said=say)
        if during and len(asked) == 2 and not j.get("wants"):
            during()
        time.sleep(.02)
    return j, asked


def test_a_whole_drive():
    d, _ = predicted()
    with boards(d) as (a, b, w):
        assert [p.key for p in plugged.found()] and len({p.key for p in plugged.found()}) == 2
        j, asked = drive(d, a, b, where="on the table")
        assert not j.get("wrong") and "Drive 1 is kept" in j["said"], j
        assert len(asked) == 3 and "off" in asked[0] and "on the table" in asked[1] and "battery on" in asked[1] and "battery off" in asked[2]
        assert a.uploads == b.uploads == 1
        went = sum(w.turned) / 2 * WHEEL
    r, got = drives.load(d.root), drives.reading(d.root)
    assert r["state"] == "done" and not r["real"] and set(r["programs"]) == {"A1", "A2"} and not got.wrong, (r["said"], got.wrong)
    k = got.known("went(base)")
    assert went > 100 and abs(k.line.y[-1] - went) < k.over[-1], (went, k.line.y[-1])
    assert abs(got.ended - got.began - .4) < .03 and abs(got.known("I(RS1)").line.average(.2, .45) - .6) < .03
    assert [text for _, text in got.told["A1"]] == ["ready", "on", "off"] and abs(got.told["A1"][1][0] - got.began) < .05
    drives.by_hand(d.root, 1, went=went, aside=0, touched=False, battery=6.3)
    v = drives.verdict(d.root)
    assert v["came"] == "passed", drives.in_words(v)
    assert "stand-in" in drives.in_words(v)[1] and drives.standing(d)["state"] == "none"


def test_both_programs_of_a_drive_are_written_into_the_units_history():
    d, _ = predicted()
    with boards(d) as (a, b, _):
        d.reload()
        to, about = released(d)
        release.decide(to, "approved", "Ben")
        units.build(d.root, "SN1", "A", "Ada")
        by = {p.port: p for p in plugged.found()}
        for ref, s in (("A1", a), ("A2", b)):
            units.pair(d.root, "SN1", ref, by[s.address], "Ada")
        j, _ = drive(d, a, b)
        assert not j.get("wrong"), j
    put = [(e["ref"], e["sha256"], e["real"]) for e in units.of(d.root, "SN1")["events"] if e["what"] == "programmed"]
    assert put == [(ref, about["firmware"][ref]["sha256"], False) for ref in ("A1", "A2")], put
    assert {ref: sha for ref, sha, _ in put} == drives.load(d.root)["programs"]


def test_a_robot_that_does_not_stop_is_told_to_and_fails():
    d, _ = predicted()
    with boards(d, stuck=True) as (a, b, w):
        j, _ = drive(d, a, b)
    v = drives.verdict(d.root)
    assert v["came"] == "failed" and "still on" in v["notes"][0] and states(v)["short"] == "failed", drives.in_words(v)


def test_a_drive_that_goes_wrong_says_why_and_is_kept():
    d, _ = predicted()
    with boards(d, go=False) as (a, b, w):
        j, _ = drive(d, a, b)
        assert j["wrong"] and "never saw A1.D9 go high" in j["said"], j
    assert drives.load(d.root)["state"] == "broken off" and drives.verdict(d.root)["came"] == "unusable"
    d, _ = predicted()
    with boards(d, speed=(2.0, 0)) as (a, b, w):
        drive(d, a, b)
        assert "hardly turned" in drives.verdict(d.root)["wrong"]
        w.on = False
        j, _ = drive(d, a, b, during=lambda: w.on and a.unplug())
        assert j["wrong"] and drives.load(d.root)["n"] == 2 and drives.verdict(d.root)["came"] in ("unusable", "failed"), j


def test_nothing_starts_unless_the_person_says_so():
    d, _ = predicted()
    with boards(d) as (a, b, w):
        j, asked = drive(d, a, b, say="no")
        assert j["wrong"] and len(asked) == 1 and a.uploads == b.uploads == 0 and not w.on and not drives.numbers(d.root)
        j, _ = drive(d, a, a)
        assert "two boards" in j["said"] and not w.on


# ---- the assistant

def test_the_assistant_asks_before_a_drive_and_can_not_make_up_a_result():
    from test_bench import assistant

    from atlas.agent import server
    d, r = predicted()
    with boards(d) as (a, b, w), assistant(d.root, "no", "They said no.") as (_, asked):
        assert "hasn't driven" in server.atlas_drive()
        assert server.atlas_drive("start", port=b.address) == "They said no." and asked[0]["port"] == b.address and asked[0]["gauge_port"] == a.address
        assert "stands at its start" in bench.question(asked[0]) and not w.on
        n = driven(d, r, real=False)
        assert "too close to tell" in server.atlas_drive(drive=n)
        assert "stand-in" in server.atlas_drive("hand", drive=n, went_mm=by_tape(d)["went"], aside_mm=by_tape(d)["aside"], touched=False)
        assert drives.verdict(d.root, n)["came"] == "passed" and goals.standing(d)


# ---- under other circumstances

UNDER = {"Weak": {"battery": {"BT1": 30}}, "Loaded": {"load": {"gauge": 400}}, "Deaf": {"loose": ["US1.TRIG"]}}


@functools.lru_cache(4)
def harder(name: str) -> bytes:
    """What a simulation of the same movement gives under other circumstances."""
    data, _ = pickle.loads(simulated())
    d = Design.from_data(data)
    return pickle.dumps(motion.simulate(d.data, d.params, **ASK, under=UNDER[name]))


def with_harder(name: str, wanted: dict) -> tuple[Design, dict]:
    d, _ = predicted()
    r, ask = pickle.loads(harder(name)), {**ASK, "under": UNDER[name]}
    moves.keep(d.root, moves.make(d.data, name, [], ask))
    motion.save(d.root, d.data, r, ask)
    d.apply([{"do": "add_goal", "id": f"{name}_{k}", "expect": g} for k, g in wanted.items()])
    return d, r


def test_a_movement_under_other_circumstances_leaves_the_design_as_it_is():
    d, r = with_harder("Weak", {"far": "end('went(base)') > 80"})
    before = json.dumps(d.data, sort_keys=True)
    easy, hard = runs.reader(d.root, 1), runs.reader(d.root, 2)
    assert hard.line("went(base)").y[-1] < .8 * easy.line("went(base)").y[-1] and hard.line("I(RS1)").highest()[0] < easy.line("I(RS1)").highest()[0]
    assert any("BT1 at 30 %" in x for x in r["notes"]) and json.dumps(d.data, sort_keys=True) == before
    assert runs.facts(d.root, 2)["name"] == "Weak" and goals.of(d.data)["Weak_far"]["movement"] == "Weak", "it isn't taken for the other movement"
    assert "BT1.charge" in {u.key for u in trials.unknowns(d, ASK)} and "BT1.charge" not in {u.key for u in trials.unknowns(d, {**ASK, "under": UNDER["Weak"]})}


def test_circumstances_that_make_no_sense_are_refused():
    d, _ = predicted()
    for given, why in (({"wind": 3}, "under takes"), ({"floor": "lava"}, "lava"), ({"battery": {"R1": 30}}, "isn't a battery"), ({"battery": 30}, "a value for each"), ({"battery": {"BT1": 130}}, "battery BT1"),
                       ({"load": {"hat": 300}}, "hat"), ({"load": {"base": 0}}, "load base"), ({"loose": "US1.NO"}, "no pin"), ({"loose": ["BT1"]}, "no pin")):
        refused(why, under.checked, d.data, given)
    assert under.checked(d.data, {"floor": " Carpet ", "load": {}, "loose": "US1.TRIG"}) == {"floor": "carpet", "loose": ["US1.TRIG"]}


def test_a_load_moves_the_middle_of_its_weight_up():
    d, _ = predicted()
    m, take = Model.of(d), lambda other: next(x for x in motion._members(Model.of(d), d.data, dict.fromkeys(m.components, 0), True, 20.0, other=other) if x.id == "gauge")
    a, b = take({}), take({"load": {"gauge": 400}})
    top = (a.points @ a.R.T + a.p)[:, 2].max()
    assert abs(b.mass - a.mass - .4) < 1e-9 and abs(b.middle[2] * b.mass - (a.middle[2] * a.mass + .4 * top)) < 1e-9
    box = lambda x: np.linalg.eigvalsh(x.turning() + x.mass * motion._shift(x.middle))
    assert (np.linalg.eigvalsh(b.turning()) > 0).all() and (box(b) > box(a) - 1e-12).all()


def test_only_what_a_person_can_safely_do_is_asked_for_a_real_drive():
    d, _ = predicted()
    s, ask = drives.of(d.data), lambda **k: drives.by_hand_before(d.data, drives.of(d.data), k)
    for pin, why in (("M1.+", "sensor's wire"), ("A1.D9", "sensor's wire"), ("RS1.2", "sensor's wire"), ("US1.GND", "not its ground"), ("EN1.A", "counts the turns"), ("US1.ECHO", "Take off US1.TRIG instead")):
        refused(why, ask, loose=[pin])
    got = ask(loose=["US1.TRIG"], load={"base": 250}, floor="carpet", battery={"BT1": 30})
    assert "US1.TRIG" in got["off"][0] and "US1.TRIG" in got["after"][0] and "250 g" in got["after"][1] and [w for x in got["start"] for w in ("carpet", "250 g", "V at rest") if w in x] == ["carpet", "250 g", "V at rest"]
    assert 4.5 < got["volts"] < 5.6 and s == drives.of(d.data)


def test_harder_drives_are_needed_as_often_as_the_design_says():
    d, r = predicted()
    hard = pickle.loads(harder("Loaded"))
    moves.keep(d.root, moves.make(d.data, "Loaded", [], {**ASK, "under": UNDER["Loaded"]}))
    motion.save(d.root, d.data, hard, {**ASK, "under": UNDER["Loaded"]})
    d.apply({"do": "add_goal", "id": "loaded", "expect": "end('went(base)') > 80"})
    refused("several movements", drives.ready, d)
    refused("at least 5", d.apply, {"do": "require_drives", "movement": "Go", "times": 2})
    refused("no goal is about", d.apply, {"do": "require_drives", "movement": "Fly", "times": 2})
    d.apply({"do": "require_drives", "movement": "Loaded", "times": 2})
    for _ in range(drives.NEEDED):
        driven(d, r, hand=by_tape(d), name="Go")
    now = drives.standing(d)
    assert now["state"] == "few" and now["left"] == {"Go": 0, "Loaded": 2} and "with 400 g on gauge" in now["said"], now["said"]
    for _ in range(2):
        n = driven(d, hard, name="Loaded")
    now = drives.standing(d)
    assert now["state"] == "proven" and "2 of Loaded (with 400 g on gauge)" in now["said"], now["said"]
    assert "It drove with 400 g on gauge" in " ".join(drives.in_words(drives.verdict(d.root, n)))
    d.apply({"do": "set_drive", **{k: drives.of(d.data)[k] for k in ("robot", "gauge", "go", "base")}})
    assert drives.of(d.data)["needs"] == {"Loaded": 2}, "setting the drive up again keeps what is needed"
    moves.keep(d.root, moves.make(d.data, "Loaded", [], {**ASK, "under": {"load": {"gauge": 900}}}))
    assert drives.standing(d)["state"] == "few" and drives.standing(d)["left"]["Loaded"] == 2, "drives with another load say nothing about this one"
    d.apply({"do": "require_drives", "movement": "Loaded", "times": 0})
    assert drives.standing(d)["state"] == "proven" and "Not driven for real, as you said: Loaded" in drives.standing(d)["said"]
    refused("no real drive", d.apply, {"do": "require_drives", "movement": "Go", "times": 0})
    d.apply([{"do": "require_drives", "movement": "Loaded", "times": 2}, {"do": "remove_goal", "id": "loaded"}])
    assert drives.standing(d)["state"] == "few" and "no goals any more" in drives.standing(d)["said"], "taking the goals away doesn't prove it"


def test_a_drive_with_a_weak_battery_counts_only_if_it_was_weak():
    d, r = with_harder("Weak", {"far": "end('went(base)') > 80"})
    raw = [text for _, text in r["told"]["A2"]]
    go = next(i for i, x in enumerate(raw) if x.startswith("E ") and int(x.split()[3], 16) >> mcu.BITS["D4"] & 1)
    rest = [x for x in raw[:go] if x.startswith("E ")]
    n = driven(d, r, [raw[0], rest[-1], *raw[go:]], name="Weak")      # it trembles as it is put down, just where a slot begins, and a real drive leaves that out
    volts = drives.load(d.root, n)["volts"]
    v = drives.verdict(d.root, n)
    assert v["came"] == "unsure" and "multimeter" in " ".join(v["notes"]), drives.in_words(v)
    drives.by_hand(d.root, n, battery=volts * 1.02)
    assert drives.verdict(d.root, n)["came"] == "passed", drives.in_words(drives.verdict(d.root, n))
    drives.by_hand(d.root, n, battery=volts * 1.2, battery_error=2)
    assert drives.verdict(d.root, n)["came"] == "unsure", "a meter that can be off by 2 V shows nothing"
    drives.by_hand(d.root, n, battery=volts * 1.2, battery_error=.05)
    v = drives.verdict(d.root, n)
    assert v["came"] == "unusable" and "simulated with" in v["wrong"]
    drives._save(d.root, {**drives.load(d.root, n), "goals": [{"id": "Weak_far", "expect": "end('went(base)') > 2000", "predicted": ""}]})
    assert drives.verdict(d.root, n)["came"] == "failed", "a failed drive can't be talked away with another voltage"


def test_a_whole_drive_with_a_wire_off():
    d, _ = with_harder("Deaf", {"short": "end('went(base)') < 400"})
    with boards(d) as (a, b, w):
        j, asked = drive(d, a, b, movement="Deaf")
        assert not j.get("wrong"), j
    assert "pull the wire off US1.TRIG" in asked[0] and "US1" not in asked[1] and "put the wire back on US1.TRIG" in asked[2], asked
    r, v = drives.load(d.root), drives.verdict(d.root)
    assert r["under"] == {"loose": ["US1.TRIG"]} and v["came"] == "passed", drives.in_words(v)


def test_a_battery_that_is_not_weak_is_refused_before_the_start():
    d, _ = with_harder("Weak", {"far": "end('went(base)') > 80"})
    with boards(d, volts=6.6) as (a, b, w):
        j, asked = drive(d, a, b, movement="Weak")
        assert "Put in a battery BT1 that gives about" in asked[1] and j["wrong"] and "was simulated with" in j["said"] and not w.on and not drives.numbers(d.root), j
    with boards(d, volts=5.1) as (a, b, w):
        j, _ = drive(d, a, b, movement="Weak")
        assert not j.get("wrong") and w.on, j
    drives.by_hand(d.root, 1, battery=5.1)
    assert drives.verdict(d.root)["came"] == "passed", drives.in_words(drives.verdict(d.root))
