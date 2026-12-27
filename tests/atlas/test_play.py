"""Grip at rest, play between teeth and play in motors, against answers worked out by hand."""
import math

import numpy as np

from test_code_tests import add, tried, wrong
from test_coupled import POWER, SET, SWEEP, UNO, VOID, arm, design, trace, wheel
from test_meshed import two
from test_motion import G, around, box, make, near, put
from test_motion import arm as pendulum
from test_motion import swing_inertia
from test_solve import sym, wire

from atlas import script
from atlas.doc import CommandError
from atlas.elec.circuit import Circuit
from atlas.measured import _target
from atlas.mech.model import Model
from atlas.mech.motion import simulate, solid_of
from atlas.mech.surroundings import surroundings
from atlas.mech.wired import motor


def run(d, seconds, *show, **k):
    r = simulate(d.data, d.params, seconds, list(show), **k)
    return r, {n: trace(r, n) for n in show}


STEEL = {"do": "set_friction", "a": "steel", "b": "steel"}


def block(*more, lean=(0, 0), turned=0, size=(40, 40, 15)):
    return make(box("b", *size), put("b", rot=[*lean, turned]), around(medium="vacuum", floor_tilt=list(lean), floor_material="steel"), *more)


def test_it_slips_where_its_grip_at_rest_ends_and_then_slides_with_less():
    slides, rest = .3, .45
    edge = math.degrees(math.atan(rest))
    for lean, turned in (((0, 1), 0), ((0, -1), 30), ((1, 0), 0), ((-1, 0), 45)):
        for over in (-.5, .5):
            tilt = [x * (edge + over) for x in lean]
            _, t = run(block({**STEEL, "value": slides, "rest": rest}, lean=tilt, turned=turned), 1, "speed(b)")
            x, v = t["speed(b)"]
            if over < 0:
                assert v[x > .1].max() < 1e-3, (lean, v[x > .1].max())
            else:
                a = math.radians(edge + over)
                near((v[-1] - np.interp(.6, x, v)) / .4, G * (math.sin(a) - slides * math.cos(a)), .02)


def test_a_push_between_the_two_only_keeps_going_what_already_moves():
    d = block({**STEEL, "value": .3, "rest": .45})
    kg = .04 * .04 * .015 * 7850
    push = [{"on": "b", "force": [.38 * kg * G, 0, 0]}]
    _, t = run(d, .5, "speed(b)", push=push)
    assert t["speed(b)"][1].max() < 1e-3
    _, t = run(d, .5, "speed(b)", push=push, throw={"b": {"speed": [.3, 0, 0]}})
    near(t["speed(b)"][1][-1], .3 + .5 * .08 * G, .02)


def test_what_is_typical_and_what_is_set():
    d = block()
    s = surroundings(d.data)
    near(s.rest("steel", "steel"), .45 * 1.3, 1e-9)
    near(s.rest("steel", "plywood"), math.sqrt(.45 * .35 * 1.3 * 1.4), 1e-9)
    r, _ = run(d, .1)
    assert any("steel on steel 0.45, and 0.58 until it slips (typical, dry)" in n or "0.59 until it slips (typical, dry)" in n for n in r["notes"]), r["notes"]
    d._one({**STEEL, "value": .2}, 0)
    near(surroundings(d.data).rest("steel", "steel"), .26, 1e-9)
    d._one({**STEEL, "value": .2, "rest": .1}, 0)
    assert surroundings(d.data).rest("steel", "steel") == .2
    d._one({"do": "set_physics", "id": "b", "friction": .1, "rest_friction": .5}, 0)
    r, _ = run(d, .1)
    assert any("0.1, and 0.5 until it slips" in n for n in r["notes"]), r["notes"]
    d._one({**STEEL, "value": None}, 0)
    near(surroundings(d.data).grip("steel", "steel"), .45, 1e-9)


def test_a_joint_that_sticks():
    """Held at 30 degrees by its friction at rest; the friction while it moves could not hold it there."""
    m, h, inertia = swing_inertia()
    need = m * G * h * .5
    for rest, stays in ((1.1, True), (.9, False)):
        d = make(*pendulum(value=30, friction=.4 * need, rest_friction=rest * need), around(medium="vacuum", floor=False))
        _, t = run(d, .1, "swing")
        x, y = t["swing"]
        if stays:
            assert abs(y[-1] - 30) < .01, y[-1]
        else:
            at, w, dt = math.radians(30), 0.0, 1e-5
            for _ in range(round(.1 / dt)):
                w += (2 * need * math.sin(at) - need * (.4 + (rest - .4) * math.exp(-(w / .1) ** 2))) / inertia * dt
                at -= w * dt
            near(30 - y[-1], 30 - math.degrees(at), .02)


def free(d, id="jb"):
    return Model.of(d).meshes[id].loose


def test_teeth_leave_as_much_play_as_they_are_cut_and_set_apart_for():
    near(free(two()), .1, 1e-6)
    assert free(two(backlash=0)) < 1e-9
    near(free(two(backlash=0, apart=45.2)), 2 * .2 * math.tan(math.radians(20)), 1e-6)
    near(free(two(backlash=0, apart=29.8, internal=True, teeth=(20, 60))), 2 * .2 * math.tan(math.radians(20)), 1e-6)
    assert free(two(backlash=0, apart=44.9)) == 0


def test_the_driven_gear_moves_by_itself_as_far_as_its_play():
    for k in ({"backlash": .3}, {"backlash": .3, "helix": 20}, {"backlash": .3, "internal": True, "teeth": (20, 60)}):
        d = two(**k)
        radius = 1.5 * k.get("teeth", (20, 40))[1] / 2 / math.cos(math.radians(k.get("helix", 0)))
        half = math.degrees(.15 / radius)
        for way in (1, -1):
            r, t = run(d, .3, "jb", drive={"ja": [[0, 0], [1, 0]], "jb": {"torque": str(way * .01)}})
            near(t["jb"][1][-1], way * half, .02)
        assert any(f"so jb can move {2 * half:.2g}° by itself" in n for n in r["notes"]), r["notes"]


def test_without_play_they_go_together():
    _, t = run(two(backlash=0), .2, "ja", "jb", drive={"ja": {"torque": "0.002"}})
    assert np.abs(t["jb"][1] + t["ja"][1] / 2).max() < .002


def test_a_gear_that_is_turning_takes_the_other_with_it_once_the_play_is_gone():
    d = two(backlash=1.0)
    kg = {c: solid_of(Model.of(d).components[c]).inertia[2, 2] * 7850 for c in ("small", "big")}
    r, t = run(d, .2, "spin(small)", "spin(big)", throw={"small": {"spin": [0, 0, 2]}}, drive={"ja": "loose", "jb": "loose"})
    x, a = t["spin(small)"]
    b = t["spin(big)"][1]
    meet = .0005 / (.015 * 2)
    assert abs(x[np.argmax(np.abs(b) > .05)] - meet) < .0015, (x[np.argmax(np.abs(b) > .05)], meet)
    near(a[x < meet - .002].min(), 2, 1e-3)
    after = 2 * kg["small"] / (kg["small"] + kg["big"] / 4)
    near(np.interp(meet + .003, x, a), after, .01)
    near(abs(np.interp(meet + .003, x, b)), after / 2, .01)


def test_turning_back_loses_the_play():
    d = two(backlash=.4)
    d._one({"do": "set_joint", "id": "jb", "changes": {"friction": .01}}, 0)
    _, t = run(d, 2, "ja", "jb", drive={"ja": [[0, 0], [1, 30], [2, 0]]})
    x, b = t["jb"]
    half = math.degrees(.2 / 30)
    near(abs(np.interp(1, x, b)), 15 - half, .003)
    near(abs(b[-1]), half, .03)


LOOSE = [sym("SUPPLY", "PS1", volts=12.0), sym("MOTOR", "M1"), sym("R", "R1", ohms=1e6), wire("PS1.+", "R1.1"), wire("R1.2", "M1.+"), wire("PS1.-", "M1.-")]


def test_a_wheel_picks_up_the_motor_after_its_play():
    """Both turn at first. The motor's gears stop it, and the wheel goes on alone until it has come through its half of the play."""
    d = design(*wheel(), VOID, *LOOSE, spin={"M1": {**SET, "play": 6}})
    m = motor(Circuit(d.data), "M1", SET)
    disc = solid_of(Model.of(d).components["disc"]).inertia[2, 2] * 7850
    _, t = run(d, .06, "spin(disc)", "spin", throw={"disc": {"spin": [0, 0, 3]}})
    x, w = t["spin(disc)"]
    alone = 3 ** 2 / 2 * m["rotor"] / m["rubs"]      # how far the motor gets
    meet = (alone + math.radians(3)) / 3
    assert meet > 3 * m["rotor"] / m["rubs"]
    near(w[x < meet - .001].min(), 3, 1e-3)
    assert w[x > meet + .001].max() < 3 * disc / (disc + m["rotor"]) + .01
    assert abs(t["spin"][1][-1] - math.degrees(alone) - 3) < .06, (t["spin"][1][-1], math.degrees(alone) + 3)


def test_a_motor_starts_alone_and_then_takes_the_wheel_along():
    """Stepped through here in steps a hundred times as short."""
    d = design(*wheel(), VOID, *POWER, spin={"M1": {**SET, "play": 10}})
    m = motor(Circuit(d.data), "M1", SET)
    disc = solid_of(Model.of(d).components["disc"]).inertia[2, 2] * 7850
    _, t = run(d, .3, "spin", "I(M1)")
    dt, r, w, at, on, want = 5e-6, 0.0, 0.0, 0.0, 0.0, []
    half = math.radians(5)
    x, amps = t["I(M1)"]
    flows = np.interp(np.arange(0, .3, dt), x, amps)
    for k, i in enumerate(flows):
        push = m["push"] * i * (1 - m["lost"]) - m["rubs"]
        if at - on >= half and r >= w:
            r = w = (r * m["rotor"] + w * disc + push * dt) / (m["rotor"] + disc)
        else:
            r = max(r + push * dt / m["rotor"], 0)
        at, on = at + r * dt, on + w * dt
        want.append(math.degrees(on))
    got = np.interp(np.arange(0, .3, dt), *t["spin"])
    assert np.abs(got - want).max() < .01 * want[-1], (np.abs(got - want).max(), want[-1])


def test_next_to_no_play_is_the_same_as_none():
    a, b = (run(design(*arm(), around(medium="vacuum", floor=False), *POWER, lift={"M1": {**SET, **k}}), .3, "lift")[1]["lift"][1] for k in ({}, {"play": 1e-4}))
    assert np.abs(np.array(a) - b).max() < .02 and abs(a[-1]) > 20, (np.abs(np.array(a) - b).max(), a[-1])


SERVO = [*UNO, sym("SERVO", "M1"), sym("SUPPLY", "PS1", volts=5.0), wire("PS1.+", "M1.VCC"), wire("PS1.-", "M1.GND"), wire("M1.GND", "A1.GND"), wire("A1.D9", "M1.SIG")]


def test_an_arm_hangs_in_the_play_of_its_servo():
    """At rest its weight pulls it to one side of the play, and a push that beats the weight to the other."""
    ends = {}
    for play in (0, 4):
        d = design(*arm(), around(medium="vacuum", floor=False), *SERVO, code={"A1": SWEEP}, lift={"M1": {"at_1ms": 0, "at_2ms": 90, "play": play}})
        kg = solid_of(Model.of(d).components["bar"]).volume * 1240
        _, t = run(d, 1.6, "lift", push=[{"on": "bar", "force": [0, 0, 2 * kg * G], "from": .8, "to": 1.2}])
        x, y = t["lift"]
        ends[play] = [np.interp(at, x, y) for at in (.79, 1.19, 1.59)]
    down, up, again = (b - a for a, b in zip(ends[0], ends[4]))
    assert abs(abs(down) - 2) < .02 and abs(up + down) < .03 and abs(again - down) < .03, ends


def test_a_motor_drains_its_battery_and_a_program_test_can_ask_what_is_left():
    battery = [sym("BATTERY_LIPO_3S", "BT1", capacity_mah=1), sym("MOTOR", "M1"), wire("BT1.+", "M1.+"), wire("BT1.-", "M1.-")]
    d = design(*wheel(), VOID, *battery, spin={"M1": SET})
    r, t = run(d, 1, "charge(BT1)", "I(M1)")
    x, left = t["charge(BT1)"]
    ti, i = t["I(M1)"]
    near(100 - left[-1], np.trapezoid(i, ti) / 3.6 * 100, .01)
    assert any("BT1 gave" in n for n in r["notes"]), r["notes"]
    d = design(*wheel(), *UNO, *battery, code={"A1": "void setup() {} void loop() {}"}, spin={"M1": SET})
    got = tried(d, "wait 500 ms\ncheck charge(BT1) > 90 %\ncheck charge(BT1) < 99.9 %", "wait 500 ms\ncheck charge(BT1) > 99.9 %")
    assert not wrong(got[0]) and len(wrong(got[1])) == 1, [g["rows"] for g in got]
    try:
        add(d, "t", "wait 1 ms\ncheck charge(M1) > 5 %")
    except CommandError as e:
        assert "charge(BT1)" in str(e)
    else:
        raise AssertionError("a motor has no charge")


def test_the_script_keeps_both_frictions():
    d = block({**STEEL, "value": .2, "rest": .3})
    text = script.written(d.data)
    assert script.checked(d.data, script.read(text).data)["surroundings"]["friction"] == {"steel|steel": [.2, .3]}
    other = script.read(text.replace("0.3", "0.4")).data
    assert script.checked(d.data, other)["surroundings"]["friction"] == {"steel|steel": [.2, .4]}


def test_friction_at_rest_can_be_looked_for():
    d = block({**STEEL, "value": .2, "rest": .3})
    now, make_it = _target(d, "rest_friction(steel, steel)")
    assert now == .3 and make_it(.35) == {"do": "set_friction", "a": "steel", "b": "steel", "value": .2, "rest": .35}
    now, make_it = _target(d, "friction(steel, steel)")
    assert now == .2
    near(make_it(.4)["rest"], .6, 1e-9)


def test_what_is_refused():
    for cmd, words in (({**STEEL, "value": .2, "rest": 9}, "rest"), ({"do": "set_physics", "id": "b", "rest_friction": -1}, "rest_friction")):
        try:
            block()._one(cmd, 0)
        except CommandError as e:
            assert words in str(e), e
        else:
            raise AssertionError(cmd)
    try:
        design(*wheel(), VOID, *POWER, spin={"M1": {**SET, "play": -1}})
    except CommandError as e:
        assert "play" in str(e)
    else:
        raise AssertionError("less than no play")
