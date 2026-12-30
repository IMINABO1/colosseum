"""Electrical limits, odd circuits and nonsense values. The expected numbers are hand calculations."""
import sys

from test_elec_rules import expect, rules
from test_solve import build, close, run, supply, sym, wire

from atlas.doc import COMMANDS, CommandError
from atlas.rules import _covers, _where_key, check


def label(net, to, **k):
    return {"do": "add_label", "net": net, "at": [0, 5], "to": to, **k}


def state(d, ref):
    return check(d, ["elec"]).device_state[ref]["state"]


def refuse(d, *cmds):
    for c in cmds:
        try:
            d._one(dict(c), 0)
        except CommandError as e:
            assert str(e).strip(), c
        else:
            raise AssertionError(f"accepted {c}")


def test_wire_length_keeps_the_short_circuit_rule_working():
    d = build(supply(12), sym("LAMP", "LD1", ohms=24), wire("PS1.+", "LD1.1"), wire("LD1.2", "PS1.-"), {"do": "set_wire", "wire": "W1", "awg": 20, "length_mm": 500})
    expect(d)
    d._one(wire("LD1.1", "LD1.2"), 0)
    assert "W1" in rules(d)["E01"].where["wires"]


def test_emitter_resistor():
    d = build(supply(12), sym("SUPPLY", "PS2", volts=3), sym("NPN", "Q1"), sym("R", "RE", ohms=100, watts=1), wire("PS1.+", "Q1.C"), wire("PS2.+", "Q1.B"),
              wire("Q1.E", "RE.1"), wire("RE.2", "PS1.-"), wire("PS2.-", "PS1.-"))
    ckt, r = run(d)
    assert r.converged
    close(r.volts["Q1.E"], 2.33, .05)
    close(r.pin_amps["Q1.C"] + r.pin_amps["Q1.B"], -r.pin_amps["Q1.E"], 1e-6)


def test_saturated_transistor():
    d = build(supply(5), sym("NPN", "Q1"), sym("R", "RB", ohms=1000), sym("R", "RC", ohms=500), wire("PS1.+", "RB.1"), wire("RB.2", "Q1.B"),
              wire("PS1.+", "RC.1"), wire("RC.2", "Q1.C"), wire("Q1.E", "PS1.-"))
    _, r = run(d)
    assert r.converged and .02 < r.volts["Q1.C"] < .25, r.volts["Q1.C"]
    close(r.pin_amps["Q1.C"], (5 - r.volts["Q1.C"]) / 500, 1e-5)


def test_current_lands_on_the_pin_it_flows_through():
    d = build(sym("ARDUINO_UNO", "A1", usb=True, pins={"D9": "low"}), wire("A1.D9", "A1.5V"))
    _, r = run(d)
    assert .17 < r.pin_amps["A1.D9"] < .2, r.pin_amps["A1.D9"]
    assert "A1.D9" in expect(d, "E06", "E09")["E06"].message
    d = build(supply(5), sym("NMOS", "Q1"), wire("PS1.+", "Q1.D"), wire("Q1.G", "Q1.D"), wire("Q1.S", "PS1.-"))
    _, r = run(d)
    assert r.pin_amps["Q1.G"] == 0 and r.pin_amps["Q1.D"] > 50 and "E06" in rules(d)


def test_opamp_with_positive_feedback_goes_to_a_rail():
    for minus, want in ((2, 4.98), (3, .02)):
        d = build(supply(5), sym("OPAMP", "U1"), sym("SUPPLY", "PS2", volts=minus), sym("R", "RF", ohms=100000), sym("R", "RG", ohms=10000), sym("R", "RI", ohms=10000),
                  wire("PS1.+", "U1.V+"), wire("U1.V-", "PS1.-"), wire("PS2.+", "U1.-"), wire("PS2.-", "PS1.-"), wire("U1.OUT", "RF.1"), wire("RF.2", "U1.+"),
                  wire("U1.+", "RG.1"), wire("RG.2", "PS1.-"), wire("U1.+", "RI.1"), wire("RI.2", "PS1.+"))
        _, r = run(d)
        close(r.volts["U1.OUT"], want, .02)
        assert not r.cycling and not r.unsettled
        expect(d)


def test_opamp_feeds_its_load_from_its_supply():
    d = build(supply(5), sym("OPAMP", "U1"), sym("SUPPLY", "PS2", volts=2), sym("R", "RL", ohms=1000), wire("PS1.+", "U1.V+"), wire("U1.V-", "PS1.-"), wire("PS2.+", "U1.+"),
              wire("PS2.-", "PS1.-"), wire("U1.OUT", "U1.-"), wire("U1.OUT", "RL.1"), wire("RL.2", "PS1.-"))
    _, r = run(d)
    close(r.pin_amps["U1.V+"], .0022, 5e-5)
    close(r.pin_amps["U1.V-"], -.0002, 5e-5)


def test_unsolved_circuit_says_so():
    from atlas.rules import Context
    d = build(supply(12), sym("R", "R1", ohms=1000, watts=1), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-"))
    ctx = Context(d)
    ctx.dc.converged = False
    assert "E14" in {f.rule for f in check(d, ["elec"], ctx).errors}


def test_transistor_limits():
    lamp = [wire("PS1.+", "LD1.1"), wire("PS1.-", "Q1.E")]
    d = build(supply(12), sym("LAMP", "LD1", ohms=10), sym("NPN", "Q1"), sym("R", "R1", ohms=560, watts=1), *lamp, wire("LD1.2", "Q1.C"), wire("PS1.+", "R1.1"), wire("R1.2", "Q1.B"))
    assert "0.2" in rules(d)["E06"].message or "200 mA" in rules(d)["E06"].message
    d = build(supply(100), sym("R", "R2", ohms=1e5, watts=1), sym("NPN", "Q1"), sym("R", "R1"), wire("PS1.+", "R2.1"), wire("R2.2", "Q1.C"), wire("Q1.E", "PS1.-"),
              wire("Q1.B", "R1.1"), wire("R1.2", "PS1.-"))
    assert "40 V" in expect(d, "E04")["E04"].message
    d = build(supply(24), sym("LAMP", "LD1", ohms=48), sym("NMOS", "Q1"), wire("PS1.+", "LD1.1"), wire("LD1.2", "Q1.D"), wire("Q1.S", "PS1.-"), wire("PS1.+", "Q1.G"))
    assert "12 V" in expect(d, "E04")["E04"].message
    d = build(supply(25), sym("SUPPLY", "PS2", volts=5.7), sym("NPN", "Q1"), sym("R", "RE", ohms=33, watts=2), wire("PS1.+", "Q1.C"), wire("PS2.+", "Q1.B"),
              wire("Q1.E", "RE.1"), wire("RE.2", "PS1.-"), wire("PS2.-", "PS1.-"))
    assert "E07" in rules(d)


def test_connector_contact_rating():
    def through(ohms):
        return build(sym("SUPPLY", "PS1", volts=12, amps_max=20), sym("HEADER_2", "J1"), sym("LAMP", "LD1", ohms=ohms, watts=200), wire("PS1.+", "J1.1"),
                     wire("J1.1", "LD1.1"), wire("LD1.2", "J1.2"), wire("J1.2", "PS1.-"))
    expect(through(6))
    expect(through(1), "E15")


def test_limits_hold_in_both_directions():
    d = build(supply(100), sym("C", "C1"), wire("PS1.-", "C1.1"), wire("C1.2", "PS1.+"))
    expect(d, "E04")
    d = build(supply(12), sym("ARDUINO_UNO", "A1", usb=True), wire("PS1.+", "A1.GND"), wire("PS1.-", "A1.A0"))
    expect(d, "E11")


def test_reversed_motor_turns_backwards():
    amps = []
    for a, b in ("+-", "-+"):
        d = build(supply(12), sym("MOTOR", "M1"), wire("PS1.+", f"M1.{a}"), wire(f"M1.{b}", "PS1.-"))
        expect(d)
        assert state(d, "M1") == "working"
        amps.append(run(d)[1].wire_amps["W1"])
    close(amps[0], .35, .01)
    close(amps[1], .35, .01)
    expect(build(supply(24), sym("MOTOR", "M1"), wire("PS1.-", "M1.+"), wire("M1.-", "PS1.+")), "E04")


def test_batteries_shorted_in_a_ring():
    d = build(sym("BATTERY", "BT1"), sym("BATTERY", "BT2"), wire("BT1.+", "BT2.-"), wire("BT2.+", "BT1.-"))
    f = [x for x in check(d, ["elec"]).errors if x.rule == "E01"]
    assert len(f) == 1 and set(f[0].where["wires"]) == {"W1", "W2"} and state(d, "BT1") == state(d, "BT2") == "short"
    d = build(sym("BATTERY", "BT1"), sym("BATTERY", "BT2"), sym("R", "R1", ohms=1000, watts=1), wire("BT1.+", "BT2.-"), wire("BT2.+", "R1.1"), wire("R1.2", "BT1.-"))
    expect(d)
    d = build(sym("BATTERY", "BT1"), sym("BATTERY", "BT2"), sym("R", "R1", ohms=1000, watts=1), wire("BT1.+", "BT2.+"), wire("BT1.-", "BT2.-"), wire("BT2.+", "R1.1"), wire("R1.2", "BT1.-"))
    expect(d)


def test_any_gauge_has_a_limit():
    for awg, bad in ((40, True), (32, True), (27, True), (13, False), (7, False)):
        d = build(sym("SUPPLY", "PS1", volts=12, amps_max=20), sym("LAMP", "LD1", ohms=2, watts=200), wire("PS1.+", "LD1.1"), wire("LD1.2", "PS1.-"),
                  {"do": "set_wire", "wire": "W1", "awg": awg})
        expect(d, *(["E12"] if bad else []))
    from atlas.elec.solve import awg_ohm_per_m
    close(awg_ohm_per_m(22), .053, .0005)
    close(awg_ohm_per_m(32), .538, .005)


def test_joined_grounds_and_rails_are_fine():
    star = [supply(5), sym("R", "R1"), label("GND", "PS1.-", id="G"), label("AGND", "R1.2", id="AG"), wire("PS1.+", "R1.1"), wire("G", "AG")]
    assert not check(build(*star), ["elec"]).findings
    rail = [supply(5), sym("R", "R1"), label("+5V", "PS1.+", id="A"), label("VCC", "R1.1", id="B"), wire("A", "B"), wire("R1.2", "PS1.-")]
    expect(build(*rail))
    d = build(supply(5), sym("R", "R1"), label("+5V", "PS1.+", id="A"), label("+12V", "R1.1", id="B"), wire("A", "B"), wire("R1.2", "PS1.-"))
    expect(d, "E01")


def test_ground_through_a_converter_counts():
    d = build(supply(12), sym("BUCK", "U1", volts=9), sym("ARDUINO_UNO", "A1"), sym("INA169_BREAKOUT", "U2"), sym("LAMP", "LD1", ohms=24), wire("PS1.+", "U1.IN+"),
              wire("PS1.-", "U1.IN-"), wire("U1.OUT+", "A1.VIN"), wire("U1.OUT-", "A1.GND"), wire("PS1.+", "U2.VCC"), wire("U2.GND", "PS1.-"), wire("PS1.+", "U2.VIN+"),
              wire("U2.VIN-", "LD1.1"), wire("LD1.2", "PS1.-"), wire("U2.VOUT", "A1.A0"))
    assert "E10" not in rules(d)


def test_deleting_a_branch_keeps_the_wire():
    d = build(supply(12), sym("LAMP", "LD1", ohms=6), sym("R", "R1", ohms=1e5), wire("PS1.+", "LD1.1"), wire("LD1.2", "PS1.-"),
              {"do": "set_wire", "wire": "W1", "awg": 28, "length_mm": 2000}, wire("R1.2", "PS1.-"))
    before = run(d)[1].volts["LD1.1"]
    d._one({"do": "branch", "wire": "W1", "at": [4, 0], "to": "R1.1"}, 0)
    close(run(d)[1].volts["LD1.1"], before, .02)
    arm = next(k for k, w in d.data["circuit"]["wires"].items() if "R1.1" in (w["from"], w["to"]))
    d._one({"do": "disconnect", "wire": arm}, 0)
    close(run(d)[1].volts["LD1.1"], before, 1e-6)
    w = next(w for w in d.data["circuit"]["wires"].values() if "LD1.1" in (w["from"], w["to"]))
    assert w["awg"] == 28 and w["length_mm"] == 2000, w


def test_merging_wires_keeps_whichever_has_the_length():
    d = build(supply(12), sym("LAMP", "LD1", ohms=6), sym("R", "R1", ohms=1e5), wire("PS1.+", "LD1.1"), wire("LD1.2", "PS1.-"), wire("R1.2", "PS1.-"),
              {"do": "branch", "wire": "W1", "at": [4, 0], "to": "R1.1"})
    wires = d.data["circuit"]["wires"]
    find = lambda ep: next(k for k, w in wires.items() if ep in (w["from"], w["to"]))
    d._one({"do": "set_wire", "wire": find("LD1.1"), "awg": 28, "length_mm": 5000}, 0)
    before = run(d)[1].volts["LD1.1"]
    assert before < 11
    d._one({"do": "disconnect", "wire": find("R1.1")}, 0)
    close(run(d)[1].volts["LD1.1"], before, .01)
    d._one({"do": "branch", "wire": find("LD1.1"), "at": [4, 0], "to": "R1.1"}, 0)
    d._one({"do": "set_wire", "wire": find("LD1.1"), "awg": 18}, 0)
    before = run(d)[1].volts["LD1.1"]
    d._one({"do": "disconnect", "wire": find("R1.1")}, 0)
    close(run(d)[1].volts["LD1.1"], before, .01)


def test_rules_follow_a_renamed_part():
    d = build(supply(12), sym("LAMP", "LD1", ohms=24), wire("PS1.+", "LD1.1"), wire("LD1.2", "PS1.-"),
              {"do": "add_assert", "id": "a", "expect": "V('LD1.1') > 11 and V(\"N-LD1.1\") > 11 and I('LD1') < 1"},
              {"do": "waive", "finding": "E09:LD1+LD1.1", "reason": "x"}, {"do": "rename_symbol", "ref": "LD1", "to": "LAMP"})
    expect(d)
    assert list(d.data["rules"]["waive"]) == ["E09:LAMP+LAMP.1"]
    assert "LD1" not in d.data["rules"]["asserts"]["a"]["expect"]


def test_nonsense_is_refused():
    d = build(supply(12), sym("R", "R1", ohms=1000, watts=1), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-"), sym("ARDUINO_UNO", "A1"), sym("SWITCH", "SW1"), label("GND", "PS1.-", id="G"))
    prop = lambda ref, **p: {"do": "set_props", "ref": ref, "props": p}
    refuse(d, prop("R1", ohms=-1000), prop("R1", ohms="nan"), prop("PS1", amps_max=0), prop("PS1", r_internal=-1), prop("A1", pins={"D99": "high"}), prop("A1", pins={"D9": "hgih"}),
           prop("A1", pins="D9"), prop("A1", pins={"D9": "pwm:abc"}), prop("A1", pins={"D9": "pwm:3"}), prop("SW1", closed="maybe"),
           sym("PV", "PV1", imp=3), sym("MOTOR", "M1", volts=0), sym("LED", "D1", vf=0), sym("DEVICE", "X1", v_min=20))
    refuse(d, {"do": "add_symbol", "type": "R", "at": ["a", 0]}, {"do": "add_symbol", "type": "R", "at": [1e400, 0]}, {"do": "add_symbol", "type": "R", "at": 5},
           {"do": "add_symbol", "type": "R", "at": [0, 0], "rot": 45}, {"do": "set_wire", "wire": "W1", "awg": 50}, {"do": "set_wire", "wire": "W1", "length_mm": -5},
           {"do": "set_wire", "wire": "W1", "length_mm": "long"}, label("+12V", "PS1.+", id="G"), label("", "PS1.+"), {"do": "set_label", "id": "G", "net": " "})
    refuse(d, {"do": "set_rule", "rule": "E99", "severity": "off"}, {"do": "set_rule", "rule": "E01", "limits": {"shrt": 5}}, {"do": "set_rule", "rule": "E01", "limits": {"short_ohms": "lots"}},
           {"do": "add_assert", "id": "a", "expect": "V('PS1.+') >"}, {"do": "add_assert", "id": "a", "expect": "volts('PS1.+') > 3"}, {"do": "set_name", "name": {"a": 1}})
    two = [{"name": "A"}, {"name": "B"}]
    dev = lambda **k: {"do": "define_device", "type": "FOO", "title": "Foo", "pins": two, **k}
    refuse(d, dev(model=[["LAOD", "A", "B", .1, 3, 5, 6]]), dev(model=[["R", "A", "Z", 100]]), dev(model=[["R", "A", "B", "$ohms"]]), dev(model=[["R", "A", "B"]]), dev(pins=[]),
           dev(pins=[{"num": 1}]), dev(pins=[{"name": "A"}, {"name": "A"}]), dev(footprint="NOPE"), {**dev(), "type": "LAMP"})
    d._one(prop("SW1", closed="false"), 0)
    d._one(prop("A1", pins={"D9": "HIGH"}), 0)
    assert d.data["circuit"]["symbols"]["SW1"]["props"]["closed"] is False and d.data["circuit"]["symbols"]["A1"]["props"]["pins"] == {"D9": "high"}
    d._one(dev(model=[["LOAD", "A", "B", "$amps", "$v_min", "$v_max", "$v_abs_max"]], props={"amps": .1, "v_min": 3, "v_max": 5, "v_abs_max": 5.5}), 0)
    d._one(sym("FOO", "U1"), 0)


def chip(volts, pins=("VCC", "GND"), more=(), **spec):
    kinds = [{"name": pins[0], "type": spec.pop("kind", "power_in")}, {"name": pins[1], "type": "ground"}]
    return build(supply(volts), {"do": "define_device", "type": "CHIP", "title": "Chip", "pins": [*kinds, *more], **spec}, sym("CHIP", "U1"),
                 wire("PS1.+", f"U1.{pins[0]}"), wire("U1.GND", "PS1.-"))


def test_a_part_with_no_behaviour_is_pointed_out():
    got = rules(chip(24))
    assert got["E16"].severity == "warning" and got["E16"].where["symbols"] == ["U1"], got
    assert state(chip(24), "U1") == "unchecked"
    limits = {"amps": .1, "v_min": 4.5, "v_max": 5.5, "v_abs_max": 6}
    load = ["LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"]
    assert "E16" not in rules(chip(5, model=[load], props=limits))
    assert set(rules(chip(24, model=[load], props=limits))) == {"E04"}


def test_a_behaviour_without_a_voltage_limit_is_pointed_out():
    assert rules(chip(24, model=[["R", "VCC", "GND", 1000]]))["E16"].where["pins"] == ["U1.VCC"]
    assert rules(chip(24, model=[["LOAD", "VCC", "GND", .1, 3, 0, 0]]))["E16"].where["pins"] == ["U1.VCC"]
    assert "E16" not in rules(chip(5, model=[["R", "VCC", "GND", 1000], ["LIMIT", "VCC", "GND", 6]]))


def test_connectors_and_built_in_parts_are_not_pointed_out():
    from atlas.elec.library import DEVICES
    assert "E16" not in rules(chip(5, kind="passive", props={"amps_max": 3}))
    d = build(supply(5))
    d._one({"do": "define_device", "type": "CHIP", "title": "Chip", "pins": [{"name": "VCC", "type": "power_in"}]}, 0)
    d._one(sym("CHIP", "U1"), 0)
    assert "E16" not in rules(d), "a part that isn't wired up has nothing to check"
    for t, dev in DEVICES.items():
        d = build(supply(5), sym(t, "Z1"), *[wire("PS1.-" if p.type == "ground" else "PS1.+", f"Z1.{p.name}") for p in dev.pins])
        assert "E16" not in rules(d), (t, rules(d)["E16"].message)


def test_a_name_follows_the_values():
    from atlas.elec.library import device, props_of
    d = build(sym("LDO", "U1"), sym("D", "D1"), sym("ARDUINO_UNO", "A1"), sym("BUCK", "U2"), sym("PV", "PV1"), sym("DEVICE", "X1"), sym("SERVO", "M1"))
    c = d.data["circuit"]

    def name(ref, **props):
        d._one({"do": "set_props", "ref": ref, "props": props}, 0)
        return props_of(device(c, c["symbols"][ref]["type"]), c["symbols"][ref])["part"]

    assert name("U1") == "NCP1117-5.0"
    assert name("U1", volts=3.3) == "NCP1117-3.3"
    assert name("U1", volts=12) == "NCP1117-12"
    assert name("U1", volts=4) == "Linear regulator"
    assert name("U1", volts=5) == "NCP1117-5.0"
    assert name("U1", dropout=.3) == "Linear regulator"
    assert name("U1", part="AP2112K") == "AP2112K"
    assert name("U1", part="NCP1117-5.0", dropout=1.2) == "NCP1117-5.0"
    assert name("U1", volts=3.3) == "NCP1117-3.3"
    refuse(d, {"do": "set_props", "ref": "U1", "props": {"part": "NCP1117-5.0"}}, sym("LDO", "U9", part="NCP1117-3.3"))
    assert name("D1") == "1N4007" and name("D1", v_reverse_max=50) == "Diode"
    assert name("D1", part="1N4001") == "1N4001"
    assert name("A1", usb=True, pins={"D9": "high"}) == "Arduino Uno R3"
    assert name("U2", volts=9) == "LM2596 module"
    assert name("PV1", sun=.5) == "20 W panel" and name("PV1", isc=3, imp=2.9) == "51 W panel"
    assert name("X1", v_max=12) == "Device" and name("M1", amps=.4) == "SG90"


def test_every_builtin_device_is_a_valid_spec():
    from atlas.elec.library import DEVICES, ELEMENTS, read_props
    for dev in DEVICES.values():
        read_props(dev, {}, dev.props)
        for m in dev.model:
            pins, values = ELEMENTS[m[0]]
            assert len([x for x in m[1:] if not isinstance(x, dict)]) == pins + values, (dev.type, m)


def test_refused_batch_leaves_the_old_data_alone():
    import tempfile
    from pathlib import Path
    from atlas.doc import Design
    with tempfile.TemporaryDirectory() as t:
        d = Design(Path(t))
        d.apply([supply(12), sym("R", "R1"), wire("PS1.+", "R1.1")])
        shown = d.data
        try:
            d.apply([{"do": "delete_symbol", "ref": "R1"}, {"do": "disconnect", "wire": "W1"}])
        except CommandError:
            pass
        assert "R1" in shown["circuit"]["symbols"] and d.data is shown


def powered(volts):
    return build(supply(volts), sym("INA169", "U1"), {"do": "add_label", "net": "GND", "at": [0, 9], "id": "G"}, wire("PS1.-", "G"), wire("U1.GND", "G"), *(wire("PS1.+", f"U1.{p}") for p in ("V+", "VIN+", "VIN-")))


def test_an_accepted_overvoltage_does_not_cover_a_higher_one():
    found = lambda d: [f for f in check(d, ["elec"]).findings if f.rule == "E04"]
    accepted = {}
    for f in found(d := powered(80)):
        COMMANDS["waive"](d, f.key, "only for a moment")
    accepted.update(d.data["rules"]["waive"])
    for volts, holds in ((80, True), (78, True), (100, False)):
        d = powered(volts)
        d.data["rules"]["waive"] = dict(accepted)
        got = found(d)
        assert got and all(bool(f.waived) == holds and bool(f.accepted_before) != holds for f in got), (volts, got)
    d = powered(61)
    d.data["rules"]["waive"] = dict(accepted)
    assert not any(f.waived for f in found(d)), "another problem, against another limit"
    d = powered(80)
    d.data["rules"]["waive"] = {f"E04:{_where_key(f.where)}": "long ago" for f in found(d)}
    assert all(not f.waived and f.accepted_before == "long ago" for f in found(d))
    before = dict(d.data["rules"]["waive"])
    for f in found(d):
        COMMANDS["waive"](d, f.key, f.accepted_before)
    assert all(f.waived for f in found(d)) and before.items() <= d.data["rules"]["waive"].items(), "what was accepted before stays on record"
    d.data["rules"]["waive"] = dict(accepted)
    d.data["circuit"]["symbols"]["PS1"]["props"]["volts"] = 78
    for f in found(d):
        COMMANDS["waive"](d, f.key, "")
    assert not any(f.waived for f in found(d)), "it can be taken back when the value is a little better than what was accepted"


def test_what_an_accepted_value_covers():
    for was, now, holds in (("80/76", "80/76", True), ("80/76", "79/76", True), ("80/76", "80.05/76", True), ("80/76", "81/76", False), ("80/76", "80/60", False), ("0.1/0.2", "0.15/0.2", True), ("0.1/0.2", "0.05/0.2", False),
                            ("0.1/0.2", "0.3/0.2", False), ("30", "30.2", True), ("30", "20", False), ("30", "-30", False), ("", "", True), ("", "5/4", False), ("0123456789ab", "0123456789ac", False), ("inf/2", "inf/2", True)):
        assert _covers(was, now) == holds, (was, now)


def test_an_accepted_rule_of_your_own_holds_for_the_value_it_had():
    d = powered(50)
    d._one({"do": "add_assert", "id": "low", "expect": "V('PS1.+') < 40"}, 0)
    one = lambda: next(f for f in check(d, ["elec"]).findings if f.rule == "assert")
    d._one({"do": "waive", "finding": one().key, "reason": "x"}, 0)
    assert one().waived == "x"
    d.data["circuit"]["symbols"]["PS1"]["props"]["volts"] = 55
    assert not one().waived and one().accepted_before == "x"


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
