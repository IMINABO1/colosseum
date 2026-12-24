"""Each electrical rule: fires on the mistake, stays quiet on the corrected circuit."""
import sys

from test_solve import build, supply, sym, wire

from atlas.rules import check


def rules(d):
    return {f.rule: f for f in reversed(check(d, ["elec"]).findings)}


def expect(d, *ids):
    got = {k for k, f in rules(d).items() if f.severity == "error"}
    assert got == set(ids), f"got {sorted(got)}, want {sorted(ids)}: " + "; ".join(f.message for f in check(d, ['elec']).errors)
    return rules(d)


def test_short_shows_the_wires():
    d = build(supply(12), sym("R", "R1", ohms=10000), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-"))
    expect(d)
    d._one({"do": "connect", "a": "R1.1", "b": "R1.2"}, 0)
    f = expect(d, "E01")["E01"]
    assert set(f.where["wires"]) == {"W1", "W2", "W3"}


def test_short_through_labels():
    d = build(supply(5), {"do": "add_label", "net": "+5V", "at": [0, 5], "to": "PS1.+"}, {"do": "add_label", "net": "GND", "at": [0, -5], "to": "PS1.-"},
              sym("R", "R1"), wire("R1.1", "L_1"), wire("R1.2", "L_2"))
    expect(d)
    d._one({"do": "connect", "a": "L_1", "b": "R1.2"}, 0)
    expect(d, "E01")


def test_short_through_a_fuse_and_shunt():
    d = build(supply(12), sym("FUSE", "F1", amps=50), sym("R", "RS", ohms=.1), sym("LAMP", "L1", ohms=20), wire("PS1.+", "F1.1"), wire("F1.2", "RS.1"), wire("RS.2", "L1.1"), wire("L1.2", "PS1.-"))
    expect(d)
    d._one({"do": "connect", "a": "L1.1", "b": "L1.2"}, 0)
    f = next(x for x in check(d, ["elec"]).errors if x.rule == "E01")
    assert set(f.where["wires"]) == {"W1", "W2", "W3", "W4", "W5"} and {"F1", "RS"} <= set(f.where["symbols"]), f.where


def test_net_flags_point_away_from_their_pin():
    d = build(sym("R", "R1", ohms=1000), {"do": "add_label", "net": "VSW", "at": [-4, 0], "id": "L"}, {"do": "add_label", "net": "OUT", "at": [9, 0], "id": "M"})
    d._one({"do": "move_symbol", "ref": "R1", "at": [2, 0]}, 0)
    d._one({"do": "connect", "a": "L", "b": "R1.1"}, 0)
    d._one({"do": "connect", "a": "R1.2", "b": "M"}, 0)
    assert [d.data["circuit"]["labels"][k]["rot"] for k in "LM"] == [180, 0]


def test_undervoltage_and_overvoltage():
    for v, want in ((1, "E03"), (10, None), (24, "E04")):
        d = build(supply(v), sym("DEVICE", "X1"), wire("PS1.+", "X1.V+"), wire("X1.GND", "PS1.-"))
        expect(d, *([want] if want else []))
        assert check(d, ["elec"]).device_state["X1"]["state"] == {1: "off", 10: "working", 24: "damaged"}[v]


def test_reversed():
    expect(build(supply(10), sym("DEVICE", "X1"), wire("PS1.-", "X1.V+"), wire("X1.GND", "PS1.+")), "E05")


def test_led_without_resistor():
    d = build(supply(5), sym("LED", "D1"), wire("PS1.+", "D1.A"), wire("D1.K", "PS1.-"))
    expect(d, "E06")
    led = next(f for f in check(d, ["elec"]).errors if f.where["symbols"] == ["D1"])
    assert "series resistor. About 330 Ω" in led.fix, led.fix


def test_resistor_power():
    expect(build(supply(12), sym("R", "R1", ohms=100), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-")), "E07")


def test_regulator_heat_and_dropout():
    def reg(vin, ohms):
        return build(supply(vin), sym("LDO", "U1"), sym("LAMP", "LD1", ohms=ohms), wire("PS1.+", "U1.IN"), wire("U1.OUT", "LD1.1"),
                     wire("LD1.2", "PS1.-"), wire("U1.GND", "PS1.-"))
    expect(reg(7, 50))
    expect(reg(5.5, 50), "E08")
    expect(reg(15, 10), "E07")


def test_grounds_and_levels():
    cmds = [supply(12), sym("ARDUINO_UNO", "A1", usb=True), sym("F031-06", "U1"), wire("PS1.+", "U1.VCC"), wire("PS1.-", "U1.GND"), wire("U1.S", "A1.A0")]
    expect(build(*cmds), "E10", "E09")
    ok = [*cmds, wire("U1.-", "A1.GND")]
    expect(build(*ok))
    expect(build(*ok, wire("PS1.+", "A1.A1")), "E11")


def test_io_overload_thin_wire_and_flyback():
    d = build(supply(12), sym("ARDUINO_UNO", "A1", usb=True, pins={"D9": "high"}), sym("LAMP", "LD1", ohms=20), wire("A1.D9", "LD1.1"), wire("LD1.2", "A1.GND"),
              sym("R", "R1", ohms=1e5), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-"))
    assert "pin" in expect(d, "E06")["E06"].message.lower()
    d = build(supply(12), sym("LAMP", "LD1", ohms=6), wire("PS1.+", "LD1.1"), wire("LD1.2", "PS1.-"), {"do": "set_wire", "wire": "W1", "awg": 28})
    expect(d, "E12")


def test_conflicts_and_asserts():
    d = build(supply(9), sym("LDO", "U1"), sym("LDO", "U2", volts=3.3), wire("PS1.+", "U1.IN"), wire("PS1.+", "U2.IN"), wire("PS1.-", "U1.GND"), wire("PS1.-", "U2.GND"), wire("U1.OUT", "U2.OUT"))
    assert "E02" in rules(d)
    d = build(supply(9), sym("R", "R1", ohms=1000), wire("PS1.+", "R1.1"), wire("R1.2", "PS1.-"), {"do": "add_assert", "id": "a", "expect": "I('R1') < 0.005"})
    expect(d, "assert")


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
