"""Board packs: the jobs and limits of each board, packs of your own, and the pins file a sketch includes."""
import copy
import json
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["ATLAS_BOARDS"] = str(Path(tempfile.gettempdir()) / "atlas-no-packs-here")

from test_elec_rules import expect, rules  # noqa: E402
from test_solve import build, supply, sym, wire  # noqa: E402

from atlas import export  # noqa: E402
from atlas.doc import CommandError  # noqa: E402
from atlas.elec import boards  # noqa: E402
from atlas.elec.circuit import Circuit  # noqa: E402
from atlas.elec.firmware import pins_file  # noqa: E402
from atlas.elec.footprints import footprint  # noqa: E402
from atlas.elec.library import DEVICES  # noqa: E402
from atlas.rules import check  # noqa: E402

UNO = json.loads((boards.BUILT_IN / "arduino_uno.json").read_text(encoding="utf-8"))
ESP = json.loads((boards.BUILT_IN / "esp32_devkitc.json").read_text(encoding="utf-8"))
GND = {"do": "add_label", "net": "GND", "at": [0, 0], "to": "A1.GND"}


def uno(*more, **props):
    return build(sym("ARDUINO_UNO", "A1", usb=True, **props), *more)


def esp(*more, usb=True, **props):
    return build(sym("ESP32_DEVKITC", "A1", usb=usb, **props), *more)


def pull(pin, to, ohms=10000):
    """A resistor from a pin of the ESP32 to a supply pin, and something small on its ground."""
    return [sym("R", "R1", ohms=ohms), wire("R1.1", f"A1.{to}"), wire("R1.2", f"A1.{pin}"), sym("R", "R2", ohms=100000), wire("R2.1", "A1.3V3"), wire("R2.2", "A1.GND")]


def label(net, to):
    return {"do": "add_label", "net": net, "at": [0, 0], "to": to}


def names(d, ref="A1"):
    return dict(re.findall(r"uint8_t (\w+) = (\w+);", pins_file(Circuit(d.data), ref)))


def refused(pack, says):
    try:
        boards.read(pack)
    except (CommandError, KeyError) as e:
        assert says in str(e), f"{e} doesn't say {says!r}"
    else:
        raise AssertionError(f"accepted a pack that should be refused for {says!r}")


def test_uno_jobs_match_arduinos_core():
    dev = DEVICES["ARDUINO_UNO"]
    assert boards.able(dev, "pwm") == ["D11", "D10", "D9", "D6", "D5", "D3"]
    assert boards.able(dev, "analog") == [f"A{i}" for i in range(6)]
    assert boards.able(dev, "interrupt") == ["D3", "D2"] and boards.able(dev, "sda") == ["A4"] and boards.able(dev, "scl") == ["A5"]
    signal = next(m for m in dev.model if m[0] == "MCU")[3]
    assert {p.name for p in dev.pins if p.can} == {p.name for p in dev.pins if p.code} == set(signal)


def test_every_limit_says_where_it_comes_from():
    for path in boards.BUILT_IN.glob("*.json"):
        for name, limit in json.loads(path.read_text(encoding="utf-8"))["limits"].items():
            assert limit["source"].startswith("http") and limit["says"], (path.name, name)


def test_pwm_only_where_the_uno_has_it():
    for pin in ("D3", "D9"):
        uno(pins={pin: "pwm:0.5"})
    for pin in ("D2", "A0"):
        try:
            uno(pins={pin: "pwm:0.5"})
        except CommandError as e:
            assert "D11, D10, D9, D6, D5 or D3" in str(e), e
        else:
            raise AssertionError(f"{pin} took PWM")


def test_a_design_saved_with_impossible_pwm_is_caught():
    d = uno(sym("R", "R1", ohms=10000), wire("A1.D9", "R1.1"), wire("R1.2", "A1.GND"), pins={"D9": "pwm:0.5"})
    expect(d)
    d.data["circuit"]["symbols"]["A1"]["props"]["pins"] = {"D2": "pwm:0.5"}
    assert expect(d, "E18")["E18"].where["pins"] == ["A1.D2"]


def test_a_varying_voltage_needs_an_analog_pin():
    pot = [sym("POT", "RV1", ohms=10000), wire("RV1.1", "A1.5V"), wire("RV1.3", "A1.GND")]
    expect(uno(*pot, wire("RV1.W", "A1.A0")))
    assert expect(uno(*pot, wire("RV1.W", "A1.D4")), "E18")["E18"].where["pins"] == ["A1.D4", "RV1.W"]


def test_a_display_on_the_wrong_bus_pins_is_a_warning():
    screen = [sym("OLED", "DS1"), wire("DS1.VCC", "A1.5V"), wire("DS1.GND", "A1.GND")]
    assert "E18" not in rules(uno(*screen, wire("DS1.SDA", "A1.A4"), wire("DS1.SCL", "A1.A5")))
    got = rules(uno(*screen, wire("DS1.SDA", "A1.A5"), wire("DS1.SCL", "A1.A4")))["E18"]
    assert got.severity == "warning" and "A4" in got.fix + got.message, got


def test_pins_file_uses_labels_then_what_is_wired():
    d = uno(sym("INA169", "U1"), sym("R", "R1"), sym("R", "R2"), sym("R", "R3"), sym("LED", "D1"), GND, wire("U1.OUT", "A1.A0"), wire("R1.1", "A1.VIN"), label("PANEL", "R1.1"),
            wire("R1.2", "A1.A1"), wire("R2.1", "A1.A1"), wire("R2.2", "A1.GND"), wire("A1.D9", "R3.1"), wire("R3.2", "D1.A"), wire("D1.K", "A1.GND"), pins={"D9": "high"})
    assert names(d)["U1_OUT_PIN"] == "A0" and names(d)["LED_D1_PIN"] == "9", names(d)
    d._one(label("CURRENT", "A1.A0"), 0)
    got = names(d)
    assert got["CURRENT_PIN"] == "A0" and "U1_OUT_PIN" not in got, got
    text = pins_file(Circuit(d.data), "A1")
    assert "#ifndef ARDUINO_AVR_UNO" in text and re.search(r"LED_D1_PIN = 9;\s+// D9, output", text) and text.isascii(), text


def test_pins_file_names_are_always_valid_and_different():
    d = uno(label("3V sense é", "A1.D4"), sym("R", "R1"), wire("R1.1", "A1.D4"), sym("R", "R2"), wire("A1.D5", "A1.D6"), wire("R2.1", "A1.D5"), GND, wire("A1.D7", "A1.GND"))
    got = names(d)
    assert got["N_3V_SENSE_PIN"] == "4" and sorted(got.values()) == ["4", "5", "6"], got
    d.data["name"] = "back\\slash\nnew line"
    assert pins_file(Circuit(d.data), "A1").splitlines()[1] == "#pragma once"


def test_same_schematic_same_file():
    d = uno(sym("R", "R1"), wire("R1.1", "A1.D4"))
    before = pins_file(Circuit(d.data), "A1")
    d.data["rev"] += 5
    d.data["circuit"]["symbols"] = dict(reversed(d.data["circuit"]["symbols"].items()))
    assert pins_file(Circuit(d.data), "A1") == before


def test_export_writes_one_file_a_board():
    with tempfile.TemporaryDirectory() as t:
        assert [p.name for p in export.pins_files(uno(), Path(t))] == ["pins.h"]
        assert [p.name for p in export.pins_files(uno(sym("ARDUINO_UNO", "A2", usb=True)), Path(t))] == ["pins_A1.h", "pins_A2.h"]
        assert export.pins_files(build(supply(5)), Path(t)) == []


def test_esp32_pins_match_espressifs_core():
    dev = DEVICES["ESP32_DEVKITC"]
    code = {p.name: p.code for p in dev.pins if p.code}
    number = {k: int(v) for k, v in code.items()}
    assert [number[n] for n in boards.able(dev, "dac")] == [25, 26]
    assert {number[n] for n in boards.able(dev, "analog")} == {36, 39, 32, 33, 34, 35, 4, 0, 2, 15, 13, 12, 14, 27, 25, 26}
    assert {number[p.name] for p in dev.pins if p.can and "output" not in p.can} == {34, 35, 36, 39}
    assert {number[p.name] for p in dev.pins if p.boot} == {0, 2, 12}
    assert {p.name for p in dev.pins if p.reserved} == {"D0", "D1", "D2", "D3", "CMD", "CLK"}
    assert set(code) == set(next(m for m in dev.model if m[0] == "MCU")[3]) == {p.name for p in dev.pins if p.can}


def test_the_esp32_works_on_usb_or_one_supply_but_not_two():
    expect(esp(*pull("IO23", "3V3")))
    for volts, pin in ((5, "5V"), (3.3, "3V3")):
        fed = [supply(volts), wire("PS1.+", f"A1.{pin}"), wire("PS1.-", "A1.GND")]
        expect(esp(*fed, usb=False))
        assert "one way only" in rules(esp(*fed))["E02"].fix


def test_five_volts_on_an_esp32_pin_is_too_much():
    got = expect(esp(*pull("IO23", "5V", 1000)), "E11")["E11"]
    assert got.where["pins"] == ["A1.IO23"] and got.limit == 3.6, got


def test_an_esp32_that_would_not_start():
    for pin, to in (("IO12", "3V3"), ("IO0", "GND")):
        got = expect(esp(*pull(pin, to)), "E19")["E19"]
        assert got.severity == "error" and got.where["pins"] == [f"A1.{pin}"], got
        expect(esp(*pull(pin, "GND" if to == "3V3" else "3V3")))
    assert rules(esp(*pull("IO2", "3V3")))["E19"].severity == "warning"
    expect(esp(*pull("IO0", "GND", 1e6)))


def test_startup_is_checked_before_any_code_runs():
    expect(esp(*pull("IO12", "GND"), pins={"IO12": "high"}))
    assert "E19" in rules(esp(*pull("IO12", "3V3"), pins={"IO12": "low"}))


def test_an_unpowered_esp32_says_nothing_about_startup():
    assert "E19" not in rules(esp(*pull("IO12", "3V3"), usb=False))


def test_input_only_and_memory_pins():
    for mode in ("high", "pullup", "pwm:0.5"):
        try:
            esp(pins={"IO34": mode})
        except CommandError as e:
            assert "IO34 can't do" in str(e), e
        else:
            raise AssertionError(f"IO34 took {mode}")
    assert expect(esp(*pull("CMD", "3V3")), "E18")["E18"].where["pins"] == ["A1.CMD"]
    screen = [sym("OLED", "DS1"), wire("DS1.VCC", "A1.3V3"), wire("DS1.GND", "A1.GND"), wire("DS1.SCL", "A1.IO22")]
    assert "E18" not in rules(esp(*screen, wire("DS1.SDA", "A1.IO27")))
    assert rules(esp(*screen, wire("DS1.SDA", "A1.IO34")))["E18"].severity == "error"


def test_esp32_pins_file():
    text = pins_file(Circuit(esp(*pull("IO23", "3V3")).data), "A1")
    assert "#ifndef ARDUINO_ESP32_DEV" in text and "Choose ESP32 Dev Module" in text and re.search(r"_PIN = 23;", text), text


def s3(*more, usb=True, **props):
    return build(sym("ESP32_S3_DEVKITC", "A1", usb=usb, **props), *more)


def test_s3_pins_match_espressifs_core():
    dev = DEVICES["ESP32_S3_DEVKITC"]
    number = {p.name: int(p.code) for p in dev.pins if p.code}
    assert {number[p.name] for p in dev.pins if "analog" in p.can} == set(range(1, 21))
    assert {number[p.name] for p in dev.pins if p.boot} == {0, 45, 46}
    assert boards.able(dev, "dac") == [] and (number["TX"], number["RX"]) == (43, 44)
    assert set(number) == set(next(m for m in dev.model if m[0] == "MCU")[3]) == {p.name for p in dev.pins if p.can}
    assert sorted(number.values()) == [*range(22), *range(35, 49)]


def test_s3_starts_only_with_the_right_levels():
    for pin, to in (("IO45", "3V3"), ("IO0", "GND")):
        assert expect(s3(*pull(pin, to)), "E19")["E19"].where["pins"] == [f"A1.{pin}"]
    assert rules(s3(*pull("IO46", "3V3")))["E19"].severity == "warning"
    for to in ("3V3", "GND"):
        expect(s3(*pull("IO3", to)))
    assert expect(s3(*pull("IO4", "5V", 1000)), "E11")["E11"].limit == 3.6


def test_s3_memory_pins_depend_on_the_version():
    dev = DEVICES["ESP32_S3_DEVKITC"]
    assert expect(s3(*pull("IO36", "3V3")), "E18")["E18"].where["pins"] == ["A1.IO36"]
    assert "octal_psram" in rules(s3(*pull("IO4", "3V3"), pins={"IO35": "high"}))["E18"].fix
    expect(s3(*pull("IO36", "3V3"), octal_psram=False, pins={"IO35": "high"}))
    assert "IO36" not in boards.able(dev, "output") and "IO36" in boards.able(dev, "output", {**dev.props, "octal_psram": False})


def test_both_3v3_pins_can_share_one_supply():
    fed = [supply(3.3), wire("PS1.+", "A1.3V3"), wire("PS1.+", "A1.3V3_2"), wire("PS1.-", "A1.GND")]
    expect(s3(*fed, usb=False))
    assert "one way only" in rules(s3(*fed))["E02"].fix


def flagged(d, rule, words):
    f = next((f for f in check(d, ["elec"]).findings if f.rule == rule and words in f"{f.message} {f.fix}"), None)
    assert f, f"nothing in {rule} says {words!r}: {rules(d)}"
    return f


def pi(*more, **props):
    return build(sym("RASPBERRY_PI_5", "A1", **props), *more)


def jetson(*more, **props):
    return build(sym("JETSON_ORIN_NANO", "A1", **props), *more)


def test_the_40_pin_headers_match_the_makers_tables():
    dev = DEVICES["RASPBERRY_PI_5"]
    at = {p.num: p for p in dev.pins}
    assert len(at) == 40 and {int(p.name[2:]) for p in dev.pins if p.code} == set(range(28))
    assert {n: at[n].code for n in ("3", "5", "8", "11", "12", "19", "40")} == {"3": "2", "5": "3", "8": "14", "11": "17", "12": "18", "19": "10", "40": "21"}
    assert {int(n) for n, p in at.items() if p.type == "ground"} == {6, 9, 14, 20, 25, 30, 34, 39}
    assert boards.able(dev, "sda") == ["GP2"] and not boards.able(dev, "analog")
    jet = DEVICES["JETSON_ORIN_NANO"]
    same = {p.num: p.type for p in jet.pins}
    assert same == {n: p.type for n, p in at.items()}, "both boards put power and ground in the same places"
    assert boards.able(jet, "pwm") == ["GPIO12", "GPIO13", "GPIO07"] and all(p.code == p.num for p in jet.pins if p.code)
    assert len(boards.able(jet, "output")) == 22


def test_a_pi_has_no_analog_pins_and_keeps_two_for_hats():
    pot = [sym("POT", "RV1"), wire("RV1.1", "A1.3V3"), wire("RV1.3", "A1.GND"), wire("RV1.2", "A1.GP17")]
    f = flagged(pi(*pot), "E18", "No pin of Raspberry Pi 5 can read a voltage")
    assert "analog-to-digital" in f.fix
    flagged(pi(sym("R", "R1"), wire("R1.1", "A1.3V3"), wire("R1.2", "A1.GP0"), GND), "E18", "HATs")


def test_a_pi_shares_one_limit_across_its_pins():
    pins = [17, 27, 22, 23, 24, 25, 5]
    loads = [x for i, k in enumerate(pins) for x in (sym("R", f"R{i}", ohms=390), wire(f"R{i}.1", f"A1.GP{k}"), wire(f"R{i}.2", "A1.GND"))]
    flagged(pi(*loads, pins={f"GP{k}": "high" for k in pins}), "E20", "50 mA")
    assert "E20" not in rules(pi(*loads, pins={f"GP{k}": "high" for k in pins[:5]}))


def test_a_pi_takes_power_one_way():
    battery = [supply(5.0), wire("PS1.+", "A1.5V"), wire("PS1.-", "A1.GND")]
    flagged(pi(*battery, usb=True), "E02", "another supply too")
    assert "E02" not in rules(pi(*battery, usb=False))


def test_jetson_pins_are_too_weak_for_a_light():
    lamp = [sym("R", "R1", ohms=330), sym("LED", "D1"), wire("A1.GPIO12", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "A1.GND")]
    f = flagged(jetson(*lamp, pins={"GPIO12": "high"}), "E06", "20 µA")
    assert "MOSFET" in f.fix
    gate = [sym("NMOS", "Q1"), sym("R", "R1", ohms=150), sym("LED", "D1"), wire("A1.GPIO12", "Q1.G"), wire("Q1.S", "A1.GND"), wire("A1.3V3", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "Q1.D")]
    assert not rules(jetson(*gate, pins={"GPIO12": "high"}))


def test_jetson_pins_want_weak_pull_resistors():
    button = lambda ohms: [sym("R", "R1", ohms=ohms), sym("PUSHBUTTON", "S1"), wire("R1.1", "A1.3V3"), wire("R1.2", "A1.GPIO09"), wire("S1.1", "A1.GPIO09"), wire("S1.2", "A1.GND")]
    flagged(jetson(*button(10000)), "E18", "more than 50 kΩ")
    assert not rules(jetson(*button(100000)))


def test_python_pins_files_run():
    d = pi(sym("R", "R1", ohms=330), sym("LED", "D1"), wire("A1.GP17", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "A1.GND"), label('Status "light"', "A1.GP17"),
           sym("R", "R2", ohms=4700), wire("R2.1", "A1.3V3"), wire("R2.2", "A1.GP2"))
    text = pins_file(Circuit(d.data), "A1")
    made = {}
    exec(text, made)
    assert made["STATUS_LIGHT_PIN"] == 17 and text.isascii() and "gpiozero" in text
    with tempfile.TemporaryDirectory() as folder:
        assert [p.name for p in export.pins_files(d, Path(folder))] == ["pins.py"]


def test_a_python_pins_file_refuses_another_computer():
    text = pins_file(Circuit(jetson(sym("R", "R1"), wire("R1.1", "A1.GPIO09"), wire("R1.2", "A1.GND")).data), "A1")
    with tempfile.TemporaryDirectory() as folder:
        for name, fine in (("NVIDIA Jetson Orin Nano Developer Kit", True), ("Raspberry Pi 5 Model B Rev 1.0", False)):
            model = Path(folder) / "model"
            model.write_text(name + "\0")
            try:
                exec(text.replace("/proc/device-tree/model", model.as_posix()), {})
            except RuntimeError as e:
                assert not fine and "different computer" in str(e)
            else:
                assert fine


def test_a_socket_made_from_a_pack_fits_the_board():
    for type_, n, apart in (("ESP32_DEVKITC", 19, 25.4), ("ESP32_S3_DEVKITC", 22, 22.86)):
        at = {p.num: (p.x, p.y) for p in footprint(DEVICES[type_].footprint).pads}
        first, last, across, below = at["1"], at[str(n)], at[str(2 * n)], at[str(n + 1)]
        assert len(at) == 2 * n and first[0] == last[0] == -across[0] == -below[0]
        assert abs(across[0] - first[0] - apart) < .01 and abs(first[1] - last[1] - (n - 1) * 2.54) < .01 and first[1] == across[1]


def test_packs_that_cannot_work_are_refused():
    bad = copy.deepcopy(ESP)
    del bad["limits"]["logic_low"]
    refused(bad, "logic_low")
    bad = copy.deepcopy(ESP)
    next(p for p in bad["pins"] if p["name"] == "IO0")["boot"]["needs"] = "maybe"
    refused(bad, "boot needs")
    bad = copy.deepcopy(ESP)
    next(p for p in bad["pins"] if p["name"] == "CMD")["reserved_when"] = "part"
    refused(bad, "true or false")
    refused({**ESP, "footprint": {**ESP["footprint"], "name": "Arduino_Uno_Shield"}}, "already a footprint")
    refused({**UNO, "format": 2}, "format 2")
    refused({**UNO, "type": "my board"}, "not a valid name")
    refused({k: v for k, v in UNO.items() if k != "limits"}, "limits")
    bad = copy.deepcopy(UNO)
    bad["pins"][0]["can"] = ["teleport"]
    refused(bad, "teleport")
    bad = copy.deepcopy(UNO)
    bad["model"].append(["LOAD", "NOPE", "GND", 1, 1, 1, 1])
    refused(bad, "NOPE")


def test_your_own_packs_load_and_bad_ones_are_named():
    was = os.environ["ATLAS_BOARDS"]
    with tempfile.TemporaryDirectory() as t:
        mine = {**copy.deepcopy(UNO), "type": "MY_BOARD", "title": "My board"}
        (Path(t) / "mine.json").write_text(json.dumps(mine), encoding="utf-8")
        (Path(t) / "copycat.json").write_text(json.dumps(UNO), encoding="utf-8")
        (Path(t) / "broken.json").write_text("{", encoding="utf-8")
        os.environ["ATLAS_BOARDS"] = t
        kept = dict(DEVICES)
        try:
            for type_ in [t for t, dev in DEVICES.items() if dev.board]:
                del DEVICES[type_]
            boards.install()
            assert DEVICES["MY_BOARD"].title == "My board" and set(boards.PROBLEMS) == {"copycat.json", "broken.json"}, boards.PROBLEMS
        finally:
            DEVICES.clear()
            DEVICES.update(kept)
            os.environ["ATLAS_BOARDS"] = was


def test_a_pack_without_a_voltage_limit_is_not_trusted():
    mine = copy.deepcopy(UNO)
    mine.update(type="NO_LIMIT", model=[m for m in mine["model"] if m[0] == "MCU"])
    DEVICES["NO_LIMIT"] = boards.read(mine)
    try:
        d = build(supply(9), sym("NO_LIMIT", "A1"), wire("PS1.+", "A1.VIN"), wire("PS1.-", "A1.GND"))
        assert rules(d)["E16"].where["pins"] == ["A1.VIN"]
    finally:
        del DEVICES["NO_LIMIT"]


def test_an_uno_is_drawn_with_its_pins_where_they_are():
    from atlas.draw.wiring import module_of
    from atlas.elec.footprints import footprint
    d = build(sym("ARDUINO_UNO", "A1"))
    dev = Circuit(d.data).devices["A1"]
    real = {p.num: (p.x, p.y) for p in footprint("Arduino_Uno_Shield").pads}
    drawn = module_of(dev)["pins"]
    for p in dev.pins:
        assert max(abs(a - b) for a, b in zip(drawn[p.name], real[p.num])) < .06, (p.name, drawn[p.name], real[p.num])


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
