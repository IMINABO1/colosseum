"""KiCad's library inside Atlas: searching it, taking parts from it, and keeping what the design knows about them."""
import json
import sys
import tempfile
from pathlib import Path

import atlas.elec.board  # noqa: F401
from atlas.doc import CommandError, Design
from atlas.elec.circuit import Circuit
from atlas.elec.library import DEVICES
from atlas.importers import shelf
from atlas.rules import check


def empty(home):
    return Design(Path(home))


def test_the_index_names_only_parts_that_are_there():
    files, index = shelf._files("symbols")[1], shelf.index()
    assert len(index) > 20000 and set(index) <= set(files)
    assert not set(index) & set(DEVICES), "a library name can't be taken for one of Atlas's own"
    assert (shelf.HOME / "LICENSE.md").read_text(encoding="utf-8").count("CC-BY-SA 4.0")


def test_a_search_puts_the_closest_name_first():
    assert shelf.search("lm358")[0] == "Amplifier_Operational:LM358" and shelf.search("ds18b20")[0] == "Sensor_Temperature:DS18B20"
    assert "Transistor_FET:AO3400A" in shelf.search("n-channel mosfet 30v sot-23")
    assert shelf.search("") == [] and shelf.search("zzqx") == []


def test_a_part_is_taken_and_placed_with_its_limits():
    with tempfile.TemporaryDirectory() as home:
        d = empty(home)
        cmds, type_, _ = shelf.take(d.data, "Transistor_FET:IRLZ44N")
        assert type_ == "IRLZ44N_IMPORTED", "Atlas's own IRLZ44N keeps its name"
        d.apply([*cmds, {"do": "add_symbol", "type": type_, "at": [0, 0]}, {"do": "set_board", "size": [40, 40]}, {"do": "place_part", "ref": "Q1", "at": [20, 20]},
                 {"do": "add_symbol", "type": "R", "at": [30, 0]}, {"do": "connect", "a": "Q1.D", "b": "R1.1"}], "test")
        dev = Circuit(d.data).devices["Q1"]
        assert {p.num: p.name for p in dev.pins} == {"1": "G", "2": "D", "3": "S"} and len({(p.x, p.y) for p in dev.pins}) == 3
        assert dev.props["v_ds_max"] == 55 and "E16" not in {f.rule for f in check(d, ["elec"]).findings}


def test_a_part_with_nothing_known_is_never_passed_as_checked():
    with tempfile.TemporaryDirectory() as home:
        d = empty(home)
        cmds, type_, _ = shelf.take(d.data, "Sensor_Temperature:DS18B20")
        d.apply([*cmds, {"do": "add_symbol", "type": type_, "at": [0, 0]}, {"do": "add_symbol", "type": "R", "at": [30, 0]}, {"do": "connect", "a": "U1.DQ", "b": "R1.1"}], "test")
        assert "E16" in {f.rule for f in check(d, ["elec"]).findings}
        assert json.dumps(Design(Path(home)).data) == json.dumps(d.data)


def test_taking_it_again_keeps_the_limits_it_was_given():
    with tempfile.TemporaryDirectory() as home:
        d, id_ = empty(home), "Amplifier_Operational:LM358"
        cmds, type_, notes = shelf.take(d.data, id_)
        assert cmds[0]["footprint"] is None and any("DIP-8" in n for n in notes)
        d.apply([*cmds, {"do": "set_behaviour", "type": type_, "props": {"v_max": 32.0}, "model": []}], "test")
        assert shelf.take(d.data, id_) == ([], type_, [])
        cmds, again, _ = shelf.take(d.data, id_, "Package_DIP:DIP-8_W7.62mm")
        d.apply(cmds, "test")
        made = d.data["circuit"]["devices"]
        assert again == type_ and list(made) == [type_] and made[type_]["props"]["v_max"] == 32 and made[type_]["footprint"]["name"] == "Package_DIP:DIP-8_W7.62mm"


def test_stacked_and_hidden_pins_all_stay_in_reach():
    for id_ in ("Amplifier_Operational:LM358", "MCU_ST_STM32F1:STM32F103C8Tx", "Transistor_FET:AO3400A", "Driver_Motor:DRV8848"):
        with tempfile.TemporaryDirectory() as home:
            d = empty(home)
            cmds, type_, _ = shelf.take(d.data, id_)
            d.apply([*cmds, {"do": "add_symbol", "type": type_, "at": [0, 0]}], "test")
            pins = next(iter(Circuit(d.data).devices.values())).pins
            assert len({(p.x, p.y) for p in pins}) == len(pins) == shelf.index()[id_]["pins"], id_


def test_a_part_that_is_not_there_is_refused():
    for id_ in ("Nope:X", "LM358", ""):
        try:
            shelf.take(Design.from_data({"circuit": {"devices": {}}}).data, id_)
        except CommandError as e:
            assert "no part" in str(e)
        else:
            raise AssertionError(id_)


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
