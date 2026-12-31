"""Finding parts by kind: the groups, the search and what the assistant is told."""
import asyncio
import os
import sys
import tempfile

import atlas.elec.board  # noqa: F401
from atlas import browse
from atlas.elec.library import DEVICES
from atlas.importers import shelf


def families(query):
    return list(dict.fromkeys(it.family for it in browse.search(query)))


def test_every_part_is_under_one_kind():
    ids = [it.id for it in browse.items()]
    assert len(ids) == len(set(ids)) and {i for i in ids if not i.startswith(("board:", "more:"))} == {*DEVICES, *shelf.index(), *(f"net:{n}" for n, _ in browse.SUPPLIES)}
    assert {it.group for it in browse.items()} == set(browse.GROUPS)
    assert not [t for t in DEVICES if t not in browse.OWN and t.partition("_")[0] not in browse.OWN], "a built-in part needs a place"
    assert sum(n for fs in browse.count(browse.items()).values() for n in fs.values()) == len(ids)


def test_voltage_brings_up_sources_regulators_and_ground():
    seen = families("voltage")
    assert seen[:3] == [browse.GROUND, browse.BATTERIES, browse.DC]
    assert {browse.AC, browse.LINEAR, browse.SWITCHING, browse.REFERENCES} <= set(seen[:12])
    assert seen.index(browse.LINEAR) < seen.index(browse.RESISTORS)


def test_other_words_find_their_kind_first():
    for query, family in (("battery", browse.BATTERIES), ("resistor", browse.RESISTORS), ("regulator", browse.LINEAR), ("op-amp", browse.OPAMPS), ("temperature sensor", browse.HEAT), ("motor driver", "Motor drivers"),
                          ("shift register", browse.REGISTERS), ("relay", browse.RELAYS), ("led", browse.LEDS), ("n-channel sot-23", browse.NMOS), ("ground", browse.GROUND), ("solar", browse.SUN), ("regulator 3.3v", browse.LINEAR)):
        assert families(query)[0] == family, (query, families(query)[:3])


def test_a_name_finds_that_part_and_atlas_comes_first():
    assert [it.id for it in browse.search("ne555")][:2] == ["NE555", "Timer:NE555D"]
    assert browse.search("regulator 3.3v")[0].id == "AMS1117_3V3"
    assert browse.search("lm358")[0].id == "LM358" and browse.search("ds18b20")[0].id == "Sensor_Temperature:DS18B20"
    assert browse.search("zzqx") == [] and not [it for it in browse.search("gnd", nets=False) if it.id.startswith("net:")]


def test_tags_are_facts_that_find_the_part_again():
    it = next(i for i in browse.items() if i.id == "Transistor_FET:IRLZ44N")
    assert it.tags == ["TO-220-3", "47A", "55V"] and "47A" not in it.brief and "Vds" not in it.brief
    for it in browse.items()[::97]:
        for tag in it.tags:
            assert tag.lower() in it.text and " " not in tag


def test_a_part_the_design_brought_in_is_listed_as_its_own():
    made = shelf.take({"circuit": {"devices": {}}}, "Sensor_Temperature:DS18B20")[0][0]
    first = browse.search("ds18b20", {"circuit": {"devices": {made["type"]: made}}})[0]
    assert (first.id, first.source, first.group) == (made["type"], browse.DESIGN, browse.MINE)


def test_its_own_parts_keep_their_source_and_show_the_new_name():
    own = next(it for it in browse.items() if it.id == "NE555")
    assert own.source == "Atlas" and browse.SHOWN[own.source] == "Colosseum"


def test_the_assistant_sees_the_same_kinds():
    with tempfile.TemporaryDirectory() as home:
        os.environ["ATLAS_PROJECT"] = home
        from atlas.agent import server

        def ask(**k):
            return asyncio.run(server.mcp.call_tool("atlas_library", k)).content[0].text
        every = ask()
        assert len(every) < 8000 and all(g in every for g in browse.GROUPS)
        volts = ask(query="voltage")
        assert volts.index("Batteries (") < volts.index("Linear voltage regulators (") and "use add_label with net GND" in volts and len(volts) < 12000
        narrow = ask(query="voltage", kind="linear voltage regulators")
        assert "LM7805:" in narrow and "Batteries" not in narrow and "Regulator_Linear:" in narrow
        assert "Kinds that do" in ask(query="voltage", kind="nonsense") and "Nothing matches" in ask(query="zzqx")
        assert "LM7805" in ask(type="LM7805")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    sys.exit(0)
