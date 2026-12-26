"""One thing wrong at a time: python tests/atlas/test_faults.py"""
import sys
import tempfile

import numpy as np

import test_coupled as moving
from test_programs import coded, refused, sym, wire

from atlas import faults, runs
from atlas.elec import spice
from atlas.elec.circuit import Circuit


def lamp():
    """10 V into 100 ohm and 100 ohm: 5 V in the middle."""
    return moving.design(sym("SUPPLY", "PS1", volts=10.0, r_internal=0.0), sym("R", "R1", ohms=100), sym("R", "R2", ohms=100),
                         {**wire("PS1.+", "R1.1"), "id": "W1"}, {**wire("R1.2", "R2.1"), "id": "W2"}, {**wire("R2.2", "PS1.-"), "id": "W3"})


def across(d, fault, seconds=.01, drive=None):
    data, drive, jam, words = faults.broken(d.data, fault, seconds, drive)
    r = spice.over_time(Circuit(data), seconds, ["R2"], "off", drive)
    x, y = (np.array(r["traces"][0][k]) for k in "xy")
    return lambda t: float(np.interp(t, x, y)), words


def close(got, want, by=.02):
    assert abs(got - want) < by, (got, want)


def test_each_way_to_break_a_divider():
    d = lamp()
    for fault, during in (({"open": "W2"}, 0), ({"open": "R1.1"}, 0), ({"open": "R2"}, 0), ({"short": "R1"}, 10), ({"short": "R2"}, 0), ({"short": ["R1.1", "R1.2"]}, 10), ({"dip": "PS1", "volts": 6}, 3), ({"dip": "PS1"}, 2.5)):
        v, words = across(d, {**fault, "from": .004, "to": .006})
        close(v(.003), 5), close(v(.005), during, .05), close(v(.009), 5)
        assert "from 0.004 to 0.006 s" in words, words
        v, words = across(d, {**fault, "from": .004})
        close(v(.009), during, .05)
    v, _ = across(d, {"weak": "PS1", "ohms": 50})
    close(v(.009), 4)
    assert d.data == lamp().data


def test_a_dip_goes_back_to_what_the_supply_was_driven_to():
    v, _ = across(lamp(), {"dip": "PS1", "volts": 2, "from": .004, "to": .006}, drive={"PS1": [[0, 10], [.002, 8], [.005, 12]]})
    for t, want in ((.001, 5), (.003, 4), (.0055, 1), (.009, 6)):
        close(v(t), want)


def test_what_makes_no_sense_is_refused():
    d = lamp()
    for f, why in (({"open": "W9"}, "W9"), ({"dip": "R1"}, "isn't a battery"), ({"short": ["R1.1"]}, "two pins"), ({"stuck": "R1"}, "neither a motor"), ({}, "a fault has one of"), ({"open": "W1", "short": "R1"}, "a fault has one of"), ({"open": "PS1.+", "from": 9}, "from")):
        refused(why, faults.broken, d.data, f, 1)


BLINK = """#include "pins.h"
void setup() { Serial.begin(115200); pinMode(LAMP_PIN, OUTPUT); Serial.println("begin: 1"); }
void loop() { digitalWrite(LAMP_PIN, !digitalRead(LAMP_PIN)); delay(20); }
"""


def blinker():
    return coded(BLINK, sym("SUPPLY", "PS1", volts=9.0), wire("PS1.+", "A1.VIN"), wire("PS1.-", "A1.GND"), sym("R", "R1", ohms=1000), {**wire("A1.D9", "R1.1"), "id": "W5"}, wire("R1.2", "PS1.-"),
                 {"do": "add_label", "net": "LAMP", "at": [30, 30], "to": "R1.1"}, {"do": "set_props", "ref": "A1", "props": {"usb": False}})


def test_a_table_of_faults_with_a_program():
    """The lamp's wire breaks: the program still has its pin names, but nothing arrives. A long dip starts the board again."""
    d = blinker()
    with tempfile.TemporaryDirectory() as t:
        got = faults.test(t, d.data, d.params, {"seconds": .4, "show": ["LAMP"]}, [{"open": "W5", "from": .1}, {"dip": "PS1", "volts": 0, "from": .1, "to": .2}, {"weak": "PS1", "ohms": .1}],
                          expect=["highest('V(LAMP)', .3, .4) > 4"], processes=4)
        rows = got["rows"]
        assert [r["goals"][0][2] for r in rows] == [True, False, True, True], faults.words(got)
        assert any("restarted" in s for s in rows[2]["trouble"]) and not any("restarted" in s for r in (rows[0], rows[1], rows[3]) for s in r["trouble"]), faults.words(got)
        assert len(runs.every(faults.home(t))) == 4 and not runs.every(t)
        said = "\n".join(faults.words(got))
        assert "wire W5" in said and "NOT MET" in said and "its goal is met" in said, said


def test_the_usual_ones():
    d = blinker()
    some, left = faults.usual(d.data, 1)
    kinds = [next(iter(f)) for f in some]
    assert kinds.count("dip") == 2 and kinds.count("weak") == 1 and kinds.count("open") >= 3 and not left
    few, left = faults.usual(d.data, 1, most=4)
    assert len(few) == 4 and "weren't tried" in left
    assert all(faults.broken(d.data, f, 1) for f in some)


def test_a_joint_that_seizes_draws_the_current_of_a_motor_that_is_stuck():
    d = moving.design(*moving.wheel(), *moving.POWER, moving.VOID, spin={"M1": moving.SET})
    data, drive, jam, words = faults.broken(d.data, {"stuck": "M1", "from": .2, "to": .4}, .6)
    assert jam == {"spin": [.2, .4]} and words.startswith("M1 seizes")
    r = moving.simulate(data, d.params, .6, ["spin", "I(M1)"], inputs=drive, jam=jam)
    t, a = moving.trace(r, "spin")
    ti, i = moving.trace(r, "I(M1)")
    at = lambda q: float(np.interp(q, t, a))
    close(at(.39) - at(.21), 0, .5)
    assert at(.19) > 20 and at(.59) > at(.41) + 20
    close(float(np.interp(.39, ti, i)), 2.0, .04)      # 12 V on 6 ohm


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and all(w in name for w in sys.argv[1:]):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, str(e)[:300])
    sys.exit(bool(bad))
