"""Arranging a schematic: neater, with every connection and value the same."""
import copy
import random
import sys
import time

from test_solve import build, supply, sym, wire

from atlas.elec.arrange import Layout, _hits, mess, moves, tidy
from atlas.elec.circuit import Circuit


def flag(net, to):
    return {"do": "add_label", "net": net, "at": [0, 0], "to": to}


def blinker():
    return build(supply(9), sym("NE555", "U1"), sym("R", "RA", ohms=10000), sym("R", "RB", ohms=47000), sym("C", "C1", farads=1e-7), sym("R", "R3", ohms=470), sym("LED", "D1"), wire("PS1.+", "U1.VCC"), flag("GND", "PS1.-"), flag("GND", "U1.GND"),
                 wire("PS1.+", "U1.RST"), wire("PS1.+", "RA.1"), wire("RA.2", "U1.DIS"), wire("U1.DIS", "RB.1"), wire("RB.2", "U1.THR"), wire("U1.THR", "U1.TRIG"), wire("U1.THR", "C1.1"), flag("GND", "C1.2"), wire("U1.OUT", "R3.1"), wire("R3.2", "D1.A"), flag("GND", "D1.K"))


def scramble(d, seed=3):
    rng, c = random.Random(seed), d.data["circuit"]
    for kind in ("symbols", "labels", "junctions"):
        for item in c[kind].values():
            item["at"] = [rng.randint(0, 45), rng.randint(0, 30)]
            if kind == "symbols":
                item["rot"] = rng.choice((0, 90, 180, 270))
    return d


def facts(data):
    c = data["circuit"]
    return sorted(map(tuple, Circuit(data).nets.values())), {k: (s["type"], str(s["props"])) for k, s in c["symbols"].items()}, {k: (w["from"], w["to"], w.get("awg")) for k, w in c["wires"].items()}


def no_overlaps(data):
    lay = Layout(Circuit(data), set())
    cores = [(n, lay._boxes(n)[1]) for n in lay.nodes]
    return [(a, b) for i, (a, x) in enumerate(cores) for b, y in cores[i + 1:] if _hits(x, y)]


def test_a_mess_becomes_neat_and_stays_connected():
    d = scramble(blinker())
    before, was = facts(d.data), mess(d.data)
    after = tidy(d.data)
    assert facts(after) == before
    assert mess(after) < was / 2, (was, mess(after))
    assert not no_overlaps(after), no_overlaps(after)
    assert after["circuit"]["symbols"]["U1"]["rot"] == 0
    assert all(isinstance(x, int) for s in after["circuit"]["symbols"].values() for x in s["at"])


def test_only_the_chosen_parts_move():
    d = scramble(blinker())
    old = copy.deepcopy(d.data["circuit"])
    d._one({"do": "arrange", "refs": ["R3", "D1"]}, 0)
    new = d.data["circuit"]
    assert {k for k in old["symbols"] if old["symbols"][k] != new["symbols"][k]} <= {"R3", "D1"}
    still = {lid for lid, lab in new["labels"].items() if lab == old["labels"][lid]}
    assert len(still) >= len(old["labels"]) - 1
    assert facts(d.data) == facts(scramble(blinker()).data)


def test_the_commands_do_the_same_as_the_plan():
    d = scramble(blinker())
    want = tidy(d.data)["circuit"]
    for i, c in enumerate(moves(d.data)):
        d._one(dict(c), i)
    got = d.data["circuit"]
    for kind in ("symbols", "labels", "junctions"):
        assert {k: v["at"] for k, v in got[kind].items()} == {k: v["at"] for k, v in want[kind].items()}
    assert abs(mess(d.data) - mess(tidy(scramble(blinker()).data))) < 1e-6


def test_twice_changes_nothing_much_and_empty_is_fine():
    once = tidy(scramble(blinker()).data)
    assert mess(tidy(once)) <= mess(once) + 1e-6
    assert tidy(build().data)["circuit"]["symbols"] == {}
    lone = build(sym("R", "R1"), sym("R", "R2"), sym("R", "R3"))
    assert not no_overlaps(tidy(lone.data)), "unwired parts are set side by side"


def test_ground_points_down():
    d = tidy(scramble(build(supply(5), sym("R", "R1"), flag("GND", "PS1.-"), flag("GND", "R1.2"), wire("PS1.+", "R1.1"))).data)
    ckt = Circuit(d)
    assert ckt.pin_pos("PS1.+")[0][1] > ckt.pin_pos("PS1.-")[0][1]


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t0:.1f}s")
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, str(e)[:900])
    sys.exit(bool(failed))
