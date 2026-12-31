"""Crosstalk on a board. The coupling is compared with Cohn's exact answer for thin tracks between two planes, and what arrives at the ends with ngspice, which runs an edge down two coupled lines."""
import json
import math
import subprocess
import tempfile
from pathlib import Path

from test_layers import refused
from test_signals import found, link, pads

from atlas.elec import crosstalk
from atlas.elec.board import Board
from atlas.elec.circuit import Circuit
from atlas.elec.crosstalk import Beside, coupling
from atlas.elec.spice import ngspice
from atlas.rules import Context, check
from scipy.special import ellipk  # after atlas, which knows where scipy is

H, T = .21, .035


def beside(gap, mm=26.0, w=.3, extra=(), **k):
    """The two headers of test_signals with pins 1 and 2 joined by tracks that run beside each other in the middle."""
    d = link(w=w, **k)
    p = pads(d)
    d._one({"do": "clear_tracks"}, 0)
    y, x = (p["J1.1"][1] + p["J1.2"][1]) / 2, (p["J1.1"][0] + p["J2.1"][0]) / 2
    for n in (1, 2):
        s = 1 if p[f"J1.{n}"][1] > y else -1
        (ax, ay), (bx, by) = p[f"J1.{n}"], p[f"J2.{n}"]
        d._one({"do": "add_track", "net": f"J1.{n}", "pts": [[ax, ay], [x - mm / 2, y + s * (gap + w) / 2], [x + mm / 2, y + s * (gap + w) / 2], [bx, by]], "w": w, "id": f"T{n}"}, 0)
    for do in extra:
        d._one(do, 0)
    return d


def tell(d, nets, **k):
    d._one({"do": "set_crosstalk", "nets": nets, **k}, 0)
    return d


def rows(d):
    return {r["nets"]: r for r in Beside(Board(Circuit(d.data))).rows()}


def over_plane(gap, w=.3):
    return coupling((gap + w, H, w, T), (0.0, H, w, T), None, H)


def test_between_two_planes_it_is_the_exact_answer():
    for w, s, b in ((.2, .2, .6), (.3, .1, .6), (.15, .5, .6)):
        even = math.tanh(math.pi * w / 2 / b) * math.tanh(math.pi * (w + s) / 2 / b)
        odd = math.tanh(math.pi * w / 2 / b) / math.tanh(math.pi * (w + s) / 2 / b)
        ze, zo = (ellipk(1 - k * k) / ellipk(k * k) for k in (even, odd))
        y = (b - .001) / 2
        near, far, ps = coupling((w + s, y, w, .001), (0.0, y, w, .001), b, None)
        assert abs(near / ((ze - zo) / (ze + zo) / 2) - 1) < .03, (w, s, near)
        assert abs(far) < 1e-6 and abs(ps - math.sqrt(4.3) / .299792458) < .01, "in one material both fields travel together, so nothing arrives at the far end"


def test_it_falls_with_distance_and_with_grounded_copper_between():
    near = [over_plane(g)[0] for g in (.1, .3, 1, 3)]
    assert near == sorted(near, reverse=True) and near[0] > 50 * near[-1], near
    assert over_plane(1)[1] < 0, "over one plane the magnetic field wins"
    assert coupling((1.3, H, .3, T), (0.0, H, .3, T), None, H, guard=(.35, .95))[0] < .6 * over_plane(1)[0]


def ladder(gap, mm, rise, ends, noisy=(50, 50), n=50):
    """ngspice's peak at both ends of the quiet line, and what is at the far end in the middle of the edge, for 1 V. ends, noisy: the ohms at the near and the far end."""
    b, f, ps = over_plane(gap)
    kc, kl = 2 * b + f / ps, 2 * b - f / ps
    t = ps * mm / n * 1e-12
    ind, cap = 50 * t, t / 50
    text = ["* two coupled lines", f"V1 s 0 PWL(0 0 100p 0 {100 + rise * 1000}p 1 1 1)", f"RA s a0 {noisy[0]}", f"RB a{n} 0 {noisy[1]}", f"RC v0 0 {ends[0]}", f"RD v{n} 0 {ends[1]}"]
    for i in range(n):
        text += [f"LA{i} a{i} a{i + 1} {ind:.6g}", f"LV{i} v{i} v{i + 1} {ind:.6g}", f"K{i} LA{i} LV{i} {kl:.6g}", f"CM{i} a{i + 1} v{i + 1} {kc * cap:.6g}"]
        text += [f"C{x}{i} {x}{i + 1} 0 {(1 - kc) * cap:.6g}" for x in "av"]
    end = (mm * ps * 8 + rise * 3000 + 100) * 1e-12
    text += [".control", f"tran 5p {end:.4g} 0 5p", f"meas tran nh max v(v0)", "meas tran nl min v(v0)", f"meas tran fh max v(v{n})", f"meas tran fl min v(v{n})", f"meas tran mid find v(v{n}) at={(100 + ps * mm + rise * 500) * 1e-12:.6g}", "quit", ".endc", ".end"]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.cir"
        p.write_text("\n".join(text) + "\n")
        said = subprocess.run([ngspice(), "-b", str(p)], capture_output=True, text=True, timeout=120).stdout
    got = {ln.split()[0]: float(ln.split("=")[1].split()[0]) for ln in said.splitlines() if ln[:2] in ("nh", "nl", "fh", "fl", "mi") and "=" in ln}
    assert len(got) == 5, said[-800:]
    return max(got["nh"], -got["nl"]), max(got["fh"], -got["fl"]), abs(got["mid"])


def ends_of(gap, mm, rise):
    """What the check counts for two such lines: at the near end, and at the far end."""
    b, f, ps = over_plane(gap)
    return b * min(1, 2 * ps * mm / rise / 1000), min(.5, abs(f) * mm / rise / 1000)


def test_ngspice_sees_the_same_at_matched_ends():
    for gap, mm, rise in ((.3, 100, .5), (.3, 20, .5), (.6, 60, 1.0)):
        near, _, far = (2 * v for v in ladder(gap, mm, rise, (50, 50)))      # half of its volt goes into the line; a line of separate coils overshoots at the corners of the edge, so the far end is read in its middle
        want = ends_of(gap, mm, rise)
        assert abs(near / want[0] - 1) < .06 and abs(far / want[1] - 1) < .03, (gap, mm, rise, near, far, want)


def test_ngspice_never_sees_more_at_ends_that_are_not_matched():
    """A chip of 10 ohms drives the noisy line, whose other end is open. The quiet one is held at one end and open at the other, or matched."""
    for gap, mm, rise in ((.3, 100, .5), (.3, 20, .5), (.3, 60, 2.0)):
        most = 2 * sum(ends_of(gap, mm, rise))
        for ends, share in (((10, 1e5), 1), ((1e5, 10), 1), ((50, 50), .5)):
            seen = max(ladder(gap, mm, rise, ends, noisy=(10, 1e5))[:2])
            assert .4 * share * most < seen < 1.03 * share * most, (gap, mm, rise, ends, seen, most)


def test_a_track_beside_a_switching_one_is_found():
    d = tell(beside(.2), ["J1.1"], swing=3.3, rise=.5)
    f = found(d, "P19")
    assert len(f) == 1 and f[0].limit == 330 and "a tenth of the swing" in f[0].message and "within 0.20 mm" in f[0].message, [x.message for x in f]
    b, k, ps = over_plane(.2)
    want = 2 * 3.3 * (b * 2 * ps * 26 / 500 + abs(k) * 26 / 500) * 1000
    assert abs(f[0].measured / want - 1) < .08, (f[0].measured, want)
    assert not found(tell(beside(1.6), ["J1.1"], swing=3.3, rise=.5), "P19")
    assert not found(tell(beside(.2), ["J1.1"], swing=3.3, rise=20), "P19"), "a slow edge does little"
    assert not found(beside(.2), "P19"), "nobody said that anything switches"


def test_keeping_the_gap_it_asks_for_is_enough():
    d = tell(tell(beside(.2), ["J1.1"], swing=3.3, rise=1), ["J1.2"], noise=60)
    f = found(d, "P19")[0]
    away = float(f.fix.split("mm")[0].split()[-1])
    assert f.limit == 60 and "tenth" not in f.message and .3 < away < 2, f.fix
    assert not found(tell(tell(beside(away), ["J1.1"], swing=3.3, rise=1), ["J1.2"], noise=60), "P19"), away
    short = int(f.fix.partition("run at most ")[2].split()[0])
    t = d.data["pcb"]["tracks"]["T2"]
    x, y = t["pts"][1]
    t["pts"] = [[x + 5, y], [x + 5 + short, y]]
    assert 4 < short < 12 and not found(d, "P19"), f.fix
    t["pts"][1][0] += 3
    assert found(d, "P19"), "three mm more is too long"


def test_matched_ends_pick_up_less():
    d = tell(beside(.2), ["J1.1"], swing=3.3, rise=.5)
    loose = rows(d)[("N-J1.2",)]["volts"]
    one = rows(tell(d, ["J1.2"], matched=True))[("N-J1.2",)]["volts"]
    both = rows(tell(d, ["J1.1"], matched=True))[("N-J1.2",)]["volts"]
    assert abs(one - loose / 2) < 1e-9 and both < one


def test_the_supplies_and_grounds_are_left_out():
    d = tell(beside(.2), ["J1.1"], swing=3.3, rise=.5)
    d._one({"do": "add_label", "net": "V5", "at": [20, 9], "id": "V", "kind": "power"}, 0)
    d._one({"do": "connect", "a": "V", "b": "J1.2"}, 0)
    for t in d.data["pcb"]["tracks"].values():
        t["net"] = "V5" if t["net"] == "N-J1.2" else t["net"]
    assert not found(d, "P19")
    assert found(tell(d, ["V5"], noise=20), "P19"), "one with a limit of its own is checked all the same"


def test_a_pair_gives_less_than_one_of_its_tracks():
    line = [{"do": "add_track", "net": "J1.3", "pts": [[12, 18.5], [30, 18.5]], "w": .3, "id": "T3"}]
    one = tell(beside(.2, extra=line), ["J1.1"], swing=1, rise=.5)
    y = [t["pts"][1][1] for k, t in sorted(one.data["pcb"]["tracks"].items()) if k in ("T1", "T2")]
    near = max((0, 1), key=lambda i: y[i])
    one.data["pcb"]["tracks"]["T3"]["pts"] = [[12, max(y) + .7], [30, max(y) + .7]]
    one.data["pcb"]["crosstalk"] = {}
    tell(one, [f"J1.{near + 1}"], swing=1, rise=.5)
    alone = rows(one)[("N-J1.3",)]["volts"]
    one._one({"do": "set_fast_nets", "name": "USB", "pairs": [["J1.1", "J1.2"]], "pair_ohms": 90}, 0)
    both = rows(one)
    assert set(both) == {("N-J1.3",)}, "the two of a pair don't disturb each other"
    assert .3 * alone < both[("N-J1.3",)]["volts"] < .9 * alone, (alone, both)


def test_without_a_plane_it_is_not_a_pass():
    f = found(tell(beside(.2, pours=[]), ["J1.1"], swing=3.3, rise=50), "P19")
    assert [x.title for x in f] == ["Crosstalk not measured"] and "no filled layer" in f[0].message, [x.message for x in f]
    d = beside(.2, extra=[{"do": "add_track", "net": "J1.3", "pts": [[14, 16.7], [30, 16.7]], "layer": "in1", "w": 1.5}])
    y = d.data["pcb"]["tracks"]["T1"]["pts"][1][1]
    next(t for t in d.data["pcb"]["tracks"].values() if t["layer"] == "in1")["pts"] = [[14, y], [30, y]]
    f = found(tell(d, ["J1.1"], swing=3.3, rise=50), "P19")
    assert {x.where["kind"] for x in f} == {"bare"} and all(14 < x.measured < 20 for x in f), [(x.message, x.measured) for x in f]


def test_other_layers_count_until_a_plane_lies_between():
    def d(pours):
        x = beside(.2, pours=pours)
        x.data["pcb"]["tracks"]["T2"].update(layer="in2", pts=[list(p) for p in x.data["pcb"]["tracks"]["T1"]["pts"][1:3]])
        return tell(x, ["J1.1"], swing=3.3, rise=.2)
    plane = lambda z: {"net": "GND", "layer": z}
    over = found(d([plane("bottom")]), "P19")
    assert any("run over each other on in2 and top" in x.message or "run over each other on top and in2" in x.message for x in over), [x.message for x in over]
    assert not [x for x in found(d([plane("in1"), plane("bottom")]), "P19") if x.where.get("kind") != "bare"]


def test_tracks_that_cross_or_are_far_apart_dont_count():
    d = link(w=.3)
    assert rows(tell(d, ["J1.1"], swing=3.3, rise=.5))[("N-J1.2",)]["volts"] < .1 if ("N-J1.2",) in rows(d) else True
    p = pads(d)
    d._one({"do": "delete_track", "id": "T2"}, 0)
    d._one({"do": "add_track", "net": "J1.2", "layer": "bottom", "pts": [[21, p["J1.1"][1] - 6], [21, p["J1.1"][1] + 4]], "w": .3}, 0)
    assert ("N-J1.2",) not in rows(d)


def test_what_nobody_said_is_not_a_pass():
    d = beside(.2, nets=["J1.1"], longest=99)
    assert [f.title for f in found(d, "P20")] == ["Crosstalk not checked"]
    tell(d, ["J1.1"], swing=3.3, rise=20)
    assert not found(d, "P20")
    d = tell(beside(.2), ["J1.2"], noise=5)
    assert ["no source"] == [f.where["kind"] for f in found(d, "P20")] and not found(d, "P19")
    d = tell(beside(.2), ["J1.1"], swing=3.3, rise=20)
    d._one({"do": "clear_tracks", "net": "J1.1"}, 0)
    assert ["unmeasured"] == [f.where["kind"] for f in found(d, "P19")]
    d.data["pcb"]["crosstalk"]["N-GONE"] = {"noise": 5}
    assert "gone" in [f.where["kind"] for f in found(d, "P19")]


def test_accepting_one_neighbour_does_not_accept_a_worse_one():
    d = tell(beside(.3), ["J1.1"], swing=3.3, rise=.4)
    f = found(d, "P19")[0]
    d.data["rules"]["waive"][f.key] = "short bursts only"
    assert found(d, "P19")[0].waived
    tell(d, ["J1.1"], rise=.2)
    assert not found(d, "P19")[0].waived


def test_the_table_and_the_commands():
    d = tell(beside(.2), ["J1.1"], swing=3.3, rise=.5)
    t = crosstalk.table(Context(d))
    assert t[0]["nets"] == ["N-J1.2"] and t[0]["limit_mv"] == 330 and t[0]["from"][0]["gap_mm"] == .2 and 24 < t[0]["from"][0]["beside_mm"] < 29, t
    json.dumps(t)
    refused("both swing and rise", d, do="set_crosstalk", nets=["J1.2"], swing=3.3)
    refused("no net", d, do="set_crosstalk", nets=["J9.1"], noise=3)
    refused("say what they do", d, do="set_crosstalk", nets=["J1.2"])
    refused("more than 0", d, do="set_crosstalk", nets=["J1.2"], swing=3.3, rise=0)
    d._one({"do": "delete_crosstalk", "net": "N-J1.1"}, 0)
    assert not check(d, ["board"]).ran.get("nothing") and crosstalk.table(Context(d)) == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
