"""Copper that must survive edits, carry its current and keep its distance."""
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from test_board import errs, small
from test_elec_limits import refuse
from test_solve import build, close, run, sym, wire

from atlas.elec.board import Board, Copper, distance, width_for
from atlas.elec.circuit import Circuit
from atlas.elec.copper_current import track_amps
from atlas.rules import check


def messages(d):
    return [f"{f.rule} {f.message}" for f in check(d, ["board"]).errors]


def place(ref, x, y, rot=0):
    return {"do": "place_part", "ref": ref, "at": [x, y], "rot": rot}


def track(net, pts, **k):
    return {"do": "add_track", "net": net, "pts": pts, **k}


def test_tracks_follow_their_net():
    edits = {
        "rename a part": [{"do": "rename_symbol", "ref": "R1", "to": "R7"}],
        "rename the connector": [{"do": "rename_symbol", "ref": "J1", "to": "P1"}],
        "name a net": [{"do": "add_label", "net": "SENSE", "at": [20, 20], "to": "R1.2"}],
        "rename a label": [{"do": "set_label", "id": "G", "net": "GROUND"}],
        "add a part": [sym("C", "A9"), wire("A9.1", "J1.1"), wire("A9.2", "J1.2")],
    }
    base = small()
    base._one({"do": "autoroute"}, 0)
    for what, cmds in edits.items():
        d = type(base).from_data(base.data)
        for c in cmds:
            d._one(dict(c), 0)
        assert not messages(d), (what, messages(d)[:3])
        assert d._one({"do": "autoroute"}, 0) == {"unfinished": []}, what
        assert len(d.data["pcb"]["tracks"]) == len(base.data["pcb"]["tracks"]), what


def test_a_split_net_shows_only_the_real_short():
    d = build(sym("R", "R1"), sym("R", "R2"), sym("R", "R3"), sym("R", "R4"), wire("R1.1", "R2.1"), wire("R3.1", "R4.1"), wire("R2.1", "R3.1"), {"do": "set_board", "size": [60, 30]},
              place("R1", 10, 10), place("R2", 20, 10), place("R3", 30, 10), place("R4", 40, 10),
              track("R1.1", [[9.05, 10], [9.05, 15], [19.05, 15], [19.05, 10]], id="A"), track("R1.1", [[29.05, 10], [29.05, 15], [39.05, 15], [39.05, 10]], id="B"),
              track("R1.1", [[19.05, 15], [29.05, 15]], id="C"))
    assert not messages(d), messages(d)
    d._one({"do": "disconnect", "wire": "W3"}, 0)
    tracks, ckt = d.data["pcb"]["tracks"], Circuit(d.data)
    assert any(m.startswith("P01") for m in messages(d))
    d._one({"do": "delete_track", "id": "C"}, 0)
    d2 = build(sym("R", "R1"), sym("R", "R2"), sym("R", "R3"), sym("R", "R4"), wire("R1.1", "R2.1"), wire("R3.1", "R4.1"), wire("R2.1", "R3.1"), {"do": "set_board", "size": [60, 30]},
               place("R1", 10, 10), place("R2", 20, 10), place("R3", 30, 10), place("R4", 40, 10),
               track("R1.1", [[9.05, 10], [9.05, 15], [19.05, 15], [19.05, 10]], id="A"), track("R1.1", [[29.05, 10], [29.05, 15], [39.05, 15], [39.05, 10]], id="B"))
    d2._one({"do": "disconnect", "wire": "W3"}, 0)
    assert not messages(d2), messages(d2)
    assert d2.data["pcb"]["tracks"]["A"]["net"] == ckt.net_of["R1.1"] and d2.data["pcb"]["tracks"]["B"]["net"] == ckt.net_of["R3.1"], tracks


def bank():
    cmds = [sym("SUPPLY", "PS1", volts=5, amps_max=10), sym("TERMINAL_2", "J1"), wire("PS1.+", "J1.1"), wire("PS1.-", "J1.2"), {"do": "set_board", "size": [50, 60]}, place("J1", 8, 27, 270)]
    for i in range(1, 6):
        cmds += [sym("R", f"R{i}", ohms=5, watts=6), wire("J1.1", f"R{i}.1"), wire("J1.2", f"R{i}.2"), {"do": "set_footprint", "ref": f"R{i}", "footprint": "R_2512"}, place(f"R{i}", 30, 10 * i)]
    return build(*cmds)


def test_the_trunk_carries_the_total():
    d = bank()
    d._one(track("J1.1", [[8, 27], [18, 27]], w=1.0, id="TRUNK"), 0)
    d._one(track("J1.1", [[18, 10], [18, 50]], w=3.0, id="RAIL"), 0)
    for i in range(1, 6):
        d._one(track("J1.1", [[18, 10 * i], [27, 10 * i]], w=.5, id=f"B{i}"), 0)
    ckt, dc = run(d)
    amps = track_amps(ckt, dc, Board(ckt))
    each = dc.pin_amps["R1.1"]
    close(amps["TRUNK"], 5 * each, .01)
    close(amps["B2"], each, .01)
    assert 2 * each - .01 < amps["RAIL"] < 3 * each + .01, amps["RAIL"]
    thin = [f for f in check(d, ["board"]).errors if f.rule == "P02"]
    assert len(thin) == 1 and thin[0].where["items"] == ["TRUNK"] and abs(thin[0].limit - width_for(5 * each)) < .02, [f.message for f in thin]


def test_autoroute_sizes_the_trunk():
    d = bank()
    assert d._one({"do": "autoroute"}, 0)["unfinished"] == []
    assert min(t["w"] for t in d.data["pcb"]["tracks"].values()) >= width_for(5 * run(d)[1].pin_amps["R1.1"])
    assert not messages(d), messages(d)[:4]


def test_edge_distance_is_exact():
    for gap, bad in ((.05, True), (.2, True), (.35, True), (.4, False), (.5, False)):
        d = build(sym("R", "R1"), sym("R", "R2"), wire("R1.1", "R2.1"), {"do": "set_board", "size": [30, 20]}, track("R1.1", [[5, gap + .15], [25, gap + .15]], w=.3))
        assert ("P04" in errs(d)) == bad, (gap, messages(d))
    d = build(sym("R", "R1"), sym("R", "R2"), wire("R1.1", "R2.1"), {"do": "set_board", "size": [30, 20]}, track("R1.1", [[5, 10.05], [25, 10.05]], w=.01))
    assert "P04" not in errs(d) and "P02" in errs(d), messages(d)
    d = build(sym("R", "R1"), sym("R", "R2"), wire("R1.1", "R2.1"), {"do": "set_board", "size": [30, 20], "holes": [{"at": [15, 10], "d": 3.2}]}, track("R1.1", [[5, 10], [25, 10]]))
    assert "P04" in errs(d)


def test_pour_keeps_its_distance():
    from atlas.draw.board2d import _runs
    d = small()
    d._one({"do": "autoroute"}, 0)
    b = Board(Circuit(d.data))
    x0, y0, _, _ = b.bounds
    g = b.rules["grid"]
    fill = [Copper("p", "GND", ("bottom",), [(x0 + (i0 - .5) * g, y0 + (j0 - .5) * g), (x0 + (i1 + .5) * g, y0 + (j0 - .5) * g), (x0 + (i1 + .5) * g, y0 + (j1 + .5) * g),
                                              (x0 + (i0 - .5) * g, y0 + (j1 + .5) * g)], 0, "pour") for i0, i1, j0, j1 in _runs(b.pours["bottom"][1])]
    near = min(distance(it, f) for it in b.items if "bottom" in it.layers and it.net != "GND" for f in fill)
    assert near >= b.rules["clearance"], near
    assert min(b.edge_gap(f) for f in fill) >= b.rules["edge"] - 1e-6


def crowded(seed):
    rnd = random.Random(seed)
    cmds = [sym("BATTERY", "BT1", volts=5), sym("TERMINAL_2", "J1"), sym("ATMEGA328P", "U1"), sym("OPAMP", "U2"), sym("NMOS", "Q1"), sym("INA169", "U3"), wire("BT1.+", "J1.1"), wire("BT1.-", "J1.2"),
            {"do": "add_label", "net": "GND", "at": [0, 0], "to": "J1.2"}]
    cmds += [wire("J1.1", x) for x in ("U1.VCC", "U1.AVCC", "U2.V+", "U3.V+", "U3.VIN+", "U3.VIN-")] + [wire("J1.2", x) for x in ("U1.GND", "U1.AGND", "U2.V-", "U3.GND", "Q1.S")]
    for i in range(6):
        cmds += [sym("R", f"R{i}"), sym("LED", f"D{i}"), wire(f"U1.PB{i}", f"R{i}.1"), wire(f"R{i}.2", f"D{i}.A"), wire(f"D{i}.K", "J1.2")]
    cmds += [wire("U1.PD2", "Q1.G"), wire("U1.PC0", "U2.OUT"), wire("U2.OUT", "U2.-"), wire("U3.OUT", "U2.+"), sym("R", "R9", ohms=10000), wire("U3.OUT", "R9.1"), wire("R9.2", "J1.2"),
             {"do": "set_board", "size": [80, 60], "holes": [{"at": [4, 4], "d": 3.2}], "pours": [{"net": "GND", "layer": "bottom"}] if seed % 2 else []}, place("U1", 25, 30), place("J1", 10, 49),
             place("U2", 45, 30.13), place("Q1", 45, 12.07), place("U3", 60, 30.4), place("R9", 60, 20)]
    for i in range(6):
        cmds += [place(f"R{i}", 42 + 6 * i, 40 + rnd.random() * 2), place(f"D{i}", 42 + 6 * i, 50 + rnd.random() * 3)]
    return build(*cmds)


def routed(seed):
    d = crowded(seed)
    return d._one({"do": "autoroute"}, 0), messages(d)


def test_autoroute_keeps_its_own_clearance():
    with ProcessPoolExecutor(4) as pool:
        for seed, (out, wrong) in enumerate(pool.map(routed, range(4))):
            assert out == {"unfinished": []} and not wrong, (seed, out, wrong[:3])


def test_regulator_tab_is_a_pad():
    d = build(sym("LDO", "U1"), sym("R", "R1"), {"do": "add_label", "net": "GND", "at": [0, 5], "to": "U1.GND"}, wire("U1.OUT", "R1.1"), {"do": "set_board", "size": [40, 30]}, place("U1", 20, 15))
    assert not messages(d), messages(d)
    d._one(track("GND", [[23.15, 8], [23.15, 22]], w=1.0), 0)
    assert any("U1.OUT" in m and "short" in m for m in messages(d)), messages(d)


def test_nonsense_boards_are_refused():
    d = small()
    setb = lambda **k: {"do": "set_board", **k}
    refuse(d, setb(), setb(size=[-5, 10]), setb(size=[0, 0]), setb(size="big"), setb(outline=[[0, 0], [5, 5]]), setb(outline=[[0, 0], [5, 5], [10, 10]]), setb(holes=[{"at": [1, 1], "d": -1}]),
           setb(holes=[{"d": 1}]), setb(rules={"grid": 0}), setb(rules={"clearance": -1}), setb(rules={"clearance": "wide"}), setb(rules={"via": .3}), setb(pours=[{"net": "GND", "layer": "middle"}]), setb(thickness=0))
    refuse(d, {"do": "add_via", "net": "NOPE", "at": [5, 5]}, track("GND", []), track("GND", [[5, 5]]), track("GND", [[5, 5], [5, 5]]), track("GND", [[5, 5], [6, 5]], w=-1), place("R1", 5, 5, 45),
           {"do": "place_part", "ref": "R1", "at": ["x", 1]}, {"do": "clear_tracks", "net": "NOPE"}, {"do": "autoroute", "widths": {"NOPE": 1}}, {"do": "set_footprint", "ref": "U1", "footprint": "R_0805"})
    d._one(track("GND", [[5, 5], [6, 5]], id="T1"), 0)
    refuse(d, track("GND", [[5, 5], [7, 5]], id="T1"))
    d._one(setb(pours=[{"net": "GMD", "layer": "bottom"}]), 0)
    assert "P08" in {f.rule for f in check(d, ["board"]).warnings}


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t:.1f}s")
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
