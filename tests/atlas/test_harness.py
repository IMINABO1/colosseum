"""Wires through the model, against lengths and currents worked out by hand."""
import csv
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas import harness, harness_files, rules  # noqa: E402
from atlas import harness_route as hr  # noqa: E402
from atlas.doc import EMPTY, CommandError, Design  # noqa: E402
from atlas.elec import board, circuit  # noqa: E402,F401
from atlas.elec.rules import ampacity_of  # noqa: E402
from atlas.elec.solve import awg_ohm_per_m  # noqa: E402
from atlas.mech import commands  # noqa: E402,F401
from atlas.mech.model import Model, manifold  # noqa: E402

import manifold3d as m3  # noqa: E402

OD = 1.6        # 22 AWG
RB = 3.5 * OD   # its tightest bend along the middle of the wire


def make(*cmds):
    d = Design.from_data(EMPTY)
    do(d, *cmds)
    return d


def do(d, *cmds):
    for i, c in enumerate(cmds):
        d._one(dict(c), i)


def part(name, *features):
    return {"do": "add_part", "name": name, "features": [{"id": f"f{i}", **f} for i, f in enumerate(features)]}


def put(name, **k):
    return {"do": "add_component", "part": name, **k}


def con(name, at, z):
    return {"type": "connector", "name": name, "origin": at, "z": z}


def lamp(amps_ohm=None):
    """A battery and a lamp, wired with W1 and W2."""
    return [{"do": "add_symbol", "type": "BATTERY", "ref": "BT1", "at": [0, 0]}, {"do": "add_symbol", "type": "LAMP", "ref": "LD1", "at": [20, 0]},
            {"do": "connect", "a": "BT1.+", "b": "LD1.1", "id": "W1", "awg": 22}, {"do": "connect", "a": "BT1.-", "b": "LD1.2", "id": "W2", "awg": 22}]


def end(e, component, at=None, **k):
    return {"do": "place_wire_end", "end": e, "component": component, **({"at": at} if at else {}), **k}


def lay(d, *names):
    got = harness.route(d, list(names) or None)
    do(d, *got["commands"])
    return got, harness.Harness(d)


def shape(H, name):
    r = H.run(H.find(name)[0])
    return r, hr.rounded(r.V, r.bend)


def gap(H, pts, r):
    """The least distance from a wire to the solids, by Manifold and not by the router's own sums."""
    v, f = hr.tube(pts, r, 48)
    wire = m3.Manifold(m3.Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)))
    assert wire.volume() > 0, wire.status()
    best = 99.0
    for c in H.model.components.values():
        solid = manifold(c.built.solid).transform(H.travel.rest.mat(c.id))
        best = min(best, wire.min_gap(solid, 99.0))
    return best


def found_by(d, rule):
    rules.all_rules()
    return [f for f in rules.check(d, ["mech"]).findings if f.rule == rule]


# ---- the sums

def test_rounded_corner_length():
    pts, legs, length, rad, turn = hr.rounded([(0, 0, 0), (50, 0, 0), (50, 50, 0)], 10)
    want = 100 - 2 * 10 + math.pi / 2 * 10
    assert abs(length - want) < 1e-9 and abs(rad[1] - 10) < 1e-9 and abs(turn[1] - math.pi / 2) < 1e-9
    assert abs(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() - want) < .03
    assert min(np.linalg.norm(pts - [40, 10, 0], axis=1)) > 9.9


def test_a_corner_without_room_gets_what_fits():
    *_, rad, _ = hr.rounded([(0, 0, 0), (4, 0, 0), (4, 50, 0)], 10)
    assert abs(rad[1] - 4) < 1e-9


def test_distance_to_a_triangle_against_many_points():
    rng = np.random.default_rng(3)
    A, B, T = rng.normal(size=(60, 3)) * 3, rng.normal(size=(60, 3)) * 3, rng.normal(size=(60, 3, 3)) * 2
    got = hr.seg_tri(A, B, T)
    s = np.linspace(0, 1, 161)
    u, v = (x.ravel() for x in np.meshgrid(s, s))
    u, v = u[u + v <= 1], v[u + v <= 1]
    for a, b, t, g in zip(A, B, T, got):
        on = t[0] + u[:, None] * (t[1] - t[0]) + v[:, None] * (t[2] - t[0])
        near = min(np.linalg.norm(on - (a + (b - a) * k), axis=1).min() for k in s)
        assert g <= near + 1e-9 and near - g < .06, (g, near)


def test_inside_a_solid():
    d = make(part("w", {"type": "box", "size": [40, 30, 20], "at": [0, 0, -10]}, {"type": "hole", "face": ">Z", "at": [[3, 2]], "size": 9}), put("w", ground=True))
    P = np.random.default_rng(1).uniform(-22, 22, (300, 3))
    want = (abs(P[:, 0]) < 20) & (abs(P[:, 1]) < 15) & (abs(P[:, 2]) < 10) & (np.hypot(P[:, 0] - 3, P[:, 1] - 2) > 4.5)
    assert (hr.Space(Model.of(d)).inside(P) == want).all() and want.any()


def test_bundle_sizes():
    for n in range(2, 8):
        spots = hr.packing(n, 1.0)
        apart = min(np.linalg.norm(a - b) for i, a in enumerate(spots) for b in spots[i + 1:])
        assert abs(apart - 1) < 1e-9
        assert hr.bundle_d([1.0] * n) <= 2 * max(np.linalg.norm(spots, axis=1)) + 1 + 1e-3
    assert abs(hr.bundle_d([1, 1, 1]) - (1 + 2 / math.sqrt(3))) < 1e-4


# ---- shortest ways

def test_straight():
    d = make(part("post", {"type": "box", "size": [5, 20, 20], "at": [0, 0, -10]}, con("out", [2.5, 0, 0], [1, 0, 0])), put("post", id="a", ground=True), put("post", id="b", ground=True, at=[105, 0, 0], rot=[0, 0, 180]),
             *lamp(), end("BT1", "a", connector="out"), end("LD1", "b", connector="out"))
    got, H = lay(d, "W1")
    assert abs(got["wires"][0]["way_mm"] - 100) < .05, got
    assert got["wires"][0]["cut_mm"] == math.ceil(100 * 1.05 + 5 + 4 + 4)
    assert d.data["circuit"]["wires"]["W1"]["length_mm"] == 118


def block():
    return [part("b", {"type": "box", "size": [20, 200, 20], "at": [0, 0, -10]}), put("b", ground=True), *lamp()]


def test_round_a_box():
    d = make(*block(), {"do": "set_harness", "clearance_mm": 5.2}, end("BT1.+", "b", [-30, 0, 0]), end("LD1.1", "b", [30, 0, 0]))
    got, H = lay(d, "W1")
    rho = 5.2 + OD / 2                              # taut round corners that are 6 mm in radius
    far = math.hypot(20, 10)
    want = 2 * (math.sqrt(far ** 2 - rho ** 2) + rho * (math.atan2(10, 20) + math.asin(rho / far))) + 20
    way = got["wires"][0]["way_mm"]
    assert want * .995 < way < want * 1.01, (way, want)
    r, (pts, *_) = shape(H, "W1")
    assert 5.2 - .1 < gap(H, pts, OD / 2) < 5.6


def test_through_one_hole():
    d = make(part("w", {"type": "box", "size": [4, 300, 300], "at": [0, 0, -150]}, {"type": "hole", "face": ">X", "at": [[20, 10]], "size": 2.2}), put("w", ground=True), *lamp(),
             end("BT1.+", "w", [-30, 0, 0]), end("LD1.1", "w", [30, 0, 0]))
    got, H = lay(d, "W1")
    way = got["wires"][0]["way_mm"]
    assert not [n for n in got["notes"] if "W1" in n], got["notes"]
    side, along = math.hypot(20, 10), 30 - 2.8      # straight until it is clear of the hole, then the tightest bend, then straight to the end

    def rest(t):
        x, y = RB * math.sin(t), RB * (1 - math.cos(t))
        return math.atan2(side - y, along - x) - t, RB * t + math.hypot(along - x, side - y)
    lo, hi = 0.0, 1.5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rest(mid)[0] > 0 else (lo, mid)
    want = 2 * (2.8 + rest(lo)[1])
    assert want * .995 < way < want * 1.01, (way, want)
    r, (pts, *_) = shape(H, "W1")
    assert min(np.linalg.norm(pts - [0, 20, 10], axis=1).min(), 9) < 3.1


def test_too_small_a_hole_is_not_used():
    d = make(part("w", {"type": "box", "size": [4, 60, 60], "at": [0, 0, -30]}, {"type": "hole", "face": ">X", "at": [[0, 0]], "size": 1.5}), put("w", ground=True), *lamp(),
             end("BT1.+", "w", [-20, 0, 0]), end("LD1.1", "w", [20, 0, 0]))
    got, H = lay(d, "W1")
    assert got["wires"][0]["way_mm"] > 2 * math.hypot(18, 30)
    r, (pts, *_) = shape(H, "W1")
    assert gap(H, pts, OD / 2) > .5 - .06


def test_shut_in_is_said():
    d = make(part("w", {"type": "box", "size": [40, 40, 40], "at": [0, 0, -20]}, {"type": "box", "size": [30, 30, 30], "at": [0, 0, -15], "op": "cut"}), put("w", ground=True), *lamp(),
             end("BT1.+", "w", [0, 0, 0]), end("LD1.1", "w", [50, 0, 0]))
    got = harness.route(d, ["W1"])
    assert not got["commands"] and any("BT1.+ is shut in" in n for n in got["notes"]), got["notes"]


def test_the_way_that_is_given():
    d = make(part("w", {"type": "box", "size": [4, 100, 100], "at": [0, 0, -50]}, {"type": "hole", "face": ">X", "at": [[20, 10], [-20, 10]], "size": 6}), put("w", ground=True), *lamp(),
             end("BT1.+", "w", [-30, 5, 0]), end("LD1.1", "w", [30, 5, 0]))
    names = [n for n in Model.of(d).components["w"].built.connectors if n.startswith("f1.")]
    far = next(n for n in names if tuple(Model.of(d).components["w"].built.connectors[n].loc.position)[1] < 0)
    got, H = lay(d, "W1")
    near = got["wires"][0]["way_mm"]
    do(d, {"do": "set_wire_path", "wire": "W1", "through": [f"w.{far}"]})
    got, H = lay(d, "W1")
    r, (pts, *_) = shape(H, "W1")
    assert np.linalg.norm(pts - [0, -20, 10], axis=1).min() < 5 and got["wires"][0]["way_mm"] > near + 5
    do(d, {"do": "set_wire_path", "wire": "W1", "through": [{"component": "w", "at": [-30, 45, 0]}, [30, 45, 0]], "exact": True})
    H = harness.Harness(d)
    want = 40 + 60 + 40 - 2 * (2 - math.pi / 2) * RB
    assert abs(H.longest(H.find("W1")[0])[0] - want) < 1e-6
    assert d.data["circuit"]["wires"]["W1"]["length_mm"] == math.ceil(want * 1.05 + 5 + 8)
    f = found_by(d, "W01")
    assert len(f) == 1 and "W1" in f[0].message and " w " in f[0].message
    assert any("keeps the way" in n for n in harness.route(d, ["W1"])["notes"])


# ---- joints

def flap(limits):
    side = lambda x: [{"type": "box", "size": [60, 30, 5], "at": [x, 0, -5]}, con("h", [0, 0, 2.5], [0, 1, 0])]
    return make(part("base", *side(-30)), part("flap", *side(30)), put("base", ground=True), put("flap"),
                {"do": "add_joint", "a": "base.h", "b": "flap.h", "type": "revolute", "flush": True, "id": "hinge", **({"limits": limits} if limits else {})}, *lamp())


def test_length_over_a_hinge_by_hand():
    d = flap([0, 90])
    do(d, end("BT1.+", "base", [-20, 0, 10]), end("LD1.1", "flap", [20, 0, 10]), {"do": "set_wire_path", "wire": "W1", "through": [], "exact": True})
    H = harness.Harness(d)
    longest, where = H.longest(H.find("W1")[0])
    arm = math.hypot(20, 7.5)                       # from the axis to each end; longest when they are opposite each other
    assert abs(longest - 2 * arm) < 1e-3, (longest, 2 * arm)
    assert abs(where["hinge"] - 2 * math.degrees(math.atan2(7.5, 20))) < .3, where
    assert H.cut(H.find("W1")[0]) == math.ceil(2 * arm * 1.05 + 5 + 8)


def test_a_wire_across_a_hinge_never_pulls_or_cuts():
    for limits in ([-90, 0], [0, 90], [-60, 60]):
        d = flap(limits)
        do(d, end("BT1.+", "base", [-40, 0, 0], out=[0, 0, 1]), end("LD1.1", "flap", [40, 0, 0], out=[0, 0, 1]))
        got, H = lay(d, "W1")
        l = H.find("W1")[0]
        r = H.run(l)
        assert [j.id for j in r.joints] == ["hinge"] and not [n for n in got["notes"] if "W1" in n], got["notes"]
        for v in np.linspace(*limits, 41):
            s = hr.Space(H.model, H.model.posed({"hinge": float(v)}))
            pts, _, length, *_ = hr.rounded(hr.carried(s, H.travel.rest, r.V, r.cids), r.bend)
            assert length <= H.cut(l) - 8, (v, length)
            near = s.along(pts[3:-3], 2)
            assert near.room(pts[3:-4], pts[4:-3], 2.0).min() > OD / 2 - .01, v


def test_a_joint_that_stretches_the_wire_too_far():
    d = flap([0, 90])
    do(d, end("BT1.+", "base", [-20, 0, 10]), end("LD1.1", "flap", [20, 0, 10]), {"do": "set_wire_path", "wire": "W1", "through": [], "exact": True, "length_mm": 49})
    f = found_by(d, "W03")
    assert len(f) == 1 and "hinge" in f[0].message and abs(f[0].measured - 41) < 1e-6 and abs(f[0].limit - 42.7) < .06, [x.message for x in f]
    do(d, {"do": "set_wire_path", "wire": "W1", "through": [], "exact": True, "length_mm": 51})
    assert not found_by(d, "W03")


def test_a_joint_that_goes_round_and_round():
    d = flap(None)
    do(d, end("BT1.+", "base", [-20, 0, 10]), end("LD1.1", "flap", [20, 0, 10]), {"do": "set_wire_path", "wire": "W1", "through": [], "exact": True})
    assert any("wind it up" in f.message for f in found_by(d, "W03"))


def test_a_joint_pushes_a_part_into_the_wire():
    d = flap([-90, 0])
    do(d, end("BT1.+", "base", [-20, 0, 30]), end("LD1.1", "base", [-20, 0, 30.5]), {"do": "set_wire_path", "wire": "W1", "through": [{"component": "base", "at": [20, 0, 30]}], "exact": True})
    f = [x for x in found_by(d, "W01") if "flap" in x.message]
    assert len(f) == 1 and "when hinge is at" in f[0].message, [x.message for x in f]


def test_a_slide():
    d = make(part("rail", {"type": "box", "size": [200, 10, 5], "at": [0, 0, -5]}, con("s", [-50, 0, 0], [1, 0, 0])), part("car", {"type": "box", "size": [10, 10, 5], "at": [0, 0, 2]}, con("s", [0, 0, 0], [1, 0, 0])),
             put("rail", ground=True), put("car"), {"do": "add_joint", "a": "rail.s", "b": "car.s", "type": "slider", "flush": True, "id": "run", "limits": [0, 80]}, *lamp(),
             end("BT1.+", "rail", [-50, 0, 40]), end("LD1.1", "car", [0, 0, 10]), {"do": "set_wire_path", "wire": "W1", "through": [], "exact": True})
    H = harness.Harness(d)
    longest, where = H.longest(H.find("W1")[0])
    assert abs(longest - math.hypot(80, 30)) < 1e-6 and where == {"run": 80.0}


# ---- bundles, currents and bends

def test_wires_between_the_same_two_parts_go_together():
    d = make(part("post", {"type": "box", "size": [5, 20, 20], "at": [0, 0, -10]}), put("post", id="a", ground=True), put("post", id="b", ground=True, at=[105, 0, 0], rot=[0, 0, 180]), *lamp(),
             end("BT1.+", "a", [2.5, 2, 0], out=[1, 0, 0]), end("BT1.-", "a", [2.5, -2, 0], out=[1, 0, 0]), end("LD1.1", "b", [2.5, -2, 0], out=[1, 0, 0]), end("LD1.2", "b", [2.5, 2, 0], out=[1, 0, 0]))
    got, H = lay(d)
    assert {w.get("bundle") for w in got["wires"]} == {"a-b"} and all(100 < w["way_mm"] < 102 for w in got["wires"]), got
    assert not [n for n in got["notes"] if "W" in n[:12]], got["notes"]
    tubes = harness.tubes(d)
    solid = [m3.Manifold(m3.Mesh(t["v"].astype(np.float32), t["f"].astype(np.uint32))) for t in tubes]
    assert all(s.volume() > 0 for s in solid)
    assert all(t["on"] == ["a", "b"] for t in tubes)
    assert (solid[0] ^ solid[1]).volume() < 1.0
    for t, s, w in zip(tubes, solid, got["wires"]):
        area = 10 / 2 * math.sin(2 * math.pi / 10) * (OD / 2) ** 2
        assert abs(s.volume() / (area * w["way_mm"]) - 1) < .02


def test_thin_wire_loses_too_much():
    d = make(part("p", {"type": "box", "size": [5, 5, 5]}), put("p", ground=True), *lamp(), {"do": "set_props", "ref": "LD1", "props": {}},
             end("BT1", "p", [0, 0, 10]), end("LD1", "p", [0, 0, 4010]))
    do(d, *[{"do": "set_wire_path", "wire": w, "through": [], "exact": True} for w in ("W1", "W2")])
    H = harness.Harness(d)
    amps, cut = abs(H.amps["W1"]), 4000 * 1.05 + 5 + 8
    assert H.cut(H.find("W1")[0]) == cut and abs(H.amps["W1"] + H.amps["W2"]) < 1e-9 and amps > .01
    lost = 2 * amps * awg_ohm_per_m(22) * cut / 1000
    volts = H.dc.volts["LD1.1"] - H.dc.volts["LD1.2"]
    share = 100 * lost / volts
    do(d, {"do": "set_rule", "rule": "W04", "limits": {"drop_percent": share * .99}})
    f = found_by(d, "W04")
    assert len(f) == 1 and abs(f[0].measured - share) < .011, (share, [x.message for x in f])
    do(d, {"do": "set_rule", "rule": "W04", "limits": {"drop_percent": share * 1.01}})
    assert not found_by(d, "W04")
    source = H.dc.volts["BT1.+"] - H.dc.volts["BT1.-"]
    assert abs(source - volts - lost) < 1e-6 * source + 1e-6       # the solver sees the same wire


def test_many_wires_in_a_bundle_carry_less():
    lamps = [c for i in range(4) for c in ({"do": "add_symbol", "type": "BATTERY", "ref": f"BT{i}", "at": [0, 20 * i]}, {"do": "add_symbol", "type": "LAMP", "ref": f"LD{i}", "at": [20, 20 * i]},
                                           {"do": "connect", "a": f"BT{i}.+", "b": f"LD{i}.1", "id": f"P{i}", "awg": 22}, {"do": "connect", "a": f"BT{i}.-", "b": f"LD{i}.2", "id": f"N{i}", "awg": 22})]
    d = make(part("p", {"type": "box", "size": [5, 5, 5]}), put("p", id="a", ground=True), put("p", id="b", ground=True, at=[60, 0, 0]), *lamps,
             *[end(f"BT{i}", "a", [0, 0, 12]) for i in range(4)], *[end(f"LD{i}", "b", [0, 0, 12]) for i in range(4)])
    got, H = lay(d)
    assert all(w["bundle"] == "a-b" for w in got["wires"]) and len(got["wires"]) == 8
    amps = abs(H.amps["P0"])
    ctx = rules.Context(d)
    ctx._harness = H
    H.amps.update({k: math.copysign(2.5, v) for k, v in H.amps.items()})
    assert 2.5 < ampacity_of(22) and amps > .1
    f = [x for x in rules.RULES["W04"].fn(ctx) if x.unit == "A"]
    assert len(f) == 8 and all(abs(x.limit - .7 * ampacity_of(22)) < 1e-3 and "8 wires" in x.message for x in f)


def test_a_bend_that_is_too_tight():
    d = make(part("p", {"type": "box", "size": [5, 5, 5]}), put("p", ground=True), *lamp(), end("BT1.+", "p", [0, 0, 20]), end("LD1.1", "p", [3, 0, 23]),
             {"do": "set_wire_path", "wire": "W1", "through": [{"component": "p", "at": [3, 0, 20]}], "exact": True})
    f = found_by(d, "W02")
    assert len(f) == 1 and abs(f[0].measured - (3 - OD / 2)) < .011 and abs(f[0].limit - 3 * OD) < .011, [x.message for x in f]


# ---- ends

def test_ends_on_the_board():
    d = make({"do": "add_symbol", "type": "TERMINAL_2", "ref": "J1", "at": [0, 0]}, {"do": "add_symbol", "type": "HEADER_2", "ref": "J2", "at": [20, 0]}, {"do": "add_symbol", "type": "LAMP", "ref": "LD1", "at": [40, 0]},
             {"do": "connect", "a": "J1.1", "b": "LD1.1", "id": "W1"}, {"do": "connect", "a": "J2.1", "b": "LD1.2", "id": "W2"},
             {"do": "set_board", "size": [60, 40]}, {"do": "place_part", "ref": "J1", "at": [20, 20], "rot": 90}, {"do": "place_part", "ref": "J2", "at": [40, 20], "side": "bottom"},
             {"do": "add_bought_part", "library": "pcb", "name": "brd"}, put("brd", id="main", ground=True, at=[5, 6, 7]))
    H = harness.Harness(d)
    space = H.travel.rest
    for pin, inward in (("J1.1", .2), ("J2.1", .2)):
        p = H.place(pin)
        assert not isinstance(p, str), p
        at, out = space.out_of(p.cid, p.at), space.out_of(p.cid, p.out, True)
        assert space.along([at], 1).room(at[None], at[None], 1.0)[0] < .1, pin
        assert space.inside([at - inward * out])[0] and not space.inside([at + inward * out])[0], pin
        assert hr.leave(space, at, out, 2) < 2.2
    assert H.place("J2.1").out[2] < 0 and "place_wire_end" in H.place("LD1.1") and H.missing.keys() == {"LD1"}
    do(d, {"do": "place_wire_end", "end": "J1.1", "strip_mm": 7, "terminal": "ferrule"})
    assert harness.Harness(d).strip("J1.1") == (7, "ferrule") and not isinstance(harness.Harness(d).place("J1.1"), str)
    f = found_by(d, "W05")
    assert len(f) == 1 and f[0].severity == "warning" and "LD1" in f[0].message
    do(d, put("brd", id="spare", at=[0, 0, 60], ground=True))
    assert "2 times" in harness.Harness(d).place("J1.1")
    do(d, {"do": "set_harness", "board": "spare"})
    assert harness.Harness(d).place("J1.1").cid == "spare"


def test_ends_on_an_arduino():
    d = make({"do": "add_symbol", "type": "ARDUINO_UNO", "ref": "A1", "at": [0, 0]}, {"do": "add_bought_part", "library": "arduino_uno", "name": "uno"}, put("uno", id="uno", ground=True))
    H = harness.Harness(d)
    for pin in ("D13", "D0", "VIN", "A5"):
        p = H.place(f"A1.{pin}")
        down = np.array([p.at - [0, 0, z] for z in (1.0, 5.0)])
        room = H.travel.rest.along(down, 1).room(down, down, 1.0)
        assert not H.travel.rest.inside(down).any() and (abs(room - .5) < .02).all(), (pin, room)       # down the middle of a 1 mm socket


def test_bad_ends_are_refused():
    d = make(part("p", {"type": "box", "size": [5, 5, 5]}, con("wires", [0, 0, 5], [0, 0, 1])), put("p", ground=True), *lamp())
    for c in (end("X9", "p"), end("BT1.x", "p"), end("BT1", "nope"), end("BT1", "p", connector="none"), end("BT1", "p", [0, 0, 1], connector="wires"), {"do": "place_wire_end", "end": "BT1"}, {"do": "place_wire_end", "end": "BT1", "at": [0, 0, 1]},
              {"do": "set_wire_path", "wire": "W9", "through": []}, {"do": "set_wire_path", "wire": "W1", "through": ["p.none"]}, {"do": "set_wire_path", "wire": "BT1", "through": []}, {"do": "bundle_wires", "name": "x", "wires": ["W1"]}, {"do": "set_harness", "board": "p"}):
        try:
            do(d, c)
        except CommandError:
            continue
        raise AssertionError(f"went through: {c}")
    do(d, end("BT1", "p"))
    assert harness.Harness(d).place("BT1.+").cid == "p"


# ---- following changes

def laid():
    d = make(part("post", {"type": "box", "size": [5, 20, 20], "at": [0, 0, -10]}, con("out", [2.5, 0, 0], [1, 0, 0])), put("post", id="a", ground=True), put("post", id="b", ground=True, at=[105, 0, 0], rot=[0, 0, 180]),
             *lamp(), end("BT1", "a", connector="out"), end("LD1", "b", connector="out"))
    lay(d)
    return d


def test_the_way_follows_its_parts():
    d = laid()
    H = harness.Harness(d)
    before = H.longest(H.find("W1")[0])[0]
    do(d, {"do": "move_component", "id": "b", "at": [205, 0, 0]})
    H = harness.Harness(d)
    l = H.find("W1")[0]
    assert abs(H.longest(l)[0] - before - 100) < .5
    assert any("W1" in f.message for f in found_by(d, "W03"))
    got, H = lay(d, "W1")
    assert H.cut(H.find("W1")[0]) == got["wires"][0]["cut_mm"] > 200 and not H.given(H.find("W1")[0])
    assert not any("is cut to" in n for n in got["notes"]) and not found_by(d, "W03"), got["notes"]


def test_renamed_and_deleted():
    d = laid()
    data = d.data
    data["circuit"]["symbols"] = {("SUN" if k == "BT1" else k): v for k, v in data["circuit"]["symbols"].items()}
    for w in data["circuit"]["wires"].values():
        w["from"] = w["from"].replace("BT1.", "SUN.")
    harness.renamed(data, "BT1", "SUN")
    H = harness.Harness(d)
    assert H.run(H.find("W1")[0]) is not None and H.find("W1")[0].a == "SUN.+" and "SUN" in data["wiring"]["harness"]["ends"]
    harness.deleted(data, "LD1")
    assert set(data["wiring"]["harness"]) == {"ends"} and set(data["wiring"]["harness"]["ends"]) == {"SUN"}
    harness.deleted(data, "SUN")
    assert "harness" not in data["wiring"]


def test_a_component_that_is_gone():
    for hook in (True, False):      # even without the hook nothing may break
        d = laid()
        do(d, {"do": "delete_component", "id": "b"})
        if hook:
            harness.gone(d.data, "b")
            assert "LD1" not in d.data["wiring"]["harness"]["ends"] and not d.data["wiring"]["harness"].get("bundles")
        H = harness.Harness(d)
        assert H.run(H.find("W1")[0]) is None and list(H.missing) == ["LD1"] and harness.tubes(d) == []
        assert len(found_by(d, "W05")) == 1
        with tempfile.TemporaryDirectory() as t:
            assert len(harness.files(d, t)) == 4


def test_clearing_gives_the_length_back():
    d = laid()
    do(d, {"do": "set_wire", "wire": "W2", "length_mm": 150})
    got = harness.route(d)
    assert next(w for w in got["wires"] if w["id"] == "W2")["cut_mm"] == 150
    do(d, *got["commands"], {"do": "clear_wire_path"})
    wires = d.data["circuit"]["wires"]
    assert "length_mm" not in wires["W1"] and wires["W2"]["length_mm"] == 150 and set(d.data["wiring"]["harness"]) == {"ends"}


def test_a_stale_way_is_refused():
    d = laid()
    got = harness.route(d)
    do(d, {"do": "disconnect", "wire": "W1"})
    try:
        do(d, *got["commands"])
    except CommandError as e:
        assert "lay the wires again" in str(e)
    else:
        raise AssertionError


# ---- paper

def test_files():
    d = laid()
    with tempfile.TemporaryDirectory() as t:
        out = harness.files(d, t)
        assert [p.name for p in out] == ["harness-cut-list.csv", "harness-connectors.csv", "harness-test.csv", "harness.pdf"]
        rows = {p.name: list(csv.DictReader(p.open(encoding="utf-8-sig"))) for p in out[:3]}
        assert out[3].read_bytes().startswith(b"%PDF") and b"W1" in out[3].read_bytes()
    cut = {r["wire"]: r for r in rows["harness-cut-list.csv"]}
    assert set(cut) == {"W1", "W2"} and cut["W1"]["cut mm"] == str(d.data["circuit"]["wires"]["W1"]["length_mm"]) and cut["W1"]["colour"] == "red" and cut["W2"]["colour"] == "black"
    assert [(r["connector"], r["pin"], r["goes to"]) for r in rows["harness-connectors.csv"]][0] == ("BT1", "+", "LD1.1") and len(rows["harness-connectors.csv"]) == 4
    test = rows["harness-test.csv"]
    stages = [int(r["stage"][0]) for r in test]
    assert stages == sorted(stages) and set(stages) == {1, 2, 3, 4, 5, 6}
    each = next(r for r in test if r["stage"][0] == "2" and "W1" in r["red probe"])
    assert f"{awg_ohm_per_m(22) * float(cut['W1']['cut mm']) / 1000:.3f} ohm" in each["expect"]
    apart = next(r for r in test if r["stage"][0] == "3")
    assert "no beep" in apart["expect"] and "BT1.+" in apart["red probe"] and "BT1.-" in apart["black probe"]


def test_nothing_without_a_harness():
    with tempfile.TemporaryDirectory() as t:
        assert harness.files(make(*lamp()), t) == []
    assert not found_by(make(*lamp()), "W05")


def test_ohms_between_nets():
    r = lambda ref, x, ohms: {"do": "add_symbol", "type": "R", "ref": ref, "at": [x, 0], "props": {"ohms": ohms}}
    d = make(r("R1", 0, 100), r("R2", 20, 200), r("R3", 40, 300), {"do": "connect", "a": "R1.2", "b": "R2.1"}, {"do": "connect", "a": "R2.2", "b": "R3.1"}, {"do": "connect", "a": "R3.2", "b": "R1.1"})
    H = harness.Harness(d)
    n = H.ckt.net_of
    assert abs(harness_files.between(H, n["R1.1"], n["R1.2"]) - 100 * 500 / 600) < 1e-6
    assert harness_files.between(H, n["R1.1"], "elsewhere") == math.inf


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
