"""Automatic placement: nothing overlaps, what must stay stays, and the wires get shorter. Overlap and distance are measured here from the pads and outlines, not by the code that places."""
import json
import math
import sys
import time

from test_board import small
from test_layers import pads_of, refused
from test_solve import build, sym, wire

from atlas.doc import CommandError, Design
from atlas.elec import place
from atlas.elec.board import Board
from atlas.elec.circuit import Circuit
from atlas.elec.footprints import footprint
from atlas.rules import check

QUICK = {"processes": 1, "tries": 1, "route": False, "effort": .3}


def courts(d):
    """Each part's outline as a box on the board, from its footprint and its place."""
    out = {}
    for ref, p in d.data["pcb"]["placement"].items():
        x0, y0, x1, y1 = footprint(Board(Circuit(d.data)).footprint_name(ref)).court
        flip, a = -1 if p.get("side") == "bottom" else 1, math.radians(p.get("rot", 0))
        pts = [(p["at"][0] + flip * x * math.cos(a) - y * math.sin(a), p["at"][1] + flip * x * math.sin(a) + y * math.cos(a)) for x, y in ((x0, y0), (x1, y1))]
        out[ref] = p.get("side", "top"), min(q[0] for q in pts), min(q[1] for q in pts), max(q[0] for q in pts), max(q[1] for q in pts)
    return out


def sound(d, w, h, holes=()):
    boxes = courts(d)
    names = list(boxes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (s, x0, y0, x1, y1), (t, u0, v0, u1, v1) = boxes[a], boxes[b]
            assert s != t or min(x1, u1) - max(x0, u0) < .011 or min(y1, v1) - max(y0, v0) < .011, (a, b, boxes[a], boxes[b])
    for k, i in pads_of(d).items():
        x0, y0, x1, y1 = i.box
        assert x0 > .399 and y0 > .399 and x1 < w - .399 and y1 < h - .399, (k, i.box)
    for ref, (_, x0, y0, x1, y1) in boxes.items():
        for (x, y), r in holes:
            assert math.dist((x, y), (min(max(x, x0), x1), min(max(y, y0), y1))) >= r, (ref, "is on a hole")
    assert not [f.message for f in check(d, ["board"]).errors if f.rule in ("P01", "P04", "P06")]


def tree(d):
    """The shortest tree through each net's pads, added up."""
    nets = {}
    for i in pads_of(d).values():
        if i.net:
            nets.setdefault(i.net, []).append(i.center)
    total = 0
    for pts in nets.values():
        got, left = [pts[0]], pts[1:]
        while left:
            r, q = min((math.dist(a, b), b) for a in got for b in left)
            total += r
            got.append(q)
            left.remove(q)
    return total


def applied(d, said):
    for c in said["commands"]:
        d._one(json.loads(json.dumps(c)), 0)
    return d


def test_parts_go_on_an_empty_board():
    d = small()
    old = tree(d)
    d.data["pcb"]["placement"] = {}
    said = place.plan(d.data, **QUICK)
    assert not d.data["pcb"]["placement"], "the design itself doesn't change"
    applied(d, said)
    assert set(d.data["pcb"]["placement"]) == {"J1", "U1", "C1", "R1", "D1", "J2"} and "before" not in said
    sound(d, 42, 32, [((3, 3), 1.6), ((39, 29), 1.6)])
    assert tree(d) < .8 * old and abs(tree(d) - said["after"]["wire_mm"]) < .1, (tree(d), old, said)


def test_the_same_seed_gives_the_same_placement():
    d = small()
    a, b, c = (place.plan(d.data, fresh=True, seed=s, **{**QUICK, "tries": 2, "processes": n})["commands"] for s, n in ((3, 1), (3, 2), (4, 1)))
    assert a == b != c


def test_fixed_parts_and_edges_are_kept():
    d = small()
    was = json.loads(json.dumps(d.data["pcb"]["placement"]))
    applied(d, place.plan(d.data, fixed=["U1"], edge="connectors", fresh=True, **QUICK))
    now = d.data["pcb"]["placement"]
    assert now["U1"] == was["U1"] and now["R1"] != was["R1"]
    sound(d, 42, 32, [((3, 3), 1.6), ((39, 29), 1.6)])
    for ref in ("J1", "J2"):
        _, x0, y0, x1, y1 = courts(d)[ref]
        assert min(x0, y0, 42 - x1, 32 - y1) < 1, (ref, x0, y0, x1, y1)
    turn = math.radians(now["J1"]["rot"])       # the wires go in at -y of the block's footprint
    way = round(math.sin(turn)), round(-math.cos(turn))
    x, y = now["J1"]["at"]
    assert {(-1, 0): x, (1, 0): 42 - x, (0, -1): y, (0, 1): 32 - y}[way] < 8, (way, x, y)


def test_a_capacitor_goes_beside_its_supply_pin():
    d = small()
    applied(d, place.plan(d.data, fresh=True, **{**QUICK, "effort": 1}))
    p = pads_of(d)
    assert place.decouplers(Circuit(d.data), d.data["pcb"]["placement"]) == {"C1": ("C1.1", "C1.2", "U1.V+", "U1.GND")}
    assert math.dist(p["C1.1"].center, p["U1.V+"].center) < 4, (p["C1.1"].center, p["U1.V+"].center)


def test_the_other_side_only_when_asked():
    d = small()
    assert not any("bottom" == s["side"] for s in place.plan(d.data, fresh=True, **QUICK)["commands"][0]["parts"].values())
    applied(d, place.plan(d.data, fresh=True, both_sides=True, **QUICK))
    assert d.data["pcb"]["placement"]["J1"].get("side", "top") == "top", "leads go in from the top"
    sound(d, 42, 32, [((3, 3), 1.6), ((39, 29), 1.6)])
    d = build(*(sym("R", f"R{k}", ohms=100) for k in range(1, 5)), *(wire(f"R{k}.2", f"R{k + 1}.1") for k in range(1, 4)), {"do": "set_board", "size": [4.6, 5]})
    # An 0805's outline is 3.36 x 1.9 mm, so this board holds two on a side.
    try:
        place.plan(d.data, **QUICK)
    except CommandError as e:
        assert "both sides" in str(e) and "no way was found" in str(e), e
    else:
        raise AssertionError("four resistors can't fit on one side")
    applied(d, place.plan(d.data, both_sides=True, **{**QUICK, "tries": 3}))
    sides = [p.get("side", "top") for p in d.data["pcb"]["placement"].values()]
    assert sorted(sides) == ["bottom", "bottom", "top", "top"], sides
    sound(d, 4.6, 5)


def test_an_odd_outline_is_filled_inside():
    d = small()
    d._one({"do": "set_board", "outline": [[0, 0], [46, 0], [46, 14], [20, 14], [20, 34], [0, 34]], "holes": []}, 0)
    applied(d, place.plan(d.data, fresh=True, **QUICK))
    sound(d, 46, 34)
    for ref, (_, x0, y0, x1, y1) in courts(d).items():
        assert x1 < 20.5 or y1 < 14.5, (ref, "is in the missing corner")


def test_a_good_placement_is_never_made_worse():
    d = small()
    best = place.plan(d.data, fresh=True, **QUICK)
    applied(d, best)
    again = place.plan(d.data, **{**QUICK, "effort": .02})
    applied(d, again)
    assert again["after"]["wire_mm"] <= best["after"]["wire_mm"] * 1.05 and again["before"]["wire_mm"] == best["after"]["wire_mm"], again


def test_it_routes_what_it_places():
    d = small()
    said = place.plan(d.data, fresh=True, tries=2, processes=2, effort=.5)
    assert said["after"]["routed_percent"] == 100 and said["after"]["unfinished"] == [], said
    applied(d, said)
    assert d._one({"do": "autoroute"}, 0)["unfinished"] == [] and not Board(Circuit(d.data)).missing()
    assert not [f.message for f in check(d, ["board"]).errors]


def test_what_cannot_be_placed_is_refused():
    d = small()
    for words, how in (("isn't on the board", dict(fixed=["U1"])), ("no symbol", dict(refs=["U9"])), ("set_board", None)):
        data = json.loads(json.dumps(d.data))
        if how is None:
            data["pcb"], how = {}, {}
        elif "fixed" in how:
            del data["pcb"]["placement"]["U1"]
            words = "can't stay fixed"
        try:
            place.plan(Design.from_data(data).data, **QUICK, **how)
        except CommandError as e:
            assert words in str(e), e
        else:
            raise AssertionError(words)
    refused("parts must look like", d, do="place_parts", parts={"U1": [20, 20]})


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
