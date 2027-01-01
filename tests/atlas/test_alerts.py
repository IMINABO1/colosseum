"""One alert for each cause, told with the change that brought it."""
import json
import tempfile

from atlas import alerts, checker
from atlas.alerts import gather
from atlas.doc import Design
from atlas.mech import commands  # noqa: F401
from atlas.mech.model import Model
from atlas.mech.push import Face
from atlas.rules import Finding, check

PINS = 6


def stand(gap=.5) -> Design:
    """Pegs held this far above a mat, by connectors that don't follow its thickness unless they are on the face itself."""
    d = Design(tempfile.mkdtemp())
    d.apply([{"do": "add_part", "name": "mat", "features": [{"id": "plate", "type": "box", "size": [200, 40, 3]}, *({"id": f"s{i}", "type": "connector", "name": f"s{i}", "origin": [-90 + 30 * i, 0, 3 + gap], "z": [0, 0, 1]} for i in range(PINS))]},
             {"do": "add_part", "name": "peg", "features": [{"id": "body", "type": "cylinder", "d": 8, "h": 20}, {"id": "foot", "type": "connector", "name": "foot", "origin": [0, 0, 0], "z": [0, 0, -1]}]},
             {"do": "add_component", "part": "mat", "id": "mat", "ground": True}, *({"do": "add_component", "part": "peg", "id": f"peg_{i}"} for i in range(PINS)),
             *({"do": "add_joint", "id": f"j{i}", "type": "rigid", "a": f"mat.s{i}", "b": f"peg_{i}.foot"} for i in range(PINS))])
    return d


def looked(d: Design) -> list[Finding]:
    """What the checks beside the window say of the design as it is now."""
    *_, last = checker.answers(d.data, str(d.root), True)
    return [Finding(**f) for f in json.loads(json.dumps(last))["findings"]]


def thick(v) -> dict:
    return {"do": "edit_feature", "part": "mat", "id": "plate", "changes": {"size": [200, 40, v]}}


def test_one_part_in_the_way_is_one_alert_with_its_cause():
    d = stand()
    first = looked(d)
    assert not [f for f in first if f.rule == "M01"], [f.message for f in first]
    d.apply(thick(12), note="plate size z 3 → 12 mm")
    found = looked(d)
    assert sum(f.rule == "M01" for f in found) == PINS
    got = [a for a in gather(found, d.data) if a.worst.rule == "M01"]
    assert len(got) == 1 and got[0].hub == "mat" and got[0].head == f"mat runs into {PINS} other parts" and len(got[0].findings) == PINS and set(got[0].others) == {f"peg_{i}" for i in range(PINS)}
    assert got[0].since["note"] == "plate size z 3 → 12 mm" and got[0].since["rev"] == d.data["rev"] and "your change “plate size z" in alerts.in_words(got[0].since)
    d.apply({"do": "set_param", "name": "x", "value": 1})
    again = [f for f in looked(d) if f.rule == "M01"]
    assert all(f.since["note"] == "plate size z 3 → 12 mm" for f in again), "it stays the change that brought it"
    d.undo()
    d.undo()
    assert not [f for f in looked(d) if f.rule == "M01"]


def test_the_guilty_change_is_found_among_several():
    d = stand()
    looked(d)
    d.apply({"do": "set_param", "name": "x", "value": 1}, note="a")
    d.apply(thick(12), "assistant", "thicker")
    d.apply({"do": "edit_feature", "part": "mat", "id": "plate", "changes": {"size": [210, 40, 12]}}, note="longer")
    d.apply({"do": "set_param", "name": "x", "value": 2}, note="b")
    a = next(a for a in gather(looked(d), d.data) if a.worst.rule == "M01")
    assert (a.since["note"], a.since["author"]) == ("thicker", "assistant") and "the assistant’s change “thicker”" in alerts.in_words(a.since)
    assert d.steps()[-3:] == [a.since["rev"] + k for k in range(3)]


def test_what_was_there_before_isnt_called_new():
    d = stand()
    d.apply(thick(12), note="thicker")
    found = looked(d)
    assert found and all(f.since == {} for f in found) and alerts.in_words({}) == ""
    d.apply({"do": "add_component", "part": "peg", "id": "loose"}, note="another peg")
    got = gather(looked(d), d.data)
    assert [a.since.get("note") for a in got if "loose" in a.parts] and all(a.since.get("note") == "another peg" for a in got if "loose" in a.parts)
    assert got[0].since and not next(a for a in got if a.hub == "mat").since, "the newest first"


def test_the_same_pair_again_and_again():
    data = {"assembly": {"components": {f"{p}_{i}": {"part": p} for p in ("hook", "catch", "lid") for i in range(30)}}}
    hit = lambda a, b, **k: Finding("M05", "Hits something as it moves", f"{a} hits {b}", severity="error", where={"parts": [a, b]}, key=f"M05:{a}+{b}", **k)
    found = [hit(f"hook_{i}", f"catch_{i}") for i in range(30)] + [hit(f"catch_{i}", f"lid_{i}") for i in range(4)] + [hit("hook_0", "lid_9", waived="on purpose"), Finding("M09", "Can't be put together", "no way", severity="error", key="M09:", where={"parts": [f"hook_{i}" for i in range(9)]})]
    got = gather(found, data)
    assert [(a.head, len(a.findings)) for a in got] == [("catch and hook hit each other as things move, in 30 places", 30), ("catch and lid hit each other as things move, in 4 places", 4), ("Can't be put together", 1)]
    assert sum(len(a.findings) for a in got) == len(found) - 1, "nothing is lost"
    assert got[0].as_dict()["alike"] == 30 and "and 29 more like it" in got[0].brief() and got[2].as_dict() == found[-1].as_dict()
    assert len({a.key for a in got}) == 3
    assert alerts.counted(got, "error") == "3 problems in 35 places" and alerts.counted(got[2:], "error") == "1 problem" and alerts.counted(got, "warning") == "0 warnings"


def test_many_parts_are_told_by_their_groups():
    ids = [f"t{i}_{p}" for i in range(9) for p in ("body", "lid", "tag")]
    data = {"assembly": {"components": {"mat": {"part": "mat"}, **{i: {"part": i[3:]} for i in ids}}, "groups": {f"Tile {i}": [f"t{i}_{p}" for p in ("body", "lid", "tag")] for i in range(9)}}}
    hit = lambda which: gather([Finding("M01", "Two parts in the same space", "", severity="error", where={"parts": ["mat", i]}, key=f"M01:{i}+mat") for i in which], data)[0].head
    assert hit(ids) == "mat runs into Tile 0, Tile 1 and 7 more (27 parts)" and hit(ids[:6]) == "mat runs into Tile 0 and Tile 1 (6 parts)"
    assert hit(ids[::3]) == "mat runs into 9 other parts"


def test_each_kind_by_itself():
    data = {"assembly": {"components": {f"lid_{i}": {"part": "lid"} for i in range(5)}}}
    loose = [Finding("M02", "Nothing holds this part", f"lid_{i} is loose", severity="error", where={"parts": [f"lid_{i}"]}, key=f"M02:lid_{i}") for i in range(5)]
    caps = [Finding("E13", "No capacitor", f"U{i}", severity="warning", domain="elec", where={"symbols": [f"U{i}"]}, key=f"E13:U{i}") for i in range(4)]
    got = gather([*caps, *loose], data)
    assert [a.head for a in got] == ["Nothing holds this part: lid, in 5 places", "No capacitor, in 4 places"] and got[1].others == ["U0", "U1", "U2", "U3"]
    assert [a.head for a in gather(caps[:2], data)] == ["No capacitor"] * 2


def test_a_thousand_are_quick():
    import time
    data = {"assembly": {"components": {"mat": {"part": "mat"}, **{f"p{i}": {"part": f"k{i % 8}"} for i in range(4000)}}}}
    found = [Finding("M01", "Two parts in the same space", "", severity="error", where={"parts": ["mat", f"p{i}"]}, key=f"M01:mat+p{i}", measured=i) for i in range(4000)]
    t = time.time()
    got = gather(found, data)
    assert len(got) == 1 and got[0].worst.measured == 3999 and time.time() - t < 1


def test_the_design_is_checked_when_nothing_can_be_kept():
    d = stand()
    (d.root / ".atlas" / "checked_mech.json").write_text("{nonsense", encoding="utf-8")
    assert not [f for f in looked(d) if f.rule == "M01"]
    assert not check(d, ("mech",)).findings or all(f.since == {} for f in check(d, ("mech",)).findings)


# ---- the warning while a face is dragged

def test_a_drag_tells_what_it_would_run_into():
    from atlas.expr import resolve_params
    from atlas.mech.part import build_part
    d = stand()
    m, face = Model.of(d), Face(d.data, "mat", ">Z")

    def built(by, f=face, w=0):
        steps, params = f.moved(f.ways[w], by)
        return build_part({"features": steps}, resolve_params(params))
    hits, whole = m.would_hit("mat", built(4), 60)
    assert set(hits) == {f"peg_{i}" for i in range(PINS)} and whole
    assert m.would_hit("mat", built(-1), 60) == ([], True)
    assert m.would_hit("mat", built(4), 0) == ([], False), "out of time isn't the same as fine"
    on = stand(0)
    assert Model.of(on).would_hit("mat", built(4, Face(on.data, "mat", ">Z")), 60) == ([], True), "what stands on the face goes along"
    side = Face(d.data, "mat", ">X")
    assert m.would_hit("mat", built(5, side), 60) == ([], True)


def test_parts_that_go_along_are_no_collision():
    d = Design(tempfile.mkdtemp())
    d.apply([{"do": "set_param", "name": "t", "value": 3},
             {"do": "add_part", "name": "mat", "features": [{"id": "plate", "type": "box", "size": [60, 40, "=t"]}, {"id": "s", "type": "connector", "name": "s", "origin": [0, 0, "=t"], "z": [0, 0, 1]}]},
             {"do": "add_part", "name": "peg", "features": [{"id": "body", "type": "cylinder", "d": 8, "h": 20}, {"id": "foot", "type": "connector", "name": "foot", "origin": [0, 0, 0], "z": [0, 0, -1]}]},
             {"do": "add_component", "part": "mat", "id": "mat", "ground": True}, {"do": "add_component", "part": "peg", "id": "peg"}, {"do": "add_joint", "type": "rigid", "a": "mat.s", "b": "peg.foot"}])
    from atlas.expr import resolve_params
    from atlas.mech.part import build_part
    b = build_part({"features": d.data["parts"]["mat"]["features"]}, resolve_params({"t": 9}))
    assert Model.of(d).would_hit("mat", b, 60) == ([], True)
