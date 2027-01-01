"""Parts that are meant to touch, told apart from parts that are in each other's way."""
import json
import sys
import tempfile

from test_assembly import f, make
from test_elec_limits import refuse
from test_mech_limits import found, turntable

from atlas import alerts, checker, script
from atlas.doc import Design
from atlas.mech import contacts
from atlas.release import review
from atlas.rules import check


def latch(gap=.1, behind=False, arms=1, root=None):
    """Arms that each lie against a stop, and with behind something 20 degrees further on."""
    stop = [f("stop", "box", size=[4, 4, 10], at=[40, -3 - gap, 5])]
    wall = [f("wall", "box", size=[4, 4, 10], at=[36, -20, 5])] if behind else []
    steps = [{"do": "add_part", "name": "base", "features": [f("plate", "box", size=[120, 120, 5]), f("hub", "connector", name="hub", origin=[0, 0, 5], z=[0, 0, 1])]},
             {"do": "add_part", "name": "catch", "features": stop + [f("foot", "connector", name="foot", origin=[0, 0, 5], z=[0, 0, -1])]},
             {"do": "add_part", "name": "arm", "features": [f("bar", "box", size=[50, 2, 5], at=[25, 0, 0]), f("hub", "connector", name="hub", origin=[0, 0, 0], z=[0, 0, -1])]}]
    if behind:
        steps[0]["features"] += wall
    for i in range(arms):
        b, c, a = (f"{x}_{i}" for x in ("base", "catch", "arm"))
        steps += [{"do": "add_component", "part": "base", "id": b, "at": [200 * i, 0, 0], "ground": True}, {"do": "add_component", "part": "catch", "id": c}, {"do": "add_component", "part": "arm", "id": a},
                  {"do": "add_joint", "a": f"{b}.hub", "b": f"{c}.foot", "type": "rigid", "id": f"fix_{i}"}, {"do": "add_joint", "a": f"{b}.hub", "b": f"{a}.hub", "type": "revolute", "id": f"turn_{i}", "limits": [-60, 10]}]
    if root:
        d = Design(root)
        d.apply(steps)
        return d
    return make(*steps)


def hits(d):
    return [x for x in found(d, "M05") if x.severity == "error"]


def say(d, *a, **k):
    d._one({"do": "add_contact", "id": "latch", "a": "arm_0", "b": "catch_0", "why": "it holds the arm", **k}, 0)
    return d


def test_what_touches_already_is_told_apart_from_what_is_in_the_way():
    near, = hits(latch())
    assert near.touching and "0.1 mm apart as they stand" in near.message and "add_contact" in near.fix and near.as_dict()["touching"]
    far, = hits(turntable([0, 90]))
    assert not far.touching and "add_contact" not in far.fix and "touching" not in far.as_dict()


def test_a_contact_that_is_meant_is_no_problem_but_what_is_behind_it_is():
    d = say(latch())
    r = check(d, ["mech"])
    assert not hits(d) and r.met == {"latch": 1}
    assert "1 place as things move" in contacts.in_words(d.data, r.met)[0]
    d = latch(behind=True)
    first, = hits(d)
    assert first.where["parts"] == ["arm_0", "catch_0"]
    behind, = hits(say(d))
    assert set(behind.where["parts"]) == {"arm_0", "base_0"} and abs(behind.measured) > 15 and not behind.touching, "the arm lies on the base, but that isn't what it hits"


def test_it_covers_a_hit_after_moving_only_if_it_is_a_stop():
    d = say(latch(behind=True))
    bar = {"do": "add_contact", "id": "rest", "a": "arm_0", "b": "base_0", "why": "the arm lies on it"}
    d._one(dict(bar), 0)
    assert len(hits(d)) == 1
    d._one({**bar, "stop": True}, 0)
    assert not hits(d) and check(d, ["mech"]).met == {"latch": 1, "rest": 1}


def test_it_counts_for_the_parts_it_names_and_no_others():
    d = say(latch(arms=3))
    assert {x.where["joints"][0] for x in hits(d)} == {"turn_1", "turn_2"}
    d = say(latch(arms=3), a="catch", b="arm", parts=True)
    assert not hits(d) and check(d, ["mech"]).met == {"latch": 3}
    d._one({"do": "remove_contact", "id": "latch"}, 0)
    assert len(hits(d)) == 3 and "contacts" not in d.data["rules"]


def test_being_meant_to_touch_is_no_leave_to_share_space():
    assert found(say(latch(gap=-.5)), "M01")


def test_a_contact_of_what_is_gone_is_said():
    d = say(latch(arms=2))
    d._one({"do": "delete_component", "id": "arm_0"}, 0)
    gone, = [x for x in found(d, "M05") if x.severity == "warning"]
    assert gone.title == "Meant contact of nothing" and "latch" in gone.message


def test_nonsense_is_refused():
    d = latch()
    bar = {"do": "add_contact", "id": "x", "a": "arm_0", "b": "catch_0", "why": "w"}
    refuse(d, {**bar, "why": " "}, {**bar, "a": "arm"}, {**bar, "parts": True}, {**bar, "b": "arm_0"}, {"do": "remove_contact", "id": "x"})


def test_an_alert_says_it_for_all_its_places_at_once():
    d = latch(arms=3)
    a, = [x for x in alerts.gather(check(d, ["mech"]).findings, d.data) if x.worst.rule == "M05"]
    assert len(a.findings) == 3 and "touch already" in a.head, a.head
    said = contacts.to_say(d.data, [x.where["parts"] for x in a.findings], "it holds")
    assert [(c["a"], c["b"], c["parts"]) for c in said] == [("arm", "catch", True)]
    for c in said:
        d._one(c, 0)
    assert not hits(d)
    lone, = [x for x in alerts.gather(hits(latch()), latch().data)]
    assert lone.head == "arm_0 and catch_0 touch already, and press on each other as things move"
    one, = contacts.to_say(latch().data, [["catch_0", "arm_0"]], "it holds")
    assert (one["a"], one["b"]) == ("arm_0", "catch_0") and "parts" not in one


def test_the_app_the_script_and_a_release_know_of_it():
    d = latch(root=tempfile.mkdtemp())
    d.apply({"do": "add_contact", "id": "latch", "a": "arm_0", "b": "catch_0", "why": "it holds the arm"})
    told = json.loads(json.dumps(list(checker.answers(d.data))[-1], default=float))
    assert told["met"] == {"latch": 1}
    assert any("meant to touch" in x for x in review(d)["remarks"])
    text = script.written(d.data)
    assert script.save(d, text.replace("it holds the arm", "it stops the arm"), text) and d.data["rules"]["contacts"]["latch"]["why"] == "it stops the arm"
    try:
        script.save(d, script.written(d.data).replace('b="catch_0", why', 'b="nobody", why'), script.written(d.data))
    except script.ScriptError as e:
        assert "nobody" in str(e)
    else:
        raise AssertionError("the script took a contact with nobody")


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
    sys.exit()
