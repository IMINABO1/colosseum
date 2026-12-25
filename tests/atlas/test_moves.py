"""The movements a design is made for: what the person can adjust, and what that does to the simulation."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import CommandError  # noqa: E402
from atlas.mech import moves  # noqa: E402

DATA = {"assembly": {"components": {"lid": {}, "ball": {}}, "joints": {"left": {"type": "revolute", "limits": [-28, 28]}, "right": {"type": "revolute", "limits": [-60, 60]}, "rail": {"type": "slider"}}}}
ASK = {"seconds": 4, "drive": {"left": [[0, 0], [2, 20]], "right": [[0, 10], [2, -10]]}, "push": [{"on": "lid", "force": [3, 0, 4]}]}


def kept(controls, ask=ASK, name="Raise the bridge"):
    root = Path(tempfile.mkdtemp(prefix="atlas_test_"))
    moves.keep(root, moves.make(DATA, name, controls, ask))
    return root, moves.load(root)[name]


def refused(why, *args, **kw):
    try:
        kept(*args, **kw)
    except CommandError as e:
        assert why in str(e), e
        return
    raise AssertionError(f"accepted {args} {kw}")


def test_a_slider_turns_joints_together_and_stops_at_their_limits():
    _, m = kept([{"label": "How far", "of": ["left", "right"]}])
    c = m["controls"][0]
    assert (c["value"], c["unit"], c["least"]) == (20, "°", 0) and abs(c["most"] - 28) < 1e-9, c
    got = moves.adjusted(m, [10])["drive"]
    assert got == {"left": [[0, 0], [2, 10]], "right": [[0, 10], [2, 0]]}, got
    assert max(v for _, v in moves.adjusted(m, [c["most"]])["drive"]["left"]) <= 28 + 1e-9
    assert moves.adjusted(m, [20])["drive"] == ASK["drive"] and m["ask"]["drive"] == ASK["drive"]


def test_time_and_push():
    _, m = kept([{"label": "How long it takes", "of": "time"}, {"label": "Push", "of": "push", "most": 50}])
    assert [(c["value"], c["most"], c["unit"]) for c in m["controls"]] == [(2, 8, "s"), (5, 50, "N")]
    got = moves.adjusted(m, [4, 10])
    assert got["seconds"] == 8 and got["drive"]["left"] == [[0, 0], [4, 20]] and got["push"][0]["force"] == [6, 0, 8]


def test_the_same_movement_is_not_simulated_again():
    _, m = kept([{"label": "How far", "of": ["left", "right"]}, {"label": "How long it takes", "of": "time"}])
    ran = json.loads(json.dumps({**m["ask"], "release": False, "damage": True, "throw": None}))
    assert moves.same(ran, moves.adjusted(m, [20.0, 2.0]))
    assert moves.same(moves.adjusted(m, [7.3, 3.1]), json.loads(json.dumps(moves.adjusted(m, [7.3, 3.1]))))
    assert not moves.same(ran, moves.adjusted(m, [20.0, 2.1])) and not moves.same(ran, moves.adjusted(m, [19.5, 2.0]))
    assert not moves.same(ran, {**m["ask"], "release": True})


def test_what_cannot_work_is_refused():
    refused("which drive doesn't move", [{"label": "Slide", "of": "rail"}])
    refused("needs a label", [{"of": "left"}])
    refused("nothing for control", [{"label": "Drop", "of": "lift"}])
    refused("at least", [{"label": "How far", "of": "left", "most": 5}])
    refused("up to 40 letters", [], name=" ")


def test_the_last_one_kept_comes_first_and_vanishes_with_its_parts():
    root, m = kept([])
    moves.keep(root, moves.make(DATA, "Open", [], {"drive": {}}))
    moves.keep(root, moves.make(DATA, "Raise the bridge", [], ASK))
    assert list(moves.load(root)) == ["Raise the bridge", "Open"]
    fewer = json.loads(json.dumps(DATA))
    del fewer["assembly"]["joints"]["right"]
    assert moves.usable(DATA, m) and not moves.usable(fewer, m)
    parked = moves.make(DATA, "Drive off", [], {"free": ["right"]})
    assert parked["ask"] == {"free": ["right"]} and moves.usable(DATA, parked) and not moves.usable(fewer, parked)
    moves.forget(root, "Open")
    assert list(moves.load(root)) == ["Raise the bridge"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
