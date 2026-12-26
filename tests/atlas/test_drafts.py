import sys
import tempfile
import time

from atlas import drafts, goals, jobs, notebook, runs  # noqa: F401
from atlas.doc import CommandError, Design
from atlas.elec import circuit, spice  # noqa: F401
from atlas.mech import commands  # noqa: F401


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
        return
    raise AssertionError(f"it should refuse, saying {words!r}")


def a_design():
    d = Design(tempfile.mkdtemp())
    d.apply([{"do": "set_param", "name": "wall", "value": 2}, {"do": "set_param", "name": "tall", "value": 30}, {"do": "add_symbol", "ref": "BT1", "type": "SUPPLY", "at": [0, 0], "props": {"volts": 9}}, {"do": "add_symbol", "ref": "R1", "type": "R", "at": [40, 0], "props": {"ohms": 1000}},
             {"do": "connect", "a": "BT1.+", "b": "R1.1"}, {"do": "connect", "a": "BT1.-", "b": "R1.2"}])
    return d


def wall(d):
    d.reload()
    return d.data["params"]["wall"]


def test_the_real_design_stays_until_the_changes_are_brought_over():
    real = a_design()
    drafts.start(real.root, "thin", "see if 1 mm holds")
    assert drafts.current(real.root) == "thin"
    copy = Design(drafts.place(real.root))
    assert wall(copy) == 2
    copy.apply({"do": "set_param", "name": "wall", "value": 1})
    assert wall(real) == 2
    before = real.log()[1]
    said, clash = drafts.bring(real.root, "thin", "assistant")
    assert wall(real) == 1 and said and not clash and drafts.current(real.root) == ""
    assert real.log()[1] == before + 1 and "see if 1 mm holds" in real.log()[0][-1].title
    real.undo()
    assert wall(real) == 2


def test_what_the_person_changed_meanwhile_stays():
    real = a_design()
    copy = Design(drafts.start(real.root, "try"))
    copy.apply([{"do": "set_param", "name": "wall", "value": 1}, {"do": "set_param", "name": "tall", "value": 50}])
    real.apply([{"do": "set_param", "name": "wall", "value": 3}, {"do": "set_param", "name": "wide", "value": 7}])
    _, clash = drafts.bring(real.root, "try", "assistant")
    real.reload()
    assert real.data["params"] == {"wall": 3, "tall": 50, "wide": 7} and clash == ["params wall"]


def test_something_deleted_in_the_copy_is_deleted_in_the_design():
    real = a_design()
    copy = Design(drafts.start(real.root, "less"))
    copy.apply({"do": "delete_symbol", "ref": "R1"})
    drafts.bring(real.root, "less", "assistant")
    real.reload()
    assert "R1" not in real.data["circuit"]["symbols"] and "BT1" in real.data["circuit"]["symbols"]


def test_simulations_go_along_both_ways():
    real = a_design()
    spice.save(real.root, real.data, spice.over_time(circuit.Circuit(real.data), .001))
    root = drafts.start(real.root, "sim")
    copy = Design(root)
    assert [r["run"] for r in runs.every(root)] == [1]
    copy.apply({"do": "set_props", "ref": "R1", "props": {"ohms": 100}})
    spice.save(root, copy.data, spice.over_time(circuit.Circuit(copy.data), .001))
    assert len(runs.every(real.root)) == 1
    drafts.bring(real.root, "sim", "assistant")
    assert [r["run"] for r in runs.every(real.root)] == [1, 2]
    assert abs(abs(runs.reader(real.root, 2).line("I(R1)").y[-1]) - .09) < .001


def test_copies_have_names_and_can_be_dropped():
    real = a_design()
    drafts.start(real.root, "a")
    refused("already", drafts.start, real.root, "a")
    refused("not a valid name", drafts.start, real.root, "../b")
    for bad in ("../..", "nothing", ""):
        refused("no scratch copy", drafts.drop, real.root, bad)
    drafts.drop(real.root, "a")
    assert not drafts.every(real.root) and drafts.current(real.root) == "" and wall(real) == 2


def test_notes_start_the_next_chat():
    tmp_path = tempfile.mkdtemp()
    n = notebook.add(tmp_path, "tried", "0.8 mm walls broke at 12 N", ["wall"], run=3)
    assert notebook.add(tmp_path, "tried", "0.8 mm walls  broke at 12 N") == n
    notebook.add(tmp_path, "wants", "It must fit in a pocket")
    for k in range(40):
        notebook.add(tmp_path, "learned", f"Fact {k}")
    said = notebook.digest(tmp_path)
    assert "fit in a pocket" in said and "Fact 39" in said and "Fact 1 " not in said and "older ones" in said
    notebook.remove(tmp_path, n)
    assert all(x["id"] != n for x in notebook.every(tmp_path))
    refused("kind", notebook.add, tmp_path, "idea", "x")


def test_work_in_the_background_uses_the_design_as_it_was():
    real = a_design()
    n = jobs.start(real.root, "atlas_simulate", {"seconds": .001, "show": ["I(R1)"]}, "Say how much flows", "chat 1", python=sys.executable)
    real.apply({"do": "set_param", "name": "wall", "value": 9})
    out = _wait(real.root, n)
    assert out["state"] == "done", out["said"]
    assert runs.every(real.root) and [j["id"] for j in jobs.news(real.root, "chat 1")] == [n] and not jobs.news(real.root, "chat 2")
    assert "Say how much flows" in jobs.words(out)
    jobs.told(real.root, n)
    assert not jobs.news(real.root, "chat 1")


def _wait(root, n):
    for _ in range(600):
        j = next(j for j in jobs.every(root) if j["id"] == n)
        if j["state"] != "working":
            return j
        time.sleep(.1)
    raise AssertionError("still working")


def test_background_work_that_fails_or_is_stopped_says_so():
    real = a_design()
    a = jobs.start(real.root, "atlas_simulate", {"seconds": -1}, python=sys.executable)
    assert _wait(real.root, a)["state"] == "failed" and _wait(real.root, a)["said"]
    b = jobs.start(real.root, "atlas_simulate", {"seconds": 3000, "show": ["I(R1)"]}, python=sys.executable)
    jobs.stop(real.root, b)
    assert _wait(real.root, b)["state"] in ("stopped", "done")
    refused("can't run in the background", jobs.start, real.root, "atlas_apply", {})


def test_background_work_stays_in_its_copy():
    real = a_design()
    drafts.start(real.root, "side")
    n = jobs.start(real.root, "atlas_simulate", {"seconds": .001}, draft="side", python=sys.executable)
    drafts.use(real.root)
    assert _wait(real.root, n)["state"] == "done"
    assert not runs.every(real.root) and len(runs.every(drafts._folder(real.root) / "side")) == 1
