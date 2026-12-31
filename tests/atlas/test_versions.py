"""Versions: every change is kept, whatever is undone, restored or edited by hand, and the store is real git."""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.doc import CommandError, Design, OldVersion  # noqa: E402
from atlas.mech import commands  # noqa: F401, E402


def fresh() -> Design:
    return Design(tempfile.mkdtemp())


def size(d, mm):
    d.apply({"do": "set_param", "name": "wall", "value": mm}, "assistant", f"wall {mm}")


def notes(d):
    return [v.note for v in d.log()[0]]


def test_every_change_is_a_version():
    d = fresh()
    assert d.log() == ([], 0)
    d.apply({"do": "set_name", "name": "Box"})
    size(d, 2)
    size(d, 3)
    log, now = d.log()
    assert notes(d) == ["set_name", "wall 2", "wall 3"] and now == 3
    assert [v.author for v in log] == ["you", "assistant", "assistant"] and abs(log[-1].time - time.time()) < 5
    assert [d.at(v)["params"] for v in log] == [{}, {"wall": 2}, {"wall": 3}]


def test_restoring_and_undoing_lose_nothing():
    d = fresh()
    for mm in (1, 2, 3):
        size(d, mm)
    assert d.restore(1) == "wall 1" and d.params["wall"] == 1 and d.log()[1] == 4 and len(d.log()[0]) == 4
    assert d.restore(1) is None and len(d.log()[0]) == 4, "already there"
    d.undo()
    assert d.params["wall"] == 3 and d.log()[1] == 3 and len(d.log()[0]) == 4
    d.redo()
    assert d.params["wall"] == 1
    d.undo()
    d.undo()
    assert d.log()[1] == 2
    size(d, 9)
    log, now = d.log()
    assert [d.at(v)["params"]["wall"] for v in log] == [1, 2, 3, 1, 9] and now == 5
    assert log[-1].start == log[1].id, "made from the one it was undone to"
    assert Design(d.root).log() == (log, now), "the same when it is opened again"
    try:
        d.restore(6)
    except CommandError as e:
        assert "1 to 5" in str(e)
    else:
        raise AssertionError


def test_names():
    d = fresh()
    size(d, 1)
    size(d, 2)
    d.rename(1, "  bridge lifts ✓ ")
    assert [v.title for v in d.log()[0]] == ["bridge lifts ✓", "wall 2"] == [v.title for v in Design(d.root).log()[0]]
    d.restore(1)
    assert notes(d)[-1] == "Back to version 1: bridge lifts ✓"
    d.rename(1, "")
    assert d.log()[0][0].title == "wall 1"


def test_a_file_changed_by_hand_is_kept_first():
    d = fresh()
    size(d, 1)
    data = json.loads(d.path.read_text(encoding="utf-8"))
    data["params"]["wall"] = 7
    d.path.write_text(json.dumps(data), encoding="utf-8")
    size(d, 8)
    assert [d.at(v)["params"]["wall"] for v in d.log()[0]] == [1, 7, 8] and notes(d)[1] == "Changed outside Colosseum"


def test_older_designs_bring_their_undo_steps():
    d = fresh()
    for mm in (1, 2, 3, 4):
        size(d, mm)
    d.undo()
    shutil.rmtree(d.root / ".atlas" / "versions")
    (d.root / ".atlas" / "history" / "000001.json").unlink()
    d = Design(d.root)
    log, now = d.log()
    assert [(d.at(v)["params"]["wall"], v.note) for v in log] == [(1, "As it was before"), (2, "wall 2"), (3, "wall 3"), (4, "wall 4")] and now == 3
    size(d, 5)
    assert len(d.log()[0]) == 5


def test_an_old_version_can_only_be_looked_at():
    d = fresh()
    size(d, 1)
    size(d, 2)
    old = OldVersion(d, d.version(1))
    assert old.params["wall"] == 1 and not old.reload()
    for act in (lambda: size(old, 5), old.undo, old.redo, lambda: old.restore(1)):
        try:
            act()
        except CommandError as e:
            assert "version 1" in str(e)
        else:
            raise AssertionError
    assert Design(d.root).params["wall"] == 2


def test_a_damaged_store_never_stops_a_change():
    d = fresh()
    size(d, 1)
    (d.root / ".atlas" / "versions" / "refs" / "heads" / "main").write_text("")
    size(d, 2)
    assert "damaged" in d.unkept and Design(d.root).params["wall"] == 2


def test_two_changes_in_the_same_instant_are_both_kept():
    d = fresh()
    d.apply({"do": "set_param", "name": "none", "value": 0})
    other = Design(d.root)
    then = d.path.stat().st_mtime_ns
    d.apply({"do": "set_param", "name": "one", "value": 1})
    os.utime(d.path, ns=(then, then))
    other.apply({"do": "set_param", "name": "two", "value": 2})
    assert Design(d.root).data["params"] == {"none": 0, "one": 1, "two": 2}


def test_two_at_once():
    root = fresh().root
    size(Design(root), 0)
    work = [threading.Thread(target=lambda k=k: [Design(root).apply({"do": "set_param", "name": f"p{k}", "value": i}, "you", f"{k} {i}") for i in range(8)]) for k in range(3)]
    [t.start() for t in work]
    [t.join() for t in work]
    log, now = Design(root).log()
    assert len(log) == now == 25 and [v.number for v in log] == list(range(1, 26))


def test_git_can_read_it():
    if not shutil.which("git"):
        return print("   git isn't installed, so this was not checked")
    d = fresh()
    for mm in (1, 2, 3):
        size(d, mm)
    d.rename(2, "good one")
    d.undo()
    d.undo()
    size(d, 4)

    def git(*a):
        r = subprocess.run(["git", f"--git-dir={d.root / '.atlas' / 'versions'}", *a], capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr
        return r.stdout + r.stderr
    assert not [w for w in git("fsck", "--strict", "--full").splitlines() if "error" in w or "dangling" in w or "missing" in w], git("fsck", "--strict", "--full")
    assert git("log", "--format=%an %s", "--first-parent").splitlines() == ["assistant wall 4", "assistant wall 1"]
    assert git("log", "--format=%s", "v2", "-1").strip() == "wall 2" and "good one" in git("tag", "-n")
    assert json.loads(git("show", "main:design.atlas.json"))["params"] == {"wall": 4}


def test_the_assistant_can_use_them():
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
    from atlas.agent.providers import atlas_server
    d = fresh()
    d.apply({"do": "set_name", "name": "Box"})
    for mm in (1, 2):
        size(d, mm)
    spec = atlas_server(d.root)

    async def go():
        async with stdio_client(StdioServerParameters(command=spec["command"], args=spec["args"], env={**os.environ, **spec["env"]})) as (r, w), ClientSession(r, w) as s:
            await s.initialize()

            async def ask(tool, **args):
                return "\n".join(c.text for c in (await s.call_tool(tool, args)).content if c.type == "text")
            got = json.loads(await ask("atlas_history", limit=2))
            assert got["now"] == 3 and got["older"] == 1 and [(v["version"], v["by"], v["note"]) for v in got["versions"]] == [(3, "you", "wall 2"), (2, "you", "wall 1")]
            assert json.loads(await ask("atlas_history", search="person"))["versions"] == [] and "good" in await ask("atlas_name_version", version=2, name="good")
            assert "version 2 again: good" in await ask("atlas_restore", version=2) and "already" in await ask("atlas_restore", version=2)
            assert "1 to 4" in await ask("atlas_restore", version=9)
    asyncio.run(go())
    assert Design(d.root).params["wall"] == 1 and len(d.log()[0]) == 4


def test_going_back_and_changing_something_forks_a_thread():
    from atlas.loom import weave
    d = fresh()
    for mm in (1, 2, 3, 4):
        size(d, mm)
    d.restore(2)
    before = weave(*d.log())
    assert len(before.knots) == 4 and before.now is before.at[2] is before.at[5] and before.threads == 1, "going back adds no knot"
    size(d, 20)
    d.restore(2)
    size(d, 30)
    size(d, 31)
    w = weave(*d.log())
    assert w.at[6].parent is w.at[2] and w.at[8].parent is w.at[2] and w.at[9].parent is w.at[8]
    assert [w.at[n].thread for n in (1, 4, 6, 8, 9)] == [0, 0, 1, 2, 2] and w.at[4].lane == 0 and {w.at[6].lane, w.at[9].lane} == {1, -1}
    assert [k.version.number for k in w.knots if k.lived] == [1, 2, 8, 9] and w.now is w.at[9] and w.at[4].tip and not w.at[2].tip
    old = {k.version.id: k.lane for k in w.knots}
    d.restore(9 - 1)
    size(d, 40)
    d.rename(2, "good")
    w = weave(*d.log())
    assert all(old.get(k.version.id, k.lane) == k.lane for k in w.knots), "threads stay where they were"
    assert w.at[2].name == w.at[5].name == "good" and w.at[7].number == 2


def test_threads_side_by_side_never_share_a_line():
    import random
    from atlas.loom import weave
    from atlas.versions import Version
    rnd = random.Random(3)
    for _ in range(60):
        log = [Version(1, "1", "t1", "", "you", 0, "a")]
        for n in range(2, 90):
            log.append(Version(n, str(n), f"t{n}", str(rnd.choice(log[-3:] if rnd.random() < .8 else log).number), "you", n, "a"))
        w = weave(log, 89)
        assert len({(k.lane, k.depth) for k in w.knots}) == len(w.knots)
        assert all(k.depth == k.parent.depth + 1 and k in k.parent.children for k in w.knots[1:])
    assert weave([], 0).knots == [] and weave([], 0).now is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
