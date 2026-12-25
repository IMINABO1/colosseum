"""Named groups of components."""
import tempfile
from pathlib import Path

from atlas import view
from atlas.doc import CommandError, Design
from atlas.mech import commands  # noqa: F401
from atlas.mech.motion import fingerprint


def design():
    d = Design(Path(tempfile.mkdtemp()))
    box = [{"type": "box", "size": [10, 10, 10]}]
    d.apply([{"do": "add_part", "name": "ball", "features": box}, *({"do": "add_component", "part": "ball", "id": i} for i in ("a", "b", "a_2", "b_2", "base"))])
    return d


def refused(d, **cmd):
    was = d.data["rev"]
    try:
        d.apply([cmd])
    except CommandError as e:
        assert d.data["rev"] == was
        return str(e)
    raise AssertionError(f"{cmd} should be refused")


def groups(d):
    return list(view.groups(d.data).items())


def test_group_move_and_break_up():
    d = design()
    print_before = fingerprint(d.data)
    d.apply([{"do": "group", "name": "Bot  1", "members": ["a", "b"]}, {"do": "group", "name": "Bot 2", "members": ["*_2"]}])
    assert groups(d) == [("Bot 1", ["a", "b"]), ("Bot 2", ["a_2", "b_2"])]
    assert fingerprint(d.data) == print_before, "a simulation is still good after grouping"
    d.apply([{"do": "group", "name": "Bot 1", "members": ["b", "a"]}])
    assert groups(d) == [("Bot 1", ["b", "a"]), ("Bot 2", ["a_2", "b_2"])], "a new order, in the same place"
    d.apply([{"do": "group", "name": "Bot 1", "members": ["a_2"]}])
    assert groups(d) == [("Bot 1", ["b", "a", "a_2"]), ("Bot 2", ["b_2"])]
    d.apply([{"do": "arrange_groups", "order": ["Bot 2"]}, {"do": "rename_group", "name": "Bot 1", "to": "First"}])
    assert groups(d) == [("Bot 2", ["b_2"]), ("First", ["b", "a", "a_2"])]
    d.apply([{"do": "group", "name": "All", "members": ["First", "Bot 2"]}])
    assert groups(d) == [("All", ["b", "a", "a_2", "b_2"])], "a group can be named as a member, and an empty one goes"
    d.apply([{"do": "ungroup", "name": "All", "members": ["b"]}, {"do": "delete_component", "id": "a"}])
    assert groups(d) == [("All", ["a_2", "b_2"])]
    d.apply([{"do": "ungroup", "name": "All"}])
    assert "groups" not in d.data["assembly"] and len(d.data["assembly"]["components"]) == 4
    d.undo()
    assert groups(d) == [("All", ["a_2", "b_2"])] and view.groups(Design(d.root).data) == view.groups(d.data)


def test_refusals():
    d = design()
    d.apply([{"do": "group", "name": "One", "members": "a"}, {"do": "group", "name": "Two", "members": ["b"]}])
    assert "no component or group" in refused(d, do="group", name="x", members=["nope"])
    assert "needs a name" in refused(d, do="group", name="  ", members=["a"]) and "which components" in refused(d, do="group", name="x", members=[])
    assert "already the name" in refused(d, do="group", name="base", members=["a"]) and "already a group" in refused(d, do="rename_group", name="One", to="Two")
    assert "isn't in" in refused(d, do="ungroup", name="One", members=["b"])
    refused(d, do="ungroup", name="nope"), refused(d, do="arrange_groups", order=["nope"])


def test_hiding_and_telling_the_assistant():
    d = design()
    d.apply([{"do": "group", "name": "Bot 1", "members": ["a", "b"]}])
    assert view.change(d.root, d.data, hide=["Bot 1"]) == ["a", "b"]
    assert view.change(d.root, d.data, only=["Bot 1"]) == ["a_2", "b_2", "base"]
    said = view.describe(d.data, "Model", ["component:a", "component:b", "component:base"], None, ["a", "b", "base"])
    assert "the whole group Bot 1 (2 components)" in said and "component base" in said and "component a " not in said, said
    assert "Hidden from view: the group Bot 1, base." in said, said
    assert "in the group Bot 1" in view.describe(d.data, "Model", ["component:a"], None, [])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
