"""A change says what is to be different from the approved release and why. What is under none, or isn't as it was agreed to, has to show."""
import json
import sys
import time
import traceback

from test_release import design, made, rc, refused, stands, with_goal

from atlas import changes, release, units

SLOWER = {"do": "set_props", "ref": "R1", "props": {"ohms": 2200}}


def approved(d, name="A"):
    release.refresh(d)
    to = made(d, name)
    release.decide(to, "approved", "Ben")
    return to


def strict(d):
    """A released filter whose next release takes a change for everything."""
    with_goal(d)
    d.apply({"do": "set_release_needs", "changes": True})
    return approved(d)


def review(d):
    release.refresh(d)
    return release.review(release.frozen(d))


def row(got, id):
    return next(r for r in got["rows"] if r["id"] == id)


def test_the_first_release_needs_no_changes():
    with design(rc()) as d:
        strict(d)
        assert release.about(d.root / "releases" / "A")["change_orders"] == []
        got = review(d)
        assert got["ready"] and row(got, "change:all")["said"] == "Nothing is different"


def test_what_belongs_to_no_change_stops_a_release():
    with design(rc()) as d:
        strict(d)
        d.apply(SLOWER)
        got = review(d)
        assert not got["ready"] and stands(got, "change:all") == "fail"
        assert "R1 props ohms: 1000.0 became 2200.0" in row(got, "change:all")["said"], row(got, "change:all")
        assert "can't be released" in refused(lambda: made(d, "B"))


def test_a_change_lets_through_only_what_was_agreed_to():
    with design(rc()) as d:
        strict(d)
        d.apply(SLOWER)
        n = changes.propose(d.root, "Slower edge", "The next chip rings", "Ada")
        assert n == 1 and list(changes.put(d, n, "Ada", ["R1"])["items"]) == ["circuit > symbols > R1 > props > ohms"]
        got = review(d)
        assert stands(got, "change:all") == "pass" and "Nobody has agreed" in row(got, "change:1")["said"]
        changes.decide(d.root, n, "agreed", "Ben")
        assert review(d)["ready"]
        d.apply({"do": "set_props", "ref": "R1", "props": {"ohms": 3300}})
        got = review(d)
        assert stands(got, "change:all") == "fail" and "R1 props ohms was changed again" in row(got, "change:1")["said"]
        changes.put(d, n, "Ada", ["R1"])
        got = review(d)
        assert stands(got, "change:all") == "pass" and "something else since" in row(got, "change:1")["said"]
        changes.decide(d.root, n, "agreed", "Ben")
        assert review(d)["ready"]


def test_what_was_agreed_to_has_to_be_in_the_design():
    with design(rc()) as d:
        strict(d)
        d.apply(SLOWER)
        n = changes.propose(d.root, "Slower edge", "It rings", "Ada")
        changes.put(d, n, "Ada")
        changes.decide(d.root, n, "agreed", "Ben")
        d.apply({"do": "set_props", "ref": "R1", "props": {"ohms": 1000}})
        got = review(d)
        assert stands(got, "change:all") == "pass" and "is as it was before" in row(got, "change:1")["said"]
        assert changes.put(d, n, "Ada")["items"] == {}
        assert review(d)["ready"], "a change that has nothing in it yet is a plan, which stops nothing"


def test_a_declined_change_covers_nothing():
    with design(rc()) as d:
        strict(d)
        d.apply(SLOWER)
        n = changes.propose(d.root, "Slower edge", "It rings", "Ada")
        changes.put(d, n, "Ada")
        assert "say why" in refused(lambda: changes.decide(d.root, n, "declined", "Ben"))
        changes.decide(d.root, n, "declined", "Ben", "too slow for the bus")
        got = review(d)
        assert stands(got, "change:all") == "fail" and "still in the design" in row(got, "change:1")["said"]
        other = changes.propose(d.root, "Slower, but tested", "It rings", "Ada")
        assert changes.put(d, other, "Ada")["items"], "what is under a declined change can go under another"


def test_one_thing_belongs_to_one_change():
    with design(rc()) as d:
        strict(d)
        d.apply([SLOWER, {"do": "set_param", "name": "most", "value": 7}])
        a, b = (changes.propose(d.root, t, "because", "Ada") for t in ("Edge", "Limit"))
        changes.put(d, a, "Ada", ["R1"])
        assert "under change 1 already" in refused(lambda: changes.put(d, b, "Ada", ["R1"]))
        assert "isn't different" in refused(lambda: changes.put(d, b, "Ada", ["C1"]))
        assert list(changes.put(d, b, "Ada")["items"]) == ["params > most"]
        assert changes.put(d, a, "Ada", ["R1"], out=True)["items"] == {}
        assert len(changes.put(d, b, "Ada")["items"]) == 2


def test_a_release_carries_its_changes_and_proves_them_alone():
    with design(rc()) as d:
        a = strict(d)
        d.apply(SLOWER)
        n, plan = changes.propose(d.root, "Slower edge", "It rings", "Ada"), changes.propose(d.root, "A case", "Dust", "Ada")
        changes.put(d, n, "Ada")
        changes.decide(d.root, n, "agreed", "Ben")
        release.refresh(d)
        b = made(d, "B")
        out = release.about(b)["change_orders"]
        assert [(x["number"], x["state"], x["decided"]["by"]) for x in out] == [(1, "agreed", "Ben")] and "2200" in out[0]["items"][0]
        assert "1: Slower edge" in (b / "release.md").read_text(encoding="utf-8")
        assert changes.released(d.root) == {}, "it waits for approval"
        assert "waits for approval" in refused(lambda: changes.say(d.root, n, "Ada", title="x")), "what somebody reads before approving must not change under them"
        release.decide(b, "approved", "Ben")
        assert changes.released(d.root) == {1: "B"}
        assert "in release B" in refused(lambda: changes.say(d.root, n, "Ada", title="x"))
        assert review(d)["ready"] and not changes.differences(d, changes.basis(d))
        assert release.verify(b) == [] == release.judged_again(b)
        kept = b / "evidence" / "changes.json"
        body = json.loads(kept.read_text(encoding="utf-8"))
        body["changes"][0]["items"] = {}
        kept.write_text(json.dumps(body), encoding="utf-8")
        assert release.verify(b) == ["evidence/changes.json was changed"] and any("belongs to a change" in x for x in release.judged_again(b))
        release.decide(a, "withdrawn", "Ben", "old")
        assert changes.of(d.root, plan)["state"] == "proposed"


def test_changes_are_open_again_when_their_release_is_taken_back():
    with design(rc()) as d:
        strict(d)
        d.apply(SLOWER)
        n = changes.propose(d.root, "Slower edge", "It rings", "Ada")
        changes.put(d, n, "Ada")
        changes.decide(d.root, n, "agreed", "Ben")
        b = approved(d, "B")
        release.decide(b, "withdrawn", "Ben", "it gets hot")
        assert changes.released(d.root) == {} and review(d)["ready"]
        changes.say(d.root, n, "Ada", why="It rings and gets hot")
        assert stands(review(d), "change:1") == "fail"


def test_without_the_rule_changes_only_warn():
    with design(rc()) as d:
        with_goal(d)
        approved(d)
        d.apply(SLOWER)
        got = review(d)
        assert got["ready"] and not [w for w in got["warnings"] if w["id"].startswith("change:")]
        n = changes.propose(d.root, "Slower edge", "It rings", "Ada")
        changes.put(d, n, "Ada")
        got = review(d)
        assert got["ready"] and [w["id"] for w in got["warnings"] if w["id"].startswith("change:")] == ["change:1"]
        b = made(d, "B")
        assert release.about(b)["change_orders"][0]["state"] == "proposed" and "nobody" in (b / "release.md").read_text(encoding="utf-8") and release.judged_again(b) == []


def test_nobody_agrees_to_something_else_than_they_read():
    with design(rc()) as d:
        n = changes.propose(d.root, "Slower edge", "It rings", "Ada")
        seen = changes.mark(changes.of(d.root, n))
        changes.say(d.root, n, "the assistant", built="scrap")
        assert "read it again" in refused(lambda: changes.decide(d.root, n, "agreed", "Ben", seen=seen))
        assert changes.decide(d.root, n, "agreed", "Ben", seen=changes.mark(changes.of(d.root, n)))["state"] == "agreed"
        assert "why it is needed" in refused(lambda: changes.propose(d.root, "x", " ", "Ada")) and "no change 9" in refused(lambda: changes.of(d.root, 9))


def test_the_assistant_cannot_agree():
    from atlas.agent import server
    with design(rc()) as d:
        strict(d)
        d.apply(SLOWER)
        was, server.ROOT = server.ROOT, d.root
        try:
            assert "Change 1" in server.atlas_change("propose", title="Slower edge", why="It rings")
            assert "2200" in server.atlas_change("put", 1, things=["R1"]) and "waits for somebody" in server.atlas_change()
            for word in ("agree", "agreed", "decide", "decline"):
                try:
                    server.atlas_change(word, 1)
                    raise AssertionError(word)
                except Exception as e:
                    assert "do is list" in str(e), e
        finally:
            server.ROOT = was


def two_releases(d, built):
    strict(d)
    units.build(d.root, "SN1", "A", "Ada", parts={"R1": {"lot": "L7"}, "C1": {"lot": "L8"}})
    d.apply(SLOWER)
    n = changes.propose(d.root, "Slower edge", "It rings", "Ada")
    changes.put(d, n, "Ada")
    changes.decide(d.root, n, "agreed", "Ben")
    assert "units already built" in row(review(d), "change:1")["said"]
    changes.say(d.root, n, "Ada", built=built)
    changes.decide(d.root, n, "agreed", "Ben")
    assert units.standing(d.root, "SN1")["ok"]
    return approved(d, "B")


def test_a_unit_has_to_be_brought_up_to_a_change_that_says_so():
    with design(rc()) as d:
        b = two_releases(d, "rework")
        got = units.standing(d.root, "SN1")
        assert not got["ok"] and any("release B" in r["said"] for r in got["rows"] if r["what"].startswith("Change 1"))
        units.bring(d.root, "SN1", "B", "Ada")
        got = units.standing(d.root, "SN1")
        assert got["ok"] and got["release"] == "B" and any("C1" in r["what"] for r in got["rows"]) and not any("R1" in r["what"] for r in got["rows"]), "the lot of the resistor that was replaced counts no more"
        assert "already" in refused(lambda: units.bring(d.root, "SN1", "B", "Ada"))
        release.decide(b, "withdrawn", "Ben", "it gets hot")
        assert not units.standing(d.root, "SN1")["ok"]


def test_a_unit_that_must_not_be_used_stays_so():
    with design(rc()) as d:
        two_releases(d, "scrap")
        assert not units.standing(d.root, "SN1")["ok"] and "must not be used" in refused(lambda: units.bring(d.root, "SN1", "B", "Ada"))


def test_a_unit_may_stay_as_it_is():
    with design(rc()) as d:
        two_releases(d, "keep")
        assert units.standing(d.root, "SN1")["ok"]


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or any(a in name for a in sys.argv[1:])):
            t = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t:.1f}s", flush=True)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e, flush=True)
                traceback.print_exc()
    sys.exit(bool(bad))
