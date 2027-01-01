"""The rover of doc/closed-loop-robot: its demo from the design to a release, and that nothing about it was accepted just to get through."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "doc" / "closed-loop-robot"
sys.path[:0] = [str(HERE), str(HERE.parent / "robot-learning")]

import rover  # noqa: E402
import task  # noqa: E402

from atlas import episodes, release  # noqa: E402
from atlas.doc import Design  # noqa: E402


def demo(to: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "demo.py"), str(to)], stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=1500)


def test_the_demo_goes_from_a_missed_goal_to_a_release():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        p = demo(Path(t, "rover"))
        assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
        got = json.loads(Path(t, "rover", "result.json").read_text(encoding="utf-8"))
        late, good = got["too_late"], got["corrected"]
        assert [k for k, s in late["goals"].items() if s != "met"] == ["clear"] and set(good["goals"].values()) == {"met"}, got
        # The motors' data and the floor's grip are assumptions, so these are only the numbers of this design, a little widened.
        assert abs(late["travel_mm"] - 1068) < 30 and abs(good["travel_mm"] - 849) < 30, got
        assert [w["id"] for w in got["warnings"]] == ["drives:proven"], "that no real robot has driven must be said"
        d = Design(Path(t, "rover"))
        r = episodes.save(d.root, d, "both", [late["run"], good["run"]], fps=20, worked=task.worked)
        about = json.loads((Path(r["folder"]) / "meta" / "atlas.json").read_text(encoding="utf-8"))["episodes"]
        assert [e["works"] for e in about] == [False, True], "a policy would learn from the drive that came too close to the wall"
        again = demo(Path(t, "rover"))
        assert again.returncode and "isn't empty" in again.stderr, "it must not write over results"


def test_nothing_about_the_bare_rover_was_accepted_by_hand():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        d = Design(Path(t))
        d.apply(rover.commands())
        r = release.review(d)
        assert r["ready"] and not [x for x in r["rows"] if x["state"] != release.PASS], r["rows"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
