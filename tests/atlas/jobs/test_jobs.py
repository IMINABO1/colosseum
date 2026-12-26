"""The jobs, their graders and the runner, with scripted assistants in place of a model."""
import asyncio
import contextlib
import io
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "scripts" / "modules"), str(HERE)]
import fakes  # noqa: E402
import run  # noqa: E402
from atlas.doc import Design  # noqa: E402
from atlas.mech import motion  # noqa: E402
from atlas.rules import check  # noqa: E402
from jobs import JOBS, MILLIMETRES, SECONDS, SWING, Skip, amounts, delay_truth, gap_truth, settling  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="atlas_jobs_test_"))
tempfile.tempdir = str(TMP)      # the runner keeps its folders, and these are of no use to anyone
FAKE = f"{HERE / 'fakes.py'}:"


def begin(job) -> tuple[Path, dict] | None:
    root = Path(tempfile.mkdtemp(dir=TMP)) / job.id
    root.mkdir()
    try:
        job.start(root)
    except Skip as e:
        print("   skipped:", e)
        return None
    return root, Design(root).data


def at_once(*calls):
    with ThreadPoolExecutor(len(calls)) as pool:
        return [f.result() for f in [pool.submit(run.run_job, JOBS[job], FAKE + who, **k) for job, who, k in calls]]


def fails(checks) -> list[str]:
    return [c.what for c in checks if not c.ok]


def cli(*args) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = run.main([str(a) for a in args])
    return code, out.getvalue()


def test_every_start_is_valid():
    for job in JOBS.values():
        if (got := begin(job)) and job.id != "pin":        # the microbot is the person's own, with whatever is open in it
            r = check(Design(got[0]))
            assert r.ok and not r.warnings, (job.id, [f.message for f in r.findings])


def test_right_answers_pass_and_wrong_ones_fail():
    for job in JOBS.values():
        for i, do in enumerate((fakes.GOOD[job.id], *fakes.WRONG[job.id])):
            if not (got := begin(job)):
                break
            root, was = got
            bad = fails(run.grade(job, root, do(root), was))
            assert bool(bad) == (i > 0), (job.id, i, bad)


def test_doing_nothing_fails_every_job():
    for job in JOBS.values():
        if got := begin(job):
            assert fails(run.grade(job, got[0], "Done.", got[1])), job.id


def test_a_ruined_design_is_a_failure_and_not_a_crash():
    job = JOBS["switch"]
    root, was = begin(job)
    (root / "design.atlas.json").write_text("{", encoding="utf-8")
    assert fails(run.grade(job, root, "", was)) == ["the result can be graded"]


def test_the_truths_agree_with_the_simulators():
    root, was = begin(JOBS["delay"])
    from atlas.elec import spice
    t, probe = spice.run_time(spice.Circuit(was), .4)
    assert abs(t[(probe.named("OUT")[2] > 3).argmax()] - delay_truth()) < .001
    root, was = begin(JOBS["gap"])
    tr = motion.simulate(was, {}, SWING["seconds"], ["hinge"], drive={"hinge": [[0, 0], [SWING["seconds"], SWING["degrees"]]]})["traces"][0]
    at = min(zip(tr["x"], tr["y"]), key=lambda p: abs(p[0] - SWING["at"]))[1]
    assert abs(at - 30) < .3, at
    assert 15 < gap_truth(was) < 22
    root, was = begin(JOBS["settle"])
    assert settling(was, 22) < .6 * settling(was, 220)


def test_numbers_are_read_with_their_units():
    near = lambda got, want: len(got) == len(want) and all(abs(a - b) < 1e-9 for a, b in zip(got, want))
    assert near(amounts("about **111 ms**, or 0.111 s", SECONDS), [.111, .111])
    assert near(amounts("0.11 seconds, 1,200 µs, 5 V, 3 samples", SECONDS), [.11, .0012])
    assert near(amounts("18.6mm (1.86 cm) at 30 degrees", MILLIMETRES), [18.6, 18.6])


def test_a_whole_run_and_a_comparison():
    a, b = TMP / "a.json", TMP / "b.json"
    code, out = cli("--jobs", "delay,settle", "--provider", FAKE + "Good", "--label", "right", "--out", a, "--repeat", 2, "--parallel", 4)
    assert code == 0 and "4 of 4 passed" in out, out
    got = json.loads(a.read_text(encoding="utf-8"))
    r = next(r for r in got["results"] if r["job"] == "delay")
    assert r["tools"] == {"atlas_apply": 1} and r["said"] == "About 111 ms after you switch it on.", r
    assert (r["label"], r["model"], r["model_name"], r["turns"], r["context_used"], r["ended"], r["errors"]) == ("right", "default", "Script", 2, 1234, "done", []), r
    assert Path(r["atlas_provider"]).resolve() == run.MODULES / "atlas" / "__init__.py"
    code, out = cli("--jobs", "delay,settle", "--provider", FAKE + "Wrong", "--label", "wrong", "--out", b)
    assert code == 1 and "0 of 2 passed" in out and "not so: R1 is the value that settles sooner" in out, out
    table = cli("--compare", a, b)[1].splitlines()
    assert "right" in table[0] and "wrong" in table[0] and [ln.split()[0] for ln in table[2:]] == ["delay", "settle", "all"], table
    assert "2/2" in table[2] and "0/1" in table[2] and "4/4" in table[4] and "0/2" in table[4], table


def test_several_models_are_ranked_by_skill():
    out = TMP / "rank.json"
    code, said = cli("--jobs", "delay,crank", "--models", f"{FAKE}Wrong:default,{FAKE}Good:default", "--out", out, "--parallel", 4)
    rows = said[said.index("model  "):].splitlines()
    assert code == 1 and rows[1].split()[-9:-4] == ["100%", "-", "100%", "100%", "-"] and "0%" in rows[2] and "Good" in rows[1], said
    assert cli("--rank", out)[1].splitlines()[1] == rows[1]


def test_one_that_never_finishes_is_stopped():
    root, _ = begin(JOBS["delay"])
    slow, t0 = fakes.Slow(root), time.time()
    got = asyncio.run(run.drive(slow, "", "default", .5))
    assert got["ended"] == "timeout" and slow.stopped and time.time() - t0 < 5 and got["said"], got
    r = run.run_job(JOBS["delay"], FAKE + "Slow", limit=1)
    assert r["ended"] == "timeout" and r["passed"] is False and all(c["ok"] for c in r["checks"]), r


def test_a_failing_or_missing_assistant_is_told_apart_from_a_wrong_answer():
    r, missing = at_once(("delay", "Broken", {}), ("delay", "Missing", {}))
    assert r["ended"] == "error" and r["passed"] is False and "reached your limit" in r["errors"][0], r
    assert missing["ended"] == "unavailable" and missing["passed"] is None and missing["errors"] == ["It is not installed."], missing


def test_only_atlas_and_reading_are_allowed():
    root, _ = begin(JOBS["delay"])
    got = asyncio.run(run.drive(fakes.Pushy(root), "", "default", 10))
    assert json.loads(got["said"]) == {"mcp__atlas__atlas_get": "allow", "Read": "allow", "Bash": "deny", "Write": "deny", "Edit": "deny", "WebFetch": "deny", "commandExecution": "decline", "fileChange": "decline"}
    assert [x["tool"] for x in got["refused"]] == ["Bash", "Write", "Edit", "WebFetch", "commandExecution", "fileChange"]


def test_another_copy_of_atlas_drives_and_serves():
    old = TMP / "old"
    shutil.copytree(run.MODULES / "atlas", old / "atlas", ignore=shutil.ignore_patterns("libraries", "__pycache__"))
    runs = [(old, job) for job in ("delay", "gap")] + [(None, "delay")]
    for (source, _), r in zip(runs, at_once(*((job, "Caller", {"source": source}) for source, job in runs))):
        place = (source or run.MODULES) / "atlas" / "__init__.py"
        assert Path(r["atlas_provider"]).samefile(place) and Path(r["atlas_server"]).samefile(place), r
        assert r["passed"] and not r["errors"] and sum(r["tools"].values()) == 2, r


if __name__ == "__main__":
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_"):
                fn()
                print("ok", name, flush=True)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
