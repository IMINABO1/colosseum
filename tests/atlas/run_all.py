"""Runs every test of Atlas, each file in a program of its own and several at once, and ends with 0 only if all of them pass.

    build/bin/5.2/python/bin/python.exe tests/atlas/run_all.py [part of a file's name ...] [--at-once N] [--report results.xml]

It calls each test_ function itself, because some files have no way to run them or list a few too late. It says how many there are, so that one that goes missing is noticed."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

HERE = Path(__file__).resolve().parent
LONGEST = 3600      # s for one file


def one(name: str) -> int:
    """Run the tests of a file here, and print a line of JSON for each."""
    # Programs that a test starts write to 1 as well, and a line of theirs without an end would swallow an answer.
    out = open(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        module = __import__(name)
        found = [(k, fn) for k, fn in vars(module).items() if k.startswith("test_") and callable(fn) and fn.__module__ == name]
    except Exception:
        found, bad = [], traceback.format_exc()
        print(json.dumps({"test": "import", "seconds": 0, "wrong": bad}), file=out, flush=True)
    for k, fn in found:
        if getattr(fn, "skip", False):
            print(json.dumps({"test": k, "seconds": 0, "wrong": "", "skipped": True}), file=out, flush=True)
            continue
        began, wrong = time.time(), ""
        try:
            fn()
        except BaseException:
            wrong = traceback.format_exc()
        print(json.dumps({"test": k, "seconds": round(time.time() - began, 2), "wrong": wrong}), file=out, flush=True)
    return 0


def tried(f: Path) -> tuple[str, list[dict]]:
    """What came of a file. Every test that is written in it must have answered."""
    paths = [HERE.parents[1] / "scripts" / "modules", HERE, HERE / "jobs"]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        p = subprocess.run([sys.executable, __file__, "--one", f.stem], cwd=HERE, env=env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace", timeout=LONGEST)
        said, end = p.stdout, p.stderr[-2000:]
    except subprocess.TimeoutExpired as e:
        said, end = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else e.stdout or "", f"it took more than {LONGEST} s"
    rows = [json.loads(line) for line in said.splitlines() if line.startswith("{")]
    written = re.findall(r"^def (test_\w+)", f.read_text(encoding="utf-8"), re.M)
    rows += [{"test": k, "seconds": 0, "wrong": f"it gave no answer. {end}"} for k in dict.fromkeys(written) if k not in {r["test"] for r in rows}]
    return f.stem, rows


def report(path: str, got: list[tuple[str, list[dict]]]):
    """The results as JUnit XML, which most servers for automated testing can read."""
    out = ['<?xml version="1.0" encoding="utf-8"?>', "<testsuites>"]
    for name, rows in got:
        out.append(f'<testsuite name={quoteattr(name)} tests="{len(rows)}" failures="{sum(bool(r["wrong"]) for r in rows)}">')
        for r in rows:
            wrong = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", r["wrong"])
            out.append(f'<testcase classname={quoteattr(name)} name={quoteattr(r["test"])} time="{r["seconds"]}">' + (f"<failure>{escape(wrong)}</failure>" if wrong else "<skipped/>" if "skipped" in r else "") + "</testcase>")
        out.append("</testsuite>")
    Path(path).write_text("\n".join([*out, "</testsuites>"]), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("only", nargs="*")
    p.add_argument("--at-once", type=int, default=max(1, (os.cpu_count() or 4) // 3))
    p.add_argument("--report")
    p.add_argument("--one")
    a = p.parse_args()
    if a.one:
        return one(a.one)
    files = [f for f in sorted([*HERE.glob("test_*.py"), *(HERE / "jobs").glob("test_*.py")]) if not a.only or any(x in f.stem for x in a.only)]
    began, got = time.time(), []
    with ThreadPoolExecutor(a.at_once) as pool:
        for name, rows in pool.map(tried, files):
            got.append((name, rows))
            bad = [r for r in rows if r["wrong"]]
            print(f"{'FAIL' if bad or not rows else 'ok  '} {name}: {len(rows) - len(bad)} of {len(rows)}, {sum(r['seconds'] for r in rows):.0f} s{f', {n} skipped because a program is missing' if (n := sum('skipped' in r for r in rows)) else ''}", flush=True)
            for r in bad:
                print(f"     {r['test']}: {r['wrong'].strip().splitlines()[-1][:300]}", flush=True)
    if a.report:
        report(a.report, got)
    every, bad = sum(len(rows) for _, rows in got), sum(bool(r["wrong"]) for _, rows in got for r in rows)
    print(f"{every - bad} of {every} tests in {len(files)} files passed{f' ({n} of them skipped)' if (n := sum('skipped' in r for _, rows in got for r in rows)) else ''}, in {time.time() - began:.0f} s")
    return int(bool(bad) or not files or any(not rows for _, rows in got))


if __name__ == "__main__":
    sys.exit(main())
