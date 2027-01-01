"""Setting Atlas up on a new computer, and testing each commit by itself. Nothing here is fetched from the internet: the packages and archives are tiny ones made on the spot."""
import base64
import contextlib
import hashlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import automatic

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("atlas_setup", ROOT / "atlas_deps" / "setup.py")
setup = importlib.util.module_from_spec(spec)
sys.modules["atlas_setup"] = setup
spec.loader.exec_module(setup)


def wheel(folder: Path, name: str, version: str) -> str:
    """A package with one file, as pip takes it. Returns its line in a lock file."""
    f, info = folder / f"{name}-{version}-py3-none-any.whl", f"{name}-{version}.dist-info"
    files = {f"{name}/__init__.py": f"version = {version!r}\n", f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    mark = lambda text: base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
    files[f"{info}/RECORD"] = "".join(f"{k},sha256={mark(v)},{len(v)}\n" for k, v in files.items()) + f"{info}/RECORD,,\n"
    with zipfile.ZipFile(f, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return f"{name}=={version} --hash=sha256:{setup.sha(f)}\n"


def packages(base: Path, lock: str):
    (base / "site.lock").write_text(lock, encoding="utf-8")
    return setup.Packages("Packages", "site", 1e3, 1e3, pip=["--no-index", "--find-links", str(base / "shop")], base=base)


def quietly(*a, **k) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = setup.run(*a, **k)
    return code, out.getvalue()


def refuse(_):
    raise AssertionError("it asked")


@contextlib.contextmanager
def place():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        (Path(t) / "shop").mkdir()
        yield Path(t)


def left_behind(base: Path) -> list[str]:
    return [p.name for p in base.iterdir() if p.name.startswith((".new-", ".old-"))]


def test_packages_come_in_the_versions_of_the_lock_file():
    with place() as base:
        one, two = wheel(base / "shop", "alpha", "1.0"), wheel(base / "shop", "beta_two", "2.0")
        x = packages(base, one + two)
        assert x.missing() == "not here" and quietly([x], False, True)[0] == 1 and not (base / "site").exists(), "looking changes nothing"
        code, said = quietly([x], False, False, ask=lambda q: "")
        assert code == 1 and "Nothing was changed" in said and not (base / "site").exists()
        assert quietly([x], False, False, ask=lambda q: "y")[0] == 0 and x.missing() == ""
        assert (base / "site" / "alpha" / "__init__.py").is_file() and quietly([x], False, False, ask=refuse)[0] == 0
        x = packages(base, wheel(base / "shop", "alpha", "1.1") + two)
        assert x.missing() == "alpha 1.0 instead of 1.1"
        assert quietly([x], True, False, ask=refuse)[0] == 0 and "1.1" in (base / "site" / "alpha" / "__init__.py").read_text() and left_behind(base) == []


def test_a_package_that_was_tampered_with_is_refused_and_the_old_one_stays():
    with place() as base:
        assert quietly([packages(base, wheel(base / "shop", "alpha", "1.0"))], True, False)[0] == 0
        line = wheel(base / "shop", "alpha", "1.1")
        x = packages(base, re.sub(r"[0-9a-f]{64}", "0" * 64, line))
        code, said = quietly([x], True, False)
        assert code == 1 and "FAIL" in said and "1.0" in (base / "site" / "alpha" / "__init__.py").read_text() and left_behind(base) == [], said


def test_an_archive_is_only_taken_with_the_right_file_in_it():
    with place() as base:
        inside = base / "make" / "Top" / "bin"
        inside.mkdir(parents=True)
        (inside / "tool.exe").write_bytes(b"the real one")
        (base / "make" / "Top" / "examples").mkdir()
        (base / "make" / "Top" / "examples" / "one.txt").write_bytes(b"not wanted")
        subprocess.run([Path("C:/Windows/System32/tar.exe"), "--format", "7zip", "-cf", str(base / "shop" / "a.7z"), "-C", str(base / "make"), "Top"], check=True)
        proof = "bin/tool.exe", hashlib.sha256(b"the real one").hexdigest()
        x = lambda packed, parts=("bin",): setup.Archive("Tool", "tool", 1e3, 1e3, (base / "shop" / "a.7z").as_uri(), packed, proof, "Top", parts, base)
        code, said = quietly([x("0" * 64)], True, False)
        assert code == 1 and "isn't the file that was expected" in said and not (base / "tool").exists() and left_behind(base) == [], said
        right = setup.sha(base / "shop" / "a.7z")
        code, said = quietly([x(right, ("bin", "none"))], True, False)
        assert code == 1 and "none" in said and not (base / "tool").exists() and left_behind(base) == [], said
        (base / "shop" / "broken.7z").write_bytes((base / "shop" / "a.7z").read_bytes()[:-20])
        try:
            setup.unpack(base / "shop" / "broken.7z", base, [])
            assert False, "a broken archive was taken"
        except setup.Failed:
            pass
        good = x(right)
        assert quietly([good], True, False)[0] == 0 and good.missing() == "" and [f.name for f in (base / "tool").iterdir()] == ["bin"]
        (base / "tool" / "bin" / "tool.exe").write_bytes(b"older")
        assert good.missing() == "another version is here" and quietly([good], True, False)[0] == 0 and good.missing() == ""
        gone = setup.Archive("Tool", "other", 1e3, 1e3, (base / "shop" / "none.7z").as_uri(), "", ("a", ""), "", (), base)
        assert "couldn't be downloaded" in quietly([gone], True, False)[1]


def test_cmake_opens_what_the_tar_of_an_older_windows_cannot():
    with place() as base:
        inside = base / "make" / "Top" / "bin"
        inside.mkdir(parents=True)
        (inside / "tool.exe").write_bytes(b"the real one")
        (base / "make" / "Top" / "one.txt").write_bytes(b"not wanted")
        subprocess.run([setup.TAR, "--format", "7zip", "-cf", str(base / "a.7z"), "-C", str(base / "make"), "Top"], check=True)
        older, real = base / "tar.cmd", setup.TAR
        older.write_text("@echo tar.exe: LZMA codec is unsupported\n@exit /b 1\n")
        setup.TAR = older
        try:
            (base / "open").mkdir()
            setup.unpack(base / "a.7z", base / "open", ["Top/bin"])
            assert [f.name for f in (base / "open" / "Top").iterdir()] == ["bin"] and (base / "open" / "Top" / "bin" / "tool.exe").read_bytes() == b"the real one"
            try:
                setup.unpack(base / "a.7z", base / "open", ["Top/none"])
                assert False, "a part that isn't in it was not missed"
            except setup.Failed as e:
                assert "Top/none" in str(e)
        finally:
            setup.TAR = real

test_cmake_opens_what_the_tar_of_an_older_windows_cannot.skip = setup.cmake() is None


def test_a_folder_in_use_is_left_as_it_was():
    with place() as base:
        assert quietly([packages(base, wheel(base / "shop", "alpha", "1.0"))], True, False)[0] == 0
        x = packages(base, wheel(base / "shop", "alpha", "1.1"))
        with open(base / "site" / "alpha" / "__init__.py"):
            code, said = quietly([x], True, False)
        assert code == 1 and "Close Colosseum" in said and x.missing() == "alpha 1.0 instead of 1.1", said


def test_the_lock_files_hold_every_package_with_a_version_and_a_hash():
    for lock, wants in (("site", "requirements.txt"), ("yosys", "yosys-requirements.txt")):
        rows = (ROOT / "atlas_deps" / f"{lock}.lock").read_text(encoding="utf-8").splitlines()
        assert rows and all(re.fullmatch(r"[\w.\-]+==\S+ --hash=sha256:[0-9a-f]{64}", r) for r in rows), lock
        have = {r.partition("==")[0].lower().replace("_", "-") for r in rows}
        for w in (ROOT / "atlas_deps" / wants).read_text(encoding="utf-8").split():
            assert w.partition("==")[0].lower().replace("_", "-") in have and ("==" not in w or any(r.startswith(f"{w} ") for r in rows)), w


def test_without_the_app_the_packages_are_the_same_versions():
    lines = lambda name: {r.partition("==")[0]: r for r in (ROOT / "atlas_deps" / f"{name}.lock").read_text(encoding="utf-8").splitlines()}
    site, headless = lines("site"), lines("headless")
    assert all(re.fullmatch(r"[\w.\-]+==\S+ --hash=sha256:[0-9a-f]{64}", r) for r in headless.values())
    assert set(headless) - set(site) == {"cmake", "numpy"}, "numpy comes with Blender's Python, and cmake only compiles"
    assert [k for k in headless if k in site and headless[k] != site[k]] == []


def test_the_engines_are_compiled_again_when_their_source_changes():
    with place() as base:
        source, made = base / "intern" / "atlas_physics" / "a.cc", [base / "build" / "lib" / f for f in setup.ENGINES]
        for f in (source, base / "intern" / "atlas_mcu" / "a.cc", *made):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.touch()
        x, now = setup.Engines(root=base), time.time()
        for f in made:
            os.utime(f, (now + 10, now + 10))
        assert x.missing() == ""
        os.utime(source, (now + 20, now + 20))
        assert x.missing() == "older than their source"
        made[0].unlink()
        assert x.missing() == "not here"


def test_what_is_set_up_without_the_app_is_tried_afterwards():
    from atlas import toolchain
    names = lambda items: {x.name for x in items}
    assert names(setup.HEADLESS) < names(setup.TESTS) and names(setup.ALL) <= names(setup.TESTS)
    assert set(setup.TRIED) < set(toolchain.TRIES)


def test_the_boards_are_the_ones_that_atlas_installs():
    from atlas.elec import kits
    assert setup.AVR == kits.KITS["arduino:avr"].version


@contextlib.contextmanager
def repository():
    """A repository with one test file of its own, that passes or not."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        root, was = Path(t), (automatic.ROOT, automatic.KEPT)
        automatic.ROOT, automatic.KEPT = root, root / "build" / "automatic-tests"
        tests = root / "tests" / "atlas"
        tests.mkdir(parents=True)
        (root / ".gitignore").write_text("/build/\n")
        (tests / "run_all.py").write_bytes((ROOT / "tests" / "atlas" / "run_all.py").read_bytes())

        def commit(body: str) -> str:
            (tests / "test_one.py").write_text(f"def test_it():\n    {body}\n")
            automatic.git("add", "-A")
            automatic.git("-c", "user.name=T", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", "commit", "-qm", body)
            return automatic.git("rev-parse", "HEAD")
        automatic.git("init", "-qb", "atlas")
        try:
            yield commit, tests
        finally:
            automatic.ROOT, automatic.KEPT = was


def test_each_commit_is_tested_once_and_only_as_it_was_committed():
    told, kept = [], (automatic.not_now, automatic.tell)
    automatic.tell = told.append
    try:
        with repository() as (commit, tests), contextlib.redirect_stdout(io.StringIO()):
            due = lambda: automatic.newest("atlas", [], 1, True)
            good = commit("assert True")
            (tests / "test_one.py").write_text("def test_it():\n    assert False, 'not finished'\n")
            automatic.not_now = lambda: "somebody is at the computer"
            assert due() == 0 and automatic.results() == []
            automatic.not_now = lambda: ""
            assert due() == 0 and [(r["commit"], r["passed"]) for r in automatic.results()] == [(good, True)], automatic.results()
            began = automatic.results()[0]["began"]
            assert due() == 0 and automatic.results()[0]["began"] == began and not told, "once is enough"
            bad = commit("assert False, 'broken'")
            assert due() == 1 and [r["commit"] for r in told] == [bad] and told[0]["wrong"] == ["test_it"], told
            assert (automatic.KEPT / bad[:12] / "results.xml").is_file() and "broken" in (automatic.KEPT / bad[:12] / "log.txt").read_text()
            with automatic.only_one():
                commit("assert 1")
                assert due() == 0 and len(automatic.results()) == 2, "two at once would fight for the computer"
    finally:
        automatic.not_now, automatic.tell = kept


def test_what_fails_only_while_the_computer_is_busy_is_no_alarm():
    with repository() as (commit, tests), contextlib.redirect_stdout(io.StringIO()):
        been = tests / "been"
        commit(f"import pathlib; p = pathlib.Path({str(been)!r}); was = p.exists(); p.touch(); assert was")
        assert automatic.newest("atlas", [], 1, False) == 0
        r, = automatic.results()
        assert r["passed"] and r["shaky"] == ["test_it"] and not r["wrong"] and "Passed only when run again" in automatic.line(r), r


def test_windows_is_only_asked_for_by_a_person():
    words = automatic.task("atlas")
    assert words[0] == "schtasks" and len(words[-1]) < 262 and words[-1].endswith("due --branch atlas") and "--headless" in words[-1]
    assert 0 <= automatic.away() < 50 * 86400 and automatic.on_battery() in (True, False)


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            began = time.time()
            try:
                fn()
                print("ok  ", name, round(time.time() - began, 1))
            except Exception as e:
                import traceback
                traceback.print_exc()
                bad += 1
                print("FAIL", name, e)
    sys.exit(bad)
