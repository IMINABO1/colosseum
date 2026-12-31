"""Packing the app for other people: only what anybody could build again from the source goes out. The app here is a few small files."""
import importlib.util
import subprocess
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

TOP = Path(__file__).resolve().parents[2]
SOURCE = "https://example.org/it"


@contextmanager
def built():
    """A repository with one commit, and an app that was built from it."""
    spec = importlib.util.spec_from_file_location("make_colosseum_zip", TOP / "build_files" / "utils" / "make_colosseum_zip.py")
    z = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(z)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        root = z.ROOT = Path(t)
        files = {"scripts/modules/atlas/a.py": "a = 1\n", "release/license/spdx/GPL-3.0-or-later.txt": "the licence", "lib/windows_x64/one": "", ".gitignore": "/build/\n", **{f"atlas_deps/{f}": f for f in z.DEPS}}
        app = root / "build" / "bin"
        there = {"blender.exe": "", "blender.pdb": "", "makesdna.exe": "", "readme.html": "", "license/license.md": "", "5.2/scripts/modules/atlas/a.py": "a = 1\r\n", "5.2/scripts/modules/atlas/__pycache__/a.pyc": ""}
        for base, some in ((root, files), (app, there)):
            for k, v in some.items():
                (base / k).parent.mkdir(parents=True, exist_ok=True)
                (base / k).write_bytes(v.encode())
        for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=T", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", "commit", "-qm", "one"]):
            subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
        commit = z.git("rev-parse", "HEAD")
        z.built_from = lambda app: commit[:12]
        yield z, root, app, commit


def refused(words, fn):
    try:
        fn()
    except SystemExit as e:
        assert words in str(e), e
        return
    raise AssertionError(f"not refused: {words}")


def test_a_package_has_its_licence_and_says_where_its_source_is():
    with built() as (z, root, app, commit):
        with zipfile.ZipFile(z.pack(app, root / "build" / "out", SOURCE)) as f:
            names = {n.partition("/")[2] for n in f.namelist()}
            about = f.read(f"{f.namelist()[0].partition('/')[0]}/README.txt").decode()
        assert {"COPYING.txt", "license/license.md", "setup_colosseum.bat", "atlas_deps/setup.py", "blender.exe", "5.2/scripts/modules/atlas/a.py"} <= names
        assert not {n for n in names if n.endswith((".pdb", ".pyc")) or n in ("makesdna.exe", "readme.html")}, names
        assert commit in about and SOURCE in about and "GNU General Public License" in about


def test_what_nobody_could_build_again_isnt_packed():
    with built() as (z, root, app, commit):
        pack = lambda source=SOURCE: z.pack(app, root / "build" / "out", source)
        refused("https", lambda: pack("my computer"))
        script, own = app / "5.2/scripts/modules/atlas/a.py", root / "scripts/modules/atlas/a.py"
        script.write_text("a = 2\n")
        refused("aren't as they are in the source", pack)
        script.write_text("a = 1\n")
        (script.parent / "secret.py").write_text("")
        refused("secret.py", pack)
        (script.parent / "secret.py").unlink()
        own.write_bytes(b"a = 2\n")
        refused("aren't committed", pack)
        own.write_bytes(b"a = 1\n")
        (app / "font.ttf").write_bytes(z.LFS + b"/spec/v1")
        refused("placeholders", pack)
        (app / "font.ttf").unlink()
        z.built_from = lambda app: "0" * 12
        refused("Build it again", pack)
        assert not (root / "build" / "out").exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
