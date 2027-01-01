"""The checks that run beside the window: they say the same as in one process, and survive their process ending."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas import checker  # noqa: E402
from atlas.doc import Design  # noqa: E402
from atlas.mech.apart import exploded  # noqa: E402
from atlas.mech.model import Model  # noqa: E402
from atlas.rules import check  # noqa: E402

EXAMPLE = Path(checker.__file__).parent / "examples" / "nightlight"


def test_same_answers_as_in_one_process_and_again_after_it_ends():
    d, c, told = Design(EXAMPLE), checker.Checker(), []
    want = check(d, ("mech", "chip", "code", "sim"))
    try:
        got = c.run(sys.executable, d.data, told.append)
        assert [(f.key, f.severity, f.message) for f in got.findings] == [(f.key, f.severity, f.message) for f in want.findings]
        assert got.ran == want.ran
        far = Model.of(d).exploded()
        got = exploded(**told[0])
        assert set(got) == set(far) and all(max(abs(a - b) for a, b in zip(got[k], far[k])) < 1e-6 for k in far)
        first = c.process
        c.run(sys.executable, d.data, told.append)
        assert c.process is first, "it is kept between checks"
        first.kill()
        first.wait()
        assert c.run(sys.executable, d.data, told.append).ran == want.ran and c.process is not first
    finally:
        c.stop()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
