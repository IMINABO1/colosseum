"""What simulated cameras see: python tests/atlas/test_camera.py"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

import test_motion as given
from test_motion import around, make, put, simulate

from atlas import runs
from atlas.doc import CommandError
from atlas.draw.camera import picture
from atlas.mech import motion

F = 320 / math.tan(math.radians(30))        # pixels per unit of slope, at 60 degrees and 640 wide


def box(name, x, y, z, color=(.7, .7, .7)):
    return {**given.box(name, x, y, z), "color": list(color)}


def reds(img):
    """The rows and columns where the picture is red: first, last, first, last."""
    yy, xx = np.nonzero((img[..., 0] > 2 * img[..., 1]) & (img[..., 0] > .2))
    return (yy.min(), yy.max(), xx.min(), xx.max()) if len(yy) else None


def scene(*more):
    return make(box("cam", 4, 4, 4), box("cube", 10, 10, 10, color=[1, 0, 0]), box("wall", 60, 2, 60, color=[0, 0, 1]), put("cam", ground=True), put("cube", at=[0, 100, 0]), *more)


def near(got, want, by):
    assert abs(got - want) <= by, f"got {got:.5g}, want {want:.5g}"


def test_a_cube_is_as_large_and_where_it_should_be():
    d = scene()
    y0, y1, x0, x1 = reds(picture(d, "cam", [0, 2, 0], [0, 1, 0]))
    side = 10 / 93 * F      # its front is 93 mm from the lens
    near(x1 - x0 + 1, side, 2), near(y1 - y0 + 1, side, 2)
    near((x0 + x1) / 2, 319.5, 1)
    d = make(box("cam", 4, 4, 4), box("cube", 10, 10, 10, color=[1, 0, 0]), put("cam", ground=True), put("cube", at=[20, 100, 15]))
    y0, y1, x0, x1 = reds(picture(d, "cam", [0, 2, 0], [0, 1, 0]))
    assert x0 > 320 and y1 < 240      # right of the middle, and above it
    y0, y1, x0, x1 = reds(picture(d, "cam", [0, 2, 0], [0, 1, 0], up=[1, 0, 0]))
    assert y1 < 240 and x1 < 320      # with the camera on its side, right is up and up is left


def test_what_is_in_front_hides_what_is_behind():
    look = lambda d: reds(picture(d, "cam", [0, 2, 0], [0, 1, 0]))
    assert look(scene(put("wall", at=[0, 120, 0]))) and look(scene(put("wall", at=[0, 50, 0]))) is None
    assert reds(picture(scene(), "cam", [0, -2, 0], [0, -1, 0])) is None
    half = look(scene(put("wall", at=[30, 50, 0])))
    assert half[3] <= 321 and half[2] < 300


def test_a_wall_that_runs_past_the_lens_fills_its_side():
    d = make(box("cam", 4, 4, 4), box("side", 2, 400, 60, color=[1, 0, 0]), put("cam", ground=True), put("side", at=[20, 0, 0]))
    y0, y1, x0, x1 = reds(picture(d, "cam", [0, 2, 0], [0, 1, 0]))
    assert x1 == 639 and y0 == 0
    near(x0, 320 + 19 / 198 * F, 2)


def test_a_falling_camera_sees_the_moment_it_is_asked_for():
    d = make(box("cam", 4, 4, 4), box("cube", 10, 10, 10, color=[1, 0, 0]), put("cam", at=[0, 0, 200]), put("cube", ground=True, at=[0, 100, 0]), around(medium="vacuum", floor=False))
    r = simulate(d.data, d.params, .3, [])
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, ".atlas").mkdir()
        n = motion.save(Path(folder), d.data, r, {"seconds": .3})
        kept = runs.reader(Path(folder), n)
        seen = [reds(picture(d, "cam", [0, 2, 0], [0, 1, 0], angle=160, read=kept, t=t)) for t in (0, .1, .2)]
        high = [float(kept.line("z(cam)").y[np.abs(np.array(kept.more["at"]) - t).argmin()]) for t in (0, .1, .2)]
    f = 320 / math.tan(math.radians(80))
    for (y0, y1, *_), z in zip(seen, high):
        near((y0 + y1) / 2, 239.5 + z / 98 * f, 4)
    assert seen[2][1] < seen[0][1]


def test_what_cannot_be_seen_is_refused_in_words():
    d = scene()
    for bad in (dict(facing=[0, 0, 0]), dict(facing=[0, 1, 0], up=[0, 2, 0]), dict(facing=[0, 1, 0], angle=200)):
        try:
            picture(d, "cam", [0, 0, 0], **bad)
        except CommandError:
            continue
        raise AssertionError(bad)


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and all(w in name for w in sys.argv[1:]):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, str(e)[:300])
    sys.exit(bool(bad))
