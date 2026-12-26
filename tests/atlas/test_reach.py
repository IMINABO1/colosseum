"""A 3D view sees far enough that the ground isn't cut off, however wide it is."""
from atlas.view import FAR, NEAR, reach


def test_a_wide_view_sees_further_and_a_close_one_as_before():
    assert reach(73, NEAR, FAR) is None and reach(0, NEAR, FAR) is None
    now = NEAR, FAR
    for far_off in (600, 4384, 26304, 210428, 5e6):
        now = reach(far_off, *now)
        assert 40 * far_off <= now[1] < 80 * far_off and abs(now[1] / now[0] / (FAR / NEAR) - 1) < 1e-9
        assert reach(far_off, *now) is None and reach(far_off * .99, *now) is None, "it settles"
    assert reach(73, *now) == (NEAR, FAR), "and comes back"


def test_limits_set_by_hand_stay():
    for near, far in ((NEAR, 5000), (NEAR, 30000), (1, FAR), (NEAR, FAR * 2), (.01, 1000)):
        assert reach(9000, near, far) is None


def test_blenders_rounding_doesnt_matter():
    assert reach(26304, 1.600000023841858, 320000.0) == (NEAR * 64, FAR * 64)
