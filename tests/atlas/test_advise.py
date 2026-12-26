"""Advice on materials and shapes: the ranking against indices worked out by hand, shapes against the textbook, and the stress in a part against beam theory."""
import math
import sys

import numpy as np
from test_reuse import refused

from atlas import advise, reuse
from atlas.doc import Design
from atlas.mech.model import MATERIALS, Model


def ranked(aim, **k):
    got = advise.materials(aim, most=99, **k)
    return got, [r["material"] for r in got["rows"]], {r["material"]: r["values"] for r in got["rows"]}


def test_a_light_stiff_beam_is_ranked_by_the_root_of_e_over_density():
    got, order, v = ranked("light and stiff beam")
    assert got["load"] == "bend" and got["index"][0][0] == "E^(1/2)/ρ"
    # aluminium: √68.9 / 2.7 = 3.074; steel: √200 / 7.85 = 1.802; titanium: √114 / 4.43 = 2.410
    for name, want in (("aluminium 6061", 3.074), ("steel", 1.802), ("titanium", 2.410)):
        assert abs(v[name][0] - want) < .002, v[name]
    assert order.index("aluminium 6061") < order.index("titanium") < order.index("steel")


def test_the_load_changes_the_index():
    # pulled, E/ρ: aluminium 25.5, titanium 25.7, steel 25.5, all alike. As a panel, E^(1/3)/ρ: 1.518, 1.095, 0.745
    _, _, tie = ranked("light and stiff", load="pull")
    assert np.allclose([tie[k][0] for k in ("aluminium 6061", "titanium", "steel")], [25.52, 25.73, 25.48], atol=.02)
    _, _, panel = ranked("a light stiff panel")
    assert np.allclose([panel[k][0] for k in ("aluminium 6061", "titanium", "steel")], [1.518, 1.095, .745], atol=.002)
    _, _, strong = ranked("light and strong", load="bend")
    assert abs(strong["titanium"][0] - 880 ** (2 / 3) / 4.43) < 1e-3 and abs(strong["steel"][0] - 250 ** (2 / 3) / 7.85) < 1e-3
    got, _, shaft = ranked("light and stiff shaft")
    assert got["load"] == "twist" and abs(shaft["steel"][0] - math.sqrt(200 / 2.6) / 7.85) < .03, "a shaft goes by the shear modulus"


def test_two_wishes_are_the_geometric_mean():
    got, _, v = ranked("light, stiff and strong beam")
    best = [max(x[i] for x in v.values()) for i in range(2)]
    row = next(r for r in got["rows"] if r["material"] == "steel")
    assert abs(row["score"] - math.sqrt(v["steel"][0] / best[0] * v["steel"][1] / best[1])) < 1e-9


def test_plain_aims():
    first = lambda aim: ranked(aim)[1][0]
    assert first("heavy and fast") == "brass"
    assert first("slippery") == "nylon"
    assert first("not slippery") == first("a non-slip foot") == "rubber"
    assert set(ranked("3D-printed")[1]) == {"PETG", "PLA", "ABS", "nylon", "polycarbonate"}
    assert ranked("stiff and cheap")[1][:2] == ["plywood", "steel"]
    assert ranked("clear")[1] and all(MATERIALS[k][3] == "clear" for k in ranked("clear")[1])


def test_heat_leaves_out_what_goes_soft():
    got, order, _ = ranked("takes 100 °C")
    assert got["celsius"] == 100 and {"PLA", "PETG", "ABS", "acrylic"} == set(got["left_out"]) and "nylon" in order
    assert abs(ranked("light at 212 F")[0]["celsius"] - 100) < 1e-9
    assert "PLA" in ranked("light", temperature=20)[1]
    assert set(ranked("3D-printed, takes 100 °C")[1]) == {"nylon", "polycarbonate"}


def test_it_says_what_it_does_not_know():
    refused("say what it should be", advise.materials, "nice")
    refused("no figures for how it conducts", advise.materials, "conducts well")
    refused("load must be one of", advise.materials, "light", load="sideways")
    assert "no figures for water and weather" in advise.in_words(advise.advise("strong and outdoor"))
    said = advise.in_words(advise.advise("light and strong beam"))
    assert "σ^(2/3)/ρ" in said and "rough guesses" in said and "times as stiff" in said


def second_moment(width_at, high, n=200_000):
    """Area and I about the middle of the area, added up over thin layers."""
    y = (np.arange(n) + .5) * high / n
    w = width_at(y) * high / n
    middle = (w * y).sum() / w.sum()
    return w.sum(), (w * (y - middle) ** 2).sum()


def test_hollow_shapes_weigh_the_same_and_gain_what_the_layers_say():
    solid = 100 ** 2 / 12
    for s in advise.shapes("bend", "PETG", area=100, span=200):
        n = s.numbers
        if s.name == "round tube":
            ring = lambda y, r: 2 * np.sqrt(np.clip(r * r - (y - n["D"] / 2) ** 2, 0, None))
            area, I = second_moment(lambda y: ring(y, n["D"] / 2) - ring(y, n["D"] / 2 - n["t"]), n["D"])
        elif s.name == "square tube":
            area, I = second_moment(lambda y: np.where((y < n["t"]) | (y > n["B"] - n["t"]), n["B"], 2 * n["t"]), n["B"])
        elif s.name == "I-beam":
            area, I = second_moment(lambda y: np.where((y < n["t"]) | (y > n["h"] - n["t"]), n["w"], n["t"]), n["h"])
        else:
            assert s.name == "truss"
            area, I = 100, 2 * n["chord"] * (n["h"] / 2) ** 2
        assert abs(area - 100) < .05 and abs(s.stiff - I / solid) < .002 * s.stiff, (s.name, area, I / solid, s.stiff)


def test_ribs_and_sandwich():
    by = {s.name: s for s in advise.shapes("panel", "PETG", area=100)}
    n = by["plate with ribs"].numbers
    area, I = second_moment(lambda y: np.where(y < n["skin"], n["gap"], n["skin"]) / n["gap"], n["skin"] + n["rib"])
    assert abs(area - 10) < .001 and abs(by["plate with ribs"].stiff - I / (10 ** 3 / 12)) < .01
    n = by["sandwich"].numbers
    assert abs(2 * n["skin"] + .15 * n["core"] - 10) < 1e-9, "as heavy as the solid plate"
    # skins alone: 2.5 mm × 2 × (35.83 / 2)² = 1605 mm³ against 83.3 mm³
    assert 1605 / 83.33 < by["sandwich"].stiff < 1.1 * 1605 / 83.33


def test_no_shape_helps_a_pull_or_a_thin_rod():
    assert advise.shapes("pull") == []
    assert advise.shapes("bend", "PETG", area=4, wall=1.2) == []
    refused("area must be", advise.shapes, "bend", "PETG", area=0)
    refused("unknown material", advise.shapes, "bend", "cheese")


def bar(solid, held, push, material="steel", **k):
    return advise.press(solid, material, held, push, **k)


def block(x, y, z):
    from manifold3d import Manifold
    return Manifold.cube([x, y, z], False)


def test_a_cantilever_bends_as_the_formula_says():
    # 100 × 10 × 10 mm steel, 100 N at the tip: P L³ / 3 E I = 100e6 / (3 × 200e3 × 833.3) = 0.2 mm, and shear adds 0.7 %
    got = bar(block(100, 10, 10), [{"box": [[0, 0, 0], [0, 10, 10]]}], [{"box": [[100, 0, 0], [100, 10, 10]], "force": [0, 0, -100]}])
    assert abs(got["bends"] - .2) < .01 and abs(got["gives"] - .2) < .01, got
    # the stress just off the wall, M / Z = 100 N × 95 mm / 166.7 mm³ = 57 MPa, read somewhere in the first bricks
    assert 45 < got["stress"] < 75 and abs(got["margin"] - 250 / got["stress"]) < 1e-6


def test_a_pulled_bar_stretches_by_hookes_law():
    # 100 N on 10 × 10 mm over 100 mm in PETG, E = 1500 MPa: 1 MPa and 100 / 1500 = 0.0667 mm
    got = bar(block(100, 10, 10), [{"box": [[0, 0, 0], [0, 10, 10]], "only": "x"}, {"box": [[0, 0, 0], [0, 0, 0]]}, {"box": [[0, 10, 0], [0, 10, 0]], "only": "z"}], [{"box": [[100, 0, 0], [100, 10, 10]], "force": [100, 0, 0]}], "PETG")
    assert abs(got["gives"] - .0667) < .001 and .95 < got["stress"] < 1.2, got


def test_a_part_that_can_move_away_is_refused():
    refused("nothing stops the part", bar, block(20, 10, 10), [{"box": [[0, 0, 0], [0, 10, 10]], "only": "z"}], [{"box": [[20, 0, 0], [20, 10, 10]], "force": [100, 0, 0]}])
    refused("no material to hold", bar, block(20, 10, 10), [{"box": [[50, 0, 0], [60, 10, 10]]}], [])


def frame(nodes, bars, E, held, load):
    """Bars that are welded together in a plane, by the stiffness method. bars: (from, to, area, I). Gives how far each node moves."""
    K, n = np.zeros((3 * len(nodes),) * 2), 3 * len(nodes)
    for a, b, A, I in bars:
        d = np.subtract(nodes[b], nodes[a])
        L = np.hypot(*d)
        c, s = d / L
        k = np.array([[A * L * L, 0, 0, -A * L * L, 0, 0], [0, 12 * I, 6 * I * L, 0, -12 * I, 6 * I * L], [0, 6 * I * L, 4 * I * L * L, 0, -6 * I * L, 2 * I * L * L]])
        k = np.vstack([k, -k[0], -k[1], [0, 6 * I * L, 2 * I * L * L, 0, -6 * I * L, 4 * I * L * L]]) * E / L ** 3
        T = np.kron(np.eye(2), [[c, s, 0], [-s, c, 0], [0, 0, 1]])
        i = [3 * a, 3 * a + 1, 3 * a + 2, 3 * b, 3 * b + 1, 3 * b + 2]
        K[np.ix_(i, i)] += T.T @ k @ T
    free = [i for i in range(n) if i not in held]
    u = np.zeros(n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], np.array([load.get(i, 0) for i in free], float))
    return u.reshape(-1, 3)


def test_the_truss_beam_agrees_with_a_frame_of_bars():
    e = reuse.entry("truss_beam")
    data, _, n = reuse.fragment(e)
    part = Model.of(Design.from_data(data)).components["beam"]
    held = reuse._fill(next(c for c in e.checks if "load" in c)["load"]["held"], {}, n, True)
    # pushed where the bars meet, half on each side of the middle, so that no bar is bent by it
    got = advise.press(part.mesh, part.material, held, [{"box": [[x - 3, -4, n["high"]], [x + 3, 4, n["high"]]], "force": [0, 0, -25]} for x in (-20, 20)], bricks=9000)
    low, high, h, t = n["bar"] / 2, n["high"] - n["bar"] / 2, n["bar"], n["thick"]
    nodes = [(x, low) for x in (-80, -40, 0, 40, 80)] + [(x, high) for x in (-60, -20, 0, 20, 60)]
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (8, 9), (0, 5), (5, 1), (1, 6), (6, 2), (2, 8), (8, 3), (3, 9), (9, 4)]
    u = frame(nodes, [(a, b, h * t, t * h ** 3 / 12) for a, b in pairs], advise.stuff("PETG").modulus * 1000, {0, 1, 13}, {3 * 6 + 1: -25, 3 * 8 + 1: -25})
    assert abs(got["gives"] / -u[6][1] - 1) < .2, (got["gives"], u[6][1])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            fn()
            print("ok", name, flush=True)
