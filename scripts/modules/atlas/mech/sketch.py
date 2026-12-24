"""2D sketch: points and curves held by dimensions and geometric constraints.

Solved by damped least squares. The rank of the constraint Jacobian gives the freedom left (0 = fully
constrained) and which constraints are redundant or contradict each other.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..expr import number

CONSTRAINTS = {
    "horizontal": "2 points or 1 line", "vertical": "2 points or 1 line", "distance": "2 points, or a point and a line; value mm",
    "dx": "2 points; value mm", "dy": "2 points; value mm", "length": "1 line; value mm", "radius": "1 circle or arc; value mm",
    "diameter": "1 circle or arc; value mm", "parallel": "2 lines", "perpendicular": "2 lines", "angle": "2 lines; value degrees",
    "equal": "2 lines or 2 circles", "tangent": "a line and a circle or arc", "coincident": "2 points, or a point and a line or circle",
    "midpoint": "a point and a line", "symmetric": "2 points and a line", "concentric": "2 circles or arcs", "fix": "1 point",
}


@dataclass
class Solved:
    points: dict[str, tuple[float, float]]
    radii: dict[str, float]
    dof: int
    residual: float
    conflicts: list[int]
    redundant: list[int]

    @property
    def ok(self):
        return self.residual < 1e-5


class SketchError(ValueError):
    pass


def solve(sk: dict, params: dict) -> Solved:
    pts, curves = sk.get("points", {}), sk.get("curves", {})
    index, x0 = {}, []
    for k, p in pts.items():
        index[k] = len(x0)
        x0 += [number(p[0], params), number(p[1], params)]
    ridx = {}
    for k, c in curves.items():
        if "circle" in c:
            ridx[k] = len(x0)
            x0.append(number(c.get("r", 1.0), params))
    x0 = np.array(x0, float)
    cons = list(sk.get("constraints", []))
    vals = [number(c["value"], params) if "value" in c else None for c in cons]

    def P(x, k):
        if k not in index:
            raise SketchError(f"no point {k!r}")
        i = index[k]
        return x[i:i + 2]

    def line(x, k):
        c = curves.get(k)
        if not c or "line" not in c:
            raise SketchError(f"{k!r} is not a line")
        return P(x, c["line"][0]), P(x, c["line"][1])

    def round_(x, k):
        c = curves.get(k)
        if c and "circle" in c:
            return P(x, c["circle"][0]), x[ridx[k]]
        if c and "arc" in c:
            m, s = P(x, c["arc"][0]), P(x, c["arc"][1])
            return m, math.hypot(*(s - m))
        raise SketchError(f"{k!r} is not a circle or arc")

    def off_line(p, a, b):
        d = b - a
        return (d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / max(math.hypot(*d), 1e-9)

    def unit(a, b):
        d = b - a
        return d / max(math.hypot(*d), 1e-9)

    def residual(c, v, x):
        t, of = c["type"], c["of"]
        is_pt = [k in index for k in of]
        if t in ("horizontal", "vertical"):
            a, b = (P(x, of[0]), P(x, of[1])) if is_pt[0] else line(x, of[0])
            return [a[1] - b[1]] if t == "horizontal" else [a[0] - b[0]]
        if t == "distance":
            if all(is_pt):
                return [math.hypot(*(P(x, of[1]) - P(x, of[0]))) - v]
            p, l = (of[0], of[1]) if is_pt[0] else (of[1], of[0])
            return [abs(off_line(P(x, p), *line(x, l))) - v]
        if t in ("dx", "dy"):
            return [(P(x, of[1]) - P(x, of[0]))[1 if t == "dy" else 0] - v]
        if t == "length":
            a, b = line(x, of[0])
            return [math.hypot(*(b - a)) - v]
        if t in ("radius", "diameter"):
            return [round_(x, of[0])[1] - v / (2 if t == "diameter" else 1)]
        if t in ("parallel", "perpendicular", "angle"):
            u, w = unit(*line(x, of[0])), unit(*line(x, of[1]))
            cr, dt = u[0] * w[1] - u[1] * w[0], u @ w
            if t == "parallel":
                return [cr * 10]
            if t == "perpendicular":
                return [dt * 10]
            d = math.atan2(cr, dt) - math.radians(v)
            return [math.atan2(math.sin(d), math.cos(d)) * 10]
        if t == "equal":
            if "line" in curves.get(of[0], {}):
                (a, b), (p, q) = line(x, of[0]), line(x, of[1])
                return [math.hypot(*(b - a)) - math.hypot(*(q - p))]
            return [round_(x, of[0])[1] - round_(x, of[1])[1]]
        if t == "tangent":
            l, r = (of[0], of[1]) if "line" in curves.get(of[0], {}) else (of[1], of[0])
            m, rad = round_(x, r)
            return [abs(off_line(m, *line(x, l))) - rad]
        if t == "coincident":
            if all(is_pt):
                return list(P(x, of[0]) - P(x, of[1]))
            p, k = (of[0], of[1]) if is_pt[0] else (of[1], of[0])
            if "line" in curves.get(k, {}):
                return [off_line(P(x, p), *line(x, k))]
            m, r = round_(x, k)
            return [math.hypot(*(P(x, p) - m)) - r]
        if t == "midpoint":
            a, b = line(x, of[1])
            return list(P(x, of[0]) - (a + b) / 2)
        if t == "symmetric":
            a, b = line(x, of[2])
            p, q = P(x, of[0]), P(x, of[1])
            return [off_line((p + q) / 2, a, b), (q - p) @ unit(a, b)]
        if t == "concentric":
            return list(round_(x, of[0])[0] - round_(x, of[1])[0])
        if t == "fix":
            return list(P(x, of[0]) - x0[index[of[0]]:index[of[0]] + 2])
        raise SketchError(f"unknown constraint {t!r}; use {', '.join(CONSTRAINTS)}")

    arcs = [(c["arc"]) for c in curves.values() if "arc" in c]

    def F(x):
        rows, owner = [], []
        for i, (c, v) in enumerate(zip(cons, vals)):
            r = residual(c, v, x)
            rows += r
            owner += [i] * len(r)
        for m, s, e in arcs:
            rows.append(math.hypot(*(P(x, s) - P(x, m))) - math.hypot(*(P(x, e) - P(x, m))))
            owner.append(-1)
        return np.array(rows, float), owner

    def jac(x, f0):
        J = np.zeros((len(f0), len(x)))
        for i in range(len(x)):
            h = 1e-6 * max(1, abs(x[i]))
            y = x.copy()
            y[i] += h
            z = x.copy()
            z[i] -= h
            J[:, i] = (F(y)[0] - F(z)[0]) / (2 * h)
        return J

    x = x0.copy()
    f, owner = F(x)
    lam = 1e-3
    for _ in range(100):
        if not len(f) or np.max(np.abs(f)) < 1e-10:
            break
        J = jac(x, f)
        step = np.linalg.lstsq(np.vstack([J, math.sqrt(lam) * np.eye(len(x))]), np.concatenate([-f, np.zeros(len(x))]), rcond=None)[0]
        f2, _ = F(x + step)
        if f2 @ f2 < f @ f:
            x, f, lam = x + step, f2, max(lam / 5, 1e-12)
        else:
            lam *= 8
            if lam > 1e8:
                break
    redundant, conflicts, rank = [], [], 0
    if len(f):
        J = jac(x, f)
        basis = np.zeros((0, len(x)))
        for i, row in enumerate(J):
            r = row - basis.T @ (basis @ row) if len(basis) else row
            r = r - basis.T @ (basis @ r) if len(basis) else r
            n = np.linalg.norm(r)
            if n > 1e-6 * max(1, np.linalg.norm(row)):
                basis = np.vstack([basis, r / n])
            elif owner[i] >= 0:
                (redundant if abs(f[i]) < 1e-5 else conflicts).append(owner[i])
        rank = len(basis)
        conflicts += [owner[i] for i in range(len(f)) if abs(f[i]) > 1e-5 and owner[i] >= 0]
    return Solved({k: (float(x[i]), float(x[i + 1])) for k, i in index.items()}, {k: abs(float(x[i])) for k, i in ridx.items()},
                  len(x) - rank, float(np.max(np.abs(f), initial=0)), sorted(set(conflicts)), sorted(set(redundant) - set(conflicts)))
