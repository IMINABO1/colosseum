"""Blender's physics engine, Bullet, for contacts, friction and joints. The library is built from intern/atlas_physics."""
from __future__ import annotations

import ctypes as C
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = "atlas_physics" + {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
FREE = (1.0, -1.0)      # a range that ends before it starts holds nothing back


class EngineMissing(RuntimeError):
    pass


@lru_cache(1)
def _library():
    here = Path(__file__).resolve()
    spots = [p / FILE for p in here.parents] + [f for p in here.parents for f in (p / "build" / "bin").glob(f"*/{FILE}")]
    path = next((p for p in spots if p.is_file()), None)
    if path is None:
        raise EngineMissing(f"{FILE} isn't there. Build Atlas again with build_atlas.bat.")
    lib, at, i, d = C.CDLL(str(path)), C.c_void_p, C.c_int, C.c_double
    D, N = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float64, np.int32))
    for name, back, args in (("new", at, (d, d)), ("free", None, (at,)), ("pair", None, (at, i, i, d, d)), ("body", i, (at, d, D, D, i, N, N, D, d)), ("joint", i, (at, i, i, D, D, D, D, i)),
                             ("motor", None, (at, i, i, d, d)), ("state", None, (at, D)), ("velocity", None, (at, i, D)), ("step", None, (at, D, d)), ("contacts", i, (at, i, N, D)), ("met", i, (at, i, N))):
        fn = getattr(lib, f"ap_{name}")
        fn.restype, fn.argtypes = back, args
    return lib


def _d(v):
    return np.ascontiguousarray(v, np.float64)


class World:
    """Lengths go in and come out in metres. Inside, `unit` metres count as one, because Bullet works best with things about that size."""

    def __init__(self, unit: float):
        self.lib, self.unit, self.count = _library(), unit, 0
        self.h = self.lib.ap_new(.02 / unit, .02)
        self._who, self._hit = np.zeros(4 * 4096, np.int32), np.zeros(7 * 4096)

    def close(self):
        if self.h:
            self.lib.ap_free(self.h)
            self.h = None

    def _pose(self, p):
        p = np.array(p, float)
        p[:3] /= self.unit
        return p

    def pair(self, a: int, b: int, friction: float, bounce: float):
        self.lib.ap_pair(self.h, a, b, friction, bounce)

    def body(self, mass: float, inertia, pose, hulls: list[np.ndarray], surfaces: list[int]) -> int:
        """mass 0 stays where it is. hulls: the points of each convex piece, about the centre of mass and along the principal axes."""
        self.count += 1
        points = np.vstack(hulls) / self.unit if hulls else np.zeros((1, 3))
        return self.lib.ap_body(self.h, mass, _d(inertia) / self.unit ** 2, self._pose(pose), len(hulls), np.array([len(x) for x in hulls] or [0], np.int32),
                                np.array(surfaces or [0], np.int32), _d(points), .001)

    def joint(self, a: int, b: int, in_a, in_b, ranges: list[tuple[float, float]]) -> int:
        """ranges: how far b may slide along x y z, then turn about them, from a."""
        low, high = _d(ranges).T.copy()
        free = low > high
        low[:3], high[:3] = low[:3] / self.unit, high[:3] / self.unit
        low[free], high[free] = FREE
        return self.lib.ap_joint(self.h, a, b, self._pose(in_a), self._pose(in_b), _d(low), _d(high), 0)

    def motor(self, joint: int, direction: int, speed: float, most: float):
        """Push towards a speed with at most this force or torque. A speed of 0 is friction."""
        slides = direction < 3
        # Bullet's motors run the other way from the position it measures.
        self.lib.ap_motor(self.h, joint, direction, -speed / self.unit if slides else -speed, most / self.unit if slides else most / self.unit ** 2)

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Positions, quaternions (x y z w), velocities and turning speeds."""
        out = np.empty((self.count, 13))
        self.lib.ap_state(self.h, out)
        return out[:, :3] * self.unit, out[:, 3:7].copy(), out[:, 7:10] * self.unit, out[:, 10:].copy()

    def velocity(self, body: int, v, spin):
        self.lib.ap_velocity(self.h, body, _d([*np.array(v, float) / self.unit, *spin]))

    def step(self, force: np.ndarray, torque: np.ndarray, dt: float):
        self.lib.ap_step(self.h, _d(np.hstack([force / self.unit, torque / self.unit ** 2])), dt)

    def met(self) -> list[list[int]]:
        """Pairs of surfaces that have touched so far."""
        n = self.lib.ap_met(self.h, 4096, self._who)
        return self._who[:2 * n].reshape(-1, 2).tolist()

    def contacts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Every spot that pushed over the last step: (body, body, hull, hull), the place, the direction from the second body to the first, and the impulse."""
        n = self.lib.ap_contacts(self.h, 4096, self._who, self._hit)
        hit = self._hit[:7 * n].reshape(-1, 7).copy()
        return self._who[:4 * n].reshape(-1, 4).copy(), hit[:, :3] * self.unit, hit[:, 3:6], hit[:, 6] * self.unit
