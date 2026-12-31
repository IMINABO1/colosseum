"""Blender's physics engine, Bullet, for contacts, friction and joints. The library is built from intern/atlas_physics."""
from __future__ import annotations

import ctypes as C
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = "atlas_physics" + {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
# m/s, around which friction falls from its value at rest to that of sliding. Published values run from 1 mm/s to a few cm/s, and
# below 5 mm/s the little jolt when a contact point moves would be enough to set something sliding that should stay.
CREEPS = .01
FREE = (1.0, -1.0)      # a range that ends before it starts holds nothing back


class EngineMissing(RuntimeError):
    pass


@lru_cache(1)
def _library():
    here = Path(__file__).resolve()
    spots = [p / FILE for p in here.parents] + [p / "build" / "lib" / FILE for p in here.parents]
    path = next((p for p in spots if p.is_file()), None)
    if path is None:
        raise EngineMissing(f"{FILE} isn't there. Build Colosseum again with build_atlas.bat.")
    lib, at, i, d = C.CDLL(str(path)), C.c_void_p, C.c_int, C.c_double
    D, N = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float64, np.int32))
    for name, back, args in (("new", at, (d, d, d)), ("free", None, (at,)), ("pair", None, (at, i, i, d, d, d)), ("body", i, (at, d, D, D, i, N, N, D, d)), ("joint", i, (at, i, i, D, D, D, D, i)),
                             ("ground", at, (i, D, i, N, N, d)), ("ground_free", None, (at,)), ("stand", i, (at, at, D)), ("rays", None, (at, i, i, D, D)), ("motor", None, (at, i, i, d, d)), ("rotor", None, (at, i, i, d, d, d, d, d, d)), ("teeth", i, (at, i, i)), ("mesh", None, (at, i, D, D, D, i)), ("pushed", d, (at, i)), ("part", None, (at, i)), ("effort", None, (at, i, D)), ("state", None, (at, D)), ("velocity", None, (at, i, D)), ("step", None, (at, D, d)), ("contacts", i, (at, i, N, D)), ("met", i, (at, i, N))):
        if (fn := getattr(lib, f"ap_{name}", None)) is None:
            raise EngineMissing(f"{path} is older than Colosseum. Build Colosseum again with build_atlas.bat.")
        fn.restype, fn.argtypes = back, args
    return lib


def _d(v):
    return np.ascontiguousarray(v, np.float64)


class Ground:
    """Something fixed made of triangles, in metres, with one surface for each triangle. Worlds with the same unit can share it."""

    def __init__(self, corners: np.ndarray, triangles: np.ndarray, surfaces: np.ndarray, unit: float):
        self.lib, self.unit = _library(), unit
        self.h = self.lib.ap_ground(len(corners), _d(corners) / unit, len(triangles), np.ascontiguousarray(triangles, np.int32), np.ascontiguousarray(surfaces, np.int32), .001)

    def close(self):
        if self.h:
            self.lib.ap_ground_free(self.h)
            self.h = None


class World:
    """Lengths go in and come out in metres. Inside, `unit` metres count as one, because Bullet works best with things about that size."""

    def __init__(self, unit: float):
        self.lib, self.unit, self.count = _library(), unit, 0
        self.h = self.lib.ap_new(.02 / unit, .02, CREEPS / unit)
        self._who, self._hit = np.zeros(4 * 4096, np.int32), np.zeros(7 * 4096)

    def close(self):
        if self.h:
            self.lib.ap_free(self.h)
            self.h = None

    def _pose(self, p):
        p = np.array(p, float)
        p[:3] /= self.unit
        return p

    def pair(self, a: int, b: int, friction: float, bounce: float, rest: float | None = None):
        """friction: while they slide. rest: until they slip, if that is more."""
        self.lib.ap_pair(self.h, a, b, friction, bounce, max(friction, rest or 0))

    def body(self, mass: float, inertia, pose, hulls: list[np.ndarray], surfaces: list[int]) -> int:
        """mass 0 stays where it is. hulls: the points of each convex piece, about the centre of mass and along the principal axes."""
        self.count += 1
        points = np.vstack(hulls) / self.unit if hulls else np.zeros((1, 3))
        return self.lib.ap_body(self.h, mass, _d(inertia) / self.unit ** 2, self._pose(pose), len(hulls), np.array([len(x) for x in hulls] or [0], np.int32),
                                np.array(surfaces or [0], np.int32), _d(points), .001)

    def stand(self, ground: Ground, pose) -> int:
        """Put the ground in. It has to be closed after the world."""
        self.count += 1
        return self.lib.ap_stand(self.h, ground.h, self._pose(pose))

    def rays(self, first: int, start, ways: np.ndarray, reach: float) -> np.ndarray:
        """How far it is along each of these directions to body first or one after it, or infinity past reach."""
        start = np.asarray(start, float) / self.unit
        ends = np.hstack([np.tile(start, (len(ways), 1)), start + np.asarray(ways, float) * reach / self.unit])
        out = np.empty(len(ways))
        self.lib.ap_rays(self.h, first, len(ways), _d(ends), out)
        return np.where(out <= 1, out * reach, math.inf)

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

    def rotor(self, joint: int, direction: int, speed: float, inertia: float, rubs: float = 0.0, own: float = 0.0, play: tuple[float, float] = (0.0, 0.0)):
        """The joint is geared to a rotor that would go on at this speed. inertia: what the joint feels of it, in kg m2, or kg along a slide. rubs: the friction in it, own: in the joint, in N m or N.
        play: how much faster than the rotor the joint may go in the next step, at least and at most, before the teeth between them touch."""
        fast, push = (self.unit, self.unit) if direction < 3 else (1, self.unit ** 2)
        self.lib.ap_rotor(self.h, joint, direction, -speed / fast, 1 / (inertia if direction < 3 else inertia / push), rubs / push, own / push, -play[1] / fast, -play[0] / fast)

    def teeth(self, a: int, b: int) -> int:
        """Two bodies whose teeth mesh."""
        return self.lib.ap_teeth(self.h, a, b)

    def mesh(self, teeth: int, spot, way, speed: float):
        """Teeth without play: where they touch, which way they push, and how much faster a goes that way than b."""
        self.lib.ap_mesh(self.h, teeth, _d(spot) / self.unit, _d([way, way]), _d([speed, speed]) / self.unit, 0)

    def flanks(self, teeth: int, spot, ways, speeds):
        """Teeth with play: which way each flank pushes a, forward and back, and how much faster than b a has to go that way at least, and may go at most."""
        self.lib.ap_mesh(self.h, teeth, _d(spot) / self.unit, _d(ways), _d(speeds) / self.unit, 1)

    def pushed(self, teeth: int) -> float:
        """Above 0 when the teeth pushed a along that way in the last step."""
        return self.lib.ap_pushed(self.h, teeth)

    def part(self, teeth: int):
        self.lib.ap_part(self.h, teeth)

    def effort(self, joint: int) -> tuple[np.ndarray, np.ndarray]:
        """The force on the joint's second body over the last step, and the torque about that body's centre of mass."""
        out = np.empty(6)
        self.lib.ap_effort(self.h, joint, out)
        return out[:3] * self.unit, out[3:] * self.unit ** 2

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
