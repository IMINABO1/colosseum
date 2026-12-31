"""Motors that react: what a joint does as a formula of the time and of what the assembly is doing, worked out anew a few hundred times a second."""
from __future__ import annotations

import math

import numpy as np

from ..doc import CommandError, real
from ..expr import ExprError, call_names, evaluate, names_used

WAYS = ("follow", "speed", "torque", "force")
OF_PART = ("x", "y", "z", "roll", "pitch", "yaw", "speed", "turning")
OTHER = ("rate", "load", "distance", "pid", "smooth", "clip", "integral", "after")
PLAIN = ("min", "max", "abs", "sqrt", "sin", "cos", "tan", "round")


class Rule:
    def __init__(self, joint: str, what: dict, joints, parts):
        way = [k for k in what if k in WAYS]
        if len(way) != 1 or set(what) - {*WAYS, "every"} or not isinstance(what[way[0]], (str, int, float)):
            raise CommandError(f'{joint} takes one formula, such as {{"follow": "30 * sin(360 * t)"}}, {{"speed": "..."}} or {{"torque": "..."}}, and "every" for how many seconds apart it is worked out')
        self.joint, self.way, self.text, self.every = joint, way[0], str(what[way[0]]), real(what.get("every", .005), "every", least=.0005, most=1)
        try:
            called, used = call_names(self.text), names_used(self.text)
        except ExprError as e:
            raise CommandError(f"{joint}: {e}") from None
        if strange := called - {*OF_PART, *OTHER, *PLAIN}:
            raise CommandError(f"{joint}: there is no {', '.join(sorted(strange))}(); there is {', '.join((*OF_PART, *OTHER, *PLAIN))}")
        if strange := used - called - {"t", "pi", *joints, *parts}:
            raise CommandError(f"{joint}: {', '.join(sorted(strange))} is no joint, component or t")
        self.next, self.value, self.before, self.kept, self.k = 0.0, None, None, {}, 0
        self.sent = []      # from when on it asked for what

    def at(self, t: float, look) -> float:
        """What it asks for now. look: how it reads the assembly."""
        if t < self.next - 1e-9:
            return self.value
        self.k, self.before = 0, self.value
        try:
            v = evaluate(self.text, {**look.parts, **look.joints(), "t": t}, {**look.calls, "pid": self._pid, "smooth": self._smooth, "integral": self._integral, "after": lambda s: float(t >= s), "clip": lambda v, a, b: min(max(v, a), b)})
        except (ExprError, ValueError) as e:
            raise CommandError(f"the formula of {self.joint} failed at {t:.3g} s: {e}") from None
        if isinstance(v, str) or not math.isfinite(v):
            raise CommandError(f"the formula of {self.joint} gives {v!r} at {t:.3g} s, not a number")
        self.value, self.next = float(v), t + self.every
        if self.value != self.before:
            self.sent.append([round(t, 5), float(f"{self.value:.9g}")])
        return self.value

    def _mine(self, first):
        """What this call kept from the last time. Every formula makes the same calls in the same order."""
        self.k += 1
        return self.k, self.kept.get(self.k, first)

    def _pid(self, off, p, i=0, d=0):
        k, (total, was) = self._mine((0.0, off))
        total += off * self.every
        self.kept[k] = total, off
        return p * off + i * total + d * (off - was) / self.every

    def _integral(self, v):
        k, total = self._mine(0.0)
        self.kept[k] = total = total + v * self.every
        return total

    def _smooth(self, v, seconds):
        k, was = self._mine(v)
        self.kept[k] = now = was + (v - was) * (1 - math.exp(-self.every / max(seconds, 1e-9)))
        return now


class Look:
    """What a formula can read."""

    def __init__(self, run):
        self.run, self.parts, self.first = run, {c: c for c in run.m.components}, {}
        self.calls = {"rate": self._rate, "load": self._load, "distance": self._distance, **{k: (lambda c, k=k: self._part(k, c)) for k in OF_PART}}

    def joints(self) -> dict:
        return {h.id: h.now * 1000 if h.slides else math.degrees(h.now) for h in self.run.hinges}

    def _hinge(self, name):
        # A joint's name reads as its position, so the ones it is called with come in quotes.
        h = next((h for h in self.run.live if h.id == name), None)
        if h is None:
            raise ExprError(f"write the joint in quotes, one that moves, not {name!r}")
        return h

    def _rate(self, name):
        h = self._hinge(name)
        v = h.speed(self.run.state, self.run.turned)
        return v * 1000 if h.slides else math.degrees(v)

    def _load(self, name):
        return self.run.effort(self._hinge(name))

    def _place(self, c):
        run = self.run
        if c not in run.m.components:
            raise ExprError(f"there is no component {c!r}")
        x = max(run.damage.heirs(c), key=lambda x: x.volume)
        i = run.body_of[x.id]
        Rx, px = run.bodies[i].places[x.id]
        R = run.turned[i]
        r = R @ (Rx @ x.centre + px)
        return run.state[0][i] + r, R @ Rx, run.state[2][i] + np.cross(run.state[3][i], r), run.state[3][i]

    def _part(self, what, c):
        p, R, v, w = self._place(c)
        if what in "xyz":
            return float(p["xyz".index(what)]) * 1000
        if what == "speed":
            return float(np.linalg.norm(v))
        if what == "turning":
            return float(np.linalg.norm(w))
        T = R @ self.run.home[c][0].T
        return math.degrees({"roll": lambda: math.atan2(T[2, 1], T[2, 2]), "pitch": lambda: math.atan2(-T[2, 0], math.hypot(T[2, 1], T[2, 2])), "yaw": lambda: math.atan2(T[1, 0], T[0, 0])}[what]())

    def _distance(self, a, b):
        return float(np.linalg.norm(self._place(a)[0] - self._place(b)[0])) * 1000
