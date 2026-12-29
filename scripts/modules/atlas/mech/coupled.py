"""The circuit and its programs running while the assembly moves. In each step the current turns the motors, and then the circuit sees how far and how fast they went."""
from __future__ import annotations

import math
from functools import partial

import numpy as np

from ..doc import CommandError
from ..draw.camera import Eyes
from ..elec import answer, programs
from ..elec.circuit import Circuit
from ..elec.library import fmt, in_words, props_of
from ..elec.live import Live
from . import wired

HOLD = 2e-3             # s that a bumper stays closed after a touch, because parts that rest on each other don't touch in every step
CONE = 7.5              # degrees to each side that a distance sensor hears
SOFT = math.radians(5)  # how far off a servo has to be to push with all it has


class Play:
    """The play between a joint and what turns it. off: how far the rotor is ahead of the joint."""

    def _loosen(self, settings, hinge):
        self.play, self.off, self.free = settings.get("play", 0.) * (.001 if hinge.slides else math.radians(1)), 0.0, 0.0

    def gap(self, dt) -> tuple[float, float]:
        """How much faster than the rotor the joint may go for the next dt, at least and at most."""
        return (self.off - self.play / 2) / dt, (self.off + self.play / 2) / dt

    def went(self, dt, speed) -> float:
        """How fast the rotor went, from how fast the joint did. free: how fast it goes when nothing pushes it."""
        if not self.play:
            return speed
        low, high = self.gap(dt)
        goes = min(max(self.free, speed - high), speed - low)
        self.off = min(max(self.off + dt * (goes - speed), -self.play / 2), self.play / 2)
        return goes


class Motor(Play):
    def __init__(self, ckt, ref, hinge, settings):
        self._loosen(settings, hinge)
        self.ref, self.hinge, self.way = ref, hinge, -1 if settings.get("reverse") else 1
        self.__dict__.update(wired.motor(ckt, ref, settings))
        self.pin = f"{ref}.{next(m for m in ckt.devices[ref].model if m[0] == 'MOTOR')[1]}"
        self.speed = self.amps = self.charge = self.most = 0.0
        self.stuck = 0.0


class Servo(Play):
    def __init__(self, ckt, ref, hinge, settings, celsius):
        self._loosen(settings, hinge)
        s, slides = settings, hinge.slides
        size = .001 if slides else math.radians(1)
        self.ref, self.hinge, self.ends = ref, hinge, (s["at_1ms"] * size, s["at_2ms"] * size)
        self.fast = 60 * size / s.get("s_per_60", .1)
        self.strong = s.get("stall_n", 10.) if slides else s.get("stall_nm", .17)
        self.stall, self.rated = s.get("stall_amps", .7), props_of(ckt.devices[ref], ckt.symbols[ref])["v_min"]
        self.share = self.amps = self.most = 0.0
        self.sent = []      # from when on its pulses send it where, in degrees or mm. None while it gets none

    def send(self, t: float, goal: float | None):
        goal = None if goal is None else round(goal / (.001 if self.hinge.slides else math.radians(1)), 4)
        if not self.sent or self.sent[-1][1] != goal:
            self.sent.append([round(t, 5), goal])

    def goal(self, pulse: float) -> float:
        a, b = self.ends
        return a + (b - a) * (pulse - 1e-3) / 1e-3


class Coupled:
    def __init__(self, run, ckt: Circuit, builds: dict[str, programs.Build], inputs: dict, seconds: float, care: int = 0):
        self.run, self.ckt, data = run, ckt, run.data
        self.motors, self.servos, self.switches, self.pots, self.coders, self.carried = [], [], [], [], [], []
        moved, self.t, self.last_touch = {}, 0.0, {}
        hinges = {h.id: h for h in run.hinges}
        for jid, ref, s in wired.links(data):
            h, kind = hinges[jid], wired.kind_of(ckt.devices.get(ref))
            size = .001 if h.slides else math.radians(1)
            if kind in ("MOTOR", "SERVO") and (h.plan or h.rule or jid in run.drive):
                continue
            if kind == "MOTOR":
                self.motors.append(Motor(ckt, ref, h, s))
                moved[ref] = 0.0
            elif kind == "SERVO":
                self.servos.append(Servo(ckt, ref, h, s, ckt.celsius))
                moved[ref] = 0.0
            elif kind == "SWITCH":
                mark, above = (s["closes_above"], True) if "closes_above" in s else (s["closes_below"], False)
                self.switches.append((ref, lambda h=h, mark=mark * size, above=above: (h.now > mark) == above))
            elif kind == "POT":
                self.pots.append((ref, lambda h=h, a=s["from"] * size, b=s["to"] * size: min(max((h.now - a) / (b - a), 0.0), 1.0)))
            elif kind == "ENCODER":
                each = s["per_mm"] * 1000 if h.slides else s["per_turn"] / (2 * math.pi)
                self.coders.append((ref, h, -each if s.get("reverse") else each))
            else:
                raise CommandError(f"{ref} is tied to {jid}, but it is no longer a part that a joint can be tied to. Take it off with unwire_joint")
            if kind in ("MOTOR", "SERVO"):
                h.powered = True
        for cid, ref, s in wired.carried(data):
            axes = np.column_stack([np.cross(s["up"], s["facing"]), s["up"], s["facing"]])
            if wired.kind_of(ckt.devices.get(ref)) == "SWITCH":
                self.switches.append((ref, lambda ref=ref, cid=cid: self._touched(ref, cid)))
            else:
                self.carried.append((ref, cid, np.array(s["at"], float) / 1000, axes))
        for ref, on in (*self.switches, *self.pots):
            moved[ref] = float(on())
        self.live = Live(ckt, builds, seconds, "off", inputs, moved=moved, care=care, watch=[m.pin for m in self.motors], eyes=Eyes(data, run))
        known = self.live.answers
        for ref, h, each in self.coders:
            known[ref].at = h.start * each
            for ch, v in zip("AB", known[ref]._shows(known[ref].at)):
                self.live.set(f"{ref}.{ch}", v)
        for ref, cid, at, axes in self.carried:
            if isinstance(known.get(ref), answer.Sonar):
                known[ref].far = partial(self._far, cid, at, axes)
                known[ref].sound = answer.SOUND_C(run.around.temperature)
            elif ref in known:
                known[ref].celsius = run.around.temperature
        self.before = None

    # ---- the world to the parts

    def _where(self, cid, at):
        """A point on a component: where it is, how the component is turned, how fast the point goes and how fast the component turns."""
        run = self.run
        pieces = run.damage.heirs(cid)
        x = pieces[0]
        i = run.body_of[x.id]
        Rx, px = run.bodies[i].places[x.id]
        p, q, v, w = (s[i] for s in run.state)
        R = run.turned[i]
        r = R @ (Rx @ at + px)
        return p + r, R @ Rx, v + np.cross(w, r), w

    def _touched(self, ref, cid) -> bool:
        run = self.run
        if any(cid in (run.damage.members[k].of if k in run.damage.members else None for k in pair) for pair in run.touching):
            self.last_touch[ref] = self.t
        return self.t - self.last_touch.get(ref, -1) < HOLD

    def _far(self, cid, at, axes) -> float | None:
        """How far the nearest thing in front of a distance sensor is."""
        p, R, *_ = self._where(cid, at)
        S = R @ axes
        rays = [S[:, 2]]
        for ring, count in ((1 / 3, 6), (2 / 3, 12), (1, 18)):
            tilt = math.radians(CONE * ring)
            rays += [S @ [math.sin(tilt) * math.cos(a), math.sin(tilt) * math.sin(a), math.cos(tilt)] for a in np.linspace(0, 2 * math.pi, count, endpoint=False)]
        d = self.run.sees(p, np.array(rays), cid)
        return None if not math.isfinite(d) else d

    # ---- one step

    def push(self, dt: float):
        """Before the assembly moves: what the motors do to their joints."""
        w = self.run.world
        if self.before is None:
            self.before = {ref: self._where(cid, at)[2] for ref, cid, at, _ in self.carried}
            for m in self.motors:
                m.speed = m.hinge.speed(self.run.state, self.run.turned)
        for m in self.motors:
            h = m.hinge
            pull = m.push * m.amps * m.way
            free = m.speed + dt * pull / m.rotor
            slow = dt * (m.rubs + m.lost * abs(pull)) / m.rotor
            m.free = math.copysign(max(abs(free) - slow, 0), free)
            if h in self.run.live:
                w.rotor(h.index, h.direction, free, m.rotor, m.rubs + m.lost * abs(pull), h.rub(self.run.state, self.run.turned), m.gap(dt))
        for s in self.servos:
            h, its = s.hinge, self.live.answers.get(s.ref)
            if h not in self.run.live:
                s.amps = 0.0
                continue
            level = its.volts / s.rated if its else 0.0
            pulse = its.wants(self.t) if its and level > .7 else None
            level = min(level, 1.3)
            strong, fast = s.strong * level, s.fast * level
            rubs = h.rub(self.run.state, self.run.turned)
            s.send(self.t, None if pulse is None else s.goal(pulse))
            if pulse is None:       # its gears hold back a little
                if s.play:
                    w.rotor(h.index, h.direction, 0, max(1e-3 * s.strong * dt / s.fast, 1e-12), .1 * s.strong, rubs, s.gap(dt))
                else:
                    w.motor(h.index, h.direction, 0, max(.1 * s.strong + rubs, 1e-12))
                s.share, s.free = None, 0.0
                continue
            off = (s.goal(pulse) - h.now - s.off) / (SOFT if not h.slides else .002)
            s.share = min(max(off, -1), 1)
            # A motor's push falls evenly with its speed, which is a rotor that is pulled along by the field.
            s.free, s.fast_now = s.share * fast, fast
            w.rotor(h.index, h.direction, s.free, strong * dt / fast, 0, rubs, s.gap(dt))

    def follow(self, dt: float):
        """After it has moved: the circuit goes on to the same moment."""
        run, live, t = self.run, self.live, self.t + dt
        for h in run.live:
            h.read(run.state[0], run.turned)
        for m in self.motors:
            was, m.speed = m.speed, m.went(dt, m.hinge.speed(run.state, run.turned)) if m.hinge in run.live else m.free
            live.set(m.ref, m.push * (was + m.speed) / 2 * m.way)
        for s in self.servos:
            goes = s.went(dt, s.hinge.speed(run.state, run.turned)) if s.hinge in run.live else 0.0
            if s.share is None:
                s.amps = .006
            elif s.hinge in run.live:
                slip = abs(s.share - goes / s.fast_now)
                s.amps = .006 + s.stall * min(slip, 1.5)
            s.most = max(s.most, s.amps)
            live.set(s.ref, s.amps)
        for ref, h, each in self.coders:
            live.answers[ref].go(self.t, t, h.now * each)
        gravity = np.array([0, 0, -run.around.gravity])
        for ref, cid, at, axes in self.carried:
            it = live.answers.get(ref)
            if isinstance(it, answer.MotionSensor):
                _, R, v, turn = self._where(cid, at)
                S = R @ axes
                it.feel(S.T @ ((v - self.before[ref]) / dt - gravity) / 9.80665, np.degrees(S.T @ turn), dt)
                self.before[ref] = v
        self.t = t
        for ref, on in (*self.switches, *self.pots):
            live.set(ref, float(on()))
        seen = live.to(t)
        for m in self.motors:
            m.amps, m.charge = (seen[m.pin] - m.charge) / dt, seen[m.pin]
            if abs(m.amps) > abs(m.most):
                m.most = m.amps
            m.stuck = m.stuck + dt if abs(m.speed) * m.push < .02 * abs(m.amps) * m.ohm and abs(m.amps) * m.push * (1 - m.lost) > m.rubs * 1.5 else 0.0

    # ---- what came of it

    def finish(self):
        self.took, self.probe = self.live.finish()

    def story(self) -> tuple[list[str], list[str], dict]:
        from ..elec import spice
        flat, spent = spice.batteries(self.probe, self.took)
        over = [*flat, *spice._over(self.probe, self.took)]
        notes, told = self.live.story()
        notes = [*notes, *spent]
        for m in self.motors:
            if m.stuck > .1:
                over.append(f"{m.ref} couldn't turn {m.hinge.id} for the last {fmt(m.stuck, 's')}, and drew {fmt(abs(m.amps), 'A')}.")
            if m.guessed:
                notes.append(f"{m.ref}'s gears are taken to lose 30 %. Give stall_nm or stall_n from the datasheet with wire_joint to have it right.")
        for s in self.servos:
            its = self.live.answers.get(s.ref)
            if its is None or its.asked is None:
                notes.append(f"{s.ref} never got a pulse, so it didn't move {s.hinge.id}.")
            elif s.share is not None and abs(s.share) > .9:
                over.append(f"{s.ref} was still pushing {s.hinge.id} with all it has at the end, without getting there.")
        idle = [ref for ref, *_ in self.carried if ref not in self.live.answers]
        if idle:
            notes.append(f"Nothing reads {in_words(idle)}: no program is connected to it.")
        return over, [*notes, *self.probe.net.notes], told

    def named(self, text: str) -> dict:
        from ..elec import spice
        return spice._traces(self.probe, [text], self.took, spice._measure)[0]

    def signals(self) -> dict:
        from ..elec import spice
        return spice._signals(self.probe, self.took)

    def close(self):
        self.live.close()


def wanted(data: dict) -> bool:
    return bool(wired.links(data) or wired.carried(data) or wired.seeing(data))
