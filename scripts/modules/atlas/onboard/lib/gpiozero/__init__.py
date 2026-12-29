"""gpiozero, for what it is used for most in robots: lamps, motors, servos, buttons and simple sensors."""
import atexit
import inspect
import statistics
import threading
import warnings
from collections import deque, namedtuple
from itertools import repeat
from time import sleep

import atlas_sim as sim

from .exc import (BadPinFactory, DeviceClosed, DeviceWarning, DistanceSensorNoEcho, GPIODeviceError, GPIOPinInUse, GPIOPinMissing, GPIOZeroError,  # noqa: F401
                  OutputDeviceBadValue, OutputDeviceError, PinInvalidPin)

sim.only_on(False, "gpiozero")

__version__ = "2.0.1"
__getattr__ = sim.missing("gpiozero")

RobotValue = namedtuple("RobotValue", "left right")
_used = {}              # which device has a pin


def _number(pin):
    """GP numbers, as 17, "17", "GPIO17" or "BCM17"; or a place on the header, as "BOARD11" or "J8:11"."""
    if pin is None:
        raise GPIOPinMissing("No pin given")
    text = str(pin).upper()
    n = next((text[len(p):] for p in ("GPIO", "BCM") if text.startswith(p)), text)
    for p in ("BOARD", "J8:"):
        if text.startswith(p):
            n = str(sim.FACTS["positions"].get(text[len(p):]))
    if n not in sim.FACTS["pins"]:
        raise PinInvalidPin(f"{pin} is not a valid pin name")
    return int(n)


class Pin:
    def __init__(self, number):
        self.number = number
        self.info = self

    @property
    def name(self):
        return f"GPIO{self.number}"

    def __str__(self):
        return self.name

    __repr__ = __str__


class _Meta(type):
    """pin_factory can be set on the class, as programs do that ask for lgpio by name."""
    _factory = None

    @property
    def pin_factory(cls):
        return _Meta._factory

    @pin_factory.setter
    def pin_factory(cls, factory):
        _Meta._factory = factory


class Device(metaclass=_Meta):
    def __init__(self, *pins, pin_factory=None):
        self._pins, self.closed, self._ends = [], False, []
        for n in map(_number, pins):
            if n in _used:
                self.close()
                raise GPIOPinInUse(f"pin GPIO{n} is already in use by {_used[n]!r}")
            _used[n] = self
            self._pins.append(n)
        _open.append(self)

    @property
    def pin(self):
        return Pin(self._pins[0]) if self._pins else None

    def _check(self):
        if self.closed:
            raise DeviceClosed(f"{type(self).__name__} is closed or uninitialized")

    def close(self):
        if self.closed:
            return
        self.closed = True
        for end in self._ends:
            end()
        for n in self._pins:
            sim.pin_in(n)
            del _used[n]
        if self in _open:
            _open.remove(self)

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def value(self):
        raise NotImplementedError

    @property
    def is_active(self):
        return bool(self.value)

    @property
    def values(self):
        while True:
            yield self.value

    def __repr__(self):
        name = type(self).__name__
        return f"<gpiozero.{name} object closed>" if self.closed else f"<gpiozero.{name} object on pin{'s' * (len(self._pins) != 1)} {', '.join(f'GPIO{n}' for n in self._pins)}>"


_open = []
atexit.register(lambda: [d.close() for d in list(_open)])


class _Background:
    """Something a device does by itself in a thread, until it is told something else."""
    _job = None

    def _run(self, steps):
        self._stop_job()
        self._job = job = threading.Event()

        def work():
            for do, wait in steps:
                do()
                if job.wait(wait):
                    return
        threading.Thread(target=work, daemon=True).start()

    def _stop_job(self):
        if self._job is not None:
            self._job.set()
            self._job = None

    def _repeat(self, steps, n, background):
        rounds = repeat(None) if n is None else range(n)
        steps = (x for _ in rounds for x in steps)
        if background:
            return self._run(steps)
        for do, wait in steps:
            do()
            sleep(wait)

    source_delay = .01

    @property
    def source(self):
        return getattr(self, "_source", None)

    @source.setter
    def source(self, values):
        """Follow other values, such as those of a button."""
        self._source = values
        if values is None:
            return self._stop_job()
        values = values.values if isinstance(values, Device) else values
        self._run((lambda v=v: self._put(v), self.source_delay) for v in values)


class OutputDevice(_Background, Device):
    def __init__(self, pin=None, *, active_high=True, initial_value=False, pin_factory=None):
        super().__init__(pin)
        self.active_high, self._value = active_high, 0
        self._put(initial_value or 0)

    def _put(self, value):
        self._check()
        self._value = int(bool(value))
        sim.pin_out(self._pins[0], bool(value) == self.active_high)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        self._stop_job()
        self._put(value)

    def on(self):
        self.value = 1

    def off(self):
        self.value = 0

    def toggle(self):
        self.value = 0 if self.is_active else 1

    def close(self):
        self._stop_job()
        super().close()


class DigitalOutputDevice(OutputDevice):
    def blink(self, on_time=1, off_time=1, n=None, background=True):
        self._repeat([(lambda: self._put(1), on_time), (lambda: self._put(0), off_time)], n, background)


class LED(DigitalOutputDevice):
    is_lit = Device.is_active


class Buzzer(DigitalOutputDevice):
    beep = DigitalOutputDevice.blink


class PWMOutputDevice(OutputDevice):
    def __init__(self, pin=None, *, active_high=True, initial_value=0, frequency=100, pin_factory=None):
        self._hz = frequency
        super().__init__(pin, active_high=active_high, initial_value=initial_value)

    def _put(self, value):
        self._check()
        if not 0 <= value <= 1:
            raise OutputDeviceBadValue("PWM value must be between 0 and 1")
        self._value = float(value)
        sim.pin_pwm(self._pins[0], self._hz, value if self.active_high else 1 - value)

    @property
    def frequency(self):
        return self._hz

    @frequency.setter
    def frequency(self, hz):
        self._hz = hz
        self._put(self._value)

    def toggle(self):
        self.value = 1 - self._value

    def blink(self, on_time=1, off_time=1, fade_in_time=0, fade_out_time=0, n=None, background=True):
        put = lambda v: lambda: self._put(v)
        fade = lambda seconds, up: [(put(i / 25 / seconds if up else 1 - i / 25 / seconds), 1 / 25) for i in range(int(25 * seconds))]
        self._repeat([*fade(fade_in_time, True), (put(1), on_time), *fade(fade_out_time, False), (put(0), off_time)], n, background)

    def pulse(self, fade_in_time=1, fade_out_time=1, n=None, background=True):
        self.blink(0, 0, fade_in_time, fade_out_time, n, background)


class PWMLED(PWMOutputDevice):
    is_lit = Device.is_active


class CompositeDevice(Device):

    def __init__(self, *parts, pin_factory=None):
        super().__init__()
        self.all = parts

    def close(self):
        for p in getattr(self, "all", ()):
            p.close()
        super().close()


class RGBLED(_Background, CompositeDevice):
    def __init__(self, red=None, green=None, blue=None, *, active_high=True, initial_value=(0, 0, 0), pwm=True, pin_factory=None):
        kind = PWMLED if pwm else LED
        super().__init__(*(kind(p, active_high=active_high) for p in (red, green, blue)))
        self.value = initial_value

    def _put(self, value):
        for led, v in zip(self.all, value):
            led._put(v)

    @property
    def value(self):
        return tuple(led.value for led in self.all)

    @value.setter
    def value(self, value):
        self._stop_job()
        self._put(value)

    color = value
    red, green, blue = (property(lambda self, i=i: self.all[i].value, lambda self, v, i=i: self.all[i]._put(v)) for i in range(3))

    @property
    def is_active(self):
        return any(self.value)

    is_lit = is_active

    def on(self):
        self.value = (1, 1, 1)

    def off(self):
        self.value = (0, 0, 0)

    def toggle(self):
        self.value = tuple(1 - v for v in self.value)

    def blink(self, on_time=1, off_time=1, fade_in_time=0, fade_out_time=0, on_color=(1, 1, 1), off_color=(0, 0, 0), n=None, background=True):
        if fade_in_time or fade_out_time:
            sim.lacks("the fading of an RGBLED", "It switches from one colour to the other at once")
        self._repeat([(lambda: self._put(on_color), on_time + fade_in_time), (lambda: self._put(off_color), off_time + fade_out_time)], n, background)

    def close(self):
        self._stop_job()
        super().close()


class _Valued(_Background):
    @property
    def value(self):
        return self._get()

    @value.setter
    def value(self, value):
        self._stop_job()
        self._put(value)


class _Moves(_Valued):

    def stop(self):
        self.value = 0

    def reverse(self):
        self.value = -self.value

    @property
    def is_active(self):
        return self.value != 0


def _speed(speed):
    if not 0 <= speed <= 1:
        raise ValueError("speed must be between 0 and 1")
    return speed


class Motor(_Moves, CompositeDevice):
    def __init__(self, forward=None, backward=None, *, enable=None, pwm=True, pin_factory=None):
        kind = PWMOutputDevice if pwm else DigitalOutputDevice
        self._pwm = pwm
        parts = [kind(forward), kind(backward)]
        super().__init__(*parts, *([DigitalOutputDevice(enable, initial_value=True)] if enable is not None else []))
        self.forward_device, self.backward_device = parts

    def _get(self):
        return self.forward_device.value - self.backward_device.value

    def _put(self, value):
        if not -1 <= value <= 1:
            raise OutputDeviceBadValue("Motor value must be between -1 and 1")
        if not self._pwm and value not in (-1, 0, 1):
            raise ValueError("Motor value must be -1, 0, or 1 with non-PWM Motors")
        first, other = (self.backward_device, self.forward_device) if value >= 0 else (self.forward_device, self.backward_device)
        first._put(0)
        other._put(abs(value))

    def forward(self, speed=1):
        self.value = _speed(speed)

    def backward(self, speed=1):
        self.value = -_speed(speed)


class PhaseEnableMotor(_Moves, CompositeDevice):
    def __init__(self, phase=None, enable=None, *, pwm=True, pin_factory=None):
        self.phase_device, self.enable_device = parts = [DigitalOutputDevice(phase), (PWMOutputDevice if pwm else DigitalOutputDevice)(enable)]
        super().__init__(*parts)

    def _get(self):
        return -self.enable_device.value if self.phase_device.is_active else self.enable_device.value

    def _put(self, value):
        if not -1 <= value <= 1:
            raise OutputDeviceBadValue("Motor value must be between -1 and 1")
        self.enable_device._put(0)
        self.phase_device._put(value < 0)
        self.enable_device._put(abs(value))

    forward, backward = Motor.forward, Motor.backward


class Robot(_Moves, CompositeDevice):
    def __init__(self, left=None, right=None, *, pwm=True, pin_factory=None):
        parts = [m if isinstance(m, Device) else Motor(*m, pwm=pwm) for m in (left, right)]
        super().__init__(*parts)
        self.left_motor, self.right_motor = parts

    def _get(self):
        return RobotValue(self.left_motor.value, self.right_motor.value)

    def _put(self, value):
        self.left_motor.value, self.right_motor.value = value

    @property
    def is_active(self):
        return any(self.value)

    def stop(self):
        self.value = (0, 0)

    def reverse(self):
        self.value = tuple(-v for v in self.value)

    @staticmethod
    def _curve(speed, curve_left, curve_right):
        if curve_left and curve_right:
            raise ValueError("curve_left and curve_right can't be used at the same time")
        if not (0 <= curve_left <= 1 and 0 <= curve_right <= 1):
            raise ValueError("curve_left and curve_right must be between 0 and 1")
        return _speed(speed) * (1 - curve_left), speed * (1 - curve_right)

    def forward(self, speed=1, *, curve_left=0, curve_right=0):
        self.value = self._curve(speed, curve_left, curve_right)

    def backward(self, speed=1, *, curve_left=0, curve_right=0):
        self.value = tuple(-v for v in self._curve(speed, curve_left, curve_right))

    def left(self, speed=1):
        self.value = -_speed(speed), speed

    def right(self, speed=1):
        self.value = _speed(speed), -speed


class Servo(_Valued, Device):
    def __init__(self, pin=None, *, initial_value=0.0, min_pulse_width=1 / 1000, max_pulse_width=2 / 1000, frame_width=20 / 1000, pin_factory=None):
        if min_pulse_width >= max_pulse_width:
            raise ValueError("min_pulse_width must be less than max_pulse_width")
        if max_pulse_width >= frame_width:
            raise ValueError("max_pulse_width must be less than frame_width")
        super().__init__(pin)
        self.min_pulse_width, self.max_pulse_width, self.frame_width = min_pulse_width, max_pulse_width, frame_width
        self._value = None
        self._put(initial_value)

    def _get(self):
        return self._value

    def _put(self, value):
        self._check()
        if value is None:
            sim.pin_out(self._pins[0], 0)
        elif not -1 <= value <= 1:
            raise OutputDeviceBadValue("Servo value must be between -1 and 1, or None")
        else:
            wide = self.min_pulse_width + (value + 1) / 2 * (self.max_pulse_width - self.min_pulse_width)
            sim.pin_pwm(self._pins[0], 1 / self.frame_width, wide / self.frame_width)
        self._value = value

    @property
    def pulse_width(self):
        return None if self._value is None else self.min_pulse_width + (self._value + 1) / 2 * (self.max_pulse_width - self.min_pulse_width)

    @pulse_width.setter
    def pulse_width(self, wide):
        self.value = (wide - self.min_pulse_width) / (self.max_pulse_width - self.min_pulse_width) * 2 - 1

    @property
    def is_active(self):
        return self._value is not None

    def min(self):
        self.value = -1

    def mid(self):
        self.value = 0

    def max(self):
        self.value = 1

    def detach(self):
        self.value = None


class AngularServo(Servo):
    def __init__(self, pin=None, *, initial_angle=0.0, min_angle=-90, max_angle=90, min_pulse_width=1 / 1000, max_pulse_width=2 / 1000, frame_width=20 / 1000, pin_factory=None):
        self._low, self._high = min_angle, max_angle
        super().__init__(pin, initial_value=None if initial_angle is None else self._share(initial_angle), min_pulse_width=min_pulse_width, max_pulse_width=max_pulse_width, frame_width=frame_width)

    def _share(self, angle):
        return 2 * (angle - self._low) / (self._high - self._low) - 1

    min_angle, max_angle = property(lambda self: self._low), property(lambda self: self._high)

    @property
    def angle(self):
        return None if self._value is None else (self._value + 1) / 2 * (self._high - self._low) + self._low

    @angle.setter
    def angle(self, angle):
        self.value = None if angle is None else self._share(angle)


# ---- what goes in

class _Events(Device):
    """What happens when a device becomes active, or stops being it."""

    def _begin(self, active):
        self._was, self._since = active, sim.now
        self._active_event, self._inactive_event = threading.Event(), threading.Event()
        (self._active_event if active else self._inactive_event).set()
        self._calls = {}

    def _tell(self, active, t):
        if active == self._was or self.closed:
            return
        self._was, self._since = active, t
        now, before = (self._active_event, self._inactive_event) if active else (self._inactive_event, self._active_event)
        before.clear()
        now.set()
        self._call(active)

    def _call(self, what):
        if (f := self._calls.get(what)) is not None:
            try:
                takes = any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty for p in inspect.signature(f).parameters.values())
            except (TypeError, ValueError):
                takes = False
            f(self) if takes else f()

    def wait_for_active(self, timeout=None):
        return self._active_event.wait(timeout)

    def wait_for_inactive(self, timeout=None):
        return self._inactive_event.wait(timeout)

    when_activated, when_deactivated = (property(lambda self, k=k: self._calls.get(k), lambda self, f, k=k: self._calls.__setitem__(k, f)) for k in (True, False))

    @property
    def active_time(self):
        return sim.now - self._since if self._was else None

    @property
    def inactive_time(self):
        return None if self._was else sim.now - self._since


def _pull(pull_up, active_state):
    """The pull resistor, and which level counts as active."""
    if pull_up is None:
        if active_state is None:
            raise GPIODeviceError("Pin is defined as floating, but active_state is not defined")
        return "none", bool(active_state)
    if active_state is not None:
        raise GPIODeviceError("active_state can't be given when pull_up is not None")
    return ("up", False) if pull_up else ("down", True)


class InputDevice(Device):
    def __init__(self, pin=None, *, pull_up=False, active_state=None, pin_factory=None):
        super().__init__(pin)
        self._way, self._level = _pull(pull_up, active_state)
        self.pull_up = {"up": True, "down": False}.get(self._way)
        sim.pin_in(self._pins[0], self._way)

    @property
    def value(self):
        self._check()
        return int(bool(sim.pin_read(self._pins[0])) == self._level)


class DigitalInputDevice(_Events, InputDevice):
    def __init__(self, pin=None, *, pull_up=False, active_state=None, bounce_time=None, pin_factory=None):
        super().__init__(pin, pull_up=pull_up, active_state=active_state)
        self._begin(bool(self.value))
        self._ends.append(sim.watch(self._pins[0], lambda level, t: self._tell(bool(level) == self._level, t), bounce_time or 0))


class Button(DigitalInputDevice):
    def __init__(self, pin=None, *, pull_up=True, active_state=None, bounce_time=None, hold_time=1, hold_repeat=False, pin_factory=None):
        self.hold_time, self.hold_repeat, self._held = hold_time, hold_repeat, None
        super().__init__(pin, pull_up=pull_up, active_state=active_state, bounce_time=bounce_time)
        if self._was:
            self._hold()

    def _tell(self, active, t):
        if active != self._was and not self.closed:
            self._held = None
            super()._tell(active, t)
            if active:
                self._hold()

    def _hold(self):
        since = self._since

        def held():
            while not self._inactive_event.wait(self.hold_time) and self._since == since and not self.closed:
                if self._held is None:
                    self._held = sim.now
                self._call("held")
                if not self.hold_repeat:
                    return
        threading.Thread(target=held, daemon=True).start()

    is_pressed = Device.is_active
    pressed_time = _Events.active_time
    when_pressed, when_released = _Events.when_activated, _Events.when_deactivated
    when_held = property(lambda self: self._calls.get("held"), lambda self, f: self._calls.__setitem__("held", f))
    wait_for_press, wait_for_release = _Events.wait_for_active, _Events.wait_for_inactive
    is_held = property(lambda self: self._held is not None)
    held_time = property(lambda self: None if self._held is None else sim.now - self._held)


class SmoothedInputDevice(_Events, InputDevice):
    """Looks at its pin again and again, and goes by the mean of the last few times."""

    def __init__(self, pin=None, *, pull_up=False, active_state=None, threshold=.5, queue_len=5, sample_wait=0.0, partial=False, average=statistics.median, ignore=(None,), pin_factory=None):
        super().__init__(pin, pull_up=pull_up, active_state=active_state)
        self.threshold, self.partial, self._average, self._wait = threshold, partial, average, sample_wait
        self._queue, self._full = deque(maxlen=queue_len), threading.Event()
        self._begin(False)
        self._run()

    def _run(self):
        def look():
            while not self.closed:
                try:
                    v = self._look()
                except DeviceClosed:
                    return
                if v is not None:
                    self._queue.append(v)
                if len(self._queue) == self._queue.maxlen:
                    self._full.set()
                if self._queue and (self.partial or self._full.is_set()):
                    self._tell(self._average(self._queue) > self.threshold, sim.now)
                sleep(self._wait)
        threading.Thread(target=look, daemon=True).start()

    def _look(self):
        return InputDevice.value.fget(self)

    queue_len = property(lambda self: self._queue.maxlen)

    @property
    def value(self):
        self._check()
        if not self.partial:
            self._full.wait()
        sim.pass_time()
        return self._average(self._queue) if self._queue else 0.0

    @property
    def is_active(self):
        return self.value > self.threshold


class LineSensor(SmoothedInputDevice):
    def __init__(self, pin=None, *, pull_up=False, active_state=None, queue_len=5, sample_rate=100, threshold=.5, partial=False, pin_factory=None):
        super().__init__(pin, pull_up=pull_up, active_state=active_state, threshold=threshold, queue_len=queue_len, sample_wait=1 / sample_rate, partial=partial)

    line_detected = property(lambda self: not self.is_active)
    when_line, when_no_line = _Events.when_deactivated, _Events.when_activated
    wait_for_line, wait_for_no_line = _Events.wait_for_inactive, _Events.wait_for_active


class MotionSensor(SmoothedInputDevice):
    def __init__(self, pin=None, *, pull_up=False, active_state=None, queue_len=1, sample_rate=10, threshold=.5, partial=False, pin_factory=None):
        super().__init__(pin, pull_up=pull_up, active_state=active_state, threshold=threshold, queue_len=queue_len, sample_wait=1 / sample_rate, partial=partial, average=statistics.mean)

    motion_detected = SmoothedInputDevice.is_active
    when_motion, when_no_motion = _Events.when_activated, _Events.when_deactivated
    wait_for_motion, wait_for_no_motion = _Events.wait_for_active, _Events.wait_for_inactive


class DistanceSensor(SmoothedInputDevice):
    _one_at_a_time = None

    def __init__(self, echo=None, trigger=None, *, queue_len=9, max_distance=1, threshold_distance=.3, partial=False, pin_factory=None):
        if max_distance <= 0:
            raise ValueError("invalid maximum distance (must be positive)")
        self._most = max_distance
        self._trigger = DigitalOutputDevice(trigger)
        if DistanceSensor._one_at_a_time is None:
            DistanceSensor._one_at_a_time = threading.Lock()
        self._changes = sim.Changes(_number(echo))
        super().__init__(echo, pull_up=False, threshold=threshold_distance / max_distance, queue_len=queue_len, sample_wait=.06, partial=partial)
        self._ends += [self._changes.end, self._trigger.close]

    def _look(self):
        """A ping, and how long its echo is, at 343.26 m/s."""
        with DistanceSensor._one_at_a_time:
            self._changes.rows.clear()
            self._trigger._put(1)
            sleep(1e-5)
            self._trigger._put(0)
            began = self._changes.wait(lambda level: level, .1)
            ended = None if began is None else self._changes.wait(lambda level: not level, .1)
        if ended is None:
            if not self.closed:
                warnings.warn(DistanceSensorNoEcho("no echo received"), stacklevel=2)
            return None
        return min(1.0, (ended - began) * 343.26 / 2 / self._most)

    max_distance = property(lambda self: self._most)
    distance = property(lambda self: self.value * self._most)
    threshold_distance = property(lambda self: self.threshold * self._most, lambda self, v: setattr(self, "threshold", v / self._most))
    trigger, echo = property(lambda self: self._trigger.pin), property(lambda self: self.pin)
    when_out_of_range, when_in_range = _Events.when_activated, _Events.when_deactivated
    wait_for_out_of_range, wait_for_in_range = _Events.wait_for_active, _Events.wait_for_inactive


class RotaryEncoder(_Events):
    """Counts one step for each full round of its two pins, as such knobs click once in a round."""
    _ORDER = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}

    def __init__(self, a=None, b=None, *, bounce_time=None, max_steps=16, threshold_steps=(0, 0), wrap=False, pin_factory=None):
        super().__init__(a, b)
        self.max_steps, self.wrap, self.threshold_steps, self._steps, self._quarters = max_steps, wrap, threshold_steps, 0, 0
        self._begin(False)
        for n in self._pins:
            sim.pin_in(n, "up")
        self._now = [int(not sim.pin_read(n)) for n in self._pins]
        self._turned = threading.Event()
        for i, n in enumerate(self._pins):
            self._ends.append(sim.watch(n, lambda level, t, i=i: self._change(i, level, t), bounce_time or 0))

    def _change(self, i, level, t):
        was = self._ORDER[tuple(self._now)]
        self._now[i] = int(not level)
        at = self._ORDER[tuple(self._now)]
        self._quarters += {1: 1, 3: -1}.get((at - was) % 4, 0)
        if at == 0 and self._quarters:
            way, self._quarters = round(self._quarters / 4), 0
            if way:
                self._step(way, t)

    def _step(self, way, t):
        self._steps += way
        if self.max_steps:
            whole = 2 * self.max_steps + 1
            self._steps = (self._steps + self.max_steps) % whole - self.max_steps if self.wrap else max(-self.max_steps, min(self.max_steps, self._steps))
        self._turned.set()
        self._turned.clear()
        self._call("turned")
        self._call("right" if way > 0 else "left")
        low, high = self.threshold_steps
        self._tell(low <= self._steps <= high, t)

    @property
    def steps(self):
        sim.pass_time()
        return self._steps

    @steps.setter
    def steps(self, n):
        self._steps = int(n)

    @property
    def value(self):
        return self.steps / self.max_steps if self.max_steps else 0

    def wait_for_rotate(self, timeout=None):
        return self._turned.wait(timeout)

    when_rotated, when_rotated_clockwise, when_rotated_counter_clockwise = (property(lambda self, k=k: self._calls.get(k), lambda self, f, k=k: self._calls.__setitem__(k, f)) for k in ("turned", "right", "left"))


