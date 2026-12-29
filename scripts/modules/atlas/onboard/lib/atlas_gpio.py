"""RPi.GPIO and Jetson.GPIO, which are the same but for a few things. On a Raspberry Pi 5 it is rpi-lgpio that goes by the first name."""
import warnings

import atlas_sim as sim

BOARD, BCM, TEGRA_SOC, CVM = 10, 11, 1000, 1001
OUT, IN, LOW, HIGH = 0, 1, 0, 1
PUD_OFF, PUD_DOWN, PUD_UP = 20, 21, 22
RISING, FALLING, BOTH = 31, 32, 33
UNKNOWN, SERIAL, SPI, I2C, HARD_PWM = -1, 40, 41, 42, 43
VERSION = "0.7.2"
RPI_REVISION = 0xD04170
RPI_INFO = {"P1_REVISION": 3, "RAM": "8GB", "REVISION": "d04170", "TYPE": "Pi 5 Model B", "PROCESSOR": "BCM2712", "MANUFACTURER": "Sony UK"}
JETSON_INFO = {"P1_REVISION": 1, "RAM": "8192M", "REVISION": "Unknown", "TYPE": "JETSON_ORIN_NANO", "MANUFACTURER": "NVIDIA", "PROCESSOR": "A78AE"}

_mode, _warn = None, True
_set, _pwm, _events = {}, {}, {}       # by the pin's own number: IN or OUT, its PWM, and what listens to it


def _many(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _pin(channel):
    if _mode is None:
        raise RuntimeError("Please set pin numbering mode using GPIO.setmode(GPIO.BOARD) or GPIO.setmode(GPIO.BCM)")
    n = channel if isinstance(channel, int) and not isinstance(channel, bool) else None
    if _mode == BCM and sim.FACTS["jetson"]:
        n = next((int(k) for k, v in sim.FACTS["positions"].items() if v == n), None)
    elif _mode == BOARD and not sim.FACTS["jetson"]:
        n = sim.FACTS["positions"].get(str(n))
    if str(n) not in sim.FACTS["pins"]:
        raise ValueError(f"The channel sent is invalid on this board: {channel}")
    if not {"input", "output"} & set(sim.FACTS["pins"][str(n)]):
        raise ValueError(f"Channel {channel} is not a GPIO")
    return n


def _ready(channel, way=None):
    n = _pin(channel)
    if n not in _set:
        raise RuntimeError("You must setup() the GPIO channel first")
    if way is not None and _set[n] != way:
        raise RuntimeError(f"The GPIO channel has not been set up as an {'INPUT' if way == IN else 'OUTPUT'}")
    return n


def setmode(mode):
    global _mode
    if mode in (TEGRA_SOC, CVM):
        sim.lacks("GPIO.setmode() with the chip's own names", "Use GPIO.BOARD or GPIO.BCM")
    if mode not in (BOARD, BCM):
        raise ValueError("An invalid mode was passed to setmode()")
    if _mode not in (None, mode):
        raise ValueError("A different mode has already been set!")
    _mode = mode


def getmode():
    return _mode


def setwarnings(flag):
    global _warn
    _warn = bool(flag)


def setup(channel, direction, pull_up_down=PUD_OFF, initial=None):
    if direction not in (IN, OUT):
        raise ValueError("An invalid direction was passed to setup()")
    pins = [_pin(c) for c in _many(channel)]
    first = _many(initial) if isinstance(initial, (list, tuple)) else [initial] * len(pins)
    if sim.FACTS["jetson"] and pull_up_down != PUD_OFF:
        warnings.warn("Jetson.GPIO ignores setup()'s pull_up_down parameter", stacklevel=2)
        pull_up_down = PUD_OFF
    for n, level in zip(pins, first):
        if n in _set and _warn:
            warnings.warn("This channel is already in use, continuing anyway.  Use GPIO.setwarnings(False) to disable warnings.", stacklevel=2)
        _set[n] = direction
        if direction == OUT:
            sim.pin_out(n, level or 0)
        else:
            sim.pin_in(n, {PUD_UP: "up", PUD_DOWN: "down"}.get(pull_up_down, "none"))


def output(channel, value):
    pins = [_ready(c, OUT) for c in _many(channel)]
    values = _many(value) if isinstance(value, (list, tuple)) else [value] * len(pins)
    if len(values) != len(pins):
        raise RuntimeError("Number of channels != number of values")
    for n, v in zip(pins, values):
        sim.pin_out(n, v)


def input(channel):  # noqa: A001
    return sim.pin_read(_ready(channel))


def cleanup(channel=None):
    global _mode
    if _mode is None:
        return
    for n in list(_set) if channel is None else [_pin(c) for c in _many(channel)]:
        if n in _events:
            _events.pop(n)["end"]()
        _pwm.pop(n, None)
        if _set.pop(n, None) is not None:
            sim.pin_in(n)
    if channel is None:
        _mode = None


def gpio_function(channel):
    return _set.get(_pin(channel), IN)


class PWM:
    def __init__(self, channel, frequency):
        self._n = _ready(channel, OUT)
        if sim.FACTS["jetson"] and "pwm" not in sim.FACTS["pins"][str(self._n)]:
            raise ValueError(f"Channel {channel} is not a PWM")
        if self._n in _pwm:
            raise RuntimeError("A PWM object already exists for this GPIO channel")
        self._duty, self._on = 0.0, False
        self.ChangeFrequency(frequency)
        _pwm[self._n] = self

    def _go(self):
        if self._on:
            sim.pin_pwm(self._n, self._hz, self._duty / 100)

    def start(self, duty_cycle):
        self._on = True
        self.ChangeDutyCycle(duty_cycle)

    def ChangeDutyCycle(self, duty_cycle):
        if not 0 <= duty_cycle <= 100:
            raise ValueError("dutycycle must have a value from 0.0 to 100.0")
        self._duty = float(duty_cycle)
        self._go()

    def ChangeFrequency(self, frequency):
        if frequency <= 0:
            raise ValueError("frequency must be greater than 0.0")
        self._hz = float(frequency)
        self._go()

    def stop(self):
        if self._on:
            self._on = False
            sim.pin_out(self._n, 0)


def add_event_detect(channel, edge, callback=None, bouncetime=None, polltime=0.2):
    n = _ready(channel, IN)
    if edge not in (RISING, FALLING, BOTH):
        raise ValueError("The edge must be set to RISING, FALLING or BOTH")
    if n in _events:
        raise RuntimeError("Conflicting edge detection already enabled for this GPIO channel")
    here = _events[n] = {"calls": [callback] if callback else [], "seen": False}

    def changed(level, t):
        if edge in (BOTH, RISING if level else FALLING):
            here["seen"] = True
            for f in here["calls"]:
                f(channel)
    here["end"] = sim.watch(n, changed, max(bouncetime or 0, 0) / 1000)


def add_event_callback(channel, callback, bouncetime=None):
    n = _ready(channel, IN)
    if n not in _events:
        raise RuntimeError("Add event detection using add_event_detect first before adding a callback")
    _events[n]["calls"].append(callback)


def remove_event_detect(channel, timeout=0.5):
    if (here := _events.pop(_pin(channel), None)) is not None:
        here["end"]()


def event_detected(channel):
    here = _events.get(_ready(channel, IN))
    sim.pass_time(sim.PIN_COST)
    if here is None:
        return False
    seen, here["seen"] = here["seen"], False
    return seen


def wait_for_edge(channel, edge, bouncetime=None, timeout=None):
    changes = sim.Changes(_ready(channel, IN))
    try:
        got = changes.wait(lambda level: edge in (BOTH, RISING if level else FALLING), None if timeout is None else timeout / 1000)
    finally:
        changes.end()
    return None if got is None else channel
