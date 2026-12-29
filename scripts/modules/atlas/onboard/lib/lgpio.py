"""lgpio, which gpiozero also uses on a Raspberry Pi 5."""
import atlas_sim as sim

sim.only_on(False, "lgpio")

LOW, HIGH, TIMEOUT = 0, 1, 2
RISING_EDGE, FALLING_EDGE, BOTH_EDGES = 1, 2, 3
SET_ACTIVE_LOW, SET_OPEN_DRAIN, SET_OPEN_SOURCE, SET_PULL_UP, SET_PULL_DOWN, SET_PULL_NONE = 4, 8, 16, 32, 64, 128

__getattr__ = sim.missing("lgpio")
_chips, _claimed, _still, _i2c = set(), {}, {}, {}


class error(Exception):
    def __init__(self, value):
        super().__init__(value)
        self.value = value

    def __str__(self):
        return repr(self.value)


def _pin(handle, gpio, way=None):
    if handle not in _chips:
        raise error("unknown handle")
    if str(gpio) not in sim.FACTS["pins"]:
        raise error("bad GPIO number")
    if way is not None and _claimed.get(gpio) not in way:
        raise error("GPIO not allocated")
    return gpio


def gpiochip_open(gpiochip):
    """The header is chip 4 on a Raspberry Pi 5 with an older system, and chip 0 with a newer one."""
    if gpiochip not in (0, 4):
        raise error("can not open gpiochip")
    _chips.add(gpiochip)
    return gpiochip


def gpiochip_close(handle):
    for gpio in list(_claimed):
        gpio_free(handle, gpio)
    _chips.discard(handle)
    return 0


def gpio_claim_output(handle, gpio, level=0, lFlags=0):
    sim.pin_out(_pin(handle, gpio), level)
    _claimed[gpio] = "out"
    return 0


def gpio_claim_input(handle, gpio, lFlags=0):
    sim.pin_in(_pin(handle, gpio), "up" if lFlags & SET_PULL_UP else "down" if lFlags & SET_PULL_DOWN else "none")
    _claimed[gpio] = "in"
    return 0


def gpio_claim_alert(handle, gpio, eFlags, lFlags=0, notify_handle=None):
    return gpio_claim_input(handle, gpio, lFlags)


def gpio_free(handle, gpio):
    if _claimed.pop(_pin(handle, gpio), None) is not None:
        sim.pin_in(gpio)
    return 0


def gpio_read(handle, gpio):
    return sim.pin_read(_pin(handle, gpio, ("in", "out")))


def gpio_write(handle, gpio, level):
    sim.pin_out(_pin(handle, gpio, ("out",)), level)
    return 0


def gpio_set_debounce_micros(handle, gpio, debounce_micros):
    _still[_pin(handle, gpio)] = debounce_micros / 1e6
    return 0


def _train(handle, gpio, hz, duty, cycles):
    _pin(handle, gpio)
    _claimed[gpio] = "out"
    if hz <= 0 or duty <= 0:
        sim.pin_out(gpio, 0)
    else:
        sim.pin_pwm(gpio, hz, duty, cycles)
    return 1


def tx_pulse(handle, gpio, pulse_on, pulse_off, pulse_offset=0, pulse_cycles=0):
    whole = pulse_on + pulse_off
    return _train(handle, gpio, 1e6 / whole if whole else 0, pulse_on / whole if whole else 0, pulse_cycles)


def tx_pwm(handle, gpio, pwm_frequency, pwm_duty_cycle, pulse_offset=0, pulse_cycles=0):
    if pwm_frequency and not .1 <= pwm_frequency <= 10000:
        raise error("bad PWM frequency")
    if not 0 <= pwm_duty_cycle <= 100:
        raise error("bad PWM dutycycle")
    return _train(handle, gpio, pwm_frequency, pwm_duty_cycle / 100, pulse_cycles)


def tx_servo(handle, gpio, pulse_width, servo_frequency=50, pulse_offset=0, pulse_cycles=0):
    if pulse_width and not 500 <= pulse_width <= 2500:
        raise error("bad servo pulse width")
    return _train(handle, gpio, servo_frequency, pulse_width * servo_frequency / 1e6, pulse_cycles)


class callback:
    def __init__(self, handle, gpio, edge=RISING_EDGE, func=None):
        self._count = 0

        def changed(level, t):
            if edge & (RISING_EDGE if level else FALLING_EDGE):
                self._count += 1
                if func:
                    func(handle, gpio, level, int((t + sim.EPOCH) * 1e9))
        self._end = sim.watch(_pin(handle, gpio), changed, _still.get(gpio, 0))

    def cancel(self):
        self._end()

    def tally(self):
        sim.pass_time()
        return self._count

    def reset_tally(self):
        self._count = 0


def i2c_open(i2c_bus, i2c_address, i2c_flags=0):
    from smbus2 import SMBus
    n = len(_i2c)
    _i2c[n] = SMBus(i2c_bus), i2c_address
    return n


def i2c_close(handle):
    del _i2c[handle]
    return 0


def _with_bus(name, answers=False, block=False):
    def do(handle, *what):
        bus, address = _i2c[handle]
        try:
            got = getattr(bus, name)(address, *what)
        except OSError:
            raise error("I2C operation failed") from None
        return (len(got), bytearray(got)) if block else got if answers else 0
    return do


i2c_read_byte, i2c_read_byte_data, i2c_read_word_data = (_with_bus(f"read_{x}", True) for x in ("byte", "byte_data", "word_data"))
i2c_write_byte, i2c_write_byte_data, i2c_write_word_data = (_with_bus(f"write_{x}") for x in ("byte", "byte_data", "word_data"))
i2c_read_i2c_block_data = _with_bus("read_i2c_block_data", block=True)
i2c_write_i2c_block_data = _with_bus("write_i2c_block_data")
