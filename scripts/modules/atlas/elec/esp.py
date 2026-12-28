"""An ESP32 that runs its compiled program, from intern/atlas_mcu. It starts with the start-up code that is built into the real chip, and works like the Mcu of mcu.py: it runs ahead, stops when the circuit has to catch up, and can go back."""
from __future__ import annotations

import ctypes as C
import os
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..doc import CommandError
from . import mcu
from .programs import _symbols

HZ = 480_000_000
LOST = {1: "it crashed so badly that it couldn't even restart", 2: "its pin 12 was high as it started"}
MISSING = ("Wi-Fi", "Bluetooth", "I2S (digital sound)", "the motor PWM (MCPWM)", "the CAN bus (TWAI)", "the SD card port (SDMMC)", "Ethernet", "the encryption hardware", "touch pins", "receiving pulses with RMT, such as those of an infrared receiver",
           "SPI with DMA", "the chip's own temperature sensor", "the small extra processor (ULP)", "waking up from sleep in the way the program asks for", "the carrier wave of RMT, which infrared senders use", "the wave generator of the analog outputs", "extra memory (PSRAM)", "being an SPI slave")
WOKE, ASKED = 5, (3, 12)       # restarts that nothing is wrong with: out of deep sleep, and by the program itself
RESETS = {7: "a watchdog restarted it, because the program was stuck", 8: "a watchdog restarted it, because the program was stuck", 9: "a watchdog restarted it, because the program was stuck",
          11: "a watchdog restarted it, because the program was stuck", 13: "a watchdog restarted it, because the program was stuck", 16: "a watchdog restarted it, because the program was stuck"}
CRASHES = {0: "it reached something that isn't an instruction", 2: "it jumped to where there is no program", 3: "it read or wrote memory in a way that isn't allowed there", 6: "it divided by zero", 9: "it read a number from an address that doesn't fit its size",
           20: "it jumped to where there is no program", 28: "it read from an address where there is no memory", 29: "it wrote to an address where there is no memory", 100: "it ended itself with abort() or a failed check",
           201: "a task ran out of stack: too large variables inside its functions, or a function that calls itself too often", 202: "it crashed again while it handled a crash, most likely because a task ran out of stack",
           205: "it kept interrupts off for too long, so a watchdog stopped it", 206: "it kept interrupts off for too long, so a watchdog stopped it", 207: "it used the flash memory while that was switched off"}
REFUSED = (("esp_wifi_init", 0), ("esp_wifi_init_internal", 0), ("esp_bt_controller_init", 1))
START = 0x400076C4      # where the start-up code begins its work
UNSUPPORTED = 0x106     # the error a real one gives for something the chip doesn't have


@lru_cache(1)
def _library():
    lib, h, i, u, q, d = mcu._library(), C.c_void_p, C.c_int, C.c_uint32, C.c_uint64, C.c_double
    if not hasattr(lib, "esp_new"):
        raise CommandError(f"{mcu.FILE} is from before Atlas could run ESP32 programs. Build Atlas again with build_atlas.bat.")
    for name, back, args in (("new", h, ()), ("free", None, (h,)), ("rom", None, (h, C.c_char_p, i)), ("flash", None, (h, C.c_char_p, i)), ("kept_flash", i, (h, C.c_char_p)), ("hook", None, (h, u, i, u, i)), ("boot", None, (h, u)), ("run", i, (h, q)), ("clock", q, (h,)), ("keep", None, (h,)), ("back", None, (h,)),
                             ("pins", None, (h, C.POINTER(C.c_int64))), ("wire", None, (h, q)), ("see", None, (h, q, q)), ("edge", None, (h, q, i, i)), ("volts", None, (h, d)), ("said", i, (h, C.POINTER(C.c_uint8), C.POINTER(q), i)), ("tell", None, (h, C.c_char_p, i)),
                             ("slave", None, (h, i, i, i, i)), ("registers", i, (h, i, i, i, C.c_char_p, i)), ("story", i, (h, C.POINTER(q), i)), ("memory", None, (h, u, i, C.c_char_p)), ("look", u, (h, i, i))):
        fn = getattr(lib, f"esp_{name}")
        fn.restype, fn.argtypes = back, args
    return lib


def rom_file() -> Path | None:
    here = Path(__file__).resolve()
    spots = [os.environ.get("ATLAS_ESP32_ROM"), *(p / "atlas_deps" / "esp-rom-elfs" / "esp32_rev300_rom.elf" for p in here.parents)]
    return next((Path(p) for p in spots if p and Path(p).is_file()), None)


@lru_cache(1)
def rom() -> bytes:
    """The start-up code as it lies in the chip: 448 KB from 0x40000000. The last 64 KB of it are also at 0x3FF90000."""
    if (path := rom_file()) is None:
        raise CommandError("the ESP32's own start-up code isn't on this computer, so its programs can't be run. Download esp-rom-elfs from github.com/espressif/esp-rom-elfs/releases, and put esp32_rev300_rom.elf in atlas_deps/esp-rom-elfs.")
    elf, out = path.read_bytes(), bytearray(0x70000)

    def put(at: int, body: bytes):
        for start, size, to in ((0x40000000, 0x70000, 0), (0x3FF90000, 0x10000, 0x60000)):
            if start <= at and at + len(body) <= start + size:
                out[to + at - start:to + at - start + len(body)] = body

    first, n = struct.unpack_from("<I", elf, 28)[0], struct.unpack_from("<H", elf, 44)[0]
    for k in range(n):
        kind, at, address, _, size = struct.unpack_from("<5I", elf, first + 32 * k)
        if kind == 1 and size:
            put(address, elf[at:at + size])
    first, _, n = struct.unpack_from("<I", elf, 32)[0], *struct.unpack_from("<HH", elf, 46)
    ram = {h[3]: elf[h[4]:h[4] + h[5]] for k in range(n) if (h := struct.unpack_from("<10I", elf, first + 40 * k))[1] == 1 and h[5]}
    for k in range(0x4000D4F8, 0x4000D5C8, 16):     # its list of what it copies to its variables: from, to, and where they are kept
        start, end, source, _ = struct.unpack_from("<4I", out, k - 0x40000000)
        for at, body in ram.items():
            if start <= at < end:
                put(source + at - start, body)
    return bytes(out)


class Esp:
    def __init__(self, flash: bytes, elf: bytes = b"", seed: int = 1):
        self.lib, self._rom = _library(), rom()
        self.h = self.lib.esp_new()
        self.lib.esp_rom(self.h, self._rom, len(self._rom))
        self.lib.esp_flash(self.h, flash, len(flash))       # the rest of its 4 MB is empty
        self.lib.esp_hook(self.h, START, 2, 0, -1)
        known = _symbols(elf)
        for name, kind, more in (("panicHandler", 0, 200), ("xt_unhandled_exception", 0, 0), ("panic_abort", 3, 0), ("_Z5setupv", 4, 0)):
            if at := known.get(name):
                self.lib.esp_hook(self.h, at, kind, more, -1)
        for name, what in REFUSED:
            if at := known.get(name):
                self.lib.esp_hook(self.h, at, 1, UNSUPPORTED, what)
        self.seed, self._out = seed, (C.c_int64 * 11)(*[0] * 8, -1, -1, 0)
        self._bytes, self._when = (C.c_uint8 * 4096)(), (C.c_uint64 * 4096)()

    def boot(self):
        """Give it power. The levels of its pins have to be known, because some of them decide how it starts."""
        self.lib.esp_boot(self.h, self.seed)
        self.lib.esp_pins(self.h, self._out)

    def flash(self) -> bytes:
        """All of its flash memory, where a program can also keep things."""
        out = C.create_string_buffer(0x400000)
        self.lib.esp_kept_flash(self.h, out)
        return out.raw

    def close(self):
        if self.h:
            self.lib.esp_free(self.h)
            self.h = None

    @property
    def now(self) -> float:
        return self.lib.esp_clock(self.h) / HZ

    def run(self, until: float) -> int:
        """Go on to this moment, in seconds. Returns why it stopped, which can be before then."""
        why = self.lib.esp_run(self.h, max(round(until * HZ), 0))
        self.lib.esp_pins(self.h, self._out)
        return why

    def keep(self):
        self.lib.esp_keep(self.h)

    def back(self):
        self.lib.esp_back(self.h)

    driven = property(lambda self: self._out[0])
    high = property(lambda self: self._out[1])
    pulled = property(lambda self: self._out[2])
    sunk = property(lambda self: self._out[3])
    begun = property(lambda self: bool(self._out[10]))
    unheard = property(lambda self: self._out[6] | 0x80 if self._out[6] >= 0 else 0)
    analog = property(lambda self: {pin: self._out[8 + i] for i, pin in enumerate((25, 26)) if self._out[8 + i] >= 0})

    @property
    def asked(self) -> int:
        """The pin whose voltage it needs, or the address of what it talks to."""
        return self._out[4] & 255

    def missing(self) -> list[str]:
        return [name for k, name in enumerate(MISSING) if self._out[5] >> k & 1]

    def state(self, bit: int) -> str:
        if bit in self.analog:
            return "analog"
        return ("high" if self.high >> bit & 1 else "low") if self.driven >> bit & 1 else "pullup" if self.pulled >> bit & 1 else "pulldown" if self.sunk >> bit & 1 else "input"

    def wire(self, live: int):
        self.lib.esp_wire(self.h, live)

    def see(self, levels: int, which: int = (1 << 40) - 1):
        self.lib.esp_see(self.h, levels, which)

    def edge(self, at: float, bit: int, level: bool):
        self.lib.esp_edge(self.h, round(at * HZ), bit, int(level))

    def volts(self, volts: float):
        self.lib.esp_volts(self.h, volts)

    def slave(self, address: int, sda: int, scl: int, plain: bool = False):
        self.lib.esp_slave(self.h, address, int(plain), sda, scl)

    def registers(self, address: int, first: int, count: int) -> bytes:
        out = C.create_string_buffer(count)
        self.lib.esp_registers(self.h, address, first, count, out, 0)
        return out.raw

    def fill(self, address: int, first: int, data: bytes):
        self.lib.esp_registers(self.h, address, first, len(data), data, 1)

    def tell(self, data: bytes):
        """Send the program something over its USB port."""
        self.lib.esp_tell(self.h, data, len(data))

    def heard(self) -> list[tuple[float, int]]:
        """What it has sent over its USB port since the last time, as (seconds, byte)."""
        out = []
        while n := self.lib.esp_said(self.h, self._bytes, self._when, 4096):
            out += zip((np.ctypeslib.as_array(self._when)[:n] / HZ).tolist(), np.ctypeslib.as_array(self._bytes)[:n].tolist())
        return out

    def story(self) -> list[tuple]:
        """Crashes as ("crash", seconds, what, address, [where it was and what called that]) and restarts as ("restart", seconds, why) since the last time, in order."""
        out = (C.c_uint64 * 1024)()
        rows = [out[16 * k:16 * k + 16] for k in range(self.lib.esp_story(self.h, out, 64))]
        return sorted([("restart", r[1] / HZ, r[2]) if r[0] else ("crash", r[1] / HZ, r[3], r[4], [r[2], *(x for x in r[5:] if x)]) for r in rows], key=lambda x: x[1])

    def memory(self, at: int, count: int) -> bytes:
        out = C.create_string_buffer(count)
        self.lib.esp_memory(self.h, at, count, out)
        return out.raw

    def lost(self) -> str:
        return LOST.get(self._out[7], "")

    def look(self, core: int = 0) -> dict:
        """What a core is doing, for finding faults."""
        at = {"pc": 16, "ps": 17, "on": 18, **{f"a{k}": k for k in range(16)}, "epc1": 177, "cause": 232, "address": 238}
        return {name: self.lib.esp_look(self.h, core, k) for name, k in at.items()}
