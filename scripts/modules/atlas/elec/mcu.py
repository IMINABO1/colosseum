"""An ATmega328P that runs a compiled program, from intern/atlas_mcu. It runs ahead, stops when the circuit has to catch up, and can go back."""
from __future__ import annotations

import ctypes as C
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..doc import CommandError

FILE = "atlas_mcu" + {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
HZ = 16_000_000
REACHED, PIN, LOOK, VOLTS, BUS, LOST = range(6)
BITS = {**{f"PB{i}": i for i in range(8)}, **{f"PC{i}": 8 + i for i in range(7)}, **{f"PD{i}": 16 + i for i in range(8)},
        **{f"D{i}": 16 + i for i in range(8)}, **{f"D{i}": i - 8 for i in range(8, 14)}, **{f"A{i}": 8 + i for i in range(6)}}
CHANNEL = {**{f"A{i}": i for i in range(8)}, **{f"PC{i}": i for i in range(6)}}
ENDS = {1: "it jumped to where there is no program", 2: "it reached something that isn't an instruction", 3: "it ran out of memory: the stack grew into the program's data"}


@lru_cache(1)
def _library():
    here = Path(__file__).resolve()
    spots = [p / FILE for p in here.parents] + [p / "build" / "lib" / FILE for p in here.parents]
    path = next((p for p in spots if p.is_file()), None)
    if path is None:
        raise CommandError(f"{FILE} isn't there, so programs can't be run. Build Colosseum again with build_atlas.bat.")
    lib, h, i, u, q, d = C.CDLL(str(path)), C.c_void_p, C.c_int, C.c_uint32, C.c_uint64, C.c_double
    for name, back, args in (("new", h, ()), ("free", None, (h,)), ("load", None, (h, C.c_char_p, i, i)), ("run", i, (h, q)), ("cycle", q, (h,)), ("keep", None, (h,)), ("back", None, (h,)), ("pins", None, (h, C.POINTER(u))), ("wire", None, (h, u, q)),
                             ("see", None, (h, u, u)), ("edge", None, (h, q, i, i)), ("volts", None, (h, d, d, d)), ("said", i, (h, C.POINTER(C.c_uint8), C.POINTER(q), i)), ("tell", None, (h, C.c_char_p, i)),
                             ("slave", None, (h, i, i)), ("registers", i, (h, i, i, i, C.c_char_p, i)), ("memory", None, (h, i, i, C.c_char_p))):
        fn = getattr(lib, f"mcu_{name}")
        fn.restype, fn.argtypes = back, args
    return lib


class Mcu:
    def __init__(self, program: bytes, floor: int = 0x100):
        """floor: where the memory begins that the program's own data doesn't use."""
        self.lib = _library()
        self.h = self.lib.mcu_new()
        self.lib.mcu_load(self.h, program, len(program), floor)
        self.floor, self._out, self.said = floor, (C.c_uint32 * 8)(), []
        self._bytes, self._when = (C.c_uint8 * 4096)(), (C.c_uint64 * 4096)()

    def close(self):
        if self.h:
            self.lib.mcu_free(self.h)
            self.h = None

    @property
    def cycle(self) -> int:
        return self.lib.mcu_cycle(self.h)

    @property
    def now(self) -> float:
        return self.cycle / HZ

    def run(self, until: float) -> int:
        """Go on to this moment, in seconds. Returns why it stopped, which can be before then."""
        why = self.lib.mcu_run(self.h, max(round(until * HZ), 0))
        self.lib.mcu_pins(self.h, self._out)
        return why

    def keep(self):
        """Remember everything as it is now, to go back to with back()."""
        self.lib.mcu_keep(self.h)

    def back(self):
        self.lib.mcu_back(self.h)

    driven = property(lambda self: self._out[0])
    high = property(lambda self: self._out[1])
    pulled = property(lambda self: self._out[2])
    asked = property(lambda self: self._out[3])
    unheard = property(lambda self: self._out[7])

    def state(self, bit: int) -> str:
        """What a pin does now: high, low, pullup or input."""
        return ("high" if self.high >> bit & 1 else "low") if self.driven >> bit & 1 else "pullup" if self.pulled >> bit & 1 else "input"

    def wire(self, live: int, trust: float):
        self.lib.mcu_wire(self.h, live, max(int(trust * HZ), 1))

    def see(self, levels: int, which: int = 0xFFFFFF):
        self.lib.mcu_see(self.h, levels, which)

    def edge(self, at: float, bit: int, level: bool):
        self.lib.mcu_edge(self.h, round(at * HZ), bit, int(level))

    def volts(self, volts: float, avcc: float, aref: float):
        self.lib.mcu_volts(self.h, volts, avcc, aref)

    def slave(self, address: int, plain: bool = False):
        self.lib.mcu_slave(self.h, address, int(plain))

    def registers(self, address: int, first: int, count: int) -> bytes:
        out = C.create_string_buffer(count)
        self.lib.mcu_registers(self.h, address, first, count, out, 0)
        return out.raw

    def fill(self, address: int, first: int, data: bytes):
        self.lib.mcu_registers(self.h, address, first, len(data), data, 1)

    def tell(self, data: bytes):
        """Send the program something over its serial port."""
        self.lib.mcu_tell(self.h, data, len(data))

    def heard(self) -> list[tuple[float, int]]:
        """What it has sent over its serial port since the last time, as (seconds, byte)."""
        out = []
        while n := self.lib.mcu_said(self.h, self._bytes, self._when, 4096):
            out += zip((np.ctypeslib.as_array(self._when)[:n] / HZ).tolist(), np.ctypeslib.as_array(self._bytes)[:n].tolist())
        return out

    def memory(self, at: int, count: int) -> bytes:
        out = C.create_string_buffer(count)
        self.lib.mcu_memory(self.h, at, count, out)
        return out.raw

    def spare(self) -> int:
        """How many bytes of memory were never used."""
        return self._out[6] - self.floor

    def lost(self) -> str:
        return ENDS.get(self._out[4], "")

    def lost_at(self) -> int:
        return self._out[5]
