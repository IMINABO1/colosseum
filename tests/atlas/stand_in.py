"""A stand-in for an Arduino Uno on USB: it answers the real uploader as the Uno's bootloader does (optiboot, in the Arduino AVR package), and then runs what was put on it on Atlas's model of the chip, in real time.

Its port is a socket. A connection to it restarts the board, as opening an Uno's port with DTR does; one to the port after it only listens. What it can't show: USB itself, a driver, a wrong speed, and wires on the pins.

    python stand_in.py      prints its port, for ATLAS_STAND_IN, and then takes lines: press D2, release D2, unplug, plug, quit
"""
import os
import socket
import sys
import threading
import time

from atlas.elec import mcu

SYNC, OK, END = 0x14, 0x10, 0x20
FLASHES, PATIENCE, LEAVES = .375, 1.0, .081       # s: the light blinks before it listens, it waits this long, and this long after it is told to go
OLD = 1.445     # s from a reset to the program's start with that old bootloader, as it runs on Atlas's model of the chip
LONG = {0x41: 1, 0x42: 20, 0x45: 5, 0x55: 2, 0x56: 4, 0x74: 3}       # how many bytes follow each request


class StandIn:
    DOORS = 2       # a line that restarts it, and one that doesn't

    def __init__(self, program: bytes = b"", deaf=False, dull=False, signature=b"\x1e\x95\x0f", old=False):
        """deaf: nothing answers the uploader. dull: the bootloader doesn't answer, but the program runs. old: it has the bootloader of older Nanos, which waits a fixed time and can't be told to go."""
        self.old = old
        self.flash, self.deaf, self.dull, self.signature = bytearray(program.ljust(0x7E00, b"\xff")), deaf, dull, signature
        self.levels, self.uploads, self.resets, self.crashes = 0xFFFFFF, 0, 0, 0
        self.lock, self.client, self.chip, self.gone, self.knob = threading.RLock(), None, None, False, 2.5       # knob: V on the analog pins, or on each by its number
        while True:
            self.port = self._free()
            try:
                self.doors = [self._door(self.port + i) for i in range(self.DOORS)]
                break
            except OSError:
                continue
        self.address = f"net:127.0.0.1:{self.port}"
        self._start()
        threading.Thread(target=self._live, daemon=True).start()
        for door, resets in zip(self.doors, (True, False)):
            threading.Thread(target=self._meet, args=(door, resets), daemon=True).start()

    def _free(self) -> int:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _door(self, port):
        s = socket.socket()
        s.bind(("127.0.0.1", port))
        s.listen(1)
        return s

    def _meet(self, door, resets):
        while True:
            try:
                got = door.accept()[0]
            except OSError:
                return
            with self.lock:
                if self.client and self._left():
                    self._drop()
                if self.client or self.gone:
                    got.close()
                    continue
                got.setblocking(False)
                got.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.client = got
                if resets:
                    self.reset()

    def reset(self):
        with self.lock:
            self.resets += 1
            self.chip, self.mail, self.at = None, bytearray(), 0
            now = time.perf_counter()
            self.wakes, self.leaves = now + FLASHES, now + (OLD if self.old else FLASHES + PATIENCE)

    def _start(self):
        self.chip = mcu.Mcu(bytes(self.flash).rstrip(b"\xff") or b"\xff\xff") if any(b != 255 for b in self.flash[:64]) else None
        self.began, self.leaves, self.mail = time.perf_counter(), None, bytearray()
        if self.chip:
            self.chip.volts(5, 5, 5)
            self.chip.see(self.levels)

    def set(self, pin: str, high: bool):
        """What a wire on a pin does to it."""
        with self.lock:
            bit = 1 << mcu.BITS[pin]
            self.levels = self.levels | bit if high else self.levels & ~bit
            if self.chip:
                self.chip.see(self.levels)

    def unplug(self):
        with self.lock:
            self.gone = True
            self._drop()

    def plug(self):
        with self.lock:
            self.gone = False
            self._start()

    def close(self):
        self.unplug()
        for d in self.doors:
            d.close()

    def _left(self) -> bool:
        """Whether whoever had the port has let go of it, which _live may not have seen yet when this computer is busy."""
        try:
            return self.client.recv(1, socket.MSG_PEEK) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True

    def _drop(self):
        if self.client:
            self.client.close()
            self.client = None

    def _say(self, data: bytes):
        if self.client and data:
            try:
                self.client.sendall(data)
            except OSError:
                self._drop()

    def _live(self):
        while self.doors[0].fileno() >= 0:
            with self.lock:
                got = b""
                if self.client:
                    try:
                        got = self.client.recv(4096)
                        if not got:
                            self._drop()
                    except BlockingIOError:
                        pass
                    except OSError:
                        self._drop()
                now = time.perf_counter()
                if self.leaves is not None:
                    if not (self.deaf or self.dull):
                        self.mail += got
                        if now >= self.wakes:
                            self._boot(now)
                    if self.leaves is not None and now >= self.leaves:
                        self._start()
                elif self.chip:
                    if got:
                        self.chip.tell(got)
                    self._run(now - self.began)
            time.sleep(.001)

    def _run(self, until):
        while self.chip.cycle < round(until * mcu.HZ):
            why = self.chip.run(until)
            if why == mcu.VOLTS:
                self.chip.volts(self.knob.get(self.chip.asked & 15, 0) if isinstance(self.knob, dict) else self.knob, 5, 5)
            elif why == mcu.LOST:       # a real chip runs on through empty memory into the bootloader, which starts the program again
                self.crashes += 1
                return self._start()
        self._say(bytes(b for _, b in self.chip.heard()))

    def _boot(self, now):
        while self.mail:
            what = self.mail[0]
            n = 1 + (LONG.get(what, 0) if what != 0x64 else 3 + (self.mail[1] << 8 | self.mail[2]) if len(self.mail) > 3 else 9999)
            if len(self.mail) <= n:
                return
            said, end = bytes(self.mail[1:n]), self.mail[n]
            del self.mail[:n + 1]
            self.leaves = now + PATIENCE
            if end != END:
                self.leaves = now + LEAVES
                self.mail.clear()
                return
            back = b""
            if what == 0x41:
                back = bytes([{0x81: 4, 0x82: 4}.get(said[0], 3)])
            elif what == 0x55:
                self.at = (said[0] | said[1] << 8) * 2
            elif what == 0x56:
                back = b"\0"
            elif what == 0x75:
                back = self.signature
            elif what == 0x64:
                self.flash[self.at:self.at + len(said) - 3] = said[3:]
                self.uploads += self.at == 0
            elif what == 0x74:
                back = bytes(self.flash[self.at:self.at + (said[0] << 8 | said[1])])
            elif what == 0x51:
                self.leaves = now + (PATIENCE if self.old else LEAVES)
            self._say(bytes([SYNC]) + back + bytes([OK]))


if __name__ == "__main__":
    s = StandIn()
    print(s.address, flush=True)
    for line in sys.stdin:
        do, _, pin = line.strip().partition(" ")
        if do in ("press", "release"):
            s.set(pin, do == "release")
        elif do in ("unplug", "plug"):
            getattr(s, do)()
        elif do == "quit":
            break
    os._exit(0)
