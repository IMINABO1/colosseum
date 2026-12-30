"""A stand-in for an ESP32-DevKitC on USB: it answers Espressif's real uploader as the chip's own loader does, and then runs what was put on it on Atlas's model of the chip.

Its port is a socket. A connection to it restarts the program, as the wires DTR and RTS do on a real one; one to the port after it only listens; one to the port after that starts the loader, which holding BOOT during a restart does.
What it can't show: USB itself, a driver, a wrong speed, those two wires, and wires on the pins. It runs slower than a real one if this computer is busy.
"""
import hashlib
import socket
import struct
import threading
import time
import zlib

from stand_in import StandIn

from atlas.elec import esp, mcu

SIZE = 0x400000
MAGIC = {"esp32": 0x00F01D83, "esp32s2": 0x000007C6, "esp32s3": 9, "esp32c3": 0x6921506F}        # what tells the uploader which chip it is, at 0x40001000
NUMBER = {"esp32s3": 9, "esp32c3": 5}       # and how the newer ones answer when they are asked
REGISTERS = {0x3FF40014: 347, 0x3FF42080: 0x1640EF, 0x3FF5A004: 0xC4000001, 0x3FF5A008: 0x0024, 0x60002058: 0x1640EF}     # its 40 MHz crystal, a flash memory of 4 MB, and its own number
SYNC, READ, WRITE, MEM_BEGIN, MEM_END, MEM_DATA, BAUD = 8, 10, 9, 5, 6, 7, 15
BEGIN, DATA, END, ZIP_BEGIN, ZIP_DATA, ZIP_END, MD5, SECURITY = 2, 3, 4, 16, 17, 18, 19, 20
AT_REST = 1 << 0 | 1 << 1 | 1 << 3 | 1 << 5 | 1 << 14 | 1 << 15      # the pins that are pulled up as it starts


class StandInEsp(StandIn):
    DOORS = 3       # the last is for the uploader

    def __init__(self, program: bytes = b"", deaf=False, kind="esp32", spoils=False):
        """deaf: nothing answers the uploader. kind: which chip it says it is; only an ESP32 then also runs what it got. spoils: a byte of what is written comes out wrong."""
        self.kind, self.spoils, self.loading, self.inbox, self.stub, self.unzip = kind, spoils, False, bytearray(), False, None
        super().__init__(deaf=deaf)
        with self.lock:
            self.flash = bytearray(program.ljust(SIZE, b"\xff"))
            self._start()
        threading.Thread(target=self._load, args=(self.doors[2],), daemon=True).start()

    # its program

    def reset(self):
        self.resets += 1
        self._start()

    def _start(self):
        if getattr(self, "chip", None):
            self.chip.close()
        self.chip, self.loading = None, False
        if self.kind == "esp32" and any(b != 255 for b in self.flash[0x1000:0x1040]):
            self.chip = esp.Esp(bytes(self.flash))
            self.chip.wire(0)
            self.chip.see(AT_REST)
            self.chip.boot()
        self.began, self.leaves, self.at = time.perf_counter(), None, 0.0

    def _run(self, until):
        # A little at a time, so that whoever talks to it doesn't wait on the lock.
        until, end = min(until, self.chip.now + .02), time.perf_counter() + .03
        while self.chip.now < until - 1e-9 and time.perf_counter() < end:
            why = self.chip.run(until)
            if why == mcu.VOLTS:
                self.chip.volts(self.knob)
            elif why == mcu.LOST:
                self.crashes += 1
                return self._start()
        self._say(bytes(b for _, b in self.chip.heard()))

    # its loader

    def _load(self, door):
        while True:
            try:
                s = door.accept()[0]
            except OSError:
                return
            with self.lock:
                if self.gone or self.client:
                    s.close()
                    continue
                if self.chip:
                    self.chip.close()
                self.chip, self.loading, self.stub = None, True, False
            s.settimeout(.2)
            rest = b""
            while not self.gone:
                try:
                    got = s.recv(65536)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not got:
                    break
                rest += got
                while rest.count(b"\xc0") >= 2:
                    _, body, rest = rest.split(b"\xc0", 2)
                    if body and not self.deaf:
                        for back in self._answer(body.replace(b"\xdb\xdc", b"\xc0").replace(b"\xdb\xdd", b"\xdb")):
                            s.sendall(b"\xc0" + back.replace(b"\xdb", b"\xdb\xdd").replace(b"\xc0", b"\xdb\xdc") + b"\xc0")
            s.close()
            with self.lock:
                self._start()

    def _answer(self, asked: bytes) -> list[bytes]:
        _, op, size, _ = struct.unpack_from("<BBHI", asked)
        body, value, data, bad = asked[8:8 + size], 0, b"", False
        words = struct.unpack_from(f"<{min(len(body) // 4, 5)}I", body)
        after = []
        if op == SECURITY:
            bad = self.kind not in NUMBER       # an ESP32 doesn't know this question
            data = b"" if bad else struct.pack("<IB7xII", 0, 0, NUMBER[self.kind], 0)
        elif op == READ:
            value = MAGIC[self.kind] if words[0] == 0x40001000 else REGISTERS.get(words[0], 0)
        elif op == SYNC:
            value = 0x20120707      # the uploader's own helper would say 0
        elif op == MEM_END:
            self.stub = True
            after = [b"OHAI"]
        elif op in (BEGIN, ZIP_BEGIN):
            self.at, self.unzip = words[3], zlib.decompressobj() if op == ZIP_BEGIN else None
            self.uploads += 1
        elif op in (DATA, ZIP_DATA):
            piece = body[16:16 + words[0]]
            if self.unzip:
                piece = self.unzip.decompress(piece)
            self.flash[self.at:self.at + len(piece)] = piece
            if self.spoils:
                self.flash[self.at] ^= 1
            self.at += len(piece)
        elif op == MD5:
            sum_ = hashlib.md5(self.flash[words[0]:words[0] + words[1]])
            data = sum_.digest() if self.stub else sum_.hexdigest().encode()
        status = bytes([bad, 5 if bad else 0]) + (b"" if self.stub and op != MEM_END else b"\0\0")
        back = struct.pack("<BBHI", 1, op, len(data) + len(status), value) + data + status
        return [back] * (8 if op == SYNC else 1) + after
