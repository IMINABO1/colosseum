"""pyserial: a line to another board of the circuit that runs a program."""
import io

import atlas_sim as sim

PARITY_NONE, PARITY_EVEN, PARITY_ODD, PARITY_MARK, PARITY_SPACE = "N", "E", "O", "M", "S"
STOPBITS_ONE, STOPBITS_ONE_POINT_FIVE, STOPBITS_TWO = 1, 1.5, 2
FIVEBITS, SIXBITS, SEVENBITS, EIGHTBITS = 5, 6, 7, 8
VERSION = __version__ = "3.5"
CR, LF = b"\r", b"\n"

__getattr__ = sim.missing("serial")


class SerialException(IOError):
    pass


class SerialTimeoutException(SerialException):
    pass


class PortNotOpenError(SerialException):
    def __init__(self):
        super().__init__("Attempting to use a port that is not open")


class Serial(io.RawIOBase):
    def __init__(self, port=None, baudrate=9600, bytesize=8, parity="N", stopbits=1, timeout=None, xonxoff=False, rtscts=False, write_timeout=None, dsrdtr=False, inter_byte_timeout=None, exclusive=None):
        super().__init__()
        self.port = self.name = port
        self.baudrate, self.bytesize, self.parity, self.stopbits, self.timeout, self.write_timeout = baudrate, bytesize, parity, stopbits, timeout, write_timeout
        self.dtr = self.rts = True
        self.is_open, self._got, self._turn = False, bytearray(), None
        if port is not None:
            self.open()

    def open(self):
        if self.is_open:
            raise SerialException("Port is already open.")
        try:
            sim.ask("open", port=self.port)
        except OSError as e:
            raise SerialException(e.errno, f"could not open port {self.port}: {e.strerror}") from None
        self.is_open, self._got = True, bytearray()
        sim.ports[self.port] = self

    def close(self):
        if self.is_open:
            self.is_open = False
            sim.ports.pop(self.port, None)
            sim.ask("shut", port=self.port)

    def arrived(self, data):
        self._got += data
        if self._turn is not None:
            sim.wake(self._turn)

    def _here(self):
        if not self.is_open:
            raise PortNotOpenError()

    def _wait(self, fine):
        self._here()
        until, self._turn = None if self.timeout is None else sim.now + self.timeout, sim.me()
        try:
            while not fine():
                if not sim.park(until) and not fine():
                    break
        finally:
            self._turn = None

    def readable(self):
        return True

    def writable(self):
        return True

    @property
    def in_waiting(self):
        self._here()
        sim.pass_time(sim.PIN_COST)
        return len(self._got)

    @property
    def out_waiting(self):
        return 0

    def inWaiting(self):  # noqa: N802
        return self.in_waiting

    def isOpen(self):  # noqa: N802
        return self.is_open

    def _take(self, n):
        out, self._got = bytes(self._got[:n]), self._got[n:]
        return out

    def read(self, size=1):
        self._wait(lambda: len(self._got) >= size)
        return self._take(size)

    def read_all(self):
        return self.read(self.in_waiting)

    def read_until(self, expected=LF, size=None):
        self._wait(lambda: expected in self._got or size is not None and len(self._got) >= size)
        n = self._got.find(expected)
        n = len(self._got) if n < 0 else n + len(expected)
        return self._take(n if size is None else min(n, size))

    def readline(self, size=-1):
        return self.read_until(size=size if size is not None and size >= 0 else None)

    def write(self, data):
        self._here()
        if isinstance(data, str):
            raise TypeError(f"unicode strings are not supported, please encode to bytes: {data!r}")
        data = bytes(data)
        if data:
            sim.ask("send", port=self.port, data=data.hex())
        return len(data)

    def flush(self):
        pass

    def reset_input_buffer(self):
        self._here()
        sim.pass_time(sim.PIN_COST)
        self._got = bytearray()

    def reset_output_buffer(self):
        self._here()

    flushInput, flushOutput = reset_input_buffer, reset_output_buffer

    def __enter__(self):
        if not self.is_open:
            self.open()
        return self

    def __exit__(self, *_):
        self.close()
