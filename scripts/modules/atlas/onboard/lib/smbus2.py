"""smbus2: the I2C bus. smbus is the same but for its name."""
import atlas_sim as sim

__getattr__ = sim.missing("smbus2")


class i2c_msg:
    def __init__(self, address, data, length, reads):
        self.addr, self.len, self._data, self._reads = address, length, bytes(data), reads

    @classmethod
    def read(cls, address, length):
        return cls(address, b"", length, True)

    @classmethod
    def write(cls, address, buf):
        data = buf.encode() if isinstance(buf, str) else bytes(buf)
        return cls(address, data, len(data), False)

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return self.len

    def __bytes__(self):
        return self._data


class SMBus:
    def __init__(self, bus=None, force=False):
        self.fd, self.pec = None, 0
        if bus is not None:
            self.open(bus)

    def open(self, bus):
        n = int(str(bus).rpartition("-")[2])
        if str(n) not in sim.FACTS["i2c"]:
            raise FileNotFoundError(2, "No such file or directory", f"/dev/i2c-{n}")
        self.fd = n

    def close(self):
        self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _go(self, address, sent=b"", want=0):
        """It takes as long as at the usual 100 kHz: nine bits for each byte and for each address."""
        if self.fd is None:
            raise OSError(9, "Bad file descriptor")
        sent = bytes(b & 255 for b in sent)
        n = (1 + len(sent) if sent or not want else 0) + (1 + want if want else 0)
        return list(bytes.fromhex(sim.ask("i2c", cost=sim.PIN_COST + 9e-5 * n, bus=self.fd, address=address, sent=sent.hex(), want=want) or ""))

    def read_byte(self, i2c_addr, force=None):
        return self._go(i2c_addr, want=1)[0]

    def write_byte(self, i2c_addr, value, force=None):
        self._go(i2c_addr, [value])

    def write_quick(self, i2c_addr, force=None):
        self._go(i2c_addr)

    def read_byte_data(self, i2c_addr, register, force=None):
        return self._go(i2c_addr, [register], 1)[0]

    def write_byte_data(self, i2c_addr, register, value, force=None):
        self._go(i2c_addr, [register, value])

    def read_word_data(self, i2c_addr, register, force=None):
        low, high = self._go(i2c_addr, [register], 2)
        return low | high << 8

    def write_word_data(self, i2c_addr, register, value, force=None):
        self._go(i2c_addr, [register, value & 255, value >> 8 & 255])

    def read_i2c_block_data(self, i2c_addr, register, length=32, force=None):
        if length > 32:
            raise ValueError("Desired block length over 32 bytes")
        return self._go(i2c_addr, [register], length)

    def write_i2c_block_data(self, i2c_addr, register, data, force=None):
        if len(data) > 32:
            raise ValueError("Data length cannot exceed 32 bytes")
        self._go(i2c_addr, [register, *data])

    def i2c_rdwr(self, *i2c_msgs):
        """A read right after a write goes in one breath with it, which is how a register is asked for."""
        i = 0
        while i < len(i2c_msgs):
            m = i2c_msgs[i]
            after = i2c_msgs[i + 1] if i + 1 < len(i2c_msgs) else None
            if m._reads:
                m._data = bytes(self._go(m.addr, want=m.len))
            elif after is not None and after._reads and after.addr == m.addr:
                after._data = bytes(self._go(m.addr, m._data, after.len))
                i += 1
            else:
                self._go(m.addr, m._data)
            i += 1
