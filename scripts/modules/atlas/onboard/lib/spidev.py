"""spidev. Nothing in Colosseum answers on an SPI bus, so what is read is what an empty bus gives."""
import atlas_sim as sim

__getattr__ = sim.missing("spidev")


class SpiDev:
    def __init__(self, bus=None, client=None):
        self.max_speed_hz, self.mode, self.bits_per_word = 500_000, 0, 8
        self.cshigh = self.lsbfirst = self.no_cs = self.threewire = self.loop = False
        if bus is not None:
            self.open(bus, client or 0)

    def open(self, bus, device):
        sim.lacks("the SPI bus", "Nothing answers there, and all it reads is 255")

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def xfer(self, values, speed_hz=0, delay_usec=0, bits_per_word=0):
        sim.pass_time(sim.PIN_COST + 8 * len(values) / (speed_hz or self.max_speed_hz or 500_000))
        return [255] * len(values)

    xfer2 = xfer3 = xfer

    def readbytes(self, n):
        return self.xfer([0] * n)

    def writebytes(self, values):
        self.xfer(values)

    writebytes2 = writebytes
