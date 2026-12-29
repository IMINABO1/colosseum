import atlas_sim
from smbus2 import SMBus  # noqa: F401

__getattr__ = atlas_sim.missing("smbus")
