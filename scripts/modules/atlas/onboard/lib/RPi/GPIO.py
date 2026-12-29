import atlas_sim
from atlas_gpio import *  # noqa: F403
from atlas_gpio import input  # noqa: A004, F401

if atlas_sim.FACTS["jetson"]:
    del RPI_INFO, RPI_REVISION  # noqa: F821
__getattr__ = atlas_sim.missing("RPi.GPIO")
