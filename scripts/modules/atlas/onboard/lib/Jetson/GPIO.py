import atlas_sim
from atlas_gpio import *  # noqa: F403
from atlas_gpio import input  # noqa: A004, F401

model = "JETSON_ORIN_NANO"
__getattr__ = atlas_sim.missing("Jetson.GPIO")
