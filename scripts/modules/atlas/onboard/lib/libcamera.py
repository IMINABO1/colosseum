import atlas_sim

atlas_sim.only_on(False, "libcamera")
__getattr__ = atlas_sim.missing("libcamera")


class Transform:
    def __init__(self, hflip=0, vflip=0, transpose=0):
        self.hflip, self.vflip, self.transpose = hflip, vflip, transpose
