import atlas_sim


class ListPortInfo:
    def __init__(self, device, description):
        self.device, self.name, self.description, self.hwid = device, device.rpartition("/")[2], description, "USB"
        self.vid = self.pid = self.manufacturer = self.serial_number = None

    def __iter__(self):
        return iter((self.device, self.description, self.hwid))

    def __str__(self):
        return f"{self.device} - {self.description}"


def comports(include_links=False):
    return [ListPortInfo(*x) for x in atlas_sim.FACTS["ports"]]
