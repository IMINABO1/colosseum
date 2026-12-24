from test_solve import build, sym, wire


def at(type, ref, x, y, rot=0, mirror=False, **props):
    return {**sym(type, ref, **props), "at": [x, y], "rot": rot, "mirror": mirror}


def solar(*extra, uno=None):
    return build(
        {"do": "set_name", "name": "Solar monitor"},
        at("PV", "PV1", 0, 0, 270), at("INA169_BREAKOUT", "U1", 14, 10), at("LAMP", "LD1", 28, -10, 270, ohms=20),
        at("F031-06", "U2", 40, 0), at("ARDUINO_UNO", "A1", 60, 8, **(uno or {"usb": True})),
        wire("PV1.+", "U1.VIN+"), wire("U1.VIN-", "LD1.1"), wire("LD1.1", "U2.VCC"),
        wire("U1.VOUT", "A1.A0"), wire("U2.S", "A1.A1"), wire("U1.VCC", "A1.5V"),
        *[{"do": "add_label", "net": "GND", "at": p, "id": f"G{i}", "to": pin} for i, (p, pin) in enumerate(
            [((0, -6), "PV1.-"), ((22, 5), "U1.GND"), ((28, -16), "LD1.2"), ((34, -4), "U2.GND"), ((46, -4), "U2.-"), ((52, 0), "A1.GND")])],
        *extra)
