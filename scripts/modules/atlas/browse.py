"""Every part that can be placed, sorted into groups and families, for the parts window and the assistant alike."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from .doc import CommandError
from .elec import kits, packages, programs, support
from .elec.library import DEVICES
from .importers import shelf

ATLAS, KICAD, DESIGN, MAKER = "Atlas", "KiCad", "Yours", "Maker"
SHOWN = {ATLAS: "Colosseum"}        # where the word on screen is another

SOURCES, BASIC, SWITCHES, DIODES, TRANSISTORS = "Power sources", "Basic parts", "Switches and relays", "Diodes and LEDs", "Transistors"
POWER, ANALOG, LOGIC, MEMORY, PROCESSORS = "Regulators and power", "Analog chips", "Digital logic", "Memory", "Microcontrollers and boards"
SENSORS, OUTPUTS, INTERFACES, RADIO, CONNECTORS, OTHER = "Sensors", "Displays, sound and motors", "Interfaces and isolators", "Radio", "Connectors", "Other"
MINE = "In this design"
DEV, MORE = packages.GROUP, "Add more boards"
GROUPS = (SOURCES, BASIC, SWITCHES, DIODES, TRANSISTORS, POWER, ANALOG, LOGIC, MEMORY, PROCESSORS, DEV, SENSORS, OUTPUTS, INTERFACES, RADIO, CONNECTORS, OTHER)

GROUND, BATTERIES, DC, AC, SUN, CONTROLLED = "Ground and supply symbols", "Batteries", "DC supplies", "AC and signal sources", "Solar panels", "Current and controlled sources"
LINEAR, SWITCHING, REFERENCES = "Linear voltage regulators", "Switching voltage regulators", "Voltage references"
RESISTORS, CAPACITORS, INDUCTORS, POTS, TRANSFORMERS, CRYSTALS, PROTECTION = "Resistors", "Capacitors", "Inductors", "Potentiometers", "Transformers", "Crystals and oscillators", "Fuses and surge protection"
RECTIFIERS, ZENERS, SCHOTTKYS, BRIDGES, LEDS = "Signal and rectifier diodes", "Zener diodes", "Schottky diodes", "Bridge rectifiers", "LEDs"
NPN, PNP, NMOS, PMOS, JFETS, IGBTS, THYRISTORS = "NPN transistors", "PNP transistors", "N-channel MOSFETs", "P-channel MOSFETs", "JFETs", "IGBTs", "Thyristors and triacs"
OPAMPS, COMPARATORS, CURRENT_AMPS, TIMERS = "Op-amps", "Comparators", "Current-sense amplifiers", "Timers and clocks"
GATES, FLIPFLOPS, REGISTERS, COUNTERS, SELECTORS, BUFFERS, ADDERS = "Logic gates", "Flip-flops and latches", "Shift registers", "Counters", "Decoders and multiplexers", "Buffers and drivers", "Adders and other logic"
SEGMENTS, SOUND, MOTORS, LAMPS, SCREENS = "7-segment and character displays", "Speakers, buzzers and microphones", "Motors", "Lamps and heaters", "Screens"
OPTO, HEADERS, TERMINALS, BUTTONS, SWITCH, RELAYS = "Optocouplers and isolators", "Pin headers and general connectors", "Screw terminals", "Push buttons", "Switches", "Relays"
BOARDS, HEAT, LIGHT, SENSE_CURRENT, SENSE_VOLTAGE, MAGNETIC = "Ready-made boards", "Temperature sensors", "Light sensors", "Current and power sensors", "Voltage sensors", "Magnetic sensors"

# Words people search for that a part's own text may not hold.
WORDS = {GROUND: "voltage source gnd earth 0v vcc vdd net", BATTERIES: "voltage source dc power cell", DC: "voltage source power", AC: "voltage source alternating current mains wave generator clock",
         SUN: "voltage source power pv", CONTROLLED: "voltage source", LINEAR: "ldo power", SWITCHING: "buck boost step-down step-up dc-dc smps power", RESISTORS: "ohm", INDUCTORS: "coil choke",
         POTS: "variable resistor trimmer", PROTECTION: "tvs varistor polyfuse breaker", OPAMPS: "operational amplifier", LEDS: "light", SELECTORS: "mux demux", HEAT: "thermistor thermometer",
         LIGHT: "photo optical ldr", SOUND: "audio", SENSE_CURRENT: "ammeter", BOARDS: "module dev kit development", CRYSTALS: "clock resonator"}

OWN = {
    (SOURCES, BATTERIES): "BATTERY", (SOURCES, DC): "SUPPLY", (SOURCES, SUN): "PV", (SOURCES, AC): "SIGNAL CLOCK PATTERN MAINS_120 MAINS_230 THREE_PHASE", (SOURCES, CONTROLLED): "ISOURCE VCVS VCCS CCVS CCCS",
    (BASIC, RESISTORS): "R", (BASIC, CAPACITORS): "C CP SUPERCAP", (BASIC, INDUCTORS): "L TLINE", (BASIC, PROTECTION): "FUSE VARISTOR", (BASIC, CRYSTALS): "CRYSTAL", (BASIC, TRANSFORMERS): "TRANSFORMER TRANSFORMER_CT",
    (BASIC, POTS): "POT", (SWITCHES, SWITCH): "SWITCH SWITCH_SPDT", (SWITCHES, BUTTONS): "PUSHBUTTON", (SWITCHES, RELAYS): "RELAY", (SENSORS, HEAT): "THERMISTOR", (SENSORS, LIGHT): "LDR",
    (SENSORS, SENSE_CURRENT): "INA169_BREAKOUT", (SENSORS, SENSE_VOLTAGE): "F031-06", (SENSORS, "Distance sensors"): "SONAR", (SENSORS, "Motion and position sensors"): "ENCODER MPU6050",
    (DIODES, RECTIFIERS): "D 1N4148 1N5408 DIAC", (DIODES, SCHOTTKYS): "1N5819 SS34", (DIODES, LEDS): "LED LED_RED LED_YELLOW LED_BLUE LED_WHITE LED_IR", (DIODES, ZENERS): "ZENER ZENER_3V3 ZENER_5V1 ZENER_9V1 ZENER_12V",
    (DIODES, BRIDGES): "BRIDGE", (TRANSISTORS, NPN): "NPN 2N2222 BC547 TIP31 TIP120", (TRANSISTORS, PNP): "PNP 2N2907 BC557", (TRANSISTORS, NMOS): "NMOS 2N7000 IRLZ44N IRF520 IRF540N", (TRANSISTORS, PMOS): "PMOS IRF9540",
    (TRANSISTORS, JFETS): "NJFET PJFET", (TRANSISTORS, IGBTS): "IGBT", (TRANSISTORS, THYRISTORS): "SCR TRIAC", (INTERFACES, OPTO): "OPTO",
    (OUTPUTS, MOTORS): "MOTOR SERVO", (OUTPUTS, LAMPS): "LAMP", (OUTPUTS, SOUND): "SPEAKER BUZZER", (OUTPUTS, SEGMENTS): "SEVEN_SEG_CC SEVEN_SEG_CA", (OUTPUTS, SCREENS): "OLED", (OTHER, "General"): "DEVICE",
    (ANALOG, OPAMPS): "OPAMP LM358 LM741 TL072 NE5532 MCP6002 OPAMP_IDEAL", (ANALOG, CURRENT_AMPS): "INA169", (ANALOG, COMPARATORS): "LM393", (ANALOG, TIMERS): "NE555",
    (PROCESSORS, "Microchip AVR"): "ATMEGA328P", (PROCESSORS, BOARDS): "ARDUINO_UNO ARDUINO_NANO ESP32_DEVKITC ESP32_S3_DEVKITC JETSON_ORIN_NANO RASPBERRY_PI_5",
    (POWER, LINEAR): "LDO LM7805 LM7809 LM7812 AMS1117_3V3 LM317", (POWER, SWITCHING): "BUCK BOOST", (CONNECTORS, TERMINALS): "TERMINAL", (CONNECTORS, HEADERS): "HEADER",
    (LOGIC, GATES): "74HC00 74HC02 74HC04 74HC08 74HC14 74HC32 74HC86 GATE", (LOGIC, FLIPFLOPS): "74HC74 74HC73 74HC273 CD4013 DFF JKFF SRLATCH", (LOGIC, SELECTORS): "74HC138 74HC238 74HC157 CD4511", (LOGIC, COUNTERS): "74HC161 74HC393 CD4017 CD4040",
    (LOGIC, ADDERS): "74HC283", (LOGIC, REGISTERS): "74HC595 74HC164 74HC165",
}
OWN = {t: place for place, types in OWN.items() for t in types.split()}
# Where Atlas's kinds of part go when a new one isn't listed above.
KINDS = {"Passive": BASIC, "Semiconductor": TRANSISTORS, "Source": SOURCES, "Input": SWITCHES, "Load": OUTPUTS, "Integrated circuit": ANALOG, "Power": POWER, "Module": PROCESSORS, "Connector": CONNECTORS, "Digital": LOGIC}

# KiCad's sub-libraries, by how their names begin. The longest beginning that fits wins.
LIBRARIES = {
    "74": LOGIC, "4xxx": LOGIC, "Buffer": (LOGIC, BUFFERS), "Logic_LevelTranslator": (LOGIC, "Level translators"), "Logic_Programmable": (LOGIC, "Programmable logic"), "CPLD": (LOGIC, "Programmable logic"), "FPGA": (LOGIC, "FPGAs"),
    "Amplifier_Operational": (ANALOG, OPAMPS), "Amplifier_Buffer": (ANALOG, OPAMPS), "Amplifier_Audio": (ANALOG, "Audio amplifiers"), "Audio": (ANALOG, "Audio chips"), "Amplifier_Current": (ANALOG, CURRENT_AMPS),
    "Amplifier": (ANALOG, "Instrumentation and other amplifiers"), "Analog": (ANALOG, "Other analog chips"), "Analog_ADC": (ANALOG, "Analog-to-digital converters"), "Analog_DAC": (ANALOG, "Digital-to-analog converters"),
    "Analog_Switch": (ANALOG, "Analog switches"), "Comparator": (ANALOG, COMPARATORS), "Timer": (ANALOG, TIMERS), "Potentiometer_Digital": (ANALOG, "Digital potentiometers"), "Video": (INTERFACES, "Video"),
    "Battery_Management": (POWER, "Battery chargers and monitors"), "Converter_ACDC": (POWER, "AC to DC modules"), "Converter_DCDC": (POWER, "DC to DC modules"), "Driver_FET": (POWER, "MOSFET drivers"),
    "Power_Management": (POWER, "Power switches and managers"), "Power_Protection": (POWER, "Protection chips"), "Power_Supervisor": (POWER, "Supervisors and resets"), "Reference_Voltage": (POWER, REFERENCES),
    "Reference_Current": (POWER, "Current regulators"), "Regulator_Current": (POWER, "Current regulators"), "Regulator_Linear": (POWER, LINEAR), "Regulator_Controller": (POWER, "Regulator controllers"),
    "Regulator_Switching": (POWER, SWITCHING), "Regulator_SwitchedCapacitor": (POWER, "Charge pumps"),
    "Connector": CONNECTORS, "Jumper": (SWITCHES, "Jumpers"), "Switch": SWITCHES, "Relay": (SWITCHES, RELAYS), "Relay_SolidState": (SWITCHES, "Solid-state relays"),
    "MCU": PROCESSORS, "CPU": (PROCESSORS, "Processors"), "GPU": (PROCESSORS, "Processors"), "DSP": (PROCESSORS, "Signal processors"), "Memory": MEMORY,
    "Diode": DIODES, "Diode_Bridge": (DIODES, BRIDGES), "Diode_Laser": (DIODES, "Laser diodes"), "LED": (DIODES, LEDS),
    "Transistor": TRANSISTORS, "Transistor_Array": (TRANSISTORS, "Transistor arrays"), "Transistor_Power_Module": (TRANSISTORS, "Power modules"), "Triac_Thyristor": (TRANSISTORS, THYRISTORS), "Transistor_IGBT": (TRANSISTORS, IGBTS),
    "Valve": (TRANSISTORS, "Vacuum tubes"), "Display": (OUTPUTS, SCREENS), "Display_Character": (OUTPUTS, SEGMENTS), "Driver_Display": (OUTPUTS, "Display drivers"), "Driver_LED": (OUTPUTS, "LED drivers"),
    "Driver_Motor": (OUTPUTS, "Motor drivers"), "Motor": (OUTPUTS, MOTORS), "Driver": (OTHER, "General"), "Interface": INTERFACES, "Fiber_Optic": (INTERFACES, "Optical"), "Isolator": (INTERFACES, OPTO), "Security": (INTERFACES, "Security chips"),
    "Filter": (BASIC, "Filters"), "Oscillator": (BASIC, CRYSTALS), "Transformer": (BASIC, TRANSFORMERS), "RF": RADIO, "Sensor": SENSORS, "Mechanical": (OTHER, "Mechanical"),
}
NAMES = {"Connector": HEADERS, "Connector_Generic": HEADERS, "Connector_Audio": "Audio connectors", "Interface": "Other interfaces", "Interface_CAN_LIN": "CAN and LIN", "Interface_UART": "Serial, RS-232 and RS-485", "Interface_USB": "USB",
         "Interface_HID": "USB", "Interface_LineDriver": "Line drivers", "Interface_CurrentLoop": "Line drivers", "Interface_Expansion": "Port expanders", "Interface_Telecom": "Other interfaces",
         "Sensor": "Other sensors", "Sensor_Temperature": HEAT, "Sensor_Optical": LIGHT, "Sensor_Current": SENSE_CURRENT, "Sensor_Energy": SENSE_CURRENT, "Sensor_Voltage": SENSE_VOLTAGE, "Sensor_Audio": "Sound sensors", "Sensor_Magnetic": MAGNETIC,
         "Sensor_Motion": "Motion and position sensors", "RF": "Radio chips", "RF_AM_FM": "AM and FM", "RF_GPS": "GPS", "RF_GSM": "Mobile phone", "RF_Module": "Radio modules", "RF_NFC": "NFC and RFID", "RF_RFID": "NFC and RFID", "RF_WiFi": "Wi-Fi",
         "RF_Bluetooth": "Bluetooth", "RF_ZigBee": "ZigBee", "RF_Amplifier": "Radio amplifiers", "RF_Filter": "Radio filters", "RF_Mixer": "Radio mixers", "RF_Switch": "Radio switches"}
MAKERS = (("MCU_ST_STM32", "ST STM32"), ("MCU_ST_STM8", "ST STM8"), ("MCU_Microchip_(ATmega|ATtiny|AVR)", "Microchip AVR"), ("MCU_Microchip_PIC", "Microchip PIC"), ("MCU_Microchip_SAM", "Microchip SAM"), ("MCU_Microchip_8051|MCU_STC|MCU_Intel", "8051 and Intel"),
          ("MCU_NXP", "NXP"), ("MCU_Texas", "Texas Instruments"), ("MCU_Espressif", "Espressif ESP32"), ("MCU_RaspberryPi", "Raspberry Pi RP2040"), ("MCU_Nordic", "Nordic"), ("MCU_Module", BOARDS))
# What a part's own words say about its family, for sub-libraries that hold many kinds. The first that fits wins.
SAYS = {
    LOGIC: ((r"shift.?reg|\bSR\b|shifter", REGISTERS), (r"counter|divider", COUNTERS), (r"flip.?flop|latch|\bD?FF\b|register", FLIPFLOPS), (r"decoder|encoder|multiplex|\bmux|demux|selector|\bdecod", SELECTORS),
            (r"\b(n?and|x?n?or|inverter|invert|not|gate|schmitt)s?\b", GATES), (r"buffer|driver|transceiver|3-?state", BUFFERS), (r"", ADDERS)),
    DIODES: ((r"zener", ZENERS), (r"\btvs\b|transient|\besd\b|suppress|transil", "TVS and ESD diodes"), (r"schottky", SCHOTTKYS), (r"photo", "Photodiodes"), (r"", RECTIFIERS)),
    TRANSISTORS: ((r"igbt", IGBTS), (r"jfet", JFETS), (r"(dual|complementary|n.{0,3}p).{0,12}channel.*p.?channel|n/p", "Dual and paired transistors"), (r"p.?(channel|mos)|pmos", PMOS), (r"n.?(channel|mos)|nmos|mosfet|hemt|gan", NMOS),
                  (r"npn/pnp|npn.*pnp|npn/npn|pnp/pnp", "Dual and paired transistors"), (r"pnp", PNP), (r"npn", NPN), (r"", "Other transistors")),
    SWITCHES: ((r"push|button|tact", BUTTONS), (r"", SWITCH)),
    CONNECTORS: ((r"screw|terminal block", TERMINALS), (r"usb", "USB connectors"), (r"\b(rj|ethernet|8p8c|6p)", "Network and phone connectors"), (r"\bd-?sub|\bdb?\d+\b|vga|hdmi|dvi|displayport", "D-sub and video connectors"),
                 (r"coax|\bbnc|\bsma\b", "Coaxial connectors"), (r"\bsd\b|sim\b|card|m\.2|pci|sata", "Card and drive connectors"), (r"barrel|jack|power|mains|\biec", "Power connectors"), (r"", HEADERS)),
}
# KiCad's own general symbols.
GENERAL = (
    (r"R_Photo", SENSORS, LIGHT), (r"R_(Pot|Trim|Var)", BASIC, POTS), (r"R(_|$)|VoltageDivider|Memristor", BASIC, RESISTORS), (r"C(_|$)", BASIC, CAPACITORS), (r"L(_|$)|Ferrite|DelayLine", BASIC, INDUCTORS), (r"Crystal|Resonator", BASIC, CRYSTALS),
    (r"Transformer", BASIC, TRANSFORMERS), (r"Fuse|Polyfuse|Circuit|GDT|SparkGap|Varistor|D_TVS", BASIC, PROTECTION), (r"Filter", BASIC, "Filters"), (r"Battery", SOURCES, BATTERIES), (r"Solar", SOURCES, SUN),
    (r"LED", DIODES, LEDS), (r"D_Bridge", DIODES, BRIDGES), (r"D_Laser", DIODES, "Laser diodes"), (r"D_(Photo|SiPM|Rad)", DIODES, "Photodiodes"), (r"D_Zener", DIODES, ZENERS), (r"D_Schottky", DIODES, SCHOTTKYS), (r"D(_|$)|DIAC", DIODES, RECTIFIERS),
    (r"Q_(SCR|Triac)", TRANSISTORS, THYRISTORS), (r"Q_Photo", SENSORS, LIGHT), (r"Q_NIGBT", TRANSISTORS, IGBTS), (r"Q_.JFET", TRANSISTORS, JFETS), (r"Q_NMOS", TRANSISTORS, NMOS), (r"Q_PMOS", TRANSISTORS, PMOS), (r"Q_NPN", TRANSISTORS, NPN),
    (r"Q_PNP", TRANSISTORS, PNP), (r"Q_", TRANSISTORS, "Other transistors"), (r"Thermistor|Thermocouple", SENSORS, HEAT), (r"Hall", SENSORS, MAGNETIC), (r"RotaryEncoder", SWITCHES, "Rotary encoders"),
    (r"Speaker|Buzzer|Microphone|Earphone", OUTPUTS, SOUND), (r"Lamp|Heater|Peltier", OUTPUTS, LAMPS), (r"Electromagnetic|Galvanometer", OUTPUTS, MOTORS), (r"Antenna|RFShield|Circulator", RADIO, "Antennas and shields"),
    (r".*meter|Oscilloscope|FrequencyCounter", OTHER, "Meters"), (r"", OTHER, "General"))
VARIANT = re.compile(r"_(Small|45deg|Filled|US|Split|Parallel|MountingPin)(_|$)")
RATING = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?) ?(m|k|µ|u)?(V|A|W|Hz|MHz|GHz|kHz|KB|MB|bit)(?![A-Za-z0-9])")
SUPPLIES = (("GND", "Ground, the 0 V every voltage is measured from"), ("VCC", "The main supply"), ("+5V", "5 V supply"), ("+3V3", "3.3 V supply"), ("+12V", "12 V supply"), ("VBAT", "Battery supply"))


@dataclass(slots=True)
class Item:
    id: str             # a device type, a "Library:Name" of KiCad's, "board:…" of the Arduino tools, "more:…" for a way to get more of those, or "net:GND" for a symbol that names a net
    name: str
    about: str
    group: str
    family: str
    source: str
    package: str = ""
    pins: int = 0
    simulates: bool = False     # with a processor on it, also its program
    board: bool = False
    variant: bool = False
    text: str = field(default="", repr=False)
    kind: str = field(default="", repr=False)
    place: str = field(default="", repr=False)

    def __post_init__(self):
        # Most power chips aren't regulators, so their group's name mustn't make them answer to "regulator".
        self.kind = f"{self.family} {WORDS.get(self.family, '')}".lower()
        self.place = f"{'power' if self.group == POWER else self.group} {self.kind}".lower()
        self.text = f"{self.id} {self.name} {self.about} {self.package} {self.text} {self.place}".lower()
        self.text += " " + " ".join(f"{m[1]}{m[2] or ''}{m[3]}" for m in RATING.finditer(self.about)).lower()     # "3.3 V" is also found as 3.3v

    @property
    def drawn(self) -> bool:
        """Whether it is a processor of KiCad's, which is a symbol and no more."""
        return self.source == KICAD and self.group == PROCESSORS

    @property
    def tags(self) -> list[str]:
        """Short facts to show beside the part: its package, then its ratings. Each finds more like it when searched for."""
        if self.id.startswith(("net:", "board:", "more:")):
            return []
        ratings = [f"{m[1]}{m[2] or ''}{m[3]}" for m in RATING.finditer(self.about)]
        return [t for t in dict.fromkeys([self.package, *ratings]) if t and t.lower() in self.text][:7]

    @property
    def brief(self) -> str:
        """What it is, without what the name and tags already say."""
        said = {t.lower() for t in self.tags}
        kept = []
        for piece in self.about.replace(f" {self.name}", "").split(", "):
            words = whole = piece.split(" ")
            while words and words[0].lower() in said:
                words = words[1:]
            if words and (words == whole or not re.fullmatch(r"[IVP][a-zA-Z]{1,3}", " ".join(words))):     # the Vds of "200V Vds"
                kept.append(" ".join(words))
        return ", ".join(kept)


def _says(group: str, text: str) -> str:
    return next(family for pattern, family in SAYS[group] if re.search(pattern, text, re.I))


@lru_cache(maxsize=512)
def _library(lib: str):
    return LIBRARIES[max((k for k in LIBRARIES if lib.startswith(k)), key=len, default="Mechanical")]


def _place(lib: str, name: str, about: str) -> tuple[str, str]:
    if lib == "Device":
        return next((g, f) for pattern, g, f in GENERAL if re.match(pattern, name))
    where = _library(lib)
    if isinstance(where, tuple):
        return where
    if lib in NAMES and lib != "Connector":
        return where, NAMES[lib]
    if where == PROCESSORS:
        return where, next((f for pattern, f in MAKERS if re.match(pattern, lib)), "Other makers")
    if where in SAYS:
        return where, _says(where, f"{name} {about}")
    kind = lib.partition("_")[2].replace("_", " ")
    return where, f"{kind} sensors" if where == SENSORS else kind or "General"


@lru_cache(maxsize=1)
def _always() -> tuple[Item, ...]:
    runs = lambda d: not programs.board_of(d) or support.runs(programs.board_of(d))
    out = [Item(f"net:{n}", n, about, SOURCES, GROUND, ATLAS, simulates=True) for n, about in SUPPLIES]
    for t, d in DEVICES.items():
        group, family = OWN.get(t) or OWN.get(t.partition("_")[0]) or (KINDS.get(d.category, OTHER), "General")
        fp = d.footprint if isinstance(d.footprint, str) else ""
        out.append(Item(t, t, d.title, group, family, ATLAS, _package(fp or ""), len(d.pins), bool(d.model) and runs(d) or d.category == "Connector", bool(d.footprint)))
    like = {}
    for id_, r in shelf.index().items():
        lib, _, name = id_.partition(":")
        if r["about"] and _library(lib) == LOGIC:
            like.setdefault(_number(name), _place(lib, name, f"{r['about']} {r['words']}"))
    for id_, r in shelf.index().items():
        lib, _, name = id_.partition(":")
        group, family = _place(lib, name, f"{r['about']} {r['words']}")
        if group == LOGIC and not r["about"]:
            group, family = like.get(_number(name), (group, family))
        out.append(Item(id_, name, r["about"], group, family, KICAD, _package(r["package"]), r["pins"], r["simulates"], r["board"],
                        lib.endswith(("_IEEE", "_Shielded", "_MountingPin")) or bool(VARIANT.search(name)), text=r["words"]))
    return tuple(out)


def _boards() -> tuple[Item, ...]:
    return _boards_of(packages.every(), tuple(packages.missing()))


@lru_cache(maxsize=1)
def _boards_of(all_, missing) -> tuple[Item, ...]:
    """The boards of the Arduino tools, and the ways to get more of them."""
    out, needs = [], {}
    for k in all_:
        if k.fqbn:
            try:
                f = packages.facts(k.fqbn)
                about, runs = f"Ready to use, {f.mcu.upper()}", bool(f.chip)
            except CommandError as e:
                about, runs = f"Can't be used: {e}", False
        else:
            if k.core not in needs:
                needs[k.core] = packages.kit(k.core)
            about, runs = f"Needs a download of {kits.size(needs[k.core].down)}", False
        out.append(Item(k.id, k.name, about, DEV, k.brand, MAKER, simulates=runs, text=f"{k.core} {k.fqbn} board arduino"))
    if missing:
        out.append(Item("more:lists", "Get more brands", f"{', '.join(missing)}. This fetches the lists of their boards", DEV, MORE, MAKER))
    out.append(Item("more:own", "Add your own board", "A custom board, by the chip or board its programs are compiled for", DEV, MORE, MAKER))
    out.append(Item("more:link", "Add a brand by its link", "The package link that a brand gives for the Arduino IDE", DEV, MORE, MAKER))
    out.append(Item("more:file", "Open boards.json", "The settings file with your own boards and links", DEV, MORE, MAKER))
    return tuple(out)


def _number(name: str) -> str:
    """What a logic chip does goes by its number: a 7405 and a 74LS05 are the same."""
    m = re.match(r"(?:74|54)[A-Z]*(\d+)|(?:CD|HEF|MC1)?(4\d+)", name)
    return name if not m else f"74{m[1]}" if m[1] else m[2]


def _package(footprint: str) -> str:
    """The short name of a footprint, such as SOT-23 for Package_TO_SOT_SMD:SOT-23, or nothing if it has no well-known one."""
    name = re.split(r"_|-\d+EP", re.sub(r"^(D|C|R|L|LED|CP|Fuse)_", "", footprint.rpartition(":")[2]))[0]
    return name if re.fullmatch(r"[A-Za-z]*-?\d[\w-]*|[A-Za-z]+-[\w-]*\d[\w-]*|SM[ABC]F?|\w*MELF", name) and len(name) < 14 else ""


def items(data: dict | None = None) -> list[Item]:
    """All parts, starting with those the design has brought in."""
    mine = []
    for t, spec in (data or {}).get("circuit", {}).get("devices", {}).items():
        fp = spec.get("footprint")
        title = spec.get("title", t)
        mine.append(Item(t, t, "" if title == t else title, MINE, "Parts brought in", DESIGN, _package(fp["name"] if isinstance(fp, dict) else fp or ""), len(spec["pins"]), bool(spec.get("model")), bool(fp)))
    return [*mine, *_always(), *_boards()]


def search(query: str = "", data: dict | None = None, nets=True, more=False) -> list[Item]:
    """Parts that match every word, likeliest first: by name, then by kind of part, then by description. Atlas's own come before KiCad's. more: also the ways to get more boards."""
    words = query.lower().split()
    first = words[0] if words else ""
    numbered = any(c.isdigit() for c in first)      # "lm358" is a name; "voltage" is a kind of part
    order = {ATLAS: 1, MAKER: 2, KICAD: 3, DESIGN: 0}
    groups = {g: i for i, g in enumerate((MINE, *GROUPS))}
    hits = []
    for n, it in enumerate(items(data)):
        if not all(w in it.text for w in words) or not nets and it.id.startswith("net:") or not more and it.id.startswith("more:"):
            continue
        name = it.name.lower()
        rank = 0
        if words:
            starts = name.startswith(first)
            rank = (0 if name == first else 1 if starts and numbered else 2 if all(w in it.kind for w in words) else 3 if all(w in it.place for w in words)
                    else 4 if starts else 5 if any(w in it.kind for w in words) else 6 if first in name else 7)
        hits.append((rank, order[it.source], it.variant, groups[it.group] if words else n, len(name) if words and rank < 2 else 0, n, it))
    return [h[-1] for h in sorted(hits, key=lambda h: h[:-1])]


def count(found: list[Item]) -> dict[str, dict[str, int]]:
    """How many parts each group and family has, in a fixed order."""
    tally = Counter((it.group, it.family) for it in found)
    place = dict(_first_places())
    for it in _boards():
        place.setdefault((it.group, it.family), len(place))
    return {g: {f: tally[g, f] for f in sorted((f for h, f in tally if h == g), key=lambda f: place.get((g, f), 0))} for g in (MINE, *GROUPS) if any(h == g for h, _ in tally)}


@lru_cache(maxsize=1)
def _first_places() -> dict:
    out = {}
    for it in _always():
        out.setdefault((it.group, it.family), len(out))
    return out
