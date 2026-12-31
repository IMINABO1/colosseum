"""Every board that the Arduino tools know: those whose package is on this computer, those that can be installed, and the person's own from boards.json.

What a board is called, which pins it has and how programs get onto it is read from its own package. What a package doesn't say, such as how much current a pin can give, is assumed and told as such.
"""
from __future__ import annotations

import ast
import json
import os
import platform
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..doc import CommandError
from . import boards, kits, programs

# The brands whose lists aren't Arduino's own. Each address was in the brand's documentation or answered with its list in December 2026.
LISTS = {
    "Espressif": "https://espressif.github.io/arduino-esp32/package_esp32_index.json",
    "ESP8266": "https://arduino.esp8266.com/stable/package_esp8266com_index.json",
    "Adafruit": "https://adafruit.github.io/arduino-board-index/package_adafruit_index.json",
    "Raspberry Pi Pico": "https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json",
    "SparkFun": "https://raw.githubusercontent.com/sparkfun/Arduino_Boards/main/IDE_Board_Manager/package_sparkfun_index.json",
    "Seeed Studio": "https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json",
    "Teensy": "https://www.pjrc.com/teensy/package_teensy_index.json",
    "STM32": "https://github.com/stm32duino/BoardManagerFiles/raw/main/package_stmicroelectronics_index.json",
    "bare ATmega chips (MiniCore)": "https://mcudude.github.io/MiniCore/package_MCUdude_MiniCore_index.json",
    "bare ATtiny chips (ATTinyCore)": "https://drazzy.com/package_drazzy.com_index.json",
    "WCH CH32": "https://github.com/openwch/board_manager_files/raw/main/package_ch32v_index.json"}
GROUP = "Boards you can program"
LISTS_SIZE = 3.6e6      # bytes of all of them together
# How the makers of the bigger packages are called in the list.
CALLED = {"esp32:esp32": "Espressif ESP32", "arduino": "Arduino", "adafruit": "Adafruit", "SparkFun": "SparkFun", "Seeeduino": "Seeed Studio", "rp2040": "Raspberry Pi Pico and RP2040", "esp8266": "ESP8266",
          "teensy": "Teensy", "STMicroelectronics": "STM32", "MiniCore": "Bare ATmega chips", "ATTinyCore": "Bare ATtiny chips", "WCH": "WCH CH32", "atmel-avr-xminis": "Microchip", "SiliconLabs": "Silicon Labs", "renesas": "Renesas", "industruino": "Industruino", "ozobot": "Ozobot"}
BRANDS = ("Adafruit", "SparkFun", "Seeed", "XIAO", "M5Stack", "M5", "LilyGo", "TTGO", "WEMOS", "LOLIN", "DFRobot", "FireBeetle", "Waveshare", "Heltec", "Olimex", "OLIMEX", "u-blox", "Unexpected Maker", "Arduino")
TEMPLATE = {
    "about": "Your own boards, and lists of boards that Colosseum doesn't know. Each board needs a name and what it is compiled as, which is a board of an installed package. volts and pins are only needed where they differ from that board.",
    "links": {}, "boards": [],
    "example": {"links": {"My brand": "https://example.com/package_mybrand_index.json"},
                "boards": [{"name": "My robot board", "as": "esp32:esp32:esp32s3", "volts": 3.3, "pins": {"MOTOR_LEFT": 4, "MOTOR_RIGHT": 5, "SDA": 8, "SCL": 9}}]}}


@dataclass(frozen=True)
class Kind:
    """A board in the list."""
    name: str
    core: str               # the package it is in, such as esp32:esp32
    brand: str
    fqbn: str = ""          # empty while its package isn't on this computer
    own: str = ""           # its name in boards.json, if the person described it

    @property
    def id(self) -> str:
        return f"board:{self.own and 'own:'}{self.fqbn or self.core}/{self.name}"


# ---- the person's own

def own_file() -> Path:
    return boards.yours().parent / "boards.json"


PROBLEMS: list[str] = []


def own() -> dict:
    """Their links and boards. What can't be used is left out, and PROBLEMS says why."""
    try:
        return _own(own_file().stat().st_mtime_ns)
    except OSError:
        PROBLEMS.clear()
        return {"links": {}, "boards": []}


@lru_cache(1)
def _own(_when) -> dict:
    PROBLEMS.clear()
    out = {"links": {}, "boards": []}
    try:
        got = json.loads(own_file().read_text(encoding="utf-8-sig"))
        links, mine = got.get("links") or {}, got.get("boards") or []
        if not isinstance(links, dict) or not isinstance(mine, list):
            raise ValueError("links must be names with an address, and boards a list")
    except (OSError, ValueError, AttributeError) as e:
        PROBLEMS.append(f"boards.json can't be read: {e}")
        return out
    for name, url in links.items():
        try:
            out["links"][name] = check_link(url)
        except CommandError as e:
            PROBLEMS.append(f"{name}: {e}")
    for b in mine:
        try:
            out["boards"].append(check_own(b))
        except CommandError as e:
            PROBLEMS.append(f"{b.get('name', 'a board') if isinstance(b, dict) else 'a board'}: {e}")
    return out


def check_link(url) -> str:
    if not isinstance(url, str) or not re.fullmatch(r"https://[^\s,\"']+/package_[\w.-]+_index\.json", url.strip()):
        raise CommandError("the link must begin with https:// and end with package_…_index.json, as the brand gives it for the Arduino IDE")
    return url.strip()


def check_own(b) -> dict:
    if not isinstance(b, dict) or not isinstance(b.get("name"), str) or not b["name"].strip():
        raise CommandError("a board needs a name")
    if not isinstance(b.get("as"), str) or not programs.FQBN.fullmatch(b["as"]):
        raise CommandError('"as" must say what it is compiled as, such as arduino:avr:uno')
    if (volts := b.get("volts")) is not None and not (isinstance(volts, (int, float)) and 1 <= volts <= 6):
        raise CommandError("volts must be between 1 and 6")
    pins = b.get("pins") or {}
    if not isinstance(pins, dict) or not all(re.fullmatch(r"\w+", str(k)) and re.fullmatch(r"\w+", str(v)) for k, v in pins.items()):
        raise CommandError('pins must be names with the number that programs use, such as {"SDA": 21}')
    if unknown := set(b) - {"name", "as", "volts", "pins"}:
        raise CommandError(f"it can't have {', '.join(sorted(unknown))}")
    return {"name": b["name"].strip(), "as": b["as"], "volts": volts, "pins": {str(k): str(v) for k, v in pins.items()}}


def _change(what):
    """Change boards.json, which is made if it isn't there. One that can't be read is never written over."""
    f = own_file()
    try:
        got = json.loads(f.read_text(encoding="utf-8-sig")) if f.is_file() else json.loads(json.dumps(TEMPLATE))
        what(got)
    except (ValueError, AttributeError, TypeError) as e:
        raise CommandError(f"boards.json can't be read, so nothing was changed. Correct it first: {e}") from None
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(got, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)
    _own.cache_clear()


def open_own() -> Path:
    """The file, made with an example in it if it isn't there."""
    if not own_file().is_file():
        _change(lambda got: None)
    return own_file()


def add_link(name: str, url: str):
    url = check_link(url)
    if not name.strip():
        raise CommandError("give the brand a name")
    _change(lambda got: got.setdefault("links", {}).update({name.strip(): url}))


def add_own(b: dict):
    b = check_own(b)
    facts(b["as"])
    keep = {k: v for k, v in b.items() if v}

    def put(got):
        got["boards"] = [x for x in got.get("boards") or [] if x.get("name") != b["name"]] + [keep]
    _change(put)


def links() -> dict[str, str]:
    return {**LISTS, **own()["links"]}


# ---- what the packages on this computer say

def here() -> list[str]:
    """The packages on this computer."""
    return list(_boards_txt())


def _boards_txt() -> dict[str, Path]:
    """The package folders on this computer, the newest version of each, by core."""
    base, out = programs._data(), {}
    for f in base.glob("packages/*/hardware/*/*/boards.txt") if base else ():
        core = f"{f.parents[3].name}:{f.parents[1].name}"
        if core not in out or _version(f.parent.name) > _version(out[core].name):
            out[core] = f.parent
    return out


def _version(v: str) -> tuple:
    """To compare versions by. One for testing comes before the finished one."""
    m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?(.*)", v)
    return (int(m[1]), int(m[2]), int(m[3] or 0), not m[4].startswith("-"), m[4]) if m else (0, 0, 0, False, v)


def _finished(v: str) -> tuple:
    """To find the newest version by that isn't for testing, if there is one."""
    return "-" not in v, _version(v)


@lru_cache(8)
def _read(folder: str, _when) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for ln in Path(folder, "boards.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        key, eq, value = ln.partition("=")
        if eq and not ln.startswith("#"):
            board, _, prop = key.strip().partition(".")
            if prop:
                out.setdefault(board, {})[prop] = value.strip()
    menus = out.pop("menu", {})
    return {k: v for k, v in out.items() if v.get("name") and k not in menus}


def _package(core: str) -> tuple[Path, dict[str, dict[str, str]]] | None:
    folder = _boards_txt().get(core)
    return (folder, _read(str(folder), (folder / "boards.txt").stat().st_mtime_ns)) if folder else None


@dataclass(frozen=True)
class Facts:
    """What its package says about a board."""
    fqbn: str
    name: str
    folder: Path = field(repr=False)
    props: dict = field(repr=False, hash=False)

    @property
    def mcu(self) -> str:
        return self.props.get("build.mcu", "").lower()

    @property
    def define(self) -> str:
        arch, board = self.fqbn.split(":")[1:3]
        name = self.props.get("build.board") or f"{arch}_{board}".upper()
        return f"ARDUINO_{name}" if re.fullmatch(r"\w+", name) else "ARDUINO"

    @property
    def native(self) -> bool:
        """Whether the chip itself is the USB device, so that nothing outside it can restart it."""
        return self.props.get("upload.use_1200bps_touch") == "true"

    @property
    def chip(self) -> str:
        """The chip, if it is one that Atlas has a model of and the board has it the way that model does: an ESP32 with 4 MB of flash memory and no more memory outside the chip."""
        given = self.props.get
        if self.fqbn.startswith("esp32:esp32:") and self.mcu == "esp32" and (given("build.flash_size"), given("build.flash_mode"), given("build.f_cpu")) == ("4MB", "dio", "240000000L") and "PSRAM" not in given("build.defines", ""):
            return "ESP32"
        if self.fqbn.startswith("arduino:avr:") and self.mcu == "atmega328p" and self.props.get("build.f_cpu") == "16000000L" and self.volts == 5:
            return "ATmega328P"
        return ""

    @property
    def volts(self) -> float:
        """What its pins work at. Packages don't say it, except in the names of some boards."""
        if m := re.search(r"\b(3\.3|5) ?V\b", self.props.get("_chosen", "")):
            return float(m[1])
        clock = re.match(r"\d+", self.props.get("build.f_cpu", ""))
        avr = self.mcu.startswith("at") and "sam" not in self.mcu
        return 5.0 if avr and not (clock and int(clock[0]) <= 8e6) or "renesas_uno" in self.fqbn or self.fqbn.startswith("arduino:megaavr:uno") else 3.3


def facts(fqbn: str) -> Facts:
    """What the package of a board says about it, with the first choice of each menu unless the name says another. Refuses if its package isn't here."""
    maker, arch, board, *more = fqbn.split(":")
    if (got := _package(f"{maker}:{arch}")) is None:
        raise CommandError(f"the package {maker}:{arch} isn't on this computer yet")
    folder, all_ = got
    if (mine := all_.get(board)) is None:
        raise CommandError(f"the package {maker}:{arch} has no board {board}")
    picked = dict(x.partition("=")[::2] for x in (more[0].split(",") if more else ()))
    props, chosen = {k: v for k, v in mine.items() if not k.startswith("menu.")}, {}
    for k in mine:
        if m := re.fullmatch(r"menu\.([^.]+)\.([^.]+)", k):
            chosen.setdefault(m[1], m[2])
    chosen |= {k: v for k, v in picked.items() if k in chosen}
    for menu, option in chosen.items():
        head = f"menu.{menu}.{option}."
        props |= {k.removeprefix(head): v for k, v in mine.items() if k.startswith(head)}
    props["_chosen"] = " ".join(mine.get(f"menu.{m}.{o}", "") for m, o in chosen.items() if m == "cpu")
    return Facts(fqbn, mine["name"], folder, props)


# ---- which pins

ESP = {     # the pins a program can use on a chip of Espressif's: those that its flash memory doesn't take, then those that measure voltages, from the datasheets
    "esp32": ([*range(6), *range(12, 20), 21, 22, 23, 25, 26, 27, *range(32, 40)], [0, 2, 4, *range(12, 16), 25, 26, 27, *range(32, 40)]),
    "esp32s2": ([*range(22), *range(33, 47)], range(1, 21)), "esp32s3": ([*range(22), *range(33, 49)], range(1, 21)),
    "esp32c3": ([*range(11), *range(18, 22)], range(6)), "esp32c6": (range(24), range(7)), "esp32h2": ([*range(6), *range(8, 15), *range(22, 28)], range(1, 6))}
IS_PIN = re.compile(r"(?:PIN_)?(?:[DA]\d{1,2}|TX\d?|RX\d?|SDA\d?|SCL\d?|MOSI|MISO|SCK|SS|DAC\d?|T\d{1,2}|LED_BUILTIN)|PIN_(?:WIRE_S(?:DA|CL)|SPI_(?:MOSI|MISO|SCK|SS))|GP\d+|IO\d+")
BUSES = {"SDA": "sda", "SCL": "scl", "MOSI": "mosi", "MISO": "miso", "SCK": "sck", "SS": "ss", "TX": "tx", "RX": "rx"}


class Header:
    """The names and numbers in a board's header files, read as the compiler's first pass would."""

    def __init__(self, given: dict[str, str]):
        self.said, self.pwm, self.seen = dict(given), None, set()

    def read(self, f: Path, inside: Path):
        """inside: the folder that included files have to be in."""
        if f in self.seen or not f.is_file():
            return
        self.seen.add(f)
        text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", f.read_text(encoding="utf-8", errors="replace"), flags=re.S).replace("\\\r\n", " ").replace("\\\n", " ")
        on: list[list[bool]] = []       # for each #if around here: whether this part counts, and whether one already did
        for ln in text.splitlines():
            ln = ln.strip()
            if m := re.match(r"#\s*(\w+)\s*(.*)", ln):
                what, rest = m[1], m[2].strip()
                if what in ("if", "ifdef", "ifndef"):
                    yes = (rest.split() or [""])[0] in self.said if what != "if" else self._true(rest)
                    on.append([yes != (what == "ifndef")] * 2)
                elif what in ("elif", "else") and on:
                    now = not on[-1][1] and (what == "else" or self._true(rest))
                    on[-1] = [now, on[-1][1] or now]
                elif what == "endif" and on:
                    on.pop()
                elif all(x[0] for x in on):
                    self._do(what, rest, f, inside)
            elif all(x[0] for x in on):
                for m in re.finditer(r"(?:static\s+)?const(?:expr)?\s+(?:static\s+)?(?:unsigned\s+)?\w+\s+(\w+)\s*=\s*([^;]+);", ln):
                    self.said[m[1]] = m[2].strip()

    def _do(self, what, rest, f, inside):
        if what == "define" and (m := re.match(r"(\w+)(\([^)]*\))?\s*(.*)", rest)):
            if m[1] == "digitalPinHasPWM" and m[2]:
                self.pwm = m[2].strip("() "), m[3]
            elif not m[2] or not m[2].startswith("(") or rest[len(m[1])] != "(":
                self.said[m[1]] = f"{m[2] or ''}{m[3]}".strip()
        elif what == "undef":
            self.said.pop(rest.split()[0] if rest else "", None)
        elif what == "include" and (m := re.match(r'"([^"]+)"', rest)):
            to = (f.parent / m[1]).resolve()
            if to.is_relative_to(inside.resolve()):
                self.read(to, inside)

    def _true(self, text: str) -> bool:
        text = re.sub(r"defined\s*\(?\s*(\w+)\s*\)?", lambda m: str(int(m[1] in self.said)), text)
        return bool(self.number(text, unknown=0))

    def number(self, text: str, unknown: int | None = None, deep=0) -> int | None:
        """What an expression comes to, or None if that can't be told from here."""
        if deep > 12:
            return None
        text = re.sub(r"\(\s*(?:u?int\d+_t|unsigned|int|byte|pin_size_t)\s*\)|static_cast<\w+>", " ", text)
        text = re.sub(r"\b(0[xX][\da-fA-F]+|\d+)[uUlL]+\b", r"\1", text).replace("&&", " and ").replace("||", " or ")
        text = re.sub(r"!(?!=)", " not ", text)
        lost = False

        def word(m):
            nonlocal lost
            if m[0] in ("and", "or", "not") or m[0][0].isdigit():
                return m[0]
            n = self.number(self.said[m[0]], unknown, deep + 1) if self.said.get(m[0]) else unknown
            lost |= n is None
            return str(n)
        text = re.sub(r"\b\w+\b", word, text).strip()
        if lost or not text:
            return None
        try:
            return _worked_out(ast.parse(text, mode="eval").body)
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
            return None

    def has_pwm(self, n: int) -> bool | None:
        if self.pwm is None:
            return None
        name, body = self.pwm
        got = self.number(re.sub(rf"\b{re.escape(name)}\b", str(n), body))
        return None if got is None else bool(got)


def _worked_out(e) -> int:
    if isinstance(e, ast.Constant) and isinstance(e.value, int):
        return int(e.value)
    if isinstance(e, ast.BoolOp):
        vs = [bool(_worked_out(v)) for v in e.values]
        return int(all(vs) if isinstance(e.op, ast.And) else any(vs))
    if isinstance(e, ast.UnaryOp):
        v = _worked_out(e.operand)
        return {ast.Not: lambda: int(not v), ast.USub: lambda: -v, ast.UAdd: lambda: v, ast.Invert: lambda: ~v}[type(e.op)]()
    if isinstance(e, ast.Compare):
        vs = [_worked_out(e.left), *map(_worked_out, e.comparators)]
        do = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}
        return int(all(do[type(op)](a, b) for op, a, b in zip(e.ops, vs, vs[1:])))
    if isinstance(e, ast.BinOp):
        a, b = _worked_out(e.left), _worked_out(e.right)
        if isinstance(e.op, (ast.LShift, ast.RShift)) and not 0 <= b < 64:
            raise ValueError
        do = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a // b, ast.Mod: lambda: a % b, ast.LShift: lambda: a << b, ast.RShift: lambda: a >> b,
              ast.BitOr: lambda: a | b, ast.BitAnd: lambda: a & b, ast.BitXor: lambda: a ^ b}
        if type(e.op) in do:
            return do[type(e.op)]()
    raise ValueError


def _header(f: Facts) -> Header:
    given = {"__cplusplus": "1", "ARDUINO": "10607", f.define: "1"}
    if f.mcu.startswith("esp32"):
        given |= {f"CONFIG_IDF_TARGET_{f.mcu.upper()}": "1"}
    if f.mcu in ("rp2040", "cortex-m0plus") and f.fqbn.startswith("rp2040:"):
        given |= {"PICO_RP2040": "1"}
    h, inside = Header(given), f.folder / "variants"
    where = inside / f.props.get("build.variant", "")
    for name in ("pins_arduino.h", "variant.h", f.props.get("build.variant_h", "").strip('"\\')):
        if name:
            h.read(where / name, inside)
    return h


def pins(f: Facts) -> list[dict]:
    """The signal pins of a board as programs number them: name, code for the pins file, what each can do and what else it is called. Empty if its package doesn't say it in a way that can be read."""
    h = _header(f)
    if stm := [n for n in h.said if re.fullmatch(r"P[A-K]\d{1,2}", n)]:
        # These call their pins by the chip's own names, and a program does too.
        return [{"name": n, "code": n, "can": ["input", "pullup", "output", "pwm", "interrupt", *(["analog"] if re.match(r"\(?\s*(PIN_)?A\d", h.said[n]) else [])], "note": ""} for n in sorted(stm, key=lambda n: (n[1], int(n[2:])))]
    named: dict[int, list[str]] = {}
    for name in h.said:
        if IS_PIN.fullmatch(name) and (n := h.number(name)) is not None and 0 <= n < 200:
            named.setdefault(n, []).append(name)
    esp, most = ESP.get(f.mcu), h.number("NUM_DIGITAL_PINS") or 0
    if f.mcu.startswith("esp"):
        there = set(named) & set(esp[0]) if esp else set(named)
        if esp and (len(there) < 6 or f.props.get("build.variant") == f.mcu):
            there = set(esp[0])     # the package only knows the chip, or names hardly any
    else:
        there = set(named) | set(range(min(most, 100)))
    out, taken = [], set()
    for n in sorted(there):
        words = [w.removeprefix("PIN_") for w in named.get(n, ())]
        digital = next((w for w in words if re.fullmatch(r"D\d+", w)), None)
        analog = next((w for w in words if re.fullmatch(r"A\d+", w)), None)
        if f.mcu.startswith("esp"):
            name, code = digital or (analog if f.mcu == "esp8266" else None) or f"IO{n}", str(n)
        elif f.fqbn.startswith("rp2040:"):
            name, code = f"GP{n}", str(n)
        else:
            name, code = analog or f"D{n}", analog or str(n)
        if name in taken:
            name = f"IO{n}" if f"IO{n}" not in taken else f"P{n}"
        taken.add(name)
        measures = n in esp[1] if esp else analog is not None
        only = f.mcu == "esp32" and n >= 34 or f.mcu.startswith("atmega328") and analog in ("A6", "A7") or f.mcu.startswith("esp8266") and analog is not None
        can = ["input", "interrupt"] if f.mcu == "esp32" and n >= 34 else [] if only else ["input", "pullup", "output", "interrupt", *(["pwm"] if h.has_pwm(n) is not False or f.mcu.startswith("esp") else [])]
        can += [*(["analog"] if measures else []), *dict.fromkeys(BUSES[w] for w in words if w in BUSES)]
        also = [w for w in dict.fromkeys([*words, *([str(n)] if name != f"IO{n}" and f.mcu.startswith("esp") else [])]) if w != name and not re.search(r"WIRE|SPI|^T\d", w)]
        note = f"Also called {', '.join(also)}." if also else ""
        out.append({"name": name, "code": code, "can": can, "note": f"{note} Input only.".strip() if only else note})
    return out


# ---- a board as a part of a design

GIVES = (("at", .02, .04), ("esp32", .02, .04), ("esp8266", .012, .012), ("", .008, .02))      # what a pin can give and must never, by how the chip's name begins


def type_of(name: str) -> str:
    word = re.sub(r"_+", "_", re.sub(r"\W", "_", name.upper().replace("+", "_PLUS_"), flags=re.A)).strip("_")[:40].strip("_") or "BOARD"
    return f"B_{word}" if word[0].isdigit() else word


def part(kind: Kind, circuit: dict) -> tuple[dict | None, str, list[str]]:
    """The command that adds a board to a design, its type there, and what the person should know about it. No command if the design has it already."""
    from .library import DEVICES
    f = facts(kind.fqbn)
    mine = next((b for b in own()["boards"] if b["name"] == kind.own), None) if kind.own else None
    if not mine and (known := next((t for t, d in DEVICES.items() if d.board and d.board.get("fqbn") == kind.fqbn), None)):
        return None, known, []
    signals, volts = pins(f), float(mine["volts"]) if mine and mine["volts"] else f.volts
    if mine and mine["pins"]:
        signals = _their_pins(signals, mine["pins"])
    if not signals:
        raise CommandError(f"the package of {kind.name} doesn't say its pins in a way that Colosseum can read. Describe them in boards.json: Real board, Your own boards")
    type_ = type_of(kind.name)
    five = volts > 4
    rail, half = "5V" if five else "3V3", (len(signals) + 1) // 2
    power = [("VIN", "power_in", "An unregulated supply. Not every board has it."), ("5V", "power_out", "The 5 V its USB gives."), ("GND", "ground", "")] if five else \
            [("5V", "power_out", "The 5 V its USB gives. Some boards call it VBUS or USB."), ("3V3", "power_out", "What the chip runs at."), ("GND", "ground", "")]
    rows = [{"name": n, "type": t, "side": "left", "note": note, **({"takes_power": True} if t == "power_out" else {}), "optional": True} for n, t, note in power]
    rows += [{**p, "type": "bidirectional" if "output" in p["can"] else "input", "side": "left" if i < half else "right", "optional": True} for i, p in enumerate(signals)]
    for i, p in enumerate(rows):
        p["num"] = str(i + 1)
    _, good, most = next(g for g in GIVES if f.mcu.startswith(g[0]) and not (g[0] == "at" and "sam" in f.mcu))
    amps = .24 if f.mcu.startswith("esp") else .05
    names = [p["name"] for p in signals if "output" in p["can"] or f.mcu == "esp32"]
    model = [["USB", "5V", "GND", "$usb"], ["LOAD", rail, "GND", "$amps", volts * .9, volts * 1.1, volts * 1.2], ["MCU", rail, "GND", names, "$pins"],
             ["REG", "VIN", "5V", "GND", 5.0, 1.2, "$reg_amps", {"v_in_max": 12.0, "iq": .005, "theta": 90.0}] if five else ["REG", "5V", "3V3", "GND", volts, .5, "$reg_amps", {"v_in_max": 6.0, "iq": .005, "theta": 90.0}]]
    assumed = {"amps": f"it draws {amps * 1000:.0f} mA", "reg_amps": "its regulator gives 500 mA", "io_amps_rec": f"a pin gives up to {good * 1000:.0f} mA"}
    if not (mine and mine["volts"]):
        assumed["volts"] = f"its pins work at {volts:g} V"
    spec = {"do": "define_device", "type": type_, "title": kind.name, "ref": "A", "pins": rows, "model": model, "footprint": None, "source": "",
            "props": {"part": kind.name, "usb": False, "amps": amps, "pins": {}, "io_amps_rec": good, "io_amps_max": most, "reg_amps": .5, "volts": volts}, "units": {"amps": "A", "io_amps_rec": "A", "io_amps_max": "A", "reg_amps": "A", "volts": "V"},
            "assumed": assumed, "board": {"language": "arduino", "fqbn": kind.fqbn, "define": f.define, "menu": f.name, "chip": f.chip}}
    if (have := circuit.get("devices", {}).get(type_)) and have.get("board") == spec["board"] and [p["name"] for p in have["pins"]] == [p["name"] for p in rows]:
        return None, type_, []
    if have or type_ in DEVICES:
        type_ = spec["type"] = next(t for i in range(2, 99) if (t := f"{type_}_{i}") not in circuit.get("devices", {}) and t not in DEVICES)
    said = [f"Its pins come from its own package, which can name some that the board doesn't bring out. Compare them with what is printed on it.", f"Colosseum assumed that {', '.join(assumed.values())}."]
    return spec, type_, said


def _their_pins(signals: list[dict], theirs: dict[str, str]) -> list[dict]:
    """The pins that the person named. A number that the package knows keeps what it can do."""
    by = {p["code"]: p for p in signals} | {p["name"]: p for p in signals}
    out = []
    for name, code in theirs.items():
        p = by.get(code) or {"code": code, "can": ["input", "pullup", "output", "pwm", "interrupt", "analog"], "note": ""}
        out.append({**p, "name": name, "note": f"Pin {code} in programs." + (f" {p['note']}" if p["note"] else "")})
    return out


# ---- the whole list

def _index_files() -> list[Path]:
    base = programs._data()
    return sorted(base.glob("package*_index.json")) if base else []


@lru_cache(1)
def _indexes(_when) -> dict[str, dict]:
    """For each package that can be installed: its newest finished version as the lists tell it, the tools of its maker and others, and which list it is from."""
    tools, out = {}, {}
    for f in _index_files():
        try:
            packages = json.loads(f.read_text(encoding="utf-8")).get("packages") or []
        except (OSError, ValueError, AttributeError):
            continue
        for p in packages:
            for t in p.get("tools") or ():
                tools[p["name"], t["name"], t["version"]] = t.get("systems") or []
            for q in p.get("platforms") or ():
                core = f"{p['name']}:{q['architecture']}"
                if q.get("deprecated") or "DEPRECATED" in q["name"].upper():
                    continue
                if core not in out or _finished(q["version"]) > _finished(out[core]["version"]) or out[core]["list"] == "package_index.json" != f.name and p["name"] != "arduino":
                    out[core] = {**q, "list": f.name, "maker": p.get("maintainer") or p["name"], "site": p.get("websiteURL", "")}
    for q in out.values():
        q["needs"] = [(t["packager"], t["name"], t["version"], tools.get((t["packager"], t["name"], t["version"]), [])) for t in q.get("toolsDependencies") or ()]
    return out


def indexes() -> dict[str, dict]:
    return _indexes(tuple((str(f), f.stat().st_mtime_ns) for f in _index_files()))


def _for_here(systems: list[dict]) -> float:
    """Bytes of a tool's file for this computer."""
    arm = platform.machine().lower() in ("arm64", "aarch64")
    wants = {"Windows": ("x86_64-mingw32", "x86_64-cygwin", "i686-mingw32", "i686-cygwin"), "Darwin": ("arm64-apple-darwin", "x86_64-apple-darwin", "i386-apple-darwin"),
             "Linux": ("aarch64-linux-gnu",) if arm else ("x86_64-linux-gnu", "x86_64-pc-linux-gnu", "i686-linux-gnu", "i686-pc-linux-gnu")}.get(platform.system(), ())
    return next((float(s.get("size") or 0) for w in wants for s in systems if s.get("host", "").startswith(w)), 0.0)


def kit(core: str) -> kits.Kit | None:
    """What installing a package takes. The disk space of one that Atlas wasn't tried with is reckoned from the two that it was."""
    if core in kits.KITS:
        return kits.KITS[core]
    if (q := indexes().get(core)) is None:
        return None
    base = programs._data()
    down = float(q.get("size") or 0) + sum(_for_here(s) for maker, name, version, s in q["needs"] if not (base / "packages" / maker / "tools" / name / version).is_dir())
    url = next((u for u in links().values() if u.rpartition("/")[2] == q["list"]), "") if q["list"] != "package_index.json" else ""
    return kits.Kit(core, q["version"], q["name"], q["maker"], down, down * 5, url)


def _brand(core: str, name: str) -> str:
    maker = core.partition(":")[0]
    if core.partition(":")[2].startswith("esp32") and (m := next((b for b in BRANDS if name.lower().startswith(b.lower())), None)):
        return {"Seeed": "Seeed Studio", "XIAO": "Seeed Studio", "M5": "M5Stack", "FireBeetle": "DFRobot", "OLIMEX": "Olimex", "LOLIN": "WEMOS", "TTGO": "LilyGo"}.get(m, m)
    return CALLED.get(core) or CALLED.get(maker) or maker


def _when() -> tuple:
    files = [*_index_files(), *(f / "boards.txt" for f in _boards_txt().values()), own_file()]
    return tuple((str(f), f.stat().st_mtime_ns) for f in files if f.is_file())


def every() -> tuple[Kind, ...]:
    """All boards: the person's own first, then those that are ready, then those whose package can be installed."""
    return _every(_when())


@lru_cache(1)
def _every(_when) -> tuple[Kind, ...]:
    here = _boards_txt()
    out = [Kind(b["name"], ":".join(b["as"].split(":")[:2]), "Your own", b["as"], b["name"]) for b in own()["boards"]]
    for core in here:
        for board, props in _package(core)[1].items():
            if "hide" not in props:
                out.append(Kind(props["name"], core, _brand(core, props["name"]), f"{core}:{board}"))
    for core, q in indexes().items():
        if core not in here:
            out += [Kind(b["name"], core, _brand(core, b["name"])) for b in {b["name"]: b for b in q.get("boards") or ()}.values()]
    return tuple(out)


def find(id_: str) -> Kind:
    if got := next((k for k in every() if k.id == id_), None):
        return got
    # Its package may have been installed since, which gives it another id.
    core, _, name = id_.removeprefix("board:").partition("/")
    if got := next((k for k in every() if k.fqbn and k.core == core and _same(k.name, name)), None):
        return got
    raise CommandError(f"there is no board {id_.partition('/')[2] or id_!r} any more")


def _same(a: str, b: str) -> bool:
    plain = lambda t: re.sub(r"\W|arduino", "", t.lower())
    return plain(a) == plain(b)


def wanted(kind: Kind) -> kits.Kit | None:
    """What has to be installed before a board can be placed."""
    return None if kind.fqbn and kind.core in _boards_txt() else kit(kind.core)


def missing() -> dict[str, str]:
    """The brands whose list of boards isn't on this computer yet, with where it is."""
    have = {f.name for f in _index_files()}
    return {name: url for name, url in links().items() if url.rpartition("/")[2] not in have}
