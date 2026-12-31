"""The boards of the Arduino tools: what Atlas reads from their packages is held against the real compilers, a board from the list takes a program, and the person's own boards and links work."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parents[2] / "scripts" / "modules"), str(Path(__file__).parent)]
from stand_in import StandIn  # noqa: E402
from stand_in_esp import StandInEsp  # noqa: E402
from test_bench import refused  # noqa: E402
from test_kinds import plugged_in, printed, until  # noqa: E402
from test_solve import build  # noqa: E402

from atlas import bench, browse, script  # noqa: E402
from atlas.doc import COMMANDS  # noqa: E402
from atlas.elec import kits, packages, plugged, programs, spice, support  # noqa: E402
from atlas.elec.circuit import Circuit  # noqa: E402

BLINK = """#include "pins.h"
void setup() {
  Serial.begin(115200);
  Serial.println("hello");
  pinMode(LED_D1_PIN, OUTPUT);
}
void loop() {
  digitalWrite(LED_D1_PIN, HIGH);
  delay(20);
  digitalWrite(LED_D1_PIN, LOW);
  delay(20);
}
"""


@contextmanager
def folder(files: dict[str, str]):
    """A folder of the Arduino tools that holds only these files."""
    was = os.environ.get("ARDUINO_DIRECTORIES_DATA")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        for name, text in files.items():
            f = Path(t, name)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text, encoding="utf-8")
        os.environ["ARDUINO_DIRECTORIES_DATA"] = t
        programs._data.cache_clear()
        try:
            yield Path(t)
        finally:
            kits.now = None
            os.environ.pop("ARDUINO_DIRECTORIES_DATA")
            if was:
                os.environ["ARDUINO_DIRECTORIES_DATA"] = was
            programs._data.cache_clear()


@contextmanager
def mine(text: str | None = None):
    """A boards.json that isn't the person's."""
    was = packages.own_file
    with tempfile.TemporaryDirectory() as t:
        f = Path(t, "boards.json")
        if text is not None:
            f.write_text(text, encoding="utf-8")
        packages.own_file = lambda: f
        try:
            yield f
        finally:
            packages.own_file = was


def kind(fqbn: str, own="") -> packages.Kind:
    return next(k for k in packages.every() if k.fqbn == fqbn and k.own == own)


def placed(k: packages.Kind, pin: str, text=BLINK):
    """A design with this board, an LED on one of its pins and a program."""
    d = build()
    made, type_, _ = packages.part(k, d.data["circuit"])
    if made:
        COMMANDS["define_device"](d, **{k: v for k, v in made.items() if k != "do"})
    for ref, type_, at, props in (("A1", type_, [0, 0], {"usb": True}), ("D1", "LED", [40, 0], {}), ("R1", "R", [40, 12], {"ohms": 330})):
        COMMANDS["add_symbol"](d, type=type_, ref=ref, at=at, props=props)
    for a, b in ((f"A1.{pin}", "R1.1"), ("R1.2", "D1.A"), ("D1.K", "A1.GND")):
        COMMANDS["connect"](d, a=a, b=b)
    COMMANDS["set_code"](d, "A1", {"main.ino": text})
    return d


def built(d) -> programs.Build:
    b = programs.build(Circuit(d.data), "A1")
    assert b.ok, programs.in_words(b)
    return b


# ---- the list

def test_every_board_is_listed_once_under_its_brand():
    all_ = packages.every()
    ids = [k.id for k in all_]
    assert len(ids) == len(set(ids)) and all(packages.find(i).id == i for i in ids[::40])
    assert {"Arduino", "Espressif ESP32", "Adafruit", "SparkFun", "Seeed Studio", "M5Stack"} <= {k.brand for k in all_}
    found = [it.id for it in browse.search("feather esp32 v2")]
    assert found == ["board:esp32:esp32:adafruit_feather_esp32_v2/Adafruit Feather ESP32 V2"], found


def test_ways_to_get_more_boards_are_only_shown_to_the_person():
    assert not [it for it in browse.search("brand") if it.id.startswith("more:")]
    assert {"more:own", "more:link", "more:file"} <= {it.id for it in browse.search("", more=True)}


# ---- what is read from the packages

def test_the_compilers_agree_with_the_pins_that_were_read():
    base = programs._data() / "packages"
    tool = lambda p: str(sorted(base.glob(p))[-1])
    avr, xtensa, riscv = tool("arduino/tools/avr-gcc/*/bin/avr-g++.exe"), tool("esp32/tools/esp-x32/*/bin/xtensa-esp32-elf-g++.exe"), tool("esp32/tools/esp-rv32/*/bin/riscv32-esp-elf-g++.exe")

    def compiled(f: packages.Facts):
        h = packages._header(f)
        want = {n: v for n in h.said if packages.IS_PIN.fullmatch(n) and (v := h.number(n)) is not None and 0 <= v < 200}
        text = "".join(['#include <stdint.h>\n#include "pins_arduino.h"\n', *(f'static_assert(({n}) == {v}, "{n}");\n' for n, v in want.items())])
        if f.mcu.startswith("esp"):
            lib = tool(f"esp32/tools/{f.mcu}-libs/*/include")
            how = [xtensa if f.props.get("build.tarch") == "xtensa" else riscv, "-std=gnu++2b", f"-I{lib}/soc/{f.mcu}/include", f"-I{lib}/soc/include", f"-I{lib}/soc/{f.mcu}/register", f"-DCONFIG_IDF_TARGET_{f.mcu.upper()}=1",
                   f"-I{f.folder}/cores/esp32"]
        else:
            text += "".join(f'static_assert((bool)(digitalPinHasPWM({p["code"]})) == {str("pwm" in p["can"]).lower()}, "pwm {p["name"]}");\n' for p in packages.pins(f) if "output" in p["can"])
            how = [avr, "-std=gnu++17", f"-mmcu={f.mcu}", f"-I{f.folder}/cores/arduino", "-DF_CPU=16000000L"]
        with tempfile.TemporaryDirectory() as t:
            Path(t, "x.cpp").write_text(text)
            r = subprocess.run([*how, "-fsyntax-only", "-w", f"-I{f.folder}/variants/{f.props['build.variant']}", f"-D{f.define}", "x.cpp"], cwd=t, capture_output=True, text=True)
        return len(want), r.returncode, r.stderr

    kinds = [packages.facts(k.fqbn) for k in packages.every() if k.fqbn and k.core in ("arduino:avr", "esp32:esp32")]
    kinds = list({(f.props.get("build.variant"), f.mcu): f for f in kinds}.values())
    some = [*(f for f in kinds if f.fqbn.startswith("arduino")), *(f for f in kinds if f.fqbn.startswith("esp32"))][::4]
    with ThreadPoolExecutor(6) as at_once:
        got = list(at_once.map(compiled, some))
    wrong = [(f.name, said[:300]) for f, (_, code, said) in zip(some, got) if code and "static assertion" in said]
    assert not wrong, wrong
    right = [n for n, code, _ in got if not code]
    assert len(right) > .9 * len(some) and sum(right) > 1500, (len(right), len(some), sum(right))


HEADERS = {
    "packages/adafruit/hardware/samd/1.7.16/boards.txt": "menu.opt=Optimize\nm0.name=Adafruit Feather M0\nm0.build.mcu=cortex-m0plus\nm0.build.board=SAMD_ZERO\nm0.build.variant=m0\nm0.upload.use_1200bps_touch=true\nm0.build.f_cpu=48000000L\n",
    "packages/adafruit/hardware/samd/1.7.16/variants/m0/variant.h": """#ifndef V
#define V
#define NUM_DIGITAL_PINS     (14u)
#define PIN_LED_13 (13u)
#define LED_BUILTIN PIN_LED_13
#define PIN_A0 (14ul)
#define PIN_A1 (PIN_A0 + 1)
static const uint8_t A0  = PIN_A0;
static const uint8_t A1  = PIN_A1;
#define PIN_WIRE_SDA (20u)
static const uint8_t SDA = PIN_WIRE_SDA;
#endif
""",
    "packages/rp2040/hardware/rp2040/5.4.0/boards.txt": "rpipico.name=Raspberry Pi Pico\nrpipico.build.mcu=cortex-m0plus\nrpipico.build.board=RASPBERRY_PI_PICO\nrpipico.build.variant=rpipico\nrpipico.upload.use_1200bps_touch=true\n",
    "packages/rp2040/hardware/rp2040/5.4.0/variants/rpipico/pins_arduino.h": "#pragma once\n#define PIN_LED (25u)\n#define PIN_WIRE0_SDA (4u)\n#define __PIN_A0 (26u)\n#include \"../generic/common.h\"\n",
    "packages/rp2040/hardware/rp2040/5.4.0/variants/generic/common.h": "#pragma once\n#define PINS_COUNT (30u)\n#define NUM_DIGITAL_PINS (30u)\n#define LED_BUILTIN PIN_LED\n#ifdef __PIN_A0\nstatic const uint8_t A0 = __PIN_A0;\n#endif\n",
    "packages/STMicroelectronics/hardware/stm32/2.10.1/boards.txt": "Nucleo.name=Nucleo-64\nNucleo.build.mcu=cortex-m4\nNucleo.build.board=NUCLEO\nNucleo.menu.pnum.F411=Nucleo F411RE\nNucleo.menu.pnum.F411.build.variant=F411\nNucleo.menu.pnum.F411.build.variant_h=variant_F411.h\nmenu.pnum=Part\n",
    "packages/STMicroelectronics/hardware/stm32/2.10.1/variants/F411/variant_F411.h": "#define PA3 PIN_A0\n#define PA10 2\n#define PC13 23\n",
    "packages/esp8266/hardware/esp8266/3.1.2/boards.txt": "d1.name=LOLIN(WEMOS) D1 mini\nd1.build.mcu=esp8266\nd1.build.board=ESP8266_WEMOS_D1MINI\nd1.build.variant=d1\n",
    "packages/esp8266/hardware/esp8266/3.1.2/variants/d1/pins_arduino.h": "static const uint8_t D0 = 16;\nstatic const uint8_t D1 = 5;\n#define PIN_A0 (17)\nstatic const uint8_t A0 = PIN_A0;\n#define PIN_WIRE_SDA (4)\nstatic const uint8_t SDA = PIN_WIRE_SDA;\n",
    "packages/secret/hardware/x/1.0.0/boards.txt": "one.name=Reaches out\none.build.mcu=avr\none.build.variant=v\n",
    "packages/secret/hardware/x/1.0.0/variants/v/pins_arduino.h": '#include "../../../../../../outside.h"\n',
    "packages/outside.h": "#define NUM_DIGITAL_PINS 9\n"}


def test_the_ways_that_other_brands_write_their_pins_are_understood():
    with folder(HEADERS), mine():
        pins = lambda fqbn: {p["name"]: (p["code"], p["can"]) for p in packages.pins(packages.facts(fqbn))}
        m0 = pins("adafruit:samd:m0")
        assert m0["D13"][0] == "13" and m0["A1"][0] == "A1" and "analog" in m0["A1"][1] and "analog" not in m0["D13"][1] and len(m0) == 17, m0
        pico = pins("rp2040:rp2040:rpipico")
        assert pico["GP26"] == ("26", ["input", "pullup", "output", "interrupt", "pwm", "analog"]) and "analog" not in pico["GP25"][1] and len(pico) == 30, pico
        assert {n: ("analog" in can, code) for n, (code, can) in pins("STMicroelectronics:stm32:Nucleo").items()} == {"PA3": (True, "PA3"), "PA10": (False, "PA10"), "PC13": (False, "PC13")}
        d1 = pins("esp8266:esp8266:d1")
        assert d1["D0"][0] == "16" and d1["A0"][1] == ["analog"], d1
        assert packages.facts("rp2040:rp2040:rpipico").native and plugged.way("rp2040:rp2040:rpipico").native and not plugged.way("esp8266:esp8266:d1").native
        assert packages.facts("esp8266:esp8266:d1").volts == packages.facts("adafruit:samd:m0").volts == 3.3


def test_a_package_can_only_include_files_of_its_own():
    with folder(HEADERS), mine():
        assert packages.pins(packages.facts("secret:x:one")) == []
        assert "doesn't say its pins" in refused(lambda: packages.part(kind("secret:x:one"), {}))


def test_only_boards_that_match_a_model_are_said_to_simulate():
    chip = lambda fqbn: packages.facts(fqbn).chip
    assert [chip(f"arduino:avr:{b}") for b in ("uno", "pro", "mega", "leonardo", "pro:cpu=8MHzatmega328")] == ["ATmega328P", "ATmega328P", "", "", ""]
    # The model has 4 MB of flash memory and none of the extra memory that this Feather has.
    assert [chip(f"esp32:esp32:{b}") for b in ("esp32", "featheresp32", "adafruit_feather_esp32_v2", "esp32s3")] == ["ESP32", "ESP32", "", ""]


# ---- a program for one

def test_a_board_from_the_list_simulates_its_program():
    d = placed(kind("arduino:avr:pro"), "D7")
    ckt = Circuit(d.data)
    assert [can for can, _ in support.rows(ckt.devices["A1"].board)] == [True, True, True]
    r = spice.over_time(ckt, .1, ["A1.D7"])
    assert [t for _, t in r["told"]["A1"]] == ["hello"]
    (seen,) = r["traces"]
    assert min(seen["y"]) < .1 and max(seen["y"]) > 4.5, (min(seen["y"]), max(seen["y"]))
    with plugged_in(StandIn(), "Stand-in for arduino:avr:pro") as s:
        b = built(d)
        plugged.upload(b, plugged.at(""))
        assert bytes(s.flash[:len(b.program)]) == b.program


def test_the_arduino_tools_put_a_program_on_a_board_that_atlas_has_no_uploader_for():
    b = built(placed(kind("esp32:esp32:XIAO_ESP32C3"), "D3"))
    image = (b.made / "program.ino.bin").read_bytes()
    with plugged_in(StandInEsp(kind="esp32c3"), "Stand-in for esp32:esp32:XIAO_ESP32C3") as s:
        assert plugged.upload(b, plugged.at("")) == (0, s.address)
        assert bytes(s.flash[0x10000:0x10000 + len(image)]) == image
    for how, words in (({"spoils": True}, "didn't keep the program"), ({"kind": "esp32s2"}, "ESP32-S2, so it isn't a XIAO_ESP32C3")):
        with plugged_in(StandInEsp(**{"kind": "esp32c3", **how}), "Stand-in for esp32:esp32:XIAO_ESP32C3"):
            said = refused(lambda: plugged.upload(b, plugged.at("")))
            assert words in said, said


FORWARD = """import json, os, subprocess, sys
if sys.argv[1] == "upload":
    print(json.dumps({"output": {"stdout": "", "stderr": ""}, "updated_upload_port": {"address": os.environ["MOVED_TO"]}}))
else:
    sys.exit(subprocess.run([os.environ["REAL_CLI"], *sys.argv[1:]]).returncode)
"""


def test_a_board_that_is_its_own_usb_device_is_followed_to_its_new_port():
    d = placed(kind("arduino:avr:leonardo"), "D7")
    after = programs.build(Circuit(placed(kind("arduino:avr:uno"), "D7", 'void setup() { Serial.begin(115200); }\nvoid loop() { Serial.println("moved"); delay(50); }').data), "A1").program
    first, second = StandIn(), StandIn(after)
    with tempfile.TemporaryDirectory() as t, plugged_in(first, "Stand-in for arduino:avr:leonardo", d) as s:
        Path(t, "cli.py").write_text(FORWARD)
        Path(t, "cli.cmd").write_text(f'@"{sys.executable}" "%~dp0cli.py" %*\n')
        with Path(os.environ["ATLAS_STAND_IN"]).open("a", encoding="utf-8") as f:
            f.write(f"\n{second.address} Stand-in for arduino:avr:leonardo")
        os.environ.update(REAL_CLI=str(programs.compiler()), MOVED_TO=second.address, ATLAS_ARDUINO_CLI=str(Path(t, "cli.cmd")))
        try:
            bench.start(s.root, {"ref": "A1", "upload": True, "port": first.address})
            until(lambda: "moved" in printed(s.root), 60)
            assert bench.now(s.root)["port"] == second.address
            n = second.resets
            bench.tell(s.root, "restart")
            until(lambda: any("Press its reset button" in x for x in printed(s.root)))
            assert second.resets == n
            bench.stop(s.root)
            bench.start(s.root, {"ref": "A1", "tests": ["any"], "port": first.address})
            until(lambda: "Colosseum can't restart an Arduino Leonardo" in bench.now(s.root).get("said", ""))
        finally:
            for k in ("REAL_CLI", "MOVED_TO", "ATLAS_ARDUINO_CLI"):
                os.environ.pop(k)
            second.close()


def test_a_program_is_not_put_on_another_kind_of_board():
    b = programs.Build("A1", "arduino:avr:mega", b"x")
    assert "for an Arduino Mega or Mega 2560, and Arduino Uno on COM9 isn't one" in refused(lambda: plugged.upload(b, plugged.Plug("COM9", "arduino:avr:uno", "Arduino Uno")))
    # Boards whose chip is the same take each other's programs, and one USB number can stand for several boards.
    plugged.fits("esp32:esp32:XIAO_ESP32C3", plugged.Plug("COM9", "esp32:esp32:esp32c3", "x"))
    plugged.fits("arduino:avr:megaADK", plugged.Plug("COM9", "arduino:avr:mega", "x", also=("arduino:avr:megaADK",)))


def test_a_board_from_the_list_goes_along_in_scripts_and_copies():
    d = placed(kind("arduino:avr:mega"), "D13")
    assert "arduino:avr:mega" in script.written(d.data)
    assert "is compiled for" in refused(lambda: COMMANDS["define_device"](d, **{**d.data["circuit"]["devices"]["ARDUINO_MEGA_OR_MEGA_2560"], "type": "X", "board": {"language": "arduino", "fqbn": "mega; rm"}}))
    assert "can't have the chip" in refused(lambda: COMMANDS["define_device"](
        d, **{**d.data["circuit"]["devices"]["ARDUINO_MEGA_OR_MEGA_2560"], "type": "X", "board": {"language": "arduino", "fqbn": "arduino:avr:mega", "define": "X", "chip": "ESP32"}}))


# ---- the person's own

def test_a_custom_board_from_the_settings_file():
    with mine('{"boards": [{"name": "Rover", "as": "arduino:avr:uno", "pins": {"MOTOR": 9, "SENSE": "A0"}}]}'):
        k = kind("arduino:avr:uno", own="Rover")
        assert browse.search("rover")[0].id == k.id == "board:own:arduino:avr:uno/Rover"
        d = placed(k, "MOTOR")
        board = Circuit(d.data).devices["A1"]
        assert [p.name for p in board.pins] == ["VIN", "5V", "GND", "MOTOR", "SENSE"] and board.title == "Rover"
        assert "constexpr uint8_t LED_D1_PIN = 9;" in programs.pins_of(Circuit(d.data), "A1")
        built(d)


def test_mistakes_in_the_settings_file_are_told_and_the_rest_is_kept():
    with mine('{"links": {"A": "http://a.example/package_a_index.json", "B": "https://b.example/package_b_index.json"}, "boards": [{"name": "X"}, {"name": "Y", "as": "arduino:avr:uno", "pin": {}}, {"name": "Z", "as": "arduino:avr:uno"}]}') as f:
        got = packages.own()
        assert list(got["links"]) == ["B"] and [b["name"] for b in got["boards"]] == ["Z"] and "B" in packages.missing()
        assert [p.split(":")[0] for p in packages.PROBLEMS] == ["A", "X", "Y"], packages.PROBLEMS
        f.write_text("{ not json", encoding="utf-8")
        os.utime(f, (1, 1))
        assert packages.own() == {"links": {}, "boards": []} and "can't be read" in packages.PROBLEMS[0]
        assert "nothing was changed" in refused(lambda: packages.add_link("C", "https://c.example/package_c_index.json")) and f.read_text(encoding="utf-8") == "{ not json"


def test_adding_a_board_and_a_link_makes_the_file():
    with mine() as f:
        packages.add_own({"name": "Rover", "as": "arduino:avr:uno", "volts": None, "pins": {}})
        packages.add_own({"name": "Rover", "as": "arduino:avr:mega", "volts": 3.3, "pins": {}})
        packages.add_link("Mine", "https://x.example/package_x_index.json")
        got = json.loads(f.read_text(encoding="utf-8"))
        assert got["boards"] == [{"name": "Rover", "as": "arduino:avr:mega", "volts": 3.3}] and got["links"] == {"Mine": "https://x.example/package_x_index.json"} and "example" in got
        assert "has no board nope" in refused(lambda: packages.add_own({"name": "N", "as": "arduino:avr:nope"}))
        assert packages.part(kind("arduino:avr:mega", own="Rover"), {})[0]["props"]["volts"] == 3.3


# ---- installing

INDEX = {"packages": [{"name": "brand", "maintainer": "Brand", "tools": [{"name": "gcc", "version": "1", "systems": [{"host": h, "size": "30000000"} for h in ("i686-mingw32", "x86_64-pc-linux-gnu", "x86_64-apple-darwin")]}],
                       "platforms": [{"name": n, "architecture": "one", "version": v, "size": "2000000", "boards": [{"name": "Brand One"}], "toolsDependencies": [{"packager": "brand", "name": "gcc", "version": "1"}]}
                                     for n, v in (("Brand Boards", "1.9.0"), ("Brand Boards", "1.10.0"), ("Brand Boards", "2.0.0-beta"), ("[DEPRECATED] Old", "9.0.0"))]}]}
CLI = """import os, shutil, sys
from pathlib import Path
data, args = Path(os.environ["ARDUINO_DIRECTORIES_DATA"]), sys.argv[1:]
with open(data / "asked.txt", "a") as f:
    print(*args, file=f)
url = args[args.index("--additional-urls") + 1]
if "gone" in url:
    print("Error updating index: 404 Not Found")
    sys.exit(1)
if args[1] == "update-index":
    shutil.copy(data / "brand.json", data / url.split(",")[0].rpartition("/")[2])
"""


@contextmanager
def tools():
    with folder({"brand.json": json.dumps(INDEX), "cli.py": CLI, "cli.cmd": f'@"{sys.executable}" "%~dp0cli.py" %*\n'}) as t:
        was = os.environ.get("ATLAS_ARDUINO_CLI")
        os.environ["ATLAS_ARDUINO_CLI"] = str(t / "cli.cmd")
        try:
            yield t
        finally:
            os.environ.pop("ATLAS_ARDUINO_CLI")
            if was:
                os.environ["ATLAS_ARDUINO_CLI"] = was


def test_the_boards_of_a_brand_are_listed_once_its_list_is_here():
    with mine(json.dumps({"links": {"Brand": "https://x.example/package_brand_index.json", "Lost": "https://gone.example/package_lost_index.json"}})), tools():
        wanted = {n: u for n, u in packages.missing().items() if n in ("Brand", "Lost")}
        assert len(wanted) == 2 and not [k for k in packages.every() if k.name == "Brand One"]
        k = kits.fetch(wanted)
        k.join(30)
        assert k.state == "done" and "No list came from Lost" in k.said, k.said
        (one,) = [k for k in packages.every() if k.name == "Brand One"]
        kit = packages.wanted(one)
        assert (kit.version, kit.down, kit.index) == ("1.10.0", 32e6, "https://x.example/package_brand_index.json"), kit
        assert browse.search("brand one")[0].about == "Needs a download of 32 MB"
        assert "isn't on this computer yet" in refused(lambda: packages.part(packages.Kind("Brand One", "brand:one", "Brand", "brand:one:x"), {}))


def test_a_list_that_cannot_be_fetched_says_so():
    with mine(json.dumps({"links": {"Lost": "https://gone.example/package_lost_index.json"}})), tools():
        k = kits.fetch({"Lost": packages.links()["Lost"]})
        k.join(30)
        assert k.state == "failed" and "404" in k.said, k.said


def test_a_package_is_installed_with_the_lists_that_are_here():
    with mine(json.dumps({"links": {"Brand": "https://x.example/package_brand_index.json"}})), tools() as t:
        kits.fetch({"Brand": packages.links()["Brand"]}).join(30)
        k = kits.install(packages.kit("brand:one"))
        k.join(30)
        assert k.state == "failed" and "it isn't there" in k.said, k.said      # these made-up tools only say that they did it
        assert "core install brand:one@1.10.0 --skip-post-install --additional-urls https://x.example/package_brand_index.json --no-color" in (t / "asked.txt").read_text()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
