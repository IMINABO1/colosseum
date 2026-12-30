"""The other kinds of board: an ESP32-DevKitC gets its program from Espressif's real uploader, a Nano with either of its bootloaders, and Atlas says what it can and can't do with each."""
import os
import re
import sys
import tempfile
from dataclasses import replace
import time
from contextlib import contextmanager
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parents[2] / "scripts" / "modules"), str(Path(__file__).parent)]
from stand_in import StandIn  # noqa: E402
from stand_in_esp import StandInEsp  # noqa: E402
from test_bench import refused, saved, tested  # noqa: E402
from test_code_tests import add  # noqa: E402
from test_programs import coded  # noqa: E402

from atlas import bench, browse, runs  # noqa: E402
from atlas.elec import gauge, kits, plugged, programs, spice, support  # noqa: E402
from atlas.elec.circuit import Circuit  # noqa: E402
from atlas.elec.library import DEVICES  # noqa: E402

ESP = """void setup() {
  Serial.begin(115200);
  Serial.println("ready");
}
void loop() {
  static int n = 0;
  if (Serial.read() == 'c') abort();
  Serial.printf("count: %d\\n", ++n);
  delay(100);
}
"""
NANO = """void setup() {
  Serial.begin(9600);
  Serial.println("ready");
}
void loop() {
  Serial.println(millis());
  delay(100);
}
"""


@contextmanager
def plugged_in(s, title="Stand-in for an ESP32-DevKitC", d=None):
    """d: a design that is kept in a folder meanwhile."""
    was = os.environ.get("ATLAS_STAND_IN")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        f = Path(t) / "boards"
        f.write_text(f"{s.address} {title}", encoding="utf-8")
        os.environ["ATLAS_STAND_IN"] = str(f)
        root = Path(t) / "design"
        root.mkdir()
        if d:
            saved(d, root)
        s.root = root
        try:
            yield s
        finally:
            bench.stop(root)
            s.close()
            os.environ.pop("ATLAS_STAND_IN")
            if was:
                os.environ["ATLAS_STAND_IN"] = was


def esp32(text=ESP):
    return coded(text, type_="ESP32_DEVKITC", usb=True)


def built(d):
    b = programs.build(Circuit(d.data), "A1")
    assert b.ok, programs.in_words(b)
    return b


def until(what, wait=30.0):
    end = time.time() + wait
    while time.time() < end:
        if got := what():
            return got
        time.sleep(.05)
    raise AssertionError("it didn't happen")


def printed(root) -> list:
    r = bench.record(root)
    return [x.text for x in r.rows] if r else []


# ---- what can be done with each

def test_every_board_says_what_can_be_done_with_it():
    can = {t: [yes for yes, _ in support.rows(d.board)[1:3]] for t, d in DEVICES.items() if d.board}
    assert can == {"ARDUINO_UNO": [True, True], "ARDUINO_NANO": [True, True], "ESP32_DEVKITC": [True, True], "ESP32_S3_DEVKITC": [False, True], "RASPBERRY_PI_5": [True, True], "JETSON_ORIN_NANO": [True, True]}
    listed = {it.id: it for it in browse.items()}
    assert listed["ESP32_DEVKITC"].simulates and not listed["ESP32_S3_DEVKITC"].simulates
    assert listed["MCU_Module:RaspberryPi_Pico"].drawn and not listed["ARDUINO_UNO"].drawn


def test_a_board_that_atlas_cannot_load_says_how_to_do_it_by_hand():
    ckt = Circuit(coded({"main.py": "print(1)"}, type_="RASPBERRY_PI_5").data)
    ckt.devices["A1"] = replace(ckt.devices["A1"], board={**ckt.devices["A1"].board, "model": "a MicroPython board"})
    assert bench.able(ckt) == []
    (said,) = bench.unable(ckt)
    assert "copy the program folder" in said, said


# ---- an ESP32

def test_an_esp32_gets_its_program_and_keeps_its_settings():
    b = built(esp32())
    with plugged_in(StandInEsp()) as s:
        s.flash[0x9000:0x9004] = b"mine"
        assert plugged.upload(b, plugged.at(""))[0] == 460800
        parts = plugged.pieces(b.program)
        assert [hex(at) for at, _ in parts] == ["0x1000", "0xe000"]
        assert all(s.flash[at:at + len(body)] == body for at, body in parts) and s.flash[0x9000:0x9004] == b"mine"


def test_an_esp32_that_does_not_take_it_says_why():
    b = built(esp32())
    for how, words in (({"kind": "esp32s2"}, "ESP32-S2, so it isn't an ESP32-DevKitC"), ({"deaf": True}, "BOOT button"), ({"spoils": True}, "didn't keep the program")):
        with plugged_in(StandInEsp(**how)):
            said = refused(lambda: plugged.upload(b, plugged.at("")))
            assert words in said, (how, said)


def test_the_uploaders_own_words_are_understood():
    way, plug = plugged.LOADS["esp32:esp32:esp32"], plugged.Plug("COM7")
    for said, words in (("A fatal error occurred: Could not open COM7, the port is busy or doesn't exist. (could not open port 'COM7': PermissionError(13, 'Access is denied.', None, 5))", "another program is using COM7"),
                        ("A fatal error occurred: Could not open COM7, the port is busy or doesn't exist. (could not open port 'COM7': FileNotFoundError(2, 'The system cannot find the file specified.', None, 2))", "no board on COM7"),
                        ("A fatal error occurred: Failed to connect to ESP32: Wrong boot mode detected (0x13)! The chip needs to be in download mode.", "Hold its BOOT button")):
        assert words in plugged._why(said, plug, way), plugged._why(said, plug, way)


def test_a_port_that_is_gone_is_told_by_both_uploaders():
    for b in (built(esp32()), built(coded(NANO, type_="ARDUINO_NANO", usb=True))):
        assert "no board on COM77" in refused(lambda: plugged.upload(b, plugged.Plug("COM77")))


def test_an_esp32_is_followed_from_its_first_line_and_its_crash_is_told():
    with plugged_in(StandInEsp(), d=esp32()) as s:
        said = lambda: printed(s.root)
        bench.start(s.root, {"ref": "A1", "upload": True})
        until(lambda: any("count: 5" in x for x in said()), 90)
        assert not any("by itself" in x or "can't be read" in x for x in said()), said()
        first = next(x for x in bench.record(s.root).rows if x.text == "ready")
        assert 0 < first.t < 3, first.t
        bench.tell(s.root, "send", text="c\n")
        until(lambda: any("restarted by itself: its program asked for that, or had crashed" in x for x in said()))
        assert any(x.startswith("Crash report: abort() was called") for x in said()), said()
        n = len(said())
        bench.tell(s.root, "restart")
        until(lambda: any("count: 2" in x for x in said()[n:]))
        assert not any("by itself" in x for x in said()[n:]), said()[n:]


def test_a_code_test_runs_on_an_esp32_beside_its_simulation():
    d = esp32()
    add(d, "counts", 'wait 1 s\ncheck A1 printed "ready"\ncheck told(A1, count) > 3\ncheck told(A1, count) < 12')
    with plugged_in(StandInEsp(), d=d) as s:
        s.d = d
        row, _ = tested(s, "counts", wait=90)
        assert row["board"]["state"] == "passed", row["board"]


# ---- a Nano

def test_a_nano_with_the_new_bootloader():
    b = built(coded(NANO, type_="ARDUINO_NANO", usb=True))
    with plugged_in(StandIn(), "Stand-in for an Arduino Nano") as s:
        assert plugged.upload(b, plugged.at(""))[0] == 115200
        assert bytes(s.flash[:len(b.program)]) == b.program


def test_a_nano_with_the_old_bootloader_is_tried_at_its_own_speed():
    d, real = coded(NANO, type_="ARDUINO_NANO", usb=True), plugged._avrdude
    with plugged_in(StandIn(old=True), "Stand-in for an Arduino Nano", d) as s:
        def told(t, exe, way, program, port, speed):
            s.deaf = speed != 57600     # a socket has no speed of its own
            return real(t, exe, way, program, port, speed)
        plugged._avrdude = told
        try:
            assert plugged.upload(built(d), plugged.at(""))[0] == 57600
        finally:
            plugged._avrdude = real
        line = plugged.Line(s.address, 9600, plugged.LOADS["arduino:avr:nano"], 57600)
        zero, off = line.begin()
        got = b""
        while b"ready" not in got and time.perf_counter() < zero + 2:
            got += line.read(.02)
        late = time.perf_counter() - zero
        line.close()
        assert b"ready" in got and abs(late) < off, (got, late)


def test_a_nano_simulates_and_can_be_the_gauge():
    d = coded(NANO, type_="ARDUINO_NANO", usb=True)
    assert list(programs.runnable(Circuit(d.data))) == ["A1"]
    r = spice.over_time(Circuit(d.data), .25)
    with tempfile.TemporaryDirectory() as t:
        assert "ready" in str(runs.reader(Path(t), spice.save(Path(t), d.data, r)).more["told"]["A1"])
    assert gauge.wiring(Circuit(d.data), "A1").ref == "A1"


# ---- installing what a board needs

CLI = """import os, sys, time
from pathlib import Path
data, what = Path(os.environ["ARDUINO_DIRECTORIES_DATA"]), sys.argv[2]
with open(data / "asked.txt", "a") as f:
    print(*sys.argv[1:], file=f)
if what == "install":
    if (data / "fails").exists():
        print("Error during install: Get https://x: dial tcp: lookup x: no such host")
        sys.exit(1)
    (data / "staging" / "packages").mkdir(parents=True, exist_ok=True)
    with open(data / "staging" / "packages" / "tool.zip", "wb") as f:
        for _ in range(20):
            f.write(bytes(50000))
            f.flush()
            time.sleep(.08)
    print("Installing platform", flush=True)
    boards = data / "packages" / "tiny" / "hardware" / "one" / "1.0.0"
    boards.mkdir(parents=True)
    (boards / "boards.txt").write_text("")
"""


@contextmanager
def tools():
    """Made-up Arduino tools that install a made-up kind of board."""
    was = {k: os.environ.get(k) for k in ("ATLAS_ARDUINO_CLI", "ARDUINO_DIRECTORIES_DATA")}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        t = Path(t)
        (t / "cli.py").write_text(CLI)
        (t / "cli.cmd").write_text(f'@"{sys.executable}" "{t / "cli.py"}" %*\n')
        os.environ.update(ATLAS_ARDUINO_CLI=str(t / "cli.cmd"), ARDUINO_DIRECTORIES_DATA=str(t))
        programs._data.cache_clear()
        try:
            yield t, kits.Kit("tiny:one", "1.0.0", "Tiny boards", "Nobody", 1e6, 2e6, "https://example.org/index.json")
        finally:
            kits.now = None
            for k, v in was.items():
                os.environ.pop(k)
                if v:
                    os.environ[k] = v
            programs._data.cache_clear()


def test_every_question_uses_an_icon_that_blender_allows_there():
    allowed = {"NONE", "WARNING", "QUESTION", "ERROR", "INFO"}      # with any other one, invoke_confirm fails and nobody is asked
    used = {(f.name, icon) for f in (Path(kits.__file__).parents[1] / "ui").glob("*.py") for icon in re.findall(r"invoke_confirm\([^\n]*\bicon=\"(\w+)\"", f.read_text(encoding="utf-8"))}
    assert ("kits.py", "QUESTION") in used and {icon for _, icon in used} <= allowed, used


def test_installing_shows_how_far_it_is_and_asks_for_the_version_that_was_tried():
    with tools() as (t, kit):
        assert not kits.here(kit)
        shares = []
        k = kits.install(kit, lambda: shares.append(kits.now.share if kits.now else 0))
        assert "still being installed" in refused(lambda: kits.install(kit))
        k.join(30)
        assert k.state == "done" and kits.here(kit), k.said
        assert len([x for x in shares if .1 < x < .95]) > 3 and shares == sorted(shares), shares
        asked = (t / "asked.txt").read_text().splitlines()
        assert [a.split()[1] for a in asked] == ["update-index", "install"] and "tiny:one@1.0.0 --skip-post-install --additional-urls https://example.org/index.json" in asked[1], asked


def test_installing_can_be_stopped_and_says_why_it_failed():
    with tools() as (t, kit):
        k = kits.install(kit)
        until(lambda: k.share > .2)
        k.stop()
        k.join(5)
        assert k.state == "stopped" and not kits.here(kit), k.said
        (t / "fails").touch()
        k = kits.install(kit)
        k.join(20)
        assert k.state == "failed" and "Check the internet connection" in k.said, k.said


def test_what_does_not_fit_on_the_disk_is_not_begun():
    with tools() as (t, kit):
        assert "Make room first" in refused(lambda: kits.install(kits.Kit("tiny:one", "1", "Tiny boards", "Nobody", 1e6, 1e15)))
        assert not (t / "asked.txt").exists()
    for kit in kits.KITS.values():
        assert kits.size(kit.down) in kits.offer(kit) and kits.size(kit.disk) in kits.offer(kit)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
