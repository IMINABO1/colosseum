"""Programs of a Raspberry Pi and a Jetson in simulations: they run as ordinary Python on this computer, by the simulation's clock, and see through its cameras."""
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_HOME = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["ATLAS_HOME"] = _HOME.name       # what is allowed here says nothing about the person's own Atlas

from test_code_tests import saved
from test_coupled import refused, trace
from test_motion import box, make, part, put
from test_solve import build, sym, wire

from atlas import code_tests, consent, reuse, script, trials
from atlas.doc import COMMANDS, CommandError, _filled
from atlas.elec import pi, programs, spice
from atlas.elec.circuit import Circuit
from atlas.mech.motion import simulate

LAMP = [sym("LED", "D1"), sym("R", "R1", ohms=220), wire("A1.GP17", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "A1.GND")]


def board(text, *more, type_="RASPBERRY_PI_5", allow=True):
    d = build(sym(type_, "A1"), *more)
    COMMANDS["set_code"](d, "A1", text if isinstance(text, dict) else {"main.py": text})
    if allow:
        consent.allow(d.data["code"]["A1"]["files"])
    return d


def run(d, seconds=.1, show=None, drive=None):
    return spice.over_time(Circuit(d.data), seconds, show, "off", drive)


def said(r, ref="A1"):
    return [text for _, text in r.get("told", {}).get(ref, ())]


def when(r, words, ref="A1"):
    return next(t for t, text in r["told"][ref] if words in text)


def note(r, words):
    return next((n for n in r["notes"] if words in n), None)


@contextmanager
def setting(**names):
    old = {k: os.environ.get(k) for k in names}
    os.environ.update(names)
    try:
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


# ---- the clock and the pins

def test_the_program_goes_by_the_time_of_the_simulation():
    d = board("""import time, threading, queue, asyncio
from gpiozero import LED
start, led = time.monotonic(), LED(17)
now = lambda: round(time.monotonic() - start, 3)
for _ in range(4):
    led.toggle()
    time.sleep(.01)
print("a", now())
while time.time() % 1 < .06:        # it began on a whole second
    pass
print("b", now())
q = queue.Queue()
threading.Thread(target=lambda: (time.sleep(.01), q.put(now()))).start()
print("c", q.get())
async def one(): await asyncio.sleep(.01); return now()
async def two(): return await asyncio.gather(one(), one())
print("d", *asyncio.run(two()))
try: q.get(timeout=.005)
except queue.Empty: print("e", now())
""", *LAMP)
    r = run(d, .12, ["A1.GP17"])
    assert said(r) == ["a 0.04", "b 0.06", "c 0.07", "d 0.08 0.08", "e 0.085"], said(r)
    first, at = r["signals"]["edges"]["A1.GP17"]
    assert first == 0 and np.allclose(np.diff(at), .01, atol=5e-5), at
    assert said(run(d, .12)) == said(r)


def test_buttons_and_pulses():
    d = board("""from gpiozero import Button, PWMLED
from signal import pause
import time
b, led, start = Button(27), PWMLED(17, frequency=200), time.monotonic()
def pressed():
    led.value = .25
    print("on", round(time.monotonic() - start, 3))
b.when_pressed = pressed
b.when_released = lambda: (led.off(), print("off", round(time.monotonic() - start, 3)))
pause()
""", *LAMP, sym("SWITCH", "SW1", closed=False), wire("SW1.1", "A1.GP27"), wire("SW1.2", "A1.GND"))
    r = run(d, .1, ["A1.GP17"], {"SW1": [[0, "open"], [.02, "closed"], [.06, "open"]]})
    assert said(r) == ["on 0.02", "off 0.06"], said(r)
    at = np.array(r["signals"]["edges"]["A1.GP17"][1])
    ups, downs = at[::2], at[1::2]
    assert len(ups) == 8 and np.allclose(np.diff(ups), .005, atol=2e-5) and np.allclose((downs - ups)[:-1], .00125, atol=2e-5), at


HEADER = """import time
import %s as GPIO
GPIO.setmode(GPIO.BOARD)
GPIO.setup(%d, GPIO.OUT, initial=GPIO.HIGH)
time.sleep(.01)
GPIO.output(%d, GPIO.LOW)
time.sleep(.01)
GPIO.cleanup()
print("done")
"""


def test_both_boards_count_the_header_alike():
    for type_, library, pin in (("RASPBERRY_PI_5", "RPi.GPIO", "GP22"), ("JETSON_ORIN_NANO", "Jetson.GPIO", "GPIO12")):
        r = run(board(HEADER % (library, 15, 15), sym("R", "R1", ohms=100e3), wire(f"A1.{pin}", "R1.1"), wire("R1.2", "A1.GND"), type_=type_), .03, [f"A1.{pin}"])
        first, at = r["signals"]["edges"][f"A1.{pin}"]
        assert said(r) == ["done"] and len(at) == 2 and abs(at[1] - at[0] - .01) < 5e-5, (said(r), at, r["notes"])


def test_a_motion_sensor_answers_on_the_bus():
    d = board("""from smbus2 import SMBus
with SMBus(1) as bus:
    print(hex(bus.read_byte_data(0x68, 0x75)))
    bus.write_byte_data(0x68, 0x6B, 0)
    high, low = bus.read_i2c_block_data(0x68, 0x3F, 2)
    print(round((high << 8 | low) / 16384, 2))
    try: bus.read_byte_data(0x40, 0)
    except OSError as e: print(e.errno)
""", sym("MPU6050", "U1"), wire("U1.VCC", "A1.3V3"), wire("U1.GND", "A1.GND"), wire("U1.SDA", "A1.GP2"), wire("U1.SCL", "A1.GP3"))
    r = run(d, .02)
    who, down, error = said(r)
    assert who == "0x68" and abs(float(down) - 1) < .04 and error == "121" and note(r, "0x40"), (said(r), r["notes"])       # it has the noise of a real one


def test_it_talks_with_an_uno():
    d = board("""import serial, time
with serial.Serial("/dev/ttyACM0", 115200, timeout=3) as s:
    print(s.readline().decode().strip())
    s.write(b"7\\n")
    print(s.readline().decode().strip())
""", sym("ARDUINO_UNO", "A2", usb=True), wire("A1.GND", "A2.GND"))
    COMMANDS["set_code"](d, "A2", {"main.ino": 'void setup() { Serial.begin(115200); Serial.println("ready"); }\nvoid loop() { if (Serial.available()) { int n = Serial.parseInt(); Serial.println(n * 6); while (Serial.available()) Serial.read(); } }'})
    r = run(d, 2.5)
    assert said(r) == ["ready", "42"], (said(r), r["notes"])
    assert note(r, "A2 started again") and note(r, "isn't checked"), r["notes"]


def test_a_dip_of_the_supply_ends_the_program():
    d = board("import time\nwhile True:\n    print('x')\n    time.sleep(.01)\n", sym("SUPPLY", "PS1", volts=5.0), wire("PS1.+", "A1.5V"), wire("PS1.-", "A1.GND"))
    d.data["circuit"]["symbols"]["A1"]["props"]["usb"] = False
    r = run(d, .1, None, {"PS1": [[0, 5], [.05, 5], [.051, 1]]})
    assert 4 <= len(said(r)) <= 7 and note(r, "was cut off at"), (said(r), r["notes"])


# ---- what goes wrong is told in plain words

def test_a_program_that_crashes():
    r = run(board("from gpiozero import LED\nimport time\nLED(17).on()\ntime.sleep(.02)\ndef f(x): return 1 / x\nf(0)\n", *LAMP), .05)
    assert "ZeroDivisionError: division by zero, at main.py:5" in note(r, "crashed at 20"), r["notes"]
    assert 'File "main.py", line 5, in f' in "\n".join(said(r)), said(r)
    assert not any("LED" in n and "lacks" in n for n in r["notes"])


def test_a_program_that_never_ends():
    with setting(ATLAS_PROGRAM_PATIENCE="3"):
        r = run(board("from gpiozero import LED\nLED(17).on()\nn = 0\nwhile True:\n    n += 1\n", *LAMP), .05)
    assert "near main.py:" in note(r, "got stuck at"), r["notes"]
    assert len(said(run(board("while True:\n    print('x')\n"), .01))) > 100      # printing takes time, so this ends by itself


def test_stop_stops_a_program():
    d, got = board("while True: pass\n"), []

    def go():
        try:
            run(d, 1)
        except CommandError as e:
            got.append(str(e))
    t = threading.Thread(target=go)
    t.start()
    until = time.time() + 60
    while time.time() < until and not any("run.py" in " ".join(map(str, p.args)) for p in list(spice.RUNNING) if hasattr(p, "args")):
        time.sleep(.05)
    time.sleep(.5)
    began = time.time()
    spice.stop()
    t.join(20)
    assert got and "Stopped" in got[0] and time.time() - began < 10, got
    assert not [p for p in spice.RUNNING if hasattr(p, "args") and p.poll() is None]


def test_what_is_missing_is_named_and_nothing_is_installed():
    refused("needs a_package_nobody_has, which is not on this computer. Colosseum installs nothing by itself", run, board("import a_package_nobody_has\n"))
    refused("rclpy, for ROS", run, board("import rclpy\n"))
    r = run(board("try:\n    import a_package_nobody_has\nexcept ImportError: print('without')\ntry: import board\nexcept ImportError: print('no blinka')\nfrom gpiozero import MCP3008\n"), .01)
    assert said(r)[:2] == ["without", "no blinka"] and note(r, "Adafruit Blinka") and note(r, "gpiozero.MCP3008, which Colosseum can't simulate"), (said(r), r["notes"])
    d = build(sym("RASPBERRY_PI_5", "A1"))
    COMMANDS["set_code"](d, "A1", {"a.py": "x = 1\n", "b.py": "x = 2\n"})
    assert "main.py" in programs.in_words(programs.build(Circuit(d.data), "A1"))


# ---- only the person allows it

def test_nothing_runs_before_the_person_allows_it():
    with tempfile.TemporaryDirectory() as t:
        mark = Path(t, "ran")
        text = f"open({str(mark)!r}, 'w').close()\n"
        d = board(text, allow=False)
        consent.SEEN, old = .5, consent.SEEN
        try:
            refused("the person has to look at it and allow it first", run, d, .01)
            assert not mark.exists() and consent.asking() is None
            consent.allow(d.data["code"]["A1"]["files"])
            run(d, .01)
            assert mark.exists()
            COMMANDS["set_code"](d, "A1", {"main.py": text + "# changed\n"})
            refused("allow it first", run, d, .01)
        finally:
            consent.SEEN = old


def answered(what, passed=()):
    """Someone in Atlas's window who answers the next question like this. What they were shown is in the list that comes back."""
    shown = []

    def person():
        until = time.time() + 60
        while time.time() < until:
            if q := consent.asking():
                shown.append(q)
                consent.seen(q)
                time.sleep(.2)
                return consent.say(q, what, passed)
            time.sleep(.05)
    t = threading.Thread(target=person)
    t.start()
    return shown, t


def test_the_person_is_asked_with_the_whole_program_and_its_keys():
    text = "import os\nprint(os.environ.get('A_KEY'), os.environ.get('OTHER_KEY'), 'ATLAS_HOME' in os.environ)\n"
    with setting(A_KEY="one", OTHER_KEY="two"):
        d = board(text, allow=False)
        shown, t = answered(consent.NO)
        refused("the person said no", run, d, .01)
        t.join()
        assert text in consent.text(shown[0]) and shown[0]["settings"] == ["A_KEY", "OTHER_KEY"] and "A_KEY and" not in consent.text(shown[0])
        shown, t = answered(consent.WITHOUT)
        r = run(d, .01)
        t.join()
        assert said(r) == [] and note(r, "didn't run, as you chose"), r["notes"]
        shown, t = answered(consent.YES, ["A_KEY"])
        r = run(d, .01)
        t.join()
        assert said(r) == ["one None False"] and "OTHER_KEY" in note(r, "didn't get") and "A_KEY and" not in note(r, "didn't get"), (said(r), r["notes"])
        assert said(run(d, .01)) == said(r)       # and isn't asked again


# ---- a robot that steers by what it sees

SEE = """from picamera2 import Picamera2
from gpiozero import PWMOutputDevice
left, right = PWMOutputDevice(18, frequency=500), PWMOutputDevice(13, frequency=500)
cam = Picamera2()
cam.configure(cam.create_video_configuration(main={"size": (160, 120), "format": "BGR888"}))
cam.start()
while True:
    img = cam.capture_array().astype(int)
    red = (img[..., 0] > 100) & (img[..., 0] > 2 * img[..., 1])
    if not red.any():
        left.value, right.value = .5, 0
        print("looking")
        continue
    where = red.nonzero()[1].mean() / 80 - 1
    left.value, right.value = min(max(.6 + where, 0), 1), min(max(.6 - where, 0), 1)
    print("post", round(where, 2))
"""
THINK = """import base64, cv2, time
from gpiozero import PWMOutputDevice
left, right = PWMOutputDevice(18, frequency=500), PWMOutputDevice(13, frequency=500)
cam = cv2.VideoCapture(0)
def ask_model(jpeg):
    '''Stands in for a model that is sent a picture and answers in words.'''
    import io, numpy
    from PIL import Image
    img = numpy.asarray(Image.open(io.BytesIO(base64.b64decode(jpeg)))).astype(int)
    red = (img[..., 0] > 100) & (img[..., 0] > 2 * img[..., 1])
    x = red.nonzero()[1].mean() / img.shape[1] if red.any() else None
    return "turn right" if x is None or x > .6 else "turn left" if x < .4 else "straight on"
while True:
    ok, frame = cam.read()
    ok, jpeg = cv2.imencode(".jpg", frame)
    began = time.time()
    answer = ask_model(base64.b64encode(jpeg.tobytes()).decode())
    print(answer, round(time.time() - began, 2))
    left.value, right.value = {"turn right": (.5, 0), "turn left": (0, .5), "straight on": (.7, .7)}[answer]
    time.sleep(.1)
    left.off(); right.off()
"""


def rover(code, allow=True, post=(700, -260), size=(640, 480), fps=30):
    """Two driven wheels and a skid, a Raspberry Pi with a camera in front, and a red post that stands off to its right."""
    hub = {"type": "connector", "name": "hub", "origin": [0, 0, 0], "z": [0, -1, 0], "x": [1, 0, 0]}
    wheel = lambda name: part(name, {"type": "cylinder", "d": 60, "h": 10, "axis": "Y"}, hub, material="rubber")
    d = make(part("chassis", {"type": "box", "size": [140, 80, 20]}, {"type": "cylinder", "d": 14, "h": 12, "axis": "Y", "at": [50, -6, -6]},
                  {"type": "connector", "name": "left", "origin": [-40, 40, 17], "z": [0, 1, 0], "x": [1, 0, 0]}, {"type": "connector", "name": "right", "origin": [-40, -40, 17], "z": [0, -1, 0], "x": [1, 0, 0]}, material="nylon"),
             wheel("wheel_l"), wheel("wheel_r"), {**box("post", 60, 60, 200), "color": [1, 0, 0]}, put("chassis", at=[0, 0, 13], ground=True), put("wheel_l"), put("wheel_r"), put("post", at=[*post, 0]),
             {"do": "add_joint", "id": "l", "a": "chassis.left", "b": "wheel_l.hub", "type": "revolute", "offset": 2}, {"do": "add_joint", "id": "r", "a": "chassis.right", "b": "wheel_r.hub", "type": "revolute", "offset": 2},
             sym("RASPBERRY_PI_5", "A1"), sym("SUPPLY", "PS1", volts=6.0), wire("PS1.-", "A1.GND"),
             *(x for q, dd, m, pin in (("Q1", "D1", "M1", "GP18"), ("Q2", "D2", "M2", "GP13")) for x in (sym("NMOS", q), sym("D", dd), sym("MOTOR", m, volts=6.0, v_max=7.0, ohms=3.0, amps_run=.12),
               wire("PS1.+", f"{m}.+"), wire(f"{m}.-", f"{q}.D"), wire(f"{q}.S", "PS1.-"), wire(f"A1.{pin}", f"{q}.G"), wire(f"{dd}.A", f"{q}.D"), wire(f"{dd}.K", "PS1.+"))))
    COMMANDS["set_code"](d, "A1", {"main.py": code})
    for j, m, back in (("l", "M1", False), ("r", "M2", True)):
        COMMANDS["wire_joint"](d, j, m, {"rpm": 150, "stall_nm": .15, "reverse": back})
    COMMANDS["set_camera"](d, "A1", "chassis", [70, 0, 40], [1, 0, 0], 80, size=list(size), fps=fps)
    if allow:
        consent.allow(d.data["code"]["A1"]["files"])
    return d


def drive(d, seconds):
    return simulate(d.data, d.params, seconds, ["x(chassis)", "y(chassis)"], release=True, damage=False)


def places(r, name):
    return dict(zip(*(np.round(x, 9) for x in trace(r, name))))


def test_a_robot_steers_to_what_its_camera_sees_and_does_the_same_again():
    d = rover(SEE)
    r = drive(d, 1.2)
    saw = [float(x.split()[1]) for x in said(r)]
    assert len(saw) == 35 and saw[0] > .4 and max(map(abs, saw[-6:])) < .05, saw      # 30 pictures a second; off to the right at first, straight ahead at the end
    x, y = trace(r, "x(chassis)")[1][-1], trace(r, "y(chassis)")[1][-1]
    assert x > .2 and y < -.05, (x, y)
    assert note(r, "What it works out takes no time here") and note(r, "half a minute to start up"), r["notes"]
    again = drive(d, 1.2)
    assert again["told"] == r["told"] and places(again, "x(chassis)") == places(r, "x(chassis)")


def test_a_model_that_is_asked_takes_the_time_it_is_given():
    d = rover(THINK)
    COMMANDS["set_code_time"](d, "A1", "ask_model", .3)
    r = drive(d, .8)
    assert said(r) == ["turn right 0.3", "turn right 0.3"] and note(r, "ask_model, 300 ms each time"), (said(r), r["notes"])
    assert abs(when(r, "turn") - 1 / 3) < .002, r["told"]       # the first picture comes after a thirtieth of a second
    at, x = trace(r, "x(chassis)")
    assert abs(np.interp(.33, at, x)) < 5e-4 < x[-1], x[-1]
    refused("no function 'ask'", COMMANDS["set_code_time"], d, "A1", "ask", .3)
    COMMANDS["set_code_time"](d, "A1", "ask_model", 0)
    assert "ask_model" not in str(d.data["code"]["A1"].get("takes"))


def seen_by(d, ref):
    return {n: on for n, (on, _) in pi.cameras(d.data, ref).items()}


def test_a_camera_goes_with_its_board_and_part():
    d = rover(SEE)
    with tempfile.TemporaryDirectory() as t:
        d = saved(d, t)
        text = script.written(d.data)
        assert script.written(_filled(script.read(text).data)) == text and "fps" in text
        assert seen_by(d, "A1") == {"0": "chassis"}
        COMMANDS["rename_symbol"](d, "A1", "A7")
        assert seen_by(d, "A7") == {"0": "chassis"} and not seen_by(d, "A1")
        COMMANDS["set_camera"](d, "A7", "post", [30, 0, 40], [1, 0, 0], 60, number=1)
        COMMANDS["set_camera"](d, "A7", "post", [30, 0, 40], [1, 0, 0], 60)
        assert seen_by(d, "A7") == {"0": "post", "1": "post"}
        COMMANDS["delete_camera"](d, "A7", 1)
        refused("no camera 1", COMMANDS["delete_camera"], d, "A7", 1)
        COMMANDS["delete_symbol"](d, "A7")
        assert "cameras" not in str(d.data["assembly"]["components"])
    refused("Raspberry Pi", COMMANDS["set_camera"], build(sym("ARDUINO_UNO", "A1")), "A1", "post", [0, 0, 0], [1, 0, 0], 60)
    r = run(board("from picamera2 import Picamera2\nPicamera2()\n"), .01)
    assert note(r, "camera"), r["notes"]


# ---- the other places that run a program

def test_code_tests_run_it():
    text = "from gpiozero import LED, Button\nfrom signal import pause\nled, b = LED(17), Button(27)\nb.when_pressed = lambda: (led.on(), print('on'))\npause()\n"
    d = board(text, *LAMP, sym("SWITCH", "SW1", closed=False), wire("SW1.1", "A1.GP27"), wire("SW1.2", "A1.GND"))
    with tempfile.TemporaryDirectory() as t:
        for name, end in (("good", "high"), ("bad", "low")):
            COMMANDS["set_code_test"](d, name, f'wait 50 ms\ncheck A1.GP17 = low\nSW1 = closed\nwait 50 ms\ncheck A1.GP17 = {end}\ncheck A1 printed "on"')
        good, bad = (code_tests.trial(Path(t), d.data, n) for n in ("good", "bad"))
        assert all(ok for _, ok, _ in good["rows"]) and [ok for _, ok, _ in bad["rows"]].count(False) == 1, (good, bad)
        COMMANDS["set_code"](d, "A1", {"main.py": text + "# changed\n"})
        consent.SEEN, old = .5, consent.SEEN
        try:
            refused("allow it first", code_tests.run, t, d.data)
        finally:
            consent.SEEN = old


def test_will_it_work_runs_it():
    with tempfile.TemporaryDirectory() as t:
        d = saved(rover(SEE), t)
        s = trials.run(t, d, {"seconds": .4, "release": True, "damage": False}, 3, ["end('x(chassis)') > 0"])
        r = trials.standing(s["folder"])
        assert r["done"] == 3 and not r["lost"], (r["lost"], r["first"])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
