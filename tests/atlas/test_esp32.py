"""An ESP32 that runs its compiled program from its own start-up code on, by itself and with its circuit. The expected answers are worked out here, by Python or from Espressif's datasheet."""
import hashlib
import json
import math
import struct
import tempfile
from pathlib import Path

import numpy as np
import test_coupled as moving
from test_code_tests import add, saved, tried, wrong
from test_programs import coded, near, printed, refused
from test_solve import sym, wire

from atlas import trials
from atlas.elec import esp, live, mcu, programs, spice
from atlas.elec.circuit import Circuit
from atlas.mech.motion import simulate

DEVKIT = {"type_": "ESP32_DEVKITC"}
IDLE = 1 << 0 | 1 << 1 | 1 << 3 | 1 << 5 | 1 << 15       # the pins that are pulled up as it starts
SUMS = r"""#include <mbedtls/sha256.h>
#include <Preferences.h>
volatile int64_t A=-1234567890123LL,B=98765LL; volatile uint64_t U=0xFEDCBA9876543210ULL; volatile int32_t L=-7654321; volatile int16_t M=-1234; volatile float F=2.5f,G=-0.3f; volatile double D=98765.4321,E=-2.7;
void p64(int64_t x){Serial.printf("%016llx\n",(unsigned long long)x);} void pf(float x){uint32_t u;memcpy(&u,&x,4);Serial.printf("%08lx\n",(unsigned long)u);} void pd(double x){uint64_t u;memcpy(&u,&x,8);p64(u);}
uint32_t rr(uint32_t x,int n){return x>>n|x<<(32-n);}
int cmp(const void*a,const void*b){uint32_t x=*(uint32_t*)a,y=*(uint32_t*)b;return x<y?-1:x>y;}
uint32_t v[2000];
void setup(){ Serial.begin(115200); Serial.println();Serial.println("sums"); p64(A/B);p64(A%B);p64(A*B);p64(U/12345u);p64(U>>13);p64(A>>9);Serial.println(L/123);Serial.println(L%123);Serial.println((long)M*L);Serial.println((uint32_t)L*77777u);Serial.println((uint32_t)L/77777u);Serial.println(__builtin_clz((uint32_t)-L));Serial.println(__builtin_popcount(L));
 pf(F+G);pf(F*G);pf(G/F);pf(sqrtf(F));pf(1.0f/G);pd(D+E);pd(D*E);pd(E/D);pd(sqrt(D));Serial.println((long)(F*1e6f));Serial.println(lroundf(G*10));Serial.printf("%.9f %.9f %.9f %.6f\n",sin(D),exp(E),atan2(E,D),pow(D,.3));
 uint8_t h[32]; mbedtls_sha256((const uint8_t*)"abc",3,h,0); for(int i=0;i<32;i++)Serial.printf("%02x",h[i]); Serial.println();
 uint32_t r=12345; for(int i=0;i<2000;i++){r=r*1103515245u+12345u;v[i]=r;} qsort(v,2000,4,cmp); uint32_t s=2166136261u; for(int i=0;i<2000;i++)s=(s^v[i])*16777619u; Serial.println(s);
 String q="At";q+="las ";q+=42;q.toUpperCase();Serial.println(q);
 unsigned long t=micros();delayMicroseconds(1000);Serial.println(micros()-t);t=millis();delay(100);Serial.println(millis()-t);
 Preferences p;p.begin("x");int n=p.getInt("n",0);p.putInt("n",n+1);Serial.printf("starts %d\n",n+1);
 Serial.println("end"); }
void loop(){ delay(3); Serial.println(micros()); }"""
PINS = r"""#include <Wire.h>
#include "pins.h"
volatile int n=0; void IRAM_ATTR hit(){n++;}
int rd(int a,int r){Wire.beginTransmission(a);Wire.write(r);if(Wire.endTransmission(false))return -1;Wire.requestFrom(a,1);return Wire.read();}
void setup(){ Serial.begin(115200); pinMode(23,OUTPUT); ledcAttach(18,5000,8);ledcWrite(18,64); dacWrite(25,128); pinMode(4,INPUT_PULLDOWN); pinMode(13,INPUT_PULLUP); attachInterrupt(19,hit,RISING);
 delay(50);noInterrupts();int k=n;interrupts(); Serial.printf("hits: %d\npins: %d%d\nmv: %d\nraw: %d\n",k,digitalRead(4),digitalRead(13),(int)analogReadMilliVolts(34),analogRead(34));
 Wire.begin(16,17);Serial.printf("who: %x\nnobody: %d\n",rd(0x68,0x75),rd(0x23,0)); Wire.beginTransmission(0x68);Wire.write(0x6B);Wire.write(0);Wire.endTransmission();delay(5);int16_t z=rd(0x68,0x3F)<<8|rd(0x68,0x40);Serial.printf("g: %.2f\n",z/16384.0);
 pinMode(32,OUTPUT);digitalWrite(32,HIGH);unsigned long t=micros();while(analogReadMilliVolts(33)<1500){}Serial.printf("tau: %lu\n",micros()-t);Serial.println("blink"); }
void loop(){ digitalWrite(23,HIGH);delay(10);digitalWrite(23,LOW);delay(20); }"""
TROUBLE = r"""#include <WiFi.h>
#include <Preferences.h>
void bad(int *p) { *p = 1; }
void setup() { pinMode(2, OUTPUT); digitalWrite(2, HIGH); Serial.begin(115200); Preferences p; p.begin("x"); int n = p.getInt("n", 0) + 1; p.putInt("n", n); Serial.printf("start %d\n", n); }
void loop() {
  switch (Serial.read()) {
    case 'x':
      bad((int *)4); break;
    case 'r': ESP.restart(); break;
    case 'a': abort(); break;
    case 'w': Serial.println(WiFi.begin("home", "secret") == WL_CONNECTED ? "online" : "offline"); break;
    case 's': esp_sleep_enable_timer_wakeup(50000); esp_deep_sleep_start();
  }
}"""
LAMP = r'''#include "pins.h"
int n = 0;
void setup() { Serial.begin(115200); pinMode(23, OUTPUT); pinMode(22, OUTPUT); pinMode(4, INPUT_PULLUP); ledcAttach(18, 1000, 10); ledcWrite(18, 256); Serial.println("ready"); }
void loop() {
  static int was = HIGH; int now = digitalRead(4); if (now != was) { was = now; Serial.println(now ? "off" : "on"); } digitalWrite(23, !now);
  digitalWrite(22, (micros() / 5000) % 2); if (Serial.available() && Serial.read() == 'g') { Serial.print("pot: "); Serial.println(analogReadMilliVolts(34)); } }'''
SWEEP = "void setup() { ledcAttach(18, 50, 14); ledcWrite(18, 1229); } void loop() {}"        # 1.5 ms of 20 ms


def esp32(text, *more, usb=True):
    return coded(text, *more, usb=usb, **DEVKIT)


def chip(text) -> tuple[programs.Build, esp.Esp]:
    b = programs.build(Circuit(esp32(text).data), "A1")
    assert b.ok, programs.in_words(b)
    return b, power(b)


def power(b, flash=b"", levels=IDLE) -> esp.Esp:
    c = esp.Esp(flash or b.program, b.elf)
    c.wire(0)
    c.see(levels)
    c.boot()
    return c


def said(c) -> list[str]:
    return bytes(x for _, x in c.heard()).decode("latin-1").split("\r\n") if c else []


def own(r, ref="A1") -> list[str]:
    """What the program printed, without what the chip itself says as it starts."""
    rows = printed(r, ref)
    first = max((i for i, s in enumerate(rows) if s.startswith("entry 0x")), default=-1)
    return rows[first + 1:]


# ---- the chip by itself

def test_it_calculates_and_keeps_like_a_real_one():
    b, c = chip(SUMS)
    c.run(.6)
    assert not c.lost() and not c.missing() and not c.story()
    rows = [s for ln in said(c) for s in ln.split("\n")]
    assert rows[0].startswith("ets ") and any(s.startswith("rst:0x1 (POWERON_RESET),boot:0x13") for s in rows), rows[:4]
    got = rows[rows.index("sums") + 1:]
    A, B, U, L, M = -1234567890123, 98765, 0xFEDCBA9876543210, -7654321, -1234
    F, G, D, E, f = np.float32(2.5), np.float32(-.3), 98765.4321, -2.7, np.float32
    cut, h64, u = lambda a, b: int(math.copysign(abs(a) // abs(b), a * b)), lambda x: f"{x & (1 << 64) - 1:016x}", 0xFFFFFFFF
    pf, pd = lambda x: f"{struct.unpack('<I', struct.pack('<f', x))[0]:08x}", lambda x: f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}"
    want = [h64(cut(A, B)), h64(A - cut(A, B) * B), h64(A * B), h64(U // 12345), h64(U >> 13), h64(A >> 9), str(cut(L, 123)), str(L - cut(L, 123) * 123), str(((M * L & u) ^ 1 << 31) - (1 << 31)), str((L & u) * 77777 & u), str((L & u) // 77777),
            str(32 - (-L).bit_length()), str((L & u).bit_count()), pf(F + G), pf(F * G), pf(G / F), pf(np.sqrt(F)), pf(f(1) / G), pd(D + E), pd(D * E), pd(E / D), pd(math.sqrt(D)), "2500000", "-3",
            f"{math.sin(D):.9f} {math.exp(E):.9f} {math.atan2(E, D):.9f} {D ** .3:.6f}", hashlib.sha256(b"abc").hexdigest()]
    assert got[:len(want)] == want, [x for x in zip(got, want) if x[0] != x[1]]
    r, row, s = 12345, [], 2166136261
    for _ in range(2000):
        r = r * 1103515245 + 12345 & u
        row.append(r)
    for x in sorted(row):
        s = (s ^ x) * 16777619 & u
    got = got[len(want):]
    assert got[:2] == [str(s), "ATLAS 42"] and 1000 <= int(got[2]) <= 1010 and got[3] in ("99", "100", "101") and got[4:6] == ["starts 1", "end"], got[:7]

    c.keep()
    c.run(.65)
    first, at, pins = c.heard(), c.now, c.high
    c.back()
    c.run(.62)
    c.run(.65)
    assert c.heard() == first and len(first) > 60 and (c.now, c.high) == (at, pins)

    kept = c.flash()
    c.close()
    c = power(b, kept)
    c.run(.6)
    assert "starts 2" in [s for ln in said(c) for s in ln.split("\n")]
    c.close()


def test_what_it_needs_and_what_is_told_without_it():
    old = live.esp.rom_file
    esp.rom.cache_clear()
    try:
        live.esp.rom_file = lambda: None
        refused("put esp32_rev300_rom.elf in atlas_deps/esp-rom-elfs", esp.rom)
    finally:
        live.esp.rom_file = old
        esp.rom.cache_clear()
    d = coded("void setup(){}\nvoid loop(){}", sym("R", "R1", ohms=1000), wire("A1.IO4", "R1.1"), wire("R1.2", "A1.GND"), type_="ESP32_S3_DEVKITC", usb=True)
    assert not programs.runnable(Circuit(d.data))
    notes = spice.over_time(Circuit(d.data), .001)["notes"]
    assert any("can't simulate the program of A1" in n and "ESP32-S3" in n for n in notes) and not any("Your Arduino code" in n for n in notes), notes
    refused("an Arduino Uno or Nano, a bare ATmega328P, an ESP32-DevKitC", add, d, "t", "wait 1 s\ncheck A1.IO4 = low")


# ---- with its circuit

def test_its_pins_and_the_circuit_share_one_clock():
    d = esp32(PINS, sym("R", "R1", ohms=1000), wire("A1.IO23", "R1.1"), wire("R1.2", "A1.GND"), sym("R", "R2", ohms=1000), wire("A1.IO18", "R2.1"), wire("R2.2", "A1.IO19"), sym("R", "R3", ohms=1e5), wire("A1.IO25", "R3.1"), wire("R3.2", "A1.GND"),
              sym("R", "R4", ohms=1e6), wire("A1.IO4", "R4.1"), wire("R4.2", "A1.3V3"), sym("R", "R5", ohms=10000), sym("R", "R6", ohms=10000), wire("A1.3V3", "R5.1"), wire("R5.2", "A1.IO34"), wire("A1.IO34", "R6.1"), wire("R6.2", "A1.GND"),
              sym("R", "R7", ohms=10000), sym("C", "C1", farads=1e-6), wire("A1.IO32", "R7.1"), wire("R7.2", "C1.1"), wire("C1.2", "A1.GND"), wire("C1.1", "A1.IO33"), sym("R", "R8", ohms=1e6), wire("A1.IO13", "R8.1"), wire("R8.2", "A1.GND"),
              sym("MPU6050", "U2"), wire("U2.VCC", "A1.3V3"), wire("U2.GND", "A1.GND"), wire("U2.SDA", "A1.IO16"), wire("U2.SCL", "A1.IO17"))
    r = spice.over_time(Circuit(d.data), .5, ["A1.IO23", "A1.IO18", "A1.IO25", "A1.IO4", "A1.3V3", "A1.IO34"])
    rows = own(r)
    get = {k: v.strip() for k, _, v in (s.partition(":") for s in rows) if v}
    traces = {t["name"]: t for t in r["traces"]}

    # delay(10) and delay(20). The first begins between two ticks of the chip's operating system, so it is up to a tick longer or shorter.
    first, times = r["signals"]["edges"]["A1.IO23"]
    ups, downs = times[0::2], times[1::2]
    assert first == 0 and len(ups) >= 5
    assert abs(downs[0] - ups[0] - .01) < 1.1e-3
    for a, b, c in zip(ups[1:], downs[1:], ups[2:]):
        assert abs(b - a - .01) < 2e-5 and abs(c - a - .03) < 2e-5, (a, b, c)

    # 80 MHz / 5000 Hz / 256 steps, with 64 of them high.
    near(traces["A1.IO18"]["hz"], 5000, 1e-4)
    near(traces["A1.IO18"]["duty"], .25, .003)
    assert abs(int(get["hits"]) - 252) <= 4, get        # 50 ms of it, and what came while the pins after it were set up
    assert get["pins"] == "01"
    near(traces["A1.IO25"]["end"], 3.3 * 128 / 255, .02)
    near(traces["A1.IO4"]["end"], traces["A1.3V3"]["end"] * 45 / 1045, .02)

    volts = traces["A1.IO34"]["end"] * 1000
    assert abs(int(get["mv"]) - volts) < 8, (get["mv"], volts)
    assert abs(int(get["raw"]) - 1871) < 25, get        # what a real one shows for 1.65 V with this reference, well above 4095 / 2 x 1.65 / 3.3
    assert get["who"] == "68" and get["nobody"] == "-1" and get["g"] in ("0.99", "1.00", "1.01")
    near(float(get["tau"]), 1e4 * math.log(1 / (1 - 1.5 / (3.3 * 10000 / 10033))), .04)
    assert [n for n in r["notes"] if "I2C address 0x23" in n] == r["notes"] and not r["over"], (r["notes"], r["over"])


def test_crashes_restarts_and_what_cannot_be_simulated():
    d = esp32(TROUBLE, sym("LED", "D1"), sym("R", "R1", ohms=330), wire("A1.IO2", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "A1.GND"), sym("SWITCH", "SW1", closed=False), wire("SW1.1", "A1.EN"), wire("SW1.2", "A1.GND"),
              sym("R", "R2", ohms=1000), wire("A1.IO12", "R2.1"), sym("SWITCH", "SW2", closed=False), wire("R2.2", "SW2.1"), wire("SW2.2", "A1.3V3"))
    tell = lambda *q: {"SW1": [[0, "open"]], "A1.serial": [list(x) for x in q]}
    c = Circuit(d.data)

    r = spice.over_time(c, 1.05, ["A1.IO2"], "off", tell([.35, "x"]))       # it takes a quarter of a second to put what went wrong into its flash memory
    assert "start 1" in printed(r) and "start 2" in printed(r) and any("Guru Meditation Error: Core  1 panic'ed (StoreProhibited)" in s for s in printed(r)) and "EXCVADDR: 0x00000004" in "\n".join(printed(r))
    note, = r["notes"]
    assert note.startswith("The program of A1 crashed at 35") and "there is no memory, near main.ino:3." in note and live.upsets(r["notes"]) == [note], r["notes"]

    r = spice.over_time(c, .5, ["A1.IO2"], "off", tell([.35, "w"]))
    assert own(r)[-1] == "offline" and [n for n in r["notes"] if "uses Wi-Fi, which Colosseum can't simulate" in n], (own(r), r["notes"])

    r = spice.over_time(c, .75, ["A1.IO2"], "off", tell([.35, "r"]))
    assert own(r) == ["start 2"] and any("restarted the chip itself at 35" in n for n in r["notes"]) and not live.upsets(r["notes"]), r["notes"]

    r = spice.over_time(c, .8, ["A1.IO2"], "off", tell([.35, "s"]))
    first, times = r["signals"]["edges"]["A1.IO2"]
    assert own(r) == ["start 2"] and any("DEEPSLEEP_RESET" in s for s in printed(r)) and not r["notes"], (printed(r), r["notes"])
    assert times[1] > .35 and times[2] - times[1] > .05       # the pin lets go while it sleeps

    r = spice.over_time(c, .75, ["A1.IO2"], "off", {"SW1": [[0, "open"], [.35, "closed"], [.4, "open"]]})
    assert own(r) == ["start 2"] and any("its reset pin went low" in n for n in live.upsets(r["notes"])), r["notes"]

    r = spice.over_time(c, .02, ["A1.IO2"], "off", tell([.01, "x"]))
    assert any("was over before the program of A1 began" in n for n in r["notes"]), r["notes"]

    r = spice.over_time(c, .1, ["A1.IO2"], "off", {"SW2": [[0, "closed"]]})
    assert "told" not in r and any("pin 12 was high as it started" in n for n in live.upsets(r["notes"])), r["notes"]


def test_a_dip_of_its_supply_restarts_it():
    d = esp32(SWEEP, sym("SUPPLY", "PS1", volts=5.0), wire("PS1.+", "A1.5V"), wire("PS1.-", "A1.GND"), sym("R", "R1", ohms=1000), wire("A1.IO18", "R1.1"), wire("R1.2", "A1.GND"), usb=False)
    r = spice.over_time(Circuit(d.data), .5, ["A1.IO18"], "off", {"PS1": [[0, 5], [.25, 2], [.255, 5]]})
    assert any("restarted at 25" in n and "its supply fell to 2." in n for n in r["notes"]), r["notes"]
    assert sum("POWERON_RESET" in s for s in printed(r)) == 2
    near(r["traces"][0]["max"], 3.3 * 1000 / 1033, .03)


# ---- the rest of Atlas

def test_its_programs_can_have_tests():
    d = esp32(LAMP, sym("SWITCH", "SW1", closed=False), sym("LED", "D1"), sym("R", "R1", ohms=330), sym("POT", "RV1"), wire("A1.IO23", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "A1.GND"), wire("SW1.1", "A1.IO4"), wire("SW1.2", "A1.GND"),
              wire("RV1.1", "A1.GND"), wire("RV1.3", "A1.3V3"), wire("RV1.W", "A1.IO34"))
    good, bad = tried(d, '''RV1 = 25%
        wait 400 ms
        check A1 printed "ready"
        check A1.IO23 = low
        check hz(A1.IO22) = 100 +- 1
        check pulse(A1.IO22) = 5 ms +- 1%
        check hz(A1.IO18) = 1 kHz +- 0.1%
        check duty(A1.IO18) = 25 +- 0.2
        SW1 = closed
        wait 20 ms
        check A1.IO23 = high
        check A1 printed "on"
        RV1 = 75%
        wait 20 ms
        send A1 "g"
        wait 20 ms
        check told(A1, pot) = 2475 +- 25''', 'wait 200 ms\ncheck A1.IO23 = high\ncheck A1 printed "off"')
    assert good["ok"] and not good["wrong"], (good["wrong"], good["rows"], good["notes"])
    assert not bad["ok"] and wrong(bad) == [2, 3], bad["rows"]


def test_it_moves_the_assembly_once_and_many_times():
    d = moving.design(*moving.arm(), moving.around(medium="vacuum", floor=False), sym("ESP32_DEVKITC", "A1", usb=True), sym("SERVO", "M1"), sym("SUPPLY", "PS1", volts=5.0), wire("PS1.+", "M1.VCC"), wire("PS1.-", "M1.GND"), wire("M1.GND", "A1.GND"), wire("A1.IO18", "M1.SIG"),
                      code={"A1": SWEEP}, lift={"M1": {"at_1ms": 0, "at_2ms": 90}})
    r = simulate(d.data, d.params, 1.0, ["lift", "I(M1.VCC)"])
    end = moving.trace(r, "lift")[1][-1]
    # Espressif's code takes the 1 MHz clock for this and divides it by 313 / 256, the nearest it can. That makes 1229 steps 1502.65 us long, not 1500.
    assert abs(end - 90 * (1229 * 313 / 256 / 1000 - 1)) < .1 and not any("never got a pulse" in n for n in r["notes"]), (end, r["notes"])
    with tempfile.TemporaryDirectory() as t:
        s = trials.run(t, saved(d, t), {"seconds": .8, "release": True}, 3, ["end('lift') > 30"])
        got = trials.standing(s["folder"])
        assert got["done"] == 3 and got["good"] == 3 and not got["lost"], got
