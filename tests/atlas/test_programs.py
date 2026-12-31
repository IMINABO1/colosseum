"""Programs kept in the design, the chip that runs them, and the program and circuit on one clock. The expected answers are worked out here, from the datasheet or by Python."""
import hashlib
import math
import struct
import sys
import time

from test_solve import build, supply, sym, wire

from atlas.doc import COMMANDS, CommandError
from atlas.elec import live, mcu, programs, spice
from atlas.elec.circuit import Circuit
from atlas.elec.firmware import pins_file
from atlas.rules import check

SUMS = r"""#include <EEPROM.h>
#include <avr/wdt.h>
#include <avr/sleep.h>
const uint32_t K[64] PROGMEM={0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
uint32_t rr(uint32_t x,int n){return x>>n|x<<(32-n);}
void sha(const char*m){uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19},w[64];uint8_t b[64]={0};int n=strlen(m);memcpy(b,m,n);b[n]=0x80;b[62]=(n*8)>>8;b[63]=n*8;
 for(int i=0;i<16;i++)w[i]=(uint32_t)b[4*i]<<24|(uint32_t)b[4*i+1]<<16|(uint32_t)b[4*i+2]<<8|b[4*i+3];
 for(int i=16;i<64;i++){uint32_t a=rr(w[i-15],7)^rr(w[i-15],18)^w[i-15]>>3,c=rr(w[i-2],17)^rr(w[i-2],19)^w[i-2]>>10;w[i]=w[i-16]+a+w[i-7]+c;}
 uint32_t v[8];memcpy(v,h,32);for(int i=0;i<64;i++){uint32_t s1=rr(v[4],6)^rr(v[4],11)^rr(v[4],25),ch=(v[4]&v[5])^(~v[4]&v[6]),t1=v[7]+s1+ch+pgm_read_dword(&K[i])+w[i],s0=rr(v[0],2)^rr(v[0],13)^rr(v[0],22),mj=(v[0]&v[1])^(v[0]&v[2])^(v[1]&v[2]),t2=s0+mj;for(int j=7;j>0;j--)v[j]=v[j-1];v[4]+=t1;v[0]=t1+t2;}
 for(int i=0;i<8;i++){char s[9];sprintf(s,"%08lx",h[i]+v[i]);Serial.print(s);}Serial.println();}
volatile int64_t A=-1234567890123LL,B=98765LL; volatile uint64_t U=0xFEDCBA9876543210ULL; volatile int32_t L=-7654321; volatile int16_t M=-1234; volatile int8_t Q=-77; volatile float F=2.5f,G=-0.3f;
void p64(int64_t x){char s[17];sprintf(s,"%08lx%08lx",(uint32_t)((uint64_t)x>>32),(uint32_t)x);Serial.println(s);}
int cmp(const void*a,const void*b){return *(int*)a-*(int*)b;}
volatile int woke=0; ISR(WDT_vect){woke++;}
void setup(){ Serial.begin(115200); sha("abc"); p64(A/B);p64(A%B);p64(A*B);p64(U/12345u);p64(U>>13);p64(A>>9);Serial.println(L/123);Serial.println(L%123);Serial.println((long)M*Q);Serial.println((uint32_t)L*77777UL);Serial.println(M>>3);Serial.println(Q*Q);
 Serial.println(sin(F),6);Serial.println(exp(G),6);Serial.println(sqrt(F)*G,6);Serial.println(atan2(G,F),6);Serial.println((long)(F*1e6));Serial.println(pow(F,3.3),4);
 int a[40];uint16_t s=7;for(int i=0;i<40;i++){s=s*25173u+13849u;a[i]=(int)s/4;}qsort(a,40,2,cmp);bool ok=true;for(int i=1;i<40;i++)ok&=a[i-1]<=a[i];Serial.println(ok?"sorted":"BAD");Serial.println(a[0]);Serial.println(a[39]);
 EEPROM.update(5,123);EEPROM.put(10,F);float z;EEPROM.get(10,z);Serial.println(EEPROM.read(5)+z);
 String q="At";q+="las ";q+=42;q.toUpperCase();Serial.println(q);
 unsigned long t=micros();delayMicroseconds(1000);t=micros()-t;Serial.println(t);t=millis();delay(250);Serial.println(millis()-t);
 cli();wdt_reset();WDTCSR|=1<<WDCE|1<<WDE;WDTCSR=1<<WDIE|1<<WDP1|1<<WDP0;sei();t=millis();set_sleep_mode(SLEEP_MODE_IDLE);while(!woke)sleep_mode();Serial.println(millis()-t);wdt_disable();
 Serial.println("end"); }
void loop(){}"""
PINS = r"""#include <Servo.h>
void setup(){ pinMode(3,1);pinMode(5,1);pinMode(6,1);pinMode(11,1); analogWrite(3,64);analogWrite(5,64);analogWrite(6,200);analogWrite(11,1);
 pinMode(4,OUTPUT);pinMode(2,OUTPUT); noInterrupts(); PORTD|=16;delayMicroseconds(1000);PORTD&=~16; interrupts(); digitalWrite(2,HIGH);digitalWrite(2,LOW);
 static Servo s; s.attach(9); s.writeMicroseconds(1234); delay(100); tone(8,1000); delay(50); noTone(8);
 TCCR1A=0xA2;TCCR1B=0x11;ICR1=400;OCR1A=100;OCR1B=0;pinMode(10,OUTPUT); s.detach(); TCCR1A=0xA2; }
void loop(){}"""
BUS = r"""#include <Wire.h>
volatile unsigned long at=0; volatile int n=0; void hit(){at=micros();n++;}
volatile int pc=0; ISR(PCINT0_vect){pc++;}
void setup(){ Serial.begin(115200); Wire.begin(); Wire.setClock(400000);
 unsigned long t=micros(); Wire.beginTransmission(0x68);Wire.write(0x3B);Serial.println(Wire.endTransmission(false));Wire.requestFrom(0x68,6);while(Wire.available()){Serial.print(Wire.read());Serial.print(' ');}Serial.println();
 Wire.beginTransmission(0x68);Wire.write(0x6B);Wire.write(9);Wire.write(8);Serial.println(Wire.endTransmission());
 Wire.beginTransmission(0x11);Serial.println(Wire.endTransmission());
 t=micros();int a=analogRead(A2);t=micros()-t;Serial.println(a);Serial.println(t); analogReference(INTERNAL);Serial.println(analogRead(A0));
 pinMode(2,INPUT_PULLUP);attachInterrupt(digitalPinToInterrupt(2),hit,FALLING); PCICR|=1;PCMSK0|=1; delay(50); Serial.println(n);Serial.println(at);Serial.println(pc);
 Serial.println(pulseIn(7,HIGH)); Serial.println(digitalRead(12)); }
void loop(){}"""


def near(got, want, off=.02):
    assert abs(got - want) <= abs(want) * off + 1e-9, f"{got} should be {want}"


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
        return
    raise AssertionError(f"not refused: {words}")


def coded(text, *more, ref="A1", type_="ARDUINO_UNO", **props):
    d = build(sym(type_, ref, **({"usb": True} if type_ == "ARDUINO_UNO" else {}), **props), *more)
    COMMANDS["set_code"](d, ref, text if isinstance(text, dict) else {"main.ino": text})
    return d


def compiled(text):
    b = programs.build(Circuit(coded(text).data), "A1")
    assert b.ok, programs.in_words(b)
    return b


def alone(text, seconds, live=0):
    b = compiled(text)
    m = mcu.Mcu(b.program, b.floor())
    m.wire(live, 1)
    m.run(seconds)
    said = bytes(x for _, x in m.heard()).decode()
    assert not m.lost(), m.lost()
    return said.split("\r\n"), m


def printed(r, ref="A1"):
    return [text for _, text in r["told"][ref]]


# ---- the chip by itself

def test_the_chip_calculates_like_python():
    said, _ = alone(SUMS, 1.5)
    A, B, U, L, M, Q, F, G = -1234567890123, 98765, 0xFEDCBA9876543210, -7654321, -1234, -77, 2.5, struct.unpack("f", struct.pack("f", -.3))[0]
    cut, h64 = lambda a, b: int(math.copysign(abs(a) // abs(b), a * b)), lambda x: f"{x & (1 << 64) - 1:016x}"
    want = [hashlib.sha256(b"abc").hexdigest(), h64(cut(A, B)), h64(A - cut(A, B) * B), h64(A * B), h64(U // 12345), h64(U >> 13), h64(A >> 9), str(cut(L, 123)), str(L - cut(L, 123) * 123), str(M * Q),
            str((L & 0xFFFFFFFF) * 77777 & 0xFFFFFFFF), str(M >> 3), str(Q * Q)]
    assert said[:len(want)] == want, [x for x in zip(said, want) if x[0] != x[1]]
    rest = said[len(want):]
    for got, true in zip(rest, (math.sin(F), math.exp(G), math.sqrt(F) * G, math.atan2(G, F), 2500000, F ** 3.3)):
        near(float(got), true, 2e-5)
    s, row = 7, []
    for _ in range(40):
        s = (s * 25173 + 13849) & 0xFFFF
        row.append(cut(s - 65536 if s > 32767 else s, 4))
    assert rest[6:9] == ["sorted", str(min(row)), str(max(row))] and rest[9:11] == ["125.50", "ATLAS 42"], rest
    # The delay is stretched by the interrupts that send what was printed.
    assert 1000 <= int(rest[11]) <= 1130 and rest[12] == "250" and 125 <= int(rest[13]) <= 131 and rest[14] == "end", rest


def test_timers_make_the_signals_the_datasheet_says():
    b = compiled(PINS)
    m, edges, was = mcu.Mcu(b.program, b.floor()), {}, 0
    m.wire(0xFFFFFF, 1)
    while m.now < .2:
        m.run(.2)
        for bit in range(24):
            if (m.high ^ was) >> bit & 1:
                edges.setdefault(bit, []).append((m.now, m.high >> bit & 1))
        was = m.high

    def shape(pin, k):
        e = [x for x in edges[mcu.BITS[pin]]]
        ups = [i for i, x in enumerate(e) if x[1]]
        i = ups[k]
        return e[i + 1][0] - e[i][0], e[ups[k + 1]][0] - e[i][0]

    tick = 1 / 16e6
    for pin, high, period in (("D3", 128 * 64 * tick, 510 * 64 * tick), ("D5", 65 * 64 * tick, 256 * 64 * tick), ("D6", 201 * 64 * tick, 256 * 64 * tick), ("D11", 2 * 64 * tick, 510 * 64 * tick), ("D9", 1234e-6, .02), ("D8", 5e-4, 1e-3)):
        for got, want in zip(shape(pin, 3), (high, period)):
            assert abs(got - want) < 9e-6, (pin, got, want)


def test_the_circuit_stops_where_it_is_told_to():
    """ngspice runs on to the end when it is told to stop right after its last stop, or right beside an edge of a source."""
    d, step = build(sym("BATTERY_9V", "BT1"), sym("R", "R1", ohms=1000), sym("C", "C1", farads=1e-6), wire("BT1.+", "R1.1"), wire("R1.2", "C1.1"), wire("C1.2", "BT1.-")), 1e-5
    ckt, seconds = Circuit(d.data), 2000 * 1e-5
    for drive, most in ((None, 3e-4 * step), ({"BT1": {"wave": "square", "hz": 1000, "low": 0, "high": 9}}, .11 * step)):
        x = live.Live(ckt, {}, seconds, drive=drive, step=step)
        try:
            for n in range(1, 19):
                off = (1e-6, 1e-5, 1e-4, 1.36e-4, 1.5e-4, 1e-3)[n % 6] * step
                for t in (n * 1e-3 + off, n * 1e-3 + 2 * off):
                    assert abs(x.to(t)["time"] - t) < most and abs(x.t - t) < most, (drive, t, x.t)
            assert abs(x.to(seconds)["time"] - seconds) < 1e-9
        finally:
            x.close()
    x = live.Live(ckt, {}, seconds, step=step)
    try:
        ask = x.pipe._ask
        x.pipe._ask = lambda *lines: ask(*(q for q in lines if not q.startswith("stop")))
        try:
            x.to(1e-3)
        except live.Stuck as e:
            assert "instead of stopping at 1 ms" in str(e), e
        else:
            raise AssertionError("a circuit that ran past its stop was believed")
    finally:
        x.close()


def test_the_i2c_bus_the_adc_and_interrupts():
    b = compiled(BUS)
    m, L = mcu.Mcu(b.program, b.floor()), mcu.BITS
    m.wire(1 << L["D12"] | 1 << L["A2"], 1)
    m.slave(0x68)
    m.fill(0x68, 0x3B, bytes([1, 2, 3, 250, 251, 252]))
    m.see(1 << L["D2"] | 1 << L["D12"])
    for t, pin, level in ((.02, "D2", 0), (.03, "D2", 1), (.031, "D2", 0), (.035, "D8", 1), (.08, "D7", 1), (.08 + 583e-6, "D7", 0)):
        m.edge(t, L[pin], level)
    while m.now < .3:
        why = m.run(.3)
        if why == mcu.LOOK:
            m.see(1 << L["D12"], 1 << L["D12"])
        elif why == mcu.VOLTS:
            m.volts({2: 1.7, 0: .55}[m.asked & 15], 5, 5)
        elif why == mcu.BUS:
            m.fill(m.asked, 0, b"")
    said = bytes(x for _, x in m.heard()).decode().split("\r\n")
    assert said[:5] == ["0", "1 2 3 250 251 252 ", "0", "2", str(int(1.7 / 5 * 1024))], said
    # The first conversion takes 25 clocks of the ADC, which are 8 us each.
    assert 200 <= int(said[5]) <= 212 and said[6] == str(int(.55 / 1.1 * 1024)) and said[7] == "2" and said[9] == "1", said
    near(int(said[8]), 31000, .01)
    assert 570 <= int(said[10]) <= 590 and said[11] == "1", said
    assert m.registers(0x68, 0x6B, 2) == bytes([9, 8]) and m.unheard & 0x7F == 0x11


def test_going_back_gives_the_same_again():
    b = compiled("void setup(){Serial.begin(115200);} void loop(){Serial.println(micros()); delay(3);}")
    m = mcu.Mcu(b.program, b.floor())
    m.run(.02)
    m.keep()
    m.run(.05)
    first, at = bytes(x for _, x in m.heard()), m.cycle
    m.back()
    m.run(.05)
    assert bytes(x for _, x in m.heard()) == first and m.cycle == at


# ---- with its circuit

def test_a_program_and_its_circuit_share_one_clock():
    d = coded("""
        #include "pins.h"
        volatile int hits = 0; void hit() { hits++; }
        void setup() { Serial.begin(115200); pinMode(9, OUTPUT); pinMode(2, INPUT_PULLUP); attachInterrupt(0, hit, FALLING);
          digitalWrite(9, HIGH); unsigned long t = micros(); while (analogRead(A0) < 647) {} Serial.print("tau: "); Serial.println(micros() - t); analogWrite(9, 64); }
        void loop() { delay(20); Serial.print("a0: "); Serial.print(analogRead(A0)); Serial.print(" sw: "); Serial.print(digitalRead(2)); Serial.print(" hits: "); Serial.println(hits); }""",
              sym("R", "R1", ohms=10000), sym("C", "C1", farads=1e-6), sym("SWITCH", "SW1", closed=False), wire("A1.D9", "R1.1"), wire("R1.2", "C1.1"), wire("C1.2", "A1.GND"), wire("R1.2", "A1.A0"), wire("SW1.1", "A1.D2"), wire("SW1.2", "A1.GND"))
    r = spice.over_time(Circuit(d.data), .3, ["A1.D9", "A1.A0", "A1.D2"], "off", {"SW1": [[0, "open"], [.1, "closed"], [.15, "open"], [.2, "closed"]]})
    said = printed(r)
    near(float(said[0].split()[1]), 1e4 * math.log(1 / (1 - 647 / 1024)), .03)
    near(r["traces"][0]["hz"], 490.2, .01)
    near(r["traces"][0]["duty"], .25, .03)
    last = said[-1].split()
    # A quarter of 5 V, with the ripple that 490 Hz leaves on 10 ms: 20 counts either way.
    assert abs(int(last[1]) - 256) < 22 and last[3] == "0" and last[5] == "2", last
    assert not r["over"] and not r["notes"], (r["over"], r["notes"])


def test_two_boards_talk_and_a_dip_restarts_them():
    d = coded('void setup(){Serial.begin(9600);pinMode(3,OUTPUT);}\nint n=0; void loop(){Serial.print("n=");Serial.println(n++);tone(3,2000);delay(20);}',
              sym("ARDUINO_UNO", "A2"), sym("SUPPLY", "PS1", volts=5.0), wire("A1.D1", "A2.D0"), wire("A1.D3", "A2.D2"), wire("PS1.+", "A1.5V"), wire("PS1.+", "A2.5V"), wire("PS1.-", "A1.GND"), wire("PS1.-", "A2.GND"))
    d.data["circuit"]["symbols"]["A1"]["props"]["usb"] = False
    COMMANDS["set_code"](d, "A2", {"main.ino": 'void setup(){Serial.begin(9600);Serial.println("up");}\nvoid loop(){ if(Serial.available()){ String s=Serial.readStringUntil(\'\\n\'); unsigned long p=pulseIn(2,HIGH,5000); Serial.print(s); Serial.print(" "); Serial.println(p);} }'})
    r = spice.over_time(Circuit(d.data), .26, ["A1.D1"], "off", {"PS1": [[0, 5], [.12, 2.2], [.1205, 5]]})
    heard = [x.split() for x in printed(r, "A2")]
    assert [x[0] for x in heard] == ["up", "n=0", "n=1", "n=2", "n=3", "n=4", "n=5", "up", "n=0", "n=1", "n=2", "n=3"][:len(heard)] and len(heard) >= 11, heard
    assert all(abs(int(x[1]) - 250) <= 8 for x in heard if len(x) > 1), heard
    assert sum("restarted at 120 ms" in n and "2.2" in n for n in r["notes"]) == 2, r["notes"]


def test_a_crash_and_the_reset_button():
    d = coded({"main.ino": '#include "pins.h"\nint deep(int n){ volatile char a[60]; a[0]=n; return deep(n+1)+a[0]; }\nvoid setup(){Serial.begin(57600); Serial.println("hi"); pinMode(LED_D1_PIN,OUTPUT); digitalWrite(LED_D1_PIN,HIGH); delay(30); Serial.println(deep(1)); }\nvoid loop(){}'},
              sym("CRYSTAL", "Y1"), sym("SUPPLY", "BT1", volts=5.0), sym("SWITCH", "SW1", closed=False), sym("LED", "D1"), sym("R", "R1", ohms=220), wire("BT1.+", "U1.VCC"), wire("BT1.+", "U1.AVCC"), wire("BT1.-", "U1.GND"),
              wire("U1.XTAL1", "Y1.1"), wire("U1.XTAL2", "Y1.2"), wire("SW1.1", "U1.RESET"), wire("SW1.2", "U1.GND"), wire("U1.PB1", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "U1.GND"), ref="U1", type_="ATMEGA328P")
    r = spice.over_time(Circuit(d.data), .2, ["D1"], "off", {"SW1": [[0, "open"], [.1, "closed"], [.105, "open"]]})
    assert printed(r, "U1") == ["hi", "hi"], printed(r, "U1")
    assert sum("ran out of memory" in n for n in r["notes"]) == 1 or sum("ran out of memory" in n for n in r["notes"]) == 2
    assert any("reset pin went low" in n for n in r["notes"]), r["notes"]


def test_a_program_sets_its_own_pins():
    d = coded("void setup(){} void loop(){}", sym("LED", "D1"), sym("R", "R1"), wire("A1.D9", "R1.1"), wire("R1.2", "D1.A"), wire("D1.K", "A1.GND"))
    refused("set by the program of A1", spice.over_time, Circuit(d.data), .01, None, "off", {"A1.D9": [[0, "high"]]})
    COMMANDS["set_code"](d, "A1", {"main.ino": "void setup(){ oops } void loop(){}"})
    refused("doesn't compile", spice.over_time, Circuit(d.data), .01)


# ---- in the design

def test_programs_stay_with_their_board():
    d = coded("void setup(){}\nvoid loop(){}\n")
    before = d.data
    COMMANDS["edit_code"](d, "A1", "main.ino", "void loop(){}", "void loop(){ delay(1); }")
    assert "delay(1)" in before["code"]["A1"]["files"]["main.ino"]
    refused("isn't in main.ino", COMMANDS["edit_code"], d, "A1", "main.ino", "nothing", "x")
    refused("2 times", COMMANDS["edit_code"], d, "A1", "main.ino", "void", "x")
    refused("Colosseum writes pins.h itself", COMMANDS["set_code"], d, "A1", {"pins.h": ""})
    refused("can't be the name", COMMANDS["set_code"], d, "A1", {"../main.ino": ""})
    refused("doesn't run a program", COMMANDS["set_code"], build(sym("R", "R1")), "R1", {"main.ino": ""})
    COMMANDS["rename_symbol"](d, "A1", "A7")
    assert list(d.data["code"]) == ["A7"]
    COMMANDS["delete_symbol"](d, "A7")
    assert "code" not in d.data


def test_the_check_finds_what_the_compiler_does():
    d = coded({"main.ino": '#include "pins.h"\nvoid setup() { pinMode(R_R1_PIN, OUTPUT); helper(); }\nvoid loop() {}\n', "more.cpp": "#include <Arduino.h>\nint x = y;\n"}, sym("R", "R1"), wire("A1.D9", "R1.1"), wire("R1.2", "A1.GND"))
    said = [f.message for f in check(d, ("code",)).errors]
    assert any("main.ino line 2: 'helper' was not declared" in s for s in said) or any("more.cpp line 2" in s for s in said), said
    COMMANDS["set_code"](d, "A1", {"more.cpp": "void helper() {}\n"})
    COMMANDS["edit_code"](d, "A1", "main.ino", "void setup", "void helper();\nvoid setup")
    assert not check(d, ("code",)).findings
    t = time.time()
    check(d, ("code",))
    assert time.time() - t < 1, "the same program was compiled again"
    COMMANDS["edit_code"](d, "A1", "main.ino", "void loop() {}", "char big[1700]; void loop() { big[millis() % 1700] = 1; Serial.write(big, 9); }")
    assert [f.severity for f in check(d, ("code",)).findings] == ["warning"]


def test_other_computers():
    d = coded({"main.py": "import time\nwhile True:\n    time.sleep(1)\n"}, type_="RASPBERRY_PI_5") if "RASPBERRY_PI_5" in __import__("atlas.elec.library", fromlist=["DEVICES"]).DEVICES else None
    if d:
        assert not check(d, ("code",)).findings
        COMMANDS["set_code"](d, "A1", {"main.py": "while True print(1)\n"})
        assert "main.py line 1" in check(d, ("code",)).errors[0].message
        assert list(programs.runnable(Circuit(d.data))) == ["A1"]


def test_a_bare_chip_gets_its_pins_file():
    d = coded("void setup(){} void loop(){}", sym("LED", "D1"), wire("U1.PC2", "D1.A"), wire("D1.K", "U1.GND"), ref="U1", type_="ATMEGA328P")
    assert "LED_D1_PIN = A2;" in pins_file(Circuit(d.data), "U1")


def test_numbers_printed_can_be_read_from_a_run():
    import tempfile
    from pathlib import Path

    from atlas import runs
    d = coded('void setup(){Serial.begin(115200);} int n=0; void loop(){Serial.print("speed: ");Serial.print(n*1.5);Serial.print(" left=");Serial.println(-n);n++;delay(10);}')
    r = spice.over_time(Circuit(d.data), .1)
    with tempfile.TemporaryDirectory() as t:
        n = spice.save(Path(t), d.data, r)
        line = runs.reader(Path(t), n).line("told(A1, speed)")
        near(line.at(.055), 7.5)
        near(runs.reader(Path(t), n).line("told(A1, left)").at(.095), -9)


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t0:.1f}s")
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, str(e)[:600])
    sys.exit(bool(bad))
