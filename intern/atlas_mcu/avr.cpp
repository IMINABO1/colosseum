/* SPDX-License-Identifier: GPL-2.0-or-later */

/* An ATmega328P that runs a compiled program cycle by cycle: the whole instruction set, the three timers with their PWM pins,
 * pin and pin-change interrupts, the ADC, the serial port, I2C and SPI as the master, EEPROM, sleep and the watchdog.
 *
 * The program runs ahead of the circuit it is wired to. It stops when a pin changes, and before it needs to know a level
 * or a voltage that the circuit hasn't worked out yet, so that the two never disagree about what came first. */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

#ifdef _WIN32
#  define API extern "C" __declspec(dllexport)
#else
#  define API extern "C" __attribute__((visibility("default")))
#endif

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

static const u64 NEVER = ~u64(0);

enum Why { REACHED = 0, PIN = 1, LOOK = 2, VOLTS = 3, BUS = 4, LOST = 5 };
enum { C = 1, Z = 2, N = 4, V = 8, S = 16, H = 32, T = 64, I = 128 };
enum { PINB = 0x23, PINC = 0x26, PIND = 0x29, TIFR0 = 0x35, PCIFR = 0x3B, EIFR = 0x3C, EIMSK = 0x3D, EECR = 0x3F, EEDR = 0x40, EEARL = 0x41, EEARH = 0x42, SPCR = 0x4C, SPSR = 0x4D,
       SPDR = 0x4E, SMCR = 0x53, MCUSR = 0x54, SPL = 0x5D, SPH = 0x5E, SREG = 0x5F, WDTCSR = 0x60, PCICR = 0x68, EICRA = 0x69, PCMSK0 = 0x6B, TIMSK0 = 0x6E, ADCL = 0x78, ADCH = 0x79, ADCSRA = 0x7A,
       ADCSRB = 0x7B, ADMUX = 0x7C, ICR1L = 0x86, TWBR = 0xB8, TWSR = 0xB9, TWDR = 0xBB, TWCR = 0xBC, UCSRA = 0xC0, UCSRB = 0xC1, UBRRL = 0xC4, UBRRH = 0xC5, UDR = 0xC6 };

struct Timer {
  int a, b, count, ocra, ocrb, flags, mask;      // data addresses
  int pin_a, pin_b, wide;
  u32 now = 0, top = 0xFF, oa = 0, ob = 0;      // oa, ob: the limits in force, which PWM only takes over at the end of a cycle
  int divide = 0, down = 0, pwm = 0;             // pwm: 0 none, 1 fast, 2 up and down
  bool at_bottom = false, by_a = false, late_a = false;
  int level_a = 0, level_b = 0;
  u64 ticks = 0, next = NEVER;
};

struct Edge {
  u64 at;
  int bit, level;
};

struct Slave {
  int address;
  u8 reg[256];
  int pointer = 0, plain = 0;
  u32 written = 0;
};

struct Chip {
  u16 flash[16384];
  u8 mem[0x900], eeprom[1024];
  u32 pc = 0, size = 0;
  u64 cycle = 0, soon = NEVER;
  int why = REACHED, lost = 0;
  u32 lost_at = 0;
  Timer t[3];
  // pins: bits 0-7 are port B, 8-15 C, 16-23 D
  u32 levels = 0, live = 0, driven = 0, high = 0, pulled = 0;
  u64 seen = 0, trust = 320;      // when the levels were last read from the circuit, and for how many cycles they hold
  bool fresh = false;
  std::deque<Edge> edges;
  // serial
  std::vector<u8> said;
  std::vector<u64> said_at;
  std::deque<u8> heard;
  u64 tx_free = NEVER, tx_begun = 0, rx_next = NEVER;
  int tx_shift = -1, tx_wait = -1, rx_byte = 0, tx_level = 1;
  u64 rx_take = NEVER;            // when to read the next bit of a byte that is coming in on the pin
  int rx_bit = 0, rx_in = 0;
  // ADC
  u64 adc_look = NEVER, adc_done = NEVER;
  bool adc_first = true, adc_known = false;
  int adc_value = 0, asked = 0;
  // I2C and SPI
  std::vector<Slave> slaves;
  int slave = -1, twi_state = 0, twi_read = 0, twi_wrote = 0, unheard = 0;
  u64 twi_done = NEVER, spi_done = NEVER;
  bool bus_known = false;
  // the rest
  u64 dog = NEVER, ee_done = NEVER;
  int ee_arm = 0;
  bool asleep = false, hold = false, jumped = false;
  bool ears = false, check = true;      // ears: an interrupt waits for a pin. check: something may have asked for an interrupt
  u8 temp16 = 0;
  u32 floor = 0x100, lowest = 0x8FF;

  Chip() { std::memset(eeprom, 0xFF, sizeof(eeprom)); std::memset(flash, 0xFF, sizeof(flash)); reset(1); }

  void reset(int cause)
  {
    std::memset(mem, 0, sizeof(mem));
    mem[MCUSR] = u8(cause);
    mem[SPL] = 0xFF, mem[SPH] = 0x08;
    mem[UCSRA] = 0x20, mem[TWSR] = 0xF8;
    pc = 0;
    t[0] = Timer{0x44, 0x45, 0x46, 0x47, 0x48, 0x35, 0x6E, 22, 21, 0};
    t[1] = Timer{0x80, 0x81, 0x84, 0x88, 0x8A, 0x36, 0x6F, 1, 2, 1};
    t[2] = Timer{0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0x37, 0x70, 3, 19, 0};
    tx_free = rx_next = rx_take = adc_look = adc_done = twi_done = spi_done = dog = ee_done = NEVER;
    tx_shift = tx_wait = -1, tx_level = 1, slave = -1, twi_state = 0;
    adc_first = true, adc_known = bus_known = asleep = hold = false;
    pins();
    plan();
  }

  // ---- pins

  void pins()
  {
    u32 ddr = mem[0x24] | mem[0x27] << 8 | u32(mem[0x2A]) << 16, port = mem[0x25] | mem[0x28] << 8 | u32(mem[0x2B]) << 16;
    for (Timer &q : t) {
      int ca = mem[q.a] >> 6, cb = mem[q.a] >> 4 & 3;
      if (ca)
        port = q.level_a ? port | 1u << q.pin_a : port & ~(1u << q.pin_a);
      if (cb)
        port = q.level_b ? port | 1u << q.pin_b : port & ~(1u << q.pin_b);
    }
    if (mem[UCSRB] & 8) {
      ddr |= 1u << 17;
      port = tx_level ? port | 1u << 17 : port & ~(1u << 17);
    }
    u32 h = ddr & port, p = ~ddr & port;
    if (ddr != driven || h != high || p != pulled) {
      u32 was = view(), touched = (ddr ^ driven) | (h ^ high) | (p ^ pulled);
      driven = ddr, high = h, pulled = p;
      if (touched & live)
        why = PIN;
      noticed(was, view());
    }
    ears = listening();
  }

  u32 view() const { return (levels & ~driven) | high; }

  void noticed(u32 was, u32 now)
  {
    check = true;
    u32 diff = was ^ now;
    if (!diff)
      return;
    for (int i = 0; i < 2; i++) {
      int bit = 18 + i, how = mem[EICRA] >> 2 * i & 3;
      if (diff >> bit & 1 && (how == 1 || (how == 2 && !(now >> bit & 1)) || (how == 3 && now >> bit & 1)))
        mem[EIFR] |= 1 << i;
    }
    for (int i = 0; i < 3; i++)
      if (mem[PCICR] >> i & 1 && (diff >> 8 * i & mem[PCMSK0 + i] & 0xFF))
        mem[PCIFR] |= 1 << i;
    if (diff >> 16 & 1 && !(now >> 16 & 1) && mem[UCSRB] & 0x10 && rx_take == NEVER) {
      rx_bit = rx_in = 0, rx_take = cycle + bit_time() / 2;
      plan();
    }
    if (diff & 1 && (mem[0x81] >> 6 & 1) == (now & 1)) {
      sync(t[1]);
      mem[ICR1L] = t[1].now & 0xFF, mem[ICR1L + 1] = t[1].now >> 8;
      mem[0x36] |= 0x20;
    }
  }

  void see(u32 now)
  {
    u32 was = view();
    levels = now;
    noticed(was, view());
  }

  bool listening() const
  {
    u32 on = 0;
    if (mem[EIMSK] & 1)
      on |= 1u << 18;
    if (mem[EIMSK] & 2)
      on |= 1u << 19;
    for (int i = 0; i < 3; i++)
      if (mem[PCICR] >> i & 1)
        on |= u32(mem[PCMSK0 + i]) << 8 * i;
    if (mem[0x6F] & 0x20)
      on |= 1;
    return (on & live & ~driven) != 0;
  }

  // ---- timers

  void setup(Timer &q)
  {
    static const int usual[8] = {0, 1, 8, 64, 256, 1024, 0, 0}, second[8] = {0, 1, 8, 32, 64, 128, 256, 1024};
    int cs = mem[q.b] & 7;
    sync(q);
    q.divide = &q == &t[2] ? second[cs] : usual[cs];
    q.ticks = q.divide ? cycle / q.divide : 0;
    u32 a = q.wide ? mem[q.ocra] | mem[q.ocra + 1] << 8 : mem[q.ocra], b = q.wide ? mem[q.ocrb] | mem[q.ocrb + 1] << 8 : mem[q.ocrb], icr = mem[ICR1L] | mem[ICR1L + 1] << 8;
    int mode = q.wide ? (mem[q.a] & 3) | (mem[q.b] >> 1 & 12) : (mem[q.a] & 3) | (mem[q.b] >> 1 & 4);
    int was = q.pwm;
    q.at_bottom = q.by_a = false;
    if (!q.wide) {
      q.pwm = mode == 3 || mode == 7 ? 1 : mode == 1 || mode == 5 ? 2 : 0;
      q.by_a = mode == 2 || mode == 5 || mode == 7;
      q.top = 0xFF;
    }
    else {
      static const int kind[16] = {0, 2, 2, 2, 0, 1, 1, 1, 2, 2, 2, 2, 0, 0, 1, 1};
      static const u32 tops[16] = {0xFFFF, 0xFF, 0x1FF, 0x3FF, 0, 0xFF, 0x1FF, 0x3FF, 1, 0, 1, 0, 1, 0xFFFF, 1, 0};
      q.pwm = kind[mode];
      q.at_bottom = mode == 8 || mode == 9;
      q.by_a = tops[mode] == 0;
      q.top = tops[mode] == 1 ? icr : tops[mode];
    }
    if (!q.pwm || q.pwm != was || !q.divide)
      q.oa = a, q.ob = b;
    if (q.by_a)
      q.top = q.oa;
    if (q.pwm != 2)
      q.down = 0;
    next(q);
  }

  void take(Timer &q)
  {
    q.oa = q.wide ? mem[q.ocra] | mem[q.ocra + 1] << 8 : mem[q.ocra];
    q.ob = q.wide ? mem[q.ocrb] | mem[q.ocrb + 1] << 8 : mem[q.ocrb];
    if (q.by_a)
      q.top = q.oa;
  }

  void output(Timer &q, int which, int set)      // set: 1 high, 0 low, 2 toggle
  {
    int &level = which ? q.level_b : q.level_a;
    int was = level;
    level = set == 2 ? !level : set;
    if (level != was)
      pins();
  }

  void match(Timer &q, int which)
  {
    mem[q.flags] |= which ? 4 : 2;
    int com = which ? mem[q.a] >> 4 & 3 : mem[q.a] >> 6;
    if (!com)
      return;
    if (!q.pwm)
      output(q, which, com == 1 ? 2 : com == 3);
    else if (com == 1) {
      if (!which && q.by_a)
        output(q, 0, 2);
    }
    else if (q.pwm == 1)
      output(q, which, com == 3);
    else
      output(q, which, q.down && q.now ? com == 2 : com == 3);
  }

  /* One tick of the counter: what happens as it leaves the value it has. */
  void tick(Timer &q)
  {
    check = true;
    if (q.pwm == 2) {
      if (q.now >= q.top && !q.down) {
        q.down = 1;
        if (!q.at_bottom)
          take(q);
      }
      if (q.now == 0 && q.down)
        q.down = 0;
      if (q.top == 0)
        return;
      q.now += q.down ? -1 : 1;
      if (q.now > 0xFFFF)
        q.now = 0;
      if (q.now == 0) {
        mem[q.flags] |= 1;
        if (q.at_bottom)
          take(q);
      }
      if (q.now == q.oa && q.oa < q.top)
        match(q, 0);
      if (q.now == q.ob && q.ob < q.top)
        match(q, 1);
      if (q.now == q.top) {      // a limit at the top holds the pin, because it never matches on the way
        for (int w = 0; w < 2; w++) {
          int com = w ? mem[q.a] >> 4 & 3 : mem[q.a] >> 6;
          if (com > 1 && (w ? q.ob : q.oa) >= q.top)
            output(q, w, com == 2);
        }
        if (q.wide && !q.by_a)
          mem[q.flags] |= 0x20;
      }
      return;
    }
    u32 most = q.wide ? 0xFFFF : 0xFF, end = q.pwm || q.by_a || (q.wide && q.top != 0xFFFF) ? q.top : most;
    bool a = q.now == q.oa, b = q.now == q.ob, over = q.now == end;
    if (a)
      match(q, 0);
    if (b)
      match(q, 1);
    if (over || q.now >= most) {
      if (q.pwm || q.now == most)
        mem[q.flags] |= 1;
      if (q.wide && !q.by_a && q.top != 0xFFFF && over)
        mem[q.flags] |= 0x20;
      q.now = 0;
      if (q.pwm) {
        take(q);
        for (int w = 0; w < 2; w++) {
          int com = w ? mem[q.a] >> 4 & 3 : mem[q.a] >> 6;
          if (com > 1)
            output(q, w, com == 2);
        }
      }
    }
    else
      q.now++;
  }

  /* How many ticks can pass before the next one that does something. */
  u32 idle(const Timer &q) const
  {
    u32 best;
    if (q.pwm == 2) {
      if (q.down) {
        best = q.now;
        for (u32 x : {q.oa, q.ob})
          if (x < q.now)
            best = best < q.now - x ? best : q.now - x;
        return best > 0 ? best - 1 : 0;
      }
      best = q.top > q.now ? q.top - q.now : 0;
      for (u32 x : {q.oa, q.ob})
        if (x > q.now && x - q.now < best)
          best = x - q.now;
      return best > 0 ? best - 1 : 0;
    }
    u32 most = q.wide ? 0xFFFF : 0xFF;
    best = most - q.now;
    for (u32 x : {q.oa, q.ob, q.top})
      if (x >= q.now && x - q.now < best)
        best = x - q.now;
    return best;
  }

  void sync(Timer &q)
  {
    if (!q.divide)
      return;
    u64 due = cycle / q.divide;
    while (q.ticks < due) {
      u64 left = due - q.ticks, quiet = idle(q);
      if (quiet) {
        u64 n = quiet < left ? quiet : left;
        q.now += u32(q.down ? -int64_t(n) : int64_t(n));
        q.ticks += n;
        continue;
      }
      tick(q);
      q.ticks++;
    }
  }

  void next(Timer &q)
  {
    q.next = q.divide ? (q.ticks + idle(q) + 1) * q.divide : NEVER;
    plan();
  }

  // ---- what happens by itself

  void plan()
  {
    soon = NEVER;
    for (u64 x : {t[0].next, t[1].next, t[2].next, tx_free, rx_next, rx_take, adc_look, adc_done, twi_done, spi_done, dog, ee_done, edges.empty() ? NEVER : edges.front().at})
      if (x < soon)
        soon = x;
  }

  u32 bit_time() const { return (mem[UCSRA] & 2 ? 8 : 16) * ((mem[UBRRL] | (mem[UBRRH] & 15) << 8) + 1); }

  void begin_byte()
  {
    tx_shift = tx_wait, tx_wait = -1;
    said.push_back(u8(tx_shift)), said_at.push_back(cycle);
    tx_begun = cycle;
    mem[UCSRA] |= 0x20;
    bool shown = live >> 17 & 1;
    tx_free = cycle + (shown ? 1 : 10) * u64(bit_time());
    if (shown)
      tx_level = 0, pins();
  }

  void serial()
  {
    if (live >> 17 & 1 && tx_shift >= 0) {
      u64 n = (cycle - tx_begun) / bit_time();
      if (n < 10) {
        tx_level = n < 9 ? tx_shift >> (n - 1) & 1 : 1;
        tx_free = tx_begun + (n + 1) * bit_time();
        pins();
        return;
      }
    }
    tx_shift = -1, tx_free = NEVER;
    if (tx_wait >= 0)
      begin_byte();
    else
      mem[UCSRA] |= 0x40;
  }

  void arrive(int byte)
  {
    if (mem[UCSRA] & 0x80)
      mem[UCSRA] |= 8;
    else
      rx_byte = byte;
    mem[UCSRA] |= 0x80;
  }

  /* Bit 0 is the start bit, seen again at its middle, and bit 9 the stop bit. */
  void take_bit()
  {
    bool up = view() >> 16 & 1;
    rx_take = rx_bit == 9 || (rx_bit == 0 && up) ? NEVER : rx_take + bit_time();
    if (rx_bit > 0 && rx_bit < 9)
      rx_in |= int(up) << (rx_bit - 1);
    if (rx_bit == 9 && up)
      arrive(rx_in);
    rx_bit++;
  }

  void events()
  {
    check = true;
    while (!edges.empty() && edges.front().at <= cycle) {
      Edge e = edges.front();
      edges.pop_front();
      see(e.level ? levels | 1u << e.bit : levels & ~(1u << e.bit));
    }
    for (Timer &q : t)
      if (q.next <= cycle) {
        sync(q);
        next(q);
      }
    if (tx_free <= cycle)
      serial();
    if (rx_next <= cycle) {
      if (heard.empty())
        rx_next = NEVER;
      else {
        arrive(heard.front());
        heard.pop_front();
        rx_next = heard.empty() ? NEVER : cycle + 10 * u64(bit_time());
      }
    }
    if (rx_take <= cycle)
      take_bit();
    if (adc_look <= cycle && !adc_known) {
      asked = mem[ADMUX];
      why = VOLTS, hold = true;
      return;
    }
    if (adc_look <= cycle)
      adc_look = NEVER;
    if (adc_done <= cycle) {
      adc_done = NEVER, adc_known = false;
      int x = mem[ADMUX] & 0x20 ? adc_value << 6 : adc_value;
      mem[ADCL] = u8(x), mem[ADCH] = u8(x >> 8);
      mem[ADCSRA] |= 0x10;
      if (mem[ADCSRA] & 0x20 && !(mem[ADCSRB] & 7))
        convert();
      else
        mem[ADCSRA] &= ~0x40;
    }
    if (twi_done <= cycle)
      twi();
    if (why == BUS)
      return;
    if (spi_done <= cycle) {
      spi_done = NEVER;
      mem[SPDR] = 0xFF, mem[SPSR] |= 0x80;
    }
    if (ee_done <= cycle)
      ee_done = NEVER, mem[EECR] &= ~2;
    if (dog <= cycle) {
      if (mem[WDTCSR] & 0x40) {
        mem[WDTCSR] |= 0x80;
        if (mem[WDTCSR] & 8)
          mem[WDTCSR] &= ~0x40;
        feed();
      }
      else {
        reset(8);
        return;
      }
    }
    plan();
  }

  void feed()
  {
    int p = (mem[WDTCSR] & 7) | (mem[WDTCSR] >> 2 & 8);
    dog = mem[WDTCSR] & 0x48 ? cycle + (u64(2048) << p) * 125 : NEVER;      // counted at 128 kHz
    plan();
  }

  void convert()
  {
    int p = mem[ADCSRA] & 7, d = p ? 1 << p : 2;
    adc_look = cycle + (adc_first ? 27 : 3) * d / 2;
    adc_done = cycle + (adc_first ? 25 : 13) * d;
    adc_first = adc_known = false;
    mem[ADCSRA] |= 0x40;
    plan();
  }

  void begin_twi()
  {
    static const int by[4] = {1, 4, 16, 64};
    u64 bit = 16 + 2 * mem[TWBR] * by[mem[TWSR] & 3];
    u8 c = mem[TWCR];
    bus_known = false;
    if (c & 0x10) {      // stop
      mem[TWCR] &= ~0x10;
      twi_state = 0, slave = -1;
      if (!(c & 0x20)) {
        twi_done = NEVER;
        plan();
        return;
      }
    }
    twi_done = cycle + (c & 0x20 ? 2 : 9) * bit;
    plan();
  }

  void twi()
  {
    u8 c = mem[TWCR], status = 0xF8;
    if (c & 0x20) {
      status = twi_state ? 0x10 : 0x08;
      twi_state = 1;
    }
    else if (twi_state == 1) {
      int to = mem[TWDR] >> 1;
      twi_read = mem[TWDR] & 1;
      slave = -1;
      for (size_t i = 0; i < slaves.size(); i++)
        if (slaves[i].address == to)
          slave = int(i);
      if (slave >= 0 && !bus_known) {
        asked = to, why = BUS, hold = true;
        return;
      }
      if (slave < 0)
        unheard = to;
      twi_state = 2, twi_wrote = 0;
      status = twi_read ? (slave >= 0 ? 0x40 : 0x48) : (slave >= 0 ? 0x18 : 0x20);
    }
    else if (twi_state == 2 && twi_read) {
      Slave *s = slave >= 0 ? &slaves[slave] : nullptr;
      mem[TWDR] = s ? s->reg[s->pointer & 0xFF] : 0xFF;
      if (s)
        s->pointer++;
      status = c & 0x40 ? 0x50 : 0x58;
    }
    else if (twi_state == 2) {
      Slave *s = slave >= 0 ? &slaves[slave] : nullptr;
      if (s && !s->plain) {
        if (twi_wrote++)
          s->reg[s->pointer++ & 0xFF] = mem[TWDR], s->written++;
        else
          s->pointer = mem[TWDR];
      }
      status = s ? 0x28 : 0x30;
    }
    twi_done = NEVER;
    mem[TWSR] = (mem[TWSR] & 3) | status;
    mem[TWCR] |= 0x80;
  }

  // ---- memory

  bool must_look(int at)
  {
    int shift = at == PINB ? 0 : at == PINC ? 8 : at == PIND ? 16 : -1;
    if (shift < 0 || !(live & ~driven & 0xFFu << shift))
      return false;
    if (fresh && cycle - seen <= trust)
      return false;
    why = LOOK, hold = true;
    return true;
  }

  u8 read(int at)
  {
    if (at >= 0x100)
      return at < 0x900 ? mem[at] : 0;
    switch (at) {
      case PINB: return u8(view());
      case PINC: return u8(view() >> 8 & 0x7F);
      case PIND: return u8(view() >> 16);
      case 0x46: sync(t[0]); return u8(t[0].now);
      case 0xB2: sync(t[2]); return u8(t[2].now);
      case 0x84: sync(t[1]); temp16 = u8(t[1].now >> 8); return u8(t[1].now);
      case 0x86: temp16 = mem[0x87]; return mem[0x86];
      case 0x85: case 0x87: return temp16;
      case 0x35: case 0x36: case 0x37: sync(t[at - 0x35]); return mem[at];
      case UDR: {
        mem[UCSRA] &= ~0x88;
        return u8(rx_byte);
      }
      case SPDR: mem[SPSR] &= ~0x80; return mem[SPDR];
    }
    return mem[at];
  }

  void write(int at, u8 x)
  {
    if (at >= 0x100) {
      if (at < 0x900)
        mem[at] = x;
      return;
    }
    put(at, x);
    check = true;
    if (at == EIMSK || (at >= PCICR && at <= 0x6F))
      ears = listening();
  }

  void put(int at, u8 x)
  {
    if (at < 0x20 || at == SREG) {
      mem[at] = x;
      return;
    }
    switch (at) {
      case PINB: case PINC: case PIND: mem[at + 2] ^= x; pins(); return;
      case 0x24: case 0x25: case 0x27: case 0x28: case 0x2A: case 0x2B: mem[at] = x; pins(); return;
      case 0x35: case 0x36: case 0x37: sync(t[at - 0x35]); mem[at] &= ~x; return;
      case PCIFR: case EIFR: mem[at] &= ~x; return;
      case 0x44: case 0x45: case 0x47: case 0x48: write_timer(t[0], at, x); return;
      case 0x46: sync(t[0]); t[0].now = x; next(t[0]); return;
      case 0xB0: case 0xB1: case 0xB3: case 0xB4: write_timer(t[2], at, x); return;
      case 0xB2: sync(t[2]); t[2].now = x; next(t[2]); return;
      case 0x80: case 0x81: write_timer(t[1], at, x); return;
      case 0x82: return;
      case 0x85: case 0x87: case 0x89: case 0x8B: temp16 = x; return;
      case 0x84: sync(t[1]); t[1].now = temp16 << 8 | x; next(t[1]); return;
      case 0x86: case 0x88: case 0x8A: sync(t[1]); mem[at + 1] = temp16; write_timer(t[1], at, x); return;
      case EECR:
        mem[EECR] = (mem[EECR] & 2) | (x & 0x38);
        if (x & 1)
          mem[EEDR] = eeprom[(mem[EEARL] | mem[EEARH] << 8) & 1023];
        if (x & 2 && ee_arm > 0 && !(mem[EECR] & 2)) {
          eeprom[(mem[EEARL] | mem[EEARH] << 8) & 1023] = mem[EEDR];
          mem[EECR] |= 2, ee_done = cycle + 54400;      // 3.4 ms
          plan();
        }
        ee_arm = x & 4 ? 6 : 0;
        return;
      case SPDR:
        mem[SPDR] = x;
        if (mem[SPCR] & 0x40) {
          static const int by[4] = {4, 16, 64, 128};
          spi_done = cycle + 8 * by[mem[SPCR] & 3] / (mem[SPSR] & 1 ? 2 : 1);
          mem[SPSR] &= ~0x80;
          plan();
        }
        return;
      case SPSR: mem[at] = (mem[at] & 0x80) | (x & 1); return;
      case WDTCSR: mem[at] = (mem[at] & 0x80 & ~x) | (x & 0x7F); feed(); return;
      case ADCSRA: {
        u8 was = mem[at];
        mem[at] = (x & ~0x10) | (was & 0x10 & ~x) | (was & 0x40);
        if (!(x & 0x80))
          mem[at] &= ~0x40, adc_look = adc_done = NEVER, adc_first = true, plan();
        else if (x & 0x40 && !(was & 0x40))
          convert();
        return;
      }
      case TWCR:
        mem[at] = (x & 0x7F) | (x & 0x80 ? 0 : mem[at] & 0x80);
        if (!(x & 4))
          twi_state = 0, twi_done = NEVER, plan();
        else if (x & 0x80)
          begin_twi();
        return;
      case TWSR: mem[at] = (mem[at] & 0xF8) | (x & 3); return;
      case UCSRA: mem[at] = (mem[at] & 0xBC & ~(x & 0x40)) | (mem[at] & 0x40 & ~x) | (x & 3); return;
      case UCSRB:
        mem[at] = x;
        pins();
        if (x & 0x10 && !heard.empty() && rx_next == NEVER)
          rx_next = cycle + 10 * u64(bit_time()), plan();
        return;
      case UDR:
        if (mem[UCSRB] & 8 && mem[UCSRA] & 0x20) {
          tx_wait = x;
          mem[UCSRA] &= ~0x60;
          if (tx_shift < 0)
            begin_byte();
          plan();
        }
        return;
    }
    mem[at] = x;
  }

  void write_timer(Timer &q, int at, u8 x)
  {
    sync(q);
    mem[at] = x;
    setup(q);
    pins();
  }

  // ---- interrupts

  bool interrupt()
  {
    static const struct {
      u8 vector;
      int flags, bit, mask, on, keep;
    } list[] = {{1, EIFR, 0, EIMSK, 0, 0}, {2, EIFR, 1, EIMSK, 1, 0}, {3, PCIFR, 0, PCICR, 0, 0}, {4, PCIFR, 1, PCICR, 1, 0}, {5, PCIFR, 2, PCICR, 2, 0}, {6, WDTCSR, 7, WDTCSR, 6, 0},
                {7, 0x37, 1, 0x70, 1, 0}, {8, 0x37, 2, 0x70, 2, 0}, {9, 0x37, 0, 0x70, 0, 0}, {10, 0x36, 5, 0x6F, 5, 0}, {11, 0x36, 1, 0x6F, 1, 0}, {12, 0x36, 2, 0x6F, 2, 0}, {13, 0x36, 0, 0x6F, 0, 0},
                {14, 0x35, 1, 0x6E, 1, 0}, {15, 0x35, 2, 0x6E, 2, 0}, {16, 0x35, 0, 0x6E, 0, 0}, {17, SPSR, 7, SPCR, 7, 0}, {18, UCSRA, 7, UCSRB, 7, 1}, {19, UCSRA, 5, UCSRB, 5, 1}, {20, UCSRA, 6, UCSRB, 6, 0},
                {21, ADCSRA, 4, ADCSRA, 3, 0}, {24, TWCR, 7, TWCR, 0, 1}};
    // A pin held low goes on asking for as long as it is low.
    for (int i = 0; i < 2; i++)
      if (!(mem[EICRA] >> 2 * i & 3) && mem[EIMSK] >> i & 1 && !(view() >> (18 + i) & 1))
        mem[EIFR] |= 1 << i;
    for (auto &q : list)
      if (mem[q.flags] >> q.bit & 1 && mem[q.mask] >> q.on & 1) {
        if (!q.keep)
          mem[q.flags] &= ~(1 << q.bit);
        push16(pc);
        mem[SREG] &= ~I;
        pc = q.vector * 2;
        cycle += asleep ? 8 : 4;
        asleep = false;
        return true;
      }
    check = false;
    return false;
  }

  // ---- instructions

  u16 sp() const { return mem[SPL] | mem[SPH] << 8; }
  void sp(u16 x) { mem[SPL] = u8(x), mem[SPH] = u8(x >> 8); if (x < lowest) lowest = x; }
  void push(u8 x) { write(sp(), x); sp(sp() - 1); }
  u8 pop() { sp(sp() + 1); return read(sp()); }
  void push16(u32 x) { push(u8(x)); push(u8(x >> 8)); }
  u32 pop16() { u32 h = pop(); return h << 8 | pop(); }
  u16 pair(int r) const { return mem[r] | mem[r + 1] << 8; }
  void pair(int r, u16 x) { mem[r] = u8(x), mem[r + 1] = u8(x >> 8); }

  void flags(int clear, int set) { mem[SREG] = u8((mem[SREG] & ~clear) | set); }
  static int sign(int f) { return f | ((f & N ? 1 : 0) ^ (f & V ? 1 : 0) ? S : 0); }

  void logic(u8 r) { flags(S | V | N | Z, sign((r & 0x80 ? N : 0) | (r ? 0 : Z))); }

  u8 add(u8 a, u8 b, int c)
  {
    int r = a + b + c;
    u8 x = u8(r);
    int carry = (a & b) | (a & ~x) | (b & ~x);
    flags(H | S | V | N | Z | C, sign((carry & 8 ? H : 0) | (r > 255 ? C : 0) | (x ? 0 : Z) | (x & 0x80 ? N : 0) | ((~(a ^ b) & (a ^ x)) & 0x80 ? V : 0)));
    return x;
  }

  u8 sub(u8 a, u8 b, int c, bool chain = false)
  {
    int r = a - b - c;
    u8 x = u8(r);
    int borrow = (~a & b) | (b & x) | (x & ~a);
    int z = x ? 0 : chain ? mem[SREG] & Z : Z;
    flags(H | S | V | N | Z | C, sign((borrow & 8 ? H : 0) | (r < 0 ? C : 0) | z | (x & 0x80 ? N : 0) | ((a ^ b) & (a ^ x) & 0x80 ? V : 0)));
    return x;
  }

  static bool two(u16 op) { return (op & 0xFE0F) == 0x9000 || (op & 0xFE0F) == 0x9200 || (op & 0xFE0E) == 0x940E || (op & 0xFE0E) == 0x940C; }
  void skip() { int n = two(flash[pc & 0x3FFF]) ? 2 : 1; pc += n, cycle += n; }

  bool fail(int how, u32 at)
  {
    lost = how, lost_at = at, why = LOST, hold = true;
    return true;
  }

  int load(int at)
  {
    if (must_look(at))
      return -1;
    return read(at);
  }

  void step()
  {
    u32 at = pc;
    u64 begun = cycle;
    if (at >= size && fail(1, at))
      return;
    u16 op = flash[pc++];
    int d = op >> 4 & 31, r = (op & 15) | (op >> 5 & 16);
    int hd = 16 + (op >> 4 & 15), k = (op >> 4 & 0xF0) | (op & 15);
    cycle++;
    if (ee_arm)
      ee_arm--;
    int carry = mem[SREG] & C;

    auto get = [&](int address, int extra) {
      int x = load(address);
      if (x < 0) {
        pc = at, cycle = begun;
        return false;
      }
      cycle += extra;
      mem[d] = u8(x);
      return true;
    };

    switch (op >> 12) {
      case 0x0:
        if (op == 0)
          return;
        if ((op & 0xFF00) == 0x0100) {
          pair((op >> 4 & 15) * 2, pair((op & 15) * 2));
          return;
        }
        if ((op & 0xFF00) == 0x0200) {
          int p = int8_t(mem[hd]) * int8_t(mem[16 + (op & 15)]);
          pair(0, u16(p));
          flags(Z | C, (p & 0xFFFF ? 0 : Z) | (p & 0x8000 ? C : 0));
          cycle++;
          return;
        }
        if ((op & 0xFF00) == 0x0300) {
          int a = 16 + (op >> 4 & 7), b = 16 + (op & 7), how = (op >> 6 & 2) | (op >> 3 & 1), p;
          if (how == 0)
            p = int8_t(mem[a]) * mem[b];
          else if (how == 1)
            p = mem[a] * mem[b];
          else if (how == 2)
            p = int8_t(mem[a]) * int8_t(mem[b]);
          else
            p = int8_t(mem[a]) * mem[b];
          int c = p & 0x8000 ? C : 0;
          if (how)
            p <<= 1;
          pair(0, u16(p));
          flags(Z | C, (p & 0xFFFF ? 0 : Z) | c);
          cycle++;
          return;
        }
        if ((op & 0xFC00) == 0x0400)
          sub(mem[d], mem[r], carry, true);
        else if ((op & 0xFC00) == 0x0800)
          mem[d] = sub(mem[d], mem[r], carry, true);
        else
          mem[d] = add(mem[d], mem[r], 0);
        return;
      case 0x1:
        if ((op & 0x0C00) == 0x0000) {
          if (mem[d] == mem[r])
            skip();
        }
        else if ((op & 0x0C00) == 0x0400)
          sub(mem[d], mem[r], 0);
        else if ((op & 0x0C00) == 0x0800)
          mem[d] = sub(mem[d], mem[r], 0);
        else
          mem[d] = add(mem[d], mem[r], carry);
        return;
      case 0x2:
        switch (op >> 10 & 3) {
          case 0: logic(mem[d] &= mem[r]); break;
          case 1: logic(mem[d] ^= mem[r]); break;
          case 2: logic(mem[d] |= mem[r]); break;
          default: mem[d] = mem[r];
        }
        return;
      case 0x3: sub(mem[hd], u8(k), 0); return;
      case 0x4: mem[hd] = sub(mem[hd], u8(k), carry, true); return;
      case 0x5: mem[hd] = sub(mem[hd], u8(k), 0); return;
      case 0x6: logic(mem[hd] |= k); return;
      case 0x7: logic(mem[hd] &= k); return;
      case 0x8:
      case 0xA: {
        int q = (op & 7) | (op >> 7 & 0x18) | (op >> 8 & 0x20), to = pair(op & 8 ? 28 : 30) + q;
        if (op & 0x200)
          cycle++, write(to, mem[d]);
        else
          get(to, 1);
        return;
      }
      case 0x9: nine(op, d, r, at, begun, get); return;
      case 0xB: {
        int io = 0x20 + ((op & 15) | (op >> 5 & 0x30));
        if (op & 0x800)
          write(io, mem[d]);
        else
          get(io, 0);
        return;
      }
      case 0xC: pc = (pc + (int16_t(op << 4) >> 4)) & 0x3FFF, cycle++; return;
      case 0xD:
        push16(pc);
        pc = (pc + (int16_t(op << 4) >> 4)) & 0x3FFF, cycle += 2;
        return;
      case 0xE: mem[hd] = u8(k); return;
      default: {
        int b = op & 7;
        if (!(op & 0x800)) {
          bool on = mem[SREG] >> b & 1;
          if (on == !(op & 0x400))
            pc = (pc + (int8_t(op >> 2) >> 1)) & 0x3FFF, cycle++;
        }
        else if ((op & 0xE00) == 0x800)
          mem[d] = u8(mem[SREG] & T ? mem[d] | 1 << b : mem[d] & ~(1 << b));
        else if ((op & 0xE00) == 0xA00)
          flags(T, mem[d] >> b & 1 ? T : 0);
        else if ((mem[d] >> b & 1) == (op >> 9 & 1))
          skip();
      }
    }
  }

  template<class Get> void nine(u16 op, int d, int r, u32 at, u64 begun, Get get)
  {
    int low = op & 15;
    if ((op & 0xFE00) == 0x9000 || (op & 0xFE00) == 0x9200) {
      bool out = op & 0x200;
      int from = low >= 12 ? 26 : low >= 9 && low <= 10 ? 28 : 30;
      switch (low) {
        case 0: {
          int to = flash[pc];
          if (out)
            pc++, cycle++, write(to, mem[d]);
          else if (get(to, 1))
            pc++;
          return;
        }
        case 15:
          cycle++;
          if (out)
            push(mem[d]);
          else
            mem[d] = pop();
          return;
        case 4: case 5:
          if (out)
            break;
          {
            u16 z = pair(30);
            mem[d] = u8(z & 1 ? flash[z >> 1 & 0x3FFF] >> 8 : flash[z >> 1 & 0x3FFF]);
            if (low == 5)
              pair(30, z + 1);
            cycle += 2;
          }
          return;
        case 1: case 2: case 9: case 10: case 12: case 13: case 14: {
          u16 p = pair(from);
          int how = low & 3;
          if (how == 2)
            p--;
          if (out)
            cycle++, write(p, mem[d]);
          else if (!get(p, 1))
            return;
          if (how)
            pair(from, how == 1 ? p + 1 : p);
          return;
        }
      }
      fail(2, at);
      return;
    }
    if ((op & 0xFE00) == 0x9400) {
      u8 x = mem[d];
      switch (low) {
        case 0: mem[d] = u8(~x); logic(mem[d]); flags(C, C); return;
        case 1: mem[d] = sub(0, x, 0); return;
        case 2: mem[d] = u8(x << 4 | x >> 4); return;
        case 3: mem[d] = ++x; flags(S | V | N | Z, sign((x == 0x80 ? V : 0) | (x & 0x80 ? N : 0) | (x ? 0 : Z))); return;
        case 5: case 6: case 7: {
          int c = x & 1;
          u8 y = u8(x >> 1 | (low == 5 ? x & 0x80 : low == 7 && mem[SREG] & C ? 0x80 : 0));
          mem[d] = y;
          int n = y & 0x80 ? N : 0;
          flags(S | V | N | Z | C, sign((c ? C : 0) | n | (y ? 0 : Z) | ((n ? 1 : 0) ^ c ? V : 0)));
          return;
        }
        case 10: mem[d] = --x; flags(S | V | N | Z, sign((x == 0x7F ? V : 0) | (x & 0x80 ? N : 0) | (x ? 0 : Z))); return;
        case 12: case 13: pc = flash[pc] & 0x3FFF, cycle += 2; return;
        case 14: case 15: {
          u32 to = flash[pc++] & 0x3FFF;
          push16(pc);
          pc = to, cycle += 3;
          return;
        }
        case 8:
          if (!(op & 0x100)) {
            int b = 1 << (op >> 4 & 7);
            if (op & 0x80)
              flags(b, 0);
            else {
              flags(0, b);
              jumped |= b == I, check = true;      // one more instruction runs before an interrupt may
            }
            return;
          }
          switch (op) {
            case 0x9508: pc = pop16(), cycle += 3; return;
            case 0x9518: pc = pop16(), cycle += 3; flags(0, I); jumped = check = true; return;
            case 0x9588: asleep = mem[SMCR] & 1; return;
            case 0x9598: return;
            case 0x95A8: feed(); return;
            case 0x95C8: {
              u16 z = pair(30);
              mem[0] = u8(z & 1 ? flash[z >> 1 & 0x3FFF] >> 8 : flash[z >> 1 & 0x3FFF]);
              cycle += 2;
              return;
            }
            case 0x95E8: return;
          }
          break;
        case 9:
          if (op == 0x9409) { pc = pair(30) & 0x3FFF, cycle++; return; }
          if (op == 0x9509) { push16(pc); pc = pair(30) & 0x3FFF, cycle += 2; return; }
          break;
      }
      fail(2, at);
      return;
    }
    if ((op & 0xFE00) == 0x9600) {
      int p = 24 + (op >> 3 & 6), k = low | (op >> 2 & 0x30);
      u16 a = pair(p), x = u16(op & 0x100 ? a - k : a + k);
      pair(p, x);
      bool v = op & 0x100 ? a & ~x & 0x8000 : ~a & x & 0x8000, c = op & 0x100 ? x & ~a & 0x8000 : ~x & a & 0x8000;
      flags(S | V | N | Z | C, sign((c ? C : 0) | (v ? V : 0) | (x & 0x8000 ? N : 0) | (x ? 0 : Z)));
      cycle++;
      return;
    }
    if ((op & 0xFC00) == 0x9C00) {
      int p = mem[d] * mem[r];
      pair(0, u16(p));
      flags(Z | C, (p ? 0 : Z) | (p & 0x8000 ? C : 0));
      cycle++;
      return;
    }
    int io = 0x20 + (op >> 3 & 31), b = 1 << (op & 7);
    if (op & 0x100) {
      if (must_look(io)) {
        pc = at, cycle = begun;
        return;
      }
      if (((read(io) & b) != 0) == ((op & 0x200) != 0))
        skip();
      return;
    }
    cycle++;
    if (io == PINB || io == PINC || io == PIND)      // only the named pin turns over
      write(io, u8(op & 0x200 ? b : 0));
    else if (io == PCIFR || io == EIFR || (io >= 0x35 && io <= 0x37))
      write(io, u8(op & 0x200 ? b : 0));
    else
      write(io, u8(op & 0x200 ? read(io) | b : read(io) & ~b));
  }

  int run(u64 until)
  {
    why = REACHED;
    while (cycle < until) {
      if (soon <= cycle) {
        hold = false;
        events();
        if (hold)
          return why;
        if (why == PIN)
          return why;
      }
      if (ears && cycle - seen > trust)
        return why = LOOK;
      if (check && mem[SREG] & I && !jumped && interrupt())
        continue;
      jumped = false;
      if (asleep) {
        u64 to = soon < until ? soon : until;
        if (ears && seen + trust + 1 < to)
          to = seen + trust + 1;
        cycle = to > cycle ? to : cycle + 1;
        continue;
      }
      hold = false;
      step();
      if (hold)
        return why;
      if (sp() < floor && sp() >= 0x20 && fail(3, pc))
        return why;
      if (why == PIN)
        return why;
    }
    return why = REACHED;
  }
};

struct Host : Chip {
  Chip kept;
};

API void *mcu_new() { return static_cast<Chip *>(new Host); }
API void mcu_free(void *h) { delete static_cast<Host *>(static_cast<Chip *>(h)); }

/* The program runs ahead of the circuit. When the circuit then turns out to change something in between, it goes back to where it was kept. */
API void mcu_keep(void *h)
{
  Host &c = *static_cast<Host *>(static_cast<Chip *>(h));
  c.kept = static_cast<Chip &>(c);
}

API void mcu_back(void *h)
{
  Host &c = *static_cast<Host *>(static_cast<Chip *>(h));
  static_cast<Chip &>(c) = c.kept;
}

/* floor: the first address of memory that the program's own data doesn't use. The stack mustn't get below it. */
API void mcu_load(void *h, const u8 *bytes, int n, int floor)
{
  Chip &c = *static_cast<Chip *>(h);
  std::memset(c.flash, 0xFF, sizeof(c.flash));
  std::memcpy(c.flash, bytes, size_t(n < 32768 ? n : 32768));
  c.size = u32((n + 1) / 2), c.floor = u32(floor);
}

API int mcu_run(void *h, u64 until) { return static_cast<Chip *>(h)->run(until); }
API u64 mcu_cycle(void *h) { return static_cast<Chip *>(h)->cycle; }

/* out: pins that are driven, the driven ones that are high, the ones with a pull-up, the ADC setting or bus address asked for, how it was lost, where, the lowest the stack got, an address nobody answered to. */
API void mcu_pins(void *h, u32 *out)
{
  Chip &c = *static_cast<Chip *>(h);
  out[0] = c.driven, out[1] = c.high, out[2] = c.pulled, out[3] = u32(c.asked), out[4] = u32(c.lost), out[5] = c.lost_at * 2, out[6] = c.lowest, out[7] = u32(c.unheard);
}

/* live: pins that the circuit can move or listen to. trust: for how many cycles a level that was read holds. */
API void mcu_wire(void *h, u32 live, u64 trust)
{
  Chip &c = *static_cast<Chip *>(h);
  c.live = live, c.trust = trust;
  c.pins();
}

API void mcu_see(void *h, u32 levels, u32 which)
{
  Chip &c = *static_cast<Chip *>(h);
  c.see((c.levels & ~which) | (levels & which));
  c.seen = c.cycle, c.fresh = true;
}

/* A level that is known beforehand to change at a certain time. */
API void mcu_edge(void *h, u64 at, int bit, int level)
{
  Chip &c = *static_cast<Chip *>(h);
  auto it = c.edges.end();
  while (it != c.edges.begin() && (it - 1)->at > at)
    --it;
  c.edges.insert(it, Edge{at, bit, level});
  c.plan();
}

API void mcu_volts(void *h, double volts, double avcc, double aref)
{
  Chip &c = *static_cast<Chip *>(h);
  int by = c.asked >> 6, which = c.asked & 15;
  double ref = by == 0 ? aref : by == 1 ? avcc : 1.1;
  if (which == 14)
    volts = 1.1;
  if (which == 15)
    volts = 0;
  double x = ref > 0 ? std::floor(volts * 1024 / ref) : 0;
  c.adc_value = x < 0 ? 0 : x > 1023 ? 1023 : int(x), c.adc_known = true;
}

API int mcu_said(void *h, u8 *bytes, u64 *when, int most)
{
  Chip &c = *static_cast<Chip *>(h);
  int n = int(c.said.size()) < most ? int(c.said.size()) : most;
  std::memcpy(bytes, c.said.data(), size_t(n));
  std::memcpy(when, c.said_at.data(), size_t(n) * 8);
  c.said.erase(c.said.begin(), c.said.begin() + n), c.said_at.erase(c.said_at.begin(), c.said_at.begin() + n);
  return n;
}

API void mcu_tell(void *h, const u8 *bytes, int n)
{
  Chip &c = *static_cast<Chip *>(h);
  c.heard.insert(c.heard.end(), bytes, bytes + n);
  if (c.rx_next == NEVER && c.mem[UCSRB] & 0x10)
    c.rx_next = c.cycle + 10 * u64(c.bit_time()), c.plan();
}

/* Something on the I2C bus. plain: it takes what it is sent without keeping it, like a display. */
API void mcu_slave(void *h, int address, int plain)
{
  Chip &c = *static_cast<Chip *>(h);
  Slave s{};
  s.address = address, s.plain = plain;
  c.slaves.push_back(s);
}

/* way: 0 reads the registers of a slave, 1 writes them and lets the bus go on. Returns how many bytes the program has written to it. */
API int mcu_registers(void *h, int address, int first, int n, u8 *bytes, int way)
{
  Chip &c = *static_cast<Chip *>(h);
  for (Slave &s : c.slaves)
    if (s.address == address) {
      for (int i = 0; i < n; i++)
        (way ? s.reg[(first + i) & 255] : bytes[i]) = (way ? bytes[i] : s.reg[(first + i) & 255]);
      c.bus_known |= way != 0;
      return int(s.written);
    }
  return -1;
}

API void mcu_memory(void *h, int at, int n, u8 *out)
{
  Chip &c = *static_cast<Chip *>(h);
  for (int i = 0; i < n; i++)
    out[i] = at + i < 0x900 ? c.mem[at + i] : 0;
}
