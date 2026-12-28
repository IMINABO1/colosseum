/* SPDX-License-Identifier: GPL-2.0-or-later */

/* An ESP32 that runs its real compiled program, from the chip's own start-up code on: both cores with the whole instruction set
 * and their interrupts, the flash memory and its caches, pins and the paths between them and the built-in parts, timers and
 * watchdogs, the serial ports, PWM (LEDC), analog in and out, I2C and SPI as the master, pulse trains (RMT), the pulse counter and sleep.
 *
 * It keeps step with a circuit like the Arduino's chip in avr.cpp does: it stops when a pin changes and before it needs a voltage.
 * How long the program itself takes is close but not exact, because Espressif doesn't publish the timing of every instruction;
 * what the timers, the PWM and the serial ports do is exact. */

#include "esp32.h"

#include <algorithm>
#include <cmath>

#ifdef _WIN32
#  define API extern "C" __declspec(dllexport)
#else
#  define API extern "C" __attribute__((visibility("default")))
#endif

namespace {

enum { LBEG = 0, LEND = 1, LCOUNT = 2, SAR = 3, BR = 4, SCOMPARE1 = 12, DBREAKA = 144, DBREAKC = 160, ACCLO = 16, ACCHI = 17, M0 = 32, WINDOWBASE = 72, WINDOWSTART = 73, EPC1 = 177, DEPC = 192, EPS1 = 193, EXCSAVE1 = 209, CPENABLE = 224,
       INTERRUPT = 226, INTCLEAR = 227, INTENABLE = 228, PS = 230, VECBASE = 231, EXCCAUSE = 232, DEBUGCAUSE = 233, CCOUNT = 234, PRID = 235, EXCVADDR = 238, CCOMPARE = 240 };
enum { EXCM = 1 << 4, UM = 1 << 5, WOE = 1 << 18 };
enum { ILLEGAL = 0, SYSCALL = 1, BAD_ACCESS = 3, ALLOCA = 5, BY_ZERO = 6, NO_FETCH = 20, NO_LOAD = 28, NO_STORE = 29, NO_FLOAT = 32 };

static const u32 LEVELS[8] = {0, 0x000637FF, 0x00380000, 0x28C08800, 0x53000000, 0x84010000, 0, 0x00004000};
static const u32 VECTORS[8] = {0, 0, 0x180, 0x1C0, 0x200, 0x240, 0x280, 0x2C0};
static const u32 RISING = 0x50400400, BY_HAND = 0x20000080, COMPARED[3] = {1u << 6, 1u << 15, 1u << 16};
static const s32 B4[16] = {-1, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256}, B4U[16] = {32768, 65536, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256};

/* The registers of the parts, as offsets from 0x3FF00000. */
enum : u32 {
  DPORT = 0x00000, SHA = 0x03000, MMU = 0x10000, SPI1 = 0x42000, SPI0 = 0x43000, GPIO = 0x44000, RTC = 0x48000, RTCIO = 0x48400, SENS = 0x48800, IOMUX = 0x49000, RMT = 0x56000, PCNT = 0x57000, LEDC = 0x59000,
  EFUSE = 0x5A000, SPI2 = 0x64000, SPI3 = 0x65000, SYSCON = 0x66000, RANDOM = 0x75144
};
static const u32 UARTS[3] = {0x40000, 0x50000, 0x6E000}, SPIS[3] = {SPI1, SPI2, SPI3}, I2CS[2] = {0x53000, 0x67000}, GROUPS[2] = {0x5F000, 0x60000};

enum { S_TIMER = 14, S_GPIO = 22, S_GPIO_NMI = 23, S_FROM_CPU = 24, S_SPI1 = 29, S_UART = 34, S_LEDC = 43, S_RTC = 46, S_RMT = 47, S_PCNT = 48, S_I2C = 49, SOURCES = 69 };

static const int PAD[40] = {0x44, 0x88, 0x40, 0x84, 0x48, 0x6C, 0x60, 0x64, 0x68, 0x54, 0x58, 0x5C, 0x34, 0x38, 0x30, 0x3C, 0x4C, 0x50, 0x70, 0x74, 0x78, 0x7C, 0x80, 0x8C, 0x90, 0x24, 0x28, 0x2C, 0, 0, 0, 0, 0x1C, 0x20, 0x14, 0x18, 0x04, 0x08, 0x0C, 0x10};

/* The pins that the low-power side can take over: its register, and the bits for that, the pull-up and the pull-down. */
struct RtcPad { int pin, reg, mux, up, down; };
static const RtcPad RTC_PADS[] = {{36, 0x7C, 27, -1, -1}, {37, 0x7C, 26, -1, -1}, {38, 0x7C, 25, -1, -1}, {39, 0x7C, 24, -1, -1}, {34, 0x80, 29, -1, -1}, {35, 0x80, 28, -1, -1}, {25, 0x84, 17, 27, 28}, {26, 0x88, 17, 27, 28}, {33, 0x8C, 18, 27, 28},
                                  {32, 0x8C, 17, 22, 23}, {4, 0x94, 19, 27, 28}, {0, 0x98, 19, 27, 28}, {2, 0x9C, 19, 27, 28}, {15, 0xA0, 19, 27, 28}, {13, 0xA4, 19, 27, 28}, {12, 0xA8, 19, 27, 28}, {14, 0xAC, 19, 27, 28}, {27, 0xB0, 19, 27, 28}};
static const int ADC1[8] = {36, 37, 38, 39, 32, 33, 34, 35}, ADC2[10] = {4, 0, 2, 15, 13, 12, 14, 27, 25, 26};

static s32 sext(u32 x, int bits) { return s32(x << (32 - bits)) >> (32 - bits); }
static float real(u32 x) { float f; std::memcpy(&f, &x, 4); return f; }
static u32 bits(float f) { u32 x; std::memcpy(&x, &f, 4); return x; }

struct Hook {
  u32 at;
  int kind;             /* 0: only say that it crashed, 1: don't run it but answer with value, 2: only say that it starts again, 3: only say that it ends itself, 4: only say that the program has begun */
  u32 value;
  int missing;
};

struct Chip : State {
  std::vector<u8> mem, rom[2];
  std::vector<u32> stamp;
  std::vector<u32> changed;                     /* the pages that changed since keep(), and what they were */
  std::vector<u8> before;
  u32 age = 1;
  std::vector<Hook> hooks;
  int rtc_of[40];

  Chip() : mem(ALL + 8), rom{std::vector<u8>(0x70000 + 8), std::vector<u8>(0x70000 + 8)}, stamp(ALL / PAGE + 1)
  {
    std::memset(&mem[FLASH], 0xFF, FLASH_SIZE);
    std::fill(rtc_of, rtc_of + 40, -1);
    for (int i = 0; i < 18; i++)
      rtc_of[RTC_PADS[i].pin] = i;
    std::fill(event, event + EVENTS, NEVER);
    std::memset(core, 0, sizeof(core));
  }

  /* ---- memory that can go back */

  void touch(u32 at)
  {
    u32 p = at / PAGE;
    if (stamp[p] == age)
      return;
    stamp[p] = age;
    changed.push_back(p);
    before.insert(before.end(), &mem[p * PAGE], &mem[p * PAGE] + PAGE);
  }

  void keep(State &kept)
  {
    kept = *this;
    age++;
    changed.clear(), before.clear();
  }

  void back(const State &kept)
  {
    for (size_t i = 0; i < changed.size(); i++)
      std::memcpy(&mem[changed[i] * PAGE], &before[i * PAGE], PAGE);
    static_cast<State &>(*this) = kept;
    age++;
    changed.clear(), before.clear();
  }

  u32 get(u32 at) const { u32 v; std::memcpy(&v, &mem[REGS + at], 4); return v; }
  void set(u32 at, u32 v) { touch(REGS + at); std::memcpy(&mem[REGS + at], &v, 4); }
  void flag(int what) { missing |= 1u << what; }

  /* ---- time */

  void plan()
  {
    soon = NEVER;
    for (u64 x : event)
      soon = x < soon ? x : soon;
  }

  void at(int e, u64 t)
  {
    u64 was = event[e];
    event[e] = t;
    if (t < soon)
      soon = t;
    else if (was == soon && t != was)
      plan();
  }

  u32 count(const Core &c) const { return c.count0 + u32((c.time - c.count_at) / cpu); }

  void compare(Core &c, int i)
  {
    u32 left = c.sr[CCOMPARE + i] - count(c);
    at(E_COMPARE + 3 * c.id + i, c.count_at + ((c.time - c.count_at) / cpu + (left ? left : u64(1) << 32)) * cpu);
  }

  void clocks()
  {
    u32 from = get(RTC + 0x70) >> 27 & 3, was_cpu = cpu, was_apb = apb;
    if (from == 1) {
      static const u32 by[4] = {6, 3, 2, 2};
      cpu = by[get(DPORT + 0x3C) & 3], apb = 6;
    }
    else if (from == 2)
      cpu = apb = RC8M;
    else
      cpu = apb = u32(XTAL * ((get(SYSCON) & 0x3FF) + 1));
    if (cpu == was_cpu && apb == was_apb)
      return;
    u32 now_cpu = cpu, now_apb = apb;
    cpu = was_cpu, apb = was_apb;
    for (Core &c : core)
      c.count0 = count(c), c.count_at = c.time;
    for (Counter &t : timer)
      t.value = value(t), t.since = clock;
    cpu = now_cpu, apb = now_apb;
    for (Core &c : core)
      for (int i = 0; i < 3; i++)
        if (event[E_COMPARE + 3 * c.id + i] != NEVER)
          compare(c, i);
    for (int i = 0; i < 6; i++)
      alarm(i);
  }

  /* ---- interrupts */

  bool wants(int source, int id) const
  {
    if (source == S_GPIO || source == S_GPIO_NMI) {
      u64 on = u64(get(GPIO + 0x44)) | u64(get(GPIO + 0x50)) << 32;
      int bit = (id ? 13 : 15) + (source == S_GPIO_NMI);
      for (int n = 0; on; n++, on >>= 1)
        if (on & 1 && get(GPIO + 0x88 + 4 * n) >> bit & 1)
          return true;
      return false;
    }
    return sources[source >> 5] >> (source & 31) & 1;
  }

  void lines(Core &c)
  {
    u32 now = 0;
    for (int k = 0; k < 3; k++)
      for (u32 s = sources[k], n = 32 * k; s; s >>= 1, n++)
        if (s & 1 && (n != S_GPIO && n != S_GPIO_NMI))
          now |= 1u << (get(DPORT + (c.id ? 0x218 : 0x104) + 4 * n) & 31);
    if (sources[0] >> S_GPIO & 1)
      for (int n : {S_GPIO, S_GPIO_NMI})
        if (wants(n, c.id))
          now |= 1u << (get(DPORT + (c.id ? 0x218 : 0x104) + 4 * n) & 31);
    now &= ~(BY_HAND | COMPARED[0] | COMPARED[1] | COMPARED[2] | 1u << 11);
    c.latched |= now & ~c.lines & RISING;
    c.lines = now;
    c.check = turned = true;
  }

  void source(int n, bool on)
  {
    u32 &s = sources[n >> 5], bit = 1u << (n & 31);
    if (!(s & bit) == !on)
      return;
    s ^= bit;
    lines(core[0]), lines(core[1]);
  }

  static int level(const Core &c)
  {
    int l = c.ps & 15;
    return c.ps & EXCM && l < 3 ? 3 : l;
  }

  void window(Core &c)
  {
    c.limit = 16;
    if ((c.ps & (WOE | EXCM)) == WOE)
      for (int m = 1; m < 4; m++)
        if (c.start >> ((c.base / 4 + m) & 15) & 1) {
          c.limit = u32(m) * 4;
          break;
        }
    c.check = true;
  }

  bool interrupt(Core &c)
  {
    c.check = false;
    u32 on = (c.latched | (c.lines & ~RISING)) & c.sr[INTENABLE];
    if (!on)
      return false;
    for (int l = 7, now = level(c); l > now; l--)
      if (on & LEVELS[l]) {
        c.asleep = false;
        if (l == 1)
          general(c, 4);
        else {
          c.sr[EPC1 + l - 1] = c.pc, c.sr[EPS1 + l - 1] = c.ps;
          c.ps = (c.ps & ~15u) | l | EXCM;
          c.pc = c.sr[VECBASE] + VECTORS[l];
          window(c);
        }
        c.time += 5 * cpu;
        return true;
      }
    return false;
  }

  void general(Core &c, int cause)
  {
    if (c.ps & EXCM) {
      c.sr[DEPC] = c.pc;
      c.pc = c.sr[VECBASE] + 0x3C0;
    }
    else {
      c.sr[EPC1] = c.pc;
      c.pc = c.sr[VECBASE] + (c.ps & UM ? 0x340 : 0x300);
    }
    c.sr[EXCCAUSE] = u32(cause);
    c.ps |= EXCM;
    window(c);
  }

  bool fault(Core &c, int cause, u32 where = 0)
  {
    if (cause == NO_FETCH || cause == NO_LOAD || cause == NO_STORE || cause == BAD_ACCESS)
      c.sr[EXCVADDR] = where;
    if (cause >= NO_FETCH && cause < NO_FLOAT && c.ps & EXCM && c.pc == c.sr[VECBASE] + 0x3C0) {     /* the crash handler itself can't be reached */
      lost = 1, why = LOST, hold = true;
      return false;
    }
    general(c, cause);
    c.time += 5 * cpu;
    return false;
  }

  void overflow(Core &c, u32 reg)
  {
    u32 w = c.base / 4, m = 1;
    while (m < reg / 4 && !(c.start >> ((w + m) & 15) & 1))
      m++;
    c.sr[EPC1] = c.pc;
    c.ps = (c.ps & ~0xF00u) | w << 8 | EXCM;
    w = (w + m) & 15;
    c.base = w * 4;
    c.pc = c.sr[VECBASE] + (c.start >> ((w + 1) & 15) & 1 ? 0 : c.start >> ((w + 2) & 15) & 1 ? 0x80 : 0x100);
    c.time += 3 * cpu;
    window(c);
  }

  /* ---- where addresses lead */

  bool flash_at(const Core &c, u32 a, u32 &to) const
  {
    u32 page = a < 0x40000000 ? (a - 0x3F400000) >> 16 : 64 + ((a - 0x40000000) >> 16), e = get(MMU + 0x2000 * c.id + 4 * page);
    to = FLASH + (((e & 0xFF) << 16 | (a & 0xFFFF)) & (FLASH_SIZE - 1));
    return !(e & 0x100);
  }

  /* A line that isn't in the cache is read from the flash chip, over two or four wires. */
  void cached(Core &c, u32 to)
  {
    u32 tag = (to >> 5) + 1, s = tag & 511;
    u32 *two = &c.tags[2 * s];
    if (two[0] == tag || two[1] == tag) {
      c.newer[s] = two[1] == tag;
      return;
    }
    int slot = c.newer[s] ^ 1;
    two[slot] = tag, c.newer[s] = u8(slot);
    u32 how = get(SPI0 + 8), k = get(SPI0 + 0x18), beat = k >> 31 ? apb : apb * ((k >> 18 & 0x1FFF) + 1) * ((k >> 12 & 63) + 1);
    u32 clocks = how >> 24 & 1 ? 84 : how >> 23 & 1 ? 156 : how >> 20 & 1 ? 104 : how >> 14 & 1 ? 168 : 296;
    c.time += u64(clocks) * beat;
  }

  bool refill(Core &c)
  {
    u32 a = c.pc;
    c.cached = false, c.fetch_line = ~0u;
    auto window = [&](u32 from, u32 size, const u8 *p) { c.fetch_at = from, c.fetch_size = size, c.fetch = p; return true; };
    if (a - 0x40080000 < 0x20000)
      return window(0x40080000, 0x20000 - 3, &mem[IRAM + 0x10000]);
    if (a - 0x40070000 < 0x10000)
      return window(0x40070000, 0x10000, &mem[IRAM]);
    if (a - 0x40000000 < 0x70000)
      return window(0x40000000, 0x70000 - 3, &rom[c.id][0]);
    if (a - 0x400C0000 < 0x2000)
      return window(0x400C0000, 0x2000 - 3, &mem[FAST]);
    if (a - 0x50000000 < 0x2000)
      return window(0x50000000, 0x2000 - 3, &mem[SLOWMEM]);
    u32 to;
    if (a - 0x400C2000 < 0xB3E000 && flash_at(c, a, to)) {
      c.cached = true;
      return window(a & ~0xFFFFu, 0x10000 - 3, &mem[to - (a & 0xFFFF)]);
    }
    c.fetch_size = 0;
    return false;
  }

  /* The last bytes before the end of a stretch of memory, and the part of RAM whose words run backwards. */
  bool fetch_slowly(Core &c, u32 &op)
  {
    op = 0;
    for (int i = 0; i < 3; i++) {
      u32 a = c.pc + i, w;
      if (!instruction_word(c, a & ~3u, w))
        return i == 2 && op & 8;
      op |= (w >> 8 * (a & 3) & 255) << 8 * i;
    }
    return true;
  }

  bool instruction_word(Core &c, u32 a, u32 &v)
  {
    u32 to;
    if (a - 0x40000000 < 0x70000)
      std::memcpy(&v, &rom[c.id][a - 0x40000000], 4);
    else if (a - 0x40070000 < 0x30000)
      std::memcpy(&v, &mem[IRAM + a - 0x40070000], 4);
    else if (a - 0x400A0000 < 0x20000)
      std::memcpy(&v, &mem[DRAM + 0x51FFC - (a - 0x400A0000)], 4);
    else if (a - 0x400C0000 < 0x2000)
      std::memcpy(&v, &mem[FAST + a - 0x400C0000], 4);
    else if (a - 0x400C2000 < 0xB3E000 && flash_at(c, a, to))
      cached(c, to), std::memcpy(&v, &mem[to], 4);
    else
      return false;
    return true;
  }

  template<int N> bool load(Core &c, u32 a, u32 &v)
  {
    u32 d = a - 0x3FFAE000;
    v = 0;
    if (d <= DRAM_SIZE - N) {
      std::memcpy(&v, &mem[d], N);
      return true;
    }
    return load_far(c, a, N, v);
  }

  bool load_far(Core &c, u32 a, int n, u32 &v)
  {
    u32 to;
    if (a - 0x3F400000 < 0x400000) {
      if (!flash_at(c, a, to))
        return fault(c, NO_LOAD, a);
      cached(c, to);
      std::memcpy(&v, &mem[to], size_t(n));
      return true;
    }
    if (a - 0x3FF00000 < 0x80000 || a - 0x60000000 < 0x40000) {
      u32 r = a >= 0x60000000 ? a - 0x60000000 + 0x40000 : a - 0x3FF00000;
      clock = c.time;
      c.time += 12 * cpu;
      v = read(c, r & ~3u) >> 8 * (a & 3) & (n == 4 ? ~0u : (1u << 8 * n) - 1);
      return true;
    }
    if (a - 0x3FF80000 < 0x2000 || a - 0x50000000 < 0x2000) {
      std::memcpy(&v, &mem[a >= 0x50000000 ? SLOWMEM + a - 0x50000000 : FAST + a - 0x3FF80000], size_t(n));
      c.time += 10 * cpu;
      return true;
    }
    if (a - 0x3FF90000 < 0x10000) {
      std::memcpy(&v, &rom[c.id][0x60000 + a - 0x3FF90000], size_t(n));
      return true;
    }
    if (a - 0x3F800000 < 0x400000)
      flag(M_PSRAM);
    if (a - 0x40000000 < 0xC00000) {
      if (n != 4 || a & 3)
        return fault(c, BAD_ACCESS, a);
      if (instruction_word(c, a, v))
        return true;
    }
    return fault(c, NO_LOAD, a);
  }

  bool store(Core &c, u32 a, int n, u32 v)
  {
    u32 d = a - 0x3FFAE000, to;
    if (c.watched)
      for (int i : {0, 1})
        if (c.sr[DBREAKC + i] >> 31 && !((a ^ c.sr[DBREAKA + i]) & (0xFFFFFFC0 | c.sr[DBREAKC + i]) & ~u32(n - 1)) && breaks(c, 4 | u32(i) << 8))
          return false;
    if (d <= DRAM_SIZE - u32(n))
      to = d;
    else if (a - 0x3FF00000 < 0x80000 || a - 0x60000000 < 0x40000) {
      u32 r = a >= 0x60000000 ? a - 0x60000000 + 0x40000 : a - 0x3FF00000;
      clock = c.time;
      c.time += 3 * cpu;
      if (n < 4) {
        u32 mask = ((1u << 8 * n) - 1) << 8 * (a & 3);
        v = (get(r & ~3u) & ~mask) | (v << 8 * (a & 3) & mask);
      }
      write(c, r & ~3u, v);
      return true;
    }
    else if (a - 0x3FF80000 < 0x2000)
      to = FAST + a - 0x3FF80000;
    else if (a - 0x50000000 < 0x2000)
      to = SLOWMEM + a - 0x50000000;
    else if (a - 0x40070000 < 0x52000) {
      if (n != 4 || a & 3)
        return fault(c, BAD_ACCESS, a);
      to = a < 0x400A0000 ? IRAM + a - 0x40070000 : a < 0x400C0000 ? 0x51FFC - (a - 0x400A0000) : FAST + a - 0x400C0000;
    }
    else {
      if (a - 0x3F800000 < 0x400000)
        flag(M_PSRAM);
      return fault(c, NO_STORE, a);
    }
    touch(to);
    if ((to & (PAGE - 1)) > PAGE - 4)
      touch(to + u32(n) - 1);
    std::memcpy(&mem[to], &v, size_t(n));
    return true;
  }

#include "esp32_parts.h"
#include "esp32_core.h"

  /* ---- everything together */

  int run(u64 until)
  {
    why = lost ? LOST : REACHED;
    if (lost)
      return why;
    while (true) {
      if (again_second)
        again_second = false, begin(core[1]), power();
      if (again) {
        int how = again;
        again = 0;
        restart(how);
        if (hold || why == PIN)
          return why;
      }
      Core *c = nullptr;
      for (Core &x : core) {
        if (!x.on || light)
          continue;
        if (x.asleep) {
          if (!x.check || !interrupt(x))
            continue;
          x.time = std::max(x.time, clock);
        }
        if (!c || x.time < c->time)
          c = &x;
      }
      u64 now = c ? c->time : std::min(soon, until);
      if (soon <= now) {
        if (soon >= until)
          break;
        clock = std::max(clock, soon);
        hold = false;
        events();
        if (hold || why == PIN)
          return why;
        continue;
      }
      if (now >= until)
        break;
      Core &other = core[c->id ^ 1];
      u64 to = std::min(soon, until);
      if (other.on && !other.asleep && other.time < to)
        to = other.time;
      hold = turned = false;
      do {
        if (c->check && interrupt(*c))
          continue;
        step(*c);
        to = std::min(to, soon);
        if (hold || why == PIN)
          return why;
      } while (c->time < to && !turned && !c->asleep && c->on && !light);
    }
    clock = std::max(clock, until);
    for (Core &x : core)
      if (x.asleep || !x.on)
        x.time = std::max(x.time, clock);
    return why = REACHED;
  }
};

struct Host : Chip {
  State kept;
};

}

API void *esp_new() { return new Host; }
API void esp_free(void *h) { delete static_cast<Host *>(h); }

/* The start-up code that is built into the chip: 448 KB from 0x40000000. The last 64 KB of it are also at 0x3FF90000. */
API void esp_rom(void *h, const u8 *bytes, int n)
{
  auto &rom = static_cast<Host *>(h)->rom;
  std::memcpy(&rom[0][0], bytes, size_t(std::min(n, 0x70000)));
  rom[1] = rom[0];
  for (u32 k = 0; k < 0x10000; k += 4) {      /* the second core has its own copy, whose variables lie behind those of the first */
    u32 v;
    std::memcpy(&v, &rom[1][k], 4);
    if (v >= 0x3FFE0010 && v <= 0x3FFE3F20)
      v += 0x3F10, std::memcpy(&rom[1][k], &v, 4);
  }
}

API void esp_flash(void *h, const u8 *bytes, int n)
{
  Host &c = *static_cast<Host *>(h);
  std::memcpy(&c.mem[FLASH], bytes, size_t(std::min<int>(n, FLASH_SIZE)));
}

API int esp_kept_flash(void *h, u8 *out)
{
  std::memcpy(out, &static_cast<Host *>(h)->mem[FLASH], FLASH_SIZE);
  return FLASH_SIZE;
}

API void esp_hook(void *h, u32 at, int kind, u32 value, int missing) { static_cast<Host *>(h)->hooks.push_back(Hook{at, kind, value, missing}); }
API void esp_boot(void *h, u32 seed) { Host &c = *static_cast<Host *>(h); c.random = seed | 1; c.power_on(); }
API int esp_run(void *h, u64 until) { return static_cast<Host *>(h)->run(until); }
API u64 esp_clock(void *h) { return static_cast<Host *>(h)->clock; }
API void esp_keep(void *h) { Host &c = *static_cast<Host *>(h); c.keep(c.kept); }
API void esp_back(void *h) { Host &c = *static_cast<Host *>(h); c.back(c.kept); }

/* out: pins that are driven, the driven ones that are high, pulled up, pulled down; the analog input or bus address asked for, what
 * went missing, an address nobody answered to, why it can't go on, the two analog outputs (0 to 255, or -1), whether the program itself has begun. */
API void esp_pins(void *h, s64 *out)
{
  Host &c = *static_cast<Host *>(h);
  s64 all[] = {s64(c.driven), s64(c.high), s64(c.up), s64(c.down), c.asked, c.missing, c.unheard, c.lost, c.analog[0], c.analog[1], c.begun};
  std::memcpy(out, all, sizeof(all));
}

API void esp_wire(void *h, u64 live) { Host &c = *static_cast<Host *>(h); c.live = live; }

API void esp_see(void *h, u64 levels, u64 which)
{
  Host &c = *static_cast<Host *>(h);
  u64 was = c.view();
  c.levels = (c.levels & ~which) | (levels & which);
  c.noticed(was, c.view());
}

/* A level that is known beforehand to change at a certain time. */
API void esp_edge(void *h, u64 at, int bit, int level)
{
  Host &c = *static_cast<Host *>(h);
  auto it = c.edges.end();
  while (it != c.edges.begin() && (it - 1)->at > at)
    --it;
  c.edges.insert(it, Edge{at, bit, level});
  c.at(E_EDGE, c.edges.front().at);
}

API void esp_volts(void *h, double volts) { static_cast<Host *>(h)->measured(volts); }

API int esp_said(void *h, u8 *bytes, u64 *when, int most)
{
  Host &c = *static_cast<Host *>(h);
  int n = std::min(int(c.said.size()), most);
  std::memcpy(bytes, c.said.data(), size_t(n));
  std::memcpy(when, c.said_at.data(), size_t(n) * 8);
  c.said.erase(c.said.begin(), c.said.begin() + n), c.said_at.erase(c.said_at.begin(), c.said_at.begin() + n);
  return n;
}

API void esp_tell(void *h, const u8 *bytes, int n)
{
  Host &c = *static_cast<Host *>(h);
  Uart &u = c.uart[0];
  u.heard.insert(u.heard.end(), bytes, bytes + n);
  if (c.event[E_RX] == NEVER)
    c.at(E_RX, c.clock + 10 * c.bit_time(0));
}

/* Something on the I2C pins. plain: it takes what it is sent without keeping it, like a display. */
API void esp_slave(void *h, int address, int plain, int sda, int scl)
{
  Slave s{};
  s.address = address, s.plain = plain, s.sda = sda, s.scl = scl;
  static_cast<Host *>(h)->slaves.push_back(s);
}

/* way: 0 reads the registers of a slave, 1 writes them and lets the bus go on. Returns how many bytes the program has written to it. */
API int esp_registers(void *h, int address, int first, int n, u8 *bytes, int way)
{
  Host &c = *static_cast<Host *>(h);
  for (Slave &s : c.slaves)
    if (s.address == address) {
      for (int i = 0; i < n; i++)
        (way ? s.reg[(first + i) & 255] : bytes[i]) = (way ? bytes[i] : s.reg[(first + i) & 255]);
      if (way)
        c.i2c[0].known = c.i2c[1].known = true;
      return int(s.written);
    }
  return -1;
}

/* Crashes and restarts since the last time: 16 numbers each. The first is 0 for a crash (when, where in the program, what it was, at which address, and what called it) and 1 for a restart (when, why). */
API int esp_story(void *h, u64 *out, int most)
{
  Host &c = *static_cast<Host *>(h);
  int n = 0;
  for (const Crash &x : c.crashes)
    if (n < most) {
      u64 *o = out + 16 * n++;
      o[0] = 0, o[1] = x.at, o[2] = x.pc, o[3] = x.cause, o[4] = x.where;
      std::copy(x.from, x.from + 11, o + 5);
    }
  for (u64 x : c.restarts)
    if (n < most) {
      u64 *o = out + 16 * n++;
      std::fill(o, o + 16, 0);
      o[0] = 1, o[1] = x >> 8, o[2] = x & 255;
    }
  c.crashes.clear(), c.restarts.clear();
  return n;
}

API void esp_memory(void *h, u32 at, int n, u8 *out)
{
  Host &c = *static_cast<Host *>(h);
  for (int i = 0; i < n; i++)
    out[i] = at + i - 0x3FFAE000 < DRAM_SIZE ? c.mem[at + i - 0x3FFAE000] : 0;
}

/* For finding out what it is doing: the place in the program, a register, or its processor state, of either core. */
API u32 esp_look(void *h, int id, int what)
{
  Core &c = static_cast<Host *>(h)->core[id];
  return what < 16 ? c.ar[(c.base + what) & 63] : what == 16 ? c.pc : what == 17 ? c.ps : what == 18 ? u32(c.on) | u32(c.asleep) << 1 : c.sr[what & 255];
}
