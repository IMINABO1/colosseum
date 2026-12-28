/* SPDX-License-Identifier: GPL-2.0-or-later */

/* What an ESP32 has inside, as its state at one moment: two Xtensa LX6 cores, its memory, and its built-in parts.
 * State is copied whole when the program may have to go back; the memory only keeps the pages that changed since. */

#pragma once

#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

namespace {      /* avr.cpp has things with the same names */

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef int64_t s64;

static const u64 NEVER = ~u64(0);
static const u64 HZ = 480000000;                /* one tick; every clock of the chip is a whole number of them */
static const u64 XTAL = 12, APB = 6, REF = 480; /* ticks in a cycle of the 40 MHz crystal, the 80 MHz bus and the 1 MHz reference */
static const u64 SLOW = 3200, RC8M = 56;        /* the 150 kHz oscillator, and the one of about 8.5 MHz */

enum Why { REACHED = 0, PIN = 1, LOOK = 2, VOLTS = 3, BUS = 4, LOST = 5 };

/* What the program asked for that this chip here doesn't have. */
enum Missing { M_WIFI, M_BT, M_I2S, M_MCPWM, M_TWAI, M_SDMMC, M_ETHERNET, M_CRYPTO, M_TOUCH, M_RMT_IN, M_SPI_DMA, M_TEMPERATURE, M_ULP, M_SLEEP, M_CARRIER, M_WAVE, M_PSRAM, M_SPI_SLAVE };

/* Offsets of each memory in one block. */
enum : u32 {
  DRAM = 0, DRAM_SIZE = 0x52000,                      /* 0x3FFAE000 */
  IRAM = DRAM + DRAM_SIZE, IRAM_SIZE = 0x30000,       /* 0x40070000 */
  FAST = IRAM + IRAM_SIZE, SLOWMEM = FAST + 0x2000,   /* 0x3FF80000 and 0x50000000 */
  REGS = SLOWMEM + 0x2000, REGS_SIZE = 0x80000,       /* 0x3FF00000 */
  FLASH = REGS + REGS_SIZE, FLASH_SIZE = 0x400000,
  ALL = FLASH + FLASH_SIZE, PAGE = 1024
};

enum Event {
  E_COMPARE = 0,                /* three for each core */
  E_TIMER = 6,                  /* T0, T1 and LACT of both groups */
  E_DOG = 12,                   /* the watchdogs of both groups, and the RTC's */
  E_TX = 15, E_RX = 18, E_QUIET = 21, E_BIT = 24,
  E_SPI = 27,                   /* SPI1, SPI2, SPI3 */
  E_LEDC = 30,                  /* 8 timers, then 16 channels */
  E_RMT = 54, E_I2C = 62, E_ADC = 64, E_EDGE = 66, E_WAKE = 67, E_CALIBRATED = 68, EVENTS = 70
};

struct Core {
  u32 ar[64], fr[16], sr[256], ur[256];
  u32 pc, ps, base, start, limit;               /* base: the first register of the window. limit: how many of it are free to use */
  u32 lbeg, lend, lcount, sar;
  u64 time;                                     /* when its next instruction begins */
  u32 count0;                                   /* CCOUNT at count_at */
  u64 count_at;
  u32 latched, lines;                           /* interrupts that stay until cleared, and those that follow their source */
  bool on, asleep, check;
  bool watched;                                 /* writing to certain addresses stops the program, which is how it notices a full stack */
  int id, hot;                                  /* hot: the register that was loaded last, which isn't ready at once */
  u32 fetch_at, fetch_size, fetch_line;
  const u8 *fetch;
  bool cached;                                  /* the program is being fetched from flash */
  u32 tags[1024];                               /* of its 32 KB cache: 512 sets of two lines, 32 bytes each */
  u8 newer[512];
  u32 dtlb[8], itlb[8];
};

struct Counter {
  bool on = false, up = true;
  u64 value = 0, since = 0;                     /* its value at that moment */
  u32 divide = 1;
};

struct Uart {
  u8 out[128], in[128];
  int out_n = 0, in_n = 0, out_at = 0, in_at = 0;       /* rings */
  int shift = -1, level = 1, bits = 0;
  u64 begun = 0;
  int bit = 0, byte = 0;                        /* a byte that comes in on a pin */
  std::deque<u8> heard;
};

struct Pwm {                                    /* a timer of the LEDC */
  u64 since = 0;
  u32 rest = 0;                                 /* 1/256 ticks */
  bool on = false;
};

struct Channel {
  u32 duty = 0, hpoint = 0, turn = 0;           /* duty: with 4 bits after the point */
  int level = 0, steps = 0, wait = 0;
  bool ask = false, on = false;
};

struct Spi {
  std::vector<u8> bits;                         /* what goes out: 0, 1, or 2 when nothing does. 4 is added where a bit is read */
  size_t at = 0;
  int clock = 0, data = 1, cs = 1, half = 0;
  bool busy = false;
  std::vector<u8> read;
};

struct Rmt {
  bool on = false;
  int level = 0, item = 0, half = 0, sent = 0;
};

struct I2c {
  bool on = false, known = false, addressed = false, reading = false;
  int command = 0, byte = 0, slave = -1, wrote = 0;
  u8 out[32], in[32];
  int out_n = 0, in_n = 0, out_at = 0, in_at = 0;
};

struct Slave {
  int address, sda, scl;
  u8 reg[256];
  int pointer = 0, plain = 0;
  u32 written = 0;
};

struct Edge {
  u64 at;
  int bit, level;
};

struct Adc {
  bool known = false;
  int value = 0, channel = 0;
};

struct Crash {
  u64 at;
  u32 pc, cause, where;
  u32 from[11];                                 /* the functions that called each other to get there, the last one first */
};

struct Pcnt {
  int count = 0;
  int was[4] = {0, 0, 0, 0};                    /* both inputs and both controls */
};

struct State {
  Core core[2];
  u64 clock = 0, soon = NEVER, event[EVENTS];
  int why = REACHED;
  bool hold = false, turned = false;            /* turned: one core did something that the other may wake up from */
  u32 cpu = 12;                                 /* ticks in a cycle of the cores */
  u32 apb = 12;                                 /* and of the bus their parts are on */
  u32 sources[3] = {0, 0, 0};                   /* interrupts that the parts ask for */
  u64 live = 0, levels = 0, driven = 0, high = 0, up = 0, down = 0, inputs = 0;
  int analog[2] = {-1, -1};                     /* what the two DACs put out, or -1 */
  std::deque<Edge> edges;
  std::vector<u8> said;
  std::vector<u64> said_at;
  Counter timer[6];
  int dog_stage[3] = {0, 0, 0};
  Uart uart[3];
  Pwm pwm[8];
  Channel channel[16];
  Spi spi[3];
  Rmt rmt[8];
  I2c i2c[2];
  Adc adc[2];
  Pcnt pcnt[8];
  std::vector<Slave> slaves;
  int asked = 0, unheard = -1;
  u32 missing = 0, random = 0x2545F491;
  u8 status[3] = {0, 2, 0};                     /* of the flash chip; the 2 lets it use four wires */
  bool may_write = false;
  u64 flash_busy = 0;
  u64 sha[8];
  int again = 0;                                /* the kind of restart that comes after this instruction */
  bool again_second = false;
  int cause[2] = {1, 1};
  std::vector<Crash> crashes;
  bool gave_up = false;                         /* the program ended itself, which goes on like a crash */
  std::vector<u64> restarts;                    /* when, and why in the last byte */
  u32 lost = 0;
  bool light = false;                           /* light sleep */
  bool begun = false;                           /* it has reached the program's own setup() */
};

}
