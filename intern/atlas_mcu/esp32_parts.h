/* SPDX-License-Identifier: GPL-2.0-or-later */

/* The part of Chip with everything around the processors. It is included inside of it. Registers and their bits are as in Espressif's
 * technical reference manual and the headers of its tools. */

/* ---- pins */

u64 view() const { return (levels & live & ~driven) | high | (up & ~live & ~driven); }

/* The level of a signal inside the chip that a pin can be tied to. */
int signal(int n) const
{
  switch (n) {
    case 14: return uart[0].level;
    case 17: return uart[1].level;
    case 198: return uart[2].level;
    case 8: return spi[1].clock;
    case 10: return spi[1].data;
    case 11: case 61: case 62: return chosen(1, n == 11 ? 0 : n - 60);
    case 63: return spi[2].clock;
    case 65: return spi[2].data;
    case 68: case 69: case 70: return chosen(2, n - 68);
  }
  if (n >= 71 && n < 87)
    return channel[n - 71].level;
  if (n >= 87 && n < 95)
    return rmt[n - 87].level;
  return n == 29 || n == 30 || n == 95 || n == 96;
}

int chosen(int i, int which) const
{
  u32 how = get(SPIS[i] + 0x34);
  return how >> which & 1 ? !(how >> (6 + which) & 1) : spi[i].cs ^ (how >> (6 + which) & 1);
}

static bool only_in(int n) { return n == 9 || n == 64; }

/* The signal on a pin that isn't routed freely, or 256 for the plain pin. */
static int fixed(int pin, u32 how)
{
  if (how == 2)
    return 256;
  if (how == 0)
    return pin == 1 ? 14 : pin == 3 ? -1 : pin >= 6 && pin <= 15 ? -1 : 256;
  if (how == 1)
    switch (pin) {
      case 12: return 9;
      case 13: return 10;
      case 14: return 8;
      case 15: return 11;
      case 5: return 68;
      case 18: return 63;
      case 19: return 64;
      case 23: return 65;
    }
  if (how == 4 && pin == 17)
    return 198;
  return -1;
}

/* The pin that an input inside the chip listens to: -1 for always low, -2 for always high. */
int heard_on(int n) const
{
  u32 how = get(GPIO + 0x130 + 4 * n);
  if (how >> 7 & 1)
    return (how & 63) == 0x38 ? -2 : (how & 63) >= 40 ? -1 : int(how & 63);
  return n == 14 ? 3 : n == 9 ? 12 : n == 64 ? 19 : n == 198 ? 16 : n == 17 ? 9 : -1;
}

int input(int n) const
{
  int pin = heard_on(n);
  return (pin == -2 || (pin >= 0 && (view() & inputs) >> pin & 1)) ^ (get(GPIO + 0x130 + 4 * n) >> 6 & 1);
}

/* The pin that puts a signal out, or -1. */
int put_on(int n) const
{
  for (int p = 0; p < 34; p++)
    if (PAD[p]) {
      u32 how = get(IOMUX + PAD[p]) >> 12 & 7;
      if (fixed(p, how) == 256 ? int(get(GPIO + 0x530 + 4 * p) & 0x1FF) == n : fixed(p, how) == n)
        return p;
    }
  return -1;
}

bool shown(int n) const
{
  int p = put_on(n);
  return p >= 0 && live >> p & 1;
}

void pins()
{
  u64 d = 0, h = 0, pu = 0, pd = 0, in = 0;
  u64 out = u64(get(GPIO + 4)) | u64(get(GPIO + 0x10)) << 32, enabled = u64(get(GPIO + 0x20)) | u64(get(GPIO + 0x2C)) << 32;
  for (int n = 0; n < 40; n++) {
    if (!PAD[n])
      continue;
    u64 bit = u64(1) << n;
    u32 m = get(IOMUX + PAD[n]);
    if (m >> 9 & 1)
      in |= bit;
    if (rtc_of[n] >= 0) {
      const RtcPad &p = RTC_PADS[rtc_of[n]];
      u32 x = get(RTCIO + p.reg);
      if (p.up >= 0)
        pu |= x >> p.up & 1 ? bit : 0, pd |= x >> p.down & 1 ? bit : 0;
      if (x >> p.mux & 1) {
        in &= ~bit;
        continue;
      }
    }
    else if (n < 34)
      pu |= m >> 8 & 1 ? bit : 0, pd |= m >> 7 & 1 ? bit : 0;
    if (n >= 34)
      continue;
    int sig = fixed(n, m >> 12 & 7);
    bool on = true, up_now, inverted = false, off = false;
    if (sig < 0)
      continue;
    if (sig == 256) {
      u32 o = get(GPIO + 0x530 + 4 * n);
      sig = o & 0x1FF, inverted = o >> 9 & 1, off = o >> 11 & 1;
      on = o >> 10 & 1 || sig == 256 ? (enabled >> n & 1) != 0 : !only_in(sig);
    }
    up_now = (sig == 256 ? (out >> n & 1) != 0 : signal(sig) != 0) != inverted;
    if (up_now && get(GPIO + 0x88 + 4 * n) >> 2 & 1)
      on = off;      /* open drain */
    if (on != off) {
      d |= bit;
      if (up_now)
        h |= bit;
    }
  }
  int a[2];
  for (int i = 0; i < 2; i++) {
    u32 x = get(RTCIO + 0x84 + 4 * i);
    a[i] = x >> 18 & 1 ? int(x >> 19 & 255) : -1;
  }
  pu &= ~pd;
  u64 touched = (d ^ driven) | (h ^ high) | (pu ^ up) | (pd ^ down);
  bool other = a[0] != analog[0] || a[1] != analog[1];
  if (!touched && !other && in == inputs)
    return;
  u64 was = view();
  driven = d, high = h, up = pu, down = pd, analog[0] = a[0], analog[1] = a[1];
  if (touched & live || other)
    why = PIN;
  u64 heard = inputs;
  inputs = in;
  noticed(was & heard, view(), false);
}

void noticed(u64 was, u64 now, bool gated = true)
{
  if (gated)
    was &= inputs;
  now &= inputs;
  u64 diff = was ^ now;
  for (u64 left = diff; left; left &= left - 1) {
    int n = 0;
    while (!(left >> n & 1))
      n++;
    u32 how = get(GPIO + 0x88 + 4 * n) >> 7 & 7, rose = now >> n & 1;
    if (how == 3 || (how == 1 && rose) || (how == 2 && !rose))
      status_bit(n);
  }
  if (diff)
    for (int u = 0; u < 3; u++) {
      int pin = heard_on(u == 0 ? 14 : u == 1 ? 17 : 198);
      if (pin >= 0 && live >> pin & 1 && diff >> pin & 1 && !(now >> pin & 1) && event[E_BIT + u] == NEVER && uart_on(u))
        uart[u].bit = uart[u].byte = 0, at(E_BIT + u, clock + bit_time(u) / 2);
    }
  if (diff)
    counted();
  held();
  if (event[E_WAKE] != NEVER || (get(RTC + 0x18) >> 31 && (light || !core[0].on)))
    woken_by_pin();
}

void status_bit(int n)
{
  u32 r = GPIO + (n < 32 ? 0x44 : 0x50);
  set(r, get(r) | 1u << (n & 31));
  source(S_GPIO, true);
  lines(core[0]), lines(core[1]);
}

/* A pin that asks for as long as it is high or low. */
void held()
{
  u64 now = view() & inputs;
  for (int n = 0; n < 40; n++) {
    u32 x = get(GPIO + 0x88 + 4 * n), how = x >> 7 & 7;
    if (how >= 4 && x >> 13 & 31 && (now >> n & 1) == (how == 5))
      status_bit(n);
  }
  if (sources[0] >> S_GPIO & 1 && !get(GPIO + 0x44) && !get(GPIO + 0x50))
    source(S_GPIO, false);
}

/* ---- timers and watchdogs */

u64 value(const Counter &t) const
{
  if (!t.on || light)
    return t.value;
  u64 n = (clock - t.since) / (u64(t.divide) * apb);
  return t.up ? t.value + n : t.value - n;
}

/* i: T0, T1 and LACT of the first group, then of the second. */
u32 timer_reg(int i) const { return GROUPS[i / 3] + (i % 3 == 2 ? 0x70 : 0x24 * (i % 3)); }

void alarm(int i)
{
  Counter &t = timer[i];
  u32 r = timer_reg(i), how = get(r), a = r + (i % 3 == 2 ? 0x14 : 0x10);
  if (!t.on || !(how >> 10 & 1) || light) {
    at(E_TIMER + i, NEVER);
    return;
  }
  u64 to = u64(get(a)) | u64(get(a + 4)) << 32, now = value(t), step = u64(t.divide) * apb;
  if (t.up ? now >= to : now <= to)
    at(E_TIMER + i, clock);
  else {
    u64 n = t.up ? to - t.value : t.value - to;
    at(E_TIMER + i, n > (NEVER - t.since) / step ? NEVER : t.since + n * step);
  }
}

void timer_int(int g)
{
  u32 on = get(GROUPS[g] + 0x9C) & get(GROUPS[g] + 0x98);
  for (int k = 0; k < 4; k++)      /* T0, T1, watchdog, LACT */
    source(S_TIMER + 4 * g + k, on >> k & 1);
}

void timer_done(int i)
{
  Counter &t = timer[i];
  int g = i / 3;
  u32 r = timer_reg(i), how = get(r);
  at(E_TIMER + i, NEVER);
  set(r, how & ~(1u << 10));
  if (how >> 29 & 1) {
    u32 l = r + (i % 3 == 2 ? 0x1C : 0x18);
    t.value = u64(get(l)) | u64(get(l + 4)) << 32, t.since = clock;
  }
  set(GROUPS[g] + 0x9C, get(GROUPS[g] + 0x9C) | 1u << (i % 3 == 2 ? 3 : i % 3));
  timer_int(g);
}

void timer_write(int i, u32 at_reg, u32 v)
{
  Counter &t = timer[i];
  u32 r = timer_reg(i), d = at_reg - r, l = i % 3 == 2 ? 4 : 0;
  if (d == 0) {
    t.value = value(t), t.since = clock;
    t.on = v >> 31, t.up = v >> 30 & 1, t.divide = v >> 13 & 0xFFFF;
    t.divide = t.divide ? t.divide : 65536;
    set(at_reg, v);
    alarm(i);
    return;
  }
  if (d == 0x0C + l) {
    u64 now = value(t);
    set(r + 4 + l, u32(now)), set(r + 8 + l, u32(now >> 32));
    return;
  }
  if (d == 0x20 + l) {
    t.value = u64(get(r + 0x18 + l)) | u64(get(r + 0x1C + l)) << 32, t.since = clock;
    alarm(i);
    return;
  }
  set(at_reg, v);
  if (d == 0x10 + l || d == 0x14 + l)
    alarm(i);
}

/* i: 0 and 1 for the groups, 2 for the low-power side's own. */
void feed(int i)
{
  u32 r = i < 2 ? GROUPS[i] + 0x48 : RTC + 0x8C, how = get(r);
  dog_stage[i] = 0;
  if (!(how >> 31))
    at(E_DOG + i, NEVER);
  else
    stage(i);
}

void stage(int i)
{
  u32 r = i < 2 ? GROUPS[i] + 0x48 : RTC + 0x8C, k = u32(dog_stage[i]);
  u64 beat = i < 2 ? u64(apb) * std::max(get(r + 4) >> 16, 1u) : SLOW;
  at(E_DOG + i, clock + std::max<u64>(u64(get(r + (i < 2 ? 8 : 4) + 4 * k)) * beat, 1));
}

void bites(int i)
{
  u32 r = i < 2 ? GROUPS[i] + 0x48 : RTC + 0x8C, how = get(r), k = u32(dog_stage[i]);
  u32 act = i < 2 ? how >> (29 - 2 * k) & 3 : how >> (28 - 3 * k) & 7;
  if (act == 1) {
    if (i < 2)
      set(GROUPS[i] + 0x9C, get(GROUPS[i] + 0x9C) | 4), timer_int(i);
    else
      set(RTC + 0x40, get(RTC + 0x40) | 8), rtc_int();
  }
  else if (act >= 2) {
    restart(act == 2 && i < 2 ? 0x0B : act == 2 ? 0x0D : i < 2 ? 7 + i : act == 3 ? 9 : 0x10);
    return;
  }
  dog_stage[i] = (dog_stage[i] + 1) & 3;
  stage(i);
}

/* ---- serial ports */

u64 bit_time(int u) const
{
  u32 d = get(UARTS[u] + 0x14), src = get(UARTS[u] + 0x20) >> 27 & 1 ? apb : u32(REF);
  return std::max<u64>(u64(src) * ((d & 0xFFFFF) * 16 + (d >> 20 & 15)) / 16, 1);
}

int frame(int u) const
{
  u32 how = get(UARTS[u] + 0x20), stop = how >> 4 & 3;
  return 1 + 5 + int(how >> 2 & 3) + int(how >> 1 & 1) + (stop > 1 ? 2 : 1);
}

bool uart_on(int u) const { return get(DPORT + 0xC0) >> (u == 0 ? 2 : u == 1 ? 5 : 23) & 1; }

void uart_int(int u)
{
  Uart &x = uart[u];
  u32 r = UARTS[u], how = get(r + 0x24), raw = get(r + 4);
  if (x.in_n && u32(x.in_n) >= (how & 127))
    raw |= 1;
  if (u32(x.out_n) <= (how >> 8 & 127))
    raw |= 2;
  if (raw != get(r + 4))
    set(r + 4, raw);
  source(S_UART + u, (raw & get(r + 0xC)) != 0);
}

void uart_send(int u)
{
  Uart &x = uart[u];
  if (x.shift >= 0 || !x.out_n)
    return;
  x.shift = x.out[x.out_at], x.out_at = (x.out_at + 1) & 127, x.out_n--;
  x.begun = clock, x.bits = 0;
  if (u == 0)
    said.push_back(u8(x.shift)), said_at.push_back(clock);
  bool on_pin = shown(u == 0 ? 14 : u == 1 ? 17 : 198);
  at(E_TX + u, clock + (on_pin ? 1 : frame(u)) * bit_time(u));
  if (on_pin)
    x.level = 0, pins();
}

void uart_sent(int u)
{
  Uart &x = uart[u];
  if (shown(u == 0 ? 14 : u == 1 ? 17 : 198) && x.level < 2) {
    u32 how = get(UARTS[u] + 0x20);
    int n = ++x.bits, data = 5 + int(how >> 2 & 3), whole = frame(u);
    if (n < whole) {
      int parity = 0;
      for (int i = 0; i < data; i++)
        parity ^= x.shift >> i & 1;
      x.level = n <= data ? x.shift >> (n - 1) & 1 : n == data + 1 && how & 2 ? parity ^ int(how & 1) : 1;
      at(E_TX + u, x.begun + u64(n + 1) * bit_time(u));
      pins();
      return;
    }
  }
  x.shift = -1, x.level = 1;
  at(E_TX + u, NEVER);
  if (x.out_n)
    uart_send(u);
  else
    set(UARTS[u] + 4, get(UARTS[u] + 4) | 1u << 14);
  uart_int(u);
}

void arrive(int u, int byte)
{
  Uart &x = uart[u];
  if (x.in_n >= 128)
    set(UARTS[u] + 4, get(UARTS[u] + 4) | 16);
  else
    x.in[(x.in_at + x.in_n++) & 127] = u8(byte);
  u32 how = get(UARTS[u] + 0x24);
  at(E_QUIET + u, how >> 31 ? clock + u64(how >> 24 & 127) * 8 * bit_time(u) : NEVER);
  uart_int(u);
}

/* A byte that comes in on a pin: its start bit is seen again at the middle, then each of the others. */
void uart_bit(int u)
{
  Uart &x = uart[u];
  int up_now = input(u == 0 ? 14 : u == 1 ? 17 : 198), data = 5 + int(get(UARTS[u] + 0x20) >> 2 & 3), last = frame(u) - 1;
  if (x.bit == 0 && up_now) {
    at(E_BIT + u, NEVER);
    return;
  }
  if (x.bit > 0 && x.bit <= data)
    x.byte |= up_now << (x.bit - 1);
  if (x.bit++ >= last) {
    at(E_BIT + u, NEVER);
    if (up_now)
      arrive(u, x.byte);
    return;
  }
  at(E_BIT + u, event[E_BIT + u] + bit_time(u));
}

u32 uart_read(int u, u32 d)
{
  Uart &x = uart[u];
  switch (d) {
    case 0: {
      u32 v = 0;
      if (x.in_n)
        v = x.in[x.in_at], x.in_at = (x.in_at + 1) & 127, x.in_n--;
      if (!x.in_n)
        at(E_QUIET + u, NEVER);
      return v;
    }
    case 8: return get(UARTS[u] + 4) & get(UARTS[u] + 0xC);
    case 0x1C: return u32(x.in_n & 255) | u32(input(u == 0 ? 14 : u == 1 ? 17 : 198)) << 15 | u32(x.out_n) << 16 | (x.shift >= 0 ? 2u << 24 : 0) | u32(x.level) << 31;
    case 0x60: return u32(x.in_at) << 2 | u32((x.in_at + x.in_n) & 127) << 13;
  }
  return get(UARTS[u] + d);
}

void uart_write(int u, u32 d, u32 v)
{
  Uart &x = uart[u];
  u32 r = UARTS[u];
  switch (d) {
    case 0:
      if (x.out_n < 128)
        x.out[(x.out_at + x.out_n++) & 127] = u8(v);
      uart_send(u);
      break;
    case 4: case 8: case 0x1C: return;
    case 0x10: set(r + 4, get(r + 4) & ~v); break;
    case 0x20:
      if (v >> 17 & 1)
        x.in_n = 0;
      if (v >> 18 & 1)
        x.out_n = 0;
      set(r + d, v);
      break;
    default: set(r + d, v);
  }
  uart_int(u);
}

/* ---- PWM */

u32 pwm_reg(int q) const { return LEDC + (q < 4 ? 0x140 + 8 * q : 0x160 + 8 * (q - 4)); }
u32 channel_reg(int k) const { return LEDC + (k < 8 ? 0x14 * k : 0xA0 + 0x14 * (k - 8)); }

/* How long a cycle takes, in 1/256 ticks. */
u64 cycle_of(int q) const
{
  u32 how = get(pwm_reg(q));
  u64 tick = !(how >> 25 & 1) ? REF : q < 4 || get(LEDC + 0x190) & 1 ? apb : RC8M;
  return (how >> 5 & 0x3FFFF) * tick << (how & 31);
}

u64 count_at_tick(int q, u32 n) const { return pwm[q].since + ((u64(n) * (cycle_of(q) >> (get(pwm_reg(q)) & 31)) + pwm[q].rest) >> 8); }

/* Whether anybody would notice the cycles going by. If not, they are only counted when asked for. */
bool pwm_matters(int q) const
{
  int first = q < 4 ? 0 : 8;
  if (get(LEDC + 0x188) >> q & 1)
    return true;
  for (int k = first; k < first + 8; k++) {
    if (int(get(channel_reg(k)) & 3) != (q & 3))
      continue;
    const Channel &c = channel[k];
    if (c.ask || c.steps || (c.on && shown(71 + k)))
      return true;
  }
  return false;
}

void pwm_plan(int q)
{
  Pwm &p = pwm[q];
  u32 how = get(pwm_reg(q));
  u64 whole = cycle_of(q);
  bool on = !(how >> 24 & 1) && !(how >> 23 & 1) && whole;
  if (!on) {
    p.on = false;
    at(E_LEDC + q, NEVER);
    for (int k = q < 4 ? 0 : 8, n = k + 8; k < n; k++)
      if (int(get(channel_reg(k)) & 3) == (q & 3)) {
        at(E_LEDC + 8 + k, NEVER);
        channel_level(k, 0);
      }
    return;
  }
  if (!p.on)
    p.on = true, p.since = clock, p.rest = 0;
  if (clock > p.since) {      /* whole cycles that went by unseen */
    u64 gone = (clock - p.since) << 8, n = gone >= p.rest ? (gone - p.rest) / whole : 0;
    if (n) {
      u64 x = n * whole + p.rest;
      p.since += x >> 8, p.rest = u32(x & 255);
    }
  }
  at(E_LEDC + q, pwm_matters(q) ? p.since + ((whole + p.rest) >> 8) : NEVER);
}

void channel_level(int k, u32 now)
{
  Channel &c = channel[k];
  u32 how = get(channel_reg(k)), top = c.duty >> 4;
  if (c.duty & 15 && (c.turn & 15) < (c.duty & 15))
    top++;
  int was = c.level;
  c.level = !(how >> 2 & 1) ? how >> 3 & 1 : now >= c.hpoint && now < c.hpoint + top;
  if (c.level != was)
    pins();
}

void channel_plan(int k, u32 now)
{
  Channel &c = channel[k];
  int q = (k < 8 ? 0 : 4) + int(get(channel_reg(k)) & 3);
  u32 top = (c.duty >> 4) + (c.duty & 15 && (c.turn & 15) < (c.duty & 15)), size = 1u << (get(pwm_reg(q)) & 31), next = 0;
  if (now < c.hpoint)
    next = c.hpoint;
  else if (now < c.hpoint + top)
    next = c.hpoint + top;
  at(E_LEDC + 8 + k, pwm[q].on && c.on && next && next < size && shown(71 + k) ? count_at_tick(q, next) : NEVER);
}

u32 pwm_count(int q) const
{
  u64 one = cycle_of(q) >> (get(pwm_reg(q)) & 31);
  return !pwm[q].on || !one ? 0 : u32(((clock - pwm[q].since) << 8) / one) & ((1u << (get(pwm_reg(q)) & 31)) - 1);
}

void channel_done(int k)
{
  Channel &c = channel[k];
  int q = (k < 8 ? 0 : 4) + int(get(channel_reg(k)) & 3);
  u32 top = (c.duty >> 4) + (c.duty & 15 && (c.turn & 15) < (c.duty & 15)), now = c.level || !top ? c.hpoint + top : c.hpoint;
  (void)q;
  channel_level(k, now);
  channel_plan(k, now);
}

/* A cycle ends: new settings start here, and a fade takes its next step. */
void pwm_turn(int q)
{
  Pwm &p = pwm[q];
  u64 x = cycle_of(q) + p.rest;
  p.since += x >> 8, p.rest = u32(x & 255);
  set(LEDC + 0x180, get(LEDC + 0x180) | 1u << q);
  int first = q < 4 ? 0 : 8;
  for (int k = first; k < first + 8; k++) {
    u32 r = channel_reg(k);
    Channel &c = channel[k];
    if (int(get(r) & 3) != (q & 3))
      continue;
    c.turn++;
    if (c.steps && --c.wait <= 0) {
      u32 how = get(r + 12), by = (how & 1023) << 4;
      c.duty = how >> 30 & 1 ? c.duty + by : c.duty - std::min(by, c.duty);
      c.wait = int(how >> 10 & 1023);
      if (!--c.steps)
        set(LEDC + 0x180, get(LEDC + 0x180) | 1u << (8 + k)), set(r + 12, get(r + 12) & 0x7FFFFFFF);
    }
    if (c.ask) {
      u32 how = get(r + 12);
      c.ask = false, c.on = true;
      c.duty = get(r + 8) & 0x1FFFFFF, c.hpoint = get(r + 4) & 0xFFFFF;
      c.steps = std::max(int(how >> 20 & 1023), 1), c.wait = std::max(int(how >> 10 & 1023), 1);
    }
    if (c.on)
      channel_level(k, 0), channel_plan(k, 0);
  }
  source(S_LEDC, (get(LEDC + 0x180) & get(LEDC + 0x188)) != 0);
  at(E_LEDC + q, pwm_matters(q) ? p.since + ((cycle_of(q) + p.rest) >> 8) : NEVER);
}

void ledc_write(u32 d, u32 v)
{
  if (d < 0x140) {
    int k = int(d < 0xA0 ? d / 0x14 : 8 + (d - 0xA0) / 0x14);
    u32 part = d < 0xA0 ? d % 0x14 : (d - 0xA0) % 0x14;
    set(LEDC + d, v & ~(part == 0 && k >= 8 ? 16u : 0));
    if (part == 12 && v >> 31)
      channel[k].ask = true;
    if (part == 0 || part == 12) {
      int q = (k < 8 ? 0 : 4) + int(get(channel_reg(k)) & 3);
      if (part == 0 && channel[k].on)
        channel_level(k, pwm_count(q)), channel_plan(k, pwm_count(q));
      else if (part == 0)
        channel_level(k, 0);
      pwm_plan(q);
    }
    return;
  }
  if (d < 0x180) {
    set(LEDC + d, d >= 0x160 ? v & ~(1u << 26) : v);
    if (!(d & 4)) {
      int q = int(d - 0x140) / 8;
      if (v >> 24 & 1)
        pwm[q].on = false;
      pwm_plan(q);
    }
    return;
  }
  if (d == 0x18C)
    set(LEDC + 0x180, get(LEDC + 0x180) & ~v);
  else if (d != 0x180 && d != 0x184)
    set(LEDC + d, v);
  source(S_LEDC, (get(LEDC + 0x180) & get(LEDC + 0x188)) != 0);
  if (d == 0x188 || d == 0x190)
    for (int q = 0; q < 8; q++)
      pwm_plan(q);
}

/* ---- pulse trains, such as those for coloured lights */

void rmt_int() { source(S_RMT, (get(RMT + 0xA0) & get(RMT + 0xA8)) != 0); }

void rmt_next(int k)
{
  Rmt &x = rmt[k];
  u32 how = get(RMT + 0x20 + 8 * k), more = get(RMT + 0x24 + 8 * k), size = 64 * std::max(how >> 24 & 15, 1u), item = 0, part = 0;
  u64 beat = u64(std::max(how & 255, 0u) ? how & 255 : 256) * (more >> 17 & 1 ? apb : u32(REF));
  if (x.on) {
    if (u32(x.item) >= size && get(RMT + 0xF0) >> 1 & 1)
      x.item = 0;
    item = u32(x.item) < size ? get(RMT + 0x800 + 4 * ((64 * k + x.item) & 511)) : 0;
    part = item >> 16 * x.half & 0xFFFF;
  }
  if (!(part & 0x7FFF)) {      /* a pulse of no length is the end */
    x.on = false, x.level = more >> 19 & 1 ? more >> 18 & 1 : 0;
    at(E_RMT + k, NEVER);
    set(RMT + 0xA0, get(RMT + 0xA0) | 1u << 3 * k);
    set(RMT + 0x24 + 8 * k, more & ~1u);
    rmt_int();
    pins();
    return;
  }
  x.level = part >> 15;
  at(E_RMT + k, clock + (part & 0x7FFF) * beat);
  if (x.half ^= 1; !x.half) {
    x.item++, x.sent++;
    u32 most = get(RMT + 0xD0 + 4 * k) & 511;
    if (most && u32(x.sent) >= most)
      x.sent = 0, set(RMT + 0xA0, get(RMT + 0xA0) | 1u << (24 + k)), rmt_int();
  }
  pins();
}

void rmt_write(u32 d, u32 v)
{
  if (d < 0x20) {      /* one word after another into its memory */
    int k = int(d / 4);
    set(RMT + 0x800 + 4 * ((64 * k + rmt[k].item++) & 511), v);
    return;
  }
  if (d == 0xAC)
    set(RMT + 0xA0, get(RMT + 0xA0) & ~v);
  else if (d != 0xA0 && d != 0xA4)
    set(RMT + d, v);
  if (d >= 0x20 && d < 0x60 && d & 4) {
    int k = int(d - 0x24) / 8;
    if (v & 8)
      rmt[k].item = rmt[k].half = rmt[k].sent = 0;
    if (v & 2)
      flag(M_RMT_IN);
    set(RMT + d, v & ~1u);
    if (v & 1) {
      if (get(RMT + 0x20 + 8 * k) >> 28 & 1 && shown(87 + k))
        flag(M_CARRIER);
      rmt[k].on = true, rmt[k].half = rmt[k].sent = 0;
      rmt_next(k);
    }
  }
  rmt_int();
}

/* ---- the pulse counter */

void counted()
{
  for (int u = 0; u < 8; u++) {
    static const int first[8] = {39, 43, 47, 51, 55, 71, 75, 79};      /* two inputs, then their two controls */
    u32 r = PCNT + 0xC * u, how = get(r);
    Pcnt &p = pcnt[u];
    int now[4];
    for (int i = 0; i < 4; i++)
      now[i] = input(first[u] + i);
    if (!(get(PCNT + 0xB0) >> 2 * u & 3) && how >> 16) {
      int was = p.count;
      for (int i = 0; i < 2; i++) {
        if (now[i] == p.was[i])
          continue;
        u32 mode = how >> (16 + 8 * i + (now[i] ? 2 : 0)) & 3, turn = how >> (20 + 8 * i + (now[2 + i] ? 0 : 2)) & 3;
        int by = mode == 1 ? 1 : mode == 2 ? -1 : 0;
        p.count += turn == 1 ? -by : turn >= 2 ? 0 : by;
      }
      if (p.count != was)
        reached(u, how);
    }
    std::memcpy(p.was, now, sizeof(now));
  }
}

void reached(int u, u32 how)
{
  u32 r = PCNT + 0xC * u, st = 0;
  int n = pcnt[u].count, hi = sext(get(r + 8), 16), lo = sext(get(r + 8) >> 16, 16), a = sext(get(r + 4), 16), b = sext(get(r + 4) >> 16, 16);
  if (how >> 14 & 1 && n == a)
    st |= 1u << 3;
  if (how >> 15 & 1 && n == b)
    st |= 1u << 2;
  if (how >> 11 & 1 && n == 0)
    st |= 1u << 6;
  if ((hi && n >= hi) || (lo && n <= lo)) {
    if (how >> (n > 0 ? 12 : 13) & 1)
      st |= n > 0 ? 1u << 5 : 1u << 4;
    pcnt[u].count = 0;
  }
  if (st) {
    set(PCNT + 0x90 + 4 * u, st), set(PCNT + 0x80, get(PCNT + 0x80) | 1u << u);
    source(S_PCNT, (get(PCNT + 0x80) & get(PCNT + 0x88)) != 0);
  }
}

/* ---- I2C as the master */

void i2c_int(int i) { source(S_I2C + i, (get(I2CS[i] + 0x20) & get(I2CS[i] + 0x28)) != 0); }

void i2c_raise(int i, u32 what)
{
  I2c &x = i2c[i];
  u32 r = I2CS[i], how = get(r + 0x18), raw = get(r + 0x20) | what;
  if (u32(x.out_n) <= (how >> 5 & 31))
    raw |= 2;
  if (u32(x.in_n) > (how & 31))
    raw |= 1;
  set(r + 0x20, raw);
  i2c_int(i);
}

u64 i2c_bit(int i) const { return u64(std::max((get(I2CS[i]) & 0x3FFF) + (get(I2CS[i] + 0x38) & 0x3FFF), 2u)) * apb; }

void i2c_start(int i)
{
  I2c &x = i2c[i];
  int lines_of[2] = {put_on(i ? 95 : 29), put_on(i ? 96 : 30)};
  for (int p : lines_of)
    if (p >= 0 && live >> p & 1 && !(view() >> p & 1)) {      /* a line that nothing pulls up looks busy for ever */
      i2c_raise(i, 1u << 8);
      return;
    }
  x.on = true, x.command = x.byte = 0;
  at(E_I2C + i, clock + i2c_bit(i));
}

void i2c_next(int i)
{
  I2c &x = i2c[i];
  u32 r = I2CS[i], how = get(r + 0x58 + 4 * x.command), kind = how >> 11 & 7;
  u64 bit = i2c_bit(i);
  auto done = [&] {
    set(r + 0x58 + 4 * x.command, how | 1u << 31);
    x.command++, x.byte = 0;
    at(E_I2C + i, clock + (x.command < 16 ? bit : 0));
    if (x.command >= 16)
      x.on = false, at(E_I2C + i, NEVER);
  };
  Slave *to = x.slave >= 0 ? &slaves[x.slave] : nullptr;
  if (kind == 0) {
    x.addressed = false, x.slave = -1;
    done();
  }
  else if (kind == 1) {
    if (u32(x.byte) >= (how & 255)) {
      done();
      return;
    }
    if (!x.out_n) {      /* nothing to send yet: it holds the clock line */
      at(E_I2C + i, clock + bit);
      i2c_raise(i, 0);
      return;
    }
    u8 b = x.out[x.out_at];
    if (!x.addressed) {
      int sda = put_on(i ? 96 : 30), scl = put_on(i ? 95 : 29);
      x.slave = -1;
      for (size_t k = 0; k < slaves.size(); k++)
        if (slaves[k].address == b >> 1 && slaves[k].sda == sda && slaves[k].scl == scl)
          x.slave = int(k);
      if (x.slave >= 0 && !x.known) {
        asked = b >> 1, why = BUS, hold = true;
        return;
      }
      if (x.slave < 0)
        unheard = b >> 1;
      to = x.slave >= 0 ? &slaves[x.slave] : nullptr;
      x.known = false, x.addressed = true, x.reading = b & 1, x.wrote = 0;
    }
    else if (to && !to->plain) {
      if (x.wrote++)
        to->reg[to->pointer++ & 255] = b, to->written++;
      else
        to->pointer = b;
    }
    x.out_at = (x.out_at + 1) & 31, x.out_n--, x.byte++;
    set(r + 8, (get(r + 8) & ~1u) | (to ? 0 : 1));
    if (!to && how >> 8 & 1 && !(how >> 9 & 1)) {
      x.on = false;
      at(E_I2C + i, NEVER);
      i2c_raise(i, 1u << 10);
      return;
    }
    at(E_I2C + i, clock + 9 * bit);
    i2c_raise(i, 1u << 6);
  }
  else if (kind == 2) {
    if (u32(x.byte) >= (how & 255)) {
      done();
      return;
    }
    if (x.in_n >= 32) {
      at(E_I2C + i, clock + bit);
      i2c_raise(i, 0);
      return;
    }
    x.in[(x.in_at + x.in_n++) & 31] = to ? to->reg[to->pointer++ & 255] : 0xFF;
    x.byte++;
    at(E_I2C + i, clock + 9 * bit);
    i2c_raise(i, 0);
  }
  else {
    set(r + 0x58 + 4 * x.command, how | 1u << 31);
    x.on = false;
    at(E_I2C + i, NEVER);
    if (kind == 3)
      x.addressed = false;
    i2c_raise(i, kind == 3 ? 1u << 7 : 1u << 3);
  }
}

u32 i2c_read(int i, u32 d)
{
  I2c &x = i2c[i];
  if (d == 0x1C) {
    u32 v = x.in[x.in_at];
    if (x.in_n)
      x.in_at = (x.in_at + 1) & 31, x.in_n--;
    return v;
  }
  if (d == 8)
    return (get(I2CS[i] + 8) & 1) | (x.on ? 16 : 0) | u32(x.in_n) << 8 | u32(x.out_n) << 18;
  if (d == 0x2C)
    return get(I2CS[i] + 0x20) & get(I2CS[i] + 0x28);
  return get(I2CS[i] + d);
}

void i2c_write(int i, u32 d, u32 v)
{
  I2c &x = i2c[i];
  u32 r = I2CS[i];
  if (d == 0x1C || d >= 0x100) {
    if (x.out_n < 32)
      x.out[(x.out_at + x.out_n++) & 31] = u8(v);
    return;
  }
  if (d == 0x24)
    set(r + 0x20, get(r + 0x20) & ~v);
  else if (d != 0x20 && d != 0x2C && d != 8)
    set(r + d, v);
  if (d == 0x18) {
    if (v >> 13 & 1)
      x.out_n = 0;
    if (v >> 12 & 1)
      x.in_n = 0;
  }
  if (d == 4) {
    set(r + d, v & ~32u);
    if (v >> 5 & 1)
      i2c_start(i);
  }
  i2c_raise(i, 0);
}

/* ---- SPI. The first one talks to the flash memory, the other two to pins. */

static u32 flip(u32 x) { return (x >> 24) | (x >> 8 & 0xFF00) | (x << 8 & 0xFF0000) | x << 24; }

/* What a flash chip of 4 MB answers. */
void flash_does(u32 what, u32 to, const std::vector<u8> &out, u8 *in, size_t n)
{
  to &= FLASH_SIZE - 1;
  auto erase = [&](u32 size, double ms) {
    if (!may_write)
      return;
    for (u32 k = to & ~(size - 1), end = k + size; k < end; k += PAGE)
      touch(FLASH + k);
    std::memset(&mem[FLASH + (to & ~(size - 1))], 0xFF, size);
    may_write = false, flash_busy = clock + u64(ms * HZ / 1000);
  };
  auto say = [&](std::initializer_list<int> b) {
    size_t k = 0;
    for (int x : b)
      if (k < n)
        in[k++] = u8(x);
  };
  u8 st = u8(status[0] | (clock < flash_busy ? 1 : 0) | (may_write ? 2 : 0));
  switch (what) {
    case 0x9F: say({0xC8, 0x40, 0x16}); break;
    case 0x90: case 0xAB: say({0x15, 0xC8, 0x15}); break;
    case 0x05: std::memset(in, st, n); break;
    case 0x35: std::memset(in, status[1], n); break;
    case 0x15: std::memset(in, status[2], n); break;
    case 0x01:
      for (size_t k = 0; k < out.size() && k < 2; k++)
        status[k] = k ? out[k] : out[k] & 0xFC;
      may_write = false;
      break;
    case 0x31: status[1] = out.empty() ? status[1] : out[0]; may_write = false; break;
    case 0x11: status[2] = out.empty() ? status[2] : out[0]; may_write = false; break;
    case 0x06: may_write = true; break;
    case 0x04: may_write = false; break;
    case 0x03: case 0x0B: case 0x3B: case 0xBB: case 0x6B: case 0xEB:
      for (size_t k = 0; k < n; k++)
        in[k] = mem[FLASH + ((to + k) & (FLASH_SIZE - 1))];
      break;
    case 0x02:
      if (!may_write)
        break;
      touch(FLASH + to);
      for (size_t k = 0; k < out.size(); k++)
        mem[FLASH + (to & ~255u) + ((to + k) & 255)] &= out[k];
      may_write = false, flash_busy = clock + u64(.0004 * HZ);
      break;
    case 0x20: erase(4096, 45); break;
    case 0x52: erase(32768, 150); break;
    case 0xD8: erase(65536, 250); break;
    case 0x4B: std::memset(in, 0x5A, n); break;
  }
}

u64 spi_bit(int i) const
{
  u32 k = get(SPIS[i] + 0x18);
  return k >> 31 ? apb : u64(apb) * ((k >> 18 & 0x1FFF) + 1) * ((k >> 12 & 63) + 1);
}

std::vector<u8> spi_words(int i, size_t n, bool second) const
{
  std::vector<u8> b(n);
  for (size_t k = 0; k < n && k < 64; k++)
    b[k] = mem[REGS + SPIS[i] + 0x80 + ((k + (second ? 32 : 0)) & 63)];
  return b;
}

/* Bytes that are fetched from memory by themselves, from a chain of descriptions of where they are. */
std::vector<u8> spi_from_memory(int i, size_t n)
{
  std::vector<u8> b;
  u32 d = 0x3FF00000 | (get(SPIS[i] + 0x104) & 0xFFFFF);
  while (b.size() < n && d - 0x3FFAE000 < DRAM_SIZE - 12) {
    u32 w[3];
    std::memcpy(w, &mem[d - 0x3FFAE000], 12);
    for (u32 k = 0; k < (w[0] >> 12 & 4095) && b.size() < n; k++)
      b.push_back(w[1] + k - 0x3FFAE000 < DRAM_SIZE ? mem[w[1] + k - 0x3FFAE000] : 0);
    if (w[0] >> 30 & 1)
      break;
    d = w[2];
  }
  b.resize(n);
  return b;
}

void spi_to_memory(int i, const std::vector<u8> &b)
{
  u32 d = 0x3FF00000 | (get(SPIS[i] + 0x108) & 0xFFFFF);
  size_t at_byte = 0;
  while (at_byte < b.size() && d - 0x3FFAE000 < DRAM_SIZE - 12) {
    u32 w[3], n = 0;
    std::memcpy(w, &mem[d - 0x3FFAE000], 12);
    for (; n < (w[0] & 4095) && at_byte < b.size(); n++, at_byte++)
      if (u32 a = w[1] + n - 0x3FFAE000; a < DRAM_SIZE)
        touch(a), mem[a] = b[at_byte];
    w[0] = (w[0] & 0x3F000FFF) | n << 12 | (at_byte >= b.size() ? 1u << 30 : 0);
    touch(d - 0x3FFAE000), touch(d - 0x3FFAE000 + 3);
    std::memcpy(&mem[d - 0x3FFAE000], w, 4);
    d = w[2];
  }
}

void spi_start(int i, u32 v)
{
  u32 r = SPIS[i], how = get(r + 0x1C), one = get(r + 0x20), two = get(r + 0x24);
  size_t out_n = how >> 27 & 1 ? (get(r + 0x28) & 0xFFFFFF) + 1 : 0, in_n = how >> 28 & 1 ? (get(r + 0x2C) & 0xFFFFFF) + 1 : 0;
  size_t cmd_n = how >> 31 ? (two >> 28) + 1 : 0, to_n = how >> 30 & 1 ? (one >> 26) + 1 : 0, idle_n = how >> 29 & 1 ? (one & 255) + 1 : 0;
  Spi &x = spi[i];
  if (i == 0) {
    u32 to = get(r + 4), what = 0;
    std::vector<u8> out, in(64, 0);
    size_t n = 0;
    u64 clocks = 40;
    if (v >> 18 & 1) {
      what = two & 255;
      if (to_n && to_n <= 32)
        to >>= what ? 8 : 32 - to_n;      /* the address is the first 24 bits; what a fast read sends after it isn't part of it */
      out = spi_words(0, (out_n + 7) / 8, how >> 25 & 1), n = std::min<size_t>((in_n + 7) / 8, 64);
      u32 c = get(r + 8), wires = how >> 13 & 5 || c >> 20 & 17 ? 4 : how >> 12 & 5 || c >> 14 & 1 || c >> 23 & 1 ? 2 : 1;
      clocks = cmd_n + to_n + idle_n + (out_n + in_n) / wires;
    }
    else {
      static const struct { int bit; u32 what; } plain[] = {{31, 3}, {30, 6}, {29, 4}, {28, 0x9F}, {27, 5}, {26, 1}, {25, 2}, {24, 0x20}, {23, 0xD8}, {22, 0xC7}, {20, 0xAB}};
      for (auto &p : plain)
        if (v >> p.bit & 1)
          what = p.what;
      if (what == 2)
        out = spi_words(0, to >> 24, false), to &= 0xFFFFFF;
      if (what == 1) {
        u32 s = get(r + 0x10);
        out = {u8(s), u8(s >> 8)};
        if (!(get(r + 8) >> 22 & 1))
          out.pop_back();
      }
      n = what == 3 ? 64 : what == 5 ? 1 : what == 0x9F ? 3 : 0;
      clocks += 8 * (out.size() + n);
    }
    flash_does(what, to, out, in.data(), n);
    if (what == 5 && !(v >> 18 & 1))
      set(r + 0x10, (get(r + 0x10) & ~255u) | in[0]);
    else if (n) {
      u32 w = how >> 24 & 1 && v >> 18 & 1 ? 32 : 0;
      touch(REGS + r + 0x80);
      std::memcpy(&mem[REGS + r + 0x80 + w], in.data(), std::min<size_t>(n, 64 - w));
    }
    set(r, v);
    at(E_SPI, clock + clocks * spi_bit(0));
    return;
  }
  bool from_memory = get(r + 0x104) >> 29 & 1;
  if (get(r + 0x38) >> 30 & 1)
    flag(M_SPI_SLAVE);
  std::vector<u8> out = from_memory ? spi_from_memory(i, (out_n + 7) / 8) : spi_words(i, (out_n + 7) / 8, how >> 25 & 1);
  bool last_first = get(r + 8) >> 26 & 1, both = how & 1;
  x.bits.clear(), x.read.clear();
  for (size_t k = 0; k < cmd_n; k++)
    x.bits.push_back(two >> (last_first ? k : (k & 8) + 7 - (k & 7)) & 1);
  for (size_t k = 0; k < to_n && k < 32; k++)
    x.bits.push_back(get(r + 4) >> (31 - k) & 1);
  x.bits.insert(x.bits.end(), idle_n, 2);
  size_t begin = x.bits.size();
  for (size_t k = 0; k < out_n; k++)
    x.bits.push_back(out[k / 8] >> (last_first ? k & 7 : 7 - (k & 7)) & 1);
  if (!both)
    begin = x.bits.size();
  if (x.bits.size() < begin + in_n)
    x.bits.resize(begin + in_n, 2);
  for (size_t k = begin; k < begin + in_n; k++)
    x.bits[k] |= 4;
  x.busy = true, x.at = 0, x.half = 0;
  set(r, v);
  bool seen = shown(i == 1 ? 8 : 63) || shown(i == 1 ? 10 : 65) || (in_n && heard_on(i == 1 ? 9 : 64) >= 0 && live >> heard_on(i == 1 ? 9 : 64) & 1);
  for (int k : {0, 1, 2})
    seen |= shown(i == 1 ? (k ? 60 + k : 11) : 68 + k);
  if (!seen) {
    x.read.assign(in_n, u8(input(i == 1 ? 9 : 64)));
    x.half = -1;
    at(E_SPI + i, clock + x.bits.size() * spi_bit(i));
    return;
  }
  x.cs = 0, x.clock = get(r + 0x34) >> 29 & 1;
  if (!(x.clock ^ (how >> 7 & 1)) && !x.bits.empty() && !(x.bits[0] & 2))
    x.data = x.bits[0] & 1;
  at(E_SPI + i, clock + std::max<u64>(spi_bit(i) / 2, 1));
  pins();
}

void spi_next(int i)
{
  Spi &x = spi[i];
  u32 r = SPIS[i];
  if (i && x.half >= 0 && x.at < x.bits.size()) {
    u32 idle = get(r + 0x34) >> 29 & 1;
    bool late = idle ^ (get(r + 0x1C) >> 7 & 1), leading = !x.half;
    if (leading != late && x.bits[x.at] & 4)
      x.read.push_back(u8(input(i == 1 ? 9 : 64)));
    x.clock = leading ? !idle : idle;
    if (x.half ^= 1; !x.half)
      x.at++;
    if (leading == late && x.at < x.bits.size() && !(x.bits[x.at] & 2))
      x.data = x.bits[x.at] & 1;
    at(E_SPI + i, clock + std::max<u64>(spi_bit(i) / 2, 1));
    pins();
    return;
  }
  at(E_SPI + i, NEVER);
  set(r, get(r) & 0xFFFF);
  set(r + 0x38, get(r + 0x38) | 16);
  if (i) {
    std::vector<u8> in((x.read.size() + 7) / 8, 0);
    bool last_first = get(r + 8) >> 25 & 1;
    for (size_t k = 0; k < x.read.size(); k++)
      in[k / 8] |= u8(x.read[k] << (last_first ? k & 7 : 7 - (k & 7)));
    if (!in.empty() && get(r + 0x108) >> 29 & 1)
      spi_to_memory(i, in);
    else if (!in.empty()) {
      u32 w = get(r + 0x1C) >> 24 & 1 ? 32 : 0;
      touch(REGS + r + 0x80);
      std::memcpy(&mem[REGS + r + 0x80 + w], in.data(), std::min<size_t>(in.size(), 64 - w));
    }
    if (get(r + 0x104) >> 29 & 1)
      set(r + 0x104, get(r + 0x104) & ~(1u << 29)), set(r + 0x114, get(r + 0x114) | 0x1C0);
    if (get(r + 0x108) >> 29 & 1)
      set(r + 0x108, get(r + 0x108) & ~(1u << 29)), set(r + 0x114, get(r + 0x114) | 0x28);
    x.busy = false, x.cs = 1;
    pins();
  }
  spi_int(i);
}

void spi_int(int i)
{
  u32 x = get(SPIS[i] + 0x38);
  source(S_SPI1 + i, x >> 4 & 1 && x >> 9 & 1);
  source(52 + i, (get(SPIS[i] + 0x114) & get(SPIS[i] + 0x110)) != 0);
}

/* ---- analog in and out */

/* unit 0 is ADC1, 1 is ADC2. The program starts a reading, and the circuit is asked for the voltage. */
void convert(int unit)
{
  u32 how = get(SENS + (unit ? 0x94 : 0x54)), pads = how >> 19 & 0xFFF;
  Adc &x = adc[unit];
  x.channel = 0, x.known = false;
  while (x.channel < 11 && !(pads >> x.channel & 1))
    x.channel++;
  at(E_ADC + unit, clock);
}

/* What the converter makes of a voltage. It follows Espressif's own correction the other way round, for a chip whose reference is
 * exactly 1.1 V: nothing below about 0.1 V, and a bend above 2.9 V on the widest range. */
static int reading(double volts, int range)
{
  static const double scale[4] = {57431, 76236, 105481, 196602}, off[4] = {75, 78, 107, 142};
  static const double low[20] = {2240, 2297, 2352, 2405, 2457, 2512, 2564, 2616, 2664, 2709, 2754, 2795, 2832, 2868, 2903, 2937, 2969, 3000, 3030, 3060};
  static const double tall[20] = {2667, 2706, 2745, 2780, 2813, 2844, 2873, 2901, 2928, 2956, 2982, 3006, 3032, 3059, 3084, 3110, 3135, 3160, 3184, 3209};
  double by = 1100 * scale[range] / 4096 / 65536, mv = volts * 1000;
  auto forward = [&](int raw) {
    double straight = by * raw + off[range];
    if (range < 3 || raw < 2880)
      return straight;
    int k = std::min((raw - 2880) / 64, 18);
    double part = double(raw - 2880 - 64 * k) / 64, share = (1100. - 1000) / 200;
    double bent = (low[k] + (low[k + 1] - low[k]) * part) * (1 - share) + (tall[k] + (tall[k + 1] - tall[k]) * part) * share;
    return raw >= 3008 ? bent : straight + (bent - straight) * (raw - 2880) / 128;
  };
  int a = 0, b = 4095;
  if (mv <= forward(0))
    return 0;
  while (a < b) {
    int m = (a + b + 1) / 2;
    if (forward(m) <= mv + 1e-9)
      a = m;
    else
      b = m - 1;
  }
  return a;
}

void measured(double volts)
{
  int unit = asked >> 8 & 1;
  Adc &x = adc[unit];
  x.known = true;
  x.value = reading(volts, asked >> 12 & 3);
}

void converted(int unit)
{
  Adc &x = adc[unit];
  u32 r = SENS + (unit ? 0x94 : 0x54);
  static const u64 takes = 10 * HZ / 1000000;
  if (get(r) >> 17 & 1 && !(get(r) >> 16 & 1) && !x.known) {
    int n = unit ? 10 : 8, pin = x.channel < n ? (unit ? ADC2 : ADC1)[x.channel] : 255;
    asked = pin | unit << 8 | int(get(SENS + (unit ? 0x38 : 0x34)) >> 2 * x.channel & 3) << 12;
    why = VOLTS, hold = true;
    return;
  }
  if (event[E_ADC + unit] != NEVER && x.known && x.channel >= 0) {
    x.channel = -1;
    at(E_ADC + unit, clock + takes);
    return;
  }
  u32 fine = get(SENS + 0x2C) >> (unit ? 2 : 0) & 3, inverted = get(SENS + (unit ? 0x90 : 0)) >> (unit ? 29 : 28) & 1;
  u32 v = u32(inverted ? x.value : 4095 - x.value) >> (3 - fine);
  at(E_ADC + unit, NEVER);
  set(r, (get(r) & ~0xFFFFu) | 1u << 16 | v);
}

/* ---- the low-power side: its clock, sleeping and starting again */

void rtc_int() { source(S_RTC, (get(RTC + 0x40) & get(RTC + 0x3C)) != 0); }

void sleep()
{
  u32 wakes = get(RTC + 0x38) >> 11 & 0x7FF;
  bool deep = get(RTC + 0x84) >> 31;
  if (wakes & ~0xFu)
    flag(M_SLEEP);
  u64 to = NEVER;
  if (wakes & 8)
    to = std::max((u64(get(RTC + 8) & 0xFFFF) << 32 | get(RTC + 4)) * SLOW, clock + 1);
  if (deep) {
    for (Core &c : core)
      c.on = false;
    for (int e = 0; e < EVENTS; e++)
      if (e != E_EDGE)
        event[e] = NEVER;
    for (int n = 0; n < 40; n++)
      if (PAD[n])
        set(IOMUX + PAD[n], 1u << 9 | 2u << 12);
    set(GPIO + 0x20, 0), set(GPIO + 0x2C, 0);
    for (int n = 0; n < 40; n++)
      set(GPIO + 0x530 + 4 * n, 0x100);
    pins();
  }
  else {
    for (Counter &t : timer)
      t.value = value(t);
    for (Core &c : core)
      c.count0 = count(c), c.count_at = c.time;
    light = true;
    for (int e = 0; e < E_DOG + 3; e++)
      event[e] = NEVER;
  }
  at(E_WAKE, to);
  plan();
  woken_by_pin();
}

void woken_by_pin()
{
  if (!light && core[0].on)
    return;
  u32 wakes = get(RTC + 0x38) >> 11 & 0x7FF, conf = get(RTC + 0x60);
  auto up_now = [&](int channel_number) { return (view() >> RTC_PADS[channel_number].pin & 1) != 0; };
  if (wakes & 1) {
    u32 n = get(RTCIO + 0xBC) >> 27;
    if (n < 18 && up_now(int(n)) == (conf >> 30 & 1))
      return wake(1);
  }
  if (wakes & 2) {
    u32 which = get(RTC + 0xCC) & 0x3FFFF, now = 0;
    for (int n = 0; n < 18; n++)
      now |= u32(up_now(n)) << n;
    if (which && (conf >> 31 ? (now & which) != 0 : !(now & which))) {
      set(RTC + 0xD0, now & which);
      return wake(2);
    }
  }
  if (wakes & 4 && light) {
    u64 now = view();
    for (int n = 0; n < 40; n++) {
      u32 x = get(GPIO + 0x88 + 4 * n);
      if (x >> 10 & 1 && ((x >> 7 & 7) == 5 ? now >> n & 1 : (x >> 7 & 7) == 4 && !(now >> n & 1)))
        return wake(4);
    }
  }
}

void wake(u32 cause_bit)
{
  at(E_WAKE, NEVER);
  set(RTC + 0x38, (get(RTC + 0x38) & ~0x7FFu) | cause_bit);
  set(RTC + 0x18, get(RTC + 0x18) & 0x7FFFFFFF);
  set(RTC + 0x40, get(RTC + 0x40) | 1);
  if (!light) {
    restart(5);
    return;
  }
  light = false;
  for (Counter &t : timer)
    t.since = clock;
  for (Core &c : core) {
    c.time = std::max(c.time, clock), c.count_at = c.time;
    for (int i = 0; i < 3; i++)
      compare(c, i);
  }
  for (int i = 0; i < 6; i++)
    alarm(i);
  for (int i = 0; i < 3; i++)
    feed(i);
  rtc_int();
}

void begin(Core &c, u32 time_to = 0)
{
  u64 now = std::max(clock, c.time);
  int id = &c == &core[1];
  std::memset(&c, 0, sizeof(c));
  c.id = id, c.time = c.count_at = now + time_to, c.hot = -1;
  c.pc = 0x40000400, c.ps = 0x1F, c.start = 1, c.sr[VECBASE] = 0x40000000, c.sr[99] = 0x28;
  for (int i = 0; i < 3; i++)
    at(E_COMPARE + 3 * id + i, NEVER);
  window(c);
  c.on = true;
}

void power_on()
{
  std::memset(&mem[0], 0, FLASH);
  cause[0] = cause[1] = 1;
  fresh();
}

/* Everything goes back to how it is after a reset, except what the low-power side remembers. */
void fresh()
{
  u32 kept_rtc[0x140 / 4];
  bool cold = cause[0] == 1;
  for (u32 k = 0; k < 0x140; k += 4)
    kept_rtc[k / 4] = get(RTC + k);
  for (u32 k = REGS; k < REGS + REGS_SIZE; k += PAGE)
    touch(k);
  std::memset(&mem[REGS], 0, REGS_SIZE);
  std::fill(event, event + EVENTS, NEVER);
  event[E_EDGE] = edges.empty() ? NEVER : edges.front().at;
  event[E_RX] = uart[0].heard.empty() ? NEVER : clock + HZ / 11520;
  sources[0] = sources[1] = sources[2] = 0;
  light = false;
  for (Counter &t : timer)
    t = Counter();
  for (Uart &u : uart) {
    std::deque<u8> waits = u.heard;
    u = Uart();
    u.heard = waits;
  }
  for (Pwm &p : pwm)
    p = Pwm();
  for (Channel &c : channel)
    c = Channel();
  for (Spi &x : spi)
    x = Spi();
  for (Rmt &x : rmt)
    x = Rmt();
  for (I2c &x : i2c)
    x = I2c();
  for (Pcnt &x : pcnt)
    x = Pcnt();
  adc[0] = adc[1] = Adc();
  may_write = false;
  if (!cold)
    for (u32 k : {0x4C, 0x50, 0x54, 0x58, 0xB0, 0xB4, 0xB8, 0xBC, 0x38, 0xD0, 0x4, 0x8})
      set(RTC + k, kept_rtc[k / 4]);

  set(DPORT + 0x2C, 1), set(DPORT + 0xC0, 0xF9C1E06F), set(DPORT + 0xCC, 0xFFFCE030);
  set(DPORT + 0x40, 0x10), set(DPORT + 0x58, 0x10), set(DPORT + 0xFFC, 0x1605190);
  for (int c = 0; c < 2; c++) {
    for (int n = 0; n < SOURCES; n++)
      set(DPORT + (c ? 0x218 : 0x104) + 4 * n, 16);
    for (int n = 0; n < 384; n++)
      set(MMU + 0x2000 * c + 4 * n, 0x100);
  }
  for (int n = 0; n < 40; n++) {
    set(GPIO + 0x530 + 4 * n, 0x100);
    if (PAD[n])
      set(IOMUX + PAD[n], 1u << 9 | 2u << 10 | (n == 1 || n == 3 || n == 5 ? 1u << 8 : 0));
  }
  for (int n : {0, 14, 15})
    set(RTCIO + RTC_PADS[rtc_of[n]].reg, 1u << 27);
  for (int n : {2, 4, 12, 13})
    set(RTCIO + RTC_PADS[rtc_of[n]].reg, 1u << 28);
  for (u32 r : UARTS)
    set(r + 0x14, 0x2B6), set(r + 0x20, 0x0800001C), set(r + 0x24, 0x6060), set(r + 0x78, 0x15122500);
  for (u32 r : {SPI1, SPI0, SPI2, SPI3})
    set(r + 8, 0x208000), set(r + 0x18, 0x80003043), set(r + 0x1C, 0x80000040), set(r + 0x20, 0x5C000007), set(r + 0x24, 0x70000000);
  for (u32 r : GROUPS) {
    for (u32 k : {0x00, 0x24})
      set(r + k, 0x60002000);
    set(r + 0x48, 0x4C000), set(r + 0x4C, 1u << 16), set(r + 0x64, 0x50D83AA1), set(r + 0x68, 0x12000), set(r + 0x70, 0x60002300);
  }
  for (int k = 0; k < 8; k++)
    set(RMT + 0x20 + 8 * k, 0x31100002), set(RMT + 0x24 + 8 * k, 0xF20), set(RMT + 0xD0 + 4 * k, 128);
  for (int u = 0; u < 8; u++)
    set(PCNT + 0xC * u, 0x3C10);
  set(PCNT + 0xB0, 0x5555);
  for (int i = 0; i < 2; i++)
    set(I2CS[i] + 0x18, 0x15556 & 0x3FFF);
  set(RTC, 0x1C492000 | (cold ? 0 : kept_rtc[0] & 0)), set(RTC + 0x70, 0x2210), set(RTC + 0x8C, 0x4C80), set(RTC + 0x90, 128000), set(RTC + 0xA4, 0x50D83AA1), set(RTC + 0x13C, 0x1604280);
  set(RTC + 0x34, u32(cause[0]) | u32(cause[1]) << 6 | 3u << 12);
  set(SENS + 0x2C, 0xF), set(SENS, 7u << 16), set(SENS + 0x90, 7u << 16);
  set(SYSCON, 1), set(SYSCON + 0x7C, 0x16042000 | 0x80000000);

  /* What is burnt into it: a made-up address, that it is the third revision of the chip, and that its analog reference is 1.1 V. */
  static const u8 address[6] = {0x24, 0x0A, 0xC4, 0x00, 0x00, 0x01};
  u8 sum = 0;
  for (u8 b : address) {
    sum ^= b;
    for (int k = 0; k < 8; k++)
      sum = u8(sum >> 1 ^ (sum & 1 ? 0x8C : 0));
  }
  set(EFUSE + 4, u32(address[2]) << 24 | u32(address[3]) << 16 | u32(address[4]) << 8 | address[5]);
  set(EFUSE + 8, u32(sum) << 16 | u32(address[0]) << 8 | address[1]);
  set(EFUSE + 0x10, 1u << 12), set(EFUSE + 0xC, 1u << 15 | 1u << 13 | 1u << 9), set(EFUSE + 0x14, 1u << 20), set(EFUSE + 0x1FC, 0x16042600);

  cpu = apb = u32(XTAL);
  pins();
  u64 now = view();
  int pin[6] = {5, 15, 4, 2, 0, 12};
  u32 strap = 0;
  for (int k = 0; k < 6; k++)
    strap |= u32(now >> pin[k] & 1) << k;
  set(GPIO + 0x38, strap);
  if (strap >> 5 & 1)      /* pin 12 high sets the flash memory to 1.8 V, which this one doesn't work with */
    lost = 2, why = LOST, hold = true;
  begin(core[1]);
  core[1].on = false;
  begin(core[0]);
}

void restart(int how)
{
  cause[0] = cause[1] = how;
  if (how == 0x0B || how == 0x0C || how == 0x0D) {      /* only the processors */
    set(RTC + 0x34, u32(how) | u32(how) << 6 | 3u << 12);
    for (int i = 0; i < 3; i++) {
      u32 r = i < 2 ? GROUPS[i] + 0x48 : RTC + 0x8C;
      set(r, get(r) & 0x7FFFFFFF);
      feed(i);
    }
    begin(core[0]);
    power();
    clocks();
    return;
  }
  fresh();
  why = why == LOST ? LOST : PIN;
}

/* Whether each core may run. The first one starts the second, and either can hold the other. */
void power()
{
  u32 held_back = get(RTC), by = get(RTC + 0xAC);
  bool on[2] = {!((held_back >> 2 & 3) == 2 && by >> 26 == 0x21), get(DPORT + 0x30) & 1 && !(get(DPORT + 0x2C) & 1) && !(get(DPORT + 0x34) & 1) && !((held_back & 3) == 2 && (by >> 20 & 63) == 0x21)};
  for (Core &c : core) {
    bool now = on[c.id];
    if (now == c.on)
      continue;
    if (now)
      c.time = std::max(c.time, clock), c.count_at = c.time;
    else
      c.count0 = count(c), c.count_at = c.time;
    c.on = now;
    turned = true;
    for (int i = 0; i < 3; i++)
      if (now)
        compare(c, i);
      else
        at(E_COMPARE + 3 * c.id + i, NEVER);
  }
}

/* ---- checksums, which the start-up code checks the program with */

static u32 turn(u32 x, int n) { return x >> n | x << (32 - n); }
static u64 turn(u64 x, int n) { return x >> n | x << (64 - n); }

template<class T> void sha2(const T *k, int rounds, const int *by)
{
  T w[80], h[8];
  for (int i = 0; i < 16; i++)
    w[i] = sizeof(T) == 4 ? T(get(SHA + 4 * i)) : T(u64(get(SHA + 8 * i)) << 32 | get(SHA + 8 * i + 4));
  for (int i = 16; i < rounds; i++) {
    T a = w[i - 15], b = w[i - 2];
    w[i] = w[i - 16] + (turn(a, by[0]) ^ turn(a, by[1]) ^ a >> by[2]) + w[i - 7] + (turn(b, by[3]) ^ turn(b, by[4]) ^ b >> by[5]);
  }
  for (int i = 0; i < 8; i++)
    h[i] = T(sha[i]);
  for (int i = 0; i < rounds; i++) {
    T x = h[7] + (turn(h[4], by[6]) ^ turn(h[4], by[7]) ^ turn(h[4], by[8])) + ((h[4] & h[5]) ^ (~h[4] & h[6])) + k[i] + w[i];
    T y = (turn(h[0], by[9]) ^ turn(h[0], by[10]) ^ turn(h[0], by[11])) + ((h[0] & h[1]) ^ (h[0] & h[2]) ^ (h[1] & h[2]));
    for (int j = 7; j > 0; j--)
      h[j] = h[j - 1];
    h[4] += x, h[0] = x + y;
  }
  for (int i = 0; i < 8; i++)
    sha[i] = u64(T(T(sha[i]) + h[i]));
}

/* The first bits after the point of the square and cube roots of the first primes, which is what these constants are. */
static u64 root(int nth, bool cube)
{
  int p = 2;
  for (int n = 0;; p++) {
    bool prime = true;
    for (int d = 2; d * d <= p; d++)
      prime &= p % d != 0;
    if (prime && n++ == nth)
      break;
  }
  auto more = [&](u64 hi, u64 lo) {      /* whether (hi + lo / 2^64) to that power is more than p */
    u32 x[3] = {u32(lo), u32(lo >> 32), u32(hi)}, y[12] = {1};
    for (int t = 0; t < (cube ? 3 : 2); t++) {
      u32 z[12] = {0};
      for (int i = 0; i < 9; i++) {
        u64 carry = 0;
        for (int j = 0; j < 3; j++) {
          u64 v = u64(y[i]) * x[j] + z[i + j] + carry;
          z[i + j] = u32(v), carry = v >> 32;
        }
        z[i + 3] += u32(carry);
      }
      std::memcpy(y, z, sizeof(y));
    }
    int whole_at = cube ? 6 : 4;
    return y[whole_at] >= u32(p);
  };
  u64 whole_part = 1;
  while ((cube ? (whole_part + 1) * (whole_part + 1) * (whole_part + 1) : (whole_part + 1) * (whole_part + 1)) <= u64(p))
    whole_part++;
  u64 f = 0;
  for (int b = 63; b >= 0; b--)
    if (!more(whole_part, f | u64(1) << b))
      f |= u64(1) << b;
  return f;
}

void sha_does(u32 d)
{
  static u32 k32[64];
  static u64 k64[80], h64[16];
  static const bool made = [] {
    for (int i = 0; i < 80; i++)
      k64[i] = root(i, true);
    for (int i = 0; i < 64; i++)
      k32[i] = u32(k64[i] >> 32);
    for (int i = 0; i < 16; i++)
      h64[i] = root(i, false);
    return true;
  }();
  (void)made;
  static const int by32[12] = {7, 18, 3, 17, 19, 10, 6, 11, 25, 2, 13, 22}, by64[12] = {1, 8, 7, 19, 61, 6, 14, 18, 41, 28, 34, 39};
  int kind = int(d - 0x80) / 16, what = int(d >> 2 & 3);
  if (what == 0) {
    static const u32 one[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
    for (int i = 0; i < 8; i++)
      sha[i] = kind == 0 ? (i < 5 ? one[i] : 0) : kind == 1 ? h64[i] >> 32 : kind == 2 ? h64[8 + i] : h64[i];
  }
  if (what == 2) {
    for (int i = 0; i < 8; i++)
      if (kind < 2)
        set(SHA + 4 * i, u32(sha[i]));
      else
        set(SHA + 8 * i, u32(sha[i] >> 32)), set(SHA + 8 * i + 4, u32(sha[i]));
    return;
  }
  if (kind == 1)
    sha2<u32>(k32, 64, by32);
  else if (kind > 1)
    sha2<u64>(k64, 80, by64);
  else {
    u32 w[80], h[5];
    for (int i = 0; i < 80; i++)
      w[i] = i < 16 ? get(SHA + 4 * i) : turn(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 31);
    for (int i = 0; i < 5; i++)
      h[i] = u32(sha[i]);
    for (int i = 0; i < 80; i++) {
      u32 f = i < 20 ? ((h[1] & h[2]) | (~h[1] & h[3])) + 0x5A827999 : i < 40 ? (h[1] ^ h[2] ^ h[3]) + 0x6ED9EBA1 : i < 60 ? ((h[1] & h[2]) | (h[1] & h[3]) | (h[2] & h[3])) + 0x8F1BBCDC : (h[1] ^ h[2] ^ h[3]) + 0xCA62C1D6;
      u32 x = turn(h[0], 27) + f + h[4] + w[i];
      h[4] = h[3], h[3] = h[2], h[2] = turn(h[1], 2), h[1] = h[0], h[0] = x;
    }
    for (int i = 0; i < 5; i++)
      sha[i] = u32(sha[i]) + h[i];
  }
}

/* ---- the registers */

u32 read(Core &c, u32 r)
{
  switch (r >> 12) {
    case 0x00:
      if (r == 0x3F0 || r == 0x418)
        return 1u << 7;      /* the cache is ready */
      if (r >= 0xEC && r <= 0x100) {
        int id = r >= 0xF8, k = int(r - (id ? 0xF8 : 0xEC)) / 4;
        u32 v = sources[k];
        if (k == 0)
          for (int n : {S_GPIO, S_GPIO_NMI})
            v = (v & ~(1u << n)) | u32(wants(n, id)) << n;
        return v;
      }
      break;
    case 0x03: return r >= SHA + 0x80 ? 0 : get(r);
    case 0x40: return uart_read(0, r & 0xFFF);
    case 0x50: return uart_read(1, r & 0xFFF);
    case 0x6E: return uart_read(2, r & 0xFFF);
    case 0x44:
      switch (r - GPIO) {
        case 0x3C: return u32(view() & inputs);
        case 0x40: return u32((view() & inputs) >> 32);
        case 0x60: case 0x68: case 0x74: case 0x7C: {
          int bit = r - GPIO == 0x60 || r - GPIO == 0x74 ? 13 : 15, first = r - GPIO >= 0x74 ? 32 : 0;
          u32 st = get(GPIO + (first ? 0x50 : 0x44)), v = 0;
          for (int n = 0; n < (first ? 8 : 32); n++)
            v |= (st >> n & 1 & get(GPIO + 0x88 + 4 * (first + n)) >> bit) << n;
          return v;
        }
      }
      break;
    case 0x48:
      if (r == RTC + 0x44)
        return get(RTC + 0x40) & get(RTC + 0x3C);
      if (r == RTCIO + 0x24) {
        u32 v = 0;
        for (int n = 0; n < 18; n++)
          v |= u32(view() >> RTC_PADS[n].pin & 1) << (14 + n);
        return v;
      }
      break;
    case 0x53: return i2c_read(0, r & 0xFFF);
    case 0x67: return i2c_read(1, r & 0xFFF);
    case 0x56: return r == RMT + 0xA4 ? get(RMT + 0xA0) & get(RMT + 0xA8) : get(r);
    case 0x57:
      if (r >= PCNT + 0x60 && r < PCNT + 0x80)
        return u32(pcnt[(r - PCNT - 0x60) / 4].count) & 0xFFFF;
      return r == PCNT + 0x84 ? get(PCNT + 0x80) & get(PCNT + 0x88) : get(r);
    case 0x58: return (r & 0xFFF) == 0x40 ? get(r) | 1u << 31 : get(r);      /* taking new code over an SD card port, which is never there */
    case 0x59: {
      u32 d = r - LEDC;
      if (d == 0x184)
        return get(LEDC + 0x180) & get(LEDC + 0x188);
      if (d >= 0x140 && d < 0x180 && d & 4)
        return pwm_count(int(d - 0x140) / 8);
      if (d < 0x140 && (d < 0xA0 ? d % 0x14 : (d - 0xA0) % 0x14) == 16)
        return channel[d < 0xA0 ? d / 0x14 : 8 + (d - 0xA0) / 0x14].duty;
      break;
    }
    case 0x5A:
      if (r == EFUSE + 0x104) {      /* reading them again takes a moment, which the start-up code checks */
        u32 v = get(r);
        set(r, 0);
        return v;
      }
      break;
    case 0x5F: case 0x60:
      if ((r & 0xFFF) == 0xA0)
        return get(r - 4) & get(r - 8);
      break;
    case 0x64: case 0x65:
      if ((r & 0xFFF) == 0x118)
        return get(r - 4) & get(r - 8);
      break;
    case 0x75:
      if (r == RANDOM) {
        random ^= random << 13, random ^= random >> 17, random ^= random << 5;
        return random;
      }
      break;
  }
  (void)c;
  return get(r);
}

void write(Core &c, u32 r, u32 v)
{
  u32 d = r & 0xFFF;
  switch (r >> 12) {
    case 0x00: dport_write(d, v); return;
    case 0x01: case 0x02: flag(M_CRYPTO); break;
    case 0x03:
      if (d >= 0x80 && d < 0xC0) {
        if (v & 1)
          sha_does(d);
        return;
      }
      break;
    case 0x10: case 0x11: case 0x12: case 0x13:
      set(r, v);
      core[0].fetch_size = core[1].fetch_size = 0;
      return;
    case 0x40: uart_write(0, d, v); return;
    case 0x50: uart_write(1, d, v); return;
    case 0x6E: uart_write(2, d, v); return;
    case 0x42: case 0x64: case 0x65: {
      int i = r >> 12 == 0x42 ? 0 : r >> 12 == 0x64 ? 1 : 2;
      if (d == 0) {
        if (v >> 16)
          spi_start(i, v);
        return;
      }
      if (d == 0x11C)
        set(SPIS[i] + 0x114, get(SPIS[i] + 0x114) & ~v);
      else
        set(r, v);
      if (d == 0x38 || (d >= 0x110 && d <= 0x11C))
        spi_int(i);
      if (d == 0x34)
        pins();
      return;
    }
    case 0x44: gpio_write(d, v); return;
    case 0x48: rtc_write(d, v); return;
    case 0x49: set(r, v); pins(); return;
    case 0x4F: case 0x6D: if ((d == 0x30 || d == 0x34) && v >> 29 & 1) flag(M_I2S); break;
    case 0x53: i2c_write(0, d, v); return;
    case 0x67: i2c_write(1, d, v); return;
    case 0x56: rmt_write(d, v); return;
    case 0x57:
      if (d == 0x8C)
        set(PCNT + 0x80, get(PCNT + 0x80) & ~v);
      else
        set(r, v);
      if (d == 0xB0)
        for (int u = 0; u < 8; u++)
          if (v >> 2 * u & 1)
            pcnt[u].count = 0;
      source(S_PCNT, (get(PCNT + 0x80) & get(PCNT + 0x88)) != 0);
      return;
    case 0x59: ledc_write(d, v); return;
    case 0x5E: case 0x6C: if (d == 0x10 && v >> 3) flag(M_MCPWM); break;
    case 0x5F: case 0x60: group_write(r >> 12 == 0x60, d, v); return;
    case 0x66: set(r, v); if (d == 0) clocks(); return;
    case 0x68: if (d == 0x2C && v >> 31) flag(M_SDMMC); break;
    case 0x69: case 0x6A: if (get(DPORT + 0xCC) >> 14 & 1 && d == 0) flag(M_ETHERNET); break;
    case 0x6B: if (d == 0 && !(v & 1)) flag(M_TWAI); break;
  }
  set(r, v);
  (void)c;
}

void dport_write(u32 d, u32 v)
{
  if (d == 0x40 || d == 0x58)      /* emptying the cache */
    v = v & 16 ? v | 32 : v & ~32u;
  set(DPORT + d, v);
  if (d == 0x40 || d == 0x58) {
    if (v & 16)
      std::memset(core[d == 0x58].tags, 0, sizeof(core[0].tags));
  }
  else if (d == 0x2C || d == 0x30 || d == 0x34) {
    if (d == 0x2C && v & 1)
      begin(core[1]), core[1].on = false;
    power();
  }
  else if (d == 0x3C)
    clocks();
  else if (d >= 0xDC && d <= 0xE8)
    source(S_FROM_CPU + int(d - 0xDC) / 4, v & 1);
  else if (d >= 0x104 && d < 0x32C)
    lines(core[0]), lines(core[1]);
  else if (d == 0xC4) {
    static const int bit[3] = {2, 5, 23};
    for (int u = 0; u < 3; u++)
      if (v >> bit[u] & 1) {
        uart[u].in_n = uart[u].out_n = 0;
        uart[u].level = 1;
        at(E_BIT + u, NEVER), at(E_QUIET + u, NEVER);
      }
  }
}

void gpio_write(u32 d, u32 v)
{
  static const struct { u32 set_at, clear_at, reg; } both[] = {{0x08, 0x0C, 0x04}, {0x14, 0x18, 0x10}, {0x24, 0x28, 0x20}, {0x30, 0x34, 0x2C}, {0x48, 0x4C, 0x44}, {0x54, 0x58, 0x50}};
  if (d == 0x38 || d == 0x3C || d == 0x40)
    return;
  u32 r = d;
  for (auto &b : both)
    if (d == b.set_at)
      r = b.reg, v = get(GPIO + r) | v;
    else if (d == b.clear_at)
      r = b.reg, v = get(GPIO + r) & ~v;
  set(GPIO + r, v);
  if (r == 0x44 || r == 0x50) {
    source(S_GPIO, get(GPIO + 0x44) || get(GPIO + 0x50));
    lines(core[0]), lines(core[1]);
    held();
    return;
  }
  if (r >= 0x88 && r < 0x130)
    held(), lines(core[0]), lines(core[1]);
  if (r >= 0x130 && r < 0x530)
    counted();
  pins();
  if (r >= 0x530)      /* a pin that PWM is given to */
    for (int n : {int(v & 0x1FF)})
      if (n >= 71 && n < 87) {
        int k = n - 71, q = (k < 8 ? 0 : 4) + int(get(channel_reg(k)) & 3);
        pwm_plan(q);
        if (channel[k].on)
          channel_level(k, pwm_count(q)), channel_plan(k, pwm_count(q));
      }
}

void group_write(int g, u32 d, u32 v)
{
  u32 base = GROUPS[g];
  if (d < 0x24)
    timer_write(3 * g, base + d, v);
  else if (d < 0x48)
    timer_write(3 * g + 1, base + d, v);
  else if (d < 0x68) {
    if (d != 0x64 && get(base + 0x64) != 0x50D83AA1)
      return;
    set(base + d, v);
    if (d == 0x48 || d == 0x60)
      feed(g);
  }
  else if (d == 0x68) {
    set(base + d, v & 0xFFFF7FFF);
    if (v >> 31) {
      u32 kind = v >> 13 & 3;
      u64 beat = kind == 0 ? SLOW : kind == 1 ? RC8M * 256 : 0, n = v >> 16 & 0x7FFF;
      set(base + 0x6C, u32(n * beat / XTAL) << 7);
      at(E_CALIBRATED + g, beat ? clock + n * beat : NEVER);
    }
  }
  else if (d >= 0x70 && d < 0x98)
    timer_write(3 * g + 2, base + d, v);
  else if (d == 0xA4)
    set(base + 0x9C, get(base + 0x9C) & ~v), timer_int(g);
  else if (d != 0x9C && d != 0xA0)
    set(base + d, v), timer_int(g);
}

void rtc_write(u32 d, u32 v)
{
  u32 r = RTC + d;
  if (d >= 0x8C && d <= 0xA0 && get(RTC + 0xA4) != 0x50D83AA1)
    return;
  if (d == 0x34)
    v = (v & ~0xFFFu) | (get(r) & 0xFFF);
  if (d == 0x38)
    v = (v & ~0x7FFu) | (get(r) & 0x7FF);
  if (d == 0x48) {
    set(RTC + 0x40, get(RTC + 0x40) & ~v);
    rtc_int();
    return;
  }
  set(r, v);
  if (d >= 0x400 && d < 0x500) {
    static const struct { u32 set_at, clear_at, reg; } both[] = {{4, 8, 0}, {0x10, 0x14, 0xC}, {0x1C, 0x20, 0x18}};
    for (auto &b : both)
      if (d - 0x400 == b.set_at)
        set(RTCIO + b.reg, get(RTCIO + b.reg) | v);
      else if (d - 0x400 == b.clear_at)
        set(RTCIO + b.reg, get(RTCIO + b.reg) & ~v);
    pins();
    return;
  }
  switch (d) {
    case 0:
      if (v >> 31)
        again = 3;
      else {
        again = v & 0x20 ? 0x0C : again, again_second = v & 0x10;
        power();
      }
      set(r, v & 0x7FFFFFCF);
      turned = true;
      return;
    case 0xAC: power(); return;
    case 0xC:
      if (v >> 31) {
        u64 n = clock / SLOW;
        set(RTC + 0x10, u32(n)), set(RTC + 0x14, u32(n >> 32) & 0xFFFF);
        set(r, 1u << 30);
      }
      return;
    case 0x18:
      if (v >> 31)
        sleep();
      return;
    case 0x3C: rtc_int(); return;
    case 0x100:
      if (v >> 8 & 1) {      /* a checksum of its low-power memory. Only the chip itself compares it, so which kind it is doesn't matter */
        u32 sum = ~0u;
        for (u32 k = 0; k < ((v >> 20 & 0x7FF) + 1) * 4; k++) {
          sum ^= mem[FAST + (((v >> 9 & 0x7FF) * 4 + k) & 0x1FFF)];
          for (int b = 0; b < 8; b++)
            sum = sum >> 1 ^ (sum & 1 ? 0xEDB88320 : 0);
        }
        set(RTC + 0x104, sum), set(r, v | 1u << 31);
      }
      return;
    case 0x70: clocks(); return;
    case 0x8C: case 0xA0: feed(2); return;
    case 0x854: case 0x894:
      if (v >> 17 & 1)
        set(r, v & ~(1u << 16)), convert(d == 0x894);
      return;
    case 0x84C: if (v >> 26 & 1 || v >> 24 & 1) flag(M_TEMPERATURE); return;
    case 0x884:
      if (v & (1u << 11 | 1u << 12))
        flag(M_TOUCH), set(r, v | 1u << 10);
      return;
    case 0x898: if (v >> 16 & 1) flag(M_WAVE); return;
    case 0x810: return;
    case 0x82C: if (v >> 9 & 1 || v >> 8 & 1) flag(M_ULP); return;
  }
}

/* ---- what happens by itself */

void events()
{
  for (int e = 0; e < EVENTS; e++) {
    if (event[e] > clock)
      continue;
    if (e < E_TIMER) {
      Core &c = core[e / 3];
      if (!c.on || c.asleep)
        c.time = std::max(c.time, clock);
      c.latched |= COMPARED[e % 3], c.check = true;
      event[e] = NEVER;
      compare(c, e % 3);
    }
    else if (e < E_DOG)
      timer_done(e - E_TIMER);
    else if (e < E_TX)
      bites(e - E_DOG);
    else if (e < E_RX)
      uart_sent(e - E_TX);
    else if (e < E_QUIET) {
      int u = e - E_RX;
      Uart &x = uart[u];
      if (x.heard.empty())
        event[e] = NEVER;
      else {
        int b = x.heard.front();
        x.heard.pop_front();
        event[e] = x.heard.empty() ? NEVER : clock + 10 * bit_time(u);
        arrive(u, b);
      }
    }
    else if (e < E_BIT) {
      int u = e - E_QUIET;
      event[e] = NEVER;
      if (uart[u].in_n)
        set(UARTS[u] + 4, get(UARTS[u] + 4) | 1u << 8), uart_int(u);
    }
    else if (e < E_SPI)
      uart_bit(e - E_BIT);
    else if (e < E_LEDC)
      spi_next(e - E_SPI);
    else if (e < E_LEDC + 8)
      pwm_turn(e - E_LEDC);
    else if (e < E_RMT)
      channel_done(e - E_LEDC - 8);
    else if (e < E_I2C)
      rmt_next(e - E_RMT);
    else if (e < E_ADC)
      i2c_next(e - E_I2C);
    else if (e < E_EDGE)
      converted(e - E_ADC);
    else if (e == E_EDGE) {
      while (!edges.empty() && edges.front().at <= clock) {
        Edge x = edges.front();
        edges.pop_front();
        u64 was = view();
        levels = x.level ? levels | u64(1) << x.bit : levels & ~(u64(1) << x.bit);
        noticed(was, view());
      }
      event[e] = edges.empty() ? NEVER : edges.front().at;
    }
    else if (e == E_WAKE)
      wake(8);
    else {
      event[e] = NEVER;
      u32 r = GROUPS[e - E_CALIBRATED] + 0x68;
      set(r, get(r) | 1u << 15);
    }
    if (hold)
      break;
  }
  plan();
}
