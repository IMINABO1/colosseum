/* SPDX-License-Identifier: GPL-2.0-or-later */

/* The part of Chip that runs the instructions of the Xtensa LX6. It is included inside of it. */

/* Reading a register that the instruction before loaded from memory waits a cycle for it. */
u32 &reg(Core &c, u32 n) { return c.ar[(c.base + n) & 63]; }

u32 val(Core &c, u32 n)
{
  u32 at = (c.base + n) & 63;
  if (int(at) == c.hot)
    c.time += cpu, c.hot = -1;
  return c.ar[at];
}

void loaded(Core &c, u32 n, u32 v)
{
  u32 at = (c.base + n) & 63;
  c.ar[at] = v, c.hot = int(at);
}

void go(Core &c, u32 to)
{
  c.pc = to;
  c.time += 2 * cpu;
}

#define USE(n) \
  if ((n) >= c.limit) { \
    overflow(c, (n)); \
    return; \
  }
#define USE2(a, b) \
  { \
    u32 most = (a) > (b) ? (a) : (b); \
    USE(most) \
  }
#define USE3(a, b, d) \
  { \
    u32 most = (a) > (b) ? (a) : (b); \
    most = most > (d) ? most : (d); \
    USE(most) \
  }
#define BAD \
  { \
    fault(c, ILLEGAL); \
    return; \
  }
#define FLOATS \
  if (!(c.sr[CPENABLE] & 1)) { \
    fault(c, NO_FLOAT); \
    return; \
  }

void step(Core &c)
{
  u32 off = c.pc - c.fetch_at, op;
  if (off >= c.fetch_size)
    if (!refill(c) || (off = c.pc - c.fetch_at) >= c.fetch_size)
      if (!fetch_slowly(c, op)) {
        fault(c, NO_FETCH, c.pc);
        return;
      }
  if (off < c.fetch_size) {
    std::memcpy(&op, c.fetch + off, 4), op &= 0xFFFFFF;
    if (c.cached && c.pc >> 5 != c.fetch_line)
      c.fetch_line = c.pc >> 5, cached(c, u32(c.fetch + off - &mem[0]));
  }
  c.time += cpu;
  u32 pc = c.pc, t = op >> 4 & 15, s = op >> 8 & 15, r = op >> 12 & 15, next = pc + (op & 8 ? 2 : 3);

  switch (op & 15) {
    case 0: whole(c, op, pc, next, r, s, t); return;
    case 1: {      /* L32R */
      USE(t)
      u32 v;
      if (!load<4>(c, ((pc + 3) & ~3u) + ((0xFFFF0000u | op >> 8 & 0xFFFF) << 2), v))
        return;
      loaded(c, t, v);
      break;
    }
    case 2: {
      u32 imm = op >> 16 & 255, v;
      switch (r) {
        case 0: USE2(s, t) if (!load<1>(c, val(c, s) + imm, v)) return; loaded(c, t, v); break;
        case 1: USE2(s, t) if (!load<2>(c, val(c, s) + imm * 2, v)) return; loaded(c, t, v); break;
        case 9: USE2(s, t) if (!load<2>(c, val(c, s) + imm * 2, v)) return; loaded(c, t, u32(sext(v, 16))); break;
        case 2: case 11: USE2(s, t) if (!load<4>(c, val(c, s) + imm * 4, v)) return; loaded(c, t, v); break;
        case 4: USE2(s, t) if (!store(c, val(c, s) + imm, 1, val(c, t))) return; break;
        case 5: USE2(s, t) if (!store(c, val(c, s) + imm * 2, 2, val(c, t))) return; break;
        case 6: case 15: USE2(s, t) if (!store(c, val(c, s) + imm * 4, 4, val(c, t))) return; break;
        case 7: break;      /* the instructions for a data cache, which this chip doesn't have */
        case 10: USE(t) reg(c, t) = u32(sext(s << 8 | imm, 12)); break;
        case 12: USE2(s, t) reg(c, t) = val(c, s) + u32(sext(imm, 8)); break;
        case 13: USE2(s, t) reg(c, t) = val(c, s) + (u32(sext(imm, 8)) << 8); break;
        case 14: {
          USE2(s, t)
          u32 a = val(c, s) + imm * 4;
          if (!load<4>(c, a, v))
            return;
          if (v == c.sr[SCOMPARE1] && !store(c, a, 4, val(c, t)))
            return;
          loaded(c, t, v);
          c.time += 2 * cpu;
          break;
        }
        default: BAD
      }
      break;
    }
    case 3: {      /* floating-point loads and stores */
      FLOATS
      USE(s)
      u32 a = val(c, s) + (op >> 16 & 255) * 4, v;
      if (r & 3)
        BAD
      if (r & 4) {
        if (!store(c, a, 4, c.fr[t]))
          return;
      }
      else {
        if (!load<4>(c, a, v))
          return;
        c.fr[t] = v;
      }
      if (r & 8)
        reg(c, s) = a;
      break;
    }
    case 4: mac(c, op, r, s, t); if (c.pc != pc) return; break;
    case 5: {      /* CALL0, 4, 8, 12 */
      u32 n = t & 3, to = (pc & ~3u) + (u32(sext(op >> 6, 18)) << 2) + 4;
      USE(n * 4)
      call(c, n, next, to);
      return;
    }
    case 6: {
      u32 n = t & 3, m = t >> 2;
      if (n == 0) {
        go(c, pc + 4 + u32(sext(op >> 6, 18)));
        return;
      }
      if (n == 1) {
        USE(s)
        u32 a = val(c, s);
        if (m == 0 ? a == 0 : m == 1 ? a != 0 : m == 2 ? s32(a) < 0 : s32(a) >= 0) {
          go(c, pc + 4 + u32(sext(op >> 12, 12)));
          return;
        }
        break;
      }
      u32 imm = op >> 16 & 255;
      if (n == 3 && m == 0) {      /* ENTRY */
        if ((c.ps & (WOE | EXCM)) != WOE || s > 3)
          BAD
        u32 by = c.ps >> 16 & 3;
        USE(by * 4 + s)
        for (const Hook &h : hooks)
          if (h.at == pc && hooked(c, h, by))
            return;
        u32 a = val(c, s) - (op >> 12 << 3);
        c.base = (c.base + by * 4) & 63;
        reg(c, s) = a;
        c.start |= 1u << c.base / 4;
        window(c);
        break;
      }
      if (n == 3 && m == 1) {
        if (r < 2) {      /* BF, BT */
          if ((c.sr[BR] >> s & 1) == r) {
            go(c, pc + 4 + u32(sext(imm, 8)));
            return;
          }
          break;
        }
        if (r < 8 || r > 10)
          BAD
        USE(s)
        u32 a = val(c, s);
        c.lbeg = pc + 3, c.lend = pc + 4 + imm, c.lcount = a - 1;
        if ((r == 9 && a == 0) || (r == 10 && s32(a) <= 0)) {
          go(c, c.lend);
          return;
        }
        break;
      }
      USE(s)
      u32 a = val(c, s);
      bool yes = n == 2 ? (m == 0 ? a == u32(B4[r]) : m == 1 ? a != u32(B4[r]) : m == 2 ? s32(a) < B4[r] : s32(a) >= B4[r]) : m == 2 ? a < u32(B4U[r]) : a >= u32(B4U[r]);
      if (yes) {
        go(c, pc + 4 + u32(sext(imm, 8)));
        return;
      }
      break;
    }
    case 7: {
      bool one = (r & 7) >= 6;
      USE2(s, one ? 0 : t)
      u32 a = val(c, s), b = one ? 0 : val(c, t);
      bool yes = false;
      switch (r & 7) {
        case 0: yes = !(a & b); break;
        case 1: yes = a == b; break;
        case 2: yes = s32(a) < s32(b); break;
        case 3: yes = a < b; break;
        case 4: yes = !(~a & b); break;
        case 5: yes = !(a >> (b & 31) & 1); break;
        default: yes = !(a >> (t | (r & 1) << 4) & 1);
      }
      if (yes == !(r & 8)) {
        go(c, pc + 4 + u32(sext(op >> 16 & 255, 8)));
        return;
      }
      break;
    }
    case 8: {
      USE2(s, t)
      u32 v;
      if (!load<4>(c, val(c, s) + r * 4, v))
        return;
      loaded(c, t, v);
      break;
    }
    case 9: USE2(s, t) if (!store(c, val(c, s) + r * 4, 4, val(c, t))) return; break;
    case 10: USE3(r, s, t) reg(c, r) = val(c, s) + val(c, t); break;
    case 11: USE2(r, s) reg(c, r) = val(c, s) + (t ? t : ~0u); break;
    case 12:
      USE(s)
      if (t < 8) {
        u32 x = r | (t & 7) << 4;
        reg(c, s) = x >= 96 ? x - 128 : x;
      }
      else if ((val(c, s) == 0) == (t < 12)) {
        go(c, pc + 4 + (r | (t & 3) << 4));
        return;
      }
      break;
    case 13:
      if (r == 0) {
        USE2(s, t)
        reg(c, t) = val(c, s);
        break;
      }
      if (r != 15 || t > 3)
        BAD
      if (t == 0) {
        go(c, val(c, 0));
        return;
      }
      if (t == 1) {
        retw(c);
        return;
      }
      if (t == 2 && breaks(c))
        return;
      break;
    default: BAD
  }
  advance(c, next);
}

void advance(Core &c, u32 next)
{
  if (next == c.lend && c.lcount && !(c.ps & EXCM))
    c.lcount--, next = c.lbeg;
  c.pc = next;
}

void call(Core &c, u32 n, u32 back, u32 to)
{
  if (n) {
    c.ps = (c.ps & ~0x30000u) | n << 16;
    reg(c, n * 4) = n << 30 | (back & 0x3FFFFFFF);
  }
  else
    reg(c, 0) = back;
  go(c, to);
}

void retw(Core &c)
{
  u32 a0 = val(c, 0), n = a0 >> 30, w = c.base / 4, m = 0;
  for (u32 i = 1; i < 4 && !m; i++)
    if (c.start >> ((w - i) & 15) & 1)
      m = i;
  if (!n || (m && m != n) || (c.ps & (WOE | EXCM)) != WOE) {
    fault(c, ILLEGAL);
    return;
  }
  c.base = (c.base - n * 4) & 63;
  if (c.start >> c.base / 4 & 1) {
    c.start &= ~(1u << w);
    go(c, (c.pc & 0xC0000000) | (a0 & 0x3FFFFFFF));
  }
  else {
    c.sr[EPC1] = c.pc;
    c.ps = (c.ps & ~0xF00u) | w << 8 | EXCM;
    c.pc = c.sr[VECBASE] + (n == 1 ? 0x40 : n == 2 ? 0xC0 : 0x140);
    c.time += 3 * cpu;
  }
  window(c);
}

/* A breakpoint without a debugger there stops the program. */
bool breaks(Core &c, u32 cause = 8)
{
  if (level(c) >= 6)
    return false;
  c.sr[EPC1 + 5] = c.pc, c.sr[EPS1 + 5] = c.ps, c.sr[DEBUGCAUSE] = cause;
  c.ps = (c.ps & ~15u) | 6 | EXCM;
  c.pc = c.sr[VECBASE] + VECTORS[6];
  window(c);
  return true;
}

/* A function that Atlas wants to know of, or that needs something this chip here doesn't have. Such a one isn't run: it returns an error, as it would if that part had failed. */
bool hooked(Core &c, const Hook &h, u32 by)
{
  if (h.missing >= 0)
    flag(h.missing);
  if (h.kind == 2) {
    if (c.id == 0 && cause[0] != 1)
      restarts.push_back(c.time << 8 | u32(cause[0]));
    return false;
  }
  if (h.kind == 3 || h.kind == 4) {
    (h.kind == 3 ? gave_up : begun) = true;
    return false;
  }
  if (h.kind == 0) {
    u32 frame = reg(c, by * 4 + 2), d = frame - 0x3FFAE000, x[22];
    if (d < DRAM_SIZE - sizeof(x)) {
      std::memcpy(x, &mem[d], sizeof(x));
      Crash it{c.time, x[1], gave_up ? 100 : h.value + x[20], x[21], {}};
      for (u32 k = 0, back = x[3], sp = x[4] - 0x3FFAE000; k < 11 && back && sp >= 16 && sp < DRAM_SIZE; k++) {
        it.from[k] = ((back & 0x3FFFFFFF) | 0x40000000) - 3;
        std::memcpy(&back, &mem[sp - 16], 4), std::memcpy(&sp, &mem[sp - 12], 4), sp -= 0x3FFAE000;
      }
      crashes.push_back(it);
      gave_up = false;
    }
    return false;
  }
  u32 back = reg(c, by * 4);
  reg(c, by * 4 + 2) = h.value;
  go(c, by ? (c.pc & 0xC0000000) | (back & 0x3FFFFFFF) : back);
  return true;
}

u32 special(Core &c, u32 n)
{
  switch (n) {
    case LBEG: return c.lbeg;
    case LEND: return c.lend;
    case LCOUNT: return c.lcount;
    case SAR: return c.sar;
    case WINDOWBASE: return c.base / 4;
    case WINDOWSTART: return c.start;
    case PS: return c.ps;
    case INTERRUPT: return c.latched | (c.lines & ~RISING);
    case CCOUNT: return count(c);
    case PRID: return c.id ? 0xABAB : 0xCDCD;
    case 176: return 0xC2BCFFFE;
    case 208: return 0x1CC5FE96;
  }
  return c.sr[n];
}

void special(Core &c, u32 n, u32 v)
{
  switch (n) {
    case LBEG: c.lbeg = v; return;
    case LEND: c.lend = v; return;
    case LCOUNT: c.lcount = v; return;
    case SAR: c.sar = v & 63; return;
    case WINDOWBASE: c.base = (v & 15) * 4; window(c); return;
    case WINDOWSTART: c.start = v & 0xFFFF; window(c); return;
    case PS: c.ps = v & 0x70F3F; window(c); return;
    case INTERRUPT: c.latched |= v & BY_HAND; c.check = true; return;
    case INTCLEAR: c.latched &= ~(v & (BY_HAND | RISING)); return;
    case INTENABLE: c.check = true; break;
    case CCOUNT:
      c.count0 = v, c.count_at = c.time;
      for (int i = 0; i < 3; i++)
        compare(c, i);
      return;
    case CCOMPARE: case CCOMPARE + 1: case CCOMPARE + 2:
      c.sr[n] = v;
      c.latched &= ~COMPARED[n - CCOMPARE];
      compare(c, int(n - CCOMPARE));
      return;
    case ACCHI: v = u32(sext(v, 8)); break;
  }
  c.sr[n] = v;
  if (n == DBREAKC || n == DBREAKC + 1)
    c.watched = (c.sr[DBREAKC] | c.sr[DBREAKC + 1]) >> 31;
}

void whole(Core &c, u32 op, u32 pc, u32 next, u32 r, u32 s, u32 t)
{
  u32 op1 = op >> 16 & 15, op2 = op >> 20;
  switch (op1) {
    case 0:
      switch (op2) {
        case 0:
          if (!odds(c, op, next, r, s, t))
            return;
          break;
        case 1: USE3(r, s, t) reg(c, r) = val(c, s) & val(c, t); break;
        case 2: USE3(r, s, t) reg(c, r) = val(c, s) | val(c, t); break;
        case 3: USE3(r, s, t) reg(c, r) = val(c, s) ^ val(c, t); break;
        case 4:
          switch (r) {
            case 0: USE(s) c.sar = val(c, s) & 31; break;
            case 1: USE(s) c.sar = 32 - (val(c, s) & 31); break;
            case 2: USE(s) c.sar = (val(c, s) & 3) * 8; break;
            case 3: USE(s) c.sar = 32 - (val(c, s) & 3) * 8; break;
            case 4: c.sar = s | (t & 1) << 4; break;
            case 6: USE2(s, t) val(c, s); reg(c, t) = 0; break;      /* the debugger's own registers */
            case 7: USE2(s, t) break;
            case 8: c.base = (c.base + u32(sext(t, 4)) * 4) & 63; window(c); break;
            case 14: case 15: {
              USE2(s, t)
              u32 a = val(c, s), n = 0;
              if (r == 14)
                a = (a ^ u32(s32(a) >> 31)) << 1 | 1;
              while (n < 32 && !(a >> 31))
                a <<= 1, n++;
              reg(c, t) = n;
              break;
            }
            default: BAD
          }
          break;
        case 5:      /* which memory may be used how; only kept */
          if (r == 6)
            { USE2(s, t) c.itlb[val(c, s) >> 29] = val(c, t); }
          else if (r == 14)
            { USE2(s, t) c.dtlb[val(c, s) >> 29] = val(c, t); }
          else if (r == 3 || r == 7 || r == 11 || r == 15)
            { USE2(s, t) u32 a = val(c, s); reg(c, t) = r & 4 ? (a & 0xE0000000) | ((r > 8 ? c.dtlb : c.itlb)[a >> 29] & 15) : a & 0xE0000000; }
          else if (r == 5 || r == 13)
            { USE2(s, t) reg(c, t) = (val(c, s) & 0xE0000000) | 8; }
          break;
        case 6:
          USE2(r, t)
          if (s == 0)
            reg(c, r) = 0 - val(c, t);
          else if (s == 1)
            { u32 a = val(c, t); reg(c, r) = s32(a) < 0 ? 0 - a : a; }
          else
            BAD
          break;
        case 7: BAD
        case 12: case 13: case 14: case 15: USE3(r, s, t) reg(c, r) = (val(c, s) << (op2 & 3)) - val(c, t); break;
        default: USE3(r, s, t) reg(c, r) = (val(c, s) << (op2 & 3)) + val(c, t);
      }
      break;
    case 1:
      switch (op2) {
        case 0: case 1: {
          USE2(r, s)
          u32 n = 32 - (t | (op2 & 1) << 4);
          reg(c, r) = n > 31 ? 0 : val(c, s) << n;
          break;
        }
        case 2: case 3: USE2(r, t) reg(c, r) = u32(s32(val(c, t)) >> (s | (op2 & 1) << 4)); break;
        case 4: USE2(r, t) reg(c, r) = val(c, t) >> s; break;
        case 6: {
          USE(t)
          u32 n = op >> 8 & 255, was = special(c, n);
          special(c, n, val(c, t));
          reg(c, t) = was;
          break;
        }
        case 8: USE3(r, s, t) reg(c, r) = u32((u64(val(c, s)) << 32 | val(c, t)) >> c.sar); break;
        case 9: USE2(r, t) reg(c, r) = u32(u64(val(c, t)) >> c.sar); break;
        case 10: USE2(r, s) reg(c, r) = u32((u64(val(c, s)) << 32) >> c.sar); break;
        case 11: USE2(r, t) reg(c, r) = u32(s64(s32(val(c, t))) >> c.sar); break;
        case 12: USE3(r, s, t) loaded(c, r, (val(c, s) & 0xFFFF) * (val(c, t) & 0xFFFF)); break;
        case 13: USE3(r, s, t) loaded(c, r, u32(sext(val(c, s), 16) * sext(val(c, t), 16))); break;
        case 15: break;
        default: BAD
      }
      break;
    case 2: {
      if (op2 < 5) {
        u32 b = c.sr[BR], x = b >> s & 1, y = b >> t & 1;
        u32 v = op2 == 0 ? x & y : op2 == 1 ? x & ~y : op2 == 2 ? x | y : op2 == 3 ? x | (y ^ 1) : x ^ y;
        c.sr[BR] = (b & ~(1u << r)) | (v & 1) << r;
        break;
      }
      USE3(r, s, t)
      u32 a = val(c, s), b = val(c, t);
      if (op2 >= 12 && !b) {
        fault(c, BY_ZERO);
        return;
      }
      switch (op2) {
        case 8: loaded(c, r, a * b); break;
        case 10: loaded(c, r, u32(u64(a) * b >> 32)); break;
        case 11: loaded(c, r, u32(s64(s32(a)) * s32(b) >> 32)); break;
        case 12: reg(c, r) = a / b; c.time += 9 * cpu; break;
        case 13: reg(c, r) = b == ~0u ? 0 - a : u32(s32(a) / s32(b)); c.time += 9 * cpu; break;
        case 14: reg(c, r) = a % b; c.time += 9 * cpu; break;
        case 15: reg(c, r) = b == ~0u ? 0 : u32(s32(a) % s32(b)); c.time += 9 * cpu; break;
        default: BAD
      }
      break;
    }
    case 3:
      switch (op2) {
        case 0: USE(t) reg(c, t) = special(c, op >> 8 & 255); break;
        case 1: USE(t) special(c, op >> 8 & 255, val(c, t)); break;
        case 2: USE2(r, s) reg(c, r) = u32(sext(val(c, s), int(t) + 8)); break;
        case 3: {
          USE2(r, s)
          s32 a = s32(val(c, s)), top = s32((1u << (t + 7)) - 1);
          reg(c, r) = u32(a > top ? top : a < -top - 1 ? -top - 1 : a);
          break;
        }
        case 4: USE3(r, s, t) reg(c, r) = u32(std::min(s32(val(c, s)), s32(val(c, t)))); break;
        case 5: USE3(r, s, t) reg(c, r) = u32(std::max(s32(val(c, s)), s32(val(c, t)))); break;
        case 6: USE3(r, s, t) reg(c, r) = std::min(val(c, s), val(c, t)); break;
        case 7: USE3(r, s, t) reg(c, r) = std::max(val(c, s), val(c, t)); break;
        case 8: case 9: case 10: case 11: {
          USE3(r, s, t)
          s32 b = s32(val(c, t));
          if (op2 == 8 ? b == 0 : op2 == 9 ? b != 0 : op2 == 10 ? b < 0 : b >= 0)
            reg(c, r) = val(c, s);
          break;
        }
        case 12: case 13:
          USE2(r, s)
          if ((c.sr[BR] >> t & 1) == (op2 & 1))
            reg(c, r) = val(c, s);
          break;
        case 14: {
          u32 n = s << 4 | t;
          if (n == 232 || n == 233)
            FLOATS
          USE(r)
          reg(c, r) = c.ur[n];
          break;
        }
        default: {
          u32 n = op >> 8 & 255;
          if (n == 232 || n == 233)
            FLOATS
          USE(t)
          c.ur[n] = val(c, t);
        }
      }
      break;
    case 4: case 5: USE2(r, t) reg(c, r) = val(c, t) >> (s | (op1 & 1) << 4) & ((2u << op2) - 1); break;
    case 8: {
      FLOATS
      USE2(s, t)
      u32 a = val(c, s) + val(c, t), v;
      if (op2 & 10)
        BAD
      if (op2 & 4) {
        if (!store(c, a, 4, c.fr[r]))
          return;
      }
      else {
        if (!load<4>(c, a, v))
          return;
        c.fr[r] = v;
      }
      if (op2 & 1)
        reg(c, s) = a;
      break;
    }
    case 9: {
      USE2(s, t)
      u32 a = val(c, s) + (r << 2) - 64, v;
      if (op2 == 0) {
        if (!load<4>(c, a, v))
          return;
        loaded(c, t, v);
      }
      else if (op2 == 4) {
        if (!store(c, a, 4, val(c, t)))
          return;
      }
      else
        BAD
      break;
    }
    case 10: case 11:
      if (!floats(c, op1, op2, r, s, t))
        return;
      break;
    default: BAD
  }
  advance(c, next);
  (void)pc;
}

/* The ones that go somewhere else, wait, or change how the processor is set. True if it goes on with the next one. */
bool odds(Core &c, u32 op, u32 next, u32 r, u32 s, u32 t)
{
  auto bad = [&] { return fault(c, ILLEGAL); };
  auto all = [&](u32 n) { u32 m = ((1u << n) - 1) << s; return (c.sr[BR] & m) == m; };
  auto any = [&](u32 n) { return (c.sr[BR] & ((1u << n) - 1) << s) != 0; };
  auto put = [&](bool v) { c.sr[BR] = (c.sr[BR] & ~(1u << t)) | u32(v) << t; return true; };
  switch (r) {
    case 0: {
      u32 m = t >> 2, n = t & 3;
      if (m == 2 && n == 1)
        return retw(c), false;
      if (m == 2 && n != 3) {
        if (n == 0)
          s = 0;
        if (s >= c.limit)
          return overflow(c, s), false;
        return go(c, val(c, s)), false;
      }
      if (m != 3)
        return bad();
      if (std::max(s, n * 4) >= c.limit)
        return overflow(c, std::max(s, n * 4)), false;
      return call(c, n, next, val(c, s)), false;
    }
    case 1: {      /* MOVSP */
      if (std::max(s, t) >= c.limit)
        return overflow(c, std::max(s, t)), false;
      u32 w = c.base / 4;
      if (!((c.start >> ((w - 1) & 15) | c.start >> ((w - 2) & 15) | c.start >> ((w - 3) & 15)) & 1))
        return fault(c, ALLOCA);
      reg(c, t) = val(c, s);
      return true;
    }
    case 2: return true;      /* waiting for memory: it is never behind here */
    case 3:
      if (t == 0 && s == 0)
        c.ps &= ~u32(EXCM), c.pc = c.sr[EPC1];
      else if (t == 0 && s == 2)
        c.pc = c.sr[DEPC];
      else if (t == 0 && (s == 4 || s == 5)) {
        u32 bit = 1u << c.base / 4;
        c.start = s == 4 ? c.start & ~bit : c.start | bit;
        c.base = (c.ps >> 8 & 15) * 4;
        c.ps &= ~u32(EXCM), c.pc = c.sr[EPC1];
      }
      else if (t == 1 && s >= 2 && s <= 7)
        c.pc = c.sr[EPC1 + s - 1], c.ps = c.sr[EPS1 + s - 1];
      else
        return bad();
      c.time += 2 * cpu;
      window(c);
      return false;
    case 4: return !breaks(c);
    case 5: return s ? bad() : fault(c, SYSCALL);
    case 6: {
      if (t >= c.limit)
        return overflow(c, t), false;
      reg(c, t) = c.ps;
      c.ps = (c.ps & ~15u) | s;
      c.check = true;
      return true;
    }
    case 7:
      c.ps = (c.ps & ~15u) | s;
      c.asleep = c.check = true;
      return true;
    case 8: return put(any(4));
    case 9: return put(all(4));
    case 10: return put(any(8));
    case 11: return put(all(8));
  }
  (void)op;
  return bad();
}

/* A division or a square root is a row of instructions that each get closer to the answer. Here the one that adjusts the
 * exponents works the whole answer out, rounded as the chip does, and those after it pass it on. */
bool floats(Core &c, u32 op1, u32 op2, u32 r, u32 s, u32 t)
{
  if (!(c.sr[CPENABLE] & 1))
    return fault(c, NO_FLOAT);
  u32 *f = c.fr;
  float a = real(f[s]), b = real(f[t]);
  auto over = [&](u32 n) { return n >= c.limit ? overflow(c, n), true : false; };
  auto whole_number = [&](double x, bool negative) {
    if (std::isnan(x))
      return negative ? 0x7FFFFFFFu : 0xFFFFFFFFu;
    if (!negative)
      return x < 0 ? 0x80000000u : x > 4294967295.0 ? 0xFFFFFFFFu : u32(x);
    return x < -2147483648.0 ? 0x80000000u : x > 2147483647.0 ? 0x7FFFFFFFu : u32(s32(x));
  };
  if (op1 == 11) {
    if (op2 >= 8) {
      if (op2 >= 12) {
        if ((c.sr[BR] >> t & 1) == (op2 & 1))
          f[r] = f[s];
        return true;
      }
      if (over(t))
        return false;
      s32 x = s32(val(c, t));
      if (op2 == 8 ? x == 0 : op2 == 9 ? x != 0 : op2 == 10 ? x < 0 : x >= 0)
        f[r] = f[s];
      return true;
    }
    bool un = std::isnan(a) || std::isnan(b), v;
    switch (op2) {
      case 1: v = un; break;
      case 2: v = a == b; break;
      case 3: v = un || a == b; break;
      case 4: v = a < b; break;
      case 5: v = un || a < b; break;
      case 6: v = a <= b; break;
      case 7: v = un || a <= b; break;
      default: return fault(c, ILLEGAL);
    }
    c.sr[BR] = (c.sr[BR] & ~(1u << r)) | u32(v) << r;
    return true;
  }
  switch (op2) {
    case 0: f[r] = bits(a + b); break;
    case 1: f[r] = bits(a - b); break;
    case 2: f[r] = bits(a * b); break;
    case 4: f[r] = bits(std::fma(a, b, real(f[r]))); break;
    case 5: f[r] = bits(std::fma(-a, b, real(f[r]))); break;
    case 6: case 7: break;
    case 8: case 9: case 10: case 11: case 14: {
      if (over(r))
        return false;
      double x = std::ldexp(double(a), int(t));
      x = op2 == 8 ? std::nearbyint(x) : op2 == 10 ? std::floor(x) : op2 == 11 ? std::ceil(x) : std::trunc(x);
      reg(c, r) = whole_number(x, op2 != 14);
      break;
    }
    case 12: case 13: {
      if (over(s))
        return false;
      u32 x = val(c, s);
      f[r] = bits(std::ldexp(op2 == 12 ? float(s32(x)) : float(x), -int(t)));
      break;
    }
    case 15:
      switch (t) {
        case 0: f[r] = f[s]; break;
        case 1: f[r] = f[s] & 0x7FFFFFFF; break;
        case 3: f[r] = bits(s == 1 ? 1.f : s == 2 ? 2.f : s == 3 ? .5f : 0.f); break;
        case 4: if (over(r)) return false; reg(c, r) = f[s]; break;
        case 5: if (over(s)) return false; f[r] = val(c, s); break;
        case 6: f[r] = f[s] ^ 0x80000000; break;
        case 7: case 9: case 11: case 14: break;
        case 8: f[r] = bits(1 / a); break;
        case 10: f[r] = bits(1 / std::sqrt(a)); break;
        case 12: f[r] = bits(std::sqrt(a)); break;
        case 13: f[r] = bits(a / real(f[r])); break;
        case 15: f[r] = f[s]; break;
        default: return fault(c, ILLEGAL);
      }
      break;
    default: return fault(c, ILLEGAL);
  }
  return true;
}

/* Multiply and add, for sound and the like. */
void mac(Core &c, u32 op, u32 r, u32 s, u32 t)
{
  u32 op1 = op >> 16 & 15, op2 = op >> 20 & 15, a = 0, b = 0, w = r & 3, at = 0;
  bool loads = op2 < 2 || op2 == 4 || op2 == 5 || op2 == 8 || op2 == 9, multiplies = op2 < 8;
  if (op2 > 9 || (op2 < 8 && loads && op1 < 8))
    BAD
  bool x_is_m = op2 == 0 || op2 == 1 || op2 == 2 || op2 == 4 || op2 == 5 || op2 == 6, y_is_m = op2 < 4;
  if (loads || !x_is_m)
    USE(s)
  if (!y_is_m && multiplies)
    USE(t)
  if (multiplies) {
    a = x_is_m ? c.sr[M0 + (r >> 2 & 1)] : val(c, s);
    b = y_is_m ? c.sr[M0 + 2 + (t >> 2 & 1)] : val(c, t);
  }
  u32 v = 0;
  if (loads) {
    at = val(c, s) + (op2 & 1 ? ~3u : 4u);
    if (!load<4>(c, at, v))
      return;
  }
  if (multiplies) {
    u32 x = op1 & 1 ? a >> 16 : a & 0xFFFF, y = op1 & 2 ? b >> 16 : b & 0xFFFF;
    s64 sum = s64(u64(c.sr[ACCHI] & 255) << 32 | c.sr[ACCLO]);
    s64 product = op1 < 4 ? s64(u64(x) * y) : s64(sext(x, 16)) * sext(y, 16);
    sum = op1 < 8 ? product : op1 < 12 ? sum + product : sum - product;
    c.sr[ACCLO] = u32(sum), c.sr[ACCHI] = u32(sext(u32(sum >> 32), 8));
  }
  if (loads)
    reg(c, s) = at, c.sr[M0 + w] = v;
}
#undef USE
#undef USE2
#undef USE3
#undef BAD
#undef FLOATS
