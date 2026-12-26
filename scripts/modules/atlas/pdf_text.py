"""The words in a PDF, page by page, enough to search a datasheet. Pictures of text and unusual fonts come out empty."""
from __future__ import annotations

import re
import zlib
from pathlib import Path

from .doc import CommandError

BIG = 200_000_000
WHITE = b"\x00\t\n\x0c\r "
PLAIN = str.maketrans({"\u2126": "Ω", "\u03bc": "µ", "\u00a0": " ", "\u00ad": "", **{chr(0xfb00 + k): v for k, v in enumerate(("ff", "fi", "fl", "ffi", "ffl"))}})


class _Ref(tuple):
    pass


class _Name(str):
    pass


class _Reader:
    """Just the parts of the format that text needs. Nothing in a file is ever run."""

    def __init__(self, data: bytes):
        if b"%PDF" not in data[:1024]:
            raise CommandError("this isn't a PDF")
        if len(data) > BIG:
            raise CommandError("this PDF is too large to read")
        self.data, self.got, self.at = data, {}, {}
        for m in re.finditer(rb"(?<!\d)(\d{1,8})\s+(\d{1,5})\s+obj\b", data):
            self.at[int(m[1])] = m.end()        # the last one with a number counts, as after an update
        for n in list(self.at):
            o = self.object(n)
            if isinstance(o, tuple) and isinstance(o[0], dict) and o[0].get("Type") == "ObjStm":
                self._inside(o)

    def _inside(self, o):
        head, body = o[0], self.stream(o)
        first, count = self.value(head.get("First")), self.value(head.get("N"))
        if not isinstance(first, int) or not isinstance(count, int):
            return
        rows = [int(x) for x in body[:first].split()[:2 * count] if x.isdigit()]
        for n, at in zip(rows[::2], rows[1::2]):
            if n not in self.at:
                try:
                    self.got[n] = self._parse(body, first + at)[0]
                except (ValueError, IndexError, RecursionError):
                    pass

    def object(self, n: int):
        if n not in self.got:
            self.got[n] = None
            if n in self.at:
                try:
                    v, i = self._parse(self.data, self.at[n])
                    if m := re.compile(rb"\s*stream\r?\n").match(self.data, i):
                        v = (v, m.end())
                    self.got[n] = v
                except (ValueError, IndexError, RecursionError):
                    pass
        return self.got[n]

    def value(self, v):
        for _ in range(20):
            if not isinstance(v, _Ref):
                return v
            v = self.object(v[0])
        return None

    def stream(self, o) -> bytes:
        o = self.value(o)
        if not isinstance(o, tuple) or not isinstance(o[0], dict):
            return b""
        head, at = o
        size = self.value(head.get("Length"))
        if not isinstance(size, int) or not re.match(rb"\s*endstream", self.data[at + size:at + size + 20]):
            size = self.data.find(b"endstream", at) - at
        body = self.data[at:at + max(size, 0)]
        how = self.value(head.get("Filter"))
        for f in how if isinstance(how, list) else [how] if how else []:
            f = self.value(f)
            if f == "FlateDecode":
                d = zlib.decompressobj()
                try:
                    body = d.decompress(body, BIG)
                except zlib.error:
                    return b""
            elif f == "ASCIIHexDecode":
                h = re.sub(rb"[^0-9A-Fa-f]", b"", body)
                body = bytes.fromhex((h + b"0" * (len(h) % 2)).decode())
            elif f == "ASCII85Decode":
                import base64
                try:
                    body = base64.a85decode(body.split(b"~>")[0])
                except ValueError:
                    return b""
            else:
                return b""
        way = self.value(head.get("DecodeParms"))
        way = self.value(way[0]) if isinstance(way, list) and way else way
        if isinstance(way, dict) and (self.value(way.get("Predictor")) or 1) >= 10:
            body = _rows(body, self.value(way.get("Columns")) or 1)
        return body

    def _parse(self, s: bytes, i: int, deep: int = 0):
        if deep > 60:
            raise ValueError
        while True:
            while s[i] in WHITE:
                i += 1
            if s[i:i + 1] != b"%":
                break
            while s[i] not in b"\r\n":
                i += 1
        c = s[i:i + 1]
        if s[i:i + 2] == b"<<":
            out, i = {}, i + 2
            while True:
                while s[i] in WHITE:
                    i += 1
                if s[i:i + 2] == b">>":
                    return out, i + 2
                k, i = self._parse(s, i, deep + 1)
                v, i = self._parse(s, i, deep + 1)
                out[str(k)] = v
        if c == b"[":
            out, i = [], i + 1
            while True:
                while s[i] in WHITE:
                    i += 1
                if s[i:i + 1] == b"]":
                    return out, i + 1
                v, i = self._parse(s, i, deep + 1)
                out.append(v)
        if c == b"(":
            return _string(s, i + 1)
        if c == b"<":
            j = s.index(b">", i)
            h = re.sub(rb"[^0-9A-Fa-f]", b"", s[i + 1:j])
            return bytes.fromhex((h + b"0" * (len(h) % 2)).decode()), j + 1
        if c == b"/":
            m = re.compile(rb"/[^\x00\t\n\x0c\r ()<>\[\]{}/%]*").match(s, i)
            return _Name(re.sub(r"#([0-9A-Fa-f]{2})", lambda q: chr(int(q[1], 16)), m[0][1:].decode("latin-1"))), m.end()
        if m := re.compile(rb"(\d+)\s+(\d+)\s+R\b").match(s, i):
            return _Ref((int(m[1]), int(m[2]))), m.end()
        if m := re.compile(rb"[+-]?(\d+\.?\d*|\.\d+)").match(s, i):
            return (float(m[0]) if b"." in m[0] else int(m[0])), m.end()
        m = re.compile(rb"[^\x00\t\n\x0c\r ()<>\[\]{}/%]+").match(s, i)
        if not m:
            raise ValueError
        return {b"true": True, b"false": False, b"null": None}.get(m[0], m[0].decode("latin-1")), m.end()

    def pages(self) -> list[dict]:
        out, seen = [], set()

        def walk(v, given):
            n = self.value(v)
            if not isinstance(n, dict) or id(n) in seen:
                return
            seen.add(id(n))
            given = {**given, **{k: n[k] for k in ("Resources",) if k in n}}
            if "Kids" in n:
                for k in self.value(n["Kids"]) or []:
                    walk(k, given)
            elif n.get("Type") == "Page":
                out.append({**given, **n})

        roots = [o for n in [*self.at, *self.got] if isinstance(o := self.object(n), dict) and o.get("Type") == "Catalog"]
        for r in roots[-1:]:
            walk(r.get("Pages"), {})
        return out or [o for n in sorted({*self.at, *self.got}) if isinstance(o := self.object(n), dict) and o.get("Type") == "Page"]


def _rows(body: bytes, wide: int) -> bytes:
    """Undo the PNG filters that streams of numbers often have."""
    out, last = bytearray(), bytearray(wide)
    for r in range(0, len(body), wide + 1):
        kind, row = body[r], bytearray(body[r + 1:r + 1 + wide])
        for k in range(len(row)):
            a, b, c = row[k - 1] if k else 0, last[k], last[k - 1] if k else 0
            p = a + b - c
            row[k] = (row[k] + (0, a, b, (a + b) // 2, min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2])[kind if kind < 5 else 0]) & 255
        out += row
        last = row + bytearray(wide - len(row))
    return bytes(out)


def _string(s: bytes, i: int):
    out, deep = bytearray(), 1
    while True:
        c = s[i]
        if c == 0x5c:
            i += 1
            m = re.compile(rb"[0-7]{1,3}").match(s, i)
            if m:
                out.append(int(m[0], 8) & 255)
                i = m.end()
                continue
            if s[i] in b"\r\n":
                i += 2 if s[i:i + 2] == b"\r\n" else 1
                continue
            out.append({0x6e: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12}.get(s[i], s[i]))
        elif c == 0x28:
            deep += 1
            out.append(c)
        elif c == 0x29:
            deep -= 1
            if not deep:
                return bytes(out), i + 1
            out.append(c)
        else:
            out.append(c)
        i += 1


def _font(pdf: _Reader, f) -> tuple[int, dict[int, str], dict[int, float], float]:
    """How many bytes a letter takes, what each one is, and how wide."""
    f = pdf.value(f) or {}
    two, names, wide, usual = f.get("Subtype") == "Type0", {}, {}, 500.0
    if two:
        kid = pdf.value((pdf.value(f.get("DescendantFonts")) or [None])[0]) or {}
        usual, w, k = pdf.value(kid.get("DW")) or 1000, pdf.value(kid.get("W")) or [], 0
        while k + 1 < len(w):
            a, b = pdf.value(w[k]), pdf.value(w[k + 1])
            if isinstance(b, list):
                wide |= {a + j: pdf.value(v) for j, v in enumerate(b)}
                k += 2
            else:
                wide |= {c: pdf.value(w[k + 2]) for c in range(a, min(b, a + 70000) + 1)} if k + 2 < len(w) else {}
                k += 3
    else:
        names = {c: bytes([c]).decode("cp1252", "ignore") for c in range(256)}
        e = pdf.value(f.get("Encoding"))
        if e == "MacRomanEncoding" or isinstance(e, dict) and e.get("BaseEncoding") == "MacRomanEncoding":
            names = {c: bytes([c]).decode("mac_roman") for c in range(256)}
        if isinstance(e, dict):
            from fontTools.agl import toUnicode
            at = 0
            for x in pdf.value(e.get("Differences")) or []:
                if isinstance(x, int):
                    at = x
                else:
                    names[at] = toUnicode(str(x)) or names.get(at, "")
                    at += 1
        first = pdf.value(f.get("FirstChar")) or 0
        wide = {first + j: pdf.value(v) for j, v in enumerate(pdf.value(f.get("Widths")) or [])}
    if "ToUnicode" in f:
        text = pdf.stream(f["ToUnicode"]).decode("latin-1")
        say = lambda h: bytes.fromhex(h).decode("utf-16-be", "ignore")
        for block in re.findall(r"beginbfchar(.*?)endbfchar", text, re.S):
            for a, b in re.findall(r"<([0-9A-Fa-f]+)>\s*<((?:[0-9A-Fa-f]{2})+)>", block):
                names[int(a, 16)] = say(b)
        for block in re.findall(r"beginbfrange(.*?)endbfrange", text, re.S):
            for a, b, c, many in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[(.*?)\])", block, re.S):
                a, b = int(a, 16), min(int(b, 16), int(a, 16) + 70000)
                if many:
                    names |= {a + j: say(h) for j, h in enumerate(re.findall(r"<((?:[0-9A-Fa-f]{2})+)>", many))}
                elif len(c) >= 4:
                    names |= {a + j: say(c[:-4]) + chr(int(c[-4:], 16) + j) for j in range(b - a + 1) if int(c[-4:], 16) + j < 0x110000}
    return (2 if two else 1), names, {k: v for k, v in wide.items() if isinstance(v, (int, float))}, float(usual)


def _times(a, b):
    return (a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3], a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5])


def _page(pdf: _Reader, body: bytes, own, fonts: dict, deep: int = 0, start=(1, 0, 0, 1, 0, 0)) -> list[tuple[float, float, float, str]]:
    """Every piece of text as (up, across, end, words)."""
    own = pdf.value(own) or {}
    table, forms = pdf.value(own.get("Font")) or {}, pdf.value(own.get("XObject")) or {}
    out, stack, saved, i = [], [], [], 0
    ctm, tm, line, font, size, lead, gap, word, stretch = start, (1, 0, 0, 1, 0, 0), (1, 0, 0, 1, 0, 0), None, 1.0, 0.0, 0.0, 0.0, 1.0

    def show(s):
        nonlocal tm
        if font is None or not isinstance(s, bytes):
            return
        n, names, wide, usual = font
        codes = [int.from_bytes(s[k:k + n], "big") for k in range(0, len(s) - n + 1, n)]
        text = "".join(names.get(c, "") for c in codes)
        far = sum(wide.get(c, usual) / 1000 * size + gap + (word if n == 1 and c == 32 else 0) for c in codes) * stretch
        a = _times(tm, ctm)
        tm = _times((1, 0, 0, 1, far, 0), tm)
        b = _times(tm, ctm)
        if text.strip():
            out.append((a[5], a[4], b[4], text) if abs(a[0]) >= abs(a[1]) else (-a[4], a[5], b[5], text))

    while True:
        while i < len(body) and body[i] in WHITE:
            i += 1
        if i >= len(body):
            break
        try:
            v, i = pdf._parse(body, i)
        except (ValueError, IndexError):
            i += 1
            continue
        if not isinstance(v, str) or isinstance(v, _Name):
            stack = [*stack[-50:], v]
            continue
        a, stack = stack, []
        try:
            if v == "BI":
                i = max(body.find(b"EI", i), i) + 2
            elif v == "q":
                saved.append((ctm, font, size, lead, gap, word, stretch))
            elif v == "Q" and saved:
                ctm, font, size, lead, gap, word, stretch = saved.pop()
            elif v == "cm":
                ctm = _times(a[-6:], ctm)
            elif v == "BT":
                tm = line = (1, 0, 0, 1, 0, 0)
            elif v == "Tf":
                key = repr(table.get(a[-2]))
                if key not in fonts:
                    fonts[key] = _font(pdf, table.get(a[-2]))
                font, size = fonts[key], a[-1]
            elif v in ("Td", "TD"):
                tm = line = _times((1, 0, 0, 1, a[-2], a[-1]), line)
                lead = -a[-1] if v == "TD" else lead
            elif v == "Tm":
                tm = line = tuple(a[-6:])
            elif v == "TL":
                lead = a[-1]
            elif v == "Tc":
                gap = a[-1]
            elif v == "Tw":
                word = a[-1]
            elif v == "Tz":
                stretch = a[-1] / 100
            elif v in ("T*", "'", '"'):
                tm = line = _times((1, 0, 0, 1, 0, -lead), line)
                if v != "T*":
                    show(a[-1])
            elif v == "Tj":
                show(a[-1])
            elif v == "TJ":
                for x in a[-1]:
                    if isinstance(x, (int, float)):
                        tm = _times((1, 0, 0, 1, -x / 1000 * size * stretch, 0), tm)
                    else:
                        show(x)
            elif v == "Do" and deep < 4:
                form = pdf.value(forms.get(a[-1]))
                if isinstance(form, tuple) and form[0].get("Subtype") == "Form":
                    at = [pdf.value(x) for x in pdf.value(form[0].get("Matrix")) or (1, 0, 0, 1, 0, 0)]
                    out += _page(pdf, pdf.stream(form), form[0].get("Resources") or own, fonts, deep + 1, _times(at, ctm))
        except (IndexError, TypeError, KeyError, ValueError, AttributeError):
            continue
    return out


def _lines(bits) -> str:
    """Pieces at the same height are one line, with wide gaps kept as columns."""
    rows: list[list] = []
    for up, a, b, text in sorted(bits, key=lambda r: (-r[0], r[1])):
        if rows and abs(rows[-1][0] - up) < 3:
            rows[-1][1].append((a, b, text))
        else:
            rows.append([up, [(a, b, text)]])
    out = []
    for _, parts in rows:
        line, end = "", None
        for a, b, text in sorted(parts):
            if end is not None and a - end > 1 and not line.endswith(" "):
                line += "   " if a - end > 12 else " "
            line, end = line + text, max(b, end) if end is not None else b
        out.append(line.strip())
    return "\n".join(filter(None, out)).translate(PLAIN)


def pages(path) -> list[str]:
    """The text of each page."""
    data = Path(path).read_bytes()
    if re.search(rb"/Encrypt\s+\d+\s+\d+\s+R", data):
        raise CommandError(f"{Path(path).name} is locked against copying, so its text can't be read here. Open it yourself and keep what you need as notes")
    pdf, fonts, out = _Reader(data), {}, []
    for p in pdf.pages():
        c = pdf.value(p.get("Contents"))
        body = b"\n".join(pdf.stream(x) for x in c) if isinstance(c, list) else pdf.stream(p.get("Contents"))
        out.append(_lines(_page(pdf, body, p.get("Resources"), fonts)))
    return out
