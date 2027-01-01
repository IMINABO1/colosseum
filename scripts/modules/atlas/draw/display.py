"""A drawing as plain shapes. Blender draws it on the GPU; render_png gives agents the same picture."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


def rgb(h: str, a: float = 1.0) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


def fade(c, a):
    return (*c[:3], c[3] * a if len(c) > 3 else a)


def mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3)) + (1.0,)


@dataclass
class Op:
    kind: str                       # line, poly, circle or text
    pts: list
    color: tuple | None = None      # line and text colour, or fill
    w: float = 0.0                  # line width in drawing units
    edge: tuple | None = None
    r: float = 0.0
    text: str = ""
    size: float = 1.0               # text height
    ax: str = "l"
    ay: str = "c"
    rot: float = 0.0
    bold: bool = False
    pulse: bool = False
    name: bool = False              # text that says what something is. Where there are many it is left out until there is room, and it never gets large


@dataclass
class Hit:
    tag: str
    kind: str                       # box, line or point
    pts: list
    rank: int = 0


@dataclass
class Flow:
    pts: list
    amps: float                     # positive along pts
    tag: str = ""
    alarm: bool = False


@dataclass
class Tag:
    """A small value box, kept above the moving charges."""
    at: tuple
    text: str
    size: float
    color: tuple
    edge: tuple
    fill: tuple = (1, 1, 1, 1)


def with_room(boxes: list[tuple[float, float, float, float]]) -> list[int]:
    """Which of these boxes don't lie over an earlier one that is shown."""
    high, rows, out = max((y1 - y0 for _, y0, _, y1 in boxes), default=1) or 1, {}, []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        mine = range(math.floor(y0 / high), math.floor(y1 / high) + 1)
        if not any(x0 < b and a < x1 and y0 < d and c < y1 for r in mine for a, c, b, d in rows.get(r, ())):
            out.append(i)
            for r in mine:
                rows.setdefault(r, []).append((x0, y0, x1, y1))
    return out


@dataclass
class Drawing:
    bg: tuple = (1, 1, 1, 1)
    grid: tuple | None = None
    unit: float = 1.0
    ops: list[Op] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    flows: list[Flow] = field(default_factory=list)
    tags: list[Tag] = field(default_factory=list)
    pulse: bool = False
    extent: tuple | None = None

    def line(self, pts, color, w=.1):
        if len(pts) > 1:
            self.ops.append(Op("line", [tuple(map(float, p)) for p in pts], color, w, pulse=self.pulse))

    def poly(self, pts, fill=None, edge=None, w=.1):
        self.ops.append(Op("poly", [tuple(map(float, p)) for p in pts], fill, w, edge, pulse=self.pulse))

    def rect(self, x, y, w, h, fill=None, edge=None, lw=.1, round=0.0):
        self.poly(rounded(x, y, w, h, round) if round else [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fill, edge, lw)

    def circle(self, x, y, r, fill=None, edge=None, w=.1):
        self.ops.append(Op("circle", [(float(x), float(y))], fill, w, edge, float(r), pulse=self.pulse))

    def text(self, x, y, text, size, color, ax="l", ay="c", rot=0.0, bold=False, name=False):
        if text:
            self.ops.append(Op("text", [(float(x), float(y))], color, text=str(text), size=size, ax=ax, ay=ay, rot=rot, bold=bold, pulse=self.pulse, name=name))

    def hit(self, tag, kind, pts, rank=0):
        self.hits.append(Hit(tag, kind, [tuple(map(float, p)) for p in pts], rank))

    def pick(self, x, y, tol, kinds=None) -> str | None:
        """What is under the cursor: pins win over wires, wires over bodies."""
        best = None
        for h in self.hits:
            if kinds and h.tag.split(":")[0] not in kinds:
                continue
            d = _hit_distance(h, x, y)
            if d <= (tol if h.kind != "box" else 0) and (best is None or (h.rank, -d) > best[0]):
                best = ((h.rank, -d), h.tag)
        return best[1] if best else None

    def within(self, x0, y0, x1, y1, kinds) -> list[str]:
        """Everything drawn completely inside a rectangle."""
        spans: dict[str, list] = {}
        for h in self.hits:
            if h.tag.split(":")[0] in kinds:
                spans.setdefault(h.tag, []).extend(h.pts)
        return [t for t, pts in spans.items() if all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in pts)]

    def lost(self, x0, y0, x1, y1, small) -> bool:
        """Whether nothing in it is between these corners, or all of it is smaller than this."""
        spans = [[f(p[i] for p in h.pts) for f, i in ((min, 0), (min, 1), (max, 0), (max, 1))] for h in self.hits if h.pts]
        if not spans:
            return False
        a, b, c, d = (f(s) for f, s in zip((min, min, max, max), zip(*spans)))
        return max(c - a, d - b) < small or not any(a <= x1 and c >= x0 and b <= y1 and d >= y0 for a, b, c, d in spans)

    def box(self, tags=None):
        if tags is None and self.extent:
            return self.extent
        pts = [p for h in self.hits if tags is None or h.tag in tags for p in h.pts]
        if not pts and tags is None:
            pts = [p for o in self.ops for p in o.pts]
        if not pts:
            return None
        return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def rounded(x, y, w, h, r, n=5):
    r = min(r, w / 2, h / 2)
    out = []
    for cx, cy, a0 in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


def soften(pts, r, n=5):
    """Round the corners of a path, the way a real wire bends."""
    if len(pts) < 3:
        return list(pts)
    out = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        la, lc = math.dist(a, b), math.dist(b, c)
        k = min(r, la / 2, lc / 2)
        if k < 1e-6:
            out.append(b)
            continue
        p = (b[0] + (a[0] - b[0]) * k / la, b[1] + (a[1] - b[1]) * k / la)
        q = (b[0] + (c[0] - b[0]) * k / lc, b[1] + (c[1] - b[1]) * k / lc)
        for i in range(n + 1):
            t = i / n
            out.append(tuple((1 - t) ** 2 * p[j] + 2 * t * (1 - t) * b[j] + t * t * q[j] for j in (0, 1)))
    return out + [pts[-1]]


def _hit_distance(h: Hit, x, y):
    if h.kind == "point":
        return math.dist(h.pts[0], (x, y))
    if h.kind == "box":
        (x0, y0), (x1, y1) = h.pts
        return 0 if x0 <= x <= x1 and y0 <= y <= y1 else 1e9
    best = 1e9
    for a, b in zip(h.pts, h.pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dy * dy
        t = 0 if l2 == 0 else max(0, min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / l2))
        best = min(best, math.hypot(x - a[0] - t * dx, y - a[1] - t * dy))
    return best


def along(pts, s):
    """Point at distance s along a path."""
    for a, b in zip(pts, pts[1:]):
        d = math.dist(a, b)
        if s <= d and d > 0:
            return a[0] + (b[0] - a[0]) * s / d, a[1] + (b[1] - a[1]) * s / d
        s -= d
    return pts[-1]


def length(pts):
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def flow_dots(flow: Flow, t: float, unit: float) -> list[tuple]:
    """Where the moving charges are at time t. Speed grows with the logarithm of the current."""
    if abs(flow.amps) < 1e-7 or len(flow.pts) < 2:
        return []
    pts = flow.pts if flow.amps > 0 else flow.pts[::-1]
    gap = 1.6 * unit
    speed = unit * (1.0 + 1.3 * max(0.0, math.log10(abs(flow.amps) / 1e-5)))
    if flow.alarm:
        gap, speed = .8 * unit, speed * 2.2
    total, s, out = length(pts), (t * speed) % gap, []
    while s < total:
        out.append(along(pts, s))
        s += gap
    return out


_fonts: dict = {}


def _font(px: int, bold: bool):
    from PIL import ImageFont
    if (px, bold) not in _fonts:
        root = Path(__file__).resolve().parents[4]
        names = [root / "datafiles" / "fonts" / "Inter.woff2", root / "release" / "datafiles" / "fonts" / "Inter.woff2"]
        f = next((ImageFont.truetype(str(p), px) for p in names if p.exists()), None) or ImageFont.load_default(px)
        if bold:
            try:
                f.set_variation_by_axes([14, 650])
            except (OSError, ValueError, AttributeError):
                pass
        _fonts[px, bold] = f
    return _fonts[px, bold]


def render_png(d: Drawing, path, width=1600, box=None, margin=1.0, flow_time: float | None = 0.4):
    im = picture(d, width, box, margin, flow_time)
    im.save(path)
    return im.size


def picture(d: Drawing, width=1600, box=None, margin=1.0, flow_time: float | None = None):
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = box or d.box() or (0, 0, 10, 10)
    m = margin * d.unit
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    ss = 2
    k = width * ss / (x1 - x0)
    if (y1 - y0) * k > 2400 * ss:
        k = 2400 * ss / (y1 - y0)
    W, H = max(int((x1 - x0) * k), 2), max(int((y1 - y0) * k), 2)
    im = Image.new("RGB", (W, H), tuple(int(c * 255) for c in d.bg[:3]))
    g = ImageDraw.Draw(im, "RGBA")
    T = lambda p: ((p[0] - x0) * k, H - (p[1] - y0) * k)
    C = lambda c: tuple(int(max(0, min(1, v)) * 255) for v in c)
    for o in d.ops:
        if o.kind == "line":
            pts, w = [T(p) for p in o.pts], max(ss, round(o.w * k))
            g.line(pts, fill=C(o.color), width=w, joint="curve")
            if w > 3 and o.color[3] > .9:
                for p in (pts[0], pts[-1]):
                    g.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=C(o.color))
        elif o.kind == "poly":
            pts = [T(p) for p in o.pts]
            if o.color:
                g.polygon(pts, fill=C(o.color))
            if o.edge:
                g.line(pts + pts[:2], fill=C(o.edge), width=max(ss, round(o.w * k)), joint="curve")
        elif o.kind == "circle":
            (cx, cy), r = T(o.pts[0]), o.r * k
            g.ellipse([cx - r, cy - r, cx + r, cy + r], fill=C(o.color) if o.color else None, outline=C(o.edge) if o.edge else None, width=max(ss, round(o.w * k)))
        else:
            px = round(o.size * k * 1.35)
            if px < 7:
                continue
            anchor = {"l": "l", "c": "m", "r": "r"}[o.ax] + {"b": "s", "c": "m", "t": "a"}[o.ay]
            f = _font(px, o.bold)
            p = T(o.pts[0])
            if o.rot:
                b = f.getbbox(o.text, anchor=anchor)
                s = int(max(map(abs, b))) * 2 + 8
                t = Image.new("L", (s, s), 0)
                ImageDraw.Draw(t).text((s / 2, s / 2), o.text, font=f, fill=255, anchor=anchor)
                t = t.rotate(o.rot, center=(s / 2, s / 2))
                im.paste(Image.new("RGB", (s, s), C(o.color)[:3]), (int(p[0] - s / 2), int(p[1] - s / 2)), t)
                g = ImageDraw.Draw(im, "RGBA")
            else:
                g.text(p, o.text, font=f, fill=C(o.color), anchor=anchor)
    if flow_time is not None:
        for f in d.flows:
            for p in flow_dots(f, flow_time, d.unit):
                (cx, cy), r = T(p), .15 * d.unit * k
                g.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 60, 40, 255) if f.alarm else (255, 170, 0, 255), outline=(120, 60, 0, 255))
    for tag in d.tags:
        size = tag.size * k
        f = _font(max(8, round(size * 1.35)), True)
        cx, cy = T(tag.at)
        w, h = f.getlength(tag.text) / 2 + size * .5, size * .95
        g.rounded_rectangle([cx - w, cy - h, cx + w, cy + h], size * .5, fill=C(tag.fill), outline=C(tag.edge), width=ss)
        g.text((cx, cy), tag.text, font=f, fill=C(tag.color), anchor="mm")
    return im.resize((W // ss, H // ss), Image.LANCZOS)
