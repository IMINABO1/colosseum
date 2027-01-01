"""Draws a Drawing with the GPU: one triangle batch in painting order, then text."""
from __future__ import annotations

import functools
import math
import time

import blf
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from ..draw.display import Drawing, flow_dots, rgb, with_room

_shader = None
_cache: dict[int, tuple] = {}


def shader():
    """Every shape is a widened line or a filled triangle; edges fade over one pixel so nothing looks jagged."""
    global _shader
    if _shader is None:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("VEC4", "place")      # scale x, scale y, offset x, offset y in clip space
        info.push_constant("VEC4", "look")       # pixels per unit, alpha, unused
        info.vertex_in(0, "VEC2", "pos")
        info.vertex_in(1, "VEC2", "nrm")
        info.vertex_in(2, "VEC2", "wid")         # width, side
        info.vertex_in(3, "VEC4", "color")
        ifc = gpu.types.GPUStageInterfaceInfo("atlas_2d_iface")
        ifc.smooth("VEC4", "tint")
        ifc.smooth("VEC2", "edge")
        info.vertex_out(ifc)
        info.fragment_out(0, "VEC4", "frag")
        info.vertex_source("""
void main() {
  float hw = max(wid.x * look.x, 1.1) * 0.5;
  float reach = wid.x < 0.0 ? 0.0 : hw + 1.0;
  vec2 p = pos + nrm * (reach / look.x);
  tint = color;
  edge = vec2(wid.y * reach, wid.x < 0.0 ? 1e6 : hw);
  gl_Position = vec4(p * place.xy + place.zw, 0.0, 1.0);
}""")
        # The region's framebuffer encodes to sRGB on write, so it wants linear values.
        info.fragment_source("""
void main() {
  float a = clamp(edge.y + 0.5 - abs(edge.x), 0.0, 1.0);
  vec3 c = mix(tint.rgb / 12.92, pow((tint.rgb + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), tint.rgb));
  frag = vec4(c, tint.a * a * look.y);
}""")
        _shader = gpu.shader.create_from_info(info)
    return _shader


class Mesh:
    def __init__(self):
        self.pos, self.nrm, self.wid, self.col = [], [], [], []
        self.done = []          # finished stretches as arrays, in painting order

    def _close(self):
        if self.pos:
            self.done.append(tuple(np.array(v, np.float32) for v in (self.pos, self.nrm, self.wid, self.col)))
            self.pos, self.nrm, self.wid, self.col = [], [], [], []

    def _long_line(self, pts, w, c, joints):
        """The same shapes as line(), worked out all at once: a graph has thousands of points and is drawn again at every step of a zoom."""
        self._close()
        p = np.array(pts, np.float64)
        way = np.diff(p, axis=0)
        far = np.hypot(way[:, 0], way[:, 1])
        a, b, way = p[:-1][far > 1e-9], p[1:][far > 1e-9], way[far > 1e-9] / far[far > 1e-9, None]
        n = np.stack([-way[:, 1], way[:, 0]], 1)
        side = np.array([1, -1, 1, 1, -1, -1], np.float32)
        pos, nrm = np.stack([a, a, b, b, a, b], 1).reshape(-1, 2), (n[:, None] * side[None, :, None]).reshape(-1, 2)
        wid = np.stack([np.full(len(pos), w), np.tile(side, len(a))], 1)
        if joints and w > 0 and c[3] > .9:
            turn = 2 * np.pi * np.arange(11) / 10
            ring = np.stack([np.cos(turn), np.sin(turn)], 1) * w / 2
            fans = p[:, None] + np.stack([np.zeros((10, 2)), ring[:-1], ring[1:]], 1).reshape(1, 30, 2)
            pos = np.concatenate([pos, fans.reshape(-1, 2)])
            nrm = np.concatenate([nrm, np.zeros((len(p) * 30, 2))])
            wid = np.concatenate([wid, np.tile([-1.0, 0.0], (len(p) * 30, 1))])
        self.done.append(tuple(v.astype(np.float32) for v in (pos, nrm, wid, np.tile(c, (len(pos), 1)))))

    def _quad(self, a, b, n, w, c):
        P, m = self.pos, (-n[0], -n[1])
        for p, q, s in ((a, n, 1), (a, m, -1), (b, n, 1), (b, n, 1), (a, m, -1), (b, m, -1)):
            P.append(p)
            self.nrm.append(q)
            self.wid.append((w, s))
            self.col.append(c)

    def line(self, pts, w, c, joints=True):
        if len(pts) > 64:
            return self._long_line(pts, w, c, joints)
        for a, b in zip(pts, pts[1:]):
            d = math.dist(a, b)
            if d > 1e-9:
                self._quad(a, b, (-(b[1] - a[1]) / d, (b[0] - a[0]) / d), w, c)
        if joints and w > 0 and c[3] > .9:
            for p in pts:
                self.fan(p, w / 2, c, 10)

    def tri(self, a, b, d, c):
        for p in (a, b, d):
            self.pos.append(p)
            self.nrm.append((0, 0))
            self.wid.append((-1, 0))
            self.col.append(c)

    def fan(self, p, r, c, n=32):
        ring = [(p[0] + r * math.cos(2 * math.pi * i / n), p[1] + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            self.tri(p, a, b, c)
        return ring

    def poly(self, pts, fill, edge, w):
        if fill:
            if _convex(pts):
                for a, b in zip(pts[1:], pts[2:]):
                    self.tri(pts[0], a, b, fill)
            else:
                from mathutils.geometry import tessellate_polygon
                for t in tessellate_polygon([[(*p, 0) for p in pts]]):
                    self.tri(*(pts[i] for i in t), fill)
            if fill[3] > .99 and not edge:
                self.line([*pts, pts[0]], 0, fill, False)
        if edge:
            self.line([*pts, pts[0]], w, edge)

    def add(self, o):
        if o.kind == "line":
            self.line(o.pts, o.w, o.color)
        elif o.kind == "poly":
            self.poly(o.pts, o.color, o.edge, o.w)
        elif o.kind == "circle":
            n = 40
            p, r = o.pts[0], o.r
            ring = [(p[0] + r * math.cos(2 * math.pi * i / n), p[1] + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
            self.poly(ring, o.color, o.edge, o.w)

    def batch(self):
        self._close()
        if not self.done:
            return None
        return batch_for_shader(shader(), "TRIS", dict(zip(("pos", "nrm", "wid", "color"), map(np.concatenate, zip(*self.done)))))


def _convex(pts):
    sign = 0
    for a, b, c in zip(pts, pts[1:] + pts[:1], pts[2:] + pts[:2]):
        k = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(k) > 1e-9:
            if sign and (k > 0) != (sign > 0):
                return False
            sign = k
    return True


_pictures: dict[str, tuple | None] = {}


def picture(path: str, wide: int):
    """A picture file as (texture, width, height), scaled down to fit, or None if it can't be read."""
    key = f"{path}|{wide}"
    if key not in _pictures:
        if len(_pictures) > 40:
            _pictures.clear()
        try:
            from PIL import Image
            with Image.open(path) as im:
                im = im.convert("RGBA")
                im.thumbnail((wide, wide))
                a = np.asarray(im.transpose(Image.Transpose.FLIP_TOP_BOTTOM), np.float32) / 255
            h, w = a.shape[:2]
            _pictures[key] = gpu.types.GPUTexture((w, h), format="RGBA16F", data=gpu.types.Buffer("FLOAT", w * h * 4, a.ravel())), w, h
        except (OSError, ValueError):
            _pictures[key] = None
    return _pictures[key]


def draw_picture(texture, x, y, w, h):
    sh = gpu.shader.from_builtin("IMAGE")
    sh.uniform_sampler("image", texture)
    gpu.state.blend_set("ALPHA")
    batch_for_shader(sh, "TRI_FAN", {"pos": ((x, y), (x + w, y), (x + w, y + h), (x, y + h)), "texCoord": ((0, 0), (1, 0), (1, 1), (0, 1))}).draw(sh)


class View:
    """Pan and zoom of one editor. px per drawing unit, and the drawing point at the region's centre."""

    def __init__(self):
        self.k = 0.0
        self.cx = self.cy = 0.0
        self.scroll = self.beyond = 0.0       # graphs only: pixels scrolled down, and how many there are to scroll
        self.anim = None
        self.back = None        # where the button back to a lost drawing is, in pixels

    def to_px(self, region, p):
        return (p[0] - self.cx) * self.k + region.width / 2, (p[1] - self.cy) * self.k + region.height / 2

    def to_unit(self, region, x, y):
        return (x - region.width / 2) / self.k + self.cx, (y - region.height / 2) / self.k + self.cy

    def fit(self, region, box, pad=40):
        x0, y0, x1, y1 = box
        side = _overlap(region)
        w, h = max(region.width - side - 2 * pad, 50), max(region.height - 2 * pad, 50)
        self.k = min(w / max(x1 - x0, 1e-3), h / max(y1 - y0, 1e-3))
        self.cx, self.cy = (x0 + x1) / 2 + side / 2 / self.k, (y0 + y1) / 2

    def zoom(self, region, x, y, f):
        ax, ay = self.to_unit(region, x, y)
        self.k = max(.2, min(2000, self.k * f))
        bx, by = self.to_unit(region, x, y)
        self.cx += ax - bx
        self.cy += ay - by


def pinched(event) -> float:
    """How much larger a pinch makes things: as much as the fingers spread. Blender sends a spread of twice as far as 125 pixels to the left."""
    return 2 ** ((event.mouse_prev_x - event.mouse_x) / 125)


def _overlap(region):
    """Width the sidebar covers, since it floats over the drawing."""
    import bpy
    if not bpy.context.preferences.system.use_region_overlap or not bpy.context.area:
        return 0
    return sum(r.width for r in bpy.context.area.regions if r.type == "UI" and r.width > 1)


def paint(region, view: View, d: Drawing, t: float, over: Drawing | None = None):
    k, W, H = view.k, region.width, region.height
    place = (2 * k / W, 2 * k / H, -2 * view.cx * k / W, -2 * view.cy * k / H)
    sh = shader()
    if id(d) not in _cache or _cache[id(d)][0] is not d:
        a, b = Mesh(), Mesh()
        for o in d.ops:
            if o.kind != "text":
                (b if o.pulse else a).add(o)
        if len(_cache) > 12:
            _cache.clear()
        _cache[id(d)] = (d, a.batch(), b.batch())
    _, still, pulse = _cache[id(d)]
    x0, y0 = view.to_unit(region, 0, 0)
    x1, y1 = view.to_unit(region, W, H)
    back = Mesh()
    back.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], d.bg, None, 0)
    if d.grid:
        step = d.unit
        while step * k < 9:
            step *= 5
        for i in range(math.ceil(x0 / step), math.floor(x1 / step) + 1):
            back.line([(i * step, y0), (i * step, y1)], 0, d.grid, False)
        for i in range(math.ceil(y0 / step), math.floor(y1 / step) + 1):
            back.line([(x0, i * step), (x1, i * step)], 0, d.grid, False)

    def show(batch, alpha=1.0):
        if batch:
            gpu.state.blend_set("ALPHA")        # drawing text turns blending off
            sh.bind()
            sh.uniform_float("place", place)
            sh.uniform_float("look", (k, alpha, 0, 0))
            batch.draw(sh)

    show(back.batch())
    show(still)
    show(pulse, .55 + .45 * math.sin(t * 7))
    texts(region, view, [o for o in d.ops if o.kind == "text"])
    dots = Mesh()
    r = max(.13 * d.unit, 1.6 / k)
    for f in d.flows:
        c = (1.0, .25, .15, 1) if f.alarm else (1.0, .66, 0, 1)
        for p in flow_dots(f, t, d.unit):
            if x0 < p[0] < x1 and y0 < p[1] < y1:
                dots.fan(p, r * 1.35, (.35, .16, 0, .9), 12)
                dots.fan(p, r, c, 12)
    show(dots.batch())
    for tag in d.tags:
        label(region, view, tag.at, tag.text, tag.size * k, tag.color, tag.edge, tag.fill)
    if over:
        m = Mesh()
        for o in over.ops:
            if o.kind != "text":
                m.add(o)
        show(m.batch())
        texts(region, view, [o for o in over.ops if o.kind == "text"])
    gpu.state.blend_set("NONE")


NAMES = 9, 13       # px: the least and the most that names are drawn with, before the scale of the interface


def texts(region, view, ops):
    import bpy
    s, names, spots = bpy.context.preferences.system.ui_scale, [], []
    for o in ops:
        px = o.size * view.k * 1.35
        if px < 5:
            continue
        x, y = view.to_px(region, o.pts[0])
        if not (-600 < x < region.width + 600 and -100 < y < region.height + 100):
            continue
        if o.name:
            px = min(max(px, NAMES[0] * s), NAMES[1] * s)
            blf.size(0, round(px))
            wide = blf.dimensions(0, o.text)[0] + 4 * s
            left = x - {"l": 0, "c": wide / 2, "r": wide}[o.ax]
            names.append((x, y, px, o))
            spots.append((left, y, left + wide, y + px))
            continue
        draw_text(x, y, o.text, px, o.color, o.ax, o.ay, o.rot, o.bold)
    for x, y, px, o in (names[i] for i in with_room(spots)):
        draw_text(x, y, o.text, px, o.color, o.ax, o.ay, o.rot, o.bold)


@functools.lru_cache(maxsize=1500)
def wrap(text, width, size) -> list[str]:
    blf.size(0, size)
    out = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            trial = f"{line} {word}" if line else word
            if blf.dimensions(0, trial)[0] <= width:
                line = trial
                continue
            if line:
                out.append(line)
            while blf.dimensions(0, word)[0] > width and len(word) > 4:
                n = len(word)
                while n > 1 and blf.dimensions(0, word[:n])[0] > width:
                    n -= max(1, n // 12)
                out.append(word[:n])
                word = word[n:]
            line = word
        out.append(line)
    return out


def floor(region, y) -> float:
    """y, or the height just above the box in which Blender shows the last action's settings, since that covers what is drawn there."""
    import bpy
    k = bpy.context.preferences.system.ui_scale
    return max([y, *(r.y - region.y + r.height + 8 * k for r in bpy.context.area.regions if r.type == "HUD" and r.width > 1 and r.height > 1)])


def beside(region, text, size) -> list[str]:
    """The text in rows that end before the side panel."""
    return wrap(text, max(region.width - _overlap(region) - 48, 12 * size), size)


def notes(region, y):
    """What Atlas last said, at the bottom left, and the last alert above it."""
    from .state import S
    note(region, S.alarm, note(region, S.message, floor(region, y)))


def note(region, message: tuple[str, bool, float], y) -> float:
    """One message for as long as it takes to read, and the height above it. message: (words, whether it's a refusal, when)."""
    import bpy
    text, bad, at = message
    if not text or time.time() - at > max(9 if bad else 4, 2 + len(text) / 12):
        return y
    k = bpy.context.preferences.system.ui_scale
    size, lead = max(round(13 * k), 4), 18 * k      # as draw_text rounds it, or the box is too narrow
    rows = beside(region, text, size)
    blf.size(0, size)
    box(region, 12, y, max(blf.dimensions(0, r)[0] for r in rows) + 24, len(rows) * lead + 8 * k, rgb("#b3261e") if bad else rgb("#1f2937"), None, 6)
    for i, r in enumerate(reversed(rows)):
        draw_text(24, y + 8 * k + i * lead, r, size, (1, 1, 1, 1))
    return y + len(rows) * lead + 14 * k


def draw_text(x, y, text, px, color, ax="l", ay="b", rot=0.0, bold=False):
    px = min(max(round(px), 4), 300)        # each size gets its own glyph cache, and a huge one overflows it
    blf.size(0, px)
    blf.color(0, *color)
    w, _ = blf.dimensions(0, text)
    h = px * .72
    dx = {"l": 0, "c": -w / 2, "r": -w}[ax]
    dy = {"b": 0, "c": -h / 2, "t": -h}[ay]
    if rot:
        a = math.radians(rot)
        dx, dy = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
        blf.enable(0, blf.ROTATION)
        blf.rotation(0, a)
    blf.position(0, x + dx, y + dy, 0)
    blf.draw(0, text)
    if bold and px >= 9:
        blf.position(0, x + dx + px * .035, y + dy, 0)
        blf.draw(0, text)
    if rot:
        blf.disable(0, blf.ROTATION)
    return w


def label(region, view, at, text, px, color, edge, fill):
    """A small boxed value that stays readable however far out you zoom."""
    px = min(max(round(px * 1.35), 10), 60)
    x, y = view.to_px(region, at)
    if not (0 < x < region.width and 0 < y < region.height):
        return
    blf.size(0, px)
    w = blf.dimensions(0, text)[0]
    box(region, x - w / 2 - px * .4, y - px * .65, w + px * .8, px * 1.3, fill, edge, px * .3)
    draw_text(x, y, text, px, color, "c", "c")


def box(region, x, y, w, h, fill, edge=None, r=0.0, lw=1.0):
    """A rounded rectangle in pixels."""
    from ..draw.display import rounded
    m = Mesh()
    m.poly(rounded(x, y, w, h, r) if r else [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fill, edge, lw)
    pixels(region, m)


def pixels(region, m: Mesh, alpha=1.0):
    b = m.batch()
    if b:
        gpu.state.blend_set("ALPHA")
        sh = shader()
        sh.bind()
        sh.uniform_float("place", (2 / region.width, 2 / region.height, -1, -1))
        sh.uniform_float("look", (1, alpha, 0, 0))
        b.draw(sh)
