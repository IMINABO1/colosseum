"""History as glowing threads: a strip under the drawing where every version is a knot, and going back to one and changing something forks a new thread."""
from __future__ import annotations

import math
import time

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from ..draw.display import rgb
from ..loom import Knot, Loom, weave
from . import gpu2d, history, motion
from .state import S, VIEW_OF, redraw, view_of, while_shown

TREE, SHARE = "AtlasLoomTree", .4
GOLD = (1.0, .74, .34)
COLOURS = [(.25, .85, .78), (.62, .50, 1.0), (1.0, .48, .42), (.35, .66, 1.0), (.52, .90, .50), (.96, .50, .82)]
DARK, INK, FAINT = (.018, .026, .038, 1), rgb("#e8ebf0"), rgb("#8b94a3")
FOOT = 27               # height of the line of text at the bottom
STEPS = 14              # pieces of a thread between two knots
_state = {"key": None, "loom": Loom([], {}, None), "hover": None, "open": False, "came": None, "tab": "", "began": time.time()}
_shaders: dict = {}


def _shader(kind: str):
    if kind in _shaders:
        return _shaders[kind]
    info, ifc = gpu.types.GPUShaderCreateInfo(), gpu.types.GPUStageInterfaceInfo(f"atlas_loom_{kind}")
    info.push_constant("VEC4", "place")     # scale and offset from pixels to clip space
    if kind == "thread":
        info.push_constant("FLOAT", "time")
    info.vertex_in(0, "VEC2", "pos")
    info.vertex_in(1, "VEC4", "how")
    info.vertex_in(2, "VEC4", "color")
    ifc.smooth("VEC4", "tint")
    ifc.smooth("VEC4", "at")
    info.vertex_out(ifc)
    info.fragment_out(0, "VEC4", "frag")
    if kind == "thread":        # how: across from -1 to 1, half width, how far it strays, which fibre
        info.vertex_source("""
void main() {
  float x = pos.x;
  float stray = sin(x * 0.021 + how.w * 2.4 + time * 0.55) + 0.55 * sin(x * 0.047 - how.w * 1.7 - time * 0.35);
  vec2 p = pos + vec2(0.0, how.z * stray + how.x * how.y);
  tint = color;
  at = vec4(how.x, x, how.w, how.y);
  gl_Position = vec4(p * place.xy + place.zw, 0.0, 1.0);
}""")
        info.fragment_source("""
void main() {
  float s = abs(at.x);
  float core = smoothstep(2.0 / at.w, 0.4 / at.w, s);
  float glow = pow(max(1.0 - s, 0.0), 2.6) * 0.22;
  float beam = pow(0.5 + 0.5 * sin(at.y * 0.018 - time * 1.5 + at.z * 2.1), 10.0);
  vec3 c = pow(tint.rgb, vec3(2.2));
  frag = vec4(mix(c, vec3(1.0), core * beam * 0.55) * (core * (0.5 + 0.9 * beam) + glow * (0.7 + beam)), 1.0) * tint.a;
}""")
    else:                       # how: across and up in pixels, radius, hollow
        info.vertex_source("""
void main() {
  tint = color;
  at = how;
  gl_Position = vec4((pos + how.xy) * place.xy + place.zw, 0.0, 1.0);
}""")
        info.fragment_source("""
void main() {
  float d = length(at.xy);
  float disc = clamp(at.z + 0.5 - d, 0.0, 1.0);
  float hole = at.w * clamp(at.z - 1.6 - d, 0.0, 1.0);
  float halo = 0.3 * exp(-max(d - at.z, 0.0) / (at.z * 0.9)) * (1.0 - disc) * clamp(4.0 - d / at.z, 0.0, 1.0);
  vec3 c = pow(tint.rgb, vec3(2.2));
  float a = disc * tint.a;
  frag = vec4(c * (a * (1.0 - hole) + halo * tint.a) + vec3(0.002, 0.003, 0.005) * hole * a, a);
}""")
    _shaders[kind] = gpu.shader.create_from_info(info)
    return _shaders[kind]


def _show(region, kind, pos, how, color, blend="ADDITIVE_PREMULT", dx=0.0, dy=0.0):
    if not len(pos):
        return
    sh = _shader(kind)
    b = batch_for_shader(sh, "TRIS", {"pos": pos.astype(np.float32), "how": how.astype(np.float32), "color": color.astype(np.float32)})
    gpu.state.blend_set(blend)
    sh.bind()
    sh.uniform_float("place", (2 / region.width, 2 / region.height, 2 * dx / region.width - 1, 2 * dy / region.height - 1))
    if kind == "thread":
        sh.uniform_float("time", (time.time() - _state["began"]) % 3600)
    b.draw(sh)


def _read() -> Loom:
    history._read()
    rows = history._list
    key = rows["key"], rows["now"], len(rows["log"]), tuple(v.name for v in rows["log"] if v.name)
    if key != _state["key"]:
        grew = _state["key"] is not None and rows["key"] and _state["key"][0] and _state["key"][0][0] == rows["key"][0]
        _state.update(key=key, loom=weave(rows["log"], rows["now"]), hover=None)
        for v in _views():
            v.goal = _keep_seen if grew else None
            if not grew:
                v.k = 0
    return _state["loom"]


def _views():
    from . import edit2d
    return [v for (_, kind), v in edit2d.VIEWS.items() if kind == TREE]


def _scale() -> float:
    return bpy.context.preferences.system.ui_scale


def _middle(region) -> float:
    return (region.height + FOOT * _scale()) / 2


def _pitch(region, loom) -> float:
    low, high = loom.lanes
    return min(max((region.height - 60 * _scale()) / (high - low + 1), 28 * _scale()), 92 * _scale())


def _fit(region, v, loom):
    """All of it if the knots don't crowd, or else the newest part."""
    s, W = _scale(), region.width
    v.k = min(max((W - 200 * s) / max(loom.deep, 1), 30 * s), 130 * s)
    v.cx = loom.deep / 2 if loom.deep * v.k <= W - 190 * s else (loom.now.depth if loom.now else loom.deep) - (W / 2 - 150 * s) / v.k
    v.cy = sum(loom.lanes) / 2
    v.cy, v.goal = _keep_seen(region, v, loom)[1], None


def _keep_seen(region, v, loom):
    """Where to move so that the design as it is now is on screen."""
    if not loom.now:
        return v.cx, v.cy
    room = max(region.width / 2 - 150 * _scale(), 40) / v.k
    tall = max(region.height - _middle(region) - 32 * _scale(), 10) / _pitch(region, loom)
    return min(max(v.cx, loom.now.depth - room), loom.now.depth + room), min(max(v.cy, loom.now.lane - tall), loom.now.lane + tall)


def _glide(region, v, loom):
    if (goal := getattr(v, "goal", None)) is None:
        return
    x, y = goal(region, v, loom)
    v.cx += (x - v.cx) * .22
    v.cy += (y - v.cy) * .22
    if abs(x - v.cx) * v.k < .5 and abs(y - v.cy) * 50 < .5:
        v.cx, v.cy, v.goal = x, y, None


def _bow(x):
    """The slow bend all threads share, so they don't look ruled."""
    return 5 * np.sin(np.asarray(x) * .0061 + .8)


def _spot(region, v, loom, k: Knot) -> tuple[float, float]:
    """Where a knot is, in pixels."""
    x = k.depth * v.k
    return x - v.cx * v.k + region.width / 2, float((k.lane - v.cy) * _pitch(region, loom) + _middle(region) + _bow(x))


def _colour(k: Knot):
    return GOLD if k.lived else COLOURS[k.thread % len(COLOURS)]


def _threads(region, v, loom):
    """Every piece of thread in view, as arrays: a bundle of fibres that stray around each other."""
    s, step, pitch = _scale(), v.k, _pitch(region, loom)
    lo, hi = v.cx - region.width / 2 / step - 1, v.cx + region.width / 2 / step + 1
    rows = []           # x0, y0, x1, y1, colour, alpha at each end, stray at each end, fibres
    for k in loom.knots:
        c = _colour(k)
        a, wide, many = (1.0, 4.2, 8) if k.lived else (.62, 2.4, 4)
        if k.parent and lo <= k.depth <= hi + 1:
            p = k.parent
            start = 4.2 if p.lived else 2.4
            rows.append((p.depth, p.lane, k.depth, k.lane, c, a, a, start, wide, many))
        if not k.parent and lo <= k.depth + 2 and k.depth <= hi:
            rows.append((k.depth - 1.6, k.lane, k.depth, k.lane, c, 0, a, 16, wide, many + 4))
        if k.tip and lo <= k.depth + 2 and k.depth <= hi:
            far = k is loom.now
            rows.append((k.depth, k.lane, k.depth + (2.4 if far else .8), k.lane, c, a, 0, wide, 20 if far else 5, many + 4 if far else many))
    if not rows:
        return np.zeros((0, 2)), np.zeros((0, 4)), np.zeros((0, 4))
    n = np.array([r[9] for r in rows])
    which = np.repeat(np.arange(len(rows)), n)
    fibre = np.concatenate([np.arange(m) for m in n]).astype(float)
    num = np.array([[*r[:4], *r[5:9]] for r in rows], float)[which]
    tint = np.array([r[4] for r in rows])[which]
    paler = (.25 * ((fibre * 7) % 5) / 4)[:, None]
    tint = tint * (1 - paler) + paler
    t = np.linspace(0, 1, STEPS + 1)[None]
    x = (num[:, 0:1] + (num[:, 2:3] - num[:, 0:1]) * t) * step
    ease = t * t * (3 - 2 * t)
    y = (num[:, 1:2] + (num[:, 3:4] - num[:, 1:2]) * ease) * pitch + _bow(x)
    alpha = num[:, 4:5] + (num[:, 5:6] - num[:, 4:5]) * t
    stray = (num[:, 6:7] + (num[:, 7:8] - num[:, 6:7]) * ease) * s
    half = np.where(fibre % 3 == 0, 5.5, 3.6) * s
    take = np.array([(0, 1), (0, -1), (1, 1), (1, 1), (0, -1), (1, -1)])
    i = np.arange(STEPS)[:, None] + take[None, :, 0]
    side = np.broadcast_to(take[None, :, 1], i.shape)
    m = len(which)
    pos = np.stack([x[:, i], y[:, i]], -1).reshape(-1, 2)
    full = lambda a: np.broadcast_to(a, (m, *i.shape)).reshape(-1)
    how = np.stack([full(side[None]), full(half[:, None, None]), stray[:, i].reshape(-1), full(fibre[:, None, None])], 1)
    color = np.concatenate([np.repeat(tint, STEPS * 6, 0), .8 * alpha[:, i].reshape(-1, 1)], 1)
    return pos, how, color


def _discs(spots):
    """spots: x, y, radius, hollow, colour with alpha."""
    if not spots:
        return np.zeros((0, 2)), np.zeros((0, 4)), np.zeros((0, 4))
    corner = np.array([(-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)], float)
    a = np.array([(x, y, r, h, *c) for x, y, r, h, c in spots], float)
    a = np.repeat(a, 6, 0)
    how = np.concatenate([np.tile(corner, (len(spots), 1)) * a[:, 2:3] * 4, a[:, 2:4]], 1)
    return a[:, :2], how, a[:, 4:]


def _gate(region, x, y, s, t):
    """Turning rings around the design as it is now, which the threads run through."""
    m = gpu2d.Mesh()
    for i, (r, gap, speed) in enumerate(((17, .9, .5), (22, 1.7, -.33), (27, .6, .21))):
        a = np.linspace(0, 2 * math.pi - gap, 72) + t * speed + i
        pts = np.stack([x + np.cos(a) * r * s * .5, y + np.sin(a) * r * s], 1)
        m.line(pts, (1.8 - .35 * i) * s, (*GOLD, .85 - .2 * i), False)
    gpu2d.pixels(region, m)


def picked(loom) -> Knot | None:
    n = S.looking.number if S.looking else history._list["picked"]
    return loom.at.get(n) or loom.now


def _title(k: Knot) -> str:
    return history.title(k.version) if not k.name else k.name[:1].upper() + k.name[1:]


def draw(region, v):
    s, W, H = _scale(), region.width, region.height
    gpu2d.box(region, 0, 0, W, H, DARK)
    if not history._ready():
        gpu2d.draw_text(W / 2, H / 2, "Getting the earlier versions ready…", 14 * s, FAINT, "c", "c")
        return
    loom = _read()
    if not loom.knots:
        wrong = history._list["wrong"]
        gpu2d.draw_text(W / 2, H / 2, f"The versions can't be read: {wrong}" if wrong else "Every change you or the assistant makes becomes a point here.", 14 * s, FAINT, "c", "c")
        return
    if not v.k:
        _fit(region, v, loom)
    _glide(region, v, loom)
    t = time.time() - _state["began"]
    _show(region, "thread", *_threads(region, v, loom), "ADDITIVE_PREMULT", W / 2 - v.cx * v.k, _middle(region) - v.cy * _pitch(region, loom))
    chosen, over, spots, seen = picked(loom), _state["hover"], [], []
    for k in loom.knots:
        x, y = _spot(region, v, loom, k)
        if not -40 < x < W + 40:
            continue
        seen.append((k, x, y))
        big = 1.5 if k in (chosen, over) else 1.25 if k.name or k is loom.now else 1
        shade = tuple(c + (1 - c) * (.75 if k in (chosen, over) else .3) for c in _colour(k))
        spots.append((x, y, 4.3 * s * big, k.version.author == "you" and k is not loom.now, (*shade, 1.0 if k.lived or k in (chosen, over) else .8)))
    if loom.now:
        _gate(region, *_spot(region, v, loom, loom.now), s, t)
    _show(region, "disc", *_discs(spots), "ALPHA_PREMULT")
    if chosen:
        m, (x, y) = gpu2d.Mesh(), _spot(region, v, loom, chosen)
        m.poly([(x + 11 * s * math.cos(a), y + 11 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40, False)], None, (1, 1, 1, .95), 1.6 * s)
        gpu2d.pixels(region, m)
    _labels(region, loom, seen, chosen, over, s)
    _words(region, loom, over, s)
    gpu.state.blend_set("NONE")


def _labels(region, loom, seen, chosen, over, s):
    """Titles where there is room: first what matters most, then the newest."""
    size, taken = 12 * s, [(x - 8 * s, y - 8 * s, x + 8 * s, y + 8 * s, k) for k, x, y in seen]
    taken += [(0, 0, region.width, 30 * s, None), *((x - 15 * s, y - 29 * s, x + 15 * s, y + 29 * s, k) for k, x, y in seen if k is loom.now)]
    rank = lambda k: (k is not over, k is not chosen, k is not loom.now, not k.name, not k.tip, -k.version.number)
    for k, x, y in sorted(seen, key=lambda q: rank(q[0])):
        must = k in (over, chosen, loom.now) or k.name
        text = history._cut(_title(k), (320 if k is over else 170) * s, bpy.context, size)
        w = blf.dimensions(0, text)[0]
        side = -1 if k.lane < 0 or k.lane == 0 and k.depth % 2 else 1
        near = 36 if k is loom.now else 21
        for off in (near * side, -near * side, *([(near + 17) * side, -(near + 17) * side] if must else [])):
            yy = y + off * s
            b = (x - w / 2 - 8 * s, yy - size * .8, x + w / 2 + 8 * s, yy + size * .8)
            if b[1] < 0 or b[3] > region.height or any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3] and q[4] is not k for q in taken):
                continue
            taken.append((*b, None))
            strong = k in (over, chosen)
            if strong:
                gpu2d.box(region, b[0], b[1], b[2] - b[0], b[3] - b[1], (.09, .12, .17, .96), None, 5 * s)
            gpu2d.draw_text(x, yy, text, size, INK if strong or k.name or k is loom.now else (*FAINT[:3], .95 if k.lived else .75), "c", "c", bold=bool(k.name))
            break


def _words(region, loom, over, s):
    k = over
    if k:
        who = "you" if k.version.author == "you" else "the assistant"
        note = f"    {k.version.note[:1].upper() + k.version.note[1:]}" if k.name else ""
        line = f"Version {k.version.number}, by {who}, {history.day(k.version.time)} {history.clock(k.version.time)}{note}"
    else:
        n = loom.threads
        line = "Click a point to see that version. Use it and change something, and a new branch grows there." + (f"    {n} branches" if n > 1 else "")
    gpu2d.box(region, 0, 0, region.width, FOOT * s, (*DARK[:3], .88))
    gpu2d.draw_text(14, 12, line, 12.5 * s, INK if k else FAINT)


def under(context, event) -> Knot | None:
    """The knot at the mouse."""
    from .edit2d import view_for
    v, loom, s = view_for(context.area), _state["loom"], _scale()
    if not v.k:
        return None
    m = event.mouse_region_x, event.mouse_region_y
    best = min(((math.dist(m, _spot(context.region, v, loom, k)), i) for i, k in enumerate(loom.knots)), default=(1e9, 0))
    return loom.knots[best[1]] if best[0] < 15 * s else None


def hover(context, event):
    k = under(context, event)
    if k is not _state["hover"]:
        _state["hover"] = k
        context.area.tag_redraw()


def zoom(context, v, x, f):
    if not v.k:
        return
    at = (x - context.region.width / 2) / v.k + v.cx
    v.k, v.goal = min(max(v.k * f, 7 * _scale()), 260 * _scale()), None
    v.cx = at - (x - context.region.width / 2) / v.k
    _hold(v)


def pan(context, v, dx, dy):
    if v.k:
        v.cx, v.cy, v.goal = v.cx - dx / v.k, v.cy - dy / _pitch(context.region, _state["loom"]), None
        _hold(v)


def _hold(v):
    """The threads can't be lost from view."""
    loom = _state["loom"]
    v.cx = min(max(v.cx, 0), loom.deep)
    v.cy = min(max(v.cy, loom.lanes[0]), loom.lanes[1])


def fit(region, v):
    _fit(region, v, _state["loom"])


def header(la, context):
    loom = _state["loom"]
    la.operator("atlas.view_all", text="", icon="FULLSCREEN_ENTER")
    k = picked(loom)
    if k:
        la.label(text=("Now: " if k is loom.now else f"Version {k.version.number}: ") + _title(k), translate=False)
        r = la.row(align=True)
        if k is not loom.now:
            r.operator("atlas.version_restore", icon="LOOP_BACK").number = k.version.number
        r.operator("atlas.version_name", text="Rename" if k.name else "Name it", icon="SOLO_OFF").number = k.number
        if S.looking:
            la.operator("atlas.version_latest")
    la.separator_spacer()
    la.operator("atlas.history", text="", icon="X")


def shown(win) -> bool:
    return bool(_panes(win))


def _panes(win):
    return [a for a in win.screen.areas if a.type == "NODE_EDITOR" and a.spaces.active.tree_type == TREE]


def _hosts(win):
    """What the strip can go under on this tab."""
    return [a for a in win.screen.areas if a.type == "VIEW_3D" and win.workspace.name != motion.TAB or
            a.type == "NODE_EDITOR" and VIEW_OF.get(a.spaces.active.tree_type) in ("schematic", "wiring", "board")]


def _refit(win):
    """Drawings that show whole now should still do so once their pane has another size."""
    from .edit2d import VIEWS
    for a in _hosts(win):
        sp, r = a.spaces.active, next(r for r in a.regions if r.type == "WINDOW")
        v = VIEWS.get((a.as_pointer(), sp.tree_type)) if a.type == "NODE_EDITOR" else None
        if v and v.k and (box := S.drawing(VIEW_OF[sp.tree_type]).box()):
            (x0, y0), (x1, y1) = v.to_px(r, box[:2]), v.to_px(r, box[2:])
            if x0 >= 0 and y0 >= 0 and x1 <= r.width and y1 <= r.height:
                v.k = 0


def _put(win):
    _refit(win)
    home = max(_hosts(win), key=lambda a: a.width * a.height)
    before = {a.as_pointer() for a in win.screen.areas}
    with bpy.context.temp_override(window=win, screen=win.screen, area=home, region=next(r for r in home.regions if r.type == "WINDOW")):
        bpy.ops.screen.area_split(direction="HORIZONTAL", factor=SHARE)
    new = [a for a in win.screen.areas if a.as_pointer() not in before]
    if not new:
        return
    low = min((home, new[0]), key=lambda a: a.y)
    low.type = "NODE_EDITOR"
    sp = low.spaces.active
    sp.tree_type = TREE
    sp.show_region_ui = sp.show_region_toolbar = False
    for v in _views():
        v.k = 0


def _take(win):
    _refit(win)
    for a in _panes(win):
        with bpy.context.temp_override(window=win, screen=win.screen, area=a):
            bpy.ops.screen.area_close()


def follow():
    """Keep the strip on whichever tab is open, once that tab has been drawn."""
    win = bpy.context.window_manager.windows[0]
    if S.design is None or win.screen.show_fullscreen or win.modal_operators:
        return
    came, _state["tab"] = win.workspace.name != _state["tab"], win.workspace.name
    if came:
        return
    if _state["open"] and not _panes(win) and _hosts(win):
        _put(win)
    elif not _state["open"] and _panes(win):
        _take(win)


class _Here:
    @classmethod
    def poll(cls, context):
        return S.design is not None and view_of(context) == "loom"


class ATLAS_OT_history(bpy.types.Operator):
    """Show how this design grew: every version, and every branch. Press again to close it"""
    bl_idname, bl_label = "atlas.history", "History"

    @classmethod
    def poll(cls, context):
        return S.design is not None

    def execute(self, context):
        win = context.window
        _state["open"] = not (_state["open"] and _panes(win))
        if _state["open"] and not _hosts(win):
            win.workspace = bpy.data.workspaces["Model"]
        redraw()
        return {"FINISHED"}


class ATLAS_OT_loom_pick(_Here, bpy.types.Operator):
    """Click a point to look at that version, or drag to move along the threads"""
    bl_idname, bl_label, bl_options = "atlas.loom_pick", "Look at a version", {"INTERNAL", "BLOCKING"}

    def invoke(self, context, event):
        self.last = self.first = event.mouse_x, event.mouse_y
        self.knot, self.moved = under(context, event), False
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def leave(self, context):
        pass

    @while_shown
    def modal(self, context, event):
        from .edit2d import view_for
        at = event.mouse_x, event.mouse_y
        if event.type == "MOUSEMOVE":
            self.moved = self.moved or math.dist(at, self.first) > 5
            if self.moved:
                pan(context, view_for(context.area), at[0] - self.last[0], at[1] - self.last[1])
                self.last = at
                context.area.tag_redraw()
        elif event.type in ("ESC", "RIGHTMOUSE"):
            return {"CANCELLED"}
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self.knot and not self.moved:
                _look(self.knot)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class ATLAS_OT_loom_step(_Here, bpy.types.Operator):
    """Look at the version before or after this one on its thread"""
    bl_idname, bl_label, bl_options = "atlas.loom_step", "Next version", {"INTERNAL"}
    on: bpy.props.BoolProperty(options={"SKIP_SAVE"})

    def execute(self, context):
        k = picked(_state["loom"])
        if k and self.on:
            to = next(iter(sorted(k.children, key=lambda c: (c is not _state["came"], not c.lived))), None)
        else:
            to = k and k.parent
        if to:
            if not self.on:
                _state["came"] = k
            _look(to)
            for v in _views():
                v.goal = lambda region, v, loom: _keep_near(region, v, loom, to)
        return {"FINISHED"}


def _keep_near(region, v, loom, k):
    room = max(region.width / 2 - 150 * _scale(), 40) / v.k
    return min(max(v.cx, k.depth - room), k.depth + room), v.cy


def _look(k: Knot):
    loom = _state["loom"]
    bpy.ops.atlas.version_look(number=history._list["now"] if k is loom.now else k.version.number)


class AtlasLoomTree(bpy.types.NodeTree):
    bl_idname, bl_label, bl_icon = TREE, "History", "RECOVER_LAST"


CLASSES = (ATLAS_OT_history, ATLAS_OT_loom_pick, ATLAS_OT_loom_step, AtlasLoomTree)
_keys: list = []


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is None:
        return
    nodes, first = kc.keymaps.new(name="Node Editor", space_type="NODE_EDITOR"), kc.keymaps.new(name="View2D", space_type="EMPTY")
    for km, op, key, on in ((nodes, "atlas.loom_pick", "LEFTMOUSE", None), (first, "atlas.loom_step", "LEFT_ARROW", False), (first, "atlas.loom_step", "RIGHT_ARROW", True)):
        it = km.keymap_items.new(op, key, "PRESS", head=True)
        if on is not None:
            it.properties.on = on
        _keys.append((km, it))


def unregister():
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    _shaders.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
