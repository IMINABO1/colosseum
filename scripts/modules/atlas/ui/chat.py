"""The assistant beside the design: your own Claude, ChatGPT or Gemini sign-in, working on the same file."""
from __future__ import annotations

import asyncio
import functools
import json
import os
import queue
import re
import threading
import time
from pathlib import Path

import blf
import bpy
from bpy.props import CollectionProperty, StringProperty

from ..draw.display import rgb
from . import gpu2d
from .state import S, redraw, view_of

BG, CARD, INK, SOFT, LINE, BLUE = map(rgb, ("#17191e", "#22252c", "#e8eaee", "#959ca8", "#30343d", "#3b82f6"))
TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
MOST = 6
STYLE = "Reply in one to three short, plain sentences, with no headings, lists, bold or offers, unless the person asks for more. Don't narrate your steps."
OK, BAD, AMBER, SKY = map(rgb, ("#3fbf7f", "#f0564a", "#f2b233", "#7fb2ff"))


class Chat:
    def __init__(self):
        self.items: list[dict] = []
        self.events: queue.Queue = queue.Queue()
        self.loop = None
        self.providers: dict = {}
        self.status: dict[str, dict] = {}
        self.busy = False
        self.started = 0.0
        self.asking: dict | None = None
        self.answer: asyncio.Future | None = None
        self.threads: dict[str, str] = {}
        self.input, self.cursor, self.focus = "", 0, False
        self.offset, self.height, self.room, self.travel = 0.0, 0.0, 1.0, 1.0
        self.sizes: dict[int, tuple] = {}
        self.pictures: list[str] = []
        self.buttons: list = []
        self.root = None

    def start(self):
        if self.loop:
            return
        self.loop = asyncio.ProactorEventLoop() if hasattr(asyncio, "ProactorEventLoop") else asyncio.new_event_loop()

        def run():
            asyncio.set_event_loop(self.loop)
            self.loop.run_forever()

        threading.Thread(target=run, daemon=True).start()

    def attach(self):
        """Follow the open design: each has its own conversation."""
        if S.design is None or self.root == S.design.root:
            return
        from ..agent.providers import PROVIDERS
        self.start()
        self.root = S.design.root
        self.providers = {p.id: p(self.root) for p in PROVIDERS}
        saved = {}
        try:
            saved = json.loads((self.root / ".atlas" / "chat.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        self.items, self.threads = saved.get("items", []), saved.get("threads", {})
        self.sizes, self.pictures, self.offset = {}, [], 0
        self.probe()

    def probe(self):
        async def one(p):
            self.events.put({"type": "status", "id": p.id, "status": await p.status(True)})
        for p in self.providers.values():
            asyncio.run_coroutine_threadsafe(one(p), self.loop)

    def save(self):
        if self.root:
            f = self.root / ".atlas" / "chat.json"
            f.parent.mkdir(exist_ok=True)
            f.write_text(json.dumps({"items": self.items[-300:], "threads": self.threads}, ensure_ascii=False), encoding="utf-8")

    def send(self, text: str):
        text = text.strip()
        if not (text or self.pictures) or self.busy or S.design is None:
            return False
        o = S.opts
        p = self.providers.get(o.provider)
        st = self.status.get(o.provider, {})
        if p is None or not st.get("available"):
            self.items.append({"role": "error", "text": st.get("reason", "Still connecting. Try again in a moment.")})
            return False
        screen = f"\n\n({S.screen()})\n({STYLE})"
        pictures, self.pictures = self.pictures, []
        first = "Read atlas_guide before your first change.\n\n" if o.provider not in self.threads else ""
        self.items.append({"role": "you", "text": text, "about": about(), "pictures": pictures})
        self.busy, self.started, self.offset = True, time.time(), 0
        opts = {"model": o.model, "effort": "" if o.effort == "default" else o.effort, "mode": st.get("modes", [{}])[0].get("id"), "pictures": pictures}

        async def emit(e):
            self.events.put(e)

        async def ask(q):
            self.answer = asyncio.get_running_loop().create_future()
            self.events.put({"type": "ask", "ask": q})
            return await self.answer

        async def go(pid=o.provider):
            try:
                t = await p.run(first + (text or "Look at the attached picture.") + screen, opts, self.threads.get(pid), emit, ask)
                self.events.put({"type": "end", "provider": pid, "thread": t})
            except Exception as e:
                self.events.put({"type": "error", "message": f"{e}"})
                self.events.put({"type": "end", "provider": pid, "thread": self.threads.get(pid)})

        asyncio.run_coroutine_threadsafe(go(), self.loop)
        return True

    def attach_picture(self, source):
        """Put a picture, from a file or the clipboard, with the next message. Keeps our own copy, small enough for any assistant."""
        from PIL import Image
        if S.design is None or len(self.pictures) >= MOST:
            return
        try:
            with (Image.open(source) if isinstance(source, (str, Path)) else source) as im:
                im = im.convert("RGBA")
                im.thumbnail((1568, 1568))
                solid = im.getextrema()[3][0] == 255
                f = self.root.resolve() / ".atlas" / "attached" / f"{time.time_ns()}{'.jpg' if solid else '.png'}"
                f.parent.mkdir(parents=True, exist_ok=True)
                im.convert("RGB").save(f, quality=92) if solid else im.save(f)
            self.pictures.append(str(f))
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            self.items.append({"role": "error", "text": f"That picture couldn't be added: {e}"})

    def paste(self) -> bool:
        """Add the picture on the clipboard, or picture files copied in Explorer."""
        from PIL import ImageGrab
        try:
            got = ImageGrab.grabclipboard()
        except (OSError, ValueError, NotImplementedError):
            got = None
        for g in (got if isinstance(got, list) else [got] if got else []):
            if not isinstance(g, str) or g.lower().endswith(TYPES):
                self.attach_picture(g)
        return bool(got)

    def stop(self):
        p = self.providers.get(S.opts.provider)
        if p and self.busy:
            asyncio.run_coroutine_threadsafe(p.stop(), self.loop)

    def reply(self, option: str):
        if self.answer and not self.answer.done():
            self.loop.call_soon_threadsafe(self.answer.set_result, option)
        self.asking = None

    def pump(self) -> bool:
        changed = False
        while True:
            try:
                e = self.events.get_nowait()
            except queue.Empty:
                return changed
            changed = True
            t = e["type"]
            last = self.items[-1] if self.items else {}
            if t == "text":
                if last.get("role") != "assistant" or last.get("done"):
                    self.items.append({"role": "assistant", "text": ""})
                self.items[-1]["text"] += e["text"]
            elif t == "text_break" and last.get("role") == "assistant":
                last["done"] = True
            elif t == "tool":
                old = next((i for i in reversed(self.items[-30:]) if i.get("id") == e["id"]), None)
                if old:
                    old["input"] = e["input"] or old.get("input", "")
                else:
                    self.items.append({"role": "tool", "id": e["id"], "name": e["name"], "input": e["input"], "state": "running"})
            elif t == "tool_done":
                old = next((i for i in reversed(self.items[-60:]) if i.get("id") == e["id"]), None)
                if old:
                    bad = not e["ok"] or e.get("output", "").startswith("Nothing was changed")
                    old.update(state="failed" if bad else "done", output=e.get("output", "")[:400])
                    if shot := re.search(r"Picture: (.+?\.png)", e.get("output", "")):
                        old["picture"] = shot[1]
            elif t == "ask":
                self.asking = e["ask"]
            elif t == "error":
                self.items.append({"role": "error", "text": str(e["message"])[:600]})
            elif t == "status":
                self.status[e["id"]] = e["status"]
            elif t == "end":
                self.busy, self.asking = False, None
                if e.get("thread"):
                    self.threads[e["provider"]] = e["thread"]
                self.save()


C = Chat()


def scroll(step):
    """One step is a notch of the wheel, three lines."""
    slide(C.offset + step * 57 * bpy.context.preferences.system.ui_scale)


def slide(offset):
    C.offset = max(0, min(offset, C.height - C.room))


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


LINK = re.compile(r"!?\[([^\]\n]+)\]\(<?((?:[^()\n]|\([^()\n]*\))+?)>?\)")


def about() -> str:
    from . import motion
    broken = (motion.film() or {}).get("pieces", {}) if any(t.startswith("fragment:") for t in S.selected) else {}
    names = [broken[k]["name"] if (k := t.partition(":")[2]) in broken else k for t in S.selected]
    return ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")


def links(md: str) -> list[tuple[str, str]]:
    """The (words, target) links it's safe to open from a chat message: web pages and pictures."""
    return [(t, u) for t, u in LINK.findall(md) if re.match(r"https?://", u) or _is_picture(u)]


def _is_picture(path: str) -> bool:
    # Never a network path: Windows would send your sign-in to whatever server it names.
    return path.lower().endswith((".png", ".jpg", ".jpeg")) and os.path.isabs(path) and not path.startswith(("\\\\", "//"))


def plain(md: str) -> str:
    md = LINK.sub(r"\1", md)
    md = re.sub(r"\*\*(.+?)\*\*", r"\1", md)
    md = re.sub(r"`([^`\n]+)`", r"\1", md)
    md = re.sub(r"^#{1,4} ", "", md, flags=re.M)
    return re.sub(r"^[-*] ", "•  ", md, flags=re.M)


TOOLS = {"atlas_get": "Read the design", "atlas_apply": "Changed the design", "atlas_check": "Checked the rules", "atlas_render": "Looked at a drawing", "atlas_library": "Searched devices", "atlas_import": "Imported a part", "atlas_import_design": "Imported a design",
         "atlas_commands": "Read the commands", "atlas_guide": "Read the guide", "atlas_solve": "Solved the circuit", "atlas_simulate": "Simulated over time", "atlas_motion": "Simulated how it moves", "atlas_frequency": "Tested the frequencies", "atlas_analyse": "Analysed the circuit", "atlas_measure": "Measured", "atlas_connectors": "Read connectors",
         "atlas_undo": "Undid a change", "atlas_rules": "Read the rules", "atlas_screen": "Looked at your screen", "atlas_show": "Changed what you see",
         "ToolSearch": "Got its tools ready", "Glob": "Looked for files", "Grep": "Searched the files", "Read": "Read a file", "Write": "Wrote a file", "Edit": "Edited a file",
         "atlas_look": "Moved your view", "Bash": "Ran a command", "PowerShell": "Ran a command", "WebSearch": "Searched the web", "WebFetch": "Read a web page"}


QUIET = {"ToolSearch", "Glob", "Grep", "atlas_guide", "atlas_commands", "atlas_screen", "atlas_get", "atlas_library", "atlas_connectors", "atlas_rules"}


def draw(region):
    C.attach()
    k = bpy.context.preferences.system.ui_scale
    W, H = region.width, region.height
    gpu2d.box(region, 0, 0, W, H, BG)
    size, lead, pad = 13 * k, 19 * k, 14 * k
    C.buttons = []
    lines = wrap(C.input or "", W - 4 * pad, size) if C.input else [""]
    shown = lines[-6:]
    box_h = max(1, len(shown)) * lead + 1.3 * pad
    base = 12 * k + box_h + 12 * k
    y = base + lead + (58 * k if C.pictures else 0)
    above = y
    if C.asking:
        y = _ask(region, y, W, pad, size, lead, k)
    top = y
    y -= C.offset
    if C.busy:
        n = int(time.time() * 2.5) % 4
        gpu2d.draw_text(pad, y, f"Working{'.' * n}  {time.time() - C.started:.0f} s", size, SOFT)
        y += lead * 1.4
    for it in reversed(C.items):
        key = W, k, len(it.get("text", "")), it.get("state"), it.get("picture")
        known, high = C.sizes.get(id(it), (None, 0))
        if known != key or y <= H and y + high >= top:
            end = _item(region, it, y, W, pad, size, lead, top, k)
            C.sizes[id(it)] = key, high = key, end - y
        y += high
    before, C.height, C.room = C.height, y + C.offset - top, H - top - 12 * k
    if C.offset:
        slide(C.offset + max(0, C.height - before) if C.busy else C.offset)
    if not C.items:
        _welcome(H, W, pad, size, lead)
    gpu2d.box(region, 0, 0, W, top - 6 * k, BG)
    if C.asking:
        _ask(region, above, W, pad, size, lead, k)
    _scrollbar(region, W, H, top, k)
    x, y = pad, base + lead
    for i, path in enumerate(C.pictures):
        if got := gpu2d.picture(path, int(48 * k)):
            gpu2d.draw_picture(got[0], x, y, got[1], got[2])
            gpu2d.box(region, x + got[1] - 15 * k, y + got[2] - 15 * k, 15 * k, 15 * k, CARD, None, 4 * k)
            gpu2d.draw_text(x + got[1] - 7.5 * k, y + got[2] - 7.5 * k, "×", size, INK, "c", "c")
            C.buttons.append(((x, y, x + got[1], y + got[2]), f"drop:{i}"))
            x += got[1] + 8 * k
    w = blf_width("+ Picture", size * .92)
    gpu2d.draw_text(W - pad - w, base - 2 * k, "+ Picture", size * .92, SKY)
    C.buttons.append(((W - pad - w - 6 * k, base - 8 * k, W - pad + 6 * k, base + lead - 6 * k), "attach"))
    if S.selected:
        gpu2d.draw_text(pad, base - 2 * k, _cut(f"Selected: {about()}", W - 3 * pad - w, size * .92), size * .92, SKY)
    gpu2d.box(region, pad, 12 * k, W - 2 * pad, box_h, CARD, BLUE if C.focus else LINE, 8 * k, 1.4 if C.focus else 1)
    C.buttons.append(((pad, 12 * k, W - pad, 12 * k + box_h), "input"))
    ty = 12 * k + box_h - .65 * pad - size * .85
    if not C.input and not C.focus:
        gpu2d.draw_text(2 * pad, ty, wrap("Ask for a circuit, a part, a change…", W - 4 * pad, size)[0], size, SOFT)
    for i, t in enumerate(shown):
        gpu2d.draw_text(2 * pad, ty - i * lead, t, size, INK)
    if C.focus and int(time.time() * 2) % 2 == 0:
        head = wrap(C.input[:C.cursor], W - 4 * pad, size) if C.cursor else [""]
        row = len(head) - 1 - (len(lines) - len(shown))
        if 0 <= row < len(shown):
            blf.size(0, size)
            cx = 2 * pad + blf.dimensions(0, head[-1])[0]
            gpu2d.box(region, cx + 1, ty - row * lead - 3 * k, 1.5 * k, size * 1.15, INK)


def blf_width(text, size):
    blf.size(0, size)
    return blf.dimensions(0, text)[0]


def _scrollbar(region, W, H, top, k):
    if C.height <= C.room:
        return
    tall = H - top
    thumb = max(32 * k, tall * C.room / C.height)
    y = top + (tall - thumb) * C.offset / (C.height - C.room)
    gpu2d.box(region, W - 8 * k, y, 5 * k, thumb, LINE if C.offset == 0 else SOFT, None, 2.5 * k)
    C.travel = (C.height - C.room) / max(tall - thumb, 1)
    C.buttons.insert(0, ((W - 13 * k, top, W, H), "bar"))
    if C.offset > 60 * k:
        w = 78 * k
        x = (W - w) / 2
        gpu2d.box(region, x, top + 4 * k, w, 24 * k, CARD, LINE, 12 * k)
        gpu2d.draw_text(x + w / 2, top + 16 * k, "Newest ↓", 12 * k, INK, "c", "c")
        C.buttons.insert(0, ((x, top + 4 * k, x + w, top + 28 * k), "newest"))


def _welcome(H, W, pad, size, lead):
    y = H * .62
    gpu2d.draw_text(pad, y, "What are we building?", min(size * 1.7, (W - 2 * pad) / 11.5), INK)
    y -= lead * 2
    for t in wrap("The assistant edits the same design you do, through the same commands, and every change is checked against the rules. You can undo anything it does with Ctrl Z.", W - 2 * pad, size):
        gpu2d.draw_text(pad, y, t, size, SOFT)
        y -= lead


def _item(region, it, y, W, pad, size, lead, floor, k):
    role = it["role"]
    if role == "tool":
        name = it["name"].split("__")[-1]
        if name in QUIET and it["state"] == "done":
            return y
        c = {"running": AMBER, "done": OK, "failed": BAD}[it["state"]]
        text = TOOLS.get(name, name.replace("_", " "))
        extra = ""
        if name == "atlas_apply":
            m = re.findall(r'"do":\s*"(\w+)"', it.get("input", "")) or re.findall(r"'do': '(\w+)'", it.get("input", ""))
            extra = ", ".join(dict.fromkeys(x.replace("_", " ") for x in m))
            if it["state"] == "failed":
                text = "A change was refused"
        rows = wrap(it.get("output", ""), W - 3 * pad, size * .88)[:3] if it["state"] == "failed" else []
        if it.get("picture"):
            y = _picture(region, it["picture"], pad + 16 * k, y, W - 2 * pad - 16 * k, floor, k)
        for r in reversed(rows):
            gpu2d.draw_text(pad + 16 * k, y, r, size * .88, SOFT)
            y += lead * .9
        gpu2d.box(region, pad + 1, y + 1 * k, 7 * k, 7 * k, c, None, 3.5 * k)
        w = gpu2d.draw_text(pad + 16 * k, y, text, size * .95, INK if it["state"] == "running" else SOFT)
        if extra:
            gpu2d.draw_text(pad + 24 * k + w, y, wrap(extra, W - 3 * pad - w, size * .88)[0], size * .88, fade_soft())
        return y + lead * 1.25
    rows = wrap(plain(it["text"].strip()), W - (4 if role == "you" else 2) * pad, size)
    if role == "you":
        if it.get("about"):
            gpu2d.draw_text(2 * pad, y, _cut(f"About {it['about']}", W - 4 * pad, size * .88), size * .88, SOFT)
            y += lead * 1.1
        for path in reversed(it.get("pictures", ())):
            y = _picture(region, path, 2 * pad, y, (W - 4 * pad) * .7, floor, k)
        if not it["text"]:
            return y + 6 * k
        h = len(rows) * lead + pad * .9
        gpu2d.box(region, pad, y - 4 * k, W - 2 * pad, h, CARD, None, 8 * k)
        ty = y - 4 * k + h - pad * .45 - size
        for r in rows:
            gpu2d.draw_text(2 * pad, ty, r, size, INK)
            ty -= lead
        return y + h + 10 * k
    for words, target in reversed(links(it["text"]) if role == "assistant" else []):
        if _is_picture(target):
            y = _picture(region, target, pad, y, W - 2 * pad, floor, k)
        elif y > floor - lead:
            w = gpu2d.draw_text(pad, y, _cut(f"Open {words}", W - 2 * pad, size), size, SKY)
            C.buttons.append(((pad, max(y - 4 * k, floor), pad + w, y + size), f"open:{target}"))
            y += lead
        else:
            y += lead
    for r in reversed(rows):
        if y > floor - lead:
            gpu2d.draw_text(pad, y, r, size, BAD if role == "error" else INK)
        y += lead
    return y + 8 * k


def _cut(text, width, size) -> str:
    rows = wrap(text, width, size)
    return rows[0] if len(rows) == 1 else rows[0].rstrip(", ") + "…"


def _picture(region, path, x, y, width, floor, k):
    """A picture in the conversation; click it to open it full size. Returns the height above it."""
    got = gpu2d.picture(path, int(min(width, 420 * k)))
    if got is None:
        return y
    texture, w, h = got
    gpu2d.box(region, x - 1, y - 1, w + 2, h + 2, LINE)
    gpu2d.draw_picture(texture, x, y, w, h)
    if y + h > floor:
        C.buttons.append(((x, max(y, floor), x + w, y + h), f"open:{path}"))
    return y + h + 10 * k


def fade_soft():
    return (*SOFT[:3], .7)


def _ask(region, y, W, pad, size, lead, k):
    """An approval the assistant is waiting for. Only the person can answer it."""
    q = C.asking
    detail = q["input"] if isinstance(q["input"], str) else json.dumps(q["input"], default=str)
    rows = wrap(str(q["title"]), W - 4 * pad, size)[:3] + wrap(detail, W - 4 * pad, size * .88)[:6]
    h = len(rows) * lead + 44 * k
    gpu2d.box(region, pad, y, W - 2 * pad, h, CARD, AMBER, 8 * k, 1.4)
    ty = y + h - lead
    for r in rows:
        gpu2d.draw_text(2 * pad, ty, r, size * .92, INK)
        ty -= lead
    x = 2 * pad
    for o in q["options"]:
        blf.size(0, size)
        w = blf.dimensions(0, o["name"])[0] + 22 * k
        gpu2d.box(region, x, y + 9 * k, w, 25 * k, LINE, None, 5 * k)
        gpu2d.draw_text(x + 11 * k, y + 17 * k, o["name"], size, INK)
        C.buttons.append(((x, y + 9 * k, x + w, y + 34 * k), f"ask:{o['id']}"))
        x += w + 8 * k
    return y + h + 14 * k


class ATLAS_OT_chat_click(bpy.types.Operator):
    bl_idname, bl_label, bl_options = "atlas.chat_click", "Type to the assistant", {"INTERNAL", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return view_of(context) == "chat"

    def _hit(self, event):
        x, y = event.mouse_region_x, event.mouse_region_y
        return next((n for (x0, y0, x1, y1), n in C.buttons if x0 <= x <= x1 and y0 <= y <= y1), None)

    def _act(self, name, event):
        """Do what a button in the chat is for. The box you type in and empty space do nothing here."""
        kind, _, what = (name or "").partition(":")
        if kind == "ask":
            C.reply(what)
        elif kind == "open":
            bpy.ops.wm.path_open(filepath=what) if _is_picture(what) else bpy.ops.wm.url_open(url=what)
        elif kind == "drop":
            C.pictures.pop(int(what))
        elif kind == "newest":
            C.offset = 0
        elif kind == "bar":
            self.grab = event.mouse_y, C.offset
        self.area.tag_redraw()

    def invoke(self, context, event):
        name = self._hit(event)
        self.area, self.region, self.grab = context.area, context.region, None
        if name is None:
            return {"PASS_THROUGH"}
        if name == "attach":
            bpy.ops.atlas.chat_picture("INVOKE_DEFAULT")
            return {"FINISHED"}
        if name != "input":
            self._act(name, event)
            if not self.grab:
                return {"FINISHED"}
        else:
            C.focus, C.cursor = True, len(C.input)
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        t, press = event.type, event.value == "PRESS"
        s, c = C.input, C.cursor
        if self.grab:
            if t == "MOUSEMOVE":
                slide(self.grab[1] + (event.mouse_y - self.grab[0]) * C.travel)
                self.area.tag_redraw()
            elif t == "LEFTMOUSE" and event.value == "RELEASE":
                self.grab = None
                return {"RUNNING_MODAL"} if C.focus else {"FINISHED"}
            return {"RUNNING_MODAL"}
        if t in ("TIMER", "MOUSEMOVE", "INBETWEEN_MOUSEMOVE") or event.value == "RELEASE" and t != "LEFTMOUSE":
            return {"PASS_THROUGH"}
        inside = 0 <= event.mouse_x - self.region.x < self.region.width and 0 <= event.mouse_y - self.region.y < self.region.height
        if t == "LEFTMOUSE" and press and not inside or t == "ESC":
            return self._blur({"FINISHED", "PASS_THROUGH"} if t != "ESC" else {"FINISHED"})
        if t in ("WHEELUPMOUSE", "WHEELDOWNMOUSE", "MIDDLEMOUSE", "TRACKPADPAN", "TRACKPADZOOM"):
            return {"PASS_THROUGH"}
        if t == "LEFTMOUSE":
            name = self._hit(event) if press else None
            if name == "attach":
                self._blur(None)
                bpy.ops.atlas.chat_picture("INVOKE_DEFAULT")
                return {"FINISHED"}
            if press:
                self._act(name, event)
            return {"RUNNING_MODAL"}
        if not press:
            return {"RUNNING_MODAL"}
        if t in ("RET", "NUMPAD_ENTER") and not event.shift:
            if C.send(s):
                C.input, C.cursor = "", 0
        elif t in ("RET", "NUMPAD_ENTER"):
            C.input, C.cursor = s[:c] + "\n" + s[c:], c + 1
        elif t == "BACK_SPACE":
            n = len(s[:c].rstrip().rpartition(" ")[0]) if event.ctrl else c - 1
            if c:
                C.input, C.cursor = s[:n] + s[c:], n
        elif t == "DEL":
            C.input = s[:c] + s[c + 1:]
        elif t in ("LEFT_ARROW", "RIGHT_ARROW"):
            C.cursor = max(0, min(len(s), c + (1 if t == "RIGHT_ARROW" else -1)))
        elif t in ("PAGE_UP", "PAGE_DOWN"):
            slide(C.offset + C.room * (.9 if t == "PAGE_UP" else -.9))
        elif t in ("HOME", "END"):
            C.cursor = 0 if t == "HOME" else len(s)
        elif t == "V" and event.ctrl:
            clip = context.window_manager.clipboard
            if not clip:
                C.paste()
            C.input, C.cursor = s[:c] + clip + s[c:], c + len(clip)
        elif event.unicode and not event.ctrl and not event.alt:
            C.input, C.cursor = s[:c] + event.unicode + s[c:], c + len(event.unicode)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _blur(self, result):
        C.focus = False
        self.area.tag_redraw()
        return result


class ATLAS_OT_chat_picture(bpy.types.Operator):
    """Add a picture to your message. You can also paste one with Ctrl V, or drop the file on the chat"""
    bl_idname, bl_label = "atlas.chat_picture", "Add picture"
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"SKIP_SAVE"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={"SKIP_SAVE", "HIDDEN"})
    filter_glob: StringProperty(default=";".join(f"*{t}" for t in TYPES), options={"HIDDEN"})

    def invoke(self, context, event):
        if self.files:
            return self.execute(context)
        self.directory = str(Path.home() / "Pictures")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        for path in [os.path.join(self.directory, f.name) for f in self.files if f.name] or [self.filepath]:
            C.attach_picture(path)
        redraw()
        return {"FINISHED"}


class ATLAS_OT_chat_paste(bpy.types.Operator):
    """Paste the picture you copied into your message"""
    bl_idname, bl_label, bl_options = "atlas.chat_paste", "Paste picture", {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return view_of(context) == "chat"

    def execute(self, context):
        C.paste()
        context.area.tag_redraw()
        return {"FINISHED"}


class ATLAS_FH_picture(bpy.types.FileHandler):
    bl_idname, bl_label, bl_import_operator = "ATLAS_FH_picture", "Add to your message", "atlas.chat_picture"
    bl_file_extensions = ";".join(TYPES)

    @classmethod
    def poll_drop(cls, context):
        return view_of(context) == "chat"


class ATLAS_OT_chat_stop(bpy.types.Operator):
    """Stop the assistant"""
    bl_idname, bl_label = "atlas.chat_stop", "Stop"

    def execute(self, context):
        C.stop()
        return {"FINISHED"}


class ATLAS_OT_chat_new(bpy.types.Operator):
    """Start a new conversation. The design stays as it is"""
    bl_idname, bl_label = "atlas.chat_new", "New chat"

    @classmethod
    def poll(cls, context):
        return not C.busy

    def execute(self, context):
        C.items, C.threads, C.offset, C.sizes = [], {}, 0, {}
        C.save()
        return {"FINISHED"}


class ATLAS_OT_chat_refresh(bpy.types.Operator):
    """Look again for signed-in assistants"""
    bl_idname, bl_label = "atlas.chat_refresh", "Refresh"

    def execute(self, context):
        C.status.clear()
        C.probe()
        return {"FINISHED"}


_p, _m, _e = [], [], []


def provider_items(self, context):
    _p[:] = [(i, n, C.status.get(i, {}).get("reason", "") if C.status.get(i) else "Connecting") for i, n in (("claude", "Claude"), ("codex", "ChatGPT"), ("antigravity", "Gemini"))]
    return _p


def model_items(self, context):
    _m[:] = [(m["id"], m["name"].replace(" (recommended)", ""), m.get("desc", "")) for m in C.status.get(S.opts.provider, {}).get("models", [])] or [("default", "Default", "")]
    return _m


def effort_items(self, context):
    m = next((m for m in C.status.get(S.opts.provider, {}).get("models", []) if m["id"] == S.opts.model), {})
    _e[:] = [("default", "Auto", "The model's own default")] + [(e, e.capitalize(), "") for e in m.get("efforts", []) if e]
    return _e


def header(layout, context):
    o, st = S.opts, C.status.get(S.opts.provider)

    def pick(name, width):
        r = layout.row()
        r.ui_units_x = width
        r.prop(o, name, text="")

    pick("provider", 3.6)
    if st and st.get("available"):
        pick("model", 6)
        if len(effort_items(None, None)) > 1:
            pick("effort", 3)
    elif st:
        layout.label(text="Not available", icon="ERROR")
    else:
        layout.label(text="Connecting…")
    if C.busy:
        layout.operator("atlas.chat_stop", text="", icon="PAUSE")
    if st and not st.get("available"):
        layout.operator("atlas.chat_refresh", text="", icon="FILE_REFRESH")
    layout.operator("atlas.chat_new", text="", icon="ADD")


CLASSES = (ATLAS_OT_chat_click, ATLAS_OT_chat_picture, ATLAS_OT_chat_paste, ATLAS_FH_picture, ATLAS_OT_chat_stop, ATLAS_OT_chat_new, ATLAS_OT_chat_refresh)
_keys: list = []


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name="View2D", space_type="EMPTY")       # ahead of Blender's own invisible scrollbar
        _keys.append((km, km.keymap_items.new("atlas.chat_click", "LEFTMOUSE", "PRESS", head=True)))
        km = kc.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
        _keys.append((km, km.keymap_items.new("atlas.chat_paste", "V", "PRESS", ctrl=True, head=True)))


def unregister():
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
