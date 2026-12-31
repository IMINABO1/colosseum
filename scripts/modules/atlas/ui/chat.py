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
import uuid
from pathlib import Path

import blf
import bpy
from bpy.props import CollectionProperty, StringProperty

from .. import jobs, notebook, takeover, view
from ..agent.providers import COMPACT, allows
from ..doc import PAUSED
from ..draw.display import rgb
from . import gpu2d, pad
from .gpu2d import wrap
from .state import S, redraw, remember, settings, view_of

BG, CARD, INK, SOFT, LINE, BLUE = map(rgb, ("#17191e", "#22252c", "#e8eaee", "#959ca8", "#30343d", "#3b82f6"))
TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
MOST = 6
STYLE = "Reply in one or two short, plain sentences, 30 words at most in all, however much you did: the result, then the one thing to know or decide. No parts, sizes, passed checks, assumptions, headings, lists, bold or offers, unless the person asks for more or something is unsafe. Don't narrate your steps."
OK, BAD, AMBER, SKY = map(rgb, ("#3fbf7f", "#f0564a", "#f2b233", "#7fb2ff"))


class Chat:
    def __init__(self):
        self.items: list[dict] = []
        self.events: queue.Queue = queue.Queue()
        self.loop = None
        self.providers: dict = {}
        self.status: dict[str, dict] = {}
        self.busy = False
        self.running = ""               # which assistant is at work
        self.ready = False              # whether it can be told more while it works
        self.stopped = False
        self.paused = ""                # "ending" while its last step is finished, "held" once it has let go
        self.last_steps: set[str] = set()       # the steps under way when Pause was pressed
        self.cut = False                # the pause has cut something off, so the task has to be begun again to go on
        self.going = False              # Carry on was pressed before the last step was done
        self.halted = 0.                # when it was last told to end
        self._mine = (None, [])
        self.waiting: list[dict] = []   # what you sent while it works and it hasn't read yet
        self.started = 0.0
        self.begun: dict[str, float] = {}
        self.asking: dict | None = None
        self.answer: asyncio.Future | None = None
        self.permit = ""                # who allows commands and file changes, one of PERMITS
        self.threads: dict[str, str] = {}
        self.context: dict[str, list] = {}      # how many tokens each assistant's side of this holds, and has room for
        self.input, self.cursor, self.focus = "", 0, False
        self.anchor: int | None = None  # the other end of what's selected in the box, from the cursor
        self.offset, self.height, self.room, self.travel = 0.0, 0.0, 1.0, 1.0
        self.sizes: dict[int, tuple] = {}
        self.pictures: list[str] = []
        self.buttons: list = []
        self.lines: list[tuple] = []    # the rows of words on screen, for finding what the mouse is on
        self.marked: list | None = None # where a highlight begins and ends: (message, place in its words)
        self.places: dict[int, int] = {}
        self.copied = False
        self.opened: set[str] = set()   # the folded steps the person has unfolded
        self.hold = False               # keep what was clicked in place while the rows below it come and go
        self.root = None
        self.id = ""
        self.looked = self.since = 0.   # when the background work was last looked at, and since when this design is open
        self.behind: list[dict] = []    # that work, as far as it goes on
        self.answers: list[str] = []    # answers of it that go with the next message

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
        self.root, self.looked, self.since = S.design.root, 0., time.time()
        self.providers = {p.id: p(self.root) for p in PROVIDERS}
        self.pictures, self.waiting = [], []
        self.paused, self.going = "", False
        self._show(self._read(self.root / ".atlas" / "chat.json"))
        if takeover.paused(self.root):
            if takeover.about(self.root).get("chat") == self.id:
                self.paused = "held"
            else:
                takeover.end(self.root)
        self.probe()

    def _read(self, f: Path) -> dict:
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _show(self, saved: dict):
        self.items, self.threads, self.id = saved.get("items", []), saved.get("threads", {}), saved.get("id") or str(time.time_ns())
        self.context = saved.get("context", {})
        self.sizes, self.offset, self.marked, self.opened = {}, 0, None, set()
        self._halt()

    def _halt(self):
        """Nothing is running any more, so no step can still be."""
        for it in self.items:
            if it.get("state") == "running":
                it["state"] = "stopped"

    def probe(self):
        async def one(p):
            self.events.put({"type": "status", "id": p.id, "status": await p.status(True)})
        for p in self.providers.values():
            asyncio.run_coroutine_threadsafe(one(p), self.loop)

    def save(self, to="chat.json"):
        if self.root:
            f = self.root / ".atlas" / to
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"id": self.id, "items": self.items[-300:], "threads": self.threads, "context": self.context}, ensure_ascii=False), encoding="utf-8")

    def switch(self, to: str = ""):
        """Put this conversation with the earlier ones, and open one of those or start a new one."""
        if self.paused:
            self.end_pause()
        if any(i["role"] == "you" for i in self.items):
            self.save(f"chats/{self.id}.json")
        self._show(self._read(self.root / ".atlas" / "chats" / f"{to}.json") if to else {})
        self.save()

    def earlier(self) -> list[tuple[str, str]]:
        """The other conversations about this design as (id, title), the last one used first."""
        if not self.root:
            return []
        out = []
        for f in sorted((self.root / ".atlas" / "chats").glob("*.json"), key=lambda f: -f.stat().st_mtime):
            first = next((i for i in self._read(f).get("items", []) if i["role"] == "you"), None)
            if first and f.stem != self.id:
                words = " ".join(first["text"].split()) or "Picture"
                out.append((f.stem, f"{words[:44].rstrip()}{'…' * (len(words) > 44)}   {time.strftime('%d %b %H:%M', time.localtime(f.stat().st_mtime))}"))
        return out[:20]

    def send(self, text: str, steer=False):
        """Start a task. While one runs, the message waits its turn, or joins that task at its next step if it's to steer."""
        text = text.strip()
        if not (text or self.pictures) or S.design is None:
            return False
        if not self.busy and not self._available():
            return False
        if text == COMPACT:
            if self.busy or self.paused or S.opts.provider not in self.threads:
                return False
            self._begin(COMPACT, [])
            return True
        item = {"role": "you", "text": text, "about": about(), "pictures": self.pictures}
        prompt = f"{text or 'Look at the attached picture.'}\n\n({S.screen()})\n({STYLE})"
        self.pictures, self.offset = [], 0
        if self.busy or self.paused:
            i = str(uuid.uuid4())
            self.waiting.append({"id": i, "item": {**item, "id": i, "state": "queued"}, "prompt": prompt, "told": False})
            if self.paused == "held":
                self.carry_on()
            elif steer:
                self.steer(i)
        else:
            self.items.append(item)
            self._begin(prompt, item["pictures"])
        return True

    def _woken(self) -> bool:
        """Give the assistant the answers of its background work. What ended while Atlas was closed, or after Stop, waits for your next message."""
        if not self.root or time.time() - self.looked < 2:
            return False
        self.looked = time.time()
        known, self.behind = [j["id"] for j in self.behind], [j for j in jobs.every(self.root) if j["state"] == "working" and not j.get("hand")]
        new = [] if self.busy else jobs.news(self.root, self.id)
        for j in new:
            jobs.told(self.root, j["id"])
            self.items.append({"role": "event", "text": f"{jobs.title(j)} {'is done' if j['state'] == 'done' else 'has stopped'}."})
            self.answers.append(jobs.words(j))
        if any(j.get("ended", 0) > self.since for j in new) and not self.stopped and not self.paused and self.status.get(S.opts.provider, {}).get("available"):
            self._begin(f"({S.screen()})\n({STYLE})", [])
        elif new:
            self.save()
        return bool(new) or known != [j["id"] for j in self.behind]

    def _available(self) -> bool:
        st = self.status.get(S.opts.provider, {})
        if S.opts.provider in self.providers and st.get("available"):
            return True
        self.items.append({"role": "error", "text": st.get("reason", "Still connecting. Try again in a moment.")})
        return False

    def steer(self, which: str = ""):
        """Send a queued message, or all of them, into the running task."""
        for w in self.waiting:
            if which in ("", w["id"]):
                w["item"]["state"] = "steering"
        self._tell()

    def _tell(self):
        for w in self.waiting if self.ready else ():
            if w["item"]["state"] == "steering" and not w["told"]:
                w["told"] = True
                asyncio.run_coroutine_threadsafe(self.providers[self.running].tell(w["id"], w["prompt"], w["item"]["pictures"]), self.loop)

    # ---- pausing it

    def pause(self):
        """Take over: from now on only you change the design. The step it is on is finished first, because a simulation may have run for hours."""
        if not self.busy or self.paused or self.stopped:
            return
        takeover.begin(self.root, chat=self.id, assistant=self.running)
        self.paused, self.going, self.cut, self.halted = "ending", False, False, 0.
        self.last_steps = {i["id"] for i in self.items[-60:] if i.get("state") == "running"}
        self._settle()

    def _settle(self):
        """Have it let go once its last step is done, and again if it didn't listen."""
        if self.paused:
            takeover.keep(self.root)
        if not self.busy or time.time() - self.halted < 4:
            return
        if self.paused == "ending":
            left = [i for i in self.items[-60:] if i.get("state") == "running" and i["id"] in self.last_steps]
            if left and not (self.asking and len(left) == 1):
                return
        elif not self.stopped:
            return
        self.cut, self.halted = True, time.time()
        asyncio.run_coroutine_threadsafe(self.providers[self.running].stop(), self.loop)

    def changed(self) -> tuple[list[str], list[str]]:
        """What the person did to the design since they paused it: in words for the assistant, and the names of it for them."""
        now = S.now.data
        key = self.root, takeover.about(self.root).get("time"), now["rev"], S.version
        if self._mine[0] != key:
            was = takeover.before(self.root)
            if was is None:
                return [], []
            self._mine = key, (takeover.changes(was, now), takeover.names(was, now))
        return self._mine[1]

    def carry_on(self) -> bool:
        """Let it go on with its task, with what you changed and wrote meanwhile."""
        if not self.paused or not self._available():
            return False
        if self.paused == "ending":
            if self.cut or self.changed()[0]:
                self.going = True
            else:       # nothing has happened yet, so it needn't know
                self._lift()
                self.steer()
            return True
        words, names = self.changed()
        task = "" if takeover.about(self.root).get("assistant") == S.opts.provider and S.opts.provider in self.threads else next((i["text"] for i in reversed(self.items) if i["role"] == "you" and i["text"]), "")
        self._lift()
        self.items.append({"role": "event", "text": "Carrying on." if not names else f"Carrying on. It knows that you changed {few(names)}."})
        left = list(self.waiting)
        for w in left:
            self._heard(w)
        self._begin("\n\n".join([takeover.carry_on(words, task), *([w["prompt"] for w in left] or [f"({S.screen()})\n({STYLE})"])]), [f for w in left for f in w["item"]["pictures"]])
        return True

    def press_on(self) -> bool:
        """Carry on, with what is in the box."""
        if self.input.strip() or self.pictures:
            if not self._available():
                return False
            text, self.input, self.cursor, self.anchor = self.input, "", 0, None
            self.send(text)
        return self.carry_on() if self.paused else True

    def end_pause(self):
        """Leave the task as it is. What you changed goes with your next message."""
        if not self.paused:
            return
        self._remember()
        self.items.append({"role": "event", "text": "Stopped there."})
        self.stopped, self.halted = True, 0.
        self._settle()
        self._left_over()
        self.save()

    def _remember(self):
        """The pause is over, but nothing starts: what you changed goes with your next message."""
        words, _ = self.changed()
        self._lift()
        if words:
            self.answers.append(takeover.told(words))

    def _lift(self):
        self.paused, self.going = "", False
        takeover.end(self.root)

    def _let_go(self, finished: bool):
        self.paused = "held"
        if finished and not self.waiting and not self.going:
            self._remember()
            self.items.append({"role": "event", "text": "It had just finished, so there is nothing to carry on with."})
        elif self.going:
            self.going = False
            self.carry_on()

    def _heard(self, w):
        self.waiting.remove(w)
        del w["item"]["state"], w["item"]["id"]
        self.items.append(w["item"])

    def _left_over(self):
        """What it never read: the next task, or back in the box if you pressed Stop."""
        left = list(self.waiting)
        if not left:
            return
        if self.stopped or not self._available():
            self.waiting = []
            self.input = "\n".join(filter(None, [*(w["item"]["text"] for w in left), self.input]))
            self.cursor, self.anchor = len(self.input), None
            self.pictures = [f for w in left for f in w["item"]["pictures"]] + self.pictures
            return
        for w in left:
            self._heard(w)
        self._begin("\n\n".join(w["prompt"] for w in left), [f for w in left for f in w["item"]["pictures"]])

    def _begin(self, prompt: str, pictures: list[str]):
        o = S.opts
        p, st = self.providers[o.provider], self.status[o.provider]
        first = "".join(f"{a}\n\n" for a in self.answers) if prompt != COMPACT else ""
        self.answers = [] if first else self.answers
        if o.provider not in self.threads:
            first = "Read atlas_guide before your first change.\n\n" + (f"{notes}\n\n" if (notes := notebook.digest(self.root)) else "") + first
        self.save()                     # so that its tools know which conversation this is
        self.busy, self.running, self.ready, self.stopped, self.started = True, o.provider, False, False, time.time()
        self.cut, self.halted = False, 0.
        self.begun = {}
        view.hold(self.root, pad.on_tab())
        opts = {"model": o.model, "effort": "" if o.effort == "default" else o.effort, "mode": self._mode(st), "pictures": pictures}

        async def emit(e):
            self.events.put(e)

        async def ask(q):
            if self.permit == "all" and not self.paused and (yes := allows(q["options"])):
                return yes
            self.answer = asyncio.get_running_loop().create_future()
            self.events.put({"type": "ask", "ask": q})
            return await self.answer

        async def go(pid=o.provider):
            try:
                t = await p.run(first + prompt, opts, self.threads.get(pid), emit, ask)
                self.events.put({"type": "end", "provider": pid, "thread": t})
            except Exception as e:
                self.events.put({"type": "error", "message": f"{e}"})
                self.events.put({"type": "end", "provider": pid, "thread": self.threads.get(pid)})

        asyncio.run_coroutine_threadsafe(go(), self.loop)

    def _mode(self, st) -> str | None:
        modes = [m["id"] for m in st.get("modes", [])]
        return "auto" if self.permit == "auto" and "auto" in modes else next(iter(modes), None)

    def allow(self, permit: str):
        """Say who allows commands and file changes from now on, also for what is waiting."""
        self.permit = permit
        remember(permit=permit)
        if permit == "all" and self.asking and (yes := allows(self.asking["options"])):
            self.reply(yes)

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
        if self.paused:
            return self.end_pause()
        if self.busy:
            self.stopped, self.halted = True, 0.
            self._settle()

    def picked(self) -> tuple[int, int]:
        """Where the selection in the box begins and ends. Both are the cursor when nothing is selected."""
        return tuple(sorted((self.cursor, self.cursor if self.anchor is None else min(self.anchor, len(self.input)))))

    def write(self, text: str):
        """Put text in the box where the cursor is, in place of what's selected."""
        a, b = self.picked()
        self.input, self.cursor, self.anchor = self.input[:a] + text + self.input[b:], a + len(text), None

    def go(self, to: int, select: bool):
        """Move the cursor, taking the selection with it if Shift is held."""
        self.anchor = (self.cursor if self.anchor is None else self.anchor) if select else None
        self.cursor = max(0, min(to, len(self.input)))

    def at(self, x, y, near=True):
        """The message and the place in its words under the mouse, or the closest."""
        rows = self.lines if near else [r for r in self.lines if r[1] - r[2] * .5 <= y <= r[1] + r[2]]
        if not rows:
            return None
        x0, _, size, row, start, it = min(rows, key=lambda r: abs(r[1] + r[2] * .35 - y))
        n = next((i for i in range(len(row)) if x < x0 + (blf_width(row[:i], size) + blf_width(row[:i + 1], size)) / 2), len(row))
        return it, start + n

    def span(self):
        """The highlight from top to bottom, as ((message number, place), (message number, place)), or None."""
        if not self.marked or any(id(it) not in self.places for it, _ in self.marked):
            return None
        a, b = sorted((self.places[id(it)], n) for it, n in self.marked)
        return (a, b) if a != b else None

    def highlighted(self) -> str:
        if not (s := self.span()):
            return ""
        (i, a), (j, b) = s
        words = [(n, spoken(it)) for n, it in enumerate([*self.items, *(w["item"] for w in self.waiting)]) if i <= n <= j and it["role"] != "tool"]
        return "\n\n".join(t[a if n == i else 0:b if n == j else None] for n, t in words)

    def everything(self) -> str:
        who = {"you": "You", "assistant": "Assistant"}
        return "\n\n".join(f"{who[i['role']]}: {spoken(i)}" for i in self.items if i["role"] in who and i["text"].strip())

    def reply(self, option: str):
        if self.answer and not self.answer.done():
            self.loop.call_soon_threadsafe(self.answer.set_result, option)
        self.asking = None

    def pump(self) -> bool:
        changed = self._woken()
        self._settle()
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
                    self.begun[e["id"]] = time.time()
            elif t == "tool_done":
                old = next((i for i in reversed(self.items[-60:]) if i.get("id") == e["id"]), None)
                if old:
                    bad = not e["ok"] or e.get("output", "").startswith("Nothing was changed")
                    refused = PAUSED in e.get("output", "")
                    self.cut = self.cut or refused
                    old.update(state="stopped" if refused else "failed" if bad else "done", output=e.get("output", "")[:400])
                    if shot := re.search(r"Picture: (.+?\.png)", e.get("output", "")):
                        old["picture"] = shot[1]
            elif t == "context":
                self.context[self.running] = [e["used"], e["most"] or self.context.get(self.running, [0, None])[1]]
            elif t == "thread":
                self.threads[self.running] = e["id"]
            elif t == "ready":
                self.ready = True
                self._tell()
            elif t == "heard":
                if w := next((w for w in self.waiting if w["id"] == e["id"]), None):
                    self._heard(w)
            elif t == "ask":
                self.asking = e["ask"]
            elif t == "error" and not (self.halted and self.cut):       # being cut off isn't a fault to tell
                self.items.append({"role": "error", "text": str(e["message"])[:600]})
            elif t == "status":
                self.status[e["id"]] = e["status"]
            elif t == "end":
                self.busy, self.ready, self.asking = False, False, None
                view.hold(self.root, False)
                self._halt()
                if e.get("thread"):
                    self.threads[e["provider"]] = e["thread"]
                if self.paused:
                    self._let_go(not self.cut and last.get("role") != "error")
                else:
                    self._left_over()
                self.save()


def few(names: list[str]) -> str:
    return ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")


C = Chat()


def scroll(step):
    """One step is a notch of the wheel, three lines."""
    slide(C.offset + step * 57 * bpy.context.preferences.system.ui_scale)


def slide(offset):
    C.offset = max(0, min(offset, C.height - C.room))


@functools.lru_cache(maxsize=1500)
def starts(text, width, size) -> list[int]:
    """Where each wrapped row begins in the text it came from."""
    out, n = [], 0
    for row in wrap(text, width, size):
        n = text.index(row, n)
        out.append(n)
        n += len(row)
    return out


def spoken(it) -> str:
    return plain(it["text"].strip())


LINK = re.compile(r"!?\[([^\]\n]+)\]\(<?((?:[^()\n]|\([^()\n]*\))+?)>?\)")


def about() -> str:
    from . import motion
    broken = (motion.film() or {}).get("pieces", {}) if any(t.startswith("fragment:") for t in S.selected) else {}
    whole, rest = view.whole_groups(S.data, [t[10:] for t in S.selected if t.startswith("component:")])
    names = whole + [pad.label(t) or (broken[k]["name"] if (k := t.partition(":")[2]) in broken else k) for t in S.selected if not t.startswith("component:") or t[10:] in rest]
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
         "atlas_commands": "Read the commands", "atlas_guide": "Read the guide", "atlas_solve": "Solved the circuit", "atlas_simulate": "Simulated over time", "atlas_motion": "Simulated how it moves", "atlas_room": "Looked at the room", "atlas_frequency": "Tested the frequencies", "atlas_analyse": "Analysed the circuit", "atlas_measure": "Measured", "atlas_connectors": "Read connectors",
         "atlas_undo": "Undid a change", "atlas_history": "Looked through the versions", "atlas_restore": "Went back to a version", "atlas_name_version": "Named a version", "atlas_release": "Looked at the releases", "atlas_change": "Worked on the changes", "atlas_rules": "Read the rules", "atlas_screen": "Looked at your screen", "atlas_show": "Changed what you see",
         "ToolSearch": "Got its tools ready", "Glob": "Looked for files", "Grep": "Searched the files", "Read": "Read a file", "Write": "Wrote a file", "Edit": "Edited a file",
         "atlas_look": "Moved your view", "Bash": "Ran a command", "PowerShell": "Ran a command", "WebSearch": "Searched the web", "WebFetch": "Read a web page", "compact": "Summed up the older messages",
         "atlas_camera": "Looked through a camera", "atlas_place": "Placed the parts", "atlas_stack": "Added up tolerances", "atlas_drawing": "Drew a drawing", "atlas_inspection": "Planned or judged an inspection", "atlas_designs": "Looked in the library", "atlas_insert": "Put in a design", "atlas_save_design": "Kept a design",
         "atlas_advise": "Compared materials", "atlas_harness": "Laid the wires", "atlas_stress": "Worked out how strong it is", "atlas_load_cases": "Looked at the load cases", "atlas_measured": "Compared with a measurement", "atlas_reality": "Compared the real robot", "atlas_robot": "Wrote the robot's files", "atlas_second_opinion": "Checked it in MuJoCo", "atlas_dataset": "Saved a dataset", "atlas_limits": "Read a part's limits", "atlas_faults": "Tested faults", "atlas_trials": "Tried it many times", "atlas_tests": "Tested the code", "atlas_board": "Used the real board", "atlas_drive": "Looked at real drives", "atlas_start": "Started work in the background", "atlas_jobs": "Checked the background work", "atlas_draft": "Used a scratch copy", "atlas_notes": "Used the notes", "atlas_search": "Searched everything"}


QUIET = {"ToolSearch", "Glob", "Grep", "atlas_guide", "atlas_commands", "atlas_screen", "atlas_get", "atlas_library", "atlas_connectors", "atlas_rules"}


def draw(region):
    C.attach()
    k = bpy.context.preferences.system.ui_scale
    W, H = region.width, region.height
    gpu2d.box(region, 0, 0, W, H, BG)
    size, lead, pad = 13 * k, 19 * k, 14 * k
    C.buttons, C.lines = [], []
    C.places = {id(it): n for n, it in enumerate([*C.items, *(w["item"] for w in C.waiting)])}
    lines = wrap(C.input or "", W - 4 * pad, size) if C.input else [""]
    shown = lines[-6:]
    box_h = max(1, len(shown)) * lead + 1.3 * pad
    base = 12 * k + box_h + 12 * k
    y = base + lead + (58 * k if C.pictures else 0)
    above = y
    if q := _question():
        y = _ask(region, q, y, W, pad, size, lead, k)
    top = y
    y -= C.offset
    for w in reversed(C.waiting):
        y = _item(region, w["item"], y, W, pad, size, lead, top, k)
    for j in C.behind:
        for r in reversed(wrap(f"{jobs.title(j)} goes on in the background, {jobs.lasted(j)} so far", W - 2 * pad, size)):
            gpu2d.draw_text(pad, y, r, size, SOFT)
            y += lead
        y += lead * .4
    if C.paused:
        y = _paused(region, y, W, pad, size, lead, top, k)
    elif C.busy:
        y = _pills(region, [("Pause", "pause", CARD), ("Stop", "stop", CARD)], pad, y, size, top, k) + lead * .4
        n = int(time.time() * 2.5) % 4
        step = min((C.begun[i["id"]] for i in C.items[-60:] if i.get("state") == "running" and i.get("id") in C.begun), default=None)
        on = f", {jobs.long(time.time() - step)} on this step" if step and time.time() - step > 20 else ""
        for r in reversed(wrap(f"Working for {jobs.long(time.time() - C.started)}{on}{'.' * n}", W - 2 * pad, size)):
            gpu2d.draw_text(pad, y, r, size, SOFT)
            y += lead
        y += lead * .4
    for run in reversed(runs(C.items)):
        it = run[0]
        key = W, k, it.get("id") in C.opened, *((len(i.get("text", "")), i.get("state"), i.get("picture")) for i in run)
        known, high = C.sizes.get(id(it), (None, 0))
        if known != key or y <= H and y + high >= top:
            end = _steps(region, run, y, W, pad, size, lead, top, k) if it["role"] == "tool" else _item(region, it, y, W, pad, size, lead, top, k)
            C.sizes[id(it)] = key, high = key, end - y
        y += high
    before, C.height, C.room = C.height, y + C.offset - top, H - top - 12 * k
    if C.hold:
        C.hold = False
        slide(C.offset + C.height - before)
        return draw(region)
    if C.offset:
        slide(C.offset + max(0, C.height - before) if C.busy else C.offset)
    if not C.items:
        _welcome(H, W, pad, size, lead)
    gpu2d.box(region, 0, 0, W, top - 6 * k, BG)
    if q:
        _ask(region, q, above, W, pad, size, lead, k)
    C.lines = [r for r in C.lines if top - 6 * k < r[1] < H]
    _scrollbar(region, W, H, top, k)
    _copy_button(region, W, H, top, k)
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
    left = W - 3 * pad - w
    if full := C.context.get(S.opts.provider):
        left -= _meter(region, W - 2 * pad - w, base - 2 * k, full, size * .92, k) + pad
    if S.selected:
        gpu2d.draw_text(pad, base - 2 * k, _fits([f"Selected: {about()}", about()], left, size * .92), size * .92, SKY)
    gpu2d.box(region, pad, 12 * k, W - 2 * pad, box_h, CARD, BLUE if C.focus else LINE, 8 * k, 1.4 if C.focus else 1)
    C.buttons.append(((pad, 12 * k, W - pad, 12 * k + box_h), "input"))
    ty = 12 * k + box_h - .65 * pad - size * .85
    if not C.input and not C.focus:
        hints = ["Say what to change…"] if C.paused == "held" else ["Enter queues, Ctrl Enter steers", "Enter queues", "Queue…"] if C.busy else ["Ask for a circuit, a part, a change…", "Ask for a change…", "Ask…"]
        gpu2d.draw_text(2 * pad, ty, _fits(hints, W - 4 * pad, size), size, SOFT)
    a, b = C.picked()
    begins = starts(C.input, W - 4 * pad, size)[-6:] if a != b else []
    for i, t in enumerate(shown):
        if begins and (x0 := max(a - begins[i], 0)) < (x1 := min(b - begins[i], len(t))):
            left = 2 * pad + blf_width(t[:x0], size)
            gpu2d.box(region, left, ty - i * lead - size * .3, 2 * pad + blf_width(t[:x1], size) - left, size * 1.4, (*BLUE[:3], .5))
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


def _pills(region, buttons, x, y, size, floor, k) -> float:
    """Buttons beside each other: (words, what a click does, colour). Returns the height above them."""
    high = 25 * k
    for words, does, colour in buttons:
        w = blf_width(words, size) + 24 * k
        if y + high > floor:
            gpu2d.box(region, x, y, w, high, colour, LINE if colour is CARD else None, 6 * k)
            gpu2d.draw_text(x + w / 2, y + high / 2, words, size, INK, "c", "c")
            C.buttons.append(((x, max(y, floor), x + w, y + high), does))
        x += w + 8 * k
    return y + high


def _paused(region, y, W, pad, size, lead, floor, k) -> float:
    """That the design is yours now, what you changed, and the way back."""
    names = C.changed()[1]
    rows = [("You changed " + few(names) + ".", INK)] if names else []
    if C.going:
        rows.append(("It carries on as soon as the step it was on is done.", SOFT))
    elif C.paused == "ending":
        rows.append(("It is finishing the step it was on, which can't change the design any more.", SOFT))
    else:
        rows.append(("Carry on tells it what you changed. You can also type what to do differently." if names else "Change what you like. When you press Carry on, it is told what you changed.", SOFT))
    rows = [(r, colour) for words, colour in rows for r in wrap(words, W - 4 * pad, size)]
    h = (len(rows) + 1.2) * lead + 25 * k + 30 * k
    gpu2d.box(region, pad, y, W - 2 * pad, h, CARD, AMBER, 8 * k, 1.4)
    _pills(region, [*([] if C.going else [("Carry on", "carry", BLUE)]), ("Stop here", "endpause", LINE)], 2 * pad, y + 11 * k, size, floor, k)
    ty = y + h - lead
    gpu2d.draw_text(2 * pad, ty, "Paused. The design is yours.", size, AMBER)
    for words, colour in rows:
        ty -= lead
        gpu2d.draw_text(2 * pad, ty, words, size, colour)
    return y + h + 12 * k


def _meter(region, right, y, full, size, k) -> float:
    """How full the conversation is, ending at right. Returns its width."""
    part = min(full[0] / full[1], 1) if full[1] else 0
    words = f"{part:.0%} full" if full[1] else f"{full[0] / 1000:.0f}k"
    w = blf_width(words, size)
    gpu2d.draw_text(right - w, y, words, size, AMBER if part > .8 else SOFT)
    C.buttons.append(((right - w - 6 * k, y - 6 * k, right + 6 * k, y + size + 4 * k), "context"))
    return w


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


def _copy_button(region, W, H, top, k):
    span = C.span()
    ends = [r for r in C.lines if span and (C.places[id(r[5])], r[4]) <= span[1]]
    if not ends:
        return
    low = min(ends, key=lambda r: r[1])
    w, h = 66 * k, 24 * k
    x, y = W - w - 18 * k, min(max(low[1] - h - 6 * k, top + 4 * k), H - h - 4 * k)
    gpu2d.box(region, x, y, w, h, BLUE, None, 12 * k)
    gpu2d.draw_text(x + w / 2, y + h / 2, "Copied" if C.copied else "Copy", 12 * k, INK, "c", "c")
    C.buttons.insert(0, ((x, y, x + w, y + h), "copy"))


def _row(region, it, x, y, size, row, start, colour):
    """One row of a message's words, highlighted where the person dragged over it."""
    C.lines.append((x, y, size, row, start, it))
    if span := C.span():
        n = C.places[id(it)]
        a = 0 if (n, start) >= span[0] else span[0][1] - start if n == span[0][0] else len(row)
        b = len(row) if (n, start + len(row)) <= span[1] else span[1][1] - start if n == span[1][0] else 0
        if 0 <= a < b:
            x0 = x + blf_width(row[:a], size)
            gpu2d.box(region, x0, y - size * .3, x + blf_width(row[:b], size) - x0, size * 1.4, (*BLUE[:3], .5))
    gpu2d.draw_text(x, y, row, size, colour)


def _welcome(H, W, pad, size, lead):
    y = H * .62
    gpu2d.draw_text(pad, y, "What are we building?", min(size * 1.7, (W - 2 * pad) / 11.5), INK)
    y -= lead * 2
    for t in wrap("The assistant edits the same design you do, through the same commands, and every change is checked against the rules. You can undo anything it does with Ctrl Z.", W - 2 * pad, size):
        gpu2d.draw_text(pad, y, t, size, SOFT)
        y -= lead


def runs(items) -> list[list[dict]]:
    """The conversation with steps that follow each other put together."""
    out = []
    for it in items:
        if out and it["role"] == out[-1][0]["role"] == "tool":
            out[-1].append(it)
        else:
            out.append([it])
    return out


def _tool(it) -> str:
    return it["name"].split("__")[-1]


def _did(it) -> str:
    name = _tool(it)
    if name == "atlas_apply" and it["state"] == "failed":
        return "A change was refused"
    return TOOLS.get(name, name.replace("_", " ")) + {"failed": " (failed)", "stopped": " (stopped)"}.get(it["state"], "")


def summary(steps) -> str:
    """Steps in one line: how many, then each kind once."""
    times = {}
    for it in steps:
        times[_did(it)] = times.get(_did(it), 0) + 1
    return f"{len(steps)} steps: " + ", ".join(t[0].lower() + t[1:] + f" ×{c}" * (c > 1) for t, c in times.items())


def _steps(region, run, y, W, pad, size, lead, floor, k):
    """Steps done one after another: one line and small pictures, until the person unfolds them."""
    steps = [it for it in run if _tool(it) not in QUIET or it["state"] != "done"]
    past = [it for it in steps if it["state"] != "running"]
    opened = run[0]["id"] in C.opened
    if opened or len(past) < 2:
        for it in reversed(steps):
            y = _item(region, it, y, W, pad, size, lead, floor, k)
    else:
        for it in reversed(steps):
            if it["state"] == "running":
                y = _item(region, it, y, W, pad, size, lead, floor, k)
        wide = W - 2 * pad - 16 * k
        y = _pictures(region, [it["picture"] for it in past if it.get("picture")][-_across(wide, k):], pad + 16 * k, y, wide, floor, k)
    if len(past) < 2:
        return y
    if y > floor - lead:
        gpu2d.draw_text(pad, y, "▾" if opened else "▸", size * 1.5, BAD if past[-1]["state"] == "failed" else SOFT)
        gpu2d.draw_text(pad + 16 * k, y, _cut(summary(past), W - 2 * pad - 16 * k, size * .95), size * .95, SOFT)
        C.buttons.append(((pad, max(y - 5 * k, floor), W - pad, y + size + 3 * k), f"fold:{run[0]['id']}"))
    return y + lead * 1.25


def _item(region, it, y, W, pad, size, lead, floor, k):
    role = it["role"]
    if role == "tool":
        name = _tool(it)
        if name in QUIET and it["state"] == "done":
            return y
        c = {"running": AMBER, "done": OK, "failed": BAD, "stopped": SOFT}[it["state"]]
        text = _did(it)
        extra = ""
        if name == "atlas_apply":
            m = re.findall(r'"do":\s*"(\w+)"', it.get("input", "")) or re.findall(r"'do': '(\w+)'", it.get("input", ""))
            extra = ", ".join(dict.fromkeys(x.replace("_", " ") for x in m))
        rows = wrap(it.get("output", ""), W - 3 * pad, size * .88)[:3] if it["state"] == "failed" else []
        if it.get("picture"):
            y = _pictures(region, [it["picture"]], pad + 16 * k, y, W - 2 * pad - 16 * k, floor, k)
        for r in reversed(rows):
            gpu2d.draw_text(pad + 16 * k, y, r, size * .88, SOFT)
            y += lead * .9
        gpu2d.box(region, pad + 1, y + 1 * k, 7 * k, 7 * k, c, None, 3.5 * k)
        w = gpu2d.draw_text(pad + 16 * k, y, text, size * .95, INK if it["state"] == "running" else SOFT)
        if extra:
            gpu2d.draw_text(pad + 24 * k + w, y, wrap(extra, W - 3 * pad - w, size * .88)[0], size * .88, fade_soft())
        return y + lead * 1.25
    shape = spoken(it), W - (4 if role == "you" else 2) * pad, size
    rows = list(zip(wrap(*shape), starts(*shape)))
    if role == "you":
        state = it.get("state")
        under = "Goes in at its next step" if state == "steering" and C.ready else "Queued" if state else f"About {it['about']}" if it.get("about") else ""
        if state == "queued" and C.ready:
            w = blf_width("Steer now", size * .88)
            gpu2d.draw_text(W - 2 * pad - w, y, "Steer now", size * .88, SKY)
            C.buttons.append(((W - 2 * pad - w - 6 * k, max(y - 5 * k, floor), W - 2 * pad + 6 * k, y + size + 3 * k), f"steer:{it['id']}"))
        if under:
            gpu2d.draw_text(2 * pad, y, _cut(under, W - 4 * pad, size * .88), size * .88, SOFT)
            y += lead * 1.1
        y = _pictures(region, it.get("pictures", ()), 2 * pad, y, W - 4 * pad, floor, k)
        if not it["text"]:
            return y + 6 * k
        h = len(rows) * lead + pad * .9
        gpu2d.box(region, pad, y - 4 * k, W - 2 * pad, h, CARD, None, 8 * k)
        ty = y - 4 * k + h - pad * .45 - size
        for r, start in rows:
            _row(region, it, 2 * pad, ty, size, r, start, INK)
            ty -= lead
        return y + h + 10 * k
    for words, target in reversed(links(it["text"]) if role == "assistant" else []):
        if _is_picture(target):
            y = _pictures(region, [target], pad, y, W - 2 * pad, floor, k)
        elif y > floor - lead:
            w = gpu2d.draw_text(pad, y, _cut(f"Open {words}", W - 2 * pad, size), size, SKY)
            C.buttons.append(((pad, max(y - 4 * k, floor), pad + w, y + size), f"open:{target}"))
            y += lead
        else:
            y += lead
    for r, start in reversed(rows):
        if y > floor - lead:
            _row(region, it, pad, y, size, r, start, BAD if role == "error" else SOFT if role == "event" else INK)
        y += lead
    return y + 8 * k


def _cut(text, width, size) -> str:
    rows = wrap(text, width, size)
    return rows[0] if len(rows) == 1 else rows[0].rstrip(", ") + "…"


def _fits(ways: list[str], width, size) -> str:
    """The first of these that fits, or as much as fits of the last."""
    return next((t for t in ways if blf_width(t, size) <= width), None) or _cut(ways[-1], width, size)


SMALL = 52


def _across(width, k) -> int:
    """How many small pictures fit beside each other."""
    return max(1, int((width + 6 * k) // ((SMALL + 6) * k)))


def _pictures(region, paths, x, y, width, floor, k):
    """Small pictures in rows; click one to open it full size. Returns the height above them."""
    n = _across(width, k)
    got = [(p, *g) for p in paths if (g := gpu2d.picture(p, int(SMALL * k)))]
    for i in reversed(range(0, len(got), n)):
        row, left = got[i:i + n], x
        high = max(h for *_, h in row)
        for path, texture, w, h in row:
            gpu2d.box(region, left - 1, y - 1, w + 2, h + 2, LINE)
            gpu2d.draw_picture(texture, left, y, w, h)
            if y + h > floor:
                C.buttons.append(((left, max(y, floor), left + w, y + h), f"open:{path}"))
            left += w + 6 * k
        y += high + 8 * k
    return y


def fade_soft():
    return (*SOFT[:3], .7)


def _question() -> dict | None:
    """An approval the assistant is waiting for: for a step of its own, or for something on the real board, which "Allow everything" never covers."""
    from . import allow
    if q := allow._now["q"]:
        return {"title": f"May the program of {q['ref']} run on this computer?", "input": "It runs on this computer itself while it is simulated, so read it first. Its window has the buttons.", "options": [{"name": "Read the program", "id": "look"}, {"name": "Don't", "id": "no"}], "allow": True}
    if C.asking:
        return C.asking
    from . import bench as board
    from .. import bench
    if a := board._now["ask"]:
        return {"title": "The assistant asks for your yes", "input": bench.question(a), "options": [{"name": "Yes", "id": "yes"}, {"name": "No", "id": "no"}], "board": True}


def _ask(region, q, y, W, pad, size, lead, k):
    """Only the person can answer it."""
    detail = q["input"] if isinstance(q["input"], str) else json.dumps(q["input"], default=str)
    rows = wrap(str(q["title"]), W - 4 * pad, size)[:3] + wrap(detail, W - 4 * pad, size * .88)[:6]
    x, line, places = 2 * pad, 0, []
    for name, does in [*((o["name"], f"{'allow' if q.get('allow') else 'board' if q.get('board') else 'ask'}:{o['id']}") for o in q["options"]), *([] if q.get("board") or q.get("allow") else [("Allow everything", "permit:all")])]:
        blf.size(0, size)
        w = blf.dimensions(0, name)[0] + 22 * k
        if places and x + w > W - 2 * pad:
            x, line = 2 * pad, line + 1
        places.append((x, line, w, name, does))
        x += w + 8 * k
    h = len(rows) * lead + (44 + 33 * line) * k
    gpu2d.box(region, pad, y, W - 2 * pad, h, CARD, AMBER, 8 * k, 1.4)
    ty = y + h - lead
    for r in rows:
        gpu2d.draw_text(2 * pad, ty, r, size * .92, INK)
        ty -= lead
    for x, at, w, name, does in places:
        low = y + (9 + 33 * (line - at)) * k
        gpu2d.box(region, x, low, w, 25 * k, LINE, None, 5 * k)
        gpu2d.draw_text(x + 11 * k, low + 8 * k, name, size, INK)
        C.buttons.append(((x, low, x + w, low + 25 * k), does))
    return y + h + 14 * k


PAUSING = {"pause": C.pause, "stop": C.stop, "carry": C.press_on, "endpause": C.end_pause}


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
        elif kind == "allow":
            from . import allow
            allow.show() if what == "look" else allow.answer(what)
        elif kind == "board":
            from .bench import answer
            answer(what == "yes")
        elif kind == "permit":
            S.opts.permit = what
        elif kind == "open":
            bpy.ops.wm.path_open(filepath=what) if _is_picture(what) else bpy.ops.wm.url_open(url=what)
        elif kind == "drop":
            C.pictures.pop(int(what))
        elif kind == "context":
            bpy.ops.atlas.chat_context("INVOKE_DEFAULT")
        elif kind in PAUSING:
            PAUSING[kind]()
        elif kind == "steer":
            C.steer(what)
        elif kind == "fold":
            C.opened ^= {what}
            C.hold = True
        elif kind == "newest":
            C.offset = 0
        elif kind == "copy":
            bpy.ops.atlas.chat_copy()
        elif kind == "bar":
            self.grab = event.mouse_y, C.offset
        self.area.tag_redraw()

    def invoke(self, context, event):
        name = self._hit(event)
        self.area, self.region, self.grab, self.marking = context.area, context.region, None, False
        if name is None and not self._mark(event):
            return {"PASS_THROUGH"}
        if name is None:
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}
        if name == "attach":
            bpy.ops.atlas.chat_picture("INVOKE_DEFAULT")
            return {"FINISHED"}
        if name != "input":
            self._act(name, event)
            if not self.grab:
                return {"FINISHED"}
        else:
            C.focus, C.cursor, C.anchor = True, len(C.input), None
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _mark(self, event) -> bool:
        """Begin highlighting if the press is on a message's words. A press anywhere takes the last highlight off."""
        spot = C.at(event.mouse_region_x, event.mouse_region_y, near=False)
        self.marking = spot is not None
        C.marked, C.copied = [spot, spot] if spot else None, False
        self.area.tag_redraw()
        return self.marking

    def modal(self, context, event):
        t, press = event.type, event.value == "PRESS"
        s, c, (a, b) = C.input, C.cursor, C.picked()
        if self.marking:
            if t == "MOUSEMOVE" and C.marked:
                y = event.mouse_y - self.region.y
                if not 0 < y < self.region.height:
                    scroll(1 if y > 0 else -1)
                C.marked[1] = C.at(event.mouse_x - self.region.x, y) or C.marked[1]
                self.area.tag_redraw()
            elif t == "LEFTMOUSE" and event.value == "RELEASE":
                self.marking = False
                return {"RUNNING_MODAL"} if C.focus else {"FINISHED"}
            return {"PASS_THROUGH"} if t in ("WHEELUPMOUSE", "WHEELDOWNMOUSE") else {"RUNNING_MODAL"}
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
            return self._blur({"CANCELLED", "PASS_THROUGH"} if t != "ESC" else {"FINISHED"})      # finished would count as handled, and a click on a part would select nothing
        if t in ("WHEELUPMOUSE", "WHEELDOWNMOUSE", "MIDDLEMOUSE", "TRACKPADPAN", "TRACKPADZOOM"):
            return {"PASS_THROUGH"}
        if t == "LEFTMOUSE":
            name = self._hit(event) if press else None
            if name == "attach":
                self._blur(None)
                bpy.ops.atlas.chat_picture("INVOKE_DEFAULT")
                return {"FINISHED"}
            if press:
                C.anchor = None
            if press and name is None:
                self._mark(event)
            elif press:
                self._act(name, event)
            return {"RUNNING_MODAL"}
        if t == "RIGHTMOUSE" and press and inside:
            bpy.ops.atlas.chat_menu("INVOKE_DEFAULT")
            return {"RUNNING_MODAL"}
        if not press:
            return {"RUNNING_MODAL"}
        if t in ("RET", "NUMPAD_ENTER") and not event.shift:
            if event.ctrl and not s.strip() and not C.pictures:
                C.steer()
            elif C.send(s, steer=event.ctrl):
                C.input, C.cursor, C.anchor = "", 0, None
        elif t in ("RET", "NUMPAD_ENTER"):
            C.write("\n")
        elif t in ("BACK_SPACE", "DEL") and a != b:
            C.write("")
        elif t == "BACK_SPACE":
            n = len(s[:c].rstrip().rpartition(" ")[0]) if event.ctrl else c - 1
            if c:
                C.input, C.cursor = s[:n] + s[c:], n
        elif t == "DEL":
            C.input = s[:c] + s[c + 1:]
        elif t in ("LEFT_ARROW", "RIGHT_ARROW"):
            C.go((a if t == "LEFT_ARROW" else b) if a != b and not event.shift else c + (1 if t == "RIGHT_ARROW" else -1), event.shift)
        elif t in ("PAGE_UP", "PAGE_DOWN"):
            slide(C.offset + C.room * (.9 if t == "PAGE_UP" else -.9))
        elif t in ("HOME", "END"):
            C.go(0 if t == "HOME" else len(s), event.shift)
        elif t == "A" and event.ctrl:
            C.anchor, C.cursor, C.marked = 0, len(s), None
        elif t in ("C", "X") and event.ctrl:
            if a != b:
                context.window_manager.clipboard = s[a:b]
                if t == "X":
                    C.write("")
            elif t == "C" and C.span():
                bpy.ops.atlas.chat_copy()
        elif t == "V" and event.ctrl:
            clip = context.window_manager.clipboard
            if not clip:
                C.paste()
            C.write(clip)
        elif event.unicode and not event.ctrl and not event.alt:
            C.write(event.unicode)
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
    filter_glob: StringProperty(default=";".join(f"*{t}" for t in TYPES), options={"HIDDEN", "SKIP_SAVE"})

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


class ATLAS_OT_chat_copy(bpy.types.Operator):
    """Copy words from the chat"""
    bl_idname, bl_label, bl_options = "atlas.chat_copy", "Copy", {"INTERNAL"}
    what: StringProperty(default="highlighted", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return view_of(context) == "chat"

    def execute(self, context):
        text = C.highlighted() if self.what == "highlighted" else C.everything() if self.what == "all" else spoken(C.items[int(self.what)])
        if text:
            context.window_manager.clipboard = text
            self.report({"INFO"}, "Copied")
            C.copied = self.what == "highlighted"
            redraw()
        return {"FINISHED"}


class ATLAS_OT_chat_menu(bpy.types.Operator):
    """Copy from the chat"""
    bl_idname, bl_label, bl_options = "atlas.chat_menu", "Chat menu", {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return view_of(context) == "chat"

    def invoke(self, context, event):
        spot = C.at(event.mouse_region_x, event.mouse_region_y, near=False)
        n = next((i for i, it in enumerate(C.items) if spot and it is spot[0]), None)

        def menu(popup, _):
            if C.span():
                popup.layout.operator("atlas.chat_copy", text="Copy", icon="COPYDOWN")
            if n is not None:
                popup.layout.operator("atlas.chat_copy", text="Copy this message").what = str(n)
            popup.layout.operator("atlas.chat_copy", text="Copy the whole chat").what = "all"
        if C.items:
            context.window_manager.popup_menu(menu)
        return {"FINISHED"}


class ATLAS_OT_chat_context(bpy.types.Operator):
    """Make room by putting the older messages into a summary. What you see here stays"""
    bl_idname, bl_label, bl_options = "atlas.chat_context", "Compact it now", {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return not C.busy and not C.paused and S.opts.provider in C.threads

    def invoke(self, context, event):
        used, most = C.context[S.opts.provider]

        def menu(popup, _):
            popup.layout.label(text=f"{used:,} of {most:,} tokens" if most else f"{used:,} tokens")
            popup.layout.label(text="When it's nearly full, older messages are summed up by themselves.")
            popup.layout.operator_context = "EXEC_DEFAULT"
            popup.layout.operator("atlas.chat_context", icon="FULLSCREEN_EXIT")
        context.window_manager.popup_menu(menu, title="What the assistant remembers")
        return {"FINISHED"}

    def execute(self, context):
        C.send(COMPACT)
        redraw()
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


class ATLAS_OT_chat_pause(bpy.types.Operator):
    """Take over from the assistant. It finishes the step it is on, and from now on only you change the design, until you let it carry on"""
    bl_idname, bl_label = "atlas.chat_pause", "Pause the assistant"

    @classmethod
    def poll(cls, context):
        return C.busy and not C.paused and not C.stopped

    def execute(self, context):
        C.pause()
        redraw()
        return {"FINISHED"}


class ATLAS_OT_chat_carry_on(bpy.types.Operator):
    """Let the assistant go on with its task. It is told what you changed"""
    bl_idname, bl_label = "atlas.chat_carry_on", "Carry on"

    @classmethod
    def poll(cls, context):
        return bool(C.paused) and not C.going

    def execute(self, context):
        C.press_on()
        redraw()
        return {"FINISHED"}


class ATLAS_OT_chat_new(bpy.types.Operator):
    """Start a new conversation. This one stays in the list of earlier chats, and the design stays as it is"""
    bl_idname, bl_label = "atlas.chat_new", "New chat"

    @classmethod
    def poll(cls, context):
        return not C.busy

    def execute(self, context):
        C.switch()
        redraw()
        return {"FINISHED"}


class ATLAS_OT_chat_open(bpy.types.Operator):
    """Go back to this conversation. The design stays as it is now"""
    bl_idname, bl_label, bl_options = "atlas.chat_open", "Open chat", {"INTERNAL"}
    chat: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return not C.busy

    def execute(self, context):
        C.switch(self.chat)
        redraw()
        return {"FINISHED"}


class ATLAS_MT_chats(bpy.types.Menu):
    """Earlier chats about this design"""
    bl_idname, bl_label = "ATLAS_MT_chats", "Earlier chats"

    def draw(self, context):
        old = C.earlier()
        for i, title in old:
            self.layout.operator("atlas.chat_open", text=title, translate=False).chat = i
        if not old:
            self.layout.label(text="No earlier chats yet")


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


PERMITS = [("ask", "Ask me", "Wait for you before each command and each file it changes", "LOCKED", 0),
           ("auto", "Check by itself", "Claude judges each step and doesn't take risky ones. ChatGPT works inside the design's folder. It seldom has to wait for you", "CHECKMARK", 1),
           ("all", "Allow everything", "Nothing waits for you. It can run any command and change or delete any file on this computer", "UNLOCKED", 2)]


def get_permit(_) -> int:
    if not C.permit:
        C.permit = settings().get("permit", "ask")
    return next((p[4] for p in PERMITS if p[0] == C.permit), 0)


def set_permit(_, n):
    C.allow(PERMITS[n][0])


def topbar(layout):
    """The way to take over from any tab, also where the chat isn't shown."""
    if C.paused:
        layout.label(text="AI paused")
        layout.operator("atlas.chat_carry_on", icon="PLAY", depress=True)
    elif C.busy:
        layout.operator("atlas.chat_pause", text="Pause AI", icon="PAUSE")


def _picks() -> list[tuple[str, float]]:
    """What to choose about the assistant, and how wide each menu is."""
    ready = C.status.get(S.opts.provider, {}).get("available")
    return [("provider", 3.6)] + [("model", 6)] * bool(ready) + [("effort", 3)] * bool(ready and len(effort_items(None, None)) > 1)


class ATLAS_PT_chat_picks(bpy.types.Panel):
    """Which assistant, which model, and how long it thinks"""
    bl_label, bl_space_type, bl_region_type, bl_options, bl_ui_units_x = "Assistant", "TOPBAR", "HEADER", {"INSTANCED"}, 12

    def draw(self, context):
        for name, _ in _picks():
            self.layout.prop(S.opts, name)


def header(layout, context):
    o, st = S.opts, C.status.get(S.opts.provider)
    ready = st and st.get("available")
    layout.operator("atlas.chat_new", text="", icon="ADD")      # first, so a narrow panel never cuts it off
    layout.menu("ATLAS_MT_chats", text="", icon="TIME")
    if C.busy or C.paused:
        layout.operator("atlas.chat_carry_on", text="", icon="PLAY") if C.paused else layout.operator("atlas.chat_pause", text="", icon="PAUSE")
        layout.operator("atlas.chat_stop", text="", icon="SNAP_FACE")
    r = layout.row()
    r.alert = o.permit == "all"
    r.prop(o, "permit", icon_only=True)
    picks = _picks()
    room = context.region.width / (20 * context.preferences.system.ui_scale) - 5.6 - bool(C.busy or C.paused) * 2.4
    fit = min(1, room / sum(w for _, w in picks))
    if fit < .8:        # too narrow to read three menus beside each other
        named = "model" if ready else "provider"
        r = layout.row()
        r.ui_units_x = max(room, 3)
        r.popover("ATLAS_PT_chat_picks", text=layout.enum_item_name(o, named, getattr(o, named)))
    else:
        for name, width in picks:
            r = layout.row()
            r.ui_units_x = width
            r.prop(o, name, text="")
    if not st:
        layout.label(text="Connecting…")
    elif not ready:
        layout.label(text="Not available", icon="ERROR")
        layout.operator("atlas.chat_refresh", text="", icon="FILE_REFRESH")


CLASSES = (ATLAS_PT_chat_picks, ATLAS_OT_chat_click, ATLAS_OT_chat_picture, ATLAS_OT_chat_paste, ATLAS_OT_chat_copy, ATLAS_OT_chat_menu, ATLAS_OT_chat_context, ATLAS_FH_picture, ATLAS_OT_chat_stop, ATLAS_OT_chat_pause, ATLAS_OT_chat_carry_on, ATLAS_OT_chat_new, ATLAS_OT_chat_open, ATLAS_MT_chats, ATLAS_OT_chat_refresh)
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
        _keys.append((km, km.keymap_items.new("atlas.chat_copy", "C", "PRESS", ctrl=True, head=True)))
        _keys.append((km, km.keymap_items.new("atlas.chat_menu", "RIGHTMOUSE", "PRESS", head=True)))


def unregister():
    for km, it in _keys:
        km.keymap_items.remove(it)
    _keys.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
