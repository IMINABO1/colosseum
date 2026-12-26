"""Pausing the assistant: only the person changes the design, nothing long is thrown away, and it carries on knowing what they did."""
import asyncio
import importlib
import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import atlas
from atlas import jobs, takeover
from atlas.agent import providers
from atlas.doc import PAUSED, Design, Paused, locked
from atlas.mech import commands  # noqa: F401

BOX = {"id": "body", "type": "box", "size": [40, 30, 10]}
HOLE = {"id": "h", "type": "hole", "face": ">Z", "at": [[0, 0]], "size": "M3"}


def made(root=None) -> Design:
    d = Design(root or tempfile.mkdtemp())
    d.apply([{"do": "set_param", "name": "wall", "value": 2}, {"do": "add_part", "name": "lid", "features": [BOX, HOLE]}, {"do": "add_component", "part": "lid", "ground": True}], "assistant")
    return d


def wall(root) -> float:
    return Design(root).data["params"]["wall"]


def to(v) -> dict:
    return {"do": "set_param", "name": "wall", "value": v}


def refused(fn):
    try:
        fn()
    except Paused as e:
        return str(e) == PAUSED
    return False


# ---- the design is the person's

def test_only_the_person_changes_a_paused_design():
    d = made()
    d.apply({"do": "set_param", "name": "wall", "value": 1})
    d.apply(to(2))
    d.apply({"do": "set_param", "name": "gap", "value": 1})
    was = json.dumps(d.data)
    takeover.begin(d.root)
    assert refused(lambda: d.apply(to(5), "assistant")) and json.dumps(d.data) == was
    assert refused(lambda: d.restore(1, "assistant")) and refused(lambda: d.replace(lambda now: {**now, "name": "Other"}, "assistant", ""))
    assert wall(d.root) == 2 and d.data["name"] != "Other"
    d.apply(to(3), "you")
    assert wall(d.root) == 3
    takeover.end(d.root)
    d.apply(to(4), "assistant")
    assert wall(d.root) == 4 and not takeover.paused(d.root) and not takeover.before(d.root)


def test_a_change_that_began_before_the_pause_does_not_land_after_it():
    d = made()
    real = d._one
    d._one = lambda c, i: (takeover.begin(d.root), real(c, i))[1]
    assert refused(lambda: d.apply(to(9), "assistant")) and wall(d.root) == 2


def test_what_it_left_is_kept_only_when_nothing_is_being_written():
    d = made()
    takeover.begin(d.root)
    with locked(d.root / ".atlas" / "lock"):
        assert not takeover.keep(d.root) and takeover.before(d.root) is None
    assert takeover.keep(d.root)
    d.apply(to(7))
    assert takeover.keep(d.root) and takeover.before(d.root)["params"]["wall"] == 2, "it is kept once"


def test_a_scratch_copy_and_work_in_the_background():
    d = made()
    takeover.begin(d.root)
    copy = made()
    copy.apply(to(6), "assistant")
    job = takeover.patient(Design(d.root))
    done = threading.Thread(target=lambda: job.apply(to(8), "assistant"), daemon=True)
    done.start()
    time.sleep(.3)
    assert done.is_alive() and wall(d.root) == 2, "it waits instead of losing what it worked out"
    d.apply({"do": "set_param", "name": "mine", "value": 1})
    takeover.end(d.root)
    done.join(5)
    now = Design(d.root).data["params"]
    assert now == {"wall": 8, "mine": 1}, now


# ---- what it is told

def test_changes_are_told_down_to_the_number():
    d = made()
    old = json.loads(json.dumps(d.data))
    d.apply([to(3), {"do": "edit_feature", "part": "lid", "id": "body", "changes": {"size": [50, 30, 10]}}, {"do": "add_feature", "part": "lid", "feature": {"id": "f", "type": "fillet", "edges": "|Z", "r": 2}}, {"do": "add_part", "name": "post", "features": [BOX]}])
    got = takeover.changes(old, d.data)
    assert got[0] == "params.wall: 2 → 3" and "parts.lid.features.body.size: [40, 30, 10] → [50, 30, 10]" in got, got
    assert any(x.startswith("parts.lid.features.f: added") for x in got) and any(x.startswith("parts.post: added") for x in got) and len(got) == 4, got
    assert takeover.changes(d.data, old)[-1] == "parts.post: removed"
    assert takeover.names(old, d.data) == ["wall", "lid", "post"]
    assert takeover.changes(d.data, d.data) == []


def test_order_long_values_and_long_lists():
    a, b = {"id": "a", "v": 1}, {"id": "b", "v": 2}
    assert takeover.changes({"x": [a, b]}, {"x": [b, a]}) == ["x: now in the order b, a"]
    assert takeover.changes({"x": []}, {"x": [a]}) == ['x.a: added {"id": "a", "v": 1}'] and takeover.changes({"x": [a]}, {"x": []}) == ["x.a: removed"]
    assert takeover.changes({"x": None}, {}) == ["x: removed"] and len(takeover.changes({}, {"x": "y" * 9999})[0]) < 300
    words = takeover.told([f"p{i}: 1 → 2" for i in range(500)])
    assert words.count("\n- ") == takeover.MOST + 1 and "440 more" in words
    assert takeover.told([]) == ""
    assert "didn't change" in takeover.carry_on([]) and "asked for: a box" in takeover.carry_on(["x: 1 → 2"], "a box")


# ---- the assistant's side

def test_its_tools_do_nothing_while_it_is_paused():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    d = made()

    async def go():
        spec = providers.atlas_server(d.root)
        async with stdio_client(StdioServerParameters(command=spec["command"], args=spec["args"], env={**os.environ, **spec["env"]})) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            text = lambda got: got.content[0].text
            takeover.begin(d.root)
            for tool, given in (("atlas_apply", {"commands": [to(5)]}), ("atlas_undo", {}), ("atlas_get", {}), ("atlas_show", {"hide": ["lid"]})):
                got = await s.call_tool(tool, given)
                assert got.is_error and PAUSED in text(got), tool
            assert wall(d.root) == 2
            takeover.end(d.root)
            assert not (await s.call_tool("atlas_apply", {"commands": [to(5)]})).is_error
            assert wall(d.root) == 5
    asyncio.run(go())


def test_work_in_the_background_goes_on_through_a_pause():
    d = made()
    takeover.begin(d.root)
    was, jobs.SLOW = jobs.SLOW, (*jobs.SLOW, "atlas_apply")
    try:
        jobs.start(d.root, "atlas_apply", {"commands": [to(6)]}, then="look")
    finally:
        jobs.SLOW = was
    time.sleep(3)
    assert jobs.every(d.root)[-1]["state"] == "working" and wall(d.root) == 2, jobs.every(d.root)
    takeover.end(d.root)
    t = time.time()
    while jobs.every(d.root)[-1]["state"] == "working" and time.time() - t < 60:
        time.sleep(.2)
    assert jobs.every(d.root)[-1]["state"] == "done" and wall(d.root) == 6, jobs.every(d.root)


def test_other_programs_are_turned_down_too():
    d = made()
    codex, gemini = providers.Codex(d.root), providers.Antigravity(d.root)
    asked, steered = [], []

    async def ask(q):
        asked.append(q)
        return "accept"

    async def steer(*a):
        steered.append(a)

    async def go(p, *a):
        p.ask, p._steer = ask, steer
        got = await p._request(*a)
        await asyncio.sleep(0)
        return got
    command = "item/commandExecution/requestApproval", {"command": "dir"}
    allow = "session/request_permission", {"toolCall": {"title": "dir"}, "options": [{"optionId": "yes", "kind": "allow_once"}, {"optionId": "no", "kind": "reject_once"}]}
    takeover.begin(d.root)
    assert asyncio.run(go(codex, *command)) == {"decision": "decline"} and steered[0][1] == PAUSED
    assert asyncio.run(go(gemini, *allow))["outcome"]["optionId"] == "no" and not asked
    takeover.end(d.root)
    assert asyncio.run(go(codex, *command)) == {"decision": "accept"} and len(asked) == 1


# ---- the chat

class Quiet(types.ModuleType):
    """A part of Blender that isn't there: classes to build on, and functions that do nothing."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        made = type(name, (), {}) if name[0].isupper() else Quiet(name)
        setattr(self, name, made)
        return made

    def __call__(self, *_, **__):
        return self


def chat_module():
    if "atlas.ui.chat" not in sys.modules:
        for name in ("bpy", "bpy.props", "bpy.types", "blf", "gpu", "gpu_extras", "gpu_extras.batch", "mathutils"):
            sys.modules.setdefault(name, Quiet(name))
        ui = types.ModuleType("atlas.ui")
        ui.__path__ = [str(Path(atlas.__file__).parent / "ui")]
        sys.modules["atlas.ui"] = ui
        state = types.ModuleType("atlas.ui.state")
        state.S = types.SimpleNamespace(selected=[], version=0, screen=lambda: "They are on the Model tab.")
        state.redraw = state.remember = lambda *a, **k: None
        state.settings, state.view_of = dict, lambda c: "chat"
        sys.modules["atlas.ui.state"] = state
        sys.modules["atlas.ui.gpu2d"], sys.modules["atlas.ui.pad"] = Quiet("gpu2d"), Quiet("pad")
        sys.modules["atlas.ui.motion"] = motion = types.ModuleType("atlas.ui.motion")
        motion.film = dict
        sys.modules["atlas.ui.pad"].on_tab, sys.modules["atlas.ui.pad"].label = lambda: False, lambda t: ""
    return importlib.import_module("atlas.ui.chat")


class Worker(providers.Provider):
    """An assistant that does what the test tells it to, one step at a time, and stops when it is told to."""
    id = "claude"

    async def probe(self):
        return {"available": True, "models": []}

    async def run(self, prompt, opts, thread, emit, ask):
        self.prompts = [*getattr(self, "prompts", []), prompt]
        self.emit, self.over = emit, asyncio.get_running_loop().create_future()
        await emit({"type": "thread", "id": "t"})
        await emit({"type": "ready"})
        try:
            await self.over
        except asyncio.CancelledError:
            await emit({"type": "error", "message": "stopped: cancelled"})
        return "t"

    async def stop(self):
        self.stops = getattr(self, "stops", 0) + 1
        if not getattr(self, "deaf", False) and not self.over.done():
            self.over.cancel()


class Desk:
    def __init__(self, d=None):
        self.m = chat_module()
        self.d = d or made()
        S = self.m.S
        S.design = S.now = self.d
        S.data, S.opts = self.d.data, types.SimpleNamespace(provider="claude", model="default", effort="default", permit="ask")
        self.c = self.m.Chat()
        real, providers.PROVIDERS = providers.PROVIDERS, [Worker]
        try:
            self.c.attach()
        finally:
            providers.PROVIDERS = real
        self.until(lambda: self.c.status)

    @property
    def ai(self):
        return self.c.providers["claude"]

    def until(self, true, limit=8):
        t = time.time()
        while not true():
            assert time.time() - t < limit, (self.c.busy, self.c.paused, self.c.items)
            self.c.pump()
            time.sleep(.01)

    def say(self, **e):
        asyncio.run_coroutine_threadsafe(self.ai.emit(e), self.c.loop).result(5)
        self.c.pump()

    def step(self, id="1", name="mcp__atlas__atlas_motion"):
        self.say(type="tool", id=id, name=name, input="")

    def done(self, id="1", output="ok", ok=True):
        self.say(type="tool_done", id=id, name="", ok=ok, output=output)

    def begin(self, text="Make a box"):
        assert self.c.send(text)
        self.until(lambda: self.c.ready)

    def held(self):
        self.until(lambda: self.c.paused == "held" and not self.c.busy)

    def edit(self, v):
        self.d.apply(to(v))
        self.m.S.version += 1

    def finish(self):
        self.c.loop.call_soon_threadsafe(self.ai.over.set_result, None)
        self.until(lambda: not self.c.busy)

    @property
    def said(self):
        return [i["text"] for i in self.c.items if i["role"] == "event"]


def test_pause_change_carry_on():
    k = Desk()
    k.begin()
    k.c.pause()
    assert takeover.paused(k.d.root)
    k.held()
    k.edit(3)
    assert k.c.changed() == (["params.wall: 2 → 3"], ["wall"])
    assert k.c.carry_on() and not takeover.paused(k.d.root)
    k.until(lambda: len(k.ai.prompts) == 2 and k.c.ready)
    told = k.ai.prompts[1]
    assert "Carry on" in told and "params.wall: 2 → 3" in told and "Make a box" not in told and k.said == ["Carrying on. It knows that you changed wall."], told
    assert not [i for i in k.c.items if i["role"] == "error"], "being paused is no error"
    k.finish()
    assert not k.c.paused


def test_the_step_it_is_on_is_finished_first():
    k = Desk()
    k.begin()
    k.step()
    k.c.pause()
    for _ in range(5):
        k.c.pump()
    assert k.c.busy and k.c.paused == "ending" and not getattr(k.ai, "stops", 0), "a simulation isn't thrown away"
    k.step("2", "mcp__atlas__atlas_apply")
    k.edit(3)
    k.done("1")
    k.held()
    states = {i["id"]: i["state"] for i in k.c.items if i["role"] == "tool"}
    assert states == {"1": "done", "2": "stopped"} and k.ai.stops == 1


def test_carry_on_before_that_step_is_done():
    k = Desk()
    k.begin()
    k.step()
    k.c.pause()
    assert k.c.carry_on() and not k.c.paused and k.c.busy and not getattr(k.ai, "stops", 0), "nothing changed, so it just goes on"
    k.c.pause()
    k.edit(4)
    assert k.c.carry_on() and k.c.going and k.c.paused == "ending" and takeover.paused(k.d.root)
    k.done()
    k.until(lambda: len(k.ai.prompts) == 2 and k.c.ready)
    assert "2 → 4" in k.ai.prompts[1] and not k.c.paused and not k.c.going
    k.finish()


def test_a_refused_step_means_it_has_to_begin_again():
    k = Desk()
    k.begin()
    k.step("1")
    k.c.pause()
    k.step("2")
    k.done("2", PAUSED, False)
    assert k.c.items[-1]["state"] == "stopped"
    k.c.carry_on()
    assert k.c.going, "it was told to stop, so it can't just go on"
    k.done("1")
    k.until(lambda: len(k.ai.prompts) == 2 and k.c.ready)
    assert "didn't change" in k.ai.prompts[1]
    k.finish()


def test_what_you_type_goes_along():
    k = Desk()
    k.begin()
    k.c.pause()
    k.held()
    k.c.input = "But make it red"
    assert k.c.press_on() and k.c.input == ""
    k.until(lambda: len(k.ai.prompts) == 2 and k.c.ready)
    assert "But make it red" in k.ai.prompts[1] and "Carry on" in k.ai.prompts[1] and k.c.items[-1]["text"] == "But make it red" and "state" not in k.c.items[-1]
    k.c.send("And round")       # it waits its turn
    k.c.pause()
    k.held()
    assert len(k.c.waiting) == 1 and len(k.ai.prompts) == 2, "a queued message doesn't start it while it is paused"
    k.c.carry_on()
    k.until(lambda: len(k.ai.prompts) == 3 and k.c.ready)
    assert "And round" in k.ai.prompts[2] and not k.c.waiting
    k.finish()


def test_stopping_there():
    k = Desk()
    k.begin()
    k.c.send("And round")
    k.c.pause()
    k.held()
    k.edit(5)
    k.c.stop()
    assert not k.c.paused and not k.c.busy and not takeover.paused(k.d.root) and k.c.input == "And round" and len(k.ai.prompts) == 1
    k.c.input = ""
    k.begin("Now a lid")
    assert "2 → 5" in k.ai.prompts[1] and "Now a lid" in k.ai.prompts[1] and "Carry on" not in k.ai.prompts[1], "it is told with the next message"
    k.step()
    k.c.pause()
    k.c.end_pause()
    k.until(lambda: not k.c.busy)
    assert not k.c.paused and k.ai.stops == 2, "Stop here also cuts off the step it was on"


def test_one_that_had_just_finished():
    k = Desk()
    k.begin()
    k.step()
    k.c.pause()
    k.edit(6)
    k.finish()
    assert not k.c.paused and not takeover.paused(k.d.root) and "just finished" in k.said[-1]
    k.begin("More")
    assert "2 → 6" in k.ai.prompts[1]
    k.finish()


def test_one_that_does_not_listen_is_told_again():
    k = Desk()
    k.begin()
    k.ai.deaf = True
    k.c.pause()
    k.until(lambda: getattr(k.ai, "stops", 0) == 1)
    k.c.halted -= 5
    k.ai.deaf = False
    k.held()
    assert k.ai.stops == 2


def test_a_question_does_not_hold_it_up():
    k = Desk()
    k.begin()
    k.step("1", "Bash")
    k.say(type="ask", ask={"tool": "Bash", "input": "dir", "title": "Run", "options": []})
    k.c.pause()
    k.held()
    assert not k.c.asking


def test_a_pause_outlives_atlas():
    k = Desk()
    k.begin()
    k.c.pause()
    k.held()
    k.edit(7)
    k = Desk(k.d)
    assert k.c.paused == "held" and k.c.changed()[1] == ["wall"]
    k.m.S.opts.provider = "claude"
    k.c.threads.clear()         # another assistant, or one that has forgotten
    assert k.c.carry_on()
    k.until(lambda: k.c.ready)
    assert "2 → 7" in k.ai.prompts[0] and "asked for: Make a box" in k.ai.prompts[0]
    k.c.pause()
    k.held()
    k.c.switch()
    assert not k.c.paused and not takeover.paused(k.d.root), "another chat isn't paused"


def test_finished_background_work_does_not_wake_it():
    k = Desk()
    k.begin()
    k.c.pause()
    k.held()
    f = k.d.root / ".atlas" / "jobs" / "00001.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"id": 1, "tool": "atlas_stress", "args": {}, "then": "say it", "thread": "", "state": "done", "begun": time.time(), "ended": time.time() + 1, "said": "It holds 40 N.", "told": False}), encoding="utf-8")
    k.c.looked = 0
    k.c.pump()
    assert not k.c.busy and k.c.paused == "held" and k.c.answers
    k.c.carry_on()
    k.until(lambda: len(k.ai.prompts) == 2 and k.c.ready)
    assert "It holds 40 N." in k.ai.prompts[1]
    k.finish()


def test_claude_is_turned_down_before_every_step_of_its_own():
    d, seen = made(), {}
    claude = providers.Claude(d.root)

    def options(**kw):
        seen.update(kw)
        raise InterruptedError
    claude._options = options
    try:
        asyncio.run(claude.run("hello", {}, None, None, None))
    except InterruptedError:
        pass
    check = lambda tool, given: asyncio.run(seen["hooks"]["PreToolUse"][0].hooks[0]({"tool_name": tool, "tool_input": given}, None, None))
    assert check("Write", {"file_path": "a.txt"}) == {}
    takeover.begin(d.root)
    for tool in ("Write", "Bash", "Read"):
        got = check(tool, {})["hookSpecificOutput"]
        assert got["permissionDecision"] == "deny" and got["permissionDecisionReason"] == PAUSED
