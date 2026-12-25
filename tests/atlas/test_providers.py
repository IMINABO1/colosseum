"""What the assistant panel says about the AI apps it drives."""
import asyncio
import sys
from pathlib import Path

import atlas  # noqa: F401
from atlas.agent.providers import Claude, Codex, allows


def test_the_default_model_is_named():
    got = Claude._models({"models": [
        {"value": "default", "displayName": "Default (recommended)", "description": "Opus 5.5 · Best for everyday, complex tasks", "supportedEffortLevels": ["low"]},
        {"value": "sonnet", "displayName": "Sonnet 5.5", "description": "Most efficient for simpler tasks"}]})
    assert [(m["id"], m["name"], m["default"]) for m in got] == [("default", "Opus 5.5 (default)", True), ("sonnet", "Sonnet 5.5", False)], got


def test_a_default_that_names_no_model_stays_default():
    assert Claude._models({"models": [{"value": "default", "displayName": "Default", "description": "Use the default model"}]})[0]["name"] == "Default"


def claude_run(script):
    """Run Claude against a stand-in whose side script() plays. Returns what the chat was told."""
    import claude_agent_sdk as sdk
    told = []

    class Client:
        def __init__(self, options):
            self.sent, self.out = [], asyncio.Queue()

        async def __aenter__(self):
            self.play = asyncio.create_task(script(self, provider))
            return self

        async def __aexit__(self, *_):
            self.play.cancel()

        async def query(self, prompt):
            self.sent += [m async for m in prompt]

        async def interrupt(self):
            self.answer()

        async def receive_messages(self):
            while True:
                yield await self.out.get()

        def read(self, i):
            self.out.put_nowait(sdk.UserMessage(content="", uuid=self.sent[i]["uuid"]))

        def answer(self):
            self.out.put_nowait(sdk.ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=1, session_id="s"))

    async def emit(e):
        told.append((e["type"], e["id"]) if e["type"] == "heard" else e["type"])

    provider, real = Claude(Path(".")), sdk.ClaudeSDKClient
    provider._options = lambda **kw: None
    sdk.ClaudeSDKClient = Client
    try:
        assert asyncio.run(asyncio.wait_for(provider.run("go", {}, None, emit, None), 5)) == "s"
    finally:
        sdk.ClaudeSDKClient = real
    return told


async def until(ready):
    while not ready():
        await asyncio.sleep(.01)


def test_claude_reads_a_message_in_the_middle_of_a_task():
    async def script(client, provider):
        await until(lambda: provider.client)
        client.read(0)
        await provider.tell("m1", "and a battery", [])
        client.read(1)
        client.answer()
    told = claude_run(script)
    assert ("heard", "m1") in told and told.count("usage") == 1, told


def test_claude_answers_a_message_that_came_as_it_finished():
    async def script(client, provider):
        await until(lambda: provider.client)
        client.read(0)
        await provider.tell("m1", "and a battery", [])
        client.answer()
        await asyncio.sleep(.1)
        client.read(1)
        client.answer()
    told = claude_run(script)
    assert told[-2:] == [("heard", "m1"), "usage"] and told.count("usage") == 2, told


def test_stop_does_not_go_on_to_a_message_claude_has_not_read():
    async def script(client, provider):
        await until(lambda: provider.client)
        client.read(0)
        await provider.tell("m1", "and a battery", [])
        await provider.stop()
    told = claude_run(script)
    assert ("heard", "m1") not in told and told[-1] == "usage", told


def test_codex_is_told_in_the_turn_that_is_running():
    codex, calls, told = Codex(Path(".")), [], []

    class Rpc:
        async def call(self, method, params):
            calls.append((method, params))
            if codex.turn_id == "over":
                raise RuntimeError("no active turn to steer")

    async def emit(e):
        told.append(e)

    async def go():
        codex.rpc, codex.emit, codex.thread_id, codex.turn_id = Rpc(), emit, "t", "u"
        await codex.tell("m1", "and a battery", ["a.png"])
        await codex._notify("item/started", {"item": {"type": "userMessage", "id": "x", "clientId": "m1"}})
        await codex._notify("item/started", {"item": {"type": "userMessage", "id": "y", "clientId": None}})
        codex.turn_id = "over"
        await codex.tell("m2", "too late", [])
    asyncio.run(go())
    method, p = calls[0]
    assert method == "turn/steer" and (p["threadId"], p["expectedTurnId"], p["clientUserMessageId"]) == ("t", "u", "m1"), calls
    assert [i["type"] for i in p["input"]] == ["localImage", "text"] and told == [{"type": "heard", "id": "m1"}], told


def test_codex_says_how_full_the_chat_is_and_when_it_compacts():
    codex, told = Codex(Path(".")), []

    async def go():
        async def emit(e):
            told.append(e)
        codex.emit = emit
        await codex._notify("thread/tokenUsage/updated", {"tokenUsage": {"last": {"totalTokens": 900}, "total": {"totalTokens": 5000}, "modelContextWindow": 1000}})
        await codex._notify("item/started", {"item": {"type": "contextCompaction", "id": "c1"}})
        await codex._notify("item/completed", {"item": {"type": "contextCompaction", "id": "c1"}})
    asyncio.run(go())
    assert told[0] == {"type": "context", "used": 900, "most": 1000}, told
    assert [(e["type"], e["id"], e["name"]) for e in told[1:]] == [("tool", "c1", "compact"), ("tool_done", "c1", "compact")], told


def test_letting_it_through_allows_one_thing_at_a_time():
    assert allows([{"id": "allow"}, {"id": "deny"}]) == "allow"
    assert allows([{"id": "acceptForSession"}, {"id": "accept"}, {"id": "decline"}]) == "accept"
    assert allows([{"id": "x1", "kind": "allow_always"}, {"id": "x2", "kind": "allow_once"}, {"id": "x3", "kind": "reject_once"}]) == "x2"
    assert allows([{"id": "deny"}]) is None


def test_claude_can_send_a_big_picture():
    assert Claude(Path("."))._options().max_buffer_size >= 32 * 1024 * 1024


def test_codex_searching_the_web_shows_in_the_chat():
    codex, told = Codex(Path(".")), []

    async def emit(e):
        told.append((e["type"], e["name"], e.get("ok")))

    async def go():
        codex.emit = emit
        await codex._notify("item/started", {"item": {"type": "webSearch", "id": "w", "query": ""}})
        await codex._notify("item/completed", {"item": {"type": "webSearch", "id": "w", "query": "SG90 size"}})
    asyncio.run(go())
    assert told == [("tool", "WebSearch", None), ("tool_done", "WebSearch", True)], told


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
