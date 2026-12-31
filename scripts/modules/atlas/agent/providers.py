"""Signed-in agent CLIs (Claude Agent SDK, codex app-server, agy acp) with the Atlas MCP server attached.

Approval requests are never granted here: they go to the chat, except what guard.py turns down.
"""
from __future__ import annotations

import asyncio
import base64
import itertools
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Awaitable, Callable

from .. import takeover
from ..doc import PAUSED
from .guard import strays, wants_video

Emit = Callable[[dict], Awaitable[None]]
Ask = Callable[[dict], Awaitable[str]]

HOME = Path.home()
LOCAL = Path(os.environ.get("LOCALAPPDATA", HOME / "AppData" / "Local"))


def python_exe() -> str:
    """Inside Blender sys.executable is the app itself, so point at the Python it ships."""
    if Path(sys.executable).stem.lower().startswith("python"):
        return sys.executable
    return str(next(p for p in (Path(sys.prefix) / "bin" / "python.exe", Path(sys.prefix) / "bin" / "python3") if p.exists()))


def atlas_server(project_root: Path) -> dict:
    modules = Path(__file__).resolve().parents[2]
    return {"command": python_exe(), "args": ["-m", "atlas.agent.server"],
            "env": {"ATLAS_PROJECT": str(project_root), "PYTHONPATH": str(modules), "PYTHONIOENCODING": "utf-8", "ATLAS_AGENT": "assistant", "ATLAS_APP": str(os.getpid())}}


def _first(paths) -> str | None:
    for p in paths:
        if p and Path(p).is_file():
            return str(p)
    return None


def find_claude() -> str | None:
    hit = shutil.which("claude")
    if hit and Path(hit).suffix.lower() in ("", ".exe"):
        return hit
    winget = LOCAL / "Microsoft" / "WinGet" / "Packages"
    return _first([HOME / ".local" / "bin" / "claude.exe", *winget.glob("Anthropic.ClaudeCode_*/claude.exe"),
                   Path(os.environ.get("APPDATA", "")) / "npm" / "node_modules" / "@anthropic-ai" / "claude-code"
                   / "bin" / "claude.exe"])


def find_codex() -> str | None:
    desktop = sorted((LOCAL / "OpenAI" / "Codex" / "bin").glob("*/codex.exe"), key=lambda p: p.stat().st_mtime,
                     reverse=True)
    return _first([shutil.which("codex"), LOCAL / "Programs" / "OpenAI" / "Codex" / "bin" / "codex.exe", *desktop])


def find_agy() -> str | None:
    return _first([shutil.which("agy"), LOCAL / "agy" / "bin" / "agy.exe", HOME / ".local" / "bin" / "agy.exe",
                   HOME / ".local" / "bin" / "agy"])


def _short(v, n=1500) -> str:
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s if len(s) <= n else s[:n] + " …"


def _encoded(path: str) -> tuple[str, str]:
    return "image/png" if path.endswith(".png") else "image/jpeg", base64.b64encode(Path(path).read_bytes()).decode()


async def _with_pictures(prompt: str, paths: list[str], id: str):
    """One message for Claude with its pictures ahead of the words."""
    shots = [{"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}} for kind, data in map(_encoded, paths)]
    yield {"type": "user", "uuid": id, "message": {"role": "user", "content": [*shots, {"type": "text", "text": prompt}]}, "parent_tool_use_id": None}


def _tool_text(content) -> str:
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return content if isinstance(content, str) else ""


def allows(options: list[dict]) -> str | None:
    """The answer that lets it do this one thing."""
    return next((o["id"] for o in options if o.get("kind") == "allow_once" or o["id"] in ("allow", "accept")), None)


COMPACT = "/compact"      # sent on its own, this sums up the older messages
LONGEST = 5 * 3600        # seconds a tool may take: more than the 4 hours a simulation may


class Provider:
    id = ""
    name = ""
    vendor = ""

    def __init__(self, project_root: Path):
        self.root = project_root
        self.video = False      # whether the person asked for a video in this task
        self._status: dict | None = None

    async def status(self, refresh: bool = False) -> dict:
        if self._status is None or refresh:
            try:
                self._status = await self.probe()
            except Exception as e:
                self._status = {"available": False, "reason": f"{type(e).__name__}: {e}", "models": []}
            self._status.update({"id": self.id, "name": self.name, "vendor": self.vendor})
        return self._status

    async def probe(self) -> dict:
        raise NotImplementedError

    async def run(self, prompt: str, opts: dict, thread: str | None, emit: Emit, ask: Ask) -> str | None:
        """Emits "ready" once tell() can add to the task, and "heard" with a message's id when the assistant has read it.
        One that is never heard came too late, and is the caller's to send again."""
        raise NotImplementedError

    async def tell(self, id: str, prompt: str, pictures: list[str]):
        """Add a message to the task that is running."""

    async def stop(self):
        pass


class Claude(Provider):
    id, name, vendor = "claude", "Claude Code", "Anthropic"

    def __init__(self, root):
        super().__init__(root)
        self.client = None
        self.unheard: set[str] = set()
        self.stopped = False

    def _options(self, **kw):
        from claude_agent_sdk import ClaudeAgentOptions
        # One picture comes back twice in a message, and goes over the usual limit of 1 MB.
        return ClaudeAgentOptions(cli_path=find_claude(), cwd=str(self.root), max_buffer_size=64 * 1024 * 1024, **kw)

    async def probe(self) -> dict:
        from claude_agent_sdk import ClaudeSDKClient
        if not find_claude():
            return {"available": False, "reason": "Claude Code is not installed. Install it, then run claude and sign in.",
                    "install": "winget install Anthropic.ClaudeCode", "models": []}
        opts = self._options(mcp_servers={}, strict_mcp_config=True, allowed_tools=[], setting_sources=[])
        async with ClaudeSDKClient(opts) as c:
            info = await c.get_server_info()
        acct = info.get("account") or {}
        return {"available": True, "account": acct.get("subscriptionType") or acct.get("apiProvider"), "models": self._models(info),
                "modes": [{"id": "default", "name": "Ask before edits"}, {"id": "auto", "name": "Claude checks each step itself"}]}

    @staticmethod
    def _models(info: dict) -> list[dict]:
        out = []
        for m in info.get("models", []):
            name, desc, default = m.get("displayName", m["value"]), m.get("description", ""), m["value"] == "default"
            if default and " · " in desc:
                name = f"{desc.split(' · ')[0]} (default)"
            out.append({"id": m["value"], "name": name, "desc": desc, "efforts": m.get("supportedEffortLevels", []), "default": default})
        return out

    async def run(self, prompt, opts, thread, emit, ask):
        from claude_agent_sdk import (AssistantMessage, ClaudeSDKClient, HookMatcher, PermissionResultAllow, PermissionResultDeny,
                                      ResultMessage, StreamEvent, SystemMessage, ToolResultBlock, ToolUseBlock,
                                      UserMessage)

        async def can_use_tool(name, tool_input, ctx):
            answer = await ask({"tool": name, "input": tool_input, "title": getattr(ctx, "title", None) or name,
                                "options": [{"id": "allow", "name": "Allow"}, {"id": "deny", "name": "Deny"}]})
            if answer == "allow":
                return PermissionResultAllow(updated_input=tool_input)
            return PermissionResultDeny(message="The user declined this action in Colosseum.")

        async def stay(call, _id, _context):
            """Asked before every tool, also those that need no permission."""
            why = PAUSED if takeover.paused(self.root) else strays(call["tool_name"], call["tool_input"], self.video)
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": why}} if why else {}

        self.video = wants_video(prompt)
        # Without a timeout of its own (in ms), a tool that says nothing for 30 minutes is given up on.
        server = {"type": "stdio", **atlas_server(self.root), "timeout": LONGEST * 1000}
        kw = dict(hooks={"PreToolUse": [HookMatcher(hooks=[stay])]}, mcp_servers={"atlas": server}, strict_mcp_config=True,
                  allowed_tools=["mcp__atlas__*", "Read", "Glob", "Grep", "WebSearch"], include_partial_messages=True,
                  permission_mode=opts.get("mode") or "default", can_use_tool=can_use_tool,
                  setting_sources=["project"], resume=thread or None, extra_args={"replay-user-messages": None})
        if opts.get("model") and opts["model"] != "default":
            kw["model"] = opts["model"]
        if opts.get("effort"):
            kw["effort"] = opts["effort"]
        session = thread
        names: dict[str, str] = {}
        first, answered = str(uuid.uuid4()), False
        self.unheard, self.stopped = {first}, False
        shrinking = 0

        async def room():
            """Say how full the conversation is."""
            try:
                u = await asyncio.wait_for(client.get_context_usage(), 8)
                await emit({"type": "context", "used": u["totalTokens"], "most": None if prompt == COMPACT else u.get("autoCompactThreshold") or u["rawMaxTokens"]})     # compacting has a limit of its own
            except Exception:
                pass        # an older Claude Code can't say

        async with ClaudeSDKClient(self._options(**kw)) as client:
            await client.query(_with_pictures(prompt, opts.get("pictures", ()), first))
            self.client = client
            await emit({"type": "ready"})
            stream = client.receive_messages()
            while True:
                try:
                    # After an answer, what was added too late for it starts another by itself, and at once.
                    msg = await asyncio.wait_for(anext(stream), 10 if answered else None)
                except (StopAsyncIteration, asyncio.TimeoutError):
                    break
                answered = False
                if isinstance(msg, UserMessage) and msg.uuid in self.unheard:
                    self.unheard.discard(msg.uuid)
                    await emit({"type": "heard", "id": msg.uuid})
                elif isinstance(msg, SystemMessage) and msg.subtype == "init":
                    session = msg.data.get("session_id", session)
                    await emit({"type": "thread", "id": session})
                elif isinstance(msg, SystemMessage) and msg.subtype == "status" and msg.data.get("status") == "compacting":
                    shrinking += 1
                    await emit({"type": "tool", "id": f"{first}-{shrinking}", "name": "compact", "input": ""})
                elif isinstance(msg, SystemMessage) and msg.subtype == "compact_boundary":
                    await emit({"type": "tool_done", "id": f"{first}-{shrinking}", "name": "compact", "ok": True, "output": ""})
                    await room()
                elif isinstance(msg, StreamEvent) and msg.parent_tool_use_id is None:
                    ev = msg.event
                    if ev.get("type") == "content_block_delta":
                        d = ev.get("delta", {})
                        if d.get("type") == "text_delta":
                            await emit({"type": "text", "text": d.get("text", "")})
                        elif d.get("type") == "thinking_delta":
                            await emit({"type": "thinking", "text": d.get("thinking", "")})
                    elif ev.get("type") == "content_block_start":
                        block = ev.get("content_block", {})
                        if block.get("type") == "text":
                            await emit({"type": "text_break"})
                        elif block.get("type") == "tool_use":
                            names[block["id"]] = block.get("name", "")
                            await emit({"type": "tool", "id": block["id"], "name": block.get("name", ""), "input": ""})
                elif isinstance(msg, AssistantMessage) and msg.parent_tool_use_id is None:
                    for b in msg.content:
                        if isinstance(b, ToolUseBlock):
                            names[b.id] = b.name
                            await emit({"type": "tool", "id": b.id, "name": b.name, "input": _short(b.input, 600)})
                elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
                    for b in msg.content:
                        if isinstance(b, ToolResultBlock):
                            await emit({"type": "tool_done", "id": b.tool_use_id, "name": names.get(b.tool_use_id, ""),
                                        "ok": not b.is_error, "output": _short(_tool_text(b.content))})
                elif isinstance(msg, ResultMessage):
                    session = msg.session_id or session
                    await emit({"type": "usage", "cost_usd": msg.total_cost_usd, "turns": msg.num_turns,
                                "seconds": round((msg.duration_ms or 0) / 1000, 1)})
                    if msg.is_error:
                        await emit({"type": "error", "message": msg.result or msg.subtype})
                    await room()
                    if self.stopped or not self.unheard or first in self.unheard:
                        break
                    answered = True
            self.client = None
        return session

    async def tell(self, id, prompt, pictures):
        if self.client:
            self.video = self.video or wants_video(prompt)
            self.unheard.add(id)
            await self.client.query(_with_pictures(prompt, pictures, id))

    async def stop(self):
        if self.client:
            self.stopped = True
            await self.client.interrupt()


class JsonRpc:
    """Newline-delimited JSON-RPC over a child process's stdio."""

    def __init__(self, argv: list[str], jsonrpc: bool, on_notify, on_request, env=None):
        self.argv, self.jsonrpc, self.env = argv, jsonrpc, env
        self.on_notify, self.on_request = on_notify, on_request
        self.ids = itertools.count(1)
        self.pending: dict[int, asyncio.Future] = {}
        self.proc = None
        self.ended = False

    async def start(self, cwd: Path):
        self.proc = await asyncio.create_subprocess_exec(*self.argv, cwd=str(cwd), stdin=asyncio.subprocess.PIPE,
                                                         stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.DEVNULL, env=self.env,
                                                         limit=64 * 1024 * 1024)
        asyncio.create_task(self._read())

    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None and not self.ended

    async def _write(self, obj: dict):
        if self.jsonrpc:
            obj = {"jsonrpc": "2.0", **obj}
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        await self.proc.stdin.drain()

    async def call(self, method: str, params: dict | None = None, timeout: float | None = 120):
        i = next(self.ids)
        fut = asyncio.get_running_loop().create_future()
        self.pending[i] = fut
        await self._write({"id": i, "method": method, "params": params or {}})
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout)
        finally:
            self.pending.pop(i, None)

    async def notify(self, method: str, params: dict | None = None):
        await self._write({"method": method, "params": params or {}})

    async def _read(self):
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                break
            try:
                m = json.loads(line)
            except ValueError:
                continue
            try:
                if "method" in m and "id" in m:
                    asyncio.create_task(self._answer(m))
                elif "method" in m:
                    await self.on_notify(m["method"], m.get("params") or {})
                elif m.get("id") in self.pending:
                    fut = self.pending.pop(m["id"])
                    if fut.done():
                        continue
                    if "error" in m:
                        fut.set_exception(RuntimeError(m["error"].get("message", str(m["error"]))))
                    else:
                        fut.set_result(m.get("result"))
            except Exception:
                continue
        self.ended = True
        for fut in self.pending.values():
            if not fut.done():
                fut.set_exception(RuntimeError("agent process exited"))
        self.pending.clear()

    async def _answer(self, m: dict):
        try:
            result = await self.on_request(m["method"], m.get("params") or {})
            await self._write({"id": m["id"], "result": result})
        except Exception as e:
            await self._write({"id": m["id"], "error": {"code": -32000, "message": str(e)}})

    async def close(self):
        if self.alive():
            self.proc.kill()


class Codex(Provider):
    id, name, vendor = "codex", "Codex", "OpenAI"
    MODES = {"untrusted": ("untrusted", {"type": "readOnly"}), "auto": ("on-request", {"type": "workspaceWrite"})}

    def __init__(self, root):
        super().__init__(root)
        self.rpc: JsonRpc | None = None
        self.emit: Emit | None = None
        self.ask: Ask | None = None
        self.turn_done: asyncio.Future | None = None
        self.turn_id = self.thread_id = None
        self.items: dict[str, str] = {}

    async def _ensure(self):
        if self.rpc and self.rpc.alive():
            return
        exe = find_codex()
        if not exe:
            raise RuntimeError("Codex CLI not found")
        self.turn_id = self.thread_id = None
        env = {**os.environ, "CODEX_INTERNAL_ORIGINATOR_OVERRIDE": "atlas"}
        self.rpc = JsonRpc([exe, "app-server", "-c", "thread_unload_delay_secs=0"], False, self._notify, self._request, env)
        await self.rpc.start(self.root)
        await self.rpc.call("initialize", {"clientInfo": {"name": "atlas", "title": "Colosseum", "version": "0.1"},
                                           "capabilities": {"experimentalApi": True}})
        await self.rpc.notify("initialized")

    async def probe(self) -> dict:
        if not find_codex():
            return {"available": False, "reason": "Codex is not installed. Install the ChatGPT desktop app or the Codex CLI.",
                    "models": []}
        await self._ensure()
        models, cursor = [], None
        while True:
            r = await self.rpc.call("model/list", {"cursor": cursor} if cursor else {})
            for m in r.get("data", []):
                if m.get("hidden"):
                    continue
                models.append({"id": m["model"], "name": m.get("displayName", m["model"]), "desc": m.get("description", ""),
                               "efforts": [e.get("reasoningEffort") for e in m.get("supportedReasoningEfforts", [])],
                               "default": bool(m.get("isDefault"))})
            cursor = r.get("nextCursor")
            if not cursor:
                break
        return {"available": True, "account": "ChatGPT", "models": models,
                "modes": [{"id": "untrusted", "name": "Ask before edits"}, {"id": "auto", "name": "Works inside the design's folder"}]}

    async def _notify(self, method, p):
        if not self.emit:
            return
        item = p.get("item") or {}
        if item.get("type") == "contextCompaction":
            start = {"type": "tool", "id": item["id"], "name": "compact", "input": ""}
            await self.emit(start if method == "item/started" else {**start, "type": "tool_done", "ok": True, "output": ""})
        elif method == "thread/tokenUsage/updated":
            u = p["tokenUsage"]
            await self.emit({"type": "context", "used": u["last"]["totalTokens"], "most": u.get("modelContextWindow")})
        elif method == "item/agentMessage/delta":
            await self.emit({"type": "text", "text": p.get("delta", "")})
        elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
            await self.emit({"type": "thinking", "text": p.get("delta", "")})
        elif method == "item/started" and item.get("type") in ("mcpToolCall", "commandExecution", "fileChange", "webSearch"):
            name = (item.get("tool") if item["type"] == "mcpToolCall" else
                    {"commandExecution": "shell", "webSearch": "WebSearch"}.get(item["type"], "edit files"))
            self.items[item.get("id")] = name
            detail = item.get("arguments") or item.get("command") or item.get("changes") or item.get("query") or ""
            await self.emit({"type": "tool", "id": item.get("id"), "name": name, "input": _short(detail, 600)})
        elif method == "item/started" and item.get("type") == "userMessage" and item.get("clientId"):
            await self.emit({"type": "heard", "id": item["clientId"]})
        elif method == "item/completed" and item.get("id") in self.items:
            out = item.get("result") or item.get("aggregatedOutput") or item.get("error") or ""
            ok = not item.get("error") and item.get("status") not in ("failed", "declined")
            await self.emit({"type": "tool_done", "id": item["id"], "name": self.items.pop(item["id"]), "ok": ok,
                             "output": _short(_tool_text((out or {}).get("content")) if isinstance(out, dict) else out)})
        elif method == "item/completed" and item.get("type") == "agentMessage":
            await self.emit({"type": "text_break"})
        elif method == "turn/started":
            self.turn_id = (p.get("turn") or {}).get("id", self.turn_id)
        elif method == "turn/completed":
            turn = p.get("turn") or {}
            if turn.get("error"):
                await self.emit({"type": "error", "message": _short(turn["error"].get("message") or turn["error"], 400)})
            if self.turn_done and not self.turn_done.done():
                self.turn_done.set_result(True)
        elif method == "error":
            await self.emit({"type": "error", "message": _short((p.get("error") or {}).get("message") or p, 400)})

    async def _request(self, method, p):
        if method.endswith("requestApproval") and self.ask:
            what = p.get("command") or p.get("reason") or p.get("changes") or p
            if why := PAUSED if takeover.paused(self.root) else strays(method, [p.get("command"), p.get("changes")], self.video):
                asyncio.create_task(self._steer(str(uuid.uuid4()), why, []))      # a refusal can't carry its reason
                return {"decision": "denied" if method in ("execCommandApproval", "applyPatchApproval") else "decline"}
            answer = await self.ask({"tool": method.split("/")[1] if "/" in method else method, "input": what,
                                     "title": p.get("reason") or "Codex wants to run this",
                                     "options": [{"id": "accept", "name": "Allow"},
                                                 {"id": "acceptForSession", "name": "Allow for this chat"},
                                                 {"id": "decline", "name": "Deny"}]})
            if method in ("execCommandApproval", "applyPatchApproval"):
                return {"decision": {"accept": "approved", "acceptForSession": "approved_for_session"}.get(answer, "denied")}
            return {"decision": answer}
        raise RuntimeError(f"Colosseum does not handle {method}")

    async def run(self, prompt, opts, thread, emit, ask):
        await self._ensure()
        self.emit, self.ask, self.video = emit, ask, wants_video(prompt)
        model = opts.get("model") if opts.get("model") not in (None, "", "default") else None
        server = atlas_server(self.root)
        # Codex waits 1 s for a server that isn't required, and begins without the tools of one that takes longer, as ours does.
        cfg = {"mcp_servers.atlas": {**server, "default_tools_approval_mode": "approve", "tool_timeout_sec": LONGEST, "required": True}}
        if thread and thread != self.thread_id:
            r = await self.rpc.call("thread/resume", {"threadId": thread, "config": cfg})
            self.thread_id = r["thread"]["id"]
        elif not thread:
            r = await self.rpc.call("thread/start", {"cwd": str(self.root), "model": model, "config": cfg})
            self.thread_id = r["thread"]["id"]
        if prompt == COMPACT:
            self.turn_done = asyncio.get_running_loop().create_future()
            await self.rpc.call("thread/compact/start", {"threadId": self.thread_id})
            await self.turn_done
            self.emit = self.ask = None
            return self.thread_id
        policy, sandbox = self.MODES.get(opts.get("mode") or "untrusted", self.MODES["untrusted"])
        self.turn_done = asyncio.get_running_loop().create_future()
        params = {"threadId": self.thread_id, "input": self._input(prompt, opts.get("pictures", ())), "cwd": str(self.root),
                  "approvalPolicy": policy, "sandboxPolicy": sandbox}
        if model:
            params["model"] = model
        if opts.get("effort"):
            params["effort"] = opts["effort"]
        r = await self.rpc.call("turn/start", params)
        self.turn_id = (r.get("turn") or {}).get("id")
        await emit({"type": "ready"})
        await self.turn_done
        self.emit = self.ask = None
        return self.thread_id

    @staticmethod
    def _input(prompt, pictures) -> list[dict]:
        return [*({"type": "localImage", "path": f} for f in pictures), {"type": "text", "text": prompt}]

    async def tell(self, id, prompt, pictures):
        self.video = self.video or wants_video(prompt)
        await self._steer(id, prompt, pictures)

    async def _steer(self, id, prompt, pictures):
        try:
            await self.rpc.call("turn/steer", {"threadId": self.thread_id, "expectedTurnId": self.turn_id, "clientUserMessageId": id, "input": self._input(prompt, pictures)})
        except RuntimeError:
            pass        # it had just finished

    async def stop(self):
        if self.rpc and self.turn_id and self.thread_id:
            await self.rpc.call("turn/interrupt", {"threadId": self.thread_id, "turnId": self.turn_id})


class Antigravity(Provider):
    id, name, vendor = "antigravity", "Antigravity", "Google"

    def __init__(self, root):
        super().__init__(root)
        self.rpc: JsonRpc | None = None
        self.session = None
        self.can: dict = {}         # what this agy says it can do
        self.emit = self.ask = None
        self.tools: dict[str, str] = {}

    async def _ensure(self):
        if self.rpc and self.rpc.alive():
            return
        exe = find_agy()
        if not exe:
            raise RuntimeError("agy not found")
        self.rpc = JsonRpc([exe, "acp"], True, self._notify, self._request)
        await self.rpc.start(self.root)
        self.session = None
        r = await self.rpc.call("initialize", {"protocolVersion": 1,
                                               "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False},
                                                                      "terminal": False}})
        self.can = (r or {}).get("agentCapabilities") or {}

    async def _session(self, how: str, **which) -> dict:
        server = atlas_server(self.root)
        return await self.rpc.call(f"session/{how}", {**which, "cwd": str(self.root), "mcpServers": [
            {"name": "atlas", "command": server["command"], "args": server["args"],
             "env": [{"name": k, "value": v} for k, v in server["env"].items()]}]}) or {}

    async def _open(self, thread: str | None) -> bool:
        """Go on with this chat's session, or begin one. False when the chat has earlier messages that it won't remember."""
        if thread and thread == self.session:
            return True
        self.session = None
        ways = {"resume": (self.can.get("sessionCapabilities") or {}).get("resume") is not None, "load": self.can.get("loadSession")}
        for how in [h for h, can in ways.items() if can and thread]:
            try:
                await self._session(how, sessionId=thread)
                self.session = thread
                return True
            except (RuntimeError, TimeoutError):
                await self._ensure()        # it may have died of it
        self.session = (await self._session("new")).get("sessionId")
        return not thread

    @staticmethod
    def _models(r: dict) -> list[dict]:
        for opt in r.get("configOptions") or []:
            if opt.get("id") == "model" or opt.get("category") == "model":
                return [{"id": o.get("value"), "name": o.get("name", o.get("value")), "desc": o.get("description", ""),
                         "efforts": [], "default": o.get("value") == opt.get("currentValue")} for o in opt.get("options", [])]
        av = (r.get("models") or {})
        return [{"id": m.get("modelId"), "name": m.get("name", m.get("modelId")), "desc": m.get("description", ""),
                 "efforts": [], "default": m.get("modelId") == av.get("currentModelId")} for m in av.get("availableModels", [])]

    async def probe(self) -> dict:
        if not find_agy():
            return {"available": False, "models": [],
                    "reason": "The Antigravity app is installed, but driving it needs the Antigravity CLI (agy), "
                              "which T3 Code also uses. Install it, run agy once to sign in with Google, then refresh.",
                    "install": "irm https://antigravity.google/cli/install.ps1 | iex"}
        await self._ensure()
        r = await self._session("new")
        return {"available": True, "account": "Google", "models": self._models(r),
                "modes": [{"id": "default", "name": "Ask before edits"}]}

    async def _notify(self, method, p):
        if method != "session/update" or not self.emit or p.get("sessionId", self.session) != self.session:
            return
        u = p.get("update") or {}
        kind = u.get("sessionUpdate")
        content = u.get("content") or {}
        if kind == "agent_message_chunk":
            await self.emit({"type": "text", "text": content.get("text", "")})
        elif kind == "agent_thought_chunk":
            await self.emit({"type": "thinking", "text": content.get("text", "")})
        elif kind == "tool_call":
            self.tools[u.get("toolCallId")] = u.get("title", "tool")
            await self.emit({"type": "tool", "id": u.get("toolCallId"), "name": u.get("title", "tool"),
                             "input": _short(u.get("rawInput") or u.get("locations") or "", 600)})
        elif kind == "tool_call_update" and u.get("status") in ("completed", "failed"):
            await self.emit({"type": "tool_done", "id": u.get("toolCallId"), "name": self.tools.get(u.get("toolCallId"), ""),
                             "ok": u.get("status") == "completed", "output": _short(u.get("rawOutput") or "")})

    async def _request(self, method, p):
        if method == "session/request_permission" and self.ask:
            tc = p.get("toolCall") or {}
            opts = p.get("options") or []
            if takeover.paused(self.root) or strays(tc.get("title", "tool"), tc.get("rawInput") or tc, self.video):
                no = next((o["optionId"] for o in opts if o.get("kind") == "reject_once"), None)
                return {"outcome": {"outcome": "selected", "optionId": no} if no else {"outcome": "cancelled"}}
            answer = await self.ask({"tool": tc.get("title", "tool"), "input": tc.get("rawInput") or tc,
                                     "title": tc.get("title", "Antigravity wants to do this"),
                                     "options": [{"id": o["optionId"], "name": o.get("name", o["optionId"]), "kind": o.get("kind")} for o in opts]})
            if answer in {o["optionId"] for o in opts}:
                return {"outcome": {"outcome": "selected", "optionId": answer}}
            return {"outcome": {"outcome": "cancelled"}}
        raise RuntimeError(f"Colosseum does not handle {method}")

    async def run(self, prompt, opts, thread, emit, ask):
        await self._ensure()
        remembers = await self._open(thread)
        await emit({"type": "thread", "id": self.session})
        if not remembers:
            await emit({"type": "error", "message": "Gemini doesn't remember the earlier messages in this chat, so tell it again what matters."})
        # Only now, because loading a session plays back all of it, and the chat already shows that.
        self.emit, self.ask, self.video = emit, ask, wants_video(prompt)
        try:
            if opts.get("model") and opts["model"] != "default":
                try:
                    await self.rpc.call("session/set_model", {"sessionId": self.session, "modelId": opts["model"]})
                except RuntimeError:
                    await self.rpc.call("session/set_config_option",
                                        {"sessionId": self.session, "configId": "model", "value": opts["model"]})
            r = await self.rpc.call("session/prompt", {"sessionId": self.session, "prompt": [
                *({"type": "image", "mimeType": kind, "data": data} for kind, data in map(_encoded, opts.get("pictures", ()))), {"type": "text", "text": prompt}]},
                                    timeout=None)
            if r and r.get("stopReason") not in (None, "end_turn"):
                await emit({"type": "error", "message": f"stopped: {r.get('stopReason')}"})
        finally:
            self.emit = self.ask = None
        return self.session

    async def stop(self):
        if self.rpc and self.session:
            await self.rpc.notify("session/cancel", {"sessionId": self.session})


PROVIDERS = [Claude, Codex, Antigravity]
