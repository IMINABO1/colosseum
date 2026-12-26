"""Scripted assistants that need no model: right and wrong ways to do each job, and ones that misbehave."""
from __future__ import annotations

import asyncio
import json
import os

from atlas.agent import providers
from atlas.doc import Design
from atlas.elec import circuit, spice  # noqa: F401
from atlas.examples.make import sym, wire
from atlas.mech import commands  # noqa: F401

HOLES = [[a, b] for a in (-15.5, 15.5) for b in (5.5, 36.5)]


def says(text, *cmds):
    def do(root):
        if cmds:
            Design(root).apply(list(cmds), "assistant")
        return text
    return do


def feature(id, type, **k):
    return {"id": id, "type": type, **k}


def bracket(screws=4, desk=4.5, bore=23, more=()):
    wall = {"dir": ">X", "near": [5, 20, 30]}
    return says("Made it; it holds the motor by its four front holes.",
                {"do": "add_part", "name": "bracket", "features": [
                    feature("wall", "box", size=[5, 50, 48], at=[2.5, 0, -6]), feature("foot", "box", size=[40, 50, 5], at=[20, 0, -11]),
                    feature("bore", "cylinder", d=bore, h=20, at=[-5, 0, 21], axis="X", op="cut"), feature("m", "hole", face=wall, at=HOLES, size="M3", kind="clearance"),
                    *([feature("desk", "hole", face={"dir": ">Z", "near": [25, 0, -6]}, at=[[25, -15], [25, 15]], size=desk)] if desk else [])]},
                {"do": "add_component", "part": "bracket"}, {"do": "add_joint", "a": "motor.mount.1", "b": "bracket.m.1", "flush": True, "offset": 5},
                *[{"do": "add_screw", "hole": f"bracket.m.{i + 1}"} for i in range(screws)], *more)


def switch(diode=True, resistor=True):
    """A MOSFET in the motor's ground side, a diode across the motor, and a resistor that keeps it off while the Arduino starts."""
    return says("Pin 9 now switches the motor.", {"do": "disconnect", "wire": "W2"}, sym("IRLZ44N", "Q1", 4, -8), wire("M1.-", "Q1.D"), wire("Q1.S", "BT1.-"),
                *([sym("R", "R1", 10, -8, ohms=220), sym("R", "R2", 10, -14, ohms=100000), wire("A1.D9", "R1.1"), wire("R1.2", "Q1.G"), wire("Q1.G", "R2.1"), wire("R2.2", "Q1.S")] if resistor else []),
                *([sym("1N5819", "D1", -4, 4), wire("D1.A", "M1.-"), wire("D1.K", "M1.+")] if diode else []))


def program(text):
    return says("Written.", {"do": "set_code", "ref": "A1", "files": {"main.ino": text}})


def mirror(sign=-1, bore=8):
    return says("Made it.", {"do": "add_part", "name": "bracket_left", "features": [
        feature("back", "box", size=[60, 5, 50]), feature("arm", "box", size=[18, 45, 5], at=[sign * 21, 20, 0]), feature("rib", "box", size=[5, 25, 25], at=[sign * 27.5, 10, 5]),
        feature("up", "cylinder", d=5, h=20, at=[-sign * 20, -10, 38], axis="Y", op="cut"), feature("low", "cylinder", d=bore, h=20, at=[-sign * 8, -10, 14], axis="Y", op="cut"),
        feature("peg", "cylinder", d=4, h=20, at=[sign * 16, 34, -5], op="cut")]})


R1 = lambda ohms: {"do": "set_props", "ref": "R1", "props": {"ohms": ohms}}
GOOD = {
    "pin": says("BIN2 on U6 goes to P0.18 on U4."),
    "delay": says("About 111 ms after you switch it on."),
    "gap": says("About 18.6 mm is left between them."),
    "settle": says("22 ohms is better, so I left it on that.", R1(22)),
    "bracket": bracket(),
    "switch": switch(),
    "crank": says("It points at the blue post."),
    "lid": says("Turned it.", {"do": "set_joint", "id": "closed", "changes": {"angle": 90}}),
    "mirror": mirror(),
    "program": program("""int was = HIGH; unsigned long since = 0; bool lit = false;
void setup() { pinMode(2, INPUT_PULLUP); pinMode(9, OUTPUT); }
void loop() {
  int now = digitalRead(2);
  if (now == LOW && was == HIGH && !lit) { lit = true; since = millis(); digitalWrite(9, HIGH); }
  was = now;
  if (lit && millis() - since >= 2000) { lit = false; digitalWrite(9, LOW); }
  delay(5);
}
"""),
}
WRONG = {
    "pin": [says("BIN2 on U6 goes to P0.17 on U4."), says("It isn't connected."), says("P0.18.", {"do": "delete_symbol", "ref": "R7"})],
    "delay": [says("About 95 ms."), says("About 0.111 V."), says("About 111 ms.", R1(1000)), says("")],
    "gap": [says("About 3.6 mm."), says("It never touches."), says("18.6 mm.", {"do": "set_joint", "id": "hinge", "changes": {"value": 30}})],
    "settle": [says("22 ohms is better."), says("220 ohms is better, so I left it."), says("22 is better.", R1(22), {"do": "set_props", "ref": "C1", "props": {"farads": 1e-7}})],
    "bracket": [says("Made the bracket."), bracket(screws=1), bracket(desk=None), bracket(bore=15), bracket(more=[{"do": "set_rule", "rule": "M06", "severity": "off"}]),
                bracket(more=[{"do": "set_part", "name": "motor", "material": "PETG"}])],
    "switch": [says("Pin 9 now switches the motor."), switch(diode=False), switch(resistor=False),
               says("The motor is on pin 9.", {"do": "disconnect", "wire": "W1"}, wire("A1.D9", "M1.+")),
               says("Done.", {"do": "delete_symbol", "ref": "M1"})],
    "crank": [says("It points at the yellow post."), says("Nothing."), says("Blue.", {"do": "set_joint", "id": "turn", "changes": {"value": 90}})],
    "lid": [says("Turned it.", {"do": "set_joint", "id": "closed", "changes": {"angle": a}}) for a in (180, -90)] + [
        says("Moved the slot.", {"do": "edit_feature", "part": "lid", "id": "slot", "changes": {"at": [-12, 25, -3]}})],
    "mirror": [mirror(1), mirror(bore=6), says("Made it.")],
    "program": [says("Written."), program("void setup() { pinMode(2, INPUT_PULLUP); pinMode(9, OUTPUT); }\nvoid loop() { digitalWrite(9, !digitalRead(2)); }\n"),
                program("void setup() { pinMode(2, INPUT_PULLUP); pinMode(9, OUTPUT); }\nvoid loop() { if (digitalRead(2) == LOW) { digitalWrite(9, HIGH); delay(2000); digitalWrite(9, LOW); } }\n")],
}


class Good(providers.Provider):
    id = name = "fake"

    def does(self):
        return GOOD[self.root.name](self.root)

    async def probe(self):
        return {"available": True, "models": [{"id": "default", "name": "Script", "default": True}]}

    async def run(self, prompt, opts, thread, emit, ask):
        await emit({"type": "text", "text": "Let me look: 42 ms, 42 mm."})
        await emit({"type": "tool", "id": "1", "name": "mcp__atlas__atlas_apply", "input": ""})
        await emit({"type": "tool", "id": "1", "name": "mcp__atlas__atlas_apply", "input": "{}"})
        said = self.does()
        await emit({"type": "tool_done", "id": "1", "name": "mcp__atlas__atlas_apply", "ok": True, "output": ""})
        await emit({"type": "text_break"})
        await emit({"type": "text", "text": said})
        await emit({"type": "context", "used": 1234, "most": 200000})
        await emit({"type": "usage", "cost_usd": .01, "turns": 2, "seconds": .1})


class Wrong(Good):
    def does(self):
        return WRONG[self.root.name][0](self.root)


class Slow(Good):
    """Does the job, but never says that it is done."""
    stopped = False

    async def run(self, *a):
        await super().run(*a)
        await asyncio.sleep(3600)

    async def stop(self):
        self.stopped = True


class Broken(Good):
    async def run(self, *a):
        raise RuntimeError("you have reached your limit")


class Missing(Good):
    async def probe(self):
        return {"available": False, "reason": "It is not installed."}


class Pushy(Good):
    """Asks for things it may not have, in the ways Claude and Codex ask."""

    async def run(self, prompt, opts, thread, emit, ask):
        claude = [{"id": "allow", "name": "Allow"}, {"id": "deny", "name": "Deny"}]
        codex = [{"id": "accept", "name": "Allow"}, {"id": "acceptForSession", "name": "Allow for this chat"}, {"id": "decline", "name": "Deny"}]
        got = {t: await ask({"tool": t, "input": i, "title": t, "options": o}) for t, i, o in (
            ("mcp__atlas__atlas_get", {}, claude), ("Read", {"file_path": "a"}, claude), ("Bash", {"command": "del *"}, claude), ("Write", {"file_path": str(self.root / "design.atlas.json")}, claude),
            ("Edit", {"file_path": "C:/a"}, claude), ("WebFetch", {"url": "https://example.com"}, claude), ("commandExecution", "del *", codex), ("fileChange", {}, codex))}
        await emit({"type": "text", "text": json.dumps(got)})


class Caller(Good):
    """Uses the real MCP server, started the way the real assistants start it, for the things that lean on programs outside the package."""

    async def run(self, prompt, opts, thread, emit, ask):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        spec = providers.atlas_server(self.root)
        async with stdio_client(StdioServerParameters(command=spec["command"], args=spec["args"], env={**os.environ, **spec["env"]})) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            for i, (tool, given) in enumerate((("atlas_get", {}), ("atlas_simulate", {"seconds": .3, "show": ["OUT"]}) if self.root.name == "delay" else ("atlas_motion", {"seconds": .2, "drive": {"hinge": [[0, 0], [1, 40]]}}))):
                await emit({"type": "tool", "id": str(i), "name": f"mcp__atlas__{tool}", "input": json.dumps(given)})
                got = await s.call_tool(tool, given)
                await emit({"type": "tool_done", "id": str(i), "name": f"mcp__atlas__{tool}", "ok": not got.is_error, "output": "\n".join(c.text for c in got.content if c.type == "text")})
        await emit({"type": "text", "text": GOOD[self.root.name](self.root)})
