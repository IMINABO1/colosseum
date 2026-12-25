"""MCP server for one design. Agents change it with the same commands the editors use, and see the same drawings."""
from __future__ import annotations

import functools
import io
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import atlas  # noqa: F401
from atlas import browse, goals, importers, pad, runs
from atlas import view as screen
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from atlas.doc import CommandError, Design, describe_commands
from atlas.elec import analyses, arrange, board, boards, circuit, spice  # noqa: F401
from atlas.elec.library import DEVICES, device, props_of
from atlas.mech import commands  # noqa: F401
from atlas.rules import RULES, Context, check

ROOT = Path(os.environ.get("ATLAS_PROJECT", "."))
AUTHOR = os.environ.get("ATLAS_AGENT", "agent")
WORKING: dict[str, float] = {}      # the simulations being worked out, and since when

GUIDE = """Atlas holds one hardware design: parts, assembly, circuit, wiring picture and board. The person edits it live in the app while you work.

Work from the ground up, like an engineer:
1. Read the design (atlas_get) and the commands you need (atlas_commands).
2. Circuit first: real devices, real values. Add decoupling, series resistors, flyback diodes and a common ground. Find parts with atlas_library, by kind or name; it holds Atlas's own and KiCad's. Take one of KiCad's with atlas_import, or define_device from a datasheet, and give it its limits with set_behaviour. A whole KiCad project comes in with atlas_import_design. The arrange command tidies the drawing, all of it or some parts; use it if they ask or your additions look messy.
3. Board: set_board, place_part, autoroute. Keep parts that belong together close. If they'll etch it at home, set_board made="home" before routing; exporting writes board-etch.pdf to print.
4. Parts: name the main dimensions with set_param and use them as "=wall*2" so everything follows. Build the first feature, then faces, holes, posts.
5. Assembly: ground one component, then add_joint between connectors. Never place parts by eye. Put screws in with add_screw; it finds the threaded hole behind and picks the length. When there are several copies of a thing, or many components, put each thing's components in a named group (group, arrange_groups), as the person sees them in the Assembly list. Do that too when they ask you to group, sort or tidy the parts.
6. Where timing matters (capacitors, coils, motors, PWM, filters, op-amps), run atlas_simulate or atlas_frequency; atlas_check only knows the steady state. atlas_analyse sweeps values, tries tolerances, and finds distortion, noise, stability and truth tables. If you have the maker's SPICE model, set_spice_model uses it.
   For how the assembly moves, falls, slides, balances or floats, and whether it survives being dropped, run atlas_motion. When a movement is what the design is for, give it a name and controls, so they can run and adjust it themselves. A simulation is always atlas_motion or atlas_simulate, because the Simulation tab is where the person watches it: never a script, an engine of your own or a video. When it can't show something, say what is missing. Never say a movement works if they can't play it there. It is an ordinary room on Earth unless set_surroundings says otherwise. Its broken pieces have names such as base_frag_1, which the person can select and rename: atlas_fragments lists and renames them, and atlas_look goes to one. When they ask to see a simulation, play it for them: atlas_look with view "simulation" opens the tab and plays a movement by its name. The note under their message says which are saved, and that is newer than anything said before about what the tab can play.
   Every simulation is kept, yours and theirs. Never read a value off a picture or guess it from the summary: atlas_read gives any number from any kept run, such as the gap between two parts at 3 s, zooms into part of a graph, and compares runs, so you can say what a change did. atlas_runs lists them. When something didn't work, read the run that shows it before you change anything.
   Turn what they asked for into goals (add_goal), such as "end('gap(a, b)') < 0.5" or "highest('V(OUT)') < 5.25", and don't call it done until atlas_goals says they are met by a run of the design as it is now. Simulations may take minutes or hours; that is normal, so never simplify one to save time. If the answer to one is cut off because you stopped waiting, it is still being worked out and will be kept: don't run it again, call atlas_runs with wait until it is there, then atlas_read.
   If they want a digital chip of their own, or logic too big for a few gates, write it in Verilog and test it with atlas_chip.
7. atlas_check after every step, and fix what it finds before going on. Then atlas_render and look at the result, close up (names) wherever details matter.

Sketching comes before all of that. On the Sketch tab you and the person draw rough ideas together with atlas_sketch, a page for each option, for the whole thing or one part, mechanical or electronic, and the design can't change until they press Build this. When they are there, or ask you to sketch, brainstorm or compare, draw instead of describing: a few simple shapes with short words, block diagrams for electronics, one page for each idea so they can compare. Don't read the design unless the idea depends on it. Add to what they drew, and change it only when they ask. A drawing can look right and still not work, so think about whether it would really move, fold, fit or hold, and say so in the page's note when it wouldn't. When an idea moves, folds or depends on a size, give the page one or two sliders so they can try it, set them where the idea shows best, and look at both ends of each in the picture yourself. Mark a page checked only after you worked it out or simulated it, and say how.
When they send Build this, read the chosen page with atlas_sketch and make that: keep its parts and how they are arranged, its sizes if it has a scale, and what its sliders are set to. Ask only about what you can't work out.

Talk little. However much you did, answer in one or two short, plain sentences, 30 words at most in all: the result, then the one thing they have to know or decide. Leave out parts, sizes, checks that passed, assumptions and small print; they can see the design and will ask. No headings, lists, bold text, background or offers. Go over 30 words only if they ask for more, or something would hurt them or break the build. Don't announce what you're about to do or retell your steps: they see each step.

Models of things from films, games and shows are fine: people build them for fun, practice and learning. When someone asks for one, model it as they describe it or show it in pictures. Don't refuse, lecture them about copying, or swap in a design of your own.

What the person sees: each message ends with the tab they're on, what they've selected and what's hidden. "This", "it" and "those" mean the selection, so act on it and name what you acted on. If it says nothing is selected and you can't tell what they mean, ask. atlas_screen reads it again. When they want parts out of the way, use atlas_show, and when they ask to see, find or zoom to something, use atlas_look: it takes them there, down to one resistor on the board, so never describe where to look or tell them to open a tab. atlas_show changes what they see and nothing in the design. They bring parts back with the Show hidden button or Alt H. Speak of what they can click, never of your tools or their arguments. Every picture you render appears in their chat, so don't link to it.

Rules you can't talk your way round: no two solids share space, every part is held, screws match their threads, holes line up, supplies are inside each device's limits, nothing is shorted.
Only waive a finding if the person says so. Say plainly what you changed and what is still wrong."""

mcp = MCPServer("atlas", instructions=GUIDE)


def tool(fn):
    """A tool whose refusals reach the agent in words; the library hides the text of ordinary exceptions."""
    @functools.wraps(fn)
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except (ValueError, KeyError, CommandError) as e:
            raise ToolError(str(e)) from e
    return mcp.tool(structured_output=False)(run)


class Held(Design):
    """The design while the person is sketching: to read, not to change."""

    def _refuse(self, *_, **__):
        raise CommandError("They are still sketching, so the design can't change. Draw it with atlas_sketch. When they want it made, they press Build this on the Sketch tab, or ask you from another tab.")

    apply = undo = restore = _refuse


def design() -> Design:
    return Held(ROOT) if screen.held(ROOT) else Design(ROOT)


def _j(v) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str)


@tool
def atlas_guide(topic: str = "start") -> str:
    """How to work here. topic: start, or features (every CAD feature type and its fields), sketch, asserts."""
    if topic == "features":
        from atlas.mech.part import FEATURES
        return "\n".join(f"{k}: {v}" for k, v in FEATURES.items()) + \
            '\n\nFaces: ">Z" is the outermost flat face looking up; {"dir": ">Z", "near": [x,y,z]} the closest one looking up; {"near": [x,y,z]} any. ' \
            'Edges: "all", "|Z" parallel to Z, ">Z" round that face, {"near": [[x,y,z],...]}.\n[u,v] on a face are measured from the part origin projected on it.'
    if topic == "sketch":
        from atlas.mech.sketch import CONSTRAINTS
        return "\n".join(f"{k}: {v}" for k, v in CONSTRAINTS.items())
    if topic == "asserts":
        return "add_assert takes an expression of V('U1.VCC'), V('a','b'), I('W3' or 'R1'), P('R1'), mass('*'), gap('lid','uno'), size('x') and your named dimensions. These are about the design standing still. For what a simulation has to show, use add_goal."
    return GUIDE


def _undrawn(data: dict) -> dict:
    """The design without the lines that draw imported symbols and footprints and without the gates of its chips, which would only fill the page."""
    c = data["circuit"]
    bare = lambda table: {k: {a: [["LOGIC", "made from its Verilog"] if m[0] == "LOGIC" and "\n" in m[-1] else m for m in b] if a == "model" else b for a, b in v.items() if a != "drawn"} for k, v in table.items()}
    pcb = {k: list(v) if k == "footprints" else v for k, v in data["pcb"].items()}
    return {**data, "pcb": pcb, "circuit": {**c, "symbols": bare(c["symbols"]), "devices": bare(c["devices"])}}


@tool
def atlas_get(section: str = "summary", name: str = "") -> str:
    """Read the design. section: summary, params, parts, assembly, surroundings, circuit, wiring, pcb, rules or all. name: one part, component, group or symbol."""
    d = _undrawn(design().data)
    if section == "summary":
        c = d["circuit"]
        return _j({"name": d["name"], "rev": d["rev"], "params": d["params"], "parts": {k: p.get("library") or [f["type"] for f in p["features"]] for k, p in d["parts"].items()},
                   "components": {k: v["part"] for k, v in d["assembly"]["components"].items()}, "joints": list(d["assembly"]["joints"]), **({"groups": screen.groups(d)} if screen.groups(d) else {}),
                   "symbols": {k: s["type"] for k, s in c["symbols"].items()}, "wires": len(c["wires"]), "board": bool(d["pcb"].get("outline")), "placed": list(d["pcb"].get("placement", {}))})
    if name:
        for t in (d["parts"], d["assembly"]["components"], d["assembly"]["joints"], d["circuit"]["symbols"], d["circuit"]["wires"], screen.groups(d)):
            if name in t:
                return _j(t[name])
        return f"there is nothing called {name!r}"
    return _j(d if section == "all" else d.get(section, f"no section {section!r}"))


@tool
def atlas_commands(domain: str = "") -> str:
    """The commands atlas_apply takes, with arguments. domain: elec, mech, doc (names, dimensions, rules) or goals (what a simulation has to show)."""
    return "\n\n".join(f"{c['do']}({', '.join(c['args'])})\n  {c['help']}" for c in describe_commands() if domain in ("", c["domain"]))


@tool
def atlas_apply(commands: list[dict], note: str = "") -> str:
    """Change the design. Each command is {"do": name, ...arguments}. They run in order; if one fails nothing changes.
    Returns what each one made, and the rule findings that are open afterwards."""
    d = design()
    try:
        out = d.apply(commands, AUTHOR, note)
    except CommandError as e:
        return f"Nothing was changed. {e}"
    mechanical = any(c["domain"] == "mech" for c in describe_commands() if c["do"] in {x.get("do") for x in commands})
    r = check(d, None if mechanical else ("elec", "board", "chip", "sim"))
    return _j({"rev": d.data["rev"], "results": out, "errors": [_brief(f) for f in r.errors], "warnings": [_brief(f) for f in r.warnings][:12]})


def _brief(f):
    return f"[{f.key}] {f.title}: {f.message} {f.fix}"


@tool
def atlas_library(query: str = "", type: str = "", kind: str = "") -> str:
    """Find parts the way the person does in the parts window. With nothing given it lists the kinds of part and how many there are of each.
    query is a name, a kind or what it does, such as voltage, battery, "n-channel sot-23" or NE555; every word must match. kind, a group or family from that list, narrows it and shows more.
    type gives one device's pins, properties, limits and datasheet.
    Prefer Atlas's own parts: it can check and simulate them. The rest, over 20,000, are KiCad's: bring one in with atlas_import(part="Library:Name")."""
    if type:
        try:
            dev = device(design().data["circuit"], type)
        except CommandError:
            dev = DEVICES.get(type)
        if dev is None:
            return f"no device {type!r}"
        return _j({"type": type, "title": dev.title, "pins": [[p.name, p.type, p.x, p.y, p.out] for p in dev.pins], "body": dev.body, "props": props_of(dev, {}), "units": dev.units,
                   "footprint": dev.footprint, "source": dev.source,
                   **({"can": {p.name: p.can for p in dev.pins if p.can}, "notes": {p.name: p.note for p in dev.pins if p.note},
                      "startup": {p.name: p.boot for p in dev.pins if p.boot}, "taken": {p.name: f"{p.reserved}, if {p.reserved_when}" if p.reserved_when else p.reserved for p in dev.pins if p.reserved}, "board": dev.board} if dev.board else {})})
    hits = browse.search(query, design().data)
    tally = browse.count(hits)
    if kind:
        places = {(g, f) for g, fs in tally.items() for f in fs if kind.lower() in (g.lower(), f.lower())}
        if not places:
            return f"nothing under {kind!r} matches. Kinds that do: " + "; ".join(f for fs in tally.values() for f in fs)
        hits = [it for it in hits if (it.group, it.family) in places]
    found = []
    if not query.strip() and not kind:
        found = [f"{g}: " + ", ".join(f"{f} ({n})" for f, n in fs.items()) for g, fs in tally.items()]
    else:
        by: dict[str, list] = {}
        for it in hits:
            by.setdefault(it.family, []).append(it)
        each = max(4, 60 // max(len(by), 1)) if kind else 4 if len(by) > 3 else 12
        for family, some in list(by.items())[:20]:
            found.append(f"{family} ({len(some)}{f', {each} shown' if len(some) > each else ''}):")
            found += [f"  {_part(it)}" for it in some[:each]]
        if len(by) > 20:
            found.append("Fewer matches under: " + ", ".join(f"{f} ({len(some)})" for f, some in list(by.items())[20:]))
        if not by:
            found = ["Nothing matches. Try fewer words, or no query for the list of kinds."]
    return "\n".join([*found, *(f"Board pack {n} was left out: {why}" for n, why in boards.PROBLEMS.items())])


def _part(it) -> str:
    if it.id.startswith("net:"):
        return f"{it.name}: {it.about}. Not a device: use add_label with net {it.name}"
    if it.source == browse.ATLAS:
        return f"{it.id}: {it.about} ({', '.join(p.name for p in DEVICES[it.id].pins[:12])})"
    return f"{it.id}: {it.about} ({it.pins} pins{f', {it.package}' if it.package else ''}{'' if it.board else ', no footprint chosen'}{', simulates' if it.simulates else ', no limits yet'})"


@tool
def atlas_import(file: str = "", part: str = "", footprint: str = "", height: float = 0, search: str = "") -> str:
    """Bring a part into the design. Without a file, part is a "Library:Name" that atlas_library found in KiCad's library, and footprint can be a name from there too, such as Package_DIP:DIP-8_W7.62mm.
    Or from a KiCad file: a .kicad_sym library, a KiCad 10 .kicad_symdir folder, or a .kicad_sch schematic.
    Without part it lists what the file holds; search narrows the list. footprint is a .kicad_mod file, needed only if Atlas can't find the one the part names. height in mm is for fitting it in a case.
    Common transistors, diodes, op-amps, regulators and logic chips from KiCad's library already simulate: the answer gives their behaviour and what Atlas assumed. Compare that with the datasheet, and correct a whole type with set_behaviour or one part with set_props.
    If the answer has no behaviour, read the datasheet and use set_behaviour, because KiCad files hold no electrical limits. For Altium, Eagle, CADSTAR or EasyEDA files, the user opens them in KiCad and saves them there first; KiCad 10 also opens PADS and Allegro."""
    try:
        if not file:
            d = design()
            made, type_, notes = importers.shelf.take(d.data, part, footprint, height)
            if not made:
                return f"{type_} is already in the design, with whatever limits it was given. Nothing was changed."
            d.apply(made, AUTHOR, f"import {type_}")
            return _made(made[0], notes)
        names = importers.look(file)
        if not part and len(names) != 1:
            near = {n: about for n, about in names.items() if search.lower() in f"{n} {about}".lower()}
            more = [f"and {len(near) - 60} more; use search"] if len(near) > 60 else []
            return "\n".join([f"{n}: {about}" for n, about in list(near.items())[:60]] + more) or f"nothing in it matches {search!r}"
        made, notes = importers.bring(file, part, footprint, height)
        design().apply([made], AUTHOR, f"import {made['type']}")
    except CommandError as e:
        return f"Nothing was changed. {e}"
    return _made(made, notes)


def _made(made, notes) -> str:
    shown = made["footprint"]["name"] if isinstance(made["footprint"], dict) else made["footprint"]
    return _j({"type": made["type"], "title": made["title"], "pins": [[p["name"], p["num"], p["type"]] for p in made["pins"]], "footprint": shown, "source": made["source"], "props": made["props"], "behaviour": made.get("model", []), "assumed": made.get("assumed", {}), "notes": notes})


@tool
def atlas_import_design(file: str, board: bool = True) -> str:
    """Fill this design, if it is still empty, with a whole KiCad project: parts, values, wiring and board. file is its .kicad_pro, .kicad_sch or .kicad_pcb.
    If the design isn't empty, the person uses File, Import design, which makes a new one. Altium, Eagle, CADSTAR, EasyEDA, PADS and Allegro projects are opened and saved in KiCad first.
    Tell them what the notes say. Then read datasheets and use set_behaviour, one type at a time, starting with the power parts; until then those parts aren't checked."""
    d = design()
    try:
        notes = d.apply([{"do": "import_design", "file": file, "board": board}], AUTHOR, f"import {Path(file).stem}")[0]
    except CommandError as e:
        return f"Nothing was changed. {e}"
    c, r = d.data["circuit"], check(d, ("elec", "board"))
    return _j({"parts": len(c["symbols"]), "placed": len(d.data["pcb"].get("placement", {})), "notes": notes, "types_without_behaviour": {k: s["title"] for k, s in c["devices"].items() if not s["model"]},
               "findings": f"{len(r.errors)} errors, {len(r.warnings)} warnings; atlas_check lists them"})


@tool
def atlas_check(domain: str = "") -> str:
    """Run the rules. domain: elec, board, mech or empty for all. Shows which devices work, are off, or would be damaged."""
    r = check(design(), (domain,) if domain else None)
    return _j({**r.as_dict(), "summary": f"{len(r.errors)} errors, {len(r.warnings)} warnings"})


@tool
def atlas_rules() -> str:
    """Every built-in rule with its adjustable limits."""
    check(design(), ("mech",))
    return "\n".join(f"{r.id} {r.title} [{r.domain}, {r.severity}] {r.help} {r.limits or ''}" for r in RULES.values())


@tool
def atlas_pins() -> str:
    """Write the pins file the code uses, export/pins.h for Arduino or export/pins.py for a Raspberry Pi or Jetson, so its pin numbers come from the schematic. A net's label names its pin, so label nets such as CURRENT first."""
    from atlas.export import pins_files
    folder = ROOT.resolve() / "export"
    folder.mkdir(exist_ok=True)
    files = pins_files(design(), folder)
    return "\n\n".join(f"{p}\n{p.read_text(encoding='ascii')}" for p in files) or "There is no board that runs a program in this design."


@tool
def atlas_solve() -> str:
    """Voltages, currents and power everywhere in the circuit."""
    return _j(Context(design()).dc.as_dict())


@contextmanager
def _working(what: str):
    """Some assistants stop waiting for an answer after minutes. The work goes on, so let them see that."""
    WORKING[what] = time.time()
    try:
        yield
    finally:
        del WORKING[what]


def _simulated(result: dict) -> list:
    from atlas.draw.display import render_png
    from atlas.draw.scope import draw
    d, out = design(), _picture()
    n = spice.save(ROOT, d.data, result)
    render_png(draw(result, d.data["name"]), out, width=1400)
    return [Image(path=str(out)), "\n".join([*spice.words(result), *(f"Over its limit: {s}" for s in result["over"]), *result["notes"], *_kept(d, n), f"Picture: {out}"])]


def _kept(d, n: int) -> list[str]:
    """The number of a run just made, and how the goals it is about stand."""
    return [f"Kept as run {n}.", *(f"Goal {goals.in_words(g)}" for g in goals.standing(d) if g["run"] == n)]


@tool
def atlas_simulate(seconds: float, show: list[str] = [], start: str = "off", drive: dict = {}) -> list:
    """Run the circuit over time with ngspice: charging, ringing, oscillators, PWM, motor starts, coil kick. The person sees the graphs too.
    show: up to 8 of a net "OUT", a pin "U1.OUT", a two-pin part "C1" for the voltage across it, "V(a, b)", "I(R1)" or "I(U1.VCC)", "P(R1)" for watts; empty picks what changes most.
    start: off (everything is switched on at zero) or settled (it has been running). Pick seconds to hold a few cycles or time constants.
    drive changes things during the run: {"SW1": [[0, "open"], [0.01, "closed"]], "A1.D9": [[0, "low"], [0.002, "high"]], "PS1": [[0, 12], [0.01, 9]]}
    or a signal on a supply: {"PS2": {"wave": "sine" or "square", "hz": 1000, "low": 0, "high": 5, "duty": 0.5}}. Also says which parts go over their limits."""
    with _working(f"the circuit for {seconds:g} s"):
        return _simulated(spice.over_time(circuit.Circuit(design().data), seconds, show, start, drive))


@tool
def atlas_motion(seconds: float | None = None, show: list[str] = [], release: bool = False, lift: float = 0, drive: dict = {}, push: list[dict] = [], throw: dict = {},
                 damage: bool = True, drops: int = 1, land: str = "as it is", free: list[str] = [], name: str = "", controls: list[dict] = []) -> list:
    """Run the assembly over time as real solids: gravity, friction, bouncing, air or water drag, buoyancy, wind, magnets, joint friction and motors. The person sees it play on the Simulation tab, with the graphs.
    It runs until everything has come to rest, however high the drop; give seconds only to stop it sooner or later.
    Hard hits do real damage, worked out from the stress in every part: they dent, bend, crack and break parts, slip and loosen screws, strip threads and snap screws, also inside where nothing shows. What held says how close it came.
    A joint marked holds_n (a snap fit, glue, a header) comes apart above that force. damage=False switches it off.
    Integrity test: drops is how many in a row, each starting with the damage of the ones before. land picks what it lands on: "faces" (6), "edges" (12), "corners" (8), "all" (26) or "as it is". So "all" at 1220 mm is much like a transit drop test. The table says what each drop did.
    The temperature in set_surroundings matters: plastic is brittle in the cold and soft in the heat, and screws lose their squeeze. Try the extremes it will live in.
    What is grounded stays still, and so does what is fixed to it; the grounded part itself never breaks. release lets go of it, to see if it slides or tips over; lift drops it from that many mm.
    free: rigid joints that only park something where it starts, such as a robot on its mat. They let go for this run, so it can drive, roll or fall by itself; the design keeps them. Never build guides or change joints for that.
    drive: what joints with a motor do, {"elbow": [[0, 0], [1, 90]]} as [seconds, degrees or mm], or "loose" to switch the motor off. The motor is as strong as the joint's torque_nm or force_n; with no plan it holds still.
    push: [{"on": "lid", "force": [x, y, z] in N, "from": 0, "to": 0.1}]. throw: {"ball": {"speed": [x, y, z] in m/s, "spin": [x, y, z] in rad/s}}.
    name: what the thing does here, such as "Raise the bridge". Always give one to a movement the design is made for, once it works: the person gets it on the Simulation tab, to run themselves. Leave it out while you're still trying things.
    controls: up to 5 sliders for it, only what they'd want to try, in their words: [{"label": "How far it opens", "of": ["bend_a", "bend_b"]}, {"label": "How long it takes", "of": "time"}]. of is the joints in drive it turns together, or "time", "push", "throw" or "lift". It starts at what you simulated and stops at the joints' limits; most ends the slider sooner.
    show: up to 8 of a joint "elbow", "x(lid)", "y(lid)", "z(lid)", "speed(lid)", "tilt(lid)" or "spin(lid)"; empty picks what moves most.
    Change what is around it with set_surroundings, grip between materials with set_friction, and one part's friction, bounce, drag or magnet with set_physics. Say which values are typical ones."""
    from atlas.draw.display import render_png
    from atlas.draw.scope import draw
    from atlas.mech import motion, moves
    d, out = design(), _picture()
    ask = dict(seconds=seconds, show=show, release=release, lift=lift, drive=drive, push=push, throw=throw, damage=damage, drops=drops, land=land, free=free)
    move = moves.make(d.data, name, controls, ask) if name or controls else None
    with _working(name or "how it moves"):
        result = motion.simulate(d.data, d.params, **ask)
        if move:
            moves.keep(ROOT, move)
        n = motion.save(ROOT, d.data, result, ask)
    render_png(draw(result, d.data["name"]), out, width=1400)
    return [Image(path=str(out)), "\n".join([*spice.words(result), *result["over"], *result["notes"], *_broken(result), *_kept(d, n), f"Picture: {out}"])]


def _broken(film) -> list[str]:
    from atlas.mech import motion
    rows = motion.fragments(film)
    return ["Fragments, by the names the person sees:", *map(motion.in_short, rows[:40])] if rows else []


@tool
def atlas_fragments(rename: dict[str, str] = {}) -> str:
    """The pieces that parts broke into in the last movement simulation: name, size, mass, when each broke off and where it ended up. The person sees the same names, can select a fragment and rename it.
    rename: {"base_frag_2": "corner"} to rename some."""
    from atlas.mech import motion
    d = design()
    for old, new in rename.items():
        motion.rename(ROOT, d.data, old, new)
    film = motion.load(ROOT)
    if film is None:
        return "Nothing has been simulated yet. Run atlas_motion."
    old = "" if film["design"] == motion.fingerprint(d.data) else "The design has changed since this was simulated.\n"
    return old + ("\n".join(_broken(film)) or "Nothing broke.") + "\n" + "\n".join([*film["over"], *film["notes"]])


@tool
def atlas_chip(name: str, verilog: str = "", test: str = "", top: str = "") -> list:
    """Design a digital chip of their own and test it before it is made. With verilog it makes or changes the chip, with test it changes the test, and it always runs the test and shows the signals. The person sees them too, on the Chip tab.
    A test is lines of text: "clock clk 1 MHz", "rst_n=0 en=1" sets inputs, "wait 5" counts clocks, "check q=5" compares an output. Work the expected values out from what the chip should do, never from what it did.
    Registers are unknown until something sets them, as in a real chip, so give it a reset. Then put it in the circuit with add_symbol, type is its name, and atlas_simulate runs it with everything around it.
    No tri-state or inout pins, delays or files. This is the logic only: it doesn't lay the chip out or know how fast it would really run."""
    from atlas.elec import chips
    d = design()
    if verilog:
        d.apply({"do": "design_chip", "name": name, "verilog": verilog, "top": top, **({"test": test} if test else {})}, AUTHOR, f"chip {name}")
    elif test:
        d.apply({"do": "set_chip_test", "name": name, "test": test}, AUTHOR, f"test of {name}")
    got = _simulated(chips.test(d.data, name))
    c = chips.chips(d.data)[name]
    return [got[0], "\n".join([*chips.facts(d.data, name), f"Test:\n{c['test'].strip()}", got[1].replace("Over its limit: ", "Failed: ")])]


@tool
def atlas_frequency(source: str, show: list[str] = [], low: float = 10, high: float = 1e6) -> list:
    """How much of a small signal on a supply or battery reaches each point, in dB, from low to high Hz: filters and amplifiers. show as in atlas_simulate, voltages only."""
    return _simulated(spice.over_frequency(circuit.Circuit(design().data), source, show, low, high))


@tool
def atlas_analyse(kind: str, options: dict = {}) -> list:
    """Questions beyond one plain run. show in options works as in atlas_simulate. The person sees the graph or table too. kind and its options:
    sweep: {"part": "R1" or "Q1.beta" or "PS1" or "temperature", "low", "high", "points": 21, or "values": [..], "also": {"part", "values"} for a family of curves, "show"}. Show I(D1) against PS1 for a part's curve.
    spread: {"tolerance": {"R": 0.05, "C1": 0.1}, "runs": 200, "show"}: random builds and the worst possible one. sensitivity: {"show"}: which parts matter most.
    These three read the settled value unless you add "read": min, max, mean, rms, end, swing, hz or duty (with "seconds", "start", "drive"), or peak_db, low_cut_hz or high_cut_hz (with "source", "low"/"high" for sensitivity and spread).
    spectrum: {"show", "hz", "cycles": 10, "wait", "drive"}: harmonics and distortion. noise: {"source", "out", "low", "high", "ohms": 50 for a noise figure}.
    transfer: {"source", "out"}: gain, input and output resistance. poles: {"source", "out"}: ringing and stability.
    truth: {"inputs": ["SW1", "U1.A"], "show"}: truth table and the simplest logic; both can be left out."""
    with _working(f"the {kind}"):
        return _simulated(analyses.run(design().data, kind, **options))


@tool
def atlas_runs(wait: float = 0) -> str:
    """The simulations that are kept, the last one first: yours and the person's. Each has a number for atlas_read. design is the version of the design it was made of, or "now" if nothing it depends on has changed since.
    It also says what is still being worked out. wait: up to 150 seconds to wait here for that to finish, before answering."""
    end = time.time() + min(wait, 150)
    while WORKING and time.time() < end:
        time.sleep(.2)
    going = [f"Still working on {what}, for {time.time() - since:.0f} s so far. Don't start it again." for what, since in list(WORKING.items())]
    d = design()
    log, rows = {v.tree: v.number for v in d.log()[0]}, []
    for r in reversed(runs.every(ROOT)):
        rows.append({"run": r["run"], "what": runs.called(r), "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(r["time"])), "design": _of(d, r, log), "ask": {k: v for k, v in r["ask"].items() if v not in (None, [], {}, "", False, 0)},
                     **({"over": r["over"][:3]} if r["over"] else {})})
    return "\n".join([*going, _j(rows) if rows else "Nothing is kept yet." if going else "Nothing has been simulated yet."])


def _of(d, r: dict, log: dict) -> str:
    return "now" if r["print"] == spice._fingerprint(d.data, r["kind"]) else f"version {log[r['tree']]}" if r["tree"] in log else "a version that isn't in the history"


@tool
def atlas_read(what: list[str], run: int = 0, compare: list[int] = [], at: list[float] = [], between: list[float] = [], level: float | None = None) -> list:
    """Ask anything of a simulation that has already run, without running it again: the exact numbers, and a graph of just the part you want.
    what: up to 8 quantities, whether or not they were shown when it ran. Of a movement: a joint "elbow", "gap(t1_body, t2_body)" for the space between two parts, "distance(a, b)" between their middles, "x(lid)", "y(lid)", "z(lid)", "speed(lid)", "tilt(lid)", "heading(lid)" or "spin(lid)".
    Of the circuit: as in atlas_simulate, any net, pin, "V(a, b)", "I(R1)" or "P(R1)". Of other runs: the names of their lines. Lengths are in mm.
    run: its number from atlas_runs; 0 is the last one. compare: other runs to put beside it, to see what a change did; it also says what differs between their designs.
    at: moments such as [3.0] to give the value at. between: [2.9, 3.1] looks only at that stretch and draws it large. level: says when it passes this value.
    A gap is worked out from the real shapes at every moment that matters, so it can take a while. That is fine; don't guess instead."""
    from atlas.draw.display import render_png
    from atlas.draw.scope import draw
    if between and (len(between) != 2 or between[0] >= between[1]):
        raise CommandError("between is where to start and where to end, such as [2.9, 3.1]")
    if not what:
        raise CommandError("say what to read, such as gap(a, b) or OUT")
    d, out = design(), _picture()
    first = runs.reader(ROOT, run)
    reads = [first, *(runs.reader(ROOT, n) for n in dict.fromkeys(compare) if n != first.facts["run"])]
    if len({r.kind for r in reads}) > 1:
        raise CommandError("these runs are of different kinds: " + ", ".join(f"run {r.facts['run']} is {runs.called(r.facts)}" for r in reads))
    log, lines = {v.tree: v.number for v in d.log()[0]}, []
    for r in reads:
        of = _of(d, r.facts, log)
        lines.append(f"Run {r.facts['run']}, {runs.called(r.facts)}, of {'the design as it is now' if of == 'now' else of + '. The design has changed since'}:")
        lines += [runs.tell(r, w, at, between, level) for w in what]
    if first.kind == "motion":
        times = first.more["at"]
        lines.append(f"Worked out at {len(times)} moments, {runs.say(times[-1] / max(len(times) - 1, 1), 's')} apart on average, and in a straight line between them.")
    for r in reads[1:]:
        differ = runs.changes(first.more["data"], r.more["data"])
        lines.append(f"From run {first.facts['run']} to run {r.facts['run']} " + (f"the design changed: {'; '.join(differ[:12])}" + (f"; and {len(differ) - 12} more" if len(differ) > 12 else "") if differ else "the design is the same."))
        asked = runs.changes(first.facts["ask"], r.facts["ask"])
        lines += [f"What was asked for changed: {'; '.join(asked[:8])}"] if asked else []
    render_png(draw(runs.graph(reads, what, between), d.data["name"]), out, width=1400)
    return [Image(path=str(out)), "\n".join([*lines, f"Picture: {out}"])]


@tool
def atlas_goals(simulate: bool = False) -> str:
    """What simulations of this design have to show, and how each goal stands. Set one with the add_goal command once a simulation has run. simulate=True runs again what the design has changed under, and judges it, however long that takes."""
    d = design()
    if simulate:
        with _working("the simulations that goals are about"):
            goals.again(d)
    return "\n".join(goals.in_words(g) for g in goals.standing(d)) or "There are no goals. Run a simulation, then use add_goal."


@tool
def atlas_measure(a: str = "*", b: str = "") -> str:
    """Overall size and mass of components matching a, and the gap between a and b in mm."""
    from atlas.mech.model import Model
    m = Model.of(design())
    out = {"size_mm": [round(v, 2) for v in m.size(a)], "mass_g": round(sum(c.mass for c in m.find(a)), 1)}
    if b:
        out["gap_mm"] = round(m.gap(a, b), 3)
    return _j(out)


@tool
def atlas_connectors(component: str) -> str:
    """The connectors of a component: position, direction, kind, size."""
    from atlas.mech.model import Model, _mat
    c = Model.of(design()).components.get(component)
    if c is None:
        return f"there is no component {component!r} that builds"
    return _j({n: {"at": [round(v, 3) for v in c.world(n).position], "z": [round(float(v), 4) for v in _mat(c.world(n))[:, 2]], "kind": k.kind, "d": k.d, "thread": k.thread, "depth": k.depth}
               for n, k in c.built.connectors.items()})


@tool
def atlas_render(view: str = "schematic", names: list[str] = [], angle: str = "iso", explode: float = 0.0, only: str = "", everything: bool = False) -> list:
    """See the design; the person sees the picture too. view: schematic, wiring, board or model.
    names: look closely at these and what is around them, large and sharp: parts "U1", pins "U1.OUT", wires "W4" or nets "GND", and in the model components or groups. With a drawing you also get the exact connections of what you named, so use those rather than reading pin numbers off the picture.
    Always do this on a big design, where the whole picture is too small to read. It moves nothing on the person's screen; atlas_look does that.
    For model: angle iso, back, top, front, side or under; explode 0 to 1; only: a component name pattern. Parts hidden in the app are left out unless you name them, or ask for everything."""
    d = design()
    out = _picture()
    gone = [] if view != "model" or only or everything else screen.hidden(ROOT, d.data)
    if view == "model":
        from atlas.draw.model_image import render_model
        said = render_model(d, out, angle, explode, only, gone, around=names)[2:]
        gone = [c for c in gone if c not in screen.pick(d.data, names)]
    else:
        from atlas.draw import closeup
        from atlas.draw.display import render_png
        from atlas.draw.views import draw_view
        drawing, box, said = draw_view(d, view, **({"volts": True} if view != "board" else {})), None, []
        if view == "board":
            drawing = closeup.label_pads(drawing)
        if names:
            box, beside = closeup.area(drawing, d.data, names, view)
            said = [closeup.snapshot(d.data, view, names), *([f"Also in the picture: {', '.join(beside[:40])}"] if beside else [])]
        said.append(closeup.unreadable(drawing, box))
        render_png(drawing, out, width=1400, box=box)
    return [Image(path=str(out)), "\n".join([*filter(None, said), f"Picture: {out}"]) + (f"\nLeft out because they're hidden: {', '.join(gone)}" if gone else "")]


def _picture(keep=60) -> Path:
    folder = ROOT.resolve() / ".atlas" / "pictures"
    folder.mkdir(parents=True, exist_ok=True)
    for old in sorted(folder.glob("*.png"))[:-keep]:
        old.unlink(missing_ok=True)
    return folder / f"{time.time_ns()}.png"


def atlas_sketch(commands: list[dict] = [], option: str = "", sliders: dict[str, float] = {}) -> list:
    """The drawing board on the Sketch tab, which you share with the person. Without commands it shows and lists what is on it. option: only that page in the picture. sliders: values such as {"fold": 90} for this picture only, to see how it looks there without moving theirs.
    Each option is a page 160 wide and 100 tall, with (0, 0) at its bottom left. Shape: {"kind", "pts", "text", "color", "high": height of its letters, 4 unless you say, "id": a name of yours}.
    kind: box, pts two opposite corners; circle, pts its middle, and r; with sides 3 to 12 it is a regular triangle, hexagon and so on, turned by turn degrees; poly, pts its corners; line and arrow, pts its ends, or from and to with the ids of shapes it stays tied to;
    pen, pts along a freehand line; text, pts its top left corner. color: ink, grey, blue, green, amber, red or purple. Words inside a shape are fitted to it. Leave room between shapes, and look at the picture you get back.
    A page can have sliders (add_slider), and then any number of a shape can be a formula with their names in quotes, such as "pts": [["60+20*cos(fold)", "30+20*sin(fold)"]], with + - * / **, min, max, abs, sqrt, sin, cos and tan in degrees.
    Any shape can also have turn, degrees counterclockwise; scale; about, [x, y] the point it turns and grows around, its middle unless you say; and shift, [x, y] added after that. So a flap on a hinge is a flat box with "turn": "fold" and "about" at the hinge, and what is on the flap gets the same turn and about. A second flap hinged to it: "turn": "2*fold", "about" its own hinge as drawn flat, and "shift" by how far the first flap carries that hinge.
    Each command is {"do": name, ...arguments}; if one fails nothing changes:
    """
    from atlas.draw.display import picture
    from atlas.draw.pad import draw
    p = pad.Pad(ROOT)
    if option and option not in p.data["options"]:
        raise CommandError(f"there is no option {option!r} (have: {', '.join(p.data['options'])})")
    made = p.apply(commands, AUTHOR) if commands else None
    out = io.BytesIO()
    picture(draw(p.data, only=option if option in p.data["options"] else "", sliders_at=sliders), 1000).save(out, "PNG")
    return [Image(data=out.getvalue(), format="png"), _j({"made": made} if commands else pad.facts(p.data))]


atlas_sketch.__doc__ += "\n" + pad.commands()
atlas_sketch = tool(atlas_sketch)


@tool
def atlas_screen() -> str:
    """What the person has on screen right now: the tab, what they've selected or clicked, and which parts are hidden."""
    return screen.screen(ROOT)


@tool
def atlas_look(names: list[str], view: str = "model") -> str:
    """Take the person to something: opens the view if it isn't on their screen, zooms in, highlights it and hides whatever covers it.
    names: components such as "lid", groups such as "Microbot 1", circuit parts and wires such as "R2" or "W4", or a fragment from the last simulation such as "base_frag_2". view: model, schematic, wiring or board.
    view "simulation" opens the Simulation tab and plays: names is one saved movement such as ["Raise the bridge"], or [] for the last simulation."""
    from atlas.mech import motion, moves
    d = design().data
    if view == "simulation":
        saved = [k for k, m in moves.load(ROOT).items() if moves.usable(d, m)]
        if len(names) > 1 or names and names[0] not in saved:
            raise CommandError(f"name one saved movement: {', '.join(saved)}" if saved else "no movement is saved for this design; run atlas_motion with a name")
        return screen.look(ROOT, names, view) or "Atlas didn't answer, so nothing plays on their screen. It may be closed."
    film = motion.load(ROOT)
    broken = {p["name"]: k for k, p in film["pieces"].items()} if film and film["design"] == motion.fingerprint(d) else {}
    did = screen.look(ROOT, [screen.find(d, n, view, broken) for name in names for n in (screen.groups(d).get(name, [name]) if view == "model" else [name])], view)
    return did or "Atlas didn't answer, so nothing moved on their screen. It may be closed."


@tool
def atlas_show(hide: list[str] = [], show: list[str] = [], only: list[str] = []) -> str:
    """Hide or show components in the person's 3D view, by name, group or pattern such as "screw*". only hides everything else; show ["*"] brings everything back.
    The design doesn't change, and hidden parts are still checked."""
    gone = screen.change(ROOT, design().data, hide, show, only)
    return f"Hidden now: {', '.join(gone)}" if gone else "Nothing is hidden."


@tool
def atlas_undo() -> str:
    """Take back the last change to the design."""
    d = design()
    last = d.history(1)
    if last and last[0]["author"] != AUTHOR:
        return f"Not undone. The last change ({last[0]['note']}) was made by the person you work with, and only they can undo it. To reverse something you did earlier, make a new change."
    note = d.undo()
    return f"Undid: {note}" if note else "Nothing to undo."


@tool
def atlas_history(search: str = "", limit: int = 30) -> str:
    """The versions of the design, the newest first. Every change is one, and they are all kept. search: only those with these words in their name or note.
    The person sees them as threads when they press History at the top right, and can look at any of them there. made_from: the version it grew from, when that isn't the one before it, so a new branch begins there."""
    log, now = design().log()
    number = {v.id: v.number for v in log}
    rows = [v for v in reversed(log) if all(w in f"{v.name} {v.note} {v.author}".lower() for w in search.lower().split())]
    return _j({"now": now, "versions": [{"version": v.number, "by": "you" if v.author == AUTHOR else "the person", "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(v.time)), **({"made_from": number[v.start]} if number.get(v.start, v.number - 1) != v.number - 1 else {}),
                                         "note": v.note, **({"name": v.name} if v.name else {})} for v in rows[:max(limit, 1)]], **({"older": len(rows) - limit} if len(rows) > limit else {})})


@tool
def atlas_restore(version: int) -> str:
    """Make the whole design (parts, assembly, circuit, chips and board) what it was in a version. Only when the person asks for it, because it takes out their later work too.
    Nothing is lost: it is a new change, so the later versions stay in the list and it can be undone."""
    name = design().restore(version, AUTHOR)
    return f"The design is version {version} again: {name}" if name else f"The design is already the same as version {version}."


@tool
def atlas_name_version(version: int, name: str) -> str:
    """Name a version the person will want to find again, such as "bridge lifts", when they ask or when something finally works. An empty name takes it away."""
    design().rename(version, name)
    return f"Version {version} is now called {name}." if name.strip() else f"Version {version} has no name now."


if __name__ == "__main__":
    mcp.run()
