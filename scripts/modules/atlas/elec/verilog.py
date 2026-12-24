"""Turns a chip written in Verilog into gates and flip-flops, with Yosys."""
from __future__ import annotations

import functools
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from ..doc import CommandError
from .library import in_words
from .logic import Logic, pack

MOST_GATES = 5000
MOST_PINS = 200
GATES = {"$_AND_": "and", "$_OR_": "or", "$_NAND_": "nand", "$_NOR_": "nor", "$_XOR_": "xor", "$_XNOR_": "xnor", "$_NOT_": "not", "$_BUF_": "buf"}
STEPS = r"""
read_verilog -sv chip.v
hierarchy -check {top}
proc
check
flatten
tee -q -o start.txt select -list w:* a:init %i
setattr -unset init w:*
tribuf
opt
memory
opt -full
techmap
opt
dfflegalize -cell $_DFF_P_ x -cell $_DFFSR_PPP_ x -cell $_DLATCH_P_ x -cell $_SR_PP_ x
abc -g AND,OR,NAND,NOR,XOR,XNOR
opt_merge
opt_clean -purge
write_json chip.json
"""


@dataclass
class Built:
    top: str
    gates: str                                              # as logic.pack gives it
    ports: list[tuple[str, str, list[str]]]                 # name, input or output, and a pin for each bit, lowest first
    clocks: list[str] = field(default_factory=list)         # inputs that clock something
    resets: dict[str, int] = field(default_factory=dict)    # inputs that reset at once, and the level that does it
    notes: list[str] = field(default_factory=list)


def tool() -> Path | None:
    here = Path(__file__).resolve()
    return next((p for q in (os.environ.get("ATLAS_YOSYS"), *(p / "atlas_deps" / "yosys" for p in here.parents)) if q and (p := Path(q)).joinpath("yowasp_yosys").is_dir()), None)


def _yosys(source: str, top: str) -> tuple[dict, str, str]:
    from ..agent.providers import python_exe
    home = tool()
    if home is None:
        raise CommandError("Yosys isn't installed, and it is what reads Verilog. Install atlas_deps/yosys-requirements.txt into atlas_deps/yosys with pip's --target.")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "chip.v").write_text(source, encoding="utf-8")
        (work / "steps.ys").write_text(STEPS.format(top=f"-top {top}" if top else "-auto-top"), encoding="ascii")
        env = {**os.environ, "PYTHONPATH": str(home), "YOWASP_CACHE_DIR": str(home / "cache"), "PYTHONIOENCODING": "utf-8"}
        try:
            got = subprocess.run([python_exe(), "-c", "import sys, yowasp_yosys; sys.exit(yowasp_yosys.run_yosys(['-Q', '-T', '-s', 'steps.ys']))"], cwd=work, env=env, capture_output=True,
                                 text=True, encoding="utf-8", errors="replace", timeout=120, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            raise CommandError("turning this chip into gates took more than 2 minutes, so it was stopped") from None
        said = got.stdout + got.stderr
        if got.returncode or not (work / "chip.json").is_file():
            raise CommandError(_wrong(said))
        return json.loads((work / "chip.json").read_text(encoding="utf-8")), said, (work / "start.txt").read_text(encoding="utf-8")


def _wrong(said: str) -> str:
    line = next((x for x in reversed(said.splitlines()) if "ERROR" in x), said.strip().splitlines()[-1] if said.strip() else "Yosys stopped without a word")
    text = re.sub(r"^(ERROR: )?", "", line.strip()).replace("\\", "")
    if m := re.match(r"chip\.v:(\d+)(?:[.\d-]*): (?:ERROR: )?(.*)", text):
        text = f"line {m.group(1)}: {m.group(2)}"
    if "TOK_" in text:
        text = re.sub(r"TOK_(\w+)", lambda m: {"ID": "a name", "CONSTVAL": "a number"}.get(m.group(1), m.group(1).lower()), text)
    return text


@functools.lru_cache(maxsize=32)
def build(source: str, top: str = "") -> Built:
    """top: the module that is the chip, if there is more than one."""
    if top and not re.fullmatch(r"[A-Za-z_]\w*", top):
        raise CommandError(f"{top!r} isn't the name of a module")
    if re.search(r"`include|\$readmem|\$fopen", source):
        raise CommandError("a chip can't read other files; put everything in this one text")
    if not re.search(r"\bmodule\b", source):
        raise CommandError("there is no module in this text. A chip starts with: module name(input clk, output reg q);")
    found, said, start = _yosys(source, top)
    name, m = next(((k, m) for k, m in found["modules"].items() if int(m["attributes"].get("top", "0"), 2)), next(iter(found["modules"].items())))
    if odd := sorted({c["type"] for c in m["cells"].values()} - {*GATES, "$_DFF_P_", "$_DFFSR_PPP_", "$_DLATCH_P_", "$_SR_PP_"}):
        if any("TBUF" in x or "tribuf" in x for x in odd):
            raise CommandError("a pin that lets go of its wire ('z', or inout) isn't supported yet. Use an input, an output and an output that says when to drive it.")
        raise CommandError(f"these can't be made of gates: {', '.join(x.lstrip(chr(92)) for x in odd)}")
    if len(m["cells"]) > MOST_GATES:
        raise CommandError(f"this chip takes {len(m['cells']):,} gates; Atlas simulates up to {MOST_GATES:,}")
    return _read(name.lstrip("\\"), m, said, start)


def _read(top: str, m: dict, said: str, start: str) -> Built:
    ports, taken = [], set(m["ports"])
    for name, p in m["ports"].items():
        if p["direction"] == "inout":
            raise CommandError(f"{name}: a pin that is both input and output isn't supported yet. Use an input, an output and an output that says when to drive it.")
        first = p.get("offset", 0)
        gap = "_" if any(f"{name}{first + i}" in taken for i in range(len(p["bits"]))) else ""
        ports.append((name, p["direction"], [name] if len(p["bits"]) == 1 and not first else [f"{name}{gap}{first + i}" for i in range(len(p["bits"]))]))
    pins = [x for *_, names in ports for x in names]
    if bad := {"VCC", "GND"} & set(pins):
        raise CommandError(f"Atlas adds VCC and GND itself, so {in_words(sorted(bad))} can't be the name of a pin")
    if len(pins) > MOST_PINS:
        raise CommandError(f"{len(pins)} pins is more than the {MOST_PINS} a chip can have here")
    wire = {"0": "0", "1": "1", "x": "0", "z": "0"}
    n = Logic([], [])
    for name, way, names in ports:
        if way == "input":
            n.ins += names
            wire |= dict(zip(m["ports"][name]["bits"], names))
    at = lambda bit: wire.get(bit, f"_{bit}")
    rare = lambda bit: None if bit in ("0", "x") else at(bit)
    for c in m["cells"].values():
        k, w = c["type"], {p: b[0] for p, b in c["connections"].items()}
        if k in GATES:
            n.gates.append((GATES[k], tuple(at(w[p]) for p in ("A", "B") if p in w), at(w["Y"])))
        elif k == "$_DLATCH_P_":
            n.flops.append(("latch", (at(w["D"]),), at(w["E"]), None, None, at(w["Q"])))
        elif k == "$_SR_PP_":
            n.flops.append(("sr", (at(w["S"]), at(w["R"])), None, None, None, at(w["Q"])))
        else:
            n.flops.append(("d", (at(w["D"]),), at(w["C"]), rare(w.get("S", "0")), rare(w.get("R", "0")), at(w["Q"])))
    n.gates = _in_order(n)
    clocks, resets = _roots(n)
    notes = _notes(m, said, start, ports, n)
    for name, way, names in ports:
        if way == "output":
            n.outs += names
            n.gates += [("buf", (at(b),), x) for b, x in zip(m["ports"][name]["bits"], names)]
    return Built(top, pack(n), ports, clocks, resets, notes)


def _in_order(n: Logic) -> list[tuple]:
    """Each gate after the ones that feed it."""
    makes, out, state = {g[2]: g for g in n.gates}, [], {}
    for g in n.gates:
        todo = [(g, iter(g[1]))]
        if g[2] in state:
            continue
        state[g[2]] = "open"
        while todo:
            now, rest = todo[-1]
            x = next(rest, None)
            if x is None:
                state[now[2]] = "done"
                out.append(now)
                todo.pop()
            elif x in makes and state.get(x) == "open":
                raise CommandError("some gates feed back into themselves without a register between them, so their output depends on delays. Put a register in the loop (always @(posedge clk)).")
            elif x in makes and x not in state:
                state[x] = "open"
                todo.append((makes[x], iter(makes[x][1])))
    return out


def _roots(n: Logic) -> tuple[list[str], dict[str, int]]:
    """The inputs behind the clocks and the resets, following single gates that only turn a signal over."""
    turn = {g[2]: (g[1][0], g[0] == "not") for g in n.gates if g[0] in ("not", "buf")}

    def root(x, level=1):
        while x in turn:
            x, over = turn[x]
            level ^= over
        return x, level

    clocks = dict.fromkeys(root(f[2])[0] for f in n.flops if f[2])
    resets = dict(root(x) for f in n.flops for x in f[3:5] if x)
    return [x for x in clocks if x in n.ins], {k: v for k, v in resets.items() if k in n.ins and k not in clocks}


def _notes(m, said: str, start: str, ports, n: Logic) -> list[str]:
    out = []
    if names := sorted({x.strip().rpartition("/")[2].lstrip("\\") for x in start.splitlines() if x.strip() and "$" not in x}):
        out.append(f"{in_words(names[:5])} {'has' if len(names) == 1 else 'have'} a starting value. A chip that is made has none: use a reset instead. The simulation leaves it out too.")
    latches = sorted(set(re.findall(r"Latch inferred for signal `\\?[\w$]+\.\\?([\w$]+)", said)))
    if latches:
        out.append(f"{in_words(latches[:5])} {'holds its' if len(latches) == 1 else 'hold their'} old value in some case the code doesn't cover, which makes a latch. If that isn't meant, give a value in every case.")
    for name in dict.fromkeys(re.findall(r"Warning: Wire [\w$\\]+\.\\?([\w$]+)[^\n]* is used but has no driver", said)):
        out.append(f"{name} is used, but nothing gives it a value, so it is 0.")
    used = {i for _, ins, _ in n.gates for i in ins} | {x for f in n.flops for x in (*f[1], *f[2:5]) if x} | {b for p in m["ports"].values() if p["direction"] == "output" for b in p["bits"]}
    idle = [name for name, way, names in ports if way == "input" and not any(x in used for x in names) and not set(m["ports"][name]["bits"]) & used]
    if idle:
        out.append(f"Nothing uses {in_words(idle[:6])}.")
    for name, p in m["ports"].items():
        if p["direction"] == "output" and set(p["bits"]) <= {"0", "1", "x", "z"}:
            out.append(f"{name} never changes.")
    return out


def size(n: Logic) -> str:
    """How big it is, in words."""
    bits, plain = len(n.flops), len(n.gates) - len(n.outs)
    return f"{plain:,} gate{'s' * (plain != 1)}" + (f" and {bits:,} bit{'s' * (bits != 1)} of memory" if bits else "")


def deepest(n: Logic) -> int:
    """The most gates a signal passes between one clock and the next."""
    deep: dict[str, int] = {}
    for _, ins, out in n.gates:
        deep[out] = 1 + max((deep.get(i, 0) for i in ins), default=0)
    return max(max(deep.values(), default=1) - 1, 0)
