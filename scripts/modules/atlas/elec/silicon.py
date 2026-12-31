"""A chip of the design as silicon: LibreLane lays it out in a real factory process with that factory's own cells, wires it, and checks the result.

What is checked is the finished layout: the process's drawing rules (Magic), that the layout is wired like the netlist (Netgen), and that it keeps up with its clock at every corner of
temperature, voltage and process with the resistance and capacitance of its real wires (OpenROAD). The chip's own test runs again on the netlist that was laid out.
It is a block without a ring of pads, and passing here is not the factory's own sign-off.
"""
from __future__ import annotations

import json
import math
import re
import shutil

from .. import outside
from ..doc import CommandError, Design, command, get, real
from ..rules import found, rule
from . import verilog
from .fpga import again, first_test
from .library import in_words
from .logic import chip

KIND = "silicon"
SECONDS = 6 * 3600
PROCESS, CELLS = "sky130A", "sky130_fd_sc_hd"
SMALLEST = 80               # um; below this the power stripes don't fit
GATE, BIT = 6.0, 24.0       # um2 of a usual gate and of a bit of memory in these cells
TYPICAL = "tt_025C_1v80"
MUST_BE_ZERO = {"magic__drc_error__count": "places break the process's drawing rules", "route__drc_errors": "places where wires are too close or cut", "design__lvs_error__count": "differences between the layout and the netlist",
                "design__xor_difference__count": "differences between the layouts that Magic and KLayout wrote", "magic__illegal_overlap__count": "illegal overlaps", "design__power_grid_violation__count": "cells or stripes without power",
                "design__critical_disconnected_pin__count": "pins joined to nothing", "route__antenna_violation__count": "wires long enough to damage a gate while the chip is made"}


def _python() -> str:
    exe = outside.in_linux(f'test -x "$HOME/{outside.HOME}/asic/bin/librelane" && echo "$HOME/{outside.HOME}/asic/bin/python"')
    if not exe:
        raise CommandError("LibreLane isn't installed, and it is what lays out a chip. Install it in WSL, in ~/.atlas-tools/asic, as ATLAS.md says")
    return exe


def tools() -> tuple[outside.Tool, outside.Tool, str, bool]:
    """LibreLane, the Yosys that comes with it, the folder of the process, and whether KLayout itself is there."""
    exe = _python()
    said = outside.in_linux(f'cd "$HOME/{outside.HOME}" && "{exe}" -I -c "import importlib.metadata as m; print(m.version(\'librelane\'), m.version(\'pyosys\'))" && ls -d "$PWD"/pdk/ciel/sky130/versions/*/{PROCESS} | tail -1; PATH="{exe.rpartition("/")[0]}:$PATH" command -v klayout; true')
    lines = (said or "").splitlines()
    if len(lines) < 2 or not lines[1].endswith(PROCESS):
        raise CommandError(f"the files of the {PROCESS} process aren't installed. Fetch them with ciel into ~/.atlas-tools/pdk, as ATLAS.md says")
    (lane, yosys), root = lines[0].split(), lines[1].rpartition("/")[0]
    env = {"PATH": f"{exe.rpartition('/')[0]}:/usr/bin:/bin", "COLUMNS": "400", "PYTHONNOUSERSITE": "1"}
    return (outside.Tool("LibreLane", [exe, "-m", "librelane"], linux=True, env=env, version=lane, at=exe),
            outside.Tool("Yosys", [exe, "-c", "import sys; from pyosys import libyosys as y; y.run_pass('script ' + sys.argv[1], y.Design())"], linux=True, env=env, version=yosys, at=exe), root, len(lines) > 2)


@command
def set_silicon(d: Design, name: str, mhz: float, density: float = 40, die: list | None = None):
    """Say that a chip made with design_chip is to be laid out as real silicon, in SkyWater's open 130 nm process; atlas_silicon then does it. mhz: how fast its clock runs; 0 takes this away again.
    density: percent of the area that cells fill, 40 if not given. die: [width, height] in micrometres instead, at least 80 each."""
    from .chips import chips
    c = get(chips(d.data), name, "chip designed here")
    if not mhz:
        c.pop("silicon", None)
        return
    if len(c["clocks"]) != 1:
        raise CommandError(f"{name} has {len(c['clocks']) or 'no'} clock{'s' * (len(c['clocks']) != 1)}, and Colosseum can lay out chips with one")
    new = {"mhz": real(mhz, "mhz", over=0, most=1000), "density": real(density, "density", least=5, most=85)}
    if die is not None:
        if not isinstance(die, (list, tuple)) or len(die) != 2:
            raise CommandError("die is [width, height] in micrometres")
        new["die"] = [real(v, "die", least=SMALLEST, most=5000) for v in die]
    c["silicon"] = new


def basis(data: dict, name: str) -> str:
    from .chips import chips
    c = chips(data)[name]
    return outside.digest({k: c.get(k) for k in ("verilog", "top", "test", "silicon")})


def _size(s: dict, gates: str) -> dict:
    n = chip(gates)
    side = math.sqrt((GATE * len(n.gates) + BIT * len(n.flops)) / (s["density"] / 100)) + 12
    die = s.get("die") or ([SMALLEST, SMALLEST] if side < SMALLEST else None)
    return {"FP_SIZING": "absolute", "DIE_AREA": [0, 0, *die]} if die else {"FP_SIZING": "relative", "FP_CORE_UTIL": s["density"]}


def build(design, name: str) -> dict:
    """From Verilog to a finished layout (GDSII). The record says what each check found, how fast the chip is and how large."""
    from .chips import chips, gates
    c = get(chips(design.data), name, "chip designed here")
    s = c.get("silicon")
    if not s:
        raise CommandError(f"{name} isn't meant for silicon yet; say so with set_silicon")
    top = c["top"] or verilog.build(c["verilog"]).top
    with outside.Work(design.root, KIND, name, basis(design.data, name), design.data, dict(s)) as job:
        first_test(job, design.data, name)
        lane, yosys, root, klayout = tools()
        job.record["settings"] |= {"process": PROCESS, "process files": root.rpartition("/")[2]}
        job.put("chip.v", c["verilog"])
        job.put("config.json", json.dumps({"DESIGN_NAME": top, "VERILOG_FILES": "dir::chip.v", "CLOCK_PORT": c["clocks"][0], "CLOCK_PERIOD": round(1000 / s["mhz"], 4), "RUN_LINTER": False, "RUN_KLAYOUT_DRC": klayout, **_size(s, gates(design.data, name))}, indent=1))
        said = job.run(lane, ["--manual-pdk", "--pdk-root", root, "--pdk", PROCESS, "--scl", CELLS, "--run-tag", "made", "--hide-progress-bar", "--condensed", "config.json"], SECONDS, fine=(0, 1, 2))
        run = job.folder / "runs" / "made"
        _bring(job, run, top)
        m = _metrics(run)
        _judge(job, m, s, said)
        if (job.folder / "netlist.v").is_file():
            _test_cells(job, c, top, root, yosys)
        else:
            job.measure(checks_passed_after=None)
        job.note(("" if klayout else "KLayout's own, second check of the drawing rules wasn't run, because the KLayout program isn't installed. ")
                 + "This is a block without pads, and neither the factory's checks of metal density nor its sign-off were done. Setup and hold are the worst of all corners, for wires as they were laid.")
        shutil.rmtree(job.folder / "runs", ignore_errors=True)
        if (job.folder / "layout.gds").is_file() and (job.folder / "netlist.v").is_file():
            job.out("layout.gds", "netlist.v", *(f for f in ("wires.spef", "layout.png", "metrics.json") if (job.folder / f).is_file()))
        return job.end()


def _test_cells(job, c: dict, top: str, root: str, yosys):
    """The chip's own test, on the cells of the finished netlist as the factory's library describes them."""
    job.put("bare.v", "".join(f"module {x}; endmodule\n" for x in _bare((job.folder / "netlist.v").read_text(encoding="utf-8"))))
    again(job, c, f"read_liberty -ignore_miss_func {root}/{PROCESS}/libs.ref/{CELLS}/lib/{CELLS}__{TYPICAL}.lib\nread_verilog bare.v netlist.v\n", top, "the laid-out cells", yosys)


def _bare(netlist: str) -> list[str]:
    """The cells that only fill a gap or hold the wells at their voltage. They have no pins, and the library of cells doesn't list them."""
    return sorted(set(re.findall(rf"^\s*({CELLS}__(?:fill|tap)\w*)\s+\S+\s*\(\s*\);", netlist, re.M)))


def _last_state(run):
    done = sorted((p for p in run.glob("[0-9]*-*/state_out.json") if p.stat().st_size), key=lambda p: int(p.parent.name.partition("-")[0]))
    return json.loads(done[-1].read_text(encoding="utf-8")) if done else {}


def _bring(job, run, top: str):
    """The files worth keeping. A run that stopped halfway leaves some of them out."""
    for kind, ends, to in (("gds", ".gds", "layout.gds"), ("nl", ".nl.v", "netlist.v"), ("render", ".png", "layout.png"), ("spef", ".spef", "wires.spef")):
        whole = [p for p in (run / "final" / kind).rglob(f"*{ends}")] if (run / "final" / kind).is_dir() else []
        steps = sorted(run.glob(f"[0-9]*-*/{top}{ends}"), key=lambda p: int(p.parent.name.partition("-")[0]))
        pick = next((p for p in whole if "nom" in p.name), None) or next(iter(whole), None) or (steps[-1] if steps else None)
        if pick:
            shutil.copyfile(pick, job.folder / to)
    for p in (*run.glob("*magic-drc/reports/*.rpt"), *run.glob("*netgen-lvs/reports/*.rpt")):
        shutil.copyfile(p, job.folder / p.name)


def _metrics(run) -> dict:
    p = run / "final" / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else _last_state(run).get("metrics", {})


def _number(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _judge(job, m: dict, s: dict, said: str):
    (job.folder / "metrics.json").write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")
    for key, words in MUST_BE_ZERO.items():
        n = _number(m.get(key))
        job.measure(**{key: None if n is None else int(n)})
        if n:
            job.find(f"{int(n)} {words}.", kind=key)
    period = 1000 / s["mhz"]
    for way, words in (("setup", "too slow"), ("hold", "too fast, so a value changes before it is taken")):
        slack = _number(m.get(f"timing__{way}__ws"))
        job.measure(**{f"{way} room ns": slack})
        if slack is not None and slack < 0:
            job.find(f"The worst path is {-slack:.3f} ns {words}. " + (f"At its slowest corner the chip runs at {1000 / (period - slack):.1f} MHz, not {s['mhz']:g} MHz." if way == "setup" else "A slower clock doesn't help against that."), kind=way, measured=round(slack, 4), limit=0, unit="ns")
    for key, words in (("design__max_slew_violation__count", "signals change too slowly"), ("design__max_cap_violation__count", "outputs drive too much")):
        if n := _number(m.get(key)):
            job.find(f"{int(n)} {words} at some corner.", "warning", kind=key)
    for key, name, k in (("design__die__area", "die um2", 1), ("design__instance__count__stdcell", "cells", 1), ("power__total", "mW at the typical corner", 1000)):
        if (v := _number(m.get(key))) is not None:
            job.record["metrics"][name] = round(v * k, 4)
    if not job.record["findings"] and any(m.get(k) is None for k in MUST_BE_ZERO):
        lines = [re.sub(r"^\[[\d:]+\]\s*", "", x) for x in said.splitlines()]
        k = next((k for k, x in enumerate(lines) if x.startswith("[E]") and "LibreLane will now quit" not in x), None)
        if k is not None:
            text = " ".join(re.sub(r"\s+", " ", x).strip() for x in lines[k:k + 4] if "will now quit" not in x)
            job.find(f"LibreLane stopped before the end: {text[4:400]}", kind="stopped")


@rule("C02", "Not laid out as silicon", "chip")
def laid_out(ctx):
    """A chip meant for silicon has to be laid out in the factory's process without breaking its rules, keep up with its clock at every corner, and still pass its own test."""
    from .chips import chips
    if ctx.design.root is None:
        return
    for name, c in chips(ctx.data).items():
        if "silicon" not in c:
            continue
        r = outside.latest(ctx.design.root, KIND, name)
        now, why = outside.state(ctx.design.root, r, basis(ctx.data, name))
        if now == outside.FAIL:
            for f in r["findings"]:
                if f["severity"] == "error":
                    yield found(f"{name}: {f['message']}", "Change its code, its clock or its size, and lay it out again.", title="Fails as silicon", chips=[name], **{k: f[k] for k in ("measured", "limit", "unit", "kind") if k in f})
        elif now != outside.PASS:
            yield found(f"The layout of {name} is {now}. {why}", "Lay it out with atlas_silicon.", kind=now, chips=[name])


def summary(r: dict) -> str:
    m = r["metrics"]
    slack = m.get("setup room ns")
    fast = f" It could run at up to {1000 / (1000 / r['settings']['mhz'] - slack):.0f} MHz at the slowest corner." if slack is not None else ""
    return outside.words(r) + fast + (f"\nKept: {in_words(sorted(r['files']))}." if r["files"] else "")
