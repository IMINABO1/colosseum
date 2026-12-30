"""A chip of the design in a real FPGA: Yosys turns it into the FPGA's own cells, nextpnr places and routes them and says how fast they run, and the bitstream is packed.

The chip's own test runs again on the cells that were made. No bitstream comes out of a build that fails its test or its clock. Lattice's iCE40 and ECP5 can be built for.
How fast it runs comes from the measured tables of Project IceStorm and Project Trellis, not from Lattice, so leave some room.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .. import outside
from ..doc import CommandError, Design, command, get, real
from ..rules import found, rule
from . import chip_test, verilog
from .library import in_words

KIND = "fpga"
SECONDS = 1800
SEEDS = 4                   # starting points that are tried when the clock is missed
ECP5 = {"BG256": "CABGA256", "BG381": "CABGA381", "BG554": "CABGA554", "BG756": "CABGA756", "MG285": "CSFBGA285", "TG144": "TQFP144"}
CODE = {"yosys": ("yowasp_yosys", "run_yosys"), "ice40": ("yowasp_nextpnr_ice40", "run_nextpnr_ice40"), "icepack": ("yowasp_nextpnr_ice40", "run_icepack"), "iceunpack": ("yowasp_nextpnr_ice40", "run_iceunpack"),
        "ecp5": ("yowasp_nextpnr_ecp5", "run_nextpnr_ecp5"), "ecppack": ("yowasp_nextpnr_ecp5", "run_ecppack")}


def tool(which: str) -> outside.Tool:
    from ..agent.providers import python_exe
    package, start = CODE[which]
    home = verilog.tool()
    if home is None or not (home / package).is_dir():
        raise CommandError(f"{package.replace('_', '-')} isn't installed. Install atlas_deps/yosys-requirements.txt into atlas_deps/yosys with pip's --target")
    version = next((m[1] for f in home.glob(f"{package}-*.dist-info") if (m := re.match(rf"{package}-(.+)\.dist-info", f.name))), "")
    return outside.Tool({"yosys": "Yosys", "ice40": "nextpnr-ice40", "ecp5": "nextpnr-ecp5"}.get(which, which), [python_exe(), "-c", f"import sys, {package} as p; sys.exit(p.{start}(sys.argv[1:]))"],
                        env={"PYTHONPATH": str(home), "YOWASP_CACHE_DIR": str(home / "cache"), "PYTHONIOENCODING": "utf-8"}, version=version, at=package)


def part_of(text: str) -> dict:
    """What nextpnr calls a part, from the name it is sold under."""
    t = text.upper().replace(" ", "")
    if m := re.fullmatch(r"(?:ICE40)?(LP|HX|UP|U)(384|1K|4K|5K|8K)-?([A-Z]{2}\d+)(?:I|ITR|TR\w*)?", t):
        return {"family": "ice40", "args": [f"--{m[1].lower()}{m[2].lower()}", "--package", m[3].lower()], "cells": f"ICE40_{'U' if m[1] in ('U', 'UP') else m[1]}"}
    if m := re.fullmatch(r"LFE5U(M5G|M)?-(25|45|85)F-([678])([BMT]G\d+)[CI]?(?:TR)?", t):
        if m[4] not in ECP5:
            raise CommandError(f"{m[4]} isn't a package of the ECP5; it has {in_words(sorted(ECP5))}")
        return {"family": "ecp5", "args": [f"--{ {None: '', 'M': 'um-', 'M5G': 'um5g-'}[m[1]]}{m[2]}k", "--package", ECP5[m[4]], "--speed", m[3]], "cells": ""}
    raise CommandError(f"{text!r} isn't a part Atlas can build for. Give the full name of a Lattice iCE40 or ECP5, such as iCE40HX1K-TQ144, iCE40UP5K-SG48 or LFE5U-25F-6BG256C")


def bits(ports) -> dict[str, str]:
    """Each pin of the chip as its code names it: q3 is q[3]."""
    return {x: name if names == [name] else f"{name}[{x[len(name):].lstrip('_')}]" for name, _, names in ports for x in names}


@command
def set_fpga(d: Design, name: str, part: str, pins: dict | None = None, mhz: dict | None = None, io: str = "LVCMOS33", source: str = ""):
    """Say which FPGA a chip made with design_chip goes into; atlas_fpga then builds it. part: the full name it is sold under, such as iCE40UP5K-SG48 or LFE5U-25F-6BG256C. An empty part takes this away again.
    pins: the FPGA's pin for every pin of the chip, {"clk": "35", "q0": "39"}, from the board's own documents. mhz: how fast each clock runs, {"clk": 12}. io: the ECP5's pin standard. source: where the pins were read."""
    from .chips import chips
    c = get(chips(d.data), name, "chip designed here")
    if not part:
        c.pop("fpga", None)
        return
    family = part_of(part)["family"]
    known, old = bits(c["ports"]), c.get("fpga", {})
    pins = {k: str(v).upper() if family == "ecp5" else str(v) for k, v in (pins if pins is not None else {k: v for k, v in old.get("pins", {}).items() if k in known}).items()}
    if odd := sorted(set(pins) - set(known)):
        raise CommandError(f"{name} has no pin {in_words(odd)}; it has {in_words(list(known)[:20])}")
    if odd := [v for v in pins.values() if not re.fullmatch(r"[A-Za-z]{0,2}\d+[a-z]?", v)]:
        raise CommandError(f"{in_words(odd)} can't be a pin of an FPGA")
    if twice := sorted({v for v in pins.values() if list(pins.values()).count(v) > 1}):
        raise CommandError(f"pin {in_words(twice)} is given twice")
    if not re.fullmatch(r"[A-Z0-9_]+", io):
        raise CommandError(f"{io!r} isn't a pin standard, such as LVCMOS33")
    mhz = {k: real(v, f"the clock {k}", over=0, most=1000) for k, v in (mhz if mhz is not None else old.get("mhz", {})).items() if mhz is not None or k in c["clocks"]}
    if odd := sorted(set(mhz) - set(c["clocks"])):
        raise CommandError(f"{in_words(odd)} {'is' if len(odd) == 1 else 'are'} no clock of {name}{f'; its clocks are {in_words(c['clocks'])}' if c['clocks'] else ''}")
    if lost := sorted(set(c["clocks"]) - set(mhz)):
        raise CommandError(f"say how fast {in_words(lost)} runs, in mhz")
    c["fpga"] = {"part": part, "pins": pins, "mhz": mhz, "io": io, "source": source or old.get("source", "")}


def basis(data: dict, name: str) -> str:
    from .chips import chips
    c = chips(data)[name]
    return outside.digest({k: c.get(k) for k in ("verilog", "top", "test", "fpga")})


def again(job, spec: dict, reads: str, title: str, what: str, yosys: outside.Tool | None = None):
    """Run the chip's own test on cells that a tool made of it: reads tells Yosys where the cells and their behaviour are. The answer goes into the job."""
    steps = reads + verilog.STEPS.split("\n", 2)[2].format(top=f"-top {title}").replace("start.txt", "made.txt").replace("chip.json", "made.json")
    job.put("made.ys", steps)
    try:
        said = job.run(yosys, ["made.ys"], SECONDS) if yosys else job.run(tool("yosys"), ["-Q", "-T", "-s", "made.ys"], SECONDS)
        m = next(m for k, m in json.loads(job.read("made.json"))["modules"].items() if k.lstrip("\\") == title)
        starts = job.folder / "made.txt"        # empty when nothing has a value to start with
        if not starts.is_file():
            raise CommandError("Yosys didn't say which registers have a value to start with")
        b = verilog._read(title, m, said, starts.read_text(encoding="utf-8"))
        got = chip_test.run({"gates": b.gates, "ports": spec["ports"], "clocks": spec["clocks"], "test": spec["test"]}, title)
    except CommandError as e:
        job.measure(checks_passed_after=None)
        job.note(f"The chip's test couldn't be run on {what}: {e}.")
        return
    job.measure(checks_passed_after=got["checks"] - got["wrong"] if got["checks"] else None)
    if got["wrong"]:
        job.find(f"{title} passes its test as code and fails {got['wrong']} of {got['checks']} checks as {what}: {got['over'][0]}", kind="changed")
    if not got["checks"]:
        job.note("The chip's test checks nothing, so nothing shows that it still works. Add lines such as: check q=5")


def first_test(job, data: dict, name: str):
    from .chips import test
    got = test(data, name)
    if got["wrong"]:
        raise CommandError(f"{name} fails its own test, so it wasn't built. {got['over'][0]}")


def build(design, name: str) -> dict:
    """From Verilog to a bitstream. The record says how fast it runs, how full the FPGA is and what went wrong."""
    from .chips import chips
    c = get(chips(design.data), name, "chip designed here")
    f = c.get("fpga")
    if not f:
        raise CommandError(f"no FPGA was chosen for {name}; do that with set_fpga")
    part, names = part_of(f["part"]), bits(c["ports"])
    ice, top = part["family"] == "ice40", c["top"] or verilog.build(c["verilog"]).top
    with outside.Work(design.root, KIND, name, basis(design.data, name), design.data, {"part": f["part"], "mhz": f["mhz"]}) as job:
        if lost := [x for x in names if x not in f["pins"]]:
            raise CommandError(f"{in_words(lost[:12])} {'has' if len(lost) == 1 else 'have'} no pin on the FPGA. A bitstream with pins of nextpnr's choosing could damage a board, so it wasn't built. Give them with set_fpga")
        first_test(job, design.data, name)
        job.put("chip.v", c["verilog"])
        if ice:
            job.put("pins.pcf", "".join([*(f"set_io {names[k]} {v}\n" for k, v in f["pins"].items()), *(f"set_frequency {names[k]} {v:g}\n" for k, v in f["mhz"].items())]))
        else:
            job.put("pins.lpf", "".join([*(f'LOCATE COMP "{names[k]}" SITE "{v}";\nIOBUF PORT "{names[k]}" IO_TYPE={f["io"]};\n' for k, v in f["pins"].items()), *(f'FREQUENCY PORT "{names[k]}" {v:g} MHZ;\n' for k, v in f["mhz"].items())]))
        job.put("build.ys", f"read_verilog -sv chip.v\nsynth_{part['family']} -top {top} -json cells.json\nwrite_verilog -noattr cells.v\n")
        job.run(tool("yosys"), ["-Q", "-T", "-s", "build.ys"], SECONDS)
        job.read("cells.json")
        again(job, c, f"read_verilog cells.v\nread_verilog -defer {f'-D {part['cells']} ' * ice}+/{part['family']}/cells_sim.v\n", top, "the FPGA's cells")
        best = None
        for seed in range(1, SEEDS + 1):
            job.run(tool(part["family"]), [*part["args"], "--json", "cells.json", *(("--pcf", "pins.pcf", "--asc") if ice else ("--lpf", "pins.lpf", "--textcfg")), f"placed{seed}.txt", "--report", f"report{seed}.json", "--timing-allow-fail", "--seed", seed], SECONDS)
            job.read(f"placed{seed}.txt")
            got = json.loads(job.read(f"report{seed}.json"))
            room = min((v["achieved"] / v["constraint"] for v in got["fmax"].values()), default=None)
            if best is None or (room or 0) > (best[0] or 0):
                best = room, seed, got
            if room is None or room >= 1:
                break
        room, seed, got = best
        job.record["settings"]["seed"] = seed
        _speed(job, c, f, got)
        job.measure(**{f"{k} used": f"{v['used']} of {v['available']}" for k, v in got["utilization"].items() if v["used"]})
        if any(x["severity"] == "error" for x in job.record["findings"]) or any(job.record["metrics"].get(k) is None for k in job.needed):
            job.note("No bitstream was made.")
            return job.end()
        if ice:
            job.run(tool("icepack"), [f"placed{seed}.txt", "chip.bin"], SECONDS)
            job.run(tool("iceunpack"), ["chip.bin", "back.txt"], SECONDS)
            if _tiles(job.read(f"placed{seed}.txt")) != _tiles(job.read("back.txt")):
                job.find("The bitstream, read back, isn't the design that was placed.")
        else:
            job.run(tool("ecppack"), ["--compress", f"placed{seed}.txt", "chip.bit"], SECONDS)
        job.out("chip.bin" if ice else "chip.bit", f"placed{seed}.txt", f"report{seed}.json", "cells.v")
        return job.end()


def _speed(job, c: dict, f: dict, got: dict):
    for clock, want in f["mhz"].items():
        mine = [v for k, v in got["fmax"].items() if re.search(rf"(^|[^\w]){re.escape(clock)}($|[^\w])", k)]
        job.measure(**{f"{clock} MHz": round(mine[0]["achieved"], 1) if mine else None})
        if mine and mine[0]["achieved"] < want:
            job.find(f"{clock} runs at {mine[0]['achieved']:.1f} MHz at most and should run at {want:g} MHz. {_slowest(got, clock)}", measured=round(mine[0]["achieved"], 2), limit=want, unit="MHz")
    for k, v in got["fmax"].items():
        if not any(re.search(rf"(^|[^\w]){re.escape(x)}($|[^\w])", k) for x in f["mhz"]):
            job.find(f"{k} also clocks something, and how fast it runs isn't known, so nothing was asked of it. It runs at up to {v['achieved']:.0f} MHz.", "warning")


def _slowest(got: dict, clock: str) -> str:
    path = next((p["path"] for p in got.get("critical_paths", []) if clock in p["from"] and p["from"] == p["to"]), [])
    if not path:
        return ""
    nets = list(dict.fromkeys(s["net"].partition("$")[0] for s in path if s.get("net") and not s["net"].startswith("$")))
    wire = sum(s["delay"] for s in path if s["type"] == "routing")
    return f"The slowest way takes {sum(s['delay'] for s in path):.1f} ns, {wire:.1f} of them in wires{f', through {in_words(nets[:5])}' if nets else ''}. Put a register in the middle of it."


def _tiles(text: str) -> list[str]:
    """The settings of an iCE40, without comments and names, and without tiles that are all off."""
    out = []
    for block in re.split(r"\n(?=\.)", "\n" + text):
        head, _, rest = block.strip().partition("\n")
        if head.split(" ")[0] not in (".comment", ".sym", ".warmboot", ".nosleep", "") and "1" in rest:
            out.append(f"{head}\n{''.join(rest.split())}")
    return sorted(out)


@rule("C01", "Not built for its FPGA", "chip")
def built(ctx):
    """A chip that goes into an FPGA has to fit it, keep up with its clocks there, and still pass its test as the FPGA's cells."""
    from .chips import chips
    if ctx.design.root is None:
        return
    for name, c in chips(ctx.data).items():
        if "fpga" not in c:
            continue
        r = outside.latest(ctx.design.root, KIND, name)
        now, why = outside.state(ctx.design.root, r, basis(ctx.data, name))
        if now == outside.FAIL:
            for f in r["findings"]:
                if f["severity"] == "error":
                    yield found(f"{name}: {f['message']}", "Change its code or its clock, and build it again.", title="Fails in its FPGA", chips=[name], **{k: f[k] for k in ("measured", "limit", "unit", "kind") if k in f})
        elif now != outside.PASS:
            yield found(f"The build of {name} for {c['fpga']['part']} is {now}. {why}", "Build it with atlas_fpga.", kind=now, chips=[name])


def bitstream(root, r: dict) -> Path | None:
    return next((outside.folder_of(root, r) / f for f in r["files"] if f in ("chip.bin", "chip.bit")), None)
