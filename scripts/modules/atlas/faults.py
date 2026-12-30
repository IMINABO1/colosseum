"""What a design does when something goes wrong: the same simulation again, each time with one thing broken."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import bound, goals, runs
from .doc import CommandError, Design, get, real
from .elec import cells, programs, spice
from .elec.circuit import Circuit
from .elec.firmware import pins_file
from .elec.library import in_words, props_of
from .mech import motion, moves, wired

KINDS = ("power", "wires", "motors")
WAYS = {"open": "a wire, a pin or a part that comes loose", "short": "a part, or two points, that touch", "dip": "a battery or supply that sags", "weak": "a battery or supply with a bad contact", "stuck": "a motor or joint that seizes"}
KEEP_IN = "faults"      # under .atlas, so that they don't push the person's own simulations out


def home(root) -> Path:
    return Path(root) / ".atlas" / KEEP_IN


# ---- one fault

def _source(ckt, ref) -> tuple[float, float] | None:
    """The volts and ohms of a supply, or None if it isn't one."""
    dev = ckt.devices.get(ref)
    pr = ckt.symbols[ref]["props"] if dev else {}
    if dev and (pack := cells.pack(props_of(dev, ckt.symbols[ref]))):
        return pack.at(pack.charge)
    return (float(pr["volts"]), float(pr.get("r_internal", 0))) if dev and any(m[0] == "V" for m in dev.model) and "volts" in pr else None


STRAY = 5e7     # ohms to ground at a loose end. An open switch leaks a little, which alone would carry a signal on to an input that draws nothing


def _cut(data: dict, ckt: Circuit, wires: list[tuple[str, str]], n: str):
    """Put a switch in the way at these ends of wires."""
    c = data["circuit"]
    if ground := next((p for p in ckt.net_of if (pin := ckt.pin(p)) and pin.type == "ground"), None):
        for k in (1, 2):
            c["symbols"][f"{n}S{k}"] = {"type": "R", "at": [0, 0], "rot": 0, "mirror": False, "props": {"ohms": STRAY}}
            c["wires"] |= {f"{n}S{k}_a": {"from": f"{n}S{k}.1", "to": f"{n}.{k}"}, f"{n}S{k}_b": {"from": f"{n}S{k}.2", "to": ground}}
    inner = {c["wires"][w][end] for w, end in wires}
    c["symbols"][n] = {"type": "SWITCH", "at": [0, 0], "rot": 0, "mirror": False, "props": {"closed": True}}
    for w, end in wires:
        c["wires"][w][end] = f"{n}.2"
    for k, p in enumerate(sorted(inner)):
        c["wires"][f"{n}_{k}"] = {"from": f"{n}.1", "to": p}


def broken(data: dict, fault: dict, seconds: float, drive: dict | None = None) -> tuple[dict, dict, dict, str]:
    """The design with one thing wrong, what is driven to bring it on, the joints that jam, and what it is in words."""
    ways = [k for k in fault if k in WAYS]
    if len(ways) != 1 or set(fault) - {*WAYS, "from", "to", "volts", "ohms"}:
        raise CommandError('a fault has one of ' + ", ".join(f'"{k}" ({v})' for k, v in WAYS.items()) + ', and "from" and "to" in seconds, such as {"open": "M1.+", "from": 0.2}')
    way, what = ways[0], fault[ways[0]]
    a = real(fault.get("from", seconds * .3), "from", least=0, most=seconds)
    b = real(fault["to"], "to", over=a) if fault.get("to") is not None else None
    data, drive, jam = copy.deepcopy(data), copy.deepcopy(drive or {}), {}
    c, ckt, n = data["circuit"], Circuit(data), "FAULT1"
    for ref in data.get("code", {}):
        if ref in ckt.devices and ckt.devices[ref]:
            data["code"][ref]["pins"] = pins_file(ckt, ref)      # it was compiled before anything broke
    when = f" at {a:.4g} s" if b is None else f" from {a:.4g} to {b:.4g} s"

    def two(ref):
        pins = [p for p in (f"{ref}.{q.name}" for q in ckt.devices[ref].pins)]
        if len(pins) != 2:
            raise CommandError(f"{ref} has {len(pins)} pins; name the one that comes loose or the two that touch, such as {ref}.{ckt.devices[ref].pins[0].name}")
        return pins

    if way == "open":
        if what in c["wires"]:
            ends, words = [(what, "to")], f"wire {what} ({c['wires'][what]['from']} to {c['wires'][what]['to']}) breaks"
        else:
            pin = what if "." in str(what) else two(get(c["symbols"], what, "symbol") and what)[0]
            ends = [(w, end) for w, x in c["wires"].items() for end in ("from", "to") if x[end] == pin]
            if not ends:
                raise CommandError(f"nothing is wired to {pin}")
            words = f"{what} comes loose"
        _cut(data, ckt, ends, n)
        drive[n] = ([[0, "closed"]] if a > 0 else []) + [[a, "open"]] + ([[b, "closed"]] if b is not None else [])
    elif way == "short":
        pair = what if isinstance(what, (list, tuple)) else two(get(c["symbols"], what, "symbol") and what)
        if len(pair) != 2:
            raise CommandError("short takes a part with two pins, or two pins or nets")
        ends = []
        for p in pair:
            if p in ckt.nets:
                p = next(iter(ckt.nets[p]))
            elif p not in ckt.net_of:
                raise CommandError(f"there is no pin or net {p!r}")
            ends.append(p)
        c["symbols"][n] = {"type": "SWITCH", "at": [0, 0], "rot": 0, "mirror": False, "props": {"closed": False}}
        c["wires"] |= {f"{n}_a": {"from": f"{n}.1", "to": ends[0]}, f"{n}_b": {"from": f"{n}.2", "to": ends[1]}}
        drive[n] = ([[0, "open"]] if a > 0 else []) + [[a, "closed"]] + ([[b, "open"]] if b is not None else [])
        words = f"{what} is short-circuited" if isinstance(what, str) else f"{pair[0]} touches {pair[1]}"
    elif way in ("dip", "weak"):
        get(c["symbols"], what, "symbol")
        if (now := _source(ckt, what)) is None:
            raise CommandError(f"{what} isn't a battery or a supply")
        if way == "weak":
            ohm = real(fault.get("ohms", max(now[1] * 10, .1 * now[0])), "ohms", over=0)
            c["symbols"][what]["props"]["r_internal"] = ohm
            words, when = f"{what} has a bad contact of {ohm:.3g} Ω", ""
        else:
            low = real(fault.get("volts", now[0] / 2), "volts")
            if isinstance(drive.get(what), dict):
                raise CommandError(f"{what} is driven with a signal, so it can't dip as well")
            steps = [[float(t), float(v)] for t, v in drive.get(what) or [[0, now[0]]]]
            if steps[0][0] > 0:
                steps.insert(0, [0, now[0]])
            back = [v for t, v in steps if b is not None and t <= b][-1:]
            drive[what] = [s for s in steps if s[0] < a] + [[a, low]] + ([[b, back[0]]] if b is not None else []) + [s for s in steps if b is not None and s[0] > b]
            words = f"{what} falls to {low:.4g} V"
    else:
        tied = {ref: j for j, ref, _ in wired.links(data) if wired.kind_of(ckt.devices.get(ref)) in ("MOTOR", "SERVO")}
        if what in tied or what in data["assembly"]["joints"]:
            jam = {tied.get(what, what): [a, b if b is not None else 1e9]}
            words = f"{what} seizes"
        else:
            get(c["symbols"], what, "symbol")
            if wired.kind_of(ckt.devices[what]) != "MOTOR":
                raise CommandError(f"{what} is neither a motor nor a joint")
            c["symbols"][what]["props"]["stall"] = True
            words, when = f"{what} can't turn", " from the start"
    return data, drive, jam, words + when


# ---- the usual ones

def usual(data: dict, seconds: float, kinds=KINDS, most: int = 24) -> tuple[list[dict], str]:
    """What tends to go wrong in real life, for this design, and what was left out."""
    if bad := set(kinds) - set(KINDS):
        raise CommandError(f"kinds are {', '.join(KINDS)}, not {', '.join(sorted(bad))}")
    ckt, out = Circuit(data), []
    a = seconds * .3
    if "power" in kinds:
        for ref in ckt.symbols:
            if now := _source(ckt, ref):
                out += [{"dip": ref, "volts": round(now[0] * .6, 3), "from": a, "to": a + min(.02, seconds * .2)}, {"dip": ref, "volts": 0, "from": a, "to": a + min(.2, seconds * .3)}, {"weak": ref}]
    if "motors" in kinds:
        tied = [j for j, ref, _ in wired.links(data) if wired.kind_of(ckt.devices.get(ref)) in ("MOTOR", "SERVO")]
        out += [{"stuck": x, "from": a} for x in [*dict.fromkeys(tied), *(r for r in ckt.symbols if wired.kind_of(ckt.devices[r]) == "MOTOR" and not any(r == q for _, q, _ in wired.links(data)))]]
    if "wires" in kinds:
        flat, seen, loose = data["pcb"].get("placement", {}), set(), []
        for ref in sorted(ckt.symbols, key=lambda r: r in flat):
            if ckt.devices[ref] is None or _source(ckt, ref):
                continue
            for p in ckt.devices[ref].pins:
                net = ckt.net_of.get(f"{ref}.{p.name}")
                at = net if net and len(ckt.nets[net]) == 2 else f"{ref}.{p.name}"      # between two pins it is the same wire
                if net and len(ckt.nets[net]) > 1 and at not in seen and any(f"{ref}.{p.name}" in (w["from"], w["to"]) for w in data["circuit"]["wires"].values()):
                    seen.add(at)
                    loose.append({"open": f"{ref}.{p.name}", "from": a})
        room = max(most - len(out), 0)
        left = loose[room:]
        out += loose[:room]
        if left:
            return out[:most], f"{len(left)} more wires weren't tried: {in_words([f['open'] for f in left[:12]])}{' and others' if len(left) > 12 else ''}. Name them in faults to try them."
    return out[:most], "" if len(out) <= most else f"{len(out) - most} more faults weren't tried."


# ---- trying them

def simulate(root: str, data: dict, kind: str, ask: dict, jam: dict) -> dict:
    d = Design.from_data(data)
    if kind == "motion":
        result = motion.simulate(d.data, d.params, **ask, jam=jam)
        return {"run": runs.keep(root, d.data, result, ask), "over": result["over"], "notes": result["notes"], "told": programs.told(result, 3), "broke": [e["part"] for e in result["events"] if e["what"] == "breaks"]}
    result = spice.over_time(Circuit(d.data), ask["seconds"], ask.get("show"), ask.get("start", "off"), ask.get("drive"))
    return {"run": runs.keep(root, d.data, result), "over": result["over"], "notes": result["notes"], "told": programs.told(result, 3), "broke": []}


def aside(module: str, job: dict, python: str) -> dict:
    """Run a module of Atlas in a program of its own. It reads the job, and its last line is the answer."""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "PYTHONIOENCODING": "utf-8", "OPENBLAS_NUM_THREADS": "2"}
    with bound.to_me(subprocess.Popen([python, "-m", module], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))) as p:
        try:
            out, wrong = p.communicate(json.dumps(job))
        except BaseException:
            p.kill()
            raise
    try:
        return json.loads(out.splitlines()[-1])
    except (IndexError, ValueError):
        return {"refused": f"the simulation stopped by itself. {(wrong.strip().splitlines() or [''])[-1]}"}


def test(root, data: dict, params: dict, ask: dict, faults: list[dict] | None = None, movement: bool = False, kinds=KINDS, expect=(), most: int = 24, processes: int | None = None, python: str | None = None) -> dict:
    """Simulate the design as it is, and again with each fault. ask is as for spice.over_time or motion.simulate.
    Each row says which goals still hold, and what went wrong that doesn't in the design as it is."""
    kind, left = "motion" if movement else "time", ""
    seconds = real(ask.get("seconds") or 3, "seconds", over=0)
    ask = {**ask, "seconds": seconds}
    if not faults:
        faults, left = usual(data, seconds, kinds, most)
        if not faults:
            raise CommandError("this design has no supply, motor or wire that could fail; name what to break in faults")
    where, inputs = home(root), "inputs" if movement else "drive"
    where.mkdir(parents=True, exist_ok=True)
    jobs, names = [dict(root=str(where), data=data, kind=kind, ask=ask, jam={})], ["as it is"]
    for f in faults:
        bad, drive, jam, words = broken(data, f, seconds, ask.get(inputs))
        if movement and not motion.wanted(data):
            if not jam:
                raise CommandError(f"{words}: no joint or sensor is tied to the circuit, so that changes nothing about how it moves. Use wire_joint, or leave out the movement")
            drive = {}
        jobs.append(dict(root=str(where), data=bad, kind=kind, ask={**ask, inputs: drive}, jam=jam))
        names.append(words)
    if (cut := len(jobs) - runs.KEEP) > 0:
        raise CommandError(f"that is {len(jobs) - 1} faults; {runs.KEEP - 1} can be kept at a time, so leave out {cut}")
    programs.loaded(Circuit(data))      # once, so that they don't all compile the same program, or all ask whether it may run
    with ThreadPoolExecutor(processes or max(1, min(4, (os.cpu_count() or 4) // 3))) as pool:
        got = list(pool.map(lambda j: aside("atlas.faults", j, python or sys.executable), jobs))
    if "refused" in got[0]:
        raise CommandError(got[0]["refused"])
    want = goals.about(root, data, kind, ask) | {e: "" for e in expect}
    bare = lambda s: re.sub(r"[\d.,]+", "#", s)
    plain, rows = {bare(s) for s in [*got[0]["over"], *got[0]["notes"]]}, []
    for name, r in zip(names, got):
        if "refused" in r:
            rows.append({"what": name, "refused": r["refused"]})
            continue
        judged = [(id, e, *goals.judge(where, r["run"], e, params)) for e, id in want.items()]
        first = r is got[0]
        rows.append({"what": name, "run": r["run"], "goals": judged, "trouble": [s for s in [*r["over"], *r["notes"]] if (s in r["over"] if first else bare(s) not in plain)],
                     "broke": sorted(set(r["broke"]) - (set() if first else set(got[0]["broke"]))), "told": r["told"]})
    return {"rows": rows, "left": left}


def words(got: dict) -> list[str]:
    out = []
    for r in got["rows"]:
        if "refused" in r:
            out.append(f"{r['what']}: couldn't be simulated. {r['refused']}")
            continue
        missed = [f"{id or e} NOT MET ({said})" for id, e, ok, said in r["goals"] if ok is False]
        vague = [f"{id or e} unclear ({said})" for id, e, ok, said in r["goals"] if ok is None]
        parts = [*missed, *vague, *([f"{in_words(r['broke'])} broke"] if r["broke"] else []), *r["trouble"][:4], *([f"and {len(r['trouble']) - 4} more like that"] if len(r["trouble"]) > 4 else [])]
        fine = f"all {len(r['goals'])} goals met" if len(r["goals"]) > 1 else "its goal is met" if r["goals"] else "nothing new goes wrong"
        out.append(f"Run {r['run']}, {r['what']}: {'; '.join(parts) if parts else fine}")
    if not any(r.get("goals") for r in got["rows"]):
        out.append("No goal is about this simulation, so only broken limits are reported. Add goals, or give expect, to say what still has to work.")
    return [*out, *([got["left"]] if got["left"] else [])]


def main():
    job = json.load(sys.stdin)
    try:
        said = simulate(job["root"], job["data"], job["kind"], job["ask"], job["jam"])
    except CommandError as e:
        said = {"refused": str(e)}
    print(json.dumps(said, default=float), flush=True)


if __name__ == "__main__":
    main()
