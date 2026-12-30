"""Chips designed inside Atlas: written in Verilog, tested on their own, and used in the circuit like any other part."""
from __future__ import annotations

from ..doc import CommandError, Design, check_id, command, get, real
from . import chip_test, verilog
from .circuit import define_device
from .logic import chip

START = """// A counter that starts over when rst_n is low.
module {name}(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       en,
    output reg  [3:0] q
);
    always @(posedge clk or negedge rst_n)
        if (!rst_n)  q <= 0;
        else if (en) q <= q + 1;
endmodule
"""


def chips(data: dict) -> dict[str, dict]:
    """What the design keeps of each chip, by its name."""
    return {k: v["chip"] for k, v in data["circuit"]["devices"].items() if "chip" in v}


def _package(pins: int) -> str | None:
    n = max(pins + pins % 2, 8)
    return f"DIP-{n}_7.62" if n <= 28 else f"DIP-{n}_15.24" if n <= 64 else None


def _pins(ports) -> tuple[list[dict], str | None]:
    ins = [(x, "input") for _, way, names in ports if way == "input" for x in names]
    outs = [(x, "output") for _, way, names in ports if way == "output" for x in names]
    package = _package(len(ins) + len(outs) + 2)
    last = int(package[4:].partition("_")[0]) if package else len(ins) + len(outs) + 2
    # Ground and supply sit in opposite corners, as on most logic chips.
    free = iter(k for k in range(1, last + 1) if k not in (last // 2, last))
    pins = [{"name": x, "num": str(next(free)), "type": kind, "side": "left" if kind == "input" else "right"} for x, kind in [*ins, *outs]]
    return pins + [{"name": "VCC", "num": str(last), "type": "power_in", "side": "top"}, {"name": "GND", "num": str(last // 2), "type": "ground", "side": "bottom"}], package


@command
def design_chip(d: Design, name: str, verilog: str, test: str | None = None, top: str = "", volts: float | None = None, amps: float | None = None):
    """Make a digital chip from Verilog, or change one. It becomes a device of this design: put it in the circuit with add_symbol and its name as the type. Buses get a pin for each bit: q[3:0] is q0 to q3.
    test: lines such as "clock clk 1 MHz", "rst_n=0 en=1", "wait 2" (clocks), "check q=0". Leave it out to keep the old one. atlas_chip runs it. top: the main module, if there are several.
    volts and amps: its supply and what it draws, 3.3 V and 1 mA if not given. No tri-state or inout pins, no delays (#5) and no reading files."""
    from . import verilog as v
    check_id(name)
    devices = d.data["circuit"]["devices"]
    old = devices.get(name)
    if old and "chip" not in old:
        raise CommandError(f"{name} is already a part of this design; pick another name")
    b = v.build(verilog, top)
    ports = [list(p) for p in b.ports]
    if test is None:
        test = old["chip"]["test"] if old and _fits(old["chip"]["test"], b) else chip_test.example(b.ports, b.clocks, b.resets)
    chip_test.parse(test, b.ports, b.clocks)
    had = old["props"] if old else {}
    volts = real(volts, "volts", over=0, most=20) if volts is not None else had.get("v_max", 3.63) / 1.1
    amps = real(amps, "amps", least=0) if amps is not None else had.get("amps", .001)
    pins, package = _pins(b.ports)
    if old and (old.get("footprint") or "").partition("-")[0] not in ("DIP", ""):
        package = old["footprint"]
    props = {"part": name, "v_min": round(volts * .9, 4), "v_max": round(volts * 1.1, 4), "v_abs_max": round(volts * 1.2, 4), "amps": amps}
    n = chip(b.gates)
    logic = ["LOGIC", "VCC", "GND", n.ins, n.outs, b.gates]
    define_device(d, name, name, pins, props=props, units={"v_min": "V", "v_max": "V", "v_abs_max": "V", "amps": "A"},
                  model=[["LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"], logic], footprint=package)
    devices[name]["category"] = "Chips"
    kept = {k: old["chip"][k] for k in ("fpga", "silicon") if old and k in old["chip"]}
    devices[name]["chip"] = {**kept, "verilog": verilog, "test": test, "top": top, "ports": ports, "clocks": b.clocks, "resets": b.resets, "notes": b.notes}
    return f"{name}: {v.size(n)}"


def _fits(test: str, b) -> bool:
    try:
        chip_test.parse(test, b.ports, b.clocks)
        return True
    except CommandError:
        return False


@command
def set_chip_test(d: Design, name: str, test: str):
    """Change the test of a chip made with design_chip. atlas_chip runs it."""
    c = get(chips(d.data), name, "chip designed here")
    chip_test.parse(test, c["ports"], c["clocks"])
    c["test"] = test


@command
def delete_chip(d: Design, name: str):
    """Remove a chip made with design_chip. It must not be in the circuit any more."""
    get(chips(d.data), name, "chip designed here")
    if used := [ref for ref, s in d.data["circuit"]["symbols"].items() if s["type"] == name]:
        raise CommandError(f"{', '.join(used)} still uses {name}; delete that first")
    del d.data["circuit"]["devices"][name]


def gates(data: dict, name: str) -> str:
    return next(m[5] for m in data["circuit"]["devices"][name]["model"] if m[0] == "LOGIC")


def test(data: dict, name: str) -> dict:
    """Run a chip's own test. The answer has graphs, what failed and what to know."""
    c = get(chips(data), name, "chip designed here")
    return {**chip_test.run({**c, "gates": gates(data, name)}, name), "chip": name}


def facts(data: dict, name: str) -> list[str]:
    c, n = chips(data)[name], chip(gates(data, name))
    deep = verilog.deepest(n)
    way = "Between two clocks" if n.flops else "From an input to an output"
    return [f"{verilog.size(n)}. {way} a signal passes {deep} gate{'s' * (deep != 1)} at most; fewer lets it run faster.", *c["notes"]]


def expected(data: dict, name: str) -> list[list[str]]:
    """What every pin should be at the end of each clock of the test, to compare a real chip with."""
    import bisect
    c, r = chips(data)[name], test(data, name)
    hz = chip_test.parse(c["test"], c["ports"], c["clocks"]).hz
    names = [n for way in ("input", "output") for n, w, _ in c["ports"] if w == way and n not in c["clocks"][:1]]
    by = {t["name"].partition(" ")[0]: t for t in r["traces"]}
    rows = [["clock", *names]]
    for k in range(1, round(r["seconds"] * hz) + 1):
        at = (k - .01) / hz
        rows.append([str(k), *("x" if (v := by[n]["y"][max(bisect.bisect_right(by[n]["x"], at) - 1, 0)]) is None else str(v) for n in names)])
    return rows


from . import fpga, silicon  # noqa: E402,F401
