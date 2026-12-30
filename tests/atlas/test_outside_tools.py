"""What the assistant is told by the programs from outside: the answer, whether it still counts, and never a pass that nobody measured."""
import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from test_chips import COUNTER, TEST
from test_fpga import STICK
from test_signals import link

from atlas.agent import server
from atlas.doc import Design
from atlas.elec import signals
from atlas.rules import Context


def said(tool, d=None, **k):
    if d is not None:
        server.ROOT = d.root
    return "\n".join(c.text for c in asyncio.run(server.mcp.call_tool(tool, k)).content if hasattr(c, "text"))


def refused(tool, words, d=None, **k):
    try:
        got = said(tool, d, **k)
    except Exception as e:
        got = str(e)
        assert words in got, got
    else:
        raise AssertionError(f"it was taken: {got}")


def on_disk(data):
    d = Design(Path(tempfile.mkdtemp()))
    d.replace(lambda _: data, "you", "")
    return d


def test_the_width_for_an_impedance():
    d = on_disk(link().data)
    ctx = Context(d)
    got = signals.width_on(ctx.board, 50)
    assert abs(got["ohms"] - 50) < 1.5 and got["layer"] == "top", got
    pair = signals.width_on(ctx.board, 90, gap=.2)
    assert abs(pair["ohms"] - 90) < 3 and pair["gap_mm"] == .2, pair
    assert json.loads(said("atlas_signals", d, ohms=50))["width"] == got
    refused("atlas_signals", "no layer", d, ohms=50, layer="in7")
    refused("atlas_signals", "no width", d, ohms=500)


def test_without_a_plane_there_is_no_answer():
    d = on_disk(link().data)
    d.apply({"do": "set_board", "pours": []})
    refused("atlas_signals", "no fixed impedance", d, ohms=50)


def test_a_supply_nobody_can_measure_says_so():
    d = on_disk(link().data)
    d.apply([{"do": "clear_tracks"}, {"do": "set_supply", "net": "J1.1", "drop": 1, "volts": 5, "source": "J1.1", "loads": {"J2.1": .1}, "ground": "J1.4"}])
    s = json.loads(said("atlas_signals", d))["supplies"]
    assert len(s) == 1 and "not known" in s[0]["loss"], s


def test_kicads_project_and_a_check_that_was_never_run():
    d = on_disk(link().data)
    path = Path(said("atlas_kicad", d, do="write").partition("project: ")[2])
    assert path.is_file() and path.parent.parent == d.root / "kicad"
    assert "unmeasured" in said("atlas_kicad", d, do="look")
    refused("atlas_kicad", "do is check", d, do="fly")


def test_a_chip_for_an_fpga():
    d = Design(Path(tempfile.mkdtemp()))
    d.apply({"do": "design_chip", "name": "counter", "verilog": COUNTER, "test": TEST})
    refused("atlas_fpga", "set_fpga", d, name="counter")
    refused("atlas_silicon", "set_silicon", d, name="counter")
    d.apply({"do": "set_fpga", "name": "counter", "part": "iCE40HX1K-TQ144", "pins": STICK, "mhz": {"clk": 100}})
    assert "unmeasured" in said("atlas_fpga", d, name="counter", build=False)
    got = said("atlas_fpga", d, name="counter")
    assert "PASS" in got and Path(got.rpartition("Bitstream: ")[2]).is_file(), got
    assert "Stands at: pass" in said("atlas_fpga", d, name="counter", build=False)
    d.apply({"do": "set_fpga", "name": "counter", "part": "iCE40HX1K-TQ144", "mhz": {"clk": 90}})
    assert "Stands at: stale" in said("atlas_fpga", d, name="counter", build=False)


def test_a_program_that_only_checks_knows_the_chip_rules():
    """Rules that load while others run would be missed, or stop the check."""
    d = Design(Path(tempfile.mkdtemp()))
    d.apply([{"do": "design_chip", "name": "counter", "verilog": COUNTER, "test": TEST}, {"do": "set_fpga", "name": "counter", "part": "iCE40HX1K-TQ144", "pins": STICK, "mhz": {"clk": 100}}])
    code = "import sys; from atlas.doc import Design; from atlas.rules import check; print([f.rule for f in check(Design(sys.argv[1])).findings])"
    got = subprocess.run([sys.executable, "-c", code, str(d.root)], capture_output=True, text=True, timeout=120)
    assert "C01" in got.stdout, got.stdout + got.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
