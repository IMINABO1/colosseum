"""Chips built for a real FPGA with Yosys and nextpnr. A build that is too slow, doesn't fit, has no pins or no longer passes its test has to say so and make no bitstream."""
import copy
import json
import tempfile
import time
from pathlib import Path

from test_chips import COUNTER, TEST, refused

from atlas import outside
from atlas.doc import Design
from atlas.elec import chips, circuit, fpga, verilog  # noqa: F401
from atlas.rules import check

STICK = {"clk": "21", "rst_n": "112", "en": "113", "q0": "99", "q1": "98", "q2": "97", "q3": "96"}
BALLS = dict(zip(STICK, ("G2", "R1", "T1", "B2", "C2", "C1", "D2")))
WIDE = """module wide(input clk, input rst_n, input [7:0] a, output reg [7:0] q);
reg [15:0] x, y; reg [7:0] r;
always @(posedge clk or negedge rst_n) if (!rst_n) begin x <= 0; y <= 1; r <= 0; q <= 0; end
else begin r <= a; x <= {x[7:0], r}; y <= x * y + 16'd77; q <= (y * x) >> 8; end
endmodule
"""


def made(code=COUNTER, test=TEST, name="counter", part="iCE40HX1K-TQ144", pins=STICK, mhz=None, **more):
    d = Design(Path(tempfile.mkdtemp()))
    d.apply([{"do": "design_chip", "name": name, "verilog": code, "test": test}, {"do": "set_fpga", "name": name, "part": part, "pins": pins, "mhz": mhz or {"clk": 100}, **more}])
    return d


def c01(d):
    return [f for f in check(d, ["chip"]).findings if f.rule == "C01"]


def test_verilog_becomes_a_bitstream():
    d = made()
    assert [f.where.get("kind") or f.message for f in c01(d)] and "unmeasured" in c01(d)[0].message
    r = fpga.build(d, "counter")
    assert r["verdict"] == outside.PASS, outside.words(r)
    m = r["metrics"]
    assert m["clk MHz"] > 100 and m["checks_passed_after"] == 3 and m["ICESTORM_LC used"].endswith("of 1280"), m
    bits = fpga.bitstream(d.root, r).read_bytes()
    assert bits[bits.index(b"\x7e"):][:4] == b"\x7e\xaa\x99\x7e" and len(bits) == 32220       # how every iCE40 bitstream starts, and the size of an HX1K's
    assert not c01(d)
    d.apply({"do": "design_chip", "name": "counter", "verilog": COUNTER.replace("q + 1", "q + 2"), "test": TEST.replace("q=4", "q=8")})
    assert d.data["circuit"]["devices"]["counter"]["chip"]["fpga"]["pins"] == STICK, "the pins stay when the code changes"
    assert "stale" in c01(d)[0].message


def test_an_ecp5_too():
    d = made(part="LFE5U-25F-6BG381C", pins=BALLS)
    r = fpga.build(d, "counter")
    assert r["verdict"] == outside.PASS and r["metrics"]["checks_passed_after"] == 3, outside.words(r)
    assert b"LFE5U-25F" in fpga.bitstream(d.root, r).read_bytes()[:200]


def test_too_slow_is_a_failure_with_the_slowest_way():
    pins = {p: str(k) for p, k in zip(["clk", "rst_n", *(f"a{i}" for i in range(8)), *(f"q{i}" for i in range(8))], ("35", "10", "11", "12", "13", "18", "19", "20", "21", "23", "25", "26", "27", "28", "31", "32", "34", "36"))}
    d = made(WIDE, "clock clk 1 MHz\nrst_n=0 a=0\nwait 2\ncheck q=0\n", "wide", "iCE40UP5K-SG48", pins, {"clk": 150})
    r = fpga.build(d, "wide")
    assert r["verdict"] == outside.FAIL and "ns" in r["findings"][0]["message"], outside.words(r)
    assert fpga.bitstream(d.root, r) is None and "No bitstream" in r["notes"][-1]
    f = c01(d)
    assert f[0].title == "Fails in its FPGA" and f[0].limit == 150 and f[0].measured < 150


def test_no_build_without_every_pin_or_with_a_failing_test():
    d = made(pins={k: v for k, v in STICK.items() if k != "q3"})
    refused(lambda: fpga.build(d, "counter"), "q3", "could damage")
    assert outside.latest(d.root, fpga.KIND, "counter")["verdict"] == outside.BLOCKED
    refused(lambda: fpga.build(made(test=TEST.replace("q=4", "q=5")), "counter"), "fails its own test")
    refused(lambda: fpga.build(made(pins=STICK | {"q3": "500"}), "counter"), "nextpnr")


def test_cells_that_do_something_else_are_caught():
    """Swap two outputs behind the tools' back, as a wrong synthesis would."""
    d = made()
    real = outside.Work.read

    def read(self, name):
        got = real(self, name)
        if name == "cells.json":
            p = self.folder / "cells.v"
            p.write_text(p.read_text().replace(".Q(q[2])", ".Q(q[9])").replace(".Q(q[1])", ".Q(q[2])").replace(".Q(q[9])", ".Q(q[1])"))
        return got

    outside.Work.read = read
    try:
        r = fpga.build(d, "counter")
    finally:
        outside.Work.read = real
    assert r["verdict"] == outside.FAIL and "as the FPGA's cells" in r["findings"][0]["message"], outside.words(r)


def test_refuses_what_it_cannot_build_for():
    d = made()
    before = copy.deepcopy(d.data)
    for words, more in (("isn't a part", {"part": "XC7A35T"}), ("isn't a package", {"part": "LFE5U-25F-6BG999C"}), ("no pin", {"pins": {"zz": "1"}}), ("given twice", {"pins": {"clk": "21", "en": "21"}}), ("no clock", {"mhz": {"en": 5}}), ("how fast", {"mhz": {}}), ("can't be a pin", {"pins": {"clk": "21\nset_io x 5"}})):
        refused(lambda: d.apply({"do": "set_fpga", "name": "counter", "part": "iCE40HX1K-TQ144", **more}), words)
    assert json.dumps(d.data["circuit"]) == json.dumps(before["circuit"])
    d.apply({"do": "set_fpga", "name": "counter", "part": ""})
    assert not c01(d)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print("ok", name, round(time.time() - t, 1), "s")
