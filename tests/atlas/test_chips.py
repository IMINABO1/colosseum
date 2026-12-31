"""Chips written in Verilog: reading them, testing them alone, and running them inside a circuit."""
import asyncio
import os
import random
import tempfile
from pathlib import Path

import atlas  # noqa: F401
from atlas import export
from atlas.doc import CommandError, Design
from atlas.draw.scope import draw
from atlas.elec import chip_test, chips, circuit, footprints, spice, verilog
from atlas.elec.logic import chip, pack
from atlas.rules import check

COUNTER = chips.START.format(name="counter")
TEST = "clock clk 1 MHz\nrst_n=0 en=1\nwait 2\ncheck q=0\nrst_n=1\nwait 20\ncheck q=4\nen=0\nwait 3\ncheck q=4\n"


def refused(fn, *words):
    try:
        fn()
    except CommandError as e:
        assert all(w in str(e) for w in words), str(e)
        return
    raise AssertionError(f"not refused: {words}")


def tested(source, test):
    b = verilog.build(source)
    return chip_test.run({"gates": b.gates, "ports": b.ports, "clocks": b.clocks, "test": test}, b.top)


def with_chip(test=TEST):
    d = Design(Path(tempfile.mkdtemp()))
    d.apply({"do": "design_chip", "name": "counter", "verilog": COUNTER, "test": test})
    return d


def in_circuit(test=TEST):
    d = with_chip(test)
    d.apply([{"do": "add_symbol", "type": "counter", "at": [0, 0], "ref": "U1"}, {"do": "add_symbol", "type": "SUPPLY", "at": [-20, 0], "ref": "P1", "props": {"volts": 3.3}},
             {"do": "add_symbol", "type": "SUPPLY", "at": [-20, 20], "ref": "CK", "props": {"volts": 3.3}},
             *({"do": "connect", "a": a, "b": b} for a, b in (("P1.+", "U1.VCC"), ("P1.-", "U1.GND"), ("CK.+", "U1.clk"), ("CK.-", "P1.-"), ("U1.rst_n", "P1.+"), ("U1.en", "P1.+")))])
    return d


def test_reads_verilog():
    b = verilog.build(COUNTER)
    assert b.top == "counter" and b.clocks == ["clk"] and b.resets == {"rst_n": 0}, b
    assert dict((n, (w, list(p))) for n, w, p in b.ports)["q"] == ("output", ["q0", "q1", "q2", "q3"])
    n = chip(b.gates)
    assert len(n.flops) == 4 and pack(n) == b.gates


def test_refuses_what_it_cannot_make():
    one = "module a(input x, output y); {} endmodule"
    refused(lambda: verilog.build("module a(input x,\n output y);\n assign y = x &;\nendmodule"), "line 3")
    for body in ("assign y = x ? 1'b1 : 1'bz;", "wire w; assign w = ~(w & x); assign y = w;", "nothing u(x); assign y = x;", '`include "c:/secret.v"\nassign y = x;', 'reg [7:0] m [0:3]; initial $readmemh("c:/secret.txt", m); assign y = m[x][0];'):
        refused(lambda: verilog.build(one.format(body)))
    refused(lambda: verilog.build("hello"))
    refused(lambda: verilog.build("module a(input x, inout y); assign y = x ? 1'b0 : 1'bz; endmodule"))


def test_adds_every_number():
    lines = [f"a={a} b={b}\nwait 1\ncheck s={a + b}" for a in range(16) for b in range(16)]
    r = tested("module add(input [3:0] a, input [3:0] b, output [4:0] s); assign s = a + b; endmodule", "\n".join(lines))
    assert r["checks"] == 256 and not r["wrong"], r["over"]


def test_multiplies():
    src = "module big(input clk, input rst, input [15:0] a, output reg [15:0] q); always @(posedge clk) if (rst) q <= 0; else q <= q * a + a; endmodule"
    q = 0
    for _ in range(200):
        q = (q * 3 + 3) % 65536
    r = tested(src, f"rst=1 a=3\nwait 1\nrst=0\nwait 200\ncheck q={q}")
    assert not r["wrong"], r["over"]


def test_memory_and_shifting_match_a_model():
    """A small processor-like block against the same thing in Python, with random inputs."""
    src = """module m(input clk, input rst, input we, input [1:0] at, input [7:0] d, output reg [7:0] acc, output [7:0] now);
      reg [7:0] store [0:3];
      assign now = store[at];
      always @(posedge clk) begin
        if (we) store[at] <= d;
        if (rst) acc <= 8'h5A; else acc <= {acc[6:0], acc[7]} ^ (we ? d : store[at]);
      end
    endmodule"""
    go, store, acc, lines = random.Random(7), [0] * 4, 0, ["rst=1 we=1"]
    for k in range(4):
        lines.append(f"at={k} d={k * 3}\nwait 1")
        store[k], acc = k * 3, 0x5A
    lines.append("rst=0")
    for _ in range(80):
        we, at, d = go.randrange(2), go.randrange(4), go.randrange(256)
        acc = ((acc << 1 | acc >> 7) & 255) ^ (d if we else store[at])
        if we:
            store[at] = d
        lines.append(f"we={we} at={at} d={d}\nwait 1\ncheck acc={acc} now={store[at]}")
    r = tested(src, "\n".join(lines))
    assert r["checks"] == 160 and not r["wrong"], r["over"][:3]


def test_registers_start_unknown():
    r = tested(COUNTER, "rst_n=1 en=1\nwait 3\ncheck q=3")
    assert r["wrong"] and "unknown" in r["over"][0], r["over"]
    q = next(t for t in r["traces"] if t["name"].startswith("q"))
    assert q["y"][-1] is None


def test_a_wrong_test_line_says_why():
    b = verilog.build(COUNTER)
    for line in ("wait x", "q=1", "rst_n=2", "foo", "check", "clk=1", "wait 99999999", "check nope=1", "check q=16"):
        refused(lambda: chip_test.parse("en=0\n" + line, b.ports, b.clocks), "ine 2")
    big = "module big(input clk, input rst, input [31:0] a, output reg [31:0] q); always @(posedge clk) if (rst) q <= 0; else q <= q * a + a; endmodule"
    refused(lambda: tested(big, "wait 19000"), "too long")


def test_chip_runs_in_a_circuit():
    d = in_circuit()
    assert [f.rule for f in check(d, ("elec",)).findings if f.severity == "error"] == []
    if spice.ngspice() is None:
        print("skipped: ngspice isn't here")
        return
    def edges(start):
        got = spice.over_time(circuit.Circuit(d.data), 20e-6, ["U1.clk", "U1.q0", "U1.q3"], start, {"CK": {"wave": "square", "hz": 1e6, "low": 0, "high": 3.3}})
        return [[x for v, w, x in zip(t["y"], t["y"][1:], t["x"][1:]) if (v > 1.65) != (w > 1.65)] for t in got["traces"]]

    clk, q0, q3 = edges("settled")
    assert len(clk) == 40 and len(q0) == 20 and len(q3) == 2, (clk, q0, q3)
    assert abs(q3[0] - 7e-6) < 1e-7 and abs(q3[1] - 15e-6) < 1e-7, q3
    assert min(edges("off")[1]) > 4e-6      # its supply takes a while to come up


def test_a_failing_chip_is_a_problem():
    bad = with_chip(TEST.replace("check q=4\nen", "check q=5\nen"))
    assert [f for f in check(bad, ("chip",)).findings if f.rule == "E22"]
    assert not [f for f in check(with_chip(), ("chip",)).findings if f.rule == "E22"]


def test_changing_and_deleting():
    d = in_circuit()
    refused(lambda: d.apply({"do": "delete_chip", "name": "counter"}), "U1")
    refused(lambda: d.apply({"do": "design_chip", "name": "R", "verilog": COUNTER}), "another name")
    d.apply({"do": "design_chip", "name": "counter", "verilog": COUNTER.replace("q + 1", "q - 1")})
    assert chips.chips(d.data)["counter"]["test"] == TEST and chips.test(d.data, "counter")["wrong"]
    d.undo()
    assert not chips.test(d.data, "counter")["wrong"]
    assert Design(d.root).data["circuit"]["devices"]["counter"]["chip"]["verilog"] == COUNTER


def test_every_size_has_a_package():
    for pins in range(3, 63):
        _, package = chips._pins([["a", "input", [f"a{k}" for k in range(pins - 1)]], ["y", "output", ["y"]]])
        assert len(footprints.footprint(package).pads) >= pins + 2, (pins, package)


def test_files_and_picture():
    d, out = with_chip(), Path(tempfile.mkdtemp())
    names = {p.name for p in export.chip_files(d, out)}
    assert names == {"counter.v", "counter-test.txt", "counter-expected.csv"}, names
    rows = (out / "counter-expected.csv").read_text().split()
    assert rows[0] == "clock,rst_n,en,q" and rows[2] == "2,0,1,0" and rows[22] == "22,1,1,4", rows
    assert draw(chips.test(d.data, "counter"), "x").box()


def test_the_assistant_can_make_one():
    os.environ["ATLAS_PROJECT"] = tempfile.mkdtemp()
    from atlas.agent import server
    server.ROOT = Path(os.environ["ATLAS_PROJECT"])
    Design(server.ROOT)
    say = lambda **k: asyncio.run(server.mcp.call_tool("atlas_chip", k)).content
    text = say(name="counter", verilog=COUNTER, test=TEST)[-1].text
    assert "3 checks passed" in text and "4 bits of memory" in text, text
    text = say(name="counter", test=TEST.replace("q=4", "q=6"))[-1].text
    assert "Failed: " in text and "not 6" in text, text


test_chip_runs_in_a_circuit.skip = spice.ngspice() is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
