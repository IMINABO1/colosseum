"""Chips laid out as real silicon with LibreLane in SkyWater's 130 nm process. What passes has to pass every check there is an answer for; what is too fast, broken or changed has to say so.

A layout takes one to two minutes, so the tests that need one run at the same time. Without LibreLane they are skipped, and say so."""
import copy
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from test_chips import COUNTER, TEST, refused

from atlas import export, outside, release
from atlas.doc import CommandError, Design
from atlas.elec import chips, circuit, silicon  # noqa: F401
from atlas.rules import check

GOOD = {"magic__drc_error__count": 0, "route__drc_errors": 0, "design__lvs_error__count": 0, "design__xor_difference__count": 0, "timing__setup__ws": 5.6, "timing__hold__ws": .12, "magic__illegal_overlap__count": 0, "design__power_grid_violation__count": 0,
        "design__critical_disconnected_pin__count": 0, "route__antenna_violation__count": 0}


def made(mhz=100, code=COUNTER, test=TEST, **more):
    d = Design(Path(tempfile.mkdtemp()))
    d.apply([{"do": "design_chip", "name": "counter", "verilog": code, "test": test}, {"do": "set_silicon", "name": "counter", "mhz": mhz, **more}])
    return d


def c02(d):
    return [f for f in check(d, ["chip"]).findings if f.rule == "C02"]


def judged(changes, s=None):
    with outside.Work(Path(tempfile.mkdtemp()), "try", "x", "b") as job:
        job.record["commands"].append(["LibreLane"])
        silicon._judge(job, {k: v for k, v in (GOOD | changes).items() if v is not None}, s or {"mhz": 100, "density": 40}, "")
        return job.end()


def test_each_number_counts():
    assert judged({})["verdict"] == outside.PASS
    for key in silicon.MUST_BE_ZERO:
        assert judged({key: 3})["verdict"] == outside.FAIL, key
        assert judged({key: None})["verdict"] == outside.UNMEASURED, f"{key} is missing and that must not pass"
    for key in ("timing__setup__ws", "timing__hold__ws"):
        assert judged({key: -.1})["verdict"] == outside.FAIL and judged({key: None})["verdict"] == outside.UNMEASURED and judged({key: float("inf")})["verdict"] == outside.UNMEASURED, key
    r = judged({"timing__setup__ws": -2.5})
    assert "80.0 MHz" in r["findings"][0]["message"], r["findings"]
    assert judged({"design__max_slew_violation__count": 2})["verdict"] == outside.PASS and judged({"design__max_slew_violation__count": 2})["findings"][0]["severity"] == "warning"


def test_the_size_follows_the_chip():
    d = made()
    gates = chips.gates(d.data, "counter")
    assert silicon._size({"density": 40}, gates)["DIE_AREA"] == [0, 0, 80, 80]
    assert silicon._size({"density": 40, "die": [200, 100]}, gates)["DIE_AREA"] == [0, 0, 200, 100]


def test_refuses_what_it_cannot_lay_out():
    d = made()
    before = copy.deepcopy(d.data["circuit"])
    for words, more in (("density", {"mhz": 50, "density": 99}), ("die", {"mhz": 50, "die": [10, 10]}), ("mhz", {"mhz": -5})):
        refused(lambda: d.apply({"do": "set_silicon", "name": "counter", **more}), words)
    assert json.dumps(d.data["circuit"]) == json.dumps(before)
    d.apply({"do": "design_chip", "name": "gate", "verilog": "module gate(input a, b, output y); assign y = a & b; endmodule"})
    refused(lambda: d.apply({"do": "set_silicon", "name": "gate", "mhz": 10}), "no clock")
    assert "unmeasured" in c02(d)[0].message
    d.apply({"do": "set_silicon", "name": "counter", "mhz": 0})
    assert not c02(d)


def test_only_cells_without_pins_count_as_empty():
    c = silicon.CELLS
    text = f" {c}__tapvpwrvgnd_1 TAP_0 ();\n {c}__fill_2 FILLER_0_1 ();\n {c}__decap_3 PHY_0 ();\n {c}__buf_2 _1_ (.A(a),\n    .X(b));\n {c}__fill_1 odd (.A(a));\n"
    assert silicon._bare(text) == [f"{c}__fill_2", f"{c}__tapvpwrvgnd_1"]


def wrong_gate_is_noticed(d, netlist):
    """The rerun of the chip's test has to be able to fail."""
    _, yosys, root, _ = silicon.tools()
    assert "nand2_1 " in netlist
    with outside.Work(d.root, "trial", "counter", "") as job:
        job.put("netlist.v", netlist.replace("nand2_1 ", "nor2_1 ", 1))
        silicon._test_cells(job, chips.chips(d.data)["counter"], "counter", root, yosys)
        r = job.end()
    assert r["verdict"] == outside.FAIL and r["findings"][0]["kind"] == "changed", outside.words(r)


def goes_out_with_its_proof(d, r):
    to = release.make(d, "A", "First one", "Ada")
    a = release.about(to)
    assert a["tools"]["LibreLane"]["version"] == r["tools"][0]["version"] and a["tools"]["sky130A process"]["version"] == r["settings"]["process files"] and "Yosys for silicon" in a["tools"], a["tools"]
    assert {"making/counter.gds", f"evidence/outside/{r['id']:05d}-silicon/layout.gds"} <= set(a["files"]), sorted(a["files"])
    (d.root / ".atlas" / outside.FOLDER).rename(d.root / "away")
    assert release.verify(to) == [] and release.judged_again(to) == []
    (d.root / "away").rename(d.root / ".atlas" / outside.FOLDER)


def layout_that_passes():
    d = made()
    r = silicon.build(d, "counter")
    assert r["verdict"] == outside.PASS, silicon.summary(r)
    m = r["metrics"]
    assert m["checks_passed_after"] == 3 and m["setup room ns"] > 0 and m["die um2"] == 6400, m
    raw = (outside.folder_of(d.root, r) / "layout.gds").read_bytes()
    assert raw[:4] == b"\x00\x06\x00\x02" and b"counter" in raw       # how a GDSII file starts
    assert {"layout.gds", "netlist.v", "wires.spef", "metrics.json"} <= set(r["files"]) and not (outside.folder_of(d.root, r) / "runs").exists()
    assert not c02(d)
    wrong_gate_is_noticed(d, (outside.folder_of(d.root, r) / "netlist.v").read_text(encoding="utf-8"))
    goes_out_with_its_proof(d, r)
    with tempfile.TemporaryDirectory() as t:
        files = {f.name: f for f in export.chip_files(d, Path(t))}
        assert files["counter.gds"].read_bytes() == raw and "counter-netlist.v" in files
        d.apply({"do": "set_silicon", "name": "counter", "mhz": 120})
        assert "counter.gds" not in {f.name for f in export.chip_files(d, Path(t))}, "a layout of the chip as it was went out"
    assert "stale" in c02(d)[0].message
    return silicon.summary(r)


def layout_that_is_too_fast():
    d = made(mhz=900)
    r = silicon.build(d, "counter")
    assert r["verdict"] == outside.FAIL and any(f.get("kind") == "setup" and "MHz" in f["message"] for f in r["findings"]), silicon.summary(r)
    assert c02(d)[0].title == "Fails as silicon"
    return silicon.summary(r)


def test_real_layouts():
    with ThreadPoolExecutor(2) as pool:
        for job in [pool.submit(f) for f in (layout_that_passes, layout_that_is_too_fast)]:
            print("  ", job.result().replace("\n", "\n   "))


try:
    silicon.tools()
except CommandError as e:
    test_real_layouts.skip = True
    print("skipped, all that need LibreLane:", e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and not getattr(fn, "skip", False):
            t = time.time()
            fn()
            print("ok", name, round(time.time() - t), "s")
