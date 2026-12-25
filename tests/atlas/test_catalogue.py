"""The wider catalogue, run through ngspice and the steady solver and compared with hand calculations."""
import math
import sys
import time

from test_solve import build, supply, sym, wire
from test_spice import near, value

from atlas.elec import spice
from atlas.elec.circuit import Circuit
from atlas.elec.solve import solve


def run(d, seconds, show, start="off", drive=None):
    return spice.over_time(Circuit(d.data), seconds, show, start, drive)


def dc(d):
    return solve(Circuit(d.data))


def test_555_blinker():
    d = build(supply(9), sym("NE555", "U1"), sym("R", "RA", ohms=10000), sym("R", "RB", ohms=47000), sym("C", "C1", farads=1e-7), wire("PS1.+", "U1.VCC"), wire("PS1.-", "U1.GND"), wire("PS1.+", "U1.RST"),
              wire("PS1.+", "RA.1"), wire("RA.2", "U1.DIS"), wire("U1.DIS", "RB.1"), wire("RB.2", "U1.THR"), wire("U1.THR", "U1.TRIG"), wire("U1.THR", "C1.1"), wire("C1.2", "PS1.-"))
    out, cap = run(d, .08, ["U1.OUT", "C1"])["traces"]
    near(out["hz"], 1.44 / (104000 * 1e-7), .03)
    near(out["duty"], 57 / 104, .03)
    assert abs(cap["max"] - 6) < .15, cap["max"]


def test_555_one_shot():
    d = build(supply(5), sym("NE555", "U1"), sym("R", "RA", ohms=10000), sym("C", "C1", farads=1e-6), sym("SUPPLY", "T", volts=5), wire("PS1.+", "U1.VCC"), wire("PS1.-", "U1.GND"), wire("PS1.+", "U1.RST"),
              wire("PS1.+", "RA.1"), wire("RA.2", "U1.DIS"), wire("U1.DIS", "U1.THR"), wire("U1.THR", "C1.1"), wire("C1.2", "PS1.-"), wire("T.+", "U1.TRIG"), wire("T.-", "PS1.-"))
    out = run(d, .03, "U1.OUT", "settled", {"T": [[0, 5], [.005, 0], [.0051, 5]]})["traces"][0]
    on = [t for t, v in zip(out["x"], out["y"]) if v > 2]
    near(on[-1] - on[0], 1.1 * .01, .03)


def test_mains_transformer_bridge_and_capacitor():
    d = build(sym("MAINS_120", "V1"), sym("TRANSFORMER", "T1", ratio=10), sym("BRIDGE", "BR1"), sym("CP", "C1", farads=1e-3), sym("R", "R1", ohms=100, watts=5), wire("V1.L", "T1.P1"), wire("V1.N", "T1.P2"),
              wire("T1.S1", "BR1.AC1"), wire("T1.S2", "BR1.AC2"), wire("BR1.+", "C1.+"), wire("BR1.-", "C1.-"), wire("C1.+", "R1.1"), wire("C1.-", "R1.2"))
    coil, out = run(d, .25, ["V(T1.S1, T1.S2)", "R1"])["traces"]
    near(coil["max"], 120 * math.sqrt(2) / 10, .04)
    assert 14.0 < out["end"] < 15.6, out["end"]
    late = [v for t, v in zip(out["x"], out["y"]) if t > .2]
    near(max(late) - min(late), .15 / (120 * 1e-3), .3)


def test_centre_tap_halves_are_opposite():
    d = build(sym("SIGNAL", "SG1", volts_peak=10, hertz=1000), sym("TRANSFORMER_CT", "T1", ratio=2, henries=1, ohms_primary=.1), sym("R", "R1", ohms=1e4), sym("R", "R2", ohms=1e4), wire("SG1.+", "T1.P1"), wire("SG1.-", "T1.P2"),
              wire("T1.S1", "R1.1"), wire("T1.CT", "R1.2"), wire("T1.CT", "R2.1"), wire("T1.S2", "R2.2"))
    a, b = run(d, .005, ["R1", "R2"], "settled")["traces"]
    near(a["max"], 5, .02)
    near(value(a, .00425), value(b, .00425), .02)


def test_signal_shapes():
    for wave, rms in (("sine", 1 / math.sqrt(2)), ("square", 1), ("triangle", 1 / math.sqrt(3)), ("sawtooth", 1 / math.sqrt(3))):
        d = build(sym("SIGNAL", "SG1", volts_peak=2, hertz=1000, wave=wave), sym("R", "R1"), wire("SG1.+", "R1.1"), wire("SG1.-", "R1.2"))
        tr = run(d, .01, "R1", "settled")["traces"][0]
        near(tr["rms"], 2 * rms, .01)
        near(tr["hz"], 1000, .01)
    for wave in ("am", "fm", "noise"):
        d = build(sym("SIGNAL", "SG1", volts_peak=2, hertz=10000, wave=wave, mod_hertz=500), sym("R", "R1"), wire("SG1.+", "R1.1"), wire("SG1.-", "R1.2"))
        assert run(d, .004, "R1", "settled")["traces"][0]["max"] > 1.5, wave


def test_pattern_and_three_phase():
    d = build(sym("PATTERN", "CK1", bits="0110", hertz=1000), sym("R", "R1", ohms=1e6), wire("CK1.+", "R1.1"), wire("CK1.-", "R1.2"))
    tr = run(d, .008, "R1", "settled")["traces"][0]
    assert [value(tr, (i + .5) / 1000) > 2.5 for i in range(8)] == [False, True, True, False] * 2
    d = build(sym("THREE_PHASE", "V1"), *(sym("R", f"R{i}", ohms=100) for i in (1, 2, 3)), *(wire(f"V1.L{i}", f"R{i}.1") for i in (1, 2, 3)), wire("R1.2", "R2.2"), wire("R2.2", "R3.2"))
    line, star = run(d, .1, ["V(V1.L1, V1.L2)", "V(R1.2, V1.N)"], "settled")["traces"]
    near(line["rms"], 230 * math.sqrt(3), .01)
    assert abs(star["max"]) < 1, star["max"]


def test_zener_holds_its_voltage_in_both_solvers():
    d = build(supply(12), sym("R", "R1", ohms=470), sym("ZENER_5V1", "D1"), wire("PS1.+", "R1.1"), wire("R1.2", "D1.K"), wire("D1.A", "PS1.-"))
    r = dc(d)
    assert r.converged
    near(r.across("D1.K", "D1.A"), 5.1, .03)
    near(run(d, .001, "V(D1.K, D1.A)", "settled")["traces"][0]["end"], 5.1, .03)


def test_mirrored_transistors_match_their_twins():
    for up, down, load_top in (("PNP", ("E", "B", "C"), 4.7), ("PMOS", ("S", "G", "D"), 5.0)):
        d = build(supply(5), sym(up, "Q1"), sym("R", "RB", ohms=10000), sym("R", "RL", ohms=1000), wire("PS1.+", f"Q1.{down[0]}"), wire(f"Q1.{down[1]}", "RB.1"), wire("RB.2", "PS1.-"), wire(f"Q1.{down[2]}", "RL.1"), wire("RL.2", "PS1.-"))
        r = dc(d)
        assert r.converged and load_top - .1 < r.across("RL.1", "RL.2") <= 5, (up, r.across("RL.1", "RL.2"))
        near(run(d, .001, "RL", "settled")["traces"][0]["end"], r.across("RL.1", "RL.2"), .03)


def test_a_two_way_motor_driver_needs_no_diode_across_the_motor():
    from atlas.rules import check
    said = lambda d: [f.key for f in check(d, ("elec",)).findings if f.rule == "E13"]
    half = lambda n, end: [sym("PMOS", f"P{n}"), sym("NMOS", f"N{n}"), wire(f"P{n}.S", "PS1.+"), wire(f"N{n}.S", "PS1.-"), wire(f"P{n}.G", f"N{n}.G"), wire(f"P{n}.D", f"M1.{end}"), wire(f"N{n}.D", f"M1.{end}")]
    motor = sym("MOTOR", "M1", v_min=1, volts=5, v_max=6)
    assert said(build(supply(5), motor, *half(1, "+"), *half(2, "-"), wire("N1.G", "PS1.-"), wire("N2.G", "PS1.+"))) == []
    assert said(build(supply(5), motor, sym("NMOS", "N1"), wire("M1.+", "PS1.+"), wire("M1.-", "N1.D"), wire("N1.S", "PS1.-"), wire("N1.G", "PS1.+"))) == ["E13:M1"]


def test_jfet_current_source():
    d = build(supply(12), sym("NJFET", "Q1", idss=.006, v_pinch=3), sym("R", "RS", ohms=500), sym("R", "RD", ohms=1000), wire("PS1.+", "RD.1"), wire("RD.2", "Q1.D"), wire("Q1.S", "RS.1"), wire("RS.2", "PS1.-"), wire("Q1.G", "PS1.-"))
    x = .003
    for _ in range(200):
        x = .5 * x + .5 * .006 * (1 - 500 * x / 3) ** 2
    near(dc(d).across("RD.1", "RD.2") / 1000, x, .01)
    near(run(d, .001, "RD", "settled")["traces"][0]["end"] / 1000, x, .01)


def test_relay_opto_scr():
    d = build(supply(5), sym("SWITCH", "SW1"), sym("RELAY", "K1"), sym("SUPPLY", "PS2", volts=12), sym("R", "R1", ohms=100, watts=5), wire("PS1.+", "SW1.1"), wire("SW1.2", "K1.COIL1"), wire("K1.COIL2", "PS1.-"),
              wire("PS2.+", "K1.COM"), wire("K1.NO", "R1.1"), wire("R1.2", "PS2.-"))
    tr = run(d, .08, "R1", "settled", {"SW1": [[0, "open"], [.01, "closed"]]})["traces"][0]
    assert value(tr, .009) < .1 and tr["end"] > 11.9
    d = build(supply(5), sym("OPTO", "U1"), sym("R", "R1", ohms=1000), sym("SUPPLY", "PS2", volts=12), sym("R", "R2", ohms=1000), wire("PS1.+", "R1.1"), wire("R1.2", "U1.A"), wire("U1.K", "PS1.-"), wire("PS2.+", "R2.1"), wire("R2.2", "U1.C"), wire("U1.E", "PS2.-"))
    r = dc(d)
    near(r.across("R2.1", "R2.2"), r.across("R1.1", "R1.2"), .02)
    near(run(d, .001, "R2", "settled")["traces"][0]["end"], r.across("R2.1", "R2.2"), .03)
    d = build(supply(12), sym("SCR", "Q1"), sym("R", "RL", ohms=100, watts=5), sym("SUPPLY", "PG", volts=5), sym("R", "RG", ohms=1000), wire("PS1.+", "RL.1"), wire("RL.2", "Q1.A"), wire("Q1.K", "PS1.-"), wire("PG.+", "RG.1"), wire("RG.2", "Q1.G"), wire("PG.-", "PS1.-"))
    tr = run(d, .01, "RL", "settled", {"PG": [[0, 0], [.002, 5], [.004, 0]]})["traces"][0]
    assert value(tr, .001) < .1 and value(tr, .003) > 10.9 and tr["end"] > 10.9, "stays on after the gate lets go"


def test_triac_dimmer_waits_for_its_trigger():
    d = build(sym("MAINS_120", "V1"), sym("LAMP", "LD1", ohms=150, watts=200), sym("TRIAC", "Q1"), sym("DIAC", "D1"), sym("R", "R1", ohms=47000, watts=1), sym("C", "C1", farads=1e-7, volts_max=400), wire("V1.L", "LD1.1"), wire("LD1.2", "Q1.MT2"),
              wire("Q1.MT1", "V1.N"), wire("Q1.MT2", "R1.1"), wire("R1.2", "C1.1"), wire("C1.2", "Q1.MT1"), wire("C1.1", "D1.1"), wire("D1.2", "Q1.G"))
    tr = run(d, .05, "LD1")["traces"][0]
    assert 40 < tr["rms"] < 115, tr["rms"]


def test_logic_chips():
    d = build(supply(5), sym("CLOCK", "CK1", hertz=1000), sym("74HC161", "U1"), sym("CD4511", "U2"), *(wire("PS1.+", f"U1.{p}") for p in ("VCC", "CLR", "LOAD", "ENP", "ENT")), wire("PS1.-", "U1.GND"), wire("CK1.+", "U1.CLK"), wire("CK1.-", "PS1.-"),
              *(wire(f"U1.Q{p}", f"U2.{p}") for p in "ABCD"), *(wire("PS1.+", f"U2.{p}") for p in ("VCC", "LT", "BI")), wire("PS1.-", "U2.GND"), wire("PS1.-", "U2.LE"))
    q = run(d, .0165, ["U1.QA", "U1.QB", "U1.QC", "U1.QD", "U2.a"])["traces"]
    seen = [sum((value(q[b], (i + .8) / 1000) > 2.5) << b for b in range(4)) for i in range(16)]
    assert all((b - a) % 16 == 1 for a, b in zip(seen, seen[1:])), seen
    for i, n in enumerate(seen):
        if n < 10:
            assert (value(q[4], (i + .8) / 1000) > 2.5) == (n not in (1, 4, 6)), (n, seen)     # the 4511 draws its 6 without the top bar
    near(q[0]["hz"], 500, .02)


def test_gates_agree_in_both_solvers():
    for kind, fn in (("NAND", lambda a, b: not (a and b)), ("XOR", lambda a, b: a != b), ("NOR", lambda a, b: not (a or b))):
        for a in (0, 1):
            for b in (0, 1):
                d = build(supply(5), sym(f"GATE_{kind}", "U1"), wire("PS1.+", "U1.VCC"), wire("PS1.-", "U1.GND"), wire(("PS1.-", "PS1.+")[a], "U1.A"), wire(("PS1.-", "PS1.+")[b], "U1.B"))
                assert (dc(d).across("U1.Y", "U1.GND") > 2.5) == fn(a, b), (kind, a, b)
    d = build(supply(5), sym("GATE_XOR", "U1"), sym("PATTERN", "CK1", bits="0101"), sym("PATTERN", "CK2", bits="0011"), wire("PS1.+", "U1.VCC"), wire("PS1.-", "U1.GND"), wire("CK1.+", "U1.A"), wire("CK2.+", "U1.B"), wire("CK1.-", "PS1.-"), wire("CK2.-", "PS1.-"))
    tr = run(d, .004, "U1.Y")["traces"][0]
    assert [value(tr, (i + .5) / 1000) > 2.5 for i in range(4)] == [False, True, True, False]


def test_schmitt_oscillator_and_flip_flop():
    d = build(supply(5), sym("74HC14", "U1"), sym("R", "R1", ohms=10000), sym("C", "C1", farads=1e-7), sym("DFF", "U2"), wire("PS1.+", "U1.VCC"), wire("PS1.-", "U1.GND"), wire("U1.1Y", "R1.1"), wire("R1.2", "U1.1A"), wire("U1.1A", "C1.1"), wire("C1.2", "PS1.-"),
              wire("PS1.+", "U2.VCC"), wire("PS1.-", "U2.GND"), wire("U1.1Y", "U2.CLK"), wire("U2.NQ", "U2.D"))
    a, b = run(d, .02, ["U1.1Y", "U2.Q"])["traces"]
    near(a["hz"], 1 / (1e-3 * math.log((1 - .38) / (1 - .58) * .58 / .38)), .05)
    near(b["hz"], a["hz"] / 2, .02)


def test_controlled_sources_and_current_source():
    for kind, gain, load in (("VCVS", 3, None), ("VCCS", .002, 1000)):
        d = build(supply(2), sym(kind, "E1", gain=gain), sym("R", "R1", ohms=load or 1000), wire("PS1.+", "E1.IN+"), wire("PS1.-", "E1.IN-"), wire("E1.OUT+", "R1.1"), wire("E1.OUT-", "R1.2"))
        want = 2 * gain * (load or 1)
        near(dc(d).across("R1.1", "R1.2"), want, .01)
        near(run(d, .001, "R1", "settled")["traces"][0]["end"], want, .01)
    d = build(sym("ISOURCE", "I1", amps_out=.02), sym("R", "R1", ohms=100), wire("I1.+", "R1.1"), wire("I1.-", "R1.2"))
    near(dc(d).across("R1.1", "R1.2"), 2, .01)
    near(run(d, .001, "R1", "settled")["traces"][0]["end"], 2, .01)


def test_adjustable_and_step_up_regulators():
    d = build(supply(12), sym("LM317", "U1"), sym("R", "R1", ohms=240), sym("R", "R2", ohms=720), wire("PS1.+", "U1.IN"), wire("U1.OUT", "R1.1"), wire("R1.2", "U1.ADJ"), wire("U1.ADJ", "R2.1"), wire("R2.2", "PS1.-"))
    near(dc(d).across("U1.OUT", "PS1.-"), 1.25 * 4 + 5e-5 * 720, .02)
    d = build(supply(5, .05), sym("BOOST", "U1"), sym("R", "R1", ohms=100, watts=5), wire("PS1.+", "U1.IN+"), wire("PS1.-", "U1.IN-"), wire("U1.OUT+", "R1.1"), wire("U1.OUT-", "R1.2"))
    r = dc(d)
    near(r.across("R1.1", "R1.2"), 12, .01)
    near(r.pin_amps["U1.IN+"], 12 * .12 / .88 / r.across("U1.IN+", "U1.IN-") + .002, .02)


def test_every_part_simulates():
    from atlas.elec.library import DEVICES
    bad = []

    def one(t):
        dev = DEVICES[t]
        if not dev.model or dev.type in ("ARDUINO_UNO", "ATMEGA328P"):
            return
        volts = (dev.props.get("v_min", 0) + dev.props.get("v_max", 5)) / 2 if "v_max" in dev.props and "v_min" in dev.props else 5
        cmds = [supply(min(volts, 24)), sym(t, "X1")]
        for i, p in enumerate(dev.pins):
            r = f"R{i}"
            if p.type in ("power_in", "ground"):
                cmds.append(wire(f"X1.{p.name}", "PS1.-" if p.type == "ground" else "PS1.+"))
                continue
            cmds += [sym("R", r, ohms=1000), wire(f"X1.{p.name}", f"{r}.1"), wire(f"{r}.2", "PS1.-" if p.type == "ground" or p.name in ("K", "E", "S", "V-", "N") or i % 2 else "PS1.+")]
        try:
            d = build(*cmds)
            assert dc(d).converged, "steady solver"
            run(d, .002, "X1." + dev.pins[0].name)
        except Exception as e:
            bad.append((t, type(e).__name__, str(e)[:200]))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, DEVICES))
    assert not bad, "\n".join(map(str, bad))


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t0:.1f}s")
            except Exception as e:
                failed += 1
                print("FAIL", name, type(e).__name__, str(e)[:1800])
    sys.exit(bool(failed))
