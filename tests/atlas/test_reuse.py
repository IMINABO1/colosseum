"""Designs to use again: every built-in entry does what it says, one goes into a design with its connections, your own come back the same, and datasheet limits are remembered with their source."""
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["ATLAS_LIBRARY"] = os.environ.get("ATLAS_TEST_LIBRARY") or tempfile.mkdtemp(prefix="atlas_library_")
os.environ["ATLAS_TEST_LIBRARY"] = os.environ["ATLAS_LIBRARY"]      # so that the processes of this test share it

from atlas import reuse
from atlas.doc import CommandError, Design
from atlas.elec.circuit import Circuit
from atlas.elec.library import device
from atlas.mech.model import Model
from atlas.rules import Context, _probe, check


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"accepted, though it should say {words!r}")


def new(*cmds) -> Design:
    d = Design(Path(tempfile.mkdtemp(prefix="atlas_test_")))
    if cmds:
        d.apply(list(cmds))
    return d


def put(d, name, **k):
    return d.apply(reuse.insertion(d, name, **k))[0]


def sym(type, ref, at=(0, 0), **props):
    return {"do": "add_symbol", "type": type, "ref": ref, "at": list(at), "props": props}


def volts(d, pin):
    ctx = Context(d)
    return ctx.dc.volts[_probe(ctx, pin)]


def label(net, to, at):
    return {"do": "add_label", "net": net, "to": to, "at": list(at)}


def net(d, pin):
    ckt = Circuit(d.data)
    return ckt.names[ckt.net_of[pin]]


WALL = ({"do": "add_part", "name": "wall", "material": "plywood", "features": [{"id": "b", "type": "box", "size": [200, 18, 200], "at": [0, 0, 0]}, {"id": "f", "type": "connector", "name": "front", "origin": [0, -9, 100], "z": [0, -1, 0]}]},
        {"do": "add_component", "part": "wall", "id": "wall", "ground": True})


# ---- the built-in ones

def test_the_library_has_what_it_should():
    have = reuse.entries()
    kinds = [e.kind for e in have.values()]
    assert (kinds.count("structure"), kinds.count("mechanism"), kinds.count("circuit")) == (9, 8, 9), kinds
    for e in have.values():
        assert e.about and e.avoid and e.source and e.checks and e.params and not e.own, e.name
        assert all(p.get("choices") or p["least"] <= p["value"] <= p["most"] for p in e.params.values()), e.name
        assert "To connect" in reuse.in_words(e) and "{" not in reuse.in_words(e), e.name


def test_search_by_the_job():
    for words, want in {"hold a motor": "nema17_mount", "step 12 V down to 5 V": "buck_supply", "turn rotation into sliding": "lead_screw", "drive a motor from an Arduino pin": "motor_switch", "debounce a button": "button_debounce",
                        "hinge for a lid": "hinge", "box for electronics": "screw_box", "protect against a battery put in backwards": "reverse_protection", "counterweight": "balanced_arm", "point a camera": "pan_tilt"}.items():
        assert reuse.find(words)[0].name == want, (words, [e.name for e in reuse.find(words)])
    assert reuse.find("zebra") == [] and len(reuse.find()) == len(reuse.entries())
    assert {e.kind for e in reuse.find("hold", "structure")} == {"structure"}
    refused("there is no design 'hinges'. Close: hinge", reuse.entry, "hinges")


def cases(e):
    """The entry as it is, the other sets it names, and each setting by itself at both ends of its range."""
    out = [{}, *e.tried]
    for k, p in e.params.items():
        out += [{k: c} for c in p["choices"] if c != p["value"]] if "choices" in p else [{k: p[x]} for x in ("least", "most") if p[x] != p["value"]]
    return out


def _proved(job):
    name, values = job
    try:
        return name, values, [f"{r['says']}: {r['measured']}" for r in reuse.verify(name, values) if not r["ok"]], ""
    except CommandError as e:
        return name, values, [], str(e)
    except MemoryError:
        return name, values, None, ""


def test_every_entry_does_what_it_says():
    """Rules, simulations, motion and stress of every entry, over the whole range of every setting. A combination that it refuses by itself is fine, but not one that it names."""
    jobs = [(e.name, v) for e in reuse.entries().values() for v in cases(e)]
    refusals, bad = 0, []
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(_proved, jobs))
    # One set can take 2 GB, so four at once may not fit next to other programs. What didn't fit is tried again by itself.
    got = [_proved(g[:2]) if g[2] is None else g for g in got]
    for name, values, failed, why in got:
        refusals += bool(why)
        if failed is None or failed or why and (f"{name} can't be made like that" not in why or not values or values in reuse.entry(name).tried):
            bad.append((name, values, "there was not enough memory" if failed is None else failed, why))
    assert not bad, "\n".join(map(str, bad))
    print(f"   {len(jobs) - refusals} sets of values hold, {refusals} refused", flush=True)


def steady(name, values=None, more=()):
    e = reuse.entry(name)
    data, chosen, names = reuse.fragment(e, values)
    d = Design.from_data(data)
    reuse._run(d, e, e.bench, chosen, names)
    for i, c in enumerate(more):
        d._one(dict(c), i)
    return Context(d).dc, names, d


def on_the_bench(name, values=None):
    """An entry with what it is tried with, and its circuit solved."""
    e = reuse.entry(name)
    data, chosen, names = reuse.fragment(e, values)
    d = Design.from_data(data)
    reuse._run(d, e, e.bench, chosen, names)
    return d, Context(d).dc


def test_the_circuits_against_hand_calculation():
    d, _ = on_the_bench("voltage_sense")
    assert abs(volts(d, "R1.2") - 15 * 10 / (22 + 10)) < .005, "15 V over 22 k and 10 k"
    d, _ = on_the_bench("voltage_sense", {"v_max": 30, "v_pin": 3.3})
    assert 2.6 < volts(d, "R1.2") <= 3.3, "the most the pin may see, and not much less"
    d, dc = on_the_bench("led_indicator")
    assert (5 - 2) / 680 < dc.pin_amps["R1.1"] < (5 - 1.6) / 680, "a red LED takes 1.6 to 2 V, and 680 Ω the rest"
    d, dc = on_the_bench("motor_switch")
    assert abs(dc.pin_amps["RM.1"] - 12 / 12.08) < .005 and volts(d, "Q1.D") < .06, "12 V over 12 Ω, with 25 to 45 mΩ in the switch and 50 mΩ in the supply"
    d, _ = on_the_bench("opamp_amplifier")
    assert abs(volts(d, "U1.OUT") / volts(d, "SG1.+") - (1 + 9100 / 1000)) < .02
    d, _ = on_the_bench("ldo_supply")
    assert abs(volts(d, "RL.1") - 3.3) < .05
    d, _ = on_the_bench("reverse_protection")
    assert 0 < volts(d, "Q1.D") - volts(d, "Q1.S") < .1, "a diode there would lose 0.4 to 0.7 V"
    data = reuse.fragment(reuse.entry("rc_lowpass"))[0]["circuit"]["symbols"]
    assert abs(1 / (2 * math.pi * data["R1"]["props"]["ohms"] * data["C1"]["props"]["farads"]) - 100) < 5


# ---- values

def test_values_are_checked():
    e = reuse.entry("l_bracket")
    refused("width can be 30 to 100 mm, not 500", reuse.fragment, e, {"width": 500})
    refused("has no setting wdith", reuse.fragment, e, {"wdith": 50})
    refused("screw can be M3, M4, M5, not 'M9'", reuse.fragment, e, {"screw": "M9"})
    refused("can't be made like that", reuse.fragment, e, {"width": 30, "screw": "M5", "t": 8})
    refused("must be a number", reuse.fragment, e, {"width": "wide"})
    assert reuse.fragment(e, {"width": "50"})[1]["width"] == 50
    # E24 by hand: 4.7 k is in it, 5 k goes to 5.1 k (5.1 / 5 < 5 / 4.7)
    assert reuse.ROUND["e24"](4700) == 4700 and reuse.ROUND["e24"](5000) == 5100 and reuse.ROUND["e12"](5000) == 4700 and reuse.ROUND["e6"](97) == 100


def entry_file(name, **k):
    raw = {"format": 1, "name": name, "title": "x", "kind": "structure", "does": ["test"], "commands": [{"do": "add_part", "name": "p", "features": [{"id": "b", "type": "box", "size": [10, 10, 10]}]}]} | k
    path = reuse.yours() / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_a_file_in_your_library_is_only_data():
    files = [entry_file("evil", commands=[{"do": "set_name", "name": "gone"}]), entry_file("evil_bench", bench=[{"do": "delete", "ids": ["x"]}]), entry_file("newer", format=9), entry_file("odd", run="import os"),
             entry_file("hinge"), entry_file("code", let={"x": "=__import__('os').getcwd()"}, params={"a": {"value": 1}})]
    try:
        have = reuse.entries()
        assert not {"evil", "evil_bench", "newer", "odd"} & set(have) and not have["hinge"].own
        assert "can't use the command 'set_name'" in reuse.PROBLEMS["evil.json"] and "format 9" in reuse.PROBLEMS["newer.json"] and "run" in reuse.PROBLEMS["odd.json"] and "already has an entry" in reuse.PROBLEMS["hinge.json"]
        refused("can't use the command 'delete'", reuse.entry, "evil_bench")
        try:
            reuse.fragment(reuse.entry("code"))
            raise AssertionError("it was run")
        except (CommandError, ValueError):
            pass
    finally:
        for f in files:
            f.unlink()


# ---- into a design

def test_inserting_twice_keeps_both_apart():
    d = new({"do": "set_param", "name": "w", "value": 36})
    first, second = put(d, "l_bracket", prefix="b", values={"width": "=w + 4"}, at=[0, 30, 50]), put(d, "l_bracket", prefix="b", values={"width": 60})
    assert (first["prefix"], second["prefix"]) == ("b", "b2") and first["components"] == ["b_bracket"]
    m = Model.of(d)
    size = lambda c: m.components[c].shape.bounding_box().size.X
    assert abs(size("b_bracket") - 40) < 1e-6 and abs(size("b2_bracket") - 60) < 1e-6
    assert max(abs(a - b) for a, b in zip(m.components["b_bracket"].loc.position, (0, 30, 50))) < 1e-9
    assert m.gap("b_bracket", "b2_bracket") > 5, "the second one stands beside the first"
    d.apply({"do": "set_param", "name": "w", "value": 56})
    assert abs(Model.of(d).components["b_bracket"].shape.bounding_box().size.X - 60) < 1e-6, "it still follows the design's own dimension"
    assert "b_bracket.back_hole.1" in first["to_connect"]


def test_undo_takes_all_of_it_out():
    d = new(*WALL)
    now = lambda: {k: v for k, v in json.loads(json.dumps(d.data)).items() if k != "rev"}
    before = now()
    put(d, "hinge", join={"leaf_a.under": "wall.front"})
    assert "hinge_pin" in d.data["assembly"]["components"]
    d.undo()
    assert now() == before
    refused("has no connector 'nothing'", put, d, "hinge", join={"leaf_a.nothing": "wall.front"})
    refused("has no component 'door'", put, d, "hinge", join={"door.under": "wall.front"})
    assert now() == before, "a refusal changes nothing"


def test_joined_by_a_connector():
    d = new(*WALL)
    put(d, "hinge", prefix="h", join={"leaf_a.under": "wall.front"})
    m = Model.of(d)
    assert not m.joint_errors and m.gap("h_leaf_a", "wall") < 1e-3
    a = m.components["h_leaf_a"].shape.bounding_box()
    assert abs(a.max.Y + 9) < 1e-6, "its underside lies on the wall's front, at y = -9"
    assert not [f for f in check(d, ("mech",)).findings]


def test_turned_and_moved():
    d = new()
    put(d, "l_bracket", prefix="b", at=[100, 0, 0], rot=[0, 0, 90])
    b = Model.of(d).components["b_bracket"].shape.bounding_box()
    # it reaches from y = 0 to 40 on its own; turned by 90° that becomes x = -40 to 0
    assert abs(b.min.X - 60) < 1e-6 and abs(b.max.X - 100) < 1e-6 and abs(b.max.Y - 20) < 1e-6


def test_nets_go_to_nets_and_pins():
    d = new(sym("ARDUINO_UNO", "A1", (0, 40)), sym("BATTERY", "B1", (-30, 40), volts=9), label("+9V", "B1.+", (-30, 30)), label("GND", "B1.-", (-30, 50)), label("GND", "A1.GND", (10, 70)), {"do": "add_label", "net": "+9V", "at": [-10, 10], "to": "A1.VIN"})
    got = put(d, "motor_switch", prefix="ms", nets={"SIGNAL": "A1.D9", "MOTOR+": "+9V"})
    assert list(got["to_connect"]) == ["ms_MOTOR-"]
    assert net(d, "A1.D9") == net(d, "ms_R1.1") and net(d, "ms_D1.K") == net(d, "B1.+") == ["+9V"] and net(d, "ms_Q1.S") == net(d, "B1.-") == ["GND"]
    other = put(d, "motor_switch", prefix="ms", nets={"SIGNAL": "A1.D9"})
    assert other["prefix"] == "ms2" and net(d, "ms2_R1.1") == net(d, "ms_R1.1") and net(d, "ms2_D1.A") != net(d, "ms_D1.A")
    refused("has no open net GATE", put, d, "motor_switch", nets={"GATE": "+9V"})
    refused("A1 has no pin 'D99'", put, d, "motor_switch", nets={"SIGNAL": "A1.D99"})
    refused("there is no part A7 here", put, d, "motor_switch", nets={"SIGNAL": "A7.D9"})
    ckt = Circuit(d.data)
    boxes = {r: ckt.body_box(r) for r in ckt.symbols}
    assert not [(a, b) for a in boxes for b in boxes if a < b and all(boxes[a][i] < boxes[b][i + 2] and boxes[b][i] < boxes[a][i + 2] for i in (0, 1))], "no symbol is drawn on another"


def test_an_inserted_circuit_still_works():
    """The same 12 V to 5 V supply, once on its own and once inside a design with a 10 Ω load: 0.5 A."""
    d = new(sym("SUPPLY", "PS1", (0, 0), volts=12), label("+12V", "PS1.+", (0, -10)), label("GND", "PS1.-", (0, 10)))
    put(d, "buck_supply", prefix="psu", nets={"IN": "+12V"})
    d.apply([sym("R", "R9", (60, 0), ohms=10, watts=5), label("psu_OUT", "R9.1", (60, -10)), label("GND", "R9.2", (60, 10))])
    dc = Context(d).dc
    assert abs(volts(d, "R9.1") - 5) < .15 and abs(abs(dc.pin_amps["R9.1"]) - .5) < .015


def test_every_entry_goes_in_quickly_and_without_findings():
    """All of them in one design, twice, each in far less than the 30 s after which a lock is taken for dead. Only what is left open may be found."""
    import time
    d = new()
    for e in reuse.entries().values():
        for _ in range(2):
            c = reuse.insertion(d, e.name)
            t = time.time()
            d.apply(c)
            assert time.time() - t < 5, (e.name, time.time() - t)
    m = Model.of(d)
    assert not m.part_errors and not m.joint_errors and len(m.components) == 2 * sum(len(reuse.fragment(e)[0]["assembly"]["components"]) for e in reuse.entries().values())
    boxes = {k: c.shape.bounding_box() for k, c in m.components.items()}
    owner = {k: next(g for g, ms in d.data["assembly"].get("groups", {}).items() if k in ms) if any(k in ms for ms in d.data["assembly"].get("groups", {}).values()) else k for k in boxes}
    for a in boxes:
        for b in boxes:
            if a < b and owner[a] != owner[b]:
                assert boxes[a].max.X < boxes[b].min.X or boxes[b].max.X < boxes[a].min.X, f"{a} and {b} are in the same place"


# ---- keeping your own

def lamp():
    return new({"do": "set_param", "name": "board_w", "value": 60}, {"do": "set_param", "name": "post", "value": "=board_w/10"},
               {"do": "add_part", "name": "plate", "material": "PETG", "features": [{"id": "b", "type": "box", "size": ["=board_w", 40, 4], "at": [0, 0, 0]}, {"id": "bs", "type": "boss", "face": ">Z", "at": [["=board_w/2 - 6", 0]], "d": "=post", "h": 10, "hole": 2.5, "hole_depth": 8}]},
               {"do": "add_component", "part": "plate", "id": "plate", "ground": True, "at": [5, 0, 0]},
               sym("BATTERY", "B1", (0, 0), volts=9), sym("R", "R1", (20, 0), ohms=1000), sym("LED", "D1", (40, 0)), {"do": "connect", "a": "B1.+", "b": "R1.1"}, {"do": "connect", "a": "R1.2", "b": "D1.A"}, {"do": "connect", "a": "D1.K", "b": "B1.-"},
               label("GND", "B1.-", (0, 20)))


def test_a_circuit_comes_back_with_named_open_ends():
    d = lamp()
    e, path = reuse.save(d, "my_led", "indicator light", take=["R1", "D1"], params={"r_led": {"of": "R1.ohms", "least": 100, "most": 1e5, "unit": "Ω"}}, replace=True)
    assert path.parent == Path(os.environ["ATLAS_LIBRARY"]) and e.own and e.kind == "circuit"
    assert list(e.ends.values()) == ["went to B1.+"], "the battery isn't kept, so its place is an open end; ground needs no name"
    (end,) = e.ends
    h = new(sym("SUPPLY", "PS1", (0, 0), volts=5), label("+5V", "PS1.+", (0, -10)), label("GND", "PS1.-", (0, 10)))
    put(h, "my_led", prefix="led", values={"r_led": "470"}, nets={end: "+5V"})
    assert h.data["circuit"]["symbols"]["led_R1"]["props"]["ohms"] == 470
    assert net(h, "led_R1.1") == ["+5V"] and net(h, "led_D1.K") == ["GND"]
    amps = abs(Context(h).dc.pin_amps["led_R1.1"])
    assert 2.4 / 470 < amps < 3.6 / 470, "5 V less the 1.4 to 2.6 V of a LED, over 470 Ω"
    refused("you already have a design called my_led", reuse.save, d, "my_led", "x", take=["R1"])
    refused("r_led can be 100 to 100000", put, h, "my_led", values={"r_led": 5})


def test_a_named_net_stays_an_open_end():
    d = new()
    put(d, "voltage_sense", prefix="vs")
    e, _ = reuse.save(d, "my_sense", "measure", take=["vs_*"], replace=True)
    assert set(e.ends) == {"vs_IN", "vs_OUT"}
    h = new(sym("SUPPLY", "PS1", (0, 0), volts=12), label("+12V", "PS1.+", (0, -10)), label("GND", "PS1.-", (0, 10)))
    got = put(h, "my_sense", prefix="m", nets={"vs_IN": "+12V"})
    assert list(got["to_connect"]) == ["m_vs_OUT"] and abs(volts(h, "m_vs_R2.1") - 12 * 10 / 32) < .01


def test_a_part_comes_back_with_its_dimensions():
    d = lamp()
    e, _ = reuse.save(d, "my_plate", ["hold a board"], take=["plate"], params={"board_w": [40, 100]}, replace=True)
    assert set(e.params) == {"board_w"} and e.let == {"post": "=board_w/10"} and e.rules == []
    h = new()
    put(h, "my_plate", prefix="p", values={"board_w": 80})
    size = Model.of(h).components["p_plate"].shape.bounding_box().size
    assert abs(size.X - 80) < 1e-6 and h.params["p_post"] == 8
    h.apply({"do": "set_param", "name": "p_board_w", "value": 100})
    assert abs(h.params["p_post"] - 10) < 1e-9, "it can still be changed afterwards"
    refused("isn't a dimension", reuse.save, d, "q", "x", take=["plate"], params={"nothing": [1, 2]})


def test_a_mechanism_comes_back_and_moves():
    d = new()
    put(d, "hinge", prefix="h", at=[0, 100, 20])
    moves = {"says": "falls flat", "with": [{"do": "set_joint", "id": "h_swing", "changes": {"value": 60}}], "move": {"seconds": 1, "show": ["h_swing"], "drive": {"h_swing": "loose"}}, "expect": "abs(end('h_swing')) < 2"}
    e, _ = reuse.save(d, "my_hinge", ["swing"], take=["h"], checks=[moves], replace=True)
    assert e.kind == "mechanism" and all(r["ok"] for r in reuse.verify("my_hinge"))
    half, _ = reuse.save(d, "half_hinge", ["swing"], take=["h_leaf_b"], replace=True)
    assert half.ends == {"h_leaf_b.middle": "was joined (revolute) to h_pin.middle"} and half.kind == "structure"
    refused("a check fails. heavy", reuse.save, d, "too_heavy", "x", take=["h"], checks=[{"says": "heavy", "expect": "mass() > 1e6"}])
    assert not (reuse.yours() / "too_heavy.json").exists()


def test_everything_at_once_and_what_is_left_out():
    d = lamp()
    d.apply({"do": "add_assert", "id": "wide", "expect": "board_w > 10"})
    e, _ = reuse.save(d, "lamp", "a lamp", replace=True)
    assert e.kind == "design" and "your own rules, goals and code tests" in e.left_out and "Not kept" in reuse.in_words(e)
    h = new(*WALL)
    got = put(h, "lamp", prefix="l")
    assert set(got["symbols"]) == {"l_B1", "l_R1", "l_D1"} and got["components"] == ["l_plate"]
    a, b = Context(d).dc, Context(h).dc
    assert abs(a.pin_amps["R1.1"] - b.pin_amps["l_R1.1"]) < 1e-9
    refused("there is no component, group, symbol or part 'zz'", reuse.save, d, "q", "x", take=["zz"])
    refused("already used by Colosseum", reuse.save, d, "hinge", "x")
    refused("does says what it is for", reuse.save, d, "q", [])


def test_a_motor_on_a_joint_stays_on_it():
    d = new({"do": "add_part", "name": "foot", "features": [{"id": "b", "type": "box", "size": [30, 30, 10], "at": [0, 0, 0]}, {"id": "c", "type": "connector", "name": "top", "origin": [0, 0, 10], "z": [0, 0, 1]}]},
            {"do": "add_part", "name": "disc", "features": [{"id": "b", "type": "cylinder", "d": 20, "h": 4, "at": [0, 0, 0]}, {"id": "c", "type": "connector", "name": "under", "origin": [0, 0, 0], "z": [0, 0, -1]}]},
            {"do": "add_component", "part": "foot", "id": "foot", "ground": True}, {"do": "add_component", "part": "disc", "id": "disc"}, {"do": "add_joint", "id": "turn", "a": "foot.top", "b": "disc.under", "type": "revolute"},
            sym("BATTERY", "B1", (0, 0), volts=6), sym("MOTOR", "M1", (30, 0)), {"do": "connect", "a": "B1.+", "b": "M1.1"}, {"do": "connect", "a": "B1.-", "b": "M1.2"},
            {"do": "wire_joint", "joint": "turn", "part": "M1", "settings": {"rpm": 100, "stall_nm": .1}})
    reuse.save(d, "turntable", "turn something", replace=True)
    h = new()
    put(h, "turntable", prefix="t")
    assert h.data["assembly"]["joints"]["t_turn"]["wired"] == {"t_M1": d.data["assembly"]["joints"]["turn"]["wired"]["M1"]}
    only, _ = reuse.save(d, "turntable_bare", "turn something", take=["foot", "disc"], replace=True)
    assert any("M1 on turn" in x for x in only.left_out)


def test_a_part_from_a_step_file_keeps_its_shape():
    from build123d import Box as Solid
    from build123d import export_step

    from atlas.mech import step_in
    d = new()
    file = Path(tempfile.mkdtemp(prefix="atlas_test_")) / "block.step"
    export_step(Solid(30, 20, 10), file)
    (block,), _ = step_in.add(d, file, material="steel")
    d.apply([{"do": "ground", "id": block}] if not d.data["assembly"]["components"][block].get("ground") else [])
    reuse.save(d, "my_block", "a block", replace=True)
    h = new()
    (mine,) = put(h, "my_block", prefix="b")["components"]
    assert abs(Model.of(h).components[mine].mass - 30 * 20 * 10 * 7.85 / 1000) < .01
    h.undo()
    assert not h.data.get("solids")


def test_a_sensor_stays_on_its_part():
    d = lamp()
    d.apply([sym("MPU6050", "U1", (80, 0)), {"do": "mount_sensor", "part": "U1", "component": "plate", "at": [1, 2, 4]}])
    reuse.save(d, "my_tilt", "feel movement", replace=True)
    h = new()
    put(h, "my_tilt", prefix="t")
    assert h.data["assembly"]["components"]["t_plate"]["carries"] == {"t_U1": d.data["assembly"]["components"]["plate"]["carries"]["U1"]}


# ---- limits from datasheets

PAGE = "IRLZ44N datasheet, page 2"


def fet(*more):
    return new(sym("IRLZ44N", "Q1"), *more)


def test_limits_are_remembered_with_their_source():
    d = fet()
    refused("there is nothing to remember about Q1", reuse.remember, d, "Q1")
    refused("source must say where", d.apply, {"do": "set_limits", "ref": "Q1", "props": {"v_gs_max": 10}, "source": ""})
    d.apply({"do": "set_limits", "ref": "Q1", "props": {"v_gs_max": 10}, "source": PAGE})
    assert PAGE in reuse.remember(d, "Q1")[0]
    h = fet()
    said = " ".join(reuse.offer_words(h))
    assert "v_gs_max = 10" in said and PAGE in said and "use_remembered_limits" in said
    assert "v_gs_max" not in h.data["circuit"]["symbols"]["Q1"]["props"], "offering changes nothing"
    h.apply({"do": "use_remembered_limits", "ref": "Q1"})
    s = h.data["circuit"]["symbols"]["Q1"]
    assert s["props"]["v_gs_max"] == 10 and s["sources"]["v_gs_max"] == {"value": 10, "source": PAGE}
    assert reuse.offers(h) == []
    refused("nothing more is remembered", h.apply, {"do": "use_remembered_limits", "ref": "Q1"})
    h.undo()
    assert "sources" not in h.data["circuit"]["symbols"]["Q1"] and reuse.offers(h)


def test_a_value_of_your_own_is_never_replaced():
    d = fet({"do": "set_limits", "ref": "Q1", "props": {"v_gs_max": 10}, "source": PAGE})
    reuse.remember(d, "Q1", replace=True)
    h = fet({"do": "set_props", "ref": "Q1", "props": {"v_gs_max": 12}})
    assert "Check which is right" in " ".join(reuse.offer_words(h))
    refused("so nothing is changed", h.apply, {"do": "use_remembered_limits", "ref": "Q1"})
    refused("already set here", h.apply, {"do": "use_remembered_limits", "ref": "Q1", "props": ["v_gs_max"]})
    assert h.data["circuit"]["symbols"]["Q1"]["props"]["v_gs_max"] == 12
    refused("already remembered with other values", reuse.remember, h, "Q1", "my own test")
    assert reuse._remembered()["IRLZ44N"]["props"]["v_gs_max"]["value"] == 10
    refused("nothing to remember", reuse.remember, h, "Q1")
    reuse.remember(h, "Q1", "my own test", replace=True)
    assert reuse._remembered()["IRLZ44N"]["props"]["v_gs_max"] == {"value": 12, "source": "my own test"}
    assert reuse.forget("irlz44n") == "Forgot IRLZ44N"
    refused("nothing is remembered about", reuse.forget, "IRLZ44N")
    assert reuse.offers(h) == []


def test_a_part_number_is_what_counts():
    limits = {"v_ds_max": 55, "amps_max": 110}
    d = new(sym("R", "R1", (0, 0), ohms=100), sym("NMOS", "Q1", (20, 0)), sym("NMOS", "Q2", (40, 0), part="IRF3205"))
    d.apply([{"do": "set_limits", "ref": q, "props": limits, "source": "IRF3205 datasheet, page 1"} for q in ("Q1", "Q2")])
    refused("no part number in Colosseum", reuse.remember, d, "R1")
    refused("Q1 has no part number", reuse.remember, d, "Q1")
    reuse.remember(d, "Q2", replace=True)
    kept = reuse._remembered()["IRF3205"]["props"]
    assert {k: v["value"] for k, v in kept.items()} == limits
    h = new(sym("NMOS", "Q5", (0, 0), part="irf3205"), sym("NMOS", "Q6", (20, 0)))
    assert [o["ref"] for o in reuse.offers(h)] == ["Q5"]
    h.apply({"do": "use_remembered_limits", "ref": "Q5"})
    assert {k: h.data["circuit"]["symbols"]["Q5"]["props"][k] for k in limits} == limits and not h.data["circuit"]["symbols"]["Q6"]["props"]


CHIP = {"do": "define_device", "type": "XY123", "title": "Sensor XY123", "pins": [{"name": "VCC", "num": "1", "type": "power_in", "side": "left"}, {"name": "GND", "num": "2", "type": "ground", "side": "left"}]}


def test_a_chip_you_described_is_remembered_with_how_it_behaves():
    d = new({**CHIP, "props": {"v_min": 3, "v_max": 5.5, "v_abs_max": 6, "amps": .02}, "model": [["LOAD", "VCC", "GND", "$amps", "$v_min", "$v_max", "$v_abs_max"]], "source": "XY123 datasheet rev B"}, sym("XY123", "U1"))
    assert "and how it behaves" in reuse.remember(d, "U1")[0]
    h = new({**CHIP, "props": {}}, sym("XY123", "U4"))
    assert "how it behaves" in " ".join(reuse.offer_words(h))
    h.apply({"do": "use_remembered_limits", "ref": "U4"})
    dev = device(h.data["circuit"], "XY123")
    assert dev.props["v_abs_max"] == 6 and dev.model and "rev B" in h.data["circuit"]["devices"]["XY123"]["source"]


def test_a_broken_limits_file_is_reported():
    path = reuse.yours() / reuse.LIMITS
    was = path.read_text(encoding="utf-8") if path.exists() else None
    path.write_text("{oops", encoding="utf-8")
    try:
        refused("can't be read", reuse.remember, fet({"do": "set_limits", "ref": "Q1", "props": {"v_gs_max": 10}, "source": PAGE}), "Q1")
        assert path.read_text(encoding="utf-8") == "{oops", "it is left for you to repair"
    finally:
        path.write_text(was or json.dumps({"format": 1, "parts": {}}), encoding="utf-8")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            fn()
            print("ok", name, flush=True)
