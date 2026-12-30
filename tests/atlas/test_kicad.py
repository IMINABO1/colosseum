"""Boards given to the real KiCad and taken back. KiCad's own geometry is the second opinion: what Atlas calls whole has to pass there, and what is broken on purpose has to be found and named.

Without KiCad the tests that need it are skipped, and say so."""
import json
import re
import shutil
import tempfile
from pathlib import Path

from test_layers import refused, routed
from test_signals import link, pads

from atlas import drafts, export, outside
from atlas.doc import CommandError, Design
from atlas.elec import kicad_board as kicad
from atlas.rules import check

ROOT = Path(tempfile.mkdtemp(prefix="atlas-kicad-"))
HERE = Path(__file__).resolve().parents[2] / "scripts" / "modules" / "atlas" / "examples"
try:
    KICAD = kicad.tool()
except CommandError as e:
    KICAD = None
    print("skipped, all that need KiCad:", e)


def needs_kicad(fn):
    fn.skip = KICAD is None
    return fn


def kept(d, name) -> Design:
    d.root = ROOT / name
    d.root.mkdir(exist_ok=True)
    return d


def layout(d):
    return json.loads(json.dumps({k: d.data["pcb"].get(k, {}) for k in ("placement", "tracks", "vias")}))


def file_of(d, r):
    return outside.folder_of(d.root, r) / "board.kicad_pcb"


def whole() -> Design:
    d = link()
    p = pads(d)
    d._one({"do": "add_track", "net": "J1.3", "pts": [p["J1.3"], p["J2.3"]], "w": .35, "id": "T3"}, 0)
    return d


@needs_kicad
def test_a_whole_board_passes_and_comes_back_as_it_was():
    boards = {"four": routed(), **{n: Design.from_data(json.loads((HERE / n / "design.atlas.json").read_text(encoding="utf-8"))) for n in ("nightlight", "solar_monitor")}}
    for name, d in boards.items():
        r = kicad.check(kept(d, name))
        assert r["verdict"] == outside.PASS and r["tools"][0]["version"], outside.words(r)
        before = layout(d)
        d._one({"do": "layout_from_kicad", "file": str(file_of(d, r))}, 0)
        assert layout(d) == before, name


@needs_kicad
def test_what_is_broken_is_found_and_named():
    d = kept(link(), "open")
    r = kicad.check(d)
    assert r["verdict"] == outside.FAIL and r["metrics"]["unconnected"] == 1, outside.words(r)
    assert {"J1.3", "J2.3"} <= set(r["findings"][0]["items"]), r["findings"]

    d = kept(whole(), "short")
    assert kicad.check(d)["verdict"] == outside.PASS
    p = pads(d)
    d._one({"do": "add_track", "net": "J1.1", "pts": [[20, p["J1.1"][1]], [20, p["J1.2"][1]]], "w": .35, "id": "T9"}, 0)
    r = kicad.check(d)
    bad = [f for f in r["findings"] if {"T9", "T2"} <= set(f.get("items", []))]
    assert r["verdict"] == outside.FAIL and bad and abs(bad[0]["point"][0] - 20) < 1, r["findings"]


@needs_kicad
def test_the_rules_of_the_board_reach_kicad():
    d = kept(whole(), "rules")
    y = pads(d)["J1.1"][1]
    d._one({"do": "add_track", "net": "J1.1", "pts": [[20, y], [20, 19.8]], "w": .35, "id": "T9"}, 0)
    assert any("T9" in f.get("items", []) and "edge" in f["message"].lower() for f in kicad.check(d)["findings"])
    d = kept(whole(), "long")
    d._one({"do": "set_fast_nets", "name": "LINK", "nets": ["J1.1"], "longest": 25}, 0)
    r = kicad.check(d)
    assert any("length" in f["message"].lower() for f in r["findings"]), outside.words(r)


@needs_kicad
def test_an_answer_is_stale_once_the_board_changes():
    d = kept(whole(), "stale")
    r = kicad.check(d)
    assert outside.state(d.root, r, kicad.basis(d.data))[0] == outside.PASS
    d._one({"do": "delete_track", "id": "T1"}, 0)
    assert outside.state(d.root, r, kicad.basis(d.data))[0] == outside.STALE
    try:
        kicad.factory_files(d)
    except CommandError as e:
        assert "stale" in str(e)
    else:
        raise AssertionError("files were made from a board that wasn't checked")


@needs_kicad
def test_factory_files_come_from_the_checked_board():
    d = kept(routed(), "factory")
    checked = kicad.check(d)
    r = kicad.factory_files(d)
    assert r["verdict"] == outside.PASS and r["metrics"]["copper_layers"] == 4, outside.words(r)
    assert r["inputs"]["board.kicad_pcb"] == checked["files"]["board.kicad_pcb"]["sha256"]
    ends = {Path(f).name.split("-", 1)[-1].lower() for f in r["files"]}
    assert {"f_cu.gtl", "in1_cu.g1", "in2_cu.g2", "b_cu.gbl", "edge_cuts.gm1"} <= ends, ends
    drills = "".join((outside.folder_of(d.root, r) / f).read_text() for f in r["files"] if f.endswith(".drl"))
    assert len(re.findall(r"^X-?[\d.]+Y", drills, re.M)) == sum(bool(i.drill) for i in kicad.Board(kicad.Circuit(d.data)).items) + len(d.data["pcb"].get("holes", []))


def written(d, name):
    folder = ROOT / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    return kicad.write(d, folder)[0][0]


def test_a_track_moved_in_kicad_moves_here():
    d = whole()
    f = written(d, "moved")
    text = f.read_text(encoding="utf-8")
    m = next(m for m in re.finditer(r"\(segment \(start (\S+) (\S+)\) \(end (\S+) (\S+)\) \(width 0.35\)", text))
    x0, y0, x1, y1 = map(float, m.groups())
    text = text.replace(m[0], m[0].replace("(width 0.35)", "(width 0.5)"), 1)
    f.write_text(text, encoding="utf-8")
    before = layout(d)
    d._one({"do": "layout_from_kicad", "file": str(f)}, 0)
    after = layout(d)
    changed = [t for t in after["tracks"] if after["tracks"][t] != before["tracks"][t]]
    assert len(changed) == 1 and after["tracks"][changed[0]]["w"] == .5 and set(after["tracks"]) == set(before["tracks"]), changed


def test_a_board_wired_another_way_is_refused():
    d = whole()
    f = written(d, "swapped")
    text = f.read_text(encoding="utf-8")
    nets = {n: k for n, k in re.findall(r'\(net (\d+) "([^"]+)"\)\n', text)}
    a, b = [n for n, k in nets.items() if k != "GND"][:2]
    pad = f'(net {a} "{nets[a]}")'
    k = text.index(pad, text.index("(footprint"))
    f.write_text(text[:k] + f'(net {b} "{nets[b]}")' + text[k + len(pad):], encoding="utf-8")
    refused("isn't wired like the circuit", d, do="layout_from_kicad", file=str(f))


def buried(d, name):
    """The board with a via that only joins two of its layers."""
    f = written(d, name)
    text = f.read_text(encoding="utf-8")
    n = re.search(r'\(net (\d+) "GND"\)\n', text)[1]
    f.write_text(text.rstrip()[:-1] + f'(via blind (at 70 62) (size 0.6) (drill 0.3) (layers "F.Cu" "In1.Cu") (net {n}) (uuid "00000000-0000-4000-8000-000000000001"))\n)\n', encoding="utf-8")
    return f


def test_what_atlas_cannot_hold_is_refused_and_not_flattened():
    d = whole()
    refused("only some layers", d, do="layout_from_kicad", file=str(buried(d, "buried")))


def test_a_layout_kept_in_kicad_needs_kicads_check():
    d = kept(whole(), "keeps")
    d._one({"do": "layout_from_kicad", "file": str(buried(d, "buried2")), "keep_in_kicad": True}, 0)
    p13 = lambda: [f.title for f in check(d, ["board"]).errors if f.rule == "P13"]
    assert p13() == ["KiCad's check is missing"]
    if KICAD:
        r = kicad.check(d)
        assert (r["verdict"] == outside.PASS) == (p13() == []), outside.words(r)
        assert r["verdict"] == outside.PASS, outside.words(r)
    kept_file = d.root / d.data["pcb"]["kicad"]["file"]
    kept_file.write_text(kept_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert p13() == ["KiCad's file was changed"], "a pass from before must not cover it"
    if KICAD:
        try:
            kicad.check(d)
        except CommandError as e:
            assert "was changed" in str(e)
        else:
            raise AssertionError("a file that was changed was checked")
        assert outside.latest(d.root, kicad.KIND, "board")["verdict"] == outside.BLOCKED


def test_a_layout_kept_in_kicad_is_made_from_kicads_files():
    d = kept(whole(), "make")
    d._one({"do": "set_supply", "net": "J1.1", "drop": 1, "volts": 5, "source": "J1.1", "loads": {"J2.1": .1}, "ground": "J1.4"}, 0)
    d._one({"do": "layout_from_kicad", "file": str(buried(d, "buried3")), "keep_in_kicad": True}, 0)
    d._one({"do": "clear_tracks"}, 0)
    rules = {f.rule for f in check(d, ["board"]).findings}
    assert "P13" in rules and not rules & set(kicad.JUDGED_BY_KICAD), f"the sketch was judged as if it were the layout: {rules}"
    assert any("what its supplies lose" in f.message for f in check(d, ["board"]).findings if f.rule == "P13")
    with tempfile.TemporaryDirectory() as t:
        try:
            export.board_files(d, Path(t))
        except CommandError as e:
            assert "unmeasured" in str(e)
        else:
            raise AssertionError("files went out for a layout nobody checked")
        assert {f.name for f in export.board_files(d, Path(t), draft=True)} == {"board.kicad_pcb", "board.kicad_pro", "board.kicad_dru"}
        if KICAD:
            assert kicad.check(d)["verdict"] == outside.PASS
            names = {f.relative_to(t).as_posix() for f in export.board_files(d, Path(t))}
            assert {"kicad/board.kicad_pcb", "gerbers/board-F_Cu.gtl", "placement.csv", "netlist.d356"} <= names and not any(n.startswith("board") for n in names), names


def test_a_scratch_copy_takes_kicads_file_along():
    d = Design(ROOT / "real")
    d.replace(lambda _: whole().data, "you", "")
    drafts.start(d.root, "try")
    copy = Design(drafts.place(d.root))
    copy.apply([{"do": "layout_from_kicad", "file": str(buried(copy, "buried4")), "keep_in_kicad": True}])
    drafts.bring(d.root, "try", "you")
    back = Design(d.root)
    assert back.data["pcb"]["kicad"] and kicad._own_files(back.root, back.data["pcb"]["kicad"])
    drafts.start(d.root, "again")
    copy = Design(drafts.place(d.root))
    assert kicad._own_files(copy.root, copy.data["pcb"]["kicad"])


def test_work_done_in_kicad_is_never_written_over():
    d = kept(whole(), "project")
    first, said = kicad.project(d)
    assert first.name == "board.kicad_pcb" and not said and kicad.project(d)[0] == first, "one that wasn't touched is brought up to date"
    first.write_text(first.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    mine = first.read_bytes()
    second, said = kicad.project(d)
    assert second.parent != first.parent and "left alone" in said and first.read_bytes() == mine


if __name__ == "__main__":
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_"):
                if getattr(fn, "skip", False):
                    print("skipped", name)
                else:
                    fn()
                    print("ok", name)
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
