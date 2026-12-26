import json
import tempfile
import zlib
from pathlib import Path

from atlas import finder, goals, notebook, pdf_text  # noqa: F401
from atlas.doc import CommandError, Design
from atlas.elec import circuit, programs  # noqa: F401
from atlas.mech import commands  # noqa: F401


def pdf(pages: list[str]) -> bytes:
    """A small PDF: squeezed pages in a font with its own letters, as most datasheets have."""
    objs = {1: b"<</Type/Catalog/Pages 2 0 R>>", 2: b"<</Type/Pages/Count %d/Kids[%s]>>" % (len(pages), b" ".join(b"%d 0 R" % (10 + 2 * k) for k in range(len(pages)))), 3: b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding<</Differences[1/mu/Omega]>>>>"}
    for k, text in enumerate(pages):
        lines = b"".join(b"0 -14 Td (%s) Tj " % line.replace("µ", "\1").replace("Ω", "\2").encode("latin-1").replace(b"(", b"\\(").replace(b")", b"\\)") for line in text.splitlines())
        body = zlib.compress(b"BT /F1 11 Tf 50 750 Td " + lines + b"ET")
        objs[10 + 2 * k] = b"<</Type/Page/Parent 2 0 R/Resources<</Font<</F1 3 0 R>>>>/Contents %d 0 R>>" % (11 + 2 * k)
        objs[11 + 2 * k] = b"<</Filter/FlateDecode/Length %d>>stream\n%s\nendstream" % (len(body), body)
    return b"%PDF-1.5\n" + b"".join(b"%d 0 obj\n%s\nendobj\n" % o for o in objs.items()) + b"trailer<</Root 1 0 R>>\n%%EOF"


def refused(words, fn, *a, **k):
    try:
        fn(*a, **k)
    except CommandError as e:
        assert words in str(e), e
        return
    raise AssertionError(f"it should refuse, saying {words!r}")


def known_design():
    tmp_path = Path(tempfile.mkdtemp())
    d = Design(tmp_path)
    d.apply([{"do": "set_param", "name": "wall", "value": 2.4}, {"do": "add_symbol", "ref": "A1", "type": "ARDUINO_UNO", "at": [0, 0]}, {"do": "add_symbol", "ref": "R7", "type": "R", "at": [200, 0], "props": {"ohms": 330}}])
    d.apply({"do": "set_code", "ref": "A1", "files": {"main.ino": "const int GRIPPER_PIN = 9;\nvoid setup() { pinMode(GRIPPER_PIN, OUTPUT); }\nvoid loop() { }\n"}})
    (tmp_path / "datasheets").mkdir()
    (tmp_path / "datasheets" / "drv8833.pdf").write_bytes(pdf(["DRV8833 dual motor driver\nFeatures", "Absolute maximum ratings\nSupply voltage VM 11.8 V\nPeak output current 2 A (limited)\nPull-up 10 µA, 200 Ω"]))
    notebook.add(tmp_path, "tried", "The gripper slipped with 200 g fingers")
    (tmp_path / ".atlas" / "chat.json").write_text(json.dumps({"id": "1", "items": [{"role": "you", "text": "Make the gripper lift a mug"}, {"role": "tool", "input": "gripper"}]}), encoding="utf-8")
    return d


def test_reads_the_words_of_a_pdf():
    tmp_path = Path(tempfile.mkdtemp())
    (tmp_path / "a.pdf").write_bytes(pdf(["One (two)\nThree", "10 µA, 5 Ω"]))
    assert pdf_text.pages(tmp_path / "a.pdf") == ["One (two)\nThree", "10 µA, 5 Ω"]
    (tmp_path / "b.pdf").write_bytes(b"hello")
    refused("isn't a PDF", pdf_text.pages, tmp_path / "b.pdf")


def titles(d, text, **k):
    return [p.title for p, _ in finder.find(d, d.root, text, **k)[0]]


def test_one_search_finds_it_wherever_it_is():
    known = known_design()
    assert titles(known, "maximum supply voltage of the motor driver")[0] == "drv8833.pdf, page 2"
    assert titles(known, "wall")[0] == "dimension wall"
    assert titles(known, "R7")[0] == "symbol R7"
    got = titles(known, "gripper")
    assert "note 1" in got and any("this chat" in t for t in got) and any(t.startswith("main.ino of A1") for t in got)
    assert not titles(known, "zeppelin")
    assert titles(known, "gripper", places=["notes"]) == ["note 1"]


def test_a_hit_shows_the_line_that_fits():
    known = known_design()
    p = finder.find(known, known.root, "peak output current")[0][0][0]
    assert "Peak output current 2 A" in finder.snippet(p, "peak output current")


def test_a_paper_is_read_once_and_a_broken_one_is_named():
    known = known_design()
    titles(known, "ratings")
    calls, whole = [], pdf_text.pages
    pdf_text.pages = lambda f: calls.append(f) or []
    try:
        titles(known, "ratings")
    finally:
        pdf_text.pages = whole
    assert not calls
    (known.root / "bad.pdf").write_bytes(b"%PDF-1.4 /Encrypt 5 0 R")
    assert any("bad.pdf" in t for t in finder.find(known, known.root, "ratings")[1])
    refused("no place", titles, known, "x", places=["web"])
