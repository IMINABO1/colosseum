"""What to order for a board and what it costs, and the files an assembly house reads. The sums and positions are worked out by hand, and the files are read without Atlas."""
import csv
import json
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

from test_board import small
from test_layers import refused
from test_solve import build, sym, wire

from atlas import export
from atlas.rules import check

DAY = (date.today() - timedelta(days=40)).isoformat()


def pair():
    """Two equal resistors, a capacitor and an LED."""
    return build(sym("R", "R1", ohms=1000), sym("R", "R2", ohms=1000), sym("C", "C1"), sym("LED", "D1"), wire("R1.2", "R2.1"), wire("R2.2", "D1.A"), wire("D1.K", "C1.1"), wire("C1.2", "R1.1"),
                 {"do": "set_board", "size": [40, 30]}, {"do": "place_part", "ref": "R1", "at": [10, 8], "rot": 90}, {"do": "place_part", "ref": "R2", "at": [20, 8]},
                 {"do": "place_part", "ref": "C1", "at": [10, 20], "rot": 90, "side": "bottom"}, {"do": "place_part", "ref": "D1", "at": [30, 20], "rot": 180})


def buy(d, refs, price=None, **more):
    money = {} if price is None else {"unit_price": price, "currency": "usd", "price_date": DAY, "price_source": "test page"}
    d._one({"do": "set_sourcing", "refs": refs, **money, **more}, 0)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def assembly(d):
    with tempfile.TemporaryDirectory() as t:
        return {p.name: table(p) for p in export.assembly_files(d, Path(t))}


def test_the_cost_says_what_it_leaves_out():
    d = pair()
    buy(d, ["R1", "R2"], .0025)
    buy(d, "D1", .11)
    said = d._one({"do": "board_cost", "boards": 100}, 0)
    assert said["total"] == {"USD": 11.5} and said["per_board"] == {"USD": .115}, said        # 100 x (2 x .0025 + .11)
    assert said["without_price"] == ["C1"] and said["parts_per_board"] == 4 and said["oldest_price"] == DAY and said["oldest_days"] == 40, said
    assert "1 of 4 parts" in said["summary"] and "40 days ago" in said["summary"], said
    d._one({"do": "set_sourcing", "refs": "C1", "unit_price": 2, "currency": "EUR", "price_date": date.today().isoformat(), "price_source": "test page"}, 0)
    said = d._one({"do": "board_cost", "boards": 3}, 0)
    assert said["total"] == {"USD": .35, "EUR": 6.0} and not said["without_price"], said       # different money is never added up; 3 x .115 = .345
    assert "No part has a price yet" in pair()._one({"do": "board_cost"}, 0)["summary"]


def test_a_price_needs_where_and_when():
    d = pair()
    refused("price_date", d, do="set_sourcing", refs="R1", unit_price=1, currency="USD", price_source="x")
    refused("hasn't come yet", d, do="set_sourcing", refs="R1", unit_price=1, currency="USD", price_source="x", price_date=(date.today() + timedelta(days=2)).isoformat())
    refused("aren't the same part", d, do="set_sourcing", refs=["R1", "C1"], order_number="C1")
    refused("whole number", d, do="board_cost", boards=1.5)


def test_an_order_number_counts_only_for_the_part_it_was_for():
    d = pair()
    buy(d, "R1", .01, order_number="C21190", supplier="LCSC")
    assert d._one({"do": "board_cost"}, 0)["total"] == {"USD": .01}
    d.data["circuit"]["symbols"]["R1"]["props"]["ohms"] = 2200
    assert not d._one({"do": "board_cost"}, 0)["total"]
    d._one({"do": "set_board", "assembled": True}, 0)
    said = [f.message for f in check(d, ["board"]).findings if f.rule == "P09" and "R1" in f.message]
    assert said and "changed since" in said[0], said
    assert "C21190" not in json.dumps(assembly(d))
    buy(d, "R1", order_number="C4190", supplier="LCSC")
    assert "unit_price" not in d.data["circuit"]["symbols"]["R1"]["sourcing"], "the price was for the other part"


def test_parts_without_a_number_are_told_only_for_assembly():
    d = pair()
    told = lambda: sorted(r for f in check(d, ["board"]).findings if f.rule == "P09" for r in f.where["symbols"])
    assert told() == [] and assembly(d) == {}
    d._one({"do": "set_board", "assembled": True}, 0)
    assert told() == ["C1", "D1", "R1", "R2"]
    buy(d, ["R1", "R2"], order_number="C21190", supplier="LCSC")
    buy(d, "D1", fitted=False)
    assert told() == ["C1"]
    d._one({"do": "set_board", "assembled": False}, 0)
    assert told() == []


def test_the_files_for_the_assembly_house():
    d = pair()
    d._one({"do": "set_board", "assembled": True}, 0)
    buy(d, ["R1", "R2"], .0025, order_number="C21190", supplier="LCSC", mpn="0603WAF1001T5E", manufacturer="UNI-ROYAL")
    buy(d, "D1", turn=90)
    got = assembly(d)
    assert set(got) == {"board-cpl.csv", "board-bom.csv"}
    spots = {r["Designator"]: (float(r["Mid X"]), float(r["Mid Y"]), r["Layer"], float(r["Rotation"])) for r in got["board-cpl.csv"]}
    # Seen from below, a part that is turned 90 to the left from above is turned 90 to the right.
    assert spots == {"R1": (10, 8, "Top", 90), "R2": (20, 8, "Top", 0), "C1": (10, 20, "Bottom", 270), "D1": (30, 20, "Top", 270)}, spots
    bom = {r["Designator"]: r for r in got["board-bom.csv"]}
    r = bom["R1,R2"]
    assert (r["JLCPCB Part #"], r["Quantity"], r["Manufacturer Part Number"], r["Comment"]) == ("C21190", "2", "0603WAF1001T5E", "1 kohm"), r
    assert set(bom) == {"R1,R2", "C1", "D1"} and not bom["C1"]["JLCPCB Part #"]


def test_the_middle_of_a_part_is_the_middle_of_its_pads():
    d = small()
    d._one({"do": "set_board", "assembled": True}, 0)
    spots = {r["Designator"]: (float(r["Mid X"]), float(r["Mid Y"])) for r in assembly(d)["board-cpl.csv"]}
    from test_layers import pads_of
    for ref in ("J1", "J2", "U1"):
        boxes = [i.box for k, i in pads_of(d).items() if k.startswith(f"{ref}.")]
        mid = (min(b[0] for b in boxes) + max(b[2] for b in boxes)) / 2, (min(b[1] for b in boxes) + max(b[3] for b in boxes)) / 2
        assert max(abs(a - b) for a, b in zip(mid, spots[ref])) < 1e-3, (ref, mid, spots[ref])


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            try:
                fn()
                print("ok  ", name, f"{time.time() - t:.1f}s")
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(bool(bad))
