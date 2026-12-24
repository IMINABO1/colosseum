"""Builds the example designs from nothing, one command at a time. Run: python -m atlas.examples.make"""
from __future__ import annotations

import json
from pathlib import Path

from ..doc import EMPTY, Design
from ..elec import board, circuit  # noqa: F401
from ..mech import commands  # noqa: F401
from ..rules import check

HERE = Path(__file__).parent


def sym(type, ref, x, y, rot=0, mirror=False, **props):
    return {"do": "add_symbol", "type": type, "ref": ref, "at": [x, y], "rot": rot, "mirror": mirror, "props": props}


def wire(a, b, *via, awg=None, color=None):
    return {"do": "connect", "a": a, "b": b, **({"via": [list(p) for p in via]} if via else {}), **({"awg": awg} if awg else {}), **({"color": color} if color else {})}


def net(name, x, y, to, kind=None):
    return {"do": "add_label", "net": name, "at": [x, y], "to": to, **({"kind": kind} if kind else {})}


CIRCUIT = [
    {"do": "set_name", "name": "Solar monitor"},
    sym("PV", "PV1", 0, 2, 270), sym("TERMINAL_2", "J1", 6, 5), sym("FUSE", "F1", 12, 5, amps=2), sym("R", "RS", 18, 5, ohms=.1, watts=1),
    sym("INA169", "U1", 26, -2), sym("TERMINAL_2", "J2", 36, 5, mirror=True), sym("LAMP", "LD1", 42, 3, 270, ohms=20),
    sym("C", "C1", 12, -4, 270), sym("R", "RL", 33, -4, 270, ohms=10000), sym("C", "C2", 38, -4, 270),
    sym("R", "R1", 42, -10, 270, ohms=30000), sym("R", "R2", 42, -16, 270, ohms=7500), sym("ARDUINO_UNO", "A1", 58, -4, usb=True, pins={"D9": "high"}),
    sym("R", "R3", 68, -2, ohms=330), sym("LED", "D1", 73, -5, 270),
    wire("PV1.+", "J1.1", (0, 8), (8, 8), awg=18, color="red"), wire("PV1.-", "J1.2", (0, -2), (8, -2), awg=18, color="black"),
    wire("J1.1", "F1.1"), wire("F1.2", "RS.1"), wire("RS.2", "J2.1"),
    wire("J2.1", "LD1.1", (34, 8), (42, 8), awg=18, color="red"), wire("LD1.2", "J2.2", (42, 0), (34, 0), awg=18, color="black"),
    wire("RS.1", "U1.VIN+", (16, -1)), wire("RS.2", "U1.VIN-", (20, 1), (18, 1), (18, -2)),
    wire("U1.OUT", "RL.1", (33, -1)), wire("RL.1", "C2.1"), wire("C2.1", "A1.A0", (43, -2), (43, -6)),
    wire("R1.2", "R2.1"), wire("R1.2", "A1.A1", (47, -12), (47, -7)), wire("A1.D9", "R3.1"), wire("R3.2", "D1.A", (73, -2)),
    net("5V", 26, 2, "U1.V+"), net("5V", 12, -1, "C1.1"), net("5V", 50, 4, "A1.5V"),
    net("LOAD", 28, 7, "RS.2", "signal"), net("LOAD", 42, -7, "R1.1", "signal"),
    *[net("GND", x, y, pin) for x, y, pin in ((10, 1, "J1.2"), (31, 2, "J2.2"), (26, -5, "U1.GND"), (12, -7, "C1.2"), (33, -7, "RL.2"), (38, -7, "C2.2"),
                                              (42, -19, "R2.2"), (50, -1, "A1.GND"), (73, -8, "D1.K"))],
]

BOARD = [
    {"do": "set_board", "outline": "arduino_uno", "pours": [{"net": "GND", "layer": "bottom"}]},
    {"do": "set_footprint", "ref": "RS", "footprint": "R_2512"},
    *[{"do": "place_part", "ref": r, "at": [x, y], "rot": a} for r, x, y, a in (
        ("A1", 0, 0, 0), ("J1", 57.6, 13.2, 90), ("J2", 57.6, 24.4, 90), ("F1", 49, 13.2, 180), ("RS", 42, 16, 90), ("U1", 35, 16, 0), ("C1", 35, 21, 0),
        ("RL", 29, 13, 90), ("C2", 26, 13, 90), ("R1", 52, 38, 0), ("R2", 46, 38, 0), ("R3", 40, 44, 180), ("D1", 34, 44, 180))],
    {"do": "autoroute"},
]

MOUNTS = [[15.24, 50.8], [66.04, 7.62], [66.04, 35.56]]
CORNERS = [["=x0+3.5", "=y0+3.5"], ["=x1-3.5", "=y0+3.5"], ["=x1-3.5", "=y1-3.5"], ["=x0+3.5", "=y1-3.5"]]

CASE = [
    *[{"do": "set_param", "name": n, "value": v} for n, v in (("wall", 2.4), ("floor", 2.4), ("x0", -7.2), ("x1", 96), ("y0", -9), ("y1", 63), ("inside_h", 42), ("standoff", 6), ("lid_t", 3))],
    {"do": "add_part", "name": "base", "title": "Case base", "material": "PETG", "color": [.50, .53, .56], "features": [
        {"id": "body", "type": "box", "size": ["=x1-x0+2*wall", "=y1-y0+2*wall", "=inside_h+floor"], "at": ["=(x0+x1)/2", "=(y0+y1)/2", "=-floor"], "r": 4},
        {"id": "hollow", "type": "box", "op": "cut", "size": ["=x1-x0", "=y1-y0", "=inside_h+1"], "at": ["=(x0+x1)/2", "=(y0+y1)/2", 0], "r": 2},
        {"id": "uno", "type": "boss", "face": {"dir": ">Z", "near": [40, 25, 0]}, "at": MOUNTS, "d": 6, "h": "=standoff", "hole": "M2.5", "hole_depth": 6},
        {"id": "post", "type": "boss", "face": {"dir": ">Z", "near": [40, 25, 0]}, "at": CORNERS, "d": 7, "h": "=inside_h", "hole": "M3", "hole_depth": 12},
        {"id": "usb", "type": "box", "op": "cut", "size": [8, 13.5, 12.4], "at": ["=x0-wall/2", 38, "=standoff+1.6-0.75"]},
        {"id": "gland", "type": "hole", "face": ">X", "at": [[14, 22], [40, 22]], "size": 12.8, "depth": "=wall+1"},
        {"id": "inner", "type": "connector", "name": "inner_1", "origin": ["=x1", 14, 22], "z": [-1, 0, 0]},
        {"id": "inner2", "type": "connector", "name": "inner_2", "origin": ["=x1", 40, 22], "z": [-1, 0, 0]},
        {"id": "rim", "type": "connector", "name": "rim", "origin": [0, 0, "=inside_h"], "z": [0, 0, 1]}]},
    {"do": "add_part", "name": "lid", "title": "Case lid", "material": "PETG", "color": [.62, .65, .68], "features": [
        {"id": "plate", "type": "box", "size": ["=x1-x0+2*wall", "=y1-y0+2*wall", "=lid_t"], "at": ["=(x0+x1)/2", "=(y0+y1)/2", 0], "r": 4},
        {"id": "h", "type": "hole", "face": ">Z", "at": CORNERS, "size": "M3", "kind": "clearance"},
        {"id": "ease", "type": "fillet", "edges": ">Z", "r": .8},
        {"id": "under", "type": "connector", "name": "under", "origin": [0, 0, 0], "z": [0, 0, -1]}]},
    {"do": "add_bought_part", "name": "uno_r3", "library": "arduino_uno", "title": "Arduino Uno Rev3"},
    {"do": "add_bought_part", "name": "shield_board", "library": "pcb", "title": "Monitor shield"},
    {"do": "add_bought_part", "name": "gland_pg7", "library": "cable_gland", "params": {"size": "PG7"}, "title": "Cable gland PG7"},
    {"do": "add_bought_part", "name": "locknut_pg7", "library": "gland_nut", "params": {"size": "PG7"}, "title": "Locknut PG7"},
    {"do": "add_component", "part": "base", "id": "base", "ground": True},
    *[{"do": "add_component", "part": p, "id": i} for p, i in (("uno_r3", "uno"), ("shield_board", "shield"), ("lid", "lid"), ("gland_pg7", "gland_pv"), ("gland_pg7", "gland_load"),
                                                              ("locknut_pg7", "nut_pv"), ("locknut_pg7", "nut_load"))],
    {"do": "add_joint", "a": "base.uno.1", "b": "uno.under.2"}, {"do": "add_joint", "a": "uno.shield", "b": "shield.stack"}, {"do": "add_joint", "a": "base.rim", "b": "lid.under"},
    {"do": "add_joint", "a": "base.gland.1", "b": "gland_pv.seat"}, {"do": "add_joint", "a": "base.gland.2", "b": "gland_load.seat"},
    {"do": "add_joint", "a": "base.inner_1", "b": "nut_pv.bottom"}, {"do": "add_joint", "a": "base.inner_2", "b": "nut_load.bottom"},
    *[{"do": "add_screw", "hole": f"uno.hole.{i}"} for i in (2, 3, 4)],
    *[{"do": "add_screw", "hole": f"lid.h.{i}"} for i in (1, 2, 3, 4)],
]

WIRING = [
    {"do": "set_name", "name": "Solar monitor wiring"},
    sym("PV", "PV1", 0, 0, 270), sym("INA169_BREAKOUT", "U1", 14, 10), sym("LAMP", "LD1", 28, -10, 270, ohms=20), sym("F031-06", "U2", 40, 0), sym("ARDUINO_UNO", "A1", 60, 8, usb=True),
    wire("PV1.+", "U1.VIN+"), wire("U1.VIN-", "LD1.1"), wire("LD1.1", "U2.+"), wire("U1.VOUT", "A1.A0"), wire("U2.S", "A1.A1"), wire("U1.VCC", "A1.5V"),
    *[net("GND", x, y, p) for x, y, p in ((0, -6, "PV1.-"), (22, 5, "U1.GND"), (28, -16, "LD1.2"), (34, -4, "U2.GND"), (46, -4, "U2.-"), (52, 0, "A1.GND"))],
    {"do": "mark_unused", "pin": "U2.VCC"},
]


def build(name, *steps):
    d = Design.from_data(EMPTY)
    for i, c in enumerate(c for s in steps for c in s):
        try:
            out = d._one(dict(c), i)
        except Exception as e:
            raise SystemExit(f"{name}: {c}\n  {e}")
        if c["do"] == "autoroute":
            print("autoroute", out)
    p = HERE / name / "design.atlas.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(d.data, indent=1, ensure_ascii=False), encoding="utf-8")
    r = check(d)
    print(f"{name}: {len(r.errors)} errors, {len(r.warnings)} warnings")
    for f in r.findings:
        print(f"  {f.rule} {f.severity}: {f.title}. {f.message} {f.fix}")
    return d


if __name__ == "__main__":
    build("solar_wiring", WIRING)
    build("solar_monitor", CIRCUIT, BOARD, CASE)
