"""Other circumstances than the design's own, for one movement: another floor, a battery that has run down, something it carries, or a wire that has come off."""
from __future__ import annotations

import copy

from ..doc import CommandError, get, real
from ..elec import cells
from ..elec.circuit import Circuit
from ..elec.firmware import pins_file
from ..elec.library import props_of
from .surroundings import _material, surroundings

KINDS = {"floor": "what the floor is made of", "battery": "how much charge a battery has left, in %", "load": "grams fixed on top of a part", "loose": "pins whose wire has come off"}
SOFT = ("carpet", "fabric")


def checked(data: dict, under: dict | None) -> dict:
    """The circumstances, written one way, without those that change nothing."""
    under = under or {}
    if not isinstance(under, dict) or (odd := set(under) - set(KINDS)):
        raise CommandError(f"under takes {', '.join(f'{k} ({v})' for k, v in KINDS.items())}" + (f", not {', '.join(sorted(odd))}" if isinstance(under, dict) else ""))
    out, ckt = {}, None
    if under.get("floor"):
        if not surroundings(data).floor:
            raise CommandError("there is no floor in this design's surroundings, so it can't be another one")
        out["floor"] = _material(under["floor"])
    if under.get("battery"):
        ckt = Circuit(data)
        out["battery"] = {}
        for ref, left in _table(under["battery"], "battery", '{"BT1": 30}').items():
            if pack(data, ref, ckt) is None:
                raise CommandError(f"{ref} isn't a battery that runs down here. Give it capacity_mah and chemistry first")
            out["battery"][ref] = real(left, f"battery {ref}", least=0, most=100)
    if under.get("load"):
        out["load"] = {}
        for id, grams in _table(under["load"], "load", '{"base": 300}').items():
            get(data["assembly"]["components"], id, "component")
            out["load"][id] = real(grams, f"load {id}", over=0, most=1e6)
    if under.get("loose"):
        ckt = ckt or Circuit(data)
        pins = [under["loose"]] if isinstance(under["loose"], str) else list(under["loose"])
        for pin in pins:
            if not isinstance(pin, str) or pin not in ckt.net_of or "." not in pin:
                raise CommandError(f"there is no pin {pin!r}; loose takes pins such as US1.TRIG")
            if not _ends(data, pin):
                raise CommandError(f"nothing is wired to {pin}")
        out["loose"] = sorted(set(pins))
    return out


def _table(v, name: str, such: str) -> dict:
    if not isinstance(v, dict):
        raise CommandError(f"{name} has a value for each, such as {such}")
    return v


def _ends(data: dict, pin: str) -> list[tuple[str, str]]:
    return [(w, end) for w, x in data["circuit"]["wires"].items() for end in ("from", "to") if x[end] == pin]


def pack(data: dict, ref: str, ckt: Circuit | None = None):
    ckt = ckt or Circuit(data)
    return cells.pack(props_of(ckt.devices[ref], ckt.symbols[ref])) if ckt.devices.get(ref) else None


def put(data: dict, under: dict | None) -> dict:
    """The design in these circumstances. What it carries isn't in it, because it is no part of the design."""
    under = checked(data, under)
    if not set(under) - {"load"}:
        return data
    data = copy.deepcopy(data)
    if "floor" in under:
        data["surroundings"]["floor_material"] = under["floor"]
    for ref, left in under.get("battery", {}).items():
        data["circuit"]["symbols"][ref].setdefault("props", {})["charge"] = left
    if "loose" in under:
        ckt, c = Circuit(data), data["circuit"]
        for ref, files in data.get("code", {}).items():
            if ckt.devices.get(ref):
                files["pins"] = pins_file(ckt, ref)        # its program was made while the wire was still on
        for i, pin in enumerate(under["loose"]):
            c["junctions"][f"LOOSE{i}"] = {"at": [0, 0]}
            for w, end in _ends(data, pin):
                c["wires"][w][end] = f"LOOSE{i}"
    return data


def in_words(under: dict | None) -> str:
    """Such as "on carpet, with 300 g on base". Nothing if they are the design's own."""
    u = under or {}
    return ", ".join([*([f"on {u['floor']}"] if u.get("floor") else []), *(f"with {ref} at {left:g} %" for ref, left in u.get("battery", {}).items()),
                      *(f"with {g:g} g on {id}" for id, g in u.get("load", {}).items()), *(f"with the wire off {pin}" for pin in u.get("loose", ()))])


def notes(under: dict) -> list[str]:
    out = [f"This was {in_words(under)}, not as the design is."] if under else []
    if under.get("floor") in SOFT:
        out.append(f"How much {under['floor']} brakes a rolling wheel isn't simulated, only how it grips, so a real robot will go slower and less far on it.")
    return out
