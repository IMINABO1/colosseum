"""The pins file a program includes, so its pin numbers always come from the schematic."""
from __future__ import annotations

import re
from collections import Counter

from ..doc import CommandError
from .circuit import Circuit
from .library import props_of

SUPPLY = ("power_in", "power_out", "ground")
# Chips that run a program without a board around them, and what a program calls their pins.
BARE = {"ATMEGA328P": {"language": "arduino", "fqbn": "arduino:avr:uno", "define": "ARDUINO_AVR_UNO", "menu": "Arduino UNO"}}
CODES = {"ATMEGA328P": {**{f"PD{i}": str(i) for i in range(8)}, **{f"PB{i}": str(8 + i) for i in range(6)}, **{f"PC{i}": f"A{i}" for i in range(6)}}}


def board_of(dev) -> dict | None:
    """How to compile for a part, or None if it doesn't run a program."""
    return dev and (dev.board or BARE.get(dev.type))


def programmed(ckt: Circuit) -> list[str]:
    """The parts in the circuit that run a program of yours: the boards, and the bare chips you have written one for."""
    return [r for r, dev in sorted(ckt.devices.items()) if dev and (dev.board or r in ckt.data.get("code", {}) and board_of(dev))]


def file_name(ckt: Circuit, ref: str) -> str:
    end = "py" if board_of(ckt.devices[ref])["language"] == "python" else "h"
    return f"pins.{end}" if len(programmed(ckt)) == 1 else f"pins_{ref}.{end}"


def pins_file(ckt: Circuit, ref: str) -> str:
    dev = ckt.devices.get(ref)
    board = board_of(dev)
    if board is None:
        raise CommandError(f"{ref} isn't a board that runs a program")
    modes, rows = props_of(dev, ckt.symbols[ref]).get("pins", {}), []
    for p in dev.pins:
        net = ckt.net_of[f"{ref}.{p.name}"]
        others = [m for m in ckt.pins_on(net) if not m.startswith(ref + ".")]
        if (code := p.code or CODES.get(dev.type, {}).get(p.name)) and others and not _supply(ckt, net):
            does = "input" if modes.get(p.name, "input") in ("input", "pullup") else "output"
            rows.append((p, code, _name(ckt, ref, net), f"{p.name}, {does}, wired to {', '.join(others)}." + (f" {_plain(p.note)}" if p.note else "")))
    shared = Counter(name for _, _, name, _ in rows)
    named = [(f"{name}_{p.name}" if shared[name] > 1 else name, code, about) for p, code, name, about in rows]
    python = board["language"] == "python"
    mark, line = ("#", "{}_PIN = {}") if python else ("//", "constexpr uint8_t {}_PIN = {};")
    left = [line.format(name, code) for name, code, _ in named]
    wide = max(map(len, left), default=0)
    lines = [f"{mark} {ref} in {_plain(ckt.data['name'])}. Colosseum writes this file from the schematic: change the wiring there, then export again.",
             *(_python_top(dev) if python else _arduino_top(dev, board)), ""]
    lines += [f"{a:<{wide}}  {mark} {about}" for a, (_, _, about) in zip(left, named)] or [f"{mark} Nothing is wired to its signal pins yet."]
    return "\n".join(lines) + "\n"


def _arduino_top(dev, board) -> list[str]:
    return ["#pragma once", "#include <Arduino.h>", "", f"#ifndef {board['define']}",
            f'#error "This design is for {_quoted(dev.title)}. Choose {_quoted(board.get("menu", dev.title))} as the board before compiling."', "#endif"]


def _python_top(dev) -> list[str]:
    about = [f"# {_plain(dev.board['numbers'])}"] if dev.board.get("numbers") else []
    return [*about, "from pathlib import Path", "", '_model = Path("/proc/device-tree/model")',
            f'if _model.exists() and "{_quoted(dev.board["model"])}" not in _model.read_text():',
            f'    raise RuntimeError("This design is for {_quoted(dev.title)}, but this is a different computer.")']


def _quoted(text: str) -> str:
    return _plain(text).replace('"', "'")


def _plain(text: str) -> str:
    for sign, word in (("Ω", "ohm"), ("µ", "u"), ("°", " degrees ")):
        text = text.replace(sign, word)
    return " ".join(re.sub(r"[^ -~]", " ", text).replace("\\", " ").split())


def _supply(ckt, net) -> bool:
    return any(ckt.pin(m).type in SUPPLY for m in ckt.pins_on(net)) or net.upper() in ("GND", "0V")


def _word(text: str) -> str:
    word = re.sub(r"[^A-Z0-9]+", "_", text.upper()).strip("_") or "NET"
    return f"N_{word}" if word[0].isdigit() else word


def _name(ckt, ref, net) -> str:
    """The net's label; else the chip pin on it; else what is on the other side of a resistor; else the parts on it."""
    if ckt.names[net]:
        return _word(ckt.names[net][0])
    others = [m for m in ckt.pins_on(net) if not m.startswith(ref + ".")]
    if found := _chip_pin(ckt, others):
        return found
    for m in others:
        r = m.partition(".")[0]
        if ckt.devices[r].type != "R":
            continue
        far = next(ckt.net_of[f"{r}.{p.name}"] for p in ckt.devices[r].pins if f"{r}.{p.name}" != m)
        if far == net or _supply(ckt, far) and not ckt.names[far] or far.upper() in ("GND", "0V"):
            continue
        beyond = [x for x in ckt.pins_on(far) if x.partition(".")[0] not in (r, ref)]
        if ckt.names[far] and not _supply(ckt, far):
            return _word(ckt.names[far][0])
        if found := _chip_pin(ckt, beyond):
            return found
        if parts := sorted({x.partition(".")[0] for x in beyond}):
            return _word(f"{ckt.devices[parts[0]].type}_{parts[0]}")
    parts = sorted({m.partition(".")[0] for m in others})
    return _word(f"{ckt.devices[parts[0]].type}_{parts[0]}" if len(parts) == 1 else "_".join(parts))


def _chip_pin(ckt, pins) -> str | None:
    return next((_word(m.replace(".", "_")) for m in pins if ckt.pin(m).type in ("output", "input", "bidirectional", "open_collector")), None)
