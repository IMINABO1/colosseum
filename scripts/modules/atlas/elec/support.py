"""What Atlas can do with each board, in words: write its program, run it in a simulation, and put it on a real one. The app and the assistant both tell it from here."""
from __future__ import annotations

from . import kits, packages, programs


def runs(board: dict | None) -> bool:
    """Whether a simulation can run its program."""
    return bool(board) and (bool(programs.chip_of(board)) or board["language"] == "python" and board.get("model") in programs.PYTHON)


def loads(board: dict | None) -> bool:
    """Whether its program can be put on a real one."""
    return bool(board) and (board["language"] == "arduino" or board["language"] == "python" and board.get("model") in programs.PYTHON)


def rows(board: dict) -> list[tuple[bool, str]]:
    """What can and can't be done with a board, for a list with ticks."""
    python, kit = board["language"] == "python", kits.of(board)
    return [(True, "Colosseum keeps its program" if python else "Colosseum writes and compiles its program"),
            (True, "Its program runs in simulations") if runs(board) else (False, "Its program can't run in simulations yet"),
            (True, f"Its program can be put on a real one {'over the network' if python else 'by USB'}") if loads(board) else (False, "Its program can't be put on a real one from here yet"),
            *([(False, f"{kit.name} have to be installed first, {kits.size(kit.down)} to download")] if kit and not kits.here(kit) else []),
            *([(False, f"Its package, {kits.core_of(board)}, isn't in the lists on this computer. Get the lists of other brands first")] if not kit and not python and kits.core_of(board) not in packages.here() else [])]


def yourself(ref: str, title: str) -> str:
    """How to get the program onto a board that Atlas can't put it on."""
    return f"{ref} is {'an' if title[0] in 'AEIOU' else 'a'} {title}, and Colosseum can't put its program on a real one yet. Export the design, then copy the program folder of {ref} to it."


DRAWN = "Colosseum can only draw this one. It can't write, run or load a program for it"      # a processor that is only a symbol


def known() -> str:
    """The boards that Atlas can write programs for."""
    from .library import DEVICES
    names = [d.title for d in DEVICES.values() if d.board]
    return f"It can write programs for {', '.join(names)} and every board under {packages.GROUP} in Parts"
