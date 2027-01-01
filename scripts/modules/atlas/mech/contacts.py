"""Parts that are meant to touch: a hook in its catch, a foot on the floor, a lid on its stop. Whoever designs them says so, because the shapes alone can't tell a latch from a mistake."""
from __future__ import annotations

from ..doc import CommandError, Design, check_id, command, fresh_id, get


def of(data: dict) -> dict[str, dict]:
    return data["rules"].get("contacts", {})


@command
def add_contact(d: Design, id: str, a: str, b: str, why: str, parts: bool = False, stop: bool = False):
    """Say that two components are meant to touch, such as a hook and its catch, a foot and the floor, or a lid and its stop. "Hits something as it moves" then lets them press on each other where they are against each other as they stand, and still looks for what else is hit behind them.
    parts: a and b name parts, and it counts between every component of the one and every component of the other. stop: they may also meet anywhere else on the way, such as a lid that swings onto its stop. why: what the contact is for. They still can't be in the same space as they stand, and how hard they press isn't checked."""
    if not why.strip():
        raise CommandError("say why they are meant to touch")
    table, what = (d.data["parts"], "part") if parts else (d.data["assembly"]["components"], "component")
    for x in (a, b):
        get(table, x, what)
    if a == b and not parts:
        raise CommandError("a contact is between two components")
    d.data["rules"].setdefault("contacts", {})[check_id(id)] = {"a": a, "b": b, **({"parts": True} if parts else {}), **({"stop": True} if stop else {}), "why": why.strip()}


@command
def remove_contact(d: Design, id: str):
    """Take back that two things are meant to touch."""
    table = of(d.data)
    get(table, id, "contact")
    del table[id]
    if not table:
        del d.data["rules"]["contacts"]


class Meant:
    """Which contact a pair of components belongs to, if any."""

    def __init__(self, data: dict):
        self.part = {k: c["part"] for k, c in data["assembly"]["components"].items()}
        self.single, self.kinds, self.stops = {}, {}, {id for id, c in of(data).items() if c.get("stop")}
        for id, c in of(data).items():
            (self.kinds if c.get("parts") else self.single).setdefault(frozenset((c["a"], c["b"])), id)
        self.lost = [id for id, c in of(data).items() if not {c["a"], c["b"]} <= (set(self.part.values()) if c.get("parts") else set(self.part))]

    def __call__(self, a: str, b: str) -> str | None:
        if not self.single and not self.kinds:
            return None
        return self.single.get(frozenset((a, b))) or self.kinds.get(frozenset((self.part.get(a, a), self.part.get(b, b))))


def to_say(data: dict, pairs: list, why: str) -> list[dict]:
    """The commands that say these pairs are meant to touch: one for each two parts that are in it more than once, and otherwise one for the two components."""
    comps, kinds = data["assembly"]["components"], {}
    for a, b in dict.fromkeys(tuple(sorted(p)) for p in pairs):
        kinds.setdefault(tuple(sorted((comps[a]["part"], comps[b]["part"]))), []).append((a, b))
    taken, out = set(of(data)), []
    for kind, some in kinds.items():
        a, b = kind if len(some) > 1 else some[0]
        taken.add(id := fresh_id(taken, f"{a}_on_{b}_"))
        out.append({"do": "add_contact", "id": id, "a": a, "b": b, "why": why, **({"parts": True} if len(some) > 1 else {})})
    return out


def in_words(data: dict, met: dict[str, int]) -> list[str]:
    """Each contact that is meant, and in how many places parts meet there as they move."""
    return [f"{c['a']} and {c['b']} are meant to touch{', all of them' if c.get('parts') else ''}{', also after moving' if c.get('stop') else ''}: {c['why']}. " + (f"They meet in {n} place{'s' * (n != 1)} as things move." if (n := met.get(id, 0)) else "Nothing makes them meet as things move.") for id, c in of(data).items()]
