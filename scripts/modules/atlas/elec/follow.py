"""Keeps tracks, pours, waivers and your own rules pointing at the same net when a command renames it."""
from __future__ import annotations

import ast
import re
from collections import Counter

from ..rules import END

ELECTRICAL_CALLS = ("V", "I", "P")
ENDING = re.compile(rf"(?:#\d+)?(?:{END.pattern[:-1]})?$")       # which of several, and its value when it was accepted


class Follower:
    def __init__(self, data: dict, command: str, args: dict):
        pcb, rules = data["pcb"], data["rules"]
        self.copper = any(pcb.get(k) for k in ("tracks", "vias", "pours"))
        self.before = None
        self.renamed = (args.get("ref"), args.get("to")) if command == "rename_symbol" else None
        if self.copper or rules["asserts"] or rules["waive"]:
            from .circuit import Circuit
            self.wiring = self._wiring(data)
            self.before = Circuit(data).nets

    @staticmethod
    def _wiring(data):
        c = data["circuit"]
        return (sorted((k, s["type"]) for k, s in c["symbols"].items()), sorted((w["from"], w["to"]) for w in c["wires"].values()),
                sorted((k, v["net"]) for k, v in c["labels"].items()), sorted(c["junctions"]))

    def _point(self, p: str) -> str:
        if self.renamed:
            old, new = self.renamed
            if p == old or p.startswith(old + "."):
                return new + p[len(old):]
        return p

    def update(self, data: dict):
        if self.before is None or self._wiring(data) == self.wiring:
            return
        from .circuit import Circuit
        self.ckt = Circuit(data)
        self.now = {name: Counter(self.ckt.net_of[q] for p in members if (q := self._point(p)) in self.ckt.net_of) for name, members in self.before.items()}
        if self.copper:
            self._copper(data["pcb"])
        for a in data["rules"]["asserts"].values():
            a["expect"] = self._expression(a["expect"])
        waive = data["rules"]["waive"]
        for key in list(waive):
            rule, colon, ids = key.partition(":")
            end = ENDING.search(ids)[0]
            new = rule + colon + "+".join(self._name(x) for x in ids.removesuffix(end).split("+")) + end
            if new != key:
                waive[new] = waive.pop(key)

    def _name(self, text: str) -> str:
        """What a net, pin or reference is called now."""
        if text in self.now:
            return self._net(text) or text
        return self._point(text)

    def _net(self, name: str) -> str | None:
        """The net a name stands for now. If it was split, the part that kept the name, or else the biggest. None if nothing is left of it."""
        if name not in self.now:
            return name
        got = self.now[name]
        return None if not got else name if name in got else got.most_common(1)[0][0]

    def _copper(self, pcb: dict):
        split = {n for n, got in self.now.items() if len(got) > 1}
        touching = self._touching(pcb, split) if split else {}
        for table in ("tracks", "vias"):
            for key, item in list(pcb.get(table, {}).items()):
                new = touching.get(key) or self._net(item["net"])
                if new is None:
                    del pcb[table][key]
                else:
                    item["net"] = new
        for pour in pcb.get("pours", []):
            pour["net"] = self._net(pour["net"]) or pour["net"]

    def _touching(self, pcb: dict, split: set[str]) -> dict[str, str]:
        """Which half of a split net each piece of copper belongs to: the one whose pads it reaches."""
        from .board import Board, distance
        if not pcb.get("outline"):
            return {}
        items = [i for i in Board(self.ckt).items if i.kind == "pad" or i.net in split]
        side: dict[str, set] = {}
        reached = {i: {it.net} for i, it in enumerate(items) if it.kind == "pad" and it.net}
        changed = True
        while changed:
            changed = False
            for i, a in enumerate(items):
                if a.kind == "pad":
                    continue
                for j, b in enumerate(items):
                    if j in reached and i != j and set(a.layers) & set(b.layers) and not reached[j] <= reached.get(i, set()) and distance(a, b) <= .001:
                        reached[i] = reached.get(i, set()) | reached[j]
                        changed = True
        for i, it in enumerate(items):
            if it.kind != "pad" and i in reached:
                side.setdefault(it.id, set()).update(reached[i] & set(self.now[it.net]))
        return {k: next(iter(v)) for k, v in side.items() if len(v) == 1}

    def _expression(self, text: str) -> str:
        try:
            tree = ast.parse(text.strip(), mode="eval")
        except SyntaxError:
            return text
        text = text.strip()
        spots = [a for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ELECTRICAL_CALLS
                 for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        raw = text.encode()
        for a in sorted(spots, key=lambda a: -a.col_offset):
            raw = raw[:a.col_offset] + repr(self._name(a.value)).encode() + raw[a.end_col_offset:]
        return raw.decode()
