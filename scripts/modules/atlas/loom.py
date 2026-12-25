"""How the versions of a design grow out of each other: a thread for each line of work, forking where someone went back and tried something else."""
from __future__ import annotations

from dataclasses import dataclass, field

from .versions import Version


@dataclass
class Knot:
    """One state of the design. Going back to a version makes a new version of the same state, so a knot can stand for several."""
    version: Version
    parent: "Knot | None"
    thread: int
    depth: int                  # steps from the first version
    lane: int = 0               # which line it is drawn on; 0 is the first thread's, and they go up and down from there
    name: str = ""
    number: int = 0             # the version that has the name, or would get it
    children: list["Knot"] = field(default_factory=list)
    lived: bool = False         # the design as it is now came through here

    @property
    def tip(self) -> bool:
        return all(c.thread != self.thread for c in self.children)


@dataclass
class Loom:
    knots: list[Knot]           # in the order they were made
    at: dict[int, Knot]         # by version number
    now: Knot | None

    @property
    def deep(self) -> int:
        return max((k.depth for k in self.knots), default=0)

    @property
    def lanes(self) -> tuple[int, int]:
        rows = [k.lane for k in self.knots] or [0]
        return min(rows), max(rows)

    @property
    def threads(self) -> int:
        return len({k.thread for k in self.knots})


def weave(log: list[Version], now: int) -> Loom:
    """The knots and threads of these versions. A thread keeps its place when others are added after it."""
    knots, state, made, at = [], {}, {}, {}
    threads = 0
    for v in log:
        k = state.get(v.tree)
        if k is None:
            parent = made.get(v.start)
            if parent is None or parent.children:
                thread, threads = threads, threads + 1
            else:
                thread = parent.thread
            k = state[v.tree] = Knot(v, parent, thread, parent.depth + 1 if parent else 0)
            knots.append(k)
            if parent:
                parent.children.append(k)
        if v.name or not k.name:
            k.name, k.number = v.name, v.number
        made[v.id] = at[v.number] = k
    _place(knots, threads)
    here = k = at.get(now)
    while k:
        k.lived, k = True, k.parent
    return Loom(knots, at, here)


def _place(knots: list[Knot], threads: int):
    """Give each thread the free line nearest to the one it forks from."""
    rows: list[list[Knot]] = [[] for _ in range(threads)]
    for k in knots:
        rows[k.thread].append(k)
    taken: dict[int, list[tuple[float, float]]] = {}
    for i, row in enumerate(rows):
        parent = row[0].parent
        base, a, b = parent.lane if parent else 0, parent.depth if parent else -1, row[-1].depth + 1
        side = (base > 0) - (base < 0) or (1 if i % 2 else -1)
        lane, away = base, 0
        while (away == 0 and parent) or any(a < y and x < b for x, y in taken.get(lane, ())):
            away += 1
            lane = base + side * away if base else side * ((away + 1) // 2) * (1 if away % 2 else -1)      # on both sides of the first thread, outwards from any other
        taken.setdefault(lane, []).append((a, b))
        for k in row:
            k.lane = lane
