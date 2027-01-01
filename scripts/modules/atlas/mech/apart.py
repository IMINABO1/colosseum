"""How an assembly comes apart, one straight path at a time. Backwards, that is how it goes together."""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np

from .model import _laid, _mat, _once, known, seen_from

AXES = ((0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
TURNS = ("revolute", "slider", "cylindrical")


class Apart:
    """Takes parts out one by one. Parts that can't leave alone are taken out together, and that piece is then taken apart by itself.
    What is still stuck then moves on its own hinge or slide, hooks that are joined to what they hold first.

    Taking more away never blocks a path, so whatever comes out first, the same parts are left in the end."""

    def __init__(self, m):
        self.m = m
        items = [c for c in m.components.values() if c.placed]
        self.names = [c.id for c in items]
        self.row = {k: i for i, k in enumerate(self.names)}
        self.parts = items
        self.at, self.mesh, self.boxes = _laid(items)
        self.ground = {k for k, c in m.data["assembly"]["components"].items() if c.get("ground")}
        self.screws = {j.ends[0][0]: j for j in m.joints.values() if j.type == "fastener"}
        self.held: dict = {}                    # the screws that go through a part or into it
        for j in self.screws.values():
            for e in j.ends[1:]:
                self.held.setdefault(e[0], []).append(j.ends[0][0])
        self.turned: dict[str, float] = {}      # the joints that had to move, and to where
        self.steps: list = []                   # (part, way), or (parts that leave together, way) and then how those come apart
        self.stuck: list[str] = []
        self.moves = [0] * len(items)           # how often each part was moved, so that what was found out about the others still counts
        self.swung: list[list[int]] = []        # the parts that moved, each time
        self._blocked: dict = {}
        self._bound: dict = {}                  # parts that have to leave with this one, while they are all there
        self._lines: dict = {}
        self._leads: dict = {}
        self._outlines: dict = {}
        self._met: dict = {}
        self._carried: dict = {}
        self.take(set(self.names))

    def take(self, left: set[str]):
        while len(left) > 1:
            if self._singly(left):
                continue
            if not (self._together(left, 2, 8) or self._let_go(left) or self._together(left, 16, len(left))):
                self.stuck += [k for k in self.names if k in left and k not in self.ground]
                return

    def _singly(self, left) -> bool:
        any_out = False
        for k in sorted(left, key=lambda k: (k in self.ground, k not in self.screws, -self.boxes[self.row[k]][5], self.row[k])):
            if len(left) == 1 or k in self.ground and any(o not in self.ground for o in left) or any(s in left for s in self.held.get(k, ())):
                continue
            for way in self._ways(k):
                here = k, way, self.moves[self.row[k]]
                if (was := self._blocked.get(here)) and was[0] in left and was[1] == self.moves[self.row[was[0]]]:
                    continue
                hit = next(self._hits(k, way, left), None)
                if hit is None:
                    self.steps.append((k, way))
                    left.discard(k)
                    any_out = True
                    break
                self._blocked[here] = hit, self.moves[self.row[hit]]
        return any_out

    def _together(self, left, most, limit) -> bool:
        """Takes out parts that can leave as one piece, small pieces first: of so many parts, then twice as many, up to the limit."""
        while most < 2 * limit:
            any_out = False
            for k in sorted(left - self.ground, key=self.row.get):
                if k not in left or len(left) < 2:
                    continue
                for way in self._ways(k):
                    if parts := self._with(k, way, left, min(most + 1, len(left))):
                        self.steps.append((tuple(sorted(parts, key=self.row.get)), way) if len(parts) > 1 else (k, way))
                        left -= parts
                        self.take(parts)
                        any_out = True
                        break
            if any_out:
                return True
            most *= 2
        return False

    def _with(self, k, way, left, fewer) -> set[str] | None:
        """This part and everything it pushes ahead of it, if that is fewer than so many and nothing grounded."""
        tied, then = self._bound.get((k, way), (None, 0))
        if tied and tied <= left and (len(tied) >= fewer or tied & self.ground) and then == self._moved(tied):
            return None
        out, todo = {k}, [k]
        while todo:
            a = todo.pop(0)
            along = [s for s in self.held.get(a, ()) if s in left] + ([e[0] for e in self.screws[a].ends[1:]] if a in self.screws else [])
            for b in itertools.chain(along, self._hits(a, way, left)):
                if b in out or b not in left:
                    continue
                out.add(b)
                if b in self.ground or len(out) >= fewer:
                    self._bound[k, way] = out, self._moved(out)
                    return None
                todo.append(b)
        return out

    def _moved(self, parts) -> int:
        return sum(self.moves[self.row[k]] for k in parts)

    def _ways(self, k) -> list[tuple]:
        here = k, self.moves[self.row[k]]
        if here not in self._leads:
            self._leads[here] = self._look_ways(k)
        return self._leads[here]

    def _look_ways(self, k) -> list[tuple]:
        c = self.m.components[k]
        if k in self.screws:
            return [tuple((-_mat(c.world(self.screws[k].ends[0][1]))[:, 2]).tolist())]
        j = self.m.joints.get(c.via) if c.via else None
        z = _mat(self.m.components[j.ends[0][0]].world(j.ends[0][1]))[:, 2] if j else None
        own = self.at[self.row[k]][:, :3]
        out = {}
        for d in (*((z, -z) if j else ()), *AXES, *(s * own[:, i] for i in range(3) for s in (1, -1))):
            d = tuple(float(x) for x in d)
            out.setdefault(tuple(round(x, 6) + 0.0 for x in d), d)
        return list(out.values())

    def _hits(self, k, way, left):
        """The parts it would run into on its way out."""
        i = self.row[k]
        thread = self.screws[k].ends[-1][0] if k in self.screws else None
        for r, start, end in self._in_line(i, way):
            if self.names[r] in left and self.names[r] != thread and self._meet(i, r, way, start, end):
                yield self.names[r]

    def _in_line(self, i, way) -> list[tuple]:
        """The parts whose box its own box goes through on the way out, and from where to where."""
        here = i, way, self.moves[i]
        if here in self._lines:
            line, seen = self._lines[here]
            if seen < len(self.swung):
                rows = set().union(*self.swung[seen:])
                line = sorted([x for x in line if x[0] not in rows] + [x for r in rows if (x := self._crosses(i, r, way))], key=lambda x: (x[1], x[0]))
                self._lines[here] = line, len(self.swung)
        else:
            a, b, d = self.boxes[i], self.boxes, np.array(way)
            flat = np.abs(d) < 1e-9
            with np.errstate(divide="ignore", invalid="ignore"):
                enter = np.where(d > 0, b[:, :3] - a[3:], b[:, 3:] - a[:3]) / d
                leave = np.where(d > 0, b[:, 3:] - a[:3], b[:, :3] - a[3:]) / d
            start, end = np.maximum(0, enter[:, ~flat].max(1)), leave[:, ~flat].min(1)
            on = (end > start) & ~(flat & ((a[:3] >= b[:, 3:]) | (b[:, :3] >= a[3:]))).any(1)
            on[i] = False
            rows = np.flatnonzero(on)
            line = [(int(r), float(start[r]), float(end[r])) for r in rows[np.argsort(start[rows], kind="stable")]]
            self._lines[here] = line, len(self.swung)
        return line

    def _crosses(self, i, r, way) -> tuple | None:
        """The same for one other part."""
        a, b, start, end = self.boxes[i].tolist(), self.boxes[r].tolist(), 0.0, math.inf
        for n, d in enumerate(way):
            if abs(d) < 1e-9:
                if a[n] >= b[n + 3] or b[n] >= a[n + 3]:
                    return None
            else:
                near, far = (b[n] - a[n + 3]) / d, (b[n + 3] - a[n]) / d
                start, end = max(start, min(near, far)), min(end, max(near, far))
        return (r, start, end) if end > start else None

    def _meet(self, i, r, way, start, end) -> bool:
        """Whether one part runs into another, going this way until it is past it."""
        here = i, r, way, self.moves[i], self.moves[r]
        if here not in self._met:
            self._met[here] = self._look_meet(i, r, way, start, end)
        return self._met[here]

    def _look_meet(self, i, r, way, start, end) -> bool:
        me, its, d = self.parts[i], self.parts[r], np.array(way)
        key = "leaves", me.serial, its.serial, seen_from(self.at[i], self.at[r], 3), (np.round(self.at[i][:, :3].T @ d, 3) + 0.0).tobytes()
        return known(key, lambda: (self._outline(i, way) ^ self._outline(r, way)).area() >= 5e-4 and self._runs_into(i, r, d, start, end))

    def _outline(self, r, way):
        """A part's outline as seen along a direction, laid out the same way for every part. What doesn't overlap there never meets."""
        here = r, way, self.moves[r]
        if here not in self._outlines:
            built, at = self.parts[r].built, self.at[r]
            own = tuple((np.round(at[:, :3].T @ way, 9) + 0.0).tolist())
            flat = _once(built, f"outline {own}", lambda: self.parts[r].mesh.transform(np.column_stack([_across(own), np.zeros(3)])).project())
            to = _across(way)[:2]
            self._outlines[here] = flat.transform(np.column_stack([to @ at[:, :3] @ _across(own)[:2].T, to @ at[:, 3]]))
        return self._outlines[here]

    def _runs_into(self, i, r, d, start, end) -> bool:
        mesh, other = self.mesh[i], self.mesh[r]
        size = self.boxes[i][3:] - self.boxes[i][:3]
        step = max(1.0, float(size.min()) / 2)
        most = max(.05, _once(self.parts[i].built, "bulk", lambda: self.parts[i].mesh.volume()) * 1e-4) + (mesh ^ other).volume()
        n = max(2, math.ceil((end - start) / step))
        middle_first = sorted(range(1, n), key=lambda i: (-(math.gcd(i, 1 << n.bit_length())), abs(2 * i - n)))
        for s in (*(start + (end - start) * i / n for i in middle_first), *(s for s in (.15, .5) if start < s < end)):
            if (mesh.translate(tuple(d * s)) ^ other).volume() > most:
                return True
        return False

    def _let_go(self, left) -> bool:
        """Moves the hooks that are joined to what they hold as far away as they go. If there are none, everything else that is on a hinge or a slide."""
        joints = [j for j in self.m.joints.values() if j.type in TURNS and j.id not in self.turned]
        return self._swing([(j, self.m.locked[j.id]) for j in joints if j.id in self.m.locked], left) or self._swing([(j, self._on(j)) for j in joints if j.id not in self.m.locked], left)

    def _on(self, j) -> list[str]:
        if j.id not in self._carried:
            self._carried[j.id] = self.m.moved_by(j)
        return self._carried[j.id]

    def _swing(self, joints, left) -> bool:
        any_moved = False
        for j, whole in joints:
            if not (arm := [k for k in whole if k in left]):
                continue
            self.turned[j.id] = j.value
            place, _ = self.m.motion(j, whole)
            rows = [self.row[k] for k in arm]
            best = max((self._free_to(j, place, rows, way, left) for way in (1, -1)), key=lambda v: abs(v - j.value))
            if abs(best - j.value) < 1:
                continue
            self.turned[j.id], T = best, place(best)
            for r in rows:
                self.at[r] = np.column_stack([T[:, :3] @ self.at[r][:, :3], T[:, :3] @ self.at[r][:, 3] + T[:, 3]])
                self.mesh[r] = self.mesh[r].transform(T)
                self.boxes[r] = self.mesh[r].bounding_box()
                self.moves[r] += 1
            self.swung.append(rows)
            any_moved = True
        return any_moved

    def _free_to(self, j, place, rows, way, left) -> float:
        """The last value a joint reaches this way before what is on it runs into something."""
        lim = j.data.get("limits") or ((j.value - 180, j.value + 180) if j.type == "revolute" else (j.value - 50, j.value + 50))
        end = lim[way > 0]
        if (end - j.value) * way <= 0:
            return j.value
        points = np.vstack([self.mesh[r].to_mesh().vert_properties[:, :3] for r in rows])
        T = place(j.value + 1)
        pace = float(np.linalg.norm(points @ T[:, :3].T + T[:, 3] - points, axis=1).max())     # mm for each degree or millimetre
        others = np.array([self.row[k] for k in left if self.row[k] not in rows], int)
        rest, v = {}, j.value
        for x in np.linspace(j.value, end, max(2, math.ceil(abs(end - j.value) * pace / .5) + 1)):
            T = place(float(x))
            for r in rows:
                mesh = self.mesh[r].transform(T)
                box = np.array(mesh.bounding_box())
                its = self.boxes[others]
                for o in others[((box[:3] < its[:, 3:]) & (its[:, :3] < box[3:])).all(1)]:
                    shared = (mesh ^ self.mesh[o]).volume()
                    if shared > rest.setdefault((r, int(o)), shared if x == j.value else 0.0) + .05:
                        return v
            v = float(x)
        return v


@functools.lru_cache(4096)
def _across(d: tuple) -> np.ndarray:
    """Three directions at right angles, one on each row, the last one along d."""
    d = np.array(d) / np.linalg.norm(d)
    u = np.cross(np.eye(3)[int(np.argmin(np.abs(d)))], d)
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(d, u), d])


def boxes_of(m) -> dict[str, list[float]]:
    """The space each component takes where it is, as its lowest and highest corner."""
    return {k: [float(x) for x in c.mesh.transform(_mat(c.loc)).bounding_box()] for k, c in m.components.items()}


def exploded(boxes: dict, steps, only=None) -> dict[str, np.ndarray]:
    """How far each component goes at full explosion, following the way it comes apart.
    only: the components that come out. Those next to each other come apart together, in the nearest free place beside the rest, which stays where it is."""
    names = list(boxes)
    row = {k: i for i, k in enumerate(names)}
    boxes = np.array([boxes[k] for k in names], float).reshape(-1, 6)
    if only is None or set(names) <= set(only):
        return dict(zip(names, _spread(boxes, row, steps, np.ones(len(names), bool))))
    out = {}        # the way each one really leaves the whole
    for parts, way in steps:
        for k in [parts] if isinstance(parts, str) else parts:
            if k in only:
                out.setdefault(row[k], tuple(way))
    off, rest = np.zeros((len(names), 3)), np.array([i not in out for i in range(len(names))], bool)
    for some in _beside(boxes, sorted(out)):
        goes = np.zeros(len(names), bool)
        goes[some] = True
        off[some] = _spread(boxes, row, steps, goes)[some]
        off[some] += _free(boxes[some] + np.tile(off[some], 2), boxes[rest] + np.tile(off[rest], 2), boxes[some], {out[i] for i in some})
        rest[some] = True
    return dict(zip(names, off))


def _beside(boxes, rows) -> list[list[int]]:
    """These rows, sorted into bunches that touch."""
    left, bunches = list(rows), []
    while left:
        bunch, new = [], [left.pop(0)]
        while new:
            bunch += new
            at = boxes[new]
            new = [i for i in left if ((boxes[i, :3] < at[:, 3:] + 1) & (boxes[i, 3:] > at[:, :3] - 1)).all(1).any()]
            left = [i for i in left if i not in new]
        bunches.append(sorted(bunch))
    return bunches


def _free(own, others, home, ways) -> np.ndarray:
    """The shortest move that takes these boxes clear of the others. ways: how they really come out, so another way has to be three times as short."""
    room = min(float((home[:, 3:].max(0) - home[:, :3].min(0)).max()), 60) * .25 + 6
    best, least = np.zeros(3), np.inf
    for way in [*ways, *(w for w in AXES if w not in ways)]:
        ax, worth = int(np.argmax(np.abs(way))), 1 if way in ways else 3
        step, far = np.array(way) / abs(way[ax]), 0.0
        while far * worth < least:
            at = own + np.tile(step * far, 2)
            hit = ((at[:, None, :3] < others[None, :, 3:] + 1) & (at[:, None, 3:] > others[None, :, :3] - 1)).all(2)
            if not hit.any():
                best, least = step * far, far * worth
                break
            i, j = np.nonzero(hit)
            far += float((others[j, ax + 3] - at[i, ax] if step[ax] > 0 else at[i, ax + 3] - others[j, ax]).max()) + room
    return best


def _spread(boxes, row, steps, goes) -> np.ndarray:
    """How far each row goes to come clear of those that are still together. goes: the rows that count, as if the others weren't there."""
    off = np.zeros((len(boxes), 3))
    todo, levels = [], [np.ones(len(boxes), bool)]
    for parts, way in steps:
        rows = [row[k] for k in ([parts] if isinstance(parts, str) else parts)]
        while not levels[-1][rows].all():
            levels.pop()
        levels[-1][rows] = False
        todo.append(([r for r in rows if goes[r]], np.array(way), np.flatnonzero(levels[-1] & goes)))
        if len(rows) > 1:
            inside = np.zeros(len(boxes), bool)
            inside[rows] = True
            levels.append(inside)
    for rows, way, stay in reversed(todo):
        if not len(stay) or not rows:
            continue
        own, its = boxes[rows] + np.tile(off[rows], 2), boxes[stay] + np.tile(off[stay], 2)
        low, high, ax = own[:, :3].min(0), own[:, 3:].max(0), int(np.argmax(np.abs(way)))
        beside = [i for i in range(3) if i != ax]
        near = its[((low[beside] < its[:, 3:][:, beside] + 1) & (high[beside] > its[:, beside] - 1)).all(1)]
        if len(near):
            size = min(float((high - low).max()), 60) * .25 + 6
            gap = near[:, ax + 3].max() - low[ax] if way[ax] > 0 else high[ax] - near[:, ax].min()
            off[rows] += way / abs(way[ax]) * max(0.0, float(gap + size))
    return off
