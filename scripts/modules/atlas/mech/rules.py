"""Mechanical rules. Each mirrors an electrical one: two solids in one place is a short circuit, a part
nothing holds is an open circuit, a motor that can't lift its load is an undervoltage."""
from __future__ import annotations

import math

import numpy as np

from ..rules import WARNING, found, rule
from . import contacts, gdt, stack  # noqa: F401
from .model import MATERIALS, _aabb, _mat, _once, _touch, known, material, material_name, seen_from
from .part import THREADS

SCREW_PROOF_MPA = 450.0  # A2-70 stainless, 0.2 % proof
UNDER = .15              # how far beside its axle a wheel can touch the floor and still count as standing there, as a share of its radius: a wheel in the model is a polygon


@rule("M01", "Two parts in the same space", "mech", overlap_mm3=0.05)
def interference(ctx):
    """Solid parts can't pass through each other. A screw's thread in its own tapped hole is the one exception."""
    for o in ctx.model.overlaps():
        if o["volume"] < ctx.limit("M01", "overlap_mm3"):
            continue
        size = [o["box"][i + 3] - o["box"][i] for i in range(3)]
        ax = int(np.argmin(size))
        yield found(f"{o['a']} and {o['b']} overlap by {o['volume']:.2f} mm³, up to {size[ax]:.2f} mm deep along {'XYZ'[ax]}.",
                    f"Move one of them {size[ax]:.2f} mm along {'XYZ'[ax]}, or cut a pocket for it.", measured=round(o["volume"], 3),
                    limit=ctx.limit("M01", "overlap_mm3"), unit="mm³", parts=[o["a"], o["b"]], box=o["box"])


@rule("M02", "Nothing holds this part", "mech", touch_mm=0.2, clearance_mm=0.5)
def floating(ctx):
    """A component with no joint path to the grounded one is hanging in mid-air. So is one whose joint spans empty space,
    and a screw that ends in no thread holds nothing."""
    m = ctx.model
    grounded = [k for k, c in ctx.data["assembly"]["components"].items() if c.get("ground")]
    if m.components and not grounded:
        yield found("No component is grounded, so nothing has a fixed position.", "Ground the base part.")
        return
    for c in m.floating:
        yield found(f"{c} isn't joined to anything that leads back to {grounded[0]}.", "Join it with a joint or a fastener.", parts=[c])
    yield from _across_a_gap(ctx, m)
    for j in m.joints.values():
        if j.type == "fastener" and not j.data.get("into") and m.components[j.ends[0][0]].placed and not _nut_on(m, j):
            sc = j.ends[0][0]
            yield found(f"{sc} goes through {', '.join(j.data['through'])} and ends in nothing threaded, so it clamps nothing.",
                        "Give it a tapped hole to end in (into), or put a nut on its end.", title="Screw holds nothing", joints=[j.id], parts=[sc])


def _across_a_gap(ctx, m):
    """Joints whose two parts neither touch nor stand on something that touches both."""
    pile: dict = {}         # for each tolerance, the parts that touch each other directly or through others
    for j in m.joints.values():
        if j.type == "fastener":
            continue
        a, b = j.ends[0][0], j.ends[1][0]
        if a == b or not (m.components[a].placed and m.components[b].placed):
            continue
        tol = ctx.limit("M02", "touch_mm" if j.type == "rigid" else "clearance_mm")
        if tol not in pile:
            touching, pile[tol] = m.touching(tol), {}
            for k in touching:
                todo = [k] if k not in pile[tol] else []
                while todo:
                    if (o := todo.pop()) not in pile[tol]:
                        pile[tol][o] = k
                        todo += touching[o]
        if pile[tol][a] != pile[tol][b]:
            gap = m.components[a].shape.distance_to(m.components[b].shape)
            yield found(f"{j.id} holds {b} {gap:.1f} mm away from {a} with nothing in between.", "Close the gap, or put a spacer, standoff or bearing there.",
                        title="Joined across empty space", measured=round(gap, 2), limit=tol, unit="mm", joints=[j.id], parts=[a, b])


def _nut_on(m, j) -> bool:
    sc, scon = j.ends[0]
    s, axis = m.components[sc].connector(scon), m.components[sc].world(scon)
    for c in m.components.values():
        if c.id == sc or not c.placed:
            continue
        for name, k in c.built.connectors.items():
            if k.kind == "hole" and k.thread and k.thread == s.thread:
                p = (axis.inverse() * c.world(name)).position
                if math.hypot(p.X, p.Y) < .2 and 0 < p.Z <= (s.depth or 0) + .01:
                    return True
    return False


@rule("M03", "Joint doesn't fit together", "mech", align_mm=0.05, tilt_deg=0.2)
def mismatch(ctx):
    """The two sides of a joint must match: hole and shaft size, thread, and position."""
    m = ctx.model
    m.meshes  # noqa: B018  finds the gears that don't meet
    for jid, why in {**m.joint_errors, **m.mesh_errors}.items():
        yield found(f"{jid}: {why}", "Pick connectors that exist on both parts.", joints=[jid])
    for j in m.joints.values():
        if j.type == "fastener":
            yield from _fastener_fit(ctx, j)
            continue
        (ac, an), (bc, bn) = j.ends
        A, B = m.components[ac].connector(an), m.components[bc].connector(bn)
        kinds = {A.kind, B.kind}
        if kinds == {"hole", "shaft"}:
            (hole, hn), (shaft, sn) = ((A, f"{ac}.{an}"), (B, f"{bc}.{bn}")) if A.kind == "hole" else ((B, f"{bc}.{bn}"), (A, f"{ac}.{an}"))
            gap = hole.d - shaft.d
            if hole.thread and shaft.thread and hole.thread != shaft.thread:
                yield found(f"{sn} is {shaft.thread} and {hn} is {hole.thread}.", "Use the same thread.", joints=[j.id], parts=[ac, bc])
            elif j.type == "rigid" and gap > .3001 and not hole.thread:
                yield found(f"{sn} (Ø{shaft.d:g}) is loose in {hn} (Ø{hole.d:g}): {gap:.2f} mm of play and nothing locks it.",
                            "Tighten the hole, or add a set screw or clamp.", severity=WARNING, title="Loose fit", measured=round(gap, 3), limit=.3, unit="mm",
                            joints=[j.id], parts=[ac, bc])
            elif j.type != "rigid" and gap < .02:
                yield found(f"{sn} (Ø{shaft.d:g}) can't turn or slide in {hn} (Ø{hole.d:g}); it needs a clearance fit.",
                            f"Open the hole to Ø{shaft.d + .1:g}.", measured=round(gap, 3), limit=.02, unit="mm", joints=[j.id], parts=[ac, bc])
        elif A.kind == B.kind and A.kind in ("hole", "shaft") and not (A.kind == "hole" and j.type == "rigid"):
            yield found(f"{j.id} joins a {A.kind} to a {B.kind}.", "Join a shaft to a hole.", joints=[j.id], parts=[ac, bc])
        yield from _closes(ctx, j)


def _closes(ctx, j):
    """A joint the solver didn't use to place anything must still line up."""
    m = ctx.model
    (ac, an), (bc, bn) = j.ends
    if j.id in (m.components[ac].via, m.components[bc].via) or not (m.components[ac].placed and m.components[bc].placed):
        return
    want, got = m.components[ac].world(an) * m.transform(j), m.components[bc].world(bn)
    off = (want.inverse() * got)
    p = np.array(tuple(off.position))
    free = {"slider": (2,), "cylindrical": (2,), "planar": (0, 1)}.get(j.type, ())
    gap = float(np.linalg.norm([v for i, v in enumerate(p) if i not in free]))
    tilt = math.degrees(math.acos(max(-1, min(1, _mat(off)[2, 2]))))
    if gap > ctx.limit("M03", "align_mm") or (tilt > ctx.limit("M03", "tilt_deg") and j.type != "ball"):
        yield found(f"{j.id} can't close: its two ends are {gap:.2f} mm and {tilt:.1f}° apart once everything else is in place.",
                    "Change a dimension so both joints agree, or remove one of them.", title="Joints disagree", measured=round(gap, 3),
                    limit=ctx.limit("M03", "align_mm"), unit="mm", joints=[j.id], parts=[ac, bc])


def _fastener_fit(ctx, j):
    m = ctx.model
    sc, scon = j.ends[0]
    if not m.components[sc].placed:
        return
    s = m.components[sc].connector(scon)
    if not s.thread:
        yield found(f"{sc} isn't a screw.", "Use a screw part.", joints=[j.id], parts=[sc])
        return
    major = float(s.thread[1:])
    axis = m.components[sc].world(scon)
    for comp, con in j.ends[1:]:
        c = m.components[comp].connector(con)
        last = bool(j.data.get("into")) and (comp, con) == j.ends[-1]
        where = {"joints": [j.id], "parts": [sc, comp]}
        rel = axis.inverse() * m.components[comp].world(con)
        off = math.hypot(rel.position.X, rel.position.Y)
        if last:
            if c.thread != s.thread:
                yield found(f"{sc} is {s.thread} but {comp}.{con} is {'threaded ' + c.thread if c.thread else f'a plain Ø{c.d or 0:g} hole'}.",
                            f"Tap {comp}.{con} {s.thread}, or use a matching screw.", title="Wrong thread", **where)
            if off > ctx.limit("M03", "align_mm") * 2:
                yield found(f"{sc} misses {comp}.{con} by {off:.2f} mm.", "Line the two holes up.", title="Holes don't line up", measured=round(off, 3),
                            limit=.1, unit="mm", **where)
        elif c.kind != "hole" or not c.d:
            yield found(f"{comp}.{con} isn't a hole.", "Pick a hole connector.", **where)
        elif c.d < major:
            yield found(f"{sc} ({s.thread}, Ø{major:g}) can't pass through {comp}.{con} (Ø{c.d:g}).", f"Drill it Ø{THREADS[s.thread][1]:g}.", measured=c.d,
                        limit=major, unit="mm", **where)
        elif off > (c.d - major) / 2 + .01:
            yield found(f"{comp}.{con} is {off:.2f} mm off the screw's axis and only has {(c.d - major) / 2:.2f} mm to spare.", "Line the holes up.",
                        title="Holes don't line up", measured=round(off, 3), limit=round((c.d - major) / 2, 3), unit="mm", **where)


@rule("M04", "Free to move, or held twice", "mech")
def mobility(ctx):
    """Counts the freedom the joints leave. Motion no joint asks for means something isn't fixed."""
    m = ctx.model
    if not m.components or m.floating or m.joint_errors:
        return
    from .model import FREEDOM
    meant = sum(len(FREEDOM[j.type].split()) for j in m.joints.values() if j.type != "fastener")
    f = m.freedom()
    if f["dof"] < meant and meant:
        yield found(f"The joints should allow {meant} independent motions but only {f['dof']} remain: some joints fight each other.",
                    "Remove a joint, or replace one rigid joint with a looser type.", severity=WARNING, title="Over-constrained", measured=f["dof"], limit=meant)


SHORT = 1.5         # mm to stay before a collision, which is found up to half a mm too late, so that about 1 is left


@rule("M05", "Hits something as it moves", "mech", touch_mm=0.5, press_mm=2.0)
def sweep(ctx):
    """Moves each joint through its limits, or as far as it can go if it has none, and looks for collisions. Parts that are meant to touch may meet, and what lies behind them is still looked for.
    Parts touch already if they are within touch_mm of each other as they stand, and hit before they moved by press_mm."""
    m, meant = ctx.model, contacts.Meant(ctx.data)
    for id in meant.lost:
        yield found(f"The contact {id} is between things that aren't in the assembly any more.", "Take it away with remove_contact, or say it again for what is there now.", severity=WARNING, title="Meant contact of nothing", features=[id])
    rest = {frozenset((o["a"], o["b"])) for o in m.overlaps(exact=False)}
    still = _Still(m)
    for j in m.joints.values():
        if j.type not in ("revolute", "slider", "cylindrical"):
            continue
        carried = m.locked.get(j.id) or m.moved_by(j)
        if not carried:
            continue
        unit, lim = "°" if j.type == "revolute" else " mm", j.data.get("limits")
        if lim and not lim[0] <= j.value <= lim[1]:
            yield found(f"{j.id} is posed at {j.value:g}{unit}, outside its limits {lim[0]:g} to {lim[1]:g}{unit}.", "Change its position or its limits.",
                        severity=WARNING, title="Posed outside its limits", measured=j.value, joints=[j.id])
        if j.id in m.meshes:        # it goes round with the joint it follows
            continue
        lim = _limits(m, j)
        hits, met = _collisions(m, j, carried, rest, lim, still, meant, (ctx.limit("M05", "touch_mm"), ctx.limit("M05", "press_mm")))
        for id in met:
            ctx.met[id] = ctx.met.get(id, 0) + 1
        if not hits:
            continue
        ends = sorted(hits)
        hits.sort(key=lambda h: abs(h[0] - j.value))
        if not lim and hits[0][1:3] == hits[-1][1:3]:     # it goes all the way round to the same thing
            del hits[1:]
        for v, a, b, short, _, touching in hits:        # each way by itself, so that accepting one never hides the other
            low, high = (math.ceil(ends[0][3] * 10 - 1e-6) / 10, math.floor(ends[-1][3] * 10 + 1e-6) / 10) if len(ends) > 1 else 2 * [(math.ceil(short * 10 - 1e-6) if v < j.value else math.floor(short * 10 + 1e-6)) / 10]
            room = f"between {low:g} and {high:g}{unit}" if len(ends) > 1 else f"{'above' if v < j.value else 'below'} {low:g}{unit}"
            left = min(abs(h[0] - h[3]) / h[4] for h in ends)
            keep = f"Keep {j.id} {room}, {'about' if left > SHORT - .01 else 'less than'} 1 mm short of where they touch, or clear the space."
            gap = still.between(a, b)[1] if touching else 0
            if touching:
                keep = "If they are meant to touch there, say so with add_contact. If not, " + ("give them more room." if len(ends) > 1 and low >= high else keep[0].lower() + keep[1:])
            f = found(f"{a} hits {b} when {j.id} reaches {v:.1f}{unit}." + (f" They are only {gap:.1f} mm apart as they stand." if touching and gap >= .05 else " They touch already as they stand." if touching else "") + ("" if lim else " The joint has no limits, so nothing stops it."),
                      keep, measured=round(v, 1), unit=unit.strip(), joints=[j.id], parts=[a, b])
            f.touching = touching
            yield f


class _Still:
    """The parts where they are now. Every joint starts from there."""

    def __init__(self, m):
        parts = {k: c for k, c in m.components.items() if c.placed}
        self.at = {k: _mat(c.loc) for k, c in parts.items()}
        self.mesh = {k: c.mesh.transform(self.at[k]) for k, c in parts.items()}
        self.box = {k: mesh.bounding_box() for k, mesh in self.mesh.items()}
        self.serial = {k: c.serial for k, c in parts.items()}
        self.area = {k: _once(c.built, "area", c.mesh.surface_area) for k, c in parts.items()}
        self.names = list(parts)
        self.row = {k: i for i, k in enumerate(self.names)}
        self.boxes = np.array([self.box[k] for k in self.names], float).reshape(-1, 6)
        self.middles, self.reach = (self.boxes[:, :3] + self.boxes[:, 3:]) / 2, np.linalg.norm(self.boxes[:, 3:] - self.boxes[:, :3], axis=1) / 2
        self._points: dict = {}

    def points(self, k) -> np.ndarray:
        if k not in self._points:
            self._points[k] = self.mesh[k].to_mesh().vert_properties[:, :3]
        return self._points[k]

    def between(self, a, b) -> tuple[float, float]:
        """The volume they share, and the least distance between them, or a little less."""
        return known(("between", self.serial[a], self.serial[b], seen_from(self.at[a], self.at[b])),
                     lambda: (_shared(self.mesh[a], self.box[a], self.mesh[b], self.box[b]), _distance(self.mesh[a], self.box[a], self.mesh[b], self.box[b])))


def _shared(a, box_a, b, box_b) -> float:
    return (a ^ b).volume() if _touch(box_a, box_b) else 0.0


def _distance(a, box_a, b, box_b) -> float:
    gap = math.sqrt(sum(max(box_a[i] - box_b[i + 3], box_b[i] - box_a[i + 3], 0) ** 2 for i in range(3)))
    if gap >= 5:
        return gap
    # The time this takes grows steeply with how far it looks, and parts that move against each other are close.
    for reach in (.5, 2, 6, 20):
        if reach > gap and (near := a.min_gap(b, reach)) < reach:
            return max(gap, near)
    return 20.0


def _collisions(m, j, carried, rest, lim, still, meant, touch) -> tuple[list[tuple[float, str, str, float, float, bool]], list[str]]:
    """The first collision each way from where the joint is now: (joint value, moving part, what it hits, a joint value a little before that, and how far the joint goes for each mm of the part, whether they touch already). And the contacts that are met on the way, once for each way.
    touch: how near parts are that touch already, and how far they move at most until they hit.

    Two parts a distance g apart can't meet before one of them has moved g, so each step can be that long and nothing
    thin is jumped over. Parts already in contact are followed in steps of half a millimetre."""
    place, axis = m.motion(j, carried)
    train = _Train(m, j, carried, still) if len(m.spread({j.id: j.value})) > 1 else None
    turn = j.type == "revolute"
    swept = _Swept(still, axis)
    moved: dict = {}

    def at(a, v):
        if (a, v) not in moved:
            mesh = still.mesh[a].transform(train(a, v) if train else place(v))
            moved[a, v] = mesh, mesh.bounding_box()
        return moved[a, v]

    start = min(max(j.value, lim[0]), lim[1]) if lim else j.value
    one = np.vstack([place(j.value + 1), [0, 0, 0, 1]])       # tells the way it moves
    ways: dict = {}
    out, met = [], []
    for way in (1, -1):
        best, done = None, set()
        stop = lim[way > 0] if lim and math.isfinite(lim[way > 0]) else None
        pairs = ((a, b) for a in carried for b in train.others[a]) if train else swept.near(carried, turn, way, start == j.value, None if stop is None else (stop - start) * way)
        for a, b in pairs:
            if frozenset((a, b)) in rest or (contact := meant(a, b)) in done:
                continue
            if train:
                per_mm, end = train.per_mm(a, b), start + way * train.span(a, b)
            else:
                (low, high, wide), (its_low, its_high, its_wide) = swept.arm(a), swept.arm(b)
                if turn:
                    if low > its_high or its_low > high or swept.clear[still.row[b]] > wide or swept.clear[still.row[a]] > its_wide:
                        continue
                    per_mm, end = math.degrees(1 / max(min(wide, its_wide), .5)), start + way * 360
                else:
                    per_mm = 1.0
                    end = start + way * max(0.0, (its_high - low) if way > 0 else (high - its_low))
            if stop is not None:
                end = stop
            if best and not contact:
                end = max(end, best[0]) if way < 0 else min(end, best[0])
            if train:
                v = _first_touch(still, a, b, at, j.value, start, end, way, per_mm, b in carried)
            else:
                if a not in ways:
                    ways[a] = seen_from(still.at[a], one[:3, :3] @ still.at[a] + np.column_stack([np.zeros((3, 3)), one[:3, 3]]))
                key = "swing", still.serial[a], still.serial[b], turn, seen_from(still.at[a], still.at[b]), ways[a], round(start - j.value, 6), round(end - j.value, 6)
                v = known(key, lambda: None if (x := _first_touch(still, a, b, at, j.value, start, end, way, per_mm)) is None else x - j.value)
                v = None if v is None else v + j.value
            if v is None:
                continue
            touching = abs(v - j.value) <= touch[1] * per_mm and still.between(a, b)[1] <= touch[0]
            if contact and (touching or contact in meant.stops):
                done.add(contact)
            elif best is None or abs(v - start) <= abs(best[0] - start):
                best = (v, a, b, per_mm, touching)
        met += done
        if best and best[0] not in [h[0] for h in out]:
            v, a, b, per_mm, touching = best
            out.append((v, a, b, v - way * min(SHORT * per_mm, abs(v - start)), per_mm, touching))
    return out, met


class _Swept:
    """How the parts lie round the axis of a joint."""

    def __init__(self, still, axis):
        self.still, self.origin, self.along = still, axis[:, 3], axis[:, 2]
        off = still.middles - self.origin
        self.height = off @ self.along
        self.away = np.linalg.norm(off - np.outer(self.height, self.along), axis=1)
        self.clear = self.away - still.reach        # nothing of a part is nearer to the axis than this
        self._arms: dict = {}

    def arm(self, k) -> tuple[float, float, float]:
        """From where to where along the axis a part goes, and how far out."""
        if k not in self._arms:
            p = self.still.points(k) - self.origin
            h = p @ self.along
            self._arms[k] = float(h.min()), float(h.max()), float(np.linalg.norm(p - np.outer(h, self.along), axis=1).max())
        return self._arms[k]

    def near(self, carried, turn, way, here, most):
        """The moving and still parts that could meet, judged by the balls round them. most: how far the joint goes that way, or None for as far as it can."""
        still = self.still
        own = np.array([still.row[k] for k in carried])
        rest = np.setdiff1d(np.arange(len(still.names)), own)
        low, high, wide = self.height - still.reach, self.height + still.reach, self.away + still.reach
        for i in own:
            their = still.boxes[rest]
            ok = np.ones(len(rest), bool)
            if turn:
                ok = (low[i] <= high[rest]) & (low[rest] <= high[i]) & (self.clear[rest] <= wide[i]) & (self.clear[i] <= wide[rest])
                far, per_mm = 360.0 if most is None else most, np.degrees(1 / np.maximum(np.minimum(wide[i], wide[rest]), .5))
            else:
                far = np.maximum(0, high[rest] - low[i] if way > 0 else high[i] - low[rest]) if most is None else most
                per_mm = 1.0
            if here:            # what is between them now is more than the joint can close
                gap = np.linalg.norm(np.maximum(0, np.maximum(their[:, :3] - still.boxes[i, 3:], still.boxes[i, :3] - their[:, 3:])), axis=1)
                ok &= gap * per_mm <= far + 1e-3
            for k in rest[ok]:
                yield still.names[i], still.names[k]


class _Train:
    """What a joint's gears bring along: each part has a way of its own, and can hit the others."""

    def __init__(self, m, j, carried, still):
        self.m, self.j, self.carried, self.poses = m, j, carried, {}
        values = m.spread({j.id: j.value})
        self.back = {k: m.components[k].loc.inverse() for k in carried}
        by = {k: [x for x in values if k in m.moved_by(m.joints[x], alone=True)] for k in carried}
        mated = {frozenset(x.parts) for x in m.meshes.values()}
        self.others = {a: [b for b in still.mesh if (b not in carried or a < b and by[a] != by[b]) and frozenset((a, b)) not in mated] for a in carried}
        ahead = m.spread({j.id: j.value + 1})
        rate = {x: abs(ahead[x] - values[x]) for x in values}
        wide = float(np.linalg.norm(np.max([still.points(x).max(0) for x in still.names], 0) - np.min([still.points(x).min(0) for x in still.names], 0)))
        self.far = {k: max(((360 if m.joints[x].type == "revolute" else wide) / rate[x] for x in by[k]), default=0) for k in carried}
        # An arc is longer than the straight line, so a small step gives how fast the farthest point goes.
        self.pace = {k: sum(rate[x] * (math.radians(wide) if m.joints[x].type == "revolute" else 1) for x in by[k]) if len(by[k]) > 1 else
                     float(np.linalg.norm(still.points(k) @ (T := self(k, j.value + .01))[:, :3].T + T[:, 3] - still.points(k), axis=1).max()) / .01 * 1.001 for k in carried}

    def __call__(self, k, v) -> np.ndarray:
        if v not in self.poses:
            there = self.m.posed({self.j.id: v})
            self.poses = {v: {k: _mat(there[k] * self.back[k]) for k in self.carried}}
        return self.poses[v][k]

    def span(self, a, b) -> float:
        """How far the joint has to go before the two have been everywhere."""
        return max(self.far[a], self.far.get(b, 0))

    def per_mm(self, a, b) -> float:
        return 1 / max(self.pace[a] + self.pace.get(b, 0), 1e-6)


def _limits(m, j) -> list[float] | None:
    """How far a joint can go, also counting the limits of the joints geared to it."""
    lim = list(j.data["limits"]) if j.data.get("limits") else [-math.inf, math.inf]
    here, there = m.spread({j.id: j.value}), m.spread({j.id: j.value + 1})
    for k in here:
        if k != j.id and (on := m.joints[k].data.get("limits")):
            ends = sorted(j.value + (x - m.joints[k].value) / (there[k] - here[k]) for x in on)
            lim = [max(lim[0], ends[0]), min(lim[1], ends[1])]
    return lim if lim != [-math.inf, math.inf] else None


def _first_touch(still, a, b, at, now, start, end, way, per_mm, moves=False):
    solid, v, most = .1 + 1e-4 * min(still.area[a], still.area[b]), start, math.inf
    while True:
        left = (end - v) * way
        if v == now:
            shared, gap = still.between(a, b)
        else:
            mesh, box = at(a, v)
            other, its = at(b, v) if moves else (still.mesh[b], still.box[b])
            shared = _shared(mesh, box, other, its)
            if shared > solid or left <= 1e-9 or most <= .5:        # it is closer than the shortest step, so how close doesn't matter
                gap = 0.0
            else:
                gap = _distance(mesh, box, other, its)
        if shared > solid:
            return v
        if left <= 1e-9 or gap * per_mm > left + 1e-6:      # there, or too far apart to meet on the way
            return None
        step = max(gap, .5)
        most = (most if most <= .5 else gap) + step
        v += way * step * per_mm
        if (v - end) * way > 0:
            v = end


@rule("M06", "Screw length is wrong", "mech", min_engagement_d=1.0)
def engagement(ctx):
    """A screw needs about one diameter of thread, and room below its tip."""
    m = ctx.model
    for j in m.joints.values():
        if j.type != "fastener" or not j.data.get("into") or not m.components[j.ends[0][0]].placed:
            continue
        sc, comp = j.ends[0][0], j.ends[-1][0]
        s = m.components[sc].connector(j.ends[0][1])
        into = m.components[comp].connector(j.ends[-1][1])
        if not s.thread or not into.thread:
            continue
        d = float(s.thread[1:])
        got, avail = m.engagement(j)
        need = ctx.limit("M06", "min_engagement_d") * d
        where = {"joints": [j.id], "parts": [sc, comp]}
        rel = m.components[comp].world(j.ends[-1][1]).inverse() * (m.components[sc].world(j.ends[0][1]))
        reach = (s.depth or 0) - rel.position.Z
        if got < need - .01:
            yield found(f"{sc} only grips {got:.1f} mm of thread in {comp}; {s.thread} needs {need:.1f} mm.",
                        f"Use a screw about {math.ceil(s.depth + need - got)} mm long." if avail >= need else "Deepen the thread.",
                        measured=round(got, 2), limit=need, unit="mm", **where)
        elif not into.through and avail and reach > avail + .05:
            yield found(f"{sc} is {reach - avail:.1f} mm too long and hits the bottom of the hole in {comp} before it clamps.",
                        f"Use a screw {math.floor(s.depth - (reach - avail))} mm long or shorter.", title="Screw bottoms out", measured=round(reach, 2),
                        limit=round(avail, 2), unit="mm", **where)


@rule("M07", "Wall too thin", "mech", WARNING, printed_mm=1.2, machined_mm=0.8)
def walls(ctx):
    """Measures wall thickness by casting rays into the part."""
    from .model import part_built, triangles
    for name, spec in ctx.data["parts"].items():
        if "library" in spec or name in ctx.model.part_errors:
            continue
        top = ctx.limit("M07", "printed_mm" if "print" in spec.get("process", "3D print") else "machined_mm")
        v, f = triangles(part_built(ctx.data, ctx.params, name).solid, .1, .4)
        t, at = _thinnest(v, f)
        if t < top - .01:
            yield found(f"{name} is only {t:.2f} mm thick near ({at[0]:.0f}, {at[1]:.0f}, {at[2]:.0f}); a {spec.get('process', '3D print')} needs {top:g} mm.",
                        "Thicken the wall there.", measured=round(t, 2), limit=top, unit="mm", parts=[name], point=[float(x) for x in at])


def _thinnest(v, f, rays=260):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    ok = area > .5
    a, b, c, n, area = a[ok], b[ok], c[ok], n[ok] / area[ok][:, None], area[ok]
    if not len(a):
        return 1e9, np.zeros(3)
    pick = np.argsort(-area)[:rays]
    o, d = (a[pick] + b[pick] + c[pick]) / 3 - n[pick] * 1e-3, -n[pick]
    e1, e2 = b - a, c - a
    best, where = 1e9, o[0]
    for oi, di in zip(o, d):
        h = np.cross(di, e2)
        det = (e1 * h).sum(1)
        with np.errstate(all="ignore"):
            inv = 1 / det
            s = oi - a
            u = (s * h).sum(1) * inv
            q = np.cross(s, e1)
            w = (q @ di) * inv
            t = (e2 * q).sum(1) * inv
            hit = t[(np.abs(det) > 1e-9) & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-3) & ((n @ di) > .7)]
        if len(hit) and hit.min() < best:
            best, where = float(hit.min()), oi
    return best, where


@rule("M08", "Part doesn't build", "mech")
def broken(ctx):
    """A feature failed, or the result isn't a valid solid."""
    from .model import part_built
    from .part import FeatureError
    for name, spec in ctx.data["parts"].items():
        try:
            b = part_built(ctx.data, ctx.params, name)
        except FeatureError as e:
            yield found(f"{name}: {e}", "Fix or remove that feature.", parts=[name], features=[e.feature] if e.feature else [])
            continue
        n = len(b.solid.solids())
        if not n:
            yield found(f"{name} has no solid yet.", "Add a box, cylinder or extrude.", parts=[name], severity=WARNING)
        elif n > 1 and "library" not in spec:
            yield found(f"{name} is {n} separate pieces.", "Join them, or make them separate parts.", parts=[name])
        for fid, s in b.sketches.items():
            r = s["solved"]
            if r and r.dof:
                yield found(f"Sketch {fid} in {name} can still move in {r.dof} way{'s' if r.dof > 1 else ''}.", "Add dimensions until nothing can move.",
                            severity=WARNING, title="Sketch not fully constrained", measured=r.dof, limit=0, parts=[name], features=[fid])
            if r and r.redundant:
                yield found(f"Sketch {fid} in {name} has {len(r.redundant)} dimension{'s' if len(r.redundant) > 1 else ''} that repeat what others already say.",
                            "Delete the repeated ones.", severity=WARNING, title="Sketch over-constrained", parts=[name], features=[fid])


@rule("M09", "Can't be put together", "mech")
def assemblable(ctx):
    """Takes the finished assembly apart along straight paths, part by part or a few together, once hooks have let go. What can't come out could never have gone in."""
    m = ctx.model
    if len(m.components) < 2 or m.floating or m.part_errors or m.joint_errors or any(o["volume"] > .05 for o in m.overlaps()):
        return
    if m.order is None:
        m.order = m.removal_order()
    if m.stuck:
        more = f" and {len(m.stuck) - 6} more" if len(m.stuck) > 6 else ""
        yield found(f"There is no straight path to insert {', '.join(m.stuck[:6])}{more}, alone or together with others: other parts are in the way.",
                    "Split a part, open one side, or change the direction it goes in.", parts=m.stuck)


@rule("M10", "Motor too weak for its load", "mech", margin=1.5)
def torque(ctx):
    """The weight beyond a driven joint, times its distance, against what the motor delivers."""
    from .surroundings import surroundings
    m, gravity = ctx.model, surroundings(ctx.data).gravity
    for j in m.joints.values():
        have = j.data.get("torque_nm")
        if have is None or j.type != "revolute":
            continue
        load = m.moved_by(j)
        if not load:
            continue
        place, axis = m.motion(j, load)
        o, z = axis[:, 3], axis[:, 2]
        lim = j.data.get("limits") or [j.value, j.value + 360]
        mass = sum(m.components[k].mass for k in load) / 1000
        com = sum(_centre(m.components[k]) * m.components[k].mass / 1000 for k in load) / mass
        off = [place(float(v)) @ np.append(com, 1) - o for v in np.linspace(lim[0], lim[1], 73)]
        worst = max(abs(float(p[1] * z[0] - p[0] * z[1])) for p in off) / 1000 * gravity * mass
        need = worst * ctx.limit("M10", "margin")
        if have < need:
            yield found(f"{j.id} has to hold {worst:.3g} N·m against gravity and its motor gives {have:g} N·m, so it sags or stalls.",
                        f"Use a motor or gearbox with at least {need:.3g} N·m, or shorten the arm.", measured=round(worst, 3), limit=have, unit="N·m",
                        joints=[j.id], parts=load)


def _centre(c) -> np.ndarray:
    return _mat(c.loc) @ np.append(np.array(_once(c.built, "centre", lambda: tuple(c.built.solid.center()))), 1)


@rule("M11", "Screw overloaded", "mech", margin=2.0)
def bolt_load(ctx):
    """The pull on a screw against its proof strength, and against stripping the thread it sits in."""
    m = ctx.model
    for j in m.joints.values():
        load = j.data.get("load_n")
        if j.type != "fastener" or not load:
            continue
        s = m.components[j.ends[0][0]].connector(j.ends[0][1])
        if not s.thread:
            continue
        bolt = THREADS[s.thread][2] * SCREW_PROOF_MPA
        limit, what = bolt, "the screw stretches"
        if j.data.get("into"):
            host = m.components[j.ends[-1][0]]
            strip = math.pi * float(s.thread[1:]) * m.engagement(j)[0] * .5 * material(host.material)[1] * .577
            if strip < bolt:
                limit, what = strip, f"the thread strips out of {host.id}"
        limit /= ctx.limit("M11", "margin")
        if load > limit:
            yield found(f"{j.id} carries {load:g} N; above {limit:.0f} N {what}.", "Use a larger screw, more screws, or a metal insert.", measured=load,
                        limit=round(limit), unit="N", joints=[j.id], parts=[j.ends[0][0]])


def _holds_up(m, c, points: np.ndarray) -> np.ndarray:
    """Those of a part's points that a push from the floor doesn't move out of the way. A wheel holds up what is on it right under its axle; a flap that hangs from a hinge doesn't."""
    for j in m.joints.values():
        if j.type in ("rigid", "fastener") or c.id not in (carried := m.moved_by(j)):
            continue
        if j.type not in ("revolute", "slider"):
            return points[:0]
        axis = m.motion(j, carried)[1]
        way = axis[:, 2]
        if j.type == "slider":
            if abs(way[2]) > 1e-3:
                return points[:0]
            continue
        arm = np.cross(way, points - axis[:, 3])
        points = points[np.abs(arm[:, 2]) <= UNDER * np.linalg.norm(arm, axis=1) + 1e-6]
    return points


@rule("M12", "Tips over", "mech")
def tipping(ctx):
    """The centre of mass has to sit above the footprint of what stands on the ground: the grounded parts, and whatever else reaches as far down and can't give way there, such as wheels."""
    m = ctx.model
    total = sum(c.mass for c in m.components.values())
    feet = [c for c in m.components.values() if ctx.data["assembly"]["components"][c.id].get("ground")]
    if not feet or total == 0 or m.floating:
        return
    com = sum(_centre(c) * c.mass for c in m.components.values()) / total
    low = min(_aabb(c)[2] for c in feet)
    pts = np.vstack([_holds_up(m, c, p[p[:, 2] < low + .2])[:, :2] for c in m.components.values() if c in feet or c.placed and abs(_aabb(c)[2] - low) < .2
                     for p in [c.mesh.transform(_mat(c.loc)).to_mesh().vert_properties[:, :3]]])
    if len(pts) < 3:
        return
    from scipy.spatial import ConvexHull, QhullError
    try:
        hull = ConvexHull(pts)
    except QhullError:
        return
    out = float((hull.equations[:, :2] @ com[:2] + hull.equations[:, 2]).max())
    if out > 0:
        yield found(f"The centre of mass is {out:.0f} mm outside the base, so it falls over.", "Widen the base or move the weight inward.",
                    measured=round(out, 1), limit=0, unit="mm", parts=[c.id for c in feet])


@rule("M13", "Unknown material", "mech")
def unknown_material(ctx):
    """Weight, balance and strength all come from the material, so a made-up one makes them guesses."""
    for c in {c.part: c for c in ctx.model.components.values()}.values():
        if material_name(c.material) is None:
            yield found(f"{c.part} is made of {c.material!r}, which isn't in the materials table, so its weight and strength are guesses.",
                        f"Use one of {', '.join(MATERIALS)}.", parts=[c.id])
