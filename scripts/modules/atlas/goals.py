"""What a simulation of the design has to show, checked again whenever that simulation is run."""
from __future__ import annotations

import ast
import itertools
import json
import math

from . import runs
from .doc import CommandError, Design, check_id, command, get
from .expr import ExprError, call_names, evaluate
from .rules import ERROR, WARNING, Finding

CALLS = ("lowest", "highest", "average", "start", "end", "at", "first", "hits")
SEEN = "goals.json"


def of(data: dict) -> dict[str, dict]:
    return data["rules"].get("goals", {})


@command
def add_goal(d: Design, id: str, expect: str, why: str = "", run: int = 0):
    """Say what a simulation has to show, such as "end('gap(t1_body, t2_body)') < 0.5". It is judged on a run that already exists, the last one unless you give its number,
    and again each time the same simulation (or the movement with that name) is run. atlas_check says when it isn't met, or when the design has changed since.
    Each call takes a quantity in quotes, written as in atlas_read: lowest(q), highest(q), average(q), all three also as lowest(q, from, to); start(q), end(q), at(3.2, q), and first(q, level) for when it first passes a level.
    hits('crate') is how hard anything hits that during a movement, in m/s, and 0 if nothing does; hits('crate', 'bumper') only those two, and hits() whatever is in a scanned room except the floor.
    Lengths are in mm, angles in degrees, time in s, and the rest in V, A, W, Hz, m/s. Several can be combined: "highest('V(OUT)', 0.01, 0.1) < 5.25 and first('V(OUT)', 3) < 0.004"."""
    if d.root is None:
        raise CommandError("a goal needs a design that is saved")
    if unknown := call_names(expect) - {*CALLS, "min", "max", "abs", "sqrt", "round"}:
        raise CommandError(f"there is no {', '.join(sorted(unknown))}(); use {', '.join(CALLS)} with the quantity in quotes")
    if not call_names(expect) & set(CALLS):
        raise CommandError(f"a goal reads a simulation with {', '.join(CALLS)}. For what is true without one, use add_assert")
    r = runs.pick(d.root, run)
    if r["kind"] not in runs.GRAPHED:
        raise CommandError(f"run {r['run']} is {runs.called(r)}, which can't have a goal; give the number of one over time or frequency")
    goal = {"expect": expect, "why": why, "kind": r["kind"], **({"movement": r["name"]} if r["name"] else {"ask": r["ask"]})}
    ok, said = judge(d.root, r["run"], expect, d.params, only_try=True)
    if ok is None:
        raise CommandError(said)
    d.data["rules"].setdefault("goals", {})[check_id(id)] = goal
    return f"{id} is about {goal.get('movement') or runs.called(r)}"


@command
def remove_goal(d: Design, id: str):
    """Delete a goal."""
    table = of(d.data)
    get(table, id, "goal")
    del table[id]
    if not table:
        del d.data["rules"]["goals"]


def judge(root, n: int, expect: str, params: dict, only_try: bool = False, found: dict | None = None) -> tuple[bool | None, str]:
    """Whether a run does what is expected, or None if that can't be told, and what was measured.
    only_try finds out just whether it can be told, because measuring can take longer than a design may be locked. found is given each number that was measured, with its unit."""
    said, found = [], {} if found is None else found
    try:
        got = runs.reader(root, n)
    except CommandError as e:
        return None, f"{expect} can't be checked: {e}"
    calls = _calls(got, said, found)
    if only_try:
        some = itertools.count(1.25, 1.5)
        calls = {k: (lambda *a, k=k: (got.hits(*a) if k == "hits" else got.line(a[k == "at"]), next(some))[1]) for k in CALLS}
    try:
        ok = evaluate(expect, params, calls)
    except Never as e:
        return False, "; ".join([*said, str(e)])
    except (CommandError, ExprError, IndexError, KeyError, TypeError) as e:
        return None, f"{expect} can't be checked: {e}"
    if not isinstance(ok, bool) and type(ok).__name__ != "bool_":
        return None, f"{expect} is a number; say what it must be, such as {expect} < 1"
    return bool(ok), "; ".join(dict.fromkeys(said))


def _calls(got, said: list[str], found: dict) -> dict:
    """What CALLS do on a run. Each adds what it read to said, in words, and to found, with its unit."""
    along = runs.unit_of(got.facts)

    def noted(what, q, value, unit):
        said.append(f"{what} {q} is {runs.say(value, unit)}")
        found[f"{what} {q}"] = value, unit
        return value

    def edge(which, word):
        def read(q, a=None, b=None):
            line = got.line(q)
            v, when = getattr(line, which)(a, b)
            said.append(f"the {word} {q} is {runs.say(v, line.unit)}, at {runs.say(when, along)}")
            found[f"the {word} {q}"] = v, line.unit
            return v
        return read

    def first(q, level):
        line = got.line(q)
        when = line.first(level)
        if when is None:
            raise Never(f"{q} never passes {runs.say(level, line.unit)}")
        return noted("the first time", f"{q} passes {runs.say(level, line.unit)}", when, along)

    def hits(a=None, b=None):
        speed, when, who = got.hits(a, b)
        found[f"the hardest hit on {a or 'anything'}" + (f" by {b}" if b else "")] = speed, "m/s"
        said.append(f"{who} at {runs.say(speed, 'm/s')}, {runs.say(when, 's')} in" if speed else f"{b or 'nothing'} {'never ' * bool(b)}hits {a or 'anything in the room'}")
        return speed

    line = lambda q: got.line(q)
    return {"lowest": edge("lowest", "lowest"), "highest": edge("highest", "highest"), "average": lambda q, a=None, b=None: noted("the average", q, line(q).average(a, b), line(q).unit),
             "start": lambda q: noted("at the start", q, line(q).at(line(q).x[0]), line(q).unit), "end": lambda q: noted("at the end", q, line(q).at(line(q).x[-1]), line(q).unit),
             "at": lambda t, q: noted(f"at {runs.say(t, along)}", q, line(q).at(t), line(q).unit), "first": first, "hits": hits}


def quantities(expect: str) -> list[str]:
    """The quantities that a goal reads."""
    calls = [c for c in ast.walk(ast.parse(expect.strip(), mode="eval")) if isinstance(c, ast.Call) and getattr(c.func, "id", "") in CALLS]
    return list(dict.fromkeys(a.value for c in calls for a in c.args if isinstance(a, ast.Constant) and isinstance(a.value, str)))


def value(got, text: str, params: dict) -> tuple[float, str]:
    """The number that an expression of CALLS is in a run, and its unit. Not a number if it never passes the level it names."""
    found = {}
    try:
        v = evaluate(text, params, _calls(got, [], found))
    except Never:
        return math.nan, "s"
    except (ExprError, IndexError, KeyError, TypeError) as e:
        raise CommandError(f"{text} can't be read: {e}") from None
    if isinstance(v, bool) or type(v).__name__ == "bool_":
        raise CommandError(f"{text} is only true or false; give what was measured, such as end('went(base)')")
    return float(v), next((unit for _, unit in found.values()), "")


class Never(Exception):
    pass


def named(root, ask: dict) -> list[str]:
    """The kept movements that ask for this."""
    from .mech import moves
    return [k for k, m in moves.load(root).items() if moves.same(m["ask"], ask)]


def about(root, data: dict, kind: str, ask: dict) -> dict[str, str]:
    """The goals about this simulation, as {what they expect: their name}."""
    names = named(root, ask) if kind == "motion" else []
    return {g["expect"]: id for id, g in of(data).items() if g["kind"] == kind and (g["movement"] in names if "movement" in g else runs.alike(kind, g["ask"], ask))}


def latest(root, goal: dict) -> dict | None:
    """The last run of the simulation a goal is about."""
    for r in reversed(runs.every(root)):
        if r["kind"] == goal["kind"] and (r["name"] == goal["movement"] if "movement" in goal else runs.alike(goal["kind"], goal["ask"], r["ask"])):
            return r
    return None


def _seen(root) -> dict:
    try:
        return json.loads((runs._folder(root) / SEEN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _remember(root, new: dict):
    runs._write(runs._folder(root) / SEEN, json.dumps({**_seen(root), **new}).encode())


def standing(design) -> list[dict]:
    """Each goal and how it stands: met, missed, old when the design has changed since, unrun, or unclear."""
    from .elec.spice import _fingerprint
    root, seen, out = design.root, _seen(design.root), []
    for id, g in of(design.data).items():
        r = latest(root, g)
        row = {"id": id, "expect": g["expect"], "why": g.get("why", ""), "run": r["run"] if r else 0, "of": g.get("movement") or (runs.called(r) if r else "a simulation")}
        if r is None:
            out.append({**row, "state": "unrun", "said": ""})
            continue
        known, asked = seen.get(id), _asked(g["expect"], design.params)
        if not known or known[:2] != [asked, r["run"]]:
            known = [asked, r["run"], *judge(root, r["run"], g["expect"], design.params)]
            _remember(root, {id: known})
        state = "unclear" if known[2] is None else "old" if r["print"] != _fingerprint(design.data, r["kind"]) else "met" if known[2] else "missed"
        out.append({**row, "state": state, "said": known[3], "was": known[2]})
    return out


def _asked(expect: str, params: dict) -> str:
    """What a goal expects, with the dimensions it names as they are now."""
    names = {n.id for n in ast.walk(ast.parse(expect.strip(), mode="eval")) if isinstance(n, ast.Name)}
    return json.dumps([expect, {k: params[k] for k in sorted(names & set(params))}], default=str)


def in_words(row: dict) -> str:
    why = f" ({row['why']})" if row["why"] else ""
    if row["state"] == "unrun":
        return f"{row['id']}: not simulated yet{why}"
    if row["state"] == "old":
        return f"{row['id']}: the design has changed since run {row['run']}, where it was {'met' if row['was'] else 'not met'}{why}"
    return f"{row['id']}: {dict(met='met', missed='NOT MET', unclear='unclear')[row['state']]} in run {row['run']}{why}. {row['said']}"


def findings(design) -> list[Finding]:
    out, waive = [], design.data["rules"]["waive"]
    for row in standing(design) if of(design.data) else []:
        if row["state"] == "met":
            continue
        key, why = f"goal:{row['id']}", f" ({row['why']})" if row["why"] else ""
        if row["state"] == "missed":
            title, message, fix, level = f"Goal {row['id']} not met", f"In {row['of']}, {row['expect']} is not true{why}. {row['said']}.", "Change the design and simulate it again.", ERROR
        elif row["state"] == "unclear":
            title, message, fix, level = f"Goal {row['id']} can't be checked", row["said"], "Change the goal, or simulate it again.", ERROR
        else:
            title, message, fix, level = f"Goal {row['id']} not checked", in_words(row).partition(": ")[2][:1].upper() + in_words(row).partition(": ")[2][1:] + ".", "Simulate it again.", WARNING
        out.append(Finding("goal", title, message, fix, level, "sim", {}, key=key, waived=waive.get(key, "")))
    return out


def again(design) -> list[int]:
    """Run each simulation whose goals haven't been checked on the design as it is now."""
    from .elec import spice
    from .elec.circuit import Circuit
    from .mech import motion, moves
    done = []
    for row in standing(design):
        g = of(design.data)[row["id"]]
        if row["state"] not in ("old", "unrun") or any(runs.facts(design.root, n) == latest(design.root, g) for n in done):
            continue
        ask = g.get("ask")
        if "movement" in g:
            saved = moves.load(design.root).get(g["movement"])
            if saved is None:
                raise CommandError(f"goal {row['id']} is about the movement {g['movement']!r}, which isn't saved any more; run it with atlas_motion under that name")
            ask = saved["ask"]
        if g["kind"] == "motion":
            done.append(motion.save(design.root, design.data, motion.simulate(design.data, design.params, **ask), ask))
        elif g["kind"] == "time":
            done.append(spice.save(design.root, design.data, spice.over_time(Circuit(design.data), **ask)))
        else:
            done.append(spice.save(design.root, design.data, spice.over_frequency(Circuit(design.data), **ask)))
    return done
