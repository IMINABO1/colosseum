"""Rule engine. A rule looks at the design and yields findings that point at the exact pins, wires or parts."""
from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from functools import cached_property
from typing import Callable, Iterable

from .expr import ExprError, evaluate

ERROR, WARNING, OFF = "error", "warning", "off"
UNSEEN = ("E16", "E24", "P17", "P18", "P20")       # warnings about what no other rule can know, so a release waits for them
UNBUILT = ("P07",)         # warnings while a board is being laid out, but it can't be made like that
NOT_AS_MEANT = (*UNBUILT, "E24", "P17", "P18")         # of both, the ones that leave open whether the copper is that of the circuit. Nothing goes to a factory until they are solved or accepted


@dataclass
class Finding:
    rule: str
    title: str
    message: str
    fix: str = ""
    severity: str = ERROR
    domain: str = "elec"
    where: dict = field(default_factory=dict)
    measured: float | None = None
    limit: float | None = None
    unit: str = ""
    key: str = ""
    waived: str = ""
    since: dict = field(default_factory=dict)       # the change it came with; see alerts.date
    bound: str = ""         # what accepting it holds for, when that is more than the number measured and its limit
    touching: bool = False      # the parts are against each other already as they stand, so that they may be meant to touch
    accepted_before: str = ""       # why it was accepted once, if that doesn't hold for it as it is now

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, "", {}, []) and v is not False and k != "bound"}


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    domain: str
    severity: str
    fn: Callable
    help: str
    limits: dict


RULES: dict[str, Rule] = {}
DOMAINS = ("elec", "board", "mech", "chip", "code", "sim")
ASSERT_CALLS = {"V": "elec", "I": "elec", "P": "elec", "mass": "mech", "gap": "mech", "size": "mech"}


def all_rules() -> dict[str, Rule]:
    from . import importers  # noqa: F401
    from .elec import board_rules, chips, rules  # noqa: F401
    from .mech import loads, rules as _m  # noqa: F401
    from . import harness  # noqa: F401
    return RULES


def rule(id: str, title: str, domain: str, severity: str = ERROR, **limits):
    def wrap(fn):
        RULES[id] = Rule(id, title, domain, severity, fn, (fn.__doc__ or "").strip(), limits)
        return fn
    return wrap


class Context:
    """Everything a rule can look at, worked out once and only when asked for."""

    def __init__(self, design):
        self.design = design
        self.data = design.data
        self.device_state: dict[str, dict] = {}
        self.met: dict[str, int] = {}       # the contacts that are meant, and in how many places parts meet there as they move

    @cached_property
    def params(self):
        return self.design.params

    @cached_property
    def ckt(self):
        from .elec.circuit import Circuit
        return Circuit(self.data)

    @cached_property
    def dc(self):
        from .elec.solve import solve
        return solve(self.ckt)

    @cached_property
    def model(self):
        from .mech.model import Model
        return Model.of(self.design)

    @cached_property
    def board(self):
        from .elec.board import Board
        return Board(self.ckt)

    def limit(self, rule_id: str, name: str) -> float:
        return self.data["rules"]["limits"].get(rule_id, {}).get(name, RULES[rule_id].limits[name])

    def props(self, ref):
        from .elec.library import props_of
        return props_of(self.ckt.devices[ref], self.ckt.symbols[ref])


@dataclass
class Report:
    findings: list[Finding]
    device_state: dict
    ran: dict[str, int]
    met: dict[str, int] = field(default_factory=dict)

    @property
    def errors(self):
        return [f for f in self.findings if f.severity == ERROR and not f.waived]

    @property
    def warnings(self):
        return [f for f in self.findings if f.severity == WARNING and not f.waived]

    @property
    def ok(self):
        return not self.errors

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": [f.as_dict() for f in self.errors], "warnings": [f.as_dict() for f in self.warnings],
                "waived": [f.as_dict() for f in self.findings if f.waived], "devices": self.device_state, "rules_run": self.ran}


NAMED = ("symbols", "pins", "nets", "parts", "joints", "features", "items", "chips")


def _where_key(where: dict) -> str:
    ids = []
    for k in NAMED:
        ids += [str(x) for x in where.get(k, ())]
    return "+".join(ids[:4])


def _ids(where: dict) -> str:
    """Everything a finding is about, so that one more part in it makes it another finding."""
    ids = [str(x) for k in NAMED for x in where.get(k, ())]
    return "+".join(ids[:MANY]) + (f"+{digest(ids)}" if len(ids) > MANY else "")


# ---- what the person accepted

MANY = 12
SLACK = .02             # how much worse still counts as the same, for what the solvers round
END = re.compile(r"@(-?(?:[\d.]+|inf|nan)(?:/-?(?:[\d.]+|inf|nan))?|[0-9a-f]{12})$")


def digest(what) -> str:
    return hashlib.sha1(json.dumps(what, default=str).encode()).hexdigest()[:12]


def stem(key: str) -> str:
    """The key of a finding without the value it had."""
    return END.sub("", key)


def _amount(v) -> str:
    return format(Decimal(f"{float(v):.4g}"), "f") if abs(float(v)) < float("inf") else "inf" if v > 0 else "-inf" if v < 0 else "nan"


def _covers(was: str, now: str) -> bool:
    """Whether accepting a value holds for this one: it is no worse against the same limit, or about the same if there is no limit."""
    if was == now:
        return True
    try:
        a, b = [float(x) for x in was.split("/")], [float(x) for x in now.split("/")]
    except ValueError:
        return False
    if len(a) != len(b):
        return False
    if len(a) == 1:
        return abs(b[0] - a[0]) <= SLACK * abs(a[0])
    if not abs(b[1] - a[1]) <= .005 * abs(a[1]):
        return False
    side = 1 if a[0] > a[1] else -1
    return 0 <= side * (b[0] - b[1]) <= side * (a[0] - a[1]) * (1 + SLACK)


class Accepted:
    """What the person accepted, each with the value it had then. Older ones have none, and hold only for findings without a value."""

    def __init__(self, waive: dict[str, str]):
        self.waive, self.by_stem = waive, {}
        for key, why in waive.items():
            m = END.search(key)
            self.by_stem.setdefault(stem(key), []).append((m[1] if m else "", why))

    def settle(self, f: Finding, name: str, old: str = "") -> Finding:
        """Give a finding its key, and say whether it is accepted as it is now. old: its key before values were kept."""
        if not f.bound and f.measured is not None:
            f.bound = _amount(f.measured) + (f"/{_amount(f.limit)}" if f.limit is not None else "")
        f.key = f"{name}@{f.bound}" if f.bound else name
        had = self.by_stem.get(name, [])
        f.waived = next((why for was, why in had if _covers(was, f.bound)), "")
        f.accepted_before = "" if f.waived else had[-1][1] if had else self.waive.get(old, "")
        return f


def check(design, domains: Iterable[str] | None = None, ctx: Context | None = None) -> Report:
    from . import importers as _i  # noqa: F401
    from .elec import rules as _e  # noqa: F401
    from .elec import board_rules as _b  # noqa: F401
    from .elec import chips as _c  # noqa: F401
    from .elec import kicad_board as _k
    wanted = set(domains or DOMAINS)
    if unknown := wanted - set(DOMAINS):
        from .doc import CommandError
        raise CommandError(f"there are no rules for {', '.join(sorted(map(repr, unknown)))}, so nothing was checked; use {', '.join(DOMAINS)}")
    if "mech" in wanted:
        from .mech import rules as _m  # noqa: F401
        from . import harness  # noqa: F401
    if "sim" in wanted:
        from .mech import loads  # noqa: F401
    ctx = ctx or Context(design)
    sev, accepted = design.data["rules"]["severity"], Accepted(design.data["rules"]["waive"])
    findings, ran = [], dict.fromkeys((k for k in DOMAINS if k in wanted), 0)
    not_here = _k.JUDGED_BY_KICAD if design.data["pcb"].get("kicad") else ()
    for r in RULES.values():
        level = sev.get(r.id, r.severity)
        if r.domain not in wanted or level == OFF or r.id in not_here:
            continue
        ran[r.domain] += 1
        seen: dict[str, int] = {}
        nth = lambda key: f"{key}#{seen[key]}" if seen[key] > 1 else key
        for f in _run(r, ctx):
            f.rule, f.title, f.domain = r.id, f.title or r.title, r.domain
            f.severity = level if level != r.severity else (f.severity or level)
            other = "" if f.title == r.title else "-" + re.sub(r"[^a-z0-9]+", "-", f.title.lower()).strip("-")
            name, old = f"{r.id}{other}:{_ids(f.where)}", f"{r.id}:{_where_key(f.where)}"
            for key in {name, old}:
                seen[key] = seen.get(key, 0) + 1
            findings.append(accepted.settle(f, nth(name), nth(old)))
    findings += _asserts(ctx, wanted)
    if "sim" in wanted and design.root is not None and design.data["rules"].get("goals"):
        from . import goals
        findings += goals.findings(design)
        if design.data["rules"].get("drive"):
            from . import drives
            findings += drives.findings(design)
    if "sim" in wanted and design.root is not None and design.data["rules"].get("tests"):
        from . import code_tests
        findings += code_tests.findings(design.root, design.data, ctx.ckt)
    findings.sort(key=lambda f: (bool(f.waived), f.severity != ERROR, f.rule))
    return Report(findings, ctx.device_state, ran, ctx.met)


def _run(r, ctx) -> list[Finding]:
    """One rule that breaks must not hide what the others found, or look like a pass."""
    try:
        return list(r.fn(ctx) or ())
    except Exception as e:
        import traceback
        traceback.print_exc()
        return [found(f"Rule {r.id} ({r.title}) stopped with {type(e).__name__}: {e}. It checked nothing.", "This is a fault in Colosseum, not in your design.", ERROR, "Rule could not run")]


def found(message: str, fix: str = "", severity: str = "", title: str = "", measured=None, limit=None, unit="", bound="", **where) -> Finding:
    return Finding("", title, message, fix, severity, "", {k: [x for x in v if ".*" not in str(x)] if isinstance(v, (set, tuple, list)) else v for k, v in where.items() if v}, measured, limit, unit, bound=bound)


def asked(expect: str, params: dict) -> list:
    """What is expected, with the dimensions it names as they are now."""
    names = {n.id for n in ast.walk(ast.parse(expect.strip(), mode="eval")) if isinstance(n, ast.Name)}
    return [expect, {k: params[k] for k in sorted(names & set(params))}]


def _asserts(ctx: Context, wanted) -> list[Finding]:
    out, accepted, read = [], Accepted(ctx.data["rules"]["waive"]), []

    def kept(fn):
        def call(*a):
            v = fn(*a)
            read.append(_amount(v))
            return v
        return call

    def V(a, b=None):
        ep = _probe(ctx, a)
        return ctx.dc.volts[ep] - (ctx.dc.volts[_probe(ctx, b)] if b else 0.0)

    def I(what):
        if what in ctx.dc.wire_amps:
            return abs(ctx.dc.wire_amps[what])
        if what in ctx.dc.pin_amps:
            return ctx.dc.pin_amps[what]
        pins = [abs(i) for p, i in ctx.dc.pin_amps.items() if p.startswith(what + ".")]
        if not pins:
            raise ExprError(f"no pin, wire or symbol {what!r}")
        return max(pins)

    def P(ref):
        if ref not in ctx.dc.power:
            raise ExprError(f"no symbol {ref!r}")
        return ctx.dc.power[ref]

    def mass(pat="*"):
        return sum(c.mass for c in ctx.model.components.values() if fnmatch.fnmatchcase(c.id, pat))

    def gap(a, b):
        return ctx.model.gap(a, b)

    def size(axis, pat="*"):
        return ctx.model.size(pat)["xyz".index(axis)]

    elec, mech = {"V": kept(V), "I": kept(I), "P": kept(P)}, {"mass": kept(mass), "gap": kept(gap), "size": kept(size)}
    for aid, a in ctx.data["rules"]["asserts"].items():
        text = a["expect"]
        domain = "mech" if any(f"{k}(" in text for k in mech) else "elec"
        if domain not in wanted:
            continue
        why = a.get("why", "")
        read.clear()
        try:
            if evaluate(text, ctx.params, {**elec, **mech}):
                continue
            msg, bound = f"{text} is not true" + (f" ({why})" if why else ""), digest([*asked(text, ctx.params), read])
        except (ExprError, KeyError, ValueError) as e:
            msg = f"{text} can't be checked: {e}"
            bound = digest(msg)
        out.append(accepted.settle(Finding("assert", f"Your rule {aid}", msg, "", ERROR, domain, bound=bound), f"assert:{aid}"))
    return out


def _probe(ctx, what: str) -> str:
    if what in ctx.dc.volts:
        return what
    members = ctx.ckt.nets.get(what)
    if members:
        return members[0]
    raise ExprError(f"no pin or net {what!r}")
