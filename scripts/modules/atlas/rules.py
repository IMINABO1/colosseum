"""Rule engine. A rule looks at the design and yields findings that point at the exact pins, wires or parts."""
from __future__ import annotations

import fnmatch
from dataclasses import asdict, dataclass, field
from functools import cached_property
from typing import Callable, Iterable

from .expr import ExprError, evaluate

ERROR, WARNING, OFF = "error", "warning", "off"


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
    kind: str = ""          # tells apart what one rule finds in the same place, so accepting one never accepts another
    bound: str = ""         # what accepting it holds for; when this changes, it counts as a problem again

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, "", {}, []) and k not in ("kind", "bound")}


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


def _where_key(where: dict) -> str:
    ids = []
    for k in ("symbols", "pins", "nets", "parts", "joints", "features", "items", "chips"):
        ids += [str(x) for x in where.get(k, ())]
    return "+".join(ids[:4])


def check(design, domains: Iterable[str] | None = None, ctx: Context | None = None) -> Report:
    from .elec import rules as _e  # noqa: F401
    from .elec import board_rules as _b  # noqa: F401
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
    sev, waive = design.data["rules"]["severity"], design.data["rules"]["waive"]
    findings, ran = [], dict.fromkeys((k for k in DOMAINS if k in wanted), 0)
    for r in RULES.values():
        level = sev.get(r.id, r.severity)
        if r.domain not in wanted or level == OFF:
            continue
        ran[r.domain] += 1
        seen: dict[str, int] = {}
        for f in _run(r, ctx):
            f.rule, f.title, f.domain = r.id, f.title or r.title, r.domain
            f.severity = level if level != r.severity else (f.severity or level)
            if r.domain == "board" and not f.bound and f.measured is not None and f.limit is not None:
                f.bound = f"{f.measured:g}/{f.limit:g}"
            base = f"{r.id}{f.kind and '-' + f.kind}:{_where_key(f.where)}{f.bound and '@' + f.bound}"
            seen[base] = seen.get(base, 0) + 1
            f.key = base if seen[base] == 1 else f"{base}#{seen[base]}"
            f.waived = waive.get(f.key, "")
            findings.append(f)
    findings += _asserts(ctx, wanted)
    if "sim" in wanted and design.root is not None and design.data["rules"].get("goals"):
        from . import goals
        findings += goals.findings(design)
    if "sim" in wanted and design.root is not None and design.data["rules"].get("tests"):
        from . import code_tests
        findings += code_tests.findings(design.root, design.data, ctx.ckt)
    findings.sort(key=lambda f: (bool(f.waived), f.severity != ERROR, f.rule))
    return Report(findings, ctx.device_state, ran)


def _run(r, ctx) -> list[Finding]:
    """One rule that breaks must not hide what the others found, or look like a pass."""
    try:
        return list(r.fn(ctx) or ())
    except Exception as e:
        import traceback
        traceback.print_exc()
        return [found(f"Rule {r.id} ({r.title}) stopped with {type(e).__name__}: {e}. It checked nothing.", "This is a fault in Atlas, not in your design.", ERROR, "Rule could not run")]


def found(message: str, fix: str = "", severity: str = "", title: str = "", measured=None, limit=None, unit="", kind="", bound="", **where) -> Finding:
    return Finding("", title, message, fix, severity, "", {k: [x for x in v if ".*" not in str(x)] if isinstance(v, (set, tuple, list)) else v for k, v in where.items() if v}, measured, limit, unit, kind=kind, bound=bound)


def _asserts(ctx: Context, wanted) -> list[Finding]:
    out = []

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

    elec, mech = {"V": V, "I": I, "P": P}, {"mass": mass, "gap": gap, "size": size}
    for aid, a in ctx.data["rules"]["asserts"].items():
        text = a["expect"]
        domain = "mech" if any(f"{k}(" in text for k in mech) else "elec"
        if domain not in wanted:
            continue
        key, why = f"assert:{aid}", a.get("why", "")
        waived = ctx.data["rules"]["waive"].get(key, "")
        try:
            if evaluate(text, ctx.params, {**elec, **mech}):
                continue
            msg = f"{text} is not true" + (f" ({why})" if why else "")
        except (ExprError, KeyError, ValueError) as e:
            msg = f"{text} can't be checked: {e}"
        out.append(Finding("assert", f"Your rule {aid}", msg, "", ERROR, domain, {}, key=key, waived=waived))
    return out


def _probe(ctx, what: str) -> str:
    if what in ctx.dc.volts:
        return what
    members = ctx.ckt.nets.get(what)
    if members:
        return members[0]
    raise ExprError(f"no pin or net {what!r}")
