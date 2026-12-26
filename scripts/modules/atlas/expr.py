"""Safe arithmetic for dimensions ("=wall*2") and design assertions."""
from __future__ import annotations

import ast
import math
import operator as op
from functools import lru_cache

OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod,
       ast.USub: op.neg, ast.UAdd: op.pos, ast.Not: op.not_,
       ast.Lt: op.lt, ast.LtE: op.le, ast.Gt: op.gt, ast.GtE: op.ge, ast.Eq: op.eq, ast.NotEq: op.ne}
FUNCS = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "sin": lambda d: math.sin(math.radians(d)),
         "cos": lambda d: math.cos(math.radians(d)), "tan": lambda d: math.tan(math.radians(d)), "round": round}


class ExprError(ValueError):
    pass


@lru_cache(512)
def _parsed(text: str) -> ast.AST:
    try:
        return ast.parse(text.strip(), mode="eval")
    except (SyntaxError, AttributeError) as e:
        raise ExprError(f"cannot read {text!r}: {getattr(e, 'msg', 'it must be text')}") from None


def call_names(text: str) -> set[str]:
    return {n.func.id for n in ast.walk(_parsed(text)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def names_used(text: str) -> set[str]:
    """Names an expression reads. Text that isn't an expression reads none."""
    try:
        return {n.id for n in ast.walk(_parsed(text)) if isinstance(n, ast.Name)}
    except ExprError:
        return set()


def evaluate(text: str, names: dict | None = None, funcs: dict | None = None):
    names, funcs = names or {}, {**FUNCS, **(funcs or {})}
    tree = _parsed(text)

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, str, bool)):
            return n.value
        if isinstance(n, ast.Name):
            if n.id == "pi":
                return math.pi
            if n.id not in names:
                raise ExprError(f"unknown name {n.id!r}")
            return names[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 64:
                raise ExprError("exponent too large")
            return OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for o, c in zip(n.ops, n.comparators):
                right = ev(c)
                if type(o) not in OPS or not OPS[type(o)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funcs and not n.keywords:
            return funcs[n.func.id](*[ev(a) for a in n.args])
        raise ExprError(f"{ast.unparse(n)!r} is not allowed here")

    try:
        return ev(tree)
    except (ZeroDivisionError, OverflowError, TypeError) as e:
        raise ExprError(f"{text!r}: {e}") from None


def number(v, params: dict) -> float:
    if isinstance(v, str):
        v = evaluate(v[1:] if v.startswith("=") else v, params)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ExprError(f"{v!r} is not a number")
    return float(v)


def resolve_params(raw: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    pending = dict(raw)
    while pending:
        done = []
        for k, v in pending.items():
            try:
                out[k] = number(v, out)
                done.append(k)
            except ExprError as e:
                err = e
        if not done:
            raise ExprError(f"parameters {', '.join(pending)}: {err}")
        for k in done:
            del pending[k]
    return out
