"""What an expression can come to when the numbers in it are only known to lie between two values.

A span is (least, most) and holds every value the expression can take, so what is true of the whole span is proven. True and false are 1 and 0: (0, 1) can be either."""
from __future__ import annotations

import ast
import itertools
import math

from .expr import FUNCS, OPS, ExprError, _parsed

ALL = (-math.inf, math.inf)
YES, NO, EITHER = (1, 1), (0, 0), (0, 1)


def truth(a: tuple) -> tuple:
    return YES if a[0] > 0 or a[1] < 0 else NO if a[0] == a[1] == 0 else EITHER


def evaluate(text: str, names: dict, calls: dict) -> tuple:
    """names: numbers. calls: functions that take spans or text and give a span."""
    try:
        return _of(_parsed(text).body, names, calls)
    except (ZeroDivisionError, OverflowError, TypeError) as e:
        raise ExprError(f"{text!r}: {e}") from None


def _of(n, names, calls) -> tuple:
    ev = lambda x: _of(x, names, calls)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, bool)):
        return n.value, n.value
    if isinstance(n, ast.Name):
        if n.id != "pi" and n.id not in names:
            raise ExprError(f"unknown name {n.id!r}")
        return (math.pi if n.id == "pi" else names[n.id],) * 2
    if isinstance(n, ast.BinOp) and type(n.op) in OPS:
        return _both(type(n.op), ev(n.left), ev(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
        a = ev(n.operand)
        if isinstance(n.op, ast.Not):
            a = truth(a)
            return 1 - a[1], 1 - a[0]
        return (-a[1], -a[0]) if isinstance(n.op, ast.USub) else a
    if isinstance(n, ast.BoolOp):
        them = [truth(ev(v)) for v in n.values]
        return tuple((min if isinstance(n.op, ast.And) else max)(ends) for ends in zip(*them))
    if isinstance(n, ast.Compare):
        them = [ev(x) for x in (n.left, *n.comparators)]
        return tuple(map(min, zip(*(_compared(type(o), a, b) for o, a, b in zip(n.ops, them, them[1:])))))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        if n.func.id in calls:
            return calls[n.func.id](*[a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else ev(a) for a in n.args])
        if n.func.id in FUNCS:
            return _called(n.func.id, [ev(a) for a in n.args])
    raise ExprError(f"{ast.unparse(n)!r} is not allowed here")


def _compared(op, a, b) -> tuple:
    if op in (ast.Gt, ast.GtE):
        op, a, b = {ast.Gt: ast.Lt, ast.GtE: ast.LtE}[op], b, a
    if op is ast.Lt:
        return YES if a[1] < b[0] else NO if a[0] >= b[1] else EITHER
    if op is ast.LtE:
        return YES if a[1] <= b[0] else NO if a[0] > b[1] else EITHER
    if op not in (ast.Eq, ast.NotEq):
        raise ExprError("only <, <=, >, >=, == and != can compare here")
    same = NO if a[1] < b[0] or b[1] < a[0] else YES if a[0] == a[1] == b[0] == b[1] else EITHER
    return same if op is ast.Eq else (1 - same[1], 1 - same[0])


def _ends(f, *spans) -> tuple:
    """For what has its extremes at the ends of what goes in. Everything if it isn't a number at one of them."""
    try:
        got = [f(*p) for p in itertools.product(*spans)]
    except (ArithmeticError, ValueError):
        return ALL
    return ALL if any(v != v for v in got) else (min(got), max(got))


def _both(op, a, b) -> tuple:
    if op is ast.Pow and max(map(abs, b)) > 64:
        raise ExprError("exponent too large")
    if a[0] == a[1] and b[0] == b[1]:
        v = OPS[op](a[0], b[0])
        if isinstance(v, complex):
            raise ExprError("a power of a number below 0 isn't a number")
        return v, v
    if op in (ast.Div, ast.Mod) and b[0] <= 0 <= b[1]:
        return ALL
    if op is ast.Mod and (b[0] != b[1] or not all(map(math.isfinite, a)) or a[0] // b[0] != a[1] // b[0]):
        return min(0, b[0]), max(0, b[1])
    if op is ast.Pow and a[0] <= 0:
        n = b[0]
        if n != b[1] or n < 0 or a[0] < 0 and n != int(n):
            return ALL
        if a[0] < 0 < a[1] and n and not n % 2:
            return 0, max(x ** n for x in a)
    return _ends(OPS[op], a, b)


def _called(name: str, a: list[tuple]) -> tuple:
    f = FUNCS[name]
    if all(x == y for x, y in a):
        try:
            v = f(*[x for x, _ in a])
        except ValueError as e:
            raise ExprError(f"{name}: {e}") from None
        return v, v
    if name in ("min", "max"):
        if len(a) < 2:
            raise ExprError(f"{name} takes two numbers or more")
        return tuple(map(f, zip(*a)))
    if len(a) != 1 and not (name == "round" and len(a) == 2 and a[1][0] == a[1][1]):
        raise ExprError(f"{name} takes one number")
    x = a[0]
    if name == "abs":
        return (0, max(-x[0], x[1])) if x[0] < 0 < x[1] else _ends(abs, x)
    if name == "round":
        return _ends(lambda v: f(v, *[n for n, _ in a[1:]]), x)
    if name == "sqrt":
        return _ends(f, x)
    if not all(map(math.isfinite, x)):
        return ALL if name == "tan" else (-1, 1)
    within = lambda first, each: first + math.ceil((x[0] - first) / each) * each <= x[1]
    if name == "tan":
        return ALL if within(90, 180) else _ends(f, x)
    top = 90 if name == "sin" else 0
    low, high = _ends(f, x)
    return -1 if within(top + 180, 360) else low, 1 if within(top, 360) else high
