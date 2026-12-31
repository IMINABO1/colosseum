"""What an expression can come to when its numbers are only known to lie between two values. Every value that sampling finds has to lie in the span, and where one number occurs once the span has to be no wider than that."""
import itertools
import math
import random

from atlas import expr, spans
from atlas.expr import ExprError

SPANS = {"a": (-3.0, 2.0), "b": (0.5, 4.0), "c": (-200.0, 500.0), "d": (1.0, 1.0)}


def of(text, **k):
    return spans.evaluate(text, {"n": 2.0}, {"read": lambda name: {**SPANS, **k}[name]})


def sampled(text, names, n=4000):
    rnd, out = random.Random(1), []
    ends = list(itertools.product(*(SPANS[x] for x in names)))
    for k in range(n):
        at = dict(zip(names, ends[k] if k < len(ends) else [rnd.uniform(*SPANS[x]) for x in names]))
        try:
            out.append(float(expr.evaluate(text, {"n": 2.0}, {"read": at.get})))
        except (ExprError, ZeroDivisionError):
            pass
    return out


def test_every_sampled_value_lies_in_the_span():
    a, b, c = (f"read('{x}')" for x in "abc")
    for text, names in ((f"{a} + {b}", "ab"), (f"{a} - {b}", "ab"), (f"{a} * {b}", "ab"), (f"{a} / {b}", "ab"), (f"{b} / {a}", "ab"), (f"{a} % 3", "a"), (f"{b} % 0.7", "b"), (f"{a} ** 2", "a"),
                        (f"{a} ** 3", "a"), (f"{b} ** {a}", "ab"), (f"{b} ** -1", "b"), (f"abs({a})", "a"), (f"abs({a} - 1) * {b}", "ab"), (f"sqrt({b})", "b"), (f"sin({c})", "c"), (f"cos({c})", "c"), (f"sin({a})", "a"), (f"tan({a})", "a"),
                        (f"tan({c})", "c"), (f"min({a}, {b}, 1)", "ab"), (f"max({a}, {b})", "ab"), (f"round({a})", "a"), (f"-{a} + n * pi", "a"), (f"{a} < {b}", "ab"), (f"0 < {a} <= 1", "a"), (f"{a} > 1 or {b} > 3", "ab"),
                        (f"{a} > -4 and not {b} > 5", "ab"), (f"{a} == 1", "a"), (f"{a} != 9", "a")):
        low, high = of(text)
        got = sampled(text, names)
        assert got and low - 1e-9 <= min(got) and max(got) <= high + 1e-9, (text, (low, high), min(got), max(got))


def test_spans_are_as_narrow_as_they_can_be():
    for text, want in (("abs(read('a'))", (0, 3)), ("read('a') ** 2", (0, 9)), ("read('b') - 1", (-.5, 3)), ("-read('b')", (-4, -.5)), ("sin(read('c'))", (-1, 1)), ("1 / read('b')", (.25, 2)), ("read('d') + n", (3, 3)),
                       ("read('b') > 0", (1, 1)), ("read('b') > 4", (0, 0)), ("read('b') >= 4", (0, 1)), ("read('a') > 0", (0, 1)), ("read('a') == read('b')", (0, 1)), ("read('a') == 7", (0, 0))):
        got = of(text)
        assert all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(got, want)), (text, got, want)


def test_what_is_no_number_somewhere_is_not_judged():
    assert of("1 / read('a')") == of("sqrt(read('a'))") == of("read('a') ** 0.5") == spans.ALL
    for text in ("other", "1 / 0", "sqrt(-1)", "read('a') ** 100", "min(read('a'))"):
        try:
            of(text)
        except ExprError:
            continue
        raise AssertionError(text)
