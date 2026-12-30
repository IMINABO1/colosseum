"""What to order for a board and what it costs. Atlas can't look anything up, so every number here was given to it, with where and when it was read."""
from __future__ import annotations

import json
import re
from datetime import date

from ..doc import CommandError, Design, command, get, real
from ..rules import WARNING, found, rule
from .library import in_words, value_text

TEXTS = ("mpn", "manufacturer", "supplier", "order_number")
PRICE = ("unit_price", "currency", "price_date", "price_source")
JLC = {"lcsc", "jlcpcb", "jlc"}


def _is(ckt, ref: str) -> str:
    """What a part is, to notice when an order number no longer fits it."""
    from ..export import _ratings
    dev, s = ckt.devices[ref], ckt.symbols[ref]
    return " | ".join((dev.title, _ratings(dev, s), s.get("footprint") or dev.footprint or ""))


@command
def set_sourcing(d: Design, refs: str | list, mpn: str | None = None, manufacturer: str | None = None, supplier: str | None = None, order_number: str | None = None,
                 unit_price: float | None = None, currency: str | None = None, price_date: str | None = None, price_source: str | None = None,
                 fitted: bool | None = None, turn: float | None = None, forget: bool = False):
    """Say which real part to order for one symbol, or for several that are the same, such as ["R1", "R2"]. mpn: the maker's part number; order_number: the supplier's own, such as C17414 at LCSC.
    Only give what you read on the supplier's or maker's page; never guess a number or a price. A price needs all of unit_price, currency (USD), price_date (2026-01-31, the day it was read) and price_source (the page).
    fitted=False: nothing is bought or soldered there, such as bare pads for wires. turn: degrees to add to the rotation in the placement file, when the factory's preview shows the part turned.
    An empty text clears a field; forget=True clears everything first. If the part's value or footprint changes later, its order number no longer counts until you set it again."""
    from .circuit import Circuit
    refs = [refs] if isinstance(refs, str) else list(refs)
    if not refs:
        raise CommandError("name at least one part")
    for r in refs:
        get(d.data["circuit"]["symbols"], r, "symbol")
    ckt = Circuit(d.data)
    if len(kinds := {_is(ckt, r) for r in refs}) > 1:
        raise CommandError(f"{in_words(refs)} aren't the same part ({'; '.join(sorted(kinds)[:3])}), so set them one kind at a time")
    texts = {k: v for k, v in zip(TEXTS, (mpn, manufacturer, supplier, order_number)) if v is not None}
    for k, v in texts.items():
        if not isinstance(v, str):
            raise CommandError(f"{k} must be text, not {v!r}")
    texts = {k: v.strip() for k, v in texts.items()}
    price = _price(unit_price, currency, price_date, price_source)
    if not (texts or price or fitted is not None or turn is not None or forget):
        raise CommandError("say what to set: mpn, manufacturer, supplier, order_number, a price, fitted or turn")
    for r in refs:
        s = d.data["circuit"]["symbols"][r]
        old = {} if forget else s.get("sourcing", {})
        if old and old.get("is") != _is(ckt, r):
            old = {k: v for k, v in old.items() if k == "fitted"}
        if any(old.get(k, v) != v for k, v in texts.items()):       # the old price was for another part
            old = {k: v for k, v in old.items() if k not in PRICE}
        new = {**old, **texts, **price}
        if fitted is not None:
            new["fitted"] = bool(fitted)
        if turn is not None:
            new["turn"] = real(turn, "turn") % 360
        new = {k: v for k, v in new.items() if k != "is" and v not in ("", None) and (k, v) not in (("fitted", True), ("turn", 0))}
        s.pop("sourcing", None)
        if new:
            s["sourcing"] = {**new, "is": _is(ckt, r)}


def _price(amount, currency, day, source) -> dict:
    given = dict(zip(PRICE, (amount, currency, day, source)))
    if all(v is None for v in given.values()):
        return {}
    if lacks := [k for k, v in given.items() if v in (None, "")]:
        raise CommandError(f"a price also needs {in_words(lacks)}, so that it can be checked later")
    if not re.fullmatch(r"[A-Za-z]{3}", str(currency)):
        raise CommandError(f"currency must be three letters such as USD or EUR, not {currency!r}")
    try:
        read = date.fromisoformat(str(day))
    except ValueError:
        raise CommandError(f"price_date must look like 2026-01-31, not {day!r}") from None
    if read > date.today():
        raise CommandError(f"price_date {day} hasn't come yet; give the day the price was read")
    return {"unit_price": real(amount, "unit_price", least=0), "currency": str(currency).upper(), "price_date": read.isoformat(), "price_source": str(source).strip()}


@command
def approve_alternate(d: Design, refs: str | list, mpn: str, manufacturer: str = "", why: str = "", remove: bool = False):
    """Say that another maker's part may be soldered in place of the one to order, for one symbol or several that are the same. Only when the person decides so.
    mpn: the maker's part number of the other part. why: what was compared, such as "same value, rating and footprint in both datasheets". remove=True takes the approval back.
    It ends by itself when the part's value or footprint changes."""
    from .circuit import Circuit
    refs, mpn = [refs] if isinstance(refs, str) else list(refs), mpn.strip()
    if not refs or not mpn:
        raise CommandError("name the parts, and the maker's part number of the other one")
    if not remove and not why.strip():
        raise CommandError("say why it may go there instead, for whoever builds it later")
    for r in refs:
        get(d.data["circuit"]["symbols"], r, "symbol")
    ckt = Circuit(d.data)
    if len({_is(ckt, r) for r in refs}) > 1:
        raise CommandError(f"{in_words(refs)} aren't the same part, so approve the other one a kind at a time")
    for r in refs:
        its = kept(ckt, r)
        if not remove and its.get("mpn", "").casefold() == mpn.casefold():
            raise CommandError(f"{mpn} is what {r} is ordered as already")
        other = [x for x in its.get("alternates", []) if x["mpn"].casefold() != mpn.casefold()]
        if remove and len(other) == len(its.get("alternates", [])):
            raise CommandError(f"{mpn} isn't approved for {r}")
        if not remove:
            other.append({"mpn": mpn, "manufacturer": manufacturer.strip(), "why": why.strip()})
        new = {**{k: v for k, v in its.items() if k != "alternates"}, **({"alternates": other} if other else {})}
        s = d.data["circuit"]["symbols"][r]
        s.pop("sourcing", None)
        if new:
            s["sourcing"] = {**new, "is": _is(ckt, r)}


def kept(ckt, ref: str) -> dict:
    """What was said about buying a part, without what was said about what it used to be."""
    its = ckt.symbols[ref].get("sourcing", {})
    if any(k in its for k in (*TEXTS, *PRICE, "alternates")) and its.get("is") != _is(ckt, ref):
        its = {k: v for k, v in its.items() if k == "fitted"}
    return {k: v for k, v in its.items() if k != "is"}


def instead(ckt, ref: str) -> list[dict]:
    """The other parts that may be soldered in a place."""
    return kept(ckt, ref).get("alternates", [])


def lines(board) -> list[dict]:
    """One line for each different part to buy, with the places it goes. An order number set for what a part used to be is left out."""
    ckt, out = board.ckt, {}
    for ref in board.parts:
        s, dev = ckt.symbols[ref], ckt.devices[ref]
        its = s.get("sourcing", {})
        if its.get("fitted") is False:
            continue
        what = _is(ckt, ref)
        changed = any(k in its for k in (*TEXTS, *PRICE)) and its["is"] != what
        its = {} if changed else {k: v for k, v in its.items() if k in (*TEXTS, *PRICE)}
        other = instead(ckt, ref)
        row = out.setdefault((what, changed, *its.items(), json.dumps(other)), {"refs": [], "value": value_text(dev, s) or dev.title, "title": dev.title, "footprint": board.footprint_name(ref), "changed": changed, **({"instead": other} if other else {}), **its})
        row["refs"].append(ref)
    return list(out.values())


@command
def board_cost(d: Design, boards: int = 1):
    """What the parts for this many boards cost, from the prices set with set_sourcing. Changes nothing. It says which parts have no price and how old the prices are.
    The empty board, soldering, spare parts, shipping and tax aren't in it."""
    from .board import Board
    from .circuit import Circuit
    b = Board(Circuit(d.data))
    if not b.exists:
        raise CommandError("make a board first with set_board")
    if isinstance(boards, bool) or real(boards, "boards", least=1) != int(boards):
        raise CommandError("boards must be a whole number")
    rows, total, each, days, unpriced = lines(b), {}, {}, [], []
    for r in rows:
        if "unit_price" not in r:
            unpriced += r["refs"]
            continue
        for table, n in ((total, int(boards)), (each, 1)):
            table[r["currency"]] = table.get(r["currency"], 0) + r["unit_price"] * len(r["refs"]) * n
        days.append(r["price_date"])
    parts = sum(len(r["refs"]) for r in rows)
    out = {"boards": int(boards), "total": {c: round(v, 2) for c, v in total.items()}, "per_board": {c: round(v, 4) for c, v in each.items()}, "parts_per_board": parts, "without_price": unpriced}
    said = ["No part has a price yet"] if not days else [f"{int(boards)} board{'s' * (boards != 1)}: {' plus '.join(f'{v:.2f} {c}' for c, v in total.items())} for the parts"]
    if days:
        old = (date.today() - date.fromisoformat(min(days))).days
        out |= {"oldest_price": min(days), "newest_price": max(days), "oldest_days": old}
        said.append(f"{len(unpriced)} of {parts} parts on each board have no price, so the real cost is higher" if unpriced else f"all {parts} parts on each board have a price")
        said.append(f"the oldest price was read {f'{old} days ago' if old > 1 else 'yesterday' if old else 'today'}")
    return {**out, "summary": "; ".join(said) + "."}


@rule("P09", "Nothing to order for a part", "board", WARNING)
def unsourced(ctx):
    """On a board that a factory assembles, every part needs an order number. Set assembled on the board to ask for this."""
    if not ctx.board.exists or not ctx.board.pcb.get("assembled"):
        return
    for r in lines(ctx.board):
        if r.get("order_number"):
            continue
        refs, many = r["refs"], len(r["refs"]) > 1
        what = f"{in_words(refs[:6])}{f' and {len(refs) - 6} more' if len(refs) > 6 else ''} ({r['value']}, {r['footprint']})"
        if r["changed"]:
            yield found(f"{what} {'have' if many else 'has'} changed since the order number was set, so it may be for another part.", "Look the part up again and set it with set_sourcing.", title="Order number for another part", symbols=refs)
        else:
            yield found(f"{what} {'have' if many else 'has'} no order number, so the factory doesn't know what to fit.", "Look it up at the supplier and set it with set_sourcing, or set fitted=False if nothing goes there.", symbols=refs)
