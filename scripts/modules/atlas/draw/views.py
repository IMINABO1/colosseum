from __future__ import annotations

from ..rules import Context, Report, check
from .display import Drawing

VIEWS = ("schematic", "wiring", "board")


def draw_view(design, view: str, ctx: Context | None = None, report: Report | None = None, **options) -> Drawing:
    ctx = ctx or Context(design)
    report = report or check(design, ("elec", "board") if view == "board" else ("elec",), ctx)
    name = design.data["name"]
    dc = ctx.dc if view != "board" and ctx.dc.converged else None
    if view == "schematic":
        from . import schematic
        return schematic.draw(ctx.ckt, report, dc, title=name, rev=design.data["rev"], **options)
    if view == "wiring":
        from . import wiring
        return wiring.draw(ctx.ckt, report, dc, title=name, **options)
    if view == "board":
        from . import board2d
        return board2d.draw(ctx.board, report, title=name, **options)
    raise ValueError(f"view must be one of {', '.join(VIEWS)}")
