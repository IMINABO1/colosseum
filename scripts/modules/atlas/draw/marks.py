"""Rule findings drawn on the diagram: the shorted path, dead and damaged parts."""
from __future__ import annotations

from .display import Drawing, Flow, Tag, fade, rgb

RED, AMBER = rgb("#e5261f"), rgb("#e08a00")
STATES = {"off": ("OFF", rgb("#6b7280")), "dropout": ("LOW INPUT", AMBER), "brownout": ("RESETTING", AMBER), "damaged": ("DAMAGED", RED), "blown": ("BLOWN", RED),
          "short": ("SHORTED", RED), "overload": ("OVERLOAD", RED), "overheats": ("TOO HOT", RED), "unchecked": ("NOT CHECKED", AMBER)}

MANY = 6        # more unchecked parts than this get a tint only, or their badges would hide an imported design


def badge(d: Drawing, x, y, text, color, size):
    d.tags.append(Tag((x, y), text, size, (1, 1, 1, 1), color, color))


def states(d: Drawing, device_state: dict, boxes: dict, size: float, drop: float = 1.35):
    """Greys out parts that don't work and says why."""
    quiet = sum(s["state"] == "unchecked" for s in device_state.values()) > MANY
    for ref, s in device_state.items():
        if s["state"] not in STATES or ref not in boxes:
            continue
        label, color = STATES[s["state"]]
        x0, y0, x1, y1 = boxes[ref]
        p = size * .5
        if quiet and s["state"] == "unchecked":
            d.rect(x0 - p, y0 - p, x1 - x0 + 2 * p, y1 - y0 + 2 * p, fade(color, .10), fade(color, .5), size * .08, round=size * .5)
            continue
        d.rect(x0 - p, y0 - p, x1 - x0 + 2 * p, y1 - y0 + 2 * p, fade(rgb("#9aa0a8") if s["state"] == "off" else color, .30), color, size * .12, round=size * .5)
        badge(d, (x0 + x1) / 2, y1 + size * 1.5, label, color, size)
        d.tags.append(Tag(((x0 + x1) / 2, y0 - size * drop), s["why"], size * .72, color, color))


def shorted_wires(findings) -> set[str]:
    return {w for f in findings if f.rule == "E01" and f.severity == "error" and not f.waived for w in f.where.get("wires", ())}


def hot_path(d: Drawing, pts, w, amps=None):
    """The shorted path: a pulsing red band with fast current in it."""
    d.pulse = True
    d.line(pts, fade(RED, .28), w * 4.5)
    d.line(pts, RED, w * 1.5)
    d.pulse = False
    if amps:
        d.flows.append(Flow(pts, amps, alarm=True))


def spark(d: Drawing, x, y, r):
    import math
    pts = [(x + math.cos(math.pi * i / 8) * (r if i % 2 == 0 else r * .45), y + math.sin(math.pi * i / 8) * (r if i % 2 == 0 else r * .45)) for i in range(16)]
    d.pulse = True
    d.poly(pts, rgb("#ffd21f"), RED, r * .12)
    d.pulse = False
