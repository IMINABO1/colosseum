"""What every text window of Atlas shares: finding its window, and taking back what was typed."""
from __future__ import annotations

import bpy

_past: dict = {}        # for each text, its earlier wordings and which of them it has now
ROOM = 20_000_000       # characters kept for each text


def write(t, words: str, line: int = 0, char: int = 0):
    t.clear()
    t.write(words)
    t.cursor_set(min(line, len(t.lines) - 1), character=char)


def remember(t):
    """Atlas has its own undo for the design, so typing needs one too."""
    words, h = t.as_string(), _past.setdefault(t.name, [[], -1])
    if h[1] >= 0 and h[0][h[1]][0] == words:
        return
    h[0] = [*h[0][:h[1] + 1], (words, t.current_line_index, t.current_character)][-300:]
    while len(h[0]) > 2 and sum(len(x[0]) for x in h[0]) > ROOM:
        h[0].pop(0)
    h[1] = len(h[0]) - 1


def forget(t):
    _past.pop(t.name, None)


def step(t, redo=False) -> bool:
    """Go one wording back or forward. False if there is none."""
    remember(t)
    h = _past[t.name]
    to = h[1] + (1 if redo else -1)
    if not 0 <= to < len(h[0]):
        return False
    h[1] = to
    write(t, *h[0][to])
    return True


def follow(t, seen: dict, at, new: str | None) -> bool:
    """Bring a text up to date when the design got another wording of it. True if the person was in the middle of changing it, so that it was left alone.
    seen: what the design held for each text when it was last looked at."""
    remember(t)
    old, seen[at] = seen.get(at), new
    if new == old or new is None:
        return False
    mine = t.as_string().rstrip()
    if mine == (old or "").rstrip():
        write(t, new)
        return False
    return mine != new.rstrip()


def show(context, t, key: str):
    """Put a text in the window that has one of its kind, or in a window of its own."""
    if context.space_data and context.space_data.type == "TEXT_EDITOR" and context.space_data.text and context.space_data.text.get(key) is not None:
        context.space_data.text = t
        return
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "TEXT_EDITOR" and a.spaces.active.text and a.spaces.active.text.get(key) is not None:
                a.spaces.active.text = t
                a.tag_redraw()
                return
    bpy.ops.wm.window_new()
    area = context.window_manager.windows[-1].screen.areas[0]
    area.type = "TEXT_EDITOR"
    area.spaces.active.text = t
    area.spaces.active.show_line_numbers = True
    area.spaces.active.show_syntax_highlight = True
    area.spaces.active.show_word_wrap = True


def of(context, key: str):
    """The text in this window if it is of this kind."""
    t = getattr(context.space_data, "text", None) if context.space_data and context.space_data.type == "TEXT_EDITOR" else None
    return t if t and t.get(key) is not None else None
