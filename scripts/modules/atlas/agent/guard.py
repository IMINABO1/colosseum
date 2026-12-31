"""Keeps an assistant to Atlas's own simulator, whose runs play on the Simulation tab, where the person looks for them."""
from __future__ import annotations

import re

HERE = "Run it with atlas_motion, or atlas_simulate for a circuit: that plays on the Simulation tab. If it already ran there, atlas_look with view \"simulation\" plays it for them. "
SIMULATOR = ("The person can't see a simulation that runs outside Colosseum. " + HERE +
             "free lets go of parked parts, and driven joints get shapes fine enough for hooks and pockets. If it still can't show this, tell them what is missing, and don't work around it.")
VIDEO = "They didn't ask for a video file, so don't make one or open one, also not one from before. " + HERE + "Only when they ask for a video, in those words, may you make or open one."

BOARD = "Only Colosseum talks to a real board, and only after the person says yes. Use atlas_board: it asks them, puts the program on the board, reads it and tests on it."

PROGRAM = "Only the person can say whether a program of the design may run on this computer. Simulate, and Colosseum asks them."

# Scripts from an earlier task don't say what they import, but they need Atlas's own Python.
_OWN = re.compile(r"\b5\.\d+[\\/]+python[\\/]|\b(?:from|import)\s+atlas\b|-m\s+atlas\b|\b(?:from|import)\s+(?:pybullet|mujoco|pymunk|pychrono|genesis)\b", re.I)
_FILM = re.compile(r"\bffmpeg(?:\.exe)?[\"']?\s+-|render\.render\([^)]*animation\s*=\s*True|--render-anim\b|\bVideoWriter\b|\bFuncAnimation\b|\bimport\s+imageio\b|\bsave_all\s*=\s*True|\.(?:mp4|webm|mov|avi|mkv|gif)\b", re.I)
_WANTED = re.compile(r"\b(?:make|create|record|export|render|save|turn|convert|film|want|need|have|give|send|share|get|find|show|see|watch|open|play|delete|remove)\b[^.!?\n]*?\b(?:videos?|mp4|gifs?|movies?|webm)\b", re.I)
_NOT = re.compile(r"\b(?:no|not|\w+n['’]?t|never|stop|without|instead of|rather than|why)\b[^.!?\n]*$", re.I)
_BOARD = re.compile(r"\bavrdude\b|\barduino-cli\b[^\n]*\b(?:upload|burn-bootloader|monitor|debug)\b|\besptool|\bpio\b[^\n]*\bupload\b|\bSerialPort\b|\bserial\.Serial\b|[\\/]{2}\.[\\/]COM\d|\.atlas[\\/]+bench\b|\batlas_(?:boards|known_hosts|program)\b|\bnetwork_boards\b", re.I)
_ALLOW = re.compile(r"allowed_programs|program_python|ATLAS_HOME|ATLAS_PROGRAM_|\batlas[\\/.]+consent\b", re.I)
_REGRET = re.compile(r"[^.!?\n]*\b(?:not|never|\w+n['’]?t)\s+(?:\w+\s+)?(?:want|ask|need)", re.I)


def wants_video(said: str) -> bool:
    """Whether the person asks for a video, and doesn't just say they want none."""
    return any(not _NOT.search(said[:m.end()]) and not _REGRET.match(said, m.end()) for m in _WANTED.finditer(said))


def strays(tool: str, given, video=False) -> str:
    """Why the assistant may not do this, in words it can act on, or "" if it may."""
    if tool.startswith("mcp__atlas__") or tool in ("Read", "Glob", "Grep", "WebSearch", "WebFetch"):
        return ""
    text = "\n".join(_texts(given))
    if _ALLOW.search(text):
        return PROGRAM
    if _OWN.search(text):
        return SIMULATOR
    if _BOARD.search(text):
        return BOARD
    return VIDEO if not video and _FILM.search(text) else ""


def _texts(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, (dict, list, tuple)):
        for x in v.values() if isinstance(v, dict) else v:
            yield from _texts(x)
