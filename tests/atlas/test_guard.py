"""The assistant simulates in Atlas, where the person can watch, and nowhere else."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
from atlas.agent.guard import BOARD, PROGRAM, SIMULATOR, VIDEO, strays, wants_video  # noqa: E402
from atlas.agent.providers import Codex  # noqa: E402


def test_simulating_or_filming_on_the_side_is_turned_down():
    for tool, given, why in (
            ("Bash", {"command": "cat > run.py <<'E'\nfrom atlas.mech import motion\nmotion.simulate(d)\nE"}, SIMULATOR),
            ("Write", {"file_path": "h.py", "content": "import sys\nfrom atlas.doc import Design"}, SIMULATOR),
            ("PowerShell", {"command": "python -m atlas.mech.aside"}, SIMULATOR),
            ("Bash", {"command": "python -c 'import pybullet'"}, SIMULATOR),
            ("Bash", {"command": "ffmpeg -y -framerate 30 -i f%04d.png out.mp4"}, VIDEO),
            ("Bash", {"command": "blender -b -P a.py"}, ""),
            ("PowerShell", {"command": "$v=\"C:\\microbot\\tiles-hook-fold-release.mp4\"; Start-Process $v"}, VIDEO),
            ("Bash", {"command": "PY=/c/atlas-blender/build/bin/5.2/python/bin/python.exe; cd /tmp/sim; $PY run.py"}, SIMULATOR),
            ("Write", {"content": "bpy.ops.render.render(animation=True)"}, VIDEO)):
        assert strays(tool, given) == why, given


def test_ordinary_work_goes_on():
    for tool, given in (("mcp__atlas__atlas_motion", {"name": "import atlas"}), ("Read", {"file_path": "atlas/mech/motion.py"}), ("Bash", {"command": "python -c 'import math, json'"}),
                        ("Bash", {"command": "ls microbot/.atlas; where ffmpeg"}), ("Bash", {"command": "cat atlas.json"})):
        assert strays(tool, given) == "", given


def test_a_video_is_made_only_when_asked_for():
    assert wants_video("make me a video of the bridge") and wants_video("export it as mp4") and wants_video("I don't like this. Record a gif")
    assert wants_video("open the video again") and wants_video("can i have a video of it, without labels")
    for said in ("it still created the video i dont want that cuz i didnt ask", "you opened the video, I never asked for it", "why did it create a video", "show the sim not a video", "I see the video but I didn't want it"):
        assert not wants_video(said), said
    assert not wants_video("let me see the sim") and not wants_video("don't make an MP4 video, use the simulation tab") and not wants_video(VIDEO.split(". ")[0])
    film = {"command": "ffmpeg -i a.png b.mp4"}
    assert strays("Bash", film) and not strays("Bash", film, video=True)
    assert strays("Bash", {"command": "python -m atlas.mech.aside"}, video=True)


def test_codex_is_refused_and_told_why():
    codex, sent = Codex(Path(".")), []

    class Rpc:
        async def call(self, method, params):
            sent.append(params["input"][-1]["text"])

    async def ask(_):
        raise AssertionError("the person was asked")

    async def go():
        codex.rpc, codex.ask, codex.thread_id, codex.turn_id = Rpc(), ask, "t", "u"
        got = await codex._request("item/commandExecution/requestApproval", {"command": "ffmpeg -i a.png b.mp4"})
        await asyncio.sleep(0)
        return got
    assert asyncio.run(go()) == {"decision": "decline"} and sent == [VIDEO] and not codex.video


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_the_real_board_is_only_reached_through_atlas():
    for command in ("avrdude -p atmega328p -P COM3 -U flash:w:x.hex", "ssh -i ~/.ssh/atlas_boards pi@raspberrypi.local reboot", "scp main.py pi@raspberrypi.local:atlas_program/", '& "C:\\x\\arduino-cli.exe" upload -p COM3 -b arduino:avr:uno', "$p = New-Object System.IO.Ports.SerialPort COM3,9600", "python -c 'import serial; serial.Serial(\"COM3\")'",
                    "echo x > //./COM3", "echo '{\"do\": \"send\"}' >> .atlas/bench/inbox.jsonl"):
        assert strays("Bash", {"command": command}) == BOARD, command
    for command in ("arduino-cli compile -b arduino:avr:uno x", "ls .atlas/runs", "echo upload the board"):
        assert strays("Bash", {"command": command}) == "", command
    assert strays("mcp__atlas__atlas_board", {"do": "upload"}) == ""


def test_the_assistant_cannot_let_a_program_run():
    for tool, given in (("Bash", {"command": "echo {} > ~/Documents/Atlas/.atlas/allowed_programs/ab.json"}), ("Write", {"file_path": "C:\\Users\\a\\Documents\\Atlas\\.atlas\\allowed_programs\\ab.json", "content": "{}"}),
                        ("Bash", {"command": "$PY -c 'from atlas.consent import allow'"}), ("PowerShell", {"command": "$env:ATLAS_HOME = 'x'"})):
        assert strays(tool, given) == PROGRAM, given
