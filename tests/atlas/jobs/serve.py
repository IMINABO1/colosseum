"""Atlas's MCP server as a job runs it. It first notes which copy of Atlas it is, so a comparison of two versions can be trusted."""
import os
import runpy
import sys
from pathlib import Path

del sys.path[0]     # this folder, which "python -m atlas.agent.server" wouldn't have either

import atlas  # noqa: E402

Path(os.environ["ATLAS_JOBS_SERVER"]).write_text(atlas.__file__, encoding="utf-8")
if spare := os.environ.get("ATLAS_JOBS_PHYSICS"):
    from atlas.mech import engine
    try:
        engine._library()
    except engine.EngineMissing:
        engine.FILE = spare     # it looks beside its own files, where a copy of the package has no build
runpy.run_module("atlas.agent.server", run_name="__main__")
