"""Puts Atlas's bundled packages ahead of the older copies Blender ships. Without Blender, they come from atlas_deps/headless."""
from __future__ import annotations

import importlib.util
import os
import site
import sys
from pathlib import Path


def deps_dir() -> Path | None:
    here = Path(__file__).resolve()
    candidates = [os.environ.get("ATLAS_DEPS"), *(p / "atlas_deps" / name for name in ("site", "headless") for p in here.parents)]
    return next((Path(c) for c in candidates if c and Path(c).is_dir()), None)


def activate() -> Path | None:
    deps = deps_dir()
    if deps is None or str(deps) in sys.path[:1]:
        return deps
    before = list(sys.path)
    site.addsitedir(str(deps))
    added = [p for p in sys.path if p not in before and p != str(deps)]
    sys.path[:] = [str(deps), *added, *(p for p in before if p != str(deps))]
    stale = sys.modules.get("typing_extensions")
    if stale is not None and not str(getattr(stale, "__file__", "")).startswith(str(deps)):
        del sys.modules["typing_extensions"]
    if importlib.util.find_spec("numpy") is None:       # atlas_deps/site leaves out what Blender's Python has
        sys.path += [str(p) for q in Path(__file__).resolve().parents if (p := q / "atlas_deps" / "headless").is_dir()]
    return deps
