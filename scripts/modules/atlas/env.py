"""Puts Atlas's bundled packages ahead of the older copies Blender ships."""
from __future__ import annotations

import os
import site
import sys
from pathlib import Path


def deps_dir() -> Path | None:
    here = Path(__file__).resolve()
    candidates = [os.environ.get("ATLAS_DEPS"), *(p / "atlas_deps" / "site" for p in here.parents)]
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
    return deps
