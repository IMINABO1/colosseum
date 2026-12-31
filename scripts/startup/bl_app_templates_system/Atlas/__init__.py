# SPDX-License-Identifier: GPL-2.0-or-later
"""Colosseum: mechanical CAD, schematics, wiring and circuit boards on one design file."""
import importlib.util
import os
from pathlib import Path

import bpy
from bpy.app.handlers import persistent


@persistent
def load_handler(_):
    from atlas import ui
    if not bpy.app.background:
        ui.S.design = None
        bpy.app.timers.register(ui.begin, first_interval=.1)


def set_up() -> bool:
    """Whether the packages that Colosseum is made with are here. A downloaded app doesn't bring them."""
    import atlas  # noqa: F401  (it says where they are)
    return importlib.util.find_spec("build123d") is not None


def offer_setup():
    """Says what is missing, starts what gets it if the person wants that, and closes this window, which could show nothing."""
    import ctypes
    get = next((f for p in Path(bpy.app.binary_path).parents for name in ("setup_colosseum.bat", "setup_atlas.bat") if (f := p / name).is_file()), None)
    said = "Colosseum isn't set up yet: the packages that it works with aren't here."
    yes = ctypes.windll.user32.MessageBoxW(None, f"{said}\n\nStart {get.name} now? It says how much it gets, and asks before it does." if get else f"{said} See Setting up in ATLAS.md.", "Colosseum", 0x44 if get else 0x40)
    if get and yes == 6:
        os.startfile(get)
    bpy.ops.wm.quit_blender()


def register():
    if not set_up():
        print("Colosseum isn't set up yet. setup_colosseum.bat, or setup_atlas.bat in the source, gets what is missing.")
        if not bpy.app.background:
            bpy.app.timers.register(offer_setup, first_interval=.1)
        return
    from atlas import ui
    ui.register()
    bpy.context.preferences.view.show_splash = False
    bpy.app.handlers.load_factory_startup_post.append(load_handler)


def unregister():
    if load_handler not in bpy.app.handlers.load_factory_startup_post:
        return
    from atlas import ui
    bpy.app.handlers.load_factory_startup_post.remove(load_handler)
    ui.unregister()
