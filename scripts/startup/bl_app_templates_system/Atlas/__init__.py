# SPDX-License-Identifier: GPL-2.0-or-later
"""Colosseum: mechanical CAD, schematics, wiring and circuit boards on one design file."""
import bpy
from bpy.app.handlers import persistent


@persistent
def load_handler(_):
    from atlas import ui
    if not bpy.app.background:
        ui.S.design = None
        bpy.app.timers.register(ui.begin, first_interval=.1)


def register():
    from atlas import ui
    ui.register()
    bpy.context.preferences.view.show_splash = False
    bpy.app.handlers.load_factory_startup_post.append(load_handler)


def unregister():
    from atlas import ui
    bpy.app.handlers.load_factory_startup_post.remove(load_handler)
    ui.unregister()
