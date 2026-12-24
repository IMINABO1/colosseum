#!/bin/sh
# Copies the Atlas scripts into the built app, so a change shows without compiling.
cd "$(dirname "$0")" || exit 1
to=build/bin/5.2/scripts
cp -r scripts/modules/atlas "$to/modules/"
cp -r scripts/startup/bl_app_templates_system/Atlas "$to/startup/bl_app_templates_system/"
