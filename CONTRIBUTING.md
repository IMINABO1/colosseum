# Taking part in Colosseum

This is about Colosseum's own code: `scripts/modules/atlas`, `scripts/startup/bl_app_templates_system/Atlas`, `intern/atlas_mcu`, `intern/atlas_physics`, `atlas_deps` and `tests/atlas`. For anything in the rest of Blender, go to [Blender itself](https://developer.blender.org/docs/handbook/contributing/), so that everybody gets it.

## Before you start

- **A wrong result** is the most useful thing to report, above all "it said this holds, and it doesn't". Say what you made, what Colosseum said, and what is right, and how you know: a calculation, a data sheet, a measurement. Add the `design.atlas.json` if you may share it.
- **Something big:** open an issue first, so that nobody works in vain.

## Testing a change

Without the app, once `quickstart.bat` has run (a PowerShell window, in the top folder):

```
py -3.13 tests/atlas/run_all.py (Get-Content tests/atlas/short.txt) --none-skipped
```

Every test needs more, about 550 MB to download, and takes from half an hour to some hours:

```
git lfs pull --include "scripts/modules/atlas/libraries/**"
py -3.13 atlas_deps/setup.py --tests
py -3.13 tests/atlas/run_all.py --again
```

Tests whose program isn't there (KiCad, LibreLane, MuJoCo, a Linux in WSL) are skipped, and named at the end. Say so in the pull request if your change needs one of them.

## What a change needs

- **A number that is checked against something else.** A new rule or simulation has a test that compares it with a calculation by hand, another program or a measurement, and names which. A test that only repeats what the code gave proves nothing.
- **No check made weaker to get a design through.** If a rule is wrong, fix the rule and say why, with a test for the case it got wrong and one for the case it must still find.
- **What isn't known is said.** If something is assumed or left out, the result says so to the person who reads it.
- **Fixed versions.** A new package or tool goes into `atlas_deps`, with its version and hash, and its licence has to fit the GPL.
- Text that people see is plain and short, and calls the app Colosseum.

Your change is given out under the GNU General Public License, version 2 or later, like the files it is in.
