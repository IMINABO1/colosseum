# Colosseum

![A simulated rover stops 52 mm before a wall, and Colosseum refuses to release it. One number in its program changes, it stops in time, and it can be released.](doc/launch/rover.gif)

An app for designing real hardware, built from [Blender](https://www.blender.org) 5.2, the free 3D suite, whose authors wrote most of the code here. The parts, the circuit, the circuit board and the program on it are one design, checked by one set of rules and simulated together. You and an AI assistant change it through the same commands.

**This is an early test version.** It is for people who want to try it, take it apart or help. Don't rely on it alone for anything that could hurt somebody or cost you a lot.

## Try it without the app

A small robot drives at a wall in a simulation and has to stop in time. Its first program reacts too late, so Colosseum refuses to release it. The corrected program meets its goals and is released, with its proof. The simulation takes about three minutes, and setting it up the first time a few more, besides the download.

You need Windows 10 or 11 (64 bit), [Git](https://git-scm.com/downloads/win), [Python 3.13](https://www.python.org/downloads/windows/), and the [Build Tools for Visual Studio](https://visualstudio.microsoft.com/downloads/) with "Desktop development with C++".

Get only what this needs, about 50 MB. In a Command Prompt:

```
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/IMINABO1/colosseum
cd colosseum
git sparse-checkout set --no-cone /atlas_deps/ /build_files/colosseum_headless/ /build_files/utils/make_colosseum_zip.py /doc/closed-loop-robot/ /extern/bullet2/ /intern/atlas_mcu/ /intern/atlas_physics/ /scripts/modules/atlas/ /tests/atlas/ /quickstart.bat /ATLAS.md
git checkout
.\quickstart.bat
```

It says what it downloads (up to 370 MB) and asks first. The results are in `build\rover-demo`: the numbers in `result.json`, the graphs as `.csv`, and the release in `releases\A`. How far from the wall the rover stops differs a little between computers: 52 to 57 mm with the first program and 271 to 285 mm with the corrected one on those we tried, where the goal is at least 200 mm. No real robot has driven yet, and the release says so. [What the rover is made of](doc/closed-loop-robot/rover.py), with its assumptions.

## Get the app

There is no download yet. [Setting up](ATLAS.md) says how to build it on Windows: about 7 GB of libraries, Visual Studio 2022, and `build_atlas.bat`. Linux and macOS haven't been tried.

## What it does, and how far to trust it

| | |
|---|---|
| **Mechanical parts and assemblies** | Exact solids, tolerances, drawings, joints, collisions, loads |
| **Circuits and boards** | Schematic, rules, SPICE simulation, layout, exports for making the board |
| **Programs on chips** | An Arduino Uno's or ESP32's program runs in the simulated circuit |
| **Movement** | The program drives the motors, the motors move the parts, and the sensors see the room |
| **Releases** | A version goes out only when every check holds or a named person accepted it, with a hash of every file |

- **Nothing has been compared with real hardware yet.** The simulations are compared with calculations by hand and with other programs, and putting programs on boards was tried with stand-ins that answer as the real ones do. [ATLAS.md](ATLAS.md) says for each feature what it was tried on and what it can't show.
- The rules find many mistakes, but not all. A design without findings can still be wrong.
- For chips, FPGAs and mains voltage, have somebody who knows the field look at it.

## Take part

[CONTRIBUTING.md](CONTRIBUTING.md) says how to test a change and what to write in a pull request. The code is in `scripts/modules/atlas`, and the tests in `tests/atlas`. The project was first called Atlas, and its files still are.

## Licence

Colosseum is a changed version of [Blender](https://www.blender.org) 5.2, whose authors made most of what is in this repository. It isn't made or supported by the Blender Foundation. Blender as a whole is under the [GNU General Public License, version 3 or later](release/license/spdx/GPL-3.0-or-later.txt), and so is Colosseum as a whole. Single files can have another licence that fits, which they name. KiCad's part libraries are under [CC-BY-SA 4.0 with an exception](scripts/modules/atlas/libraries/kicad/LICENSE.md). [Licences](doc/launch/licences.md) says what to do before giving the app to others.
