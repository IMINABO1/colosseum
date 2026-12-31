# Licences, before anybody else gets Colosseum

What was found on 31 December 2026 by reading the licence files, the packages' own data and the makers' pages. It isn't legal advice.

## What the GPL asks for

Blender as a whole is under the GNU General Public License, version 3 or later, so an app built from it is too. Giving the source to others, or a built app, each has its duties:

| | What it takes | How it is done here |
|---|---|---|
| **The source on GitHub** | Keep the licence texts and the names of the authors, and say that it was changed | Nothing of Blender's was removed from `COPYING`, `doc/license`, `release/license` or the files. The README says that this is a changed Blender |
| **The app as a .zip** | Everybody who gets it can get the *exact* source it was built from, with the scripts that build it, for as long as the .zip is given out, and at no cost | `make_colosseum_zip.py` packs only an app that was built from a commit without changes, and writes that commit and its address into the .zip. **The commit has to be public first** |
| | The licence goes along | `COPYING.txt`, `license/` and KiCad's `LICENSE.md` are in it |
| | No further limits, such as "not for companies" | None are made |

Selling it is allowed. Whoever buys it may give it on for nothing.

- **Blender's ready-made libraries** are in the app too, and the GPL's duty covers them. Their own project keeps the scripts and addresses of each one (`build_files/build_environment`, and `lib/windows_x64` as a fixed commit). The .zip points there. If those pages went away, the duty would stay; `python build_files/utils/make_source_archive.py --include-packages` is Blender's way to pack all of it, once its packages were downloaded.
- **Names:** the GPL doesn't cover the name or the logo of Blender. Colosseum has its own, and "based on Blender" is a fact that may be said. The programs are still called `blender.exe` and `blender-launcher.exe`. `release/windows` still has Blender's icons for its installer, so the .zip is used and not that installer.

## What comes from others

| | Licence | In the .zip? |
|---|---|---|
| Blender and its libraries | GPL 3 or later as a whole; each one in `release/license/license.md` | yes |
| Bullet, for movement | zlib | yes, compiled in |
| KiCad's symbols and footprints | CC-BY-SA 4.0, with an exception for designs made with them | yes, unchanged, with `LICENSE.md` |
| Python packages of `site.lock` | Mostly MIT, BSD, Apache 2.0, ISC and PSF; `certifi` MPL 2.0; `nanocct` (Open CASCADE) LGPL 2.1 with an exception | no, setup gets them from PyPI |
| **`claude-agent-sdk`** | Its package says MIT, but it holds Claude's own program (328 MB), and Anthropic's [terms](https://code.claude.com/docs/en/legal-and-compliance) apply to that | **no, and it must not be.** Each person's computer gets it from PyPI |
| ngspice, Yosys, nextpnr | Free licences of their own, which come with them | no, setup gets them from their makers |
| Arduino tools and boards | GPL 3, and others for the boards | no, setup gets them from Arduino |
| The ESP32's start-up code | Espressif's | no, setup gets it from Espressif |

The rule behind this: **what we don't build, the person's own computer gets from its maker.** A .zip with everything in it would be easier to use, but would need the source of all of it as well, and leave out Claude.

Sources: [GNU's questions about the GPL](https://www.gnu.org/licenses/gpl-faq), [gpl-violations.org about source code](https://gpl-violations.org/faq/sourcecode-faq), [Blender's licence](https://www.blender.org/about/license/) and [logo](https://www.blender.org/about/logo/).
