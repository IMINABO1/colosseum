# Giving Colosseum to others

State of 31 December 2026. Nothing has been published.

## Were there secrets in the code or its history?

All 79 commits on top of Blender were searched, on every branch: 1,238 different files and versions of files, and the messages.

- **No** passwords, private keys, access tokens or addresses with a password in them, and no folders or files of a person. What looks like one is a made-up example (`you@example.com`, `pi@raspberrypi.local`).
- **Every commit has its author's name and e-mail address**, which everybody can read once it is on GitHub. GitHub has an address that hides yours, but the commits that are there would have to be written anew.
- **A .zip built on a person's computer** has the name of their Windows account in `blender.exe`, as part of the folder it was compiled in. The packer says so. One built by GitHub doesn't.
- Not searched: the inside of KiCad's two libraries, and Blender's own history, which is public already.

## The source on GitHub

1. **Make the repository.** This copy of the code has only the last commit of Blender's history, and GitHub refuses a push from such a copy unless it has the rest. Two ways:
   - A fork of [blender/blender](https://github.com/blender/blender), which has Blender's commit that this is based on (checked). Little to upload. GitHub shows it as a fork, and searches leave forks out by default.
   - A repository of its own, after `git fetch --unshallow`, which gets Blender's whole history (more than 1 GB).
2. **Large files.** 877 MB are in Git LFS, 793 MB of them Blender's own test files. They count against the storage and the traffic of whoever owns the repository, also each time somebody downloads them. `quickstart.bat` and the short tests need none of them; the app and KiCad's parts need about 85 MB.
3. **Push** to the new address, never to `origin`, which is Blender's own server.
4. In the settings: turn on Actions and private reports of security problems, and make the check *Rover and short tests* a condition for pull requests.

Not tried, because it needs a push: whether GitHub takes the large files in a fork, and both workflows.

## The app as a .zip

`.github/workflows/app.yml` builds it on GitHub when somebody starts it by hand, packs it, unpacks it elsewhere, sets it up and starts it. On your own computer, after `build_atlas.bat`:

```
build\bin\5.2\python\bin\python.exe build_files\utils\make_colosseum_zip.py --source https://github.com/NAME/REPOSITORY
```

The .zip is about 300 MB. Whoever unpacks it gets 550 MB more with `setup_colosseum.bat`. [Licences](licences.md) says what else it takes. Before a first .zip goes out:

- Its commit is public, and stays.
- It has been set up and used on a Windows that never had Colosseum, Visual Studio or Python. **That hasn't been done yet.**
- Windows warns about programs that aren't signed. A certificate costs money each year; without one, say in the download's description what people will see.

## The rover

`quickstart.bat`, or `python doc/closed-loop-robot/demo.py FOLDER`. It couldn't be released before for three reasons, and none was waived:

| What the checks said | Why | What was changed |
|---|---|---|
| Both motors get 0 V | The check at rest looked at the moment before the program switches them on | The design says that the check at rest is for the motors on. They get 6.1 V |
| Both wheels are held across a 1 mm gap | The motor's shaft wasn't in the model | It has one, 5.4 mm thick, and the wheels have a bore for it |
| It tips over, 83 mm outside its base | The rule counted only parts fixed to the floor, not wheels | The rule counts wheels as well, and still finds a cart that does tip |

| | Drove | Left to the wall | Goals met | |
|---|---|---|---|---|
| The program that reacts too late | 1068 mm | 52 mm | 7 of 8 | refused |
| The corrected one | 849 mm | 271 mm | 8 of 8 | released, 13 checks, none accepted by hand |

The shaft's size and three other things are assumed; `doc/closed-loop-robot/rover.py` names them. **No real rover has driven yet**, and the release says so.
