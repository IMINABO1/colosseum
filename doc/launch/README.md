# Giving Colosseum to others

State of 1 January 2027. The source is on [GitHub](https://github.com/IMINABO1/colosseum). No app has been given out yet.

## Were there secrets in the code or its history?

The first 79 commits on top of Blender were searched, on every branch: 1,238 different files and versions of files, and the messages. In the ones since then, the lines that were added.

- **No** passwords, private keys, access tokens or addresses with a password in them, and no folders or files of a person. What looks like one is a made-up example (`you@example.com`, `pi@raspberrypi.local`).
- **Every commit has its author's name and e-mail address**, which everybody can read once it is on GitHub. That address may be public, and no commit names a co-author.
- **A .zip built on a person's computer** has the name of their Windows account in `blender.exe`, as part of the folder it was compiled in. The packer says so. One built by GitHub doesn't.
- Not searched: the inside of KiCad's two libraries, and Blender's own history, which is public already.

## The source on GitHub

A repository of its own, not a fork. Its first commit is Blender 5.2.6 with a message that says who wrote it, and Colosseum's commits follow with their dates and messages. Blender's older history stays with Blender.

```
python build_files/utils/make_public_copy.py ..\colosseum-public.git
```

It was tried here: 158 MB to upload, no file above 30 MB, and no Git LFS. GitHub refuses a push above 2 GB and a file above 100 MB.

**Why not Blender's whole history?** The code alone would just fit: GitHub says its own copy of Blender has 1.5 GB. But since May 2025 it points to large files in Git LFS, and [GitHub blocks a push](https://docs.github.com/en/repositories/working-with-files/managing-large-files/resolving-git-large-file-storage-upload-failures) that points to such files without having them. Every old version of them would have to be uploaded as well. The newest alone are 877 MB, and each full download by anybody counts against the owner's [10 GB a month](https://docs.github.com/en/billing/concepts/product-billing/git-lfs): about a dozen people.

**What this costs:** the commits in the copy have other numbers than the ones here, so an app that is given out has to be built from the copy. The copy leaves out `tests/files`, which only Blender's own tests need. A new version of Blender arrives in it as one commit.

1. Create an empty repository and push `main` of the copy to it, never to `origin`, which is Blender's own server.
2. In the settings: turn on Actions and private reports of security problems, and make the check *Rover and short tests* a condition for pull requests.
3. To bring it up to date later, make a new copy and push it. The same commits always get the same numbers, so it goes on top of the old ones.

The workflow *Tests* passes there. *App* hasn't been tried yet.

## The app as a .zip

`.github/workflows/app.yml` builds it on GitHub when somebody starts it by hand, packs it, unpacks it elsewhere, sets it up and starts it. On your own computer, after `build_atlas.bat`:

```
build\bin\5.2\python\bin\python.exe build_files\utils\make_colosseum_zip.py --source https://github.com/IMINABO1/colosseum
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

These are the numbers of the app on one computer. With the packages that `quickstart.bat` gets, the same computer leaves 57 and 273 mm, and one of GitHub's left 55 and 285 mm. Run again, this computer gave the same numbers, and the verdicts were always the same. The likely reason is rounding in the packages for arithmetic, which moves the moment when the program sees the wall; that hasn't been proven.

The shaft's size and three other things are assumed; `doc/closed-loop-robot/rover.py` names them. **No real rover has driven yet**, and the release says so.
