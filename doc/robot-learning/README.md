# From a simulated robot to a policy that is tried where it never learned

`demo.py` goes the whole way with the rover of `doc/closed-loop-robot`, whose Arduino stops it before a wall by its sonar:

1. Colosseum simulates its circuit, its program and its movement, each time from another place and with other values for what nobody knows exactly.
2. The drives become a LeRobot dataset (v3.0) at 20 frames a second: how far and how fast the wheels turn, where the rover is, the volts at each motor until the next frame, and a picture from a camera on its front with its calibration. The last drives go into a dataset of their own, which nothing learns from.
3. A small network learns the volts from the rest (`train/learn.py`, behaviour cloning in NumPy). It uses the numbers, not the pictures.
4. That network drives the rover in MuJoCo, from the starts and with the values of the held-out drives (`train/tryout.py`). Next to it go the volts of one drive by heart, and none at all.

```
python demo.py FOLDER --episodes 48 --held-out 12
```

It needs a Python with `mujoco`, `numpy` and `pyarrow`; name it with `--python` if Colosseum doesn't find it. It ends with 0 only if the network does better than both others.

A drive is good if the rover comes to rest 200 to 400 mm before the wall and was never closer (`task.py`). The same test says which drives the network learns from.

## What came out

48 drives, 12 held out. The rover's own program stopped as it should in 43 of them; the network learned from the 33 good ones among the first 36.

| At the wheel in MuJoCo | Held-out drives that stop where they should | Left to the wall |
|---|---|---|
| The network | 12 of 12 | 242 to 339 mm |
| The volts of one drive by heart | 5 of 12 | 9 to 342 mm |
| No volts | 0 of 12 | 942 to 1294 mm |

- Twelve drives are few: 12 of 12 means that at least about 3 in 4 would go well (95 % sure). Learned again from four other random starts, the network got 11 or 12 of 12.
- In the held-out drives its volts are 0.30 V off, and always telling the usual volts 1.97 V.
- It needs that many drives. From 11 good ones, with 4 held out, it got 1 of 4, no better than by heart. How much noise it learns with was then chosen on the first 16 drives, none of which are among these 12.
- The drives were simulated in two goes and saved afterwards, about half an hour in all on a laptop with 16 threads.

## LeRobot trains its own policy on it

`lerobot_act.py` gives the same good drives to LeRobot's `lerobot-train`, which trains its ACT policy from nothing, and then puts that policy at the wheel in the same 12 held-out drives.

```
python lerobot_act.py WORLD DATASET FOLDER --sees pictures --device cuda
```

| What ACT sees | Held-out drives that stop where they should | Left to the wall | Training |
|---|---|---|---|
| The wheels and where the rover is | 11 of 12 | 287 to 373 mm | 318 s |
| The wheels and the camera, not where it is | 12 of 12 | 274 to 352 mm | 444 s |
| Only the wheels | 4 of 12 | 9 to 553 mm | about 350 s |

So it is the camera that tells the second one where to stop: without it, the same policy does no better than the volts of one drive by heart.

LeRobot 0.7.1, PyTorch 2.11 with CUDA 13.0, 6000 steps of 64 frames, on a laptop's RTX 5070. LeRobot's loader opened both datasets, and every 97th frame was compared with the files: no difference. The settings were chosen before any of these drives were tried, and each policy was trained once, so 11 and 12 are the same as far as anyone can tell.

## The rover in Isaac Lab

`isaac_lab.py` runs the exported rover in Isaac Lab on Newton, without a window and without Isaac Sim, and compares it with the same rover in MuJoCo: the 12 held-out drives' volts, and four that spin it, bend its way, drive it back and turn one wheel. It ends with 0 only if everything is within its limits.

```
python isaac_lab.py WORLD DATASET FOLDER [--room]
```

On the floor, the farthest off in eight runs and in one with every case eight times over:

| | Farthest off | Limit |
|---|---|---|
| Mass, inertia | 0.000004 % | 0.01 %, 0.1 % |
| Axes, where they are | 0°, 0.0000004 mm | 0.01°, 0.001 mm |
| Grip of each wheel and the skid | 0.000003 % | 0.1 % |
| What each carries, of the whole weight | 0.0001 % | 1 % |
| Place in the rover's drives (0.6 to 1.1 m) | 1.9 mm | 3 mm |
| Place in all | 7 mm | 15 mm |
| Direction in all (turns of up to 620°) | 5.3° | 10° |
| Speed of the wheels | 2.4 % | 4 % |

- **What that is worth:** MuJoCo with half the time step is up to 1.7 mm from itself in the drives, and 10 mm and 5° in the others. Isaac Lab is about as close to MuJoCo as that.
- **The limits came after the first runs**, above the worst of them. They show when something changes, not what is good enough for a robot.
- **With the room's wall there (`--room`) it is not that steady.** Newton then finds the contacts itself, because MuJoCo's way there refuses a wall without thickness, and the same volts end elsewhere each time. Half of the drives, none of which touches the wall, stay within 6 mm and the worst was 39 mm off. Driven into the wall at 6 V, half stay within 11 mm, but one of 16 ended 108 mm and 40° off. So the movement has no limit there; only what the robot is made of, its grip and its loads (0.6 % off) have one. Don't take a single run near a wall for the truth.
- **Time:** 17 rovers at once for 2.6 s each take 2 to 3 s, after 12 to 17 s to get ready. The first time, compiling for the graphics card takes minutes. MuJoCo takes about 4 s for all, one after another.
- **A fault it found:** Newton leaves a collision shape 64 corners unless it is told more. The round skid lost some on one side, and the rover went up to 62 mm astray. Colosseum's MJCF now says how many corners a shape has.
- Isaac Lab 3.1.0, Newton 1.9.0, MuJoCo Warp 4.1.0 and MuJoCo 4.1.0, on the same laptop.

## What this doesn't show

- **No real robot is in it.** Everything is simulated, by two simulators that take weights, grip and motors from the same design. Both can be wrong in the same way.
- **The two simulators don't agree fully on the rover.** Given the very same volts, it comes to rest 20 to 98 mm further on in MuJoCo, after about a metre. In the drive that was looked at closely, its wheels turn about 3 % faster there and slip about 2 % less. That gap is part of the test in step 4. Why it is there isn't known.
- **The pictures are easy.** They were checked: things are where the calibration says, to 1.5 pixels, and a frame in the dataset is the picture that the world in MuJoCo gives, but for some pixels on edges. But they are plain and evenly lit, without the noise, blur or lens errors of a real camera, and the only thing in them is one wall.
- **A coasting motor's volts are its own.** While the program has a motor off, the dataset has the volts that the turning motor makes itself. A driver on the real rover would have to be told *off* there.
- **Some values don't vary in MuJoCo:** the battery's charge and the resistors, which act there only through the volts.
- **No policy was trained or driven in Isaac Lab.** It ran the rover with volts that were known beforehand. Newton's solver there is MuJoCo's own, written again for graphics cards, so that the two agree says that the files arrive whole, not that either is right about a real rover.
- **Not run:** Isaac Sim, PhysX, and the robot from its URDF with the grips of `isaac/room.usda`, which Newton does not multiply. Nor the ranges for Isaac Lab in `train/ranges.json`.
