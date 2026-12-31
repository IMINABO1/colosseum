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

A drive is good if the rover comes to rest 200 to 400 mm before the wall and was never closer (`task.py`).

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

## What this doesn't show

- **No real robot is in it.** Everything is simulated, by two simulators that take weights, grip and motors from the same design. Both can be wrong in the same way.
- **The two simulators don't agree fully on the rover.** Given the very same volts, it comes to rest 20 to 98 mm further on in MuJoCo, after about a metre. In the drive that was looked at closely, its wheels turn about 3 % faster there and slip about 2 % less. That gap is part of the test in step 4. Why it is there isn't known.
- **Nothing learned from the pictures.** They were checked: things are where the calibration says, to 1.5 pixels, and a frame in the dataset is the picture that the world in MuJoCo gives, but for some pixels on edges. They are plain and evenly lit, without the noise, blur or lens errors of a real camera.
- **A coasting motor's volts are its own.** While the program has a motor off, the dataset has the volts that the turning motor makes itself. A driver on the real rover would have to be told *off* there.
- **Some values don't vary in MuJoCo:** the battery's charge and the resistors, which act there only through the volts.
- **LeRobot hasn't trained on it, and Isaac Lab hasn't run it.** LeRobot 0.7.1 opened an earlier dataset without pictures or held-out drives; this one keeps to the same format but wasn't opened there. Colosseum writes files for Isaac, which nobody has run.
