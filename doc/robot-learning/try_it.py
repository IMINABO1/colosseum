"""Teaches the small policy and lets it drive in MuJoCo. python try_it.py WORLD DATASET result.json"""
import json
import sys
from pathlib import Path

WORLD, DATASET, OUT = map(Path, sys.argv[1:4])
sys.path[:0] = [str(Path(__file__).resolve().parent), str(WORLD / "train")]

import numpy as np  # noqa: E402
from learn import errors, learn, read  # noqa: E402
from task import left, worked  # noqa: E402
from tryout import compare  # noqa: E402

train, held = read(DATASET), read(DATASET.with_name(DATASET.name + "_held_out"), failed=True)
policy, usual = learn(train), np.concatenate([e["action"] for e in train]).mean(0)
np.savez(OUT.with_name("policy.npz"), **policy.p)
off = {"learned_from": errors(policy, train, usual), "held_out": errors(policy, held, usual)}
print(f"3. A small network learned from {len(train)} episodes. In the {len(held)} held-out ones it is {off['held_out']['policy']:.2f} V off, and always telling the usual volts {off['held_out']['always_the_usual']:.2f} V")
ends = {}
got = compare(policy, DATASET, worked, keep=lambda who, case, rows, ok: ends.setdefault(who, []).append(round(left(rows[-1]))))
OUT.write_text(json.dumps({"off_by_volts": off, **got, "left_to_the_wall_mm": ends}, indent=1), encoding="utf-8")
for who, x in got["drove"].items():
    print(f"4. {who.replace('_', ' ')}: {x['worked']} of {x['of']} held-out drives stop where they should in MuJoCo, {min(ends[who])} to {max(ends[who])} mm before the wall")
best = got["drove"].pop("policy")["worked"]
sys.exit(0 if best > max(x["worked"] for x in got["drove"].values()) else 1)
