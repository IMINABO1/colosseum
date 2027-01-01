"""Lets a policy drive the robot in MuJoCo, from what it sees to what it does and round again, in cases that it never learned from, next to simpler things that should do worse.

    from tryout import compare
    result = compare(policy, DATASET, worked)

policy: anything with reset() and act(seen), which gives the action for the next frame. worked(rows) says whether a run went well: rows is a dictionary for each frame, with t, everything that was seen by its name in the dataset, and the action.
The cases are those of DATASET_held_out. Needs mujoco, numpy and pyarrow. Written by Colosseum.
"""
import math
from pathlib import Path

import numpy as np
from learn import held_out, read
from world import World


class ByHeart:
    """Tells the motors what they were told in one episode, whatever happens."""

    def __init__(self, episode):
        self.told, self.k = episode["action"], 0

    def reset(self):
        self.k = 0

    def act(self, seen):
        self.k += 1
        return self.told[min(self.k, len(self.told)) - 1]


class Copies:
    """Tells each joint to be where it is, or its motor nothing."""

    def __init__(self, world):
        self.where = [(world.names["observation.state"].index(f"{x['joint']}.pos") if x["way"] == "target" else None) for x in world.about["actions"]]

    def reset(self):
        pass

    def act(self, seen):
        return np.array([0.0 if i is None else seen["observation.state"][i] for i in self.where])


def run(world, policy, values: dict) -> tuple[list[dict], dict]:
    """One run to its end. Returns its rows, and what to know about it."""
    seen, about = world.reset(values=values)
    policy.reset()
    over = False
    while not over:
        seen, _, _, over, more = world.step(policy.act(seen))
    return world.rows, {**about, **more}


def likely(good: int, of: int) -> list[float]:
    """Between what the true share lies, 19 times out of 20 (Wilson)."""
    z, p = 1.96, good / of
    mid, half = p + z * z / (2 * of), z * math.sqrt(p * (1 - p) / of + z * z / (4 * of * of))
    return [round(max((mid - half) / (1 + z * z / of), 0), 3), round(min((mid + half) / (1 + z * z / of), 1), 3)]


def compare(policy, dataset, worked, world=None, name="policy", keep=None) -> dict:
    """How many held-out cases each one gets right. keep: called with who drove, the case, its rows and whether it worked."""
    dataset = Path(dataset)
    cases, learned = held_out(dataset), read(dataset)
    if not cases:
        raise SystemExit(f"nothing was held out from {dataset.name}, so there is nothing to try a policy on that it hasn't learned from")
    world = world or World(pictures=False)
    out, left = {}, set()
    for who, one in {name: policy, "by_heart": ByHeart(learned[0]), "copies": Copies(world)}.items():
        good = []
        for case in cases:
            rows, about = run(world, one, case.get("values") or {})
            ok = bool(worked(rows)) and not about["warnings"] and not about["blocked"]
            good.append(ok)
            left |= set(about["left_out"])
            if keep:
                keep(who, case, rows, ok)
        out[who] = {"worked": sum(good), "of": len(good), "likely_between": likely(sum(good), len(good)), "failed_in": [c["run"] for c, ok in zip(cases, good) if not ok]}
    return {"cases": len(cases), "episodes_learned_from": len(learned), "drove": out, "not_varied_in_mujoco": sorted(left), "seconds": world.seconds, "fps": world.fps}
