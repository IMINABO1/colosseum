"""Teaches a small network to do what the motors were told in a dataset (behaviour cloning), to see whether the dataset can teach anything. It isn't meant to be a good policy: train a real one with LeRobot or your own code.

    python learn.py DATASET policy.npz

Needs numpy and pyarrow. Written by Colosseum.
"""
import json
import sys
from pathlib import Path

import numpy as np

SEEN = ("observation.state", "observation.environment_state")


def read(folder, failed=False) -> list[dict]:
    """The episodes of a dataset: what was seen and told in each frame. failed: also those that didn't do what they should."""
    import pyarrow.parquet as pq
    about = json.loads((Path(folder) / "meta" / "atlas.json").read_text(encoding="utf-8"))["episodes"]
    t = pq.read_table(Path(folder) / "data" / "chunk-000" / "file-000.parquet", columns=[k for k in (*SEEN, "action", "episode_index") if k in json.loads((Path(folder) / "meta" / "info.json").read_text(encoding="utf-8"))["features"]])
    which = np.array(t["episode_index"])
    cols = {k: np.array(t[k].to_pylist(), np.float32) for k in t.column_names if k != "episode_index"}
    return [{**about[n], **{k: v[which == n] for k, v in cols.items()}} for n in range(len(about)) if failed or about[n].get("works", True)]


def held_out(folder) -> list[dict]:
    """The episodes that were held out from this dataset. None if there are none, also if the dataset by their name was never a part of this one."""
    folder = Path(folder).resolve()
    other = folder.with_name(folder.name + "_held_out")
    if not (other / "meta" / "atlas.json").is_file():
        return []
    mine, its = (json.loads((f / "meta" / "atlas.json").read_text(encoding="utf-8")) for f in (folder, other))
    ours = its["saved"] == mine.get("saved") if "held_out_from" in its else f"Held out from {folder.name}," in its["about"]
    return read(other, failed=True) if ours else []


def together(e: dict) -> np.ndarray:
    return np.column_stack([e[k] for k in SEEN if k in e])


class Policy:
    """Two layers of tanh between what is seen now and what the motors are told until the next frame."""

    def __init__(self, parts):
        self.p = {k: np.asarray(v) for k, v in parts.items()}

    @classmethod
    def load(cls, file):
        return cls(dict(np.load(file)))

    def reset(self):
        pass

    def of(self, x):
        p = self.p
        h = (np.atleast_2d(x) - p["x_mean"]) / p["x_std"]
        h = np.tanh(np.tanh(h @ p["w0"] + p["b0"]) @ p["w1"] + p["b1"])
        return (h @ p["w2"] + p["b2"]) * p["y_std"] + p["y_mean"]

    def act(self, seen: dict) -> np.ndarray:
        return self.of(np.concatenate([np.ravel(seen[k]) for k in SEEN if k in seen]))[0]


def learn(episodes: list[dict], steps=6000, wide=64, seed=0, noise=.1) -> Policy:
    """noise: how much of its spread each input is off by at random, so that the policy also knows what to do a little beside the way."""
    rng = np.random.default_rng(seed)
    x, y = np.concatenate([together(e) for e in episodes]).astype(float), np.concatenate([e["action"] for e in episodes]).astype(float)
    spread = lambda v: np.where(v.std(0) > 1e-4 * np.maximum(1, np.abs(v).max(0)), v.std(0), np.inf)      # what never changes says nothing
    p = {"x_mean": x.mean(0), "x_std": spread(x), "y_mean": y.mean(0), "y_std": np.maximum(y.std(0), 1e-9)}
    x, y = (x - p["x_mean"]) / p["x_std"], (y - p["y_mean"]) / p["y_std"]
    sizes = [x.shape[1], wide, wide, y.shape[1]]
    w = [v for a, b in zip(sizes, sizes[1:]) for v in (rng.normal(0, a ** -.5, (a, b)), np.zeros(b))]
    m, s = [np.zeros_like(v) for v in w], [np.zeros_like(v) for v in w]
    for k in range(1, steps + 1):
        i = rng.integers(0, len(x), 256)
        a = x[i] + rng.normal(0, noise, (256, x.shape[1]))
        h1 = np.tanh(a @ w[0] + w[1])
        h2 = np.tanh(h1 @ w[2] + w[3])
        g3 = 2 * (h2 @ w[4] + w[5] - y[i]) / y[i].size
        g2 = (g3 @ w[4].T) * (1 - h2 ** 2)
        g1 = (g2 @ w[2].T) * (1 - h1 ** 2)
        pace = 3e-3 * (1 + np.cos(np.pi * k / steps)) / 2
        for n, g in enumerate((a.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ g3, g3.sum(0))):
            m[n], s[n] = .9 * m[n] + .1 * g, .999 * s[n] + .001 * g * g
            w[n] -= pace * m[n] / (1 - .9 ** k) / (np.sqrt(s[n] / (1 - .999 ** k)) + 1e-8)
    return Policy({**p, **dict(zip(("w0", "b0", "w1", "b1", "w2", "b2"), w))})


def errors(policy, episodes: list[dict], usual: np.ndarray) -> dict:
    """How far it is from what the motors were told, against always telling them the usual."""
    x, y = np.concatenate([together(e) for e in episodes]), np.concatenate([e["action"] for e in episodes])
    return {"policy": float(np.sqrt(((policy.of(x) - y) ** 2).mean())), "always_the_usual": float(np.sqrt(((usual - y) ** 2).mean()))}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    data = read(folder)
    policy, usual = learn(data), np.concatenate([e["action"] for e in data]).mean(0)
    np.savez(sys.argv[2], **policy.p)
    out = {"episodes": len(data), "learned_from": errors(policy, data, usual)}
    if held := held_out(folder):
        out["held_out"] = errors(policy, held, usual)
    print(json.dumps(out, indent=1))
