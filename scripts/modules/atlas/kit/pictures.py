"""What the cameras saw in a movement that Colosseum simulated, drawn by MuJoCo with every part where Colosseum had it. `python pictures.py job.npz out.npz`. Written by Colosseum. Needs mujoco and numpy."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from replay import load
from world import plainly

HERE = Path(__file__).resolve().parent


def drawn(cameras: dict, scene: str, bodies: list[str], poses: np.ndarray) -> dict[str, np.ndarray]:
    """poses: for each frame and body, x y z in m and its matrix, in the axes of the MuJoCo file."""
    m, _ = load({"scene": scene, "commands": {}}, HERE, cameras=cameras)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
    hangs = [(np.flatnonzero(getattr(m, f"{k}_bodyid") == b), k, n) for n, b in enumerate(ids) for k in ("geom", "cam")]
    local = {k: np.array([_matrix(q) for q in getattr(m, f"{k}_quat")]).reshape(-1, 3, 3) for k in ("geom", "cam")}
    out = {k: np.zeros((len(poses), c["size"][1], c["size"][0], 3), np.uint8) for k, c in cameras.items()}
    painters, view = {tuple(c["size"]): None for c in cameras.values()}, plainly()
    for size in painters:
        painters[size] = mujoco.Renderer(m, size[1], size[0])
    for i, frame in enumerate(poses):
        for these, k, n in hangs:
            p, R = frame[n, :3], frame[n, 3:].reshape(3, 3)
            getattr(d, f"{k}_xpos")[these] = p + getattr(m, f"{k}_pos")[these] @ R.T
            getattr(d, f"{k}_xmat")[these] = (R @ local[k][these]).reshape(-1, 9)
        for k, c in cameras.items():
            r = painters[tuple(c["size"])]
            r.update_scene(d, f"camera_{k}", scene_option=view)
            out[k][i] = r.render()
    for r in painters.values():
        r.close()
    return out


def _matrix(q):
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, q)
    return out


if __name__ == "__main__":
    job = np.load(sys.argv[1])
    about = json.loads(str(job["about"]))
    np.savez(sys.argv[2], **drawn(about["cameras"], about["scene"], about["bodies"], job["poses"]))
