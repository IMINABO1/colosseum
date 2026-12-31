"""Trains LeRobot's ACT on the rover's drives with LeRobot's own lerobot-train, and lets it drive the held-out ones in MuJoCo.

    python lerobot_act.py WORLD DATASET FOLDER [--sees pictures|wheels] [--steps 6000] [--device cuda]

numbers: how far and how fast the wheels turn, and where the rover is. pictures: the wheels and the camera on its front, and not where it is. wheels: only the wheels, which shows what the camera adds.
Needs lerobot[dataset], accelerate and mujoco. Nothing goes to the Hugging Face Hub or comes from there, so the network that looks at the pictures starts from nothing too.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("world", type=Path)
p.add_argument("dataset", type=Path)
p.add_argument("folder", type=Path)
p.add_argument("--sees", choices=("numbers", "pictures", "wheels"), default="numbers")
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--device", default="cpu")
p.add_argument("--seed", type=int, default=1000)
a = p.parse_args()
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TQDM_DISABLE="1")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(a.world / "train")]

import torch  # noqa: E402
from lerobot.policies.act.configuration_act import ACTConfig  # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from task import left, worked  # noqa: E402
from tryout import compare  # noqa: E402
from world import World  # noqa: E402

SEES = {"numbers": ("observation.state", "observation.environment_state"), "pictures": ("observation.state", "observation.images.front"), "wheels": ("observation.state",)}[a.sees]
# When it's done, lerobot-train links "last" to its last checkpoint, which Windows only lets administrators and developers do. Nothing here needs that link.
TRAIN = "import lerobot.scripts.lerobot_train as t; t.update_last_checkpoint = lambda folder: None; "
if a.sees == "wheels":      # ACT asks for a picture or an environment, but its network does without
    ACTConfig.validate_features = lambda self: None
    TRAIN += "from lerobot.policies.act.configuration_act import ACTConfig; ACTConfig.validate_features = lambda self: None; "
TRAIN += "t.main()"
KIND = {"observation.state": "STATE", "observation.environment_state": "ENV", "observation.images.front": "VISUAL"}


def train() -> Path:
    info, about = (json.loads((a.dataset / "meta" / f"{k}.json").read_text(encoding="utf-8")) for k in ("info", "atlas"))
    shape = lambda k: info["features"][k]["shape"] if KIND[k] != "VISUAL" else [info["features"][k]["shape"][i] for i in (2, 0, 1)]
    good = [n for n, e in enumerate(about["episodes"]) if e.get("works", True)]
    subprocess.run([sys.executable, "-c", TRAIN, "--dataset.repo_id=colosseum/rover", f"--dataset.root={a.dataset}", f"--dataset.episodes={good}", "--dataset.use_imagenet_stats=false",
                    "--policy.type=act", f"--policy.device={a.device}", "--policy.push_to_hub=false", "--policy.pretrained_backbone_weights=null", f"--policy.input_features={json.dumps({k: {'type': KIND[k], 'shape': shape(k)} for k in SEES})}",
                    "--policy.chunk_size=20", "--policy.n_action_steps=1", "--policy.dim_model=128", "--policy.dim_feedforward=512", "--policy.optimizer_lr=1e-4", "--policy.optimizer_lr_backbone=1e-4",
                    "--batch_size=64", f"--steps={a.steps}", f"--seed={a.seed}", "--save_freq=0", "--trackio.enable=false", "--log_freq=500", "--num_workers=2", f"--output_dir={a.folder}"], check=True)
    return next((a.folder / "checkpoints").glob("[0-9]*")) / "pretrained_model"


class Act:
    def __init__(self, saved: Path):
        self.net = ACTPolicy.from_pretrained(saved).to(a.device).eval()
        self.before, self.after = make_pre_post_processors(self.net.config, pretrained_path=str(saved), preprocessor_overrides={"device_processor": {"device": a.device}})

    def reset(self):
        self.net.reset()

    def act(self, seen):
        x = {k: torch.from_numpy(seen[k].copy()) for k in SEES}
        if a.sees == "wheels":      # the network only counts how many of these there are
            x["observation.environment_state"] = torch.zeros(len(seen["observation.environment_state"]))
        x = {k: v.permute(2, 0, 1).float() / 255 if KIND[k] == "VISUAL" else v for k, v in x.items()}
        with torch.inference_mode():
            return self.after(self.net.select_action(self.before(x))).cpu().numpy().ravel()


if __name__ == "__main__":
    began = time.time()
    saved = train()
    trained, ends = time.time() - began, {}
    got = compare(Act(saved), a.dataset, worked, world=World(pictures=a.sees == "pictures"), name="act", keep=lambda who, case, rows, ok: ends.setdefault(who, []).append(round(left(rows[-1]))))
    (a.folder / "result.json").write_text(json.dumps({"sees": a.sees, "steps": a.steps, "seed": a.seed, "device": a.device, "trained_s": round(trained), **got, "left_to_the_wall_mm": ends}, indent=1), encoding="utf-8")
    for who, x in got["drove"].items():
        print(f"{who.replace('_', ' ')}: {x['worked']} of {x['of']} held-out drives stop where they should in MuJoCo, {min(ends[who])} to {max(ends[who])} mm before the wall")
    print(f"Trained in {trained:.0f} s")
