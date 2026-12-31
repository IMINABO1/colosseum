"""Runs the exported rover in Isaac Lab on Newton, without a window and without Isaac Sim, and says how far it is from the same rover in MuJoCo.

    python isaac_lab.py WORLD DATASET FOLDER [--room]

The robot comes from mjcf/, which has its grip and its motors' friction and rotors. With --room the wall of isaac/room.usda stands there too, and it also drives into it. Newton then finds the contacts itself, because MuJoCo's way there takes no thin walls.
Every held-out drive's volts go to both, from where that drive began and otherwise with the usual values, next to some that spin and turn the rover. All of them run at once in Isaac Lab, each in a world of its own.
Next to it goes how far MuJoCo is from itself with half the time step. Needs isaaclab[importers] 3.1 and pyarrow. Ends with 0 only if everything is within LIMITS, which were set after the first runs, above the worst of them: they show when something changes, not what is good enough.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("world", type=Path)
p.add_argument("dataset", type=Path)
p.add_argument("folder", type=Path)
p.add_argument("--room", action="store_true")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()
sys.path[:0] = [str(Path(__file__).resolve().parent), str(a.world.resolve() / "train")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from learn import read  # noqa: E402
from world import World  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg  # noqa: E402
from isaaclab.utils import instantiate  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

LIMITS = {"mass_%": .01, "centre_mm": .001, "inertia_%": .1, "axis_deg": .01, "anchor_mm": .001, "grip_%": .1, "load_%": 1, "drive_mm": 3, "place_mm": 15, "turn_deg": 10, "wheel_speed_%": 4}      # drive_mm: in the rover's own drives, place_mm: in all
if a.room:      # there it is 6 to 108 mm off from one crash to the next, so the movement is told but not judged
    LIMITS = {k: v for k, v in LIMITS.items() if k not in ("drive_mm", "place_mm", "turn_deg", "wheel_speed_%")}
START = ("start(x)", "start(y)", "start(turn)")
CRASH = {"into_the_wall": (6, 6)}
TURNS = {"spin": (4, -4), "bend": (6, 3), "back": (-5, -5), "one_wheel": (6, 0)}      # volts at l and r


def drives(fps: int, seconds: float) -> list[dict]:
    held = read(a.dataset.with_name(a.dataset.name + "_held_out"), failed=True)
    out = [{"name": f"drive {e['run']}", "values": {k: e["values"][k] for k in START if k in e["values"]}, "volts": e["action"]} for e in held]
    n = round(seconds * fps)
    ramp = np.minimum(np.arange(n + 1) / 5, 1)[:, None]
    return out + [{"name": k, "values": {}, "volts": np.array(v, np.float32) * ramp} for k, v in {**TURNS, **(CRASH if a.room else {})}.items()] + [{"name": "rest", "values": {}, "volts": np.zeros((n + 1, 2), np.float32)}]


PARTS = "wheel_l", "wheel_r", "cells"


def part(name: str) -> str:
    """The body's own name, whichever way a simulator writes where it is."""
    return next((k for k in PARTS if name.endswith(k)), "cells" if name.endswith("base_link") else name)


def turned(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def made(m) -> dict:
    """What a compiled model is made of, in the robot's own axes."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    bodies, out = {part(m.body(i).name): i for i in range(1, m.nbody)}, {"bodies": {}, "joints": {}}
    base = bodies["cells"]
    R, at = d.xmat[base].reshape(3, 3), d.xpos[base]
    for k in PARTS:
        b = bodies[k]
        turn = R.T @ d.xmat[b].reshape(3, 3) @ turned(m.body_iquat[b])
        out["bodies"][k] = {"kg": float(m.body_mass[b]), "centre": R.T @ (d.xpos[b] + d.xmat[b].reshape(3, 3) @ m.body_ipos[b] - at), "inertia": turn @ np.diag(m.body_inertia[b]) @ turn.T}
    for k in "lr":
        b = bodies[f"wheel_{k}"]
        j = m.body_jntadr[b]
        v = m.jnt_dofadr[j]
        out["joints"][k] = {"axis": R.T @ d.xmat[b].reshape(3, 3) @ m.jnt_axis[j], "anchor": R.T @ (d.xpos[b] + d.xmat[b].reshape(3, 3) @ m.jnt_pos[j] - at), "rotor": float(m.dof_armature[v]), "rubs": float(m.dof_frictionloss[v])}
    return out


def in_mujoco(world, cases) -> tuple[list, dict]:
    """The rows of every case, the begin of each, and what the floor carries at rest."""
    out, begins, stands = [], [], {}
    for c in cases:
        world.reset(values=c["values"])
        begins.append(world.data.qpos.copy())
        over = False
        while not over:
            _, _, _, over, _ = world.step(c["volts"][world.k])
        out.append(world.rows)
    m, d, f = world.model, world.data, np.zeros(6)
    for i in range(d.ncon):
        mujoco.mj_contactForce(m, d, i, f)
        b = part(m.body(max(m.geom_bodyid[g] for g in d.contact[i].geom if g >= 0)).name)
        x = stands.setdefault(b, {"load": 0.0, "grip": float(d.contact[i].friction[0]), "points": 0})
        x["load"], x["points"] = x["load"] + float(f[0]), x["points"] + 1
    return out, np.array(begins), stands


def seen_in(world, rows) -> list[tuple]:
    """Where it is, which way it faces and how fast its wheels turn in each frame, as in_isaac has them."""
    of = lambda *names: np.array([[[x[k] for k in names] for x in r] for r in rows]).swapaxes(0, 1)
    return list(zip(of("cells.x", "cells.y", "cells.z") - world.frame[:3, 3], of("cells.qw", "cells.qx", "cells.qy", "cells.qz"), of("l.vel", "r.vel")))


def apart(cases, ours, theirs) -> dict:
    face = lambda q: np.unwrap(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
    out = {}
    for n, c in enumerate(cases):
        (at, turn, speed), (at2, turn2, speed2) = ([np.array([x[i][n] for x in s]) for i in range(3)] for s in (ours, theirs))
        out[c["name"]] = {"went_mm": round(1000 * float(np.linalg.norm(np.diff(at, axis=0), axis=1).sum())), "turned_deg": round(float(np.degrees(face(turn)[-1] - face(turn)[0])), 1), "place_mm": round(1000 * float(np.linalg.norm(at2 - at, axis=1).max()), 2),
                          "turn_deg": round(float(np.degrees(np.abs(face(turn2) - face(turn)).max())), 3), "wheel_speed_%": round(100 * float(np.sqrt(((speed2 - speed) ** 2).mean()) / max(np.abs(speed).max(), 1)), 3)}
    return out


def carried(solver, n: int) -> dict:
    """What the floor carries in world n of Isaac Lab."""
    m, d, out = solver.mj_model, solver.mjw_data, {}
    c, force = d.contact, d.efc.force.numpy()[n]
    world, geom, row, grip = c.worldid.numpy(), c.geom.numpy(), c.efc_address.numpy(), c.friction.numpy()
    for i in range(int(d.nacon.numpy()[0])):
        if world[i] == n and row[i, 0] >= 0:
            b = part(m.body(max(m.geom_bodyid[g] for g in geom[i])).name)
            x = out.setdefault(b, {"load": 0.0, "grip": float(grip[i, 0]), "points": 0})
            x["load"], x["points"] = x["load"] + float(force[row[i, 0]]), x["points"] + 1
    return out


def in_isaac(world, cases, begins) -> dict:
    m, motor = world.model, {}
    for x in world.about["actions"]:
        k = m.actuator(x["actuator"]).id
        motor[x["joint"]] = float(m.actuator_gainprm[k, 0]), -float(m.actuator_biasprm[k, 2]), float(m.dof_armature[world.joint[x["joint"]][1]]), float(m.dof_frictionloss[world.joint[x["joint"]][1]])
    name, usd, began = a.world.resolve().name, a.folder.resolve() / "usd", time.time()
    made_of = MjcfConverter(MjcfConverterCfg(asset_path=str(a.world.resolve() / "mjcf" / f"{name}.xml"), usd_dir=str(usd), force_usd_conversion=True)).usd_path
    o = m.opt
    sim_cfg = sim_utils.SimulationCfg(dt=o.timestep, gravity=tuple(o.gravity), device=a.device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(integrator="implicitfast", cone="elliptic", impratio=float(o.impratio), njmax=600, nconmax=400, use_mujoco_contacts=not a.room)))
    scene_cfg = InteractiveSceneCfg(num_envs=len(cases), env_spacing=5.0)
    # The floor is in the robot's file, so the robot comes in at 0 and is put where it starts afterwards. Otherwise the floor would rise with it.
    # Volts less what the turning motor makes itself, times its strength, is the same as damping towards the speed that it has at these volts without a load
    scene_cfg.robot = ArticulationCfg(prim_path="{ENV_REGEX_NS}/Robot", spawn=sim_utils.UsdFileCfg(usd_path=made_of),
                                      actuators={j: ImplicitActuatorCfg(joint_names_expr=[j], stiffness=0.0, damping=slows, armature=rotor, friction=rubs) for j, (_, slows, rotor, rubs) in motor.items()})
    if a.room:
        walls = usd / "walls.usda"      # the floor came with the robot
        walls.write_text(f'''#usda 1.0
(
    defaultPrim = "Room"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Room" (
    prepend references = @{(a.world.resolve() / "isaac" / "room.usda").as_posix()}@
)
{{
    over "floor" (
        active = false
    )
    {{
    }}
}}
''', encoding="utf-8")
        scene_cfg.room = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Room", spawn=sim_utils.UsdFileCfg(usd_path=str(walls)))
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), {"device": a.device}):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg)
        sim.reset()
        robot, solver, on = scene["robot"], sim.backend_manager.backend.solver, dict(device=a.device, dtype=torch.float32)
        ready, order = time.time() - began, [robot.joint_names.index(j) for j in "lr"]
        pose = torch.tensor(np.ascontiguousarray(begins[:, [0, 1, 2, 4, 5, 6, 3]]), **on)
        pose[:, :3] += scene.env_origins
        robot.write_root_link_pose_to_sim_index(root_pose=pose)
        robot.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(len(cases), 6, **on))
        frames, volts, seen = round(world.seconds * world.fps), np.array([c["volts"] for c in cases]), []
        aims = np.zeros_like(volts)
        for n, j in enumerate("lr"):
            aims[:, :, order[n]] = volts[:, :, n] * motor[j][0] / motor[j][1]

        def look():
            d = robot.data
            at = (d.root_link_pos_w.torch - scene.env_origins).cpu().numpy()
            seen.append((at, d.root_link_quat_w.torch.cpu().numpy()[:, [3, 0, 1, 2]], d.joint_vel.torch.cpu().numpy()[:, order]))
        look()
        steps, went = round(1 / world.fps / o.timestep), time.time()
        for k in range(frames):
            robot.actuators.target_command.set_velocity_index(value=torch.tensor(aims[:, k], **on))
            for _ in range(steps):
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(o.timestep)
            look()
            d = solver.mjw_data
            if int(d.nacon.numpy()[0]) >= d.naconmax or int(d.ncollision.numpy()[0]) >= d.naconmax or int(d.nefc.numpy().max()) >= d.njmax:
                raise RuntimeError("Isaac Lab had no room for all contacts and left some out. Raise njmax and nconmax")
        wp.synchronize()
        return {"seen": seen, "made": made(solver.mj_model), "stands": carried(solver, len(cases) - 1), "motors": int(solver.mj_model.nu), "ready_s": ready, "ran_s": time.time() - went}


def main() -> int:
    a.folder.mkdir(parents=True, exist_ok=True)
    world = World(pictures=False)
    cases = drives(world.fps, world.seconds)
    began = time.time()
    rows, begins, stands = in_mujoco(world, cases)
    took, own = time.time() - began, made(world.model)
    got = in_isaac(world, cases, begins)
    off = {}
    most = lambda k, v: off.__setitem__(k, max(off.get(k, 0.0), float(v)))
    for k, x in own["bodies"].items():
        y = got["made"]["bodies"][k]
        most("mass_%", 100 * abs(y["kg"] / x["kg"] - 1))
        most("centre_mm", 1000 * np.abs(y["centre"] - x["centre"]).max())
        most("inertia_%", 100 * np.linalg.norm(y["inertia"] - x["inertia"]) / np.linalg.norm(x["inertia"]))
    for k, x in own["joints"].items():
        y = got["made"]["joints"][k]
        most("axis_deg", np.degrees(np.arctan2(np.linalg.norm(np.cross(x["axis"], y["axis"])), x["axis"] @ y["axis"])))
        most("anchor_mm", 1000 * np.abs(y["anchor"] - x["anchor"]).max())
    weight = sum(x["load"] for x in stands.values())
    for k in {*stands, *got["stands"]}:
        x, y = (s.get(k, {"load": 0.0, "grip": 0.0}) for s in (stands, got["stands"]))
        most("load_%", 100 * abs(y["load"] - x["load"]) / weight)
        most("grip_%", 100 * abs(y["grip"] / x["grip"] - 1) if x["grip"] else 100)
    each = apart(cases, seen_in(world, rows), got["seen"])
    world.model.opt.timestep /= 2
    itself = apart(cases, seen_in(world, rows), seen_in(world, in_mujoco(world, cases)[0]))
    for name, x in each.items():
        for k in ("place_mm", "turn_deg", "wheel_speed_%"):
            most(k, x[k])
        if name.startswith("drive "):
            most("drive_mm", x["place_mm"])
    bad = [k for k in LIMITS if not off[k] <= LIMITS[k]]
    out = {"room": a.room, "farthest_off": {k: float(f"{v:.3g}") for k, v in off.items()}, "limits": LIMITS, "outside": bad, "each": each, "mujoco_from_itself_with_half_the_step": itself, "stands_in_mujoco": stands, "stands_in_isaac_lab": got["stands"],
           "seconds": {"mujoco_all": round(took, 2), "isaac_lab_ready": round(got["ready_s"], 1), "isaac_lab_all": round(got["ran_s"], 2), "simulated_each": world.seconds, "at_once": len(cases)}, "motors_in_isaac_lab_file": got["motors"]}
    (a.folder / ("in_the_room.json" if a.room else "result.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
