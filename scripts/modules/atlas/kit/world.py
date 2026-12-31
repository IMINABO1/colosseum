"""The robot in MuJoCo with the same observations and actions as in the dataset it came with, so that a policy that learned from one can be tried in the other.

    from world import World
    world = World()                         # World(pictures=False) leaves the cameras out, which is faster
    seen, about = world.reset(seed=3)       # other values for what nobody knows exactly; values={...} for given ones, neither for the usual ones
    seen, reward, ended, over, about = world.step(action)       # the action for one frame, as in the dataset

It has reset and step as Gymnasium has them, and needs only mujoco and numpy. There is no reward: whether a run went well is for you to say, from world.rows. world.json next to this file says what each number is. Written by Colosseum.
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from replay import CATCHES_UP, FIRM, load
from vary import Vary

HERE = Path(__file__).resolve().parent
AGAIN = 50      # places to try when the robot would start inside something


class World:
    def __init__(self, pictures=True, seconds=None):
        self.about = a = json.loads((HERE / "world.json").read_text(encoding="utf-8"))
        self.fps, self.seconds, self.names = a["fps"], seconds or a["seconds"], a["features"]
        self.cameras = a["cameras"] if pictures else {}
        rest = {k: c if c == "off" else {**c, "t": [0.0]} for k, c in a["still"].items()}
        self.model, soft = load({"scene": a["scene"], "commands": {**rest, **{x["name"]: {"hold": True} if x["hold"] else {"most": x["most"]} for x in a["actions"] if x["way"] in ("target", "speed") and not x["actuator"]}}}, HERE, cameras=self.cameras)
        self.ahead = 2 * FIRM[1] * soft
        self.vary = Vary(file=Path(a["scene"]).name, model=self.model)
        m = self.model
        self.off = [self._id("ACTUATOR", k) for k in a["off"]]
        self.joint = {k: (m.jnt_qposadr[i], m.jnt_dofadr[i], i) for k, x in a["joints"].items() for i in [self._id("JOINT", x)]}
        self.place = {k: (self._id("BODY", x["body"]), np.array(x["at"]), np.array(x["turn"]).reshape(3, 3)) for k, x in a["places"].items()}
        self.frame = np.array(a["frame"])
        self.data, self.rows, self.painter = None, [], None

    def _id(self, kind, name):
        i = mujoco.mj_name2id(self.model, getattr(mujoco.mjtObj, f"mjOBJ_{kind}"), name)
        if i < 0:
            raise KeyError(name)
        return i

    def reset(self, *, seed=None, options=None, values=None):
        """values: such as {"start(x)": 12.0}. Those that MuJoCo can't take are named in the answer, and left as they usually are."""
        values = (options or {}).get("values") if values is None else values
        rng, left = np.random.default_rng(seed), []
        for again in range(AGAIN):
            these = self.vary.draw(rng) if seed is not None and values is None else dict(values or {})
            left = sorted(k for k in these if k not in self.vary.ranges)
            self.vary.set({k: v for k, v in these.items() if k not in left})
            for a in self.off:
                self.model.actuator_gainprm[a] = self.model.actuator_biasprm[a] = 0
            self.data = d = self.vary.start()
            if lift := self.about["lift"]:
                for name in self.about["loose"]:
                    d.qpos[self.model.jnt_qposadr[self.model.body_jntadr[self._id("BODY", name)]] + 2] += lift
                mujoco.mj_forward(self.model, d)
            blocked = self.vary.blocked(d)
            if not blocked or seed is None or values is not None:
                break
        self.goal = {k: float(d.qpos[self.joint[k][0]]) for k in self.joint}
        self.held = [(c["joint"], c["to"][0], c["most"]) for c in self.about["still"].values() if c != "off"]
        self.turn, self.k, self.rows = {}, 0, []
        seen = self.observe()
        self._note(seen, None)
        return seen, {"values": these, "left_out": left, "blocked": blocked}

    def observe(self) -> dict:
        d, got = self.data, {}
        for k, (q, v, _) in self.joint.items():
            got[f"{k}.pos"], got[f"{k}.vel"] = d.qpos[q], d.qvel[v]
        F = self.frame
        for k, (b, at, turn) in self.place.items():
            R = d.xmat[b].reshape(3, 3)
            p, q = F[:3, :3] @ (d.xpos[b] + R @ at) + F[:3, 3], np.zeros(4)
            mujoco.mju_mat2Quat(q, (F[:3, :3] @ R @ turn).ravel())
            q *= -1 if (q @ self.turn[k] if k in self.turn else q[0]) < 0 else 1
            self.turn[k] = q
            got.update(zip([f"{k}.{x}" for x in ("x", "y", "z", "qw", "qx", "qy", "qz")], [*p, *q]))
        out = {k: np.array([got[n] for n in names], np.float32) for k, names in self.names.items() if k != "action"}
        for k, c in self.cameras.items():
            if self.painter is None:
                self.painter = {}
            wide, high = c["size"]
            r = self.painter.setdefault((wide, high), None) or mujoco.Renderer(self.model, high, wide)
            self.painter[wide, high] = r
            r.update_scene(d, f"camera_{k}", scene_option=plainly())
            out[f"observation.images.{k}"] = r.render()
        return out

    def step(self, action):
        action, m, d = np.asarray(action, float).ravel(), self.model, self.data
        if len(action) != len(self.about["actions"]) or not np.isfinite(action).all():
            raise ValueError(f"an action is {len(self.about['actions'])} finite numbers: {', '.join(self.names['action'])}")
        self.k += 1
        begins, ends, dt = d.time, self.k / self.fps, m.opt.timestep
        long = max(ends - begins, dt)
        was, drives, held, pushes = dict(self.goal), {}, [], []
        for x, y in zip(self.about["actions"], action):
            j, way = x["joint"], x["way"]
            q, v, _ = self.joint[j]
            if x["actuator"]:
                d.ctrl[self._id("ACTUATOR", x["actuator"])] = y
            elif way in ("torque", "force"):
                pushes.append((v, y if x["most"] is None else min(max(y, -x["most"]), x["most"])))
            else:
                pace = y if way == "speed" else (y - was[j]) / long
                start = d.qpos[q] if way == "speed" else was[j]
                self.goal[j] = float(start + pace * long)
                if x["hold"]:
                    held.append((self._id("EQUALITY", f"{x['name']}_held"), start, pace, m.qpos0[q]))
                else:
                    drives[self._id("TENDON", f"{x['name']}_drives")] = q, start, pace, 0 if way == "speed" else CATCHES_UP
        for j, to, most in self.held:
            drives[self._id("TENDON", f"{self.about['joints'][j]}_drives")] = self.joint[j][0], to, 0.0, CATCHES_UP
        while d.time < ends - dt / 2:
            since = d.time - begins
            for e, start, pace, zero in held:
                m.eq_data[e, 0] = start + pace * (since + self.ahead) - zero
            d.qfrc_applied[:] = 0
            for v, y in pushes:
                d.qfrc_applied[v] = y
            mujoco.mj_step1(m, d)
            if drives:
                for row in np.flatnonzero(d.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON):
                    if (one := drives.get(int(d.efc_id[row]))) is not None:
                        q, start, pace, catches = one
                        d.efc_aref[row] += d.efc_KBIP[row, 1] * (pace + catches * (start + pace * since - d.qpos[q]))
            mujoco.mj_step2(m, d)
        mujoco.mj_forward(m, d)
        seen = self.observe()
        self._note(seen, action)
        return seen, 0.0, False, self.k >= round(self.seconds * self.fps), {"warnings": [mujoco.mjtWarning(i).name for i, w in enumerate(d.warning) if w.number]}

    def _note(self, seen, action):
        """Adds to rows what was seen in this frame, by name, and marks the one before with what was done in it."""
        if action is not None:
            self.rows[-1]["action"] = action.tolist()
        self.rows.append({"t": self.k / self.fps, **{n: float(v) for k, names in self.names.items() if k != "action" for n, v in zip(names, seen[k])}})

    def close(self):
        for r in (self.painter or {}).values():
            r.close()
        self.painter = None


def plainly():
    """What a camera sees: the robot, the room and the floor, and none of MuJoCo's marks."""
    o = mujoco.MjvOption()
    o.sitegroup[:] = 0
    o.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    return o


if __name__ == "__main__":
    world = World()
    seen, about = world.reset(seed=0)
    print(f"It sees {', '.join(f'{k} {v.shape}' for k, v in seen.items())}, and takes {', '.join(world.names['action'])}.")
    print(f"MuJoCo leaves out {', '.join(world.vary.left_out) or 'nothing'}.")
