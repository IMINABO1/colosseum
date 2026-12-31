"""The robot in MuJoCo with other values for what nobody knows exactly, a new set for each run of a training (domain randomization).

    from vary import Vary
    world = Vary()                  # in the scanned room if there is one; Vary(room=False) puts it on a plain floor
    values = world.draw(seed)       # the same seed gives the same values
    world.set(values)
    data = world.start()            # a fresh MjData, with the robot where these values put it
    mujoco.mj_step(world.model, data)

ranges.json next to this file says between what each value may lie, where that comes from, and which ones MuJoCo can't take. Written by Colosseum. Needs mujoco and numpy.
"""
import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
DEEP = .003     # m that the robot may reach into something where it starts
KEPT = ("geom_friction", "flex_friction", "body_mass", "body_ipos", "body_iquat", "body_inertia", "body_pos", "body_quat", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "dof_armature", "dof_damping", "dof_frictionloss", "tendon_range")


def _about(way, angle):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(way, float), angle)
    return q


def _turned(q, v):
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), q)
    return out


def _times(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def _tilt(x, y):
    x, y = math.radians(x), math.radians(y)
    return np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]]) @ np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])


def motor(j, s):
    """What a motor's datasheet means at the joint, as Atlas works it out: push for each amp, the share its gears pass on, what rubs, and its rotor."""
    fast = s["rpm"] * math.pi / 30 if "rpm" in s else s["mm_s"] / 1000
    k = (j["volts"] - j["idle"] * j["ohm"]) / fast
    most = k * (j["volts"] / j["ohm"] - j["idle"])
    given = s.get("stall_nm", s.get("stall_n"))
    share = .7 if given is None else min(given / most, 1.0)
    return k, share, k * share * j["idle"], s.get("spin_up", .05) * share * k * k / j["ohm"]


class Vary:
    def __init__(self, room=None, file=None, model=None):
        """model: made from that file with something added to it, to take instead of the file as it is."""
        self.about = json.loads((HERE / "ranges.json").read_text(encoding="utf-8"))
        have = self.about["files"]
        name = file or next((n for n in have if n.endswith("_in_room.xml") and room is not False), next(n for n in have if not n.endswith("_in_room.xml")))
        self.grips = have[name]["grips"]
        self.model = m = model or mujoco.MjModel.from_xml_path(str(HERE.parent / "mjcf" / name))
        self.usual = {k: getattr(m, k).copy() for k in KEPT}
        self.gravity = m.opt.gravity.copy()
        self.values = {}
        self.ranges = {r["key"]: r for r in self.about["ranges"] if "left_out" not in r}
        self.left_out = {r["key"]: r["left_out"] for r in self.about["ranges"] if "left_out" in r}

    def _id(self, kind, name):
        i = mujoco.mj_name2id(self.model, getattr(mujoco.mjtObj, f"mjOBJ_{kind}"), name)
        if i < 0:
            raise KeyError(name)
        return i

    def draw(self, seed=None):
        """A value from every range."""
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        return {k: float(rng.uniform(r["low"], r["high"])) for k, r in self.ranges.items()}

    def set(self, values=None):
        """Make the model have these values. What isn't named goes back to its usual."""
        m, values = self.model, dict(values or {})
        if odd := [k for k in values if k not in self.ranges]:
            raise KeyError(f"{odd[0]}: {self.left_out.get(odd[0], 'there is no such value')}")
        for k, v in self.usual.items():
            getattr(m, k)[:] = v
        m.opt.gravity[:] = self.gravity
        self.values = values
        share = lambda key: values.get(key, 100.0) / 100
        for name, (grip, by) in self.grips.items():
            flex = name.startswith("flex:")
            i = self._id("FLEX", name[5:]) if flex else self._id("GEOM", name)
            (m.flex_friction if flex else m.geom_friction)[i, 0] = grip * math.prod(map(share, by))
        if any(k.startswith("weight(") for k in values):
            self._weigh(share, values)
        for joint, j in self.about["joints"].items():
            mine = {k[len(joint) + 1:]: v for k, v in values.items() if k.startswith(f"{joint}.")}
            if mine:
                self._drive(j, mine)
        self._lean(values.get("lean(x)", 0.0), values.get("lean(y)", 0.0))
        if self.about["robot"]["held"]:
            b = self._id("BODY", self.about["robot"]["base"])
            m.body_pos[b], m.body_quat[b] = self._put(m.body_pos[b], m.body_quat[b])
        mujoco.mj_setConst(m, mujoco.MjData(m))

    def _weigh(self, share, values):
        m = self.model
        for name, made in self.about["robot"]["links"].items():
            rows = [(kg * share(f"weight({k})"), np.array(row[:3]), np.array(row[3:]).reshape(3, 3) * share(f"weight({k})")) for k, them in made.items() for kg, *row in them]
            kg = sum(r[0] for r in rows)
            c = sum(r[0] * r[1] for r in rows) / kg
            I = sum(r[2] + r[0] * ((r[1] - c) @ (r[1] - c) * np.eye(3) - np.outer(r[1] - c, r[1] - c)) for r in rows)
            b = self._id("BODY", name)
            long, axes = np.linalg.eigh(I)
            if np.linalg.det(axes) < 0:
                axes[:, 2] *= -1
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, axes.ravel())
            m.body_mass[b], m.body_ipos[b], m.body_iquat[b], m.body_inertia[b] = kg, c, q, long
        for k, x in self.about["things"].items():
            if f"weight({k})" in values:
                b, times = self._id("BODY", x["body"]), values[f"weight({k})"] / x["kg"]
                m.body_mass[b] *= times
                m.body_inertia[b] *= times

    def _drive(self, j, mine):
        m, unit = self.model, .001 if j["slides"] else math.radians(1)
        own = m.jnt_dofadr[self._id("JOINT", j["name"])]
        if "friction" in mine:
            m.dof_frictionloss[own] += mine["friction"] - j["friction"]
        if not (kind := j.get("motor")):
            return
        a = self._id("ACTUATOR", j["actuator"])
        turns = m.jnt_dofadr[self._id("JOINT", f"{j['name']}_rotor")] if j["loose"] else own
        at = {k.rpartition(".")[2]: v for k, v in mine.items()}
        if kind == "motor" and {"rpm", "mm_s", "stall_nm", "stall_n", "spin_up"} & set(at):
            was, now = motor(j, j["settings"]), motor(j, {**j["settings"], **{k: v for k, v in at.items() if k in j["settings"]}})
            gain = now[0] * now[1] / j["ohm"]
            m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 2] = gain * j["way"], -gain * now[0]
            m.dof_frictionloss[turns] += now[2] - was[2]
            m.dof_armature[turns] += now[3] - was[3]
        elif kind != "motor":
            most = at.get("torque_nm", at.get("force_n", at.get("stall_nm", at.get("stall_n", j["most"]))))
            m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_forcerange[a] = most / j["soft"], -most / j["soft"], [-most, most]
            if j["fast"]:
                m.dof_damping[turns] = most / (60 * unit / at["s_per_60"] if "s_per_60" in at else j["fast"])
        if "play" in at:
            m.tendon_range[self._id("TENDON", f"{j['name']}_play")] = np.array([-.5, .5]) * at["play"] * unit

    def _lean(self, x, y):
        """A floor that leans under gravity is the same as gravity that leans."""
        p = self.about["place"]
        was, now = _tilt(*p["tilt"]), _tilt(p["tilt"][0] + x, p["tilt"][1] + y)
        self.model.opt.gravity[:] = was @ now.T @ self.gravity

    def _put(self, at, turned):
        """Where the base stands when it starts somewhat to the side and turned."""
        p, v = self.about["place"], self.values
        axes, foot = np.array(p["axes"]), np.array(p["foot"])
        q = _about(axes[:, 2], math.radians(v.get("start(turn)", 0.0)))
        return foot + _turned(q, at - foot) + axes @ [v.get("start(x)", 0.0) / 1000, v.get("start(y)", 0.0) / 1000, 0], _times(q, turned)

    def start(self):
        """A fresh start with the values that were set."""
        d = mujoco.MjData(self.model)
        if not self.about["robot"]["held"]:
            b = self._id("BODY", self.about["robot"]["base"])
            k = self.model.jnt_qposadr[self.model.body_jntadr[b]]
            d.qpos[k:k + 3], d.qpos[k + 3:k + 7] = self._put(d.qpos[k:k + 3].copy(), d.qpos[k + 3:k + 7].copy())
        mujoco.mj_forward(self.model, d)
        return d

    def blocked(self, data):
        """Whether the robot starts inside something. Draw again then."""
        return any(c.dist < -DEEP for c in data.contact[:data.ncon])


if __name__ == "__main__":
    world = Vary()
    print(f"{len(world.ranges)} values vary, {len(world.left_out)} can't be changed here: {'; '.join(f'{k} ({why})' for k, why in world.left_out.items()) or 'none'}")
    for seed in range(3):
        world.set(world.draw(seed))
        d = world.start()
        while d.time < .5:
            mujoco.mj_step(world.model, d)
        base = world._id("BODY", world.about["robot"]["base"])
        print(f"seed {seed}: after {d.time:.2g} s the base is at {np.round(d.xpos[base], 4).tolist()} m" + (", and it started inside something" if world.blocked(world.start()) else ""))
