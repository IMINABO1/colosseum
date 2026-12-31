"""Does in MuJoCo what the robot did in Colosseum, and says how far apart the two are. `python replay.py` reads atlas_run.json next to it. Written by Colosseum. Needs mujoco and numpy."""
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
CATCHES_UP = 40         # 1/s, as Atlas's motors do when they are behind
FIRM = (.99, .999, .001, .5, 2)     # how firmly a joint is held to a path
SURE = (.9999, .9999, .001, .5, 2)  # and a motor to its speed, also where it turns only the light body that closes a loop


def load(job, here, change=None, cameras=None):
    """The model, with what holds joints to a path. cameras: as in world.json. change: "rests" for the grip until things slip all the time, "hard" for contacts that sink in less, "steps" for steps half as long."""
    spec = mujoco.MjSpec.from_file(str((here / job["scene"]).resolve()))
    if change == "steps":
        spec.option.timestep /= 2
    soft = 4 * spec.option.timestep
    for name, c in job["commands"].items():
        if c != "off" and c.get("hold"):
            e = spec.add_equality(name=f"{name}_held", type=mujoco.mjtEq.mjEQ_JOINT, name1=name, solref=[soft, 1], solimp=FIRM)
            e.data[:5] = 0
        elif c != "off" and "most" in c:        # Atlas's motor goes as fast as it is told, with up to all of its push. So does friction that rubs against that speed
            t = spec.add_tendon(name=f"{name}_drives", frictionloss=c["most"], solref_friction=[soft, 1], solimp_friction=SURE)
            t.wrap_joint(name, 1)
    for name, c in (cameras or {}).items():
        spec.body(c["body"]).add_camera(name=f"camera_{name}", pos=c["pos"], quat=c["quat"], fovy=c["fov"])
        view = getattr(spec.visual, "global_", None) or getattr(spec.visual, "global")
        view.offwidth, view.offheight = max(view.offwidth, c["size"][0]), max(view.offheight, c["size"][1])
        for light in (spec.visual.headlight, *spec.lights):
            light.specular = [0, 0, 0]      # their glare on the floor comes and goes when the camera tips by a hair
        spec.visual.headlight.ambient = [.35, .35, .35]     # a ceiling keeps the sun out
    m = spec.compile()
    m.actuator_ctrllimited[:] = 0       # a full battery gives a motor more than its rated volts
    if change == "rests":
        for name, grip in job["rests"].items():
            if name.startswith("flex:"):
                m.flex_friction[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, name[5:]), 0] = grip
            else:
                m.geom(name).friction[0] = grip
    if change == "hard":
        m.geom_solref[:], m.flex_solref[:] = [soft, 1], [soft, 1]
    return m, soft


class Goals:
    """Where the driven joints should be at a time, all at once."""

    def __init__(self, plans):
        self.t = np.unique(np.concatenate([np.concatenate([np.subtract(t, 1e-9), t]) for t, _ in plans]))
        self.y = np.array([np.interp(self.t, t, y) for t, y in plans]).T

    def at(self, t):
        i = np.searchsorted(self.t, t, "right")
        if i == 0 or i == len(self.t):
            return self.y[max(i - 1, 0)]
        return self.y[i - 1] + (self.y[i] - self.y[i - 1]) * (t - self.t[i - 1]) / (self.t[i] - self.t[i - 1])


def replay(job, here=HERE, change=None, tell=None):
    m, soft = load(job, here, change)
    d = mujoco.MjData(m)
    find = lambda kind, name: mujoco.mj_name2id(m, getattr(mujoco.mjtObj, f"mjOBJ_{kind}"), name)
    if job.get("lift"):
        for name in job["loose"]:
            d.qpos[m.jnt_qposadr[m.body_jntadr[find("BODY", name)]] + 2] += job["lift"]
    mujoco.mj_forward(m, d)
    for name, (v, w) in job.get("throw", {}).items():
        b = find("BODY", name)
        k, R = m.jnt_dofadr[m.body_jntadr[b]], d.xmat[b].reshape(3, 3)
        d.qvel[k:k + 3], d.qvel[k + 3:k + 6] = np.array(v) + np.cross(w, d.xpos[b] - d.xipos[b]), R.T @ np.array(w)
    drives, held, driven, plans = [], [], [], []
    for name, c in job["commands"].items():
        if c != "off" and c.get("hold"):        # what is held to a moving path trails it by twice the time that the hold takes
            held.append((find("EQUALITY", f"{name}_held"), np.array(c["t"]), np.array(c["to"]), 2 * FIRM[1] * soft, m.qpos0[m.jnt_qposadr[find("JOINT", name)]]))
            continue
        if c != "off" and "most" in c:
            driven.append((find("TENDON", f"{name}_drives"), m.jnt_qposadr[find("JOINT", name)]))
            plans.append((c["t"], c["to"]))
            name, c = c["off"], "off"
            if not name:
                continue
        a = find("ACTUATOR", name)
        if c == "off":
            m.actuator_gainprm[a] = m.actuator_biasprm[a] = 0
        elif "volts" in c:
            drives.append((a, np.array(c["t"]), np.array(c["volts"])))
        else:
            drives.append((a, np.array(c["t"]), np.array(c["to"])))
    if driven:
        goals, (tendons, places) = Goals(plans), np.array(driven).T
        which = np.zeros(m.ntendon, int)
        which[tendons] = np.arange(len(tendons))
    pushes = [(find("BODY", p["on"]), np.array(p["at"]), np.array(p["force"]), p["from"], p["to"]) for p in job.get("push", [])]
    watch = {k: (find("BODY", w["body"]), np.array(w["at"]), np.array(w["turn"]).reshape(3, 3)) for k, w in job["watch"].items()}
    joints = {k: m.jnt_qposadr[find("JOINT", k)] for k in job["joints"]}
    times, out, at = np.array(job["times"]), {"parts": {k: [] for k in watch}, "joints": {k: [] for k in joints}}, 0
    dt, said = m.opt.timestep, time.time()
    while at < len(times):
        if times[at] <= d.time + dt / 2:
            for k, (b, p, R) in watch.items():
                Rb = d.xmat[b].reshape(3, 3)
                out["parts"][k].append([*(d.xpos[b] + Rb @ p).tolist(), *(Rb @ R).ravel().tolist()])
            for k, q in joints.items():
                out["joints"][k].append(float(d.qpos[q]))
            at += 1
            continue
        for a, t, y in drives:
            d.ctrl[a] = np.interp(d.time, t, y)
        for e, t, y, ahead, zero in held:
            now, soon = np.interp([d.time, d.time + dt], t, y)
            m.eq_data[e, 0] = now + ahead * (soon - now) / dt - zero
        d.xfrc_applied[:] = 0
        for b, p, f, start, end in pushes:
            if start <= d.time < end:
                d.xfrc_applied[b, :3] += f
                d.xfrc_applied[b, 3:] += np.cross(d.xpos[b] + d.xmat[b].reshape(3, 3) @ p - d.xipos[b], f)
        mujoco.mj_step1(m, d)
        if driven:
            rows = np.flatnonzero(d.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)
            now = goals.at(d.time)
            wanted = (goals.at(d.time + dt) - now) / dt + CATCHES_UP * (now - d.qpos[places])
            d.efc_aref[rows] += d.efc_KBIP[rows, 1] * wanted[which[d.efc_id[rows]]]
        mujoco.mj_step2(m, d)
        if tell and time.time() - said > 2:
            said = time.time()
            tell(d.time)
    return {**out, "version": mujoco.__version__, "steps": dt, "warnings": [mujoco.mjtWarning(i).name for i, w in enumerate(d.warning) if w.number]}


def compare(job, got):
    """For each part and joint: how far it went in Atlas, how far apart they are at the end and at most, and when that was."""
    t, out = np.array(job["times"]), []
    for k, rows in got["parts"].items():
        a, b = np.array(job["watch"][k]["path"]), np.array(rows)
        gap = np.linalg.norm(a[:, :3] - b[:, :3], axis=1) * 1000
        turn = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", a[:, 3:].reshape(-1, 3, 3), b[:, 3:].reshape(-1, 3, 3)) - 1) / 2, -1, 1)))
        went = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1).sum() * 1000
        i = int(gap.argmax())
        out.append({"name": k, "unit": "mm", "went": went, "net": float(np.linalg.norm(a[-1, :3] - a[0, :3]) * 1000), "net_there": float(np.linalg.norm(b[-1, :3] - b[0, :3]) * 1000),
                    "end": float(gap[-1]), "most": float(gap[i]), "at": float(t[i]), "turned": float(turn[-1]), "turned_most": float(turn.max())})
    for k, rows in got["joints"].items():
        slides, a, b = job["joints"][k]["slides"], np.array(job["joints"][k]["path"]), np.array(rows)
        size = 1000 if slides else 180 / math.pi
        gap = np.abs(a - b) * size
        i = int(gap.argmax())
        out.append({"name": k, "unit": "mm" if slides else "°", "joint": True, "went": float(np.abs(np.diff(a)).sum() * size), "net": float((a[-1] - a[0]) * size), "net_there": float((b[-1] - b[0]) * size), "end": float(gap[-1]), "most": float(gap[i]), "at": float(t[i])})
    return out


if __name__ == "__main__":
    file = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "atlas_run.json"
    job = json.loads(file.read_text(encoding="utf-8"))
    if len(sys.argv) > 3:       # for Atlas, which does several at once
        got = replay(job, file.resolve().parent, sys.argv[3] or None, lambda t: print(f"at {t:.6g}", flush=True))
        Path(sys.argv[2]).write_text(json.dumps({"version": got["version"], "warnings": got["warnings"], "gaps": compare(job, got), **({} if sys.argv[3] else {"parts": got["parts"], "joints": got["joints"]})}), encoding="utf-8")
        sys.exit()
    got = replay(job, file.resolve().parent)
    got["gaps"] = compare(job, got)
    got["tries"] = {k: compare(job, replay(job, file.resolve().parent, k)) for k in ("rests", "hard", "steps")}
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(got), encoding="utf-8")
    else:
        print(f"MuJoCo {got['version']} against Colosseum, {job['times'][-1]:g} s:")
        for g in got["gaps"]:
            print(f"  {g['name']}: {g['net']:.4g} {g['unit']} in Colosseum, {g['net_there']:.4g} in MuJoCo; {g['end']:.3g} {g['unit']} apart at the end, {g['most']:.3g} at most, {g['at']:.2g} s in" + (f"; turned {g['turned']:.2g}° apart" if "turned" in g else ""))
        for k, gaps in got["tries"].items():
            print(f"  {k}: {', '.join(f'{g['name']} {g['end']:.3g} {g['unit']}' for g in gaps)} apart at the end")
