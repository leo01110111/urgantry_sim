"""Shared helpers for the safety-filter scenarios: flange IK, contact-force
bookkeeping on the hands, and offscreen rendering with overlays."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "urgantry_sim"))

from build_urgantry import ARM_JOINTS  # noqa: E402


def arm_ids(model, side):
    joints = [model.joint(f"{side}_{j}_joint") for j in ARM_JOINTS]
    return (np.array([j.qposadr[0] for j in joints]), np.array([j.dofadr[0] for j in joints]),
            np.array([model.jnt_range[j.id] for j in joints]))


def flange_ik(model, data, side, pos, rot=None, q0=None, iters=300, damping=1e-3):
    """Damped least-squares IK for {side}_ft_site (the flange) on a scratch MjData.
    rot: 3x3 target orientation (None keeps the current one). Returns q (6,)."""
    qadr, dof, rng = arm_ids(model, side)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    if q0 is not None:
        scratch.qpos[qadr] = q0
    site = model.site(f"{side}_ft_site").id
    mujoco.mj_kinematics(model, scratch)
    if rot is None:
        rot = scratch.site_xmat[site].reshape(3, 3).copy()
    tq = np.zeros(4)
    mujoco.mju_mat2Quat(tq, rot.flatten())
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        ep = pos - scratch.site_xpos[site]
        cq, cqi, dq = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(cq, scratch.site_xmat[site])
        mujoco.mju_negQuat(cqi, cq)
        mujoco.mju_mulQuat(dq, tq, cqi)
        er = np.zeros(3)
        mujoco.mju_quat2Vel(er, dq, 1.0)
        err = np.concatenate([ep, er])
        if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-4:
            break
        mujoco.mj_jacSite(model, scratch, jacp, jacr, site)
        J = np.vstack([jacp[:, dof], jacr[:, dof]])
        step = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), err)
        q = scratch.qpos[qadr] + np.clip(step, -0.2, 0.2)
        scratch.qpos[qadr] = np.clip(q, rng[:, 0], rng[:, 1])
    return scratch.qpos[qadr].copy(), float(np.linalg.norm(ep))


class HandContacts:
    """Per-step contact forces on each hand from anything that is not that hand:
    per finger (sum of contact force magnitudes on that finger's links), palm, and
    the total external force vector. Ground truth the real F/T sensor can't see."""

    def __init__(self, model):
        self.m = model
        self.part = {}         # geom -> (side, part) part in 'palm', 'f1'..'f5'
        for g in range(model.ngeom):
            name = model.body(model.geom_bodyid[g]).name
            for side in ("left", "right"):
                if name.startswith(f"{side}_hand_"):
                    rest = name[len(f"{side}_hand_"):]
                    part = "palm" if rest.startswith("palm") else "f" + rest[6]
                    self.part[g] = (side, part)
        self._f6 = np.zeros(6)

    def measure(self, data):
        out = {s: {"palm": 0.0, **{f"f{i}": 0.0 for i in range(1, 6)},
                   "vec": np.zeros(3)} for s in ("left", "right")}
        for i in range(data.ncon):
            c = data.contact[i]
            a, b = self.part.get(c.geom1), self.part.get(c.geom2)
            if a and b and a[0] == b[0]:
                continue                       # hand self-contact
            mujoco.mj_contactForce(self.m, data, i, self._f6)
            frame = c.frame.reshape(3, 3)
            fw = frame.T @ self._f6[:3]        # force on geom2 by geom1? (on geom1 is -fw)
            # mj_contactForce: force that geom1 exerts on geom2? MuJoCo convention:
            # the contact force acts on geom2 along +normal (normal points 1 -> 2).
            for who, sign in ((a, -1.0), (b, 1.0)):
                if who:
                    side, part = who
                    fvec = sign * fw
                    out[side][part] += float(np.linalg.norm(fvec))
                    out[side]["vec"] += fvec
        return out


def save_mp4(path, frames, fps=25):
    import cv2
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(np.ascontiguousarray(f[:, :, ::-1]))
    vw.release()


def save_gif(path, frames, fps=20, width=None, colors=128):
    from PIL import Image
    imgs = []
    for f in frames:
        im = Image.fromarray(f)
        if width and im.width != width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        imgs.append(im)
    # One shared palette from a sample of frames keeps the GIF from flickering.
    sample = Image.fromarray(np.vstack([np.asarray(i) for i in imgs[:: max(1, len(imgs) // 6)]]))
    pal = sample.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    q = [i.quantize(palette=pal, dither=Image.Dither.NONE) for i in imgs]
    q[0].save(path, save_all=True, append_images=q[1:], duration=round(1000 / fps), loop=0,
              optimize=True)
