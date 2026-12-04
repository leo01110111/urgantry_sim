"""Bare single-arm MuJoCo model for system identification, plus helpers.

The real arms are currently bare (no hand, no flange adapter), so the fitting
sim is just ur7e.xml mounted like that arm in the gantry scene (same base
orientation, so gravity acts the same way), no hand, no adapter, no contacts.
An optional point payload at the flange is used only to make synthetic
"ground truth" data; the fitter models a payload residual as an applied force.
"""

from __future__ import annotations

import mujoco
import numpy as np

from urgantry_sim.build_urgantry import (_match_options, UR7E_PATH, LEFT_BASE_QUAT, RIGHT_BASE_QUAT,
                                         _load_part)
from urgantry_sim.ur_controller import ARM_JOINTS

PAYLOAD_BODY = "sysid_payload"


def build_arm_model(side: str, payload_mass: float = 0.0,
                    payload_cog=(0.0, 0.0, 0.0)) -> mujoco.MjModel:
    """One bare UR7e, base oriented like `side` in the gantry scene. With
    payload_mass > 0 a point mass body '<side>_sysid_payload' sits at the flange
    (attachment_site), offset by payload_cog in the flange frame."""
    spec = mujoco.MjSpec()
    spec.compiler.autolimits = True
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    quat = LEFT_BASE_QUAT if side == "left" else RIGHT_BASE_QUAT
    mount = spec.worldbody.add_body(name=f"{side}_robot_mount", quat=quat)
    arm = _load_part(UR7E_PATH)
    _match_options(arm, spec)          # scene options win anyway; avoids attach warnings
    if payload_mass > 0:
        site = arm.site("attachment_site")
        b = arm.body("wrist_3_link").add_body(name=PAYLOAD_BODY, pos=site.pos, quat=site.quat)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], pos=list(payload_cog),
                   contype=0, conaffinity=0, mass=payload_mass)
    mount.add_frame().attach_body(arm.body("base"), f"{side}_", "")
    model = spec.compile()
    model.opt.timestep = 0.002            # same as the gantry scene (Euler, 2 ms)
    return model


def arm_ids(model: mujoco.MjModel, side: str):
    dof = np.array([model.joint(f"{side}_{j}_joint").dofadr[0] for j in ARM_JOINTS])
    qadr = np.array([model.joint(f"{side}_{j}_joint").qposadr[0] for j in ARM_JOINTS])
    return dof, qadr


def flange_gravity_per_kg(model, data, side, dof) -> np.ndarray:
    """Joint torques the PD must add to hold 1 kg at the flange that the UR does
    not compensate: -J_flange^T g. Needs mj_kinematics + mj_comPos (or mj_step1)."""
    jac = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jac, None, model.site(f"{side}_attachment_site").id)
    return -(jac[:, dof].T @ model.opt.gravity)


def set_joint_params(model, side, armature=None, frictionloss=None, damping=None):
    dof, _ = arm_ids(model, side)
    if armature is not None:
        model.dof_armature[dof] = armature
    if frictionloss is not None:
        model.dof_frictionloss[dof] = frictionloss
    if damping is not None:
        model.dof_damping[dof] = damping


def nominal_params(side: str) -> dict:
    m = build_arm_model(side)
    dof, _ = arm_ids(m, side)
    return dict(armature=m.dof_armature[dof].tolist(), frictionloss=m.dof_frictionloss[dof].tolist(),
                damping=m.dof_damping[dof].tolist())
