"""Apply per-arm parameters fitted by sysid/fit.py to a compiled scene.

fit.py writes one params.json per arm. To use them:

    from urgantry_sim.build_urgantry import build_scene
    from urgantry_sim.ur_controller import URArmController
    from urgantry_sim.arm_params import load_fitted, apply_to_model, controller_kwargs

    fitted = load_fitted(left="sysid_results/left_.../params.json",
                         right="sysid_results/right_.../params.json")
    model, data = build_scene()
    apply_to_model(model, fitted)                       # armature, frictionloss, damping
    arms = URArmController(model, **controller_kwargs(fitted))   # friction comp, delay

An arm without a file keeps the nominal ur7e.xml values and the default
controller. payload_mass from a bare-arm fit is NOT applied: it is a residual
of the bare flange, not part of the hand setup (with a hand, the pendant
payload must be set to the hand's mass instead).
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

try:
    from .ur_controller import ARM_JOINTS, SIDES
except ImportError:   # run from inside urgantry_sim/
    from ur_controller import ARM_JOINTS, SIDES


def load_fitted(**paths) -> dict:
    """load_fitted(left=path, right=path) -> {side: params dict}."""
    out = {}
    for side, path in paths.items():
        if path is None:
            continue
        p = json.loads(Path(path).read_text())
        if p.get("arm") != side:
            raise ValueError(f"{path} was fitted for the {p.get('arm')} arm, not {side}")
        out[side] = p
    return out


def apply_to_model(model: mujoco.MjModel, fitted: dict) -> None:
    for side, p in fitted.items():
        dof = np.array([model.joint(f"{side}_{j}_joint").dofadr[0] for j in ARM_JOINTS])
        model.dof_armature[dof] = p["armature"]
        model.dof_frictionloss[dof] = p["frictionloss"]
        model.dof_damping[dof] = p["damping"]


def controller_kwargs(fitted: dict) -> dict:
    """URArmController keyword arguments; arms without fitted params get the defaults."""
    cc, vc, dl = {}, {}, {}
    for side in SIDES:
        p = fitted.get(side)
        cc[side] = p["coulomb_comp_scale"] if p else np.ones(6)
        vc[side] = p["viscous_comp_scale"] if p else np.ones(6)
        dl[side] = p["delay_steps"] if p else 0
    return dict(coulomb_comp_scale=cc, viscous_comp_scale=vc, delay_steps=dl)
