#!/usr/bin/env python3
"""Synthetic "real" logs for validating the fitter: the same schedule and the same
follower loop as record_real.py, but the robot is a MuJoCo bare arm with KNOWN,
perturbed physics. fit.py should recover them.

    uv run python sysid/synth.py --arm left --out sysid_logs/synth_left.npz

Truth model of the UR side of directTorque: tau_applied = tau_cmd + gravity
compensation of the arm (NOT of the unknown payload) + c_coulomb * Fc * tanh(dq/eps)
+ c_viscous * Fv * dq, clipped to the joint limits; only tau_cmd (the PC's
torque) is delayed by `delay_steps`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_model import build_arm_model, set_joint_params, nominal_params, arm_ids, PAYLOAD_BODY  # noqa: E402
from follower_loop import run_schedule, pd_joint_torque                                  # noqa: E402
from schedule import build_schedule                                                            # noqa: E402
from urgantry_sim.ur_controller import (arm_gravity, _body_gravity, FOLLOWER_KP, FOLLOWER_KD,  # noqa: E402
                                        FOLLOWER_TAU_MAX)

# Start pose: the FACTR initial_match_joint_pos of each arm.
START = {"left": [1.57, -1.57, 1.57, -1.57, -1.57, -1.57],
         "right": [-1.57, -1.57, -1.57, -1.57, 1.57, 1.57]}


def default_truth(side: str) -> dict:
    n = nominal_params(side)
    arm = np.array(n["armature"]) * 1.3
    fc = np.array(n["frictionloss"]) * np.array([0.6, 1.4, 0.6, 1.4, 0.6, 1.4])
    fv = np.array(n["damping"]) * np.array([1.4, 0.6, 1.4, 0.6, 1.4, 0.6])
    return dict(armature=arm.tolist(), frictionloss=fc.tolist(), damping=fv.tolist(),
                coulomb_comp=[0.7, 0.5, 0.8, 0.6, 0.7, 0.5], viscous_comp=[0.5] * 6,
                delay_steps=2, payload_mass=0.2, q_noise=2e-5, dq_noise=2e-3)


class SimIO:
    """Stands in for robot.RealArm: MuJoCo bare arm + a model of the UR's directTorque."""

    def __init__(self, side, truth, start, seed=0, eps=0.01):
        self.side, self.truth, self.eps = side, truth, eps
        self.m = build_arm_model(side, truth["payload_mass"])
        set_joint_params(self.m, side, truth["armature"], truth["frictionloss"], truth["damping"])
        self.d = mujoco.MjData(self.m)
        self.dof, self.qadr = arm_ids(self.m, side)
        self.d.qpos[self.qadr] = start
        mujoco.mj_forward(self.m, self.d)
        self.pay = [self.m.body(f"{side}_{PAYLOAD_BODY}").id] if truth["payload_mass"] > 0 else []
        self.fc = np.array(truth["coulomb_comp"]) * self.m.dof_frictionloss[self.dof]
        self.fv = np.array(truth["viscous_comp"]) * self.m.dof_damping[self.dof]
        self.lim = self.m.actuator_ctrlrange[:, 1].copy()
        self.queue = []
        self.tau_cmd = np.zeros(6)
        self.rng = np.random.default_rng(seed)
        self._settle()

    def _settle(self, seconds=1.0):
        # Start from rest under the hold controller (as if FACTR had been holding).
        kp, kd = FOLLOWER_KP, FOLLOWER_KD
        q0 = self.d.qpos[self.qadr].copy()
        for _ in range(int(seconds / self.m.opt.timestep)):
            self.send(pd_joint_torque(q0, self.d.qpos[self.qadr], self.d.qvel[self.dof],
                                            kp, kd, FOLLOWER_TAU_MAX), True)
            self._physics_step()
        self.d.time = 0.0

    def now(self):
        return self.d.time

    def read(self):
        q = self.d.qpos[self.qadr] + self.rng.normal(0, self.truth["q_noise"], 6)
        dq = self.d.qvel[self.dof] + self.rng.normal(0, self.truth["dq_noise"], 6)
        return q, dq

    def send(self, tau, friction_comp):
        self.tau_cmd = np.asarray(tau, float).copy()

    def _physics_step(self):
        m, d = self.m, self.d
        mujoco.mj_step1(m, d)
        dq = d.qvel[self.dof]
        self.queue.append(self.tau_cmd)          # RTDE latency on the PC's torque only
        tau_pd = self.queue.pop(0) if len(self.queue) > self.truth["delay_steps"] else self.queue[0]
        tau = tau_pd + arm_gravity(m, d, self.side)
        for b in self.pay:                       # the UR doesn't know this mass
            tau = tau - _body_gravity(m, d, b, self.dof)
        tau = tau + self.fc * np.tanh(dq / self.eps) + self.fv * dq
        d.ctrl[:] = np.clip(tau, -self.lim, self.lim)
        mujoco.mj_step2(m, d)

    def wait(self, next_tick, period):
        self._physics_step()
        return next_tick + period

    def extras(self):
        return {"current": np.full(6, np.nan), "target_current": np.full(6, np.nan),
                "target_moment": np.full(6, np.nan), "temperature": np.full(6, 35.0),
                "ctrl_time": self.d.time}

    def hold(self):
        pass


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("left", "right"), default="left")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--truth", type=Path, default=None, help="JSON overriding default_truth()")
    p.add_argument("--pose-offset", type=float, nargs=6, action="append", default=None)
    p.add_argument("--tests", default="ABCDE")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    truth = default_truth(a.arm)
    if a.truth:
        truth.update(json.loads(a.truth.read_text()))
    start = np.array(START[a.arm])
    offsets = [np.zeros(6)] + [np.asarray(o, float) for o in (a.pose_offset or [])]
    segs = build_schedule(start, offsets, tests=a.tests, seed=a.seed)
    io = SimIO(a.arm, truth, start, seed=a.seed)
    log, info = run_schedule(io, segs, FOLLOWER_KP, FOLLOWER_KD, FOLLOWER_TAU_MAX,
                             pd_fn=pd_joint_torque)
    meta = dict(arm=a.arm, synthetic=True, truth=truth,
                kp=FOLLOWER_KP.tolist(), kd=FOLLOWER_KD.tolist(), tau_max=FOLLOWER_TAU_MAX.tolist(),
                friction_comp=True, command_hz=500.0, max_joint_speed=0.5,
                start_pose=start.tolist(), pose_offsets=[o.tolist() for o in offsets],
                tests=a.tests, joints=list(range(6)), scale=1.0, seed=a.seed, segments=[dict(name=s.name, test=s.test, joint=s.joint, pose=s.pose,
                                              kind=s.kind, duration=s.duration) for s in segs],
                robot={"getPayload": 0.0}, **info)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, meta=json.dumps(meta), **log)
    print(f"wrote {a.out}: {len(log['t'])} ticks" + (f", ABORTED {info['abort_reason']}" if info["aborted"] else ""))


if __name__ == "__main__":
    main()
