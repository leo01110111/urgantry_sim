"""Joint controller for the simulated UR7e arms, mirroring the real follower.

The real arms are driven by the FACTR follower loop
(factr_teleop_ur7e: factr_teleop_ur7e_rollout.py `_servo_loop`, `pd_joint_torque`,
configs/ur7e_leader_{left,right}.yaml). This module reproduces it, once per
physics step (2 ms = 500 Hz, the same rate as the real loop):

  1. Target shaping: the servo target steps toward the latest command by at
     most max_joint_speed * dt per joint (0.5 rad/s). No interpolation, no
     velocity feedforward.
  2. PD, as in pd_joint_torque:  tau_pd = clip(kp (q_servo - q) - kd dq, +-tau_max).
  3. rtde_c.directTorque(tau_pd, friction_comp=True). Inside the UR controller,
     modelled here as
        tau = tau_pd + g(q) + friction_comp_scale * (Fc tanh(dq / eps) + Fv dq),
     clipped to the joint torque limits (actuator ctrlrange, 150 / 28 N m).
     g(q) is the gravity of the arm links plus everything mounted on them
     (adapter, hand), like a UR with its payload set correctly. The friction
     term uses the MEASURED velocity, so it does nothing at rest: stiction
     against the PD is left as on a real arm. Fc, Fv default to the model's own
     dof_frictionloss / dof_damping. How much of the real friction UR's
     friction_comp cancels is unknown; fitting friction_comp_scale (and the
     model friction) is part of docs/tuning_procedure.md.

Knobs used by system identification (sysid/), all off by default:
coulomb_comp_scale / viscous_comp_scale (per-joint fraction of the plant's own
friction that "UR friction_comp" cancels), delay_steps (extra physics steps
between computing the PD torque and it acting; the UR's own compensation is
not delayed), uncompensated_bodies (bodies, e.g.
an unknown payload, whose weight the UR does not compensate), and
set_servo_target() to replay a logged servo target without the rate limiter.

The arm actuators in ur7e.xml are torque motors (ctrl = joint torque, N m).
The torque is computed from the state at the start of each physics step and
held for that step (500 Hz sample-and-hold), like the real read-then-command loop.

Typical use:

    ctrl = URArmController(model)
    ctrl.reset(data)                  # hold the current pose
    ctrl.set_target(side, q)          # whenever a new command arrives (any rate)
    ctrl.step(model, data)            # = mj_step1, compute torque, mj_step2
"""

from __future__ import annotations

import mujoco
import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
SIDES = ("left", "right")

# Real follower settings (ur7e_leader_{left,right}.yaml; identical for both arms),
# joint order shoulder_pan .. wrist_3.
FOLLOWER_KP = np.array([385.0, 200.0, 200.0, 80.0, 50.0, 96.0])     # N m / rad
FOLLOWER_KD = np.array([55.0, 30.0, 30.0, 9.0, 7.0, 7.0])           # N m s / rad
FOLLOWER_TAU_MAX = np.array([50.0, 50.0, 30.0, 12.0, 12.0, 12.0])   # N m, PD clip
FOLLOWER_MAX_JOINT_SPEED = 0.5                                       # rad/s, target rate limit


def arm_gravity(model: mujoco.MjModel, data: mujoco.MjData, side: str) -> np.ndarray:
    """Joint torques (6,) that cancel gravity on one arm plus everything mounted
    on it (adapter, hand), at the current pose. Needs data.subtree_com, i.e. run
    after mj_kinematics + mj_comPos (mj_forward, or mj_step1 inside a step)."""
    shoulder = model.body(f"{side}_shoulder_link").id
    dofs = [model.joint(f"{side}_{j}_joint").dofadr[0] for j in ARM_JOINTS]
    jac = np.zeros((3, model.nv))
    mujoco.mj_jacSubtreeCom(model, data, jac, shoulder)
    # Generalized gravity force on dof i is M * g . dcom/dq_i; cancel it.
    return -model.body_subtreemass[shoulder] * (jac[:, dofs].T @ model.opt.gravity)


def _body_gravity(model: mujoco.MjModel, data: mujoco.MjData, body: int, dofs) -> np.ndarray:
    """Torques on `dofs` that cancel gravity on one body (its own mass only)."""
    jac = np.zeros((3, model.nv))
    mujoco.mj_jacBodyCom(model, data, jac, None, body)
    return -model.body_mass[body] * (jac[:, dofs].T @ model.opt.gravity)


class URArmController:
    def __init__(self, model: mujoco.MjModel, sides=SIDES,
                 kp=FOLLOWER_KP, kd=FOLLOWER_KD, tau_max=FOLLOWER_TAU_MAX,
                 max_joint_speed: float = FOLLOWER_MAX_JOINT_SPEED,
                 gravity_comp: bool = True,
                 friction_comp_scale: float = 1.0, friction_eps: float = 0.01,
                 coulomb_comp_scale=None, viscous_comp_scale=None,
                 delay_steps: int = 0, uncompensated_bodies=()):
        self.sides = tuple(sides)
        self.kp = np.asarray(kp, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.tau_max = np.asarray(tau_max, dtype=float)
        self.max_step = float(max_joint_speed) * model.opt.timestep
        self.gravity_comp = gravity_comp
        self.eps = friction_eps
        self.dof, self.qadr, self.act, self.lo, self.hi = {}, {}, {}, {}, {}
        self.fv, self.fc = {}, {}
        # Per-arm values may be given as {side: value} (fitted per arm, see arm_params.py).
        per = lambda x, s: x[s] if isinstance(x, dict) else x
        self.delay_steps = {s: int(per(delay_steps, s)) for s in self.sides}
        self._queue = {}
        self.last_tau_pd = {}
        self.uncomp = {}
        for s in self.sides:
            joints = [model.joint(f"{s}_{j}_joint") for j in ARM_JOINTS]
            acts = [model.actuator(f"{s}_{j}") for j in ARM_JOINTS]
            for a in acts:
                if model.actuator_biastype[a.id] != mujoco.mjtBias.mjBIAS_NONE:
                    raise ValueError(f"{a.name} is not a torque motor; URArmController "
                                     "needs the motor actuators from ur7e.xml")
            self.dof[s] = np.array([j.dofadr[0] for j in joints])
            self.qadr[s] = np.array([j.qposadr[0] for j in joints])
            self.act[s] = np.array([a.id for a in acts])
            self.lo[s] = model.actuator_ctrlrange[self.act[s], 0].copy()
            self.hi[s] = model.actuator_ctrlrange[self.act[s], 1].copy()
            cc = friction_comp_scale if coulomb_comp_scale is None else np.asarray(per(coulomb_comp_scale, s), float)
            vc = friction_comp_scale if viscous_comp_scale is None else np.asarray(per(viscous_comp_scale, s), float)
            self.fv[s] = vc * model.dof_damping[self.dof[s]]
            self.fc[s] = cc * model.dof_frictionloss[self.dof[s]]
            self.uncomp[s] = [model.body(f"{s}_{b}").id for b in uncompensated_bodies]
        self.command, self.servo_target = {}, {}
        # Safety hooks (safety_filter.py), all neutral by default:
        #   freedrive[side]   gravity-compensation mode: no PD torque and no
        #                     friction compensation, only gravity, so external
        #                     forces back-drive the arm against its own joint
        #                     friction (UR freedrive / teach mode).
        #   speed_scale[side] scales each servo-target increment (0..1).
        #   extra_torque[side] joint torques added before the final clip.
        self.freedrive = {s: False for s in self.sides}
        self.speed_scale = {s: 1.0 for s in self.sides}
        self.extra_torque = {s: np.zeros(6) for s in self.sides}

    # ------------------------------------------------------------ targets
    def reset(self, data: mujoco.MjData) -> None:
        """Hold the arms where they are now (command = servo target = current q)."""
        for s in self.sides:
            q = data.qpos[self.qadr[s]].copy()
            self.command[s], self.servo_target[s] = q, q.copy()
            self._queue[s] = []

    def set_target(self, side: str, q_target) -> None:
        """New joint command for one arm (radians). The servo target moves toward
        it at max_joint_speed, starting from wherever it is now."""
        self.command[side] = np.asarray(q_target, dtype=float).copy()

    def set_freedrive(self, side: str, on: bool, data: mujoco.MjData | None = None) -> None:
        """Enter / leave gravity-compensation mode. Leaving it (with data) holds the
        arm where it is now, so it does not jump back to an old target."""
        self.freedrive[side] = bool(on)
        if data is not None:
            q = data.qpos[self.qadr[side]].copy()
            self.command[side], self.servo_target[side] = q, q.copy()
            self._queue[side] = []

    def set_servo_target(self, side: str, q_servo) -> None:
        """Replay: set the servo target (and command) directly, bypassing the rate
        limiter, e.g. to feed a logged q_servo from the real arm."""
        q = np.asarray(q_servo, dtype=float).copy()
        self.servo_target[side], self.command[side] = q, q.copy()

    # ------------------------------------------------------------ control
    def torques(self, model: mujoco.MjModel, data: mujoco.MjData, side: str) -> np.ndarray:
        """Advance the servo target by one tick and return the joint torques for
        one arm (needs kinematics and subtree COMs up to date, as after mj_step1)."""
        q = data.qpos[self.qadr[side]]
        dq = data.qvel[self.dof[side]]
        if self.freedrive[side]:
            # Gravity-comp mode: the servo target follows the arm, no PD torque.
            self.servo_target[side] = q.copy()
            self.command[side] = q.copy()
            tau = np.zeros(6)
        else:
            # speed_scale < 1 shrinks every target increment, so the target slows
            # down whether or not the rate limit is binding.
            self.servo_target[side] = self.servo_target[side] + self.speed_scale[side] * np.clip(
                self.command[side] - self.servo_target[side], -self.max_step, self.max_step)
            tau = np.clip(self.kp * (self.servo_target[side] - q) - self.kd * dq,
                          -self.tau_max, self.tau_max)                 # pd_joint_torque
        self.last_tau_pd[side] = tau.copy()
        if self.delay_steps[side] > 0:
            # Only the PC's PD torque is late (RTDE latency); the UR computes its own
            # gravity / friction compensation inside the controller from the current state.
            queue = self._queue.setdefault(side, [])
            queue.append(tau)
            tau = queue[0] if len(queue) <= self.delay_steps[side] else queue.pop(0)
        if self.gravity_comp:                                          # UR: gravity + payload
            tau = tau + arm_gravity(model, data, side)
            for b in self.uncomp[side]:                                # weight UR doesn't know about
                tau = tau - _body_gravity(model, data, b, self.dof[side])
        if not self.freedrive[side]:
            # UR friction_comp. Left off in freedrive, so the joints' own friction
            # damps a back-driven arm instead of letting it coast.
            tau = tau + self.fc[side] * np.tanh(dq / self.eps) + self.fv[side] * dq
        tau = tau + self.extra_torque[side]
        return np.clip(tau, self.lo[side], self.hi[side])

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        for s in self.sides:
            data.ctrl[self.act[s]] = self.torques(model, data, s)

    def step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """One physics step with the controller in the loop."""
        mujoco.mj_step1(model, data)
        self.apply(model, data)
        mujoco.mj_step2(model, data)
