"""The FACTR follower loop, driven by a test schedule instead of a policy.

Mirrors factr_teleop_ur7e_rollout.py `_servo_loop` tick for tick:

    q, dq     = read actual joint state
    servo    += clip(q_cmd - servo, +-max_joint_speed * period)    # rate limiter
    tau       = pd_joint_torque(servo, q, dq, kp, kd, tau_max)
    directTorque(tau, friction_comp)
    sleep to the next tick (perf_counter schedule, 500 Hz)

`io` abstracts the robot: RealArm (robot.py, ur_rtde) or SimIO (synth.py,
MuJoCo). Pure numpy.
"""

from __future__ import annotations

import time

import numpy as np


def pd_joint_torque(target_q, q, dq, kp, kd, tau_max):
    """The follower PD (same as factr_teleop_ur7e.pd_joint_torque):
    tau = kp (target - q) - kd dq, clipped per joint to +-tau_max."""
    tau = kp * (np.asarray(target_q) - np.asarray(q)) - kd * np.asarray(dq)
    return np.clip(tau, -tau_max, tau_max)


class Aborted(RuntimeError):
    pass


def run_schedule(io, segments, kp, kd, tau_max, max_joint_speed=0.5, command_hz=500.0,
                 friction_comp=True, pd_fn=pd_joint_torque,
                 abort_track_err=0.25, abort_speed=1.0, log_extra=True, progress=None):
    """Play `segments` through the follower loop. Returns a dict of logged arrays
    (one row per tick) and a list of segment boundaries. Raises nothing on abort:
    the partial log is returned with info['aborted'] set."""
    period = 1.0 / command_hz
    max_step = max_joint_speed * period
    kp, kd, tau_max = (np.asarray(x, float) for x in (kp, kd, tau_max))

    starts = np.cumsum([0.0] + [s.duration for s in segments])
    total = starts[-1]
    rows = {k: [] for k in ("t", "seg", "q_cmd", "q_servo", "q", "dq", "tau_cmd")}
    extra_rows: dict[str, list] = {}
    info = {"aborted": False, "abort_reason": ""}

    q0, _ = io.read()
    servo = q0.copy()
    t0 = io.now()
    next_tick = t0
    seg_i = 0
    last_print = -1.0
    try:
        while True:
            t = io.now() - t0
            if t >= total:
                break
            while t >= starts[seg_i + 1]:
                seg_i += 1
            seg = segments[seg_i]
            q_cmd = seg.q_cmd(t - starts[seg_i])

            q, dq = io.read()
            servo = servo + np.clip(q_cmd - servo, -max_step, max_step)
            tau = pd_fn(servo, q, dq, kp, kd, tau_max)
            io.send(np.asarray(tau, float), friction_comp)

            rows["t"].append(t)
            rows["seg"].append(seg_i)
            rows["q_cmd"].append(q_cmd)
            rows["q_servo"].append(servo.copy())
            rows["q"].append(q)
            rows["dq"].append(dq)
            rows["tau_cmd"].append(np.asarray(tau, float))
            if log_extra:
                for k, v in io.extras().items():
                    extra_rows.setdefault(k, []).append(v)

            err = np.abs(servo - q).max()
            if err > abort_track_err:
                raise Aborted(f"tracking error {err:.3f} rad > {abort_track_err} in {seg.name}")
            if np.abs(dq).max() > abort_speed:
                raise Aborted(f"joint speed {np.abs(dq).max():.2f} rad/s > {abort_speed} in {seg.name}")
            if progress and t - last_print >= 5.0:
                progress(t, total, seg)
                last_print = t

            next_tick = io.wait(next_tick, period)
    except (Aborted, KeyboardInterrupt, Exception) as exc:
        # Any failure (including a lost RTDE connection) ends the run but keeps the
        # partial log, so the caller still saves what was recorded.
        info["aborted"] = True
        info["abort_reason"] = (f"{type(exc).__name__}: {exc}" if not isinstance(exc, (Aborted, KeyboardInterrupt))
                                else str(exc) or type(exc).__name__)
        try:
            io.hold()   # stop moving: command the measured pose for a moment (no-op if the link is gone)
        except Exception:  # noqa: BLE001
            pass

    log = {k: np.asarray(v) for k, v in rows.items()}
    log.update({k: np.asarray(v) for k, v in extra_rows.items()})
    info["segment_starts"] = starts.tolist()
    return log, info


class PerfCounterClock:
    """The FACTR servo-loop timing: absolute perf_counter schedule, resync if late."""

    @staticmethod
    def now():
        return time.perf_counter()

    @staticmethod
    def wait(next_tick, period):
        next_tick += period
        sleep_s = next_tick - time.perf_counter()
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        else:
            next_tick = time.perf_counter()
        return next_tick


