#!/usr/bin/env python3
"""Fit the sim arm to a recorded log (record_real.py or synth.py), following
docs/tuning_procedure.md section 4, then validate on held-out test E.

    uv run --with scipy --with matplotlib python sysid/fit.py sysid_logs/left_XXXX.npz

Model being fitted, per joint (the PD gains kp/kd/tau_max are NOT fitted, they
are the follower's):
  armature        reflected rotor inertia                       (MuJoCo dof_armature)
  frictionloss    static/Coulomb friction of the joint          (MuJoCo dof_frictionloss)
  fc_res          Coulomb friction left while moving, after the UR's friction_comp;
                  the UR then cancels c = 1 - fc_res / frictionloss of it
  fv_res          viscous friction left after the UR's friction_comp (MuJoCo dof_damping,
                  with no viscous compensation in the controller)
and per arm: delay_steps (2 ms steps between reading the state and the torque
acting) and payload_mass (kg at the flange that the UR does not compensate;
0 for a bare arm with a 0 kg pendant payload).

Steps:
  1. sweeps (C)      -> fc_res, fv_res, payload_mass        closed-form least squares
  2. holds (A)       -> payload / gravity consistency check
  3. steps + chirps  -> armature, frictionloss, delay       sim replay, least_squares
  4. B + C + D       -> all four per-joint params, +-30% bounds
  5. validation (E)  -> metrics vs the real arm, fitted and nominal model
Writes <out-dir>/params.json, report.md, validation.png.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_model import build_arm_model, arm_ids, flange_gravity_per_kg, set_joint_params, nominal_params  # noqa: E402
from schedule import build_schedule, SETTLE, JOINTS                                                      # noqa: E402
from urgantry_sim.ur_controller import URArmController                                                   # noqa: E402

DT = 0.002
DELAYS = (0, 1, 2, 3, 4)
SUB = 4               # compare every 4th sim step (8 ms)
F_SCALE = 0.003       # rad (0.17 deg): robust-loss knee


# ----------------------------------------------------------------------- log
class Log:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.side = self.meta["arm"]
        for k in ("t", "seg", "q_cmd", "q_servo", "q", "dq", "tau_cmd"):
            setattr(self, k, z[k])
        self.kp, self.kd, self.tau_max = (np.array(self.meta[k]) for k in ("kp", "kd", "tau_max"))
        m = self.meta
        self.segs = build_schedule(np.array(m["start_pose"]), [np.array(o) for o in m["pose_offsets"]],
                                   joints=m.get("joints", range(6)), tests=m["tests"],
                                   scale=m.get("scale", 1.0), seed=m.get("seed", 0))
        names = [s["name"] for s in m["segments"]]
        assert names == [s.name for s in self.segs], "schedule in log does not match build_schedule()"
        self.n_seg = len(self.segs)
        # The replay steps the sim controller every DT = 2 ms, so the recording
        # must come from a 500 Hz loop (record_real.py checks this before moving).
        dts = np.diff(self.t)
        self.loop_median_ms = float(np.median(dts) * 1e3)
        self.loop_late_frac = float(np.mean(dts > 1.25 * DT))
        self.loop_warning = ""
        if abs(self.loop_median_ms - DT * 1e3) > 0.1 or self.loop_late_frac > 0.02:
            self.loop_warning = (f"WARNING: logged loop period median {self.loop_median_ms:.2f} ms, "
                                 f"{self.loop_late_frac * 100:.1f}% of ticks > {1.25 * DT * 1e3:.1f} ms; "
                                 f"the replay assumes a 2 ms loop, so armature/delay will absorb the mismatch.")
            print(self.loop_warning)

    def idx(self, i):
        k = np.flatnonzero(self.seg == i)
        return (k[0], k[-1] + 1) if len(k) else None

    def windows(self, test, joint=None, skip_smallest_step=False):
        """Segments of a test as (segment index, k0, k1). skip_smallest_step drops
        the smallest B steps: they sit at the stiction breakaway threshold, where
        whether the joint breaks loose is noise-driven (on a real arm too), and
        they swamp the replay cost."""
        smallest = min((s.params["size"] for s in self.segs if s.test == "B"), default=None)
        out = []
        for i, s in enumerate(self.segs):
            if skip_smallest_step and s.test == "B" and np.isclose(s.params["size"], smallest):
                continue
            if s.test == test and (joint is None or s.joint == joint):
                w = self.idx(i)
                if w and w[1] - w[0] > 50:
                    out.append((i, *w))
        return out


# ----------------------------------------------------------------- replay sim
_W = {}   # per-process cache: model, data, log, prepared windows


def _init_worker(log_path):
    log = Log(log_path)
    m = build_arm_model(log.side)
    _W.update(log=log, m=m, d=mujoco.MjData(m), ids=arm_ids(m, log.side), prep={})


def _prepare(k0, k1):
    key = (k0, k1)
    if key not in _W["prep"]:
        log = _W["log"]
        t = log.t[k0:k1]
        grid = np.arange(t[0], t[-1], DT)
        qs = np.stack([np.interp(grid, t, log.q_servo[k0:k1, j]) for j in range(6)], 1)
        qr = np.stack([np.interp(grid, t, log.q[k0:k1, j]) for j in range(6)], 1)
        _W["prep"][key] = (grid, qs, qr, log.q[k0].copy(), log.dq[k0].copy())
    return _W["prep"][key]


def simulate(p, k0, k1):
    """Replay the logged servo target of [k0, k1) through the sim follower with
    parameters p; returns (q_sim, q_real) on the 2 ms grid."""
    log, m, d = _W["log"], _W["m"], _W["d"]
    side = log.side
    dof, qadr = _W["ids"]
    grid, qs, qr, q0, dq0 = _prepare(k0, k1)
    set_joint_params(m, side, p["armature"], p["frictionloss"], p["fv_res"])
    fl = np.maximum(np.asarray(p["frictionloss"]), 1e-6)
    c = np.clip(1.0 - np.asarray(p["fc_res"]) / fl, -1.0, 1.0)
    ctrl = URArmController(m, sides=(side,), kp=log.kp, kd=log.kd, tau_max=log.tau_max,
                           coulomb_comp_scale=c, viscous_comp_scale=np.zeros(6),
                           delay_steps=int(p["delay_steps"]))
    mujoco.mj_resetData(m, d)
    d.qpos[qadr], d.qvel[dof] = q0, dq0
    mujoco.mj_forward(m, d)
    ctrl.reset(d)
    pay = float(p["payload_mass"])
    out = np.empty_like(qs)
    for n in range(len(grid)):
        out[n] = d.qpos[qadr]          # state at grid[n], like the logged q at that tick
        ctrl.set_servo_target(side, qs[n])
        mujoco.mj_step1(m, d)
        if pay != 0.0:
            d.qfrc_applied[dof] = -pay * flange_gravity_per_kg(m, d, side, dof)
        ctrl.apply(m, d)
        mujoco.mj_step2(m, d)
    return out, qr


def _residual(x, names, j, base, wins):
    p = _set(base, names, j, x)
    r = []
    for (_, k0, k1) in wins:
        qsim, qreal = simulate(p, k0, k1)
        r.append((qsim[::SUB, j] - qreal[::SUB, j]))
    return np.concatenate(r)


def _set(base, names, j, x):
    p = {k: (list(v) if isinstance(v, list) else v) for k, v in base.items()}
    for name, val in zip(names, x):
        if name in ("delay_steps", "payload_mass"):
            p[name] = val
        else:
            p[name][j] = float(val)
    return p


def robust_cost(r):
    """Mean soft-L1 loss: quadratic below F_SCALE, linear above, so a single
    stick/slip mismatch (a breakaway right at the threshold) can't dominate."""
    z = (r / F_SCALE) ** 2
    return float(np.mean(2.0 * (np.sqrt(1.0 + z) - 1.0)) * F_SCALE ** 2)


def _fit_joint(args):
    """Robust least_squares for one joint's smooth parameters `names`."""
    j, names, base, tests, x0, lb, ub = args
    log = _W["log"]
    wins = [w for t in tests for w in log.windows(t, j, skip_smallest_step=True)]
    if not wins:
        return j, base["delay_steps"], None, np.inf
    res = least_squares(_residual, x0, bounds=(lb, ub), args=(names, j, base, wins),
                        x_scale=np.maximum(np.abs(x0), 1e-3), diff_step=0.03, max_nfev=60,
                        loss="soft_l1", f_scale=F_SCALE)
    return j, base["delay_steps"], res.x.tolist(), robust_cost(res.fun)


def _fit_armature_stiction(args):
    """Step 3 for one joint and one delay: static friction makes the cost
    non-smooth, so a coarse grid over frictionloss, then Nelder-Mead over
    (log armature, log frictionloss), all on the robust cost."""
    from scipy.optimize import minimize
    j, base, fl_lo, fl_hi, a_nom = args[:5]
    seed = args[5] if len(args) > 5 else None     # (armature, frictionloss) to start from
    log = _W["log"]
    wins = [w for t in ("B", "D") for w in log.windows(t, j, skip_smallest_step=True)]
    names = ["armature", "frictionloss"]

    def cost(lx):
        a, fl = np.exp(lx)
        a = float(np.clip(a, 0.3 * a_nom, 3.0 * a_nom))
        fl = float(np.clip(fl, fl_lo, fl_hi))
        return robust_cost(_residual([a, fl], names, j, base, wins))

    if seed is None:
        grid = np.geomspace(fl_lo, fl_hi, 8)
        costs = [cost(np.log([a_nom, g])) for g in grid]
        x0 = np.log([a_nom, grid[int(np.argmin(costs))]])
    else:
        x0 = np.log(seed)
    res = minimize(cost, x0, method="Nelder-Mead",
                   options=dict(xatol=0.01, fatol=1e-10, maxfev=50, initial_simplex=[
                       x0, x0 + [0.25, 0.0], x0 + [0.0, 0.25]]))
    a, fl = np.exp(res.x)
    return j, base["delay_steps"], [float(np.clip(a, 0.3 * a_nom, 3.0 * a_nom)),
                                    float(np.clip(fl, fl_lo, fl_hi))], float(res.fun)


# ------------------------------------------------------------------ steps 1-2
def fit_sweeps(log, m, d, dof, qadr):
    """Step 1: tau_cmd_j = fc_res_j sign(v) + fv_res_j v + payload G_j(q) on the
    constant-velocity legs of the sweeps (zero acceleration)."""
    rows, rhs, cols = [], [], 12 + 1
    for j in range(6):
        for (i, k0, k1) in log.windows("C", j):
            seg = log.segs[i]
            v, a = seg.params["speed"], seg.params["amp"]
            tl = log.t[k0:k1] - log.t[k0]
            s = (tl - SETTLE) * v
            leg_start = np.select([s < 0, s < a, s < 3 * a, s < 4 * a], [np.nan, 0.0, a, 3 * a], np.nan)
            leg_end = np.select([s < a, s < 3 * a, s < 4 * a], [a, 3 * a, 4 * a], np.nan)
            vel = np.select([s < 0, s < a, s < 3 * a, s < 4 * a], [0.0, v, -v, v], 0.0)
            t_in_leg = (s - leg_start) / v
            t_left = (leg_end - s) / v
            dq = log.dq[k0:k1, j]
            ok = (t_in_leg > 0.8) & (t_left > 0.05) & (np.abs(dq - vel) < 0.5 * v) & (vel != 0)
            k = np.flatnonzero(ok)
            k = k[:: max(1, len(k) // 300)]
            for kk in k:
                q = log.q[k0 + kk]
                d.qpos[qadr] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                g = flange_gravity_per_kg(m, d, log.side, dof)
                row = np.zeros(cols)
                row[j] = np.sign(vel[kk])
                row[6 + j] = vel[kk]
                row[12] = g[j]
                rows.append(row)
                rhs.append(log.tau_cmd[k0 + kk, j])
    A, b = np.array(rows), np.array(rhs)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = b - A @ x
    return dict(fc_res=x[:6].tolist(), fv_res=x[6:12].tolist(), payload_mass=float(x[12]),
                rms_residual=float(np.sqrt(np.mean(resid ** 2))), n=len(b))


def stall_torques(log, m, d, dof, qadr, payload):
    """Per joint, the largest |PD torque - payload gravity| at which a step came to
    rest short of its target: a lower bound on the static friction."""
    from schedule import STEP_DWELL
    out = np.zeros(6)
    for j in range(6):
        for (i, k0, k1) in log.windows("B", j):
            tl = log.t[k0:k1] - log.t[k0]
            for q in range(4):
                end = SETTLE + (q + 1) * STEP_DWELL
                k = np.flatnonzero((tl > end - 0.3) & (tl < end)) + k0
                if len(k) < 10 or np.abs(log.dq[k, j]).max() > 0.01:
                    continue
                d.qpos[qadr] = log.q[k].mean(0)
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                g = flange_gravity_per_kg(m, d, log.side, dof)[j]
                out[j] = max(out[j], abs(log.kp[j] * (log.q_servo[k, j] - log.q[k, j]).mean() - payload * g))
    return out


def check_holds(log, m, d, dof, qadr, payload):
    """Step 2: mean PD torque over the last 3 s of each hold vs payload * G(q)."""
    out, A, b = [], [], []
    for (i, k0, k1) in log.windows("A"):
        k = np.flatnonzero(log.t[k0:k1] > log.t[k1 - 1] - 3.0) + k0
        tau = log.tau_cmd[k].mean(0)
        d.qpos[qadr] = log.q[k].mean(0)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        g = flange_gravity_per_kg(m, d, log.side, dof)
        out.append(dict(segment=log.segs[i].name, tau_pd=tau.round(3).tolist(),
                        predicted=(payload * g).round(3).tolist()))
        A.append(g[1:4]); b.append(tau[1:4])
    m_hold = float(np.linalg.lstsq(np.concatenate(A)[:, None], np.concatenate(b), rcond=None)[0][0]) if A else None
    return out, m_hold


# ------------------------------------------------------------------- step 5
def step_metrics(t, q, q0, size):
    """Rise time 10-90 %, overshoot, final error of the first (+size) step."""
    y = (q - q0) / size
    def first(cond):
        k = np.flatnonzero(cond)
        return t[k[0]] - t[0] if len(k) else np.nan
    return dict(rise=first(y >= 0.9) - first(y >= 0.1), overshoot=max(0.0, y.max() - 1.0),
                final_err_deg=float(np.degrees((y[-1] - 1.0) * size)))


def validate(log, p, label):
    m, d = _W["m"], _W["d"]
    side = log.side
    dof, qadr = _W["ids"]
    res = {"label": label, "E": [], "steps": []}
    traces = {}
    site = m.site(f"{side}_attachment_site").id
    for (i, k0, k1) in log.windows("E"):
        qsim, qreal = simulate(p, k0, k1)
        grid, qs, _, _, _ = _prepare(k0, k1)
        err = np.degrees(qsim - qreal)
        track = np.degrees(qs - qreal)
        ee = []
        for qq in (qsim, qreal):
            pos = []
            for n in range(0, len(qq), 10):
                d.qpos[qadr] = qq[n]
                mujoco.mj_kinematics(m, d)
                pos.append(d.site_xpos[site].copy())
            ee.append(np.array(pos))
        ee_err = np.linalg.norm(ee[0] - ee[1], axis=1) * 1000
        res["E"].append(dict(segment=log.segs[i].name,
                             rms_sim_minus_real_deg=np.sqrt((err ** 2).mean(0)).round(4).tolist(),
                             max_sim_minus_real_deg=np.abs(err).max(0).round(4).tolist(),
                             rms_real_tracking_deg=np.sqrt((track ** 2).mean(0)).round(4).tolist(),
                             ee_rms_mm=float(np.sqrt((ee_err ** 2).mean())), ee_max_mm=float(ee_err.max())))
        traces[log.segs[i].name] = (grid - grid[0], qs, qreal, qsim)
    for j in range(6):
        for (i, k0, k1) in log.windows("B", j):
            seg = log.segs[i]
            if seg.pose != 0 or abs(seg.params["size"] - max(s.params.get("size", 0) for s in log.segs
                                                             if s.test == "B")) > 1e-9:
                continue
            qsim, qreal = simulate(p, k0, k1)
            grid = _prepare(k0, k1)[0] - log.t[k0]
            win = (grid >= SETTLE) & (grid < SETTLE + 2.0)
            size = seg.params["size"]
            res["steps"].append(dict(joint=JOINTS[j],
                                     real=step_metrics(grid[win], qreal[win, j], qreal[win][0, j], size),
                                     sim=step_metrics(grid[win], qsim[win, j], qsim[win][0, j], size)))
    return res, traces


# --------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-refine", action="store_true")
    a = ap.parse_args(argv)
    out = a.out_dir or Path("sysid_results") / a.log.stem
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    _init_worker(str(a.log))
    log, m, d = _W["log"], _W["m"], _W["d"]
    dof, qadr = _W["ids"]
    nom = nominal_params(log.side)
    report = [f"# Sysid fit: {a.log.name} ({log.side} arm)", "",
              f"Loop: median period {log.loop_median_ms:.2f} ms, "
              f"{log.loop_late_frac * 100:.1f}% ticks late. {log.loop_warning}", ""]
    if log.meta.get("aborted"):
        report.append(f"**Log was aborted:** {log.meta.get('abort_reason')}\n")
    rob = log.meta.get("robot", {})
    pl = rob.get("payload_mass", rob.get("getPayload"))
    if not isinstance(pl, (int, float)) or not 0.0 <= pl <= 20.0:
        pl = f"unreadable ({pl}); the operator confirmed it on the pendant"
    report.append(f"Pendant payload in log: {pl}")

    # 1. sweeps
    s1 = fit_sweeps(log, m, d, dof, qadr)
    print(f"[1] sweeps: fc_res={np.round(s1['fc_res'], 2)} fv_res={np.round(s1['fv_res'], 2)} "
          f"payload={s1['payload_mass']:.3f} kg (rms resid {s1['rms_residual']:.3f} N m, n={s1['n']})")
    # 2. holds
    holds, m_hold = check_holds(log, m, d, dof, qadr, s1["payload_mass"])
    print(f"[2] holds: payload from holds = {m_hold:.3f} kg (stiction-limited; sweeps value is used)"
          if m_hold is not None else "[2] no holds")

    base = dict(armature=list(nom["armature"]),
                frictionloss=[max(f, 1.5 * abs(r)) for f, r in zip(nom["frictionloss"], s1["fc_res"])],
                fc_res=[max(r, 0.0) for r in s1["fc_res"]], fv_res=[max(v, 0.0) for v in s1["fv_res"]],
                delay_steps=0, payload_mass=s1["payload_mass"])

    # 3. armature + static friction per joint, for each delay; pick the best delay
    stall = stall_torques(log, m, d, dof, qadr, s1["payload_mass"])
    print(f"    stall |PD torque| (lower bound on static friction): {np.round(stall, 2)}")
    jobs = []
    for dly in DELAYS:
        b = dict(base, delay_steps=dly)
        for j in range(6):
            fl_lo = max(1.02 * b["fc_res"][j], stall[j], 0.05)
            fl_hi = max(4.0 * nom["frictionloss"][j], 2.0 * fl_lo)
            jobs.append((j, b, fl_lo, fl_hi, nom["armature"][j]))
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(str(a.log),)) as ex:
        r3 = list(ex.map(_fit_armature_stiction, jobs))
        # Pass 2: a joint can land in a poor local minimum at some delays, which
        # then decides the delay. Re-seed every (joint, delay) from that joint's
        # best parameters over all delays.
        best_x = {}
        for (j, dd, x, c) in r3:
            if j not in best_x or c < best_x[j][1]:
                best_x[j] = (x, c)
        jobs2 = [job + (best_x[job[0]][0],) for job in jobs]
        r3b = list(ex.map(_fit_armature_stiction, jobs2))
    r3 = [min(a_, b_, key=lambda r: r[3]) for a_, b_ in zip(r3, r3b)]
    per_joint = {dly: [round(c * 1e6, 4) for (j, dd, x, c) in r3 if dd == dly] for dly in DELAYS}
    print(f"    per-joint cost x1e6 by delay: {per_joint}")
    cost = {dly: sum(c for (j, dd, x, c) in r3 if dd == dly) for dly in DELAYS}
    best = min(cost, key=cost.get)
    p3 = dict(base, delay_steps=best)
    for (j, dd, x, c) in r3:
        if dd == best and x is not None:
            p3["armature"][j], p3["frictionloss"][j] = x
    print(f"[3] delay costs {({k: round(v * 1e6, 3) for k, v in cost.items()})} -> delay {best} steps; "
          f"armature={np.round(p3['armature'], 3)} frictionloss={np.round(p3['frictionloss'], 2)}")

    # 4. joint refinement, +-30 %
    p4 = p3
    if not a.skip_refine:
        # frictionloss stays from step 3 (non-smooth); refine the smooth ones together
        names = ["armature", "fc_res", "fv_res"]
        jobs = []
        for j in range(6):
            x0 = [p3[n][j] for n in names]
            lb = [0.7 * x0[0], max(0.7 * x0[1] - 0.2, 0.0), max(0.7 * x0[2] - 0.2, 0.0)]
            ub = [1.3 * x0[0], min(1.3 * x0[1] + 0.2, 0.999 * p3["frictionloss"][j]), 1.3 * x0[2] + 0.2]
            lb = [min(l, 0.99 * u) for l, u in zip(lb, ub)]
            x0 = np.clip(x0, lb, ub).tolist()
            jobs.append((j, names, p3, ("B", "C", "D"), x0, lb, ub))
        with ProcessPoolExecutor(min(a.workers, 6), initializer=_init_worker, initargs=(str(a.log),)) as ex:
            r4 = list(ex.map(_fit_joint, jobs))
        p4 = {k: (list(v) if isinstance(v, list) else v) for k, v in p3.items()}
        for (j, dd, x, c) in r4:
            if x is not None:
                for n, v in zip(names, x):
                    p4[n][j] = v
        hit = [JOINTS[j] for (j, dd, x, c) in r4 if x is not None and
               any(np.isclose(v, lo) or np.isclose(v, hi) for v, lo, hi in zip(x, jobs[j][5], jobs[j][6]))]
        print(f"[4] refined; parameters at a +-30 % bound for: {hit or 'none'}")
    p4["frictionloss"] = [max(f, r + 1e-3) for f, r in zip(p4["frictionloss"], p4["fc_res"])]

    # 5. validation
    nominal_p = dict(armature=nom["armature"], frictionloss=nom["frictionloss"], fc_res=[0.0] * 6,
                     fv_res=[0.0] * 6, delay_steps=0, payload_mass=0.0)
    # the nominal model = today's sim: plant damping nominal, UR cancels all of it
    v_fit, traces_fit = validate(log, p4, "fitted")
    set_nominal = dict(nominal_p, fv_res=[0.0] * 6)
    v_nom, traces_nom = validate(log, set_nominal, "nominal (current sim)")

    params = dict(
        arm=log.side, source_log=str(a.log), synthetic=log.meta.get("synthetic", False),
        armature=np.round(p4["armature"], 4).tolist(),
        frictionloss=np.round(p4["frictionloss"], 4).tolist(),
        damping=np.round(p4["fv_res"], 4).tolist(),
        coulomb_comp_scale=np.round(1 - np.array(p4["fc_res"]) / np.array(p4["frictionloss"]), 4).tolist(),
        viscous_comp_scale=[0.0] * 6,
        delay_steps=int(p4["delay_steps"]), payload_mass=round(float(p4["payload_mass"]), 4),
        fc_res=np.round(p4["fc_res"], 4).tolist(),
        steps={"1_sweeps": s1, "2_holds": dict(holds=holds, payload_from_holds=m_hold),
               "3": dict(delay_costs=cost, per_joint_costs=per_joint, best_delay=best, armature=p3["armature"],
                         frictionloss=p3["frictionloss"])},
        validation=dict(fitted=v_fit, nominal=v_nom))
    (out / "params.json").write_text(json.dumps(params, indent=1, default=float))

    report += ["", "## Fitted parameters", "",
               "| joint | armature | frictionloss (static) | fc_res (moving) | UR cancels | damping (residual viscous) |",
               "|---|---|---|---|---|---|"]
    for j in range(6):
        report.append(f"| {JOINTS[j]} | {params['armature'][j]:.3f} | {params['frictionloss'][j]:.2f} | "
                      f"{params['fc_res'][j]:.2f} | {params['coulomb_comp_scale'][j] * 100:.0f} % | "
                      f"{params['damping'][j]:.2f} |")
    report += ["", f"delay_steps = {params['delay_steps']} (x 2 ms), payload residual = "
               f"{params['payload_mass']:.3f} kg (holds say {m_hold:.3f} kg)" if m_hold is not None else "", ""]
    if log.meta.get("synthetic"):
        tr = log.meta["truth"]
        report += ["## Truth (synthetic log)", "", "| joint | armature | frictionloss | fc_res | damping (res.) |",
                   "|---|---|---|---|---|"]
        for j in range(6):
            report.append(f"| {JOINTS[j]} | {tr['armature'][j]:.3f} | {tr['frictionloss'][j]:.2f} | "
                          f"{(1 - tr['coulomb_comp'][j]) * tr['frictionloss'][j]:.2f} | "
                          f"{(1 - tr['viscous_comp'][j]) * tr['damping'][j]:.2f} |")
        report += ["", f"delay_steps = {tr['delay_steps']}, payload = {tr['payload_mass']} kg", ""]
    report += ["## Validation on held-out test E", ""]
    for v in (v_nom, v_fit):
        report.append(f"**{v['label']}**")
        for e in v["E"]:
            report.append(f"- {e['segment']}: RMS(sim - real) deg {e['rms_sim_minus_real_deg']}, "
                          f"max {e['max_sim_minus_real_deg']}; real tracking RMS {e['rms_real_tracking_deg']}; "
                          f"flange path RMS {e['ee_rms_mm']:.2f} mm, max {e['ee_max_mm']:.2f} mm")
        report.append("")
    report += ["## Step response, largest step at pose 0 (rise 10-90 % s / overshoot / final error deg)", "",
               "| joint | real | fitted sim | nominal sim |", "|---|---|---|---|"]
    fmt = lambda s: f"{s['rise']:.3f} / {s['overshoot']:.3f} / {s['final_err_deg']:+.3f}"
    for sf, sn in zip(v_fit["steps"], v_nom["steps"]):
        report.append(f"| {sf['joint']} | {fmt(sf['real'])} | {fmt(sf['sim'])} | {fmt(sn['sim'])} |")
    report.append(f"\nfit time {time.time() - t_start:.0f} s")
    (out / "report.md").write_text("\n".join(report))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        name = next(iter(traces_fit))
        tg, qs, qr, qf = traces_fit[name]
        qn = traces_nom[name][3]
        fig, ax = plt.subplots(6, 1, figsize=(13, 12), sharex=True)
        for j in range(6):
            ax[j].plot(tg, np.degrees(qs[:, j] - qs[0, j]), "k:", lw=0.8, label="servo target")
            ax[j].plot(tg, np.degrees(qr[:, j] - qs[0, j]), "k", lw=1.2, label="real")
            ax[j].plot(tg, np.degrees(qf[:, j] - qs[0, j]), "C1", lw=1, label="fitted sim")
            ax[j].plot(tg, np.degrees(qn[:, j] - qs[0, j]), "C0", lw=0.8, alpha=0.7, label="nominal sim")
            ax[j].set_ylabel(f"{JOINTS[j]}\n[deg]", fontsize=8)
        ax[0].legend(ncol=4, fontsize=8)
        ax[-1].set_xlabel("t [s]")
        fig.suptitle(f"{a.log.name}: held-out {name}")
        fig.tight_layout()
        fig.savefig(out / "validation.png", dpi=110)
    except ImportError:
        pass
    print(f"[5] wrote {out}/params.json, report.md ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
