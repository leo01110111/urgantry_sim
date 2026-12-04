# UR7e sim-to-real: progress report

*Updated 2026-12-03. Right arm only. One real recording so far.*

## Where the gap stands

**The gap has been measured on the real arm for the first time, but only in part.** It was measured on the right arm, for 4 of 6 joints, at half amplitude and one pose. There is no held-out test yet, so every real-arm number below is **in-sample**.

| | Status |
|---|---|
| Sim controller = real follower loop | Done |
| Real loop runs at 500 Hz | Measured: median 2.000 ms |
| Fitter recovers known parameters | Synthetic data only |
| Real right arm, base to wrist_1 | Fitted, in-sample |
| Real right arm, wrist_2 and wrist_3 | No valid data |
| Real left arm | Not recorded |
| Held-out validation on real data | Not done |
| Fitted values written into the sim | **No**, the sim still uses the published values |

**The main finding is that the real arm moves much less than the sim predicted.** The current sim assumes UR's built-in friction compensation (`directTorque(..., friction_comp=True)`) cancels all joint friction. On the real arm it cancels only **4–21 %**. With the follower's PD gains (kp 80–385), that leftover friction is large:
- **Steps:** on a 2.9° step, the real joints stop **0.2–1.3° short**.
- **Chirps** (frequency sweeps): the real joint covers only **44–59 %** of the target's peak-to-peak swing.
- **The sim before the fit** overshoots instead.

Sim-minus-real tracking error, RMS in degrees, over all of that joint's steps, sweeps and chirps (test segments B, C and D) at pose 0:

| joint | sim before fit | sim after fit | real arm vs its own target |
|---|---|---|---|
| shoulder_pan | 0.71 | **0.064** | 1.17 |
| shoulder_lift | 1.15 | **0.159** | 1.63 |
| elbow | 1.61 | **0.181** | 1.79 |
| wrist_1 | 0.94 | **0.254** | 1.07 |

These are in-sample numbers: the fit used these same segments, so they show the model *can* match the arm, not that it *predicts* it. Source: [`validation_stats.json`](validation_stats.json), computed by [`scripts/plots.py`](scripts/plots.py) from the fit in [`fit_right_20261129_203105_0-260s/`](fit_right_20261129_203105_0-260s/report.md).

### Real arm vs sim, before and after the fit

The orange ghost is the real arm's recorded joint angles. The grey arm is the sim replaying the same targets through the same follower loop.

**Before the fit** (published friction, UR cancels all of it). The sim overshoots, and the real arm barely moves:

![Shoulder_lift chirp, sim before fit vs real arm](media/playback_shoulder_lift_nominal.gif)

**After the fit**, the same segment (in-sample):

![Shoulder_lift chirp, fitted sim vs real arm](media/playback_shoulder_lift_fitted.gif)

The chirps for the three big joints:

![Chirps, real vs sim before and after fit](media/chirps_real_vs_sim.gif)

The largest step at pose 0. The real arm (black) stalls short of the target, and the fitted sim (dashed) follows it:

![Step responses](media/steps_real_vs_sim.png)

## What the fit says

The fit ran on the right arm, using the first 260 s of `sysid_logs/right_20261129_203105.npz` (half amplitude, pose 0, pendant payload 0 kg). The full output is in [`fit_right_20261129_203105_0-260s/report.md`](fit_right_20261129_203105_0-260s/report.md).

**Friction** (N·m). "Published" is the Gnad et al. 2026 UR5e average, which is what the sim uses now.

| joint | published | fitted static | left while moving | UR cancels |
|---|---|---|---|---|
| shoulder_pan | 8.58 | 7.14 | 6.34 | 11 % |
| shoulder_lift | 12.94 | 6.86 | 5.41 | 21 % |
| elbow | 9.56 | 7.04 | 6.68 | 5 % |
| wrist_1 | 2.24 | 1.85 | 1.78 | 4 % |

The constant-speed sweeps (test C) measure this directly, with no simulation. At constant speed the PD torque equals the friction the UR didn't cancel:

![PD torque vs joint speed in the sweeps](media/friction_sweeps_real.png)

**Armature** (kg·m²). Published values: 1.915 for the big joints, 0.212 for the wrists.

| joint | fitted | trust |
|---|---|---|
| shoulder_pan | 1.43 | low: at the −30 % refit bound |
| shoulder_lift | 2.47 | low: at the −30 % refit bound |
| elbow | 1.60 | moderate |
| wrist_1 | 0.050 | low: at the bottom of the search range |

With this much friction, the half-amplitude motions say little about inertia, so treat the armature values as unidentified.

**Other fitted values:**
- **Delay:** 4 steps (8 ms). This is the edge of the search grid, and the cost changes only 2 % from 0 to 4 steps. **Not identified.**
- **Viscous friction:** the sweep fit gives a *negative* slope on shoulder_pan and shoulder_lift (−7.7 and −16.9 N·m·s/rad). The fitter clips these to 0. Torque that falls as speed rises suggests a Stribeck effect, or UR compensation that grows with speed. The current model can't represent either.
- **Payload residual:** −0.32 kg from the sweeps and −1.10 kg from the holds, on a bare arm with 0 kg set on the pendant. Either UR's internal gravity model differs from ours, or stiction biases the holds. **Unresolved.**

## Data problem found while writing this report

**The receive stream froze at t = 261 s and never recovered.** The run aborted at 493 s, and until now the freeze was thought to be a short drop just before the abort. In fact the UR controller clock in the log stops at 261.07 s. From then on, `q`, `dq` and the motor currents are bit-identical for 232 s (116k ticks). Meanwhile the PC loop kept reporting "500 Hz, 0 % late", so the loop-timing check could not see it.

![Controller clock vs PC clock](media/stream_freeze.png)

Consequences:
- Everything after 261 s is invalid. That includes **test E (held-out validation)**, all **wrist_2/wrist_3** data, and all but the slowest wrist_1 sweep. The fit above therefore uses 0–260 s only, with [`scripts/truncate_log.py`](scripts/truncate_log.py).
- A fit of the untruncated log looks plausible but is garbage. It pins the wrist armature to its lower bound, and its "validation" runs on frozen data. Don't use it.
- `record_real.py` needs a stale-state guard, for example aborting if the controller clock (`ctrl_time`) doesn't advance for about 20 ms. The sysid session is adding one; it is not on `dev` yet.
- The likely cause is the right arm's network link: a USB adapter that negotiated 100 Mb/s half duplex and dropped when the left arm's cable was plugged in.

Before the freeze the loop was clean: median 2.000 ms, p99 2.010 ms, 0.005 % of ticks over 2.5 ms.

![Loop period histogram](media/loop_timing_real.png)

## Method

The idea: copy the real controller into the sim exactly, so only unknown physics is left. Then measure that physics on the real arm one piece at a time, and check the result on data the fit never saw. The full procedure is in [`docs/tuning_procedure.md`](../tuning_procedure.md).

### Explainer video (3:18, narrated)

▶ **[Watch the explainer: plays in the browser, with sound](https://cdn.jsdelivr.net/gh/leo01110111/urgantry_sim@3b7e8e57f56a122359c9b42c349526d45ba426e9/docs/sim_to_real/media/ur7e_tuning_explainer.mp4)** (13.7 MB)

Silent previews (tap one to open the video):

[![Explainer scene 2: the real arm's control loop](media/explainer_s02_loop.gif)](https://cdn.jsdelivr.net/gh/leo01110111/urgantry_sim@3b7e8e57f56a122359c9b42c349526d45ba426e9/docs/sim_to_real/media/ur7e_tuning_explainer.mp4)

[![Explainer scene 6: the friction fit](media/explainer_s06_friction.gif)](https://cdn.jsdelivr.net/gh/leo01110111/urgantry_sim@3b7e8e57f56a122359c9b42c349526d45ba426e9/docs/sim_to_real/media/ur7e_tuning_explainer.mp4)

GitHub won't play an MP4 from a repo file in the page. The video link goes through jsDelivr's mirror of this public repo, which serves the file as `video/mp4`. The same file is in the repo: [`media/ur7e_tuning_explainer.mp4`](media/ur7e_tuning_explainer.mp4). On GitHub that page shows "View raw", which downloads the file. Some curves in scene 7 are illustrative: they're drawn with an exaggerated delay so the lag is visible.

### The steps

1. **Sim controller = real follower.** `urgantry_sim/ur_controller.py` runs the same 500 Hz loop as the real FACTR follower:
   - target rate-limited to 0.5 rad/s;
   - `tau = clip(kp·e − kd·q̇)`, with kp = [385, 200, 200, 80, 50, 96], kd = [55, 30, 30, 9, 7, 7] and τmax = [50, 50, 30, 12, 12, 12] N·m;
   - UR's gravity and friction compensation modelled on top.

   The gains are copied, not fitted.
2. **Record** (`sysid/record_real.py`), on the bare arm with 0 kg payload, using the same loop:
   - A: holds;
   - B: steps of 0.01–0.05 rad;
   - C: constant-speed sweeps;
   - D: chirps;
   - E: held-out multi-joint motion.

   Each test runs at two poses. A sim collision check (`sysid/sim_check.py`) runs before any motion. A 3 s preflight refuses to record if the loop isn't at 500 Hz.
3. **Fit** (`sysid/fit.py`), in a fixed order:
   1. friction from the sweeps (closed-form least squares);
   2. payload consistency from the holds;
   3. armature, static friction and delay by replaying the logged targets through the sim, with the gains locked;
   4. a joint refit within ±30 %.
4. **Validate** on test E, which the fit never sees.
5. **Write back** with `urgantry_sim/arm_params.py` (`load_fitted`, `apply_to_model`, `controller_kwargs`).

### The fitter on synthetic data

A log was generated from a deliberately wrong sim, with known parameters, and then fitted. Source: [`fit_synth_left_report.md`](fit_synth_left_report.md).
- **Armature:** within about 3 % on 5 joints; shoulder_lift was 11 % high (2.77 vs 2.49).
- **Friction:** within 2–7 %.
- **Payload:** 0.206 kg recovered (true 0.2).
- **Delay:** 3 steps recovered (true 2).
- **Held-out test E:** 0.002–0.065° RMS sim-minus-"real", against 0.27–2.43° with the nominal model.

![Synthetic validation](media/synthetic_validation.png)

This validates the fitter's code. It says nothing about the real arm, which has effects the synthetic model doesn't (see the negative viscous slope above).

## What changed in the sim (on `dev`)

- **Link inertials** (`ca10743`): UR's measured masses, centres of mass and inertias, converted into MuJoCo frames. Gravity torque at the elbow, with the arm straight out, went from −14.48 to −18.44 N·m, matching UR's own model. Arm mass went from 17.00 to 17.70 kg.
- **Armature** (`ca10743`): from 0.1 to 1.915 on the big joints and 0.212 on the wrists (UR rotor inertia × 101²).
- **Friction** (`ca10743`): published UR5e friction, from Gnad et al. 2026, Table 3, averaged over two robots.
- **Follower controller** (`3f71bc7`, `e8ca04d`): torque-motor actuators driven by `ur_controller.py`. UR5e was renamed to UR7e.
- **Sysid tooling** (`3f71bc7`): `sysid/`, `scripts/setup_env.sh` (Python 3.12, `ur_rtde` 1.6.3), and the tuning procedure.
- **Right base** (`3f71bc7`): turned −90° about its own axis to match the real mounting. The user confirmed it against the real arm ([image](../../media/initial_pose_sim.png)). `RIGHT_HOME_POSE` pan was shifted by +90°, so the hand lands in the same place as before.

The real-arm fit in this report is **not** applied to the model.

## What's left

1. **Fix the right arm's network link** (USB adapter at 100 Mb/s half duplex), and add the stale-state guard to the recorder.
2. **Re-record the right arm** at full amplitude, both poses, warm, and check that test E is intact.
3. **Run a held-out validation on test E.** Only then quote a sim-to-real error.
4. **Extend the friction model:** the negative viscous slope, and friction that may differ by direction. Then widen the delay grid past 8 ms, or drop delay if it stays flat.
5. **Explain the negative payload residual.** Compare UR's `target_moment` (in the log) with our gravity model.
6. **Record the left arm.** Friction varies by up to about 50 % between units, so the right arm's values can't be reused.
7. **Write the fitted values back** with `arm_params.py`, per arm.

## Caveats

- One recording, one arm, one pose, half amplitude. It was also the warm-up run, so friction may change as the arm warms.
- Every real-arm error number above is in-sample.
- The fit ran with an unchanged `sysid/fit.py`, through a small wrapper ([`scripts/fit_wrap.py`](scripts/fit_wrap.py)) that tolerates joints with no data and the missing test E. The parameters for wrist_2/3 in its `params.json` are placeholders.
- `ur_rtde` 1.6.3 can't reliably read the pendant payload. This run's log reads 0.0 kg, through the separate payload query.
- The earlier smoke test (`right_20261129_200344.npz`) ran with an accidental 1 kg pendant payload and is not used.

## Wuji hand (not yet validated)

The vendored Wuji model was replaced with one built from Wuji's published description (`urgantry_sim/wuji_hand/README_wuji.md`). None of it has been checked against the real hand:
- **Mass:** 527 g in the model (palm 169 g), against a 580 ± 10 g spec.
- **Per joint:** kp 0.18–0.69 N·m/rad, kv 0.008–0.031, armature 5e-4 / 2e-4.
- **Torque limit:** Kt × 1.5 A (MCP Kt ≈ 0.41 N·m/A).
- **Joint friction:** 0, not measured.
- **Gravity sag:** the sim predicts about 0.09 rad with the palm down.

## Reproduce

Run from the repo root on `dev`, with the log in `sysid_logs/` (logs are gitignored):

```bash
.venv/bin/python docs/sim_to_real/scripts/truncate_log.py \
  sysid_logs/right_20261129_203105.npz sysid_logs/right_20261129_203105_valid260.npz 260
.venv/bin/python docs/sim_to_real/scripts/fit_wrap.py \
  sysid_logs/right_20261129_203105_valid260.npz --out-dir sysid_results/right_valid260
MUJOCO_GL=egl .venv/bin/python docs/sim_to_real/scripts/plots.py \
  sysid_results/right_valid260 sysid_logs/right_20261129_203105_valid260.npz
MUJOCO_GL=egl .venv/bin/python docs/sim_to_real/scripts/render_playback.py \
  sysid_results/right_valid260 sysid_logs/right_20261129_203105_valid260.npz \
  p0_j1_chirp 1 docs/sim_to_real/media/playback_shoulder_lift_fitted.gif fitted
```

Sources for the history and the synthetic numbers: the Claude Code sessions that built the sysid tooling (2026-11-29/30).
