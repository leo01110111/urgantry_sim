# Tuning the sim arm to match the real UR7e

Goal: the same stream of joint targets should produce the same joint motion
in the sim as on the real arm. The real arm is driven by the FACTR follower
(`factr_teleop_ur7e`, `factr_teleop_ur7e_rollout.py`), so the sim has to copy
that controller, and then the leftover physics gets fitted from recordings.

## 0. What the real arm actually runs

From `factr_teleop_ur7e` (`_servo_loop`, `pd_joint_torque`, `ur7e_leader_*.yaml`):

| stage | real arm |
|---|---|
| loop rate | 500 Hz servo thread (`servo.command_hz`), absolute `perf_counter` schedule |
| target shaping | servo target steps toward the command at most `max_joint_speed` = 0.5 rad/s per joint; a command older than 0.5 s anchors the target at the measured pose |
| control law | `tau = kp (q_target - q) - kd dq`, no velocity feedforward |
| gains | kp = [385, 200, 200, 80, 50, 96], kd = [55, 30, 30, 9, 7, 7] (same for both arms) |
| torque clip | tau_max = [50, 50, 30, 12, 12, 12] N m |
| sent with | `rtde_c.directTorque(tau, friction_comp=True)` |
| added by the UR controller | gravity + payload compensation (UR's model and the payload set on the pendant), friction compensation (UR's own model) |

### Findings from reading the FACTR code (read-only)

- **Connection**: `RTDEReceiveInterface(ip)` and `RTDEControlInterface(ip,
  frequency, FLAG_USE_EXT_UR_CAP, ur_cap_port)` (left 192.168.1.2 / port 50002,
  right 192.168.2.2 / port 50003, `python_utils/global_configs.py`). The
  ExternalControl URCap program must be started (Play) on the pendant after the
  script starts listening. `setWatchdog(100 Hz)`: if torque commands stop, the
  controller stops the arm. `zeroFtSensor()` at connect.
- **RTDE frequency: FACTR uses 120, sysid uses 500.** FACTR's yaml sets
  `controller.frequency: 120`, a leftover from the Dynamixel-bound servoJ loop
  (commit 407af89). In ur_rtde that value only sets the rate of the control
  interface's status output and initPeriod/waitPeriod. `directTorque` is a
  real-time command that returns right after sending, and the UR-side script
  applies the newest torque every 2 ms. The one risk is the "ready for command"
  check before each send, which reads that status. The new policy rollout will
  call directTorque at 500 Hz, so the recorder does too: `--rtde-frequency 500`
  by default (the e-Series default). It times every read and directTorque call,
  and it runs a 3 s hold **preflight** before any motion. It refuses to record
  if the median loop period is above 2.2 ms (`--max-loop-period-ms`). `fit.py`
  warns if a log's loop was not ~2 ms, because its replay assumes 500 Hz.
- **Startup / shutdown**: refuses to start if any joint is > 0.5 rad from
  `initial_match_joint_pos` (left [1.57, -1.57, 1.57, -1.57, -1.57, -1.57],
  right [-1.57, -1.57, -1.57, -1.57, 1.57, 1.57]); on shutdown sends zero torque,
  `stopScript()`, disconnects. The recorder copies all of this.
- **Gravity compensation inside `directTorque` is still inferred, not
  documented.** ur_rtde's script just calls UR's `direct_torque` (PolyScope
  >= 5.23); nothing local states what it compensates. Evidence: the PD has no
  gravity term and its 50 N m shoulder clip could not hold the ~60 N m gravity
  load otherwise. Test A (holds) checks it directly: without gravity
  compensation the hold errors would be degrees, not hundredths.
- **Gains** were tuned by hand with `utils/tune_ur_pd_gains.py` (live keyboard
  tuner during teleop). The yaml's `torque_ctrl_musings/torque_test.py` is not
  on this machine.
- **Teleop data**: `bc/data_record.py` logs only the topics it is given. The
  datasets recorded so far contain `obs_ur_state` but not
  `/factr_teleop/<arm>/cmd_ur_pos`, so they cannot be replayed. Adding
  `cmd_ur_pos` to `state_topics` in future recordings gives free validation
  data (the command, though not the rate-limited servo target).
- **Environment**: FACTR runs ur-rtde 1.6.3 on Python 3.12. The sysid tools do
  **not** use FACTR at runtime: everything they need (addresses, gains, the PD
  law, connect / watchdog / shutdown) is copied into this repo
  (`sysid/robot_config.yaml`, `sysid/robot.py`, `sysid/follower_loop.py`), and
  they run in this repo's own environment (below), with the same ur-rtde 1.6.3.
- **Start pose**: FACTR's `initial_match_joint_pos` no longer matches the arms'
  configuration and is not used.

Consequence: **the sim's kp/kd are the real kp/kd**, unchanged. The sim also
runs at 500 Hz, so nothing needs rescaling for update rate. What is not known,
and what this procedure fits, is everything the PD cannot see:

| unknown | why it matters | sim parameter (`params.json`) |
|---|---|---|
| static (stiction) friction | deadband: small steps stall short of the target | `frictionloss` |
| friction left while moving, after UR's `friction_comp` | tracking lag and force at speed | `fc_res` (-> `coulomb_comp_scale` = 1 - fc_res / frictionloss), `damping` (residual viscous) |
| reflected rotor inertia | speed and overshoot of the response | `armature` |
| loop delay (state read -> torque acting) | phase lag, ringing | `delay_steps` (x 2 ms) |
| flange mass the UR does not compensate | static sag | `payload_mass` (bare arm: ~0) |

## 1. Sim controller = the follower (done)

`ur_controller.URArmController` reproduces section 0: the follower's kp, kd,
tau_max, the 0.5 rad/s target rate limit, no velocity feedforward, plus
gravity compensation and friction compensation from the measured velocity,
standing in for what the UR adds under `directTorque`. Sysid knobs (all off by
default): `coulomb_comp_scale` / `viscous_comp_scale` (per joint, per arm),
`delay_steps`, `uncompensated_bodies`, and `set_servo_target()` for replay.

## 2. Pre-checks on the real arm

1. **The arms are bare** (no hand, no flange adapter), so the **pendant payload
   must be 0 kg** (Installation > General > Payload). The FACTR code assumes a
   payload is configured ("they are", from the Robotiq days): check it. The
   recorder prints the payload mass and COG it reads from the controller and
   warns if the mass is not ~0. A nonzero setting means the UR compensates a
   mass that is not there, which the fitter would see as a negative payload.
2. Warm up: run the arm for ~10 min before recording. Friction drops as the
   gear grease warms (Gnad et al. preheat for the same reason).
3. Put the arm in a free pose to record around: jog it on the pendant, or use
   `sysid/goto_pose.py` (below). The schedule is centred on wherever the arm is.
4. Clear workspace, e-stop in reach, one arm at a time.

## 3. Record: `sysid/record_real.py`

### Environment (once per machine)

All sysid tools run in this repo's own uv environment (`.venv`, Python 3.12,
locked in `uv.lock`). `ur_rtde` is pinned to 1.6.3, the version whose
`directTorque(torque, friction_comp)` the arms were run with; 1.6.6 replaced it
with viscous/Coulomb scales, which changes the friction compensation.

```bash
cd ~/urgantry_sim
scripts/setup_env.sh            # create / update .venv from uv.lock (checks ur_rtde)
scripts/setup_env.sh --fresh    # delete and rebuild it from scratch
```

### Recording

The recorder runs the follower loop itself (`follower_loop.py`: rate limiter,
PD, `directTorque` every 2 ms with RTDE at 500 Hz), with the gains and
addresses in `sysid/robot_config.yaml`, so it records the same controller the
arms run, not a new one. The command comes from `sysid/schedule.py` instead of
a policy. At every tick it logs `t, seg, q_cmd, q_servo, q, dq, tau_cmd,
current, target_current, target_moment, temperature, ctrl_time, read_s,
send_s` to one `.npz`, plus a JSON `meta` (gains, schedule, pendant payload,
robot mode, loop timing, abort info).

The schedule is centred on the **start pose**: by default the arm's `initial`
pose in `robot_config.yaml` (read from the real arm with `goto_pose.py
--print-current`), or the pose it is in when the recorder connects for an arm
without one (`--start-pose current`). If the arm is within 0.3 rad of the start
pose (`--max-approach`), the recorder moves it there at 0.2 rad/s after you type
`go`; farther away it refuses (use `goto_pose.py`). Before any motion the recorder checks the whole schedule for
collisions in the gantry sim (`sysid/sim_check.py`: bare arm vs table, column,
gantry head and the other arm at `--other-arm-pose`), prints the pendant
payload, holds still 3 s to check the loop runs at 500 Hz, and asks for `go`.

```bash
cd ~/urgantry_sim
# 0. optional: move the arm to a named pose / print its pose (sim-checked, 0.2 rad/s)
uv run python sysid/goto_pose.py --arm left --pose home_sim --dry-run
uv run python sysid/goto_pose.py --arm left --pose home_sim
uv run python sysid/goto_pose.py --arm left --print-current
# 1. look at the schedule + sim collision check; never connects
#    (with --start-pose current it previews at --assume-pose, default home_sim)
uv run python sysid/record_real.py --arm left --dry-run --pose-offset 0 0.4 -0.4 0 0 0
# 2. record (press PLAY on the ExternalControl program when asked, then type 'go')
uv run python sysid/record_real.py --arm left --pose-offset 0 0.4 -0.4 0 0 0 --scale 0.5
```

Logs go to `sysid_logs/<arm>_<time>.npz` (git-ignored).

Options: `--scale 0.5` halves every amplitude (do this first), `--tests BC`
/ `--joints 1 2` record a subset, `--pose-offset` adds test poses (pose 0 is
always the start pose; pick an offset that changes how gravity loads the
shoulder and elbow; the sim check covers it, but look at the real arm too),
`--expected-payload` if the pendant payload is intentionally nonzero. The run
aborts (and still saves) if `|q_servo - q|` exceeds 0.25 rad or any joint
exceeds 1 rad/s; Ctrl-C does the same.

Schedule, per pose (about 9.8 min; 18.6 min with the second pose):

| test | what | used for |
|---|---|---|
| A. hold | 5 s | payload / gravity-compensation check |
| B. steps | per joint +-0.02, +-0.05, +-0.1 rad, 2 s dwell | stiction, armature, delay |
| C. constant-velocity sweeps | per joint 0 -> +0.2 -> -0.2 -> 0 rad at 0.05, 0.1, 0.2, 0.4 rad/s | residual friction, payload |
| D. chirp | per joint 0.2 -> 3 Hz, amplitude min(0.08 rad, 0.35 rad/s / 2 pi f) | armature, delay |
| E. validation, held out (pose 0 only) | 30 s smooth multi-joint motion + 20 s of the same at a 20 Hz zero-order hold (policy-like) | final check only |

Every command stays under 0.4 rad/s, except the step jumps, which the
follower's 0.5 rad/s limiter turns into ramps. Record **both arms**: friction
differs by up to ~50% between UR units, so each arm gets its own values.

## 4. Fit: `sysid/fit.py`

```bash
cd ~/urgantry_sim
uv run --with scipy --with matplotlib python sysid/fit.py sysid_logs/left_XXXX.npz
# -> sysid_results/left_XXXX/params.json, report.md, validation.png  (~5 min, 40 cores)
```

The fitting sim is the **bare** arm (`sysid/arm_model.py`: `ur7e.xml` only, base
oriented like that arm in the gantry scene, no hand, no adapter, contacts
off). kp, kd, tau_max and the rate limit come from the log, i.e. the FACTR
yaml; they are never fitted. In order, each step fixing what it can before the
next:

1. **Moving friction and payload (test C), closed form.** On the
   constant-velocity legs of the sweeps (acceleration ~0) the PD torque is what
   the UR's compensation leaves over: `tau_cmd_j = fc_res_j sign(v) + fv_res_j v
   + payload * G_j(q)`, with `G_j` the gravity torque of 1 kg at the flange. One
   linear least squares over all joints.
2. **Holds (test A): check.** Mean PD torque over each hold vs `payload * G(q)`.
   Static friction makes holds a weak payload estimate (reported, not used);
   large hold torques would mean the UR is not compensating gravity as assumed.
3. **Armature, static friction, delay (tests B, D), by simulation.** The logged
   `q_servo` is replayed through the sim follower from the logged initial
   state; the cost is a robust (soft-L1, knee 0.17 deg) fit of `q_sim - q_real`.
   Static friction makes the cost non-smooth, so per joint: a coarse grid over
   `frictionloss` (from the largest torque at which a step stalled, a lower
   bound, up to 4x nominal), then Nelder-Mead over (armature, frictionloss).
   Done for every delay of 0-4 steps; the delay with the lowest total cost wins.
4. **Refinement (B + C + D).** Robust least squares over the smooth
   parameters together (armature, fc_res, fv_res), +-30 % around steps 1-3;
   static friction stays from step 3. Parameters ending on a bound are printed:
   that points to a model-structure problem, not a reason to widen the bounds.

Breakaway near the stiction threshold is close to chaotic (on a real arm as in
the sim): whether a 0.02 rad step breaks loose can depend on noise. On the
synthetic data those windows alone made the cost prefer wrong static friction
(elbow 4x too high), so steps 3-4 leave out the smallest steps (they still set
the stall lower bound), and the cost is robust.

## 5. Validate (test E, never used for fitting)

`report.md` compares the fitted model and the nominal model (today's sim:
ur7e.xml friction, UR cancels all of it, no delay) against the real arm on
both E segments:

- `q_sim - q_real`: RMS and max per joint, next to the real tracking error
  `q_servo - q_real` (aim: sim-real error well under the tracking error);
- flange path difference in mm (forward kinematics of both);
- the largest step of test B per joint: rise time, overshoot, final error,
  real vs fitted vs nominal.

`validation.png` overlays servo target, real, fitted and nominal joint motion.

If validation fails while the fit was good, the model structure is missing
something. The candidates, in order of likelihood:

1. Asymmetric friction. Clochiatti et al. find Coulomb friction differs with
   the direction of power flow. MuJoCo `frictionloss` is symmetric, so this needs
   a custom passive force.
2. What the UR's `friction_comp` really does (it may use target rather than
   measured velocity, or a Stribeck curve); the model here is
   `c * Fc * tanh(dq / 0.01)`.
3. Joint elasticity. UR harmonic drives are not rigid, and this model has none.
4. Torque update rate: the replay assumes a new torque every 2 ms. The
   recorder's preflight and the fitter's loop check (section 0) catch a slower
   loop. If one shows up, fix the loop before fitting; do not let `delay_steps`
   absorb it.

## 6. Write back

`params.json` holds, per arm: `armature`, `frictionloss`, `damping` (residual
viscous), `coulomb_comp_scale`, `viscous_comp_scale` (0: the residual is in
`damping`), `delay_steps`, plus `payload_mass` and the full fit record.
`urgantry_sim/arm_params.py` applies them:

```python
from urgantry_sim.arm_params import load_fitted, apply_to_model, controller_kwargs
fitted = load_fitted(left="sysid_results/left_X/params.json", right="sysid_results/right_Y/params.json")
model, data = build_scene()
apply_to_model(model, fitted)                                # per-arm joint params
arms = URArmController(model, **controller_kwargs(fitted))   # per-arm friction comp + delay
```

`payload_mass` is a bare-flange residual and is not applied: with a hand on,
the pendant payload has to be set to the hand's mass and the hand is in the
sim model anyway. Once both arms are fitted and validated, the values can be
made the default (in `env.py` / `build_urgantry.py`), with the log file, date
and joint temperatures noted in `universal_robots_ur7e/README.md`.

## 7. Checking the fitter: `sysid/synth.py`

`synth.py` runs the same schedule and follower loop against a MuJoCo bare arm
with known, perturbed physics (armature x1.3, static friction x0.6/x1.4,
partial friction compensation, 2-step delay, 0.2 kg uncompensated flange
mass, sensor noise), and writes a log in the recorder's format:

```bash
uv run python sysid/synth.py --arm left --pose-offset 0 0.4 -0.4 0 0 0 --out sysid_logs/synth_left.npz
uv run --with scipy --with matplotlib python sysid/fit.py sysid_logs/synth_left.npz
```

The report then also prints the truth next to the fit.

Result on the left arm, two poses (fit 222 s on 40 cores):

| joint | armature fit / truth | static friction fit / truth | fc_res fit / truth | damping (res.) fit / truth |
|---|---|---|---|---|
| shoulder_pan | 2.57 / 2.49 | 5.08 / 5.15 | 1.53 / 1.54 | 9.93 / 9.73 |
| shoulder_lift | 2.77 / 2.49 | 17.53 / 18.12 | 9.18 / 9.06 | 2.83 / 2.67 |
| elbow | 2.54 / 2.49 | 5.77 / 5.74 | 1.13 / 1.15 | 6.42 / 6.24 |
| wrist_1 | 0.277 / 0.276 | 3.12 / 3.14 | 1.25 / 1.25 | 0.41 / 0.38 |
| wrist_2 | 0.276 / 0.276 | 1.25 / 1.25 | 0.37 / 0.37 | 1.13 / 1.11 |
| wrist_3 | 0.274 / 0.276 | 2.99 / 2.98 | 1.49 / 1.49 | 0.45 / 0.42 |

Delay: 3 steps fitted vs 2 true (costs 0.242 vs 0.247: the data resolve the
delay to about +-1 step, 2 ms; shoulder_lift's armature +11 % is the trade-off).
Payload: 0.206 kg vs 0.2 kg. On the held-out E data the fitted model is within
0.004-0.065 deg RMS of the "real" arm per joint (flange path 0.5-0.7 mm RMS),
against 0.27-2.4 deg (25 mm) for the nominal sim.

Bugs this check caught on the way: replayed states compared one step late
(biased the delay), and the smallest steps' chaotic breakaway made the cost
prefer 4x the true elbow friction.
