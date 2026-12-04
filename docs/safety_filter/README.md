# Gantry safety filter: results

Branch `safety-filter`. Both UR7e arms with **Wuji Hand 1** hands, MuJoCo, 500 Hz.

The filter has two layers:

1. **Flange force trip.** Each flange F/T reading becomes one external-force vector. If its magnitude stays above 22 N for 3 samples, that arm drops into gravity compensation (freedrive), so the arm can be back-driven.
2. **Contact bubbles.** Bubbles around the arms, the hands, the table and the stand limit closing speed only when the speed is high. Contact itself is still allowed.

| Key number | Meaning |
|---|---|
| **22 N** | trip threshold on \|F_ext\| at the flange |
| **18.7 N** | highest flange force in a two-hand cube grasp: no trip, both cubes lifted |
| **143 → 14 N** | peak force on one finger in a 1 m/s slam, without safety → with bubbles |
| **29.4 N** | Wuji rated single-finger load (3 kg), the limit used here |

The same report as an interactive page (charts with hover) is in [`index.html`](index.html). Open it locally; GitHub does not render HTML. Raw numbers are in [`media/safety/summary.json`](../../media/safety/summary.json), per-run logs in `media/safety/logs/`, and MP4 versions of every clip in `media/safety/`.

## Slam into the table at 1 m/s (4× slow motion)

The right hand, fingers curled and pointing down, is driven straight at the table. The command continues 6 cm past first contact. The impact spike arrives before the filtered and delayed F/T reading can trip the arm. A force trip on its own therefore gives the same finger peak as no safety. The bubbles hold the closing speed near the table to 0.15 m/s, so the hand lands at 0.12–0.21 m/s whatever speed was commanded.

Bubbles are blue when idle, yellow when overlapping and red while slowing the arm. The arrow on the hand is the estimated external force (1 cm per N). It turns red above 22 N.

| No safety | Force trip only | Force trip + bubbles |
|---|---|---|
| ![slam off](../../media/safety/slam_off_1.00.gif) | ![slam force](../../media/safety/slam_force_1.00.gif) | ![slam full](../../media/safety/slam_full_1.00.gif) |
| Impact 0.82 m/s, **143 N** on one finger | Trips, but after the spike: **143 N** | Slowed to 0.12 m/s: **13.7 N**, no trip needed |

### Slam sweep: peak finger force against commanded speed

| Commanded (m/s) | Impact speed, off / bubbles (m/s) | Finger peak: no safety | Force trip only | Trip + bubbles |
|---|---|---|---|---|
| 0.10 | 0.12 / 0.12 | 15.3 N | 15.3 N | **15.3 N** |
| 0.20 | 0.24 / 0.17 | 29.9 N | 29.9 N | **20.5 N** |
| 0.30 | 0.34 / 0.21 | 43.5 N | 43.5 N | **20.0 N** |
| 0.40 | 0.45 / 0.21 | 67.2 N | 67.2 N | **22.3 N** |
| 0.50 | 0.57 / 0.18 | 93.0 N | 93.0 N | **21.8 N** |
| 0.75 | 0.77 / 0.13 | 121.8 N | 120.2 N | **13.9 N** |
| 1.00 | 0.82 / 0.12 | 142.9 N | 142.9 N | **13.7 N** |
| 1.25 | 0.85 / 0.12 | 148.7 N | 148.7 N | **13.0 N** |
| 1.50 | 0.85 / 0.12 | 141.5 N | 141.5 N | **13.7 N** |

The rated finger load is 29.4 N. Commands above about 1.1 m/s are capped by the follower's torque clip.

## Grasping a cube off the table does not trip the filter

![grasp](../../media/safety/grasp.gif)

With the safety filter on, both hands grasp and lift their cubes (left 14.0 cm, right 9.2 cm). Flange peaks are 14.3 N (left) and 18.7 N (right). The most loaded finger sees 15–17 N. Neither arm trips.

## A slow press into the table trips at 22 N

| No safety | Safety on |
|---|---|
| ![press off](../../media/safety/press_off.gif) | ![press full](../../media/safety/press_full.gif) |
| Keeps pushing to 80 N; one finger reaches **41.7 N** (over the limit) | Trips at 22 N with **8.2 N** on the worst finger, then relaxes to < 2 N within 0.5 s |

## After a trip, any push back-drives the arm

![backdrive](../../media/safety/backdrive.gif)

The arm trips while pressing on the table (t = 0.6 s). An 8 N + 8 N shove for 0.4 s then moves the hand 16 cm, and joint friction stops it. Stiction (2–13 N·m Coulomb on the UR joints) would otherwise hold a 14 N preload against the table. To remove it, the stiction compensation follows the measured push, τ_ext = Jᵀ F_ext, rather than the joint velocity. The trip stays latched until `safety.rearm(side, data)` is called.

## Arm to arm: the hands meet gently instead of colliding

| Bubbles off | Bubbles on |
|---|---|
| ![arms off](../../media/safety/arms_off.gif) | ![arms full](../../media/safety/arms_full.gif) |
| Hands meet at ~1.3 m/s: **446 N** of contact, 70 N on a finger | Both arms slow on approach: **6.5 N** of contact, 6.7 N on a finger, no trip |

## How it works

**Force trip (per arm)**

```
F_ext = Σ m_i (a_i − g) − R_site · f_sensor      (adapter + palm + every phalanx)
LPF 50 Hz, 4 ms delay
|F_ext| > 22 N for 3 samples  →  freedrive (gravity comp, no PD), latched
```

The inertia term is computed for each link. A rigid-hand model read finger swing under hard braking as 28 N and caused a false trip.

**Contact bubbles (both arms)**

```
v_allow(d) = √(0.15² + 2 · 3.0 · d)  m/s      d = gap between un-inflated shapes
closing speed > v_allow  →  scale servo-target increment by v_allow/v
                            + Cartesian damper 1500 N/(m/s), max 250 N
```

Capsules wrap the upper arm, the forearm, the wrists and the hand, with margins of +3 cm on links and +5 cm on hands. Boxes wrap the board, the column and the head, with +5 cm. Below the curve the arm moves as commanded. At 0.25 m/s the hand is slowed only in the last 7 mm.

## Tuning: why 22 N and 0.15 m/s

| Case | Peak \|F_ext\| at flange | Worst finger | Trips? | Should it trip? |
|---|---|---|---|---|
| Fast arm move + fist snap in free air | 0.0 N | – | no | no |
| Cube grasp, left / right | 14.3 / 18.7 N | 15.2 / 17.1 N | no | no |
| Slow press, safety on | 22.0 N | 8.2 N | yes | yes |
| Slow press, no safety | 79.7 N | 41.7 N | – | – |
| Hands swung together, bubbles on | 6.3 N | 6.7 N | no | no |

- **Threshold.** It must sit above the grasp (18.7 N) and below the rated single-finger load (29.4 N), because in a fingertip poke the flange force equals the finger force. 22 N is 18 % above the grasp and 25 % below the limit. The window is narrow, so re-tune it on hardware with real F/T noise.
- **Contact speed.** In a fingertip-first impact, the finger load is about 6 N + 115 N per m/s of impact speed, which crosses 29.4 N at about 0.23 m/s. A contact speed of 0.15 m/s gives about 20 N.

## Flange sensor check

| Test | Applied / truth (N) | Estimate (N) |
|---|---|---|
| At rest (raw 6.047 N = hand + adapter weight 6.049 N) | 0, 0, 0 | 0.00, 0.00, 0.00 |
| Force on palm | 0, 0, 10 | 0.00, 0.00, 10.00 |
| Force on palm | 5, −8, 3 | 5.00, −8.00, 3.00 |
| Force on palm | −4, 15, −9 | −4.00, 15.00, −9.00 |
| Fingers on table vs summed contact forces | −0.91, −0.22, 1.50 | −0.94, −0.23, 1.53 |

The sim sensor has no noise, so this test checks the estimation pipeline only. It does not cover real sensor noise or drift.

## Caveats

- There is no official Wuji datasheet. The 3 kg finger and 10 kg hand ratings come from reseller listings and are rated loads, not breaking loads. Real breakage is probably higher, which makes the filter conservative.
- The finger forces depend on MuJoCo soft contacts (Wuji solref 0.02) and on the Wuji armature value, which is a round number. Treat the 0.23 m/s break speed as an order of magnitude.
- The open thumb extends 3.4 cm outside the core of the hand capsule. It is still inside the 5 cm margin, but the distance d is optimistic for thumb-first contact.
- The grasp is scripted (IK + closure). A policy that pushes harder than 22 N into the table will trip the filter. That is intended, but watch for it in evals.
- Freedrive assumes that the hand's payload model is correct. If it is wrong, the arm drifts.

## Reproduce

```bash
MUJOCO_GL=egl python scripts/safety/run_scenarios.py
```

Code: [`urgantry_sim/safety_filter.py`](../../urgantry_sim/safety_filter.py), hooks in [`urgantry_sim/ur_controller.py`](../../urgantry_sim/ur_controller.py) (`set_freedrive`, `speed_scale`, `extra_torque`), [`scripts/safety/run_scenarios.py`](../../scripts/safety/run_scenarios.py), [`scripts/safety/grasp_search.py`](../../scripts/safety/grasp_search.py).
