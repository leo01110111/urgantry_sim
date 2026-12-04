# Wuji Hand 1 model

Verbatim copy of Wuji Technology's current Hand 1 description:
[wuji-technology/wuji-description](https://github.com/wuji-technology/wuji-description)
`hand/body-with-soft/`, release v2026.11.26 (commit `4feaeb6`), MIT license (`LICENSE`).

- `mjcf/left.xml`, `mjcf/right.xml`: full-mesh MJCFs (collision = convex hull of
  each link's visual mesh, plus the thumb's soft pad on `finger1_link2`).
  Upstream also ships `*_simplified.xml` (capsule colliders), not copied here.
- `meshes/{left,right}/`: only the STLs those two files reference.
- `params.csv`: upstream's per-joint kp, kv, armature, damping, effort limit and
  ctrl range. The MJCFs already contain these values. Kept for reference.

This replaces the older `wuji_hand_description` v1.0.2 copy. That copy had
generic joint dynamics (armature 0.005, damping 0.05, kp 2/1/0.8), a palm mass
derived from density, and left/right inertias that disagreed by ~3x. Kinematics
are unchanged: joint origins and axes match exactly, fingertips are within 0.5 mm.

## What the build changes (`build_urgantry._wuji_overrides`)

The files stay verbatim. At load time `build_urgantry.py` does the following:

| | upstream | in the scene | why |
|---|---|---|---|
| names | `right_finger1_joint1`, `..._actuator` | `{side}_hand_finger1_joint1` (joint and actuator) | same names as before |
| collision bits | link2 geoms 2/2, rest 1/1 | all 1/1, plus palm-link1/link2 `<exclude>`s | with 2/2, proximal phalanges and the thumb pad touched nothing in the scene |
| contact | MuJoCo defaults | friction 0.7/0.005/0.0001, solref 0.02/1.5, condim 4, priority 1 | Wuji's own sim tuning (wuji-mjlab) |
| torque limits | Kt x 1.5 A | x `WUJI_CURRENT_LIMIT_A` / 1.5 | must match the real hand's `write_joint_effort_limit` |
| target filter | none | optional, `WUJI_LOWPASS_HZ` | real board low-pass on position targets |
| `<option>` | RK4, Newton, 50 it | dropped by attach; scene sets elliptic cone, impratio 10 | grasp stability |

## Joint physics now in the model

| joint | kp (N m/rad) | kv (N m s/rad) | armature (kg m^2) | torque limit @1.5 A (N m) |
|---|---|---|---|---|
| thumb j1 / j2 | 0.41 / 0.69 | 0.021 / 0.031 | 5e-4 | 0.45 / 0.43 |
| thumb j3 / j4 | 0.24 / 0.21 | 0.010 / 0.009 | 2e-4 | 0.19 / 0.15 |
| fingers j1 (MCP flex) | 0.36-0.37 | 0.018-0.019 | 5e-4 | 0.62-0.65 |
| fingers j2 (abduction) | 0.41-0.46 | 0.018-0.020 | 2e-4 | 0.18 |
| fingers j3 / j4 | 0.18-0.25 | 0.008-0.011 | 2e-4 | 0.19-0.24 |

Damping 0 and frictionloss 0 on every joint. Hand mass 527 g, of which the palm
is 169 g. The spec is 580 +- 10 g without cables.

Inferred torque constants (limit / 1.5 A): 0.41-0.43 N m/A for finger MCP
flexion (Hand 2's identified value is 0.4136), 0.30/0.28 for thumb j1/j2, and
0.10-0.16 for the rest.

## Not yet trustworthy (measure on the real hand)

- **kp / kv.** Upstream gives no source for them. kv is 0.045 x kp on every
  joint, which looks like a controller formula, not a measurement. At this
  stiffness the fingers sag ~0.09 rad under gravity with the hand palm-down.
- **Joint friction.** It is 0 here. Hand 2's identified values (0.011-0.053 N m)
  would open a friction/kp dead band of up to 0.15 rad against these soft gains,
  so they were not used.
- **Armature.** Upstream's round numbers (5e-4 / 2e-4). Hand 2's identified
  values are 3.5e-5 to 2e-4.
- **Palm mass** (53 g short of the spec), and fingertip friction on real materials.

Sources: wuji-description `hand/body-with-soft`; wuji-mjlab
`assets/robots/wuji_hand/wuji_hand_cfg.py` (Hand 1 sim settings) and
`tasks/pen_spin/config/wuji_hand2/hand2_constants.py` (Hand 2 identification);
wujihandpy (SDK: effort limit 0-3.5 A, default 1.5 A, `filter.LowPass`).
