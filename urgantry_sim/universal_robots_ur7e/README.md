# Universal Robots UR7e (MJCF)

A MuJoCo model of the Universal Robots UR7e,
built on top of the [MuJoCo Menagerie UR5e
model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e).
The UR7e has the same geometry as the UR5e (same links, joints and meshes), so the
Menagerie kinematics, meshes and collision geometry are kept as they are. What
changed is the dynamics and the actuation, listed below.

<p float="left">
  <img src="ur7e.png" width="400">
</p>

`ur7e.xml` is the arm; `scene.xml` puts it on a floor for a quick look
(`python -m mujoco.viewer --mjcf=scene.xml`). In this repo the arm is loaded by
`build_urgantry.py` and driven by `ur_controller.URArmController`.

## Changes from the Menagerie UR5e

### 1. Link masses, centers of mass and inertias

Replaced with Universal Robots' own values from
[`Universal_Robots_ROS2_Description`](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description),
`config/ur7e/physical_parameters.yaml`. That file is identical to
`config/ur5e/physical_parameters.yaml`; UR's maintainers matched them on purpose
(PR #333, "Update ur7e physical parameters to match ur5e").

Menagerie still had the old ROS1 `ur_e_description` estimates (COMs at link
midpoints, simplified diagonal inertias). UR's values are given in the ROS2 link
frames, so each COM and inertia tensor was rotated into the MJCF body frame (not
copied). Check: gravity torques match a model built straight from UR's yaml files
within 0.05 N m at several poses.

| link | Menagerie mass (kg) | UR7e mass (kg) |
|---|---|---|
| shoulder | 3.7 | 3.761 |
| upper_arm | 8.393 | 8.058 |
| forearm | 2.275 | 2.846 |
| wrist_1 | 1.219 | 1.37 |
| wrist_2 | 1.219 | 1.3 |
| wrist_3 | 0.1889 | 0.365 |

Effect: arm mass (without base) 17.0 -> 17.7 kg; Menagerie underestimated gravity
load on shoulder_lift / elbow by 12-27% and inertia about the base and shoulder
axes by 20-25%. The base inertial (4.0 kg) is unchanged; UR's file flags its own
value as possibly incorrect, and the base is fixed anyway.

### 2. Drive armature

`armature` 0.1 (all joints) -> **1.915 kg m^2** (size-3 drives: shoulder_pan,
shoulder_lift, elbow) and **0.212 kg m^2** (size-1 drives: wrists). This is the
motor + gearbox inertia reflected through the 101:1 strain-wave gear, from Gnad et
al., "A Complete Set of Physically Consistent Dynamics Parameters for the
Universal Robots UR5e and UR10e", IEEE Access 14, 2026, Table 3. It agrees with
Clochiatti et al., "Electro-mechanical modeling and identification of the UR5
e-series robot", Robotica 2024, Table IV (1.5-1.9 and 0.21 kg m^2).

### 3. Joint friction

Added per joint, from Gnad et al. 2026, Table 3 (mean of two UR5e robots):

| joint | `damping` (viscous, N m s/rad) | `frictionloss` (Coulomb, N m) |
|---|---|---|
| shoulder_pan | 13.90 | 8.58 |
| shoulder_lift | 8.90 | 12.94 |
| elbow | 8.92 | 9.56 |
| wrist_1 | 1.26 | 2.24 |
| wrist_2 | 1.59 | 2.08 |
| wrist_3 | 1.39 | 2.13 |

Menagerie had no friction. Friction varies by up to ~50% between individual
robots in that paper, so these are nominal values: identify them on the real arm
when accuracy matters.

### 4. Actuators: torque motors instead of position servos

Menagerie's arm actuators are position servos (kp 2000 / 500, kv 400 / 100). They
are now plain torque motors (`ctrl` = joint torque in N m), clipped to the UR
joint torque limits of +-150 N m (size 3) and +-28 N m (size 1), which are
unchanged from Menagerie. The position loop moved to Python
(`ur_controller.py`): a copy of the real FACTR follower loop (500 Hz, targets
rate-limited to 0.5 rad/s, joint PD with the follower's gains) plus the gravity
and friction compensation the UR controller adds under `directTorque`. The keyframe `home` now sets `ctrl` to the gravity torques of the
home pose, so the arm holds it statically even without the controller.

### 5. Elbow range

The elbow joint range is +-2.7925 rad (+-160 deg) instead of Menagerie's +-pi.
This predates the UR7e work in this repo.

### 6. Names

Model `ur5e` -> `ur7e`, default class `ur5e` -> `ur7e`, files `ur5e.xml` /
`ur5e.png` -> `ur7e.xml` / `ur7e.png`, folder `universal_robots_ur5e` ->
`universal_robots_ur7e`. Body, joint, actuator and site names are unchanged.

### Not changed

Kinematics (Menagerie's link offsets, e.g. 0.163 / 0.425 / 0.392 m, differ from
UR's calibrated nominal 0.1625 / 0.425 / 0.3922 m by under 1 mm), meshes,
collision geometry, joint ranges other than the elbow, torque limits.

## Upstream (Menagerie UR5e)

The Menagerie model is derived from the [ROS1 URDF
description](https://github.com/ros-industrial/universal_robot/tree/kinetic-devel/ur_e_description):
meshes converted to OBJ with Blender and
[`obj2mjcf`](https://github.com/kevinzakka/obj2mjcf), the URDF compiled to MJCF,
common properties moved into `<default>`, collision geometry designed by hand,
and a home keyframe, tracking light and `scene.xml` added. Requires MuJoCo 2.3.3
or later.

## License

Released under the [BSD-3-Clause License](LICENSE), as the Menagerie model it is
derived from.
