# Changelog – Universal Robots UR7e Description

All notable changes to this model will be documented in this file. See
[README.md](./README.md) for details and sources.

## [2026-11-29]
- Renamed from the Menagerie UR5e to UR7e (model, default class, files, folder).
- Link masses, COMs and inertias from UR's ROS2 description (`config/ur7e`).
- Drive armature 1.915 / 0.212 kg m^2 and per-joint `damping` / `frictionloss`
  from Gnad et al., IEEE Access 2026.
- Arm actuators changed from position servos to torque motors; position control
  moved to `ur_controller.py`. Keyframe `home` ctrl = gravity torques.

## Upstream: MuJoCo Menagerie UR5e

### [2022-09-07]
- Initial release.
