#!/usr/bin/env python3
"""Move one real UR7e slowly to a joint pose, through the same torque follower loop.

Replaces factr_teleop_ur7e's return_init.sh for the sysid work. The target is a
pose name from sysid/robot_config.yaml or 6 joint angles (rad). The arm moves
along a straight joint-space line at --speed (default 0.2 rad/s), which is first
checked for collisions in the gantry sim.

    cd ~/urgantry_sim
    uv run python sysid/goto_pose.py --arm left --pose home_sim --dry-run   # sim check only
    uv run python sysid/goto_pose.py --arm left --pose home_sim
    uv run python sysid/goto_pose.py --arm left --pose 1.70 -1.56 1.61 -0.04 1.70 0.79

Press PLAY on the ExternalControl program when asked, check the printed motion,
and type 'go'. Ctrl-C stops (the arm holds, then the script stops).
`--print-current` connects, prints the current pose (paste it into
robot_config.yaml as a named pose) and exits without moving.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schedule import Segment                                    # noqa: E402
from follower_loop import run_schedule, pd_joint_torque         # noqa: E402
from robot import load_config, follower_settings, resolve_pose, CONFIG_PATH  # noqa: E402


def _pose(cfg, arm, tokens):
    tokens = list(tokens)
    return resolve_pose(cfg, arm, tokens[0] if len(tokens) == 1 else [float(x) for x in tokens])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=("left", "right"), required=True)
    p.add_argument("--pose", nargs="+", default=["initial"],
                   help="pose name from the config (default: initial), or 6 joint angles (rad)")
    p.add_argument("--speed", type=float, default=0.2, help="max joint speed, rad/s (<= 0.5)")
    p.add_argument("--config", type=Path, default=CONFIG_PATH)
    p.add_argument("--from-pose", nargs="+", default=["home_sim"],
                   help="--dry-run: pose to start the sim check from (the real run uses the measured pose)")
    p.add_argument("--other-arm-pose", nargs="+", default=["home_sim"])
    p.add_argument("--print-current", action="store_true", help="print the current pose and exit")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    f = follower_settings(cfg)
    speed = min(a.speed, f["max_joint_speed"])
    other = "right" if a.arm == "left" else "left"
    other_pose = _pose(cfg, other, a.other_arm_pose)
    target = None if a.print_current else _pose(cfg, a.arm, a.pose)
    if target is None and not a.print_current:
        sys.exit(f"no target: the {a.arm} arm has no '{' '.join(a.pose)}' pose; give --pose (a name or 6 angles)")

    def plan(q_from):
        dist = float(np.abs(target - q_from).max())
        dur = dist / speed + 1.5
        seg = Segment(name="goto", test="move", joint=-1, pose=0, duration=dur, base=target.copy(),
                      kind="const")
        start = Segment(name="start", test="move", joint=-1, pose=0, duration=0.0, base=q_from.copy(),
                        kind="const")
        print(f"[goto] from {np.round(q_from, 4).tolist()}\n       to   {np.round(target, 4).tolist()}\n"
              f"       max joint change {dist:.3f} rad at {speed} rad/s -> {dur:.1f} s")
        from sim_check import check, print_report
        return seg, print_report(check(a.arm, [start, seg], other_pose, speed))

    if a.dry_run:
        plan(_pose(cfg, a.arm, a.from_pose))
        print("[goto] dry run: not connecting.")
        return

    from robot import RealArm
    addr = cfg["arms"][a.arm]
    io = RealArm(addr["ip"], addr["ur_cap_port"], f["rtde_frequency"], f["watchdog"], f["kp"], f["kd"],
                 f["tau_max"], pd_joint_torque, f["friction_comp"])
    try:
        q0, _ = io.read()
        if a.print_current:
            print(f"[goto] {a.arm} current pose: [{', '.join(f'{v:.4f}' for v in q0)}]")
            return
        seg, sim_ok = plan(q0)
        prompt = ("[goto] the sim flags close approaches! Type 'go' only if you have checked the path: "
                  if not sim_ok else "[goto] path clear in the sim. Workspace clear, e-stop in reach? Type 'go': ")
        if input(prompt).strip().lower() != "go":
            print("[goto] not moving.")
            return
        log, info = run_schedule(io, [seg], f["kp"], f["kd"], f["tau_max"], speed, f["command_hz"],
                                 f["friction_comp"], pd_fn=pd_joint_torque, log_extra=False,
                                 abort_track_err=0.25, abort_speed=1.0)
        q1, _ = io.read()
        print(f"[goto] {'ABORTED: ' + info['abort_reason'] if info['aborted'] else 'done'}; "
              f"final error {np.round(q1 - target, 4).tolist()} rad")
    finally:
        io.close()


if __name__ == "__main__":
    main()
