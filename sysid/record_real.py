#!/usr/bin/env python3
"""Record system-identification data on a REAL UR7e through the follower loop.

Runs the same loop as the arm's torque follower: ur_rtde with the ExternalControl
URCap, the PD gains in sysid/robot_config.yaml, the 0.5 rad/s target rate limiter
and `directTorque(tau, friction_comp)` every 2 ms (RTDE at 500 Hz). The joint
command comes from a test schedule (sysid/schedule.py, tests A-E of
docs/tuning_procedure.md) instead of a policy. Self-contained in this repo: run it
from the repo's own environment (scripts/setup_env.sh), nothing from
factr_teleop_ur7e.

    cd ~/urgantry_sim
    uv run python sysid/record_real.py --arm left --dry-run     # schedule + sim collision check
    uv run python sysid/record_real.py --arm left               # records

Then press PLAY on the ExternalControl program on that arm's pendant when asked.

The schedule is centred on the start pose: by default the arm's `initial` pose
in robot_config.yaml (if the arm is within 0.3 rad of it, the recorder moves it
there slowly after you confirm; farther away, use `sysid/goto_pose.py --arm
<arm>` first), or, for an arm without one, wherever the arm is when the
recorder connects. `--start-pose current`, another pose name or 6
numbers override it.
Before any motion the recorder (1) checks the whole schedule for collisions in
the gantry sim, (2) prints the pendant payload, (3) holds still for 3 s and
checks that the loop really runs at 500 Hz, and (4) asks you to type 'go'.

Before starting:
  * the arm must be BARE (no hand / adapter) and the pendant payload 0 kg;
  * warm the arm up ~10 min (friction depends on gear temperature);
  * keep the e-stop in reach; Ctrl-C stops safely and still saves the partial log.

Output: one .npz per run with per-tick arrays t, seg, q_cmd, q_servo, q, dq,
tau_cmd, current, target_current, target_moment, temperature, ctrl_time, read_s,
send_s, plus a JSON `meta` string (arm, gains, schedule, payload, loop timing,
abort info).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schedule import build_schedule, summarize, JOINTS, Segment  # noqa: E402
from follower_loop import run_schedule, pd_joint_torque          # noqa: E402
from robot import load_config, follower_settings, resolve_pose, CONFIG_PATH  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=("left", "right"), required=True)
    p.add_argument("--config", type=Path, default=CONFIG_PATH, help="robot config yaml")
    p.add_argument("--out", type=Path, default=None,
                   help="output .npz (default <repo>/sysid_logs/<arm>_<time>.npz)")
    p.add_argument("--start-pose", nargs="+", default=["initial"],
                   help="'initial' (default: the arm's initial pose in the config, else current), "
                        "'current', another pose name, or 6 joint angles (rad)")
    p.add_argument("--assume-pose", nargs="+", default=["home_sim"],
                   help="--dry-run with --start-pose current: pose to preview/check the schedule at")
    p.add_argument("--other-arm-pose", nargs="+", default=["home_sim"],
                   help="where the other arm is, for the sim collision check (name or 6 angles)")
    p.add_argument("--no-sim-check", action="store_true", help="skip the gantry-sim collision check")
    p.add_argument("--pose-offset", type=float, nargs=6, action="append", default=None,
                   help="extra test pose = start + offset (rad); repeat for more poses. The start "
                        "pose itself is always pose 0. Pick one that loads shoulder/elbow with gravity.")
    p.add_argument("--tests", default="ABCDE")
    p.add_argument("--joints", type=int, nargs="+", default=list(range(6)))
    p.add_argument("--scale", type=float, default=1.0, help="amplitude scale (0.5 for a cautious first run)")
    p.add_argument("--expected-payload", type=float, default=0.0,
                   help="payload mass the pendant should show (bare arm: 0)")
    p.add_argument("--abort-track-err", type=float, default=0.25, help="rad, |servo target - q|")
    p.add_argument("--abort-speed", type=float, default=1.0, help="rad/s")
    p.add_argument("--max-approach", type=float, default=0.3,
                   help="rad: if the arm is within this of the start pose, move it there first "
                        "(after asking); farther than this, refuse")
    p.add_argument("--max-loop-period-ms", type=float, default=2.2,
                   help="preflight: refuse to record if the median loop period exceeds this")
    p.add_argument("--dry-run", action="store_true", help="print/plot the schedule, never connect")
    p.add_argument("--plot", type=Path, default=None, help="with --dry-run: save a plot of q_cmd")
    return p.parse_args(argv)


def _pose_arg(cfg, arm, tokens):
    tokens = list(tokens)
    return resolve_pose(cfg, arm, tokens[0] if len(tokens) == 1 else [float(x) for x in tokens])


def main(argv=None):
    a = parse_args(argv)
    cfg = load_config(a.config)
    f = follower_settings(cfg)
    kp, kd, tau_max, friction_comp = f["kp"], f["kd"], f["tau_max"], f["friction_comp"]
    max_joint_speed, command_hz, frequency, watchdog = (f["max_joint_speed"], f["command_hz"],
                                                        f["rtde_frequency"], f["watchdog"])
    other = "right" if a.arm == "left" else "left"
    start_req = _pose_arg(cfg, a.arm, a.start_pose)         # None = current pose
    other_pose = _pose_arg(cfg, other, a.other_arm_pose)
    offsets = [np.zeros(6)] + [np.asarray(o, float) for o in (a.pose_offset or [])]

    print(f"[record_real] arm={a.arm} config={cfg['_path']}")
    print(f"  kp={kp.tolist()} kd={kd.tolist()} tau_max={tau_max.tolist()} friction_comp={friction_comp}")
    print(f"  command_hz={command_hz} max_joint_speed={max_joint_speed} rtde frequency={frequency} "
          f"watchdog={watchdog}")

    def plan(start):
        segs = build_schedule(start, offsets, joints=a.joints, tests=a.tests, scale=a.scale)
        print(f"  start pose={np.round(start, 4).tolist()}  poses={len(offsets)}")
        print(summarize(segs))
        print(f"  (step segments jump; the follower rate-limits every command to {max_joint_speed} rad/s)")
        ok = True
        if not a.no_sim_check:
            from sim_check import check, print_report
            ok = print_report(check(a.arm, segs, other_pose, max_joint_speed))
        return segs, ok

    if a.dry_run:
        start = start_req if start_req is not None else _pose_arg(cfg, a.arm, a.assume_pose)
        if start_req is None:
            print(f"[record_real] dry run with --start-pose current: previewing at "
                  f"--assume-pose {' '.join(a.assume_pose)}")
        segs, _ = plan(start)
        if a.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            ts, qs = [], []
            t0 = 0.0
            for s in segs:
                for t in np.arange(0, s.duration, 0.01):
                    ts.append(t0 + t)
                    qs.append(s.q_cmd(t) - start)
                t0 += s.duration
            qs = np.array(qs)
            fig, ax = plt.subplots(6, 1, figsize=(14, 10), sharex=True)
            for j in range(6):
                ax[j].plot(ts, qs[:, j], lw=0.6)
                ax[j].set_ylabel(JOINTS[j], fontsize=8)
            ax[-1].set_xlabel("t [s]")
            fig.suptitle("q_cmd - start pose [rad]")
            fig.savefig(a.plot, dpi=110)
            print(f"[record_real] wrote {a.plot}")
        print("[record_real] dry run: not connecting.")
        return

    from robot import RealArm
    addr = cfg["arms"][a.arm]
    out = a.out or REPO / "sysid_logs" / f"{a.arm}_{dt.datetime.now():%Y%m%d_%H%M%S}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    io = RealArm(addr["ip"], addr["ur_cap_port"], frequency, watchdog, kp, kd, tau_max,
                 pd_joint_torque, friction_comp)
    loop_stats = {}
    try:
        q0, _ = io.read()
        print(f"[record_real] current pose: {np.round(q0, 4).tolist()}")
        if start_req is None:
            start = q0.copy()
        else:
            err = np.abs(q0 - start_req)
            if np.any(err > a.max_approach):
                raise RuntimeError(f"arm is {np.round(err, 3).tolist()} rad from the start pose "
                                   f"{np.round(start_req, 4).tolist()} (limit {a.max_approach}). Move it "
                                   f"closer first: sysid/goto_pose.py --arm {a.arm} --pose {' '.join(a.start_pose)}")
            start = start_req
        segs, sim_ok = plan(start)
        if not sim_ok and input("[record_real] the sim flags close approaches. Continue anyway? "
                                "Type 'yes': ").strip().lower() != "yes":
            print("[record_real] not started.")
            return
        # Approach: if the arm drifted a little from the start pose, move it there
        # slowly (same follower loop, 0.2 rad/s) before anything else.
        dist = float(np.abs(start - q0).max())
        if dist > 0.005:
            print(f"[record_real] arm is {np.round(start - q0, 3).tolist()} rad from the start pose; "
                  f"moving there at 0.2 rad/s ({dist / 0.2 + 1.5:.1f} s).")
            if input("[record_real] Workspace clear? Type 'go' to move to the start pose: ").strip().lower() != "go":
                print("[record_real] not started.")
                return
            approach = Segment(name="approach", test="move", joint=-1, pose=0, duration=dist / 0.2 + 1.5,
                               base=start.copy(), kind="const")
            _, ainfo = run_schedule(io, [approach], kp, kd, tau_max, 0.2, command_hz, friction_comp,
                                    pd_fn=pd_joint_torque, log_extra=False,
                                    abort_track_err=a.abort_track_err, abort_speed=a.abort_speed)
            q0, _ = io.read()
            print(f"[record_real] at start pose, residual {np.round(q0 - start, 4).tolist()} rad")
            if ainfo["aborted"]:
                print(f"[record_real] approach aborted ({ainfo['abort_reason']}); not recording.")
                return
        meta_robot = io.read_metadata()
        payload = meta_robot.get("payload_mass")
        if not isinstance(payload, float):
            print(f"[record_real] pendant payload: UNREADABLE over RTDE "
                  f"({meta_robot.get('payload_error') or meta_robot.get('payload_raw')}).")
            print(f"  Check Installation > General > Payload on the pendant: it must be "
                  f"{a.expected_payload} kg for a bare arm (a wrong setting makes the UR compensate "
                  f"a load that is not there and biases the recording).")
            if input("[record_real] Pendant payload checked and correct? Type 'yes': ").strip().lower() != "yes":
                print("[record_real] not started.")
                return
        else:
            print(f"[record_real] pendant payload: mass={payload:.3f} kg cog={meta_robot.get('payload_cog')}")
            if abs(payload - a.expected_payload) > 0.05:
                print(f"  payload {payload:.3f} kg differs from the expected {a.expected_payload} kg. Set it "
                      f"to {a.expected_payload} kg on the pendant (Installation > General > Payload), or rerun "
                      f"with --expected-payload {payload:.3f} if that is intended.")
                print("[record_real] not started.")
                return
        # Preflight: hold the current pose for 3 s and measure the loop. This is the
        # check that directTorque really goes out every 2 ms.
        hold = Segment(name="preflight_hold", test="move", joint=-1, pose=0, duration=3.0,
                       base=q0.copy(), kind="const")
        plog, pinfo = run_schedule(io, [hold], kp, kd, tau_max, max_joint_speed, command_hz,
                                   friction_comp, pd_fn=pd_joint_torque, log_extra=True,
                                   abort_track_err=a.abort_track_err, abort_speed=a.abort_speed)
        loop_stats = loop_report(plog)
        print(f"[record_real] preflight loop: {loop_stats['text']}")
        if pinfo["aborted"] or loop_stats["median_ms"] > a.max_loop_period_ms:
            print(f"[record_real] preflight failed ({pinfo['abort_reason'] or 'loop too slow'}); "
                  f"not recording. Check the PC load and the network link.")
            return
        total = sum(s.duration for s in segs)
        answer = input(f"[record_real] {len(segs)} segments, {total / 60:.1f} min of motion on the "
                       f"{a.arm} arm. Workspace clear, e-stop in reach? Type 'go' to start: ")
        if answer.strip().lower() != "go":
            print("[record_real] not started.")
            return

        def progress(t, total, seg):
            print(f"  t={t:7.1f}/{total:.0f} s  {seg.name}")

        log, info = run_schedule(io, segs, kp, kd, tau_max, max_joint_speed, command_hz,
                                 friction_comp, pd_fn=pd_joint_torque,
                                 abort_track_err=a.abort_track_err, abort_speed=a.abort_speed,
                                 progress=progress)
    finally:
        io.close()

    meta = dict(
        arm=a.arm, synthetic=False, date=dt.datetime.now().isoformat(), robot_config=cfg["_path"],
        kp=kp.tolist(), kd=kd.tolist(), tau_max=tau_max.tolist(), friction_comp=friction_comp,
        command_hz=command_hz, max_joint_speed=max_joint_speed, rtde_frequency=frequency,
        start_pose=start.tolist(), pose_offsets=[o.tolist() for o in offsets],
        tests=a.tests, joints=a.joints, scale=a.scale, seed=0,
        segments=[dict(name=s.name, test=s.test, joint=s.joint, pose=s.pose, kind=s.kind,
                       duration=s.duration) for s in segs],
        robot=meta_robot, preflight_loop=loop_stats, loop=loop_report(log), **info)
    np.savez_compressed(out, meta=json.dumps(meta), **log)
    print(f"[record_real] saved {out}: {len(log['t'])} ticks, loop {meta['loop']['text']}"
          + (f", ABORTED: {info['abort_reason']}" if info["aborted"] else ""))


def loop_report(log) -> dict:
    """Loop timing from a run_schedule log: tick period and per-call durations."""
    dts = np.diff(log["t"]) if len(log["t"]) > 1 else np.array([np.nan])
    out = dict(median_ms=float(np.median(dts) * 1e3), p99_ms=float(np.percentile(dts, 99) * 1e3),
               late_frac=float(np.mean(dts > 0.0025)), rate_hz=float(1.0 / np.median(dts)))
    for k in ("read_s", "send_s"):
        if k in log:
            out[f"{k[:-2]}_p99_ms"] = float(np.nanpercentile(log[k], 99) * 1e3)
    out["text"] = (f"{out['rate_hz']:.0f} Hz, period median {out['median_ms']:.2f} ms / p99 {out['p99_ms']:.2f} ms, "
                   f"{out['late_frac'] * 100:.1f}% ticks > 2.5 ms"
                   + (f", directTorque p99 {out['send_p99_ms']:.2f} ms" if "send_p99_ms" in out else ""))
    return out


if __name__ == "__main__":
    main()
