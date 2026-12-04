"""Check a sysid schedule for collisions in the gantry sim before running it.

Plays the schedule kinematically (rate-limited servo target, as the follower
moves it) on one arm of the gantry scene and measures the clearance between that
arm's links (bare: the flange adapter and hand are ignored) and the world (table,
column, gantry head, floor, walls) and the other arm (held at a given pose,
hand included). Pairs already close at the start pose (e.g. the shoulder next to
the mount) only count if they get closer.

This is only as good as the sim's match to the real setup (mounting, joint zeros,
where the other arm really is). It catches gross mistakes; it does not replace
looking at the arm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "urgantry_sim"))

ARM_LINKS = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
             "wrist_3_link")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def servo_path(segments, max_joint_speed=0.5, dt=0.05):
    """Servo target over the schedule (what the follower tracks), sampled every dt."""
    q = segments[0].q_cmd(0.0).copy()
    out = [q.copy()]
    for s in segments:
        for t in np.arange(0.0, s.duration, dt):
            q = q + np.clip(s.q_cmd(t) - q, -max_joint_speed * dt, max_joint_speed * dt)
            out.append(q.copy())
    return np.array(out)


def check(arm, segments, other_pose, max_joint_speed=0.5, warn_m=0.03, stride=1):
    import mujoco
    from build_urgantry import build_scene

    m, d = build_scene()
    other = "right" if arm == "left" else "left"
    qadr = [m.joint(f"{arm}_{j}_joint").qposadr[0] for j in JOINTS]
    oadr = [m.joint(f"{other}_{j}_joint").qposadr[0] for j in JOINTS]
    collide = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    body = lambda g: m.body(m.geom_bodyid[g]).name
    mine = [g for g in collide if body(g) in {f"{arm}_{l}" for l in ARM_LINKS}]
    obstacles = [g for g in collide if m.geom_bodyid[g] == 0 or body(g).startswith(f"{other}_")]

    path = servo_path(segments, max_joint_speed)[::stride]
    d.qpos[oadr] = other_pose
    fromto = np.zeros(6)

    def clearances(q):
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)    # updates geom poses for mj_geomDistance
        return np.array([[mujoco.mj_geomDistance(m, d, a, b, 0.2, fromto) for b in obstacles] for a in mine])

    c0 = clearances(path[0])
    worst = np.full_like(c0, np.inf)
    worst_k = np.zeros_like(c0, dtype=int)
    for k, q in enumerate(path):
        c = clearances(q)
        better = c < worst
        worst[better], worst_k[better] = c[better], k
    flagged = []
    for i, a in enumerate(mine):
        for j, b in enumerate(obstacles):
            if worst[i, j] < warn_m and worst[i, j] < c0[i, j] - 0.005:
                flagged.append(dict(link=body(a), obstacle=m.geom(b).name or body(b),
                                    clearance_m=float(worst[i, j]), start_clearance_m=float(c0[i, j]),
                                    q=path[worst_k[i, j]].round(3).tolist()))
    flagged.sort(key=lambda f: f["clearance_m"])
    return dict(n_samples=len(path), min_clearance_m=float(worst.min()), flagged=flagged)


def print_report(rep, warn_m=0.03):
    print(f"[sim_check] {rep['n_samples']} poses checked in the gantry sim "
          f"(arm bare, other arm at its given pose).")
    if not rep["flagged"]:
        print(f"[sim_check] OK: no link comes within {warn_m * 100:.0f} cm of the table / column / "
              f"gantry / other arm beyond where it starts.")
        return True
    print(f"[sim_check] WARNING: {len(rep['flagged'])} close approaches (< {warn_m * 100:.0f} cm):")
    for f in rep["flagged"][:10]:
        print(f"  {f['link']:>22s} vs {f['obstacle']:<22s} {f['clearance_m'] * 100:6.1f} cm "
              f"(start {f['start_clearance_m'] * 100:.1f} cm) at q={f['q']}")
    return False
