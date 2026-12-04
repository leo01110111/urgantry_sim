"""Safety-filter scenarios: run, measure, render.

    MUJOCO_GL=egl uv run python scripts/safety/run_scenarios.py [--only NAME ...] [--no-render]

Writes per-scenario logs (npz), a summary (summary.json) and GIF/MP4 clips to
--out (default media/safety/). Scenarios:

  sensor      flange F/T check: known forces applied to the palm vs the estimate
  grasp       both hands pick a 5 cm cube off the table, safety ON: must not trip
  press       right hand driven slowly down into the table: off vs safety
  backdrive   after a trip, a hand is shoved: the arm yields (gravity-comp mode)
  slam        right hand driven down onto the table at 0.25-1.5 m/s:
              off / force trip only / force trip + bubbles
  arms        both hands swung at each other fast: bubbles off vs on
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "urgantry_sim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_urgantry as B  # noqa: E402
from ur_controller import URArmController  # noqa: E402
from safety_filter import (SafetyFilter, SafetyConfig, WUJI_FINGER_LOAD_LIMIT_N,  # noqa: E402
                           WUJI_HAND_LOAD_LIMIT_N)
import sim_utils as U  # noqa: E402

SIDES = ("left", "right")


def rot(axis, deg):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.array(axis, float), np.deg2rad(deg))
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, q)
    return M.reshape(3, 3)


MIRROR = np.diag([-1.0, 1.0, 1.0])

# Tabletop grasps found by a grid search over hand orientation and cube offset
# (scripts/safety/grasp_search.py): among the ones that lift the cube, those
# with the least force on the hand. Hand rolled -90 deg about the finger axis
# (thumb and fingers pinch sideways), fingers pitched down, cube at OFFSET in
# the flange frame (left: mirrored), pre-curl 0.3, close to 1.0.
GRASP = {"right": dict(roll=-90.0, pitch=-50.0, offset=(0.0, -0.035, 0.14)),
         "left": dict(roll=-90.0, pitch=-55.0, offset=(-0.02, -0.035, 0.135))}
GRASP_PRE, GRASP_CLOSE = 0.3, 1.0
CUBE_POS = {"right": np.array([0.36, 0.12, B.BLOCK_REST_Z]),
            "left": np.array([-0.36, 0.12, B.BLOCK_REST_Z])}


def grasp_rotation(model, data, side, roll=None, pitch=None):
    """Flange orientation for the grasp, built from the home flange frame (the
    left arm's roll is mirrored)."""
    g = GRASP[side]
    roll = g["roll"] if roll is None else roll
    pitch = g["pitch"] if pitch is None else pitch
    R0 = data.site_xmat[model.site(f"{side}_ft_site").id].reshape(3, 3)
    return rot([1, 0, 0], pitch) @ rot([0, 1, 0], roll if side == "right" else -roll) @ R0


def grasp_flange(model, data, side, roll=None, pitch=None, offset=None):
    R = grasp_rotation(model, data, side, roll, pitch)
    off = np.array(GRASP[side]["offset"] if offset is None else offset, float)
    if side == "left":
        off = MIRROR @ off
    return R, CUBE_POS[side] - R @ off


# ================================================================ the runner
class Sim:
    """Scene + controller + safety filter + per-step logging + optional video."""

    def __init__(self, mode="full", cfg: SafetyConfig | None = None, props=False,
                 two_cubes=False, max_joint_speed=0.5, render=None, cam=None):
        # Wuji hands: the force threshold and contact speed are tuned on Wuji ratings.
        spec = B.build_spec(spawn_props=props, hand="wuji")
        if two_cubes:
            # The scene has one block; add a second for the left hand (the tray is
            # moved out of the way below).
            b2 = spec.worldbody.add_body(name="block_left", pos=list(CUBE_POS["left"]))
            b2.add_freejoint(name="block_left_joint")
            b2.add_geom(name="block_left", type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[B.BLOCK_HALF] * 3, rgba=[0.85, 0.35, 0.15, 1],
                        mass=0.05, friction=[1.0, 0.01, 0.001])
        self.m = m = spec.compile()
        self.d = d = mujoco.MjData(m)
        B.set_initial_pose(m, d)
        if two_cubes:
            for j, p in (("block_joint", CUBE_POS["right"]), ("block_left_joint", CUBE_POS["left"]),
                         ("cardboard_box_joint", np.array([0.0, 0.22, B.BOX_INIT_POS[2]]))):
                a = m.joint(j).qposadr[0]
                d.qpos[a:a + 7] = [*p, 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        self.arms = URArmController(m, max_joint_speed=max_joint_speed)
        cfg = cfg or SafetyConfig()
        if mode == "off":
            cfg = replace(cfg, bubbles=False)
        elif mode == "force":
            cfg = replace(cfg, bubbles=False)
        self.mode = mode
        self.safety = SafetyFilter(m, self.arms, cfg)
        self.safety.enabled_force = mode != "off"
        self.arms.reset(d)
        self.safety.reset(d)
        self.hc = U.HandContacts(m)
        self.log = {k: [] for k in ("t", "F_left", "F_right", "trip_left", "trip_right",
                                    "slow_left", "slow_right", "finger_left", "finger_right",
                                    "net_left", "net_right", "speed_left", "speed_right",
                                    "closing_left", "closing_right")}
        self.renderer = None
        self.frames = []
        if render:
            w, h = render
            self.renderer = mujoco.Renderer(m, h, w)
            self.cam = cam
        self.render_every = 20   # 25 fps of sim time at 2 ms steps
        self.k = 0
        self.title = ""
        self._v = np.zeros(6)

    # ------------------------------------------------------------- helpers
    def place_arm(self, side, q, closure=None):
        """Teleport an arm (and optionally its hand) to a pose and hold it there."""
        qa, _, _ = U.arm_ids(self.m, side)
        self.d.qpos[qa] = q
        self.d.qvel[:] = 0
        if closure is not None:
            B.set_hand(self.m, self.d, side, closure)
            ids = [self.m.actuator(n).id for n in B.hand_actuators(self.m, side)]
            self.d.qpos[[self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]] for i in ids]] = self.d.ctrl[ids]
        mujoco.mj_forward(self.m, self.d)
        self.arms.reset(self.d)
        self.safety.reset(self.d)

    def hand_speed(self, side):
        sid = self.m.site(f"{side}_ft_site").id
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, sid, self._v, 0)
        return float(np.linalg.norm(self._v[3:]))

    def step(self, n=1, every=None):
        for _ in range(n):
            if every:
                every(self)
            self.safety.step(self.m, self.d)
            self._record()
            self.k += 1
            if self.renderer is not None and self.k % self.render_every == 0:
                self.frames.append(self.render())

    def run(self, T, every=None):
        self.step(int(round(T / self.m.opt.timestep)), every)

    def _record(self):
        L, d = self.log, self.d
        L["t"].append(d.time)
        cont = self.hc.measure(d)
        for s in SIDES:
            st = self.safety.state[s]
            L[f"F_{s}"].append(self.safety.est[s].filtered.copy())
            L[f"trip_{s}"].append(st.tripped)
            L[f"slow_{s}"].append(st.slowing)
            L[f"finger_{s}"].append(max(cont[s][f"f{i}"] for i in range(1, 6)))
            L[f"net_{s}"].append(float(np.linalg.norm(cont[s]["vec"])))
            L[f"speed_{s}"].append(self.hand_speed(s))
            L[f"closing_{s}"].append(st.worst_closing)

    def arrays(self):
        return {k: np.array(v) for k, v in self.log.items()}

    # ------------------------------------------------------------ rendering
    def render(self):
        r, m, d = self.renderer, self.m, self.d
        r.update_scene(d, self.cam)
        scn = r.scene
        thr = self.safety.cfg.force_threshold

        def add(gtype, size, pos, mat, rgba):
            if scn.ngeom >= scn.maxgeom:
                return None
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                                np.asarray(mat, float).flatten(), np.asarray(rgba, np.float32))
            scn.ngeom += 1
            return g

        # bubbles
        if self.safety.bubbles is not None:
            hit_parts = {(h.side, h.part): h for h in self.safety.hits}
            slow_parts = {(h.side, h.part) for h in self.safety.hits
                          if h.closing_speed > self.safety.allowed_speed(h.distance)}
            for side, part, bid, a, b, rad in self.safety.bubbles.world:
                key = (side, part)
                idle_a = 0.12 if part == "hand" else 0.05
                rgba = ([1.0, 0.15, 0.1, 0.35] if key in slow_parts else
                        [1.0, 0.75, 0.1, 0.20] if key in hit_parts else [0.3, 0.6, 1.0, idle_a])
                g = add(mujoco.mjtGeom.mjGEOM_CAPSULE, [rad, 0, 0], [0, 0, 0], np.eye(3), rgba)
                if g is not None:
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, a, b)
            env_hit = {h.other for h in self.safety.hits}
            for name, c, h in self.safety.bubbles.boxes:
                if name == "head":
                    continue
                rgba = [1.0, 0.75, 0.1, 0.18] if name in env_hit else [0.3, 0.6, 1.0, 0.06]
                if name == "table":
                    # only the bubble's top face over the board, as a thin sheet
                    top = c[2] + h[2]
                    add(mujoco.mjtGeom.mjGEOM_BOX, [h[0], h[1], 0.001], [c[0], c[1], top],
                        np.eye(3), rgba)
                else:
                    add(mujoco.mjtGeom.mjGEOM_BOX, h, c, np.eye(3), rgba)
        # force arrows (external force on each hand), 1 cm per N
        for s in SIDES:
            F = self.safety.est[s].filtered
            mag = np.linalg.norm(F)
            if mag < 0.5:
                continue
            p = d.site(f"{s}_ft_site").xpos + d.site(f"{s}_ft_site").xmat.reshape(3, 3) @ [0, -0.02, 0.11]
            rgba = [0.9, 0.1, 0.1, 1] if mag > thr else [0.1, 0.8, 0.2, 1]
            g = add(mujoco.mjtGeom.mjGEOM_ARROW, [0.01, 0, 0], [0, 0, 0], np.eye(3), rgba)
            if g is not None:
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.008, p, p + F * 0.01)
        img = r.render().copy()
        return self._overlay(img)

    def _overlay(self, img):
        h, w = img.shape[:2]
        thr = self.safety.cfg.force_threshold
        pad = 6
        lines = [(f"{self.title}", (255, 255, 255))]
        for s in SIDES:
            st = self.safety.state[s]
            F = np.linalg.norm(self.safety.est[s].filtered)
            fing = self.log[f"finger_{s}"][-1] if self.log[f"finger_{s}"] else 0.0
            if self.mode == "off":
                status, col = "NO SAFETY", (200, 200, 200)
            elif st.tripped:
                status, col = "TRIPPED -> gravity comp", (255, 80, 60)
            elif st.slowing:
                status, col = "bubble: SLOWING", (255, 170, 40)
            else:
                status, col = "armed", (120, 230, 120)
            lines.append((f"{s:5s} |F|={F:5.1f}N (trip {thr:.0f})  finger {fing:5.1f}N  {status}", col))
        lines.append((f"t={self.d.time:5.2f}s  finger limit {WUJI_FINGER_LOAD_LIMIT_N:.1f}N", (220, 220, 220)))
        fs = 0.52 * w / 640
        lh = int(21 * w / 640)
        cv2.rectangle(img, (0, 0), (w, lh * len(lines) + pad), (0, 0, 0), -1)
        for i, (txt, col) in enumerate(lines):
            cv2.putText(img, txt, (pad, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
        return img


def camera(lookat, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


def summarize(a, sides=SIDES):
    out = {}
    for s in sides:
        trip = a[f"trip_{s}"]
        out[s] = {
            "peak_F_est": float(np.linalg.norm(a[f"F_{s}"], axis=1).max()),
            "peak_finger": float(a[f"finger_{s}"].max()),
            "peak_net_contact": float(a[f"net_{s}"].max()),
            "tripped": bool(trip.any()),
            "trip_time": float(a["t"][trip.argmax()]) if trip.any() else None,
            "slowed_steps": int(a[f"slow_{s}"].sum()),
            "peak_hand_speed": float(a[f"speed_{s}"].max()),
        }
    return out


# ================================================================ scenarios
def sc_sensor(args):
    """Known forces on the palm vs the estimate; arm holding, then moving."""
    sim = Sim(mode="force", cfg=SafetyConfig(force_threshold=1e9, bubbles=False))
    sim.run(0.5)
    rows = []
    palm = sim.m.body("right_hand_palm_link").id
    for F in ([0, 0, 10.0], [5, -8, 3], [0, 0, -25], [12, 0, 0], [-4, 15, -9]):
        sim.d.xfrc_applied[palm, :3] = F
        sim.run(0.6)
        est = sim.safety.est["right"].filtered.copy()
        rows.append({"applied": F, "estimate": est.round(3).tolist(),
                     "error_N": float(np.linalg.norm(est - F))})
    sim.d.xfrc_applied[:] = 0
    sim.run(0.5)
    rest = sim.safety.est["right"].filtered.copy()
    weight = sim.safety.est["right"].mass * 9.81
    raw = sim.d.sensor("right_ft_force").data.copy()
    # contact ground truth: press palm-down hand on the table, compare to the
    # summed contact force on the hand
    sim2 = Sim(mode="force", cfg=SafetyConfig(force_threshold=1e9, bubbles=False))
    R, start, z_touch = _press_plan(sim2, "right", 0.0)
    q0, _ = U.flange_ik(sim2.m, sim2.d, "right", [start[0], start[1], z_touch + 0.01], R)
    sim2.place_arm("right", q0, GRASP_PRE)
    q1, _ = U.flange_ik(sim2.m, sim2.d, "right", [start[0], start[1], z_touch - 0.01], R, q0=q0)
    sim2.arms.set_target("right", q1)
    sim2.run(4.0)
    a = sim2.arrays()
    est = a["F_right"][-200:].mean(0)
    sim2.d.xfrc_applied[:] = 0
    cont = sim2.hc.measure(sim2.d)["right"]["vec"]
    return {"applied_force_check": rows,
            "rest_estimate": rest.round(4).tolist(),
            "raw_sensor_at_rest_N": raw.round(3).tolist(), "payload_weight_N": weight,
            "table_press": {"estimate_N": est.round(3).tolist(),
                            "contact_sum_N": np.asarray(cont).round(3).tolist()}}


def sc_grasp(args, render=None):
    cam = camera([0, 0.08, 0.84], 1.2, -90, -28)
    sim = Sim(mode="full", props=True, two_cubes=True, render=render, cam=cam)
    sim.title = "Tabletop cube grasp, safety ON (must not trip)"
    plan = {}
    for s in SIDES:
        R, fl = grasp_flange(sim.m, sim.d, s)
        q_pre, e1 = U.flange_ik(sim.m, sim.d, s, fl + [0, 0, 0.08], R)
        q_dn, e2 = U.flange_ik(sim.m, sim.d, s, fl, R, q0=q_pre)
        q_up, e3 = U.flange_ik(sim.m, sim.d, s, fl + [0, 0, 0.12], R, q0=q_dn)
        plan[s] = (q_pre, q_dn, q_up)
    for s in SIDES:
        sim.place_arm(s, plan[s][0], GRASP_PRE)
    sim.run(0.5)
    for s in SIDES:
        sim.arms.set_target(s, plan[s][1])
    sim.run(2.0)
    for s in SIDES:
        B.set_hand(sim.m, sim.d, s, GRASP_CLOSE)
    sim.run(1.5)
    for s in SIDES:
        sim.arms.set_target(s, plan[s][2])
    sim.run(2.5)
    a = sim.arrays()
    res = summarize(a)
    res["right"]["cube_lift_m"] = float(sim.d.body("block").xpos[2] - B.BLOCK_REST_Z)
    res["left"]["cube_lift_m"] = float(sim.d.body("block_left").xpos[2] - B.BLOCK_REST_Z)
    return res, a, sim.frames


def _press_plan(sim, side, depth):
    """Fingers pre-curled and pointing down (grasp orientation), straight down
    over bare table to `depth` below first contact."""
    R = grasp_rotation(sim.m, sim.d, side)
    start = np.array([0.36 if side == "right" else -0.36, 0.10, 0.0])
    # flange height at which the lowest point of the pre-curled hand meets the board:
    q, _ = U.flange_ik(sim.m, sim.d, side, start + [0, 0, 1.0], R)
    sim.place_arm(side, q, GRASP_PRE)
    low = _hand_min_z(sim, side)
    z_touch = 1.0 - (low - B.BOARD_TOP)
    return R, start, z_touch


def _hand_min_z(sim, side):
    m, d = sim.m, sim.d
    zs = []
    for g in range(m.ngeom):
        if g in sim.hc.part and sim.hc.part[g][0] == side and m.geom_contype[g] and m.geom_type[g] == 7:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            zs.append((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())
    return min(zs)


def _line_path(sim, side, R, p0, p1, n):
    """Joint-space path for a straight flange line p0 -> p1 (n IK points)."""
    qs = []
    q = None
    for p in np.linspace(p0, p1, n):
        q, _ = U.flange_ik(sim.m, sim.d, side, p, R, q0=q, iters=100)
        qs.append(q)
    return np.array(qs)


def sc_press(args, mode, render=None):
    """Drive the pre-curled hand down into the table at 3 cm/s, 15 cm past contact."""
    cam = camera([0.36, 0.10, 0.86], 0.8, -125, -8)
    sim = Sim(mode=mode, render=render, cam=cam)
    sim.title = f"Slow press into table (3 cm/s) - safety {'OFF' if mode == 'off' else 'ON'}"
    R, start, z_touch = _press_plan(sim, "right", 0.06)
    p0 = np.array([start[0], start[1], z_touch + 0.04])
    p1 = np.array([start[0], start[1], z_touch - 0.15])
    q0, _ = U.flange_ik(sim.m, sim.d, "right", p0, R)
    sim.place_arm("right", q0, GRASP_PRE)
    path = _line_path(sim, "right", R, p0, p1, 101)
    v = 0.03
    T = np.linalg.norm(p1 - p0) / v
    t0 = sim.d.time

    def feed(s):
        if s.safety.state["right"].tripped:
            return
        u = min((s.d.time - t0) / T, 1.0)
        s.arms.set_target("right", path[int(round(u * 100))])
    sim.run(0.3)
    sim.run(T + 1.5, feed)
    a = sim.arrays()
    return summarize(a), a, sim.frames


def sc_backdrive(args, render=None):
    """Trip the right arm by pressing on the table, then shove the hand with 8 N
    sideways and 8 N up for 0.4 s: in gravity-comp mode the arm just moves away."""
    cam = camera([0.33, 0.02, 0.95], 1.3, -115, -12)
    sim = Sim(mode="full", render=render, cam=cam)
    sim.title = "After a trip: external shove back-drives the arm"
    R, start, z_touch = _press_plan(sim, "right", 0.06)
    p0 = np.array([start[0], start[1], z_touch + 0.03])
    q0, _ = U.flange_ik(sim.m, sim.d, "right", p0, R)
    sim.place_arm("right", q0, GRASP_PRE)
    q1, _ = U.flange_ik(sim.m, sim.d, "right", p0 - [0, 0, 0.10], R, q0=q0)
    sim.arms.set_target("right", q1)
    sim.run(2.5)
    palm = sim.m.body("right_hand_palm_link").id
    x_before = sim.d.site("right_ft_site").xpos.copy()
    sim.d.xfrc_applied[palm, :3] = [-8.0, 0, 8.0]
    sim.run(0.4)
    sim.d.xfrc_applied[palm, :3] = 0
    sim.run(1.2)
    moved = sim.d.site("right_ft_site").xpos - x_before
    a = sim.arrays()
    res = summarize(a)
    res["right"]["moved_by_shove_m"] = moved.round(4).tolist()
    return res, a, sim.frames


def sc_slam(args, mode, speed, render=None, cfg=None):
    """Pre-curled hand driven straight down onto the table at `speed` (m/s), the
    command continuing 6 cm below the first-contact height (an operator or policy
    that does not stop)."""
    cam = camera([0.36, 0.10, 0.90], 0.8, -125, -8)
    sim = Sim(mode=mode, cfg=cfg, max_joint_speed=6.0, render=render, cam=cam)
    label = {"off": "no safety", "force": "force trip only", "full": "force trip + bubbles"}[mode]
    sim.title = f"Hand slam at {speed:.2f} m/s - {label} (4x slow-mo)"
    sim.render_every = 5
    R, start, z_touch = _press_plan(sim, "right", 0.06)
    p0 = np.array([start[0], start[1], z_touch + 0.25])
    p1 = np.array([start[0], start[1], z_touch - 0.06])
    q0, _ = U.flange_ik(sim.m, sim.d, "right", p0, R)
    sim.place_arm("right", q0, GRASP_PRE)
    path = _line_path(sim, "right", R, p0, p1, 311)
    T = np.linalg.norm(p1 - p0) / speed
    t0 = sim.d.time + 0.1
    # Accelerate along the line with a short ramp (0.1 s) so the commanded speed
    # is reached before contact.
    ramp = min(0.1, T / 3)

    def s_of_t(t):
        if t < ramp:
            return 0.5 * speed / ramp * t * t
        return 0.5 * speed * ramp + speed * (t - ramp)
    L = np.linalg.norm(p1 - p0)

    def feed(s):
        if s.safety.state["right"].tripped:
            return
        u = np.clip(s_of_t(max(s.d.time - t0, 0)) / L, 0, 1)
        s.arms.set_target("right", path[int(round(u * 310))])
    sim.run(0.1)
    sim.run(T + 0.1 + 1.0, feed)
    a = sim.arrays()
    res = summarize(a)
    # speed when the hand first touched
    touch = np.argmax(a["net_right"] > 0.5)
    res["right"]["impact_speed"] = float(a["speed_right"][max(touch - 1, 0)]) if a["net_right"].max() > 0.5 else None
    res["right"]["commanded_speed"] = speed
    return res, a, sim.frames


def sc_arms(args, mode, render=None):
    """Both hands swung toward each other above the table centre at high speed."""
    cam = camera([0.0, 0.0, 1.0], 1.3, -90, -10)
    cfg = SafetyConfig(bubbles=(mode == "full"))
    sim = Sim(mode=mode, cfg=cfg, max_joint_speed=3.0, render=render, cam=cam)
    sim.title = f"Hands swung at each other - bubbles {'ON' if mode == 'full' else 'OFF'}"
    targets = {}
    for s, x in (("left", -0.02), ("right", 0.02)):
        R = sim.d.site_xmat[sim.m.site(f"{s}_ft_site").id].reshape(3, 3).copy()
        p = np.array([x, 0.05, 1.0])
        targets[s] = U.flange_ik(sim.m, sim.d, s, p, R)[0]
    sim.run(0.2)
    for s in SIDES:
        sim.arms.set_target(s, targets[s])
    sim.run(2.5)
    a = sim.arrays()
    return summarize(a), a, sim.frames


# ================================================================ main
def save_clip(out, name, frames, fps=25):
    if not frames:
        return
    U.save_mp4(out / f"{name}.mp4", frames, fps)
    U.save_gif(out / f"{name}.gif", frames, fps=fps, width=560)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "media" / "safety"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--speeds", nargs="*", type=float,
                    default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5])
    ap.add_argument("--render-speeds", nargs="*", type=float, default=[1.0])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    render = None if args.no_render else (640, 480)
    want = lambda n: not args.only or n in args.only  # noqa: E731
    res_dir = out / "results"
    res_dir.mkdir(exist_ok=True)

    def keep(name, res, a, frames):
        np.savez_compressed(out / "logs" / f"{name}.npz", **a)
        (res_dir / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
        save_clip(out, name, frames)
        print(name, json.dumps(res, default=float)[:300], flush=True)

    if want("sensor"):
        res = sc_sensor(args)
        (res_dir / "sensor.json").write_text(json.dumps(res, indent=1, default=float))
        print("sensor", json.dumps(res, default=float), flush=True)
    if want("grasp"):
        keep("grasp", *sc_grasp(args, render))
    if want("press"):
        for mode in ("off", "full"):
            keep(f"press_{mode}", *sc_press(args, mode, render))
    if want("backdrive"):
        keep("backdrive", *sc_backdrive(args, render))
    if want("slam"):
        for v in args.speeds:
            for mode in ("off", "force", "full"):
                r = render if v in args.render_speeds else None
                keep(f"slam_{mode}_{v:.2f}", *sc_slam(args, mode, v, r))
    if want("arms"):
        for mode in ("off", "full"):
            keep(f"arms_{mode}", *sc_arms(args, mode, render))
    # merge every result written so far into one summary
    summary = {f.stem: json.loads(f.read_text()) for f in sorted(res_dir.glob("*.json"))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
