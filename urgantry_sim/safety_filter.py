"""Safety filter for the gantry arms: flange force trip + contact bubbles.

Two layers, run inside the 500 Hz control loop (SafetyFilter.step replaces
URArmController.step):

1. Flange force trip (per arm). The wrist F/T sensor at the flange
   ({side}_ft_force) measures the wrench between wrist_3 and the adapter + hand.
   FlangeForceEstimator turns it into ONE vector: the external force on the hand,
   in the world frame,

       F_ext = m_p (a_com - g) - R_site f_sensor

   (payload weight and inertia removed, m_p = adapter + hand mass, a_com = the
   payload's COM acceleration, treating the hand as rigid on the flange), low-passed and delayed like a real sensor
   stream. When |F_ext| stays above `force_threshold` for `trip_samples`
   consecutive samples, that arm trips into gravity-compensation mode
   (URArmController.set_freedrive): the PD torque and friction compensation
   are removed and only gravity compensation remains, so whatever keeps pushing
   on the hand back-drives the arm. The joints' Coulomb friction is cancelled
   in the direction of the measured push (yield assist), their viscous
   friction is left to damp the motion. The trip is latched until rearm(side).

2. Contact bubbles (both arms). Capsules around each arm's links and hand, and
   boxes around the table and the gantry stand, each inflated by a margin. When
   two bubbles overlap and their surfaces close faster than a braking curve
   allows, v_allow(d) = sqrt(contact_speed^2 + 2 brake_decel d) with d the
   distance between the bare primitives, the moving arm is slowed: its servo
   target rate is scaled down and a Cartesian damper acts on the excess closing
   speed along the contact normal. Below the curve nothing happens, so ordinary
   motion and slow contact (grasping, touching the table) are left alone; the
   bubbles only stop a hand from arriving so fast that the fingers break
   before the force trip can react (contact lands at <= contact_speed).

Typical use:

    arms = URArmController(model)
    safety = SafetyFilter(model, arms)
    arms.reset(data); safety.reset(data)
    for ...:
        arms.set_target(side, q)
        safety.step(model, data)        # = mj_step1, bubbles, control, mj_step2, trip check
        safety.state["right"].tripped, safety.force_ext["right"], ...
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

try:
    from .ur_controller import URArmController, SIDES
    from . import build_urgantry as B
except ImportError:   # run from inside urgantry_sim/
    from ur_controller import URArmController, SIDES
    import build_urgantry as B


# ---------------------------------------------------------------- thresholds
# Wuji Hand 1 load ratings (vendor listings; no official datasheet exists):
# single-finger hook grip 3 kg, whole-hand static grasp / hook 10 kg, fingertip
# force 15 N. Above these the finger linkages and gear trains are outside what
# the maker rates them for.
WUJI_FINGER_LOAD_LIMIT_N = 3.0 * 9.81      # 29.4 N on one finger
WUJI_HAND_LOAD_LIMIT_N = 10.0 * 9.81       # 98 N on the whole hand

# Flange force trip, tuned in scripts/safety/run_scenarios.py: above the peak
# filtered |F_ext| of a tabletop cube grasp (incl. pressing on the table) and
# below the single-finger limit, leaving room for the overshoot while the arm
# goes limp.
FORCE_THRESHOLD_N = 22.0


@dataclass
class SafetyConfig:
    force_threshold: float = FORCE_THRESHOLD_N   # N, |F_ext| that trips an arm
    trip_samples: int = 3            # consecutive samples above threshold (6 ms at 500 Hz)
    sensor_cutoff_hz: float = 50.0   # first-order low-pass on the F/T stream
    sensor_delay_steps: int = 2      # transport delay, physics steps (4 ms)
    # Payload inertia removed from F_ext: "hand" = every adapter/hand link's own
    # acceleration (finger states come from the hand's 1 kHz joint encoders),
    # "rigid" = hand treated as rigid on the flange (flange kinematics only;
    # reads finger swing during hard braking as force), "off" = weight only.
    inertia_comp: str = "hand"
    # Gravity-comp mode: friction compensation steered by the measured external
    # force (tau_ext = J^T F_ext) instead of by velocity, so even a small push
    # breaks the joints' stiction and back-drives the arm. Viscous joint
    # friction is left uncompensated and damps the motion.
    yield_assist: bool = True
    yield_torque_eps: float = 0.5    # N m of external joint torque for full stiction comp
    # bubbles: inside overlapping bubbles the closing speed may not exceed
    #   v_allow(d) = sqrt(contact_speed^2 + 2 brake_decel d),
    # d = distance between the bare (un-inflated) primitives. Fast motion is
    # only touched near an obstacle, and any contact lands at <= contact_speed.
    bubbles: bool = True
    contact_speed: float = 0.15          # m/s, max closing speed at contact (finger impact limit)
    brake_decel: float = 3.0             # m/s^2, deceleration the allowed-speed curve assumes
    brake_gain: float = 1500.0           # N per (m/s) of excess closing speed
    brake_force_max: float = 250.0       # N, cap on the Cartesian brake force per contact pair
    arm_margin: float = 0.03             # m, bubble inflation of arm links
    hand_margin: float = 0.05            # m, bubble inflation of the hands
    env_margin: float = 0.05             # m, bubble inflation of table and stand


# Arm bubble capsules: (body, from, to, radius) in the body frame, following the
# UR collision geoms in ur7e.xml. The hand capsule is in the flange-adapter frame
# (= flange frame), fitted to the open Wuji/Sharpa hand's vertices: the hand
# extends 2-22 cm out along the flange axis, +-3 cm thick, -13..+6 cm wide.
ARM_CAPSULES = (
    ("upper_arm_link", (0, 0, 0), (0, 0, 0.425), 0.065),
    ("forearm_link", (0, 0.08, 0), (0, 0, 0.0), 0.06),
    ("forearm_link", (0, 0, 0), (0, 0, 0.392), 0.045),
    ("wrist_1_link", (0, 0, 0), (0, 0.127, 0), 0.05),
    ("wrist_2_link", (0, 0, 0), (0, 0, 0.1), 0.05),
)
HAND_CAPSULE = ("flange_adapter", (0, -0.02, 0.06), (0, -0.02, 0.17), 0.075)


def _env_boxes():
    """(name, center, half extents) of the fixed obstacles: board top, column, head."""
    t0, t1 = B.TABLE_Y0, B.Y1
    board = ("table", (0.0, (t0 + t1) / 2, B.TABLE_H + B.BOARD_T / 2 - 0.02),
             (B.HALF_LEN, (t1 - t0) / 2, B.BOARD_T / 2 + 0.02))
    col_z0 = B.TABLE_H + B.PLATE_T
    column = ("column", (0.0, B.COL_Y, (col_z0 + B.COL_TOP_Z) / 2),
              (B.COL_HALF, B.COL_HALF, (B.COL_TOP_Z - col_z0) / 2))
    head = ("head", (0.0, B.COL_Y, B.HEAD_Z), (B.HEAD_HALF_X, B.HEAD_HALF_Y, B.HEAD_T / 2))
    return [board, column, head]


# ============================================================ force estimator
class FlangeForceEstimator:
    """External force on one hand, from the flange F/T sensor alone (plus the
    arm's own kinematics for the payload's weight and acceleration, as a real
    F/T driver does with its tool-mass setting)."""

    def __init__(self, model: mujoco.MjModel, side: str, cfg: SafetyConfig):
        self.cfg = cfg
        self.body = model.body(f"{side}_flange_adapter").id
        self.site = model.site(f"{side}_ft_site").id
        s = model.sensor(f"{side}_ft_force")
        self.adr = s.adr[0]
        self.mass = float(model.body_subtreemass[self.body])
        self.links = [b for b in range(model.nbody)
                      if b == self.body or self._descends(model, b, self.body)]
        self.link_mass = model.body_mass[self.links].copy()
        self.g = model.opt.gravity.copy()
        self.dt = model.opt.timestep
        self.alpha = 1.0 - np.exp(-2 * np.pi * cfg.sensor_cutoff_hz * self.dt)
        self.reset()

    @staticmethod
    def _descends(model, b, root):
        while b > 0:
            b = model.body_parentid[b]
            if b == root:
                return True
        return False

    def reset(self):
        self.filtered = np.zeros(3)
        self.raw = np.zeros(3)
        self._queue = []
        self._acc = np.zeros(6)

    def update(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        """Call once per physics step right after mj_step2: sensordata, cacc and
        the kinematics are then all from the same (pre-integration) instant.
        Returns the delayed, filtered external force (world frame, N)."""
        R = data.site_xmat[self.site].reshape(3, 3)
        f_world = R @ data.sensordata[self.adr:self.adr + 3]
        if self.cfg.inertia_comp == "hand":
            # Sum of m_i (a_i - g) over the adapter and every hand link, each at
            # its own COM. mj_objectAcceleration reads cacc, whose base
            # acceleration is -g, so it already returns a_i - g.
            ma = np.zeros(3)
            for b, mb in zip(self.links, self.link_mass):
                mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_BODY, b, self._acc, 0)
                ma += mb * self._acc[3:]
            f_ext = ma - f_world
        elif self.cfg.inertia_comp == "rigid":
            # Payload treated as rigid on the flange (what a real F/T driver can
            # compute from joint states): flange-body acceleration carried to the
            # payload COM (mj_objectAcceleration returns a - g, see above).
            mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_XBODY,
                                         self.body, self._acc, 0)
            alpha, a_o = self._acc[:3].copy(), self._acc[3:].copy()
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY,
                                     self.body, self._acc, 0)
            w = self._acc[:3]
            r = data.subtree_com[self.body] - data.xpos[self.body]
            a_com = a_o + np.cross(alpha, r) + np.cross(w, np.cross(w, r))
            f_ext = self.mass * a_com - f_world
        else:
            f_ext = -f_world - self.mass * self.g
        self.raw = f_ext
        self._queue.append(f_ext)
        delayed = self._queue.pop(0) if len(self._queue) > self.cfg.sensor_delay_steps else self._queue[0]
        self.filtered = self.filtered + self.alpha * (delayed - self.filtered)
        return self.filtered


# ================================================================== bubbles
@dataclass
class BubbleHit:
    side: str              # arm being slowed
    part: str              # its capsule ("upper_arm_link", ..., "hand")
    other: str             # obstacle ("table", "column", "head", "left:hand", ...)
    gap: float             # m, bubble surface gap (<0 = overlapping)
    distance: float        # m, gap between the bare primitives (bubble margins removed)
    closing_speed: float   # m/s, >0 = approaching
    point: np.ndarray      # world point on the arm capsule axis
    normal: np.ndarray     # unit, from obstacle toward the arm point
    body: int


def _seg_seg(p1, q1, p2, q2):
    """Closest points between segments p1q1 and p2q2 (Ericson, RTCD 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    denom = a * e - b * b
    s = np.clip((b * f - c * e) / denom, 0, 1) if denom > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return p1 + d1 * s, p2 + d2 * t


def _box_sdf(points, center, half):
    """Signed distance from points (n,3) to an axis-aligned box, plus the
    outward gradient (n,3)."""
    q = np.abs(points - center) - half
    outside = np.maximum(q, 0)
    d_out = np.linalg.norm(outside, axis=1)
    d_in = np.minimum(q.max(axis=1), 0)
    sdf = d_out + d_in
    grad = np.zeros_like(points)
    sgn = np.sign(points - center)
    out = d_out > 1e-9
    grad[out] = outside[out] / d_out[out, None] * sgn[out]
    inside = ~out
    if inside.any():
        k = q[inside].argmax(axis=1)
        grad[np.where(inside)[0], k] = sgn[inside, k]
    return sdf, grad


class ContactBubbles:
    """Capsule bubbles on both arms + hands, box bubbles on the table and stand."""

    N_SAMPLES = 9    # points along a capsule axis for capsule-box distance

    def __init__(self, model: mujoco.MjModel, cfg: SafetyConfig, sides=SIDES):
        self.cfg = cfg
        self.sides = tuple(sides)
        self.caps = []    # (side, part, body id, a_local, b_local, radius incl. margin)
        self.margin = {}  # (side, part) -> its bubble margin
        for s in self.sides:
            for body, a, b, r in ARM_CAPSULES:
                self.caps.append((s, body, model.body(f"{s}_{body}").id,
                                  np.array(a, float), np.array(b, float), r + cfg.arm_margin))
                self.margin[(s, body)] = cfg.arm_margin
            body, a, b, r = HAND_CAPSULE
            self.caps.append((s, "hand", model.body(f"{s}_{body}").id,
                              np.array(a, float), np.array(b, float), r + cfg.hand_margin))
            self.margin[(s, "hand")] = cfg.hand_margin
        self.boxes = [(n, np.array(c), np.array(h) + cfg.env_margin) for n, c, h in _env_boxes()]
        self._vel = np.zeros(6)
        self.world = []   # per-step world capsules, for drawing

    def _world_caps(self, data):
        out = []
        for side, part, bid, a, b, r in self.caps:
            R = data.xmat[bid].reshape(3, 3)
            p = data.xpos[bid]
            out.append((side, part, bid, p + R @ a, p + R @ b, r))
        self.world = out
        return out

    def _point_vel(self, model, data, bid, point):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, self._vel, 0)
        w, v = self._vel[:3], self._vel[3:]
        return v + np.cross(w, point - data.xpos[bid])

    def check(self, model, data) -> list[BubbleHit]:
        """All overlapping bubble pairs with their closing speeds (needs kinematics)."""
        hits = []
        caps = self._world_caps(data)
        lam = np.linspace(0, 1, self.N_SAMPLES)[:, None]
        # arm/hand vs table and stand
        for side, part, bid, a, b, r in caps:
            pts = a + lam * (b - a)
            for name, c, h in self.boxes:
                if part != "hand" and part != "wrist_2_link" and name != "table":
                    # Upper arm and forearm live next to their own mount on the head;
                    # only the wrist and hand are checked against the stand.
                    continue
                sdf, grad = _box_sdf(pts, c, h)
                k = int(sdf.argmin())
                gap = sdf[k] - r
                if gap < 0:
                    n = grad[k]
                    v = self._point_vel(model, data, bid, pts[k])
                    dist = gap + self.margin[(side, part)] + self.cfg.env_margin
                    hits.append(BubbleHit(side, part, name, gap, dist, float(-v @ n), pts[k], n, bid))
        # arm vs the other arm
        if len(self.sides) == 2:
            left = [c for c in caps if c[0] == self.sides[0]]
            right = [c for c in caps if c[0] == self.sides[1]]
            for s1, p1, b1, a1, e1, r1 in left:
                for s2, p2, b2, a2, e2, r2 in right:
                    x1, x2 = _seg_seg(a1, e1, a2, e2)
                    dvec = x1 - x2
                    dist = np.linalg.norm(dvec)
                    gap = dist - r1 - r2
                    if gap < 0:
                        n = dvec / dist if dist > 1e-9 else np.array([0, 0, 1.0])
                        rel = self._point_vel(model, data, b1, x1) - self._point_vel(model, data, b2, x2)
                        closing = float(-rel @ n)
                        bare = gap + self.margin[(s1, p1)] + self.margin[(s2, p2)]
                        hits.append(BubbleHit(s1, p1, f"{s2}:{p2}", gap, bare, closing, x1, n, b1))
                        hits.append(BubbleHit(s2, p2, f"{s1}:{p1}", gap, bare, closing, x2, -n, b2))
        return hits


# ============================================================ safety filter
@dataclass
class ArmSafetyState:
    tripped: bool = False
    trip_time: float | None = None
    above: int = 0
    slowing: bool = False
    speed_scale: float = 1.0
    worst_closing: float = 0.0


class SafetyFilter:
    def __init__(self, model: mujoco.MjModel, arms: URArmController,
                 config: SafetyConfig | None = None, sides=SIDES):
        self.cfg = config or SafetyConfig()
        if B.hand_type(model) != "wuji" and config is None:
            import warnings
            warnings.warn("SafetyFilter defaults (22 N trip, 0.15 m/s contact speed) are tuned "
                          "for Wuji hands; pass a SafetyConfig tuned for this hand.")
        self.arms = arms
        self.sides = tuple(sides)
        self.est = {s: FlangeForceEstimator(model, s, self.cfg) for s in self.sides}
        self.bubbles = ContactBubbles(model, self.cfg, self.sides) if self.cfg.bubbles else None
        self.state = {s: ArmSafetyState() for s in self.sides}
        self.hits: list[BubbleHit] = []
        self._jacp = np.zeros((3, model.nv))
        self.enabled_force = True

    # ---------------------------------------------------------------- api
    def reset(self, data: mujoco.MjData) -> None:
        for s in self.sides:
            self.est[s].reset()
            self.state[s] = ArmSafetyState()
            self.arms.set_freedrive(s, False)
            self.arms.speed_scale[s] = 1.0
            self.arms.extra_torque[s] = np.zeros(6)

    def rearm(self, side: str, data: mujoco.MjData) -> None:
        """Leave gravity-comp mode and hold the arm where it is now."""
        self.arms.set_freedrive(side, False, data)
        self.state[side].tripped = False
        self.state[side].above = 0

    @property
    def force_ext(self) -> dict:
        """{side: (3,) filtered external force on the hand, world frame, N}."""
        return {s: self.est[s].filtered for s in self.sides}

    def _apply_yield(self, model, data):
        if not self.cfg.yield_assist:
            return
        for s in self.sides:
            if not self.state[s].tripped:
                continue
            est = self.est[s]
            mujoco.mj_jacSite(model, data, self._jacp, None, est.site)
            dof = self.arms.dof[s]
            tau_ext = self._jacp[:, dof].T @ est.filtered
            self.arms.extra_torque[s] = self.arms.extra_torque[s] + \
                self.arms.fc[s] * np.tanh(tau_ext / self.cfg.yield_torque_eps)

    def allowed_speed(self, distance: float) -> float:
        """Closing speed allowed at `distance` (m) between bare bubble primitives."""
        c = self.cfg
        return float(np.sqrt(c.contact_speed ** 2 + 2 * c.brake_decel * max(distance, 0.0)))

    def force_mag(self, side: str) -> float:
        return float(np.linalg.norm(self.est[side].filtered))

    # ------------------------------------------------------------- the loop
    def step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        mujoco.mj_step1(model, data)
        self._apply_bubbles(model, data)
        self.arms.apply(model, data)
        mujoco.mj_step2(model, data)
        for s in self.sides:
            f = self.est[s].update(model, data)
            st = self.state[s]
            if not self.enabled_force or st.tripped:
                continue
            st.above = st.above + 1 if np.linalg.norm(f) > self.cfg.force_threshold else 0
            if st.above >= self.cfg.trip_samples:
                st.tripped, st.trip_time = True, float(data.time)
                self.arms.set_freedrive(s, True, data)

    def _apply_bubbles(self, model, data):
        for s in self.sides:
            self.arms.speed_scale[s] = 1.0
            self.arms.extra_torque[s] = np.zeros(6)
            self.state[s].slowing = False
            self.state[s].worst_closing = 0.0
        if self.bubbles is None:
            self._apply_yield(model, data)
            self.hits = []
            return
        self._apply_yield(model, data)
        self.hits = self.bubbles.check(model, data)
        for h in self.hits:
            st = self.state[h.side]
            st.worst_closing = max(st.worst_closing, h.closing_speed)
            vmax = self.allowed_speed(h.distance)
            if h.closing_speed <= vmax:
                continue
            st.slowing = True
            # 1) slow the servo target in proportion to the overspeed
            self.arms.speed_scale[h.side] = min(self.arms.speed_scale[h.side],
                                                vmax / h.closing_speed)
            # 2) Cartesian damper on the excess closing speed, along the normal
            f = min(self.cfg.brake_gain * (h.closing_speed - vmax), self.cfg.brake_force_max)
            mujoco.mj_jac(model, data, self._jacp, None, h.point, h.body)
            dof = self.arms.dof[h.side]
            self.arms.extra_torque[h.side] = self.arms.extra_torque[h.side] + \
                self._jacp[:, dof].T @ (f * h.normal)
