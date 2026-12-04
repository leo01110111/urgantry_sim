"""Excitation schedule for UR7e system identification (tests A-E of
docs/tuning_procedure.md). Pure numpy, so the real-arm recorder can use it
without MuJoCo.

A schedule is a list of Segments played back to back. Each segment returns the
joint COMMAND q_cmd(t) (absolute, radians); the follower loop rate-limits it to
0.5 rad/s exactly as on the real arm. Every motion is small and slow:

  A  hold        5 s at the pose
  B  steps       per joint: +-0.02, +-0.05, +-0.1 rad, 2 s dwell each
  C  sweeps      per joint: triangle 0 -> +0.2 -> -0.2 -> 0 rad at 0.05/0.1/0.2/0.4 rad/s
  D  chirp       per joint: 0.2 -> 3 Hz log chirp, amplitude min(0.08, 0.35/(2 pi f)) rad
  E  validation  smooth multi-joint motion (30 s) and the same at 20 Hz zero-order
                 hold (20 s, policy-like); first pose only; never used for fitting
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
MAX_JOINT_SPEED = 0.5  # rad/s, the follower's target rate limit

STEP_SIZES = (0.02, 0.05, 0.1)
STEP_DWELL = 2.0
SWEEP_AMP = 0.2
SWEEP_SPEEDS = (0.05, 0.1, 0.2, 0.4)
CHIRP = dict(f0=0.2, f1=3.0, duration=20.0, amp=0.08, vmax=0.35)
HOLD_TIME = 5.0
SETTLE = 1.0


@dataclass
class Segment:
    name: str
    test: str              # "move", "A".."E"
    joint: int             # -1 = all / none
    pose: int
    duration: float
    base: np.ndarray       # pose the segment is centered on
    kind: str              # "const", "steps", "sweep", "chirp", "multisine", "zoh"
    params: dict = field(default_factory=dict)

    def q_cmd(self, t: float) -> np.ndarray:
        q = self.base.copy()
        p, j = self.params, self.joint
        if self.kind == "const":
            return q
        if self.kind == "steps":            # settle, then +s, 0, -s, 0
            k = int((t - SETTLE) // STEP_DWELL) if t >= SETTLE else -1
            q[j] += {0: p["size"], 2: -p["size"]}.get(k, 0.0)
            return q
        if self.kind == "sweep":            # settle, then triangle 0 -> +A -> -A -> 0
            v, a = p["speed"], p["amp"]
            s = max(t - SETTLE, 0.0) * v     # path length travelled
            if s < a:
                x = s
            elif s < 3 * a:
                x = 2 * a - s
            elif s < 4 * a:
                x = s - 4 * a
            else:
                x = 0.0
            q[j] += x
            return q
        if self.kind == "chirp":            # log chirp with 1 s cosine fade in / out
            T, f0, f1 = p["duration"], p["f0"], p["f1"]
            tt = min(max(t - SETTLE, 0.0), T)
            k = np.log(f1 / f0) / T
            f = f0 * np.exp(k * tt)
            phase = 2 * np.pi * f0 * (np.exp(k * tt) - 1) / k
            amp = min(p["amp"], p["vmax"] / (2 * np.pi * f))
            fade = min(1.0, tt / 1.0, (T - tt) / 1.0)
            fade = 0.5 - 0.5 * np.cos(np.pi * max(fade, 0.0))
            q[j] += fade * amp * np.sin(phase)
            return q
        if self.kind in ("multisine", "zoh"):
            if self.kind == "zoh":          # policy-like: command updated at 20 Hz
                t = np.floor(t * 20.0) / 20.0
            tt = max(t - SETTLE, 0.0)
            T = self.duration - 2 * SETTLE
            fade = min(1.0, tt / 2.0, max(T - tt, 0.0) / 2.0)
            fade = 0.5 - 0.5 * np.cos(np.pi * max(fade, 0.0))
            amp, freq, ph = p["amp"], p["freq"], p["phase"]
            q += fade * np.sum(amp * np.sin(2 * np.pi * freq * tt + ph), axis=1)
            return q
        raise ValueError(self.kind)


def _multisine_params(seed: int, joints_amp: np.ndarray, vmax: float = 0.3):
    """3 sines per joint, 0.1-0.4 Hz, scaled so the peak speed stays under vmax."""
    rng = np.random.default_rng(seed)
    freq = rng.uniform(0.1, 0.4, size=(6, 3))
    phase = rng.uniform(0, 2 * np.pi, size=(6, 3))
    w = rng.uniform(0.5, 1.0, size=(6, 3))
    amp = w / w.sum(1, keepdims=True) * joints_amp[:, None]
    speed = (amp * 2 * np.pi * freq).sum(1)
    amp *= np.minimum(1.0, vmax / speed)[:, None]
    return dict(amp=amp, freq=freq, phase=phase)


def build_schedule(start_pose, pose_offsets=None, joints=range(6), tests="ABCDE",
                   scale: float = 1.0, seed: int = 0) -> list[Segment]:
    """Segments for every pose (start_pose + each offset) and joint. `scale`
    shrinks all amplitudes (use < 1 for a first cautious run)."""
    start_pose = np.asarray(start_pose, float)
    if pose_offsets is None:
        pose_offsets = [np.zeros(6)]
    segs: list[Segment] = []
    prev = start_pose
    for pi, off in enumerate(pose_offsets):
        pose = start_pose + np.asarray(off, float)
        dist = np.abs(pose - prev).max()
        segs.append(Segment(f"move_to_pose{pi}", "move", -1, pi,
                            dist / MAX_JOINT_SPEED + 2.0, pose, "const"))
        prev = pose
        if "A" in tests:
            segs.append(Segment(f"p{pi}_hold", "A", -1, pi, HOLD_TIME, pose, "const"))
        for j in joints:
            if "B" in tests:
                for s in STEP_SIZES:
                    segs.append(Segment(f"p{pi}_j{j}_step{s * scale:.3f}", "B", j, pi,
                                        SETTLE + 4 * STEP_DWELL, pose, "steps",
                                        dict(size=s * scale)))
            if "C" in tests:
                for v in SWEEP_SPEEDS:
                    a = SWEEP_AMP * scale
                    segs.append(Segment(f"p{pi}_j{j}_sweep{v:.2f}", "C", j, pi,
                                        SETTLE + 4 * a / v + 1.0, pose, "sweep",
                                        dict(speed=v, amp=a)))
            if "D" in tests:
                c = dict(CHIRP, amp=CHIRP["amp"] * scale)
                segs.append(Segment(f"p{pi}_j{j}_chirp", "D", j, pi,
                                    SETTLE + c["duration"] + 1.0, pose, "chirp", c))
        if "E" in tests and pi == 0:
            amp = scale * np.array([0.1, 0.1, 0.1, 0.15, 0.15, 0.15])
            segs.append(Segment("p0_valid_multisine", "E", -1, 0, 30.0 + 2 * SETTLE, pose,
                                "multisine", _multisine_params(seed + 1, amp)))
            segs.append(Segment("p0_valid_zoh20hz", "E", -1, 0, 20.0 + 2 * SETTLE, pose,
                                "zoh", _multisine_params(seed + 2, amp)))
    segs.append(Segment("return_to_start", "move", -1, 0,
                        np.abs(prev - start_pose).max() / MAX_JOINT_SPEED + 2.0,
                        start_pose, "const"))
    return segs


def summarize(segs: list[Segment], dt: float = 0.01) -> str:
    """Human-readable table: duration, excursion and peak commanded speed."""
    lines = [f"{'#':>3} {'segment':28s} {'test':4s} {'dur s':>6} {'max |dq_cmd|':>12} {'max excursion rad':>18}"]
    total = 0.0
    for i, s in enumerate(segs):
        ts = np.arange(0, s.duration, dt)
        q = np.array([s.q_cmd(t) for t in ts])
        v = np.abs(np.diff(q, axis=0)).max() / dt if len(q) > 1 else 0.0
        exc = np.abs(q - s.base).max()
        total += s.duration
        lines.append(f"{i:3d} {s.name:28s} {s.test:4s} {s.duration:6.1f} {v:12.3f} {exc:18.3f}")
    lines.append(f"total {total / 60:.1f} min")
    return "\n".join(lines)
