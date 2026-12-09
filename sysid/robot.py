"""Real-arm access for the sysid tools: config loading and the ur_rtde connection.

Self-contained in this repo (needs only the `real` extra: ur_rtde 1.6.3, pyyaml).
Settings come from sysid/robot_config.yaml. The follower law (rate limiter + PD +
directTorque) is in follower_loop.py, shared with the synthetic robot.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from follower_loop import PerfCounterClock

CONFIG_PATH = Path(__file__).resolve().parent / "robot_config.yaml"


class StaleState(RuntimeError):
    """The robot's state stream stopped updating."""


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(Path(path).resolve())
    return cfg


def follower_settings(cfg: dict) -> dict:
    f = cfg["follower"]
    out = {k: np.asarray(f[k], float) for k in ("kp", "kd", "tau_max")}
    out.update(friction_comp=bool(f["friction_comp"]), max_joint_speed=float(f["max_joint_speed"]),
               command_hz=float(f["command_hz"]), rtde_frequency=float(f["rtde_frequency"]),
               watchdog=float(f["watchdog_min_frequency"]))
    return out


def resolve_pose(cfg: dict, arm: str, spec) -> np.ndarray | None:
    """'current' -> None (use the measured pose); a pose name from robot_config.yaml;
    or 6 numbers. 'initial' falls back to 'current' if the arm has no initial pose."""
    if spec is None or (isinstance(spec, str) and spec == "current"):
        return None
    if spec == "initial" and "initial" not in cfg.get("poses", {}).get(arm, {}):
        print(f"[robot] no 'initial' pose for the {arm} arm in the config; using its current pose")
        return None
    if isinstance(spec, str):
        poses = cfg.get("poses", {}).get(arm, {})
        if spec not in poses:
            raise SystemExit(f"unknown pose '{spec}' for {arm}; known: {sorted(poses)} or 'current'")
        return np.asarray(poses[spec], float)
    q = np.asarray(spec, float)
    assert q.shape == (6,), "a pose needs 6 joint angles"
    return q


def read_payload(ip: str) -> dict:
    """The payload configured on the controller (mass kg, COG m), or 'unreadable'.

    ur_rtde 1.6.3's default receive recipe subscribes to payload_cog and
    payload_inertia but not to `payload` (the mass), so getPayload() on the main
    RTDEReceiveInterface returns an uninitialised value (seen: -5862 kg, COG
    [-6145, 20789, -155] m). Here a separate, short-lived receive connection asks
    for exactly these fields; values that are not physically plausible are
    reported as unreadable, and the operator must check the pendant."""
    out = {"payload_mass": "unreadable", "payload_cog": "unreadable"}
    try:
        from rtde_receive import RTDEReceiveInterface
        r = RTDEReceiveInterface(ip, 10.0, ["timestamp", "payload", "payload_cog"])
        time.sleep(0.3)                       # a few samples
        mass, cog = float(r.getPayload()), [float(v) for v in r.getPayloadCog()]
        r.disconnect()
        if 0.0 <= mass <= 20.0 and len(cog) == 3 and max(abs(v) for v in cog) <= 1.0:
            out = {"payload_mass": mass, "payload_cog": cog}
        else:
            out["payload_raw"] = [mass, cog]
    except Exception as exc:  # noqa: BLE001  (field not offered by this controller, etc.)
        out["payload_error"] = str(exc)
    return out


class RealArm(PerfCounterClock):
    """One real UR7e over ur_rtde (ExternalControl URCap), driven by directTorque.
    Same connect / watchdog / hold / shutdown sequence as the FACTR follower."""

    def __init__(self, ip, ur_cap_port, frequency, watchdog_min_frequency, kp, kd, tau_max,
                 pd_fn, friction_comp):
        from rtde_control import RTDEControlInterface
        from rtde_receive import RTDEReceiveInterface
        print(f"[robot] connecting RTDE to {ip} (ur_cap_port={ur_cap_port}). "
              f"Press PLAY on the ExternalControl program on the pendant now.")
        self.ip = ip
        self.rtde_r = RTDEReceiveInterface(ip)
        self.rtde_c = RTDEControlInterface(ip, frequency, RTDEControlInterface.FLAG_USE_EXT_UR_CAP,
                                           ur_cap_port)
        self.rtde_c.setWatchdog(watchdog_min_frequency)
        self.kp, self.kd, self.tau_max, self.pd_fn = kp, kd, tau_max, pd_fn
        self.friction_comp = friction_comp
        print(f"[robot] RTDE connected ({self.rtde_c.isConnected()}).")

    # If the robot's state stops updating (link drop), the PD would keep integrating
    # against a frozen q and wind its torque up to the clip; if the link came back,
    # the arm would get that torque. Abort as soon as the state is stale.
    MAX_STALE_S = 0.02     # 10 robot cycles without a new controller timestamp

    def read(self):
        t0 = time.perf_counter()
        q = np.array(self.rtde_r.getActualQ(), dtype=np.float64)[:6]
        dq = np.array(self.rtde_r.getActualQd(), dtype=np.float64)[:6]
        stamp = float(self.rtde_r.getTimestamp())
        now = time.perf_counter()
        self.read_s = now - t0
        if stamp != getattr(self, "_last_stamp", None):
            self._last_stamp, self._last_stamp_wall = stamp, now
        elif now - self._last_stamp_wall > self.MAX_STALE_S:
            raise StaleState(f"robot state has not updated for {(now - self._last_stamp_wall) * 1e3:.0f} ms "
                             f"(controller timestamp stuck at {stamp:.3f} s): RTDE link lost?")
        return q, dq

    def send(self, tau, friction_comp):
        t0 = time.perf_counter()
        self.rtde_c.directTorque(tau.tolist(), friction_comp=friction_comp)
        self.send_s = time.perf_counter() - t0

    def extras(self):
        r = self.rtde_r
        return {
            "current": np.array(r.getActualCurrent(), float)[:6],
            "target_current": np.array(r.getTargetCurrent(), float)[:6],
            "target_moment": np.array(r.getTargetMoment(), float)[:6],
            "temperature": np.array(r.getJointTemperatures(), float)[:6],
            "ctrl_time": float(r.getTimestamp()),
            "read_s": float(getattr(self, "read_s", np.nan)),
            "send_s": float(getattr(self, "send_s", np.nan)),
        }

    def hold(self, seconds=1.0):
        """After an abort: hold the measured pose for a moment (FACTR's stale-command
        behaviour), keeping the watchdog fed."""
        try:
            q_hold, _ = self.read()
            next_tick = self.now()
            end = next_tick + seconds
            while self.now() < end:
                q, dq = self.read()
                self.send(np.asarray(self.pd_fn(q_hold, q, dq, self.kp, self.kd, self.tau_max)),
                          self.friction_comp)
                next_tick = self.wait(next_tick, 0.002)
        except Exception as exc:  # noqa: BLE001
            print(f"[robot] hold failed: {exc}")

    def read_metadata(self):
        meta = {}
        meta.update(read_payload(self.ip))
        for name in ("getRobotMode", "getSafetyMode", "getSpeedScaling"):
            try:
                v = getattr(self.rtde_r, name)()
                meta[name] = list(v) if hasattr(v, "__len__") else v
            except Exception as exc:  # noqa: BLE001
                meta[name] = f"unavailable ({exc})"
        try:
            meta["controller_version"] = list(self.rtde_c.getControllerVersion()) \
                if hasattr(self.rtde_c, "getControllerVersion") else "n/a"
        except Exception:  # noqa: BLE001
            meta["controller_version"] = "n/a"
        return meta

    def close(self):
        """FACTR shutdown: zero torque, stop the script, disconnect."""
        try:
            self.rtde_c.directTorque([0.0] * 6, friction_comp=self.friction_comp)
        except Exception:  # noqa: BLE001
            pass
        for f in (self.rtde_c.stopScript, self.rtde_c.disconnect, self.rtde_r.disconnect):
            try:
                f()
            except Exception:  # noqa: BLE001
                pass


