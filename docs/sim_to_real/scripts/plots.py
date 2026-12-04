"""Figures for docs/sim_to_real. usage: plots.py <fit dir> <truncated log.npz>  (the freeze plot reads the full log from sysid_logs/)"""
import io, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "sysid"))
import fit  # noqa
from arm_model import nominal_params  # noqa

LOG = sys.argv[2]
FIT = Path(sys.argv[1])
OUT = REPO / "docs/sim_to_real/media"
P = json.loads((FIT / "params.json").read_text())
J = fit.JOINTS
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11})
C_REAL, C_NOM, C_FIT, C_TGT = "black", "#2f7fd8", "#e8741c", "#888888"

fit._init_worker(LOG)
log = fit._W["log"]
nom = nominal_params("right")
p_nom = dict(armature=nom["armature"], frictionloss=nom["frictionloss"], fc_res=[0.0] * 6, fv_res=[0.0] * 6,
             delay_steps=0, payload_mass=0.0)
p_fit = dict(armature=P["armature"], frictionloss=P["frictionloss"], fc_res=P["fc_res"], fv_res=P["damping"],
             delay_steps=P["delay_steps"], payload_mass=P["payload_mass"])


def fig2img(fig, dpi):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=dpi); b.seek(0)
    return Image.open(b).convert("RGB")


def save_gif(frames, path, ms):
    pal = frames[-1].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True)
    print(path, len(q), Path(path).stat().st_size // 1024, "KB")


# ---- 1. per-joint chirps (test D), animated reveal; plus in-sample RMS over B+C+D
show = [0, 1, 2]
tr = {}
for j in show:
    (i, k0, k1), = log.windows("D", j)
    qn, qr = fit.simulate(p_nom, k0, k1); qf, _ = fit.simulate(p_fit, k0, k1)
    grid, qs, *_ = fit._prepare(k0, k1)
    tr[j] = (grid - grid[0], qs, qr, qn, qf)
stats = {"note": "in-sample: these segments were used by the fit", "per_joint": {}}
for j in range(4):
    se = {"nominal": [], "fitted": [], "real_tracking": []}
    for t_ in "BCD":
        for (i, k0, k1) in log.windows(t_, j):
            qn, qr = fit.simulate(p_nom, k0, k1); qf, _ = fit.simulate(p_fit, k0, k1)
            qs = fit._prepare(k0, k1)[1]
            se["nominal"].append(np.degrees(qn[:, j] - qr[:, j])); se["fitted"].append(np.degrees(qf[:, j] - qr[:, j]))
            se["real_tracking"].append(np.degrees(qs[:, j] - qr[:, j]))
    stats["per_joint"][J[j]] = {k: round(float(np.sqrt(np.mean(np.concatenate(v) ** 2))), 3) for k, v in se.items()}
print(json.dumps(stats, indent=1))
T = max(tr[j][0][-1] for j in show)
frames = []
for tc in list(np.arange(1.0, T, 0.75)) + [T] * 4:
    fig, ax = plt.subplots(len(show), 1, figsize=(7.2, 8.4))
    for a, j in zip(ax, show):
        t, qs, qr, qn, qf = tr[j]; k = t <= tc
        dd = lambda x: np.degrees(x[:, j] - qs[0, j])
        a.plot(t[k], dd(qs)[k], ":", color=C_TGT, lw=1.2, label="target")
        a.plot(t[k], dd(qr)[k], color=C_REAL, lw=2.0, label="real arm")
        a.plot(t[k], dd(qn)[k], color=C_NOM, lw=1.4, label="sim, before fit")
        a.plot(t[k], dd(qf)[k], "--", color=C_FIT, lw=1.4, label="sim, fitted")
        lo = min(dd(qs).min(), dd(qr).min(), dd(qn).min()); hi = max(dd(qs).max(), dd(qr).max(), dd(qn).max())
        a.set_ylim(lo - 0.1 * (hi - lo), hi + 0.35 * (hi - lo)); a.set_xlim(0, T)
        a.set_title(f"{J[j]} chirp", fontsize=12, loc="left"); a.set_ylabel("deg"); a.grid(alpha=0.3)
    ax[0].legend(ncol=2, loc="upper right", fontsize=9.5, framealpha=0.9)
    ax[-1].set_xlabel("time [s]")
    fig.suptitle("Right arm, real vs sim (in-sample, used by the fit)", fontsize=12)
    fig.tight_layout()
    frames.append(fig2img(fig, 80)); plt.close(fig)
save_gif(frames, OUT / "chirps_real_vs_sim.gif", 250)
frames[-1].save(OUT / "chirps_real_vs_sim.png")

# ---- 2. friction sweeps: PD torque vs velocity on test C, with fitted line
fig, ax = plt.subplots(2, 2, figsize=(7.2, 7.0))
for j, a in enumerate(ax.flat):
    for (i, k0_, k1_) in log.windows("C", j):
        a.plot(log.dq[k0_:k1_:10, j], log.tau_cmd[k0_:k1_:10, j], ".", ms=1.5, color=C_REAL, alpha=0.25)
    v = np.linspace(-0.12, 0.12, 200)
    a.plot(v, P["fc_res"][j] * np.sign(v) + P["damping"][j] * v, color=C_FIT, lw=2)
    a.set_title(J[j]); a.grid(alpha=0.3); a.set_xlim(-0.12, 0.12)
    a.set_xlabel("joint speed [rad/s]", fontsize=10); a.set_ylabel("PD torque [N m]", fontsize=10)
fig.suptitle("Test C sweeps: PD torque vs speed (dots: real)\norange: fitted leftover friction", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "friction_sweeps_real.png", dpi=90); plt.close(fig)

# ---- 3. loop timing
dt = np.diff(log.t) * 1e3
fig, a = plt.subplots(figsize=(7.2, 3.6))
a.hist(np.clip(dt, 1.9, 2.1), bins=80, color=C_NOM)
a.set_yscale("log"); a.set_xlabel("loop period [ms] (clipped to 1.9-2.1)"); a.set_ylabel("ticks")
a.set_title(f"Real 500 Hz loop: median {np.median(dt):.3f} ms, p99 {np.percentile(dt, 99):.3f} ms, "
            f"{np.mean(dt > 2.5) * 100:.3f}% > 2.5 ms", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "loop_timing_real.png", dpi=90); plt.close(fig)

# ---- 4. largest step per joint at pose 0, real vs sims (static grid)
big = max(s.params.get("size", 0) for s in log.segs if s.test == "B")
fig, ax = plt.subplots(2, 2, figsize=(7.2, 7.0), sharex=True)
for j, a in enumerate(ax.flat):
    w = [w for w in log.windows("B", j) if np.isclose(log.segs[w[0]].params["size"], big) and log.segs[w[0]].pose == 0]
    if not w:
        continue
    _, k0_, k1_ = w[0]
    qn_, qr_ = fit.simulate(p_nom, k0_, k1_)
    qf_, _ = fit.simulate(p_fit, k0_, k1_)
    g, qs_, *_ = fit._prepare(k0_, k1_)
    tt = g - g[0]; m = tt < 5.0
    for arr, kw in ((qs_, dict(ls=":", color=C_TGT, label="target")), (qr_, dict(color=C_REAL, lw=2, label="real")),
                    (qn_, dict(color=C_NOM, label="sim, before fit")), (qf_, dict(ls="--", color=C_FIT, label="sim, fitted"))):
        a.plot(tt[m], np.degrees(arr[m, j] - qs_[0, j]), **kw)
    a.set_title(J[j]); a.grid(alpha=0.3); a.set_ylabel("deg", fontsize=10)
ax[0, 0].legend(fontsize=9, loc="lower right")
for a in ax[-1]:
    a.set_xlabel("time [s]")
fig.suptitle(f"Largest step test ({np.degrees(big):.1f} deg), real vs sim", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "steps_real_vs_sim.png", dpi=90); plt.close(fig)

json.dump(stats, open(OUT.parent / "validation_stats.json", "w"), indent=1)

# ---- 5. the receive-stream freeze, full log
z = np.load(REPO / "sysid_logs/right_20261129_203105.npz")
tt = z["t"] - z["t"][0]; ct = z["ctrl_time"] - z["ctrl_time"][0]
fig, ax = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
ax[0].plot(tt[::50], ct[::50], color=C_NOM, lw=2, label="UR controller clock (received)")
ax[0].plot(tt[::50], tt[::50], ":", color=C_TGT, label="PC clock")
ax[0].set_ylabel("time [s]"); ax[0].legend(fontsize=10, loc="upper left"); ax[0].grid(alpha=0.3)
ax[0].axvline(261.07, color="r", lw=1); ax[0].text(266, 40, "stream froze\nat 261 s", color="r", fontsize=11)
ax[1].plot(tt[::50], np.degrees(z["q"][::50, :4] - z["q"][0, :4]), lw=1.2)
ax[1].axvline(261.07, color="r", lw=1)
ax[1].set_ylabel("received q [deg]\n(first 4 joints)"); ax[1].set_xlabel("PC time [s]"); ax[1].grid(alpha=0.3)
ax[0].set_title("right_20261129_203105: data after 261 s is stale", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "stream_freeze.png", dpi=90); plt.close(fig)
