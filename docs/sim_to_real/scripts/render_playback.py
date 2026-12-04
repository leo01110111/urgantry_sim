"""Sim playback of a real recorded segment: real joint angles (orange ghost)
overlaid on the sim replay of the same targets (grey), with a live error trace.
usage: render_playback.py <fit dir> <log npz> <segment name> <joint> <out.gif> <label for params: nominal|fitted>"""
import io, json, sys
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "sysid"))
import fit  # noqa
from arm_model import nominal_params  # noqa
from urgantry_sim.build_urgantry import _match_options, UR7E_PATH, RIGHT_BASE_QUAT, _load_part  # noqa

fitdir, logp, segname, joint, out, which = sys.argv[1:7]
joint = int(joint)
P = json.loads((Path(fitdir) / "params.json").read_text())
fit._init_worker(logp)
log = fit._W["log"]
nom = nominal_params("right")
if which == "nominal":
    p = dict(armature=nom["armature"], frictionloss=nom["frictionloss"], fc_res=[0.0] * 6, fv_res=[0.0] * 6,
             delay_steps=0, payload_mass=0.0)
else:
    p = dict(armature=P["armature"], frictionloss=P["frictionloss"], fc_res=P["fc_res"], fv_res=P["damping"],
             delay_steps=P["delay_steps"], payload_mass=P["payload_mass"])
(i, k0, k1), = [(i, a, b) for t in "ABCDE" for (i, a, b) in log.windows(t) + [w for j in range(6) for w in log.windows(t, j)]
                if log.segs[i].name == segname][:1]
qsim, qreal = fit.simulate(p, k0, k1)
grid = fit._prepare(k0, k1)[0]; t = grid - grid[0]

# two-arm render model: real (ghost) + sim, same mount
spec = mujoco.MjSpec()
spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.97, 0.97, 0.97], rgb2=[0.85, 0.87, 0.9], width=256, height=256)
spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
spec.worldbody.add_light(pos=[2, -2, 2], dir=[-1, 1, -1], diffuse=[0.4, 0.4, 0.4])
for pre in ("sim_", "real_"):
    mount = spec.worldbody.add_body(name=pre + "mount", quat=RIGHT_BASE_QUAT)
    arm = _load_part(UR7E_PATH); _match_options(arm, spec)
    mount.add_frame().attach_body(arm.body("base"), pre, "")
m = spec.compile(); d = mujoco.MjData(m)
for g in range(m.ngeom):
    b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
    if b.startswith("real_"):
        m.geom_matid[g] = -1; m.geom_rgba[g] = [1.0, 0.45, 0.1, 0.45]
    elif m.geom_group[g] == 3:  # collision geoms off
        m.geom_rgba[g, 3] = 0
J = fit.JOINTS
qa = {pre: np.array([m.joint(f"{pre}{n}_joint").qposadr[0] for n in J]) for pre in ("sim_", "real_")}
d.qpos[qa["sim_"]] = qsim[0]; d.qpos[qa["real_"]] = qreal[0]; mujoco.mj_forward(m, d)
cam = mujoco.MjvCamera(); cam.lookat[:] = 0.5 * (d.xpos[m.body("sim_upper_arm_link").id] + d.xpos[m.body("sim_wrist_2_link").id])
cam.distance, cam.azimuth, cam.elevation = 1.35, 135, -20
opt = mujoco.MjvOption(); opt.geomgroup[3] = 0
r = mujoco.Renderer(m, 480, 480)
err = np.degrees(qsim[:, joint] - qreal[:, joint])
frames = []
for n in range(0, len(t), 60):  # one frame per 0.12 s
    d.qpos[qa["sim_"]] = qsim[n]; d.qpos[qa["real_"]] = qreal[n]; mujoco.mj_forward(m, d)
    r.update_scene(d, cam, opt); img = r.render()
    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=100)
    ax.plot(t, np.degrees(qreal[:, joint] - qreal[0, joint]), color="#e8741c", lw=2, label="real arm")
    ax.plot(t, np.degrees(qsim[:, joint] - qreal[0, joint]), color="#555555", lw=1.5,
            label=f"sim ({'before fit' if which == 'nominal' else 'fitted'})")
    ax.axvline(t[n], color="k", lw=0.8)
    ax.set_xlabel("time [s]", fontsize=12); ax.set_ylabel(f"{J[joint]} [deg]", fontsize=12)
    ax.set_title(f"{segname}\nnow: sim - real = {err[n]:+.2f} deg", fontsize=12)
    ax.legend(fontsize=11, loc="lower left"); ax.grid(alpha=0.3); fig.tight_layout()
    b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig); b.seek(0)
    pl = Image.open(b).convert("RGB")
    canvas = Image.new("RGB", (960, 480), "white"); canvas.paste(Image.fromarray(img), (0, 0)); canvas.paste(pl, (480, 0))
    frames.append(canvas)
pal = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save(out, save_all=True, append_images=q[1:], duration=100, loop=0, optimize=True)
print(out, len(q), Path(out).stat().st_size // 1024, "KB; max |err| deg", np.abs(err).max().round(2))
