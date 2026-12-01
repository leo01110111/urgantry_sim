"""Browser viewer for the scene, using Viser (three.js) through mjviser.

Physics runs here in Python; Viser streams body poses to any browser that opens
http://localhost:PORT (forward the port from a headless box with
`ssh -L 8080:localhost:8080 <host>`). Rendering happens in the browser with
three.js: physically based materials, environment-map lighting, shadows.

  uv pip install mjviser          # pulls MuJoCo 4.x (mujoco-core)
  uv run python viser_viewer.py [--hand wuji|sharpa] [--props] [--port 8080]

mjviser needs the MuJoCo 4.x package layout, so this script does not run in an
environment pinned to MuJoCo 3.x (where render_video.py's Filament path lives).

Two mjviser defaults are overridden for this scene (viewer-side only; the
model the classic renderer and the env use is untouched):
  * Textures only reach meshes with UVs, so the textured primitives (board,
    tray, floor) would turn white. Each textured material gets its texture's
    mean colour instead.
  * The floor plane becomes an infinite grid; it is replaced by a carpet-
    coloured slab inside the room.
"""

import argparse

import mujoco
import numpy as np

from build_urgantry import DEFAULT_HAND, HANDS, INITIAL_VIEW, build_scene, set_initial_pose

ROOM_HALF = 3.0          # matches the floor plane / walls in build_spec
FOVY_DEG = 45.0          # MuJoCo's default free-camera fovy


def _bake_texture_colours(model: mujoco.MjModel) -> None:
    """Set each textured material's rgba to its 2D texture's mean colour."""
    role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    for mat in range(model.nmat):
        tex = int(model.mat_texid[mat, role])
        if tex < 0 or model.tex_type[tex] != int(mujoco.mjtTexture.mjTEXTURE_2D):
            continue
        w, h, nc = model.tex_width[tex], model.tex_height[tex], model.tex_nchannel[tex]
        pix = model.tex_data[model.tex_adr[tex]:model.tex_adr[tex] + w * h * nc].reshape(-1, nc)
        model.mat_rgba[mat, :3] = model.mat_rgba[mat, :3] * pix[:, :3].mean(0) / 255.0


def _initial_camera(server) -> None:
    """Open at the MuJoCo viewer's INITIAL_VIEW."""
    az, el = np.deg2rad(INITIAL_VIEW["azimuth"]), np.deg2rad(INITIAL_VIEW["elevation"])
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    look_at = np.asarray(INITIAL_VIEW["lookat"], float)
    server.initial_camera.position = look_at - INITIAL_VIEW["distance"] * forward
    server.initial_camera.look_at = look_at
    server.initial_camera.fov = np.deg2rad(FOVY_DEG)


def _stage(server, model: mujoco.MjModel) -> None:
    """Lighting and floor for the room scene."""
    server.scene.set_up_direction("+z")
    # Soft image-based light from an interior HDRI, no visible background
    # (the room's walls are the backdrop), plus one key light for shadows.
    server.scene.configure_environment_map(hdri="apartment", background=False,
                                           environment_intensity=0.3)
    server.scene.configure_default_lights(enabled=False)
    server.scene.add_light_directional("/lights/key", color=(255, 246, 232), intensity=3.5,
                                       cast_shadow=True, wxyz=_aim_wxyz([1.1, 1.6, 2.25]),
                                       position=(1.1, 1.6, 2.25))
    # Replace mjviser's infinite grid (same scene path) with a carpet slab.
    carpet = model.mat_rgba[model.material("grid").id, :3]
    server.scene.add_box("/fixed_bodies/world/floor", dimensions=(2 * ROOM_HALF, 2 * ROOM_HALF, 0.01),
                         color=tuple(int(255 * c) for c in carpet), position=(0, 0, -0.005),
                         receive_shadow=True)


def _aim_wxyz(pos) -> tuple:
    """Quaternion turning a directional light's -z axis toward the table centre."""
    d = np.array([0.0, 0.0, 0.775]) - np.asarray(pos, float)
    d /= np.linalg.norm(d)
    z = -d                                          # light shines along its -z
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).ravel())
    return tuple(q)


def main() -> None:
    p = argparse.ArgumentParser(description="Viser browser viewer for the urgantry scene")
    p.add_argument("--hand", choices=HANDS, default=DEFAULT_HAND)
    p.add_argument("--props", action="store_true", help="spawn the block and tray")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    import viser
    from mjviser import Viewer

    model, data = build_scene(spawn_props=args.props, hand=args.hand)
    _bake_texture_colours(model)

    def reset(m: mujoco.MjModel, d: mujoco.MjData) -> None:
        mujoco.mj_resetData(m, d)
        set_initial_pose(m, d)          # home pose, not the all-zero qpos
        mujoco.mj_forward(m, d)

    server = viser.ViserServer(port=args.port)
    _initial_camera(server)
    viewer = Viewer(model, data, server=server, reset_fn=reset)
    _stage(server, model)
    print(f"Viser viewer at http://localhost:{args.port}")
    viewer.run()


if __name__ == "__main__":
    main()
