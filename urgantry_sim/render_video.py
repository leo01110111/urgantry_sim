"""Render a short demo video of the scene with either renderer.

  classic  : MuJoCo's OpenGL renderer (mujoco.Renderer) -- the same pipeline the
             gym env uses for camera observations. Fast (~2 ms/frame) and
             deterministic.
  filament : MuJoCo's physically based Filament renderer (image-based lighting,
             SSAO, soft shadows, tone mapping). ~3x slower and still marked
             experimental upstream, so it is for demo videos only, never for
             policy observations.

Usage (headless: export MUJOCO_GL=egl first, as for the env):
  uv run python render_video.py --renderer filament --out demo.mp4
  uv run python render_video.py --renderer classic --camera top1 --seconds 3

Filament notes (MuJoCo 3.14/3.15 Python API `mujoco._render_filament`):
  * The compiled Filament materials ship inside the wheel under
    mujoco/experimental/studio/assets, but they are only reachable once the
    Studio window module registers the "filament:" resource provider -- hence
    the throwaway headless Window below. Without it Filament fails with
    "Failed to open filament asset 'pbr.filamat'".
  * MuJoCo 3.16 renamed this API and 4.0 moved it to the `mujoco-studio`
    package; FilamentRenderer raises a clear error there instead of guessing.
"""

import argparse

import mujoco
import numpy as np

from build_urgantry import DEFAULT_HAND, HANDS, INITIAL_VIEW, build_scene, set_hand

WIDTH, HEIGHT = 1280, 800


def view_camera() -> mujoco.MjvCamera:
    """The viewer's opening free camera (INITIAL_VIEW)."""
    cam = mujoco.MjvCamera()
    cam.azimuth = INITIAL_VIEW["azimuth"]
    cam.elevation = INITIAL_VIEW["elevation"]
    cam.distance = INITIAL_VIEW["distance"]
    cam.lookat[:] = INITIAL_VIEW["lookat"]
    return cam


def fixed_camera(model: mujoco.MjModel, name: str) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = model.camera(name).id
    return cam


class ClassicRenderer:
    def __init__(self, model: mujoco.MjModel, width: int = WIDTH, height: int = HEIGHT):
        self._r = mujoco.Renderer(model, height=height, width=width)

    def render(self, data: mujoco.MjData, camera: mujoco.MjvCamera) -> np.ndarray:
        self._r.update_scene(data, camera=camera)
        return self._r.render()

    def close(self) -> None:
        self._r.close()


class FilamentRenderer:
    """Offscreen Filament renderer on the GPU via headless Vulkan."""

    def __init__(self, model: mujoco.MjModel, width: int = WIDTH, height: int = HEIGHT):
        try:
            import mujoco._render_filament as mjrf
            from mujoco.experimental.studio import window
            from mujoco.rendering.filament import renderer
        except ImportError as e:
            raise RuntimeError(
                f"Filament rendering here targets the MuJoCo 3.14/3.15 API; this is MuJoCo "
                f"{mujoco.__version__} ({e}). Use --renderer classic, or port this class to "
                f"the mujoco-studio API.") from e
        # Registers the "filament:" asset provider (see module docstring).
        self._win = window.Window("urgantry", 64, 64, "opengl_headless")
        self._model = model
        self._ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN))
        self._r = renderer.Renderer(self._ctx)
        self._objects = mjrf.ModelObjects(self._ctx, model)
        scene = self._r.scene("scene")
        scene.configure_from_model(model)
        self._lights = mjrf.ModelLights(scene, self._objects)
        self._renderables = mjrf.ModelRenderables(scene, self._objects)
        self._buf = np.zeros((height, width, 3), np.uint8)
        self._r.target("out", self._buf)
        self._r.view("view", scene="scene", target="out")

    def render(self, data: mujoco.MjData, camera: mujoco.MjvCamera) -> np.ndarray:
        self._lights.update(data)
        self._renderables.update(data)
        self._r.update_camera("view", mujoco.mjv_camera2GLCamera(self._model, data, camera))
        self._r.render()
        return self._buf.copy()

    def close(self) -> None:
        pass


def make_renderer(kind: str, model: mujoco.MjModel, width: int = WIDTH, height: int = HEIGHT):
    if kind == "classic":
        return ClassicRenderer(model, width, height)
    if kind == "filament":
        return FilamentRenderer(model, width, height)
    raise ValueError(f"renderer must be 'classic' or 'filament', got {kind!r}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--renderer", choices=["classic", "filament"], default="filament")
    p.add_argument("--camera", default="view", help="'view' (INITIAL_VIEW) or a model camera name")
    p.add_argument("--hand", choices=HANDS, default=DEFAULT_HAND)
    p.add_argument("--props", action="store_true", help="spawn the block and tray")
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--out", default="demo.mp4")
    args = p.parse_args()
    import cv2  # the `viz` extra

    model, data = build_scene(spawn_props=args.props, hand=args.hand)
    camera = view_camera() if args.camera == "view" else fixed_camera(model, args.camera)
    rend = make_renderer(args.renderer, model)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (WIDTH, HEIGHT))
    steps_per_frame = max(1, round(1.0 / (args.fps * model.opt.timestep)))
    n_frames = int(args.seconds * args.fps)
    for i in range(n_frames):
        # Scripted motion so the video shows something: both hands close and
        # reopen once over the clip.
        closure = 0.5 - 0.5 * np.cos(2 * np.pi * i / n_frames)
        for side in ("left", "right"):
            set_hand(model, data, side, closure)
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)
        writer.write(rend.render(data, camera)[..., ::-1])   # RGB -> BGR
    writer.release()
    rend.close()
    print(f"wrote {args.out}: {n_frames} frames, {args.renderer} renderer")


if __name__ == "__main__":
    main()
