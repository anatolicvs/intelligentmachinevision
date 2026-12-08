"""What to draw so that a person can see the controller think.

The upstream demos draw five things: the path, the lane, the plan of the current
cycle, the trail of the car, and the obstacles. This file draws the same five
things, once with Matplotlib and once inside a MuJoCo camera image.
Source: upstream mpc_demo_nosim.py, `plot_sim` (line 321), and mpc_demo_mujoco.py,
`draw_path`, `draw_trail`, `draw_obstacle`, `draw_mpc_preview` (lines 149-253).
"""

import numpy as np

COLORS = {
    "path": "#d1730f",
    "lane": "#7a7a7a",
    "trail": "#2a6fdb",
    "plan": "#1a9c5b",
    "corridor": "#8a4fd3",
    "obstacle": "#d64545",
}


def draw_map(ax, track, track_inner=None, obstacles=(), states=None, plan_xy=None, corridor=None,
             car_state=None, sensor=None):
    """Draws one moment of a run on a Matplotlib axis. Each argument after `track` is optional."""
    import matplotlib.pyplot as plt

    ax.plot(track.xy[0], track.xy[1], color=COLORS["path"], lw=1.5, label="path")
    if track_inner is not None and track_inner < 100.0:
        nx, ny = -np.sin(track.heading), np.cos(track.heading)
        for sign, label in ((1.0, "lane edge"), (-1.0, None)):
            ax.plot(track.xy[0] + sign * track_inner * nx, track.xy[1] + sign * track_inner * ny,
                    color=COLORS["lane"], lw=0.8, label=label)
    for i, obs in enumerate(obstacles):
        ax.add_patch(plt.Circle(obs[:2], obs[2], color=COLORS["obstacle"], alpha=0.45,
                                label="obstacle" if i == 0 else None))
    if states is not None:
        ax.plot(states[0], states[1], color=COLORS["trail"], lw=1.6, label="driven")
    if corridor is not None:
        for i, edge in enumerate(corridor):
            ax.plot(edge[0], edge[1], color=COLORS["corridor"], ls="--", lw=1.0,
                    label="corridor of the plan" if i == 0 else None)
    if plan_xy is not None:
        ax.plot(plan_xy[0], plan_xy[1], color=COLORS["plan"], marker="+", ms=5, lw=1.0, label="plan")
    if car_state is not None:
        x, y, _, heading = car_state
        if sensor is not None:
            from matplotlib.patches import Wedge

            rng, fov = sensor
            ax.add_patch(Wedge((x, y), rng, np.degrees(heading) - fov / 2, np.degrees(heading) + fov / 2,
                               color="#e0b400", alpha=0.12, label="sensor"))
        length, width = 0.45, 0.25  # drawn larger than the real car so that it stays visible
        corners = np.array([[0, length, length, 0, 0], [width / 2, width / 2, -width / 2, -width / 2, width / 2]])
        c, s = np.cos(heading), np.sin(heading)
        ax.plot(x + c * corners[0] - s * corners[1], y + s * corners[0] + c * corners[1], color="k", lw=1.4)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


class Recorder:
    """Takes MuJoCo camera images with the plan drawn into the scene.

    `run_mujoco` calls `capture` once for each control cycle. Rendering needs a GL
    backend: set MUJOCO_GL=egl on a machine with a GPU before Python starts.
    """

    def __init__(self, every=1, width=480, height=360, distance=5.0, azimuth=-90.0, elevation=-55.0):
        self.every, self.size = every, (height, width)
        self.camera_pose = (distance, azimuth, elevation)
        self.frames, self.times = [], []
        self._renderer, self._count = None, 0

    def _line(self, scn, a, b, radius, rgba):
        import mujoco

        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                             np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        scn.ngeom += 1

    def _sphere(self, scn, center, radius, rgba):
        import mujoco

        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0.0, 0.0]),
                            np.asarray(center, dtype=float), np.eye(3).ravel(),
                            np.asarray(rgba, dtype=np.float32))
        scn.ngeom += 1

    def _polyline(self, scn, xy, z, radius, rgba, stride=1):
        pts = np.asarray(xy)[:, ::stride]
        for i in range(pts.shape[1] - 1):
            self._line(scn, (pts[0, i], pts[1, i], z), (pts[0, i + 1], pts[1, i + 1], z), radius, rgba)

    def capture(self, car, track, obstacles, trail_xy, plan_xy, t, track_inner):
        """Renders one image: the car, and on the floor the path, the lane, the trail and the plan."""
        import mujoco

        self._count += 1
        if (self._count - 1) % self.every:
            return
        if self._renderer is None:
            self._renderer = mujoco.Renderer(car.model, self.size[0], self.size[1])
            self._camera = mujoco.MjvCamera()
            self._camera.distance, self._camera.azimuth, self._camera.elevation = self.camera_pose
        self._camera.lookat[:] = [car.data.xpos[car.body][0], car.data.xpos[car.body][1], 0.0]
        self._renderer.update_scene(car.data, self._camera)
        scn = self._renderer.scene
        self._polyline(scn, track.xy, 0.02, 0.012, (0.0, 0.6, 1.0, 1.0), stride=2)
        if track_inner < 100.0:
            normal = np.vstack((-np.sin(track.heading), np.cos(track.heading)))
            for sign in (1.0, -1.0):
                self._polyline(scn, track.xy + sign * track_inner * normal, 0.02, 0.008,
                               (0.75, 0.75, 0.75, 1.0), stride=2)
        if trail_xy.shape[1] > 1:
            self._polyline(scn, trail_xy, 0.01, 0.02, (1.0, 0.25, 0.2, 0.8))
        if plan_xy is not None:
            for k in range(plan_xy.shape[1]):
                self._sphere(scn, (plan_xy[0, k], plan_xy[1, k], 0.03), 0.035, (0.1, 1.0, 0.3, 0.9))
        for ox, oy, radius, _, _ in obstacles:
            self._sphere(scn, (ox, oy, 0.0), radius, (1.0, 0.1, 0.1, 0.45))
        self.frames.append(self._renderer.render().copy())
        self.times.append(t)

    def save_gif(self, file, fps=10, colors=64):
        """Writes the images as an animated GIF."""
        from PIL import Image

        images = [Image.fromarray(f).quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                  for f in self.frames]
        images[0].save(file, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0,
                       optimize=True)

    def strip(self, count=6):
        """`count` images from the run, side by side, as one array."""
        index = np.linspace(0, len(self.frames) - 1, count).round().astype(int)
        return np.hstack([self.frames[i] for i in index]), [self.times[i] for i in index]
