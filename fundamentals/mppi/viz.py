"""What to draw so that a person can see MPPI think.

The upstream animations draw four things around the car: the reference path, a fan of
gray rollouts (darker for a lower cost), the chosen plan, and two gauges for the inputs.
This file draws the same four things with Matplotlib, from our own runs. The fan gets a
color scale: a rollout with a larger weight is darker and more pink.
Source of the idea: third_party/python_simple_mppi, scripts/pathtracking_kbm.py,
`append_frame` (line 120).
"""

import numpy as np

COLORS = {
    "path": "#d1730f",
    "lane": "#7a7a7a",
    "trail": "#2a6fdb",
    "plan": "#1a9c5b",
    "weight": "#c05192",
    "obstacle": "#d64545",
    "mpc": "#333333",
}


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def weight_shades(weights):
    """Color, line width and drawing order for a fan of rollouts.

    The shade follows weight / largest weight on a root scale, so that small weights stay visible.
    Returns (order, colors, widths): draw in `order`, the heaviest rollout last.
    """
    from matplotlib.colors import to_rgb

    weights = np.asarray(weights, dtype=float)
    share = np.sqrt(weights / max(weights.max(), 1e-300))
    light, dark = np.array(to_rgb("#c9c9c9")), np.array(to_rgb(COLORS["weight"]))
    colors = light[None] + share[:, None] * (dark - light)[None]
    alpha = 0.25 + 0.75 * share
    return np.argsort(weights), np.hstack((colors, alpha[:, None])), 0.4 + 1.6 * share


def pick_rollouts(weights, count, rng=None):
    """Indices of `count` rollouts to draw: the heaviest half of them, and a random half of the rest."""
    weights = np.asarray(weights)
    if len(weights) <= count:
        return np.arange(len(weights))
    rng = rng or np.random.default_rng(0)
    order = np.argsort(weights)[::-1]
    top = order[: count // 2]
    rest = rng.choice(order[count // 2:], size=count - count // 2, replace=False)
    return np.concatenate((top, rest))


def draw_fan(ax, xy, weights, count=120, rng=None, plain=False):
    """Draws rollouts xy (S, T+1, 2), each in the shade of its weight. `plain`: all in one gray, before the weights."""
    from matplotlib.collections import LineCollection

    chosen = pick_rollouts(weights, count, rng)
    order, colors, widths = weight_shades(np.asarray(weights)[chosen])
    if plain:
        colors, widths = np.tile(np.array([0.45, 0.45, 0.45, 0.55]), (len(chosen), 1)), np.full(len(chosen), 0.6)
    lines = LineCollection(np.asarray(xy)[chosen][order], colors=colors[order], linewidths=widths[order], zorder=3)
    ax.add_collection(lines)
    return lines


def draw_track(ax, track, track_inner=None):
    ax.plot(track.xy[0], track.xy[1], color=COLORS["path"], lw=1.4, ls="--", label="path", zorder=2)
    if track_inner is not None and track_inner < 100.0:
        nx, ny = -np.sin(track.heading), np.cos(track.heading)
        for sign, label in ((1.0, "lane edge for the car point"), (-1.0, None)):
            ax.plot(track.xy[0] + sign * track_inner * nx, track.xy[1] + sign * track_inner * ny,
                    color=COLORS["lane"], lw=0.7, label=label, zorder=1)
    ax.set_aspect("equal")


def draw_car(ax, state, length=0.40, width=0.20):
    """The car as a box. `state` is [x, y, v, heading]; the point (x, y) is the middle of the rear axle."""
    x, y, _, heading = state
    corners = np.array([[-0.05, length, length, -0.05, -0.05], [width / 2, width / 2, -width / 2, -width / 2, width / 2]])
    c, s = np.cos(heading), np.sin(heading)
    ax.plot(x + c * corners[0] - s * corners[1], y + s * corners[0] + c * corners[1], color="k", lw=1.5, zorder=6)


def draw_obstacles(ax, obstacles, clearance=None, label=True):
    """Obstacles (x, y, radius, vx, vy) as disks. The dotted ring is the safety distance for the car point."""
    plt = _pyplot()
    for i, obs in enumerate(obstacles):
        ax.add_patch(plt.Circle(obs[:2], obs[2], color=COLORS["obstacle"], alpha=0.5, zorder=2,
                                label="obstacle" if label and i == 0 else None))
        if clearance is not None:
            ax.add_patch(plt.Circle(obs[:2], obs[2] + clearance, fill=False, ls=":", lw=0.8,
                                    color=COLORS["obstacle"], zorder=2))


def _gauge(ax, value, limit, label, unit):
    """A bar between -limit and +limit, as the upstream donut gauges show the inputs."""
    ax.barh([0], [2 * limit], left=-limit, color="#dddddd", height=0.5)
    ax.barh([0], [value], color="k", height=0.5)
    ax.set_xlim(-limit * 1.05, limit * 1.05)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.set_xticks([-limit, 0.0, limit])
    ax.tick_params(labelsize=6, length=2)
    ax.set_title(f"{label} {value:+.2f} {unit}", fontsize=7, pad=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def dashboard_frame(track, car, run, index, obstacles_now, view=1.9, count=90, title=""):
    """One image of a run at the cycle `index`, as an RGB array.

    Left: the car in the middle, the fan of rollouts, the plan, the driven path, the obstacles.
    Right: a small map of the whole track and one gauge for each input.
    """
    plt = _pyplot()
    fig = plt.figure(figsize=(6.4, 3.84), dpi=75)
    grid = plt.GridSpec(6, 3, figure=fig, left=0.02, right=0.98, top=0.93, bottom=0.07, wspace=0.12, hspace=0.9)
    ax = fig.add_subplot(grid[:, :2])
    state = run.states[:, index]
    draw_track(ax, track, car.track_inner)
    draw_obstacles(ax, obstacles_now, car.clearance)
    fan = run.extra["fans"][index]
    draw_fan(ax, fan["xy"], fan["weights"], count, np.random.default_rng(index))
    ax.plot(run.states[0, : index + 1], run.states[1, : index + 1], color=COLORS["trail"], lw=1.6, zorder=4)
    plan = run.plans[index]
    ax.plot(plan[0], plan[1], color=COLORS["plan"], lw=2.0, zorder=5)
    draw_car(ax, state)
    ax.set_xlim(state[0] - view, state[0] + view)
    ax.set_ylim(state[1] - view * 0.82, state[1] + view * 0.82)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or f"t = {run.t[index]:4.1f} s   speed {state[2]:.2f} m/s", fontsize=8, pad=3)

    mini = fig.add_subplot(grid[:3, 2])
    mini.plot(track.xy[0], track.xy[1], color=COLORS["path"], lw=0.9, ls="--")
    mini.plot(run.states[0, : index + 1], run.states[1, : index + 1], color=COLORS["trail"], lw=1.2)
    for obs in obstacles_now:
        mini.add_patch(plt.Circle(obs[:2], obs[2], color=COLORS["obstacle"], alpha=0.6))
    mini.plot(state[0], state[1], "ks", ms=3)
    mini.set_aspect("equal")
    mini.axis("off")
    u = run.inputs[:, index]
    _gauge(fig.add_subplot(grid[3, 2]), float(np.degrees(u[1])), float(np.degrees(car.max_steer)), "steering", "deg")
    _gauge(fig.add_subplot(grid[4, 2]), float(u[0]), car.max_acc, "acceleration", "m/s$^2$")
    legend = fig.add_subplot(grid[5, 2])
    legend.axis("off")
    for row, (color, text) in enumerate(((COLORS["weight"], "rollout, darker = larger weight"),
                                         (COLORS["plan"], "plan of this cycle"),
                                         (COLORS["trail"], "driven path"))):
        legend.plot([0.0, 0.12], [1.0 - 0.5 * row] * 2, color=color, lw=2)
        legend.text(0.17, 1.0 - 0.5 * row, text, fontsize=6.5, va="center")
    legend.set_xlim(0, 1)
    legend.set_ylim(-0.3, 1.3)
    return _to_array(fig)


def _to_array(fig):
    plt = _pyplot()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return image


def save_gif(frames, path, frame_ms=120, colors=48, hold_last=8):
    """Writes RGB arrays as an animated GIF with one small shared palette. Returns the file size in bytes."""
    from PIL import Image

    images = [Image.fromarray(frame) for frame in frames]
    palette = images[len(images) // 2].quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    small = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    durations = [frame_ms] * len(small)
    durations[-1] = frame_ms * hold_last
    small[0].save(path, save_all=True, append_images=small[1:], duration=durations, loop=0, optimize=True)
    from pathlib import Path

    return Path(path).stat().st_size


def run_gif(track, car, run, obstacles, path, cycles=None, every=1, **options):
    """Animates a run that was recorded with keep_plans=True and keep_samples=True."""
    from ..iterative_mpc import scene

    cycles = range(0, len(run.t), every) if cycles is None else cycles
    frames = [dashboard_frame(track, car, run, i, scene.obstacle_states(obstacles, track, run.t[i]), **options)
              for i in cycles]
    return save_gif(frames, path)


# ------------------------------------------------------------------ the five moments of one cycle


def cycle_frames(track, car, state, last_plan_xy, fan_xy, weights, new_plan_xy, next_state, view=(-0.4, 3.6, -1.0, 1.4)):
    """Five images that build one cycle: last plan, rollouts, weights, new plan, one step.

    Returns a list of RGB arrays. The same list makes the figure and the animation.
    """
    plt = _pyplot()
    texts = (
        "1. Start: the plan of the last cycle",
        "2. Sample: add noise to the plan and roll out each try",
        "3. Weigh: a low cost gives a large weight (dark)",
        "4. Update: the weighted mean of the tries is the new plan",
        "5. Act: apply the first input, shift the plan, repeat",
    )
    frames = []
    for stage, text in enumerate(texts):
        fig, ax = plt.subplots(figsize=(6.4, 3.84), dpi=75)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.03)
        draw_track(ax, track, car.track_inner)
        if stage == 1:
            draw_fan(ax, fan_xy, weights, 100, np.random.default_rng(0), plain=True)
        if stage in (2, 3):
            draw_fan(ax, fan_xy, weights, 100, np.random.default_rng(0))
        if stage <= 2:
            ax.plot(last_plan_xy[0], last_plan_xy[1], color=COLORS["plan"], lw=1.6, ls=":", zorder=5)
        if stage >= 3:
            ax.plot(new_plan_xy[0], new_plan_xy[1], color=COLORS["plan"], lw=2.2, zorder=5)
        if stage == 4:
            ax.plot([state[0], next_state[0]], [state[1], next_state[1]], color=COLORS["trail"], lw=2.4, zorder=6)
            draw_car(ax, next_state)
        else:
            draw_car(ax, state)
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(text, fontsize=10, pad=4)
        frames.append(_to_array(fig))
    return frames
