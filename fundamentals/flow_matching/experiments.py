"""Runs the experiments of the lesson. Writes figures/flow_matching_results.json and the figures.

    python -m fundamentals.flow_matching.experiments            # all experiments, about 2 minutes on one CPU
    python -m fundamentals.flow_matching.experiments --quick    # short training, no figures

Each experiment has a fixed seed. A second run gives the same numbers.
"""

import argparse
import json
import pathlib
import time

import numpy as np
from scipy.spatial.distance import cdist

from . import action_chunk, fields, guidance, kv_cache, paths, train

FIGURES = pathlib.Path(__file__).parent / "figures"
RESULTS = FIGURES / "flow_matching_results.json"

N_DATA = 240  # data points, as in figure 2 of the post
SD = 0.18  # standard deviation of one cluster
STEP_COUNTS = (1, 2, 3, 4, 5, 8, 10, 20, 50, 100, 200, 1000)

# Role colors of tools/formula_style.md.
BLUE, ORANGE, GREEN, PINK, VIOLET, GRAY = "#3078db", "#bd601c", "#168874", "#c05192", "#7d6cc4", "#666666"


def make_data(seed=0):
    return paths.ring(N_DATA, np.random.default_rng(seed), sd=SD)


def fresh_data(n, seed):
    """New data points with a random cluster for each point."""
    rng = np.random.default_rng(seed)
    centers = paths.ring_centers()
    return centers[rng.integers(0, len(centers), size=n)] + SD * rng.standard_normal((n, 2))


def _rounded(value, digits=4):
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v, digits) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.{digits}g}")
    if isinstance(value, np.integer):
        return int(value)
    return value


def crossing_pairs(path, same_step=False):
    """Number of trajectory pairs that cross. `path` is (steps + 1, particles, 2).

    same_step = False: the two drawn curves cross somewhere in the plane, at any two times.
    same_step = True:  the two points cross inside the same time step: same place, same time.
    """
    def side(o, a, b):
        return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])

    def hits(a0, a1, b0, b1):
        return (side(a0, a1, b0) * side(a0, a1, b1) < 0) & (side(b0, b1, a0) * side(b0, b1, a1) < 0)

    start, end = path[:-1], path[1:]  # (S, P, 2)
    count = 0
    for i in range(path.shape[1] - 1):
        if same_step:
            hit = hits(start[:, i][:, None], end[:, i][:, None], start[:, i + 1:], end[:, i + 1:])  # (S, J)
            count += int(hit.any(axis=0).sum())
        else:
            hit = hits(start[:, i][:, None, None], end[:, i][:, None, None], start[:, i + 1:][None], end[:, i + 1:][None])
            count += int(hit.any(axis=(0, 1)).sum())
    return count


# ------------------------------------------------------------------ the experiments

def e1_lines_and_field(data):
    """Stage 2: straight training lines cross. The trajectories of the average field bend."""
    rng = np.random.default_rng(1)
    x0 = rng.standard_normal((N_DATA, 2))
    x1 = data[rng.integers(0, N_DATA, size=N_DATA)]
    exact = lambda x, t: fields.empirical_velocity(x, t, data)
    times = np.linspace(0.0, 1.0, 201)[:, None, None]
    lines = (1.0 - times) * x0[None] + times * x1[None]  # the straight lines, at the same 201 times
    _, path = fields.euler(exact, x0, 200, return_path=True)
    detour = fields.straightness(path)
    determinant = fields.flow_map_determinant(exact, x0, 160, 0.8)
    pairs = N_DATA * (N_DATA - 1) // 2
    # The same point, two lines: the velocities of single lines differ, their average is the field.
    probe, t = np.array([[0.6, 0.3]]), 0.3
    _, _, share = fields.mixture_posteriors(probe, t, data, 0.0)
    line_velocity = paths.conditional_velocity_at(probe, data, t)
    spread = np.sqrt((share[0] * ((line_velocity - share[0] @ line_velocity) ** 2).sum(axis=1)).sum())
    out = {
        "pairs_of_trajectories": pairs,
        "crossing_pairs_training_lines": crossing_pairs(lines[::200]),
        "crossing_pairs_field_trajectories": crossing_pairs(path[::4]),
        "same_time_crossings_until_t_0.99_training_lines": crossing_pairs(lines[:199], same_step=True),
        "same_time_crossings_until_t_0.99_field_trajectories": crossing_pairs(path[:199], same_step=True),
        "same_time_crossings_all_steps_field_trajectories": crossing_pairs(path, same_step=True),
        "flow_map_determinant_at_t_0.8_min": float(determinant.min()),
        "flow_map_determinant_at_t_0.8_max": float(determinant.max()),
        "detour_training_lines": 1.0,
        "detour_field_mean": detour.mean(),
        "detour_field_median": float(np.median(detour)),
        "detour_field_max": detour.max(),
        "probe_point": probe[0].tolist(),
        "probe_time": t,
        "probe_average_velocity": fields.empirical_velocity(probe, t, data)[0].tolist(),
        "probe_spread_of_line_velocities": spread,
    }
    return out, {"x0": x0, "x1": x1, "path": path}


def e2_step_count(data):
    """Stage 4: the number of Euler steps, with the exact field of the data set."""
    centers = paths.ring_centers()
    starts = np.random.default_rng(2).standard_normal((2000, 2))
    reference = fresh_data(2000, seed=20)
    exact = lambda x, t: fields.empirical_velocity(x, t, data)
    population = lambda x, t: fields.mixture_velocity(x, t, centers, SD)
    rows, finals = [], {}
    for n in STEP_COUNTS:
        x = fields.euler(exact, starts, n)
        xp = fields.euler(population, starts, n)
        finals[n] = x
        to_center = fields.nearest_distance(x, centers)
        to_data = fields.nearest_distance(x, data)
        rows.append({
            "steps": n,
            "mean_distance_to_center": to_center.mean(),
            "share_within_3_sd": (to_center < 3 * SD).mean(),
            "share_within_1_of_origin": (np.linalg.norm(x, axis=1) < 1.0).mean(),
            "share_on_a_training_point": (to_data < 1e-6).mean(),
            "median_distance_to_training_point": float(np.median(to_data)),
            "energy_distance": fields.energy_distance(x, reference),
            "population_mean_distance_to_center": fields.nearest_distance(xp, centers).mean(),
            "population_energy_distance": fields.energy_distance(xp, reference),
        })
    one = fields.euler(exact, starts, 1)
    gaps = cdist(finals[1000], data)
    on_point = gaps.min(axis=1) < 1e-6
    reached = gaps.argmin(axis=1)[on_point]
    # Order of the Euler error, on the smooth population field.
    fine = fields.euler(population, starts[:500], 3200)
    errors = {n: float(np.linalg.norm(fields.euler(population, starts[:500], n) - fine, axis=1).mean())
              for n in (25, 50, 100, 200, 400)}
    ns = np.array(sorted(errors))
    slope = np.polyfit(np.log(ns), np.log([errors[n] for n in ns]), 1)[0]
    figure_code = fields.euler(lambda x, t: fields.figure_velocity(x, t, data), starts, 200)
    out = {
        "starts": len(starts),
        "rows": rows,
        "distinct_training_points_reached_1000_steps": int(len(np.unique(reached))),
        "largest_group_of_starts_on_one_training_point": int(np.bincount(reached).max()),
        "one_step_max_distance_to_data_mean": float(np.linalg.norm(one - data.mean(axis=0), axis=1).max()),
        "data_mean": data.mean(axis=0).tolist(),
        "data_mean_distance_to_center": fields.nearest_distance(data, centers).mean(),
        "theory_mean_distance_to_center": SD * np.sqrt(np.pi / 2.0),
        "reference_energy_distance": fields.energy_distance(fresh_data(2000, seed=21), reference),
        "euler_error_population": errors,
        "euler_error_order": slope,
        "figure_code_200_steps_median_distance_to_training_point":
            float(np.median(fields.nearest_distance(figure_code, data))),
    }
    return out, {"starts": starts, "finals": finals}


def cfm_loss(field, data, n, seed):
    """Monte Carlo value of the two losses of a velocity field: (conditional loss, marginal loss).

    conditional: the error against the velocity x1 - x0 of the single line. This is the training loss.
    marginal:    the error against the average velocity. No training can compute it for real data.
    """
    rng = np.random.default_rng(seed)
    x1 = data[rng.integers(0, len(data), size=n)]
    x0 = rng.standard_normal((n, 2))
    t = rng.uniform(0.0, 1.0, size=n)
    xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
    predicted = np.vstack([field(xt[lo:lo + 4000], t[lo:lo + 4000]) for lo in range(0, n, 4000)])
    average = np.vstack([fields.empirical_velocity(xt[lo:lo + 4000], t[lo:lo + 4000], data) for lo in range(0, n, 4000)])
    conditional = ((predicted - (x1 - x0)) ** 2).sum(axis=1)
    marginal = ((predicted - average) ** 2).sum(axis=1)
    gap = conditional - marginal
    return float(conditional.mean()), float(marginal.mean()), float(gap.std() / np.sqrt(n))


def e3_training(data, steps):
    """Stage 3: a network learns the field by regression."""
    centers = paths.ring_centers()
    starts = np.random.default_rng(3).standard_normal((2000, 2))
    reference = fresh_data(2000, seed=30)
    t0 = time.perf_counter()
    result = train.train_cfm(data, steps=steps, seed=0)
    seconds = time.perf_counter() - t0
    net = train.network_field(result.params)
    exact = lambda x, t: fields.empirical_velocity(x, t, data)
    zero = lambda x, t: np.zeros_like(x)
    net_c, net_m, net_se = cfm_loss(lambda x, t: train.forward(result.params, x, t), data, 40000, seed=31)
    zero_c, zero_m, zero_se = cfm_loss(zero, data, 40000, seed=31)
    exact_c, exact_m, exact_se = cfm_loss(exact, data, 40000, seed=31)

    def describe(x):
        to_center = fields.nearest_distance(x, centers)
        return {
            "mean_distance_to_center": to_center.mean(),
            "share_within_3_sd": (to_center < 3 * SD).mean(),
            "median_distance_to_training_point": float(np.median(fields.nearest_distance(x, data))),
            "share_on_a_training_point": (fields.nearest_distance(x, data) < 1e-6).mean(),
            "energy_distance": fields.energy_distance(x, reference),
        }

    samples = {
        "network_10_steps": fields.euler(net, starts, 10),
        "network_50_steps": fields.euler(net, starts, 50),
        "exact_field_200_steps": fields.euler(exact, starts, 200),
        "population_field_50_steps": fields.euler(lambda x, t: fields.mixture_velocity(x, t, centers, SD), starts, 50),
        "new_data": fresh_data(2000, seed=32),
    }
    out = {
        "training_steps": steps,
        "batch": 512,
        "weights": int(sum(v.size for v in result.params.values())),
        "seconds": seconds,
        "loss_first_100_steps": result.losses[0],
        "loss_last_100_steps": result.losses[-1],
        "loss_conditional": {"network": net_c, "exact_field": exact_c, "zero_field": zero_c},
        "loss_marginal": {"network": net_m, "exact_field": exact_m, "zero_field": zero_m},
        "loss_gap": {"network": net_c - net_m, "exact_field": exact_c - exact_m, "zero_field": zero_c - zero_m},
        "loss_gap_standard_error": {"network": net_se, "exact_field": exact_se, "zero_field": zero_se},
        "loss_samples": 40000,
        "samples": {k: describe(v) for k, v in samples.items()},
    }
    return out, {"losses": result.losses, "samples": samples, "params": result.params}


def e4_targets():
    """Stage 5: velocity, end point and noise are three views of one prediction."""
    centers = paths.ring_centers()
    population = lambda x, t: fields.mixture_velocity(x, t, centers, SD)
    starts = np.random.default_rng(4).standard_normal((2000, 2))
    grid = np.arange(10) / 10.0  # the times of 10 Euler steps
    error_sd = 0.05
    NOISE_FIRST_TIME = 0.02  # our choice: the first step of the noise form uses this time in place of 0

    def sampler(kind, seed):
        rng = np.random.default_rng(seed)

        def field(x, t):
            v = population(x, t)
            noise = error_sd * rng.standard_normal(x.shape)
            if kind == "velocity":
                return v + noise
            if kind == "end_point":
                return paths.velocity_from_endpoint(x, t, paths.endpoint_from_velocity(x, t, v) + noise)
            t_safe = max(t, NOISE_FIRST_TIME)  # the conversion from the noise has no value at t = 0
            return paths.velocity_from_noise(x, t_safe, paths.noise_from_velocity(x, t_safe, v) + noise)

        return fields.euler(field, starts, 10)

    clean = fields.euler(population, starts, 10)
    rows = {}
    for kind in ("velocity", "end_point", "noise"):
        x = sampler(kind, seed=40)
        rows[kind] = {
            "mean_shift_of_the_sample": float(np.linalg.norm(x - clean, axis=1).mean()),
            "mean_distance_to_center": fields.nearest_distance(x, centers).mean(),
        }
    out = {
        "error_sd_of_the_prediction": error_sd,
        "times_of_10_steps": grid.tolist(),
        "largest_factor_end_point": float((1.0 / (1.0 - grid)).max()),
        "largest_factor_noise_after_first_step": float((1.0 / grid[1:]).max()),
        "factor_noise_at_first_step": "no value: division by 0",
        "noise_form_first_step_time": NOISE_FIRST_TIME,
        "noise_form_first_step_factor": 1.0 / NOISE_FIRST_TIME,
        "factor_at_t_0.5": 2.0,
        "sampling_with_a_noisy_predictor": rows,
        "clean_mean_distance_to_center": fields.nearest_distance(clean, centers).mean(),
    }
    return out


def e5_guidance():
    """Stage 6: guidance for a condition and for a constraint."""
    centers = paths.ring_centers()
    starts = np.random.default_rng(5).standard_normal((2000, 2))
    wanted = [0, 1, 2]  # the condition: the three clusters on the right
    uncond = lambda x, t: fields.mixture_velocity(x, t, centers, SD)
    cond = lambda x, t: fields.mixture_velocity(x, t, centers[wanted], SD)
    cfg_rows, cfg_samples = [], {}
    for w in (0.0, 1.0, 2.0, 4.0):
        x = fields.euler(lambda x, t, w=w: guidance.classifier_free(uncond(x, t), cond(x, t), w), starts, 50)
        cfg_samples[w] = x
        d = np.linalg.norm(x[:, None] - centers[None], axis=2)
        nearest, dist = d.argmin(axis=1), d.min(axis=1)
        inside = np.isin(nearest, wanted) & (dist < 3 * SD)
        shares = np.array([(nearest[inside] == k).mean() for k in wanted])
        cfg_rows.append({
            "w": w,
            "share_in_wanted_clusters": inside.mean(),
            "shares_of_the_three_clusters": shares.tolist(),
            "entropy_of_shares_bits": float(-(shares * np.log2(np.maximum(shares, 1e-12))).sum()),
            "mean_radius": float(np.linalg.norm(x, axis=1).mean()),
        })
    # The two forms of the same guidance agree: velocities and scores.
    x, t, w = starts[:200], 0.4, 2.5
    mixed_velocity = guidance.classifier_free(uncond(x, t), cond(x, t), w)
    mixed_score = guidance.classifier_free(paths.score_from_velocity(x, t, uncond(x, t)),
                                           paths.score_from_velocity(x, t, cond(x, t)), w)
    identity_gap = float(np.abs(mixed_velocity - paths.velocity_from_score(x, t, mixed_score)).max())

    forbidden_center, forbidden_radius = centers[0], 0.6
    cost = guidance.disc_cost(forbidden_center, forbidden_radius)
    con_rows, con_samples = [], {}
    for strength in (0.0, 2.0, 10.0, 50.0, 200.0):
        for n in (10, 50):
            x = fields.euler(guidance.constraint_guided(uncond, cost, strength), starts, n)
            con_samples[(strength, n)] = x
            con_rows.append({
                "strength": strength,
                "steps": n,
                "share_inside_forbidden_disc": (np.linalg.norm(x - forbidden_center, axis=1) < forbidden_radius).mean(),
                "share_within_3_sd_of_a_cluster": (fields.nearest_distance(x, centers) < 3 * SD).mean(),
                "largest_coordinate": float(np.abs(x).max()),
            })
    # Early in the walk the predicted end point is the mean of all data, far from the disc.
    early = paths.endpoint_from_velocity(starts, 0.0, uncond(starts, 0.0))
    _, path = fields.euler(uncond, starts, 50, return_path=True)
    ends_inside = np.linalg.norm(path[-1] - forbidden_center, axis=1) < forbidden_radius
    first_seen = []
    for k in range(50):
        t = k / 50
        predicted = paths.endpoint_from_velocity(path[k][ends_inside], t, uncond(path[k][ends_inside], t))
        first_seen.append((np.linalg.norm(predicted - forbidden_center, axis=1) < forbidden_radius).mean())
    first_seen = np.array(first_seen)
    out = {
        "classifier_free": cfg_rows,
        "velocity_form_minus_score_form": identity_gap,
        "forbidden_disc": {"center": forbidden_center.tolist(), "radius": forbidden_radius},
        "constraint": con_rows,
        "predicted_end_point_at_t_0_max_distance_from_origin": float(np.linalg.norm(early, axis=1).max()),
        "time_when_half_of_the_colliding_samples_predict_the_collision":
            float(np.argmax(first_seen >= 0.5) / 50),
        "share_predicting_the_collision_at_t_0.1": float(first_seen[5]),
    }
    return out, {"cfg": cfg_samples, "constraint": con_samples, "starts": starts}


def e6_action_chunk():
    """Stage 7a: one chunk of 50 waypoints, diffusion against flow matching."""
    clean = action_chunk.demo_chunk()
    detours_ddpm, detours_flow, keep = [], [], None
    for seed in range(20):
        rng = np.random.default_rng(60 + seed)
        start = rng.standard_normal(clean.shape)
        ddpm = action_chunk.ddpm_sample(clean, start, rng, steps=50)
        flow = action_chunk.flow_sample(clean, start, steps=10)
        detours_ddpm.append(action_chunk.detour(ddpm).mean())
        detours_flow.append(action_chunk.detour(flow).mean())
        if seed == 0:
            keep = (start, ddpm, flow)
    one = action_chunk.flow_sample(clean, keep[0], steps=1)
    out = {
        "waypoints": len(clean),
        "network_calls": {"diffusion": 50, "flow_matching": 10},
        "detour_diffusion_mean": float(np.mean(detours_ddpm)),
        "detour_diffusion_sd": float(np.std(detours_ddpm)),
        "detour_flow_matching_mean": float(np.mean(detours_flow)),
        "final_error_diffusion": float(np.abs(keep[1][-1] - clean).max()),
        "final_error_flow_matching": float(np.abs(keep[2][-1] - clean).max()),
        "final_error_flow_matching_one_step": float(np.abs(one[-1] - clean).max()),
        "seeds": 20,
    }
    return out, {"clean": clean, "ddpm": keep[1], "flow": keep[2]}


def e7_time_density():
    """Stage 3, detail: pi0 trains more often on noisy points."""
    tau = paths.sample_pi0_time(200000, np.random.default_rng(7))
    grid = np.linspace(0.0, 1.0, 20001)
    density = paths.pi0_time_density(grid)
    area = float(((density[1:] + density[:-1]) / 2.0 * np.diff(grid)).sum())
    return {
        "samples": len(tau),
        "area_under_the_density": area,
        "density_at_0": float(paths.pi0_time_density(0.0)),
        "share_below_0.5": float(paths.pi0_time_cdf(0.5)),
        "share_below_0.5_sampled": float((tau < 0.5).mean()),
        "share_above_0.9": float(1.0 - paths.pi0_time_cdf(0.9)),
        "share_above_0.9_uniform": 0.1,
        "mean": float(tau.mean()),
        "largest_sample": float(tau.max()),
    }


def e8_kv_cache():
    """Stage 7b: the cache of the observation is exact, because of the mask."""
    rng = np.random.default_rng(8)
    prefix, state, actions, dim, steps = 5, 1, 4, 16, 10
    layers = kv_cache.init_layers(rng, dim, 3)
    blocks = [0] * prefix + [1] * state + [2] * actions
    first = prefix + state
    tokens = rng.standard_normal((first, dim))
    out = {}
    for name, allowed in (("block_mask", kv_cache.block_mask(blocks)),
                          ("full_mask", np.ones((first + actions, first + actions), dtype=bool))):
        cache = kv_cache.cache_prefix(layers, tokens, allowed[:first, :first])
        worst = 0.0
        for _ in range(steps):
            action_tokens = rng.standard_normal((actions, dim))
            full = kv_cache.forward_full(layers, np.vstack((tokens, action_tokens)), allowed)
            cached = kv_cache.forward_suffix(layers, action_tokens, cache, allowed[first:, :])
            worst = max(worst, float(np.abs(full[first:] - cached).max()))
        out[f"largest_difference_{name}"] = worst
    again, cached_pairs = kv_cache.attention_pairs(first, actions, steps)
    out.update({"tokens": {"prefix": prefix, "state": state, "action": actions}, "integration_steps": steps,
                "pairs_all_tokens_again": again, "pairs_with_cache": cached_pairs})
    return out


def e9_path_shape():
    """Gap check: is the straight path straighter than a variance-preserving path, on this data?"""
    centers = paths.ring_centers()
    starts = np.random.default_rng(9).standard_normal((1000, 2))
    reference = fresh_data(2000, seed=90)
    out = {}
    for name, schedule in (("straight", paths.linear_schedule), ("variance_preserving", paths.vp_schedule)):
        field = lambda x, t, schedule=schedule: fields.mixture_velocity(x, t, centers, SD, schedule=schedule)
        _, path = fields.euler(field, starts, 400, return_path=True)
        detour = fields.straightness(path)
        out[name] = {
            "detour_mean": detour.mean(),
            "detour_median": float(np.median(detour)),
            "velocity_at_time_0_largest": float(np.abs(field(starts, 0.0)).max()),
            "energy_distance_by_steps": {
                str(n): fields.energy_distance(fields.euler(field, starts, n), reference) for n in (1, 2, 4, 10, 50)},
        }
    return out


# ------------------------------------------------------------------ figures

def draw(data, a1, a2, a3, a5, a6):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    centers = paths.ring_centers()
    lim = 4.2

    def frame(ax, title):
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10)

    # 01: training lines and the average field
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    t_show = 0.5
    frame(axes[0], "Training: straight lines, they cross")
    for p, q in zip(a1["x0"], a1["x1"]):
        axes[0].plot([p[0], q[0]], [p[1], q[1]], color=GRAY, lw=0.5, alpha=0.35)
    mid = (1 - t_show) * a1["x0"] + t_show * a1["x1"]
    axes[0].scatter(*a1["x0"].T, s=6, color=ORANGE, label="noise $x_0$")
    axes[0].scatter(*data.T, s=6, color=GREEN, label="data $x_1$")
    axes[0].scatter(*mid.T, s=9, color=BLUE, label="$x_t$ at $t = 0.5$")
    axes[0].legend(loc="upper left", fontsize=7, framealpha=0.9)
    frame(axes[1], "The average velocity field at $t = 0.5$")
    gx, gy = np.meshgrid(np.arange(-3.9, 4.0, 0.6), np.arange(-3.9, 4.0, 0.6))
    grid = np.stack((gx.ravel(), gy.ravel()), axis=1)
    v = fields.empirical_velocity(grid, t_show, data)
    axes[1].quiver(grid[:, 0], grid[:, 1], v[:, 0], v[:, 1], color=GRAY, angles="xy", scale=95, width=0.004)
    axes[1].scatter(*data.T, s=6, color=GREEN)
    frame(axes[2], "Sampling: the trajectories bend")
    path = a1["path"]
    for i in range(path.shape[1]):
        axes[2].plot(path[:, i, 0], path[:, i, 1], color=BLUE, lw=0.5, alpha=0.4)
    axes[2].scatter(*path[0].T, s=6, color=ORANGE)
    axes[2].scatter(*path[-1].T, s=8, color=GREEN)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_lines_and_field.png", dpi=130, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # 02: the number of steps
    shown = (1, 2, 4, 10, 200)
    fig, axes = plt.subplots(1, len(shown) + 1, figsize=(16, 3.2), gridspec_kw={"width_ratios": [1] * len(shown) + [1.25]})
    for ax, n in zip(axes, shown):
        frame(ax, f"{n} step" + ("s" if n > 1 else ""))
        ax.scatter(*data.T, s=5, color=GREEN, alpha=0.5)
        ax.scatter(*a2["finals"][n][:400].T, s=5, color=BLUE)
    ax = axes[-1]
    rows = a2["rows"]
    ax.plot([r["steps"] for r in rows], [r["mean_distance_to_center"] for r in rows], "o-", color=BLUE, ms=3,
            label="exact field of the data set")
    ax.axhline(a2["theory"], color=GREEN, ls="--", lw=1, label="data itself")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Euler steps")
    ax.set_ylabel("mean distance to nearest center")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_step_count.png", dpi=130, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # 03: training
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.7), gridspec_kw={"width_ratios": [1.25, 1, 1, 1.25]})
    ax = axes[0]
    ax.plot(100 * (1 + np.arange(len(a3["losses"]))), a3["losses"], color=BLUE, label="training loss")
    ax.axhline(a3["floor"], color=ORANGE, ls="--", lw=1, label="loss of the exact field")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.set_ylim(a3["floor"] - 0.4, a3["floor"] + 1.6)
    ax.legend(fontsize=7)
    frame(axes[1], "Network, 50 steps")
    axes[1].scatter(*data.T, s=5, color=GREEN, alpha=0.5)
    axes[1].scatter(*a3["samples"]["network_50_steps"][:600].T, s=4, color=BLUE)
    frame(axes[2], "Exact field, 200 steps")
    axes[2].scatter(*data.T, s=5, color=GREEN, alpha=0.5)
    axes[2].scatter(*a3["samples"]["exact_field_200_steps"][:600].T, s=4, color=BLUE)
    ax = axes[3]
    bins = np.linspace(0.0, 0.25, 40)
    for key, color, label in (("exact_field_200_steps", ORANGE, "exact field"), ("network_50_steps", BLUE, "network"),
                              ("new_data", GREEN, "new data")):
        ax.hist(fields.nearest_distance(a3["samples"][key], data), bins=bins, histtype="step", color=color, label=label)
    ax.set_xlabel("distance to nearest training point")
    ax.set_ylabel("samples")
    ax.set_yscale("log")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_training.png", dpi=130, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # 04: guidance
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    for ax, w in zip(axes[:3], (1.0, 2.0, 4.0)):
        frame(ax, f"Condition: right clusters, w = {w:g}")
        ax.scatter(*centers.T, s=30, facecolors="none", edgecolors=GREEN)
        ax.scatter(*a5["cfg"][w][:600].T, s=4, color=BLUE)
    for ax, strength in zip(axes[3:], (0.0, 10.0)):
        frame(ax, f"Forbidden disc, strength = {strength:g}")
        ax.add_patch(plt.Circle(centers[0], 0.6, color=ORANGE, alpha=0.3))
        ax.scatter(*centers.T, s=30, facecolors="none", edgecolors=GREEN)
        ax.scatter(*a5["constraint"][(strength, 50)][:800].T, s=4, color=BLUE)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_guidance.png", dpi=130, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # 05: one action chunk
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, key, title in ((axes[0], "ddpm", "Diffusion: 50 network calls"), (axes[1], "flow", "Flow matching: 10 network calls")):
        frame(ax, title)
        ax.plot(*a6["clean"].T, color=GREEN, lw=5, alpha=0.5, label="true chunk")
        ax.plot(*a6[key][0].T, ".", color=ORANGE, ms=4, label="start: noise")
        ax.plot(a6[key][:, 25, 0], a6[key][:, 25, 1], "-o", color=VIOLET, lw=1, ms=2.5, label="path of waypoint 25")
        ax.plot(*a6[key][-1].T, ".", color=BLUE, ms=4, label="result")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "05_action_chunk.png", dpi=130, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def draw_flow_gif(data, path):
    """A short animation: noise points walk along the average field into the clusters."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    frames = []
    for k in list(range(0, 201, 8)) + [200] * 6:
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-4.2, 4.2)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.scatter(*data.T, s=4, color=GREEN, alpha=0.35)
        ax.scatter(*path[k].T, s=6, color=BLUE)
        ax.set_title(f"t = {k / 200:.2f}", fontsize=9)
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=80)
        plt.close(fig)
        frames.append(Image.open(buffer).convert("P", palette=Image.Palette.ADAPTIVE, colors=32))
    frames[0].save(FIGURES / "00_flow.gif", save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)


# ------------------------------------------------------------------ main

def run(quick=False):
    data = make_data()
    t0 = time.perf_counter()
    r1, a1 = e1_lines_and_field(data)
    r2, a2 = e2_step_count(data)
    r3, a3 = e3_training(data, steps=600 if quick else 6000)
    r5, a5 = e5_guidance()
    r6, a6 = e6_action_chunk()
    results = {
        "about": "Numbers of fundamentals/flow_matching/README.md. Made by experiments.py; each experiment has a fixed seed.",
        "data": {"points": N_DATA, "clusters": 8, "radius": 2.6, "cluster_sd": SD, "seed": 0},
        "e1_lines_and_field": r1,
        "e2_step_count": r2,
        "e3_training": r3,
        "e4_targets": e4_targets(),
        "e5_guidance": r5,
        "e6_action_chunk": r6,
        "e7_time_density": e7_time_density(),
        "e8_kv_cache": e8_kv_cache(),
        "e9_path_shape": e9_path_shape(),
    }
    results = _rounded(results)
    results["seconds_total"] = round(time.perf_counter() - t0, 1)
    arrays = (a1, {**a2, "rows": r2["rows"], "theory": r2["theory_mean_distance_to_center"]},
              {**a3, "floor": r3["loss_conditional"]["exact_field"]}, a5, a6)
    return data, results, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short training, no figures, no result file")
    args = parser.parse_args()
    data, results, arrays = run(quick=args.quick)
    if args.quick:
        print(json.dumps(results, indent=1)[:3000])
        return
    FIGURES.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    draw(data, *arrays)
    draw_flow_gif(data, arrays[0]["path"])
    print(f"wrote {RESULTS.relative_to(pathlib.Path(__file__).parent)} and 6 figures in {results['seconds_total']} s")


if __name__ == "__main__":
    main()
