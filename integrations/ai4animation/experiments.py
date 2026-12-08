"""The experiments of the lesson. Each one writes its numbers to results/results.json and one figure.

Run from the repository root:

    pixi run --frozen -e pora python -m integrations.ai4animation.experiments            # all, about 15 minutes
    pixi run --frozen -e pora python -m integrations.ai4animation.experiments e3 e5      # a part
    pixi run --frozen -e pora python -m integrations.ai4animation.experiments --quick    # short training, no file written

E1  the skeleton and the motion data
E2  the phase of a gait, from the Fourier transform and from a periodic autoencoder
E3  two valid futures: a plain network against codebook matching
E4  the generator feeds on its own output for 30 s
E5  the same pose sequence in animation and on the robot
"""

from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import gaits, generator, phase, robot, track

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "results.json"
FIGURES = HERE / "figures"
QUICK = False
PAIR_A, PAIR_B = (0, 3), (1, 2)  # FR + RL and FL + RR: the two diagonal pairs of a trot
COLORS = {"data": "#444444", "plain": "#d95f02", "codebook": "#1b9e77", "clock": "#7570b3", "robot": "#e7298a"}


def steps(full):
    return max(full // 10, 150) if QUICK else full


# ------------------------------------------------------------------------------------------- shared helpers


def two_branch_data(n, seed):
    """A task with two valid answers: y = +x s or y = -x s, each with odds 1/2, s = one sine period, 16 samples."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 2.0, size=(n, 1))
    shape = np.sin(np.pi * np.linspace(-1.0, 1.0, 16))
    sign = rng.choice([-1.0, 1.0], size=(n, 1))
    return x.astype(np.float32), (sign * x * shape).astype(np.float32)


def branch_error(x, pred):
    """How far predictions are from the nearer of the two valid answers, as a share of the answer size."""
    shape = np.sin(np.pi * np.linspace(-1.0, 1.0, 16))
    truth = np.asarray(x, dtype=float) * shape
    pred = np.asarray(pred, dtype=float)
    size = np.linalg.norm(truth, axis=-1)
    plus = np.linalg.norm(pred - truth, axis=-1)
    minus = np.linalg.norm(pred + truth, axis=-1)
    return {"error_to_nearest_answer": float(np.mean(np.minimum(plus, minus) / size)),
            "size_ratio": float(np.mean(np.linalg.norm(pred, axis=-1) / size)),
            "share_plus": float(np.mean(plus < minus))}


def gait_windows(clips, half=30):
    """Windows of joint velocity around each frame of the steady clips, each curve with its mean removed.

    Returns windows (S, 12, 2 half + 1) and meta (S, 4) = clip index, frame, true gait phase, true frequency.
    """
    xs, meta = [], []
    for ci, c in enumerate(clips):
        if c["amplitude"].min() < 1.0:
            continue
        dq = generator.joint_velocity(c["q"], c["fps"])
        for i in range(half, len(dq) - half):
            w = dq[i - half: i + half + 1].T
            xs.append(w - w.mean(1, keepdims=True))
            meta.append((ci, i, c["psi"][i], c["freq"][i]))
    return np.array(xs, dtype=np.float32), np.array(meta)


def phase_report(amplitude, frequency, shift, meta):
    """Compares learned phase channels with the gait phase that the script knows.

    For each channel: the mean amplitude and frequency; the median error of the frequency in Hz against
    h times the true frequency (h = 1 or 2, the nearer one); how much the frequency moves inside one
    clip; and the median distance between the learned phase and -h times the true phase, in cycles,
    after the best constant offset.
    """
    rows = []
    for ch in range(amplitude.shape[1]):
        harmonic = int(np.clip(np.round(np.median(frequency[:, ch] / meta[:, 3])), 1, 2))
        gap = (shift[:, ch] + harmonic * meta[:, 2]) % 1.0
        center = np.angle(np.mean(np.exp(2j * np.pi * gap))) / (2.0 * np.pi)
        jitter = [frequency[meta[:, 0] == c, ch].std() for c in np.unique(meta[:, 0])]
        rows.append({"amplitude": float(amplitude[:, ch].mean()), "frequency_hz": float(frequency[:, ch].mean()),
                     "harmonic": harmonic,
                     "frequency_error_hz": float(np.median(np.abs(frequency[:, ch] - harmonic * meta[:, 3]))),
                     "frequency_jitter_hz": float(np.mean(jitter)),
                     "phase_error_cycles": float(np.median(phase.circular_error(gap, center)))})
    return rows


def pair_lift(sequence):
    """Lift of the two diagonal pairs in the first 6 poses (0.17 s) of predicted sequences (..., 16, 12), in m."""
    z = robot.feet_in_trunk(np.asarray(sequence, dtype=float).reshape(sequence.shape[:-1] + (4, 3)))[..., 2]
    lift = z[..., :6, :].max(-2) - z[..., 0, :]
    return lift[..., list(PAIR_A)].mean(-1), lift[..., list(PAIR_B)].mean(-1)


def step_frequency(q, fps=gaits.FPS):
    """Steps per second of each foot: how often its height rises through its middle level. Mean over the feet."""
    z = robot.feet_in_trunk(q)[..., 2]
    mid = 0.5 * (z.max(0) + z.min(0))
    rises = ((z[:-1] < mid) & (z[1:] >= mid)).sum(0)
    return float(rises.mean() * fps / (len(q) - 1))


def describe(q, fps=gaits.FPS):
    """Step frequency (Hz), foot lift (m) and the forward speed that the stance feet imply (m/s)."""
    z = robot.feet_in_trunk(q)[..., 2]
    return {"step_frequency_hz": step_frequency(q, fps), "lift_m": float(np.mean(z.max(0) - z.min(0))),
            "implied_speed_mps": float(np.mean(generator.implied_speed(q, fps)))}


@lru_cache(maxsize=None)
def data(seed=0):
    import torch

    clips = gaits.dataset(seed=seed)
    x, y, info = generator.samples(clips)
    return clips, torch.tensor(x), torch.tensor(y), info


@lru_cache(maxsize=None)
def trained(kind, seed=0, hard=True):
    """One trained generator: kind is "plain" or "codebook"."""
    import torch

    from . import models

    _, x, y, _ = data()
    torch.manual_seed(seed)
    if kind == "plain":
        net = models.Regressor(generator.X_DIM, generator.Y_DIM, 256)
    else:
        net = models.CodebookMatching(generator.X_DIM, generator.Y_DIM, 8, 8, 256, hard=hard)
    net.fit_scalers(x, y)
    start = time.perf_counter()
    loss = models.fit(net, (x, y), steps(4000), batch=128, seed=seed)
    return net, loss, time.perf_counter() - start


def command_track(seconds, speed, turn=0.0, wait=1.0):
    """A command that is zero for `wait` s and then asks for a speed and a turn rate."""
    cmd = np.zeros((int(seconds * gaits.FPS), 3))
    cmd[int(wait * gaits.FPS):] = (speed, 0.0, turn)
    return cmd


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})
    return plt


# ------------------------------------------------------------------------------------------- E1


def e1_skeleton_and_data():
    rng = np.random.default_rng(0)
    out = {"robot": "Unitree Go1, MuJoCo Menagerie", "joints": 12}
    q = rng.uniform(robot.JOINT_MIN, robot.JOINT_MAX, size=(200, 12))
    again = robot.leg_ik(robot.leg_fk(q.reshape(-1, 4, 3)))
    out["ik_round_trip_m"] = float(np.abs(robot.leg_fk(again) - robot.leg_fk(q.reshape(-1, 4, 3))).max())
    if robot.available():
        import mujoco

        model = robot.load_model()
        d = mujoco.MjData(model)
        qadr = [model.joint(n).qposadr[0] for n in robot.JOINTS]
        sites = [model.site(leg).id for leg in robot.LEGS]
        worst = 0.0
        for row in q:
            d.qpos[:] = 0.0
            d.qpos[3] = 1.0
            d.qpos[qadr] = row
            mujoco.mj_kinematics(model, d)
            worst = max(worst, float(np.abs(d.site_xpos[sites] - robot.feet_in_trunk(row)).max()))
        out["fk_against_mujoco_m"] = worst
        out["robot_mass_kg"] = float(model.body_subtreemass[model.body("trunk").id])
    clips = gaits.dataset(seed=0)
    x, _, _ = generator.samples(clips)
    out.update({"clips": len(clips), "clips_from_stand": int(sum(c["amplitude"].min() < 1 for c in clips)),
                "frames": int(sum(len(c["q"]) for c in clips)), "seconds": float(sum(len(c["q"]) for c in clips) / gaits.FPS),
                "fps": gaits.FPS, "training_pairs": int(len(x)), "megabytes_as_float32": float(sum(c["q"].size for c in clips) * 4 / 1e6)})
    rows = []
    for speed in (0.2, 0.5, 0.8):
        c = gaits.clip("trot", (speed, 0.0, 0.0), 6.0)
        _, feet = track.playback(c["q"], c["root_velocity"], c["fps"])
        rows.append({"command_mps": speed, **describe(c["q"]), "stride_frequency_hz": float(c["freq"][0]),
                     "playback_foot_skate_mps": track.foot_skate(feet, c["contact"], c["fps"])})
    out["scripted_trot"] = rows

    plt = figure()
    c = gaits.clip("trot", (0.5, 0.0, 0.0), 1.5)
    feet = robot.feet_in_trunk(c["q"])
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.1))
    for i, leg in enumerate(robot.LEGS):
        ax[0].plot(feet[:, i, 0], feet[:, i, 2], lw=1.2, label=leg)
        ax[1].plot(c["t"], feet[:, i, 2], lw=1.2, label=leg)
    ax[0].set(xlabel="foot x in the trunk frame (m)", ylabel="foot z (m)", title="One foot path for each leg")
    ax[1].set(xlabel="time (s)", ylabel="foot z (m)", title="Trot: diagonal feet lift together")
    ax[1].legend(ncol=4, fontsize=7, loc="upper center")
    for j, part in enumerate(("abduction", "thigh", "calf")):
        ax[2].plot(c["t"], c["q"][:, j], lw=1.2, label=f"FR {part}")
    ax[2].set(xlabel="time (s)", ylabel="joint angle (rad)", title="The clip: joint angles for each frame")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_skeleton_and_data.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------- E2


def e2_phase(seeds=(0, 1)):
    import torch

    from . import models

    out = {}
    dt = 1.0 / gaits.FPS
    n = gaits.FPS + 1  # a window of 1 s
    half = n // 2
    times = phase.window_times(n, dt)

    # Part 1: equations 2, 3 and 5 on one raw curve of the gait, the thigh angle of the front right leg.
    rows, keep = [], None
    for speed in (0.2, 0.5, 0.8):
        c = gaits.clip("trot", (speed, 0.0, 0.0), 6.0)
        frames = np.arange(half, len(c["q"]) - half)
        w = np.stack([c["q"][i - half: i + half + 1, 1] for i in frames])
        a, f, b = phase.fft_parameters(w, dt)
        s = phase.peak_phase(w, dt)
        rebuilt = phase.sinusoid(times, a, f, b, s)
        gap = (s + c["psi"][frames]) % 1.0
        center = np.angle(np.mean(np.exp(2j * np.pi * gap))) / (2.0 * np.pi)
        rows.append({"command_mps": speed, "true_frequency_hz": float(c["freq"][0]),
                     "fft_frequency_hz": float(f.mean()), "fft_frequency_spread_hz": float(f.std()),
                     "phase_error_cycles": float(np.median(phase.circular_error(gap, center))),
                     "rebuild_error_over_variance": float(np.mean((rebuilt - w) ** 2) / w.var())})
        if speed == 0.5:
            keep = (w[0], rebuilt[0], a[0], f[0], float(c["freq"][0]))
    out["fft_on_one_joint"] = rows
    # The same equations on a pure sinusoid: exact for a whole number of cycles in the window, biased otherwise.
    out["pure_sinusoid"] = []
    for cycles in (2.0, 3.0, 2.6, 2.9, 3.2):
        span = n * dt  # s, the period of the discrete Fourier transform
        a, f, _ = phase.fft_parameters(np.sin(2.0 * np.pi * cycles / span * times), dt)
        out["pure_sinusoid"].append({"cycles_in_window": cycles, "true_frequency_hz": cycles / span,
                                     "fft_frequency_hz": float(f), "fft_amplitude": float(a)})

    # Part 2: a periodic autoencoder on windows of all 12 joint velocities.
    train, _ = gait_windows(gaits.dataset(seed=0), half)
    test, meta = gait_windows(gaits.dataset(seed=1, clips_per_gait=10, starts=0), half)
    xt, xv = torch.tensor(train), torch.tensor(test)
    out["windows"] = {"train": int(len(train)), "test": int(len(test)), "samples": n, "seconds": 1.0}
    ahead = 6  # frames: 0.1 s, the time between two predictions of the generator
    pairs = np.where(meta[:-ahead, 0] == meta[ahead:, 0])[0]
    configs = (("fft layer, 2 channels", True, 2), ("fft layer, 1 channel", True, 1), ("learned heads, 2 channels", False, 2))
    shown = {}
    for label, fft_layer, channels in configs:
        runs = []
        for seed in seeds:
            torch.manual_seed(seed)
            pae = models.PeriodicAutoencoder(12, channels, n, 1.0, fft_layer=fft_layer)
            start = time.perf_counter()
            loss = models.fit(pae, (xt,), steps(1500), seed=seed)
            with torch.no_grad():
                a, f, b, s = (v.numpy() for v in pae.parameters_of(xv))
                ratio = float(torch.mean((pae(xv)[0] - xv) ** 2) / xv.var())
            report = phase_report(a, f, s, meta)
            for ch, row in enumerate(report):
                # Equation 9, first half: turn the phase by F times 0.1 s and compare with the phase 0.1 s later.
                row["clock_error_cycles"] = float(np.median(phase.circular_error(
                    s[pairs + ahead, ch], s[pairs, ch] - f[pairs, ch] * ahead * dt)))
            best = int(np.argmin([r["frequency_error_hz"] + r["phase_error_cycles"] for r in report]))
            runs.append({"seed": seed, "error_over_variance": ratio, "loss": loss["mse"], "channels": report,
                         "best_channel": best, "train_seconds": time.perf_counter() - start})
            if seed == seeds[0]:
                shown[label] = (a[:, best], f[:, best], s[:, best], report[best]["harmonic"])
        out[label] = {"runs": runs,
                      "best_frequency_error_hz": float(np.mean([r["channels"][r["best_channel"]]["frequency_error_hz"] for r in runs])),
                      "best_phase_error_cycles": float(np.mean([r["channels"][r["best_channel"]]["phase_error_cycles"] for r in runs])),
                      "best_clock_error_cycles": float(np.mean([r["channels"][r["best_channel"]]["clock_error_cycles"] for r in runs])),
                      "best_harmonic": [r["channels"][r["best_channel"]]["harmonic"] for r in runs],
                      "error_over_variance": float(np.mean([r["error_over_variance"] for r in runs]))}

    plt = figure()
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.2))
    w, rebuilt, a0, f0, true = keep
    ax[0].plot(times, w, color=COLORS["data"], lw=1.5, label="thigh angle, 1 s window")
    ax[0].plot(times, rebuilt, color=COLORS["clock"], lw=1.2, ls="--", label=f"A sin(2 pi (F t - S)) + B, F = {f0:.2f} Hz")
    ax[0].set(xlabel="time in the window (s)", ylabel="angle (rad)", title=f"One joint, stride {true:.2f} Hz")
    ax[0].set_ylim(w.min() - 0.35 * (w.max() - w.min()), w.max() + 0.05 * (w.max() - w.min()))
    ax[0].legend(fontsize=7, loc="lower center")
    lim = (0.0, 7.0)
    ax[1].plot(lim, lim, color=COLORS["data"], lw=0.8)
    ax[1].plot(lim, (0.0, 14.0), color=COLORS["data"], lw=0.8, ls=":")
    for label, color in (("fft layer, 2 channels", COLORS["codebook"]), ("learned heads, 2 channels", COLORS["plain"])):
        ax[1].scatter(meta[::7, 3], shown[label][1][::7], s=4, color=color, alpha=0.5, label=label)
    ax[1].set(xlabel="stride frequency of the script (Hz)", ylabel="frequency of the channel (Hz)", xlim=(2.2, 3.6), ylim=lim,
              title="Learned frequency")
    ax[1].legend(fontsize=7)
    a, f, s, harmonic = shown["fft layer, 2 channels"]
    true_phase = (harmonic * meta[:, 2]) % 1.0  # the script counts whole cycles; the channel turns `harmonic` times in each
    ax[2].scatter(true_phase[::7], (-s[::7]) % 1.0, s=4, color=COLORS["codebook"], alpha=0.5)
    ax[2].set(xlabel=f"{harmonic} x gait phase of the script, modulo 1 (cycles)", ylabel="-S of the channel, modulo 1 (cycles)",
              title=f"Learned phase, harmonic {harmonic}")
    points = phase.manifold(a, s)
    sc = ax[3].scatter(points[::7, 0], points[::7, 1], c=true_phase[::7], cmap="twilight", s=5)
    ax[3].set(xlabel="A sin(2 pi S)", ylabel="A cos(2 pi S)", title="Phase manifold, color = true phase", aspect="equal")
    fig.colorbar(sc, ax=ax[3], fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_phase.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------- E3


def e3_two_futures():
    import torch

    from . import models

    out = {}
    # Part 1: a task that anyone can draw.
    x, y = two_branch_data(4096, seed=0)
    xv, _ = two_branch_data(512, seed=1)
    xt, yt, xvt = torch.tensor(x), torch.tensor(y), torch.tensor(xv)
    toy = {}
    nets = {}
    variants = (("plain", None), ("codebook 8 x 8", (8, 8, True)), ("codebook 8 x 8, soft codes in training", (8, 8, False)),
                ("codebook 1 x 64", (1, 64, True)), ("codebook 1 x 64, soft codes in training", (1, 64, False)),
                ("codebook 32 x 2", (32, 2, True)), ("codebook 32 x 2, soft codes in training", (32, 2, False)))
    for name, shape in variants:
        runs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            net = models.Regressor(1, 16, 128) if shape is None else models.CodebookMatching(1, 16, shape[0], shape[1], 128, hard=shape[2])
            net.fit_scalers(xt, yt)
            loss = models.fit(net, (xt, yt), steps(3000), seed=seed)
            pred = net.sample(xvt, 1, torch.Generator().manual_seed(1))[:, 0].numpy()
            runs.append({**branch_error(xv, pred), "loss": loss, "seed": seed})
            if seed == 0:
                nets[name] = net
        toy[name] = {"runs": runs, **{key: float(np.mean([r[key] for r in runs])) for key in ("error_to_nearest_answer", "size_ratio", "share_plus")},
                     "error_worst": float(max(r["error_to_nearest_answer"] for r in runs))}
    out["toy"] = toy

    # Part 2: the first step of a trot. The robot stands and the command says "go".
    stand = robot.leg_ik(gaits.rest_feet()).reshape(12)
    speeds = np.linspace(0.2, 0.8, 13)
    xs = torch.tensor(np.array([np.concatenate([stand, np.zeros(12), [v, 0.0, 0.0]]) for v in speeds], dtype=np.float32))
    clips, _, yall, info = data()
    start_rows = [k for k, (ci, fi) in enumerate(info)
                  if clips[ci]["amplitude"].min() < 1 and fi == int(np.argmax(clips[ci]["amplitude"] > 0)) - 1]
    la, lb = pair_lift(yall[start_rows].numpy().reshape(-1, 16, 12))
    asym_data = (la - lb) / (la + lb + 1e-9)
    gait = {"data": {"starts": len(start_rows), "share_pair_a_first": float(np.mean(asym_data > 0)),
                     "one_sidedness": float(np.mean(np.abs(asym_data))), "lift_first_pair_m": float(np.mean(np.maximum(la, lb)))}}
    plain, plain_loss, plain_time = trained("plain")
    book, book_loss, book_time = trained("codebook")
    pa, pb = pair_lift(plain.sample(xs)[:, 0].numpy().reshape(-1, 16, 12))
    gait["plain"] = {"one_sidedness": float(np.mean(np.abs(pa - pb) / (pa + pb + 1e-9))),
                     "lift_pair_a_m": float(pa.mean()), "lift_pair_b_m": float(pb.mean()),
                     "loss": plain_loss, "train_seconds": plain_time}
    cands = book.sample(xs, 64, torch.Generator().manual_seed(2)).numpy().reshape(len(speeds), 64, 16, 12)
    ca, cb = pair_lift(cands)
    asym = (ca - cb) / (ca + cb + 1e-9)
    gait["codebook"] = {"one_sidedness": float(np.mean(np.abs(asym))), "share_pair_a_first": float(np.mean(asym > 0)),
                        "lift_first_pair_m": float(np.mean(np.maximum(ca, cb))),
                        "lift_other_pair_m": float(np.mean(np.minimum(ca, cb))),
                        "loss": book_loss, "train_seconds": book_time}
    probs = book.probabilities(xs).numpy()
    gait["codebook"]["mean_largest_probability"] = float(probs.max(-1).mean())
    out["first_step"] = gait

    plt = figure()
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.2))
    grid = np.linspace(-1, 1, 16)
    ax[0].plot(grid, y[:60].T, color=COLORS["data"], lw=0.5, alpha=0.5)
    ax[0].set(title="Data: two valid answers for each x", xlabel="sample of the answer", ylabel="y")
    for a, name, label in ((ax[1], "plain", "Plain network: the mean of both"),
                           (ax[2], "codebook 32 x 2", "Codebook matching: one of both")):
        pred = nets[name].sample(xvt[:60], 1, torch.Generator().manual_seed(3))[:, 0].numpy()
        a.plot(grid, pred.T, color=COLORS[name.split()[0]], lw=0.6, alpha=0.7)
        a.set(title=label, xlabel="sample of the answer", ylim=ax[0].get_ylim())
    t = np.arange(16) * gaits.SEQUENCE_WINDOW / 15
    k = len(speeds) // 2
    zp = robot.feet_in_trunk(plain.sample(xs)[k, 0].numpy().reshape(16, 4, 3))[..., 2]
    ax[3].plot(t, zp[:, 0] - zp[0, 0], color=COLORS["plain"], lw=2, label="plain: FR")
    ax[3].plot(t, zp[:, 1] - zp[0, 1], color=COLORS["plain"], lw=2, ls="--", label="plain: FL")
    for j in range(6):
        zc = robot.feet_in_trunk(cands[k, j].reshape(16, 4, 3))[..., 2]
        ax[3].plot(t, zc[:, 0] - zc[0, 0], color=COLORS["codebook"], lw=0.9, label="codebook: FR" if j == 0 else None)
        ax[3].plot(t, zc[:, 1] - zc[0, 1], color=COLORS["codebook"], lw=0.9, ls="--", label="codebook: FL" if j == 0 else None)
    ax[3].set(title=f"First step, command {speeds[k]:.1f} m/s", xlabel="time after the command (s)",
              ylabel="foot lift (m)")
    ax[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_two_futures.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------- E4


def e4_own_output(seconds=30.0, seeds=(0, 1, 2)):
    clips, _, _, _ = data()
    pool = np.concatenate([c["q"] for c in clips])
    out = {"seconds": seconds, "seeds": list(seeds), "rows": []}
    keep = {}
    for speed in (0.3, 0.5, 0.7):
        cmd = command_track(seconds, speed)
        ref = gaits.clip("trot", (speed, 0.0, 0.0), 10.0)
        truth = describe(ref["q"])
        row = {"command_mps": speed, "data": truth}
        for kind, k in (("plain", 1), ("codebook", 8)):
            per_seed = []
            for seed in seeds:
                net, _, _ = trained(kind, seed)
                ro = generator.rollout(net, cmd, k=k, seed=seed)
                first, last = describe(ro.q[90: 90 + 300]), describe(ro.q[-300:])
                tail = ro.q[-300::5]
                gap = np.sqrt(((tail[:, None, :] - pool[None, ::7, :]) ** 2).sum(-1)).min(1)
                per_seed.append({"first_5s": first, "last_5s": last, "pose_gap_to_data_rad": float(gap.mean())})
                if seed == seeds[0]:
                    keep[(kind, speed)] = ro.q
            row[kind] = {
                "lift_ratio_last_5s": float(np.mean([s["last_5s"]["lift_m"] for s in per_seed]) / truth["lift_m"]),
                "lift_ratio_worst": float(max((s["last_5s"]["lift_m"] / truth["lift_m"] for s in per_seed),
                                              key=lambda r: abs(r - 1.0))),
                "step_frequency_last_5s_hz": float(np.mean([s["last_5s"]["step_frequency_hz"] for s in per_seed])),
                "implied_speed_last_5s_mps": float(np.mean([s["last_5s"]["implied_speed_mps"] for s in per_seed])),
                "pose_gap_to_data_rad": float(np.mean([s["pose_gap_to_data_rad"] for s in per_seed])),
                "per_seed": per_seed}
        out["rows"].append(row)

    plt = figure()
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.2), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    speed = 0.5
    ref = gaits.clip("trot", (speed, 0.0, 0.0), 3.0)
    t = np.arange(180) / gaits.FPS
    ax[0].plot(t, robot.feet_in_trunk(ref["q"][:180])[:, 0, 2], color=COLORS["data"], lw=1.0, label="data")
    for kind in ("plain", "codebook"):
        z = robot.feet_in_trunk(keep[(kind, speed)][-180:])[:, 0, 2]
        ax[0].plot(t, z, color=COLORS[kind], lw=1.3, label=f"{kind}, seconds {seconds - 3:.0f} to {seconds:.0f}")
    ax[0].set(xlabel="time (s)", ylabel="height of the FR foot (m)", title="After 27 s on its own output, 0.5 m/s")
    ax[0].legend(fontsize=7)
    xs = [r["command_mps"] for r in out["rows"]]
    for kind in ("plain", "codebook"):
        ax[1].plot(xs, [r[kind]["lift_ratio_last_5s"] for r in out["rows"]], "o-", color=COLORS[kind], label=kind)
        ax[2].plot(xs, [r[kind]["implied_speed_last_5s_mps"] for r in out["rows"]], "o-", color=COLORS[kind], label=kind)
    ax[1].axhline(1.0, color=COLORS["data"], lw=1, ls="--")
    ax[2].plot(xs, [r["data"]["implied_speed_mps"] for r in out["rows"]], "s--", color=COLORS["data"], label="data")
    ax[1].set(xlabel="command (m/s)", ylabel="foot lift / foot lift of the data", title="Foot lift, last 5 s")
    ax[2].set(xlabel="command (m/s)", ylabel="speed that the stance feet imply (m/s)", title="Speed, last 5 s")
    ax[1].legend(fontsize=7)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_own_output.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------------- E5


def e5_robot(seconds=10.0):
    if not robot.available():
        return {"skipped": "the robot model is missing (submodule third_party/mujoco_menagerie)"}
    model = robot.load_model()
    book, _, _ = trained("codebook")
    plain, _, _ = trained("plain")
    out = {"seconds": seconds, "references": [], "worlds": []}
    logs = {}
    for speed, turn in ((0.3, 0.0), (0.5, 0.0), (0.7, 0.0), (0.4, 0.5)):
        command = (speed, 0.0, turn)
        cmd = command_track(seconds, speed, turn, wait=0.0)
        sources = {"scripted": gaits.clip("trot", command, seconds)["q"],
                   "codebook": generator.rollout(book, cmd, k=8, seed=0).q,
                   "plain": generator.rollout(plain, cmd, k=1, seed=0).q}
        row = {"command": list(command)}
        for name, q in sources.items():
            _, feet = track.playback(q, cmd, gaits.FPS)
            animation = {"speed_ratio": 1.0, "foot_skate_mps": track.foot_skate(feet, generator.stance_mask(q), gaits.FPS)}
            log = track.track(q, gaits.FPS, model=model)
            row[name] = {"animation": animation, "robot": track.metrics(log, command)}
            logs[(name, speed, turn)] = log
        out["references"].append(row)
    cmd = command_track(seconds, 0.5, wait=0.0)
    q = generator.rollout(book, cmd, k=8, seed=0).q
    worlds = (("as the model file", {}), ("payload +3 kg", {"payload": 3.0}), ("payload +6 kg", {"payload": 6.0}),
              ("friction 0.3", {"friction": 0.3}), ("friction 0.1", {"friction": 0.1}),
              ("torque limit 40 %", {"torque_scale": 0.4}), ("torque limit 25 %", {"torque_scale": 0.25}))
    for name, change in worlds:
        log = track.track(q, gaits.FPS, model=model, **change)
        out["worlds"].append({"world": name, **change, **track.metrics(log, (0.5, 0.0, 0.0))})
        logs[("world", name)] = log
    # The first step after the command "go": does one diagonal pair lift, or do both pairs lift at once?
    cmd = command_track(3.0, 0.5, wait=1.0)
    go = gaits.FPS  # frame of the command
    first = {}
    for name, net, k, seeds in (("plain", plain, 1, (0,)), ("codebook, 8 candidates", book, 8, tuple(range(8))),
                                ("codebook, 1 candidate", book, 1, tuple(range(8)))):
        both, lowest, drop, pair_a = [], [], [], []
        for seed in seeds:
            ro = generator.rollout(net, cmd, k=k, seed=seed)
            z = robot.feet_in_trunk(ro.q[go: go + gaits.FPS // 2])[..., 2]
            lift = z - z[0]
            a, b = lift[:, list(PAIR_A)].mean(-1), lift[:, list(PAIR_B)].mean(-1)
            both.append(float(np.minimum(a, b).max()))
            lowest.append(float(lift.min()))
            up_a, up_b = np.argmax(a > 0.02) if (a > 0.02).any() else 10 ** 6, np.argmax(b > 0.02) if (b > 0.02).any() else 10 ** 6
            pair_a.append(float(up_a < up_b))
            log = track.track(ro.q, gaits.FPS, model=model)
            drop.append(float(log.trunk[go, 2] - log.trunk[go: go + gaits.FPS // 2, 2].min()))
        first[name] = {"runs": len(seeds), "both_pairs_up_m": float(np.mean(both)), "both_pairs_up_worst_m": float(np.max(both)),
                       "deepest_push_m": float(np.min(lowest)), "share_pair_a_first": float(np.mean(pair_a)),
                       "trunk_drop_m": float(np.mean(drop))}
    out["first_step_on_robot"] = first

    plt = figure()
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.3))
    straight = [r for r in out["references"] if r["command"][2] == 0.0]
    xs = [r["command"][0] for r in straight]
    ax[0].plot(xs, [1.0] * len(xs), "s--", color=COLORS["data"], label="animation playback (by definition)")
    for name, color in (("scripted", COLORS["data"]), ("codebook", COLORS["codebook"]), ("plain", COLORS["plain"])):
        ax[0].plot(xs, [r[name]["robot"]["speed_ratio"] for r in straight], "o-", color=color, label=f"robot, {name} reference")
        ax[1].plot(xs, [r[name]["robot"]["foot_skate_mps"] for r in straight], "o-", color=color, label=f"robot, {name}")
        ax[1].plot(xs, [r[name]["animation"]["foot_skate_mps"] for r in straight], "s--", color=color, alpha=0.5,
                   label=f"animation, {name}")
    ax[0].set(xlabel="command (m/s)", ylabel="speed / commanded speed", title="How much of the planned speed arrives", ylim=(0, 1.1))
    ax[1].set(xlabel="command (m/s)", ylabel="speed of feet on the ground (m/s)", title="Foot sliding")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=6, ncol=2)
    names = [w["world"] for w in out["worlds"]]
    ratio = [w["speed_ratio"] for w in out["worlds"]]
    bars = ax[2].barh(names[::-1], ratio[::-1], color=COLORS["robot"])
    for bar, w in zip(bars, out["worlds"][::-1]):
        note = f"fell at {w['fell_at_s']:.1f} s" if w["fell"] else f"limit {100 * w['torque_at_limit_share']:.0f} %"
        ax[2].text(max(bar.get_width(), 0) + 0.02, bar.get_y() + bar.get_height() / 2, note, va="center", fontsize=7)
    ax[2].set(xlabel="speed / commanded speed", title="One reference, seven worlds", xlim=(min(0, min(ratio)) - 0.05, 1.25))
    fig.tight_layout()
    fig.savefig(FIGURES / "05_robot.png")
    plt.close(fig)
    return out


EXPERIMENTS = {"e1": e1_skeleton_and_data, "e2": e2_phase, "e3": e3_two_futures, "e4": e4_own_output, "e5": e5_robot}


def main(argv=None):
    global QUICK
    args = list(sys.argv[1:] if argv is None else argv)
    QUICK = "--quick" in args
    names = [a for a in args if not a.startswith("--")] or list(EXPERIMENTS)
    FIGURES.mkdir(exist_ok=True)
    RESULTS.parent.mkdir(exist_ok=True)
    results = json.loads(RESULTS.read_text()) if RESULTS.is_file() else {}
    for name in names:
        start = time.perf_counter()
        results[name] = EXPERIMENTS[name]()
        results[name]["wall_seconds"] = time.perf_counter() - start
        print(f"[ai4animation] {name}: {results[name]['wall_seconds']:.0f} s", flush=True)
    if QUICK:
        print("[ai4animation] quick mode: results not written")
        return results
    import mujoco
    import torch

    results["versions"] = {"numpy": np.__version__, "torch": torch.__version__, "mujoco": mujoco.__version__,
                           "python": sys.version.split()[0]}
    RESULTS.write_text(json.dumps(results, indent=1, default=float) + "\n")
    print(f"[ai4animation] wrote {RESULTS}")
    return results


if __name__ == "__main__":
    main()
