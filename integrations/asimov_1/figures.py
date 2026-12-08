"""Figures of the Asimov 1 lesson, drawn from the files in results/ only.

Run from the repository root after the experiments (pixi environment pora):

    python -m integrations.asimov_1.figures

Writes figures/02_inertia_damping.png to figures/09_training.png. figures/09_training.png needs
results/train.json of the Slurm training job. The images 01_*.png come from demo.py.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
C = dict(state="#3078db", uncertainty="#bd601c", data="#168874", weight="#c05192", model="#7d6cc4", grey="#777777")
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=110)
    plt.close(fig)
    print(f"wrote figures/{name}")


def fig_inertia_damping(r):
    rows = [j for j in r["joints"] if "stance" in j]
    x = np.arange(len(rows))
    names = [j["joint"].removeprefix("left_").removesuffix("_joint") for j in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].bar(x - 0.2, [j["swing"]["inertia"] for j in rows], 0.4, color=C["state"], label="foot in the air")
    ax[0].bar(x + 0.2, [j["stance"]["inertia"] for j in rows], 0.4, color=C["uncertainty"], label="foot on the ground")
    ax[0].set(yscale="log", ylabel="effective inertia (kg m^2)", title="What one leg motor must turn")
    ax[1].bar(x - 0.2, [j["swing"]["zeta"] for j in rows], 0.4, color=C["state"], label="in the air, kp 65, kd 5")
    ax[1].bar(x + 0.2, [j["stance"]["zeta"] for j in rows], 0.4, color=C["uncertainty"], label="on the ground, kp 65, kd 5")
    ax[1].plot(x + 0.2, [j["stance"]["zeta_template"] for j in rows], "o", color=C["weight"],
               label="on the ground, template gains")
    ax[1].axhline(1.0, color=C["grey"], lw=0.8, ls="--")
    ax[1].set(ylabel="damping ratio", title="Below 1 the joint overshoots")
    for a in ax:
        a.set_xticks(x, names, rotation=30)
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
    save(fig, "02_inertia_damping.png")


def fig_steps(r):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for key, color in (("left_hip_pitch_joint_swing", C["state"]), ("left_hip_pitch_joint_stance", C["uncertainty"]),
                       ("left_ankle_pitch_joint_stance", C["weight"])):
        tr = r["traces"][key]
        ax[0].plot(tr["t"], tr["q"], color=color, lw=1.2, label=key.removeprefix("left_").replace("_joint_", ", "))
    ax[0].axhline(1.0, color=C["grey"], lw=0.8, ls="--")
    ax[0].set(xlabel="time (s)", ylabel="angle / step", title="Step of 0.02 rad, kp 65, kd 5 (MuJoCo)")
    pred, meas = [], []
    for j in r["joints"]:
        for w in ("swing", "stance"):
            if w in j:
                pred.append(j[w]["overshoot"])
                meas.append(j[w]["measured"]["overshoot"])
    ax[1].plot([0, 0.85], [0, 0.85], color=C["grey"], lw=0.8)
    ax[1].scatter(pred, meas, color=C["data"], s=18)
    ax[1].set(xlabel="overshoot from the formula", ylabel="overshoot in MuJoCo", title="Formula against simulation")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    save(fig, "03_step_response.png")


def fig_delay(r):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for (label, case), color in zip(r["cases"].items(), (C["weight"], C["state"], C["data"])):
        d = [row["delay"] for row in case["rows"]]
        ax.plot(d, [row["rho"] for row in case["rows"]], "o-", color=color,
                label=f"{label.replace('_', ' ')} (kp {case['kp']:.0f})")
    ax.axhline(1.0, color=C["grey"], lw=0.8, ls="--")
    ax.set(xlabel=f"delay (steps of {r['dt'] * 1000:.0f} ms)", ylabel="spectral radius",
           title="Above 1 the delayed PD loop grows")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, "04_pd_delay.png")


def fig_standing(r):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels = list(r["cases"])
    vals = [r["cases"][k]["stands_at"] for k in labels]
    ax.barh(range(len(labels)), vals, color=C["model"])
    ax.axvline(r["formula"]["kp_critical"], color=C["weight"], lw=1.5, label=f"formula m g h / 2 = {r['formula']['kp_critical']:.0f}")
    ax.axvline(r["upstream_gains"]["kp"], color=C["uncertainty"], lw=1.2, ls="--", label="upstream kp 65 (falls)")
    ax.set_yticks(range(len(labels)), [k.replace("_", " ") for k in labels], fontsize=7)
    ax.set(xlabel="smallest ankle kp that stands (N m/rad)", title="PD ankles: how stiff to stand still")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, "05_standing.png")


def fig_balance(r):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    dirs = ("forward", "backward", "left")
    x = np.arange(3)
    ax[0].bar(x - 0.27, [r["capture_bound"][d] for d in dirs], 0.27, color=C["model"], label="capture-point bound")
    ax[0].bar(x, [r["lqr_clipped"].get(d, np.nan) for d in dirs], 0.27, color=C["weight"], label="pendulum + LQR")
    ax[0].bar(x + 0.27, [r["full_model_template_pd"][d] for d in dirs], 0.27, color=C["state"],
              label="full robot, PD only")
    ax[0].axhline(r["upstream_push"], color=C["uncertainty"], ls="--", lw=1, label="training pushes")
    ax[0].set_xticks(x, dirs)
    ax[0].set(ylabel="largest push without a step (m/s)", title="Push recovery on fixed feet")
    ax[0].legend(fontsize=7)
    for key, color in (("below", C["data"]), ("above", C["uncertainty"])):
        tr = r["traces"][key]
        ax[1].plot(tr["t"], tr["com_x"], color=color, label=f"push {tr['push']:.3f} m/s: {'stands' if tr['stood'] else 'falls'}")
    ax[1].axhline(r["margins"]["forward"], color=C["grey"], ls="--", lw=0.8, label="toe edge")
    ax[1].axhline(-r["margins"]["backward"], color=C["grey"], ls=":", lw=0.8, label="heel edge")
    ax[1].set(xlabel="time (s)", ylabel="CoM x from start (m)", title="Forward push: the PD throws the body back")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    save(fig, "06_balance.png")


def fig_gait(r):
    runs = [x for x in r["runs"] if x["reachable"] and abs(x["period"] - 0.5) < 1e-9 or
            (x["reachable"] and x["speed"] >= 0.5 - 1e-9)]
    runs = sorted(runs, key=lambda x: x["speed"])
    v = [x["speed"] for x in runs]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    colors = (C["state"], C["uncertainty"], C["data"], C["weight"], C["model"], C["grey"])
    for j, color in zip(LEGS, colors):
        ax[0].plot(v, [x["joints"][f"left_{j}_joint"]["torque_over_limit"] for x in runs], "o-", color=color, label=j)
    ax[0].axhline(1.0, color="k", lw=0.8, ls="--")
    ax[0].set(xlabel="walking speed (m/s)", ylabel="peak torque / MJCF limit", title="Planned walk: torque demand")
    ax[0].legend(fontsize=7, ncol=2)
    s = r["series_0p4"]
    for j, color in zip(LEGS, colors):
        ax[1].plot(s["t"], s["tau"][f"left_{j}_joint"], ".", ms=2, color=color, label=j)
    ax[1].set(xlabel="time in the middle steps (s)", ylabel="torque (N m)", title="Left leg at 0.4 m/s (gaps: foot switch)")
    for a in ax:
        a.grid(alpha=0.3)
    save(fig, "07_gait.png")


def fig_torque_speed(act, gait):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    fam = act["families"]
    jf = {"hip_pitch": "EC-A6416-P2-25", "hip_roll": "EC-A5013-H17-100", "knee": "EC-A4315-P2-36"}
    s = gait["series_0p4"]
    for (j, f), color in zip(jf.items(), (C["state"], C["data"], C["weight"])):
        c = fam[f]["curve"]
        ax.plot(c["omega"], c["top"], color=color, lw=1.5, label=f"{f}: rated {fam[f]['rated']:.0f}, peak {fam[f]['peak']:.0f}")
        ax.plot(np.abs(s["speed"][f"left_{j}_joint"]), np.abs(s["tau"][f"left_{j}_joint"]), ".", ms=2, color=color,
                alpha=0.6, label=f"{j} at 0.4 m/s")
    ax.set(xlabel="joint speed (rad/s)", ylabel="torque (N m)", title="Torque-speed limit (rated cap) and walk demand")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, "08_torque_speed.png")


def fig_training(t):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    log = t["log"]
    for key, a, color in (("Train/mean_reward", ax[0], C["data"]), ("Train/mean_episode_length", ax[0].twinx(), C["state"])):
        if key in log:
            a.plot(log[key]["steps"], log[key]["values"], color=color, lw=1, label=key.split("/")[1])
            a.set_ylabel(key.split("/")[1].replace("_", " "), color=color)
    job = t.get("train_job") or t["run_dir"].split("/runs/")[1].split("/")[0]
    ax[0].set(xlabel="PPO iteration", title=f"Training, {t.get('num_envs', '?')} robots, job {job}")
    names = list(t["trained"])
    x = np.arange(len(names))

    def axis(n):  # the commanded component: vx, vy or yaw rate
        c = t["trained"][n]["command"]
        return int(np.argmax(np.abs(c))) if any(c) else 0

    ax[1].bar(x - 0.2, [t["trained"][n]["command"][axis(n)] for n in names], 0.4, color=C["grey"], label="command")
    ax[1].bar(x + 0.2, [t["trained"][n]["mean_velocity"][axis(n)] for n in names], 0.4, color=C["state"],
              label="measured, same axis")
    ax[1].set_xticks(x, names, rotation=30, fontsize=7)
    ax[1].set(ylabel="m/s or rad/s", title=f"Trained policy, play mode, job {t.get('slurm_job', '?')}")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    save(fig, "09_training.png")


def main():
    plt.rcParams.update({"font.size": 9})
    fig_inertia_damping(load("damping"))
    fig_steps(load("damping"))
    fig_delay(load("pd_delay"))
    fig_standing(load("standing"))
    fig_balance(load("balance"))
    fig_gait(load("gait"))
    fig_torque_speed(load("actuators"), load("gait"))
    train = load("train")
    if train:
        fig_training(train)
    else:
        print("no results/train.json: figures/09_training.png not drawn")


if __name__ == "__main__":
    main()
