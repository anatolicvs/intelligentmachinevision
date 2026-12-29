"""Story of the Kaggle notebook p5_so101_data: lessons 13 and 14 (ours, Apache-2.0)."""

from physical_ai.kaggle.stories import helper, md, sim

TITLE = "SO-101 data you can trust: a dataset contract, and the gap between a simulated and a real servo"

INTRO = """
Teaching a small arm like the SO-101 by demonstration rests on two quiet assumptions. The first is that the recorded
demonstrations mean what the training code thinks they mean: the same camera names, the same robot, the same frame
rate, an index that points at the right rows. The second is that the simulator moves the arm the way the motors do.
Both assumptions fail without an error message. Two datasets that disagree on a camera name still load and still train;
the policy just learns from the wrong picture. A simulated servo that answers faster and stiffer than the real one
still runs; the policy just gets tuned for a motor that does not exist.

This notebook checks both assumptions with open data. In the first part we read five open LeRobot datasets, four of
them SO-101 pick-and-place demonstrations, write down the contract that the simulated task expects, and let a checker
find where each dataset breaks it, including an index bug that you can see in a plot. In the second part we take 50
motions that the authors of SAGE logged on a real SO-101, send the very same commands to the MuJoCo Menagerie model of
the arm, watch the simulated arm move, and measure how far the real joints trail behind. Then we fit a small actuator
model on four of those motions and check on the other 46 how much of the gap it closes.

Everything runs on a 4-core CPU. No robot moves in this notebook: the real motions are logs that others recorded,
and every motion you see here happens in simulation.
"""

PART1 = """
## Part 1: five datasets and one contract

LeRobot v3.0 keeps a dataset in a handful of files. `meta/info.json` holds the frame rate, the robot type and every
feature with its names and shape; `meta/tasks.parquet` holds the instruction strings; an episode index below
`meta/episodes/` says where each episode starts and ends in the global row numbering; and the data tables pack many
episodes into each Parquet file. The hidden setup downloaded the metadata and the tables (no videos) of five open
datasets, each pinned to one commit and checked against a hash.

The next cell reads them with the lesson's reader `read_v3` and prints the facts that two datasets must share before
they can train one policy.
"""

READ13 = '''
from physical_ai import course

lesson13 = course.load("13")                 # the lesson's solution: the reader and the checks
data13 = course.sibling("13", "helpers")     # where the downloads live, the contract, a synthetic dataset

names = ["real_50", "real_2", "augment_02", "cosmos_70", "pusht"]
sets = {name: lesson13.read_v3(data13.dataset_dir(name)) for name in names}

print(f"{'dataset':11s} {'robot_type':15s} {'fps':>4s} {'episodes':>9s} {'frames':>7s}  cameras")
for name, ds in sets.items():
    s = lesson13.summary(ds)
    cameras = ", ".join(c.split(".")[-1] for c in s["cameras"])
    print(f"{name:11s} {s['robot_type']:15s} {s['fps']:4d} {s['episodes']:9d} {s['frames']:7d}  {cameras}")
'''

AFTER_READ13 = """
Four of the five are the SO-101 vial task of the course datasets `sreetz-nv/so101_teleop_vials_rack_left_*` on
Hugging Face: `real_50` and `real_2` were recorded on a real arm, while `augment_02` and `cosmos_70` hold the
simulated demonstrations plus augmented copies. `lerobot/pusht` is a different robot altogether and is here to keep
the reader honest. Two differences already show in this short table: `real_2` calls its robot `so_follower`, and
`real_50` names its cameras `front` and `wrist` instead of `ego` and `external_D455`.

### One demonstration, up close

Before checking anything, look at what a demonstration is. The next cell plots episode 0 of `real_50`: the joint
targets that the leader arm sent (`action`, dashed) and the joint positions that the follower arm measured
(`observation.state`, solid). The five arm joints are in degrees; the gripper runs on a 0 to 100 scale.
"""

EPISODE13 = '''
import numpy as np
from physical_ai.common import plots

def column(table, key):
    return np.stack(table.column(key).to_numpy(zero_copy_only=False)).astype(float)

episode = lesson13.episode_table(sets["real_50"], 0)
action, state = column(episode, "action"), column(episode, "observation.state")
t = episode.column("timestamp").to_numpy()
fig, axes = plots.figure(9.6, 4.4, nrows=2, ncols=3, sharex=True)
for j, ax in enumerate(axes.flat):
    ax.plot(t, state[:, j], color=plots.COLORS["data"], lw=2.0, label="observation.state (measured)")
    ax.plot(t, action[:, j], "--", color=plots.COLORS["state"], lw=1.2, label="action (commanded)")
    ax.set_title(data13.JOINTS[j], fontsize=9)
    ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("time (s)")
axes[0, 0].legend(fontsize=7)
fig.suptitle("real_50, episode 0: one pick-and-place on a real SO-101", fontsize=10)
show(fig)
lag = [int(np.argmin([np.mean((state[k:, j] - action[:len(t) - k, j]) ** 2) for k in range(10)])) for j in range(5)]
print(f"{len(t)} frames, {t[-1]:.1f} s; the measured arm joints trail the commands by {min(lag)} to {max(lag)} frames")
'''

AFTER_EPISODE13 = """
The measured joints follow the commands closely, but not exactly. They come a few frames late on every fast move
(the cell prints the shift that matches them best; at 30 frames per second that is about a tenth of a second), the
elbow settles a little off its target on the way down, and while the gripper holds the vial it stays above its
commanded value, because a jaw cannot close further than the object between its fingers. Keep the trailing and the
offset in mind: part 2 measures both properly, joint by joint, on the same kind of arm.

### The contract, and where each dataset breaks it

A contract is the list of facts that a training pipeline silently assumes. The lesson writes down the contract of
the simulated vial task as a small dictionary: 30 frames per second, robot type `so101_follower`, the cameras `ego` and
`external_D455`, six named joints stored as float32, the one instruction of the simulated demonstrations, and
timestamps that match the frame numbers. `validate` checks a dataset rule by rule, and it also checks that the episode
index agrees with the rows it points to.
"""

CONTRACT13 = '''
import pathlib
import tempfile

contract = data13.SO101_CONTRACT
for key in ("fps", "robot_type", "cameras", "joints", "dtype", "tasks"):
    print(f"{key:11s} {contract[key]}")
problems = {name: lesson13.validate(data13.dataset_dir(name), contract) for name in names if name != "pusht"}

rules = ["fps", "robot_type", "camera", "joint", "dtype", "timestamp", "episodes", "task"]
broken = [[any(p.startswith(rule + ":") for p in found) for rule in rules] for found in problems.values()]
picture = pathlib.Path(tempfile.gettempdir()) / "lesson13_contract.png"
data13.plot_diff_table([[name] + ["breaks" if b else "keeps" for b in row] for name, row in zip(problems, broken)],
                       ["dataset"] + rules, picture, "Each dataset against the contract of the simulated task",
                       [[False] + row for row in broken])
show(picture, width=760)
for name, found in problems.items():
    print(f"\\n{name}: {len(found)} broken rule(s)")
    for text in found:
        print("    " + text)
'''

AFTER_CONTRACT13 = """
Not one of the four keeps the contract, and not one of these problems raises an error when you load the data.

- `real_50` names its cameras `front` and `wrist`. A policy trained on `ego` and `external_D455` either finds no
  image under the expected key or, after a careless rename, gets the wrist view where it learned the scene view.
- `real_2` and `real_50` use the instruction of the real runs, which adds the word "yellow". For a language
  conditioned policy that is a different prompt, and `real_2` also calls its robot `so_follower`.
- `augment_02` keeps all of its rows in one data file, but its episode index still names 74 files that do not exist.
- `cosmos_70` has episodes whose index range does not hold their rows. That one deserves a picture.

### What a broken index does to an episode

A loader that trusts the episode index returns a perfectly plausible array, so this bug hides well. The next cell reads
two episodes of `cosmos_70` both ways: by the index range (`dataset_from_index` to `dataset_to_index`) and by the
`episode_index` column of the rows themselves, and plots the frame number of each row it got.
"""

INDEX13 = '''
table = sets["cosmos_70"]["data"]
labels = table.column("episode_index").to_numpy()
frames = table.column("frame_index").to_numpy()
first = table.column("index")[0].as_py()
episodes = sets["cosmos_70"]["episodes"]
excess = {e["episode_index"]: (e["to"] - e["from"]) - int((labels == e["episode_index"]).sum()) for e in episodes}
wrong = [i for i, x in excess.items() if x]
short = wrong[0]                                                      # the range ends too early
long = next(i for i in wrong if excess[i] == max(excess.values()))    # the range runs into the next episode
fig, axes = plots.figure(9.6, 3.2, ncols=2)
for ax, i in zip(axes, (short, long)):
    e = next(e for e in episodes if e["episode_index"] == i)
    by_range = slice(e["from"] - first, e["to"] - first)
    ax.plot(frames[labels == i], lw=4, color=plots.COLORS["data"], alpha=0.5, label="rows labelled with the episode")
    ax.plot(frames[by_range], lw=1.4, color=plots.COLORS["uncertainty"], label="rows of the index range")
    other = sorted(set(labels[by_range]) - {i})
    note = f"{-excess[i]} frames lost" if excess[i] < 0 else f"{excess[i]} rows of episode {other[0]} added"
    ax.set_title(f"cosmos_70, episode {i}: {note}", fontsize=9)
    ax.set_xlabel("row read by the loader")
    ax.set_ylabel("frame_index of that row")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=7)
show(fig)
print(f"{len(wrong)} of {len(episodes)} episodes of cosmos_70 have an index range that does not hold their rows")
'''

AFTER_INDEX13 = """
On the left the index range stops before the episode does, so the loader silently drops the last frames of the
demonstration (the title says how many). On the right the range runs on into the next episode: the frame number
jumps back to zero and the loader hands the policy the start of a different demonstration as if it were the end of this one. The
fix is simple once you know: select rows by their `episode_index` column, which is what the lesson's own trajectory
code does.

### Real demonstrations take longer, and Cosmos copies motions

A contract checks the format; the content can differ too, and that matters the moment you mix datasets. Compare how
long one demonstration takes on the real arm (`real_50`) with the simulated demonstrations (`augment_02`). The cell
computes each mean episode length with a 95% bootstrap interval: it resamples the episodes with replacement 2,000 times
and keeps the middle 95% of the resampled means.
"""

LENGTHS13 = '''
import json

rng = np.random.default_rng(13)
committed = json.loads(pathlib.Path("../reference/lesson13_lerobot_data/results.json").read_text())
fig, ax = plots.figure(7.0, 3.2)
for k, (name, color) in enumerate((("real_50", plots.COLORS["data"]), ("augment_02", plots.COLORS["state"]))):
    ds = sets[name]
    seconds = np.array([e["length"] for e in ds["episodes"]]) / ds["info"]["fps"]
    means = rng.choice(seconds, size=(2000, len(seconds))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    ax.scatter(seconds, np.full(len(seconds), k) + rng.uniform(-0.15, 0.15, len(seconds)), s=10, alpha=0.6,
               color=color)
    ax.errorbar(seconds.mean(), k, xerr=[[seconds.mean() - low], [high - seconds.mean()]], fmt="o", color="black",
                capsize=4)
    print(f"{name:11s} {len(seconds):3d} episodes, mean {seconds.mean():5.2f} s, 95% interval {low:5.2f} to "
          f"{high:5.2f} s (committed mean: {committed['datasets'][name]['length_mean_s']} s)")
ax.set_yticks([0, 1], ["real_50\\n(real arm)", "augment_02\\n(simulation)"])
ax.set_xlabel("episode length (s); black: mean and 95% bootstrap interval")
ax.grid(alpha=0.3, axis="x")
show(fig)

groups = lesson13.distinct_trajectories(sets["cosmos_70"])
repeated = sorted(len(members) for members in groups.values() if len(members) > 1)
times = " or ".join(str(n) for n in sorted(set(repeated)))
print(f"\\ncosmos_70: {len(episodes)} episodes, {len(groups)} distinct action trajectories; "
      f"{len(repeated)} trajectories appear {times} times each")
'''

AFTER_LENGTHS13 = """
The two intervals are far apart: a demonstration on the real arm takes clearly longer than one in simulation, and the
means match the committed results of the repository to the printed digit. A policy trained on a mix sees two tempos of
the same task, which is worth knowing before you blame it for hesitating.

The last line holds a second surprise. `cosmos_70` has 145 episodes, but hashing the action arrays finds far fewer
distinct trajectories: its 70 Cosmos episodes replay a handful of motions ten times each, because Cosmos augmentation
changes how the camera images look and keeps the motion. Counting episodes therefore overstates how many motions a
policy has seen; count trajectories instead.
"""

PART2 = """
## Part 2: the actuation gap of a real SO-101

Now the motor side. The open SAGE repository (`isaac-sim2real/sage` on GitHub, commit 5b31cfa, Apache-2.0) includes
logs of 50 scripted motions that its authors ran on a real SO-101: steps, sweeps, chirps, circles, a pick-and-place
pattern and more. For every control period the logs hold the commanded joint angles and the measured ones. Because we
have the exact commands, we can send the very same commands to a simulated arm and compare joint by joint. Whatever
differs is the actuation gap.

The next cell loads all 50 motions.
"""

LOAD14 = '''
import json
import pathlib
import numpy as np
from physical_ai import course
from physical_ai.common import plots

lesson14 = course.load("14")                 # the lesson's solution: replay, gap metrics, the actuator model
data14 = course.sibling("14", "helpers")     # the log reader, the Menagerie model, the motion sets

motions = data14.motions()
assert motions, "the SAGE logs are missing: the download of the setup cell failed (see its output); run it again later"
logs = {name: data14.load_sage(name) for name in motions}
minutes = sum(log["t"][-1] for log in logs.values()) / 60
period = np.median(np.concatenate([np.diff(log["t"]) for log in logs.values()]))

step = logs["step_response"]
elbow = data14.ARM.index("elbow_flex")
window = (step["t"] >= 10) & (step["t"] <= 30)
fig, ax = plots.figure(8.0, 3.0)
ax.plot(step["t"][window], np.degrees(step["q_cmd"][window, elbow]), "--", color=plots.COLORS["state"], lw=1.2,
        label="command")
ax.plot(step["t"][window], np.degrees(step["q"][window, elbow]), color=plots.COLORS["data"], lw=2.2,
        label="real arm (logged)")
ax.set_xlabel("time (s)")
ax.set_ylabel("elbow_flex (deg)")
ax.set_title("Motion step_response: the logged elbow against its command", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
show(fig)
print(f"{len(motions)} motions, {minutes:.1f} minutes in total, one command every {period * 1000:.1f} ms")
print("joints:", ", ".join(logs["step_response"]["names"]))
print("a few motions:", ", ".join(motions[::5]))
'''

AFTER_LOAD14 = """
That is one command every 20 ms, 50 per second. The plot already shows the gap in miniature. On each step the real
elbow moves a moment after its command, and whenever the command drops to the lower angle the joint stops about four
degrees short of it and stays there. A lasting offset like this is called sag; on the elbow it is mostly gravity
pulling on the forearm.

### The same commands on the simulated arm

The MuJoCo Menagerie model of the SO-101 drives each joint with a position servo (`kp` 998.22, `kv` 2.731, a 5 ms
physics step). The lesson's `replay` feeds it the logged commands, one per 20 ms, starting from the measured pose of
the real arm, and records the simulated joint angles. `gap_metrics` then compares real and simulated angles per joint:
the RMSE, the lag (the shift that makes the difference most constant) and the sag (the mean difference after that
shift).
"""

REPLAY14 = '''
model = data14.so101_model()
sims = {name: lesson14.replay(model, log["q_cmd"][:, :5], log["q"][0, :5]) for name, log in logs.items()}

gap = lesson14.gap_metrics(step["q"][:, :5], sims["step_response"])
committed = json.loads(pathlib.Path("../reference/lesson14_actuation_gap/results.json").read_text())
print("motion step_response, real arm against the Menagerie replay")
print(f"{'joint':14s} {'RMSE':>7s} {'lag':>7s} {'sag':>8s}")
for name, g in zip(data14.ARM, gap):
    print(f"{name:14s} {np.degrees(g['rmse']):6.2f}° {g['lag'] * 20:4d} ms {np.degrees(g['offset']):+7.2f}°")
print(f"committed RMSE (deg): {committed['gap_step_response']['rmse_deg']}")
servo = lesson14.gap_metrics(sims["step_response"], step["q_cmd"][:, :5])
print("simulated servo against its own commands, RMSE (deg):", [round(float(np.degrees(g["rmse"])), 3) for g in servo])
'''

AFTER_REPLAY14 = """
The simulated servo is stiff and nearly instant: the last line shows that it stays within about a tenth of a degree
of its commands. The real arm trails it by 80 to 100 ms on every joint, and the two joints that carry the most weight,
`shoulder_lift` and `elbow_flex`, sag by about two degrees on average over the motion. The RMSE values are the same as
the committed ones of the repository.

Numbers are one thing; it helps to watch it. The next cell replays the motion `reach_and_return` (the fit below never
sees it) and draws the simulated arm frame by frame next to the elbow angle: the command, the simulated elbow and the
elbow of the real arm. The arm is ray traced on the CPU, so the cell takes about a minute.
"""

GIF_HELPER = '''
import mujoco
from physical_ai.kaggle import render

def replay_movie(name, joint, start, stop, frames=45, fps=6):
    """The Menagerie arm at the simulated pose of motion `name`, next to the angle of one joint up to that moment."""
    log, sim = logs[name], sims[name]
    j = data14.ARM.index(joint)
    scene = mujoco.MjModel.from_xml_path(str(data14.MENAGERIE.parent / "scene.xml"))   # the arm on a floor
    data = mujoco.MjData(scene)
    camera = render.MujocoCamera(scene, 300, 250, fov_deg=40)
    window = (log["t"] >= start) & (log["t"] <= stop)
    t = log["t"][window]
    curves = {"real arm (logged)": (np.degrees(log["q"][window, j]), "-", plots.COLORS["data"], 2.6),
              "simulated servo": (np.degrees(sim[window, j]), "-", plots.COLORS["uncertainty"], 1.6),
              "command": (np.degrees(log["q_cmd"][window, j]), ":", "0.2", 1.2)}
    pictures = []
    for k in np.linspace(0, len(t) - 1, frames).astype(int):
        data.qpos[:5] = sim[window][k]
        mujoco.mj_forward(scene, data)
        arm = render.caption(camera.render(data, eye=(0.2, -0.68, 0.32), target=(0.15, 0.0, 0.1)),
                             f"Menagerie SO-101 in MuJoCo, t = {t[k]:4.1f} s")
        fig, ax = plots.figure(4.4, 2.5)
        for label, (y, style, color, width) in curves.items():
            ax.plot(t, y, style, color=color, lw=width, alpha=0.25)
            ax.plot(t[:k + 1], y[:k + 1], style, color=color, lw=width, label=label)
        ax.axvline(t[k], color="0.4", lw=0.8)
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel(f"{joint} (deg)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        panel = plots.frame_of(fig)
        if panel.shape[0] != arm.shape[0]:                    # match the heights before joining the two pictures
            from PIL import Image
            width = round(panel.shape[1] * arm.shape[0] / panel.shape[0])
            panel = np.asarray(Image.fromarray(panel).resize((width, arm.shape[0])))
        pictures.append(render.side_by_side(arm, panel))
    show_gif(pictures, fps=fps)
'''

GIF14 = '''
replay_movie("reach_and_return", "elbow_flex", start=0.0, stop=30.0)
'''

AFTER_GIF14 = """
The movie plays about four times faster than real time. Watch the right panel: the orange simulated elbow sits on top
of the dotted command, while the green real elbow moves a moment later and, every time the command goes down, stops
about four degrees short of it. A controller or a policy tuned on the simulated arm would expect a motor that does not
exist.

### Fitting the smooth part of the gap

The lesson's actuator model for one joint is a first-order lag with a dead time and an offset:

$$q_{k+1} = q_k + \\alpha\\,(u_{k-d} + c - q_k)$$

Here $u$ is the command and $q$ the joint angle, one step per 20 ms. The dead time $d$ counts whole samples before the
joint reacts, $\\alpha$ sets how quickly it closes the distance to its target (a time constant
$\\tau = -\\Delta t / \\ln(1 - \\alpha)$), and the offset $c$ absorbs the sag. For a fixed $d$ the model is linear in
$\\alpha$ and $\\alpha c$, so ordinary least squares fits it; `best_delay` tries $d$ from 0 to 8 samples and keeps the one
whose simulated angles match best. A last step fits the play of the gears, a backlash operator of width $w$: after
a reversal the joint stays where it is until its input has moved by $w$.

The fit sees only four motions with broad excitation (a chirp, a frequency sweep, a multisine and a pseudo-random
binary sequence). The cell fits all five arm joints and prints the parameters.
"""

FIT14 = '''
train = [logs[name] for name in data14.TRAIN]
params = []
print(f"{'joint':14s} {'dead time':>9s} {'time constant':>13s} {'offset':>8s} {'play':>6s}")
for j, joint in enumerate(data14.ARM):
    delay, _, fit = lesson14.best_delay([(m["q_cmd"][:, j], m["q"][:, j]) for m in train], range(0, 9))
    smooth = [(lesson14.simulate_fopdt(m["q_cmd"][:, j], m["q"][0, j], fit["alpha"], fit["offset"], delay),
               m["q"][:, j]) for m in train]
    width, _ = lesson14.fit_backlash(smooth, np.radians(np.arange(0.0, 3.01, 0.05)))
    params.append({"joint": joint, "delay": delay, "alpha": fit["alpha"], "offset": fit["offset"], "width": width})
    tau = -data14.DT / np.log(1 - fit["alpha"])
    print(f"{joint:14s} {delay * 20:6d} ms {tau * 1000:10.1f} ms {np.degrees(fit['offset']):+7.2f}° "
          f"{np.degrees(width):5.2f}°")
'''

AFTER_FIT14 = """
Every joint gets a time constant between about 90 and 160 ms and a dead time of one or two samples, where the
Menagerie servo follows its command almost at once. `shoulder_lift` and `elbow_flex` get the largest offsets, which is
the gravity sag again, and they are also the only joints that need some play. These are the numbers a simulator would
need to move like this arm.

### Does the model hold on motions it has not seen?

A fit on four motions proves little by itself. The test is the other 46 motions. For each of them the cell computes the
RMSE of each joint against the real arm for four simulators: the Menagerie servo as shipped, the fitted actuator model,
the model with play, and the full combination, where the model's output becomes the target of the MuJoCo arm. The
error bars are 95% bootstrap intervals of the mean over the 46 motions.
"""

LEDGER14 = '''
held = data14.held_out()
stages = ["Menagerie servo", "fitted actuator model", "model + play", "MuJoCo + model + play"]
rmse = {stage: [] for stage in stages}
for name in held:
    log = logs[name]
    real = log["q"][:, :5]
    smooth = np.column_stack([lesson14.simulate_fopdt(log["q_cmd"][:, j], log["q"][0, j], p["alpha"], p["offset"],
                                                      p["delay"]) for j, p in enumerate(params)])
    played = np.column_stack([lesson14.backlash(smooth[:, j], p["width"], log["q"][0, j])
                              for j, p in enumerate(params)])
    full = data14.fopdt_target_replay(lesson14, model, log, params)
    for stage, q in zip(stages, (sims[name], smooth, played, full)):
        rmse[stage].append(np.degrees(np.sqrt(np.mean((q - real) ** 2, axis=0))))

rng = np.random.default_rng(14)
fig, ax = plots.figure(8.4, 3.6)
colors = [plots.COLORS["uncertainty"], plots.COLORS["weight"], plots.COLORS["state"], plots.COLORS["model"]]
print(f"mean RMSE over {len(held)} held-out motions (deg), with 95% bootstrap intervals")
print(f"{'':24s}" + "".join(f"{joint:>21s}" for joint in data14.ARM))
for i, stage in enumerate(stages):
    values = np.array(rmse[stage])
    boot = np.stack([values[rng.integers(0, len(values), len(values))].mean(axis=0) for _ in range(2000)])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    mean = values.mean(axis=0)
    x = np.arange(5) + (i - 1.5) * 0.2
    ax.bar(x, mean, 0.2, color=colors[i], label=stage)
    ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="none", color="black", capsize=2, lw=0.8)
    print(f"{stage:24s}" + "".join(f"  {m:4.2f} [{a:4.2f}, {b:4.2f}]" for m, a, b in zip(mean, low, high)))
ax.set_xticks(range(5), data14.ARM, fontsize=8)
ax.set_ylabel("RMSE to the real arm (deg)")
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=8)
ax.set_title(f"Held-out motions ({len(held)}): mean RMSE and 95% bootstrap interval", fontsize=10)
show(fig)
wins = (np.array(rmse["fitted actuator model"]) < np.array(rmse["Menagerie servo"])).sum(axis=0)
print(f"\\nmotions (of {len(held)}) where the fitted model beats the shipped servo:", dict(zip(data14.ARM, wins.tolist())))
print("committed counts:", committed["ledger"]["motions_where_the_fit_beats_menagerie"])
print("\\ncommitted means of the repository (deg):")
for stage in stages:
    print(f"{stage:24s} {committed['ledger'][stage]}")
'''

AFTER_LEDGER14 = """
On average the fitted model cuts the error of every joint on motions it never saw, and on the elbow the bootstrap
interval of the shipped servo and that of the model with play are far apart. Play helps exactly on the two heavy
joints where the fit found some, and putting the model in front of the MuJoCo arm keeps almost all of the gain, which
is what you want: the improvement survives inside a full physics simulation. The win counts keep us honest, though.
On `shoulder_lift` the fitted model beats the shipped servo on only about six motions in ten; a single constant offset
cannot be right in every pose of a joint that carries the whole arm. The means and the counts agree with the
committed ledger of the repository.

Here is the before and after on the elbow of `reach_and_return`, the motion of the movie:
"""

BEFORE_AFTER14 = '''
log, j = logs["reach_and_return"], data14.ARM.index("elbow_flex")
p = params[j]
model_q = lesson14.simulate_fopdt(log["q_cmd"][:, j], log["q"][0, j], p["alpha"], p["offset"], p["delay"])
played_q = lesson14.backlash(model_q, p["width"], log["q"][0, j])
window = log["t"] <= 30
fig, ax = plots.figure(8.4, 3.2)
ax.plot(log["t"][window], np.degrees(log["q"][window, j]), color=plots.COLORS["data"], lw=2.6, label="real arm (logged)")
ax.plot(log["t"][window], np.degrees(sims["reach_and_return"][window, j]), "--", color=plots.COLORS["uncertainty"],
        lw=1.4, label="Menagerie servo")
ax.plot(log["t"][window], np.degrees(played_q[window]), color=plots.COLORS["state"], lw=1.4,
        label="fitted model + play")
ax.set_xlabel("time (s)")
ax.set_ylabel("elbow_flex (deg)")
ax.set_title("Held-out motion reach_and_return: before and after the actuator model", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
show(fig)
for label, q in (("Menagerie servo", sims["reach_and_return"][:, j]), ("fitted model + play", played_q)):
    error = np.degrees(np.sqrt(np.mean((q - log["q"][:, j]) ** 2)))
    print(f"{label:20s} RMSE to the real elbow over the whole motion: {error:.2f} deg")
'''

CLOSING = """
The fitted curve now stops short at the low positions, as the real elbow does, and the RMSE over the whole motion
drops by more than half. What is left shows at the top of each move, where the model overshoots a little: one constant
offset cannot be right at both ends of the swing. Capturing that would take a pose-dependent model of gravity and
friction, which is the natural next step.

## What we saw

The data side and the motor side fail the same way: silently. Of the four SO-101 datasets, none keeps the contract of
the simulated task, and one of them hands a loader the wrong rows unless it reads the episode labels. On the motor
side, the shipped simulated servo is far quicker and stiffer than the real arm, and a model with four numbers per joint,
fitted on four motions, closes a large share of that gap on 46 motions it never saw.

If you want to play, three small changes are worth a try. In the episode cell, plot another episode or another
dataset. In the fit cell, give `best_delay` only `range(0, 1)` and see how much the dead time matters. In the movie
cell, replay another motion such as `figure_eight` or `staircase_motion`, or another joint such as `shoulder_lift`.

The appendix below runs both lessons the way the repository runs them, with their full test suites, and compares every
number with the committed results.
"""

CELLS = [
    md(PART1),
    sim("newton", READ13),
    md(AFTER_READ13),
    sim("newton", EPISODE13),
    md(AFTER_EPISODE13),
    sim("newton", CONTRACT13),
    md(AFTER_CONTRACT13),
    sim("newton", INDEX13),
    md(AFTER_INDEX13),
    sim("newton", LENGTHS13),
    md(AFTER_LENGTHS13),
    md(PART2),
    sim("pora", LOAD14),
    md(AFTER_LOAD14),
    sim("pora", REPLAY14),
    md(AFTER_REPLAY14),
    helper("pora", GIF_HELPER),
    sim("pora", GIF14),
    md(AFTER_GIF14),
    sim("pora", FIT14),
    md(AFTER_FIT14),
    sim("pora", LEDGER14),
    md(AFTER_LEDGER14),
    sim("pora", BEFORE_AFTER14),
    md(CLOSING),
]
