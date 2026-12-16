"""Train the small pi0, the small pi0-FAST and four forms of the small pi0.5 on the same scenes, and compare them.

Run from the repository root. Each run uses one CPU thread; `--workers` sets the number of runs at the same time:

    pixi run --frozen -e pora python -m integrations.openpi.train_family
    pixi run --frozen -e pora python -m integrations.openpi.train_family --seeds 1 --steps 300 --out /tmp/try.json
    pixi run --frozen -e pora python -m integrations.openpi.train_family --figure-only

It writes results/tiny_family.json and figures/07_tiny_family.png. A run with the same seed gives the same model again
on the same machine. Every arm gets the same scenes, the same number of updates and the same learning rate schedule.
A second set of runs trains the small pi0-FAST with other vocabulary sizes of the byte-pair encoding (`--vocabularies`).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before NumPy and PyTorch start their threads

import argparse
import concurrent.futures
import dataclasses
import functools
import json
import multiprocessing
import pathlib
import time

import numpy as np
import torch
from scipy import stats as scipy_stats

from . import toy_task
from .tiny_family import (ActionText, TinyPi05, TinyPiFast, count_parameters, family_config, small_pi0,
                          with_state_text)
from .tiny_pi import TinyPi, sample_time

HERE = pathlib.Path(__file__).resolve().parent
RESULTS, FIGURE = HERE / "results" / "tiny_family.json", HERE / "figures" / "07_tiny_family.png"
CURVE_STEP = 250      # updates between two tests during the training
VOCABULARY = 48       # action tokens of the main runs: 36 integers and 12 merged pairs
RATES = ("success", "other_block", "both_sides", "left_share", "follows_new_prompt", "broken_texts",
         "greedy_success", "greedy_both_sides", "greedy_broken_texts", "token_head_success")


@dataclasses.dataclass(frozen=True)
class Arm:
    label: str
    flow: bool            # the flow loss trains an action expert
    tokens: bool          # the token loss trains the VLM part
    stop: bool = False    # gradient stop between the action expert and the VLM part
    note: str = ""


ARMS = {
    "pi0": Arm("pi0", flow=True, tokens=False, note="state token, time mixed into the action tokens"),
    "pi0_fast": Arm("pi0-FAST", flow=False, tokens=True, note="one transformer that writes action tokens"),
    "pi05": Arm("pi0.5, flow loss only", flow=True, tokens=False, note="the form that openpi trains"),
    "pi05_joint": Arm("pi0.5, both losses, no stop", flow=True, tokens=True, note="joint training"),
    "pi05_insulated": Arm("pi0.5, insulated", flow=True, tokens=True, stop=True, note="knowledge insulation"),
    "pi05_stop_only": Arm("pi0.5, stop without token loss", flow=True, tokens=False, stop=True,
                          note="control: nothing trains the VLM part"),
}


COLORS = {"pi0": "#246bce", "pi0_fast": "#b45b1b", "pi05": "#147a68", "pi05_joint": "#7d6cc4",
          "pi05_insulated": "#c0392b", "pi05_stop_only": "#8a8f98"}
DASHES = {"pi05_joint": (0, (6, 2)), "pi05_insulated": (0, (3, 1.5)), "pi05_stop_only": (0, (1, 1.5))}


@dataclasses.dataclass(frozen=True)
class Kit:
    stats: toy_task.ActionStats  # mean and spread for the flow models
    text: ActionText             # value range and merges for the token models


@functools.lru_cache(maxsize=None)
def kit(vocab: int = VOCABULARY) -> Kit:
    """The statistics and the tokenizer. They belong to the data set, so every run uses the same ones."""
    return Kit(toy_task.fit_stats(np.random.default_rng(1)),
               ActionText.fit(toy_task.scenes(4000, np.random.default_rng(2))["actions"], vocab_size=vocab))


def scene_stream(seed: int, steps: int, batch: int):
    """The training scenes of one seed. The stream does not depend on the arm."""
    rng = np.random.default_rng([seed, 0])
    for _ in range(steps):
        yield toy_task.scenes(batch, rng)


def make_model(arm: str, tools: Kit) -> torch.nn.Module:
    if arm == "pi0":
        return small_pi0()
    kind = TinyPiFast if arm == "pi0_fast" else TinyPi05
    return kind(family_config(tools.text), tools.text.max_tokens, tools.text.end)


def observations(model: torch.nn.Module, scene: dict, color=None) -> dict:
    """The inputs in the form of the model: pi0 reads the state as numbers, the others read it in the prompt."""
    inputs = toy_task.model_inputs(scene, color=color)
    inputs = {k: v for k, v in inputs.items() if k != "count"} if isinstance(model, TinyPi) else with_state_text(inputs)
    return {k: torch.as_tensor(v) for k, v in inputs.items()}


def batch_loss(arm: str, model: torch.nn.Module, tools: Kit, scene: dict, rng: np.random.Generator, alpha: float = 1.0):
    """The training loss of one batch. `alpha` is the weight of the flow loss when both losses are on."""
    obs, spec = observations(model, scene), ARMS[arm]
    tokens = mask = None
    if spec.tokens:
        tokens, mask = (torch.as_tensor(x) for x in tools.text.encode(scene["actions"]))
    if not spec.flow:
        return model.compute_loss(obs, tokens, mask).mean()
    actions = torch.as_tensor(tools.stats.normalize(scene["actions"]), dtype=torch.float32)
    noise = torch.as_tensor(rng.standard_normal(actions.shape), dtype=torch.float32)
    t = sample_time(len(actions), rng)
    if arm == "pi0":
        return model.compute_loss(obs, actions, noise, t).mean()
    losses = model.losses(obs, actions, noise, t, tokens, mask, stop_gradient=spec.stop)
    return alpha * losses["flow"].mean() + (losses["token"].mean() if spec.tokens else 0.0)


def answer(model: torch.nn.Module, tools: Kit, scene: dict, draws: int, rng: np.random.Generator, *, color=None,
           temperature: float = 1.0, num_steps: int = 10) -> tuple[np.ndarray, dict]:
    """`draws` chunks for each scene, in table units [draws, N, H, 2], and facts about the action text."""
    obs = observations(model, scene, color)
    chunks, lengths, broken = [], [], []
    for _ in range(draws):
        if isinstance(model, TinyPiFast):
            generator = torch.Generator(obs["prompt"].device).manual_seed(int(rng.integers(2**31)))
            ids = model.sample_tokens(obs, temperature, generator).cpu().numpy()
            chunk, good = tools.text.decode(ids)
            lengths.append((ids != 0).sum(axis=1))
            broken.append(~good)
        else:
            shape = (len(scene["hand"]), toy_task.HORIZON, 2)
            noise = torch.as_tensor(rng.standard_normal(shape), dtype=torch.float32)
            chunk = tools.stats.unnormalize(model.sample_actions(obs, noise, num_steps).cpu().numpy().astype(np.float64))
        chunks.append(chunk)
    extra = {"tokens_mean": float(np.mean(lengths)), "broken_texts": float(np.mean(broken))} if lengths else {}
    return np.stack(chunks), extra


def judge(scene: dict, chunks: np.ndarray, unit: np.ndarray) -> dict:
    """Quality of chunks [draws, N, H, 2] in table units. `unit` is the spread of one action number.

    chunk_error   RMS distance to the nearer one of the two good chunks, in units of the action spread
    success       share of chunks that end within 0.08 of the named block
    other_block   share of chunks that end within 0.08 of the other block
    bend          mean size of the side offset: 1 for a demonstration, 0 for a straight path
    both_sides    share of scenes whose draws hold a left path and a right path to the named block (bend over 0.5)
    left_share    share of chunks that bend left
    """
    good = np.stack([np.diff(toy_task.path_points(scene["hand"], scene["goal"], np.full(len(scene["hand"]), side)), axis=1)
                     for side in (-1.0, 1.0)])
    distance = np.sqrt(np.mean(((chunks[:, None] - good[None]) / unit) ** 2, axis=(-1, -2)))  # [draws, 2, N]
    verdicts = [toy_task.judge(scene, chunk) for chunk in chunks]
    bend, reached = (np.stack(x) for x in zip(*((v["bend"], v["error"] < toy_task.SUCCESS_RADIUS) for v in verdicts)))
    return {"chunk_error": float(distance.min(axis=1).mean()),
            "success": float(np.mean(reached)),
            "other_block": float(np.mean([v["error_other"] < toy_task.SUCCESS_RADIUS for v in verdicts])),
            "bend": float(np.abs(bend).mean()), "left_share": float(np.mean(bend > 0)),
            "both_sides": float(np.mean((reached & (bend > 0.5)).any(axis=0) & (reached & (bend < -0.5)).any(axis=0)))}


def train(arm: str, seed: int, steps: int, batch: int = 128, lr: float = 4e-3, alpha: float = 1.0, checkpoints=None,
          curve_scenes: int = 250, vocab: int = VOCABULARY, log=None) -> dict:
    """One training run. The optimizer and the schedule are those of train_tiny.py, with a higher peak learning rate."""
    tools = kit(vocab)
    torch.manual_seed(seed)
    model = make_model(arm, tools)
    rng = np.random.default_rng([seed, 1])  # noise and times, apart from the scenes
    test = toy_task.scenes(curve_scenes, np.random.default_rng(99))
    marks = set(checkpoints or [*range(CURVE_STEP, steps, CURVE_STEP), steps])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.05)
    losses, curve, seconds = [], [], 0.0
    for step, scene in enumerate(scene_stream(seed, steps, batch), start=1):
        started = time.perf_counter()
        loss = batch_loss(arm, model, tools, scene, rng, alpha)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
        optimizer.step()
        schedule.step()
        losses.append(float(loss.detach()))
        seconds += time.perf_counter() - started
        if step in marks:
            model.eval()
            chunks, _ = answer(model, tools, test, 4, np.random.default_rng(98))
            curve.append({"updates": step, **judge(test, chunks, tools.stats.std)})
            model.train()
            if log:
                log(f"[train_family] {ARMS[arm].label}, seed {seed}, update {step} of {steps}: loss {np.mean(losses[-50:]):.3f}, "
                    f"reaches the named block {100 * curve[-1]['success']:.0f} %")
    model.eval()
    return {"arm": arm, "seed": seed, "steps": steps, "vocab": vocab, "loss": losses, "curve": curve, "seconds": seconds,
            "model": model}


def evaluate(run: dict, scenes_count: int = 1000, draws: int = 8) -> dict:
    """The final test on new scenes: 8 draws for each scene, then the sentence with the other color."""
    tools, model = kit(run["vocab"]), run["model"]
    scene = toy_task.scenes(scenes_count, np.random.default_rng(1234))
    rng = np.random.default_rng([run["seed"], 2])
    chunks, extra = answer(model, tools, scene, draws, rng)
    out = {**judge(scene, chunks, tools.stats.std), **extra}
    swapped = {**scene, "goal": scene["other"], "other": scene["goal"]}
    chunks, _ = answer(model, tools, scene, 1, rng, color=1 - scene["color"])
    out["follows_new_prompt"] = judge(swapped, chunks, tools.stats.std)["success"]
    if run["arm"] == "pi0_fast":  # openpi takes the best token (temperature 0): the same chunk at each draw
        chunks, extra = answer(model, tools, scene, 2, rng, temperature=0.0)
        best = judge(scene, chunks, tools.stats.std)
        out.update({f"greedy_{k}": best[k] for k in ("success", "chunk_error", "bend", "both_sides")},
                   greedy_broken_texts=extra["broken_texts"])
    if isinstance(model, TinyPi05) and ARMS[run["arm"]].tokens:  # the VLM part can write the chunk as text: how good is it?
        chunks, _ = answer(model.vlm, tools, scene, 2, rng)
        text = judge(scene, chunks, tools.stats.std)
        out.update({f"token_head_{k}": text[k] for k in ("success", "chunk_error")})
    out["loss_last_tenth"] = float(np.mean(run["loss"][-max(len(run["loss"]) // 10, 1):]))
    return out


def one_run(task: dict) -> dict:
    """Train and test in a worker process. The weights go back as arrays."""
    torch.set_num_threads(1)
    torch.set_default_device(task.pop("device"))  # every new tensor of the models and of the batches goes there
    run = train(log=functools.partial(print, flush=True) if task.pop("log") else None, **task)
    weights = {k: v.cpu().numpy() for k, v in run["model"].state_dict().items()}
    loss = [round(float(np.mean(run["loss"][i:i + 50])), 5) for i in range(0, len(run["loss"]), 50)]
    return {**{k: run[k] for k in ("arm", "seed", "steps", "vocab", "curve", "seconds")}, "final": evaluate(run),
            "loss_curve": loss, "weights": weights}


# ------------------------------------------------------------------------------------------------ after the training


def interval(values, rate: bool = False) -> dict:
    """Mean of the seeds and the 95 % Student interval of that mean. A rate stays inside 0 and 1."""
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    half = float(scipy_stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    low, high = mean - half, mean + half
    if rate:
        low, high = max(low, 0.0), min(high, 1.0)
    return {"mean": mean, "ci95": [low, high], "min": float(values.min()), "max": float(values.max())}


def updates_to_half(curve: list[dict]) -> int | None:
    """The first test during the training at which half of the chunks reach the named block. None: it never did."""
    return next((point["updates"] for point in curve if point["success"] >= 0.5), None)


def load_model(arm: str, weights: dict) -> torch.nn.Module:
    model = make_model(arm, kit())
    model.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
    return model.eval()


def clock(fn, repeats: int, rounds: int = 5) -> float:
    """Time of one call in milliseconds: the lowest median of some rounds. Other programs can only make a round slower."""
    fn(0)
    times = np.empty((rounds, repeats))
    for r in range(rounds):
        for i in range(repeats):
            tick = time.perf_counter()
            fn(i)
            times[r, i] = (time.perf_counter() - tick) * 1e3
    return float(np.median(times, axis=1).min())


@torch.no_grad()
def answer_time(model: torch.nn.Module, repeats: int = 100) -> dict:
    """Time of one answer for one scene on one thread: the prefix pass, then 10 flow steps or one pass for each token."""
    tools = kit()
    scene = toy_task.scenes(repeats, np.random.default_rng(77))
    obs = observations(model, scene)
    ones = [{k: v[i:i + 1] for k, v in obs.items()} for i in range(repeats)]
    noise = torch.randn(1, toy_task.HORIZON, 2, generator=torch.Generator().manual_seed(0))
    if isinstance(model, TinyPiFast):
        passes = [int((model.sample_tokens(o) != 0).sum()) for o in ones]
        prefix = clock(lambda i: model.read(ones[i]), repeats)
        # the text has to become numbers again, so the decoding belongs to the answer
        whole = clock(lambda i: tools.text.decode(model.sample_tokens(ones[i]).numpy()), repeats)
        return {"prefix_ms": prefix, "answer_ms": whole, "passes_after_prefix": float(np.mean(passes)) - 1}
    if isinstance(model, TinyPi):
        prefix = clock(lambda i: model.prefix_pass(ones[i]), repeats)
    else:
        prefix = clock(lambda i: model.vlm.read(ones[i]), repeats)
    whole = clock(lambda i: model.sample_actions(ones[i], noise, 10), repeats)
    return {"prefix_ms": prefix, "answer_ms": whole, "passes_after_prefix": 10.0}


def example_paths(model: torch.nn.Module, count: int = 6, draws: int = 12) -> list:
    """Hand paths of some test scenes for the figure [count][draws][9][2]."""
    scene = toy_task.scenes(count, np.random.default_rng(1234))
    chunks, _ = answer(model, kit(), scene, draws, np.random.default_rng(5))
    points = scene["hand"][None, :, None] + np.cumsum(chunks, axis=2)
    start = np.broadcast_to(scene["hand"][None, :, None], (draws, count, 1, 2))
    return np.concatenate([start, points], axis=2).transpose(1, 0, 2, 3).round(3).tolist()


def example_scenes(count: int = 6) -> dict:
    scene = toy_task.scenes(count, np.random.default_rng(1234))
    return {"hand": scene["hand"].round(3).tolist(), "goal": scene["goal"].round(3).tolist(),
            "other": scene["other"].round(3).tolist(), "color": scene["color"].tolist(),
            "prompt": [" ".join(toy_task.prompt_for(toy_task.COLORS[c], t)) for c, t in zip(scene["color"], scene["template"])]}


def references(vocab: int = VOCABULARY) -> dict:
    """Two numbers to compare the chunk error with: the mean of the two good chunks, and the rounding of the text."""
    tools = kit(vocab)
    scene = toy_task.scenes(1000, np.random.default_rng(1234))
    straight = np.diff(toy_task.path_points(scene["hand"], scene["goal"], np.zeros(1000)), axis=1)
    ids, mask = tools.text.encode(scene["actions"])
    rounded, _ = tools.text.decode(ids)
    return {"mean_of_the_two_good_chunks": judge(scene, straight[None], tools.stats.std),
            "demonstration_after_the_text_round_trip": judge(scene, rounded[None], tools.stats.std),
            "tokens_of_a_demonstration": float(mask.sum(axis=1).mean())}


def summarize(runs: list[dict]) -> dict:
    """Mean and interval over the seeds for one arm and one number of updates."""
    runs = sorted(runs, key=lambda r: r["seed"])
    names = runs[0]["final"].keys()
    curve = []
    for i, point in enumerate(runs[0]["curve"]):
        curve.append({"updates": point["updates"],
                      **{k: interval([r["curve"][i][k] for r in runs], k in RATES)
                         for k in ("success", "chunk_error", "bend", "both_sides")}})
    digits = functools.partial(json.loads, parse_float=lambda x: round(float(x), 5))
    return digits(json.dumps({
        "summary": {k: interval([r["final"][k] for r in runs], k in RATES) for k in names},
        "seeds": [{"seed": r["seed"], **r["final"]} for r in runs], "curve": curve,
        "updates_to_half_of_each_seed": [updates_to_half(r["curve"]) for r in runs],
        "curve_of_each_seed": [[p["success"] for p in r["curve"]] for r in runs],
        "loss_curve": np.mean([r["loss_curve"] for r in runs], axis=0).tolist(),
        "train_seconds_median": float(np.median([r["seconds"] for r in runs]))}))


def to_tensorboard(results: dict) -> None:
    """Event files in $TENSORBOARD_ROOT/openpi_tiny_family, if the variable is set and the package is there."""
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root:
        return
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("[train_family] no tensorboard in this environment: no event files")
        return
    for budget, block in results["budgets"].items():
        for arm, data in block["arms"].items():
            with SummaryWriter(str(pathlib.Path(root) / "openpi_tiny_family" / f"{arm}_{budget}")) as writer:
                for i, value in enumerate(data["loss_curve"]):
                    writer.add_scalar("loss/mean_of_seeds", value, 50 * (i + 1))
                for point in data["curve"]:
                    for name in ("success", "chunk_error", "bend", "both_sides"):
                        writer.add_scalar(f"test/{name}", point[name]["mean"], point["updates"])


def draw_curves(axis, arms: dict, seeds: int) -> None:
    """Success during the training: the mean of the seeds and its 95 % interval."""
    for arm, data in arms.items():
        x = [p["updates"] for p in data["curve"]]
        mean, low, high = ([100 * pick(p["success"]) for p in data["curve"]]
                           for pick in (lambda v: v["mean"], lambda v: v["ci95"][0], lambda v: v["ci95"][1]))
        axis.plot(x, mean, color=COLORS[arm], ls=DASHES.get(arm, "-"), lw=2, label=ARMS[arm].label)
        axis.fill_between(x, low, high, color=COLORS[arm], alpha=0.12, lw=0)
    axis.set(xlabel="updates", ylabel="chunks that reach the named block (%)", xlim=(0, None), ylim=(0, 103),
             title=f"Success during the training, mean of {seeds} seeds")


def draw_starts(axis, arms: dict, steps: int) -> None:
    """One dot for each seed: the update at which half of the chunks reach the named block."""
    never = steps * 1.12
    for row, (arm, data) in enumerate(arms.items()):
        starts = [never if value is None else value for value in data["updates_to_half_of_each_seed"]]
        for place in sorted(set(starts)):
            count = starts.count(place)
            offsets = (np.arange(count) - (count - 1) / 2) * 0.17
            axis.plot([place] * count, row + offsets, "o", ms=6, color=COLORS[arm], mec="white", mew=0.8)
    axis.axvline(steps * 1.05, color="#bbbbbb", lw=1)
    ticks = [0, *range(1000, steps + 1, 1000)]
    axis.set_xticks([*ticks, never], [*(f"{t:,}" for t in ticks), "never"])
    axis.set_yticks(range(len(arms)), [ARMS[a].label for a in arms])
    axis.set(xlim=(0, steps * 1.19), ylim=(len(arms) - 0.4, -0.6), xlabel="updates",
             title="When half of the chunks reach the block, each seed")


def draw_times(axis, answer_time: dict) -> None:
    rows = [a for a in ("pi0", "pi0_fast", "pi05") if a in answer_time]
    for i, arm in enumerate(rows):
        t = answer_time[arm]
        axis.barh(i, t["prefix_ms"], height=0.5, color=COLORS[arm], alpha=0.4)
        axis.barh(i, t["answer_ms"] - t["prefix_ms"], height=0.5, left=t["prefix_ms"], color=COLORS[arm], ec="white", lw=1)
        what = "token passes" if arm == "pi0_fast" else "flow steps"
        axis.text(t["answer_ms"], i, f"  {t['answer_ms']:.1f} ms\n  {t['passes_after_prefix']:.0f} {what}", va="center", fontsize=8)
    axis.set_yticks(range(len(rows)), [ARMS[a].label.split(",")[0] for a in rows])
    axis.set_xlim(0, 1.4 * max(answer_time[a]["answer_ms"] for a in rows))
    axis.invert_yaxis()
    axis.set(xlabel="ms on one CPU thread", title="Time of one answer (light: prefix pass)")


def draw_scene(axis, scenes: dict, k: int, paths: list, color: str) -> None:
    """The paths of all draws for scene `k`, with the hand and the two blocks."""
    for path in paths:
        axis.plot(*np.array(path).T, "-", color=color, alpha=0.6, lw=1.2)
    pair = (scenes["goal"][k], scenes["other"][k]) if scenes["color"][k] == 0 else (scenes["other"][k], scenes["goal"][k])
    for point, block in zip(pair, ("#c0392b", "#3a8a5c")):
        axis.plot(*point, "s", color=block, ms=9, mec="white")
    axis.plot(*scenes["hand"][k], "o", color="black", ms=6)
    axis.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal")


def figure(results: dict, out: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budget = max(results["budgets"], key=int)
    arms = results["budgets"][budget]["arms"]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    fig = plt.figure(figsize=(14, 7.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.25, 1])
    axes = top.subplots(1, 3, width_ratios=[1.15, 1.15, 0.8])
    draw_curves(axes[0], arms, len(results["meta"]["seeds"]))
    axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)  # under the axis
    draw_starts(axes[1], arms, int(budget))
    draw_times(axes[2], results["answer_time"])
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    scenes, shown = results["examples"]["scenes"], [a for a in ("pi0", "pi0_fast", "pi05") if a in arms]
    panels = [(arm, scenes["color"].index(color)) for color in (0, 1) for arm in shown]  # the first scene of each color
    for axis, (arm, k) in zip(np.atleast_1d(bottom.subplots(1, len(panels))), panels):
        draw_scene(axis, scenes, k, results["examples"]["paths"][arm][k], COLORS[arm])
        axis.set_title(f"{ARMS[arm].label}\n\"{scenes['prompt'][k]}\"", fontsize=8)
    bottom.supxlabel(f"12 draws for one scene, seed 0 after {int(budget):,} updates. Black: the hand. Squares: the two blocks.", fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[train_family] figure: {out.name}")


def table(results: dict) -> str:
    lines = []
    for budget, block in results["budgets"].items():
        lines.append(f"{budget} updates, {len(results['meta']['seeds'])} seeds: mean [95 % interval]")
        for arm, data in block["arms"].items():
            s = data["summary"]
            cell = {k: f"{s[k]['mean']:.3f} [{s[k]['ci95'][0]:.3f}, {s[k]['ci95'][1]:.3f}]"
                    for k in ("success", "chunk_error", "bend", "both_sides", "follows_new_prompt")}
            lines.append(f"  {ARMS[arm].label:<32} success {cell['success']}  chunk error {cell['chunk_error']}  "
                         f"both sides {cell['both_sides']}  new prompt {cell['follows_new_prompt']}")
    sweep = results.get("vocabularies") or {"sizes": {}}
    for size, data in sweep["sizes"].items():
        s = data["summary"]["success"]
        lines.append(f"pi0-FAST with {size} action tokens, {sweep['updates']} updates: {data['tokens_of_a_demonstration']:.1f} tokens for "
                     f"each chunk, success {s['mean']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--seeds", type=int, default=8, help="seeds 0 to N - 1")
    parser.add_argument("--steps", type=int, nargs="+", default=[3000, 5000], help="updates; one set of runs for each number")
    parser.add_argument("--vocabularies", type=int, nargs="*", default=[36, 256],
                        help="more runs of pi0-FAST at the smallest number of updates with other vocabulary sizes")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--alpha", type=float, default=1.0, help="weight of the flow loss beside the token loss")
    parser.add_argument("--device", default="cpu", help="cpu or cuda. The stored results and all times are from the CPU")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1), help="runs at the same time")
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS)
    parser.add_argument("--figure", type=pathlib.Path, help="default: figures/07_tiny_family.png, or beside --out")
    parser.add_argument("--save", type=pathlib.Path, help="folder for the weights of the first seed")
    parser.add_argument("--progress", action="store_true", help="print the test results during the training")
    parser.add_argument("--figure-only", action="store_true", help="draw the figure and the event files from --out again")
    args = parser.parse_args(argv)
    picture = args.figure or (FIGURE if args.out == RESULTS else args.out.with_suffix(".png"))
    if args.figure_only:
        results = json.loads(args.out.read_text())
        figure(results, picture)
        to_tensorboard(results)
        return 0

    torch.set_num_threads(1)
    started = time.perf_counter()
    same = {"batch": args.batch, "lr": args.lr, "alpha": args.alpha, "log": args.progress, "device": args.device}
    jobs = [(arm, seed, steps, VOCABULARY) for steps in args.steps for seed in range(args.seeds) for arm in args.arms]
    extra = [v for v in args.vocabularies if v != VOCABULARY] if "pi0_fast" in args.arms else []
    jobs += [("pi0_fast", seed, min(args.steps), vocab) for seed in range(args.seeds) for vocab in extra]
    jobs.sort(key=lambda job: -job[2] * (1 + ARMS[job[0]].tokens))  # the long runs start first
    tasks = [{"arm": arm, "seed": seed, "steps": steps, "vocab": vocab, **same} for arm, seed, steps, vocab in jobs]
    runs, sweep = [], []
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        for future in concurrent.futures.as_completed([pool.submit(one_run, task) for task in tasks]):
            run = future.result()
            (runs if run["vocab"] == VOCABULARY else sweep).append(run)
            print(f"[train_family] {len(runs) + len(sweep)}/{len(tasks)} {ARMS[run['arm']].label}, {run['vocab']} action tokens, "
                  f"seed {run['seed']}, {run['steps']} updates: "
                  f"reaches the named block {100 * run['final']['success']:.1f} %, {run['seconds']:.0f} s", flush=True)
    longest = max(args.steps)
    first = {r["arm"]: r["weights"] for r in runs if r["seed"] == 0 and r["steps"] == longest}
    models = {arm: load_model(arm, first[arm]) for arm in args.arms}  # the other processes have ended: now we take the time
    text = kit().text
    results = {
        "meta": {"torch": torch.__version__, "seeds": list(range(args.seeds)), "batch": args.batch, "peak_learning_rate": args.lr,
                 "flow_weight": args.alpha, "device": args.device, "test_scenes": 1000, "draws": 8, "horizon": toy_task.HORIZON,
                 "dct_scale": text.fast.scale, "action_tokens_in_the_vocabulary": text.fast.bpe.vocab_size,
                 "integers_before_merging": text.fast.bpe.alphabet,
                 "interval": "95 % Student interval of the mean over the seeds; a rate is cut at 0 and 1"},
        "arms": {a: {**dataclasses.asdict(ARMS[a]), "parameters": count_parameters(models[a])} for a in args.arms},
        "references": references(),
        "budgets": {str(steps): {"arms": {a: summarize([r for r in runs if r["arm"] == a and r["steps"] == steps])
                                          for a in args.arms}} for steps in sorted(args.steps)},
        "vocabularies": {"updates": min(args.steps), "sizes": {str(v): {
            "tokens_of_a_demonstration": references(v)["tokens_of_a_demonstration"],
            **summarize([r for r in [*runs, *sweep] if (r["arm"], r["vocab"], r["steps"]) == ("pi0_fast", v, min(args.steps))])}
            for v in sorted({VOCABULARY, *extra})}} if extra else {},
        "answer_time": {a: {k: round(v, 3) for k, v in answer_time(models[a]).items()} for a in args.arms},
        "examples": {"updates": longest, "seed": 0, "scenes": example_scenes(),
                     "paths": {a: example_paths(models[a]) for a in args.arms}},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results) + "\n")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        for arm, weights in first.items():
            np.savez(args.save / f"{arm}.npz", **weights)
    figure(results, picture)
    to_tensorboard(results)
    print(table(results))
    print(f"[train_family] {len(tasks)} runs in {(time.perf_counter() - started) / 60:.1f} min; wrote {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
