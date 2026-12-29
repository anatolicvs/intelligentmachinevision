#!/usr/bin/env python3
"""Run the recipes of the Together Post-Training Cookbook on one local GPU (ours).

Each command loads a recipe file of the cookbook, takes its config, changes the fields listed in OVERRIDES (a smaller
model, no remote logging) and calls the unchanged cookbook loop. `local_session.install()` supplies the GPU.

    python recipes.py grpo --loss cispo --sync-every 10     # recipes/grpo/gsm8k.py: another loss, a stale generator
    python recipes.py sft_then_grpo --seed 0                # recipes/sft_then_grpo.py, and GRPO without the SFT phase
    python recipes.py dpo --seed 0                          # recipes/dpo/helpsteer3.py
    python recipes.py sft --seed 0                          # recipes/sft/no_robots.py
    python recipes.py tools --mode async --seed 0           # recipes/grpo/tool_use_game.py and tool_use_game_async.py
    python recipes.py mopd --seed 0                         # recipes/mopd/math_ifeval_game24.py
    python recipes.py probe                                 # ours: the share of groups in which every answer scores the same

Every command takes --set FIELD=VALUE (a field of the config), --group and --name (the run folder is
$PT_ROOT/runs/GROUP/NAME). It writes the files of the cookbook (config.yaml, metrics.jsonl, rollouts), summary.json and
TensorBoard scalars below $TENSORBOARD_ROOT/post_training/GROUP/NAME.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import pathlib
import sys
import time
from dataclasses import fields, replace

import pins

sys.path.insert(0, str(pins.COOKBOOK))
LOSSES = {     # name on the command line -> fields of GRPOConfig (docs: "Loss variants")
    "grpo": {"loss": "grpo"},
    "gspo": {"loss": "grpo", "ratio_type": "GRPO_LOSS_RATIO_TYPE_SEQUENCE"},
    "ppo": {"loss": "ppo"},
    "cispo": {"loss": "cispo"},
    "dppo": {"loss": "dppo"},
    "dro": {"loss": "dro", "dro_beta": 0.05},          # the example value of the API reference
    "is": {"loss": "importance_sampling"},
}
SMALL, SMALL_BASE, STUDENT = "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-2B"
RANK = {"lora_rank": 32, "lora_alpha": 64}             # the service defaults, written out for the run files
# GRPO samples at temperature 1 here; the default of the cookbook is 0.7. Our loss takes the log-probabilities of the model
# itself, at temperature 1. With another sampling temperature, the mean gradient of a sampled token is not zero, and
# the long wrong answers push the model to random text (stage "temperature" of slurms/post_training.sh).
OVERRIDES = {
    "grpo": dict(model=STUDENT, temperature=1.0, learning_rate=2e-5, num_steps=100, validation_interval=20, num_val_examples=400,
                 training_checkpoint_interval=100, inference_checkpoint_interval=0, wandb_project="", **RANK),
    "sft_phase": dict(model=SMALL_BASE, wandb_project=None, **RANK),
    "grpo_phase": dict(model=SMALL_BASE, temperature=1.0, num_steps=60, learning_rate=5e-5, validation_interval=10, num_val_examples=400,
                       training_checkpoint_interval=60, wandb_project="", **RANK),
    "dpo": dict(model=STUDENT, learning_rate=5e-5, max_length=2048, val_subsample=400, val_interval=20,
                precompute_ref_batch_size=256, training_checkpoint_interval=200, **RANK),
    "sft": dict(model=STUDENT, max_steps=200, training_checkpoint_interval=200, wandb_project=None, **RANK),
    "tools": dict(model=SMALL, temperature=1.0, learning_rate=5e-5, num_steps=50, validation_interval=10, wandb_project="",
                  enable_thinking=False, max_sample_tokens=256, **RANK),
    "expert": dict(model=STUDENT, wandb_project="", wandb_group=None, **RANK),
}


def recipe(path: str):
    """Import a recipe file of the cookbook. The files only train under `if __name__ == "__main__"`."""
    spec = importlib.util.spec_from_file_location("recipe_" + pathlib.Path(path).stem, pins.COOKBOOK / "recipes" / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def changed(config, updates: dict, extra: dict):
    """`replace(config, ...)` with a check of the names, so that a typing error in --set stops the run."""
    names = {f.name for f in fields(config)}
    if unknown := set(extra) - names:
        raise SystemExit(f"unknown fields for {type(config).__name__}: {sorted(unknown)}")
    # __post_init__ derived these two from the old lengths: derive them again
    derived = {k: None for k in ("overlong_buffer_len", "groups_in_flight") if k in names and k not in extra}
    return replace(config, **{**derived, **updates, **extra})


class Job:
    """One run: the folder, the local resource and the summary."""

    def __init__(self, args, group: str, name: str) -> None:
        self.args, self.dir = args, pins.ROOT / "runs" / (args.group or group) / (args.name or name)
        if self.dir.exists() and any(self.dir.iterdir()):
            raise SystemExit(f"{self.dir} is not empty: choose another --name")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.start, self.summary = time.time(), {"command": sys.argv[1:], "seed": args.seed}
        os.environ.setdefault("PT_CHECKPOINTS", str(pins.ROOT / "checkpoints"))

    def resource(self, model: str, generator: bool = True):
        import local_session

        local_session.install(generator="vllm", seed=self.args.seed, sync_every=self.args.sync_every,
                              engine_options={"gpu_memory_utilization": self.args.engine_memory, "max_model_len": 4096})
        self.resources = local_session.LocalResources.create(
            base_model=model, compute_config={"num_generator_replicas": int(generator)})
        return self.resources

    def finish(self, **summary) -> None:
        import torch

        self.summary.update(summary, seconds=round(time.time() - self.start, 1),
                            trainer_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                            gpu=torch.cuda.get_device_name(0))
        (self.dir / "optimizer.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.resources.optimizer_log))
        (self.dir / "summary.json").write_text(json.dumps(self.summary, indent=1) + "\n")
        mirror_to_tensorboard(self.dir)
        print(f"[recipes] done: {self.dir}", flush=True)


def mirror_to_tensorboard(run_dir: pathlib.Path) -> None:
    """Write every metrics.jsonl below a run folder to TensorBoard. The cookbook itself logs to wandb only."""
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root:
        return
    from torch.utils.tensorboard import SummaryWriter

    base = pathlib.Path(root) / "post_training" / run_dir.relative_to(pins.ROOT / "runs")
    for path in run_dir.rglob("metrics.jsonl"):
        with SummaryWriter(str(base / path.parent.relative_to(run_dir))) as writer:
            for line in path.read_text().splitlines():
                row = json.loads(line)
                for key, value in row.items():
                    if key != "step" and isinstance(value, (int, float)):
                        writer.add_scalar(key, value, row["step"])


def gsm8k_test():
    """The official GSM8K test questions as one cookbook domain (1,318 of 1,319: `load_splits` wants one train row)."""
    from post_training_cookbook.datasets.registry import DATASETS
    from post_training_cookbook.mopd.domains import Domain

    return Domain(name="gsm8k_test", dataset=replace(DATASETS["gsm8k"], hf_split="test"), num_train=1, num_test=1318)


def evaluate(job: Job, resource, model: str, models: dict, domains, sample_tokens: int) -> dict:
    """Greedy accuracy of the base model and of training checkpoints, with the cookbook's own evaluation."""
    from post_training_cookbook.codecs import get_codec
    from post_training_cookbook.mopd.evaluate import evaluate_test_splits

    return evaluate_test_splits(resource, models, domains, get_codec(model, enable_thinking=False),
                                lora_config={"rank": RANK["lora_rank"], "alpha": RANK["lora_alpha"]}, out_dir=job.dir / "eval",
                                max_prompt_length=1024, max_model_length=4096, max_sample_tokens=sample_tokens)


def last_checkpoint(run_dir) -> str:
    from post_training_cookbook.run_artifacts import latest_checkpoint_ref

    return latest_checkpoint_ref(pathlib.Path(run_dir), kind="training")


# ---- the recipes -----------------------------------------------------------------------------------------------------
def run_grpo(args) -> None:
    from post_training_cookbook.grpo.train import train_single_turn

    job = Job(args, "grpo", f"{args.loss}_n{args.sync_every}_s{args.seed}")
    config = changed(recipe("grpo/gsm8k.py").config, {**OVERRIDES["grpo"], **LOSSES[args.loss]}, args.set)
    if "num_steps" in args.set and "training_checkpoint_interval" not in args.set:
        config = replace(config, training_checkpoint_interval=config.num_steps)
    model = config.model
    with job.resource(model) as resource:
        config = replace(config, model=None, model_resources_id=resource.model_resources_id, run_dir=str(job.dir / "train"))
        train_single_turn(config)
        models = {"trained": last_checkpoint(job.dir / "train")}
        if args.eval_base:
            models["base"] = None
        job.finish(recipe="recipes/grpo/gsm8k.py", loss=args.loss, sync_every=args.sync_every, model=model,
                   eval=evaluate(job, resource, model, models, [gsm8k_test()], 768))


def run_probe(args) -> None:
    """How often does a group carry no signal? 64 answers of the model to each of 200 training questions."""
    from post_training_cookbook.codecs import get_codec
    from post_training_cookbook.datasets.registry import DATASETS, build_prompt_example, load_grpo_dataset
    from post_training_cookbook.samples import make_prompt

    job = Job(args, "probe", f"s{args.seed}")
    model = args.set.get("model", STUDENT)
    codec, domain = get_codec(model, enable_thinking=False), DATASETS["gsm8k"]
    rows, _ = load_grpo_dataset(domain, 200)
    examples = [build_prompt_example(r, domain, codec, max_prompt_length=768, max_model_length=1536) for r in rows]
    right: dict[str, list[int]] = {}
    with job.resource(model) as resource, resource.create_session() as session:
        for temperature in (0.5, 0.7, 1.0):
            results = session.generator.sample_batch([make_prompt(e.prompt_tokens) for e in examples], 64,
                                                     {"max_tokens": 768, "temperature": temperature})
            right[str(temperature)] = [sum(domain.compute_reward(codec.decode(s.tokens), e.target) > 0.5 for s in r.sequences)
                                       for r, e in zip(results, examples)]
        job.finish(recipe="our probe", model=model, samples=64, right=right)


def run_sft_then_grpo(args) -> None:
    """Arm "sft": SFT on the GSM8K solutions, then GRPO from its weights. Arm "base": the same GRPO from the base model."""
    from post_training_cookbook.grpo.train import train_single_turn
    from post_training_cookbook.sft.train import train as train_sft

    job = Job(args, "sft_then_grpo", f"s{args.seed}")
    source = recipe("sft_then_grpo.py")
    sft = changed(source.sft_config, OVERRIDES["sft_phase"], {})
    grpo = changed(source.grpo_config, OVERRIDES["grpo_phase"], args.set)
    grpo = replace(grpo, training_checkpoint_interval=grpo.num_steps)
    model = grpo.model
    with job.resource(model) as resource:
        attach = dict(model=None, model_resources_id=resource.model_resources_id)
        train_sft(replace(sft, run_dir=str(job.dir / "sft"), **attach), to_messages=source.gsm8k_messages)
        handoff = last_checkpoint(job.dir / "sft")
        train_single_turn(replace(grpo, run_dir=str(job.dir / "grpo_from_sft"), resume_from_checkpoint_id=handoff,
                                  load_optimizer=False, **attach))
        train_single_turn(replace(grpo, run_dir=str(job.dir / "grpo_from_base"), **attach))
        models = {"base": None, "sft": handoff, "grpo_from_sft": last_checkpoint(job.dir / "grpo_from_sft"),
                  "grpo_from_base": last_checkpoint(job.dir / "grpo_from_base")}
        job.finish(recipe="recipes/sft_then_grpo.py", model=model,
                   eval=evaluate(job, resource, model, models, [gsm8k_test()], 768))


def run_dpo(args) -> None:
    from post_training_cookbook.dpo.train import train

    job = Job(args, "dpo", f"s{args.seed}")
    config = changed(recipe("dpo/helpsteer3.py").config, OVERRIDES["dpo"], args.set)
    with job.resource(config.model, generator=False) as resource:
        train(replace(config, model=None, model_resources_id=resource.model_resources_id, run_dir=str(job.dir / "train")))
        job.finish(recipe="recipes/dpo/helpsteer3.py", model=config.model)


def run_sft(args) -> None:
    from post_training_cookbook.sft.train import train

    job = Job(args, "sft", f"s{args.seed}")
    config = changed(recipe("sft/no_robots.py").config, OVERRIDES["sft"], args.set)
    with job.resource(config.model, generator=False) as resource:
        train(replace(config, model=None, model_resources_id=resource.model_resources_id, run_dir=str(job.dir / "train")))
        job.finish(recipe="recipes/sft/no_robots.py", model=config.model)


def tool_env():
    """The tool game of the cookbook. A tool call with a missing or wrong argument gets an error text as its answer.

    The tools of the cookbook read `arguments["key"]` without a check. A small model sometimes leaves an argument out,
    and the KeyError then ends the whole training run. An unknown tool already gets an error text; this does the same.
    """
    from post_training_cookbook.envs.base import ToolResult
    from post_training_cookbook.envs.tool_use_game import ToolUseGameEnv

    class Checked:
        def __init__(self, tool) -> None:
            self.tool = tool

        def __getattr__(self, name):
            return getattr(self.tool, name)

        async def execute(self, arguments: str):
            try:
                return await self.tool.execute(arguments)
            except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as exc:
                return ToolResult(content=f"{self.tool.name}_error: wrong arguments ({type(exc).__name__}: {exc})")

    class CheckedToolUseGameEnv(ToolUseGameEnv):
        async def reset(self, task):
            messages = await super().reset(task)
            self._tools = {name: Checked(tool) for name, tool in self._tools.items()}
            return messages

    return CheckedToolUseGameEnv()


def run_tools(args) -> None:
    from post_training_cookbook.envs.tool_use_game import TOOL_USE_GAME_TASKS
    from post_training_cookbook.grpo.train import train_multi_turn

    job = Job(args, "tools", f"{args.mode}_s{args.seed}")
    name = {"sync": "tool_use_game.py", "async": "tool_use_game_async.py"}[args.mode]
    config = changed(recipe("grpo/" + name).config, {**OVERRIDES["tools"], "num_generator_replicas": 1}, args.set)
    tasks = list(TOOL_USE_GAME_TASKS)
    with job.resource(config.model) as resource:
        train_multi_turn(replace(config, model=None, model_resources_id=resource.model_resources_id,
                                 run_dir=str(job.dir / "train")),
                         tasks=tasks, env_factory=lambda task: tool_env(), val_tasks=tasks)
        job.finish(recipe="recipes/grpo/" + name, model=config.model, mode=args.mode, tasks=len(tasks))


def run_mopd(args) -> None:
    """Three GRPO experts, one student that distills them, and every model on every test split."""
    from post_training_cookbook.mopd.experts import expert_configs, train_experts
    from post_training_cookbook.mopd.train import train

    job = Job(args, "mopd", f"s{args.seed}")
    source = recipe("mopd/math_ifeval_game24.py")
    expert = changed(source.expert, OVERRIDES["expert"], args.set)
    steps = expert.num_steps
    with job.resource(expert.model) as resource:
        rid = resource.model_resources_id
        configs = expert_configs(source.DOMAINS, expert, model_resources_id=rid, run_prefix="mopd", runs_root=job.dir)
        experts = train_experts(configs)
        if failed := {n: e.error for n, e in experts.items() if e.error or not e.training_checkpoint_id}:
            raise SystemExit(f"expert runs failed: {failed}")
        teachers = {name: run.training_checkpoint_id for name, run in experts.items()}
        student = replace(source.student_config(rid, teachers), num_steps=steps, run_dir=str(job.dir / "student"),
                          learning_rate=expert.learning_rate, wandb_project=None, wandb_group=None, wandb_run_name=None)
        result = train(student, source.DOMAINS)
        models = {"base": None, **{f"expert_{n}": c for n, c in teachers.items()}, "student": result.training_checkpoint_id}
        job.finish(recipe="recipes/mopd/math_ifeval_game24.py", model=expert.model,
                   eval=evaluate(job, resource, expert.model, models, source.DOMAINS, expert.max_sample_tokens))


def parse_set(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, _, raw = item.partition("=")
        try:
            out[key] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            out[key] = raw
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recipe", choices=["grpo", "sft_then_grpo", "dpo", "sft", "tools", "mopd", "probe"])
    ap.add_argument("--seed", type=int, default=0, help="LoRA initialization and sampling")
    ap.add_argument("--loss", choices=sorted(LOSSES), default="grpo", help="policy loss of `grpo`")
    ap.add_argument("--sync-every", type=int, default=1, help="publish the weights to the generator every n-th step")
    ap.add_argument("--mode", choices=["sync", "async"], default="sync", help="collection mode of `tools`")
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE", help="more fields of the recipe config")
    ap.add_argument("--group", help="run group (default: the recipe)")
    ap.add_argument("--name", help="run name")
    ap.add_argument("--eval-base", action="store_true", help="`grpo`: evaluate the base model too")
    ap.add_argument("--engine-memory", type=float, default=0.30, help="share of the GPU memory for vLLM")
    args = ap.parse_args()
    args.set = parse_set(args.set)
    pins.patch_datasets()
    globals()["run_" + args.recipe](args)


if __name__ == "__main__":
    main()
