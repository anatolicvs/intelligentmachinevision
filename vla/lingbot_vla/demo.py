"""Demo of the lesson: one call of the small model in NumPy, a closed-loop episode, and the numbers of the real model.

Needs only NumPy and SciPy, and the files in results/:

    python -m vla.lingbot_vla.demo
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from vla.lingbot_vla import mechanisms as mech
from vla.lingbot_vla import tiny_numpy
from vla.lingbot_vla import toy_task as T

RESULTS = pathlib.Path(__file__).resolve().parent / "results"


def small_model() -> None:
    model = tiny_numpy.TinyNumpy(RESULTS / "tiny_lingbot_base.npz")
    scenes = T.make_scenes(1, np.random.default_rng(1003))
    words = " ".join(T.sentence(int(scenes.arm[0]), int(scenes.color[0]), int(scenes.template[0])))
    batch = T.batch_at(scenes, T.episodes(scenes), np.zeros(1, dtype=int))
    noise = np.random.default_rng(0).normal(size=(1, T.HORIZON, T.MAX_DIM))
    print(f"instruction: {words}")
    print(f"prefix tokens: {model.prefix_length(batch)} (3 x {model.tokens_per_view} image + {T.MAX_PROMPT} text), "
          f"suffix tokens: {1 + T.HORIZON}")
    for steps in (1, 2, 10):
        chunk = model.act(batch, noise, steps)
        err = T.open_loop(chunk, batch["actions"], batch["joint_mask"][0:1])["mae"]
        print(f"  {steps:2d} steps: open-loop error {err:.4f}")
    arm = int(scenes.arm[0])
    hands, _ = T.from_vector(model.act(batch, noise, 10)[0])
    expert, _ = T.from_vector(batch["actions"][0])
    print(f"  bell top {np.round(scenes.goal()[0], 3)}; after the first chunk of {T.HORIZON} steps the hand is at "
          f"{np.round(hands[-1, arm], 3)}, the expert at {np.round(expert[-1, arm], 3)}")

    def policy(b):
        return model.act(b, np.random.default_rng(1).normal(size=(len(b["state"]), T.HORIZON, T.MAX_DIM)), 10)
    many = T.make_scenes(50, np.random.default_rng(77))
    for k in (2, 12):
        r = T.rollout(policy, many, k)
        print(f"  closed loop, {k:2d} actions per call, 50 scenes: success {r['success_rate']:.2f}, "
              f"{r['calls']} calls")


def real_model() -> None:
    path = RESULTS / "real_model.json"
    if not path.exists():
        print("results/real_model.json is missing: run slurms/lingbot_vla_lesson.sh")
        return
    r = json.loads(path.read_text())
    one, exp = r["one_call"], r["experiments"]
    print(f"real model: job {r['job']}, {r['gpu']}, {r['structure']['parameters_total']:,} weights")
    print(f"  tokens: prefix {one['tokens']['prefix']} ({one['tokens']['prefix_real']} real), suffix "
          f"{one['tokens']['suffix']}; layout of mechanisms.py: {mech.sequence_layout()['prefix']}")
    t = one["timing"]
    print(f"  one call {t['sample_actions_10_steps_s']:.3f} s = prefix {t['prefix_pass_s']:.3f} s "
          f"+ 10 x {t['one_suffix_step_s']:.4f} s")
    print(f"  open-loop error: model {exp['model_10_steps']['mae']:.4f}, hold the state "
          f"{exp['baseline_hold_state']['mae']:.4f}, empty prompt {exp['prompt']['empty']['mae']:.4f}, "
          f"top camera only {exp['cameras']['top_only']['mae']:.4f}")


if __name__ == "__main__":
    small_model()
    real_model()
