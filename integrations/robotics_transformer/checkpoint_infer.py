"""Run one released RT-1 checkpoint on defined observations and record what it does (ours).

The policy is the tf_agents SavedModel in third_party/robotics_transformer/trained_checkpoints/NAME.
Each episode starts from the initial policy state. Per step the script records the 6 action arrays, the 11 action
tokens in the policy state, and the step time. Checks:

  determinism       the same episode a second time gives the same actions and tokens, bit for bit
  bounds            every action value lies inside the bounds of the action spec
  token parity      our NumPy detokenize (vla/vla_lab/rt_action_tokens.py, mode "graph") of the 11 tokens
                    equals the action of the checkpoint, bit for bit. It also confirms the token order.
  open source       (option --open-source) the upstream SequenceAgent with the training checkpoint ckpt-N gives the
                    same actions as the SavedModel

Observations:
  zeros       every observation field 0, empty instruction. The policy then sees a black image.
  noise       a new random uint8 image for each step (seed 0) and one random 512-number embedding with L2 norm 1,
              the norm of a Universal Sentence Encoder embedding.
  noise_wide  the same images, and an embedding uniform in [-1, 1] (L2 norm about 13). This input is far outside
              the training data: its large activations make the open-source code and the SavedModel disagree.
  frames      (option --frames FILE.npz) real camera frames, with the sentence embedding of --embedding FILE.npy.
              Frames of another size than 256 x 320 get the resize of the OXE RT-1-X colab (cell index 10, function
              resize): tf.image.resize_with_pad, then a cast to uint8. The aspect ratio stays; black bars fill the sides.

Run in the RT-1 environment of install_env.sh, from the repository root:
  "$RT1_HOME/venv/bin/python" integrations/robotics_transformer/checkpoint_infer.py --checkpoint rt1main \
      --out integrations/robotics_transformer/results/infer_rt1main.json --open-source
The JSON file holds no absolute path and no host name.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ inside the upstream submodule
T0 = time.perf_counter()
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import tf_agents  # noqa: E402
from tf_agents.policies import py_tf_eager_policy  # noqa: E402
from tf_agents.specs import tensor_spec  # noqa: E402
from tf_agents.trajectories import time_step as ts  # noqa: E402

T_IMPORT = time.perf_counter() - T0
REPO = Path(__file__).resolve().parents[2]
SUBMODULE = REPO / "third_party" / "robotics_transformer"
sys.path.insert(0, str(REPO / "vla"))
from vla_lab import rt_action_tokens as rt  # noqa: E402

WINDOW = 6  # policy_specs.pbtxt: the state holds 6 steps
RT1_IMAGE_HW = (256, 320)  # policy_specs.pbtxt:78-97
# configs/transformer_mixin.gin:10-21. crop_size=236 is the TransformerNetwork default (transformer_network.py:48): the
# gin macro %CROP_SIZE (gin:19) has no definition. crop_size has no effect: the network passes pad_then_crop=True
# (transformer_network.py:577), and with it only training pads and crops (preprocessors.py:58-88).
GIN = dict(num_layers=8, layer_size=128, num_heads=8, feed_forward_size=512, dropout_rate=0.1,
           vocab_size=256, token_embedding_size=512, use_token_learner=True, crop_size=236)
OXE_COLAB_RESIZE = ("tf.image.resize_with_pad(target_height=256, target_width=320), then tf.cast to uint8: function "
                    "resize of the OXE RT-1-X colab, cell index 10")


def resize_like_oxe_colab(images: np.ndarray) -> np.ndarray:
    """[N, H, W, 3] uint8 -> [N, 256, 320, 3] uint8 like the OXE RT-1-X colab. 256 x 320 images stay as they are."""
    if tuple(images.shape[1:3]) == RT1_IMAGE_HW:
        return images
    padded = tf.image.resize_with_pad(images, target_height=RT1_IMAGE_HW[0], target_width=RT1_IMAGE_HW[1])
    return tf.cast(padded, tf.uint8).numpy()


def noise_embedding(kind: str) -> np.ndarray:
    """noise: a random direction with L2 norm 1, like a Universal Sentence Encoder embedding.
    noise_wide: uniform in [-1, 1], L2 norm about 13: far outside the training inputs of the FiLM layers."""
    if kind == "noise":
        e = np.random.default_rng(1).normal(size=(512,))
        return (e / np.linalg.norm(e)).astype(np.float32)
    return np.random.default_rng(2).uniform(-1, 1, size=(512,)).astype(np.float32)


def observation_list(obs_spec, kind: str, steps: int, frames=None, embedding=None, instruction: str = ""):
    """One observation dict (no batch axis) for each step, matching the observation spec of the policy."""
    rng = np.random.default_rng(0)  # the images of noise and noise_wide are the same
    if kind in ("noise", "noise_wide"):
        embedding = noise_embedding(kind)
    out = []
    for step in range(steps):
        obs = {}
        for name, spec in obs_spec.items():
            dtype = tf.as_dtype(spec.dtype)
            if dtype == tf.string:
                obs[name] = np.array(instruction.encode(), dtype=object)
            elif name == "image" and kind in ("noise", "noise_wide"):
                obs[name] = rng.integers(0, 256, size=spec.shape, dtype=np.uint8)
            elif name == "image" and kind == "frames":
                obs[name] = frames[step]
            elif name == "natural_language_embedding" and kind != "zeros":
                obs[name] = embedding.astype(np.float32).reshape(spec.shape)
            else:
                obs[name] = np.zeros(spec.shape, dtype=dtype.as_numpy_dtype)
        out.append(obs)
    return out


def flat_specs(nest, prefix: str = "") -> dict:
    """A flat {path: {shape, dtype, bounds}} view of a nested spec."""
    out = {}
    if isinstance(nest, dict):
        for key in sorted(nest):
            out.update(flat_specs(nest[key], f"{prefix}{key}/"))
    else:
        entry = {"shape": list(nest.shape), "dtype": tf.as_dtype(nest.dtype).name}
        for bound in ("minimum", "maximum"):
            if hasattr(nest, bound):
                entry[bound] = np.asarray(getattr(nest, bound)).tolist()
        out[prefix.rstrip("/") or "."] = entry
    return out


def run_savedmodel_episode(policy, observations):
    """Actions, 11 newest tokens and step times for one episode from the initial state."""
    state = policy.get_initial_state(batch_size=1)
    actions, tokens, seconds = [], [], []
    for step, obs in enumerate(observations):
        t0 = time.perf_counter()
        out = policy.action(ts.transition(obs, reward=np.zeros((), dtype=np.float32)), state)
        seconds.append(time.perf_counter() - t0)
        state = out.state
        actions.append({k: np.asarray(v) for k, v in out.action.items()})
        # The newest tokens are in row min(step, 5): the window fills, then shifts (policy_specs.pbtxt:502-520).
        tokens.append(np.asarray(state["action_tokens"]).reshape(-1, WINDOW, 11)[0, min(step, WINDOW - 1)])
    return actions, tokens, seconds


def run_open_source_episode(policy, observations):
    """The same episode with the upstream TransformerNetwork inside tf.function (batch size 1), with its logits."""
    network = policy._actor_network  # pylint: disable=protected-access

    @tf.function
    def step_fn(time_step, state):
        out = policy.action(time_step, state)
        # transformer_network.py:337-341: the logits of the 11 passes, [b, 11, 256]
        return out, network.get_aux_info()["action_predictions_logits"]

    state = policy.get_initial_state(1)
    actions, tokens, logits, seconds = [], [], [], []
    for step, obs in enumerate(observations):
        batched = {k: tf.constant(np.asarray(v)[None]) for k, v in obs.items()}
        t0 = time.perf_counter()
        out, step_logits = step_fn(ts.transition(batched, reward=tf.zeros([1], tf.float32)), state)
        seconds.append(time.perf_counter() - t0)
        state = out.state
        actions.append({k: np.asarray(v)[0] for k, v in out.action.items()})
        tokens.append(np.asarray(state["action_tokens"])[0, min(step, WINDOW - 1), :, 0, 0])
        logits.append(np.asarray(step_logits)[0])
    return actions, tokens, logits, seconds


def near_tie_report(os_logits, os_tokens, sm_tokens) -> list[dict]:
    """For each step: the smallest gap between the best and the second-best logit of the 11 open-source tokens, and,
    where a token differs from the SavedModel, the gap there and whether the SavedModel took the second-best token."""
    rows = []
    for step, (lg, ot, st) in enumerate(zip(os_logits, os_tokens, sm_tokens)):
        order = np.argsort(-lg, axis=-1, kind="stable")
        pos = np.arange(lg.shape[0])
        gap = lg[pos, order[:, 0]] - lg[pos, order[:, 1]]
        differ = np.where(ot != st)[0]
        rows.append({"step": step, "min_top2_logit_gap": round(float(gap.min()), 4),
                     "max_abs_logit": round(float(np.abs(lg).max()), 2),
                     "positions_that_differ": [rt_position(int(p)) for p in differ],
                     "top2_logit_gap_where_different": [round(float(gap[p]), 4) for p in differ],
                     "savedmodel_token_is_open_source_second_best": [bool(st[p] == order[p, 1]) for p in differ],
                     "tokens_open_source_vs_savedmodel": [[int(ot[p]), int(st[p])] for p in differ]})
    return rows


def rt_position(p: int) -> str:
    """Name of token position p in RT1_ACTION_ORDER, for example world_vector[2]."""
    i = 0
    for name in rt.RT1_ACTION_ORDER:
        size, low, _ = rt.RT1_ACTION_SPEC[name]
        n = 1 if low is None else size
        if p < i + n:
            return name if n == 1 else f"{name}[{p - i}]"
        i += n
    raise ValueError(p)


def build_open_source(specs, ckpt_prefix: str, first_obs):
    """Upstream SequenceAgent + TransformerNetwork with the gin values, restored from the training checkpoint."""
    from robotics_transformer import sequence_agent, transformer_network

    data_spec = specs["collect_data_spec"]
    time_step_spec = ts.time_step_spec(observation_spec=data_spec.observation)
    net = functools.partial(transformer_network.TransformerNetwork, action_order=list(rt.RT1_ACTION_ORDER), **GIN)
    agent = sequence_agent.SequenceAgent(
        time_step_spec=time_step_spec, action_spec=data_spec.action, actor_network=net,
        actor_optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        train_step_counter=tf.Variable(0, dtype=tf.int64), time_sequence_length=WINDOW)
    policy = agent.policy
    batched = {k: tf.constant(np.asarray(v)[None]) for k, v in first_obs.items()}
    policy.action(ts.transition(batched, reward=tf.zeros([1], tf.float32)), policy.get_initial_state(1))  # build
    status = tf.train.Checkpoint(agent=agent).read(ckpt_prefix)
    info = {"network_variables": len(agent._actor_network.variables)}  # pylint: disable=protected-access
    for check in ("assert_existing_objects_matched", "assert_consumed"):
        try:
            getattr(status, check)()
            info[check] = "ok"
        except AssertionError as err:
            info[check] = "fail: " + str(err).splitlines()[0][:160]
    status.expect_partial()
    return policy, info


def equal_episodes(a_actions, a_tokens, b_actions, b_tokens) -> dict:
    same_actions = all(np.array_equal(x[k], y[k]) for x, y in zip(a_actions, b_actions) for k in x)
    same_tokens = all(np.array_equal(x, y) for x, y in zip(a_tokens, b_tokens))
    max_diff = max(float(np.max(np.abs(x[k].astype(np.float64) - y[k]))) for x, y in zip(a_actions, b_actions) for k in x)
    return {"actions_equal": bool(same_actions), "tokens_equal": bool(same_tokens), "max_abs_action_diff": max_diff}


def token_parity(actions, tokens) -> dict:
    """Our detokenize of the newest tokens against the checkpoint action, for both arithmetic modes."""
    result = {}
    for mode in rt.MODES:
        mismatched, max_diff = 0, 0.0
        for action, row in zip(actions, tokens):
            ours = rt.rt1_detokenize(row, mode=mode)
            for name in rt.RT1_ACTION_ORDER:
                theirs = action[name].reshape(ours[name].shape)
                mismatched += int(np.sum(ours[name].view(np.int32) != theirs.view(np.int32)))
                max_diff = max(max_diff, float(np.max(np.abs(ours[name].astype(np.float64) - theirs))))
        result[mode] = {"values_not_bit_equal": mismatched, "max_abs_diff": max_diff}
    result["values_per_step"] = sum(s for s, _, _ in rt.RT1_ACTION_SPEC.values())
    result["bit_equal_in_graph_mode"] = result["graph"]["values_not_bit_equal"] == 0
    return result


def bounds_check(actions, action_spec) -> bool:
    for action in actions:
        for key, spec in action_spec.items():
            v = action[key]
            if not (np.all(v >= spec.minimum) and np.all(v <= spec.maximum)):
                return False
    return True


def cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo") as f:
            return next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), None)
    except OSError:
        return None


def timing(seconds) -> dict:
    rest = seconds[1:]
    return {"first_step_incl_trace": round(seconds[0], 3), "steps_after_first": len(rest),
            "mean": round(statistics.mean(rest), 4), "median": round(statistics.median(rest), 4),
            "min": round(min(rest), 4), "max": round(max(rest), 4)}


def episode_record(actions, tokens) -> list[dict]:
    return [{"step": i, "tokens": t.tolist(), "action": {k: v.reshape(-1).tolist() for k, v in sorted(a.items())}}
            for i, (a, t) in enumerate(zip(actions, tokens))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", default="rt1main", choices=["rt1main", "rt1simreal", "rt1multirobot"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=8, help="steps per episode (default 8: the window of 6 fills and shifts)")
    ap.add_argument("--kinds", default="zeros,noise,noise_wide", help="comma list of zeros, noise, noise_wide")
    ap.add_argument("--frames", type=Path, help=".npz with images [N, H, W, 3] uint8 (oxe_frames.py frames); "
                    "other sizes than 256 x 320 get the resize of the OXE RT-1-X colab")
    ap.add_argument("--embedding", type=Path, help=".npy with the 512-number sentence embedding for --frames")
    ap.add_argument("--instruction", default="", help="instruction text for --frames")
    ap.add_argument("--open-source", action="store_true", help="also restore ckpt-N into the upstream code and compare")
    args = ap.parse_args()

    folder = SUBMODULE / "trained_checkpoints" / args.checkpoint
    load_avg = os.getloadavg()[0]
    t0 = time.perf_counter()
    policy = py_tf_eager_policy.SavedModelPyTFEagerPolicy(model_path=str(folder), load_specs_from_pbtxt=True,
                                                           use_tf_function=True)
    t_load = time.perf_counter() - t0
    obs_spec = policy.time_step_spec.observation
    result = {
        "checkpoint": args.checkpoint,
        "checkpoint_dir": str(folder.relative_to(REPO)),
        "loader": "tf_agents SavedModelPyTFEagerPolicy(load_specs_from_pbtxt=True, use_tf_function=True)",
        "time_step": "ts.transition (step type MID) for every step, as in the OXE RT-1-X colab",
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                     "tf_agents": tf_agents.__version__, "numpy": np.__version__},
        "devices": sorted({d.device_type for d in tf.config.list_logical_devices()}),
        "cpu_count": os.cpu_count(),
        "cpus_usable": len(os.sched_getaffinity(0)),
        "cpu_model": cpu_model(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "token_order": list(rt.RT1_ACTION_ORDER),
        "observation_spec": flat_specs(obs_spec),
        "action_spec": flat_specs(policy.action_spec),
        "policy_state_spec": flat_specs(policy.policy_state_spec),
        "timing_s": {"import": round(T_IMPORT, 2), "load": round(t_load, 2)},
        "load_avg_1min_at_start": round(load_avg, 1),
        "runs": {},
    }
    kinds = [k for k in args.kinds.split(",") if k]
    frames = embedding = None
    if args.frames:
        data = np.load(args.frames, allow_pickle=False)
        source = data["images"]  # NpzFile reads the array again at each access
        frames = resize_like_oxe_colab(source)
        embedding = np.load(args.embedding)
        kinds.append("frames")
        result["frames"] = {"file": args.frames.name, "source_shape": list(source.shape), "shape": list(frames.shape),
                            "resize": "none" if frames is source else OXE_COLAB_RESIZE,
                            "embedding_file": args.embedding.name, "instruction": args.instruction,
                            **{k: data[k].tolist() for k in data.files if k != "images"}}
    os_policy = os_info = os_error = None
    for kind in kinds:
        steps = len(frames) if kind == "frames" else args.steps
        observations = observation_list(obs_spec, kind, steps, frames, embedding, args.instruction)
        a1, t1, s1 = run_savedmodel_episode(policy, observations)
        a2, t2, s2 = run_savedmodel_episode(policy, observations)
        run = {
            "steps": steps,
            "embedding_l2_norm": round(float(np.linalg.norm(observations[0]["natural_language_embedding"])), 4),
            "determinism_second_episode": equal_episodes(a1, t1, a2, t2),
            "actions_inside_spec_bounds": bounds_check(a1, policy.action_spec),
            "token_parity": token_parity(a1, t1),
            "timing_s": timing(s1 + s2),
            "mode_tokens": [int(t[0]) for t in t1],
            "episode": episode_record(a1, t1),
        }
        result["runs"][kind] = run
        print(f"[rt1_infer] {args.checkpoint} {kind}: determinism {run['determinism_second_episode']}, "
              f"bounds {run['actions_inside_spec_bounds']}, token parity graph "
              f"{run['token_parity']['graph']['values_not_bit_equal']} / eager "
              f"{run['token_parity']['eager']['values_not_bit_equal']} values differ, "
              f"step median {run['timing_s']['median']} s", flush=True)
        if args.open_source:
            prefix = next(folder.glob("ckpt-*.index")).with_suffix("")
            entry = {"training_checkpoint": prefix.name}
            try:
                if os_policy is None and os_error is None:
                    t0 = time.perf_counter()
                    try:
                        os_policy, os_info = build_open_source(
                            tensor_spec.from_pbtxt_file(str(folder / "policy_specs.pbtxt")), str(prefix), observations[0])
                        os_info["build_and_restore_s"] = round(time.perf_counter() - t0, 1)
                    except Exception as err:  # noqa: BLE001
                        os_error = f"{type(err).__name__}: {str(err).splitlines()[0][:200]}"
                if os_error is not None:
                    raise RuntimeError(os_error)
                entry.update(os_info)
                oa, ot, ologits, osec = run_open_source_episode(os_policy, observations)
                cmp_rows = []
                for i, (x, y, tx, ty) in enumerate(zip(oa, a1, ot, t1)):
                    diff = max(float(np.max(np.abs(x[k].astype(np.float64) - y[k].reshape(x[k].shape)))) for k in y)
                    cmp_rows.append({"step": i, "max_abs_action_diff": diff, "newest_tokens_equal": bool(np.array_equal(tx, ty))})
                ties = near_tie_report(ologits, ot, t1)
                equal_steps = [r for r, c in zip(ties, cmp_rows) if c["newest_tokens_equal"]]
                gaps_where_different = [g for r in ties for g in r["top2_logit_gap_where_different"]]
                entry.update(per_step=cmp_rows, near_ties=ties, timing_s=timing(osec),
                             max_abs_action_diff=max(r["max_abs_action_diff"] for r in cmp_rows),
                             steps_with_equal_tokens=sum(r["newest_tokens_equal"] for r in cmp_rows),
                             smallest_top2_gap_on_equal_steps=min((r["min_top2_logit_gap"] for r in equal_steps), default=None),
                             largest_top2_gap_where_different=max(gaps_where_different, default=None))
            except Exception as err:  # noqa: BLE001 - a broken checkpoint is a result, not a crash
                entry["error"] = os_error or f"{type(err).__name__}: {str(err).splitlines()[0][:200]}"
            run["open_source_vs_savedmodel"] = entry
            print(f"[rt1_infer] {args.checkpoint} open source: "
                  f"{ {k: v for k, v in entry.items() if k not in ('per_step', 'near_ties', 'timing_s')} }", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[rt1_infer] wrote {args.out.name}: load {result['timing_s']['load']} s", flush=True)


if __name__ == "__main__":
    main()
