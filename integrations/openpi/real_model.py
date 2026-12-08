"""The real openpi model, opened up: one call in its steps, then experiments with the weights.

Run it on a GPU node with the Python environment of openpi (slurms/openpi_lesson.sh does this):

    python -m integrations.openpi.real_model --checkpoint DIR --dataset DIR --out integrations/openpi/results/real_model.json

The tool loads one openpi checkpoint (default config: pi05_libero) and real frames of the LIBERO
demonstrations in LeRobot format. It never writes its own model code for the large model: each step
calls a method of the upstream class `openpi.models.pi0.Pi0` (embed_prefix, embed_suffix,
PaliGemma.llm, action_out_proj). It then proves that the steps give the same chunk as the upstream
`sample_actions`, and the same loss as the upstream `compute_loss`.

The functions above the line "the model" need NumPy only. The tests use them without openpi.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import time

import numpy as np

STEP_COUNTS = (1, 2, 3, 5, 10, 20, 50)
TIMES = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.999)
REAL_DIMS = 7  # LIBERO: 6 numbers for the gripper pose change and 1 for the gripper
PATCH = 14  # SigLIP So400m/14: one token for each 14 x 14 pixel patch


# ----------------------------------------------------------------------------------------- data (NumPy)


def read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pick_frames(episodes: list[dict], count: int, horizon: int, seed: int) -> list[tuple[int, int]]:
    """`count` (episode, frame) pairs, one frame for each chosen episode, with a full action chunk after it."""
    rng = np.random.default_rng(seed)
    long_enough = [e for e in episodes if e["length"] > 3 * horizon]
    chosen = sorted(rng.choice(len(long_enough), size=min(count, len(long_enough)), replace=False).tolist())
    picks = []
    for i in chosen:
        episode = long_enough[i]
        frame = int(rng.integers(horizon, episode["length"] - horizon))
        picks.append((int(episode["episode_index"]), frame))
    return picks


def decode_image(cell) -> np.ndarray:
    """A LeRobot image cell (PNG bytes) as an array uint8 [H, W, 3]."""
    import io

    from PIL import Image

    data = cell["bytes"] if isinstance(cell, dict) else cell
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def load_frame(root: pathlib.Path, episode: int, frame: int, horizon: int) -> dict:
    """One frame of the dataset with the `horizon` actions that the human gave from this frame on."""
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text())
    tasks = {t["task_index"]: t["task"] for t in read_jsonl(root / "meta" / "tasks.jsonl")}
    path = root / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
    table = pq.read_table(path, columns=["image", "wrist_image", "state", "actions", "task_index"])
    row = table.slice(frame, 1).to_pylist()[0]
    actions = np.asarray(table.column("actions").slice(frame, horizon).to_pylist(), dtype=np.float32)
    return {
        "image": decode_image(row["image"]),
        "wrist_image": decode_image(row["wrist_image"]),
        "state": np.asarray(row["state"], dtype=np.float32),
        "actions": actions,
        "prompt": tasks[row["task_index"]],
        "episode": episode,
        "frame": frame,
        "length": table.num_rows,
    }


# ----------------------------------------------------------------------------------------- structure (NumPy)


def token_segments(image_keys, image_valid, prompt_len, prompt_valid, state_token, horizon, image_tokens=256):
    """The parts of the token sequence, in order. Each part: name, expert, start, end, valid tokens."""
    parts = []
    start = 0
    for key in image_keys:
        valid = image_tokens if image_valid[key] else 0
        parts.append({"name": key, "expert": "VLM", "start": start, "end": start + image_tokens, "valid": valid})
        start += image_tokens
    parts.append({"name": "prompt", "expert": "VLM", "start": start, "end": start + prompt_len, "valid": prompt_valid})
    start += prompt_len
    if state_token:
        parts.append({"name": "state", "expert": "action expert", "start": start, "end": start + 1, "valid": 1})
        start += 1
    parts.append({"name": "noisy actions", "expert": "action expert", "start": start, "end": start + horizon,
                  "valid": horizon})
    return parts


def attention_rule(input_mask: np.ndarray, ar_mask: np.ndarray) -> np.ndarray:
    """The rule of openpi `make_attn_mask` (models/pi0.py:19-44) in NumPy, for one sequence.

    Token i can read token j when block(j) <= block(i) and both are real tokens.
    block = cumulative sum of `ar_mask`: a True starts a new block that earlier tokens cannot read.
    """
    block = np.cumsum(np.asarray(ar_mask, dtype=np.int64))
    allowed = block[None, :] <= block[:, None]
    real = np.asarray(input_mask, dtype=bool)
    return allowed & real[None, :] & real[:, None]


def block_table(mask: np.ndarray, input_mask: np.ndarray, parts: list[dict]) -> list[list[float | None]]:
    """For each pair (reader part, read part): the share of allowed pairs among the real tokens."""
    real = np.asarray(input_mask, dtype=bool)
    table = []
    for reader in parts:
        rows = np.arange(reader["start"], reader["end"])[real[reader["start"]:reader["end"]]]
        line = []
        for read in parts:
            cols = np.arange(read["start"], read["end"])[real[read["start"]:read["end"]]]
            line.append(None if rows.size == 0 or cols.size == 0 else float(mask[np.ix_(rows, cols)].mean()))
        table.append(line)
    return table


def rms(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def spread(values) -> dict:
    v = np.asarray(list(values), dtype=np.float64)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)), "max": float(v.max()), "n": int(v.size)}


def group_of(path: str) -> str:
    """The part of the model that a parameter belongs to. openpi names the second expert with the ending `_1`."""
    names = path.split("/")
    if "img" in names:
        return "image encoder (SigLIP So400m/14)"
    if "llm" in names:
        if any(n.endswith("_1") for n in names):
            return "action expert (Gemma layout, width 1024)"
        if "embedder" in names:
            return "VLM token embedding (Gemma 2B)"
        return "VLM transformer (Gemma 2B)"
    return "action and time projections"


def count_parameters(flat: dict[str, tuple[int, ...]]) -> dict:
    groups: dict[str, int] = {}
    lora = 0
    for path, shape in flat.items():
        size = int(np.prod(shape)) if len(shape) else 1
        groups[group_of(path)] = groups.get(group_of(path), 0) + size
        if "lora" in path:
            lora += size
    return {"total": int(sum(groups.values())), "groups": groups, "lora": lora}


def flatten(tree, prefix="") -> dict:
    out = {}
    for key, value in tree.items():
        path = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten(value, path))
        else:
            out[path] = tuple(int(s) for s in value.shape)
    return out


def gpu_memory_mib() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                              f"--id={os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]}"],
                             capture_output=True, text=True, timeout=30).stdout
        return float(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def jax_memory_mib() -> dict | None:
    """Memory that the arrays of JAX use on the first GPU: now, and the largest value since the start.

    nvidia-smi shows more: it shows the pool that JAX took from the driver, and the pool does not shrink.
    """
    try:
        import jax

        stats = jax.local_devices()[0].memory_stats()
        return {"in_use_mib": stats["bytes_in_use"] / 2**20, "peak_mib": stats["peak_bytes_in_use"] / 2**20}
    except (ImportError, KeyError, TypeError, AttributeError, RuntimeError):
        return None


# ----------------------------------------------------------------------------------------- the model


class OpenedModel:
    """One loaded openpi policy and the pieces of one call as separate compiled functions."""

    def __init__(self, config_name: str, checkpoint: pathlib.Path):
        import einops
        import flax.nnx as nnx
        import jax
        import jax.numpy as jnp
        from openpi.models import model as _model
        from openpi.models import pi0 as _pi0
        from openpi.policies import policy_config
        from openpi.shared import nnx_utils
        from openpi.training import config as _config

        self.jax, self.jnp, self._model_lib = jax, jnp, _model
        self.config = _config.get_config(config_name)
        self.policy = policy_config.create_trained_policy(self.config, checkpoint)
        self.model = self.policy._model
        self.horizon = int(self.model.action_horizon)
        self.action_dim = int(self.model.action_dim)
        graphdef, self.state = nnx.split(self.model)
        horizon = self.horizon

        def embed_fn(state, obs):  # images and prompt -> prefix tokens (pi0.py:106-137)
            model = nnx.merge(graphdef, state)
            obs = _model.preprocess_observation(None, obs, train=False)
            return model.embed_prefix(obs)

        def prefix_fn(state, obs):  # the prefix pass that fills the cache (pi0.py:233-237)
            model = nnx.merge(graphdef, state)
            obs = _model.preprocess_observation(None, obs, train=False)
            tokens, mask, ar_mask = model.embed_prefix(obs)
            attn = _pi0.make_attn_mask(mask, ar_mask)
            positions = jnp.cumsum(mask, axis=1) - 1
            _, kv_cache = model.PaliGemma.llm([tokens, None], mask=attn, positions=positions)
            return mask, kv_cache

        def step_fn(state, obs, prefix_mask, kv_cache, x_t, t):  # one denoising step (pi0.py:239-269)
            model = nnx.merge(graphdef, state)
            obs = _model.preprocess_observation(None, obs, train=False)
            batch = x_t.shape[0]
            tokens, mask, ar_mask, cond = model.embed_suffix(obs, x_t, jnp.broadcast_to(t, batch))
            suffix_attn = _pi0.make_attn_mask(mask, ar_mask)
            prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=tokens.shape[1])
            full = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(mask, axis=-1) - 1
            (_, out), _ = model.PaliGemma.llm([None, tokens], mask=full, positions=positions, kv_cache=kv_cache,
                                              adarms_cond=[None, cond])
            return model.action_out_proj(out[:, -horizon:])

        def joint_fn(state, obs, actions, noise, t):  # the training pass with given noise and time (pi0.py:196-214)
            model = nnx.merge(graphdef, state)
            obs = _model.preprocess_observation(None, obs, train=False)
            t_wide = t[..., None, None]
            x_t = t_wide * noise + (1 - t_wide) * actions
            u_t = noise - actions
            p_tokens, p_mask, p_ar = model.embed_prefix(obs)
            s_tokens, s_mask, s_ar, cond = model.embed_suffix(obs, x_t, t)
            input_mask = jnp.concatenate([p_mask, s_mask], axis=1)
            ar_mask = jnp.concatenate([p_ar, s_ar], axis=0)
            attn = _pi0.make_attn_mask(input_mask, ar_mask)
            positions = jnp.cumsum(input_mask, axis=1) - 1
            (_, out), _ = model.PaliGemma.llm([p_tokens, s_tokens], mask=attn, positions=positions,
                                              adarms_cond=[None, cond])
            v_t = model.action_out_proj(out[:, -horizon:])
            return v_t, jnp.mean(jnp.square(v_t - u_t), axis=-1), input_mask, ar_mask

        self.embed = jax.jit(embed_fn)
        self.prefix = jax.jit(prefix_fn)
        self.step = jax.jit(step_fn)
        self.joint = jax.jit(joint_fn)
        self.sample_upstream = nnx_utils.module_jit(self.model.sample_actions)
        self.loss_upstream = nnx_utils.module_jit(self.model.compute_loss)

    # -- inputs and outputs through the upstream transforms

    def inputs(self, frame: dict, *, prompt: str | None = None, black=(), state=None, with_actions=False) -> dict:
        example = {
            "observation/image": frame["image"].copy(),
            "observation/wrist_image": frame["wrist_image"].copy(),
            "observation/state": (frame["state"] if state is None else state).copy(),
            "prompt": frame["prompt"] if prompt is None else prompt,
        }
        for camera in black:
            example[f"observation/{camera}"] = np.zeros_like(example[f"observation/{camera}"])
        if with_actions:
            example["actions"] = frame["actions"].copy()
        return self.policy._input_transform(example)

    def observation(self, inputs: dict):
        jnp = self.jnp
        batched = self.jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...],
                                    {k: v for k, v in inputs.items() if k != "actions"})
        return self._model_lib.Observation.from_dict(batched)

    def robot_units(self, inputs: dict, chunk: np.ndarray) -> np.ndarray:
        """A chunk of the model [H, 32] as robot actions [H, 7], through the upstream output transforms."""
        out = self.policy._output_transform({"state": np.asarray(inputs["state"]), "actions": np.array(chunk)})
        return np.asarray(out["actions"])

    def sample(self, obs, noise: np.ndarray, num_steps: int = 10) -> np.ndarray:
        """The upstream sampler. Returns the chunk in model units [H, 32]."""
        out = self.sample_upstream(self.jax.random.key(0), obs, num_steps=num_steps, noise=self.jnp.asarray(noise))
        return np.asarray(out, dtype=np.float32)[0]

    def timed(self, fn, *args, repeats: int = 20, **kwargs):
        jax = self.jax
        out = jax.block_until_ready(fn(*args, **kwargs))  # the first call compiles
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            out = jax.block_until_ready(fn(*args, **kwargs))
            times.append((time.perf_counter() - start) * 1e3)
        return out, float(np.median(times)), float(np.min(times)), float(np.max(times))


# ----------------------------------------------------------------------------------------- stages


def stage_structure(om: OpenedModel, frame: dict) -> dict:
    """Token counts and the attention mask of one real call, read from the upstream arrays."""
    jnp = om.jnp
    inputs = om.inputs(frame, with_actions=True)
    obs = om.observation(inputs)
    tokens, prefix_mask, prefix_ar = om.embed(om.state, obs)
    actions = jnp.asarray(inputs["actions"])[None]
    noise = jnp.zeros_like(actions)
    _, _, input_mask, ar_mask = om.joint(om.state, obs, actions, noise, jnp.full((1,), 0.5, dtype=jnp.float32))
    input_mask, ar_mask = np.asarray(input_mask)[0], np.asarray(ar_mask)
    prompt_len = int(np.asarray(inputs["tokenized_prompt"]).shape[0])
    prompt_valid = int(np.asarray(inputs["tokenized_prompt_mask"]).sum())
    image_keys = list(om._model_lib.IMAGE_KEYS)
    image_valid = {k: bool(np.asarray(inputs["image_mask"][k])) for k in image_keys}
    image_tokens = (om._model_lib.IMAGE_RESOLUTION[0] // PATCH) ** 2
    state_token = not om.model.pi05
    parts = token_segments(image_keys, image_valid, prompt_len, prompt_valid, state_token, om.horizon, image_tokens)
    assert parts[-1]["end"] == input_mask.shape[0], (parts[-1]["end"], input_mask.shape)
    assert tokens.shape[1] == parts[-1]["start"] - (1 if state_token else 0)
    mask = attention_rule(input_mask, ar_mask)
    import sentencepiece

    from openpi.shared import download

    path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
    sp = sentencepiece.SentencePieceProcessor(model_proto=path.read_bytes())
    ids = [int(i) for i in np.asarray(inputs["tokenized_prompt"])[:prompt_valid]]
    return {
        "prompt": frame["prompt"],
        "prompt_token_ids": ids,
        "prompt_pieces": [sp.id_to_piece(i) for i in ids],
        "prompt_slots": prompt_len,
        "prompt_tokens_used": prompt_valid,
        "image_tokens_each": image_tokens,
        "image_used": image_valid,
        "prefix_tokens": int(tokens.shape[1]),
        "prefix_tokens_real": int(np.asarray(prefix_mask).sum()),
        "prefix_width": int(tokens.shape[2]),
        "suffix_tokens": int(input_mask.shape[0] - tokens.shape[1]),
        "state_token_in_suffix": state_token,
        "state_in_prompt": bool(om.config.model.discrete_state_input),
        "action_horizon": om.horizon,
        "action_dim_model": om.action_dim,
        "parts": parts,
        "block_table": block_table(mask, input_mask, parts),
        "real_tokens": int(input_mask.sum()),
        "allowed_pairs": int(mask.sum()),
    }


def stage_one_call(om: OpenedModel, frame: dict, noise: np.ndarray, num_steps: int = 10) -> dict:
    """One call in its steps: prefix pass, then `num_steps` denoising steps, each one recorded."""
    jax, jnp = om.jax, om.jnp
    inputs = om.inputs(frame)
    obs = om.observation(inputs)
    prefix_mask, kv_cache = om.prefix(om.state, obs)
    dt = np.float32(-1.0 / num_steps)
    x, t = jnp.asarray(noise), np.float32(1.0)
    states, velocities, times = [np.asarray(x)[0]], [], []
    for _ in range(num_steps):
        v = om.step(om.state, obs, prefix_mask, kv_cache, x, jnp.float32(t))
        velocities.append(np.asarray(v, dtype=np.float32)[0])
        times.append(float(t))
        x = x + dt * v
        t = np.float32(t + dt)
        states.append(np.asarray(x, dtype=np.float32)[0])
    final = states[-1]
    upstream = om.sample(obs, noise, num_steps)
    result = om.policy.infer({"observation/image": frame["image"].copy(),
                              "observation/wrist_image": frame["wrist_image"].copy(),
                              "observation/state": frame["state"].copy(), "prompt": frame["prompt"]}, noise=noise[0])
    robot = om.robot_units(inputs, final)
    real = slice(0, REAL_DIMS)
    steps = []
    path_length = 0.0
    for i, (v, t_i) in enumerate(zip(velocities, times)):
        x_i = states[i]
        jump = x_i - t_i * v  # the clean chunk that this one velocity points to: x_0 = x_t - t v
        path_length += float(np.linalg.norm((dt * v)[:, real]))
        cos = None
        if i:
            a, b = velocities[i - 1][:, real].ravel(), v[:, real].ravel()
            cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        steps.append({"step": i, "time": t_i, "velocity_rms": float(np.sqrt(np.mean(v[:, real] ** 2))),
                      "distance_to_final_rms": rms(x_i[:, real], final[:, real]),
                      "one_jump_error_rms": rms(jump[:, real], final[:, real]), "cosine_to_previous_velocity": cos})
    straight = float(np.linalg.norm((final - states[0])[:, real]))
    return {
        "episode": frame["episode"], "frame": frame["frame"], "prompt": frame["prompt"], "num_steps": num_steps,
        "steps": steps,
        "straightness": straight / path_length,
        "padded_dims_final_rms": float(np.sqrt(np.mean(final[:, REAL_DIMS:] ** 2))),
        "steps_against_upstream_sampler_max_abs": float(np.max(np.abs(final - upstream))),
        "steps_against_policy_infer_max_abs": float(np.max(np.abs(robot - np.asarray(result["actions"])))),
        "state_robot_units": [float(s) for s in frame["state"]],
        "chunk_model_units_first_action": [float(a) for a in final[0, :REAL_DIMS]],
        "chunk_robot_units": np.round(robot.astype(np.float64), 5).tolist(),
        "demonstration_chunk": np.round(frame["actions"].astype(np.float64), 5).tolist(),
        "open_loop_mae": mae(robot, frame["actions"]),
    }


def stage_timing(om: OpenedModel, frame: dict, noise: np.ndarray, repeats: int) -> dict:
    jnp = om.jnp
    inputs = om.inputs(frame, with_actions=True)
    obs = om.observation(inputs)
    x = jnp.asarray(noise)
    actions = jnp.asarray(inputs["actions"])[None]
    half = jnp.full((1,), 0.5, dtype=jnp.float32)
    _, embed_ms, *_ = om.timed(om.embed, om.state, obs, repeats=repeats)
    (prefix_mask, kv_cache), prefix_ms, prefix_min, prefix_max = om.timed(om.prefix, om.state, obs, repeats=repeats)
    _, step_ms, step_min, step_max = om.timed(om.step, om.state, obs, prefix_mask, kv_cache, x, jnp.float32(0.5),
                                              repeats=repeats)
    _, joint_ms, *_ = om.timed(om.joint, om.state, obs, actions, x, half, repeats=repeats)
    sample = {}
    for k in STEP_COUNTS:
        _, ms, *_ = om.timed(om.sample_upstream, om.jax.random.key(0), obs, num_steps=k, noise=x, repeats=repeats)
        sample[str(k)] = ms
    example = {"observation/image": frame["image"], "observation/wrist_image": frame["wrist_image"],
               "observation/state": frame["state"], "prompt": frame["prompt"]}
    om.policy.infer(dict(example))
    infer = []
    for _ in range(repeats):
        start = time.perf_counter()
        om.policy.infer(dict(example))
        infer.append((time.perf_counter() - start) * 1e3)
    return {
        "repeats": repeats,
        "image_and_prompt_embedding_ms": embed_ms,
        "prefix_pass_ms": prefix_ms, "prefix_pass_min_ms": prefix_min, "prefix_pass_max_ms": prefix_max,
        "one_suffix_step_ms": step_ms, "one_suffix_step_min_ms": step_min, "one_suffix_step_max_ms": step_max,
        "one_joint_pass_ms": joint_ms,
        "upstream_sampler_ms": sample,
        "policy_infer_ms": float(np.median(infer)),
        "ten_steps_with_cache_ms": prefix_ms + 10 * step_ms,
        "ten_steps_without_cache_ms": 10 * joint_ms,
        "gpu_memory_mib": gpu_memory_mib(),
    }


def stage_experiments(om: OpenedModel, frames: list[dict], seeds: int, rng_seed: int) -> dict:
    """Steps, prompt, cameras, noise seed and state, on the same frames with the same noise where that matters."""
    rng = np.random.default_rng(rng_seed)
    shape = (1, om.horizon, om.action_dim)
    real = slice(0, REAL_DIMS)
    steps = {str(k): {"to_10_steps_rms": [], "to_50_steps_rms": [], "open_loop_mae": []} for k in STEP_COUNTS}
    variants = {name: {"to_reference_rms": [], "open_loop_mae": []} for name in
                ("reference", "wrong prompt", "empty prompt", "base camera black", "wrist camera black",
                 "both cameras black", "random state")}
    seed_spread, seed_mae, mean_chunk_mae, per_frame = [], [], [], []
    for index, frame in enumerate(frames):
        noise = rng.standard_normal(shape).astype(np.float32)
        inputs = om.inputs(frame)
        obs = om.observation(inputs)
        demo = frame["actions"]
        chunks = {k: om.sample(obs, noise, k) for k in STEP_COUNTS}
        for k in STEP_COUNTS:
            steps[str(k)]["to_10_steps_rms"].append(rms(chunks[k][:, real], chunks[10][:, real]))
            steps[str(k)]["to_50_steps_rms"].append(rms(chunks[k][:, real], chunks[50][:, real]))
            steps[str(k)]["open_loop_mae"].append(mae(om.robot_units(inputs, chunks[k]), demo))
        reference = chunks[10]
        other = frames[(index + len(frames) // 2) % len(frames)]
        if other["prompt"] == frame["prompt"]:
            other = next(f for f in frames if f["prompt"] != frame["prompt"])
        cases = {
            "reference": {},
            "wrong prompt": {"prompt": other["prompt"]},
            "empty prompt": {"prompt": ""},
            "base camera black": {"black": ("image",)},
            "wrist camera black": {"black": ("wrist_image",)},
            "both cameras black": {"black": ("image", "wrist_image")},
            "random state": {"state": rng.uniform(-3.0, 3.0, size=frame["state"].shape).astype(np.float32)},
        }
        record = {"episode": frame["episode"], "frame": frame["frame"], "prompt": frame["prompt"],
                  "wrong_prompt": other["prompt"]}
        for name, change in cases.items():
            case_inputs = om.inputs(frame, **change)
            chunk = om.sample(om.observation(case_inputs), noise, 10)
            variants[name]["to_reference_rms"].append(rms(chunk[:, real], reference[:, real]))
            variants[name]["open_loop_mae"].append(mae(om.robot_units(case_inputs, chunk), demo))
            record[name] = variants[name]["to_reference_rms"][-1]
        many = [om.sample(obs, rng.standard_normal(shape).astype(np.float32), 10) for _ in range(seeds)]
        pairs = [rms(many[i][:, real], many[j][:, real]) for i in range(seeds) for j in range(i + 1, seeds)]
        seed_spread.append(float(np.mean(pairs)))
        seed_mae.extend(mae(om.robot_units(inputs, c), demo) for c in many)
        mean_chunk_mae.append(mae(om.robot_units(inputs, np.mean(many, axis=0)), demo))
        record["noise seed spread"] = seed_spread[-1]
        per_frame.append(record)
    return {
        "frames": len(frames), "noise_seeds_each": seeds,
        "units": "rms: model units (normalized actions, 7 real dimensions). mae: robot units of the dataset.",
        "steps": {k: {m: spread(v) for m, v in d.items()} for k, d in steps.items()},
        "variants": {k: {m: spread(v) for m, v in d.items()} for k, d in variants.items()},
        "noise_seed": {"pairwise_rms": spread(seed_spread), "open_loop_mae": spread(seed_mae),
                       "open_loop_mae_of_mean_chunk": spread(mean_chunk_mae)},
        "zero_action_open_loop_mae": spread(mae(np.zeros_like(f["actions"]), f["actions"]) for f in frames),
        "per_frame": per_frame,
    }


def stage_loss(om: OpenedModel, frames: list[dict], draws: int, rng_seed: int) -> dict:
    """The flow-matching loss of the trained model at fixed times, on real frames with the human actions."""
    jax, jnp = om.jax, om.jnp
    rng = np.random.default_rng(rng_seed)
    by_time = {str(t): {"all_dims": [], "real_dims": []} for t in TIMES}
    check = None
    for frame in frames:
        inputs = om.inputs(frame, with_actions=True)
        obs = om.observation(inputs)
        actions = jnp.asarray(inputs["actions"])[None]
        if check is None:
            key = jax.random.key(7)
            _, noise_key, time_key = jax.random.split(key, 3)  # the same draws as compute_loss (pi0.py:192-197)
            noise = jax.random.normal(noise_key, actions.shape)
            t = jax.random.beta(time_key, 1.5, 1, (1,)) * 0.999 + 0.001
            _, ours, _, _ = om.joint(om.state, obs, actions, noise, t)
            theirs = om.loss_upstream(key, obs, actions)  # train=False is the default
            check = {"time": float(t[0]), "ours_mean": float(jnp.mean(ours)), "upstream_mean": float(jnp.mean(theirs)),
                     "max_abs_difference": float(jnp.max(jnp.abs(ours - theirs)))}
        for _ in range(draws):
            noise = jnp.asarray(rng.standard_normal(actions.shape).astype(np.float32))
            for t in TIMES:
                v, loss, _, _ = om.joint(om.state, obs, actions, noise, jnp.full((1,), t, dtype=jnp.float32))
                u = np.asarray(noise - actions)
                by_time[str(t)]["all_dims"].append(float(jnp.mean(loss)))
                by_time[str(t)]["real_dims"].append(float(np.mean((np.asarray(v) - u)[..., :REAL_DIMS] ** 2)))
    return {"frames": len(frames), "noise_draws_each": draws, "against_upstream_compute_loss": check,
            "by_time": {t: {m: spread(v) for m, v in d.items()} for t, d in by_time.items()},
            "training_time_distribution": "time = Beta(1.5, 1) * 0.999 + 0.001 (pi0.py:197)"}


def stage_parameters(om: OpenedModel) -> dict:
    import flax.nnx as nnx

    flat = flatten(nnx.state(om.model).to_pure_dict())
    return count_parameters(flat)


def stage_lora(config_name: str) -> dict:
    """Which parameters does a LoRA config train? Shapes only: no weights and no GPU memory (jax.eval_shape)."""
    import flax.nnx as nnx
    import jax
    from openpi.training import config as _config

    config = _config.get_config(config_name)

    def shapes(rng):
        model = config.model.create(rng)
        params = nnx.state(model)
        return params.filter(config.trainable_filter).to_pure_dict(), params.to_pure_dict()

    trainable, everything = jax.eval_shape(shapes, jax.random.key(0))
    model = config.model
    return {
        "config": config_name,
        "paligemma_variant": model.paligemma_variant, "action_expert_variant": model.action_expert_variant,
        "action_horizon": model.action_horizon, "max_token_len": model.max_token_len, "pi05": model.pi05,
        "batch_size": config.batch_size, "num_train_steps": config.num_train_steps, "ema_decay": config.ema_decay,
        "all": count_parameters(flatten(everything)), "trainable": count_parameters(flatten(trainable)),
    }


# ----------------------------------------------------------------------------------------- command line


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="pi05_libero")
    parser.add_argument("--checkpoint", required=True, type=pathlib.Path)
    parser.add_argument("--dataset", required=True, type=pathlib.Path, help="LIBERO demonstrations, LeRobot v2.0")
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--loss-frames", type=int, default=16)
    parser.add_argument("--noise-seeds", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lora-config", default="pi0_libero_low_mem_finetune")
    args = parser.parse_args(argv)

    started = time.time()
    om = OpenedModel(args.config, args.checkpoint)
    load_s = time.time() - started
    episodes = read_jsonl(args.dataset / "meta" / "episodes.jsonl")
    picks = pick_frames(episodes, args.frames, om.horizon, args.seed)
    frames = [load_frame(args.dataset, e, f, om.horizon) for e, f in picks]
    noise = np.random.default_rng(args.seed + 1).standard_normal((1, om.horizon, om.action_dim)).astype(np.float32)

    import jax

    results = {"meta": {
        "config": args.config, "checkpoint": args.checkpoint.name, "dataset": "physical-intelligence/libero",
        "openpi_commit": os.environ.get("OPENPI_COMMIT", "unknown"), "jax": jax.__version__,
        "gpu": os.environ.get("IMV_GPU_NAME", "unknown"), "node": os.environ.get("IMV_NODE_ALIAS", "node-unknown"),
        "slurm_job": os.environ.get("SLURM_JOB_ID", "none"), "date": datetime.date.today().isoformat(),
        "seed": args.seed, "model_load_s": load_s, "gpu_memory_after_load_mib": gpu_memory_mib(),
        "jax_memory_after_load": jax_memory_mib(),
        "frames": [{"episode": f["episode"], "frame": f["frame"], "prompt": f["prompt"]} for f in frames],
    }}

    def save(name, value):
        results[name] = value
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + "\n")
        print(f"[real_model] {name} done after {time.time() - started:.0f} s", flush=True)

    save("structure", stage_structure(om, frames[0]))
    save("one_call", stage_one_call(om, frames[0], noise))
    save("timing", stage_timing(om, frames[0], noise, args.repeats))
    save("experiments", stage_experiments(om, frames, args.noise_seeds, args.seed + 2))
    save("loss", stage_loss(om, frames[: args.loss_frames], 2, args.seed + 3))
    save("parameters", stage_parameters(om))
    try:
        save("lora", stage_lora(args.lora_config))
    except Exception as error:  # noqa: BLE001  the count is an extra: a failure must not lose the measurements
        save("lora", {"error": f"{type(error).__name__}: {error}"[:500]})
    results["meta"]["gpu_memory_at_end_mib"] = gpu_memory_mib()
    results["meta"]["jax_memory_at_end"] = jax_memory_mib()
    results["meta"]["wall_s"] = time.time() - started
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
