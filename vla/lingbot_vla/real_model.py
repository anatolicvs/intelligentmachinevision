"""One call of the real LingBot-VLA model, opened into its steps, and experiments that change one input at a time.

Runs in the environment of vla/lingbot_vla/install_real_model.sh (torch 2.8, transformers 4.51.3, flash-attn 2.8.3)
on one GPU. slurms/lingbot_vla_lesson.sh starts it. The model runs only through upstream classes and methods
(third_party/lingbot-vla, commit 4eb34b7, Apache-2.0):

    deploy/lingbot_vla_policy.py        LingbotVLAServer: loads the checkpoint, infer() = transforms + sampler
    lingbotvla/models/vla/pi0/modeling_lingbot_vla.py
        FlowMatching.embed_prefix (1549), embed_suffix (1616), sample_actions (1744), predict_velocity (1796)
        QwenvlWithExpertModel.forward (1240): the two experts with one attention for each layer

Input: frames of one public RoboTwin 2.0 task in LeRobot v3.0 format (click_bell, aloha-agilex, clean, 50 episodes).
Output: one JSON file with shapes, token counts, timings, GPU memory and the action chunks against the recorded ones.

Run, from the repository root:

    $IMV_DATA/lingbot_vla/venv/bin/python -m vla.lingbot_vla.real_model --checkpoint ... --qwen ... --dataset ...
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
UPSTREAM = REPO / "third_party" / "lingbot-vla"
CAMERAS = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")
JOINT_NAMES = ("left_waist", "left_shoulder", "left_elbow", "left_forearm_roll", "left_wrist_angle", "left_wrist_rotate",
               "left_gripper", "right_waist", "right_shoulder", "right_elbow", "right_forearm_roll",
               "right_wrist_angle", "right_wrist_rotate", "right_gripper")
OTHER_PROMPTS = {
    "empty": "",
    "other_task_microwave": "Open the microwave door.",
    "other_task_stack": "Stack the three blocks on top of each other.",
}


def rounded(x, digits=5):
    """Plain JSON numbers with a fixed number of digits."""
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, digits) for v in x]
    if isinstance(x, (np.floating, float)):
        return round(float(x), digits)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return rounded(x.tolist(), digits)
    return x


# ------------------------------------------------------------------------------------------------ data

def load_frames(dataset: pathlib.Path, count: int, chunk: int) -> list[dict]:
    """`count` frames from different episodes, each with its recorded chunk of `chunk` actions inside the episode."""
    import av
    import pandas as pd

    info = json.loads((dataset / "meta" / "info.json").read_text())
    fps = info["fps"]
    data = pd.read_parquet(dataset / "data" / "chunk-000" / "file-000.parquet")
    tasks = pd.read_parquet(dataset / "meta" / "tasks.parquet")
    task_of = {int(i): str(t) for t, i in zip(tasks.index, tasks["task_index"])}
    episodes = pd.read_parquet(dataset / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    picks = []
    order = np.linspace(0, len(episodes) - 1, count).round().astype(int)
    offsets = (0, 10, 20, 30)
    for k, e in enumerate(order):
        row = episodes.iloc[int(e)]
        length = int(row["length"])
        frame = min(offsets[k % len(offsets)], max(length - chunk, 0))
        start = int(row["dataset_from_index"])
        rows = data.iloc[start + frame:start + frame + chunk]
        picks.append({
            "episode": int(row["episode_index"]), "frame": frame, "episode_length": length,
            "state": np.asarray(rows.iloc[0]["observation.state"], dtype=np.float32),
            "actions": np.stack([np.asarray(a, dtype=np.float32) for a in rows["action"]]),
            "task": task_of[int(rows.iloc[0]["task_index"])],
            "timestamps": {cam: float(row[f"videos/{cam}/from_timestamp"]) + frame / fps for cam in CAMERAS},
        })
    for cam in CAMERAS:  # decode only the needed frames: seek, then decode forward
        path = dataset / "videos" / cam / "chunk-000" / "file-000.mp4"
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            codec = stream.codec_context.name
            for pick in sorted(picks, key=lambda p: p["timestamps"][cam]):
                target = pick["timestamps"][cam]
                container.seek(int(max(target - 1.0, 0.0) / stream.time_base), stream=stream, backward=True)
                for frame in container.decode(stream):
                    if frame.time is not None and frame.time >= target - 0.5 / fps:
                        pick[cam] = frame.to_ndarray(format="rgb24")
                        break
    for pick in picks:
        pick["codec"] = codec
    return picks


def observation(pick: dict, task: str | None = None, state=None) -> dict:
    """The dictionary that LingbotVLAServer.infer takes (deploy/lingbot_vla_policy.py:249-281). A new copy each time."""
    obs = {cam: pick[cam].copy() for cam in CAMERAS}
    obs["observation.state"] = (pick["state"] if state is None else np.asarray(state, dtype=np.float32)).copy()
    obs["task"] = pick["task"] if task is None else task
    return obs


# ------------------------------------------------------------------------------------------------ the opened call

class Opened:
    """The upstream server and model, with the steps of one call as separate functions."""

    def __init__(self, checkpoint: str, qwen: str, steps: int = 10):
        import torch
        from deploy.lingbot_vla_policy import LingbotVLAServer

        self.torch = torch
        os.environ["QWEN25_PATH"] = qwen
        t0 = time.perf_counter()
        self.server = LingbotVLAServer(path_to_pi_model=checkpoint, use_length=50, use_bf16=True,
                                       num_denoising_step=steps, use_compile=False)
        self.server.reset("robotwin")   # configs/robot_configs/robotwin.yaml and the norm file of lingbotvla_cli.yaml
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - t0
        self.policy = self.server.vla
        self.model = self.policy.model
        self.ft = self.policy.feature_transform
        self.tokenizer = self.server.language_tokenizer
        self.dtype = torch.bfloat16

    # -- inputs in model units, as select_action builds them (deploy/lingbot_vla_policy.py:50-73)

    def model_inputs(self, obs: dict) -> dict:
        torch = self.torch
        obs = copy.deepcopy(obs)
        self.server.resize_image(obs)
        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                obs[k] = torch.from_numpy(v)
        state_key = self.ft.org_features["states"][0]
        for key in self.ft.org_features["actions"]:
            obs.setdefault(key, torch.zeros(self.ft.chunk_size, obs[state_key].shape[0]))
        obs[self.ft.org_features["actions"][0] + "_is_pad"] = torch.zeros(self.ft.chunk_size)
        item = self.ft.apply(obs)
        dev = "cuda"
        return {"images": item["images"].to(dtype=self.dtype, device=dev), "img_masks": item["img_masks"].to(dev),
                "lang_tokens": item["lang_tokens"].unsqueeze(0).to(dev),
                "lang_masks": item["lang_masks"].unsqueeze(0).to(dev),
                "state": item["state"].unsqueeze(0).to(dtype=self.dtype, device=dev),
                "joint_mask": item["joint_mask"], "state_cpu": item["state"]}

    def to_robot(self, actions, inputs: dict) -> np.ndarray:
        """Model units [1, 50, 75] -> robot units [50, 14] with the upstream unapply (vla_data/utils.py:395-409)."""
        item = {"actions": actions.squeeze(0).to(dtype=self.torch.float32, device="cpu"),
                "state": inputs["state_cpu"].to(self.torch.float32), "joint_mask": inputs["joint_mask"]}
        out = self.ft.unapply(item)
        return np.concatenate([np.asarray(out[k]) for k in self.ft.org_features["actions"]], axis=-1)

    def noise(self, seed: int):
        g = self.torch.Generator(device="cuda").manual_seed(seed)
        shape = (1, self.model.config.n_action_steps, self.model.config.max_action_dim)
        return self.torch.randn(shape, generator=g, device="cuda", dtype=self.dtype)

    def sample(self, inputs: dict, noise, steps: int = 10):
        """The upstream sampler (modeling_lingbot_vla.py:1744-1794)."""
        with self.torch.no_grad():
            return self.model.sample_actions(inputs["images"], inputs["img_masks"], inputs["lang_tokens"],
                                             inputs["lang_masks"], inputs["state"], noise=noise.clone(),
                                             num_steps=steps)

    def prefix_pass(self, inputs: dict):
        """Images and prompt through the VLM expert one time; keys and values of each layer (1757-1777)."""
        from lingbotvla.models.vla.pi0.utils import make_att_2d_masks
        torch = self.torch
        with torch.no_grad():
            embs, pad, att = self.model.embed_prefix(inputs["images"], inputs["img_masks"], inputs["lang_tokens"],
                                                     inputs["lang_masks"], False)
            mask2d = make_att_2d_masks(pad, att)
            pos = torch.cumsum(pad, dim=1) - 1
            _, cache = self.model.qwenvl_with_expert.forward(
                attention_mask=mask2d, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None],
                use_cache=self.model.config.use_cache, fill_kv_cache=True)
        return {"embs": embs, "pad": pad, "att": att, "cache": cache}

    def step(self, inputs: dict, prefix: dict, x, t):
        """One velocity of the suffix with the stored prefix (predict_velocity, 1796-1828). t: float or tensor."""
        torch = self.torch
        with torch.no_grad():
            time_t = torch.as_tensor(t, dtype=self.dtype, device="cuda").expand(1)
            return self.model.predict_velocity(inputs["state"], prefix["pad"], prefix["cache"], x, time_t)


def cuda_time(fn, repeats: int = 10, warmup: int = 2) -> float:
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def gpu_memory_mib() -> dict:
    import torch
    out = {"torch_allocated_mib": torch.cuda.memory_allocated() / 2**20,
           "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
           "torch_reserved_mib": torch.cuda.memory_reserved() / 2**20}
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
                              "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        used, total = (float(v) for v in smi.split(","))
        out.update({"nvidia_smi_used_mib": used, "nvidia_smi_total_mib": total})
    except Exception as error:  # noqa: BLE001 - record and go on
        out["nvidia_smi_error"] = str(error)
    return out


# ------------------------------------------------------------------------------------------------ stages

def stage_structure(op: Opened) -> dict:
    """Weights of each part, sizes of the experts and the time conditioning of the action expert."""
    torch = op.torch
    groups = {}
    for name, p in op.model.named_parameters():
        parts = name.split(".")
        if parts[0] == "qwenvl_with_expert":
            key = ".".join(parts[1:3])
            if key == "qwen_expert.model" and ("gamma" in parts or "beta" in parts):
                key = "qwen_expert.model (AdaRMSNorm gamma and beta)"
        else:
            key = parts[0]
        groups[key] = groups.get(key, 0) + p.numel()
    cfg = op.model.qwenvl_with_expert.config
    vlm = op.model.qwenvl_with_expert.qwenvl.config
    exp = cfg.qwen_expert_config
    layer0 = op.model.qwenvl_with_expert.qwen_expert.model.layers[0]
    return {
        "parameters": dict(sorted(groups.items())),
        "parameters_total": int(sum(groups.values())),
        "vlm": {k: getattr(vlm, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                               "num_key_value_heads", "intermediate_size")},
        "vision": {k: getattr(vlm.vision_config, k) for k in ("depth", "hidden_size", "patch_size",
                                                               "spatial_merge_size", "out_hidden_size")},
        "action_expert": {k: getattr(exp, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                                        "num_key_value_heads", "head_dim", "intermediate_size")},
        "input_norm_class": type(layer0.input_layernorm).__name__,
        "policy_config": {k: getattr(op.model.config, k, None) for k in (
            "chunk_size", "n_action_steps", "max_action_dim", "max_state_dim", "tokenizer_max_length", "num_steps",
            "adanorm_time", "separate_time_proj", "final_norm_adanorm", "loss_type", "attention_implementation",
            "use_cache", "norm_qkv")},
        "dtype": str(next(op.model.parameters()).dtype),
    }


def stage_one_call(op: Opened, pick: dict, steps: int = 10, seed: int = 0) -> dict:
    """One frame: tokens, mask, prefix pass, the steps with the cache, the upstream sampler, timings."""
    torch = op.torch
    from lingbotvla.models.vla.pi0.utils import create_sinusoidal_pos_embedding, make_att_2d_masks
    from vla.lingbot_vla import mechanisms as mech

    inputs = op.model_inputs(observation(pick))
    real_tokens = int(inputs["lang_masks"].sum())
    token_strings = op.tokenizer.convert_ids_to_tokens(inputs["lang_tokens"][0, :real_tokens].tolist())
    prefix = op.prefix_pass(inputs)
    noise = op.noise(seed)
    # our loop: the Euler steps of sample_actions (1779-1793), with a record of each step. Upstream keeps the time
    # and dt in the dtype of the state (bfloat16), so the time drifts: 0.8984, 0.7969, ... The loop does the same.
    dt = torch.tensor(-1.0 / steps, dtype=op.dtype, device="cuda")
    x, t = noise.clone(), torch.tensor(1.0, dtype=op.dtype, device="cuda")
    records, path = [], [x.float()]
    while t >= -dt / 2:
        v = op.step(inputs, prefix, x, t)
        records.append({"time": float(t), "velocity_rms": float(v.float().pow(2).mean().sqrt()),
                        "one_jump": (x.float() - float(t) * v.float())})
        x = x + dt * v
        t = t + dt
        path.append(x.float())
    final = x.float()
    # the same loop with the times 1.0, 0.9, ... computed in float64 and rounded to bfloat16 one by one
    x2 = noise.clone()
    for k in range(steps):
        x2 = x2 + (-1.0 / steps) * op.step(inputs, prefix, x2, 1.0 - k / steps)
    exact_time_diff = float((x2.float() - final)[..., inputs["joint_mask"].to("cuda")].abs().max())
    jm = inputs["joint_mask"].to("cuda")
    for r in records:
        r["one_jump_error_real_dims"] = float((r.pop("one_jump") - final)[..., jm].abs().mean())
    for r, p in zip(records, path):
        r["distance_to_final_real_dims"] = float((p - final)[..., jm].abs().mean())
    upstream = op.sample(inputs, noise, steps)
    # the joint mask of the whole call, upstream against ours
    suffix_len = 1 + op.model.config.n_action_steps
    pad = torch.cat([prefix["pad"], torch.ones(1, suffix_len, dtype=torch.bool, device="cuda")], dim=1)
    att = torch.cat([prefix["att"], torch.zeros(1, suffix_len, dtype=torch.bool, device="cuda")], dim=1)
    att[:, prefix["pad"].shape[1]:prefix["pad"].shape[1] + 2] = True
    up_mask = make_att_2d_masks(pad, att)[0].cpu().numpy()
    our_mask = mech.make_att_2d_masks(pad.cpu().numpy(), att.cpu().numpy().astype(np.int64))[0]
    n_pre = prefix["pad"].shape[1]
    time_up = create_sinusoidal_pos_embedding(torch.tensor([0.3]), 768, 4e-3, 4.0).numpy()
    time_ours = mech.sinusoidal_time(np.array([0.3]), 768)
    # AdaRMSNorm of layer 0: upstream module against our function, with the checkpoint weights
    norm = op.model.qwenvl_with_expert.qwen_expert.model.layers[0].input_layernorm
    h = torch.randn(1, 51, 768, device="cuda", dtype=torch.float32)
    cond = create_sinusoidal_pos_embedding(torch.tensor([0.3], device="cuda"), 768, 4e-3, 4.0, device="cuda")
    ada_scale = {}
    with torch.no_grad():
        ada_up = norm.float()(h, cond).cpu().numpy()
        ada_ours = mech.ada_rms_norm(h.cpu().numpy(), cond.cpu().numpy(), norm.weight.cpu().numpy(),
                                     norm.gamma.weight.T.cpu().numpy(), norm.gamma.bias.cpu().numpy(),
                                     norm.beta.weight.T.cpu().numpy(), norm.beta.bias.cpu().numpy())
        norm.to(torch.bfloat16)
        for tv in (1.0, 0.5, 0.0):  # how strongly the time changes the scale of each norm
            c = create_sinusoidal_pos_embedding(torch.tensor([tv], device="cuda"), 768, 4e-3, 4.0, device="cuda")
            gam = [float(layer.input_layernorm.gamma(c.to(torch.bfloat16)).float().abs().mean())
                   for layer in op.model.qwenvl_with_expert.qwen_expert.model.layers]
            ada_scale[f"time_{tv}"] = {"mean_abs_gamma_first_layer": gam[0], "mean_abs_gamma_last_layer": gam[-1],
                                       "mean_abs_gamma_all_layers": float(np.mean(gam))}

    def joint_pass():  # all tokens in one pass: the cost of one step without the cache (the training path)
        with torch.no_grad():
            op.model.forward(inputs["images"], inputs["img_masks"], inputs["lang_tokens"], inputs["lang_masks"],
                             inputs["state"], noise.clone(), noise=noise.clone(),
                             time=torch.tensor([0.5], device="cuda", dtype=op.dtype))

    def full_infer():
        op.server.infer(observation(pick))

    timing = {
        "prefix_pass_s": cuda_time(lambda: op.prefix_pass(inputs)),
        "image_encoder_s": cuda_time(lambda: op.model.qwenvl_with_expert.embed_image(inputs["images"])),
        "one_suffix_step_s": cuda_time(lambda: op.step(inputs, prefix, noise, 0.5)),
        "joint_pass_without_cache_s": cuda_time(joint_pass, repeats=5),
        "sample_actions_10_steps_s": cuda_time(lambda: op.sample(inputs, noise, 10)),
        "sample_actions_5_steps_s": cuda_time(lambda: op.sample(inputs, noise, 5)),
        "server_infer_s": cuda_time(full_infer, repeats=5),
    }
    robot = op.to_robot(upstream, inputs)
    return {
        "frame": {"episode": pick["episode"], "frame": pick["frame"], "task": pick["task"]},
        "shapes": {"images": list(inputs["images"].shape), "img_masks": list(inputs["img_masks"].shape),
                   "lang_tokens": list(inputs["lang_tokens"].shape), "state": list(inputs["state"].shape),
                   "prefix_embeddings": list(prefix["embs"].shape), "noise": list(noise.shape),
                   "raw_camera_image": list(pick[CAMERAS[0]].shape), "chunk_robot_units": list(robot.shape)},
        "tokens": {"prefix": int(n_pre), "prefix_real": int(prefix["pad"].sum()), "image": int(n_pre - 72),
                   "text_slots": 72, "text_real": real_tokens, "suffix": suffix_len,
                   "prompt_token_strings": token_strings,
                   "real_numbers_in_joint_mask": int(inputs["joint_mask"].sum())},
        "mask": {"allowed_entries": int(up_mask.sum()), "entries": int(up_mask.size),
                 "ours_equals_upstream": bool(np.array_equal(up_mask, our_mask)),
                 "prefix_reads_actions": int(up_mask[:n_pre, n_pre:].sum()),
                 "state_reads_actions": int(up_mask[n_pre, n_pre + 1:].sum()),
                 "actions_read_prefix_real": int(up_mask[n_pre + 1, :n_pre].sum())},
        "checks": {"our_steps_vs_upstream_sampler_max_abs": float((final - upstream.float()).abs().max()),
                   "float_time_schedule_vs_bf16_schedule_max_abs_real_dims": exact_time_diff,
                   "time_embedding_max_abs": float(np.abs(time_up - time_ours).max()),
                   "ada_rms_norm_max_abs": float(np.abs(ada_up - ada_ours).max())},
        "ada_rms_gamma": ada_scale,
        "steps": [{k: v for k, v in r.items()} for r in records],
        "timing": timing,
        "chunk_first_action": robot[0].tolist(), "chunk_last_action": robot[-1].tolist(),
        "recorded_first_action": pick["actions"][0].tolist(), "recorded_last_action": pick["actions"][-1].tolist(),
        "state": pick["state"].tolist(),
    }


def errors(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Open-loop error in robot units: mean absolute error over the chunk, the arms, the grippers."""
    arm = [i for i, n in enumerate(JOINT_NAMES) if "gripper" not in n]
    grip = [i for i, n in enumerate(JOINT_NAMES) if "gripper" in n]
    d = np.abs(pred - truth)
    return {"mae": float(d.mean()), "mae_arm_rad": float(d[..., arm].mean()), "mae_gripper": float(d[..., grip].mean())}


def stage_experiments(op: Opened, picks: list[dict], seeds: int = 8) -> dict:
    """Change one thing at a time. The noise stays the same in each comparison."""
    torch = op.torch
    out = {"frames": [{"episode": p["episode"], "frame": p["frame"], "task": p["task"],
                       "episode_length": p["episode_length"]} for p in picks]}
    base_inputs = [op.model_inputs(observation(p)) for p in picks]
    truth = [p["actions"] for p in picks]
    hold = [np.repeat(p["state"][None], len(p["actions"]), axis=0) for p in picks]
    ref = [op.to_robot(op.sample(inp, op.noise(0), 10), inp) for inp in base_inputs]
    out["baseline_hold_state"] = errors(np.stack(hold), np.stack(truth))
    out["model_10_steps"] = errors(np.stack(ref), np.stack(truth))
    out["model_10_steps_per_frame_mae"] = [errors(r, t)["mae"] for r, t in zip(ref, truth)]
    per_h = np.abs(np.stack(ref) - np.stack(truth)).mean(axis=(0, 2))
    out["mae_by_chunk_index"] = per_h.tolist()
    out["mae_first_25_vs_last_25"] = [float(per_h[:25].mean()), float(per_h[25:].mean())]
    # number of Euler steps, with 4 noise seeds for each number
    out["steps"] = {"noise_seeds": 4}
    ref4 = {s: [op.to_robot(op.sample(inp, op.noise(s), 10), inp) for inp in base_inputs] for s in range(4)}
    for n in (1, 2, 3, 5, 10, 20):
        errs, dist = [], []
        for s in range(4):
            pred = [op.to_robot(op.sample(inp, op.noise(s), n), inp) for inp in base_inputs]
            errs.append(errors(np.stack(pred), np.stack(truth)))
            dist.append(float(np.abs(np.stack(pred) - np.stack(ref4[s])).mean()))
        out["steps"][str(n)] = {k: float(np.mean([e[k] for e in errs])) for k in errs[0]}
        out["steps"][str(n)]["mae_per_seed"] = [e["mae"] for e in errs]
        out["steps"][str(n)]["distance_to_10_steps"] = float(np.mean(dist))
    # noise seeds
    spread = []
    seed_errors = []
    for inp, t in zip(base_inputs, truth):
        chunks = np.stack([op.to_robot(op.sample(inp, op.noise(s), 10), inp) for s in range(seeds)])
        spread.append(float(chunks.std(axis=0).mean()))
        seed_errors.append([errors(c, t)["mae"] for c in chunks])
    out["noise_seeds"] = {"seeds": seeds, "mean_std_over_seeds": float(np.mean(spread)),
                          "mae_mean": float(np.mean(seed_errors)), "mae_min_over_seeds_mean": float(
                              np.mean(np.min(seed_errors, axis=1))), "per_frame_std": spread}
    # prompt: the same frames with another task text
    out["prompt"] = {}
    for name, text in OTHER_PROMPTS.items():
        pred = [op.to_robot(op.sample(op.model_inputs(observation(p, task=text)), op.noise(0), 10), inp)
                for p, inp in zip(picks, base_inputs)]
        out["prompt"][name] = {"text": text, **errors(np.stack(pred), np.stack(truth)),
                               "change_vs_own_prompt": float(np.abs(np.stack(pred) - np.stack(ref)).mean())}
    # cameras: the mask removes a view; the image is still there but no token reads it
    out["cameras"] = {}
    for name, keep in {"top_only": (True, False, False), "wrists_only": (False, True, True),
                       "no_left_wrist": (True, False, True)}.items():
        pred = []
        for inp in base_inputs:
            changed = dict(inp)
            changed["img_masks"] = torch.tensor(keep, device="cuda")
            pred.append(op.to_robot(op.sample(changed, op.noise(0), 10), inp))
        out["cameras"][name] = {**errors(np.stack(pred), np.stack(truth)),
                                "change_vs_all_cameras": float(np.abs(np.stack(pred) - np.stack(ref)).mean())}
    # state: the left arm turned by 0.1 rad at the waist
    out["state"] = {}
    for name, delta in {"left_waist_plus_0.1": (0, 0.1), "right_waist_plus_0.1": (7, 0.1)}.items():
        pred, first_shift = [], []
        for p, inp in zip(picks, base_inputs):
            s = p["state"].copy()
            s[delta[0]] += delta[1]
            r = op.to_robot(op.sample(op.model_inputs(observation(p, state=s)), op.noise(0), 10), inp)
            pred.append(r)
        shift = np.stack(pred) - np.stack(ref)
        out["state"][name] = {**errors(np.stack(pred), np.stack(truth)),
                              "shift_of_that_joint_first_action": float(shift[:, 0, delta[0]].mean()),
                              "shift_of_that_joint_last_action": float(shift[:, -1, delta[0]].mean()),
                              "shift_of_other_joints": float(np.abs(np.delete(shift, delta[0], axis=2)).mean())}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--qwen", required=True, help="folder with the Qwen2.5-VL-3B-Instruct config and tokenizer")
    parser.add_argument("--dataset", required=True, help="one LeRobot v3.0 task folder")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", default=str(REPO / "vla" / "lingbot_vla" / "results" / "real_model.json"))
    args = parser.parse_args()

    import torch
    out_path = pathlib.Path(args.out).resolve()
    sys.path.insert(0, str(UPSTREAM))
    os.chdir(UPSTREAM)  # the upstream server reads configs/ and assets/ by relative paths
    result = {"job": os.environ.get("SLURM_JOB_ID", "manual"), "node": os.environ.get("IMV_NODE_ALIAS", "unknown"),
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "python": platform.python_version(),
              "upstream_commit": os.environ.get("LINGBOT_COMMIT", "unknown"),
              "checkpoint": "robbyant/lingbot-vla-4b-posttrain-robotwin@fb71a2c",
              "dataset": "hxma/RoboTwin-LeRobot-v3.0, click_bell/aloha-agilex_clean_50", "errors": {}}
    t0 = time.perf_counter()
    picks = load_frames(pathlib.Path(args.dataset), args.frames, 50)
    result["data"] = {"frames": len(picks), "decode_s": time.perf_counter() - t0, "video_codec": picks[0]["codec"],
                      "camera_shape": list(picks[0][CAMERAS[0]].shape)}
    torch.cuda.reset_peak_memory_stats()
    op = Opened(args.checkpoint, args.qwen)
    result["load"] = {"seconds": op.load_seconds, "memory_after_load": gpu_memory_mib()}
    torch.cuda.reset_peak_memory_stats()
    for name, fn in (("structure", lambda: stage_structure(op)), ("one_call", lambda: stage_one_call(op, picks[0])),
                     ("experiments", lambda: stage_experiments(op, picks, args.seeds))):
        t1 = time.perf_counter()
        try:
            result[name] = fn()
        except Exception as error:  # noqa: BLE001 - record the error and run the next stage
            import traceback
            result["errors"][name] = traceback.format_exc()
            print(result["errors"][name], file=sys.stderr)
        result.setdefault("stage_seconds", {})[name] = time.perf_counter() - t1
        print(f"[real_model] stage {name}: {time.perf_counter() - t1:.1f} s", flush=True)
    result["memory_inference"] = gpu_memory_mib()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rounded(result), indent=1) + "\n")
    print(f"[real_model] wrote {out_path}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
