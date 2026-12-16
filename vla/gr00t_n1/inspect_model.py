"""Open GR00T-N1-2B: module sizes, the settings that shape a call, and every tensor of one call on demo data.

    python -m vla.gr00t_n1.inspect_model --out results/inspect.json
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from vla.gr00t_n1 import common, pins


def n_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def shape_of(v):
    if isinstance(v, (np.ndarray, torch.Tensor)):
        return {"shape": list(v.shape), "dtype": str(v.dtype)}
    if isinstance(v, list):
        return {"list": v}
    return {"value": str(v)}


def run(out: str) -> dict:
    common.seed_all(pins.NOISE_SEED)
    policy = common.load_policy()
    dataset = common.load_dataset(pins.demo_dir(), policy)
    model = policy.model
    bb = model.backbone.model
    head = model.action_head
    dit_cfg = head.model.config

    sizes = {
        "total": n_params(model),
        "vision_tower": n_params(bb.vision_model),
        "mlp1_vision_to_llm": n_params(bb.mlp1),
        "llm_kept_layers": n_params(bb.language_model),
        "backbone_linear_2048_to_1536": n_params(model.backbone.linear),
        "dit": n_params(head.model),
        "state_encoder": n_params(head.state_encoder),
        "action_encoder": n_params(head.action_encoder),
        "action_decoder": n_params(head.action_decoder),
        "position_embedding": n_params(head.position_embedding),
    }
    n_cat = head.state_encoder.layer1.W.shape[0]
    per_embodiment = (sizes["state_encoder"] + sizes["action_encoder"] + sizes["action_decoder"]) // n_cat
    settings = {
        "llm_layers_in_config": bb.config.llm_config.num_hidden_layers,
        "llm_layers_kept": len(bb.language_model.model.layers),
        "llm_hidden": bb.config.llm_config.hidden_size,
        "vision_layers": bb.config.vision_config.num_hidden_layers,
        "vision_hidden": bb.config.vision_config.hidden_size,
        "image_tokens_per_frame": int(bb.num_image_token),
        "dit_layers": dit_cfg.num_layers,
        "dit_heads": dit_cfg.num_attention_heads,
        "dit_head_dim": dit_cfg.attention_head_dim,
        "dit_interleave_self_attention": bool(dit_cfg.interleave_self_attention),
        "dit_block_kinds": ["self" if (i % 2 == 1 and dit_cfg.interleave_self_attention) else "cross"
                            for i in range(dit_cfg.num_layers)],
        "dit_norm_type": dit_cfg.norm_type,
        "action_horizon": head.config.action_horizon,
        "max_action_dim": head.config.action_dim,
        "max_state_dim": head.config.max_state_dim,
        "num_embodiment_slots": int(n_cat),
        "params_per_embodiment_slot": int(per_embodiment),
        "num_timestep_buckets": head.config.num_timestep_buckets,
        "num_inference_timesteps_in_config": int(model.config.action_head_cfg["num_inference_timesteps"]),
        "num_inference_timesteps_used": int(head.num_inference_timesteps),
        "noise_beta_alpha": head.config.noise_beta_alpha,
        "noise_beta_beta": head.config.noise_beta_beta,
        "noise_s": head.config.noise_s,
        "weights_dtype": str(next(model.parameters()).dtype),
    }

    # Which embodiment slots did pre-training change? Upstream initializes W ~ 0.02 N(0, 1) and b = 0
    # (flow_matching_action_head.py:70-71). A slot that training never used keeps b = 0.
    slots = []
    for i in range(n_cat):
        layers = {"state_l1": head.state_encoder.layer1, "action_w1": head.action_encoder.W1,
                  "decoder_l2": head.action_decoder.layer2}
        slots.append({"slot": i, **{f"{k}_W_std": round(float(m.W[i].float().std()), 5) for k, m in layers.items()},
                      **{f"{k}_b_absmax": round(float(m.b[i].float().abs().max()), 5) for k, m in layers.items()}})
    settings["slots_with_nonzero_bias"] = [r["slot"] for r in slots
                                           if any(r[k] > 0 for k in r if k.endswith("_b_absmax"))]

    from gr00t.model.policy import unsqueeze_dict_values

    obs = dataset.get_step_data(0, 0)
    raw = {k: shape_of(v) for k, v in obs.items()}
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        normalized = policy.apply_transforms(unsqueeze_dict_values(dict(obs)))
        bb_in, ah_in = model.prepare_input(normalized)
        bb_out = model.backbone(bb_in)
        common.seed_all(pins.NOISE_SEED)
        pred = model.action_head.get_action(bb_out, ah_in)["action_pred"]
    model_in = {k: shape_of(v) for k, v in normalized.items()}
    ids = normalized["input_ids"][0].tolist()
    tok = policy._modality_transform.transforms[-1].vlm_processor.tokenizer
    img_id = bb.img_context_token_id
    prompt = tok.decode([i for i in ids if i != img_id], skip_special_tokens=False)
    common.seed_all(pins.NOISE_SEED)
    action = policy.get_action(dict(obs))
    # A batch of 8 copies: row 0 gets the noise of the single call; rows 1..7 get other noise.
    common.seed_all(pins.NOISE_SEED)
    many = policy.get_action(common.batch_obs(obs, 8))
    batch_check = {"row0_vs_single_max_abs_diff": max(float(np.abs(many[k][0] - v).max()) for k, v in action.items()),
                   "rows_other_noise_max_abs_diff": max(float(np.abs(many[k][1:] - many[k][:1]).max())
                                                        for k in action)}
    state_mask = normalized["state_mask"][0, 0].cpu().numpy()
    n_act = int(sum(v.shape[-1] for v in action.values()))   # the decoder also fills the padded dims after n_act
    result = {
        "source": "inspect_model.run", "env": common.env_info(), "model": f"{pins.MODEL_REPO}@{pins.MODEL_REVISION}",
        "param_count": sizes, "settings": settings, "embodiment_slots": slots,
        "call": {
            "episode": 0, "step": 0,
            "raw_observation": raw,
            "model_input": model_in,
            "embodiment_id": int(normalized["embodiment_id"].reshape(-1)[0]),
            "state_dims_used": int(state_mask.sum()),
            "prompt_without_image_tokens": prompt,
            "image_context_tokens": int(sum(1 for i in ids if i == img_id)),
            "sequence_length": len(ids),
            "backbone_features": shape_of(bb_out["backbone_features"]),
            "action_pred_normalized": shape_of(pred),
            "action_dims_used": n_act,
            "action_pred_range_used_dims": [float(pred[..., :n_act].float().min()), float(pred[..., :n_act].float().max())],
            "action_pred_range_padded_dims": [float(pred[..., n_act:].float().min()),
                                              float(pred[..., n_act:].float().max())],
            "action_groups": {k: shape_of(v) for k, v in action.items()},
            "batch_of_8": batch_check,
        },
    }
    common.write_json(out, result)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = run(a.out)
    print(f"[inspect] {r['param_count']['total']:,} parameters; action groups "
          f"{ {k: v['shape'] for k, v in r['call']['action_groups'].items()} }")
    return 0


if __name__ == "__main__":
    sys.exit(main())
