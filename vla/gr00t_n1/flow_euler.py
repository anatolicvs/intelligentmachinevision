"""The flow-matching sampler of GR00T N1, written again: K Euler steps over a predicted velocity.

Upstream: gr00t/model/action_head/flow_matching_action_head.py:322-376 (n1-release). Paper: arXiv 2503.14734, Sec. 2.1.

    x_0 ~ N(0, I)                    noise, shape (B, H, action_dim)
    tau_k = k / K                    k = 0 .. K-1
    b_k = floor(1000 * tau_k)        the integer time bucket that the networks see
    x_{k+1} = x_k + (1/K) v(x_k, b_k)

    python -m vla.gr00t_n1.flow_euler --out results/flow_euler_check.json    # GPU check against the real head
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable

import torch

NUM_BUCKETS = 1000


def time_bucket(k: int, num_steps: int, num_buckets: int = NUM_BUCKETS) -> int:
    """floor(num_buckets * k / num_steps) in integer arithmetic."""
    return (num_buckets * k) // num_steps


def euler_sample(velocity: Callable[[torch.Tensor, int], torch.Tensor], noise: torch.Tensor, num_steps: int,
                 num_buckets: int = NUM_BUCKETS) -> torch.Tensor:
    """Integrate dx/dtau = v(x, tau) from tau = 0 (noise) to tau = 1 (action) with num_steps Euler steps."""
    x = noise
    dt = 1.0 / num_steps
    for k in range(num_steps):
        x = x + dt * velocity(x, time_bucket(k, num_steps, num_buckets))
    return x


def gr00t_velocity(head, vl_embeds: torch.Tensor, state: torch.Tensor, embodiment_id: torch.Tensor):
    """The velocity field v(x, b) of an upstream FlowmatchingActionHead, for fixed backbone features and state.

    Token layout: [1 state token, H action tokens]. The DiT cross-attends to the vision-language tokens and
    gets the time bucket through AdaLN. The decoder output of the last H tokens is the velocity.
    """
    state_tokens = head.state_encoder(state, embodiment_id)
    horizon = head.config.action_horizon

    def v(x: torch.Tensor, bucket: int) -> torch.Tensor:
        t = torch.full((x.shape[0],), bucket, device=x.device)
        action_tokens = head.action_encoder(x, t, embodiment_id)
        if head.config.add_pos_embed:
            pos = torch.arange(action_tokens.shape[1], dtype=torch.long, device=x.device)
            action_tokens = action_tokens + head.position_embedding(pos).unsqueeze(0)
        tokens = torch.cat((state_tokens, action_tokens), dim=1)
        out = head.model(hidden_states=tokens, encoder_hidden_states=vl_embeds, timestep=t)
        return head.action_decoder(out, embodiment_id)[:, -horizon:]

    return v


def sample_like_upstream(head, vl_embeds, state, embodiment_id, num_steps: int, seed: int) -> torch.Tensor:
    """Draw the noise exactly as upstream get_action does (one torch.randn after manual_seed), then integrate."""
    torch.manual_seed(seed)
    noise = torch.randn(size=(vl_embeds.shape[0], head.config.action_horizon, head.config.action_dim),
                        dtype=vl_embeds.dtype, device=vl_embeds.device)
    return euler_sample(gr00t_velocity(head, vl_embeds, state, embodiment_id), noise, num_steps)


def check_real_head(out: str, steps=(1, 2, 4, 8, 16), seeds=(0, 1, 2)) -> dict:
    """Ours against upstream get_action on the real GR00T-N1-2B head, with backbone features of a demo frame."""
    from transformers.feature_extraction_utils import BatchFeature

    from vla.gr00t_n1 import common, pins

    policy = common.load_policy()
    dataset = common.load_dataset(pins.demo_dir(), policy)
    obs = dataset.get_step_data(0, 0)
    from gr00t.model.policy import unsqueeze_dict_values

    model = policy.model
    rows = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        normalized = policy.apply_transforms(unsqueeze_dict_values(obs))
        bb_in, ah_in = model.prepare_input(normalized)
        bb = model.backbone(bb_in)
        for k in steps:
            model.action_head.num_inference_timesteps = k
            for seed in seeds:
                torch.manual_seed(seed)
                ref = model.action_head.get_action(bb, ah_in)["action_pred"].float()
                ours = sample_like_upstream(model.action_head, bb.backbone_features, ah_in.state,
                                            ah_in.embodiment_id, k, seed).float()
                rows.append({"steps": k, "seed": seed, "max_abs_diff": float((ref - ours).abs().max()),
                             "max_abs_action": float(ref.abs().max())})
    model.action_head.num_inference_timesteps = pins.DENOISING_STEPS_DEFAULT
    result = {"source": "flow_euler.check_real_head", "env": common.env_info(),
              "backbone_tokens": int(bb.backbone_features.shape[1]),
              "backbone_dim": int(bb.backbone_features.shape[2]),
              "dtype": str(bb.backbone_features.dtype), "rows": rows,
              "max_abs_diff_all": max(r["max_abs_diff"] for r in rows)}
    common.write_json(out, result)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = check_real_head(args.out)
    print(f"[flow_euler] max |ours - upstream| over {len(res['rows'])} runs: {res['max_abs_diff_all']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
