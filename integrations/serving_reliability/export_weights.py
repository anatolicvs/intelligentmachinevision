"""Export the actor of an rsl_rl SO101PickCubeVision checkpoint to one .npz file, then check it.

Needs PyTorch and rsl_rl (the MuJoCo Playground environment). The check builds the
actor with rsl_rl's own CNNModel class, loads the checkpoint, and compares its output
with the NumPy forward pass of policy_net.py and with the torch module of backends.py.

  python -m integrations.serving_reliability.export_weights --checkpoint RUN/model_2999.pt --out actor.npz
"""

import argparse
import json

import numpy as np

from . import backends, policy_net


def weights_from_state_dict(state):
    """rsl_rl actor_state_dict -> the arrays of policy_net.layer_names()."""
    get = lambda key: state[key].detach().cpu().numpy().astype(np.float32)  # noqa: E731
    weights = {"norm_mean": get("obs_normalizer._mean").reshape(-1), "norm_std": get("obs_normalizer._std").reshape(-1)}
    for i in range(len(policy_net.CONVS)):
        weights[f"conv{i}_w"], weights[f"conv{i}_b"] = get(f"cnns.camera.{2 * i}.weight"), get(f"cnns.camera.{2 * i}.bias")
    for i in range(len(policy_net.HIDDEN) + 1):
        weights[f"fc{i}_w"], weights[f"fc{i}_b"] = get(f"mlp.{2 * i}.weight"), get(f"mlp.{2 * i}.bias")
    return weights


def rsl_rl_actor(state):
    """The actor as rsl_rl builds it for training, with the checkpoint loaded."""
    import tensordict
    import torch
    from rsl_rl.models import CNNModel

    obs = tensordict.TensorDict({"policy": torch.zeros(1, policy_net.STATE_DIM),
                                 "camera": torch.zeros(1, *policy_net.IMAGE_SHAPE)}, batch_size=[1])
    cnn_cfg = {"output_channels": [c for c, _, _ in policy_net.CONVS], "kernel_size": [k for _, k, _ in policy_net.CONVS],
               "stride": [s for _, _, s in policy_net.CONVS], "padding": "zeros", "activation": "elu",
               "max_pool": False, "global_pool": "none"}
    actor = CNNModel(obs, {"actor": ["policy", "camera"]}, "actor", policy_net.ACTION_DIM,
                     hidden_dims=list(policy_net.HIDDEN), activation="elu", obs_normalization=True,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0},
                     cnn_cfg={"camera": cnn_cfg})
    actor.load_state_dict(state)
    return actor.eval()


def check(state, weights, samples=256, seed=1):
    """Largest absolute difference between the three forward passes on the same inputs."""
    import tensordict
    import torch

    obs = policy_net.sample_observations(weights, samples, seed)
    ours_numpy = policy_net.forward(weights, obs)
    with torch.inference_mode():
        ours_torch = backends.build_torch_actor(weights)(torch.from_numpy(obs)).numpy()
        batch = tensordict.TensorDict(
            {"policy": torch.from_numpy(obs[:, :policy_net.STATE_DIM]),
             "camera": torch.from_numpy(obs[:, policy_net.STATE_DIM:]).reshape(-1, *policy_net.IMAGE_SHAPE)},
            batch_size=[samples])
        reference = rsl_rl_actor(state)(batch).numpy()
    return {"samples": samples,
            "max_abs_diff_numpy_vs_rsl_rl": float(np.abs(ours_numpy - reference).max()),
            "max_abs_diff_torch_vs_rsl_rl": float(np.abs(ours_torch - reference).max()),
            "action_abs_mean": float(np.abs(reference).mean())}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    weights = weights_from_state_dict(state)
    report = check(state, weights)
    report["parameters"] = policy_net.parameter_count(weights)
    print(json.dumps(report))
    worst = max(report["max_abs_diff_numpy_vs_rsl_rl"], report["max_abs_diff_torch_vs_rsl_rl"])
    if worst > args.tolerance:
        raise SystemExit(f"export check failed: difference {worst} is above {args.tolerance}")
    policy_net.save_weights(args.out, weights)
    with open(args.out + ".json", "w") as handle:
        json.dump(report, handle, indent=1)
    print(f"[export_weights] wrote {args.out}")


if __name__ == "__main__":
    main()
