"""The data path of openpi for LIBERO: one frame through each transform, and the actions back.

Run it with the Python environment of openpi. It needs no GPU and no model weights:

    python -m integrations.openpi.data_path --dataset DIR --assets DIR --out integrations/openpi/results/data_path.json

For each training config it builds the transform lists exactly as `create_trained_policy` does
(openpi policies/policy_config.py:77-89), applies them one at a time, and records what each one did.
Then it sends the normalized actions through the output transforms and compares with the dataset.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib

import numpy as np

from .real_model import load_frame


def describe(value) -> dict:
    """A short record of one value: enough to see what a transform changed."""
    if isinstance(value, str):
        return {"type": "text", "value": value}
    array = np.asarray(value)
    record = {"shape": list(array.shape), "dtype": str(array.dtype)}
    if array.dtype == np.bool_:
        record["true"] = int(array.sum())
    elif array.ndim >= 3 and array.shape[-1] == 3:  # an image
        record.update(min=float(array.min()), max=float(array.max()), mean=float(array.mean()))
    elif np.issubdtype(array.dtype, np.integer):
        record["first"] = [int(v) for v in array.ravel()[:12]]
    else:
        first = array.reshape(-1, array.shape[-1])[0] if array.ndim >= 1 else array.reshape(1)
        record["first_row"] = [round(float(v), 5) for v in first[:9]]
        if array.ndim >= 1 and array.shape[-1] > 9:
            record["rest_abs_max"] = float(np.max(np.abs(array[..., 9:])))
    return record


def flat(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flat(value, name + "/"))
        else:
            out[name] = describe(value)
    return out


def walk(chain, data: dict) -> tuple[list[dict], dict]:
    stages = []
    for transform in chain:
        data = transform(data)
        stages.append({"transform": type(transform).__name__, "data": flat(data)})
    return stages, data


def trace_config(config_name: str, assets: pathlib.Path, frame: dict, horizon_check: bool = True) -> dict:
    from openpi import transforms as _transforms
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import config as _config

    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    norm_stats = _checkpoints.load_norm_stats(assets, data_config.asset_id)
    horizon = config.model.action_horizon
    sample = {"image": frame["image"].copy(), "wrist_image": frame["wrist_image"].copy(),
              "state": frame["state"].copy(), "actions": frame["actions"][:horizon].copy(), "prompt": frame["prompt"]}
    quantiles = data_config.use_quantile_norm
    inputs = [*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs,
              _transforms.Normalize(norm_stats, use_quantiles=quantiles), *data_config.model_transforms.inputs]
    outputs = [*data_config.model_transforms.outputs, _transforms.Unnormalize(norm_stats, use_quantiles=quantiles),
               *data_config.data_transforms.outputs, *data_config.repack_transforms.outputs]
    start = {"transform": "dataset sample", "data": flat(sample)}
    stages_in, model_inputs = walk(inputs, copy.deepcopy(sample))
    # The model returns normalized, padded actions. Here: the exact training target, so the way back must give
    # the actions of the dataset again.
    model_out = {"state": np.asarray(model_inputs["state"]).copy(), "actions": np.asarray(model_inputs["actions"]).copy()}
    stages_out, robot = walk(outputs, model_out)
    back = np.asarray(robot["actions"])
    stats = {key: {"mean": [round(float(v), 5) for v in s.mean], "std": [round(float(v), 5) for v in s.std],
                   "q01": [round(float(v), 5) for v in s.q01], "q99": [round(float(v), 5) for v in s.q99]}
             for key, s in norm_stats.items()}
    return {
        "config": config_name,
        "model_type": config.model.model_type.value,
        "action_horizon": horizon, "action_dim_model": config.model.action_dim,
        "max_token_len": config.model.max_token_len,
        "state_in_prompt": bool(getattr(config.model, "discrete_state_input", False)),
        "normalization": "quantiles q01 and q99 to [-1, 1]" if quantiles else "mean and standard deviation",
        "norm_stats": stats,
        "input_transforms": [type(t).__name__ for t in inputs],
        "output_transforms": [type(t).__name__ for t in outputs],
        "inputs": [start, *stages_in],
        "outputs": [{"transform": "model output", "data": flat(model_out)}, *stages_out],
        "round_trip_max_abs_error": float(np.max(np.abs(back - frame["actions"][:horizon]))),
    }


def prompt_formats(frame: dict, state_normalized: np.ndarray) -> dict:
    """The two prompt formats of the tokenizer (openpi models/tokenizer.py:22-48), as token pieces."""
    import sentencepiece

    from openpi.models import tokenizer as _tokenizer
    from openpi.shared import download

    path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
    sp = sentencepiece.SentencePieceProcessor(model_proto=path.read_bytes())
    out = {}
    for name, max_len, state in (("pi0: text only", 48, None), ("pi0.5 with the state in the text", 200,
                                                                 state_normalized)):
        tokens, mask = _tokenizer.PaligemmaTokenizer(max_len).tokenize(frame["prompt"], state)
        ids = [int(t) for t in np.asarray(tokens)[np.asarray(mask)]]
        out[name] = {"slots": max_len, "tokens_used": len(ids), "text": sp.decode(ids),
                     "pieces": [sp.id_to_piece(i) for i in ids]}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, type=pathlib.Path)
    parser.add_argument("--assets", required=True, type=pathlib.Path, help="assets folder of the pi05_libero checkpoint")
    parser.add_argument("--delta-assets", type=pathlib.Path, default=None,
                        help="assets folder with the statistics of pi0_libero_low_mem_finetune (delta actions)")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=40)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)

    frame = load_frame(args.dataset, args.episode, args.frame, 50)
    results = {"frame": {"dataset": "physical-intelligence/libero", "episode": args.episode, "frame": args.frame,
                         "prompt": frame["prompt"]},
               "configs": {"pi05_libero": trace_config("pi05_libero", args.assets, frame)}}
    if args.delta_assets is not None and args.delta_assets.exists():
        name = "pi0_libero_low_mem_finetune"
        results["configs"][name] = trace_config(name, args.delta_assets, frame)
    state_row = results["configs"]["pi05_libero"]["inputs"][-1]["data"]["state"]["first_row"]
    results["prompt_formats"] = prompt_formats(frame, np.asarray(state_row[:8], dtype=np.float32))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"[data_path] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
