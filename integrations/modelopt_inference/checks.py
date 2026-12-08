"""Checks for save and restore: the proof of the round trip, and the failures without the ModelOpt state.

`round_trip_report` is the one function. `build.py` calls it for each real policy and
the tests call it for a small model. Each case is one way to bring a saved model back:

  full_restore             mto.save, then mto.restore into a new model
  split_restore            ModelOpt state and weights in two files, restored in the right order
  weights_only_strict      the weights without the ModelOpt state, strict load
  weights_only_not_strict  the same with strict=False
  state_with_old_weights   the ModelOpt state with the weights from before the quantization
  weights_before_state     the two files in the wrong order
  other_architecture       mto.restore into a model with a different layer size
"""

import math
import pathlib

import torch

from . import optimize


def run(model, obs):
    with torch.inference_mode():
        return model(obs)


def compare(a, b):
    """How two output tensors differ. `max_abs_diff` is None when an output is not a finite number."""
    diff = float((a - b).abs().max())
    return {"bitwise_equal": bool(torch.equal(a, b)), "max_abs_diff": diff if math.isfinite(diff) else None}


def error_stats(y, y_ref):
    """The error of the outputs `y` against the reference `y_ref` (arrays or tensors, (B, A))."""
    y, y_ref = torch.as_tensor(y, dtype=torch.float64), torch.as_tensor(y_ref, dtype=torch.float64)
    diff = y - y_ref
    rmse = float(diff.pow(2).mean().sqrt())
    return {"rmse": rmse, "mean_abs": float(diff.abs().mean()), "max_abs": float(diff.abs().max()),
            "rmse_relative_to_action_std": rmse / float(y_ref.std())}


def _error(error):
    lines = str(error).strip().splitlines() or [""]
    text = " ".join(line.strip() for line in lines[:2])
    return f"{type(error).__name__}: {text[:260]}"


def _attempt(function):
    """Runs one case. A case that raises is a result, not a crash."""
    try:
        return function()
    except Exception as error:  # each failure mode has its own exception type
        return {"raised": _error(error)}


def round_trip_report(build, baseline, quantized, obs, workdir, other_build=None):
    """Saves `quantized` in both ways, restores it in each way, and compares the outputs.

    build        makes a new model with the original architecture and untrained weights
    baseline     the trained model in full precision
    quantized    the model after `optimize.quantize`
    obs          observations for the comparison, a float32 tensor (B, D)
    other_build  optional: makes a model with a different layer size
    """
    import modelopt.torch.opt as mto

    workdir = pathlib.Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    full, state, weights = workdir / "policy.modelopt.pth", workdir / "modelopt_state.pth", workdir / "weights.pth"
    optimize.save_full(quantized, full)
    optimize.save_split(quantized, state, weights)
    y_base, y_quant = run(baseline, obs), run(quantized, obs)
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    report = {
        "samples": int(len(obs)),
        "quantized_vs_baseline": compare(y_quant, y_base),
        "files": {p.name: p.stat().st_size for p in (full, state, weights)},
        "state_dict_keys": {"baseline": len(baseline.state_dict()), "quantized": len(saved),
                            "quantizer_scales": sum(1 for k in saved if k.endswith("_amax"))},
        "modelopt_modes": [mode for mode, _ in mto.modelopt_state(quantized)["modelopt_state_dict"]],
    }

    def full_restore():
        return compare(run(optimize.restore_full(build(), full), obs), y_quant)

    def split_restore():
        return compare(run(optimize.restore_split(build(), state, weights), obs), y_quant)

    def weights_only_strict():
        build().load_state_dict(saved, strict=True)
        return {"loaded": True}

    def weights_only_not_strict():
        model = build()
        result = model.load_state_dict(saved, strict=False)
        y = run(model, obs)
        return {"ignored_keys": len(result.unexpected_keys), "vs_baseline": compare(y, y_base),
                "vs_quantized": compare(y, y_quant)}

    def state_with_old_weights():
        model = mto.restore_from_modelopt_state(build(), modelopt_state_path=str(state))
        result = model.load_state_dict(baseline.state_dict(), strict=False)
        return {"missing_keys": len(result.missing_keys), "vs_quantized": compare(run(model, obs), y_quant)}

    def weights_before_state():
        model = build()
        model.load_state_dict(saved, strict=False)
        model = mto.restore_from_modelopt_state(model, modelopt_state_path=str(state))
        return {"vs_quantized": compare(run(model, obs), y_quant)}

    cases = {"full_restore": full_restore, "split_restore": split_restore,
             "weights_only_strict": weights_only_strict, "weights_only_not_strict": weights_only_not_strict,
             "state_with_old_weights": state_with_old_weights, "weights_before_state": weights_before_state}
    if other_build is not None:
        cases["other_architecture"] = lambda: compare(run(optimize.restore_full(other_build(), full), obs), y_quant)
    report["cases"] = {name: _attempt(case) for name, case in cases.items()}
    return report
