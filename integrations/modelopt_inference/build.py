"""Build the inference files of each policy with ModelOpt. This step runs on a CPU.

    python -m integrations.modelopt_inference.build [--models rp1_flat so101_vision]

For each policy the script does these steps:
  1  load the trained actor and compare it with the actions that the training stack gave
  2  quantize it to INT8 with ModelOpt; the calibration data are recorded observations
  3  save it in the two ways of the guide, restore it in each way, and compare (checks.py)
  4  export two ONNX files: full precision, and INT8 with Q/DQ nodes
  5  measure the error of other recipes and of smaller calibration sets

Inputs:  DATA/<model>_obs.npz from record_rp1.py and rollout_so101.py
Outputs: OUT/<model>/ with the files and manifest.json; RESULTS (default results/build.json)
Defaults: DATA $IMV_DATA/modelopt/data, OUT $IMV_DATA/modelopt/artifacts.
"""

import argparse
import hashlib
import json
import os
import pathlib
import platform
import time

import numpy as np
import torch

from . import checks, optimize, policies, runtime

HERE = pathlib.Path(__file__).resolve().parent
DATA_ROOT = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "modelopt"
RECIPE = "int8"
STUDY_SIZES = (128, 512, 2048)


def versions():
    import modelopt
    import onnx
    import onnxruntime

    return {"python": platform.python_version(), "torch": torch.__version__, "nvidia-modelopt": modelopt.__version__,
            "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__, "numpy": np.__version__}


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def node_alias():
    """The pseudonym of this computer. The scripts set it; a host name never goes into a results file."""
    return os.environ.get("IMV_NODE_ALIAS", "not recorded")


def load_data(data_dir, name):
    path = pathlib.Path(data_dir) / f"{name}_obs.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Record it first: see the README, section Quickstart.")
    with np.load(path) as data:
        return {key: (json.loads(str(data[key])) if key == "meta" else data[key]) for key in data.files}


def fake_quant_error(spec, calib, heldout, y_base, recipe):
    model = optimize.quantize(policies.load_baseline(spec), calib, recipe)
    return {"active_quantizers": optimize.quantizer_count(model),
            **checks.error_stats(checks.run(model, heldout), y_base)}


def build_model(name, data_dir, out_dir):
    spec = policies.SPECS[name]
    out = pathlib.Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(data_dir, name)
    calib, heldout = data["calib_obs"], torch.from_numpy(data["heldout_obs"])
    start = time.perf_counter()

    baseline = policies.load_baseline(spec)
    y_base = checks.run(baseline, heldout)
    result = {
        "title": spec.title, "kind": spec.kind, "parameters": policies.parameter_count(baseline),
        "obs_dim": baseline.obs_dim, "action_dim": baseline.action_dim,
        "training_checkpoint_bytes": spec.checkpoint().stat().st_size,
        "observations": data["meta"],
        "action_std_heldout": float(y_base.std()),
        "our_module_vs_training_stack": checks.error_stats(y_base, data["heldout_actions"]),
    }

    quantized = optimize.quantize(policies.load_baseline(spec), calib, RECIPE)
    result["recipe"] = {"name": RECIPE, "text": optimize.RECIPES[RECIPE], "calibration_samples": int(len(calib)),
                        "active_quantizers": optimize.quantizer_count(quantized)}
    result["save_restore"] = checks.round_trip_report(spec.build, baseline, quantized, heldout, out)
    result["fake_quant_vs_baseline"] = checks.error_stats(checks.run(quantized, heldout), y_base)

    exports = {}
    for label, model, int8_weights in (("policy_fp32.onnx", baseline, False), ("policy_int8.onnx", quantized, True),
                                       ("policy_int8_qdq_weights.onnx", quantized, False)):
        path = optimize.export_onnx(model, heldout, out / label, int8_weights)
        actions = runtime.load(path, device="cpu").predict(heldout.numpy())
        reference = y_base if model is baseline else checks.run(quantized, heldout)
        exports[label] = {"bytes": path.stat().st_size, **optimize.onnx_summary(path),
                          "onnxruntime_cpu_vs_pytorch_source": checks.error_stats(actions, reference),
                          "onnxruntime_cpu_vs_baseline": checks.error_stats(actions, y_base)}
    (out / "policy_int8_qdq_weights.onnx").unlink()  # kept only as a size and node-count comparison
    result["onnx"] = exports

    result["recipes_fake_quant_vs_baseline"] = {
        recipe: fake_quant_error(spec, calib, heldout, y_base, recipe) for recipe in optimize.RECIPES}
    rng = np.random.default_rng(0)
    study = []
    for size in (*STUDY_SIZES, len(calib)):
        picks = {"first": np.arange(size)} if size == len(calib) else {
            "first": np.arange(size), "spread": np.sort(rng.choice(len(calib), size, replace=False))}
        for how, index in picks.items():
            row = fake_quant_error(spec, calib[index], heldout, y_base, RECIPE)
            study.append({"samples": int(size), "selection": "all" if size == len(calib) else how,
                          "rmse": row["rmse"], "max_abs": row["max_abs"]})
    result["calibration_study"] = study

    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(out.iterdir())
             if p.name != runtime.MANIFEST and p.suffix != ".engine"}
    manifest = {"model": name, "title": spec.title, "obs_dim": baseline.obs_dim, "action_dim": baseline.action_dim,
                "recipe": RECIPE, "calibration_samples": int(len(calib)), "versions": versions(), "files": files,
                "note": "weights of a policy trained in this repository; not for redistribution with the code"}
    (out / runtime.MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    result["files"] = files
    result["build_seconds"] = round(time.perf_counter() - start, 1)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=sorted(policies.SPECS), choices=sorted(policies.SPECS))
    parser.add_argument("--data", type=pathlib.Path, default=DATA_ROOT / "data")
    parser.add_argument("--out", type=pathlib.Path, default=DATA_ROOT / "artifacts")
    parser.add_argument("--results", type=pathlib.Path, default=HERE / "results" / "build.json")
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    payload = {"generated_by": "integrations/modelopt_inference/build.py", "device": "cpu", "host": node_alias(),
               "versions": versions(), "models": {}}
    for name in args.models:
        payload["models"][name] = build_model(name, args.data, args.out)
        cases = payload["models"][name]["save_restore"]["cases"]
        print(f"[build] {name}: full restore bitwise {cases['full_restore'].get('bitwise_equal')}, "
              f"split restore bitwise {cases['split_restore'].get('bitwise_equal')}, "
              f"INT8 error rmse {payload['models'][name]['fake_quant_vs_baseline']['rmse']:.4f}", flush=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[build] wrote {args.results} and {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
