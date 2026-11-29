"""Export a trained mjlab policy to one exploy ONNX file (ours).

The file holds the observation code, the trained actor and the action processing.
After the export, the script runs the exploy evaluator: it steps the simulator and the ONNX
file side by side (``third_party/exploy/python/exploy/exporter/core/evaluator.py:184-247``).

Run (CPU, no GPU necessary):

    /data/dust/group/it/crystalsfirst/aytac/exploy/venv/bin/python \
        integrations/exploy/export_trained_policy.py

Outputs in ``--out``: the ONNX file, ``debug/`` (exploy writes three more graphs there) and
``export_report.json``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import digit_export  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", default=digit_export.DEFAULT_TASK)
    parser.add_argument("--checkpoint", default=digit_export.DEFAULT_CHECKPOINT)
    parser.add_argument("--out", default=digit_export.DEFAULT_OUT)
    parser.add_argument("--name", default=digit_export.ONNX_NAME)
    parser.add_argument("--device", default="cpu", help="exploy examples use cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument(
        "--verbose-eval",
        action="store_true",
        help="print the exploy progress bar and the mismatch tables",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import onnx
    import onnxruntime
    from exploy.exporter.core.evaluator import evaluate
    from exploy.exporter.core.exporter import export_environment_as_onnx
    from exploy.exporter.core.session_wrapper import SessionWrapper
    from exploy.exporter.core.utils.onnx import find_dangling_inputs

    start = time.time()
    bundle = digit_export.build_policy_bundle(
        task=args.task, checkpoint=args.checkpoint, device=args.device, seed=args.seed
    )
    print(f"[exploy_export] weight check: {json.dumps(bundle.weight_check)}")

    exportable_env, actor = digit_export.make_exportable(bundle)
    context_manager = exportable_env.context_manager()
    registered_inputs = context_manager.get_input_names()

    export_environment_as_onnx(
        env=exportable_env,
        actor=actor,
        path=out_dir,
        filename=args.name,
        model_source={
            "type": "local_checkpoint",
            "path": str(bundle.checkpoint),
            "sha256": bundle.weight_check["checkpoint_sha256"],
            "iteration": bundle.weight_check["checkpoint_iteration"],
            "task": args.task,
        },
        verbose=False,
    )
    exportable_env.cleanup()
    onnx_path = out_dir / args.name
    export_seconds = time.time() - start

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    dangling = find_dangling_inputs(model, registered_inputs)
    metadata = {prop.key: prop.value for prop in model.metadata_props}

    # exploy evaluator: simulator and ONNX file side by side, tolerance 1e-5.
    session_wrapper = SessionWrapper(
        onnx_folder=out_dir, onnx_file_name=args.name, actor=actor, optimize=True
    )
    with torch.inference_mode():
        export_ok, _ = evaluate(
            env=exportable_env,
            context_manager=context_manager,
            session_wrapper=session_wrapper,
            num_episodes=args.eval_episodes,
            max_episode_steps=args.eval_steps,
            verbose=args.verbose_eval,
            pause_on_failure=False,
        )

    report = {
        "task": args.task,
        "onnx_file": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": digit_export.sha256_of(onnx_path),
        "weight_check": bundle.weight_check,
        "graph_inputs": [node.name for node in model.graph.input],
        "graph_outputs": [node.name for node in model.graph.output],
        "registered_inputs": len(registered_inputs),
        "dangling_inputs": len(dangling),
        "opset": [(o.domain, o.version) for o in model.opset_import],
        "ir_version": model.ir_version,
        "metadata_keys": sorted(metadata),
        "decimation": metadata.get("decimation"),
        "sim_dt": metadata.get("sim_dt"),
        "update_rate": metadata.get("update_rate"),
        "exploy_evaluate": {
            "passed": bool(export_ok),
            "episodes": args.eval_episodes,
            "max_steps_per_episode": args.eval_steps,
            "atol": 1.0e-5,
            "rtol": 1.0e-5,
        },
        "export_seconds": round(export_seconds, 1),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
            "host": platform.node(),
        },
    }
    report_path = out_dir / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[exploy_export] onnx file: {onnx_path} ({report['onnx_bytes']} bytes)")
    print(f"[exploy_export] graph inputs: {len(report['graph_inputs'])}, dropped: {len(dangling)}")
    print(f"[exploy_export] exploy evaluate passed: {export_ok}")
    print(f"[exploy_export] report: {report_path}")

    bundle.vec_env.close()
    if not export_ok:
        print("[exploy_export] FAILED: the ONNX file does not match the simulator")
        return 1
    print("[exploy_export] PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
