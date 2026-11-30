"""Inspect the three released RT-1 checkpoints without running them (ours).

For each folder in third_party/robotics_transformer/trained_checkpoints/: the TensorFlow version that wrote
saved_model.pb, the signatures, the number of model variables and their elements, and a read of every tensor of the
SavedModel variables and of the training checkpoint ckpt-N. A short data file makes the reads fail.
Run in the RT-1 environment of install_env.sh, from the repository root:

  "$RT1_HOME/venv/bin/python" integrations/robotics_transformer/inspect_checkpoints.py \
      integrations/robotics_transformer/results/inspect_checkpoints.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.core.protobuf import saved_model_pb2

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "third_party" / "robotics_transformer" / "trained_checkpoints"
LFS_POINTER = b"version https://git-lfs.github.com/spec"


def saved_model_info(folder: Path) -> dict:
    sm = saved_model_pb2.SavedModel()
    sm.ParseFromString((folder / "saved_model.pb").read_bytes())
    meta = sm.meta_graphs[0]
    return {"tensorflow_version": meta.meta_info_def.tensorflow_version, "tags": list(meta.meta_info_def.tags),
            "signatures": sorted(meta.signature_def.keys())}


def read_all_tensors(prefix: Path) -> dict:
    t0 = time.perf_counter()
    reader = tf.train.load_checkpoint(str(prefix))
    shapes = reader.get_variable_to_shape_map()
    ok, failed, first_error = 0, 0, None
    for name in sorted(shapes):
        try:
            reader.get_tensor(name)
            ok += 1
        except Exception as err:  # noqa: BLE001 - count the failures and keep going
            failed += 1
            if first_error is None:
                first_error = [name, type(err).__name__, str(err).splitlines()[0][:160]]
    data_files = sorted(prefix.parent.glob(prefix.name + ".data-*"))
    # Model weights: "model_variables/N" in a SavedModel, "agent/_actor_network/..." in a training checkpoint.
    # The rest: the object graph, train_step or global_step, save_counter, and the Adam slots of agent/_actor_optimizer.
    model = {n: s for n, s in shapes.items() if n.startswith(("model_variables/", "agent/_actor_network/"))}
    return {"prefix": str(prefix.relative_to(ROOT)), "tensors": len(shapes), "read_ok": ok, "read_failed": failed,
            "first_error": first_error, "data_file_bytes": sum(p.stat().st_size for p in data_files),
            "data_file_is_lfs_pointer": any(p.read_bytes().startswith(LFS_POINTER) for p in data_files if p.stat().st_size < 1024),
            "model_variables": len(model), "model_elements": int(sum(int(np.prod(s)) for s in model.values())),
            "seconds": round(time.perf_counter() - t0, 1)}


def main() -> None:
    out = Path(sys.argv[1])
    result = {"tensorflow": tf.__version__, "checkpoints": {}}
    for folder in sorted(p for p in ROOT.iterdir() if (p / "saved_model.pb").is_file()):
        entry = {"saved_model": saved_model_info(folder), "variables": read_all_tensors(folder / "variables" / "variables")}
        index = next(folder.glob("ckpt-*.index"), None)
        if index is not None:
            entry["training_checkpoint"] = read_all_tensors(index.with_suffix(""))
        result["checkpoints"][folder.name] = entry
        print(f"[rt1_inspect] {folder.name}: written by TF {entry['saved_model']['tensorflow_version']}, "
              f"variables {entry['variables']['read_ok']}/{entry['variables']['tensors']} readable, "
              f"{entry['variables']['model_elements']} elements; training checkpoint "
              f"{entry.get('training_checkpoint', {}).get('read_ok')}/{entry.get('training_checkpoint', {}).get('tensors')} readable",
              flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
