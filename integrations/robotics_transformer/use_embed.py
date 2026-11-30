"""Embed one instruction with the Universal Sentence Encoder (large, version 5) through tensorflow_hub (ours).

RT-1 reads this 512-number vector as observation["natural_language_embedding"] (policy_specs.pbtxt:98-111).
The RT-1 repository does not compute it. The OXE RT-1-X colab uses the same model (cell index 12, counted from 0, of
third_party/open_x_embodiment/colabs/Minimal_example_for_running_inference_using_RT_1_X_TF_using_tensorflow_datasets.ipynb).
The first run downloads the model into $TFHUB_CACHE_DIR (internet needed). Its size on disk is in
integrations/robotics_transformer/results/disk_usage.json, key rt1_home.tfhub_cache. Run in the RT-1 environment:

  TFHUB_CACHE_DIR="$RT1_HOME/tfhub_cache" "$RT1_HOME/venv/bin/python" integrations/robotics_transformer/use_embed.py \
      "pick coke can" OUT.npy OUT.json
"""

import json
import sys
import time

T0 = time.perf_counter()
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import tensorflow_hub as hub  # noqa: E402

T_IMPORT = time.perf_counter() - T0
HANDLE = "https://tfhub.dev/google/universal-sentence-encoder-large/5"


def main() -> None:
    text, out_npy, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
    t0 = time.perf_counter()
    model = hub.load(HANDLE)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    emb = model([text]).numpy()
    t_embed = time.perf_counter() - t0
    np.save(out_npy, emb[0].astype(np.float32))
    result = {
        "handle": HANDLE, "text": text, "shape": list(emb.shape), "dtype": str(emb.dtype),
        "l2_norm": round(float(np.linalg.norm(emb[0])), 6),
        "versions": {"tensorflow": tf.__version__, "tensorflow_hub": hub.__version__},
        "timing_s": {"import": round(T_IMPORT, 2), "load": round(t_load, 2), "embed": round(t_embed, 3)},
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    print(f"[use_embed] {text!r}: shape {result['shape']}, L2 norm {result['l2_norm']}, load {result['timing_s']['load']} s")


if __name__ == "__main__":
    main()
