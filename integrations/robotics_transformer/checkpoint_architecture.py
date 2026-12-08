"""The Transformer size of each released RT-1 checkpoint, from the variable shapes of its training checkpoint (ours).

The index file ckpt-N.index holds the name and the shape of every variable. This script reads only the index, so it
also works for the truncated rt1multirobot data file. Run in the RT-1 environment of install_env.sh:

  "$RT1_HOME/venv/bin/python" integrations/robotics_transformer/checkpoint_architecture.py \
      integrations/robotics_transformer/results/checkpoint_architecture.json
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "third_party" / "robotics_transformer" / "trained_checkpoints"
NET = "agent/_actor_network/"
SUFFIX = "/.ATTRIBUTES/VARIABLE_VALUE"


def summary(prefix: Path) -> dict:
    shapes = {k[len(NET):-len(SUFFIX)]: v for k, v in tf.train.load_checkpoint(str(prefix)).get_variable_to_shape_map().items()
              if k.startswith(NET) and k.endswith(SUFFIX) and "OPTIMIZER_SLOT" not in k}
    layers = {int(i) for k in shapes for i in re.findall(r"^_transformer/_layers/(\d+)/", k)}
    query = shapes["_transformer/_layers/0/mha1/_query_dense/kernel"]
    parts = {}
    for k, s in shapes.items():
        part = k.split("/")[0] if not k.startswith("_image_tokenizer") else "/".join(k.split("/")[:2])
        parts[part] = parts.get(part, 0) + int(np.prod(s))
    return {
        "training_checkpoint": prefix.name,
        "network_variables": len(shapes),
        "network_elements": int(sum(int(np.prod(s)) for s in shapes.values())),
        "elements_by_part": dict(sorted(parts.items())),
        "transformer_layers": len(layers),
        "model_width": shapes["_transformer/_token_emb/kernel"][1],
        "attention_heads": query[1],
        "key_dim_per_head": query[2],
        "feed_forward_kernel": shapes["_transformer/_layers/0/ff/kernel"],
        "position_embedding_kernel": shapes["_transformer/_position_emb/kernel"],
        "output_kernel": shapes["_transformer/_output_tokens/kernel"],
        "action_token_embedding_kernel": shapes["_action_token_emb/kernel"],
    }


def main() -> None:
    out = Path(sys.argv[1])
    result = {"tensorflow": tf.__version__, "checkpoints": {}}
    for folder in sorted(p for p in ROOT.iterdir() if (p / "saved_model.pb").is_file()):
        result["checkpoints"][folder.name] = summary(next(folder.glob("ckpt-*.index")).with_suffix(""))
        c = result["checkpoints"][folder.name]
        print(f"[rt1_arch] {folder.name}: {c['transformer_layers']} layers, width {c['model_width']}, "
              f"{c['attention_heads']} heads of {c['key_dim_per_head']}, {c['network_elements']} elements")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
