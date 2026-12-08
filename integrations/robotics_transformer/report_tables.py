"""Print the result tables of README.md, section Verification, from the JSON files in results/ (ours).

Standard library only. Run from the repository root:

    python3 -I integrations/robotics_transformer/report_tables.py [tests] [checkpoints] [network] [infer] [frames]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
CHECKPOINTS = ("rt1main", "rt1simreal", "rt1multirobot")
KIND_LABELS = {"frames": "8 real frames"}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def numbers(values, digits: int) -> str:
    return ", ".join(f"{v:.{digits}f}" for v in values)


def tests() -> str:
    rows = []
    for name, label in (("upstream_tests.json", "Upstream, RT-1 environment"), ("our_tests_rt1_env.json", "Ours, RT-1 environment"),
                        ("our_tests_pixi.json", "Ours, pixi `default`")):
        r = load(name)
        rows.append([label, r["tests"], r["passed"], r["failed"], r["error"], r["skipped"], r["seconds"]])
    upstream = load("upstream_tests.json")
    per_file = [[f"`{m}`", c.get("passed", 0), c.get("skipped", 0), c.get("failed", 0) + c.get("error", 0)]
                for m, c in upstream["per_file"].items()]
    return (table(["Run", "Tests", "Passed", "Failed", "Error", "Skipped", "Seconds"], rows) + "\n\n"
            + table(["Upstream test file", "Passed", "Skipped", "Failed or error"], per_file))


def checkpoints() -> str:
    insp, arch = load("inspect_checkpoints.json")["checkpoints"], load("checkpoint_architecture.json")["checkpoints"]
    rows = []
    for name in CHECKPOINTS:
        i, a = insp[name], arch[name]
        rows.append([f"`{name}`", i["saved_model"]["tensorflow_version"], i["variables"]["model_variables"],
                     f"{i['variables']['model_elements']:,}", f"{a['transformer_layers']} x {a['model_width']}",
                     f"{i['variables']['read_ok']} of {i['variables']['tensors']}",
                     f"{i['training_checkpoint']['read_ok']} of {i['training_checkpoint']['tensors']}",
                     f"{i['training_checkpoint']['data_file_bytes']:,}"])
    return table(["Checkpoint", "Written by TF", "Model variables", "Parameters", "Layers x width",
                  "SavedModel tensors read", "Training checkpoint tensors read", "Training data file [bytes]"], rows)


def network() -> str:
    p = load("network_checks.json")["params"]
    rows = [["All parameters", f"{p['all_variables']:,}"], ["Trainable", f"{p['trainable']:,}"],
            ["Not trainable", f"{p['non_trainable']:,}"],
            ["Image tokenizer, trainable", f"{p['image_tokenizer_trainable']:,}"],
            ["Image tokenizer: EfficientNet-B3 with its FiLM layers", f"{p['efficientnet_with_inner_film_trainable']:,}"],
            [f"Image tokenizer: the {p['inner_film_layers']} FiLM layers inside the EfficientNet", f"{p['inner_film_trainable']:,}"],
            ["Image tokenizer: 1 x 1 convolution", f"{p['conv1x1_trainable']:,}"],
            ["Image tokenizer: last FiLM layer", f"{p['final_film_trainable']:,}"],
            ["Image tokenizer: TokenLearner", f"{p['token_learner_trainable']:,}"],
            ["Transformer", f"{p['transformer_trainable']:,}"],
            ["Action-token embedding", f"{p['action_token_emb_trainable']:,}"]]
    return table(["Part", "Parameters"], rows)


def infer_rows(name: str, file: str) -> list[list]:
    rows = []
    for kind, run in load(file)["runs"].items():
        tp, det = run["token_parity"], run["determinism_second_episode"]
        values = run["steps"] * tp["values_per_step"]
        os_ = run.get("open_source_vs_savedmodel", {})
        os_cell = "restore fails" if "error" in os_ else f"{os_['steps_with_equal_tokens']} of {run['steps']}"
        os_median = os_.get("timing_s", {}).get("median")
        rows.append([f"`{name}`", KIND_LABELS.get(kind, kind), f"{run['embedding_l2_norm']:.1f}",
                     "yes" if det["actions_equal"] and det["tokens_equal"] else "no",
                     "yes" if run["actions_inside_spec_bounds"] else "no",
                     f"{tp['graph']['values_not_bit_equal']} of {values}", f"{tp['eager']['values_not_bit_equal']} of {values}",
                     ", ".join(map(str, sorted(set(run["mode_tokens"])))), f"{run['timing_s']['median']:.3f}",
                     os_cell, "-" if os_median is None else f"{os_median:.3f}"])
    return rows


def infer() -> str:
    rows = []
    for name in CHECKPOINTS:
        rows += infer_rows(name, f"infer_{name}.json")
        if name == "rt1main" and (RESULTS / "infer_rt1main_oxe.json").is_file():
            rows += infer_rows(name, "infer_rt1main_oxe.json")
    header = ["Checkpoint", "Observation", "Embedding norm", "Same in a 2nd episode", "Inside the bounds",
              "Values not bit-equal, graph mode", "Values not bit-equal, eager mode", "Mode tokens",
              "SavedModel step, median [s]", "Open source: steps with the same tokens", "Open-source step, median [s]"]
    return table(header, rows)


def frames() -> str:
    rows = []
    for step in load("infer_rt1main_oxe.json")["runs"]["frames"]["episode"]:
        a = step["action"]
        rows.append([step["step"], " ".join(map(str, step["tokens"])), numbers(a["world_vector"], 3),
                     numbers(a["rotation_delta"], 3), numbers(a["gripper_closedness_action"], 4),
                     numbers(a["base_displacement_vertical_rotation"], 4), numbers(a["base_displacement_vector"], 4)])
    return table(["Step", "11 tokens", "`world_vector`", "`rotation_delta`", "Gripper", "Base rotation", "Base vector"], rows)


def main(argv: list[str]) -> None:
    funcs = {"tests": tests, "checkpoints": checkpoints, "network": network, "infer": infer, "frames": frames}
    for name in argv or list(funcs):
        print(f"<!-- {name} -->\n{funcs[name]()}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
