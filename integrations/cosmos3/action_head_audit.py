"""Which robot types can a Cosmos 3 checkpoint act for? Read it from the weights (ours).

Plain words: Cosmos 3 has one small table for the way into the model and one for the way out.
Each table has 32 rows, one row for each robot type ("domain"). A row holds the numbers that turn
the 64 action slots of that robot type into a model vector, or back. Training fills a row only when
data of that robot type is in the training set. The bias of a new row is exactly zero
(``cosmos_framework/model/generator/mot/domain_aware_linear.py:53-56``). So a row with a zero bias
has had no training step, and the checkpoint cannot act for that robot type.

    python integrations/cosmos3/action_head_audit.py --checkpoint DIR --json OUT.json

The tool needs ``safetensors`` and ``torch`` (both are in the cosmos environment). It loads only the
two bias tables, a few hundred kilobytes, not the model.

| Layout of the checkpoint | Name of the bias table in | Name of the bias table out |
|---|---|---|
| Framework export (``model-0000N-of-0000M.safetensors``) | ``model.net.action2llm.bias.weight`` | ``model.net.llm2action.bias.weight`` |
| Diffusers layout (``transformer/*.safetensors``) | ``action_proj_in.bias.weight`` | ``action_proj_out.bias.weight`` |
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOMAIN_FILE = REPO / "third_party/cosmos-framework/cosmos_framework/data/generator/action/utils/domain_utils.py"
BIAS_IN = ("action2llm.bias.weight", "action_proj_in.bias.weight")
BIAS_OUT = ("llm2action.bias.weight", "action_proj_out.bias.weight")


def read_domain_names(source: str) -> dict[int, list[str]]:
    """Parse ``EMBODIMENT_TO_DOMAIN_ID`` from the text of ``domain_utils.py``: domain id -> names."""
    start = source.index("EMBODIMENT_TO_DOMAIN_ID")
    block = source[start: source.index("\n}", start)]
    names: dict[int, list[str]] = {}
    for name, number in re.findall(r'^\s*"([^"]+)":\s*(\d+),', block, flags=re.MULTILINE):
        names.setdefault(int(number), []).append(name)
    return names


def trained_rows(bias_norms: list[float]) -> list[int]:
    """Row numbers whose bias is not exactly zero."""
    return [index for index, norm in enumerate(bias_norms) if norm > 0.0]


def weight_files(checkpoint: Path) -> list[Path]:
    """The safetensors files that can hold the action tables."""
    inner = sorted((checkpoint / "transformer").glob("*.safetensors"))
    return inner or sorted(checkpoint.glob("*.safetensors"))


def read_bias_norms(checkpoint: Path) -> dict[str, dict]:
    """Norm of each row of the two bias tables. Keys: ``in`` and ``out``."""
    from safetensors import safe_open

    found: dict[str, dict] = {}
    for path in weight_files(checkpoint):
        with safe_open(str(path), framework="pt") as handle:
            for key in handle.keys():
                for side, suffixes in (("in", BIAS_IN), ("out", BIAS_OUT)):
                    if key.endswith(suffixes):
                        table = handle.get_tensor(key).float()
                        found[side] = {"tensor": key, "file": path.name, "shape": list(table.shape),
                                       "norms": [float(value) for value in table.norm(dim=1)]}
    return found


def audit(checkpoint: Path, domain_names: dict[int, list[str]]) -> dict:
    """Report the robot types with a trained row in both tables."""
    tables = read_bias_norms(checkpoint)
    if set(tables) != {"in", "out"}:
        return {"checkpoint": str(checkpoint), "error": f"action tables not found, got {sorted(tables)}", "trained": []}
    rows_in, rows_out = trained_rows(tables["in"]["norms"]), trained_rows(tables["out"]["norms"])
    both = sorted(set(rows_in) & set(rows_out))
    return {
        "checkpoint": str(checkpoint), "rows": len(tables["in"]["norms"]), "hidden_size": tables["in"]["shape"][1],
        "action_slots": tables["out"]["shape"][1], "tensor_in": tables["in"]["tensor"], "tensor_out": tables["out"]["tensor"],
        "trained_in": rows_in, "trained_out": rows_out, "trained": both,
        "trained_names": {str(row): domain_names.get(row, ["(no name in the domain table)"]) for row in both},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True, help="checkpoint directories")
    parser.add_argument("--ask", nargs="*", default=["libero", "bridge_orig_lerobot", "droid_lerobot", "so101-molmo-midtrain-15hz"],
                        help="robot types to answer for")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    domain_names = read_domain_names(DOMAIN_FILE.read_text())
    ids = {name: number for number, names in domain_names.items() for name in names}
    reports = []
    for checkpoint in args.checkpoint:
        report = audit(checkpoint, domain_names)
        report["answers"] = {name: (ids.get(name) in report["trained"]) for name in args.ask}
        reports.append(report)
        print(f"[action_head_audit] {checkpoint}")
        if "error" in report:
            print(f"[action_head_audit]   {report['error']}")
            continue
        print(f"[action_head_audit]   {report['rows']} rows, {report['action_slots']} action slots, hidden size {report['hidden_size']}")
        for row in report["trained"]:
            print(f"[action_head_audit]   trained row {row:2d}: {', '.join(report['trained_names'][str(row)])}")
        print(f"[action_head_audit]   answers: {report['answers']}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(reports, indent=2) + "\n")
    return 1 if any("error" in report for report in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
