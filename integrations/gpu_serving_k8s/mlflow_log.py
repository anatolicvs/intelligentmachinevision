# SPDX-License-Identifier: Apache-2.0
"""Put the result files of this folder into MLflow: one run for each file, with its numbers, its machine and the file itself.

    bash integrations/mlflow_tracking/serve.sh &
    "$IMV_DATA/mlflow/venv/bin/python" -m integrations.gpu_serving_k8s.mlflow_log

A second call adds nothing: a run carries the SHA-256 of its file.
"""
import hashlib
import json
import pathlib

from integrations.mlflow_tracking.track import connect

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
EXPERIMENT = "gpu_serving_k8s"


def numbers(x, name: str = "") -> dict[str, float]:
    """All numbers of a result as metrics. A row of a list gets a name from its settings, for example servers=2,robots=64."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return {}
    if isinstance(x, (int, float)):
        return {name: float(x)}
    out = {}
    for key, value in x.items() if isinstance(x, dict) else enumerate(x):
        if isinstance(x, list) and isinstance(value, dict):
            key = "_".join(f"{k}-{value[k]}" for k in ("engine", "ENGINE", "passes", "PASSES", "servers", "robots") if k in value) or key
        out |= numbers(value, f"{name}/{key}" if name else str(key))
    return out


def main() -> None:
    client = connect()
    found = client.get_experiment_by_name(EXPERIMENT)
    experiment = found.experiment_id if found else client.create_experiment(EXPERIMENT)
    for file in sorted(RESULTS.glob("*.json")):
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        if client.search_runs([experiment], f"tags.sha256 = '{sha}'"):
            print(f"same: {file.name}")
            continue
        result = json.loads(file.read_text())
        machine = result.get("machine", {}) if isinstance(result, dict) else {}
        run = client.create_run(experiment, run_name=file.stem, tags={"sha256": sha, "model": "anatolicvs/diffusion-pusht"}).info.run_id
        for key, value in machine.items():
            client.log_param(run, key, value)
        metrics = {k: v for k, v in numbers(result).items() if not k.startswith(("machine/", "marks/")) and "first_targets" not in k}
        for key, value in metrics.items():
            client.log_metric(run, key, value)
        client.log_artifact(run, str(file))
        client.set_terminated(run)
        print(f"new:  {file.name}, {len(metrics)} numbers")


if __name__ == "__main__":
    main()
