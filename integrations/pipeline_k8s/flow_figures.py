# SPDX-License-Identifier: Apache-2.0
"""Flow charts of README.md in this folder, as tile figures (tools/flow_figure.py).

Regenerate: python3 -m tools.readme_figures all --area integrations/pipeline_k8s/flow_figures
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid

DOC = "integrations/pipeline_k8s/README.md"

ENTRIES = [
    Entry(
        DOC,
        grid(
            "pipeline-k8s-two-paths", "One image definition, two schedulers",
            "Top row: Containerfile, one build without root, the image archive, containerd, an Indexed Job with a kubelet "
            "on each node, shard files, merge and comparison with the result file in git. Bottom row: the same archive "
            "becomes a SIF, and a Slurm array runs it and writes the same shard files.",
            (
                S("def", "Containerfile", "input", "doc", "MuJoCo and worker.py", col=0, row=0),
                S("arc", "Archive", "data", "box", "one layer, files of root", sub2="r2s-bench.tar", col=1, row=0),
                S("job", "Indexed Job", "step", "server", "real kubelets, containerd", sub2="manifests/benchmark.yaml", col=3, row=0),
                S("shard", "Shard files", "data", "folder", "50 seeds, 5 frictions", col=4, row=0),
                S("merge", "Merge", "guard", "shield", "each episode against git", col=5, row=0),
                S("sif", "SIF", "data", "box", "same archive, one file", sub2="r2s-bench.sif", col=2, row=1),
                S("arr", "Slurm array", "step", "stack", "Apptainer or Singularity", sub2="slurms/pipeline_array.sh", col=3, row=1),
            ),
            (
                E("def", "arc"), E("arc", "job"), E("job", "shard"), E("shard", "merge"),
                E("arc", "sif"), E("sif", "arr"), E("arr", "shard"),
            ),
            pitch=270,
        ),
        caption="Read from left to right. The upper path uses Kubernetes, the lower path uses Slurm; both write the same shard files.",
        note="two paths",
    ),
]
