# SPDX-License-Identifier: Apache-2.0
"""One Kubernetes node with all GPUs of this machine, without root.

integrations/pipeline_k8s gives the cluster: the official control plane, kubelet and containerd. This file adds the
three parts that NVIDIA publishes for GPUs in Kubernetes:

    nvidia-ctk                 writes a list of the GPUs and the driver files (the CDI specification)
    nvidia-container-runtime   starts a container and puts its GPU and the driver files into it
    k8s-device-plugin          tells Kubernetes how many GPUs the node has, and which pod gets which one
"""
import os
import pathlib
import subprocess
import sys
import time

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline_k8s"))

from cluster import PAUSE, Cluster  # noqa: E402

POLICY, PLUGIN = "localhost/policy:1", "localhost/k8s-device-plugin:v0.20.2"
NODE = "worker-1"


def data() -> pathlib.Path:
    return pathlib.Path(os.environ["GPU_SERVING_HOME"])


def compute_only(spec: dict) -> dict:
    """Keep what a computation needs. This cluster has one user and one group, so it cannot give a container the
    display devices (/dev/dri belongs to the group `video`), and it has its own /run."""
    for edits in [spec["containerEdits"], *(d["containerEdits"] for d in spec["devices"])]:
        edits.pop("additionalGids", None)
        edits["deviceNodes"] = [{"path": n["path"]} for n in edits.get("deviceNodes", []) if "/dri/" not in n["path"]]
        edits["mounts"] = [m for m in edits.get("mounts", []) if not m["hostPath"].startswith("/run/")]
        edits["hooks"] = [h for h in edits.get("hooks", []) if not any("/dri/" in a for a in h["args"])]
    return spec


def gpu_list(toolkit: pathlib.Path) -> str:
    """The GPUs of this machine and the driver files, as a CDI specification."""
    listing = subprocess.run([str(toolkit / "nvidia-ctk"), "--quiet", "cdi", "generate", f"--nvidia-cdi-hook-path={toolkit}/nvidia-cdi-hook"],
                             capture_output=True, text=True, check=True).stdout
    return yaml.safe_dump(compute_only(yaml.safe_load(listing)))


class GpuCluster(Cluster):
    images = (("pause.tar", PAUSE), ("device-plugin.tar", PLUGIN), ("policy.tar", POLICY))

    def __init__(self, shared: dict[str, pathlib.Path], cpus: int, verbose: bool = True):
        super().__init__(shared, workers=1, cpus=cpus, verbose=verbose)
        self.toolkit = data() / "bin"

    def archive(self, file: str) -> pathlib.Path:
        return data() / file if (data() / file).exists() else super().archive(file)

    def runtime(self, name: str) -> str:
        folder = self.node_dir(name)
        (folder / "cdi").mkdir()
        (folder / "cdi" / "nvidia.yaml").write_text(gpu_list(self.toolkit))
        config = folder / "config" / "nvidia-container-runtime"
        config.mkdir(parents=True)
        (config / "config.toml").write_text(
            f'[nvidia-container-cli]\nno-cgroups = true\n'
            f'[nvidia-container-runtime]\nmode = "cdi"\nruntimes = ["{folder}/crun"]\n'
            f'[nvidia-container-runtime.modes.cdi]\ndefault-kind = "nvidia.com/gpu"\nspec-dirs = ["{folder}/cdi"]\n'
            f'[nvidia-ctk]\npath = "{self.toolkit}/nvidia-ctk"\n')
        (folder / "run").mkdir()
        os.environ["XDG_CONFIG_HOME"] = str(folder / "config")       # nvidia-container-runtime looks here
        os.environ["XDG_RUNTIME_DIR"] = str(folder / "run")          # `kubectl exec` needs a folder that it can write
        return str(self.toolkit / "nvidia-container-runtime")

    def start(self) -> None:
        begin = time.time()
        super().start()
        self.start_proxy(NODE, one_segment=True)                     # gives the Service `policy` its address
        self.apply_file(HERE / "manifests" / "device-plugin.yaml")
        self.wait(self.gpus, 60, "GPU on the node")
        self.started_s["gpus"] = time.time() - begin
        self.say(f"Kubernetes sees {self.gpus()} GPUs after {self.started_s['gpus']:.0f} s")

    def gpus(self) -> int:
        return int(self.api.get(f"/api/v1/nodes/{NODE}")["status"]["allocatable"].get("nvidia.com/gpu", 0))


if __name__ == "__main__":
    print(gpu_list(data() / "bin"))
