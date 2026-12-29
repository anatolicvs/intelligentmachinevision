"""Replay the whole agent update as one CUDA graph.

The OGBench networks are small (4 x 512 MLPs, batch 256). One update launches some hundreds of small GPU kernels,
so the CPU time to launch them is longer than the GPU time to run them. A CUDA graph records the kernels of one
update once and then launches all of them with one call (PyTorch notes, "CUDA Graphs":
https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs).

Rules that make this exact:
  * every step does exactly one update: the first `warmup` steps run eagerly on a side stream (they create the
    Adam state and compile the kernels); the recording step only records, then it replays its own batch;
  * Adam keeps its step counter on the GPU (capturable=True), so the replay advances it;
  * random numbers inside the graph come from the CUDA generator; each replay advances its offset, so each
    replay draws new noise;
  * Python numbers in the update (alpha, discount) are fixed at recording time: make a new GraphedUpdate
    after you change one (the online loop makes a new agent and a new GraphedUpdate).
"""
import torch

KEYS = ("observations", "actions", "rewards", "next_observations", "dones")


def make_optimizers_capturable(agent: torch.nn.Module) -> None:
    for value in vars(agent).values():
        if isinstance(value, torch.optim.Optimizer):
            for group in value.param_groups:
                group["capturable"] = True


class GraphedUpdate:
    def __init__(self, agent: torch.nn.Module, warmup: int = 3):
        self.agent, self.warmup, self.calls = agent, warmup, 0
        self.static, self.graph, self.metrics = None, None, None
        self.stream = torch.cuda.Stream()
        make_optimizers_capturable(agent)

    def _eager(self, batch: dict, step: int) -> dict:
        return self.agent.update(*(batch[k] for k in KEYS), step)

    def __call__(self, batch: dict, step: int) -> dict:
        self.calls += 1
        if self.calls <= self.warmup:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                metrics = self._eager(batch, step)
            torch.cuda.current_stream().wait_stream(self.stream)
            return metrics
        if self.graph is None:
            self.static = {k: batch[k].clone() for k in KEYS}
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.metrics = self._eager(self.static, step)  # recorded, not run
        else:
            for k in KEYS:
                self.static[k].copy_(batch[k])
        self.graph.replay()
        return self.metrics
