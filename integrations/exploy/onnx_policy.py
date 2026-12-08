"""Run an exploy ONNX file with ONNX Runtime (ours).

This module needs numpy and onnxruntime only. It does not import torch, mjlab or exploy.
Thus the same code runs on a robot computer that has no simulator.

Facts about the exploy file format, with their source in ``third_party/exploy``:

* The file has one ``If`` node. The branch depends on ``ctx.step_count % decimation``
  (``python/exploy/exporter/core/utils/onnx.py:45-115``).
* Step count 0 runs the full graph: observations, actor, action processing
  (``python/exploy/exporter/core/exporter.py:127-139``).
* Other step counts run the action processing only (``exporter.py:57-64``).
* Each memory element is one input ``memory.<name>.in`` and one output ``memory.<name>.out``
  (``python/exploy/exporter/core/components.py:112-145``).
* The outputs ``actions`` and ``obs`` come first (``exporter.py:210``).
"""

from __future__ import annotations

import pathlib
import time
from collections.abc import Mapping

import numpy as np
import onnxruntime as ort

STEP_COUNT_NAME = "ctx.step_count"
MEMORY_PREFIX = "memory."
MEMORY_IN_SUFFIX = ".in"
MEMORY_OUT_SUFFIX = ".out"

_ORT_TO_NUMPY = {
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_,
}


class ExployOnnxPolicy:
    """Load an exploy ONNX file and run it as a closed-loop controller step.

    The object keeps the memory tensors between calls, as the exploy C++ controller does.
    """

    def __init__(
        self,
        onnx_path: str | pathlib.Path,
        intra_op_threads: int = 1,
        optimize: bool = True,
    ):
        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_op_threads
        options.inter_op_num_threads = 1
        if not optimize:
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.path = pathlib.Path(onnx_path)
        self.session = ort.InferenceSession(
            str(self.path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {node.name: node for node in self.session.get_inputs()}
        self.input_names: list[str] = list(self._inputs)
        self.output_names: list[str] = [node.name for node in self.session.get_outputs()]
        self.metadata: dict[str, str] = dict(self.session.get_modelmeta().custom_metadata_map)
        self.decimation: int = int(self.metadata.get("decimation", "1"))

        self.memory_pairs: list[tuple[str, str]] = []
        for name in self.input_names:
            if name.startswith(MEMORY_PREFIX) and name.endswith(MEMORY_IN_SUFFIX):
                out_name = name[: -len(MEMORY_IN_SUFFIX)] + MEMORY_OUT_SUFFIX
                if out_name not in self.output_names:
                    raise ValueError(f"memory input {name} has no output {out_name}")
                self.memory_pairs.append((name, out_name))
        self._memory: dict[str, np.ndarray] = {}
        self.reset_memory()

    # -- description -------------------------------------------------------------

    @property
    def state_input_names(self) -> list[str]:
        """Input names that the caller must supply (no memory, no step count)."""
        memory_inputs = {name for name, _ in self.memory_pairs}
        return [
            name
            for name in self.input_names
            if name != STEP_COUNT_NAME and name not in memory_inputs
        ]

    def input_shape(self, name: str) -> tuple[int, ...]:
        return tuple(int(dim) for dim in self._inputs[name].shape)

    def input_dtype(self, name: str) -> type:
        return _ORT_TO_NUMPY[self._inputs[name].type]

    def describe(self) -> dict:
        """Return the input and output names with shapes, for a report."""
        return {
            "inputs": {
                name: {"shape": list(node.shape), "type": node.type}
                for name, node in self._inputs.items()
            },
            "outputs": {
                node.name: {"shape": list(node.shape), "type": node.type}
                for node in self.session.get_outputs()
            },
            "decimation": self.decimation,
            "memory_pairs": self.memory_pairs,
        }

    # -- memory ------------------------------------------------------------------

    def reset_memory(self, values: Mapping[str, np.ndarray] | None = None) -> None:
        """Set each memory input to zero, or to the given value."""
        for name, _ in self.memory_pairs:
            if values is not None and name in values:
                self._memory[name] = np.asarray(values[name], dtype=self.input_dtype(name))
            else:
                self._memory[name] = np.zeros(self.input_shape(name), dtype=self.input_dtype(name))

    @property
    def memory(self) -> dict[str, np.ndarray]:
        return dict(self._memory)

    # -- inference ---------------------------------------------------------------

    def _feed(self, inputs: Mapping[str, np.ndarray], step_count: int) -> dict[str, np.ndarray]:
        feed: dict[str, np.ndarray] = {}
        for name in self.input_names:
            if name == STEP_COUNT_NAME:
                feed[name] = np.array(step_count, dtype=np.int32).reshape(self.input_shape(name))
            elif name in self._memory:
                feed[name] = self._memory[name]
            else:
                feed[name] = np.ascontiguousarray(inputs[name], dtype=self.input_dtype(name))
        return feed

    def run(
        self,
        inputs: Mapping[str, np.ndarray],
        step_count: int = 0,
        keep_memory: bool = True,
    ) -> dict[str, np.ndarray]:
        """Run one inference. Return a dict from output name to array.

        ``inputs`` holds the state inputs. Extra keys are ignored.
        With ``keep_memory`` the memory outputs become the memory inputs of the next call.
        """
        results = self.session.run(self.output_names, self._feed(inputs, step_count))
        outputs = dict(zip(self.output_names, results, strict=True))
        if keep_memory:
            for name_in, name_out in self.memory_pairs:
                self._memory[name_in] = outputs[name_out]
        return outputs

    def time_inference(
        self,
        inputs: Mapping[str, np.ndarray],
        step_count: int = 0,
        runs: int = 2000,
        warmup: int = 200,
    ) -> dict[str, float]:
        """Measure the wall time of ``session.run`` for a fixed input. Unit: milliseconds."""
        feed = self._feed(inputs, step_count)
        for _ in range(warmup):
            self.session.run(self.output_names, feed)
        samples = np.empty(runs, dtype=np.float64)
        for i in range(runs):
            start = time.perf_counter_ns()
            self.session.run(self.output_names, feed)
            samples[i] = (time.perf_counter_ns() - start) * 1.0e-6
        return summarize_ms(samples)


def summarize_ms(samples: np.ndarray) -> dict[str, float]:
    """Summarize a latency sample in milliseconds."""
    return {
        "runs": int(samples.size),
        "mean_ms": float(samples.mean()),
        "std_ms": float(samples.std()),
        "p50_ms": float(np.percentile(samples, 50)),
        "p99_ms": float(np.percentile(samples, 99)),
        "max_ms": float(samples.max()),
    }
