# ModelOpt inference for two trained policies

## Overview

This folder turns two policies that we trained in this repository into files for fast inference.
The tool is NVIDIA Model Optimizer (ModelOpt), an Apache-2.0 library of NVIDIA.
The method is the guide [Saving & Restoring](https://nvidia.github.io/Model-Optimizer/guides/2_save_load.html).
The code in this folder is ours. ModelOpt, TensorRT and ONNX Runtime are upstream tools.

A quantized model has more parts than the model that the training made.
ModelOpt puts a quantizer in front of each layer and on each weight.
A weight file does not say that these parts exist.
So ModelOpt keeps a second record, the ModelOpt state, with each change and its settings.
The guide has one main rule: restore the architecture from the state first, then load the weights.

The folder does four things for each policy:

1. It quantizes the policy to INT8 with observations that a simulation recorded.
2. It saves the result in the two ways of the guide and proves each restore bit for bit.
3. It exports an ONNX file with Q/DQ nodes and builds a TensorRT engine from it.
4. It measures speed, size and error on a GPU, and the task result in simulation.

One loader reads each file kind: `runtime.load(path)` gives a policy, `policy.predict(obs)` gives the action.

### The policies

| Policy | Kind | Decision | Reason |
|---|---|---|---|
| RP1 humanoid, 24 joints, walking on a flat floor | PPO actor, MLP 243-512-256-128-24, 292,248 parameters | In | Our training run ([`integrations/rp1`](../rp1/README.md)). A CPU simulation gives a task metric. |
| SO-101 arm, pick a cube from a camera image | PPO actor, two convolutions and an MLP, 245,094 parameters | In | Another kind: image input and convolutions. [`slurms/playground_rl.sh`](../../slurms/playground_rl.sh) trained it. |
| SO-101 pick policy without a camera, Digit walking policy | PPO actors, MLP | Out | The same kind as the RP1 policy. They would repeat its result. |
| Vision-language-action transformer (pi0 fine-tune) | Transformer | Out | See [What did not run](#what-did-not-run). |
| Downloaded checkpoints and the ONNX files of other projects | Different kinds | Out | Not our training. This folder covers the models that we trained. |

The repository holds code, numbers and figures only.
The weight files stay in the data folder `$IMV_DATA/modelopt/`.

### Result

GPU: NVIDIA H200 NVL, Slurm job 26171641. One call is one observation, with the copies to the GPU and back.
"RMSE" is the action error against the FP32 baseline on held-out observations.

| Policy | Way to run it | p50 latency | Throughput at batch 1024 | File | Action RMSE | Task result in simulation |
|---|---|---|---|---|---|---|
| RP1 | PyTorch, FP32 (baseline) | 0.073 ms | 6.82 M/s | 8,171 kB | 0 | 0 falls in 20 episodes |
| RP1 | TensorRT, INT8 | 0.051 ms | 9.75 M/s | 651 kB | 0.0154 (2.5 % of the action spread) | 0 falls in 20 episodes |
| SO-101 | PyTorch, FP32 (baseline) | 0.122 ms | 3.63 M/s | 5,096 kB | 0 | 380 of 400 picks |
| SO-101 | TensorRT, INT8 | 0.081 ms | 3.15 M/s | 752 kB | 0.1482 (3.4 % of the action spread) | 371 of 400 picks |

The task result in simulation uses the ONNX files on a CPU, not the engines.
The full tables are in [Verification](#verification).

### What the quantization gives for these small policies

- **Speed: almost nothing.** For the RP1 policy the INT8 engine is 1.11 times as fast as the FP32 engine at batch 1.
  For the SO-101 policy the INT8 engine has 74 % of the FP32 throughput at batch 1024: it is slower.
- **The runtime gives more than the number format.** The FP32 engine is 1.30 and 1.52 times as fast as PyTorch at batch 1.
- **One CPU thread is faster than the GPU for one observation.** ONNX Runtime on one CPU thread needs 0.016 ms for the RP1 policy.
  The fastest GPU row needs 3.1 times as long.
- **The GPU wins with batches.** At batch 1024 the GPU gives 34 and 29 times the throughput of one CPU thread.
- **Size: the ONNX file with INT8 weights is 3.8 times smaller.** The engine is 1.9 and 1.5 times smaller.
- **The cost is the action error.** The RP1 policy walks without a fall with both files. SO-101: 371 of 400 picks with INT8, 380 of 400 with FP32.
- **In PyTorch the quantized model is 4.1 times slower than the baseline.** ModelOpt simulates INT8 with float32 operations.

Our reading of these numbers follows. It is not a statement of NVIDIA.
The reason is the size of the work.
Each policy has about 0.3 million parameters, and a layer has 512 outputs or fewer.
One call spends most of its time on fixed costs.
These are the Python call, two copies and the start of GPU kernels.
INT8 saves time in large matrix products, and these policies have none.
The INT8 engine also has more to do at each layer.
Its layer names show the steps that convert each output to INT8 (`MulMinMaxRounCast`, key `engines.int8.layer_names`).

So the value of this folder is the method, not a speed record.
The same steps apply to a large model, where INT8 pays.

## Core Architecture

```mermaid
flowchart TD
    A[Training checkpoint of the actor] --> B[policies.py: the original model in plain PyTorch]
    O[record_rp1.py and rollout_so101.py: observations from simulation] --> C
    B --> C[optimize.quantize: ModelOpt INT8, max calibration]
    C --> D[mto.save: policy.modelopt.pth]
    C --> E[modelopt_state.pth and weights.pth]
    C --> F[ONNX export: policy_int8.onnx with Q/DQ nodes]
    B --> G[ONNX export: policy_fp32.onnx]
    D --> H[checks.py: restore into a new model, compare the bits]
    E --> H
    F --> I[runtime.build_engine: TensorRT engine with INT8 layers]
    G --> J[TensorRT engine, FP32]
    D --> K[runtime.load and predict]
    F --> K
    I --> K
    J --> K
    K --> L[measure.py: latency, throughput, error]
    F --> M[rollout_rp1.py and rollout_so101.py: task result in simulation]
```

| File | Role |
|---|---|
| [`policies.py`](policies.py) | The two actors as plain PyTorch modules with the layer names of the training. Checkpoint paths. |
| [`optimize.py`](optimize.py) | The ModelOpt steps: `quantize`, `save_full`, `restore_full`, `save_split`, `restore_split`, `export_onnx`. |
| [`checks.py`](checks.py) | The round trip proof and the failure cases. One function, used for the real policies and in the tests. |
| [`runtime.py`](runtime.py) | `load(path)` and `predict(obs)` for each file kind, the TensorRT engine builder, the command line. |
| [`build.py`](build.py) | Makes the files of each policy on a CPU and writes `results/build.json`. |
| [`measure.py`](measure.py) | Times each way to run a policy and writes `results/latency_gpu.json` or `latency_cpu.json`. |
| [`record_rp1.py`](record_rp1.py), [`rollout_rp1.py`](rollout_rp1.py) | RP1 in CPU MuJoCo: record observations, compare policy files. They use [`integrations/rp1`](../rp1/README.md). |
| [`rollout_so101.py`](rollout_so101.py) | SO-101 in CPU MuJoCo: record observations, measure the success rate of an ONNX file. |
| [`figures.py`](figures.py) | Draws the figures from the results files. |
| [`../../slurms/modelopt_inference.sh`](../../slurms/modelopt_inference.sh) | The GPU job: tests, engines, measurement on the GPU and on one CPU thread. |

### The save and restore paths

| Path | Save | Restore | Files |
|---|---|---|---|
| Full | `mto.save(model, f)` | `mto.restore(new_model, f)` | `policy.modelopt.pth` |
| Split | `torch.save(mto.modelopt_state(model), f1)` and `torch.save(model.state_dict(), f2)` | `mto.restore_from_modelopt_state(new_model, modelopt_state_path=f1)`, then `load_state_dict` | `modelopt_state.pth`, `weights.pth` |
| Export | `get_onnx_bytes_and_metadata(...)` | None: the Q/DQ nodes hold the scales | `policy_int8.onnx`, then `policy_int8.engine` |

`new_model` is the original architecture.
`policies.SPECS[name].build()` makes it without the training stack.

### What goes wrong without the ModelOpt state

Each row is a result for the two real policies (`results/build.json`, key `save_restore.cases`) and a test.

| What you do | What occurs |
|---|---|
| Full path, or split path in the right order | The same output bits as before the save, for 10,000 and 4,000 observations |
| `weights.pth` into the original model, `strict=True` | `RuntimeError: Unexpected key(s) ... input_quantizer._amax` |
| `weights.pth` into the original model, `strict=False` | No error. PyTorch drops 8 and 12 scale keys. The policy is the FP32 baseline, bit for bit. |
| The state, then the weights from before the quantization | `ValueError: Negative values in amax` at the first call: the scales have no values |
| `weights.pth` first, then the state | The same `ValueError`, or a wrong output. The outcome can change from run to run. |
| `mto.restore` into a model with another layer size | `RuntimeError: size mismatch` |
| `mto.restore` into a model that has quantizers | `AssertionError: Model already has modelopt state!` |

The third row is the dangerous one.
The load succeeds and the policy runs, but it is not the optimized model.
Its actions differ from the INT8 policy by up to 0.149 (RP1) and 1.083 (SO-101).

## Prerequisites

| Item | Value |
|---|---|
| GPU | NVIDIA, compute capability 7.5 or higher. The CUDA 13 packages have no code for older GPUs. |
| Python environment | A uv environment outside the repository, in `$IMV_DATA/modelopt/venv` |
| Tools | [pixi](https://pixi.sh) on `PATH`. `pixi exec uv` gives uv. |
| Simulation environments | RP1: [`integrations/rp1/install_env.sh`](../rp1/install_env.sh). SO-101: the install block of [`slurms/playground_rl.sh`](../../slurms/playground_rl.sh). |
| Checkpoints | The two training runs. Variables: `MODELOPT_RP1_CHECKPOINT`, `MODELOPT_SO101_VISION_CHECKPOINT`. Defaults: [`policies.py`](policies.py). |

Versions of the measured environment (`results/latency_gpu.json`, key `versions`):

| Package | Version |
|---|---|
| Python | 3.12.16 |
| PyTorch | 2.15.0+cu132 |
| nvidia-modelopt | 0.48.0 |
| ONNX, ONNX Runtime (GPU build) | 1.21.0, 1.30.0 |
| TensorRT (`tensorrt-cu13`) | 11.5.0.63 |
| NumPy | 2.5.5 |

Install the environment. Run the block from the root of the repository.

```bash
source tools/env.sh
mkdir -p "$IMV_DATA/modelopt"
export UV_CACHE_DIR=$IMV_DATA/modelopt/uv_cache
pixi exec uv venv --python 3.12 "$IMV_DATA/modelopt/venv"
pixi exec uv pip install --python "$IMV_DATA/modelopt/venv/bin/python" \
    "nvidia-modelopt[onnx]==0.48.0" torch==2.15.0 onnxruntime-gpu==1.30.0 tensorrt-cu13==11.5.0.63 \
    matplotlib pytest pyyaml "transformers>=5.5,<5.19"
```

`transformers` is only for one test of the Hugging Face path.
The extra `torch` of older install lines does not exist in ModelOpt 0.48.0.

Give the SO-101 simulation environment an ONNX Runtime. The folder is an overlay, so the environment does not change.

```bash
source tools/env.sh
export UV_CACHE_DIR=$IMV_DATA/modelopt/uv_cache
pixi exec uv pip install --python third_party/mujoco_playground/.venv/bin/python \
    --target "$IMV_DATA/modelopt/ort_overlay" --no-deps onnxruntime==1.32.0
```

## Quickstart

Run each block from the root of the repository.

1. Run the tests. They need no checkpoint and no GPU.

   ```bash
   source tools/env.sh
   PYTHONNOUSERSITE=1 "$IMV_DATA/modelopt/venv/bin/python" -m pytest integrations/modelopt_inference/tests -q
   ```

2. Record the observations of the two policies in CPU MuJoCo.

   ```bash
   source tools/env.sh
   DATA=$IMV_DATA/modelopt/data
   "$IMV_DATA/rp1/venv/bin/python" integrations/modelopt_inference/record_rp1.py --out "$DATA/rp1_flat_obs.npz"
   MUJOCO_GL=egl third_party/mujoco_playground/.venv/bin/python \
       integrations/modelopt_inference/rollout_so101.py --record "$DATA/so101_vision_obs.npz"
   ```

3. Build the model files on a CPU.

   ```bash
   source tools/env.sh
   PYTHONNOUSERSITE=1 "$IMV_DATA/modelopt/venv/bin/python" -m integrations.modelopt_inference.build
   ```

4. Submit the GPU job.

   ```bash
   tools/submit.sh slurms/modelopt_inference.sh
   ```

5. Measure the task result of the ONNX files in simulation.

   ```bash
   source tools/env.sh
   ART=$IMV_DATA/modelopt/artifacts
   "$IMV_DATA/rp1/venv/bin/python" integrations/modelopt_inference/rollout_rp1.py \
       --policies "$ART/rp1_flat/policy_fp32.onnx" "$ART/rp1_flat/policy_int8.onnx"
   for SEED in 0 1 2 3; do
       for KIND in fp32 int8; do
           MUJOCO_GL=egl PYTHONPATH=$IMV_DATA/modelopt/ort_overlay third_party/mujoco_playground/.venv/bin/python \
               integrations/modelopt_inference/rollout_so101.py --policy "$ART/so101_vision/policy_$KIND.onnx" \
               --episodes 100 --seed "$SEED" \
               --out "integrations/modelopt_inference/results/rollout_so101_${KIND}_seed$SEED.json"
       done
   done
   ```

6. Draw the figures.

   ```bash
   source tools/env.sh
   PYTHONNOUSERSITE=1 "$IMV_DATA/modelopt/venv/bin/python" -m integrations.modelopt_inference.figures
   ```

7. Run one policy file from the command line.

   ```bash
   source tools/env.sh
   PYTHONNOUSERSITE=1 "$IMV_DATA/modelopt/venv/bin/python" -m integrations.modelopt_inference.runtime \
       "$IMV_DATA/modelopt/artifacts/rp1_flat/policy_int8.onnx" \
       --obs "$IMV_DATA/modelopt/data/rp1_flat_obs.npz" --rows 2
   ```

   The command prints one JSON line with the runtime, the sizes, the time and the actions.

## API/Interface

### Load and predict

```python
from integrations.modelopt_inference import runtime

policy = runtime.load("policy_int8.onnx", device="cuda")   # or "cpu"
action = policy.predict(obs)                                # (D,) -> (A,), or (B, D) -> (B, A), float32
```

| File that `load` gets | What runs | Needs |
|---|---|---|
| `*.onnx` | ONNX Runtime, CPU or CUDA provider | `onnxruntime` |
| `*.engine` | TensorRT engine, GPU only | `tensorrt`, PyTorch for the GPU memory |
| A file of `mto.save` | `mto.restore` into the original model: simulated INT8 | `nvidia-modelopt`, and the policy name |
| An rsl_rl training checkpoint | The FP32 baseline in PyTorch | The policy name |

The policy name is a key of `policies.SPECS`: `rp1_flat` or `so101_vision`.
Give it as `model="rp1_flat"`, or keep `manifest.json` beside the file.
A PyTorch file needs the name because a restore starts from the original architecture.
An ONNX file and an engine need no name and no ModelOpt.

| Call | Use |
|---|---|
| `runtime.load(path, model=None, device="cpu")` | One loader for the four file kinds |
| `policy.predict(obs)` | The action for one observation or a batch |
| `runtime.load_split(state_path, weights_path, model, device="cpu")` | The split path of the guide |
| `runtime.build_engine(onnx_path, engine_path, max_batch=1024)` | A TensorRT engine for batches of 1 to `max_batch` |
| `optimize.quantize(model, calib_obs, recipe="int8")` | Post-training quantization with ModelOpt |
| `optimize.save_full`, `restore_full`, `save_split`, `restore_split` | The four calls of the guide |
| `optimize.export_onnx(model, sample_obs, path, int8_weights=False)` | ONNX with Q/DQ nodes and a free batch size |
| `checks.round_trip_report(build, baseline, quantized, obs, workdir)` | The proof and the failure cases as a dict |

Command line: `python -m integrations.modelopt_inference.runtime FILE [--model NAME] [--device cpu|cuda] [--obs FILE] [--rows N]`.

### One observation

| Policy | Layout of the float32 vector | Action |
|---|---|---|
| `rp1_flat` | 243 values: 3 frames of 81 values, in the layout of the RP1 deploy config | 24 joint targets |
| `so101_vision` | 801 values: 33 state values, then the image 3 x 16 x 16 in channel, row, column order | 6 values: 5 arm joints and the gripper |

### Recipes

A recipe is a ModelOpt config (`optimize.recipe_config`). The error is the simulated INT8 error (RMSE of the actions).

| Recipe | Change to `mtq.INT8_DEFAULT_CFG` | Quantizers, RP1 | RMSE, RP1 | Quantizers, SO-101 | RMSE, SO-101 |
|---|---|---|---|---|---|
| `int8` | None: INT8 weights for each output channel, INT8 input of each layer | 8 | 0.0154 | 12 | 0.1482 |
| `int8_fp_first_input` | The first layer reads its input in FP32 | 7 | 0.0107 | 11 | 0.1482 |
| `int8_weights_only` | No input quantizers | 4 | 0.0043 | 6 | 0.0240 |

The files of this folder use `int8`, with all recorded calibration observations (10,000 and 4,000).

### Use in a server

A server needs only `runtime.load` at its start and `predict` for each request.
[`integrations/serving_reliability`](../serving_reliability/README.md) serves the same SO-101 policy with a NumPy or PyTorch back end.
Its observation layout is the layout of `so101_vision`, so the two agree without a conversion.
A back end for it can keep one `runtime.load(...)` object and call `predict` on the batch of each request.
The engine file is specific to the GPU model and the TensorRT version, so build it on the server GPU.

## Verification

### Claims and evidence

| Claim | Evidence | File | Slurm job |
|---|---|---|---|
| Our PyTorch modules are the trained actors | Largest action difference 1.2e-06 (RP1, against the ONNX export of the training) and 1.3e-05 (SO-101, against the rsl_rl actor) | `results/build.json`, `our_module_vs_training_stack` | None (CPU) |
| `mto.save` and `mto.restore` return the optimized model | `torch.equal` is true on 10,000 and 4,000 held-out observations | `results/build.json`, `save_restore.cases.full_restore`; test `test_full_save_restores_bitwise` | None (CPU); the tests also ran in job 26171641 |
| The split path returns the optimized model | The same check | `save_restore.cases.split_restore`; test `test_split_save_restores_bitwise` | None (CPU) |
| Weights without the state give the baseline, without an error | Bitwise equal to the FP32 baseline | `save_restore.cases.weights_only_not_strict` | None (CPU) |
| The ONNX file has Q/DQ nodes and INT8 weights | 4 Q and 8 DQ nodes (RP1), 6 and 12 (SO-101) | `results/build.json`, `onnx` | None (CPU) |
| The engine has INT8 layers | 5 of 6 layers (RP1), 12 of 16 (SO-101) | `results/latency_gpu.json`, `engines` | 26171641 |
| The simulation in PyTorch predicts the error of the engine | RMSE 0.0154 and 0.0154 (RP1), 0.1482 and 0.1482 (SO-101) | `results/build.json`, `results/latency_gpu.json` | 26171641 |
| Latency and throughput | The tables below | `results/latency_gpu.json`, `results/latency_cpu.json` | 26171641 |
| A second job gives the same times | Each p50 value within 5 % | `results/latency_gpu_first_run.json` | 26171595 |
| The task result with the INT8 files | RP1: 0 falls in 20 episodes for both files. SO-101: 371 of 400 picks against 380 of 400. The difference is 1.3 standard errors: no clear loss. | `results/rollout_rp1.json`, `results/rollout_so101_*.json` | None (CPU) |
| The measured files are the built files | No SHA-256 difference to `manifest.json` | `results/latency_gpu.json`, `files_differ_from_manifest` | 26171641 |

### Speed on the GPU

NVIDIA H200 NVL, node pseudonym `node-cf22`, Slurm job 26171641, 5000 timed calls at batch 1 and 500 at batch 1024.

RP1 walking policy:

| Way to run the policy | p50, ms | p95, ms | p99, ms | Throughput, batch 1 | p50 at batch 1024, ms | Throughput, batch 1024 | File | Action RMSE |
|---|---|---|---|---|---|---|---|---|
| PyTorch, FP32 checkpoint (baseline) | 0.073 | 0.078 | 0.081 | 13,551 /s | 0.151 | 6.82 M/s | 8,171 kB | 0.0000 |
| PyTorch, `mto.restore` (simulated INT8) | 0.300 | 0.309 | 0.312 | 3,315 /s | 0.384 | 2.66 M/s | 1,190 kB | 0.0154 |
| ONNX Runtime, FP32 | 0.060 | 0.068 | 0.070 | 16,266 /s | 0.135 | 7.53 M/s | 1,173 kB | 0.0002 |
| ONNX Runtime, INT8 Q/DQ | 0.099 | 0.104 | 0.108 | 10,066 /s | 0.174 | 5.86 M/s | 311 kB | 0.0154 |
| TensorRT, FP32 | 0.056 | 0.059 | 0.062 | 17,614 /s | 0.127 | 8.08 M/s | 1,253 kB | 0.0002 |
| TensorRT, INT8 Q/DQ | 0.051 | 0.052 | 0.055 | 19,617 /s | 0.105 | 9.75 M/s | 651 kB | 0.0154 |

SO-101 pick policy:

| Way to run the policy | p50, ms | p95, ms | p99, ms | Throughput, batch 1 | p50 at batch 1024, ms | Throughput, batch 1024 | File | Action RMSE |
|---|---|---|---|---|---|---|---|---|
| PyTorch, FP32 checkpoint (baseline) | 0.122 | 0.128 | 0.130 | 8,171 /s | 0.281 | 3.63 M/s | 5,096 kB | 0.0000 |
| PyTorch, `mto.restore` (simulated INT8) | 0.511 | 0.519 | 0.523 | 1,953 /s | 0.666 | 1.54 M/s | 1,003 kB | 0.1482 |
| ONNX Runtime, FP32 | 0.143 | 0.152 | 0.154 | 6,951 /s | 0.292 | 3.50 M/s | 985 kB | 0.0009 |
| ONNX Runtime, INT8 Q/DQ | 0.183 | 0.188 | 0.191 | 5,454 /s | 0.352 | 2.90 M/s | 267 kB | 0.1481 |
| TensorRT, FP32 | 0.080 | 0.083 | 0.086 | 12,447 /s | 0.232 | 4.26 M/s | 1,147 kB | 0.0006 |
| TensorRT, INT8 Q/DQ | 0.081 | 0.084 | 0.087 | 12,338 /s | 0.324 | 3.15 M/s | 752 kB | 0.1482 |

![Latency and throughput on the GPU](figures/latency_gpu.png)

The FP32 rows of ONNX Runtime and TensorRT have a small error on the GPU and none on the CPU.
A probable reason is TF32 arithmetic, which the two runtimes use by default. We did not test this.
The PyTorch row of the checkpoint shows the size of the full training file: actor, critic and optimizer.

### Speed on one CPU thread

AMD EPYC 9555 64-Core Processor, the same node and job. Label: CPU.

RP1 walking policy:

| Way to run the policy | p50, ms | p95, ms | p99, ms | Throughput, batch 1 | p50 at batch 1024, ms | Throughput, batch 1024 | File | Action RMSE |
|---|---|---|---|---|---|---|---|---|
| PyTorch, FP32 checkpoint (baseline) | 0.046 | 0.047 | 0.052 | 21,542 /s | 11.241 | 0.09 M/s | 8,171 kB | 0.0000 |
| PyTorch, `mto.restore` (simulated INT8) | 0.506 | 0.512 | 0.515 | 1,973 /s | 12.539 | 0.08 M/s | 1,190 kB | 0.0154 |
| ONNX Runtime, FP32 | 0.016 | 0.017 | 0.020 | 61,295 /s | 3.531 | 0.29 M/s | 1,173 kB | 0.0000 |
| ONNX Runtime, INT8 Q/DQ | 0.047 | 0.048 | 0.052 | 21,105 /s | 3.759 | 0.27 M/s | 311 kB | 0.0154 |

SO-101 pick policy:

| Way to run the policy | p50, ms | p95, ms | p99, ms | Throughput, batch 1 | p50 at batch 1024, ms | Throughput, batch 1024 | File | Action RMSE |
|---|---|---|---|---|---|---|---|---|
| PyTorch, FP32 checkpoint (baseline) | 0.110 | 0.115 | 0.116 | 9,085 /s | 19.637 | 0.05 M/s | 5,096 kB | 0.0000 |
| PyTorch, `mto.restore` (simulated INT8) | 0.712 | 0.719 | 0.721 | 1,405 /s | 22.566 | 0.05 M/s | 1,003 kB | 0.1482 |
| ONNX Runtime, FP32 | 0.021 | 0.021 | 0.025 | 48,412 /s | 6.980 | 0.15 M/s | 985 kB | 0.0000 |
| ONNX Runtime, INT8 Q/DQ | 0.050 | 0.052 | 0.055 | 19,827 /s | 9.714 | 0.11 M/s | 267 kB | 0.1482 |

![Latency and throughput on one CPU thread](figures/latency_cpu.png)

On the CPU the INT8 ONNX file is 2.9 and 2.4 times slower than the FP32 file at batch 1.

### Size

![File sizes](figures/size.png)

| File | RP1 | SO-101 |
|---|---|---|
| Training checkpoint | 8,171 kB | 5,096 kB |
| `policy.modelopt.pth` (`mto.save`) | 1,190 kB | 1,003 kB |
| `modelopt_state.pth` | 7 kB | 9 kB |
| `weights.pth` | 1,183 kB | 993 kB |
| `policy_fp32.onnx` | 1,173 kB | 985 kB |
| `policy_int8.onnx` (INT8 weights) | 311 kB | 267 kB |
| The same export with float weights and Q/DQ nodes | 1,186 kB | 1,002 kB |
| TensorRT engine, FP32 | 1,253 kB | 1,147 kB |
| TensorRT engine, INT8 | 651 kB | 752 kB |

A save in PyTorch is not smaller after the quantization: the weights stay float32.
The state file is small, because it holds settings and no weights.

### Accuracy cost

| Measure | RP1 | SO-101 |
|---|---|---|
| Held-out observations | 10,000 from 20 episodes | 4,000 from 20 episodes |
| Spread of the baseline actions (standard deviation) | 0.628 | 4.367 |
| INT8 action error, RMSE | 0.0154 | 0.1482 |
| INT8 action error, largest | 0.149 | 1.083 |
| RMSE as a share of the spread | 2.5 % | 3.4 % |

Task result of the RP1 policy in CPU MuJoCo: 20 episodes of 10 s.
Each episode has one velocity command. Both files get the same seeds.

| File | Falls | RMS velocity error (forward, side, turn) |
|---|---|---|
| `policy_fp32.onnx` | 0 | 0.047, 0.119, 0.058 |
| `policy_int8.onnx` | 0 | 0.049, 0.120, 0.061 |

Task result of the SO-101 policy in CPU MuJoCo: 4 runs of 100 episodes for each file.
One episode has 200 steps. The cells give the successful picks.

| File | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Total | Success rate |
|---|---|---|---|---|---|---|
| `policy_fp32.onnx` | 96 | 93 | 98 | 93 | 380 of 400 | 0.950 |
| `policy_int8.onnx` | 91 | 96 | 90 | 94 | 371 of 400 | 0.927 |

The runs of the two files do not share their episodes: the simulation draws its own random start.
The standard error of the difference of the two rates is 0.017.
The difference of 2.2 points is 1.3 standard errors.
These episodes do not show a loss, and they do not exclude a small one.

### Calibration data

![Error against the calibration set](figures/calibration.png)

The first steps of a recording are the start of one episode, where the robot stands still.
A calibration with only these steps gives scales that are too small.
For the RP1 policy the error is then more than ten times larger.
Max calibration follows the largest value, so the error of the SO-101 policy does not fall steadily with more data.
Numbers: `results/build.json`, key `calibration_study`.

### Checks to run

| Check | Command, from the root of the repository | Result on 2026-12-08 |
|---|---|---|
| Tests, ModelOpt environment | `"$IMV_DATA/modelopt/venv/bin/python" -m pytest integrations/modelopt_inference/tests -q` | 34 passed, 1 skipped |
| Tests, default environment without ModelOpt | `pixi run --frozen -e pora python -m pytest integrations/modelopt_inference/tests -q` | 8 passed, 27 skipped |
| No private names | `pixi run --frozen -e pora python tools/public_export.py check integrations/modelopt_inference` | 0 findings |

### What did not run

| Item | State | Reason |
|---|---|---|
| A transformer policy (pi0 fine-tune) | Not tried | It needs the lerobot environment and a calibration pipeline for images and text. The Hugging Face plug-in of ModelOpt patches `transformers` and `diffusers` classes, and a lerobot policy is not one of them. Its base model has its own license terms, which a release of files must follow. |
| ONNX export with the Dynamo exporter | Fails | `TorchExportError` at a data-dependent branch of the quantizer (`tensor_quant.py`), with PyTorch 2.15.0 and ModelOpt 0.48.0. The files use the TorchScript exporter of the same helper. |
| TensorRT provider of ONNX Runtime | Not possible in this environment | ONNX Runtime 1.30.0 links `libnvinfer.so.10`. The environment has TensorRT 11.5. We use the TensorRT Python API directly. |
| FP16 engines | Not built | TensorRT 11.5 has no FP16 builder flag. An FP16 engine needs an FP16 ONNX file. |
| Other calibration algorithms (SmoothQuant, MSE) on the GPU | Not measured | Only the simulated error of three recipes is in `results/build.json`. |
| Quantization-aware training | Not done | The RP1 policy keeps its task result, and the SO-101 runs show no clear loss. |
| Task result with the TensorRT engines | Not run | The simulations run on a CPU with the ONNX files. The engines show the same action error on the held-out observations. |
| Other GPU models | Not measured | One GPU model: NVIDIA H200 NVL. |
| A real robot | Not run | Simulation only. |
