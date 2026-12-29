# Machine Learning Systems on the cluster: TinyTorch, MLSys·im and measured laws

## Overview

This folder runs the code of the book *Machine Learning Systems* (V. Janapa Reddi, Harvard,
[harvard-edge/cs249r_book](https://github.com/harvard-edge/cs249r_book)) on Slurm nodes.
It also measures the book's quantitative laws on real GPUs.
The six notebooks in [`interactive_math/mlsys/`](../../interactive_math/mlsys/01_iron_law_roofline.py) teach the laws and show these measurements.

The book repository has several parts with different licenses. This folder uses two of them as code:

| Part | What it is | License | Use here |
|---|---|---|---|
| TinyTorch 0.2.3 | A deep-learning framework in NumPy, built in 20 modules, with the `tito` CLI and 7 milestones | MIT (code) | Exported, tested and timed, unchanged |
| MLSys·im 0.3.3 | The analytical model behind the book's numbers, with a hardware registry | Apache-2.0 | Datasheet values and a test oracle |
| Book text, labs, slides, MLPerf EDU | Chapters, marimo labs, decks, benchmarks | CC BY-NC-ND 4.0 or CC BY-NC-SA 4.0 | Cited by chapter and line, never copied |

Two Slurm jobs do the work. A CPU job exports TinyTorch, runs its test suite and its milestones, and times a small policy.
A GPU job measures five laws on one node with two or more GPUs.
They are the roofline, training memory, quantization error, serving queues and the ring AllReduce. Every number in the notebooks comes from a results file of these jobs.

## Core Architecture

![Tile chart: the book repository feeds TinyTorch and MLSys·im, a CPU job and a GPU job write results files, a check copies the numbers into six notebooks](assets/pipeline.png)

Read the chart from left to right. Orange is where the work starts, and yellow tiles run today.
Green tiles hold results, and the dark tile is a check that every update passes. The badge marks the job that needs a GPU.

| File | Role |
|---|---|
| [`install_env.sh`](install_env.sh) | Copies `tinytorch/` and `mlsysim/` of the pinned submodule with `git archive`, builds one uv environment |
| [`slurm_cpu.sh`](slurm_cpu.sh) | CPU job: TinyTorch export, test suite, milestones, MLSys·im tests, CPU latency |
| [`slurm_gpu.sh`](slurm_gpu.sh) | GPU job: four measurements (in parallel on four GPUs, else one after the other), then AllReduce on all GPUs |
| [`slurm_quant.sh`](slurm_quant.sh) | GPU job: the quantization run with one training seed on each GPU |
| [`slurm_followup.sh`](slurm_followup.sh) | CPU job after the GPU job: notebook numbers, README tables, tests, notebook checks |
| [`report.py`](report.py) | The result tables of this README |
| [`models.py`](models.py) | The book's formulas as tested functions (NumPy only) |
| [`measure_gpu.py`](measure_gpu.py) | `roofline`, `memory`, `quant`, `serving` |
| [`measure_allreduce.py`](measure_allreduce.py) | NCCL AllReduce sweep and data-parallel weak scaling |
| [`tinytorch_checks.py`](tinytorch_checks.py) | TinyTorch against `models.py`; latency of a policy MLP on one CPU thread |
| [`suite_report.py`](suite_report.py), [`summarize.py`](summarize.py) | JUnit files to `results/tinytorch_suite.json`; MLSys·im datasheets and `results/summary.json` |
| [`notebook_constants.py`](notebook_constants.py) | Writes the measured numbers into the notebooks, or checks them |
| [`figures.py`](figures.py) | The tile chart above |

| Book law | Book source (volume, chapter, section) | Measured by | Notebook |
|---|---|---|---|
| Iron Law, roofline, ridge point | v1 ch 1 "Iron Law of ML Systems"; v1 ch 11 "The roofline model" | `measure_gpu.py roofline` | `01_iron_law_roofline.py` |
| 16 bytes per Adam parameter, activations, checkpointing | v1 ch 8 "Optimizers and their memory", "Backpropagation and activation memory" | `measure_gpu.py memory` | `02_training_memory.py` |
| Scale, zero point, rounding error, granularity | v1 ch 10 "Quantization methods" | `measure_gpu.py quant`, `tinytorch_checks.py` | `03_quantization.py` |
| Ring and tree AllReduce, scaling efficiency | v2 ch 5 "Ring AllReduce", "Tree AllReduce"; v2 ch 6 | `measure_allreduce.py` | `04_allreduce_data_parallel.py` |
| Batch service time, M/G/1 wait, Little's law | v1 ch 13 "Queuing Theory"; v2 ch 10 "Batching physics" | `measure_gpu.py serving` | `05_serving_queues.py` |
| Loop budget, bandwidth floor, duty-cycle power | v1 ch 12, ch 13 "The decode floor"; v2 ch 11 | `tinytorch_checks.py`, MLSys·im datasheets | `06_edge_budget.py` |

## Prerequisites

| Item | Value |
|---|---|
| Submodule | `third_party/cs249r_book` at commit `5d08bfc05fd8be79cfcd8481ade6a800cdb9242b` |
| Tools | `pixi` (for `pixi exec uv`), `git`, `curl`, Slurm with `sbatch` |
| Environment | `$IMV_DATA/mlsysbook/venv`: Python 3.12, PyTorch 2.9.1 (CUDA 12.8 wheels), TinyTorch 0.2.3 (editable copy), MLSys·im 0.3.3 |
| CPU job | One node; the TinyTorch suite uses up to 64 workers |
| GPU jobs | One node with two or more GPUs of compute capability 8.0 or higher (written for four). The memory sweep uses width 8192 above 70 GB per GPU, else 4096. The runs below used two H100 NVL (`slurm_gpu.sh`) and four A100 80 GB (`slurm_quant.sh`). |
| Data | Tiny Shakespeare (public domain, 1.1 MB), downloaded by `install_env.sh`; SHA-256 in `$IMV_DATA/mlsysbook/data/MANIFEST.txt` |
| TensorBoard | The training runs log to `$TENSORBOARD_ROOT/mlsysbook/` (default `$IMV_DATA/tensorboard`) |
| Trained weights | The 4 character-GPT seeds of job 26322046 are public: [`anatolicvs/mlsysbook-char-gpt-tinyshakespeare`](https://huggingface.co/anatolicvs/mlsysbook-char-gpt-tinyshakespeare/tree/803b15e7fc7e197cf4a87172bd45ac3ca9f0b039), commit `803b15e` |

Fetch the weights instead of training them, then check each file against `backup.json`:

```bash
hf download anatolicvs/mlsysbook-char-gpt-tinyshakespeare --revision 803b15e7fc7e197cf4a87172bd45ac3ca9f0b039 \
  --local-dir $IMV_DATA/mlsysbook/checkpoints/26322046
```

## Quickstart

Run each step from the repository root.

1. Build the environment (8.3 GB on disk):

   ```bash
   bash integrations/mlsysbook/install_env.sh
   ```

2. Run the unit tests of this folder on the login node:

   ```bash
   PYTHONNOUSERSITE=1 ${IMV_DATA:-$HOME/imv_data}/mlsysbook/venv/bin/python -m pytest integrations/mlsysbook/tests -q
   ```

3. Submit the CPU job:

   ```bash
   sbatch integrations/mlsysbook/slurm_cpu.sh
   ```

4. Submit the GPU jobs. Add the sbatch options of your site for a node with several GPUs:

   ```bash
   sbatch integrations/mlsysbook/slurm_gpu.sh
   sbatch integrations/mlsysbook/slurm_quant.sh
   ```

5. Copy the new numbers into the notebooks and check them:

   ```bash
   PY=${IMV_DATA:-$HOME/imv_data}/mlsysbook/venv/bin/python
   PYTHONNOUSERSITE=1 $PY -m integrations.mlsysbook.notebook_constants --write
   IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
   $IM/venv/bin/python interactive_math/check.py --drag --wasm interactive_math/mlsys/
   ```

6. Look at the training curves of the quantization run:

   ```bash
   ${IMV_DATA:-$HOME/imv_data}/mlsysbook/venv/bin/tensorboard --logdir "${TENSORBOARD_ROOT:-${IMV_DATA:-$HOME/imv_data}/tensorboard}/mlsysbook"
   ```

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../mlflow_tracking/README.md) turns them into curves and versions. The experiment is `mlsysbook`. Read `val/loss` of the `char_gpt` runs first, with all four seeds in one plot.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match mlsysbook/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions mlsysbook-char-gpt-tinyshakespeare    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## API/Interface

| Command | Writes | Key options |
|---|---|---|
| `python -m integrations.mlsysbook.measure_gpu roofline --out F` | copy and triad bandwidth, GEMM sweep $M = 1 \ldots 8192$, $K = N = 8192$, FP16 and FP32 | `--gemm-m`, `--gemm-k`, `--gemm-dtypes`, `--stream-elems` |
| `python -m integrations.mlsysbook.measure_gpu memory --out F` | steady memory and peaks of an MLP step for SGD, momentum and Adam; checkpointing with $s$ segments | `--width`, `--layers`, `--batches`, `--ckpt-layers`, `--segments` |
| `python -m integrations.mlsysbook.measure_gpu quant --out F --text T` | trains a 6-layer character transformer (TensorBoard), keeps its weights in `$IMV_DATA/mlsysbook/checkpoints/<job>/char_gpt/`, then quantizes its linear weights in 7 ways | `--steps`, `--d`, `--layers`, `--eval-batches`, `--ckpt-dir` |
| `python -m integrations.mlsysbook.measure_gpu serving --out F` | $T(b)$ of a policy MLP and the transformer; real-time queues with Poisson arrivals | `--rhos`, `--batch-loads`, `--requests` |
| `python -m integrations.mlsysbook.measure_allreduce --out F` | NCCL sweep 1 KiB to 1 GiB, default and `NCCL_ALGO=Ring`; DDP weak scaling on 1, 2, 4 GPUs | `--width`, `--layers`, `--batch` |
| `python -m integrations.mlsysbook.tinytorch_checks --out F` | TinyTorch quantizer and profiler against `models.py`; CPU latency | `--calls` |
| `python -m integrations.mlsysbook.notebook_constants --check` | exit status 1 if a notebook number differs from the results | `--write`, `--only` |

Each results file starts with a `meta` block. It holds the job id, the node pseudonym, the GPU,
the Python, PyTorch and CUDA versions, and the submodule commit.

## Verification

### Tests

| Check | Command | Result |
|---|---|---|
| Formulas against independent computations (15 tests: ring schedule, M/M/1 and M/D/1 simulations, Little's law, rounding error) | `pytest integrations/mlsysbook/tests/test_models.py` | 15 passed |
| Results files and notebook numbers | `pytest integrations/mlsysbook/tests/test_results.py` | skips a check until its results file exists |
| Notebooks (10 checks each) | `interactive_math/check.py --drag --wasm interactive_math/mlsys/` | see the notebooks |

### TinyTorch and MLSys·im on a CPU node

The CPU job writes these tables with `python -m integrations.mlsysbook.report`.

<!-- cpu-results:start -->
Test suites: job 26318199, one node with 48 CPUs. Cross-checks and latency: job 26318199, node-4a59. Sources: [`results/tinytorch_suite.json`](results/tinytorch_suite.json), [`results/tinytorch_checks.json`](results/tinytorch_checks.json).

| Step | Result |
|---|---|
| `tito dev export --all` (20 module sources to the package) | exit status 0 in 66 s |
| TinyTorch suite without e2e and milestones, 48 workers | 1,941 passed, 0 failed, 1 skipped in 126 s |
| Milestone smoke tests | 27 passed, 0 failed, 3 skipped in 2 s |
| Milestone runs (`-m slow`: perceptron to kernels, real training) | 32 passed, 1 failed, 0 skipped in 928 s |
| MLSys·im suite | 5,280 passed, 0 failed, 29 skipped in 51 s |
| TinyTorch INT8 quantizer against `models.asymmetric_int8`, 100 random tensors | 0 code mismatches, largest scale difference 0.0e+00 |
| TinyTorch profiler against the formulas | 86,544 parameters in both; FLOPs 172,544 against 172,032 plus 512 ReLU outputs |

One forward pass of the policy MLP 64-256-256-16 on one CPU thread (5,000 calls):

| Implementation | Batch 1, p50 | Batch 1, p99 | Batch 32, p50 |
|---|---|---|---|
| numpy | 18.0 us | 24.6 us | 111.2 us |
| pytorch | 69.1 us | 80.1 us | 139.7 us |
| tinytorch | 899.3 us | 1,174.1 us | 21,700.3 us |
<!-- cpu-results:end -->

The slow milestone runs train real models, each under a time limit of its test. In this job, LeNet on
TinyDigits (milestone 04) hit its 360 s limit. Eight runs shared the node. It passed in job 26317655.

TinyTorch multiplies matrices with explicit loops on purpose.
Its exported `tensor.py` says that "the explicit-loop multiply lives" in its `MatMul` operation.
Its times show the cost of a teaching kernel, not a deployment target.

### GPU measurements

The GPU job writes these tables with `python -m integrations.mlsysbook.report`.

<!-- gpu-results:start -->
#### Roofline

The MLSys·im registry has no entry for the NVIDIA H100 NVL, so the table shows measured values only. Job 26317654, NVIDIA H100 NVL, PyTorch 2.9.1+cu128, no TF32. Source: [`results/roofline.json`](results/roofline.json).

| Quantity | Measured | Datasheet (MLSys·im) |
|---|---|---|
| Copy bandwidth | 3,552 GB/s | no entry |
| FP16 GEMM peak | 496.5 TFLOP/s | no entry |
| FP32 GEMM peak | 45.14 TFLOP/s | no entry |
| FP16 ridge point | 140 FLOP/byte | no entry |

FP16 GEMM with $K = N = 8192$; the last column compares with the roofline of the measured peak and bandwidth.

| Batch M | FLOP/byte | TFLOP/s | Share of the measured roofline |
|---|---|---|---|
| 1 | 1.0 | 3.03 | 85 % |
| 2 | 2.0 | 6.04 | 85 % |
| 4 | 4.0 | 12.04 | 85 % |
| 8 | 8.0 | 23.90 | 84 % |
| 16 | 15.9 | 47.29 | 84 % |
| 32 | 31.8 | 92.10 | 82 % |
| 64 | 63.0 | 174.31 | 78 % |
| 128 | 124.1 | 302.30 | 69 % |
| 256 | 240.9 | 399.20 | 80 % |
| 512 | 455.1 | 399.06 | 80 % |
| 1024 | 819.2 | 481.17 | 97 % |
| 2048 | 1365.3 | 496.52 | 100 % |
| 4096 | 2048.0 | 494.19 | 100 % |
| 8192 | 2730.7 | 477.26 | 96 % |

#### Training memory

Job 26317654, NVIDIA H100 NVL: MLP of 16 blocks of width 8192, 1.07 billion parameters, FP32. Source: [`results/train_memory.json`](results/train_memory.json).

| Optimizer | Bytes per parameter, measured | Model 4 (2 + k) |
|---|---|---|
| sgd | 8.063 | 8 |
| momentum | 12.063 | 12 |
| adam | 16.063 | 16 |

| Batch | Saved after forward (GiB) | Model b L d 4 (GiB) | Peak of backward (GiB) | Step (ms) |
|---|---|---|---|---|
| 256 | 0.125 | 0.125 | 0.391 | 40 |
| 512 | 0.250 | 0.250 | 0.531 | 46 |
| 1024 | 0.500 | 0.500 | 0.875 | 58 |
| 2048 | 1.000 | 1.000 | 1.500 | 85 |
| 4096 | 2.000 | 2.000 | 2.629 | 140 |
| 8192 | 4.000 | 4.000 | 5.000 | 257 |

Checkpointing, 32 blocks, batch 4096, in units of one $b \times d$ tensor:

| Segments s | Saved after forward | Peak of backward | Model s + L/s | Step (ms) |
|---|---|---|---|---|
| none | 32.00 | 37.03 | 32.0 | 277 |
| 1 | 1.00 | 37.03 | 33.0 | 350 |
| 2 | 2.00 | 22.03 | 18.0 | 349 |
| 4 | 4.00 | 16.03 | 12.0 | 350 |
| 8 | 8.00 | 16.03 | 12.0 | 348 |
| 16 | 16.00 | 22.03 | 18.0 | 349 |
| 32 | 32.00 | 37.03 | 33.0 | 349 |

#### Quantization of a trained character transformer

Job 26322046, NVIDIA A100-SXM4-80GB: 10.8 million parameters, up to 2000 steps on tiny Shakespeare (62 s). The run keeps step 800, where the validation loss was lowest. FP32 validation loss 1.5505 nats per character. Only the linear weights are quantized. Source: [`results/quantization.json`](results/quantization.json).

| Bits | Scales | Validation loss | Change | Weight MSE | Model step^2/12 |
|---|---|---|---|---|---|
| 8 | tensor | 1.5505 | -0.0000 | 1.604e-07 | 1.604e-07 |
| 8 | channel | 1.5506 | +0.0001 | 5.058e-08 | 5.068e-08 |
| 4 | tensor | 1.5845 | +0.0341 | 5.279e-05 | 5.281e-05 |
| 4 | channel | 1.5618 | +0.0113 | 1.664e-05 | 1.668e-05 |
| 4 | group of 64 | 1.5580 | +0.0075 | 1.047e-05 | 1.064e-05 |
| 3 | channel | 1.6022 | +0.0517 | 9.100e-05 | 9.082e-05 |
| 2 | channel | 3.3023 | +1.7518 | 7.075e-04 | 8.174e-04 |

The same run with 4 training seeds (one for each GPU): range over the seeds. Kept steps: 800, 800, 800, 900.

| Bits | Scales | Change of the validation loss (FP32 row: the loss itself) |
|---|---|---|
| FP32 |  | 1.5409 to 1.5551 |
| 8 | tensor | -0.0004 to -0.0000 |
| 8 | channel | +0.0001 to +0.0002 |
| 4 | tensor | +0.0270 to +0.0446 |
| 4 | channel | +0.0080 to +0.0113 |
| 4 | group of 64 | +0.0061 to +0.0094 |
| 3 | channel | +0.0499 to +0.0758 |
| 2 | channel | +1.4683 to +1.7518 |

#### Serving

Job 26317654, NVIDIA H100 NVL. One call: pinned host input, GPU forward, host output. Source: [`results/serving.json`](results/serving.json).

| Model | T(1) | Fit t0 | Fit t1 |
|---|---|---|---|
| policy_mlp | 0.121 ms | 0.124 ms | 0.0001 ms |
| char_gpt | 1.164 ms | 0.625 ms | 0.0967 ms |

Real-time queue of the transformer, Poisson arrivals, one worker, batch 1:

| Target load | Busy share | Mean (ms) | p99 (ms) | Mean count L | lambda W |
|---|---|---|---|---|---|
| 0.2 | 0.16 | 1.08 | 2.25 | 0.184 | 0.184 |
| 0.4 | 0.33 | 1.19 | 2.90 | 0.417 | 0.417 |
| 0.6 | 0.50 | 1.50 | 4.54 | 0.763 | 0.763 |
| 0.8 | 0.67 | 1.95 | 6.10 | 1.329 | 1.329 |
| 0.9 | 0.73 | 2.31 | 6.93 | 1.711 | 1.711 |

The same queue with dynamic batching (at most 32 requests per call):

| Load over 1/T(1) | Served per second | Mean batch | Mean (ms) | p99 (ms) |
|---|---|---|---|---|
| 0.5 | 418 | 1.1 | 1.18 | 1.96 |
| 1.0 | 886 | 1.3 | 1.34 | 2.03 |
| 2.0 | 1720 | 1.9 | 1.51 | 2.17 |
| 4.0 | 3412 | 3.9 | 1.77 | 2.79 |
| 8.0 | 7077 | 13.6 | 3.04 | 5.32 |

#### AllReduce and data parallelism

Job 26317654, 2 x NVIDIA H100 NVL. Source: [`results/allreduce.json`](results/allreduce.json).

| NCCL algorithm | alpha (fit) | B (fit) | Smallest message (1 KiB) |
|---|---|---|---|
| default | 16.5 us | 29 GB/s | 21 us |
| Ring | 12.9 us | 29 GB/s | 20 us |

Data parallelism with the same batch on each GPU, gradient 1.07 GB:

| GPUs | Step, AllReduce after backward (ms) | Step, DDP overlap (ms) | Efficiency (DDP) |
|---|---|---|---|
| 1 | 16.9 | 16.8 | 100 % |
| 2 | 54.3 | 45.6 | 37 % |
<!-- gpu-results:end -->
