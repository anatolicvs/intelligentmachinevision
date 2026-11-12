# gpuasm

## Overview

[gpuasm](https://gpuasm.com/) is a browser tool for NVIDIA SASS. SASS is the machine code that a GPU executes.
The page title is "gpuasm - NVIDIA SASS Explorer". The page text says: "NVIDIA SASS assembler, disassembler & performance analyzer".
The site is in early release. It states that bugs can occur.
The site is a single-page WebAssembly application. It has no text for a crawler, thus this digest uses three sources.

| Source | What it gave |
|---|---|
| Screenshot of the start page, 2026-11-12 | Page text, the two entry points, the menu. |
| [SASS King, Part 1](https://florianmattana.com/posts/sass_king/) (`_web/sass_king_part1.md`) | The feature list and the reading method. |
| Local test with CUDA 12.8 | The commands that make the input files. |

The authors, the license and the server-side behavior are not known. The interactive pages were not opened.

## Core Architecture

```mermaid
flowchart LR
    A[CUDA source .cu] -->|nvcc -cubin| B[.cubin file]
    W[Warp kernel cache: .cubin files of the simulation] --> B
    B -->|cuobjdump -sass| C[SASS text]
    B -->|upload| G[gpuasm]
    C -->|paste| G
    G --> D[Annotated view: stall, yield, scoreboards, register banks, dependency arrows]
    D --> E[Change the source, compile again, compare]
    E --> A
```

| Page element | Function |
|---|---|
| Upload Binary | Takes a `.cubin` file. |
| Start Blank | Opens an editor for SASS. The architecture list showed `SM103`. |
| Tutorial | A guided tour. The visible text mentions a vector-add example. |
| Microbenchmarks | A menu entry. Content not read. |
| Blog | A menu entry. Content not read. |

## Key Facts

| Item | Detail |
|---|---|
| Input | A `.cubin` file, or the text output of `cuobjdump -sass`. |
| Stall count | Own column. Range 1 to 15 cycles before the next instruction of the warp. |
| Yield flag | Own column. |
| Scoreboards | Set (SBS) and wait (SBW) as colored labels, not as bit-mask prefixes. |
| Register banks | Colors show bank conflicts. |
| Register pressure | Annotation on each line. |
| Dependencies | Arrows from the producer instruction to the consumer instruction. |
| Instruction size | 128 bits. Addresses step by `0x10`. |
| Raw tool | `cuobjdump` shows the same instructions, with the control codes as a prefix such as `:::3::5:0`. |

## Quickstart

Make a `.cubin` file and its SASS text from a GLASS example. `OUT` is a directory for the two output files.

```bash
OUT=/data/dust/user/oezkanay/gpuasm_demo
CUDA=/software/cuda/cuda-12.8
GLASS=/data/dust/user/oezkanay/src/ethz-course-2026/third_party/GLASS
mkdir -p "$OUT"
"$CUDA/bin/nvcc" -std=c++17 -arch=sm_90 -cubin -I"$GLASS" "$GLASS/examples/07_pcg_solve.cu" -o "$OUT/pcg_sm90.cubin"
"$CUDA/bin/cuobjdump" -sass "$OUT/pcg_sm90.cubin" > "$OUT/pcg_sm90.sass"
```

This command pair ran on 2026-11-12. The result was one function, `pcg_kernel`, in 2,695 lines of SASS.

1. Copy `pcg_sm90.cubin` to your laptop.
2. Open <https://gpuasm.com/>.
3. Select "Upload Binary".
4. Select the `.cubin` file.

Use `-arch=sm_90` for H100 and H200 nodes. Use `-arch=sm_80` for A100 and `-arch=sm_89` for L40S.

## How It Connects to Our Purpose

The RL training simulates on the GPU. MuJoCo Warp compiles each simulation step to CUDA kernels.
The training job wrote 67 `.cubin` files to `/data/dust/user/oezkanay/.cache/wp_kernel_cache`.
Each `.cubin` file there has the generated `.cu` source next to it.
Thus gpuasm can show the machine code of the simulator that trains the SO-101 policy.

| Use | Input | Value for the project |
|---|---|---|
| Study GPU optimal control | `GLASS` examples, `MPCGPU` kernels | Shows why a solver kernel is fast or slow. Fits learning-path stage 2. |
| Inspect the simulator | Warp `.cubin` files from the cache | Explains throughput differences between node types. |
| Tune a custom kernel | Your own `.cu` file | Controlled variation: one source change, one compile, one comparison. |

Judgment: gpuasm is a performance-engineering tool. It does not train, simulate or deploy a policy.
Use it when training throughput limits you, not before the first real-robot test.

Reading method from the SASS King article:

1. Start from the smallest kernel.
2. Make one change in the source.
3. Compile the kernel again.
4. Compare the new SASS with the old SASS.
5. Record what changed.

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| An upload sends your binary to a third-party site. | Upload only code that you can publish. Keep private kernels in `cuobjdump`. |
| The site needs a browser with JavaScript. A bot check (Cloudflare Turnstile) is active. | Use it from your laptop, not from a cluster script. |
| Early release. | Compare a suspicious annotation with the raw `cuobjdump` output. |
| SASS differs for each GPU architecture. | Compile with the `-arch` value of the node that runs the job. |
| CUDA 13 does not target `sm_70`. | Use CUDA 12.8 for V100 code. |
| `nvcc` is not on `PATH`. | Call `/software/cuda/cuda-12.8/bin/nvcc` with the full path. |
| Warp cache names have a hash. | Read the `.meta` and `.cu` files next to the `.cubin` to find the kernel. |
| Supported architectures in the tool. | Only `SM103` was visible. Check the list before you compile. |
